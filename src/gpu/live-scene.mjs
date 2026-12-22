// A loaded scene as every renderer keeps it: one record per object, the meshes, materials and skins they share (with counted
// users, freed at zero), the scatter layers, and the one rule for each edit. What an edit changes is written to the scene's own
// entries, so a renderer that reads those, a new graphics device and a picture drawn in software all see it.
// SceneEdits is the same for renderers: the calls of the viewer, checked, and the answers they share.
import {
  clamp, COMPACT_SCATTER_BYTES, computeBounds, didYouMean, materialKeysFor, MAX_CLUSTER_LIGHTS, normalizeMaterial, REMOVED_MATERIAL_KEYS, RENDER_LAYERS,
  stablePickId, TEXTURE_SLOTS, uniformProblem, vec3, warnOnce, warnUnknownKeys, wornMaterial,
} from '../core/index.mjs';
import { Index, moveRecord, moveRecordFast, moveRecordPosOnly, placeRecord, SceneRecords } from './scene-records.mjs';

const isVidTex = (v) => (typeof HTMLVideoElement !== 'undefined' && v instanceof HTMLVideoElement) || (typeof VideoFrame !== 'undefined' && v instanceof VideoFrame);
const subs = (r, fn) => { if (r.subRecords) for (const s of r.subRecords) fn(s); };
const isDrawableTex = (v) => (typeof ImageBitmap !== 'undefined' && v instanceof ImageBitmap) || (typeof HTMLImageElement !== 'undefined' && v instanceof HTMLImageElement) || (typeof HTMLCanvasElement !== 'undefined' && v instanceof HTMLCanvasElement) || (typeof OffscreenCanvas !== 'undefined' && v instanceof OffscreenCanvas) || isVidTex(v);
const isGpuTexRef = (v) => Boolean(v && typeof v === 'object' && typeof v.createView === 'function' && typeof v.width === 'number' && typeof v.height === 'number');
const toU8Tex = (v) => (v instanceof Uint8Array ? v : v instanceof ArrayBuffer || Array.isArray(v) ? new Uint8Array(v) : ArrayBuffer.isView(v) && !(v.BYTES_PER_ELEMENT > 1) ? new Uint8Array(v.buffer, v.byteOffset, v.byteLength) : null);
const isKtx2Bytes = (u) => u && u.length >= 6 && u[0] === 0xab && u[1] === 0x4b && u[2] === 0x54 && u[3] === 0x58 && u[4] === 0x20 && u[5] === 0x32;
const KTX2_MSG = 'a KTX2 picture can only be shown from a GLB, loaded with loadGLB(file, { ktx2Transcoder })';

function checkTexPatch(ref, scene, fail) {
  const no = (w) => { fail(w); return false; };
  const file = (d, t) => {
    if (d instanceof Blob) return t === 'image/ktx2' || d.type === 'image/ktx2' || /\.ktx2$/i.test(d.name) ? no(KTX2_MSG) : true;
    const u = toU8Tex(d);
    if (!u?.length) return no('its bytes are not those of a file: give a Blob, an ArrayBuffer or a Uint8Array');
    return isKtx2Bytes(u) || t === 'image/ktx2' ? no(KTX2_MSG) : true;
  };
  const drawn = (b) => (((b.videoWidth ?? b.displayWidth ?? b.codedWidth ?? b.naturalWidth ?? b.width) | 0) > 0 && ((b.videoHeight ?? b.displayHeight ?? b.codedHeight ?? b.naturalHeight ?? b.height) | 0) > 0) || typeof b.decode === 'function' || isVidTex(b) ? true : no('the picture is 0 pixels wide or high, or was closed');
  const listed = (e, nm) => (e && e !== ref ? checkTexPatch(e, scene, fail) : no(`the scene has no ${nm}`));
  if (typeof ref === 'number') return listed(scene?.textures?.[ref] ?? scene?.images?.[ref], `texture ${ref}`);
  if (typeof ref === 'string' || ref instanceof URL) return String(ref).trim() ? true : no('its URL is empty');
  if (!ref || typeof ref !== 'object') return no(`${ref} is not a picture`);
  if (isDrawableTex(ref)) return drawn(ref);
  if (isGpuTexRef(ref) || isGpuTexRef(ref.texture)) return true;
  if (ref instanceof ArrayBuffer || ArrayBuffer.isView(ref) || ref instanceof Blob) return file(ref);
  if (ref.compressed && ref.gpuFormat && Array.isArray(ref.mipLevels) && ref.mipLevels.length > 0 && ref.width > 0 && ref.height > 0) return true;
  const px = ref.rgba ?? (ref.width > 0 && ref.height > 0 ? ref.data : null), bytes = ref.bytes ?? ref.data, url = ref.url ?? ref.uri;
  if (px) {
    const u = toU8Tex(px), w = ref.width | 0, h = ref.height | 0, n = w * h * 4;
    if (!u) return no('its pixels are not bytes: give a Uint8Array with red, green, blue and alpha from 0 to 255');
    if (!(w > 0 && h > 0)) return no('its pixels need a width and a height');
    return u.length < n ? no(`${w} x ${h} pixels need ${n} bytes, and it has ${u.length}`) : true;
  }
  if (bytes) return file(bytes, ref.mimeType);
  if (ref.bitmap) return drawn(ref.bitmap);
  if (ref.source && ref.source !== ref) return checkTexPatch(ref.source, scene, fail);
  if (ref.image) return checkTexPatch(ref.image, scene, fail);
  if (ref.ktx2) return no(KTX2_MSG);
  if (url) return String(url).trim() ? true : no('its URL is empty');
  if (typeof ref.index === 'number') return listed(scene?.textures?.[ref.index] ?? scene?.images?.[ref.index], `texture ${ref.index}`);
  if (typeof ref.imageIndex === 'number') return listed(scene?.images?.[ref.imageIndex], `image ${ref.imageIndex}`);
  return no('it is not a picture: give a URL, a File or Blob, the bytes of a file, { rgba, width, height }, an image, a canvas or a texture');
}

/** Warn, and answer false: what a refused edit returns. */
export const refuse = (text) => { warnOnce(text.replace('[Gelatin] ', '')); return false; };

/** A scene from anything `setScene` takes: a scene, a list of objects, one mesh, or nothing. */
export function asScene(input) {
  if (input == null) return { objects: [] };
  if (Array.isArray(input)) return { objects: input };
  if (input.positions) return { objects: [{ id: input.id ?? 'mesh_0', mesh: input }] };
  if (!input.objects && !input.scatterLayers) warnOnce('The scene has no "objects" list, so nothing is drawn. Pass a scene from createScene(), a mesh, or a list of objects.');
  return input;
}

/** A copy of packed scatter records, given as a buffer or as a view on one. */
const recordBytes = (raw, bytes = raw.byteLength) => (ArrayBuffer.isView(raw) ? raw.buffer : raw).slice(raw.byteOffset ?? 0, (raw.byteOffset ?? 0) + bytes);
const jointsOf = (skin) => (ArrayBuffer.isView(skin) ? skin : skin.jointMatrices);

/** Write the pose of a skin to `f` from place `o` on. Joints it says nothing about stay where the mesh has them. */
export function writePose(skin, f, o = 0) {
  const pose = jointsOf(skin.source), n = skin.joints * 16;
  f.fill(0, o, o + n);
  for (let j = 0; j < n; j += 16) f[o + j] = f[o + j + 5] = f[o + j + 10] = f[o + j + 15] = 1;
  for (let k = 0; k < Math.min(pose?.length ?? 0, n); k++) f[o + k] = pose[k];
  return f;
}

// A patch with one of these says nothing to a material whose graph works it out.
const GRAPH_SETS = ['color', 'roughness', 'metallic', 'height', 'emissive', 'clearcoat'];

export class LiveScene {
  /** A renderer's own class sets up what its hooks need and then calls `fill()`. */
  constructor(scene) {
    this.scene = scene;
    this.meshes = new Map(); this.meshId = 0;
    this.bySource = new Map(); this.materialIds = new Index(); this.materialNames = new Index(); this.declared = [];
    this.noMaterial = Object.freeze({});
    this.skins = new Map(); this.restSkin = { jointCount: 64 };
    this.records = new SceneRecords((scene.objects ??= []));
    this.scatter = []; this.box = null;
    this.listsDirty = this.boundsDirty = true;
    this.hasRenderOrder = this.hasCustomLayers = false;
    this.pickLayerMasksVersion = 1;
    this.shadowVersion = 1;
    this._transformVersion = this._globalShadowVersion = this.shadowVersion;
    this._movedLayers = new Float64Array(32);
  }

  fill() {
    this.declareMaterials();
    const list = this.records.objects;
    for (let i = 0; i < list.length;) if (this.load(list, i)) i++; else list.splice(i, 1);
    this.scatter = this.loadScatter(this.scene.scatterLayers ?? []);
  }

  // What a renderer does when something changes. `x` is a record or a scatter layer, `m` a material, `s` a skin.
  openMaterial(_m) {}
  closeMaterial(_m) {}
  dressed(_m, _before, _patch) {}
  reworn(_x) {}
  openSkin(_s) {}
  closeSkin(_s) {}
  posed(_s) {}
  morphed(_r) {}
  moved(_r, _flipped) {}
  movedFast(r) { this.moved(r, false); }
  remeshed(_r) {}
  added(_r) {}
  removed(_r) { return false; }
  visibilityChanged(_r, _visible) { return false; }
  updateGeometryInPlace(_r, _source) { return false; }
  beforeVerticesMutated(_e, _start, _count, _hasPos, _opts) {}
  verticesUpdated(_e, _start, _count, _mask) {}
  closeGeometry(_mesh) {}
  closeScatter(_s) {}
  /** `s` is one layer, or undefined when all were read again. */
  rescattered(_s) {}

  // --- meshes ---

  meshOf(source) {
    let e = this.meshes.get(source);
    if (!e) {
      e = { id: ++this.meshId, source, users: 0, targets: [], deforms: false, bounds: null };
      this.openGeometry(e); this.meshes.set(source, e);
    }
    return e;
  }
  openGeometry(e) {
    const m = e.source, b = computeBounds(m.positions);
    e.bounds = { center: b.center, half: b.size.map((s) => s / 2), radius: b.radius };
    e.targets = m.morphTargets ?? [];
    e.deforms = Boolean(m.joints || m.skinOffsets || e.targets.length || m.morphOffsets);
    // All meshes share one buffer on the graphics card, so a wrong index would draw a corner of another mesh.
    const n = e.vertices = m.vertexCount ?? Math.floor(m.positions.length / 3), ix = m.indices, count = m.indexCount ?? ix?.length ?? 0;
    let top = 0;
    for (let k = 0; k < count; k++) if (ix[k] > top) top = ix[k];
    if (top >= n && count) refuse(`A mesh with ${n} vertices uses vertex ${top}, so parts of it are drawn wrong. Indices go from 0 to ${n - 1}.`);
  }
  freeMesh(e) { if (e.users <= 0) { this.closeGeometry(e); this.meshes.delete(e.source); } }

  // --- materials ---

  /** Materials the scene lists itself stay loaded even when no object uses them. Picks up ones added to the list later. */
  declareMaterials() {
    const mats = this.scene.materials ?? [];
    for (let i = this.declared.length; i < mats.length; i++) {
      const m = this.materialOf(mats[i] ??= {});
      m.users++; m.declared = true; this.declared.push(m);
    }
  }
  /** By its place in `scene.materials` (a number), or by id and then name. */
  findMaterial(ref) {
    this.declareMaterials();
    return typeof ref === 'number' ? this.declared[ref] : this.materialIds.get(String(ref)) ?? this.materialNames.get(String(ref));
  }
  knownMaterials() { return [...this.materialIds.keys(), ...this.materialNames.keys()]; }

  materialOf(source) {
    let m = this.bySource.get(source);
    if (m) return m;
    const look = normalizeMaterial(source);
    m = { source, look, id: look.id, name: look.name, label: String(look.id ?? look.name ?? `mat_${this.bySource.size}`), users: 0, declared: false };
    this.bySource.set(source, m);
    if (m.id !== null) this.materialIds.add(String(m.id), m);
    if (m.name !== null) this.materialNames.add(String(m.name), m);
    this.openMaterial(m);
    return m;
  }

  /** The material an object or scatter layer asks for, or text saying why there is none. */
  materialFor(o) {
    this.declareMaterials();
    if (Array.isArray(o.material)) return this.materialFor({ ...o, material: o.material[0] });
    const { material: ref, materialIndex: at } = o, listed = this.declared[at];
    // An index belongs to the scene the object came from. Trust it only when it leads to the same material.
    if (ref && typeof ref === 'object' && listed && (listed.source === ref || Object.keys(ref).every((k) => ref[k] === listed.source[k]))) return listed;
    const source = wornMaterial(this.scene, o, (id) => this.findMaterial(id)?.source), want = typeof ref === 'string' ? ref : at ?? ref;
    if (source) return this.materialOf(source);
    if (want == null || (want === 0 && !this.declared.length)) return this.materialOf(this.noMaterial);
    return typeof want === 'number' ? `there is no material ${want} (the scene has ${this.declared.length}).` : `unknown material "${want}".${didYouMean(want, this.knownMaterials())}`;
  }
  /** The same, for a load: a wrong reference is reported and the plain material used. */
  materialOrPlain(o, what) {
    const m = this.materialFor(o);
    if (typeof m !== 'string') return m;
    refuse(`${what}: ${m} It is drawn with the default material.`);
    return this.materialOf(this.noMaterial);
  }

  freeMaterial(m) {
    if (m.users > 0) return;
    this.bySource.delete(m.source);
    if (m.id !== null) this.materialIds.delete(String(m.id), m);
    if (m.name !== null) this.materialNames.delete(String(m.name), m);
    this.closeMaterial(m);
  }

  *wearers(m) {
    for (const r of this.records) {
      if (r.subRecords) { for (const sub of r.subRecords) if (sub.material === m) yield sub; }
      else if (r.material === m) yield r;
    }
    for (const s of this.scatter) if (s.material === m) yield s;
  }

  findRecordOrSub(ref) {
    if (typeof ref !== 'string') return undefined;
    const r = this.records.byId.get(ref);
    if (r) return r;
    for (const rec of this.records) if (rec.subRecords) for (const sub of rec.subRecords) if (sub.id === ref) return sub;
    return this.scatter.find((s) => s.id === ref);
  }

  /** A frozen description cannot take an edit, so the scene gets a copy of its own. */
  thaw(m) {
    const old = m.source, mats = this.scene.materials ?? [];
    if (!Object.isFrozen(old)) return;
    m.source = { ...old };
    this.bySource.delete(old); this.bySource.set(m.source, m);
    mats.forEach((x, i) => { if (x === old) mats[i] = m.source; });
    for (const x of this.wearers(m)) if (!x.parent) x.obj.material = m.source;
  }

  /** Give an object or a scatter layer a copy of the material it shares. The scene's list does not get it, so it goes with its wearer. */
  ownMaterial(x) {
    const { material: shared, obj } = x, wanted = `${shared.id ?? 'material'}/${x.id}`;
    let id = wanted;
    for (let n = 2; this.materialIds.has(id); n++) id = `${wanted}_${n}`;
    const own = this.materialOf({ ...shared.source, id }), at = this.declared.indexOf(shared);
    if (shared.extTexViews) own.extTexViews = { ...shared.extTexViews };
    if (x.parent) {
      const g = x.parent.obj.groups?.[x.subIndex];
      if (g) { g.material = own.source; delete g.materialIndex; }
    } else { obj.material = own.source; delete obj.materialIndex; }
    if (!x.isScatter) {
      const subs = x.subRecords?.length ? x.subRecords.filter((s) => s.material === shared) : null;
      own.users++; shared.users--; x.material = own;
      if (subs?.length) for (const s of subs) { own.users++; shared.users--; s.material = own; this.reworn(s); }
      this.listsDirty = true; this.reworn(x); this.freeMaterial(shared); return own;
    }
    if (at > 0) {
      // Records name their material in the top half of the seventh word; 0 is the layer's own.
      const words = new Uint32Array(recordBytes(obj.records));
      for (let k = 6; k < words.length; k += 8) if (words[k] >>> 16 === at) words[k] &= 0xffff;
      obj.records = words.buffer;
    }
    this.reloadScatter();
    return own;
  }

  /**
   * The one rule behind updateMaterial, setUniform and setTexture. `ref` is an object's or scatter layer's id, which changes the
   * material of that one alone: when something else wears it too, this one first gets a copy to itself. Or it is a material's id,
   * name or place in `scene.materials`, which changes it for everything that wears it.
   * `uniforms` are merged, undefined removes a setting, anything else replaces it. What was drawn in the layer its material asked
   * for moves to the layer the changed material asks for.
   */
  updateMaterial(ref, patch, call = 'updateMaterial') {
    const x = this.findRecordOrSub(ref), found = x ? x.material : this.findMaterial(ref);
    if (!found) return refuse(`Unknown material or object "${ref}" in ${call}.${didYouMean(ref, [...this.knownMaterials(), ...this.records.byId.keys()])}`);
    const subs = x && !x.isScatter && x.subRecords?.length ? x.subRecords.filter((s) => s.material === found) : null;
    if (subs && !subs.length) return refuse(`${call}("${ref}"): object "${x.id}" draws per-group materials and does not wear its base material; target a material id/name or group id instead.`);
    if (!patch || typeof patch !== 'object') return refuse(`${call}("${ref}") needs an object with the settings to change.`);
    const bad = patch.uniforms && !patch.fieldGraph && uniformProblem(found.look.fieldGraph, patch.uniforms);
    if (bad) return refuse(`${call}, material "${found.label}": ${bad} Nothing was changed.`);
    for (const slot of TEXTURE_SLOTS) {
      let why = '';
      if (patch[slot] != null && !checkTexPatch(patch[slot], this.scene, (reason) => { why = reason; })) return refuse(`${call}, material "${found.label}", ${slot}: ${why}. Nothing was changed.`);
    }
    const { id: _, uniforms, ...rest } = patch;
    for (const key of warnUnknownKeys(rest, materialKeysFor(patch), `${call}("${ref}")`, REMOVED_MATERIAL_KEYS)) delete rest[key];
    if (found.look.fieldGraph && !patch.fieldGraph) {
      const set = GRAPH_SETS.filter((key) => patch[key] !== undefined);
      if (set.length) warnOnce(`${call}: "${found.label}" comes from defineMaterial(), which works out ${set.join(', ')}, so setting it here changes nothing. Use uniform() in the material and setUniform(), or pass a new defineMaterial().`);
    }

    const selfUsers = subs ? 1 + subs.length : 1;
    const m = x && found.users - Number(found.declared) > selfUsers ? this.ownMaterial(x) : found, before = m.look;
    this.thaw(m);
    Object.assign(m.source, rest);
    if (uniforms) m.source.uniforms = { ...m.source.uniforms, ...uniforms };
    m.look = normalizeMaterial(m.source);
    if (m.look.name !== m.name) {
      if (m.name !== null) this.materialNames.delete(String(m.name), m);
      m.name = m.look.name;
      if (m.name !== null) this.materialNames.add(String(m.name), m);
    }
    if (m.look.layer !== before.layer) {
      this.boundsDirty = true;
      this.shadowVersion++;
      // `layer` is null for what is drawn in its material's own layer.
      for (const y of this.wearers(m)) if (y.layer === null) { if (y.obj.layer != null) y.obj.layer = m.look.layer; } else if (y.layer === m.look.layer) y.layer = null;
    } else if (m.look.alphaCutoff !== before.alphaCutoff || m.look.doubleSided !== before.doubleSided || m.look.baseColorTexture !== before.baseColorTexture || m.look.opacity !== before.opacity) {
      this.shadowVersion++;
    }
    this.dressed(m, before, patch);
    return true;
  }

  readLayer(x, obj, what) {
    const known = RENDER_LAYERS.includes(obj.layer);
    if (obj.layer != null && !known) refuse(`${what} has the unknown layer "${obj.layer}" and follows its material (valid: ${RENDER_LAYERS.join(', ')}).${didYouMean(obj.layer, RENDER_LAYERS)}`);
    x.layer = known && obj.layer !== x.material.look.layer ? obj.layer : null;
  }

  // --- skins ---

  skinFor(o, mesh) {
    const list = this.scene.skins ?? [], ref = o.skin;
    if (ref && typeof ref === 'object') return ref;
    if (!mesh.source.joints && !mesh.source.skinOffsets) return this.restSkin;
    const want = o.skinIndex ?? ref, skin = typeof want === 'string' ? list.find((s) => s?.id === want || s?.name === want) : list[want ?? 0];
    if (!skin && want != null) refuse(`Object "${o.id}" uses skin "${want}", which the scene does not have; it keeps its rest pose.`);
    return skin ?? this.restSkin;
  }

  skinOf(source) {
    let s = this.skins.get(source);
    if (!s) {
      const pose = jointsOf(source);
      s = { source, users: 0, wearers: new Set(), joints: Math.max(1, source.jointCount ?? source.joints?.length ?? (pose ? Math.floor(pose.length / 16) : 64)), _lastPose: pose?.length ? Float32Array.from(pose) : null };
      this.skins.set(source, s); this.openSkin(s);
    }
    return s;
  }

  useSkin(r, source) {
    const old = r.skin;
    r.skin = source && this.skinOf(source);
    if (old === r.skin) return;
    if (r.skin) { r.skin.users++; r.skin.wearers.add(r); }
    if (old) old.wearers.delete(r);
    if (old && --old.users <= 0) { this.skins.delete(old.source); this.closeSkin(old); }
  }

  /** Give the record the skin its mesh needs, or take it away. */
  deform(r) { this.useSkin(r, r.mesh.deforms ? this.skinFor(r.obj, r.mesh) : null); }

  /** `ref`: a place in `scene.skins`, a skin's id or name, or the id of the object that wears it. */
  updateSkin(ref, pose) {
    if (!pose?.length || pose.length % 16) return refuse(`updateSkinMatrices("${ref}") needs 16 numbers per joint.`);
    const list = this.scene.skins ?? [], r = typeof ref === 'string' ? this.records.find(ref) : undefined;
    let source = typeof ref === 'number' ? list[ref] : list.find((s) => s && (String(s.id) === ref || String(s.name) === ref)) ?? r?.skin?.source;
    if (!source) {
      const names = [...list.flatMap((s) => [s?.id, s?.name]), ...[...this.records].map((x) => x.skin && x.id)];
      return refuse(`Unknown skin or skinned object "${ref}" in updateSkinMatrices.${didYouMean(ref, names)}`);
    }
    if (source === this.restSkin) { source = r.obj.skin = { jointCount: Math.max(64, pose.length / 16) }; this.deform(r); }
    const s = this.skins.get(source), kept = jointsOf(source);
    const room = s?.joints ?? source.jointCount ?? source.joints?.length ?? (kept ? kept.length / 16 : Infinity);
    if (pose.length > room * 16) return refuse(`Skin "${ref}" has ${room} joints, got matrices for ${pose.length / 16}.`);
    // The scene keeps the pose, so an object added later, or a lost graphics device, starts from it.
    if (s) {
      const lp = s._lastPose;
      let changed = !lp || lp.length !== pose.length;
      if (!changed) for (let k = 0; k < pose.length; k++) if (lp[k] !== pose[k]) { changed = true; break; }
      if (!changed) return true;
      if (!lp || lp.length !== pose.length) s._lastPose = Float32Array.from(pose);
      else lp.set(pose);
    }
    if (kept !== pose) { if (kept?.length >= pose.length) for (let k = 0; k < pose.length; k++) kept[k] = pose[k]; else source.jointMatrices = Float32Array.from(pose); }
    if (s) {
      this.posed(s);
      // A pose changes only the shadow receivers whose light sees a caster
      // wearing this palette. The palette may also drive hidden meshes.
      let mask = 0;
      for (const user of s.wearers) if (user.visible && user.castShadow) mask |= user.layerMask;
      if (mask) this.movedCaster(mask);
    }
    return true;
  }

  // --- objects ---

  /** The one way an object gets into the scene, at load or live. Throws with the reason when it cannot. */
  insert(obj, id, material) {
    const mesh = this.meshOf(obj.mesh);
    let r;
    try { r = this.records.insert(obj, id, mesh); } catch (e) { this.freeMesh(mesh); this.freeMaterial(material); throw e; }
    mesh.users++; material.users++; r.material = material;
    r.renderOrder = Number.isFinite(obj.renderOrder) ? obj.renderOrder : 0;
    r.layerMask = obj.layerMask != null ? (obj.layerMask >>> 0) : 1;
    if (r.renderOrder !== 0) this.hasRenderOrder = true;
    if (r.layerMask !== 1) { this.hasCustomLayers = true; this.pickLayerMasksVersion++; }
    if (obj.pickId !== r.pickId) obj.pickId = r.pickId;
    this.readLayer(r, obj, `Object "${id}"`);
    // The name of a material that came with another object means nothing once that object is gone.
    if (typeof obj.material === 'string' && !material.declared && material.source !== this.noMaterial) obj.material = material.source;
    const rawG = obj.groups?.length ? obj.groups : (obj.mesh?.groups?.length && (Array.isArray(obj.material) || obj.mesh.groups.some((g) => g?.material != null || g?.materialIndex != null || g?.id != null || g?.pickId != null)) ? obj.mesh.groups : null);
    if (rawG) {
      const subList = [];
      for (let k = 0; k < rawG.length; k++) {
        const g = rawG[k], start = (g?.firstIndex ?? g?.start ?? 0) | 0, cnt = (g?.count ?? 0) | 0;
        if (cnt <= 0) continue;
        const gm = g.material != null ? this.materialOrPlain({ material: g.material }, `Object "${id}" group ${k}`)
          : Array.isArray(obj.material) ? this.materialOrPlain({ material: obj.material[g.materialIndex ?? 0] }, `Object "${id}" group ${k}`)
          : g.materialIndex != null ? this.materialOrPlain({ materialIndex: g.materialIndex }, `Object "${id}" group ${k}`) : material;
        gm.users++;
        const hasSubPick = g.id != null || g.pickId != null;
        const subId = g.id != null ? String(g.id) : r.id;
        const subPick = hasSubPick ? this.records.allocPickId(g.pickId ?? stablePickId(`${id}/${subId}`), obj.sharedPickId) : r.pickId;
        const sub = Object.assign({}, r, { id: subId, name: g.name ?? (g.id != null ? subId : r.name), pickId: subPick, material: gm, skin: null, slot: -1, groupIndex: -1, morphSlot: -1, skinGroup: null, group: null, sliceStart: start, sliceCount: cnt, sliceMesh: null, parent: r, subIndex: k });
        if (hasSubPick) this.records.byPick.add(subPick, sub);
        subList.push(sub);
      }
      if (subList.length) { r.subRecords = subList; r.isGroupParent = true; }
    }
    if (mesh.deforms) this.deform(r);
    if (r.visible && r.castShadow) { this.boundsDirty = true; this.shadowVersion++; }
    return r;
  }

  /** False for an object that has no place in the scene: one that is nothing at all, or whose transform is wrong. */
  load(list, i) {
    let obj = list[i];
    if (!obj) return false;
    if (!obj.mesh?.positions?.length) { refuse(`Object "${obj.id ?? i}" has no mesh with positions and is not drawn.`); return true; }
    if (this.records.byObject.has(obj)) obj = list[i] = { ...obj };
    const wanted = obj.id !== undefined ? String(obj.id) : `obj_${i}`, id = this.records.freeId(wanted);
    if (id !== wanted) { refuse(`Two objects have the id "${wanted}"; the second one is now "${id}".`); obj.id = id; }
    try { this.insert(obj, id, this.materialOrPlain(obj, `Object "${id}"`)); this.listsDirty = true; } catch (e) { if (e instanceof RangeError) throw e; return refuse(`${e.message} The object is not drawn.`); }
    return true;
  }

  /** Add a copy of `given` to the scene. False when it cannot be added. */
  add(given) {
    const list = this.records.objects;
    if (!given?.mesh?.positions?.length) return refuse(`add("${given?.id ?? ''}") needs a mesh with positions.`);
    const id = given.id != null ? String(given.id) : this.records.freeId(`obj_${list.length}`);
    if (this.records.byId.has(id)) return refuse(`add("${id}"): the scene already has an object with this id. Remove it first, or use another id.`);
    const m = this.materialFor(given);
    if (typeof m === 'string') return refuse(`add("${id}"): ${m}`);
    const obj = { ...given, id };
    let r;
    try { r = this.insert(obj, id, m); } catch (e) { if (e instanceof RangeError) throw e; return refuse(`${e.message} The object was not added.`); }
    // The entry looks like one that createScene() makes.
    const at = this.declared.indexOf(m);
    Object.assign(obj, { name: r.name, pickId: r.pickId, material: Array.isArray(obj.material) ? obj.material : m.source, materialIndex: at, layer: r.layer ?? m.look.layer });
    if (at < 0) delete obj.materialIndex;
    const t = obj.transform;
    if (t && typeof t === 'object' && t.length === undefined && t.matrix == null && t.quat == null
        && t.position === undefined && t.translation === undefined && t.rotation === undefined && t.quaternion === undefined
        && obj.pos === undefined && obj.rot === undefined && obj.scale === undefined && obj.quat === undefined && obj.matrix === undefined
        && obj.position === undefined && obj.translation === undefined && obj.rotation === undefined && obj.quaternion === undefined) {
      const p = t.pos ?? [0, 0, 0], rt = t.rot ?? [0, 0, 0], sc = t.scale ?? 1;
      obj.transform = {
        pos: [p[0], p[1], p[2]],
        rot: [rt[0], rt[1], rt[2]],
        scale: typeof sc === 'number' ? [sc, sc, sc] : [sc[0], sc[1], sc[2]],
      };
      r._tPos = obj.transform.pos;
      r._posOwned = true;
      r._fastTrs = true;
    } else {
      moveRecord(r, obj.transform ?? obj);
    }
    list.push(obj);
    if (!this.added(r)) this.listsDirty = true;
    return true;
  }

  remove(r) {
    this.records.remove(r);
    r.mesh.users--; r.material.users--;
    const fast = this.removed(r);
    subs(r, (s) => { s.material.users--; this.freeMaterial(s.material); });
    if (r.skin) this.useSkin(r, null);
    this.freeMesh(r.mesh); this.freeMaterial(r.material);
    if (!fast || r.subRecords) this.listsDirty = true;
    if (r.layerMask !== 1) this.pickLayerMasksVersion++;
    if (r.castShadow) { this.boundsDirty = true; this.shadowVersion++; }
  }

  // The sun and bounds consumers still observe every revision. Remember
  // the newest transform on each layer so separately cached lamp faces
  // can skip unrelated moves, even across multiple frames or captures.
  movedCaster(mask) {
    if (this._transformVersion !== this.shadowVersion) this._globalShadowVersion = this.shadowVersion;
    this._transformVersion = ++this.shadowVersion;
    for (let bits = mask >>> 0; bits; bits &= bits - 1) {
      this._movedLayers[31 - Math.clz32(bits & -bits)] = this.shadowVersion;
    }
  }

  // Any other edit increments shadowVersion directly. A gap either here
  // or before a subsequent move invalidates all older lamp projections.
  unchangedCasterLayers(version, mask) {
    if (this._transformVersion !== this.shadowVersion || version < this._globalShadowVersion || version > this.shadowVersion) return false;
    for (let bits = mask >>> 0; bits; bits &= bits - 1) {
      if (this._movedLayers[31 - Math.clz32(bits & -bits)] > version) return false;
    }
    return true;
  }

  growShadowBox(x0, y0, z0, x1, y1, z1, mask = 0xffffffff) {
    this.movedCaster(mask);
    if (this.boundsDirty) return;
    const box = this.box;
    if (!box || this.records.size < 64) { this.boundsDirty = true; return; }
    const lo = box.lo, hi = box.hi;
    if (x0 < lo[0]) lo[0] = x0 - 0.5; if (y0 < lo[1]) lo[1] = y0 - 0.5; if (z0 < lo[2]) lo[2] = z0 - 0.5;
    if (x1 > hi[0]) hi[0] = x1 + 0.5; if (y1 > hi[1]) hi[1] = y1 + 0.5; if (z1 > hi[2]) hi[2] = z1 + 0.5;
  }

  move(r, tm) {
    if (!tm || typeof tm !== 'object') return refuse(`The transform of "${r.id}" needs { pos, rot, quat, scale } or 16 numbers.`);
    if (moveRecordFast(r, tm)) {
      subs(r, (s) => { s.center = r.center; s.radius = r.radius; this.movedFast(s); });
      this.movedFast(r);
      if (r.visible && r.castShadow) { const c = r.center, q = r.radius; this.growShadowBox(c[0] - q, c[1] - q, c[2] - q, c[0] + q, c[1] + q, c[2] + q, r.layerMask); }
      return true;
    }
    const was = r.mirrored;
    try { moveRecord(r, tm); } catch (e) { return refuse(`${e.message} The object was not moved.`); }
    subs(r, (s) => { s.mirrored = r.mirrored; s.center = r.center; s.radius = r.radius; this.moved(s, r.mirrored !== was); });
    this.moved(r, r.mirrored !== was);
    if (r.visible && r.castShadow) { this.boundsDirty = true; this.movedCaster(r.layerMask); }
    return true;
  }

  /** Fast numeric position-only update (`updateTransformXYZ` / `updatePositions`). */
  movePosOnly(r, x, y, z) {
    if (!moveRecordPosOnly(r, x, y, z)) return refuse(`The transform of "${r.id}" needs finite [x, y, z] numbers.`);
    subs(r, (s) => { s.center = r.center; s.radius = r.radius; this.movedFast(s); });
    this.movedFast(r);
    if (r.visible && r.castShadow) { const c = r.center, q = r.radius; this.growShadowBox(c[0] - q, c[1] - q, c[2] - q, c[0] + q, c[1] + q, c[2] + q, r.layerMask); }
    return true;
  }

  show(r, visible) {
    if (r.visible === visible) return;
    r.visible = r.obj.visible = visible;
    let fast = true;
    if (r.subRecords) {
      for (const s of r.subRecords) {
        s.visible = visible;
        fast = this.visibilityChanged(s, visible) && fast;
      }
    } else {
      fast = this.visibilityChanged(r, visible);
    }
    if (!fast) this.listsDirty = true;
    if (r.castShadow) { this.boundsDirty = true; this.shadowVersion++; }
  }

  setRenderOrder(r, o) {
    const v = Number.isFinite(o) ? o : 0;
    if (r.renderOrder === v) return true;
    r.renderOrder = r.obj.renderOrder = v;
    if (v) this.hasRenderOrder = true;
    subs(r, (s) => { s.renderOrder = v; s.group = null; });
    r.group = null; this.listsDirty = true; return true;
  }

  setLayerMask(r, m) {
    const v = (m ?? 1) >>> 0;
    if (r.layerMask === v) return true;
    r.layerMask = r.obj.layerMask = v;
    if (r.castShadow) this.shadowVersion++;
    if (v !== 1) this.hasCustomLayers = true;
    this.pickLayerMasksVersion++;
    subs(r, (s) => { s.layerMask = v; s.group = null; });
    r.group = null; this.listsDirty = true; return true;
  }

  showScatter(s, visible) {
    const hidden = !visible;
    if (Boolean(s.hidden) === hidden) return;
    s.hidden = hidden;
    s.obj.visible = visible;
    s.visible = hidden ? 0 : s.count;
    this.scatterVersion++;
    if (s.castShadow) { this.boundsDirty = true; this.shadowVersion++; }
  }

  /** A mesh that is set again is read again: its arrays may have changed. Uses in-place GPU upload when vertex/index counts match. */
  setMesh(r, source) {
    if (this.updateGeometryInPlace(r, source)) {
      if (r.castShadow) { this.boundsDirty = true; this.shadowVersion++; }
      return;
    }
    const old = r.mesh, again = old.source === source;
    if (again) { this.closeGeometry(old); this.openGeometry(old); }
    else {
      r.mesh = this.meshOf(source); r.mesh.users++; old.users--; this.freeMesh(old);
      r.obj.mesh = source; r.topology = r.obj.topology ?? source.topology ?? 'triangle-list';
    }
    for (const x of again ? this.records : [r]) if (x.mesh === r.mesh) {
      this.deform(x); placeRecord(x); this.remeshed(x);
      subs(x, (s) => { s.mesh = x.mesh; s.sliceMesh = null; s.center = x.center; s.radius = x.radius; });
    }
    if (again) for (const s of this.scatter) if (s.mesh === old) this.rescattered(s);
    this.listsDirty = true;
    if (r.castShadow || (again && this.scatter.some((s) => s.mesh === old && s.castShadow))) { this.boundsDirty = true; this.shadowVersion++; }
  }

  setMorph(r, weights) {
    if (!r.mesh.targets.length && !r.mesh.source?.morphOffsets) return refuse(`Object "${r.id}" has no morph targets.`);
    if (!weights?.length || !Array.prototype.every.call(weights, Number.isFinite)) return refuse(`updateMorphWeights("${r.id}") needs a list of finite numbers, one for each morph target.`);
    const prev = r._lastMorph ?? r.obj.morphWeights ?? r.mesh.source.morphWeights;
    let changed = !prev || prev === weights || prev.length !== weights.length;
    if (!changed) for (let k = 0; k < weights.length; k++) if (prev[k] !== weights[k]) { changed = true; break; }
    if (!changed) return true;
    r.obj.morphWeights = Array.from(weights);
    r._lastMorph = Float32Array.from(weights);
    this.morphed(r);
    if (r.visible && r.castShadow) this.shadowVersion++;
    return true;
  }

  // --- scatter layers ---

  loadScatter(layers) {
    const made = [];
    for (const [i, ly] of layers.entries()) {
      if (!ly) continue;
      const raw = ly.records, label = String(ly.id ?? ly.name ?? `scatter_${i}`), n = Math.floor((raw?.byteLength ?? 0) / COMPACT_SCATTER_BYTES);
      if (!ly.mesh?.positions?.length || !raw?.byteLength) { if (ly.count !== 0) refuse(`Scatter layer "${label}" needs a mesh and the records from packCompactScatter(); it is not drawn.`); continue; }
      const words = new Uint32Array(recordBytes(raw, n * COMPACT_SCATTER_BYTES)), f = new Float32Array(words.buffer), what = `Scatter layer "${label}"`;
      const mesh = this.meshOf(ly.mesh), material = this.materialOrPlain(ly, what);
      mesh.users++;
      const hidden = ly.visible === false;
      const s = {
        id: label, name: String(ly.name ?? label), obj: ly, isScatter: true, count: n, words, mesh, material, layer: null, hidden, visible: hidden ? 0 : n, castShadow: ly.castShadow !== false,
        renderOrder: Number.isFinite(ly.renderOrder) ? ly.renderOrder : 0, layerMask: ly.layerMask != null ? (ly.layerMask >>> 0) : 1,
        maxDistance: Number.isFinite(ly.maxDistance) && ly.maxDistance > 0 ? ly.maxDistance : 0,
        minDistance: Number.isFinite(ly.minDistance) && ly.minDistance > 0 ? ly.minDistance : 0,
        rangeFromOrigin: !!ly.rangeFromOrigin,
        leafLighting: !!ly.leafLighting,
        receiveSkyMap: ly.receiveSkyMap !== false,
        /** Where its copies stand, and the scale of the largest. */
        low: [Infinity, Infinity, Infinity], high: [-Infinity, -Infinity, -Infinity], size: 0,
        /** The materials its records name, by place in `scene.materials`. 0 is the layer's own. */
        named: new Map([[0, material]]), wears: null,
      };
      for (let k = 0; k < n; k++) {
        const index = words[k * 8 + 6] >>> 16;
        if (Math.abs(f[k * 8 + 3]) > s.size) s.size = Math.abs(f[k * 8 + 3]);
        if (!s.named.has(index)) s.named.set(index, this.materialOrPlain({ materialIndex: index }, what));
        for (let c = 0; c < 3; c++) { const p = f[k * 8 + c]; if (p < s.low[c]) s.low[c] = p; if (p > s.high[c]) s.high[c] = p; }
      }
      s.wears = new Set(s.named.values());
      for (const m of s.wears) m.users++;
      this.readLayer(s, ly, what);
      made.push(s);
    }
    return made;
  }

  /** Read the layers again, after the records of one changed. What both readings use stays loaded. */
  reloadScatter() {
    const old = this.scatter;
    this.scatter = this.loadScatter(this.scene.scatterLayers); this.listsDirty = true; this.boundsDirty = true; this.shadowVersion++;
    for (const s of old) {
      s.mesh.users--; this.freeMesh(s.mesh);
      for (const m of s.wears) { m.users--; this.freeMaterial(m); }
      this.closeScatter(s);
    }
    this.rescattered();
  }

  // --- answers ---

  /** What a pick id stands for, or null. */
  picked(id) {
    const r = this.records.byPick.get(id);
    if (r) {
      const base = r.parent ?? r;
      return { id: r.id, name: String(r.name), layer: r.layer ?? r.material.look.layer, objectIndex: this.records.objects.indexOf(base.obj), ...(r.parent ? { parentId: base.id, groupIndex: r.subIndex } : null) };
    }
    const [s, instanceIndex] = this.pickedScatter(id) ?? [];
    return s ? { id: s.id, name: s.name, layer: s.layer ?? s.material.look.layer, objectIndex: -1, isScatter: true, instanceIndex } : null;
  }

  /** The box around everything that casts a sun shadow: `{ lo, hi }`, infinite the wrong way round when nothing does. */
  shadowBox() {
    if (this.boundsDirty) {
      this.boundsDirty = false;
      let lo0 = Infinity, lo1 = Infinity, lo2 = Infinity, hi0 = -Infinity, hi1 = -Infinity, hi2 = -Infinity;
      for (const r of this.records.byId.values()) {
        if (!r.visible || !r.castShadow || (r.layer ?? r.material.look.layer) === 'water') continue;
        const c = r.center, q = r.radius;
        const x0 = c[0] - q, y0 = c[1] - q, z0 = c[2] - q, x1 = c[0] + q, y1 = c[1] + q, z1 = c[2] + q;
        if (x0 < lo0) lo0 = x0; if (y0 < lo1) lo1 = y0; if (z0 < lo2) lo2 = z0;
        if (x1 > hi0) hi0 = x1; if (y1 > hi1) hi1 = y1; if (z1 > hi2) hi2 = z1;
      }
      for (const s of this.scatter) if (s.castShadow && !s.hidden) {
        // Copies turn around their own origin, which can be far from the middle of the mesh.
        const { center, radius } = s.mesh.bounds, reach = (Math.hypot(...center) + radius) * s.size;
        if (s.low[0] - reach < lo0) lo0 = s.low[0] - reach; if (s.low[1] - reach < lo1) lo1 = s.low[1] - reach; if (s.low[2] - reach < lo2) lo2 = s.low[2] - reach;
        if (s.high[0] + reach > hi0) hi0 = s.high[0] + reach; if (s.high[1] + reach > hi1) hi1 = s.high[1] + reach; if (s.high[2] + reach > hi2) hi2 = s.high[2] + reach;
      }
      this.box = { lo: [lo0, lo1, lo2], hi: [hi0, hi1, hi2] };
    }
    return this.box;
  }

  get instanceCount() { return this.scatter.reduce((a, s) => a + s.count, this.records.size); }
}

/**
 * The calls every renderer has for a scene that is on screen. A renderer keeps its LiveScene in `_world` (null before init), its
 * lights in `_settings.lights`, how far the sun's shadows reached in `_shadowArea`, and the number of frames drawn in `_frame`.
 */
export class SceneEdits {
  constructor() {
    this.initialized = this.disposed = this.deviceLost = false;
    this._world = this._shadowArea = null;
    this._frame = 0; this._lightsDirty = true; this._lightsVersion = 1;
  }

  /** The record of an object by pick id, id or name, or undefined after a warning that names `call`. */
  _object(ref, call) {
    const all = this._world?.records, r = all?.find(ref);
    if (!r) refuse(all ? `Unknown object "${ref}" in ${call}.${typeof ref === 'number' ? ' A number is a pick id, not a position in the list.' : didYouMean(ref, [...all.byId.keys(), ...all.byName.keys()])}` : `${call} before init.`);
    return r;
  }

  /** Add a copy of `object` to the scene. False, with a warning that says why, when it cannot be added. */
  addObject(object) { return this._world ? this._world.add(object) : refuse('addObject before init.'); }
  removeObject(ref) {
    const w = this._world;
    if (w && typeof ref === 'string') {
      const r = w.records.byId.get(ref);
      if (r !== undefined) { w.remove(r); return true; }
    }
    const r = this._object(ref, 'removeObject');
    if (r) w.remove(r);
    return Boolean(r);
  }
  /** Move an object: 16 numbers, or any of `{ pos, rot, quat, scale, matrix }`. What is left out keeps its value. */
  updateTransform(ref, transform) {
    const w = this._world;
    if (w !== null && typeof ref === 'string') {
      const r = w.records.getById(ref);
      if (r !== undefined) return w.move(r, transform);
    }
    const r = this._object(ref, 'updateTransform');
    return r ? w.move(r, transform) : false;
  }
  /** Fast zero-allocation position-only transform update by numeric coordinates (P-01 / P-23). */
  updateTransformXYZ(ref, x, y, z) {
    const w = this._world;
    if (w !== null && typeof ref === 'string') {
      const r = w.records.getById(ref);
      if (r !== undefined) return w.movePosOnly(r, x, y, z);
    }
    const r = this._object(ref, 'updateTransformXYZ');
    return r ? w.movePosOnly(r, x, y, z) : false;
  }
  /** Batch zero-allocation position update: `ids[i]` -> `(xyz[i*3], xyz[i*3+1], xyz[i*3+2])`. */
  updatePositions(ids, xyz) {
    const w = this._world;
    if (!w || !ids || !xyz) return 0;
    if (w.movePosBatch) return w.movePosBatch(ids, xyz);
    const recs = w.records, n = Math.min(ids.length, Math.floor(xyz.length / 3));
    let moved = 0;
    for (let i = 0; i < n; i++) {
      const id = ids[i], r = typeof id === 'string' ? recs.getById(id) : this._object(id, 'updatePositions');
      if (r !== undefined && w.movePosOnly(r, xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2])) moved++;
    }
    return moved;
  }
  /** Move many objects: `[{ id, pos, rot, quat, scale, matrix }]`. Returns how many were moved. */
  updateTransforms(list) {
    const w = this._world, byId = w?.records.byId;
    let moved = 0;
    for (let i = 0; i < list.length; i++) {
      const t = list[i], id = t?.id;
      const r = byId && typeof id === 'string' ? (byId.get(id) ?? this._object(id, 'updateTransforms')) : this._object(id, 'updateTransforms');
      if (r && w.move(r, t)) moved++;
    }
    return moved;
  }
  setVisible(ref, visible) {
    const w = this._world;
    if (w) {
      if (typeof ref === 'string') {
        const r = w.records.byId.get(ref);
        if (r !== undefined) { w.show(r, Boolean(visible)); return true; }
      }
      const s = w.scatter.find((x) => (typeof ref === 'number' ? x.obj?.pickId === ref : x.id === ref || x.name === ref));
      if (s) { w.showScatter(s, Boolean(visible)); return true; }
    }
    const r = this._object(ref, 'setVisible');
    if (r) w.show(r, Boolean(visible));
    return Boolean(r);
  }
  setRenderOrder(ref, order) {
    const r = this._object(ref, 'setRenderOrder');
    return r ? this._world.setRenderOrder(r, order) : false;
  }
  setLayerMask(ref, mask) {
    const r = this._object(ref, 'setLayerMask');
    return r ? this._world.setLayerMask(r, mask) : false;
  }
  setMesh(ref, mesh) {
    const r = this._object(ref, 'setMesh');
    if (!r) return false;
    if (!mesh?.positions?.length) return refuse(`setMesh("${ref}") needs a mesh with positions.`);
    this._world.setMesh(r, mesh);
    return true;
  }
  updateMorphWeights(ref, weights) {
    const r = this._object(ref, 'updateMorphWeights');
    return r ? this._world.setMorph(r, weights) : false;
  }
  /** `ref`: a place in `scene.skins`, a skin's id or name, or the id of the object that wears it. */
  updateSkinMatrices(ref, matrices) { return this._world ? this._world.updateSkin(ref, matrices) : refuse('updateSkinMatrices before init.'); }

  /** `ref`: an object's id, which changes the material of that object alone, or a material's id, name or index. */
  updateMaterial(ref, patch) { return this._edit(ref, patch, 'updateMaterial'); }
  setUniform(ref, name, value) { return this._edit(ref, { uniforms: typeof name === 'object' && name ? name : { [name]: value } }, 'setUniform'); }
  /** `setTexture(ref, source)` sets the colour map; `setTexture(ref, slot, source)` any map. A null source takes it away. */
  setTexture(ref, slot, source) {
    if (source === undefined) {
      if (TEXTURE_SLOTS.includes(slot)) return refuse(`setTexture("${ref}", "${slot}") needs a picture, or null to take the old one away.`);
      source = slot; slot = 'baseColorTexture';
    }
    if (!TEXTURE_SLOTS.includes(slot)) return refuse(`setTexture: unknown slot "${slot}" (valid: ${TEXTURE_SLOTS.join(', ')}).${didYouMean(slot, TEXTURE_SLOTS)}`);
    return this._edit(ref, { [slot]: source }, 'setTexture');
  }
  _edit(ref, patch, call) { return this._world ? this._world.updateMaterial(ref, patch, call) : refuse(`${call} before init.`); }

  get lightCount() { return this._settings.lights.length; }
  setLights(lights = []) {
    const list = Array.isArray(lights) ? lights : [];
    if (list.length > MAX_CLUSTER_LIGHTS) warnOnce(`The scene has ${list.length} lights; the first ${MAX_CLUSTER_LIGHTS} are used.`);
    this._settings.lights = list.slice(0, MAX_CLUSTER_LIGHTS); this._lightsDirty = true; this._lightsVersion++;
  }
  /** Change light `index`, or add one at the end of the list. */
  updateLight(index, patch) {
    const list = this._settings.lights;
    if (!Number.isInteger(index) || index < 0 || index > list.length || index >= MAX_CLUSTER_LIGHTS) return refuse(`updateLight(${index}): the scene has ${list.length} lights.`);
    list[index] = { ...list[index], ...patch }; this._lightsDirty = true; this._lightsVersion++;
    return true;
  }
  updateLights(a, b) { return typeof a === 'number' ? this.updateLight(a, b) : this.setLights(a); }

  /** Whether the sun's shadows reached this point in the last frame; null when there was no frame or no sun shadow. */
  isInShadowRange(point) { return this._shadowArea ? vec3.dist(point, this._shadowArea.center) <= this._shadowArea.radius : null; }

  /** Why no picture can be looked at now, or null. */
  _blocked() {
    return this.disposed ? 'the renderer is disposed' : this.deviceLost ? 'the graphics card is lost' : !this.initialized ? 'the renderer is not ready' : this._frame === 0 ? 'no frame was drawn yet' : null;
  }
  _pixel(x, y) { return [clamp(Math.floor(x) || 0, 0, this.width - 1), clamp(Math.floor(y) || 0, 0, this.height - 1)]; }
  /** What pickAt() answers where nothing was drawn. `reason` says why that means nothing: no picture was looked at. */
  _miss(x, y, reason = null) { return { hit: false, pickId: 0, objectId: null, id: null, name: null, layer: null, objectIndex: -1, x, y, ...(reason ? { reason } : {}) }; }
  /** And where something was. `found` is what the pick id stands for, null when nobody knows. */
  _hit(x, y, pickId, found) {
    const id = found?.id ?? null;
    return { hit: true, pickId, name: id, layer: null, objectIndex: -1, ...found, id, objectId: id, x, y };
  }
}
