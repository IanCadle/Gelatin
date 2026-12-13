// A loaded scene as the graphics card sees it: one record per object, the meshes, materials and skins they share (with
// counted users, freed at zero), the scatter layers, and the draw lists worked out from all of that. Loading a scene and
// adding to it use the same `insert`. An edit only changes records; `sync()` uploads the changes before the next draw.
import {
  VERTEX_STRIDE_FLOATS, VERTEX_STRIDE_BYTES, RENDER_INSTANCE_BYTES, COMPACT_SCATTER_BYTES, RENDER_LAYERS,
  clamp, computeBounds, normalizeMaterial, warnOnce,
} from '../core/index.mjs';
import { extractFieldUniforms } from './pbr-baker.mjs';
import { packUniforms, uniformProblem } from './field-uniforms.mjs';
import { packMaterialGpu, packMaterialExt } from './material-pack.mjs';
import { TEXTURE_SLOTS } from './material-textures.mjs';
import { MATERIAL_GPU_BYTES, SKIN_META_BYTES, CULL_UNIFORM_BYTES } from './shaders.mjs';
import { SceneRecords, RangeAllocator, Index, SCATTER_PICK_BASE, SCATTER_PICK_COUNT, hint, moveRecord, placeRecord, showTransform } from './scene-records.mjs';

const EXT_BYTES = 32, SKIN_VERTEX_BYTES = 24, SLOT = 256, INST = RENDER_INSTANCE_BYTES / 4;
const LINES = { 'line-list': 'pLine', 'line-strip': 'pLineStrip', 'point-list': 'pPoint' };
const SHORT = { opaque: 'O', cutout: 'C', blend: 'Tr', blendDS: 'TrDS' };

const warn = (text) => { warnOnce(text.replace('[Gelatin4] ', '')); return false; };

/** A GPU buffer with a copy in memory. Edits change the copy; `flush` uploads everything that changed at once. */
class Mirror {
  constructor(device, unit, usage, units) {
    this.device = device; this.unit = unit; this.usage = usage; this.buffer = null; this.lo = Infinity; this.hi = 0;
    this.resize(units);
  }
  resize(units) {
    const old = this.u32;
    this.units = units;
    this.u32 = new Uint32Array((units * this.unit) / 4); this.f32 = new Float32Array(this.u32.buffer);
    if (old) this.u32.set(old);
  }
  touch(at, n = 1) { if (at < this.lo) this.lo = at; if (at + n > this.hi) this.hi = at + n; }
  /** True when the buffer is a new one: bind groups that hold the old one are stale. */
  flush() {
    const fresh = this.buffer?.size !== this.u32.byteLength;
    if (fresh) {
      this.buffer?.destroy();
      this.buffer = this.device.createBuffer({ size: this.u32.byteLength, usage: this.usage });
      this.lo = 0; this.hi = this.units;
    }
    if (this.lo < this.hi) this.device.queue.writeBuffer(this.buffer, this.lo * this.unit, this.u32, (this.lo * this.unit) / 4, ((this.hi - this.lo) * this.unit) / 4);
    this.lo = Infinity; this.hi = 0;
    return fresh;
  }
  destroy() { this.buffer?.destroy(); this.buffer = null; }
}

/** How an object of render layer `layer` is drawn. `cut`: shadows and picking look at its alpha or at both sides. */
function classify(layer, look) {
  const twoSided = look.doubleSided, kind = layer === 'wboit' ? 'blend' : layer === 'opaque' && twoSided ? 'cutout' : layer;
  return { kind, twoSided, cut: kind === 'cutout' || twoSided || look.alphaCutoff > 0 };
}
const classKey = (look) => `${look.layer} ${look.doubleSided} ${look.alphaCutoff > 0}`;

/** The eight strongest morph targets of an object, as the skinned vertex shader reads them. Returns how many are active. */
function packMorph(weights, mesh, f32, u32, at) {
  const on = [];
  for (let t = 0; t < Math.min(weights?.length ?? 0, mesh.targets.length); t++) if (Math.abs(weights[t]) > 1e-5) on.push(t);
  if (on.length > 8) on.sort((a, b) => Math.abs(weights[b]) - Math.abs(weights[a]));
  u32.fill(0, at, at + SKIN_META_BYTES / 4);
  const n = Math.min(on.length, 8);
  for (let k = 0; k < n; k++) { f32[at + k] = weights[on[k]]; u32[at + 8 + k] = on[k]; }
  u32[at + 16] = n; u32[at + 17] = mesh.baseVertex; u32[at + 18] = mesh.vertices; u32[at + 19] = mesh.morphAt;
  return on.length;
}

/** Colour and second UV set of every vertex. A mesh without a second set uses its first. */
const EXTRA_BYTES = 12;
function packExtras(mesh, vc) {
  const out = new Float32Array(vc * 3), bytes = new Uint8Array(out.buffer), c = mesh.colors, uv = mesh.uvs1 ?? mesh.uvs, n = c?.length >= vc * 4 ? 4 : 3;
  for (let v = 0; v < vc; v++) {
    const o = v * EXTRA_BYTES;
    bytes[o] = bytes[o + 1] = bytes[o + 2] = bytes[o + 3] = 255;
    if (c?.length) for (let k = 0; k < n; k++) bytes[o + k] = clamp(Math.round((c[v * n + k] ?? 1) * 255), 0, 255);
    if (uv) { out[v * 3 + 1] = uv[v * 2]; out[v * 3 + 2] = uv[v * 2 + 1]; }
  }
  return out;
}

/** A copy of packed scatter records, given as a buffer or as a view on one. */
const recordBytes = (raw, bytes = raw.byteLength) => (ArrayBuffer.isView(raw) ? raw.buffer : raw).slice(raw.byteOffset ?? 0, (raw.byteOffset ?? 0) + bytes);
const scatterBuffers = (s) => [s.records, s.visibleIndices, s.drawReset, s.draw, s.readback, s.cull];
const jointsOf = (skin) => (ArrayBuffer.isView(skin) ? skin : skin.jointMatrices);

export class GpuScene {
  /**
   * `fieldPipes(fieldGraph, mode, label)` describes the pipelines of a defineMaterial() shader, or returns null when it is broken;
   * `startPipes(names)` starts building the pipelines a new draw needs.
   */
  constructor(scene, { device, layouts, baker, textures, fieldPipes, startPipes }) {
    this.scene = scene; this.device = device; this.layouts = layouts; this.baker = baker;
    this.textures = textures; this.fieldPipes = fieldPipes; this.startPipes = startPipes;
    const { VERTEX, INDEX, STORAGE, UNIFORM, COPY_DST, COPY_SRC } = GPUBufferUsage;
    this.vertexUsage = VERTEX | COPY_DST | COPY_SRC; this.indexUsage = INDEX | COPY_DST | COPY_SRC; this.storageUsage = STORAGE | COPY_DST | COPY_SRC;
    const list = (scene.objects ??= []), scatter = scene.scatterLayers ?? [];

    this.meshes = new Map(); this.meshId = 0;
    let v = 0, n = 0;
    for (const m of new Set([...list, ...scatter].map((o) => o?.mesh))) if (m?.positions) { v += m.positions.length / 3; n += m.indices?.length ?? m.positions.length / 3; }
    this.verts = new RangeAllocator(Math.max(4096, Math.ceil(v * 1.5) + 1024));
    this.indices = new RangeAllocator(Math.max(16384, Math.ceil(n * 1.5) + 4096));
    this.morphs = new RangeAllocator(0);
    this.vertexBuffer = this.makeBuffer(this.verts.size * VERTEX_STRIDE_BYTES, this.vertexUsage);
    this.extraBuffer = this.makeBuffer(this.verts.size * EXTRA_BYTES, this.vertexUsage);
    this.indexBuffer = this.makeBuffer(this.indices.size * 4, this.indexUsage);
    this.skinBuffer = this.morphBuffer = null;
    // Thousands of small uploads are slow: while loading, geometry is gathered here and sent once.
    this.staging = new Map([[this.vertexBuffer, Math.ceil(v) * VERTEX_STRIDE_BYTES], [this.extraBuffer, Math.ceil(v) * EXTRA_BYTES], [this.indexBuffer, Math.ceil(n) * 4]].map(([b, size]) => [b, new Uint8Array(size)]));

    const room = Math.max(8, (scene.materials?.length ?? 0) * 2);
    this.bySource = new Map(); this.materialIds = new Index(); this.materialNames = new Index(); this.declared = [];
    this.materialSlots = new RangeAllocator(room);
    this.materials = new Mirror(device, MATERIAL_GPU_BYTES, this.storageUsage, room); this.materialExt = new Mirror(device, EXT_BYTES, this.storageUsage, room);
    this.noMaterial = {};

    this.skins = new Map(); this.jointSlots = new RangeAllocator(16); this.joints = new Mirror(device, SLOT, this.storageUsage, 16);
    this.morphSlots = new RangeAllocator(8); this.morphMeta = new Mirror(device, SLOT, UNIFORM | COPY_DST, 8);
    this.restSkin = { jointCount: 64 };

    this.records = new SceneRecords(list);
    this.instances = new Mirror(device, RENDER_INSTANCE_BYTES, this.storageUsage, Math.ceil(list.length * 1.5) + 32);
    this.groups = new Map(); this.skinned = []; this.lists = null; this.triangles = 0; this.box = null;
    this.listsDirty = this.texturesDirty = this.boundsDirty = true; this.skinGroupsStale = false;
    /** Shaders and pictures still on their way. A load waits for them; live edits do not. */
    this.waits = new Set();

    this.declareMaterials();
    for (let i = 0; i < list.length; i++) this.load(list, i);
    this.scatter = this.loadScatter(scatter);
    for (const [buffer, bytes] of this.staging) if (bytes.length) device.queue.writeBuffer(buffer, 0, bytes);
    this.staging = null;
  }

  makeBuffer(size, usage, data) {
    const b = this.device.createBuffer({ size: Math.max(4, Math.ceil(size / 4) * 4), usage });
    if (data) this.device.queue.writeBuffer(b, 0, data);
    return b;
  }

  put(buffer, at, data) {
    const s = this.staging?.get(buffer);
    if (s && at + data.byteLength <= s.length) s.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), at);
    else if (data.byteLength) this.device.queue.writeBuffer(buffer, at, data);
  }

  /** A larger buffer with the same content. */
  grown(old, size, usage) {
    const b = this.makeBuffer(size, usage);
    if (old) {
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(old, 0, b, 0, old.size);
      this.device.queue.submit([enc.finish()]);
      old.destroy();
    }
    return b;
  }

  /** Room for `n` units; `grow(size)` makes the buffers behind `ranges` larger when there is none. */
  reserve(ranges, n, grow) {
    let at = ranges.alloc(n);
    if (at < 0) { const size = Math.max(ranges.size * 2, ranges.size + n); grow(size); ranges.grow(size); at = ranges.alloc(n); }
    return at;
  }

  // --- meshes ---

  meshOf(source) {
    let e = this.meshes.get(source);
    if (!e) {
      e = { id: ++this.meshId, source, users: 0, baseVertex: 0, vertices: 0, firstIndex: 0, count: 0, morphAt: 0, targets: [], deforms: false, bounds: null };
      this.upload(e); this.meshes.set(source, e);
    }
    return e;
  }

  upload(e) {
    const m = e.source, pos = m.positions, nrm = m.normals, uv = m.uvs, attr = m.attributes, ix = m.indices;
    const vc = e.vertices = m.vertexCount ?? Math.floor(pos.length / 3), ic = e.count = m.indexCount ?? ix?.length ?? vc;
    e.baseVertex = this.reserve(this.verts, vc, (size) => {
      this.vertexBuffer = this.grown(this.vertexBuffer, size * VERTEX_STRIDE_BYTES, this.vertexUsage);
      this.extraBuffer = this.grown(this.extraBuffer, size * EXTRA_BYTES, this.vertexUsage);
      if (this.skinBuffer) this.skinBuffer = this.grown(this.skinBuffer, size * SKIN_VERTEX_BYTES, this.vertexUsage);
    });
    e.firstIndex = this.reserve(this.indices, ic, (size) => { this.indexBuffer = this.grown(this.indexBuffer, size * 4, this.indexUsage); });
    const data = new Float32Array(vc * VERTEX_STRIDE_FLOATS);
    for (let v = 0; v < vc; v++) {
      const d = v * VERTEX_STRIDE_FLOATS, p = v * 3, t = v * 2, a = v * 4;
      data[d] = pos[p]; data[d + 1] = pos[p + 1]; data[d + 2] = pos[p + 2];
      if (nrm) { data[d + 3] = nrm[p]; data[d + 4] = nrm[p + 1]; data[d + 5] = nrm[p + 2]; } else data[d + 4] = 1;
      if (uv) { data[d + 6] = uv[t]; data[d + 7] = uv[t + 1]; }
      if (attr) { data[d + 8] = attr[a]; data[d + 9] = attr[a + 1]; data[d + 10] = attr[a + 2]; data[d + 11] = attr[a + 3]; } else data[d + 9] = data[d + 11] = 1;
    }
    this.put(this.vertexBuffer, e.baseVertex * VERTEX_STRIDE_BYTES, data);
    this.put(this.extraBuffer, e.baseVertex * EXTRA_BYTES, packExtras(m, vc));
    this.put(this.indexBuffer, e.firstIndex * 4, ix instanceof Uint32Array ? ix.subarray(0, ic) : Uint32Array.from({ length: ic }, (_, i) => (ix ? ix[i] : i)));
    const b = computeBounds(pos);
    e.bounds = { center: b.center, half: b.size.map((s) => s / 2), radius: b.radius };
    e.targets = m.morphTargets ?? m.targets ?? [];
    e.deforms = Boolean(m.joints || e.targets.length);
    if (e.deforms) this.uploadSkin(e);
  }

  uploadSkin(e) {
    const { joints: j, weights: w } = e.source, vc = e.vertices;
    this.skinBuffer ??= this.makeBuffer(this.verts.size * SKIN_VERTEX_BYTES, this.vertexUsage);
    const f32 = new Float32Array(vc * 6), u16 = new Uint16Array(f32.buffer);
    if (j) for (let v = 0; v < vc; v++) for (let k = 0; k < 4; k++) { u16[v * 12 + k] = j[v * 4 + k] ?? 0; f32[v * 6 + 2 + k] = w ? (w[v * 4 + k] ?? 0) : Number(k === 0); }
    this.put(this.skinBuffer, e.baseVertex * SKIN_VERTEX_BYTES, f32);
    if (!e.targets.length) return;
    e.morphAt = this.reserve(this.morphs, e.targets.length * vc * 2, (size) => { this.morphBuffer = this.grown(this.morphBuffer, size * 16, this.storageUsage); this.skinGroupsStale = true; });
    const d = new Float32Array(e.targets.length * vc * 8);
    e.targets.forEach((t, k) => {
      const dp = t?.positions ?? t?.positionDeltas ?? t, dn = t?.normals ?? t?.normalDeltas;
      for (let v = 0; v < vc; v++) for (let c = 0; c < 3; c++) { const o = (k * vc + v) * 8 + c; d[o] = dp?.[v * 3 + c] ?? 0; d[o + 4] = dn?.[v * 3 + c] ?? 0; }
    });
    this.put(this.morphBuffer, e.morphAt * 16, d);
  }

  releaseGeometry(e) {
    this.verts.release(e.baseVertex, e.vertices); this.indices.release(e.firstIndex, e.count);
    this.morphs.release(e.morphAt, e.targets.length * e.vertices * 2);
  }
  freeMesh(e) { if (e.users <= 0) { this.releaseGeometry(e); this.meshes.delete(e.source); } }

  // --- materials ---

  /** Materials the scene lists itself stay loaded even when no object uses them. Picks up ones added to the list later. */
  declareMaterials() {
    const mats = this.scene.materials ?? [];
    for (let i = this.declared.length; i < mats.length; i++) {
      const m = this.materialOf(mats[i] ??= {});
      m.users++; m.declared = true; this.declared.push(m);
    }
  }
  materialAt(i) {
    this.declareMaterials();
    const m = this.declared[i];
    if (!m || this.bySource.get(m.source) === m) return m;
    // An object's own copy was freed with the object, but the list still names it.
    const again = this.declared[i] = this.materialOf(m.source);
    again.users++; again.declared = true;
    return again;
  }
  /** By its place in `scene.materials` (a number), or by id and then name. */
  findMaterial(ref) {
    if (typeof ref === 'number') return this.materialAt(ref);
    this.declareMaterials();
    const known = this.materialIds.get(String(ref)) ?? this.materialNames.get(String(ref));
    return known ?? this.materialAt(this.declared.findIndex((m) => m.id === ref || m.name === ref));
  }
  knownMaterials() { return [...this.materialIds.keys(), ...this.materialNames.keys()]; }

  materialOf(source) {
    let m = this.bySource.get(source);
    if (m) return m;
    const slot = this.reserve(this.materialSlots, 1, (size) => { this.materials.resize(size); this.materialExt.resize(size); });
    const look = normalizeMaterial(source);
    m = { slot, source, look, id: look.id, name: look.name, label: String(look.id ?? look.name ?? `mat_${slot}`), users: 0, declared: false, textures: null, oldTextures: null, images: null, fields: [], values: {}, uniforms: null, uniformGroup: null };
    this.bySource.set(source, m);
    if (m.id !== null) this.materialIds.add(String(m.id), m);
    if (m.name !== null) this.materialNames.add(String(m.name), m);
    this.readTextures(m); this.readFields(m); this.writeMaterial(m);
    return m;
  }

  /** The material an object or scatter layer asks for, or text saying why there is none. */
  materialFor(o) {
    const ref = o.material, at = o.materialIndex, listed = typeof at === 'number' ? this.materialAt(at) : undefined;
    if (ref && typeof ref === 'object') {
      // An index belongs to the scene the object came from. Trust it only when it leads to the same material.
      const same = listed && (listed.source === ref || Object.keys(ref).every((k) => ref[k] === listed.source[k]));
      return same ? listed : this.materialOf(ref);
    }
    if (listed) return listed;
    const want = typeof ref === 'string' ? ref : at ?? ref, m = want == null ? this.materialAt(0) : this.findMaterial(want);
    if (m) return m;
    if (want == null || (want === 0 && !this.declared.length)) return this.materialOf(this.noMaterial);
    return typeof want === 'number' ? `there is no material ${want} (the scene has ${this.declared.length}).` : `unknown material "${want}".${hint(want, this.knownMaterials())}`;
  }
  /** The same, for a load: a wrong reference is reported and the plain material used. */
  materialOrPlain(o, what) {
    const m = this.materialFor(o);
    if (typeof m !== 'string') return m;
    warn(`${what}: ${m} It is drawn with the default material.`);
    return this.materialOf(this.noMaterial);
  }

  writeMaterial(m) {
    packMaterialGpu(m.look, this.materials.f32, (m.slot * MATERIAL_GPU_BYTES) / 4, { images: m.images, customLayerMap: this.baker.customLayerMap });
    packMaterialExt(m.look, this.materialExt.f32, (m.slot * EXT_BYTES) / 4);
    this.materials.touch(m.slot); this.materialExt.touch(m.slot);
  }
  readTextures(m, again) {
    const before = m.textures;
    this.textures.attach(m, this.scene, again);
    if (before || m.textures || m.look.texture !== null) this.texturesDirty = true;
  }

  readFields(m) {
    const { fieldGraph: graph, uniforms: given } = m.look;
    m.uniforms?.destroy(); m.uniforms = m.uniformGroup = null;
    m.fields = graph?.wgsl ? extractFieldUniforms(graph) : []; m.values = {};
    if (!m.fields.length) return;
    for (const [k, v] of Object.entries(Array.isArray(given) ? {} : given ?? {})) {
      const bad = uniformProblem(m.fields, { [k]: v });
      if (bad) warn(`Material "${m.label}": ${bad} The default is used.`); else m.values[k] = v;
    }
    const data = packUniforms(m.fields, m.values);
    m.uniforms = this.makeBuffer(data.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data);
    m.uniformGroup = this.device.createBindGroup({ layout: this.layouts.fUni, entries: [{ binding: 0, resource: { buffer: m.uniforms } }] });
  }

  freeMaterial(m) {
    if (m.users > 0) return;
    this.bySource.delete(m.source);
    if (m.id !== null) this.materialIds.delete(String(m.id), m);
    if (m.name !== null) this.materialNames.delete(String(m.name), m);
    if (m.textures || m.oldTextures) { this.textures.detach(m); this.texturesDirty = true; }
    m.uniforms?.destroy();
    this.materialSlots.release(m.slot, 1);
  }

  /** A frozen description cannot take an edit, so the scene gets a copy of its own. */
  thaw(m) {
    const old = m.source, mats = this.scene.materials ?? [];
    if (!Object.isFrozen(old)) return;
    m.source = { ...old };
    this.bySource.delete(old); this.bySource.set(m.source, m);
    mats.forEach((x, i) => { if (x === old) mats[i] = m.source; });
    for (const o of [...this.records].map((r) => r.obj).concat(this.scatter.map((s) => s.obj))) if (o.material === old) o.material = m.source;
  }

  /** Give an object or a scatter layer a copy of the material it shares. The copy joins `scene.materials`. */
  ownMaterial(x) {
    this.declareMaterials();
    const { material: shared, obj } = x, list = (this.scene.materials ??= []), from = obj.materialIndex, wanted = `${shared.id ?? 'material'}/${x.id}`;
    let id = wanted;
    for (let n = 2; this.materialIds.has(id) || list.some((m) => m.id === id); n++) id = `${wanted}_${n}`;
    const own = this.materialOf({ ...shared.source, id }), index = list.push(own.source) - 1;
    this.declared.push(own);
    obj.material = own.source; obj.materialIndex = index;
    if (x.words === undefined) {
      own.users++; shared.users--; x.material = own; x.group = null; this.listsDirty = true;
      if (x.slot >= 0) this.writeInstance(x);
    } else {
      // Scatter records name their material in the top half of the seventh word.
      const words = new Uint32Array(recordBytes(obj.records));
      for (let k = 6; k < words.length; k += 8) if (words[k] >>> 16 === from) words[k] = (words[k] & 0xffff) | (index << 16);
      obj.records = words.buffer;
      const old = this.scatter;
      this.scatter = this.loadScatter(this.scene.scatterLayers); this.listsDirty = true;
      for (const s of old) { s.mesh.users--; s.material.users--; for (const b of scatterBuffers(s)) b.destroy(); }
    }
    this.freeMaterial(shared);
    return own;
  }

  /**
   * The same rule as editMaterial() in core, worked out from the records because that one looks through the whole scene on every
   * call. `ref`: an object's or scatter layer's id, which changes the material of that one alone, or a material's id, name or
   * place in `scene.materials`.
   */
  updateMaterial(ref, patch, call = 'updateMaterial') {
    const x = typeof ref === 'string' ? this.records.byId.get(ref) ?? this.scatter.find((s) => s.id === ref) : undefined, found = x ? x.material : this.findMaterial(ref);
    if (!found) return warn(`Unknown material or object "${ref}" in ${call}.${hint(ref, [...this.knownMaterials(), ...this.records.byId.keys()])}`);
    if (!patch || typeof patch !== 'object') return warn(`${call}("${ref}") needs an object with the settings to change.`);
    const bad = patch.uniforms && !patch.fieldGraph && uniformProblem(found.fields, patch.uniforms);
    if (bad) return warn(`${call}, material "${found.label}": ${bad} Nothing was changed.`);
    const wearers = found.users - Number(found.declared), m = x && wearers > 1 ? this.ownMaterial(x) : found, before = m.look;
    this.thaw(m);
    const { id: _, uniforms, ...rest } = patch;
    Object.assign(m.source, rest);
    if (uniforms) m.source.uniforms = { ...m.source.uniforms, ...uniforms };
    m.look = normalizeMaterial(m.source);
    if (m.look.name !== m.name) {
      if (m.name !== null) this.materialNames.delete(String(m.name), m);
      m.name = m.look.name;
      if (m.name !== null) this.materialNames.add(String(m.name), m);
    }
    if (m.look.layer !== before.layer) for (const y of [...this.records, ...this.scatter]) if (y.material === m) this.followLayer(y, y.obj);
    const again = TEXTURE_SLOTS.some((k) => rest[k] && typeof rest[k] === 'object');
    if (again || TEXTURE_SLOTS.some((k) => m.look[k] !== before[k]) || m.look.texture !== before.texture) this.readTextures(m, again);
    if (m.look.fieldGraph !== before.fieldGraph) this.readFields(m);
    else if (uniforms) { m.values = { ...m.values, ...uniforms }; this.device.queue.writeBuffer(m.uniforms, 0, packUniforms(m.fields, m.values)); }
    if (m.look.fieldGraph !== before.fieldGraph || classKey(m.look) !== classKey(before)) this.regroup((y) => y.material === m);
    this.writeMaterial(m);
    return true;
  }

  /** An object drawn in its material's own layer follows the material when that changes. `layer` is null for those. */
  followLayer(x, obj) {
    if (x.layer === null) { if (obj.layer != null) obj.layer = x.material.look.layer; } else if (x.layer === x.material.look.layer) x.layer = null;
  }
  readLayer(x, obj, what) {
    const known = RENDER_LAYERS.includes(obj.layer);
    if (obj.layer != null && !known) warn(`${what} has the unknown layer "${obj.layer}" and follows its material (valid: ${RENDER_LAYERS.join(', ')}).${hint(obj.layer, RENDER_LAYERS)}`);
    x.layer = known && obj.layer !== x.material.look.layer ? obj.layer : null;
  }

  // --- skins ---

  skinFor(o, mesh) {
    const list = this.scene.skins ?? [], ref = o.skin;
    if (ref && typeof ref === 'object') return ref;
    if (!mesh.source.joints) return this.restSkin;
    const want = o.skinIndex ?? ref, skin = typeof want === 'string' ? list.find((s) => s?.id === want || s?.name === want) : list[want ?? 0];
    if (!skin && want != null) warn(`Object "${o.id}" uses skin "${want}", which the scene does not have; it keeps its rest pose.`);
    return skin ?? this.restSkin;
  }

  skinOf(source) {
    let s = this.skins.get(source);
    if (s) return s;
    const pose = jointsOf(source), joints = Math.max(1, source.jointCount ?? source.joints?.length ?? (pose ? Math.floor(pose.length / 16) : 64));
    const units = Math.ceil((joints * 64) / SLOT), at = this.reserve(this.jointSlots, units, (size) => this.joints.resize(size));
    const f = this.joints.f32, o = (at * SLOT) / 4;
    f.fill(0, o, o + joints * 16);
    for (let j = 0; j < joints; j++) f[o + j * 16] = f[o + j * 16 + 5] = f[o + j * 16 + 10] = f[o + j * 16 + 15] = 1;
    for (let k = 0; k < Math.min(pose?.length ?? 0, joints * 16); k++) f[o + k] = pose[k];
    this.joints.touch(at, units);
    s = { source, users: 0, at, units, joints };
    this.skins.set(source, s);
    return s;
  }

  useSkin(r, source) {
    const old = r.skin;
    r.skin = source && this.skinOf(source); r.skinGroup = null;
    if (r.skin) r.skin.users++;
    if (old && --old.users <= 0) { this.jointSlots.release(old.at, old.units); this.skins.delete(old.source); }
  }

  /** Give the record what a skinned or morphed mesh needs, or take it away. */
  deform(r) {
    if (!r.mesh.deforms) {
      if (r.morphSlot >= 0) this.morphSlots.release(r.morphSlot, 1);
      r.morphSlot = -1; this.useSkin(r, null);
      return;
    }
    if (r.morphSlot < 0) r.morphSlot = this.reserve(this.morphSlots, 1, (size) => this.morphMeta.resize(size));
    this.useSkin(r, this.skinFor(r.obj, r.mesh));
    this.writeMorph(r);
  }

  writeMorph(r) {
    const weights = r.obj.morphWeights ?? r.mesh.source.morphWeights;
    if (packMorph(weights, r.mesh, this.morphMeta.f32, this.morphMeta.u32, (r.morphSlot * SLOT) / 4) > 8 && !this.saidMorph) {
      this.saidMorph = true; warn(`"${r.id}" has more than 8 morph targets active at once; the 8 strongest are used.`);
    }
    this.morphMeta.touch(r.morphSlot);
  }

  /** `ref`: a place in `scene.skins`, a skin's id or name, or the id of the object that wears it. */
  updateSkin(ref, pose) {
    if (!pose?.length || pose.length % 16) return warn(`updateSkinMatrices("${ref}") needs 16 numbers per joint.`);
    const list = this.scene.skins ?? [], r = typeof ref === 'string' ? this.records.find(ref) : undefined;
    let source = typeof ref === 'number' ? list[ref] : list.find((s) => s && (String(s.id) === ref || String(s.name) === ref)) ?? r?.skin?.source;
    if (!source) {
      const names = [...list.flatMap((s) => [s?.id, s?.name]), ...[...this.records].map((x) => x.skin && x.id)].filter((x) => x != null);
      return warn(`Unknown skin or skinned object "${ref}" in updateSkinMatrices.${hint(ref, names)}`);
    }
    if (source === this.restSkin) { source = r.obj.skin = { jointCount: Math.max(64, pose.length / 16) }; this.useSkin(r, source); }
    const s = this.skins.get(source), kept = jointsOf(source);
    const room = s?.joints ?? source.jointCount ?? source.joints?.length ?? (kept ? kept.length / 16 : Infinity);
    if (pose.length > room * 16) return warn(`Skin "${ref}" has ${room} joints, got matrices for ${pose.length / 16}.`);
    // The scene keeps the pose, so an object added later, or a lost graphics device, starts from it.
    if (kept !== pose) { if (kept?.length >= pose.length) for (let k = 0; k < pose.length; k++) kept[k] = pose[k]; else source.jointMatrices = Float32Array.from(pose); }
    if (s) { this.joints.f32.set(pose, (s.at * SLOT) / 4); this.joints.touch(s.at, s.units); }
    return true;
  }

  // --- objects ---

  /** The one way an object gets into the scene, at load or live. Throws with the reason when it cannot. */
  insert(obj, id, material) {
    const mesh = this.meshOf(obj.mesh);
    let r;
    try { r = this.records.insert(obj, id, mesh); } catch (e) { this.freeMesh(mesh); this.freeMaterial(material); throw e; }
    mesh.users++; material.users++; r.material = material;
    if (obj.pickId !== r.pickId) obj.pickId = r.pickId;
    this.readLayer(r, obj, `Object "${id}"`);
    // The name of a material that came with another object means nothing once that object is gone.
    if (typeof obj.material === 'string' && !material.declared && material.source !== this.noMaterial) obj.material = material.source;
    if (mesh.deforms) this.deform(r);
    this.listsDirty = this.boundsDirty = true;
    return r;
  }

  load(list, i) {
    let obj = list[i];
    if (!obj) return;
    if (!obj.mesh?.positions?.length) { warn(`Object "${obj.id ?? i}" has no mesh with positions and is not drawn.`); return; }
    if (this.records.byObject.has(obj)) obj = list[i] = { ...obj };
    const wanted = obj.id !== undefined ? String(obj.id) : `obj_${i}`, id = this.records.freeId(wanted);
    if (id !== wanted) { warn(`Two objects have the id "${wanted}"; the second one is now "${id}".`); obj.id = id; }
    try { this.insert(obj, id, this.materialOrPlain(obj, `Object "${id}"`)); } catch (e) { warn(`${e.message} The object is not drawn.`); }
  }

  /** Add a copy of `given` to the scene. False when it cannot be added. */
  add(given) {
    const list = this.records.objects;
    if (!given?.mesh?.positions?.length) return warn(`add("${given?.id ?? ''}") needs a mesh with positions.`);
    const id = given.id != null ? String(given.id) : this.records.freeId(`obj_${list.length}`);
    if (this.records.byId.has(id)) return warn(`add("${id}"): the scene already has an object with this id. Remove it first, or use another id.`);
    const m = this.materialFor(given);
    if (typeof m === 'string') return warn(`add("${id}"): ${m}`);
    const obj = { ...given, id };
    let r;
    try { r = this.insert(obj, id, m); } catch (e) { return warn(`${e.message} The object was not added.`); }
    // The entry looks like one that createScene() makes.
    const at = this.declared.indexOf(m);
    Object.assign(obj, { name: r.name, pickId: r.pickId, material: m.source, materialIndex: at, layer: r.layer ?? m.look.layer });
    if (at < 0) delete obj.materialIndex;
    for (const k of ['pos', 'rot', 'quat', 'scale']) delete obj[k];
    showTransform(r);
    list.push(obj);
    return true;
  }

  remove(r) {
    this.records.remove(r);
    r.mesh.users--; r.material.users--;
    if (r.skin) this.useSkin(r, null);
    if (r.morphSlot >= 0) this.morphSlots.release(r.morphSlot, 1);
    this.freeMesh(r.mesh); this.freeMaterial(r.material);
    this.listsDirty = this.boundsDirty = true;
  }

  move(r, tm) {
    const was = r.mirrored;
    if (!tm || typeof tm !== 'object') return warn(`The transform of "${r.id}" needs { pos, rot, quat, scale } or 16 numbers.`);
    try { moveRecord(r, tm); } catch (e) { return warn(`${e.message} The object was not moved.`); }
    if (r.mirrored !== was) { r.group = null; this.listsDirty = true; }
    if (r.slot >= 0) { this.writeTransform(r); this.instances.touch(r.slot); }
    if (r.visible && r.castShadow) this.boundsDirty = true;
    return true;
  }

  show(r, visible) {
    if (r.visible === visible) return;
    r.visible = r.obj.visible = visible;
    this.listsDirty = this.boundsDirty = true;
  }

  setMesh(r, source) {
    const old = r.mesh, again = old.source === source;
    if (again) { this.releaseGeometry(old); this.upload(old); for (const s of this.scatter) if (s.mesh === old) this.writeScatterDraw(s); }
    else {
      r.mesh = this.meshOf(source); r.mesh.users++; old.users--; this.freeMesh(old);
      r.obj.mesh = source; r.topology = r.obj.topology ?? source.topology ?? 'triangle-list';
    }
    for (const x of again ? this.records : [r]) if (x.mesh === r.mesh) { this.deform(x); placeRecord(x); x.group = null; }
    this.listsDirty = this.boundsDirty = true;
  }

  setMorph(r, weights) {
    if (!r.mesh.targets.length) return warn(`Object "${r.id}" has no morph targets.`);
    if (!(weights?.length >= 0) || !Array.prototype.every.call(weights, Number.isFinite)) return warn(`updateMorphWeights("${r.id}") needs a list of finite numbers, one for each morph target.`);
    r.obj.morphWeights = Array.from(weights);
    this.writeMorph(r);
    return true;
  }

  writeTransform(r) {
    const f = this.instances.f32, o = r.slot * INST, m = r.matrix;
    f[o] = m[0]; f[o + 1] = m[4]; f[o + 2] = m[8]; f[o + 3] = m[12];
    f[o + 4] = m[1]; f[o + 5] = m[5]; f[o + 6] = m[9]; f[o + 7] = m[13];
    f[o + 8] = m[2]; f[o + 9] = m[6]; f[o + 10] = m[10]; f[o + 11] = m[14];
  }
  writeInstance(r) {
    const u = this.instances.u32, o = r.slot * INST;
    this.writeTransform(r);
    u[o + 12] = 0; u[o + 13] = r.material.slot; u[o + 14] = 1 | (r.castShadow ? 2 : 0) | (r.receiveShadow ? 4 : 0); u[o + 15] = r.pickId;
    this.instances.touch(r.slot);
  }

  // --- scatter layers ---

  loadScatter(layers) {
    const made = [];
    for (const [i, ly] of layers.entries()) {
      if (!ly || ly.visible === false) continue;
      const raw = ly.records, label = String(ly.id ?? ly.name ?? `scatter_${i}`), n = Math.floor((raw?.byteLength ?? 0) / COMPACT_SCATTER_BYTES);
      if (!ly.mesh?.positions?.length || !raw?.byteLength) { if (ly.count !== 0) warn(`Scatter layer "${label}" needs a mesh and the records from packCompactScatter(); it is not drawn.`); continue; }
      const words = new Uint32Array(recordBytes(raw, n * COMPACT_SCATTER_BYTES));
      const own = ly.material !== undefined || ly.materialIndex !== undefined ? this.materialOrPlain(ly, `Scatter layer "${label}"`) : null;
      const first = words[6] >>> 16, slots = new Map();
      const slotOf = (k) => { if (!slots.has(k)) slots.set(k, this.materialOrPlain({ materialIndex: k }, `Scatter layer "${label}"`).slot); return slots.get(k); };
      for (let k = 0; k < n; k++) {
        const o = k * 8 + 6, index = words[o] >>> 16;
        // Records without a material of their own take the layer's.
        words[o] = ((own && first === 0 && index === 0 ? own.slot : slotOf(index)) << 16) | (words[o] & 0xffff);
      }
      const mesh = this.meshOf(ly.mesh), material = own ?? this.materialOrPlain({ materialIndex: first }, `Scatter layer "${label}"`);
      mesh.users++; material.users++;
      const s = {
        id: label, name: String(ly.name ?? label), obj: ly, count: n, words, mesh, material, layer: null, visible: n, castShadow: ly.castShadow !== false,
        maxDistance: Number.isFinite(ly.maxDistance) && ly.maxDistance > 0 ? ly.maxDistance : 0,
      };
      this.readLayer(s, ly, `Scatter layer "${label}"`);
      made.push(s);
    }
    this.numberScatter(made);
    const { STORAGE, INDIRECT, UNIFORM, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
    const group = (layout, ...buffers) => this.device.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    for (const s of made) {
      const f = new Float32Array(s.words.buffer);
      s.low = [Infinity, Infinity, Infinity]; s.high = [-Infinity, -Infinity, -Infinity]; s.size = 0; // where copies stand, and the largest scale
      for (let k = 0; k < s.count; k++) {
        for (let c = 0; c < 3; c++) { const p = f[k * 8 + c]; if (p < s.low[c]) s.low[c] = p; if (p > s.high[c]) s.high[c] = p; }
        s.size = Math.max(s.size, Math.abs(f[k * 8 + 3]));
      }
      s.records = this.makeBuffer(s.words.byteLength, STORAGE | COPY_DST, s.words); s.visibleIndices = this.makeBuffer(s.count * 4, STORAGE);
      s.drawReset = this.makeBuffer(20, COPY_SRC | COPY_DST); s.draw = this.makeBuffer(20, INDIRECT | STORAGE | COPY_DST | COPY_SRC);
      s.readback = this.makeBuffer(20, MAP_READ | COPY_DST); s.cull = this.makeBuffer(CULL_UNIFORM_BYTES, UNIFORM | COPY_DST);
      s.cullGroup = group(this.layouts.cl, s.cull, s.records, s.visibleIndices, s.draw);
      s.drawGroup = group(this.layouts.sc, s.records, s.visibleIndices); s.shadowGroup = group(this.layouts.ss, s.records, s.cull);
      s.words = null;
      this.writeScatterDraw(s);
    }
    return made;
  }

  writeScatterDraw(s) {
    const draw = new Int32Array([s.mesh.count, 0, s.mesh.firstIndex, s.mesh.baseVertex, 0]);
    this.device.queue.writeBuffer(s.drawReset, 0, draw); this.device.queue.writeBuffer(s.draw, 0, draw);
  }

  /**
   * The pick shader writes `base + low 16 bits of the record + low 16 bits of its place`. Those record bits serve nothing
   * else, so each layer gets its own stretch of numbers. When they do not all fit, every record of a layer gives the
   * layer's number instead: the layer is still right and only the instance is unknown.
   */
  numberScatter(made) {
    let at = 0, fits = true;
    for (const s of [...made].sort((a, b) => a.count - b.count)) { s.pickAt = at; fits = at <= 0xffff; at += Math.min(s.count, 65536); }
    made.forEach((s, layer) => {
      s.exactPick = fits; if (!fits) s.pickAt = layer;
      for (let k = 0; k < s.count; k++) { const o = k * 8 + 6; s.words[o] = (s.words[o] & 0xffff0000) | ((fits ? s.pickAt : layer - k) & 0xffff); }
    });
  }

  /** What a pick id stands for, or null. */
  picked(id) {
    const r = this.records.byPick.get(id), n = id - SCATTER_PICK_BASE;
    if (r) return { id: r.id, name: String(r.name), layer: r.layer ?? r.material.look.layer, objectIndex: this.records.objects.indexOf(r.obj) };
    if (n < 0 || n >= SCATTER_PICK_COUNT) return null;
    const s = this.scatter.find((x) => (x.exactPick ? n >= x.pickAt && n < x.pickAt + Math.min(x.count, 65536) : n % 65536 === x.pickAt));
    return s ? { id: s.id, name: s.name, layer: s.layer ?? s.material.look.layer, objectIndex: -1, isScatter: true, instanceIndex: s.exactPick && s.count <= 65536 ? n - s.pickAt : null } : null;
  }

  // --- draw lists ---

  /** Look again at how these objects are drawn. Without a test: all of them, for example after a shader turned out broken. */
  regroup(test = () => true) {
    for (const r of this.records) if (test(r)) r.group = null;
    this.listsDirty = this.boundsDirty = true;
  }

  /** Objects that one instanced draw can cover share a group. Sorted and deforming ones have a group each. */
  groupOf(r) {
    if (r.group && !r.group.dead) return r.group;
    const { material: m, mesh } = r, { kind, twoSided, cut } = classify(r.layer ?? m.look.layer, m.look);
    const line = LINES[r.topology], sk = mesh.deforms && !line, cw = r.mirrored ? 'CW' : '', S = sk ? 'S' : '';
    const variant = kind === 'blend' ? (twoSided ? 'blendDS' : 'blend') : kind === 'cutout' ? 'cutout' : 'opaque';
    const g = { dead: false, single: sk, mesh, sk, list: 'main', pipe: `p${S}${SHORT[variant]}${cw}`, back: null, shadow: null, pick: `pk${S}${cut ? 'C' : cw}`, uniforms: null, records: [] };
    let key = g.pipe;
    if (m.look.fieldGraph?.wgsl && (line || kind === 'glass' || kind === 'water')) warn(`"${r.id}": ${line ? 'lines and points' : kind} cannot be drawn with a defineMaterial() shader; the plain settings of material "${m.label}" are used.`);
    if (line && (kind === 'blend' || kind === 'glass' || kind === 'water')) warn(`"${r.id}": lines and points are always drawn solid.`);
    if (line) { g.pipe = key = line; g.pick = null; }
    else if (kind === 'water' && !sk) { g.list = 'water'; g.pipe = key = 'w'; }
    else if (kind === 'glass') { g.list = 'glass'; g.single = true; g.back = `g${S}B${cw}`; g.pipe = `g${S}F${cw}`; }
    else {
      if (kind === 'blend') { g.list = 'blend'; g.single = true; }
      else if (r.castShadow) g.shadow = `sh${S}${kind === 'cutout' ? 'C' : `O${cw}`}`;
      const own = m.look.fieldGraph?.wgsl && kind !== 'water' ? this.ownPipes(m, sk ? 'skinned' : 'mesh') : null;
      if (own) { g.pipe = own.name(variant + cw); g.uniforms = m.uniformGroup; key = `${g.pipe}${g.uniforms ? m.slot : ''}`; }
    }
    if (!g.single) {
      key = `${mesh.id} ${key} ${g.shadow} ${g.pick}`;
      const known = this.groups.get(key);
      if (known?.uniforms === g.uniforms && known) return (r.group = known);
      if (known) known.dead = true;
      this.groups.set(key, g);
    }
    this.need(g.back, g.pipe, g.shadow);
    return (r.group = g);
  }

  /** Start building these pipelines, given by name. */
  need(...pipes) { this.waits.add(this.startPipes(pipes.filter(Boolean))); }

  ownPipes(m, mode) {
    const own = this.fieldPipes(m.look.fieldGraph, mode, m.label);
    if (own) this.waits.add(own.ready);
    return own;
  }

  dressScatter(s) {
    const m = s.material.look, { kind, cut } = classify(s.layer ?? m.layer, m);
    if (kind !== 'opaque' && kind !== 'cutout') warn(`Scatter layer "${s.id}" cannot be drawn as "${kind === 'blend' ? 'wboit' : kind}"; it is drawn opaque.`);
    const own = m.fieldGraph?.wgsl ? this.ownPipes(s.material, 'scatter') : null;
    s.pipe = own ? own.name(cut ? 'cutout' : 'opaque') : cut ? 'pScC' : 'pScO'; s.uniformGroup = own ? s.material.uniformGroup : null;
    s.shadow = s.castShadow ? (cut ? 'shScC' : 'shScO') : null; s.pick = cut ? 'pkScC' : 'pkScO';
    this.need('cull', s.pipe, s.shadow);
  }

  /** Put objects that are drawn together next to each other in the instance buffer, and list the draws. */
  buildLists() {
    const active = [], singles = [], by = { main: new Map(), shadow: new Map(), pick: new Map() }, lists = { water: [], glass: [], blend: [] };
    let seen = 0, next = 0, tris = 0;
    for (const g of this.groups.values()) g.records.length = 0;
    for (const r of this.records) {
      if (!r.visible) { r.slot = -1; continue; }
      const g = this.groupOf(r);
      if (g.single) singles.push(r); else { if (!g.records.length) active.push(g); g.records.push(r); }
      seen++;
    }
    for (const [k, g] of this.groups) if (!g.records.length) { g.dead = true; this.groups.delete(k); }
    if (seen > this.instances.units) this.instances.resize(Math.ceil(seen * 1.5));

    const place = (r) => { if (r.slot !== next) { r.slot = next; this.writeInstance(r); } next++; };
    const list = (to, pipe, item) => { if (pipe) { const at = by[to].get(pipe); if (at) at.push({ ...item, pipe }); else by[to].set(pipe, [{ ...item, pipe }]); } };
    const emit = (g, r, n) => {
      const item = { mesh: g.mesh, sk: g.sk, r, first: r.slot, n }, drawn = { ...item, pipe: g.pipe, back: g.back, uniforms: g.uniforms };
      if (g.list === 'main') list('main', g.pipe, drawn); else lists[g.list].push(drawn);
      list('shadow', g.shadow, item); list('pick', g.pick, item);
      if (g.pick) tris += (g.mesh.count / 3) * n;
    };
    for (const g of active) { for (const r of g.records) place(r); emit(g, g.records[0], g.records.length); }
    for (const r of singles) { place(r); emit(r.group, r, 1); }
    // Draws that share a pipeline follow each other.
    for (const to of Object.keys(by)) lists[to] = [...by[to].values()].flat();
    for (const s of this.scatter) this.dressScatter(s);
    this.lists = lists; this.triangles = Math.round(tris); this.skinned = singles.filter((r) => r.group.sk);
  }

  /** Bring the graphics card up to date. True when bind groups that hold scene buffers or textures must be made again. */
  sync() {
    let rebind = false;
    if (this.texturesDirty) {
      this.texturesDirty = false;
      const { replaced, changed, baked } = this.textures.place([...this.bySource.values()]);
      for (const m of changed) this.writeMaterial(m);
      if (baked) this.waits.add(baked);
      rebind = replaced;
    }
    if (this.listsDirty) { this.listsDirty = false; this.buildLists(); }
    const instances = this.instances.flush(), materials = this.materials.flush(), ext = this.materialExt.flush();
    if (this.skinned.length) {
      const joints = this.joints.flush(), morphs = this.morphMeta.flush(), stale = this.skinGroupsStale || instances || joints || morphs;
      this.skinGroupsStale = false;
      this.morphBuffer ??= this.makeBuffer(32, this.storageUsage);
      for (const r of this.skinned) if (stale || !r.skinGroup) {
        r.skinGroup = this.device.createBindGroup({ layout: this.layouts.ms, entries: [
          { buffer: this.instances.buffer }, { buffer: this.joints.buffer, offset: r.skin.at * SLOT, size: r.skin.joints * 64 },
          { buffer: this.morphBuffer }, { buffer: this.morphMeta.buffer, offset: r.morphSlot * SLOT, size: SKIN_META_BYTES },
        ].map((resource, binding) => ({ binding, resource })) });
      }
    }
    return rebind || instances || materials || ext;
  }

  /** The box around everything that casts a sun shadow: `{ lo, hi }`, infinite the wrong way round when nothing does. */
  shadowBox() {
    if (this.boundsDirty) {
      this.boundsDirty = false;
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (const r of this.records) {
        if (!r.visible || !r.castShadow || (r.layer ?? r.material.look.layer) === 'water') continue;
        const { center: c, radius: q } = r;
        for (let k = 0; k < 3; k++) { if (c[k] - q < lo[k]) lo[k] = c[k] - q; if (c[k] + q > hi[k]) hi[k] = c[k] + q; }
      }
      for (const s of this.scatter) if (s.castShadow) {
        // Copies turn around their own origin, which can be far from the middle of the mesh.
        const { center, radius } = s.mesh.bounds, reach = (Math.hypot(...center) + radius) * s.size;
        for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], s.low[k] - reach); hi[k] = Math.max(hi[k], s.high[k] + reach); }
      }
      this.box = { lo, hi };
    }
    return this.box;
  }

  get instanceCount() { return this.scatter.reduce((a, s) => a + s.count, this.records.size); }

  buffers() {
    return [this.vertexBuffer, this.extraBuffer, this.indexBuffer, this.skinBuffer, this.morphBuffer, ...[this.instances, this.materials, this.materialExt, this.joints, this.morphMeta].map((x) => x.buffer),
      ...this.scatter.flatMap(scatterBuffers)].filter(Boolean);
  }
  get bytes() { return this.buffers().reduce((a, b) => a + b.size, 0); }

  dispose() {
    for (const m of this.bySource.values()) { this.textures.detach(m); m.uniforms?.destroy(); }
    for (const b of this.buffers()) b.destroy();
  }
}
