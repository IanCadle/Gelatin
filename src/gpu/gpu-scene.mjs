// A loaded scene as the graphics card sees it: where its meshes, materials, skins and instances are in the buffers, and the draw
// lists worked out from them. What is in the scene, and the rule for every edit, is LiveScene. An edit only changes records;
// `sync()` uploads the changes before the next draw.
import { VERTEX_STRIDE_FLOATS, VERTEX_STRIDE_BYTES, RENDER_INSTANCE_BYTES, clamp, TEXTURE_SLOTS } from '../core/index.mjs';
import { extractFieldUniforms, packUniforms } from './field-uniforms.mjs';
import { LiveScene, refuse, writePose } from './live-scene.mjs';
import { packMaterialGpu, packMaterialExt } from './material-pack.mjs';
import { materialTraits } from './pbr-include.mjs';
import { MATERIAL_GPU_BYTES, SKIN_META_BYTES, CULL_UNIFORM_BYTES } from './shaders.mjs';
import { RangeAllocator, SCATTER_PICK_BASE, SCATTER_PICK_COUNT } from './scene-records.mjs';

const EXT_BYTES = 32, SKIN_VERTEX_BYTES = 24, SLOT = 256, INST = RENDER_INSTANCE_BYTES / 4;
const LINES = { 'line-list': 'pLine', 'line-strip': 'pLineStrip', 'point-list': 'pPoint' };
const SHORT = { opaque: 'O', cutout: 'C', both: 'D', blend: 'Tr', blendDS: 'TrDS' };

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

/** How an object of render layer `layer` is drawn. `cut`: it has holes or shows both sides; `holes`: its picture cuts parts away. */
function classify(layer, look) {
  const twoSided = look.doubleSided, holes = look.alphaCutoff > 0, kind = layer === 'wboit' ? 'blend' : layer === 'opaque' && (twoSided || holes) ? 'cutout' : layer;
  return { kind, twoSided, holes, cut: kind === 'cutout' || twoSided || holes };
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

const scatterBuffers = (s) => [s.records, s.visibleIndices, s.drawReset, s.draw, s.readback, s.cull];

export class GpuScene extends LiveScene {
  /**
   * `fieldPipes(fieldGraph, mode, label)` describes the pipelines of a defineMaterial() shader, or returns null when it is broken;
   * `startPipes(names)` starts building the pipelines a new draw needs.
   */
  constructor(scene, { device, layouts, baker, textures, fieldPipes, startPipes }) {
    super(scene);
    this.device = device; this.layouts = layouts; this.baker = baker;
    this.textures = textures; this.fieldPipes = fieldPipes; this.startPipes = startPipes;
    const { VERTEX, INDEX, STORAGE, UNIFORM, COPY_DST, COPY_SRC } = GPUBufferUsage;
    this.vertexUsage = VERTEX | COPY_DST | COPY_SRC; this.indexUsage = INDEX | COPY_DST | COPY_SRC; this.storageUsage = STORAGE | COPY_DST | COPY_SRC;
    const list = this.records.objects;

    let v = 0, n = 0;
    for (const m of new Set([...list, ...(scene.scatterLayers ?? [])].map((o) => o?.mesh))) if (m?.positions) { v += m.positions.length / 3; n += m.indices?.length ?? m.positions.length / 3; }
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
    this.materialSlots = new RangeAllocator(room);
    this.materials = new Mirror(device, MATERIAL_GPU_BYTES, this.storageUsage, room); this.materialExt = new Mirror(device, EXT_BYTES, this.storageUsage, room);

    this.jointSlots = new RangeAllocator(16); this.joints = new Mirror(device, SLOT, this.storageUsage, 16);
    this.morphSlots = new RangeAllocator(8); this.morphMeta = new Mirror(device, SLOT, UNIFORM | COPY_DST, 8);

    this.instances = new Mirror(device, RENDER_INSTANCE_BYTES, this.storageUsage, Math.ceil(list.length * 1.5) + 32);
    this.groups = new Map(); this.skinned = []; this.lists = null; this.triangles = 0;
    this.texturesDirty = true; this.skinGroupsStale = false;
    this.traits = 0; // what this scene has used of the surface shader so far, see traitBits()
    /** Shaders and pictures still on their way. A load waits for them; live edits do not. */
    this.waits = new Set();

    this.fill();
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

  openGeometry(e) {
    super.openGeometry(e);
    const m = e.source, pos = m.positions, nrm = m.normals, uv = m.uvs, attr = m.attributes, ix = m.indices;
    e.morphAt = e.morphRoom = 0;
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
    if (e.deforms) this.uploadSkin(e);
  }

  uploadSkin(e) {
    const { joints: j, weights: w } = e.source, vc = e.vertices;
    this.skinBuffer ??= this.makeBuffer(this.verts.size * SKIN_VERTEX_BYTES, this.vertexUsage);
    const f32 = new Float32Array(vc * 6), u16 = new Uint16Array(f32.buffer);
    if (j) for (let v = 0; v < vc; v++) for (let k = 0; k < 4; k++) { u16[v * 12 + k] = j[v * 4 + k] ?? 0; f32[v * 6 + 2 + k] = w ? (w[v * 4 + k] ?? 0) : Number(k === 0); }
    this.put(this.skinBuffer, e.baseVertex * SKIN_VERTEX_BYTES, f32);
    if (!e.targets.length) return;
    e.morphRoom = e.targets.length * vc * 2; // kept, because the list belongs to the caller, who may change it
    e.morphAt = this.reserve(this.morphs, e.morphRoom, (size) => { this.morphBuffer = this.grown(this.morphBuffer, size * 16, this.storageUsage); this.skinGroupsStale = true; });
    const d = new Float32Array(e.targets.length * vc * 8);
    e.targets.forEach((t, k) => {
      const dp = t?.positions, dn = t?.normals;
      for (let v = 0; v < vc; v++) for (let c = 0; c < 3; c++) { const o = (k * vc + v) * 8 + c; d[o] = dp?.[v * 3 + c] ?? 0; d[o + 4] = dn?.[v * 3 + c] ?? 0; }
    });
    this.put(this.morphBuffer, e.morphAt * 16, d);
  }

  closeGeometry(e) {
    this.verts.release(e.baseVertex, e.vertices); this.indices.release(e.firstIndex, e.count);
    this.morphs.release(e.morphAt, e.morphRoom);
  }

  // --- materials ---

  openMaterial(m) {
    m.slot = this.reserve(this.materialSlots, 1, (size) => { this.materials.resize(size); this.materialExt.resize(size); });
    m.textures = m.oldTextures = m.images = m.uniforms = m.uniformGroup = null;
    this.readTextures(m); this.readFields(m); this.writeMaterial(m);
  }
  closeMaterial(m) {
    if (m.textures || m.oldTextures) { this.textures.detach(m); this.texturesDirty = true; }
    m.uniforms?.destroy();
    this.materialSlots.release(m.slot, 1);
  }
  reworn(r) { r.group = null; if (r.slot >= 0) this.writeInstance(r); }

  dressed(m, before, patch) {
    const look = m.look, again = TEXTURE_SLOTS.some((k) => patch[k] && typeof patch[k] === 'object');
    if (again || TEXTURE_SLOTS.some((k) => look[k] !== before[k]) || look.texture !== before.texture) this.readTextures(m, again);
    if (look.fieldGraph !== before.fieldGraph) this.readFields(m);
    else if (patch.uniforms && m.uniforms) this.device.queue.writeBuffer(m.uniforms, 0, packUniforms(m.fields, look.uniforms));
    if (look.fieldGraph !== before.fieldGraph || classKey(look) !== classKey(before)) this.regroup((y) => y.material === m);
    this.writeMaterial(m);
  }

  writeMaterial(m) {
    const at = (m.slot * MATERIAL_GPU_BYTES) / 4;
    packMaterialGpu(m.look, this.materials.f32, at, { images: m.images, customLayerMap: this.baker.customLayerMap });
    this.traits |= materialTraits(this.materials.f32, at, Boolean(m.look.fieldGraph));
    packMaterialExt(m.look, this.materialExt.f32, (m.slot * EXT_BYTES) / 4);
    this.materials.touch(m.slot); this.materialExt.touch(m.slot);
  }
  readTextures(m, again) {
    const before = m.textures;
    this.textures.attach(m, this.scene, again);
    if (before || m.textures || m.look.texture !== null) this.texturesDirty = true;
  }

  readFields(m) {
    const { fieldGraph: graph, uniforms } = m.look;
    m.uniforms?.destroy(); m.uniforms = m.uniformGroup = null;
    m.fields = graph?.wgsl ? extractFieldUniforms(graph) : [];
    if (!m.fields.length) return;
    const data = packUniforms(m.fields, uniforms);
    m.uniforms = this.makeBuffer(data.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data);
    m.uniformGroup = this.device.createBindGroup({ layout: this.layouts.fUni, entries: [{ binding: 0, resource: { buffer: m.uniforms } }] });
  }

  // --- skins ---

  openSkin(s) {
    s.units = Math.ceil((s.joints * 64) / SLOT); s.at = this.reserve(this.jointSlots, s.units, (size) => this.joints.resize(size));
    this.posed(s);
  }
  closeSkin(s) { this.jointSlots.release(s.at, s.units); }
  posed(s) { writePose(s, this.joints.f32, (s.at * SLOT) / 4); this.joints.touch(s.at, s.units); }

  /** Give the record what a skinned or morphed mesh needs, or take it away. */
  deform(r) {
    super.deform(r);
    r.skinGroup = null;
    if (r.mesh.deforms) {
      if (r.morphSlot < 0) r.morphSlot = this.reserve(this.morphSlots, 1, (size) => this.morphMeta.resize(size));
      this.morphed(r);
    } else this.freeMorph(r);
  }
  freeMorph(r) { if (r.morphSlot >= 0) this.morphSlots.release(r.morphSlot, 1); r.morphSlot = -1; }

  morphed(r) {
    const weights = r.obj.morphWeights ?? r.mesh.source.morphWeights;
    if (packMorph(weights, r.mesh, this.morphMeta.f32, this.morphMeta.u32, (r.morphSlot * SLOT) / 4) > 8 && !this.saidMorph) {
      this.saidMorph = true; refuse(`"${r.id}" has more than 8 morph targets active at once; the 8 strongest are used.`);
    }
    this.morphMeta.touch(r.morphSlot);
  }

  // --- objects ---

  removed(r) { this.freeMorph(r); }
  moved(r, flipped) {
    if (flipped) { r.group = null; this.listsDirty = true; }
    if (r.slot >= 0) { this.writeTransform(r); this.instances.touch(r.slot); }
  }
  remeshed(r) { r.group = null; }
  rescattered(s) { if (s) this.writeScatterDraw(s); }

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
    const made = super.loadScatter(layers);
    for (const s of made) for (let k = 6; k < s.words.length; k += 8) s.words[k] = (s.named.get(s.words[k] >>> 16).slot << 16) | (s.words[k] & 0xffff);
    this.numberScatter(made);
    const { STORAGE, INDIRECT, UNIFORM, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
    const group = (layout, ...buffers) => this.device.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    for (const s of made) {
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
  closeScatter(s) { for (const b of scatterBuffers(s)) b.destroy(); }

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

  /** The scatter layer a pick id belongs to and the number of the instance, null when that is unknown. */
  pickedScatter(id) {
    const n = id - SCATTER_PICK_BASE;
    if (n < 0 || n >= SCATTER_PICK_COUNT) return null;
    const s = this.scatter.find((x) => (x.exactPick ? n >= x.pickAt && n < x.pickAt + Math.min(x.count, 65536) : n % 65536 === x.pickAt));
    return s ? [s, s.exactPick && s.count <= 65536 ? n - s.pickAt : null] : null;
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
    const { material: m, mesh } = r, { kind, twoSided, holes, cut } = classify(r.layer ?? m.look.layer, m.look);
    const line = LINES[r.topology], sk = mesh.deforms && !line, cw = r.mirrored ? 'CW' : '', S = sk ? 'S' : '';
    const variant = kind === 'blend' ? (twoSided ? 'blendDS' : 'blend') : kind === 'cutout' ? (holes ? 'cutout' : 'both') : 'opaque';
    const g = { dead: false, single: sk, mesh, sk, list: 'main', pipe: `p${S}${SHORT[variant]}${cw}`, back: null, shadow: null, pick: `pk${S}${cut ? 'C' : cw}`, uniforms: null, records: [] };
    let key = g.pipe;
    if (m.look.fieldGraph?.wgsl && (line || kind === 'glass' || kind === 'water')) refuse(`"${r.id}": ${line ? 'lines and points' : kind} cannot be drawn with a defineMaterial() shader; the plain settings of material "${m.label}" are used.`);
    if (line && (kind === 'blend' || kind === 'glass' || kind === 'water')) refuse(`"${r.id}": lines and points are always drawn solid.`);
    if (line) { g.pipe = key = line; g.pick = null; }
    else if (kind === 'water' && !sk) { g.list = 'water'; g.pipe = key = 'w'; }
    else if (kind === 'glass') { g.list = 'glass'; g.single = true; g.back = `g${S}B${cw}`; g.pipe = `g${S}F${cw}`; }
    else {
      if (kind === 'blend') { g.list = 'blend'; g.single = true; }
      else if (r.castShadow) g.shadow = `sh${S}${kind === 'cutout' ? SHORT[variant] : `O${cw}`}`;
      const own = m.look.fieldGraph?.wgsl && kind !== 'water' ? this.ownPipes(m, sk ? 'skinned' : 'mesh') : null;
      if (own) { g.pipe = own.name((variant === 'both' ? 'cutout' : variant) + cw); g.uniforms = m.uniformGroup; key = `${g.pipe}${g.uniforms ? m.slot : ''}`; }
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
    const m = s.material.look, { kind, holes, cut } = classify(s.layer ?? m.layer, m), how = holes ? 'C' : cut ? 'D' : 'O';
    if (kind !== 'opaque' && kind !== 'cutout') refuse(`Scatter layer "${s.id}" cannot be drawn as "${kind === 'blend' ? 'wboit' : kind}"; it is drawn opaque.`);
    const own = m.fieldGraph?.wgsl ? this.ownPipes(s.material, 'scatter') : null;
    s.pipe = own ? own.name(cut ? 'cutout' : 'opaque') : `pSc${how}`; s.uniformGroup = own ? s.material.uniformGroup : null;
    s.shadow = s.castShadow ? `shSc${how}` : null; s.pick = cut ? 'pkScC' : 'pkScO';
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
    this.skinGroupsStale ||= instances;
    if (this.skinned.length) {
      const joints = this.joints.flush(), morphs = this.morphMeta.flush();
      // Also of those that are hidden now: they come back later and must not hold a buffer that is gone.
      if (this.skinGroupsStale || joints || morphs) for (const r of this.records) r.skinGroup = null;
      this.skinGroupsStale = false;
      this.morphBuffer ??= this.makeBuffer(32, this.storageUsage);
      for (const r of this.skinned) if (!r.skinGroup) {
        r.skinGroup = this.device.createBindGroup({ layout: this.layouts.ms, entries: [
          { buffer: this.instances.buffer }, { buffer: this.joints.buffer, offset: r.skin.at * SLOT, size: r.skin.joints * 64 },
          { buffer: this.morphBuffer }, { buffer: this.morphMeta.buffer, offset: r.morphSlot * SLOT, size: SKIN_META_BYTES },
        ].map((resource, binding) => ({ binding, resource })) });
      }
    }
    return rebind || instances || materials || ext;
  }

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
