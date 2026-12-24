// A loaded scene as the graphics card sees it: mega vertex/index/instance slabs, O(1) live edits (GPU visibility bitflags,
// swap-with-last removal, slack append, in-place queue.writeBuffer setMesh), and RTE Float64 camera-relative translation.
import { VERTEX_STRIDE_FLOATS, VERTEX_STRIDE_BYTES, RENDER_INSTANCE_BYTES, clamp, TEXTURE_SLOTS } from '../core/index.mjs';
import { LiveScene, refuse, writePose } from './live-scene.mjs';
import { packMaterialGpu, packMaterialExt, MAT_EXT_BYTES } from './material-pack.mjs';
import { materialTraits, traitBits, hasFieldVertex } from './pbr-include.mjs';
import { MATERIAL_GPU_BYTES, SKIN_META_BYTES, CULL_UNIFORM_BYTES } from './shaders-core.mjs';
import { placeRecord, RangeAllocator, SCATTER_PICK_BASE, SCATTER_PICK_COUNT } from './scene-records.mjs';

let fieldUniMod = null, opsMod = null, primMod = null;
const loadFieldUni = () => fieldUniMod ? Promise.resolve(fieldUniMod) : import('./extra-shaders.mjs').then((m) => (fieldUniMod = m));
const loadOps = () => opsMod ? Promise.resolve(opsMod) : import('./renderer-ops.mjs').then((m) => (opsMod = m));
const loadPrims = () => primMod ? Promise.resolve(primMod) : import('./point-cloud.mjs').then((m) => (primMod = m));

const EXT_BYTES = MAT_EXT_BYTES, SKIN_VERTEX_BYTES = 24, SLOT = 256, INST = RENDER_INSTANCE_BYTES / 4;
const LINES = { 'line-list': 'pLine', 'line-strip': 'pLineStrip', 'point-list': 'pPoint' };
const SHORT = { opaque: 'O', cutout: 'C', both: 'D', blend: 'Tr', blendDS: 'TrDS' };
const isPickPipe = (p) => Boolean(p && (p.startsWith('pk') || p.includes(' pk')));
const hasDynamicFieldVtx = (g) => {
  if (!hasFieldVertex(g)) return false;
  if (g?.vertexCompiled) return Boolean(g.vertexCompiled.usesTime);
  return Boolean(g?.usesTime || /\b(?:camPosTime\.w|inp\.(?:time|prevTime))\b/.test(g?.wgsl || ''));
};

const PAGE_SHIFT = 6, PAGE_SIZE = 64; // 64-slot dirty page bitset

/** A GPU buffer with a copy in memory. Edits mark 64-slot pages dirty; `flush` uploads only contiguous dirty page spans. */
export class Mirror {
  constructor(device, unit, usage, units, label = '') {
    this.device = device; this.unit = unit; this.usage = usage; this.label = label;
    this.buffer = null; this.dirtyAny = false; this.dirtyAll = false;
    this.uploadBytesLast = 0; this.uploadBytesTotal = 0;
    this.resize(units);
  }
  resize(units) {
    const old = this.u32;
    this.units = units;
    this.u32 = new Uint32Array((units * this.unit) / 4); this.f32 = new Float32Array(this.u32.buffer);
    if (old) this.u32.set(old);
    const pages = Math.max(1, (units + PAGE_SIZE - 1) >> PAGE_SHIFT);
    this.pageCount = pages;
    this.dirtyWords = new Uint32Array(Math.max(1, (pages + 31) >> 5));
    this.dirtyAll = true; this.dirtyAny = true;
  }
  touch(at, n = 1) {
    if (n <= 0) return;
    const p0 = Math.max(0, at >> PAGE_SHIFT), p1 = Math.min(this.pageCount - 1, (at + n - 1) >> PAGE_SHIFT);
    const dw = this.dirtyWords;
    for (let p = p0; p <= p1; p++) dw[p >> 5] |= 1 << (p & 31);
    this.dirtyAny = true;
  }
  /** True when the buffer is a new one: bind groups that hold the old one are stale. */
  flush() {
    this.uploadBytesLast = 0;
    const fresh = this.buffer?.size !== this.u32.byteLength;
    if (fresh) {
      this.buffer?.destroy();
      this.buffer = this.device.createBuffer({ ...(this.label ? { label: this.label } : {}), size: this.u32.byteLength, usage: this.usage });
      this.dirtyAll = true; this.dirtyAny = true;
    }
    if (!this.dirtyAny) return fresh;
    const q = this.device.queue, u = this.unit, u32 = this.u32;
    if (this.dirtyAll) {
      q.writeBuffer(this.buffer, 0, u32, 0, u32.length);
      this.uploadBytesLast = u32.byteLength;
      this.uploadBytesTotal += u32.byteLength;
      this.dirtyWords.fill(0);
      this.dirtyAll = false; this.dirtyAny = false;
      return fresh;
    }
    const dw = this.dirtyWords, pages = this.pageCount, total = this.units;
    let p = 0;
    while (p < pages) {
      const wi = p >> 5, w = dw[wi];
      if (w === 0) { p = (wi + 1) << 5; continue; }
      if ((w & (1 << (p & 31))) === 0) { p++; continue; }
      const runStart = p;
      while (p < pages && (dw[p >> 5] & (1 << (p & 31))) !== 0) p++;
      const s0 = runStart << PAGE_SHIFT, s1 = Math.min(total, p << PAGE_SHIFT);
      const off = s0 * u, len = (s1 - s0) * u;
      q.writeBuffer(this.buffer, off, u32, off >>> 2, len >>> 2);
      this.uploadBytesLast += len;
      this.uploadBytesTotal += len;
    }
    dw.fill(0);
    this.dirtyAny = false;
    return fresh;
  }
  destroy() { this.buffer?.destroy(); this.buffer = null; }
}

/** How an object of render layer `layer` is drawn. `cut`: it has holes or shows both sides; `holes`: its picture cuts parts away. */
function classify(layer, look) {
  const twoSided = look.doubleSided, holes = look.alphaCutoff > 0;
  if (layer === 'shadow-catcher' || look.shadowCatcher) return { kind: 'shadow-catcher', twoSided, holes: false, cut: twoSided };
  const kind = layer === 'wboit' ? 'wboit' : layer === 'opaque' && (twoSided || holes) ? 'cutout' : layer;
  return { kind, twoSided, holes, cut: kind === 'cutout' || twoSided || holes };
}
const classKey = (l) => `${l.layer} ${l.doubleSided} ${l.alphaCutoff > 0} ${l.shadowCatcher ? 1 : 0} ${l.depthTest !== false ? 1 : 0} ${l.depthWrite ?? ''} ${l.colorWrite !== false ? 1 : 0} ${l.blending ?? ''} ${l.blend ? 1 : 0} ${l.wireframe ? 1 : 0} ${l.billboard || ''} ${l.stencil ? 1 : 0} ${l.polygonOffset ? 1 : 0}`;
const stateKeyOf = (m) => {
  const l = m.look;
  if (l.depthTest !== false && l.depthWrite == null && l.colorWrite !== false && l.blending === 'normal' && !l.blend && !l.polygonOffset && !l.stencil) return '';
  return `|${m.slot}`;
};

/** The eight strongest morph targets of an object, as the skinned vertex shader reads them. Returns how many are active. */
function packMorph(weights, mesh, f32, u32, at) {
  const on = [];
  for (let t = 0; t < Math.min(weights?.length ?? 0, mesh.targets.length); t++) if (Math.abs(weights[t]) > 1e-5) on.push(t);
  if (on.length > 8) on.sort((a, b) => Math.abs(weights[b]) - Math.abs(weights[a]));
  u32.fill(0, at, at + SKIN_META_BYTES / 4);
  const n = Math.min(on.length, 8);
  for (let k = 0; k < n; k++) { f32[at + k] = weights[on[k]]; u32[at + 8 + k] = on[k]; }
  u32[at + 16] = n; u32[at + 17] = mesh.baseVertex; u32[at + 18] = mesh.vertices; u32[at + 19] = Math.max(0, (mesh.morphAt ?? 0) - (mesh._morphBindBase ?? 0));
  return on.length;
}

/** Colour (unorm8x4), second UV set (float32x2) and explicit vertex tangent (snorm8x4, w = bitangent sign) of every vertex. */
const EXTRA_BYTES = 16;
function packExtras(mesh, count, out = new Float32Array(count * 4), start = 0) {
  const bytes = new Uint8Array(out.buffer, out.byteOffset, count * EXTRA_BYTES);
  const sbytes = new Int8Array(out.buffer, out.byteOffset, count * EXTRA_BYTES);
  const totalVc = mesh.vertexCount ?? Math.floor(mesh.positions.length / 3);
  const c = mesh.colors, uv = mesh.uvs1 ?? mesh.uvs, tg = mesh.tangents;
  const n = c?.length >= totalVc * 4 ? 4 : 3, isU8 = c instanceof Uint8Array || c instanceof Uint8ClampedArray;
  for (let i = 0; i < count; i++) {
    const v = start + i, o = i * EXTRA_BYTES, f = i * 4;
    bytes[o] = bytes[o + 1] = bytes[o + 2] = bytes[o + 3] = 255;
    if (c?.length) for (let k = 0; k < n; k++) {
      const val = c[v * n + k];
      bytes[o + k] = isU8 ? (val ?? 255) : clamp(Math.round((val ?? 1) * 255), 0, 255);
    }
    if (uv) { out[f + 1] = uv[v * 2]; out[f + 2] = uv[v * 2 + 1]; } else { out[f + 1] = 0; out[f + 2] = 0; }
    if (tg?.length >= (v + 1) * 4) {
      const t = v * 4;
      for (let k = 0; k < 3; k++) sbytes[o + 12 + k] = clamp(Math.round(tg[t + k] * 127), -127, 127);
      sbytes[o + 15] = tg[t + 3] < 0 ? -127 : 127;
    } else out[f + 3] = 0;
  }
  return out;
}

/** Per-vertex baked surface masks (unorm8x4: sceneAO, contactProximity, rainShelter, flag); neutral = [255, 255, 0, 0]. */
const MASK_NEUTRAL_U32 = 0x0000ffff;
export function packSurfaceMasks(mesh, count, out = new Uint8Array(count * 4), start = 0) {
  const sm = mesh?.surfaceMasks, vc = mesh?.vertexCount ?? Math.floor((mesh?.positions?.length ?? 0) / 3);
  const st = sm?.length >= vc * 4 ? 4 : 3, isU8 = sm instanceof Uint8Array || sm instanceof Uint8ClampedArray;
  for (let i = 0; i < count; i++) {
    const o = i * 4, v = start + i;
    if (sm && (v + 1) * st <= sm.length) {
      const k = v * st;
      out[o] = isU8 ? sm[k] : clamp(Math.round(sm[k] * 255), 0, 255);
      out[o + 1] = isU8 ? sm[k + 1] : clamp(Math.round(sm[k + 1] * 255), 0, 255);
      out[o + 2] = isU8 ? sm[k + 2] : clamp(Math.round(sm[k + 2] * 255), 0, 255);
      out[o + 3] = st === 4 ? (isU8 ? sm[k + 3] : clamp(Math.round(sm[k + 3] * 255), 0, 255)) : 255;
    } else { out[o] = 255; out[o + 1] = 255; out[o + 2] = 0; out[o + 3] = 0; }
  }
  return out;
}

function packVertices(m, count, data = new Float32Array(count * VERTEX_STRIDE_FLOATS), start = 0) {
  const pos = m.positions, nrm = m.normals, uv = m.uvs, attr = m.attributes, sz = m.sizes;
  for (let i = 0, d = 0; i < count; i++, d += VERTEX_STRIDE_FLOATS) {
    const v = start + i, p = v * 3, t = v * 2, a = v * 4;
    data[d] = pos[p]; data[d + 1] = pos[p + 1]; data[d + 2] = pos[p + 2];
    if (nrm) { data[d + 3] = nrm[p]; data[d + 4] = nrm[p + 1]; data[d + 5] = nrm[p + 2]; } else { data[d + 3] = 0; data[d + 4] = 1; data[d + 5] = 0; }
    if (uv) { data[d + 6] = uv[t]; data[d + 7] = uv[t + 1]; } else { data[d + 6] = 0; data[d + 7] = 0; }
    if (attr) { data[d + 8] = attr[a]; data[d + 9] = attr[a + 1]; data[d + 10] = attr[a + 2]; data[d + 11] = attr[a + 3]; }
    else { data[d + 8] = 0; data[d + 9] = 1; data[d + 10] = 0; data[d + 11] = 1; }
    if (sz) data[d + 11] = sz[v] ?? 1;
  }
  return data;
}

const DEFAULT_PICK_MASKS = /* @__PURE__ */ new Uint32Array([1]);
/** The part of a mesh that material groups draw. Groups with the same range share one and its list of edges; the last of its `users` takes it along, see `dropSlice()`. */
const sliceOf = (e, s, c) => {
  const key = `${s}:${c}`;
  if (!(e.slices ??= new Map()).has(key)) e.slices.set(key, Object.create(e, { firstIndex: { get() { return e.firstIndex + s; }, enumerable: true }, count: { value: c, enumerable: true }, sliceStart: { value: s }, users: { value: 0, writable: true }, wireCount: { value: 0, writable: true } }));
  const x = e.slices.get(key);
  x.users++;
  return x;
};
// Layers are loaded and retired together. The layer at byte zero owns the
// shared uniform allocation so disposal, reload and telemetry count it once.
const scatterBuffers = (s) => {
  const buffers = [s.records, s.visibleIndices, s.drawReset, s.draw, s.readback];
  if (!s.cullOffset) buffers.push(s.cull);
  return buffers;
};

export class GpuScene extends LiveScene {
  /**
   * `fieldPipes(fieldGraph, mode, label)` describes the pipelines of a defineMaterial() shader, or returns null when it is broken;
   * `startPipes(names)` starts building the pipelines a new draw needs.
   */
  constructor(scene, { device, layouts, baker, textures, fieldPipes, startPipes, onLinesNeeded = null, onPointsNeeded = null, useWboit = false, rteOrigin = null }) {
    super(scene);
    this.device = device; this.layouts = layouts; this.baker = baker;
    this.textures = textures; this.fieldPipes = fieldPipes; this.startPipes = startPipes;
    this.onLinesNeeded = onLinesNeeded; this.onPointsNeeded = onPointsNeeded; this.useWboit = Boolean(useWboit);
    const { VERTEX, INDEX, STORAGE, UNIFORM, COPY_DST, COPY_SRC } = GPUBufferUsage;
    // Include STORAGE on vertex/index buffers so RibbonLineDrawer can vertex-pull segments cleanly without duplicating geometry.
    this.vertexUsage = VERTEX | STORAGE | COPY_DST | COPY_SRC;
    this.indexUsage = INDEX | STORAGE | COPY_DST | COPY_SRC;
    this.index16Usage = INDEX | COPY_DST | COPY_SRC;
    this.storageUsage = STORAGE | COPY_DST | COPY_SRC;
    const list = this.records.objects;

    const lineMeshes = new Set();
    for (const o of list) if (o?.mesh && (o.topology === 'line-list' || o.topology === 'line-strip' || o.mesh.topology === 'line-list' || o.mesh.topology === 'line-strip')) lineMeshes.add(o.mesh);
    this._initLineMeshes = lineMeshes;
    let v = 0, n16 = 0, n32 = 0;
    for (const m of new Set([...list, ...(scene.scatterLayers ?? [])].map((o) => o?.mesh))) if (m?.positions) {
      const vc = m.vertexCount ?? Math.floor(m.positions.length / 3);
      const ic = m.indexCount ?? m.indices?.length ?? vc;
      v += vc;
      if (!lineMeshes.has(m) && vc < 65536) n16 += (ic + 1) & ~1;
      else n32 += ic;
    }
    this.verts = new RangeAllocator(Math.max(4096, Math.ceil(v * 1.5) + 1024));
    this.indices16 = new RangeAllocator(Math.max(256, (Math.ceil(n16 * 1.5) + 256) & ~1));
    this.indices = new RangeAllocator(n32 > 0 ? Math.max(1024, Math.ceil(n32 * 1.5) + 512) : 64);
    this.morphs = new RangeAllocator(0);
    this.vertexBuffer = this.makeBuffer(this.verts.size * VERTEX_STRIDE_BYTES, this.vertexUsage, null, 'scene-vertices');
    this.extraBuffer = this.makeBuffer(this.verts.size * EXTRA_BYTES, this.vertexUsage, null, 'scene-extras');
    this.indexBuffer16 = this.makeBuffer(this.indices16.size * 2, this.index16Usage, null, 'scene-indices-u16');
    this.indexBuffer = this.makeBuffer(this.indices.size * 4, this.indexUsage, null, 'scene-indices-u32');
    this.skinBuffer = this.morphBuffer = this.surfaceMasksBuffer = null;
    this.staging = new Map([
      [this.vertexBuffer, Math.ceil(v) * VERTEX_STRIDE_BYTES],
      [this.extraBuffer, Math.ceil(v) * EXTRA_BYTES],
      [this.indexBuffer16, n16 * 2],
      [this.indexBuffer, n32 * 4],
    ].map(([b, size]) => [b, new Uint8Array(size)]));

    const room = Math.max(8, (scene.materials?.length ?? 0) * 2);
    this.materialSlots = new RangeAllocator(room);
    this.materials = new Mirror(device, MATERIAL_GPU_BYTES, this.storageUsage, room, 'scene-materials'); this.materialExt = new Mirror(device, EXT_BYTES, this.storageUsage, room, 'scene-material-ext');
    this.decalMaterials = [];

    this.jointSlots = new RangeAllocator(16); this.joints = new Mirror(device, SLOT, this.storageUsage, 16, 'scene-joints');
    this.morphSlots = new RangeAllocator(8); this.morphMeta = new Mirror(device, SLOT, UNIFORM | COPY_DST, 8, 'scene-morph-meta');
    this.zeroMorphSlot = this.morphSlots.alloc(1); // slot 0 stays zeroed for crowd-instanced skinned batches

    this.instances = new Mirror(device, RENDER_INSTANCE_BYTES, this.storageUsage, Math.ceil(list.length * 1.5) + 64, 'scene-instances');
    this.rteOrigin = new Float64Array(rteOrigin ?? 3);
    this._allScatter = [];
    this.groups = new Map(); this.skinned = []; this.crowdSkinGroup = null; this.lists = null; this.triangles = 0; this.opaqueInstanceCount = 0; this._nextSlot = 0; this._freeGroups = [];
    this._layoutVer = 0; this._posPlans = new WeakMap(); this._dirtyPosPlans = new Set(); this.scatterVersion = 0;
    this.texturesDirty = true; this.skinGroupsStale = false;
    this.bundlesDirty = true; this.cullDirty = true; this.hasLines = false; this.hasPoints = false; this.hasOverlay = false; this.hasStencil = false; this.hasWind = false; this.hasExtFieldTextures = false; this._lightExtActive = false; this._sunVisActive = false; this._contactShadowActive = false; this.motionActive = false; this.hasCsrDeform = false; this.hasManyMorphs = false;
    this._pickMasks = null; this._pickMasksVer = 0; this._iScratch = null; this._i16Scratch = null;
    this.traits = 0;
    this.waits = new Set();

    this.fill();
    this._initLineMeshes = null;
    for (const [buffer, bytes] of this.staging) if (bytes.length) device.queue.writeBuffer(buffer, 0, bytes);
    this.staging = null;
    this.waits.add(loadOps());
    this.waits.add(loadPrims());
  }

  makeBuffer(size, usage, data, label = '') {
    const bytes = Math.max(4, Math.ceil(size / 4) * 4);
    const maxBuf = this.device.limits?.maxBufferSize ?? 268435456;
    if (bytes > maxBuf) throw new RangeError(`[Gelatin] GPU buffer pool "${label || 'unnamed'}" requested ${bytes} bytes, exceeding device.limits.maxBufferSize (${maxBuf} bytes).`);
    const b = this.device.createBuffer({ ...(label ? { label } : {}), size: bytes, usage });
    if (data) this.device.queue.writeBuffer(b, 0, data);
    return b;
  }

  put(buffer, at, data) {
    const s = this.staging?.get(buffer);
    if (s && at + data.byteLength <= s.length) s.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), at);
    else if (data.byteLength) this.device.queue.writeBuffer(buffer, at, data);
  }

  /** A larger buffer with the same content. */
  grown(old, size, usage, label = old?.label ?? '') {
    const b = this.makeBuffer(size, usage, null, label);
    if (old) {
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(old, 0, b, 0, old.size);
      this.device.queue.submit([enc.finish()]);
      old.destroy();
    }
    return b;
  }

  /** Room for `n` units; `grow(size)` makes the buffers behind `ranges` larger when there is none. */
  reserve(ranges, n, grow, unitBytes = 0) {
    let at = ranges.alloc(n);
    if (at < 0) {
      let size = Math.max(ranges.size * 2, ranges.size + n);
      if (unitBytes > 0) {
        const maxU = Math.floor((this.device.limits?.maxBufferSize ?? 268435456) / unitBytes);
        if (ranges.size + n <= maxU && size > maxU) size = maxU;
      }
      grow(size); ranges.grow(size); at = ranges.alloc(n);
    }
    return at;
  }

  ensureSurfaceMasksBuffer() {
    if (!this.surfaceMasksBuffer) {
      this.surfaceMasksBuffer = this.makeBuffer(this.verts.size * 4, this.vertexUsage, new Uint32Array(this.verts.size).fill(MASK_NEUTRAL_U32), 'scene-surface-masks');
      for (const e of this.meshes.values()) if (e.source?.surfaceMasks?.length) this.put(this.surfaceMasksBuffer, e.baseVertex * 4, packSurfaceMasks(e.source, e.vertices));
    }
    return this.surfaceMasksBuffer;
  }

  // --- meshes ---

  openGeometry(e) {
    super.openGeometry(e);
    const m = e.source, pos = m.positions, ix = m.indices;
    e.morphAt = e.morphRoom = 0;
    const vc = e.vertices = m.vertexCount ?? Math.floor(pos.length / 3), ic = e.count = m.indexCount ?? ix?.length ?? vc;
    e.baseVertex = this.reserve(this.verts, vc, (size) => {
      const oldSz = this.verts.size;
      this.vertexBuffer = this.grown(this.vertexBuffer, size * VERTEX_STRIDE_BYTES, this.vertexUsage, 'scene-vertices');
      this.extraBuffer = this.grown(this.extraBuffer, size * EXTRA_BYTES, this.vertexUsage, 'scene-extras');
      if (this.skinBuffer) this.skinBuffer = this.grown(this.skinBuffer, size * SKIN_VERTEX_BYTES, this.vertexUsage, 'scene-skin-weights');
      if (this.surfaceMasksBuffer) {
        this.surfaceMasksBuffer = this.grown(this.surfaceMasksBuffer, size * 4, this.vertexUsage, 'scene-surface-masks');
        if (size > oldSz) this.device.queue.writeBuffer(this.surfaceMasksBuffer, oldSz * 4, new Uint32Array(size - oldSz).fill(MASK_NEUTRAL_U32));
      }
      this.bundlesDirty = true;
    }, VERTEX_STRIDE_BYTES);
    const isLine = Boolean(this._initLineMeshes?.has(m) || m.topology === 'line-list' || m.topology === 'line-strip');
    let useU16 = !isLine && vc < 65536;
    if (useU16 && ix && !(ix instanceof Uint16Array) && !(ix instanceof Uint8Array)) {
      for (let i = 0; i < ic; i++) if (ix[i] >= 65536) { useU16 = false; break; }
    }
    if (useU16) {
      const icPad = (ic + 1) & ~1;
      e.indexFormat = 'uint16';
      e.indexAlloc = icPad;
      e.firstIndex = this.reserve(this.indices16, icPad, (size) => {
        const sEven = (size + 1) & ~1;
        this.indexBuffer16 = this.grown(this.indexBuffer16, sEven * 2, this.index16Usage);
        this.bundlesDirty = true;
      });
      this.put(this.indexBuffer16, e.firstIndex * 2, this._packIndices16(ix, ic, icPad));
    } else this._allocU32(e, ix, ic);
    this.put(this.vertexBuffer, e.baseVertex * VERTEX_STRIDE_BYTES, packVertices(m, vc));
    e.plain = false; e.lastIndices = undefined; this.putExtras(e);
    if (m.surfaceMasks?.length) this.put(this.ensureSurfaceMasksBuffer(), e.baseVertex * 4, packSurfaceMasks(m, vc));
    else if (this.surfaceMasksBuffer) this.put(this.surfaceMasksBuffer, e.baseVertex * 4, new Uint32Array(vc).fill(MASK_NEUTRAL_U32));
    if (e.deforms) this.uploadSkin(e);
  }

  /** Upload the extras of `count` vertices from `start` on. A mesh that has none, and had none before (`plain`), needs no upload. */
  putExtras(e, out, start = 0, count = e.vertices) {
    const m = e.source, plain = !(m.colors || m.uvs1 || m.uvs || m.tangents);
    if (m.tangents?.length >= e.vertices * 4) this.traits |= traitBits({ KHR_EXT: true });
    if (!plain || !e.plain) this.put(this.extraBuffer, (e.baseVertex + start) * EXTRA_BYTES, packExtras(m, count, out, start));
    e.plain = plain;
  }

  /** Every part of a mesh that has a list of edges in `indexBuffer`: the whole, and what its material groups draw. */
  wired(e) { return [e, ...(e.slices?.values() ?? [])].filter((x) => x.wireCount > 0); }

  _allocU32(e, ix, ic) {
    e.indexFormat = 'uint32'; e.indexAlloc = ic;
    e.firstIndex = this.reserve(this.indices, ic, (size) => { this.indexBuffer = this.grown(this.indexBuffer, size * 4, this.indexUsage); this.bundlesDirty = true; });
    this.put(this.indexBuffer, e.firstIndex * 4, this._packIndices(ix, ic));
  }

  _promoteToU32Indices(e) {
    if (e.indexFormat !== 'uint16') return;
    this.indices16.release(e.firstIndex, e.indexAlloc ?? ((e.count + 1) & ~1));
    this._allocU32(e, e.source.indices, e.count); e.lastIndices = undefined;
    for (const s of this._allScatter) if (s.mesh === e) this.rescattered(s);
    this.bundlesDirty = true;
  }

  _packIndices16(ix, ic, icPad) {
    if (ix instanceof Uint16Array && ic === icPad && ix.length >= ic) return ix.subarray(0, ic);
    if (!this._i16Scratch || this._i16Scratch.length < icPad) this._i16Scratch = new Uint16Array(Math.max(icPad, 256));
    const out = this._i16Scratch;
    if (ix) for (let i = 0; i < ic; i++) out[i] = ix[i];
    else for (let i = 0; i < ic; i++) out[i] = i;
    if (icPad > ic) out[ic] = 0;
    return out.subarray(0, icPad);
  }

  _packIndices(ix, ic) {
    if (ix instanceof Uint32Array) return ix.subarray(0, ic);
    if (!this._iScratch || this._iScratch.length < ic) this._iScratch = new Uint32Array(Math.max(ic, 256));
    const out = this._iScratch;
    if (ix) for (let i = 0; i < ic; i++) out[i] = ix[i];
    else for (let i = 0; i < ic; i++) out[i] = i;
    return out.subarray(0, ic);
  }

  /** O(1) in-place queue.writeBuffer mesh update delegated to lazy `renderer-ops.mjs` (P-22, zero `/gpu` bloat). */
  updateGeometryInPlace(r, source) {
    return opsMod ? opsMod.runUpdateGeometryInPlace(this, r, source, placeRecord, packSurfaceMasks) : false;
  }

  /** In-place partial/full vertex slab streaming (`0` index writes, `0` bind-group rebuilds, `0` `bundlesDirty`). */
  updateVerticesInPlace(ref, patch, opts = null) { return primMod ? primMod.streamVertices(this, ref, patch, opts, packVertices, packSurfaceMasks) : false; }

  _writeSkinInPlace(e) {
    const { joints: j, weights: w } = e.source, vc = e.vertices;
    if (this.skinBuffer) {
      const f32 = new Float32Array(vc * 6), u16 = new Uint16Array(f32.buffer);
      if (j) for (let v = 0; v < vc; v++) for (let k = 0; k < 4; k++) { u16[v * 12 + k] = j[v * 4 + k] ?? 0; f32[v * 6 + 2 + k] = w ? (w[v * 4 + k] ?? 0) : Number(k === 0); }
      this.put(this.skinBuffer, e.baseVertex * SKIN_VERTEX_BYTES, f32);
    }
    if (e.targets.length && this.morphBuffer) {
      const d = new Float32Array(e.targets.length * vc * 8);
      e.targets.forEach((t, k) => { for (let v = 0; v < vc; v++) for (let c = 0; c < 3; c++) { const o = (k * vc + v) * 8 + c; d[o] = t?.positions?.[v * 3 + c] ?? 0; d[o + 4] = t?.normals?.[v * 3 + c] ?? 0; } });
      this.put(this.morphBuffer, e.morphAt * 16, d);
    }
  }

  uploadSkin(e) {
    const src = e.source;
    e.hasCsrSkin = Boolean(src.skinOffsets?.length && src.skinJointIds && src.skinJointWeights);
    e.hasCsrMorph = Boolean(src.morphOffsets?.length && src.morphTargetIds && src.morphPosDeltas);
    if (e.hasCsrSkin || e.hasCsrMorph) this.hasCsrDeform = true;
    this.skinBuffer ??= this.makeBuffer(this.verts.size * SKIN_VERTEX_BYTES, this.vertexUsage, null, 'scene-skin-weights');
    if (e.targets.length) {
      e.morphRoom = e.targets.length * e.vertices * 2;
      e.morphAt = this.reserve(this.morphs, e.morphRoom, (size) => { this.morphBuffer = this.grown(this.morphBuffer, size * 16, this.storageUsage, 'scene-morph-deltas'); this.skinGroupsStale = true; }, 16);
    }
    this._writeSkinInPlace(e);
  }

  closeGeometry(e) {
    this.verts.release(e.baseVertex, e.vertices);
    if (e.indexFormat === 'uint16') this.indices16.release(e.firstIndex, e.indexAlloc ?? ((e.count + 1) & ~1));
    else this.indices.release(e.firstIndex, e.count);
    // A mesh that is read again keeps its edges until the new ones are found: a frame may be under way. One without users gives
    // them back, here and nowhere else. Its `wireCount` stays, because a frame under way draws it once more.
    if (e.users > 0) e.wireStale = true; else if (e.wireCount > 0) this.indices.release(e.wireFirstIndex, e.wireCount);
    for (const k of ['prevPosBuf', '_csrSkinBuf', '_csrMorphBuf']) if (e[k]) { e[k].destroy(); e[k] = null; }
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
    else if (m.look?.texture != null) this.texturesDirty = true;
    m.uniforms?.destroy();
    this.materialSlots.release(m.slot, 1);
  }
  reworn(r) { r.group = null; if (r.slot >= 0) this.writeInstance(r); this.bundlesDirty = true; this._layoutVer++; }

  dressed(m, before, patch) {
    const look = m.look, again = TEXTURE_SLOTS.some((k) => patch[k] && typeof patch[k] === 'object');
    const prevTraits = this.traits;
    // Switching to a masked layer must restore the original texture alpha.
    const scanChanged = (look.deriveRoughness || before.deriveRoughness) &&
      ['deriveRoughness', 'layer', 'hashedAlpha', 'wrapS', 'wrapT'].some((key) => look[key] !== before[key]);
    if (again || scanChanged || TEXTURE_SLOTS.some((k) => look[k] !== before[k]) || look.texture !== before.texture) {
      this.readTextures(m, again);
      if (look.texture !== before.texture) this.texturesDirty = true;
    }
    if (look.fieldGraph !== before.fieldGraph) {
      this.readFields(m);
      if (hasFieldVertex(look.fieldGraph) || hasFieldVertex(before.fieldGraph)) { this.boundsDirty = true; this.shadowVersion++; }
    } else if (patch.uniforms && m.uniforms && fieldUniMod) {
      this.device.queue.writeBuffer(m.uniforms, 0, fieldUniMod.packUniforms(m.fields, look.uniforms));
      if (hasFieldVertex(look.fieldGraph)) this.shadowVersion++;
    }
    if (look.fieldGraph !== before.fieldGraph || classKey(look) !== classKey(before)) this.regroup((y) => y.material === m);
    if ((look.wind > 0.001) !== (before.wind > 0.001)) {
      for (const r of this.wearers(m)) if (r.group?.items) {
        const hw = r.group.records.some((rec) => rec.material?.look?.wind > 0.001);
        r.group.hasWind = hw;
        for (const it of r.group.items) it.hasWind = hw;
      }
    }
    this.writeMaterial(m);
    if (this.traits !== prevTraits && this.lists) {
      const pipes = [];
      for (const r of this.wearers(m)) if (r.group?.pipe) pipes.push(r.group.pipe);
      if (pipes.length) this.need(...new Set(pipes));
    }
  }

  writeMaterial(m) {
    const at = (m.slot * MATERIAL_GPU_BYTES) / 4, eat = (m.slot * EXT_BYTES) / 4;
    packMaterialGpu(m.look, this.materials.f32, at, { images: m.images, customLayerMap: this.baker.customLayerMap });
    packMaterialExt(m.look, this.materialExt.f32, eat, { images: m.images });
    // Track the current material separately from the scene's accumulated features.
    // Texture placement and live edits both repack here.
    m.localTraits = materialTraits(this.materials.f32, at, Boolean(m.look.fieldGraph), this.materialExt.f32, eat);
    this.traits |= m.localTraits;
    if (m.look.lightmapTexture != null) { const b = traitBits({ LIGHTMAP: true }); this.traits |= b > 0 ? b : (1 << 19); }
    if (m.look.wind > 0.001) this.hasWind = true;
    this.materials.touch(m.slot); this.materialExt.touch(m.slot);
  }
  readTextures(m, again) {
    const before = m.textures;
    this.textures.attach(m, this.scene, again);
    // Eagerly declare PICTURES/KHR_EXT traits whenever referenced so frame 0 compiles trimmed pipelines ONCE.
    const hasTex = Boolean(m.textures || m.look.texture !== null || TEXTURE_SLOTS.some((k) => m.look[k] != null));
    if (hasTex) this.traits |= traitBits({ PICTURES: true });
    if (m.look.anisotropyTexture != null || m.look.thicknessTexture != null || m.look.sheenColorTexture != null || m.look.sheenRoughnessTexture != null || m.look.iridescenceTexture != null || m.look.iridescenceThicknessTexture != null) this.traits |= traitBits({ KHR_EXT: true });
    if (before || hasTex) this.texturesDirty = true;
  }

  readFields(m) {
    const { fieldGraph: graph } = m.look;
    m.uniforms?.destroy(); m.uniforms = m.uniformGroup = null;
    m.fields = []; m.extTexSpecs = []; m.extTexViews = null;
    if (!graph?.wgsl) return;
    const apply = (mod) => {
      this._fieldMod = mod;
      if (m.look.fieldGraph !== graph || this.disposed) return;
      m.fields = mod.extractFieldUniforms(graph);
      if (graph.textures && (Array.isArray(graph.textures) ? graph.textures.length : Object.keys(graph.textures).length)) this.hasExtFieldTextures = true;
      m.extTexSpecs = mod.resolveExtTexSpecs(this, graph, m.label);
      if (!m.fields.length && !m.extTexSpecs.length) return;
      if (m.fields.length) {
        const data = mod.packUniforms(m.fields, m.look.uniforms);
        m.uniforms = this.makeBuffer(data.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data);
      }
      m.uniformGroup = mod.buildFieldGroup2(this, m);
      this.regroup((y) => y.material === m);
    };
    if (fieldUniMod) apply(fieldUniMod);
    else this.waits.add(loadFieldUni().then(apply));
  }

  // --- skins ---

  openSkin(s) {
    s.units = Math.ceil((s.joints * 64) / SLOT); s.at = this.reserve(this.jointSlots, s.units, (size) => this.joints.resize(size));
    this.posed(s);
  }
  closeSkin(s) { this.jointSlots.release(s.at, s.units); }
  posed(s) { writePose(s, this.joints.f32, (s.at * SLOT) / 4); this.joints.touch(s.at, s.units); }

  deform(r) {
    super.deform(r);
    r.skinGroup = null;
    if (r.mesh.deforms) {
      if (r.skin) {
        const src = r.mesh.source, jc = r.skin.joints | 0, vc = r.mesh.vertices;
        if (r.mesh.hasCsrSkin) {
          const offs = src.skinOffsets, jids = src.skinJointIds, wts = src.skinJointWeights;
          if (offs.length < vc + 1) throw new RangeError(`[Gelatin] CSR skinOffsets length (${offs.length}) < vertexCount + 1 (${vc + 1}) for "${r.id}".`);
          if (wts.length !== jids.length) throw new RangeError(`[Gelatin] CSR skinJointWeights length (${wts.length}) !== skinJointIds length (${jids.length}) for "${r.id}".`);
          let prev = 0;
          for (let v = 0; v <= vc; v++) {
            const o = offs[v];
            if (!Number.isInteger(o) || o < 0 || (v > 0 && o < prev) || o > jids.length) throw new RangeError(`[Gelatin] Invalid CSR skinOffsets[${v}] = ${o} for "${r.id}".`);
            prev = o;
          }
          for (let i = offs[0]; i < prev; i++) if (wts[i] > 0) {
            const j = jids[i];
            if (!Number.isInteger(j) || j < 0 || j >= jc) throw new RangeError(`[Gelatin] CSR skinJointIds[${i}] = ${j} out of range [0, ${jc - 1}] for "${r.id}".`);
          }
        } else if (src.joints) {
          const jids = src.joints, wts = src.weights;
          for (let v = 0; v < vc; v++) for (let k = 0; k < 4; k++) {
            if ((wts ? (wts[v * 4 + k] ?? 0) : (k === 0 ? 1 : 0)) <= 0) continue;
            const j = jids[v * 4 + k] ?? 0;
            if (!Number.isInteger(j) || j < 0 || j >= jc) throw new RangeError(`[Gelatin] Skin joints[${v * 4 + k}] = ${j} out of range [0, ${jc - 1}] for "${r.id}".`);
          }
        }
      }
      if (r.morphSlot < 0) r.morphSlot = this.reserve(this.morphSlots, 1, (size) => this.morphMeta.resize(size));
      this.morphed(r);
      if (r.slot >= 0) this.writeInstance(r);
      if (r.subRecords) for (const sub of r.subRecords) { sub.skin = r.skin; sub.skinGroup = null; if (sub.slot >= 0) this.writeInstance(sub); }
    } else this.freeMorph(r);
  }
  freeMorph(r) { if (r.morphSlot >= 0) this.morphSlots.release(r.morphSlot, 1); r.morphSlot = -1; }

  morphed(r) {
    const weights = r.obj.morphWeights ?? r.mesh.source.morphWeights;
    r.allMorphWeights = weights ?? null;
    const active = packMorph(weights, r.mesh, this.morphMeta.f32, this.morphMeta.u32, (r.morphSlot * SLOT) / 4);
    if (active > 8) {
      this.hasManyMorphs = true;
      if (!this.saidMorph && !this.hasCsrDeform) {
        this.saidMorph = true; refuse(`"${r.id}" has more than 8 morph targets active at once; the 8 strongest are used.`);
      }
    }
    this.morphMeta.touch(r.morphSlot);
  }

  // --- objects & O(1) live edits ---

  /** Materialize any deferred flat-slab batch positions back to record `pos64` / `matrix` / `obj.transform.pos` before CPU reads or layout changes. */
  flushPendingPositions() {
    if (!this._dirtyPosPlans.size) return;
    const f = this.instances.f32;
    for (const plan of this._dirtyPosPlans) {
      if (!plan.dirty || plan.ver !== this._layoutVer) { plan.dirty = false; continue; }
      const slots = plan.slots, p64s = plan.p64s, tPos = plan.tPos, mats = plan.mats, n = plan.n;
      for (let i = 0; i < n; i++) {
        const off = slots[i];
        const x = f[off + 3], y = f[off + 7], z = f[off + 11];
        const p64 = p64s[i], tp = tPos[i], m = mats[i];
        p64[0] = x; p64[1] = y; p64[2] = z;
        tp[0] = x; tp[1] = y; tp[2] = z;
        m[12] = x; m[13] = y; m[14] = z;
      }
      plan.dirty = false;
    }
    this._dirtyPosPlans.clear();
  }

  /** Flush deferred flat-slab positions before rebuilding shadow AABB bounds when dirty. */
  shadowBox() {
    if (this.boundsDirty && this._dirtyPosPlans.size) this.flushPendingPositions();
    return super.shadowBox();
  }

  /** True when all scene materials use plain scalar PBR (no wind/wear/cavity/emissive/sheen/unlit/doubleSided/custom IOR). */
  hasSimpleMaterials() {
    for (const m of this.bySource.values()) {
      if (m.users <= 0 && !m.declared) continue;
      const l = m.look, em = l?.emissive, sh = l?.sheenColor, sp = l?.specularColor;
      if (!l || l.fieldGraph || l.shadowCatcher || l.wind > 1e-5 || l.edgeWear > 1e-4 || l.cavityDarken > 1e-4
          || (em && l.emissiveIntensity > 1e-4 && (em[0] > 1e-5 || em[1] > 1e-5 || em[2] > 1e-5))
          || l.unlit || l.doubleSided || (l.sheen ?? 0) > 1e-4 || (sh && (sh[0] > 1e-4 || sh[1] > 1e-4 || sh[2] > 1e-4))
          || (l.iridescence ?? 0) > 1e-4 || l.anisotropyTexture || l.thicknessTexture
          || l.sheenColorTexture || l.sheenRoughnessTexture || l.iridescenceTexture || l.iridescenceThicknessTexture
          || Math.abs((l.specularFactor ?? 1) - 1) > 1e-4
          || (sp && (Math.abs((sp[0] ?? 1) - 1) > 1e-4 || Math.abs((sp[1] ?? 1) - 1) > 1e-4 || Math.abs((sp[2] ?? 1) - 1) > 1e-4))
          || l.bakedVertexLight || l.vertexIrradiance || l.hashedAlpha
          || l.lightmapUv1 || l.depthTest === false || l.depthWrite != null || l.colorWrite === false || l.blending !== 'normal'
          || l.blend || l.wireframe || l.billboard || l.stencil || l.polygonOffset || l.clipPlanes?.length > 0
          || l.geometricAA === false || l.clearcoatMode === 'additive' || l.relief === 'pom'
          || Math.abs((l.ior ?? 1.5) - 1.5) > 1e-4) return false;
    }
    return true;
  }

  /** Update RTE Float64 camera-relative origin; re-uploads instance translations shifted in f64 when origin changes. */
  setRteOrigin(ox, oy, oz) {
    const o = this.rteOrigin;
    if (o[0] === ox && o[1] === oy && o[2] === oz) return false;
    if (this._dirtyPosPlans.size) this.flushPendingPositions();
    o[0] = ox; o[1] = oy; o[2] = oz;
    for (const r of this.records) if (r.slot >= 0) { this.writeTransform(r); this.instances.touch(r.slot); }
    // An offscreen view can temporarily filter this.scatter. Rebase every
    // layer so excluded and hidden records remain valid when shown again.
    if (this._allScatter.length) {
      for (const s of this._allScatter) this.uploadScatter(s);
      this.scatterVersion++;
    }
    return true;
  }

  /** O(1) add into existing static group OR tail-append new static group when instance slab has capacity (P-18). */
  added(r) {
    if (this.listsDirty || !this.lists || !r.visible || r.subRecords || (r.renderOrder !== 0 && !this.hasRenderOrder) || (r.layerMask !== 1 && !this.hasCustomLayers)) return false;
    const g = this.groupOf(r);
    if (g.single || g.dead || g.sk) return false;
    if (g.items) {
      if (g.records.length >= g.cap) return false;
      const slot = g.first + g.records.length;
      r.groupIndex = g.records.length;
      r.slot = slot;
      g.records.push(r);
      if (r.material?.look?.wind > 0.001) g.hasWind = true;
      this.writeInstance(r);
      for (const it of g.items) { it.n = g.records.length; it.hasWind = Boolean(g.hasWind); }
      if (isPickPipe(g.pick)) this.triangles += Math.round(g.mesh.count / 3);
      if (g.list === 'main' && !g.sk && !g.uniforms) this.opaqueInstanceCount++;
      this.bundlesDirty = true;
      this.cullDirty = true;
      this._layoutVer++;
      return true;
    }
    // Brand-new static group (e.g. unique mesh in P-18 add_object_cost / chunk swaps): O(1) reuse freed group slot or tail-append!
    const reused = this._freeGroups.length ? this._freeGroups.pop() : null;
    if (reused) {
      g.first = reused.first;
      g.cap = reused.cap;
    } else {
      if (this._nextSlot >= this.instances.units) return false;
      const slack = Math.min(4, this.instances.units - this._nextSlot - 1);
      g.first = this._nextSlot;
      g.cap = 1 + slack;
      this._nextSlot += g.cap;
    }
    r.groupIndex = 0;
    r.slot = g.first;
    g.records.push(r);
    g.hasWind = Boolean(r.material?.look?.wind > 0.001);
    this.writeInstance(r);
    for (let k = 1; k < g.cap; k++) { this.instances.u32[(g.first + k) * INST + 14] = 0; this.instances.touch(g.first + k); }
    const item = this._mkItem(g, r, 1, g.hasWind), drawn = this._mkDrawn(g, item);
    const items = [];
    const insertGrouped = (arr, entry) => {
      let at = arr.length;
      for (let i = arr.length - 1; i >= 0; i--) if (arr[i].pipe === entry.pipe) { at = i + 1; break; }
      arr.splice(at, 0, entry);
      return entry;
    };
    if (g.list === 'main') { if (g.pipe) items.push(insertGrouped(this.lists.main, drawn)); }
    else { this.lists[g.list].push(drawn); items.push(drawn); }
    if (g.list === 'overlay') this.hasOverlay = true;
    if (g.noBundle) this.hasStencil = true;
    if (g.shadow) items.push(insertGrouped(this.lists.shadow, { ...item, pipe: g.shadow }));
    if (g.pick) items.push(g.list === 'overlay' ? (this.lists.pick.push({ ...item, pipe: g.pick }), this.lists.pick.at(-1)) : insertGrouped(this.lists.pick, { ...item, pipe: g.pick }));
    g.items = items;
    if (isPickPipe(g.pick)) this.triangles += Math.round(g.mesh.count / 3);
    if (g.list === 'main' && !g.sk && !g.uniforms) this.opaqueInstanceCount++;
    this.bundlesDirty = true;
    this.cullDirty = true;
    this._layoutVer++;
    return true;
  }

  /** O(1) swap-with-last removal inside static batch group (P-19). */
  removed(r) {
    if (this._dirtyPosPlans.size) this.flushPendingPositions();
    this.freeMorph(r);
    if (r.subRecords) { for (const s of r.subRecords) this.dropSlice(s); return false; }
    const g = r.group;
    if (this.listsDirty || !this.lists || !g || g.single || g.dead || g.sk || !g.items || r.slot < 0 || r.groupIndex < 0) return false;
    const idx = r.groupIndex;
    if (g.records[idx] !== r) return false;
    const wasVisible = r.visible;
    const last = g.records.pop();
    if (idx < g.records.length) {
      g.records[idx] = last;
      last.groupIndex = idx;
      last.slot = r.slot;
      this.writeInstance(last);
    }
    const vacated = g.first + g.records.length;
    this.instances.u32[vacated * INST + 14] = 0;
    this.instances.touch(vacated);
    r.slot = -1; r.groupIndex = -1; r._fastBit = 0;
    for (const it of g.items) it.n = g.records.length;
    if (wasVisible && isPickPipe(g.pick)) this.triangles = Math.max(0, this.triangles - Math.round(g.mesh.count / 3));
    if (g.list === 'main' && !g.sk && !g.uniforms) this.opaqueInstanceCount = Math.max(0, this.opaqueInstanceCount - 1);
    if (g.records.length === 0) {
      // Remove empty group cleanly and recycle its slot block so repeated chunk/add/remove cycles stay O(1) with 0 buffer growth!
      g.dead = true;
      if (g.first + g.cap === this._nextSlot) this._nextSlot = g.first;
      else if (g.cap > 0) this._freeGroups.push({ first: g.first, cap: g.cap });
      for (const [k, v] of this.groups) if (v === g) { this.groups.delete(k); break; }
      for (const listName of ['main', 'shadow', 'pick', 'water', 'glass', 'blend', 'wboit', 'lines', 'points', 'overlay']) {
        const arr = this.lists[listName];
        if (!arr) continue;
        for (let i = arr.length - 1; i >= 0; i--) if (g.items.includes(arr[i])) arr.splice(i, 1);
      }
    }
    this.bundlesDirty = true;
    this.cullDirty = true;
    this._layoutVer++;
    return true;
  }

  /** O(1) GPU visibility bitflag toggle (P-20) — zero list rebuild, render bundles stay valid! */
  visibilityChanged(r, visible) {
    if (this.listsDirty || !this.lists || r.slot < 0) return false;
    const o = r.slot * INST;
    if (visible) this.instances.u32[o + 14] |= 1;
    else this.instances.u32[o + 14] &= ~1;
    this.instances.touch(r.slot);
    if (isPickPipe(r.group?.pick)) this.triangles = Math.max(0, this.triangles + (visible ? 1 : -1) * Math.round((r.sliceMesh ?? r.mesh).count / 3));
    return true;
  }

  /** Inline-sized zero-allocation translation fast path (P-01 / P-23 10k moving objects); cold cases delegate to `_moveSlow`. */
  move(r, tm) {
    if (this._dirtyPosPlans.size) this.flushPendingPositions();
    if (r._fastBit === 1 && tm !== null && typeof tm === 'object') {
      const p = tm.pos, rot = tm.rot, sc = tm.scale;
      if (p !== undefined && p.length === 3 && tm.quat == null && tm.matrix == null && tm.length === undefined
          && tm.position === undefined && tm.translation === undefined && tm.rotation === undefined && tm.quaternion === undefined
          && (rot == null || (rot.length === 3 && rot[0] === 0 && rot[1] === 0 && rot[2] === 0))
          && (sc == null || sc === 1 || (sc.length === 3 && sc[0] === 1 && sc[1] === 1 && sc[2] === 1))) {
        const x = p[0], y = p[1], z = p[2];
        if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
          const tp = r._tPos; tp[0] = x; tp[1] = y; tp[2] = z;
          const p64 = r.pos64; p64[0] = x; p64[1] = y; p64[2] = z;
          const inst = this.instances, f = inst.f32, slot = r.slot, off = slot * INST, rte = this.rteOrigin;
          f[off + 3] = x - rte[0]; f[off + 7] = y - rte[1]; f[off + 11] = z - rte[2];
          inst.dirtyWords[slot >> 11] |= 1 << ((slot >> 6) & 31); inst.dirtyAny = true;
          return true;
        }
      }
    }
    return this._moveSlow(r, tm);
  }

  _moveSlow(r, tm) {
    if (r._fastTrs && r._idRS && r.slot >= 0 && tm !== null && typeof tm === 'object') {
      const p = tm.pos, rot = tm.rot, sc = tm.scale;
      if (p != null && p.length === 3 && tm.quat == null && tm.matrix == null && tm.length === undefined
          && tm.position === undefined && tm.translation === undefined && tm.rotation === undefined && tm.quaternion === undefined
          && (rot == null || (rot.length === 3 && rot[0] === 0 && rot[1] === 0 && rot[2] === 0))
          && (sc == null || sc === 1 || (sc.length === 3 && sc[0] === 1 && sc[1] === 1 && sc[2] === 1))) {
        const x = p[0], y = p[1], z = p[2];
        if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) return this._movePosSlow(r, x, y, z);
      }
    }
    return super.move(r, tm);
  }

  /** Fast numeric position-only update (`updateTransformXYZ` / `updatePositions`). */
  movePosOnly(r, x, y, z) {
    if (this._dirtyPosPlans.size) this.flushPendingPositions();
    if (r._fastBit === 1 && Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
      const tp = r._tPos; tp[0] = x; tp[1] = y; tp[2] = z;
      const p64 = r.pos64; p64[0] = x; p64[1] = y; p64[2] = z;
      const inst = this.instances, f = inst.f32, slot = r.slot, off = slot * INST, rte = this.rteOrigin;
      f[off + 3] = x - rte[0]; f[off + 7] = y - rte[1]; f[off + 11] = z - rte[2];
      inst.dirtyWords[slot >> 11] |= 1 << ((slot >> 6) & 31); inst.dirtyAny = true;
      return true;
    }
    return this._movePosSlow(r, x, y, z);
  }

  _movePosSlow(r, x, y, z) {
    if (r._fastTrs && r.slot >= 0 && Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
      const t = r.obj.transform;
      if (r._posOwned) { const tp = r._tPos ?? t.pos; tp[0] = x; tp[1] = y; tp[2] = z; r._tPos = tp; }
      else { t.pos = [x, y, z]; r._tPos = t.pos; r._posOwned = true; }
      if (r._idRS && r._zeroLc && !r.castShadow) r._fastBit = 1;
      const p64 = r.pos64; p64[0] = x; p64[1] = y; p64[2] = z;
      if (!r._zeroLc) { const o = r.center; o[0] = r._lc0 + x; o[1] = r._lc1 + y; o[2] = r._lc2 + z; }
      const inst = this.instances, f = inst.f32, slot = r.slot, off = slot * INST, rte = this.rteOrigin;
      f[off + 3] = x - rte[0]; f[off + 7] = y - rte[1]; f[off + 11] = z - rte[2];
      inst.dirtyWords[slot >> 11] |= 1 << ((slot >> 6) & 31); inst.dirtyAny = true;
      if (r.visible && r.castShadow) { const o = r.center, q = r.radius; this.growShadowBox(o[0] - q, o[1] - q, o[2] - q, o[0] + q, o[1] + q, o[2] + q, r.layerMask); }
      return true;
    }
    return super.movePosOnly(r, x, y, z);
  }

  /** WeakMap-cached flat-slab batch position update (P-01 / P-23 / shadowed Bench A in ~0.05 ms CPU!). */
  movePosBatch(ids, xyz) {
    const n = Math.min(ids.length, (xyz.length / 3) | 0);
    if (n <= 0) return 0;
    let plan = this._posPlans.get(ids);
    if (!plan || plan.ver !== this._layoutVer || plan.n !== n) {
      const byId = this.records.byId;
      const slots = new Int32Array(n), p64s = new Array(n), tPos = new Array(n), mats = new Array(n);
      const pageSet = new Set();
      let allFast = true, hasShadow = false, shadowMask = 0, maxRadius = 0;
      for (let i = 0; i < n; i++) {
        const id = ids[i];
        const r = typeof id === 'string' ? byId.get(id) : null;
        if (!r || r.slot < 0 || !r._fastTrs || !r._zeroLc) { allFast = false; break; }
        if (!r._posOwned) {
          const p64 = r.pos64;
          r.obj.transform.pos = [p64[0], p64[1], p64[2]];
          r._tPos = r.obj.transform.pos;
          r._posOwned = true;
        }
        if (r._idRS && !r.castShadow) r._fastBit = 1;
        // The cached plan may outlive visibility changes.
        if (r.castShadow) {
          hasShadow = true;
          shadowMask |= r.layerMask ?? 1;
          if (r.radius > maxRadius) maxRadius = r.radius;
        }
        slots[i] = r.slot * INST;
        p64s[i] = r.pos64;
        tPos[i] = r._tPos;
        mats[i] = r.matrix;
        pageSet.add(r.slot >> PAGE_SHIFT);
      }
      const dirtyPages = Int32Array.from(pageSet);
      plan = { ver: this._layoutVer, n, slots, p64s, tPos, mats, dirtyPages, allFast, hasShadow, shadowMask, maxRadius };
      this._posPlans.set(ids, plan);
    }
    if (plan.allFast) {
      const slots = plan.slots, p64s = plan.p64s, tPos = plan.tPos, inst = this.instances, f = inst.f32, rte = this.rteOrigin;
      const r0 = rte[0], r1 = rte[1], r2 = rte[2], hasShadow = plan.hasShadow;
      let moved = 0, mnX = Infinity, mnY = Infinity, mnZ = Infinity, mxX = -Infinity, mxY = -Infinity, mxZ = -Infinity;
      if (r0 === 0 && r1 === 0 && r2 === 0 && n > 256) {
        // Flat-slab GPU-only write for large moving batches (P-01 / P-23 / Bench A shadowed): skips scattered heap
        // dereferences, syncing back lazily on flushPendingPositions() before RTE/layout/CPU reads (~10x faster CPU!).
        if (hasShadow) {
          for (let i = 0, j = 0; i < n; i++, j += 3) {
            const x = xyz[j], y = xyz[j + 1], z = xyz[j + 2];
            if ((x + y + z) * 0 === 0) {
              const off = slots[i];
              f[off + 3] = x; f[off + 7] = y; f[off + 11] = z;
              if (x < mnX) mnX = x; if (x > mxX) mxX = x;
              if (y < mnY) mnY = y; if (y > mxY) mxY = y;
              if (z < mnZ) mnZ = z; if (z > mxZ) mxZ = z;
              moved++;
            }
          }
        } else {
          for (let i = 0, j = 0; i < n; i++, j += 3) {
            const x = xyz[j], y = xyz[j + 1], z = xyz[j + 2];
            if ((x + y + z) * 0 === 0) {
              const off = slots[i];
              f[off + 3] = x; f[off + 7] = y; f[off + 11] = z;
              moved++;
            }
          }
        }
        if (moved > 0) { plan.dirty = true; this._dirtyPosPlans.add(plan); }
      } else {
        const mats = plan.mats;
        for (let i = 0, j = 0; i < n; i++, j += 3) {
          const x = xyz[j], y = xyz[j + 1], z = xyz[j + 2];
          if ((x + y + z) * 0 === 0) {
            const off = slots[i];
            f[off + 3] = x - r0; f[off + 7] = y - r1; f[off + 11] = z - r2;
            const p64 = p64s[i], tp = tPos[i], m = mats[i];
            p64[0] = x; p64[1] = y; p64[2] = z;
            tp[0] = x; tp[1] = y; tp[2] = z;
            m[12] = x; m[13] = y; m[14] = z;
            if (hasShadow) {
              if (x < mnX) mnX = x; if (x > mxX) mxX = x;
              if (y < mnY) mnY = y; if (y > mxY) mxY = y;
              if (z < mnZ) mnZ = z; if (z > mxZ) mxZ = z;
            }
            moved++;
          }
        }
      }
      if (moved > 0) {
        const dw = inst.dirtyWords, dp = plan.dirtyPages;
        for (let i = 0; i < dp.length; i++) { const p = dp[i]; dw[p >> 5] |= 1 << (p & 31); }
        inst.dirtyAny = true;
        if (hasShadow) { const q = plan.maxRadius; this.growShadowBox(mnX - q, mnY - q, mnZ - q, mxX + q, mxY + q, mxZ + q, plan.shadowMask); }
      }
      return moved;
    }
    const recs = this.records;
    let moved = 0;
    for (let i = 0, j = 0; i < n; i++, j += 3) {
      const id = ids[i], r = typeof id === 'string' ? recs.getById(id) : recs.find(id);
      if (r !== undefined && this.movePosOnly(r, xyz[j], xyz[j + 1], xyz[j + 2])) moved++;
    }
    return moved;
  }

  moved(r, flipped) {
    if (flipped) { r.group = null; this.listsDirty = true; this.bundlesDirty = true; this.cullDirty = true; }
    this._layoutVer++;
    if (r.slot >= 0) { this.writeTransform(r); this.instances.touch(r.slot); }
  }
  /** Translation-only fast instance upload (only touches m0.w, m1.w, m2.w — P-01 / P-23). */
  movedFast(r) {
    if (r.slot >= 0) {
      const f = this.instances.f32, o = r.slot * INST, p64 = r.pos64, rte = this.rteOrigin;
      f[o + 3] = p64[0] - rte[0];
      f[o + 7] = p64[1] - rte[1];
      f[o + 11] = p64[2] - rte[2];
      this.instances.touch(r.slot);
    }
  }
  /** A material group stops drawing its part of a mesh. The last one to do so gives the edges back. */
  dropSlice(sub) {
    const x = sub.sliceMesh;
    sub.sliceMesh = sub.group = null;
    if (!x || --x.users > 0) return;
    this.indices.release(x.wireFirstIndex, x.wireCount);
    Object.getPrototypeOf(x).slices.delete(`${x.sliceStart}:${x.count}`);
  }
  remeshed(r) { r.group = null; for (const s of r.subRecords ?? []) this.dropSlice(s); this.bundlesDirty = true; this.cullDirty = true; this._layoutVer++; }
  rescattered(s) { this.scatterVersion++; if (s) this.writeScatterDraw(s); }

  writeTransform(r) {
    const f = this.instances.f32, o = r.slot * INST, m = r.matrix, p64 = r.pos64, rte = this.rteOrigin;
    f[o] = m[0]; f[o + 1] = m[4]; f[o + 2] = m[8]; f[o + 3] = p64[0] - rte[0];
    f[o + 4] = m[1]; f[o + 5] = m[5]; f[o + 6] = m[9]; f[o + 7] = p64[1] - rte[1];
    f[o + 8] = m[2]; f[o + 9] = m[6]; f[o + 10] = m[10]; f[o + 11] = p64[2] - rte[2];
  }
  writeInstance(r) {
    const u = this.instances.u32, o = r.slot * INST;
    this.writeTransform(r);
    const crowdSk = Boolean(r.skin && r.group?.sk && !r.group.single);
    u[o + 12] = crowdSk ? ((((r.skin.at * 4) & 0xfffff) | ((Math.min(r.skin.joints, 4095) & 0xfff) << 20)) >>> 0) : 0;
    u[o + 13] = r.material.slot; u[o + 14] = (r.visible ? 1 : 0) | (r.castShadow ? 2 : 0) | (r.receiveShadow ? 4 : 0); u[o + 15] = r.pickId;
    this.instances.touch(r.slot);
  }

  // --- scatter layers ---

  // Keep the original positions alongside the already resolved material/pick
  // IDs. Deriving each upload from those positions avoids f32 precision loss
  // when a distant camera returns to the original sector. The culler, draw,
  // shadow and pick passes all read this same storage buffer.
  uploadScatter(s, words = s.words, recordOffset = 0) {
    if (words !== s.words) s.words.set(words, recordOffset * 8);
    const origin = this.rteOrigin, ox = origin[0], oy = origin[1], oz = origin[2];
    const q = this.device.queue, offset = recordOffset * 32;
    if (ox === 0 && oy === 0 && oz === 0) {
      q.writeBuffer(s.records, offset, words);
      return;
    }
    // Limit scratch space to 1 MiB per scene, reused across layers and
    // crossings. Copy as u32 to preserve arbitrary packed bit patterns.
    const size = Math.min(words.length, 262144);
    if (!this._scatterScratch || this._scatterScratch.length < size) {
      this._scatterScratch = new Uint32Array(Math.max(1024, 2 ** Math.ceil(Math.log2(size))));
      this._scatterFloats = new Float32Array(this._scatterScratch.buffer);
    }
    const scratch = this._scatterScratch, floats = this._scatterFloats;
    for (let at = 0; at < words.length; at += scratch.length) {
      const count = Math.min(words.length - at, scratch.length);
      scratch.set(words.subarray(at, at + count));
      for (let i = 0; i < count; i += 8) {
        floats[i] -= ox; floats[i + 1] -= oy; floats[i + 2] -= oz;
      }
      q.writeBuffer(s.records, offset + at * 4, scratch.subarray(0, count));
    }
  }

  loadScatter(layers) {
    const made = super.loadScatter(layers);
    for (const s of made) for (let k = 6; k < s.words.length; k += 8) s.words[k] = (s.named.get(s.words[k] >>> 16).slot << 16) | (s.words[k] & 0xffff);
    this.numberScatter(made);
    const { STORAGE, INDIRECT, UNIFORM, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
    const group = (layout, ...bindings) => this.device.createBindGroup({ layout, entries: bindings.map((resource, binding) => ({ binding, resource })) });
    // Each fixed-offset bind group sees one CU struct. The whole allocation can
    // exceed maxUniformBufferBindingSize because each binding is just 144 B.
    const alignment = this.device.limits?.minUniformBufferOffsetAlignment || SLOT;
    const stride = Math.ceil(CULL_UNIFORM_BYTES / alignment) * alignment;
    const bytes = (made.length - 1) * stride + CULL_UNIFORM_BYTES;
    const atlas = this.scatterCullAtlas = made.length > 1 && bytes <= (this.device.limits?.maxBufferSize ?? 268435456)
      ? { buffer: this.makeBuffer(bytes, UNIFORM | COPY_DST, null, 'scatter-cull-uniforms'), data: new ArrayBuffer(bytes) }
      : null;
    for (const [i, s] of made.entries()) {
      s.records = this.makeBuffer(s.words.byteLength, STORAGE | COPY_DST);
      this.uploadScatter(s);
      s.visibleIndices = this.makeBuffer(s.count * 4, STORAGE);
      s.drawReset = this.makeBuffer(20, COPY_SRC | COPY_DST); s.draw = this.makeBuffer(20, INDIRECT | STORAGE | COPY_DST | COPY_SRC);
      s.readback = this.makeBuffer(20, MAP_READ | COPY_DST);
      s.cull = atlas?.buffer ?? this.makeBuffer(CULL_UNIFORM_BYTES, UNIFORM | COPY_DST);
      s.cullOffset = atlas ? i * stride : 0;
      if (atlas) {
        s.cullF = new Float32Array(atlas.data, s.cullOffset, CULL_UNIFORM_BYTES / 4);
        s.cullI = new Int32Array(atlas.data, s.cullOffset, CULL_UNIFORM_BYTES / 4);
      }
      const cull = { buffer: s.cull, offset: s.cullOffset, size: CULL_UNIFORM_BYTES };
      const records = { buffer: s.records }, indices = { buffer: s.visibleIndices };
      s.cullGroup = group(this.layouts.cl, cull, records, indices, { buffer: s.draw });
      s.drawGroup = group(this.layouts.sc, records, indices);
      s.shadowGroup = group(this.layouts.ss, records, cull);
      this.writeScatterDraw(s);
    }
    this.scatterVersion++;
    this._allScatter = made;
    return made;
  }
  closeScatter(s) { for (const b of scatterBuffers(s)) b.destroy(); }

  writeScatterDraw(s) {
    const draw = new Int32Array([s.mesh.count, 0, s.mesh.firstIndex, s.mesh.baseVertex, 0]);
    this.device.queue.writeBuffer(s.drawReset, 0, draw); this.device.queue.writeBuffer(s.draw, 0, draw);
  }

  numberScatter(made) {
    let at = 0, fits = true;
    for (const s of [...made].sort((a, b) => a.count - b.count)) { s.pickAt = at; fits = at <= 0xffff; at += Math.min(s.count, 65536); }
    made.forEach((s, layer) => {
      s.exactPick = fits; if (!fits) s.pickAt = layer;
      for (let k = 0; k < s.count; k++) { const o = k * 8 + 6; s.words[o] = (s.words[o] & 0xffff0000) | ((fits ? s.pickAt : layer - k) & 0xffff); }
    });
  }

  pickedScatter(id) {
    const n = id - SCATTER_PICK_BASE;
    if (n < 0 || n >= SCATTER_PICK_COUNT) return null;
    const s = this.scatter.find((x) => (x.exactPick ? n >= x.pickAt && n < x.pickAt + Math.min(x.count, 65536) : n % 65536 === x.pickAt));
    return s ? [s, s.exactPick && s.count <= 65536 ? n - s.pickAt : null] : null;
  }

  // --- draw lists ---

  regroup(test = () => true) {
    for (const r of this.records) {
      if (r.subRecords) { for (const s of r.subRecords) if (test(s)) s.group = null; }
      else if (test(r)) r.group = null;
    }
    this.listsDirty = this.boundsDirty = this.bundlesDirty = this.cullDirty = true;
  }

  groupOf(r) {
    if (r.group && !r.group.dead) return r.group;
    const { material: m } = r, mesh = r.sliceMesh ?? r.mesh, l = m.look, { kind, twoSided, holes, cut } = classify(r.layer ?? l.layer, l);
    const depthTest = l.depthTest !== false, customBlend = l.blending !== 'normal' || Boolean(l.blend);
    const isSprite = Boolean(l.billboard) || r.topology === 'sprite', line = isSprite ? null : LINES[r.topology];
    const isPoint = line === 'pPoint', isLine = line === 'pLine' || line === 'pLineStrip';
    const sk = mesh.deforms && !line && !isSprite, cw = r.mirrored ? 'CW' : '', S = sk ? 'S' : '';
    const variant = (kind === 'blend' || kind === 'wboit') ? (twoSided ? 'blendDS' : 'blend') : kind === 'cutout' ? (holes ? 'cutout' : 'both') : 'opaque';
    const ro = r.renderOrder || 0, lm = r.layerMask ?? 1;
    // Crowd-instance opaque/cutout skinned meshes without morph targets via per-instance joint offset in `ids.x` (`35.05`)!
    const g = {
      dead: false, single: Boolean(sk && (mesh.targets.length > 0 || mesh.hasCsrMorph || mesh.hasCsrSkin)), mesh, sk, hasWind: false, hasDynamicVtx: false, list: 'main', pipe: `p${S}${SHORT[variant]}${cw}`,
      back: null, shadow: null, zPre: null, pick: `pk${S}${cut ? 'C' : cw}`, uniforms: null, records: [], items: null, first: 0, cap: 0,
      renderOrder: ro, layerMask: lm, isSprite: false, wireframe: false, noBundle: Boolean(l.stencil), stencilRef: l.stencil ? ((l.stencil.reference ?? 0) & 0xff) : 0,
    };
    const wireDisplaced = (own, allowShadow, allowZPre) => {
      if (!own || !hasFieldVertex(l.fieldGraph)) return;
      g.hasDynamicVtx = hasDynamicFieldVtx(l.fieldGraph);
      g.pick = own.name(cut ? 'pkC' : `pk${cw}`);
      if (allowShadow && r.castShadow) g.shadow = own.name(kind === 'cutout' ? `sh${SHORT[variant]}` : `shO${cw}`);
      if (allowZPre && !sk && !holes) g.zPre = own.name(variant === 'opaque' ? `zPreO${cw}` : 'zPreD');
    };
    let key = g.pipe;
    if (l.fieldGraph?.wgsl && (line || isSprite || kind === 'glass' || kind === 'water')) refuse(`"${r.id}": ${line || isSprite ? 'lines and points' : kind} cannot be drawn with a defineMaterial() shader; the plain settings of material "${m.label}" are used.`);
    if ((isLine || isPoint) && (kind === 'glass' || kind === 'water')) refuse(`"${r.id}": lines and points are always drawn solid.`);
    if (isLine || (!isPoint && !isSprite && l.wireframe)) {
      g.pipe = isLine ? line : (sk ? 'pSLine' : 'pWire'); g.wireframe = !isLine; g.pick = g.pipe; g.list = depthTest ? 'lines' : 'overlay'; key = `${g.pipe}:${m.slot}`;
      if (mesh.indexFormat === 'uint16') this._promoteToU32Indices(r.mesh);
      this.hasLines = true; const lp = this.onLinesNeeded?.(); if (lp) this.waits.add(lp);
    } else if (isPoint || isSprite) {
      g.pipe = isSprite ? 'pSprite' : 'pPoint'; g.isSprite = isSprite; g.pick = g.pipe; g.list = depthTest ? 'points' : 'overlay';
      key = `${g.pipe}:${m.slot}`;
      this.hasPoints = true; const pp = this.onPointsNeeded?.(); if (pp) this.waits.add(pp);
    } else if (!depthTest) {
      g.list = 'overlay'; g.single = true;
      const bv = (kind === 'blend' || kind === 'wboit' || customBlend) ? (twoSided ? 'blendDS' : 'blend') : (variant === 'both' ? 'cutout' : variant);
      const own = l.fieldGraph?.wgsl && kind !== 'water' && kind !== 'glass' ? this.ownPipes(m, sk ? 'skinned' : 'mesh') : null;
      if (own) { g.pipe = own.name(bv + cw); g.uniforms = m.uniformGroup; key = `${g.pipe}${g.uniforms ? m.slot : ''}`; wireDisplaced(own, false, false); }
      else if (kind === 'blend' || kind === 'wboit' || customBlend) g.pipe = `p${S}${SHORT[twoSided ? 'blendDS' : 'blend']}${cw}`;
    } else if (kind === 'water' && !sk) { g.list = 'water'; g.pipe = key = 'w'; }
    else if (kind === 'glass') { g.list = 'glass'; g.single = true; g.back = `g${S}B${cw}`; g.pipe = `g${S}F${cw}`; }
    else if (kind === 'shadow-catcher' && !sk) { g.list = 'blend'; g.pipe = key = twoSided ? 'shCatchDS' : `shCatch${cw}`; g.shadow = null; }
    else if (customBlend) {
      g.list = 'blend'; g.single = true;
      const bv = twoSided ? 'blendDS' : 'blend';
      const own = l.fieldGraph?.wgsl ? this.ownPipes(m, sk ? 'skinned' : 'mesh') : null;
      if (own) { g.pipe = own.name(bv + cw); g.uniforms = m.uniformGroup; key = `${g.pipe}${g.uniforms ? m.slot : ''}`; wireDisplaced(own, false, false); }
      else g.pipe = `p${S}${SHORT[bv]}${cw}`;
    }
    else if (kind === 'wboit' && (this.useWboit || r.layer === 'wboit' || m.source?.layer === 'wboit' || r.obj.wboit || m.source?.wboit)) {
      g.list = 'wboit';
      const own = l.fieldGraph?.wgsl ? this.ownPipes(m, sk ? 'skinned' : 'mesh') : null;
      if (own) { g.pipe = own.name(`wboit${cw}`); g.uniforms = m.uniformGroup; key = `${g.pipe}${g.uniforms ? m.slot : ''}`; wireDisplaced(own, false, false); }
      else { g.pipe = key = `wboit${S}${cw}`; }
      this.need('wboitRes');
    }
    else {
      if (kind === 'blend' || kind === 'wboit') { g.list = 'blend'; g.single = true; }
      else if (r.castShadow) g.shadow = `sh${S}${kind === 'cutout' ? SHORT[variant] : `O${cw}`}`;
      const own = l.fieldGraph?.wgsl && kind !== 'water' ? this.ownPipes(m, sk ? 'skinned' : 'mesh') : null;
      if (own) {
        g.pipe = own.name((variant === 'both' ? 'cutout' : variant) + cw); g.uniforms = m.uniformGroup; key = `${g.pipe}${g.uniforms ? m.slot : ''}`;
        if (hasFieldVertex(l.fieldGraph)) {
          wireDisplaced(own, kind !== 'blend' && kind !== 'wboit', kind !== 'blend' && kind !== 'wboit');
        } else if (kind !== 'blend' && kind !== 'wboit' && !sk && !holes && !l.hashedAlpha) {
          // Still, solid, code-made (defineMaterial) opaque meshes share the standard vertex-only early depth pass.
          g.zPre = variant === 'opaque' ? `zPreO${cw}` : 'zPreD';
        }
      }
    }
    if (g.list === 'overlay') this.hasOverlay = true;
    if (g.noBundle) this.hasStencil = true;
    if (!g.single) {
      const sl = r.sliceStart != null ? `@${r.sliceStart}:${r.sliceCount}` : '';
      const ord = this.hasRenderOrder ? `o${ro}` : '', lay = this.hasCustomLayers ? `l${lm}` : '';
      key = `${r.mesh.id}${sl} ${key}${stateKeyOf(m)} ${g.shadow} ${g.pick}${ord}${lay}`;
      const known = this.groups.get(key);
      if (known && known.uniforms === g.uniforms && known.mesh === mesh) return (r.group = known);
      if (known) known.dead = true;
      this.groups.set(key, g);
    }
    if (g.pipe !== 'pSprite' && g.pipe !== 'pWire') this.need(g.back, g.pipe, g.shadow);
    return (r.group = g);
  }

  need(...pipes) { this.waits.add(this.startPipes(pipes.filter(Boolean))); }

  ownPipes(m, mode) {
    const fg = m.look.fieldGraph;
    const ns = m.look.normalSpace ?? fg?.normalSpace ?? 'tangent';
    const hu = m.look.heightUnits ?? fg?.heightUnits ?? 'normalized';
    const eff = fg && (ns !== (fg.normalSpace ?? 'tangent') || hu !== (fg.heightUnits ?? 'normalized'))
      ? { ...fg, normalSpace: ns, heightUnits: hu, hash: `${fg.hash ?? fg.wgsl}|ns:${ns}|hu:${hu}` }
      : fg;
    const own = this.fieldPipes(eff, mode, m.label);
    if (own) this.waits.add(own.ready);
    return own;
  }

  dressScatter(s) {
    const m = s.material.look, { kind, holes, cut } = classify(s.layer ?? m.layer, m), how = holes ? 'C' : cut ? 'D' : 'O';
    if (kind !== 'opaque' && kind !== 'cutout') refuse(`Scatter layer "${s.id}" cannot be drawn as "${kind === 'blend' ? 'wboit' : kind}"; it is drawn opaque.`);
    const own = m.fieldGraph?.wgsl ? this.ownPipes(s.material, 'scatter') : null;
    const hasVtx = Boolean(own && hasFieldVertex(m.fieldGraph));
    s.pipe = own ? own.name(cut ? 'cutout' : 'opaque') : s.leafLighting ? 'pScLeaf' : `pSc${how}`; s.uniformGroup = own ? s.material.uniformGroup : null;
    s.shadow = s.castShadow ? (hasVtx ? own.name(`sh${how}`) : `shSc${how}`) : null;
    s.pick = hasVtx ? own.name(cut ? 'pkC' : 'pkO') : (cut ? 'pkScC' : 'pkScO');
    s.hasDynamicVtx = hasVtx && hasDynamicFieldVtx(m.fieldGraph);
    this.need('cull', s.pipe, s.shadow);
  }

  _mkItem(g, r, n, hasWind) { return { mesh: g.mesh, sk: g.sk, crowdSkin: Boolean(g.sk && !g.single), hasWind, ...(g.hasDynamicVtx ? { hasDynamicVtx: true } : null), r, first: r.slot, n, uniforms: g.uniforms, renderOrder: g.renderOrder, layerMask: g.layerMask }; }
  _mkDrawn(g, item) { return { ...item, pipe: g.pipe, back: g.back, ...(g.zPre ? { zPre: g.zPre } : null), ...(g.isSprite ? { isSprite: true } : null), ...(g.wireframe ? { wireframe: true } : null), ...(g.noBundle ? { noBundle: true, stencilRef: g.stencilRef } : null) }; }

  getPickLayerMasks() {
    const v = this.pickLayerMasksVersion;
    if (!this.hasCustomLayers) return { data: DEFAULT_PICK_MASKS, version: v };
    if (this._pickMasks && this._pickMasksVer === v) return { data: this._pickMasks, version: v };
    let mx = 0;
    for (const r of this.records) {
      mx = Math.max(mx, r.pickId & 0xfffff);
      if (r.subRecords) for (const s of r.subRecords) mx = Math.max(mx, s.pickId & 0xfffff);
    }
    for (const s of this.scatter) if (s.layerMask !== 1) mx = Math.max(mx, Math.min(0xfffff, (s.pickAt + s.count) & 0xfffff));
    const arr = new Uint32Array(mx + 1).fill(1);
    for (const r of this.records) {
      arr[r.pickId & 0xfffff] = r.layerMask >>> 0;
      if (r.subRecords) for (const s of r.subRecords) arr[s.pickId & 0xfffff] = r.layerMask >>> 0;
    }
    for (const s of this.scatter) if (s.layerMask !== 1) arr.fill(s.layerMask >>> 0, s.pickAt & 0xfffff, Math.min(arr.length, (s.pickAt + s.count) & 0xfffff));
    return { data: (this._pickMasks = arr), version: (this._pickMasksVer = v) };
  }

  buildLists() {
    if (this._dirtyPosPlans.size) this.flushPendingPositions();
    const active = [], singles = [], by = { main: new Map(), shadow: new Map(), pick: new Map() }, lists = { water: [], glass: [], blend: [], wboit: [], lines: [], points: [], overlay: [] };
    let needed = 0, next = 0, tris = 0, opqInst = 0, hasRO = false, hasCL = false;
    this.hasLines = this.hasPoints = this.hasOverlay = this.hasStencil = false;
    for (const r of this.records) {
      if (!r.visible) continue;
      if (r.renderOrder !== 0) hasRO = true;
      if (r.layerMask !== 1) hasCL = true;
    }
    for (const s of this.scatter) if (!s.hidden && s.layerMask !== 1) hasCL = true;
    if (hasCL !== this.hasCustomLayers) this.pickLayerMasksVersion++;
    this.hasRenderOrder = hasRO; this.hasCustomLayers = hasCL;
    for (const g of this.groups.values()) { g.records.length = 0; g.items = null; }
    const visit = (r) => {
      const g = this.groupOf(r);
      if (g.pipe === 'pLine' || g.pipe === 'pLineStrip' || g.pipe === 'pSLine' || g.pipe === 'pWire') this.hasLines = true;
      if (g.pipe === 'pPoint' || g.pipe === 'pSprite') this.hasPoints = true;
      if (g.list === 'overlay') this.hasOverlay = true;
      if (g.noBundle) this.hasStencil = true;
      if (g.single) { singles.push(r); needed++; }
      else { if (!g.records.length) active.push(g); g.records.push(r); needed++; }
    };
    for (const r of this.records) {
      if (!r.visible) {
        r.slot = -1; r.groupIndex = -1; r._fastBit = 0;
        if (r.subRecords) for (const sub of r.subRecords) { sub.slot = -1; sub.groupIndex = -1; }
        continue;
      }
      if (r.subRecords) {
        r.slot = -1; r.groupIndex = -1; r._fastBit = 0;
        for (const sub of r.subRecords) {
          sub.mesh = r.mesh; sub.skin = r.skin; sub.morphSlot = r.morphSlot; sub.skinGroup = r.skinGroup;
          sub.sliceMesh ??= sliceOf(r.mesh, sub.sliceStart, sub.sliceCount);
          visit(sub);
        }
      } else visit(r);
    }
    // Allocate spare slots per static group + tail headroom so live addObject() appends in O(1) without rebuilding (P-18)!
    const SLACK = active.length <= 64 ? 16 : 4;
    needed += active.length * SLACK;
    for (const [k, g] of this.groups) if (!g.records.length) { g.dead = true; this.groups.delete(k); }
    if (needed + 64 > this.instances.units) this.instances.resize(Math.max(Math.ceil(needed * 1.5), needed + 64));

    const place = (r, gIdx) => {
      r.groupIndex = gIdx;
      if (r.slot !== next || r.group?.sk) { r.slot = next; this.writeInstance(r); }
      next++;
    };
    const list = (to, pipe, item) => {
      if (!pipe) return null;
      const entry = { ...item, pipe };
      const at = by[to].get(pipe);
      if (at) at.push(entry); else by[to].set(pipe, [entry]);
      return entry;
    };
    const emit = (g, r, n) => {
      const hasWind = g.single ? Boolean(r.material?.look?.wind > 0.001) : g.records.some((rec) => rec.material?.look?.wind > 0.001);
      g.hasWind = hasWind;
      const item = this._mkItem(g, r, n, hasWind), drawn = this._mkDrawn(g, item);
      const items = [];
      if (g.list === 'main') { const e = list('main', g.pipe, drawn); if (e) items.push(e); }
      else { lists[g.list].push(drawn); items.push(drawn); }
      const sh = list('shadow', g.shadow, item); if (sh) items.push(sh);
      const pk = list('pick', g.pick, item); if (pk) items.push(pk);
      g.items = items;
      if (isPickPipe(g.pick)) tris += (g.mesh.count / 3) * n;
      if (g.list === 'main' && !g.sk && !g.uniforms) opqInst += n;
    };
    for (const g of active) {
      g.first = next;
      g.cap = g.records.length + SLACK;
      for (let i = 0; i < g.records.length; i++) place(g.records[i], i);
      // Clear visibility bit on slack slots
      for (let k = 0; k < SLACK; k++) { this.instances.u32[next * INST + 14] = 0; next++; }
      emit(g, g.records[0], g.records.length);
    }
    for (const r of singles) { place(r, 0); emit(r.group, r, 1); }
    this._nextSlot = next;
    this._freeGroups.length = 0;
    for (const to of Object.keys(by)) lists[to] = [...by[to].values()].flat();
    if (hasRO) for (const k of ['main', 'lines', 'points', 'overlay', 'blend', 'glass', 'water']) lists[k].sort((a, b) => a.renderOrder - b.renderOrder);
    lists.pick.sort((a, b) => Number(a.r?.material?.look?.depthTest === false) - Number(b.r?.material?.look?.depthTest === false) || a.renderOrder - b.renderOrder);
    for (const s of this.scatter) this.dressScatter(s);
    this.lists = lists; this.triangles = Math.round(tris); this.opaqueInstanceCount = opqInst;
    // Deduplicate world.skinned by parent record so multi-material MeshData.groups pre-skin ONCE per frame!
    const allSkinned = [], seenSk = new Set();
    const pushSk = (r) => { const p = r.parent ?? r; if (!seenSk.has(p)) { seenSk.add(p); allSkinned.push(p); } };
    for (const g of active) if (g.sk) for (const r of g.records) pushSk(r);
    for (const r of singles) if (r.group.sk) pushSk(r);
    this.skinned = allSkinned;
    this.singleSkinned = singles.filter((r) => r.group.sk);
    this.hasCrowdSkinned = active.some((g) => g.sk);
    this.bundlesDirty = true; this.cullDirty = true; this._layoutVer++;
  }

  /** Register synthetic material descriptors for decal textures so they share the existing MaterialTextures atlas (0 extra texture slots). */
  setDecalMaterials(mats = []) {
    const prev = this.decalMaterials;
    if (prev?.length) {
      for (const m of prev) this.textures?.detach?.(m);
      this.texturesDirty = true;
    }
    this.decalMaterials = Array.isArray(mats) ? mats : [];
    if (this.decalMaterials.length && this.textures) {
      for (const m of this.decalMaterials) this.textures.attach(m, this.scene, false);
      this.texturesDirty = true;
    }
  }

  sync() {
    let rebind = false;
    if (this.texturesDirty) {
      this.texturesDirty = false;
      const mats = this.decalMaterials?.length ? [...this.bySource.values(), ...this.decalMaterials] : [...this.bySource.values()];
      const { replaced, changed, baked } = this.textures.place(mats);
      for (const m of changed) if (m.slot >= 0) this.writeMaterial(m);
      if (baked) this.waits.add(baked);
      rebind = replaced;
    }
    if (this.listsDirty) { this.listsDirty = false; this.buildLists(); }
    const instances = this.instances.flush(), materials = this.materials.flush(), ext = this.materialExt.flush();
    this.skinGroupsStale ||= instances;
    let skinRealloc = false;
    if (this.skinned.length) {
      if (opsMod) skinRealloc = opsMod.syncSkinnedGroupsOp(this, SLOT, SKIN_META_BYTES);
      else this.waits.add(loadOps().then((m) => { if (!this.disposed && this.skinned.length) { m.syncSkinnedGroupsOp(this, SLOT, SKIN_META_BYTES); this.bundlesDirty = true; } }));
    }
    // Only invalidate GPURenderBundles / culler when a GPU buffer was reallocated or textures rebound (NOT on in-place flush writes!).
    const changedGpu = rebind || instances || materials || ext || skinRealloc;
    if (changedGpu) { this.bundlesDirty = true; this.cullDirty = true; }
    return changedGpu;
  }

  buffers() {
    const ex = [];
    for (const e of this.meshes.values()) for (const k of ['prevPosBuf', '_csrSkinBuf', '_csrMorphBuf']) if (e[k]) ex.push(e[k]);
    return [this.vertexBuffer, this.extraBuffer, this.surfaceMasksBuffer, this.indexBuffer16, this.indexBuffer, this.skinBuffer, this.morphBuffer, ...ex, ...[this.instances, this.materials, this.materialExt, this.joints, this.morphMeta].map((x) => x.buffer),
      ...this.scatter.flatMap(scatterBuffers)].filter(Boolean);
  }
  get bytes() { return this.buffers().reduce((a, b) => a + b.size, 0); }

  dispose() {
    this.disposed = true;
    if (this._fieldExtFb) { for (const e of this._fieldExtFb.tex.values()) try { e.texture?.destroy(); } catch { /* gone */ } this._fieldExtFb = null; }
    if (this.decalMaterials?.length) { for (const m of this.decalMaterials) this.textures?.detach?.(m); this.decalMaterials = []; }
    for (const m of this.bySource.values()) { this.textures.detach(m); m.uniforms?.destroy(); }
    for (const b of this.buffers()) b.destroy();
    for (const s of this._allScatter) s.words = null;
    this._scatterScratch = this._scatterFloats = null;
  }
}
