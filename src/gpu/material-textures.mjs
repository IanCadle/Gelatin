// The pictures materials use: which array layer holds which maps, how many materials use them, and the one loader every
// path goes through (scene load, live add, updateMaterial, setTexture). A layer nobody uses is handed out again.
import { resolveExternalTexSource, resolveTextureLayer, createExternalMaterialArrays, PBR_BASE_LAYER_COUNT } from './pbr-baker.mjs';
import { RangeAllocator } from './scene-records.mjs';

const MB512 = 512 * 1024 * 1024;

/** Material key -> map name inside a layer set. */
const MAPS = {
  baseColorTexture: 'baseColor', normalTexture: 'normal', metallicRoughnessTexture: 'mr',
  occlusionTexture: 'occ', emissiveTexture: 'emissive', transmissionTexture: 'trans',
};
const ALIASES = { albedoTexture: 'baseColorTexture', ormTexture: 'metallicRoughnessTexture' };
export const TEXTURE_SLOTS = [...Object.keys(MAPS), ...Object.keys(ALIASES)];
export const canonicalSlot = (slot) => ALIASES[slot] ?? slot;

const sourcesOf = (set) => Object.values(MAPS).map((k) => set[k]).filter(Boolean);
const sameSource = (a, b) => (a?._key ?? null) === (b?._key ?? null) && (a?.srgb !== false) === (b?.srgb !== false);
const isImg = (b) => typeof HTMLImageElement !== 'undefined' && b instanceof HTMLImageElement;

export class MaterialTextures {
  /** `onReady` runs when pictures have arrived: the caller then runs `place` again. */
  constructor(device, baker, { lazyBase = false, onReady }) {
    this.device = device; this.baker = baker; this.lazyBase = lazyBase; this.onReady = onReady; this.outdated = false;
    this.sets = new Set(); this.images = new Map(); this.loading = new Map(); this.namesBaked = new Set();
    this.arrays = null; this.separate = false; this.layers = null; this.disposed = false;
    this.errors = []; this.ready = Promise.resolve();
  }

  fail(materialId, slot, url, error) {
    console.error(`[Gelatin4] ${error}`);
    this.errors.push({ materialId, slot, url, error });
  }

  /** A new scene: forget old errors and size the arrays for it alone. Decoded pictures it shares with the old one stay. */
  restart() { this.errors = []; this.ready = Promise.resolve(); this.outdated = true; }

  hasImage(src) {
    if (src.gpuTexture || src.rgba || this.images.has(src._key)) return true;
    return Boolean(src.bitmap) && !(isImg(src.bitmap) && (!src.bitmap.complete || !src.bitmap.naturalWidth));
  }

  /** Give `mat` the layer set its description asks for. The caller runs `place` afterwards. */
  attach(mat, scene) {
    const d = mat.desc, id = mat.label, maps = {};
    let first = null;
    for (const [slot, key] of Object.entries(MAPS)) {
      const alias = Object.keys(ALIASES).find((a) => ALIASES[a] === slot);
      const ref = d[slot] ?? (alias ? d[alias] : undefined);
      maps[key] = ref == null ? null : resolveExternalTexSource(ref, scene);
      if (ref != null && !maps[key]) this.fail(id, slot, null, `Unrecognized texture source on material "${id}" slot "${slot}"`);
      first ??= maps[key];
    }
    d._uvTransform = mat.source._uvTransform ?? first?.uvTransform;
    d._wrapS = mat.source._wrapS ?? first?.wrapS; d._wrapT = mat.source._wrapT ?? first?.wrapT;
    let set = null;
    if (first) {
      maps.isOrm = !d.metallicRoughnessTexture && Boolean(d.ormTexture);
      for (const s of this.sets) if (s.isOrm === maps.isOrm && Object.values(MAPS).every((k) => sameSource(s[k], maps[k]))) { set = s; break; }
      if (!set) {
        set = { ...maps, hasEmissive: Boolean(maps.emissive), size: maps.emissive ? 2 : 1, baseLayer: -1, users: 0, stale: true, noRoom: false, settled: false, label: id };
        this.sets.add(set);
      }
      for (const src of sourcesOf(set)) src._failed = false;
      set.users++;
    }
    const old = mat.textures;
    mat.textures = set;
    // Keep showing the old picture until the new one has arrived.
    if (set && old?.settled && !this.settled(set)) { this.drop(mat.oldTextures); mat.oldTextures = old; }
    else this.drop(old);
  }

  settled(set) { return sourcesOf(set).every((src) => src._failed || this.hasImage(src)); }

  drop(set) { if (set) set.users--; }
  detach(mat) { this.drop(mat.textures); this.drop(mat.oldTextures); mat.textures = mat.oldTextures = null; }

  /**
   * Hand out layers, build or grow the arrays, upload what is there and start loading the rest. `materials` is every
   * material of the scene. Returns whether the arrays are new ones, the materials whose layer changed, and a promise
   * for built-in layers that still have to be drawn.
   */
  place(materials) {
    for (const s of this.sets) if (!s.users) { this.sets.delete(s); if (s.baseLayer >= 0 && this.layers) this.layers.release(s.baseLayer, s.size); for (const o of this.sets) o.noRoom = false; }
    const live = new Set();
    for (const s of this.sets) for (const src of sourcesOf(s)) live.add(src._key);
    for (const [k, bm] of this.images) if (!live.has(k)) { this.images.delete(k); bm.close?.(); }

    const names = materials.map((m) => m.desc).filter((d) => TEXTURE_SLOTS.every((k) => d[k] == null)).map((d) => d.texture ?? d.textureLayer ?? d.pbrLayer)
      .filter((v) => v != null && v !== 'none' && v !== 'solid' && resolveTextureLayer(v, this.baker.customLayerMap) >= 0);
    const usesBase = names.length > 0 || this.baker.layerCount > PBR_BASE_LAYER_COUNT;
    const baked = this.bakeNames(names), changed = [];
    let replaced = false;
    if (!this.sets.size) {
      if (this.arrays) { this.arrays.destroy(); this.arrays = this.layers = null; this.separate = false; replaced = true; }
    } else {
      const size = this.wantedSize(usesBase);
      let rebuild = this.outdated || !this.arrays || size > this.arrays.size || (usesBase && !this.separate && !this.arrays.baseCount);
      if (!rebuild) for (const s of this.sets) {
        if (s.baseLayer >= 0 || s.noRoom) continue;
        s.baseLayer = this.layers.alloc(s.size);
        if (s.baseLayer < 0) { rebuild = true; break; }
      }
      if (rebuild) { this.build(size, usesBase); replaced = true; }
      else for (const s of this.sets) if (s.stale && s.baseLayer >= 0) this.arrays.updateSpec(s);
      for (const s of this.sets) { s.stale = false; s.settled = this.settled(s); }
      this.load();
    }
    this.outdated = false;
    for (const m of materials) {
      if (m.oldTextures && (!m.textures || m.textures.settled)) { this.drop(m.oldTextures); m.oldTextures = null; }
      const s = m.oldTextures ?? m.textures, has = s && s.baseLayer >= 0;
      const layer = has ? s.baseLayer : undefined, flags = has ? 1 | (s.hasEmissive ? 2 : 0) | (this.separate ? 16 : 0) | (s.trans ? 32 : 0) : undefined;
      if (m.desc._extLayer === layer && m.desc._extFlags === flags) continue;
      m.desc._extLayer = layer; m.desc._extFlags = flags; changed.push(m);
    }
    return { replaced, changed, baked };
  }

  bakeNames(names) {
    const fresh = names.filter((n) => !this.namesBaked.has(n));
    if (!this.lazyBase || !fresh.length) return null;
    for (const n of fresh) this.namesBaked.add(n);
    // The arrays copied the built-in layers before these were drawn, so they have to be copied again.
    return this.baker.ensureLayers(fresh).then(() => { if (!this.disposed && this.arrays?.baseCount) { this.outdated = true; this.onReady(); } });
  }

  sizeOf(src) {
    const b = this.images.get(src._key) ?? src.bitmap;
    return Math.max(b?.width || b?.naturalWidth || 0, b?.height || b?.naturalHeight || 0, src.width || 0, src.height || 0);
  }

  wantedSize(usesBase) {
    const maxDim = Math.min(2048, this.device.limits?.maxTextureDimension2D ?? 2048);
    let big = 0, layers = usesBase ? this.baker.layerCount : 0;
    for (const s of this.sets) { layers += s.size; for (const src of sourcesOf(s)) big = Math.max(big, this.sizeOf(src)); }
    if (!big) return this.baker.size;
    let size = 64;
    while (size < big && size < maxDim) size <<= 1;
    while (layers > 32 && size > 256 && layers * size * size * 16 > MB512) size >>= 1;
    return Math.min(size, maxDim);
  }

  build(size, usesBase) {
    const maxLayers = this.device.limits?.maxTextureArrayLayers ?? 256;
    this.separate = usesBase && size > 1024;
    const includeBase = usesBase && !this.separate, base = includeBase ? this.baker.layerCount : 0;
    let next = base;
    const fit = [];
    for (const s of this.sets) {
      s.noRoom = next + s.size > maxLayers;
      s.baseLayer = s.noRoom ? -1 : next;
      if (s.noRoom) this.fail(s.label, 'texture', null, `No texture layer left for material "${s.label}" (this graphics card allows ${maxLayers}); it is drawn without its textures.`);
      else { next += s.size; fit.push(s); }
    }
    const old = this.arrays;
    this.arrays = createExternalMaterialArrays(this.device, this.baker, fit, { size, includeBase, spareLayers: Math.min(8, maxLayers - next), maxLayers, decodedCache: this.images });
    this.layers = new RangeAllocator(this.arrays.layerCount); this.layers.alloc(next);
    old?.destroy();
  }

  load() {
    const jobs = [];
    for (const s of this.sets) for (const [slot, key] of Object.entries(MAPS)) {
      const src = s[key];
      if (!src || this.hasImage(src) || this.loading.has(src._key) || src._failed) continue;
      const p = this.decode(src).then((bm) => { if (bm) this.arrived(src, bm); }, (e) => {
        src._failed = true;
        if (!this.disposed) this.fail(s.label, slot, src.url ?? null, `Texture load failed for material "${s.label}" (${src.url ?? slot}): ${e?.message ?? e}`);
      }).finally(() => this.loading.delete(src._key));
      this.loading.set(src._key, p); jobs.push(p);
    }
    if (!jobs.length) return;
    // Show a batch together, so a model does not change map by map.
    this.ready = Promise.all([this.ready, ...jobs]).then(() => {
      if (this.disposed) return undefined;
      this.onReady();
      return this.device.queue.onSubmittedWorkDone();
    });
  }

  async decode(src) {
    if (src.isKtx2) throw new Error('KTX2 pictures need the ktx2Transcoder option of loadGLB()');
    if (src.bitmap?.decode) { await src.bitmap.decode(); return src.bitmap; }
    let bytes;
    if (src.url) {
      const resp = await fetch(src.url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      bytes = await resp.blob();
    } else bytes = new Blob([src.bytes], { type: src.mimeType || 'image/png' });
    return createImageBitmap(bytes);
  }

  arrived(src, bm) {
    let wanted = false;
    for (const s of this.sets) if (sourcesOf(s).some((x) => x._key === src._key)) { s.stale = true; wanted = true; }
    if (wanted && !this.disposed) this.images.set(src._key, bm);
    else if (bm !== src.bitmap) bm.close?.();
  }

  /** Arrays for the material slots shared with built-in textures, and the separate ones when sizes differ too much. */
  views() { return this.separate ? { main: this.baker, ext: this.arrays } : { main: this.arrays ?? this.baker, ext: null }; }

  dispose() {
    this.disposed = true;
    this.arrays?.destroy(); this.arrays = null;
    for (const bm of this.images.values()) bm.close?.();
    this.images.clear(); this.sets.clear();
  }
}
