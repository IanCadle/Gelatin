// The pictures materials use: which 2D-array atlas layer holds which maps, how many materials use them, and the one loader every
// path goes through (scene load, live add, updateMaterial, setTexture). Lazily dynamic-imports pbr-baker.mjs only when needed!
import { BUILTIN_TEXTURES, resolveTextureLayer } from '../core/index.mjs';
import { pictureSize, resolveExternalTexSource } from './texture-source.mjs';
import { homeOf, RangeAllocator } from './scene-records.mjs';
export { homeOf };

const PBR_BASE_LAYER_COUNT = BUILTIN_TEXTURES.length;
const MB512 = 512 * 1024 * 1024;

let bakerModCache = null, bakerModPromise = null, videoModCache = null, videoModPromise = null;
const loadBakerMod = () => bakerModCache ? Promise.resolve(bakerModCache) : (bakerModPromise ??= import('./pbr-baker.mjs').then((m) => (bakerModCache = m)));
const loadVideoMod = () => videoModCache ? Promise.resolve(videoModCache) : (videoModPromise ??= import('./video-textures.mjs').then((m) => (videoModCache = m)));

/** Material key -> map name inside a layer set. */
const MAPS = {
  baseColorTexture: 'baseColor', normalTexture: 'normal', metallicRoughnessTexture: 'mr',
  occlusionTexture: 'occ', emissiveTexture: 'emissive', lightmapTexture: 'lightmap', transmissionTexture: 'trans',
  anisotropyTexture: 'aniso', thicknessTexture: 'thick', clearcoatNormalTexture: 'ccNormal',
};

const sourcesOf = (set) => Object.values(MAPS).map((k) => set[k]).filter(Boolean);
const sameSource = (a, b) => (a?.key ?? null) === (b?.key ?? null) && (a?.srgb !== false) === (b?.srgb !== false);
// A packed scan occupies the alpha of a static, opaque albedo only. A
// cutout sharing the same files must continue sampling the original alpha.
function packedScan(m, maps) {
  if (!m.deriveRoughness || m.layer !== 'opaque' || m.hashedAlpha || maps.mr || maps.occ ||
      !maps.baseColor || !maps.normal || m.wrapS || m.wrapT) return false;
  for (const slot of [m.baseColorTexture, m.normalTexture]) {
    if (slot?.texCoord || slot?.uvRotation || slot?.uvScale != null || slot?.uvOffset != null) return false;
  }
  // Offline-packed opaque BC7 scans may supply exactly the same relief
  // channel as the external scan baker. Never reinterpret arbitrary alpha.
  if (maps.baseColor.compressed && maps.normal.compressed) {
    return m.baseColorTexture?.packedScanRelief === true && maps.baseColor.gpuFormat === 'bc7-rgba-unorm-srgb';
  }
  for (const src of [maps.baseColor, maps.normal]) {
    if (src.dynamic || src.compressed || src.isKtx2 || src.gpuTexture) return false;
  }
  return true;
}
const isImg = (b) => typeof HTMLImageElement !== 'undefined' && b instanceof HTMLImageElement;

export class MaterialTextures {
  /**
   * `onReady` runs when pictures have arrived: the caller then runs `place` again. `oneSet` keeps built-in and loaded
   * pictures in the same arrays whatever their size, for a shader that binds only one set.
   */
  constructor(device, baker, { lazyBase = false, oneSet = false, compactTextures = false, maxExternalTextureSize = 2048, onReady }) {
    this.compactTextures = compactTextures;
    this.maxExternalTextureSize = Number.isFinite(maxExternalTextureSize) && maxExternalTextureSize > 0
      ? 2 ** Math.floor(Math.log2(Math.max(256, Math.min(2048, maxExternalTextureSize)))) : 2048;
    this.oneSet = oneSet; this.device = device; this.baker = baker; this.lazyBase = lazyBase; this.onReady = onReady; this.outdated = false;
    this.sets = new Set(); this.images = new Map(); this.loading = new Map(); this.namesBaked = new Set();
    this.arrays = null; this.separate = false; this.layers = null; this.disposed = false; this.rebuildCount = 0;
    this.errors = []; this.ready = Promise.resolve(); this.awaited = new Set();
  }

  fail(materialId, slot, url, error) {
    console.error(`[Gelatin] ${error}`);
    this.errors.push({ materialId, slot, url, error });
  }

  /** A new scene: forget old errors and size the arrays for it alone. Decoded pictures it shares with the old one stay. */
  restart() { this.errors = []; this.ready = Promise.resolve(); this.awaited.clear(); this.outdated = true; }
  _await(p) {
    if (!this.awaited.has(p)) { this.awaited.add(p); this.ready = Promise.all([this.ready, p]).then(() => undefined); }
    return p;
  }

  hasImage(src) {
    if (src.gpuTexture || src.rgba || src.compressed || src.isVideo || this.images.has(src.key)) return true;
    return Boolean(src.bitmap) && !(isImg(src.bitmap) && (!src.bitmap.complete || !src.bitmap.naturalWidth));
  }

  /**
   * Give `mat` the layer set its look asks for. The caller runs `place` afterwards. `again`: copy its pictures even when they are
   * the ones already there, because a canvas or a texture can hold a new picture.
   */
  attach(mat, scene, again = false) {
    const id = mat.label, maps = {};
    for (const [slot, key] of Object.entries(MAPS)) {
      const ref = mat.look[slot];
      maps[key] = ref == null ? null : resolveExternalTexSource(ref, scene);
      if (ref != null && !maps[key]) this.fail(id, slot, null, `Unrecognized texture source on material "${id}" slot "${slot}"`);
      const picture = maps[key]?.gpuTexture;
      if (!picture) continue;
      if (!homeOf.has(picture)) homeOf.set(picture, this.device);
      if (homeOf.get(picture) === this.device) continue;
      maps[key] = null;
      this.fail(id, slot, null, `The texture for "${slot}" of material "${id}" is on another graphics device: one that was lost, or that of another viewer. Make it again and set it again.`);
    }
    let set = null;
    if (sourcesOf(maps).length) {
      const scanRelief = packedScan(mat.look, maps);
      for (const s of this.sets) if (s.scanRelief === scanRelief && Object.values(MAPS).every((k) => sameSource(s[k], maps[k]))) { set = s; break; }
      if (!set) {
        const hasEm = Boolean(maps.emissive), hasLm = Boolean(maps.lightmap), hasAux = Boolean(hasEm || hasLm || maps.aniso || maps.thick || maps.ccNormal);
        const lmOff = hasLm ? (hasEm ? 2 : 1) : 0;
        set = { ...maps, scanRelief, hasEmissive: hasEm, hasLightmap: hasLm, lightmapOffset: lmOff, hasAux, isCutout: false, alphaCutoff: 0, size: (hasEm && hasLm) ? 3 : hasAux ? 2 : 1, baseLayer: -1, users: 0, stale: true, noRoom: false, settled: false, label: id };
        this.sets.add(set);
      }
      if ((mat.look.alphaCutoff ?? 0) > 0.001) {
        if (!set.isCutout) set.stale = true;
        set.isCutout = true;
        set.alphaCutoff = Math.max(set.alphaCutoff, mat.look.alphaCutoff);
      }
      for (const src of sourcesOf(set)) { src._failed = false; if (src.gpuTexture && (again || !set.users)) this.keep(src); }
      set.stale ||= again;
      set.users++;
    }
    const old = mat.textures;
    mat.textures = set;
    // Keep showing the old picture until the new one has arrived.
    if (set && old?.settled && !this.settled(set)) { this.drop(mat.oldTextures); mat.oldTextures = old; }
    else this.drop(old);
  }

  /** Copy a texture of the caller, who may destroy it or draw over it while the arrays are still made again from it. */
  keep(src) {
    const from = src.key, size = [from.width, from.height];
    if (!(from.usage & GPUTextureUsage.COPY_SRC)) return;
    if (src.gpuTexture === from) src.gpuTexture = this.device.createTexture({ size, format: from.format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToTexture({ texture: from }, { texture: src.gpuTexture }, size);
    this.device.queue.submit([enc.finish()]);
  }
  forget(set) { for (const src of sourcesOf(set)) if (src.gpuTexture && src.gpuTexture !== src.key) src.gpuTexture.destroy(); }

  settled(set) { return sourcesOf(set).every((src) => src._failed || this.hasImage(src)); }

  drop(set) { if (set) set.users--; }
  detach(mat) { this.drop(mat.textures); this.drop(mat.oldTextures); mat.textures = mat.oldTextures = null; }

  /**
   * Hand out layers, build or grow the 2D-array atlas pages, upload what is there and start loading the rest.
   */
  place(materials) {
    const wantsClip = materials.some((m) => m.look.terrainClip);
    if (this.wantsClip !== wantsClip && this.arrays) this.outdated = true;
    this.wantsClip = wantsClip;
    for (const s of this.sets) if (!s.users) { this.sets.delete(s); this.forget(s); if (this.smallArrays) this.outdated = true; else if (s.baseLayer >= 0 && this.layers) this.layers.release(s.baseLayer, s.size); for (const o of this.sets) o.noRoom = false; }
    const live = new Set();
    for (const s of this.sets) for (const src of sourcesOf(s)) live.add(src.key);
    for (const [k, bm] of this.images) if (!live.has(k)) { this.images.delete(k); bm.close?.(); }

    const names = materials.filter((m) => !m.textures && resolveTextureLayer(m.look.texture, this.baker.customLayerMap) >= 0).map((m) => m.look.texture);
    const usesBase = names.length > 0 || this.baker.layerCount > PBR_BASE_LAYER_COUNT;
    const baked = this.bakeNames(names), changed = [];
    let replaced = false;
    if (!this.sets.size) {
      if (this.arrays) { this.smallArrays?.destroy(); this.smallArrays = null; this.arrays.destroy(); this.arrays = this.layers = null; this.separate = false; replaced = true; }
    } else if (!bakerModCache) {
      this._await(loadBakerMod().then(() => { if (!this.disposed) { this.outdated = true; this.onReady(); } }));
      this.load();
    } else {
      const size = this.wantedSize(usesBase);
      const wantBase = usesBase && this.baker.layerCount > 0;
      let rebuild = (this.smallArrays && (wantBase || [...this.sets].some((s) => s.stale || s.baseLayer < 0))) || this.outdated || !this.arrays || size > this.arrays.size || (wantBase && !this.separate && !this.arrays.baseCount);
      if (!rebuild) {
        for (const s of this.sets) if (s.stale && !this.arrays.canUpdateSpec?.(s)) { rebuild = true; break; }
      }
      if (!rebuild) for (const s of this.sets) {
        if (s.baseLayer >= 0 || s.noRoom) continue;
        s.baseLayer = this.layers.alloc(s.size);
        // A free colour slot can lie outside the compact normal or ORM tail.
        if (s.baseLayer < 0 || !this.arrays.canUpdateSpec(s)) { rebuild = true; break; }
      }
      if (rebuild) { this.build(size, wantBase); replaced = true; }
      else for (const s of this.sets) if (s.stale && s.baseLayer >= 0) { this.arrays.updateSpec(s); this._uploadLightmap(s); }
      for (const s of this.sets) { s.stale = false; s.settled = this.settled(s); }
      this.load();
    }
    this.outdated = false;
    for (const m of materials) {
      if (m.oldTextures && (!m.textures || m.textures.settled)) { this.drop(m.oldTextures); m.oldTextures = null; }
      const s = m.oldTextures ?? m.textures, has = s && s.baseLayer >= 0;
      const images = has ? {
        layer: s.baseLayer,
        scanRelief: s.scanRelief && this.hasImage(s.baseColor) && this.hasImage(s.normal),
        lightmapOffset: s.lightmapOffset || 0,
        flags: 1 | (s.hasEmissive ? 2 : 0) | (this.separate || (this.smallArrays && !s.small) ? 16 : 0) | (s.trans ? 32 : 0) | (s.normal ? 0 : 64) | (s.mr || s.occ ? 0 : 128) | (s.aniso ? 1048576 : 0) | (s.thick ? 2097152 : 0) | (s.ccNormal ? 4194304 : 0),
      } : null;
      // These bits are otherwise part of the opacity field. Keep opacity
      // packing intact for translucent and alpha-tested materials.
      const detail = m.look;
      if (images && detail && m.look.layer === 'opaque' && m.look.opacity >= 0.9999) {
        if (detail.surfaceMicro && s.normal) images.flags |= 512;
        if (detail.terrainClip && this.smallArrays && this.clipLayer >= 0) images.flags |= 1024;
      }
      if (m.images?.layer === images?.layer && m.images?.flags === images?.flags && m.images?.lightmapOffset === images?.lightmapOffset && m.images?.scanRelief === images?.scanRelief) continue;
      m.images = images; changed.push(m);
    }
    return { replaced, changed, baked };
  }

  _uploadLightmap(s) {
    if (!s?.lightmap || s.baseLayer < 0 || !this.arrays) return;
    if (!videoModCache) { this._await(loadVideoMod().then(() => { if (!this.disposed) { s.stale = true; this.onReady(); } })); return; }
    videoModCache.uploadSliceInPlace(this.device, this.arrays.albedoArray, this.arrays.size, this.arrays.mipCount, s.baseLayer + s.lightmapOffset, s.lightmap, { decoded: this.images.get(s.lightmap.key), isSrgbTarget: true });
  }

  /** Stream an updated dynamic canvas/video/RGBA source directly into its existing atlas slice (`0` atlas rebuilds!). */
  updateTextureLayer(k, o) {
    if (videoModCache) return videoModCache.updateAtlasLayer(this, k, o);
    if (o?.updateFn) return o.updateFn(this, k, o);
    if (!this.disposed && this.arrays) loadVideoMod().then((m) => !this.disposed && m.updateAtlasLayer(this, k, o));
    return false;
  }

  bakeNames(names) {
    const fresh = names.filter((n) => !this.namesBaked.has(n));
    if (!this.lazyBase || !fresh.length) return null;
    for (const n of fresh) this.namesBaked.add(n);
    return this._await(this.baker.ensureLayers(fresh).then(() => { if (!this.disposed) { this.outdated = true; this.onReady(); } }));
  }

  sizeOf(src) {
    const b = this.images.get(src.key) ?? src.bitmap, [w, h] = b ? pictureSize(b) : [0, 0];
    return Math.max(w, h, src.width || 0, src.height || 0);
  }

  wantedSize(usesBase) {
    const maxDim = Math.min(2048, this.device.limits?.maxTextureDimension2D ?? 2048);
    const baseLayers = usesBase ? Math.max(this.baker.layerCount, PBR_BASE_LAYER_COUNT) : 0;
    let big = 0, layers = baseLayers;
    for (const s of this.sets) { layers += s.size; for (const src of sourcesOf(s)) big = Math.max(big, this.sizeOf(src)); }
    if (!big) return Math.min(this.maxExternalTextureSize, maxDim, Math.max(64, this.baker.size || 512));
    const hasComp = [...this.sets].some((s) => sourcesOf(s).some((src) => src.compressed && src.gpuFormat));
    let size = hasComp ? 4 : 64;
    while (size < big && size < maxDim) size <<= 1;
    // A separate compact array has no built-in layers. Charging those
    // layers a second time crossed the 32-slice threshold in mixed
    // scenes and quartered the resolution of unrelated photographs.
    const separate = this.compactTextures && !this.oneSet && (size > 1024 || hasComp || this.maxExternalTextureSize < 2048);
    const slices = separate ? layers - baseLayers : layers;
    // Slice 33 used to charge every thumbnail for a full 2K layer. Count
    // the actual compact pages with their normal and ORM tails and mips.
    if (slices > 32 && separate && !usesBase && size === 2048 &&
        this.maxExternalTextureSize >= size && this.sets.size >= 12) {
      const sets = [...this.sets];
      if (sets.every((s) => !s.lightmap && sourcesOf(s).every((src) => !src.isVideo && !src.gpuTexture && this.sizeOf(src) > 0))) {
        const small = sets.filter((s) => sourcesOf(s).every((src) => this.sizeOf(src) <= 1024));
        if (small.length >= 4 && small.length < sets.length) {
          const large = sets.filter((s) => !small.includes(s));
          const budget = (page, side, spare) => {
            let colour = spare, normals = 0, orm = 0;
            const half = side === 2048 && page.every((s) => !s.trans && !s.aniso && !s.thick &&
              [s.mr, s.occ].every((src) => !src || this.sizeOf(src) <= 1024));
            for (const s of page) {
              colour += s.size;
              const packed = s.mr || s.occ || s.trans || s.aniso || s.thick;
              if (packed || s.normal || s.ccNormal) normals += s.size;
              if (packed) orm += s.size;
            }
            return side * side * 1.334 * (4 * colour + 2 * Math.max(1, normals) + (half ? 1 : 4) * Math.max(1, orm));
          };
          // A compact landscape loses its reserved detail layer entirely if
          // the pages merge. Allow one mipmapped 2K RGBA + RG pair of
          // headroom (32 MiB) for this case only. Still count both pages.
          const limit = MB512 + (this.wantsClip ? 32 * 1024 * 1024 : 0);
          if (hasComp || budget(small, 1024, Number(!!this.wantsClip)) + budget(large, 2048, 0) <= limit) return size;
        }
      }
    }
    while (slices > 32 && size > 256 && slices * size * size * 16 > MB512) size >>= 1;
    // Block-compressed levels have fixed dimensions and cannot be resampled on upload.
    return Math.min(size, maxDim, hasComp ? maxDim : this.maxExternalTextureSize);
  }

  build(size, usesBase) {
    const maxLayers = this.device.limits?.maxTextureArrayLayers ?? 256;
    const hasCompressed = [...this.sets].some((s) => sourcesOf(s).some((src) => src.compressed && src.gpuFormat));
    // A capped static array should not duplicate the entire procedural
    // baker at the resolution of its largest imported photograph.
    const splitStatic = this.compactTextures && this.maxExternalTextureSize < 2048;
    this.separate = usesBase && !this.oneSet && (size > 1024 || hasCompressed || splitStatic);
    const includeBase = usesBase && !this.separate && this.baker.layerCount > 0;
    const base = includeBase ? this.baker.layerCount : 0;
    let next = base;
    const fit = [];
    for (const s of this.sets) {
      s.noRoom = next + s.size > maxLayers;
      s.baseLayer = s.noRoom ? -1 : next;
      if (s.noRoom) this.fail(s.label, 'texture', null, `No texture layer left for material "${s.label}" (this graphics card allows ${maxLayers}); it is drawn without its textures.`);
      else { next += s.size; fit.push(s); }
    }
    const old = this.arrays;
    const compact = this.compactTextures && !includeBase && !this.oneSet;
    // With no built-ins the main bindings are free. Keep smaller sources
    // there, using the existing external flag for full-resolution scans.
    // Use a single page for streamed resources and incompletely loaded maps.
    const canSplit = compact && !usesBase && size > 1024 && fit.length >= 12 &&
      fit.every((s) => !s.lightmap && sourcesOf(s).every((src) => !src.isVideo && !src.gpuTexture && this.sizeOf(src) > 0));
    const small = canSplit ? fit.filter((s) => sourcesOf(s).every((src) => this.sizeOf(src) <= 1024)) : [];
    const split = small.length >= 4 && small.length < fit.length;
    const previous = this.smallArrays;
    const pack = (specs, sz) => {
      // Decide native formats within each page. A small uncompressed
      // procedural texture must not force expansion of a larger BC array.
      const tight = compact && (!hasCompressed || split);
      let normalLayers = 1, ormLayers = 1;
      if (tight) {
        // Existing flags 64 and 128 guard missing normal and ORM slots. Put
        // all sampled slots first, including the extra slices used by physical
        // extensions. ORM mip generation also reads the corresponding normal.
        const rank = (s) => (s.mr || s.occ || s.trans || s.aniso || s.thick ? 0 : s.normal || s.ccNormal ? 1 : 2);
        specs.sort((a, b) => rank(a) - rank(b));
        let at = 0;
        for (const s of specs) {
          s.baseLayer = at;
          at += s.size;
          if (rank(s) <= 1) normalLayers = at;
          if (rank(s) === 0) ormLayers = at;
        }
      }
      // A small roughness source need not inherit the albedo resolution.
      // Split pages always rebuild on edits, including changes of map size.
      const halfOrm = split && sz === 2048 && specs.every((s) => !s.trans && !s.aniso && !s.thick &&
        [s.mr, s.occ].every((src) => !src || this.sizeOf(src) <= 1024));
      return bakerModCache.createExternalMaterialArrays(this.device, this.baker, specs, { size: sz, includeBase, halfOrm,
        spareLayers: this.compactTextures ? Number(split && this.wantsClip && sz === 1024) : Math.min(8, maxLayers - next), maxLayers, decodedCache: this.images,
        ...(tight ? { normalLayers, ormLayers } : null) });
    };
    for (const s of fit) s.small = split && small.includes(s);
    this.smallArrays = split ? pack(small, 1024) : null;
    this.clipLayer = this.wantsClip && split && this.smallArrays.layerCount > small.reduce((n, s) => n + s.size, 0) ? this.smallArrays.layerCount - 1 : -1;
    this.arrays = pack(split ? fit.filter((s) => !s.small) : fit, size);
    previous?.destroy();
    this.layers = new RangeAllocator(this.arrays.layerCount); this.layers.alloc(this.smallArrays ? this.arrays.layerCount : next);
    this.rebuildCount++;
    for (const s of fit) this._uploadLightmap(s);
    old?.destroy();
  }

  load() {
    const jobs = [];
    for (const s of this.sets) for (const [slot, key] of Object.entries(MAPS)) {
      const src = s[key];
      if (!src || this.hasImage(src) || src._failed) continue;
      const started = this.loading.get(src.key);
      if (started) { if (!this.awaited.has(started)) { this.awaited.add(started); jobs.push(started); } continue; }
      const p = this.decode(src).then((bm) => { if (bm) this.arrived(src, bm); }, (e) => {
        src._failed = true;
        if (!this.disposed && this.sets.has(s)) this.fail(s.label, slot, src.url ?? null, `Texture load failed for material "${s.label}" (${src.url ?? slot}): ${e?.message ?? e}`);
      }).finally(() => this.loading.delete(src.key));
      this.loading.set(src.key, p); this.awaited.add(p); jobs.push(p);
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
    if (src.isKtx2 || src.mimeType === 'image/ktx2' || (src.url && /\.ktx2(?:[?#]|$)/i.test(src.url))) {
      let raw;
      if (src.bytes instanceof Blob) raw = new Uint8Array(await src.bytes.arrayBuffer());
      else if (src.bytes) raw = src.bytes instanceof Uint8Array ? src.bytes : new Uint8Array(src.bytes.buffer ?? src.bytes);
      else {
        const resp = await fetch(src.url);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        raw = new Uint8Array(await resp.arrayBuffer());
      }
      const { parseKTX2 } = await import('../gltf/ktx2.mjs');
      const parsed = await parseKTX2(raw);
      return { __ktx2: true, parsed };
    }
    if (src.bitmap?.decode) { await src.bitmap.decode(); return src.bitmap; }
    let bytes = src.bytes && new Blob([src.bytes], { type: src.mimeType || 'image/png' });
    if (!bytes) {
      const resp = await fetch(src.url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      bytes = await resp.blob();
    }
    // Premultiplied, a see-through texel loses its colour and darkens the edge next to it. A colour profile would bend normals and roughness.
    return createImageBitmap(bytes, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  }

  arrived(src, bm) {
    let wanted = false;
    for (const s of this.sets) if (sourcesOf(s).some((x) => x.key === src.key)) { s.stale = true; wanted = true; }
    if (bm?.__ktx2) {
      if (wanted && !this.disposed) {
        const p = bm.parsed;
        const compressed = Boolean(p.compressed && p.gpuFormat && p.mipLevels?.length);
        if (!compressed && !p.rgba) {
          // Unsupported vkFormat (no RGBA transcode, no usable compressed payload): latch the failure so load() never re-fetches/re-parses it.
          src._failed = true;
          const hint = `KTX2 vkFormat ${p.vkFormat ?? 'unknown'} is not supported: re-encode it as UASTC/ETC1S (BasisU), an uncompressed RGBA8 format, or a BC/ETC2/ASTC format the device enables`;
          for (const s of this.sets) for (const [slot, key] of Object.entries(MAPS)) if (s[key]?.key === src.key) this.fail(s.label, slot, src.url ?? null, `Texture load failed for material "${s.label}" (${src.url ?? slot}): ${hint}.`);
          return;
        }
        src.width = p.width | 0; src.height = p.height | 0;
        src.compressed = compressed;
        src.gpuFormat = p.gpuFormat ?? null;
        src.mipLevels = p.mipLevels ?? null;
        src.rgba = p.rgba ?? null;
        if (src.srgb === undefined && p.srgb !== undefined) src.srgb = p.srgb;
        src.isKtx2 = false;
        this.outdated = true;
      }
      return;
    }
    if (wanted && !this.disposed) {
      // URL sources with no header dimensions prevented page selection.
      // Re-evaluate once in the batch callback when the scans are decoded.
      if (this.compactTextures && !this.oneSet && !this.smallArrays &&
          this.arrays?.size > 1024 && this.sets.size >= 12 && this.sizeOf(src) === 0) this.outdated = true;
      this.images.set(src.key, bm);
    } else if (bm !== src.bitmap) bm.close?.();
  }

  /** Arrays for the material slots shared with built-in textures, and the separate ones when sizes differ too much. */
  views() { return this.smallArrays ? { main: this.smallArrays, ext: this.arrays } : this.separate ? { main: this.baker, ext: this.arrays } : { main: this.arrays ?? this.baker, ext: null }; }

  dispose() {
    this.disposed = true;
    this.smallArrays?.destroy(); this.smallArrays = null;
    this.arrays?.destroy(); this.arrays = null;
    for (const bm of this.images.values()) bm.close?.();
    for (const s of this.sets) this.forget(s);
    this.images.clear(); this.sets.clear();
  }
}
