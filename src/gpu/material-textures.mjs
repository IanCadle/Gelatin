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
  sheenColorTexture: 'sheenColor', sheenRoughnessTexture: 'sheenRough',
  iridescenceTexture: 'irid', iridescenceThicknessTexture: 'iridThick',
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
const bppOf = (fmt) => (!fmt ? 4 : /^(bc1|bc4|etc2-rgb8)/.test(fmt) ? 0.5 : /^(bc|etc2|astc)/.test(fmt) ? 1 : fmt === 'rg8unorm' ? 2 : 4);
const texMem = (t) => {
  if (!t || !t.width || !t.height) return 0;
  const layers = t.depthOrArrayLayers ?? t.layers ?? t.d?.size?.[2] ?? 1;
  const mips = t.mipLevelCount ?? t.d?.mipLevelCount ?? 1;
  return t.width * t.height * bppOf(t.format) * layers * (mips > 1 ? 4 / 3 : 1);
};
const arrayBytes = (a) => (!a || !(a.layerCount > 0) ? 0 : texMem(a.albedoArray) + texMem(a.normalArray) + texMem(a.ormArray));
const COMP_FEAT = { bc: 'texture-compression-bc', etc2: 'texture-compression-etc2', astc: 'texture-compression-astc' };
const hasCompFeat = (device, fmt) => {
  const f = fmt && COMP_FEAT[fmt.split('-')[0]];
  return Boolean(f && device?.features?.has?.(f));
};
function uniformCompBpp(specs, getSrcs, side, device) {
  let fmt = null, count = 0;
  for (const s of specs) {
    for (const src of getSrcs(s)) {
      if (!src) continue;
      if (!src.compressed || !hasCompFeat(device, src.gpuFormat) || Math.max(src.width || 0, src.height || 0) !== side) return 0;
      if (fmt === null) fmt = src.gpuFormat;
      else if (fmt !== src.gpuFormat) return 0;
      count++;
    }
  }
  return count > 0 && fmt ? bppOf(fmt) : 0;
}
function plannedPageBytes(specs, side, baseCount, spare, tight, halfOrm, device) {
  let ext = 0, normals = baseCount, orm = baseCount;
  for (const s of specs) {
    ext += s.size;
    const packed = Boolean(s.mr || s.occ || s.trans || s.aniso || s.thick || s.irid || s.iridThick);
    if (packed || s.normal || s.ccNormal) normals += s.size;
    if (packed) orm += s.size;
  }
  const colour = Math.max(1, baseCount + ext + spare);
  const nLayers = tight ? Math.max(1, normals) : colour;
  const oLayers = tight ? Math.max(1, orm) : colour;
  const cAlb = !baseCount && specs.every((s) => !s.sheenColor && !s.sheenRough) ? uniformCompBpp(specs, (s) => [s.baseColor, s.hasEmissive ? s.emissive : null], side, device) : 0;
  const cNrm = baseCount ? 0 : uniformCompBpp(specs, (s) => [s.normal, s.ccNormal], side, device);
  const cOrm = !baseCount && specs.every((s) => !s.occ && !s.trans && !s.aniso && !s.thick && !s.irid && !s.iridThick) ? uniformCompBpp(specs, (s) => [s.mr], side, device) : 0;
  const albPart = (cAlb || 4) * colour;
  const nrmPart = (cNrm || 2) * (cNrm ? colour : nLayers);
  const ormPart = (cOrm || 4) * (halfOrm && !cOrm ? 0.25 : 1) * (cOrm ? colour : oLayers);
  return side * side * (4 / 3) * (albPart + nrmPart + ormPart);
}

export class MaterialTextures {
  /**
   * `onReady` runs when pictures have arrived: the caller then runs `place` again. `oneSet` keeps built-in and loaded
   * pictures in the same arrays whatever their size, for a shader that binds only one set.
   */
  constructor(device, baker, { lazyBase = false, oneSet = false, compactTextures = false, maxExternalTextureSize = 2048, onReady, onWarning = null }) {
    this.compactTextures = compactTextures;
    this.maxExternalTextureSize = Number.isFinite(maxExternalTextureSize) && maxExternalTextureSize > 0
      ? 2 ** Math.floor(Math.log2(Math.max(256, Math.min(2048, maxExternalTextureSize)))) : 2048;
    this.oneSet = oneSet; this.device = device; this.baker = baker; this.lazyBase = lazyBase; this.onReady = onReady; this.onWarning = onWarning; this.outdated = false;
    this.sets = new Set(); this.images = new Map(); this.loading = new Map(); this.namesBaked = new Set();
    this.arrays = null; this.separate = false; this.layers = null; this.disposed = false; this.rebuildCount = 0; this._warnedEnlarged = false;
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
        const hasEm = Boolean(maps.emissive), hasLm = Boolean(maps.lightmap);
        const hasSheenTex = Boolean(maps.sheenColor || maps.sheenRough), hasIridTex = Boolean(maps.irid || maps.iridThick);
        const hasAnisoThick = Boolean(maps.aniso || maps.thick);
        const lmOff = hasLm ? (hasEm ? 2 : 1) : 0;
        const sheenOff = hasSheenTex ? (1 + (hasEm ? 1 : 0) + (hasLm ? 1 : 0)) : 0;
        const iridOff = hasIridTex ? ((hasAnisoThick || maps.ccNormal) ? 2 : 1) : 0;
        const hasAux = Boolean(hasEm || hasLm || hasSheenTex || hasIridTex || hasAnisoThick || maps.ccNormal);
        const size = Math.max(1, hasEm ? 2 : 1, lmOff + 1, sheenOff + 1, (hasAnisoThick || maps.ccNormal) ? 2 : 1, iridOff + 1);
        set = { ...maps, scanRelief, hasEmissive: hasEm, hasLightmap: hasLm, lightmapOffset: lmOff, sheenOffset: sheenOff, iridOffset: iridOff, hasAux, isCutout: false, alphaCutoff: 0, size, baseLayer: -1, users: 0, stale: true, noRoom: false, settled: false, label: id };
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
      let rebuild = (this.smallArrays && (wantBase !== Boolean(this.smallArrays.baseCount) || [...this.sets].some((s) => s.stale || s.baseLayer < 0)))
        || this.outdated || !this.arrays || size > this.arrays.size || (this.compactTextures && !this.oneSet && size !== this.arrays.size)
        || (wantBase && !this.separate && !this.arrays.baseCount && !this.smallArrays?.baseCount);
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
        sheenOffset: s.sheenOffset || 0,
        iridOffset: s.iridOffset || 0,
        hasSheenColor: Boolean(s.sheenColor),
        hasSheenRough: Boolean(s.sheenRough),
        hasIridTex: Boolean(s.irid),
        hasIridThick: Boolean(s.iridThick),
        flags: 1 | (s.hasEmissive ? 2 : 0) | (this.smallArrays ? (!s.small ? 16 : 0) : this.separate ? 16 : 0) | (s.trans ? 32 : 0) | (s.normal ? 0 : 64) | (s.mr || s.occ ? 0 : 128) | (s.aniso ? 1048576 : 0) | (s.thick ? 2097152 : 0) | (s.ccNormal ? 4194304 : 0),
      } : null;
      // These bits are otherwise part of the opacity field. Keep opacity
      // packing intact for translucent and alpha-tested materials.
      const detail = m.look;
      if (images && detail && m.look.layer === 'opaque' && m.look.opacity >= 0.9999) {
        if (detail.surfaceMicro && s.normal) images.flags |= 512;
        if (detail.terrainClip && this.smallArrays && this.clipLayer >= 0) images.flags |= 1024;
      }
      if (m.images?.layer === images?.layer && m.images?.flags === images?.flags && m.images?.lightmapOffset === images?.lightmapOffset && m.images?.scanRelief === images?.scanRelief
          && m.images?.sheenOffset === images?.sheenOffset && m.images?.iridOffset === images?.iridOffset
          && m.images?.hasSheenColor === images?.hasSheenColor && m.images?.hasSheenRough === images?.hasSheenRough
          && m.images?.hasIridTex === images?.hasIridTex && m.images?.hasIridThick === images?.hasIridThick) continue;
      m.images = images; changed.push(m);
    }
    return { replaced, changed, baked };
  }

  _uploadLightmap(s) {
    const page = s?.small && this.smallArrays ? this.smallArrays : this.arrays;
    if (!s?.lightmap || s.baseLayer < 0 || !page) return;
    if (!videoModCache) { this._await(loadVideoMod().then(() => { if (!this.disposed) { s.stale = true; this.onReady(); } })); return; }
    videoModCache.uploadSliceInPlace(this.device, page.albedoArray, page.size, page.mipCount, s.baseLayer + s.lightmapOffset, s.lightmap, { decoded: this.images.get(s.lightmap.key), isSrgbTarget: true });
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

  _planCompact(sets, baseCount, maxDim, maxLayers) {
    let big = 0;
    for (const s of sets) for (const src of sourcesOf(s)) big = Math.max(big, this.sizeOf(src));
    const hasComp = sets.some((s) => sourcesOf(s).some((src) => src.compressed && src.gpuFormat));
    const maxCap = Math.min(maxDim, hasComp ? maxDim : this.maxExternalTextureSize);
    if (!big) return { split: false, size: Math.min(maxCap, Math.max(64, this.baker.size || 512)), smallSize: 0, small: [], large: sets, hasComp };
    let rawSize = hasComp ? 4 : 64;
    while (rawSize < big && rawSize < maxCap) rawSize <<= 1;
    rawSize = Math.min(rawSize, maxCap);
    const bSz = Math.min(maxDim, this.baker.size || 512);
    const bakerLiveBytes = baseCount > 0 ? bSz * bSz * (4 / 3) * 10 * baseCount : 0;

    let mergedSize = rawSize;
    if (rawSize > 1024 && sets.every((s) => !s.lightmap && sourcesOf(s).every((src) => !src.isVideo && !src.gpuTexture && this.sizeOf(src) > 0))) {
      const small = sets.filter((s) => sourcesOf(s).every((src) => this.sizeOf(src) <= 1024));
      if (small.length > 0 && small.length < sets.length) {
        const large = sets.filter((s) => !small.includes(s));
        const spareClip = Number(Boolean(this.wantsClip));
        const smallLayers = baseCount + small.reduce((n, s) => n + s.size, 0) + spareClip;
        const largeLayers = large.reduce((n, s) => n + s.size, 0);
        if (smallLayers <= maxLayers && largeLayers <= maxLayers) {
          let smallSize = 1024;
          if (baseCount > 0) {
            let maxSmall = 0;
            for (const s of small) for (const src of sourcesOf(s)) maxSmall = Math.max(maxSmall, this.sizeOf(src));
            smallSize = Math.max(64, Math.min(1024, bSz));
            while (smallSize < maxSmall && smallSize < 1024) smallSize <<= 1;
            smallSize = Math.min(1024, smallSize);
          }
          const halfOrm = rawSize === 2048 && large.every((s) => !s.trans && !s.aniso && !s.thick && !s.irid && !s.iridThick &&
            [s.mr, s.occ].every((src) => !src || this.sizeOf(src) <= 1024));
          const largeComp = large.some((s) => sourcesOf(s).some((src) => src.compressed && hasCompFeat(this.device, src.gpuFormat) && this.sizeOf(src) === rawSize));
          const largeBytes = plannedPageBytes(large, rawSize, 0, 0, true, halfOrm, this.device);
          let smallBytes = plannedPageBytes(small, smallSize, baseCount, spareClip, true, false, this.device);
          while (bakerLiveBytes + smallBytes + largeBytes > MB512 && smallSize > 256) {
            smallSize >>= 1;
            smallBytes = plannedPageBytes(small, smallSize, baseCount, spareClip, true, false, this.device);
          }
          if (bakerLiveBytes + smallBytes + largeBytes <= MB512 || largeComp) {
            return { split: true, size: rawSize, smallSize, small, large, hasComp };
          }
          mergedSize = 1024;
        }
      }
    }
    let size = Math.min(mergedSize, maxCap);
    const tight = !hasComp;
    const compAt = (sz) => sets.some((s) => sourcesOf(s).some((src) => src.compressed && hasCompFeat(this.device, src.gpuFormat) && this.sizeOf(src) === sz));
    while (!compAt(size) && size > 256 && bakerLiveBytes + plannedPageBytes(sets, size, 0, 0, tight, false, this.device) > MB512) size >>= 1;
    return { split: false, size, smallSize: 0, small: [], large: sets, hasComp };
  }

  wantedSize(usesBase) {
    const maxDim = Math.min(2048, this.device.limits?.maxTextureDimension2D ?? 2048);
    const maxLayers = this.device.limits?.maxTextureArrayLayers ?? 256;
    const baseLayers = usesBase ? Math.max(this.baker.layerCount, PBR_BASE_LAYER_COUNT) : 0;
    if (this.compactTextures && !this.oneSet) {
      return this._planCompact([...this.sets], baseLayers, maxDim, maxLayers).size;
    }
    let big = 0, layers = baseLayers;
    for (const s of this.sets) { layers += s.size; for (const src of sourcesOf(s)) big = Math.max(big, this.sizeOf(src)); }
    if (!big) return Math.min(this.maxExternalTextureSize, maxDim, Math.max(64, this.baker.size || 512));
    const hasComp = [...this.sets].some((s) => sourcesOf(s).some((src) => src.compressed && src.gpuFormat));
    let size = hasComp ? 4 : 64;
    while (size < big && size < maxDim) size <<= 1;
    while (layers > 32 && size > 256 && layers * size * size * 16 > MB512) size >>= 1;
    // Block-compressed levels have fixed dimensions and cannot be resampled on upload.
    return Math.min(size, maxDim, hasComp ? maxDim : this.maxExternalTextureSize);
  }

  build(size, usesBase) {
    const maxDim = Math.min(2048, this.device.limits?.maxTextureDimension2D ?? 2048);
    const maxLayers = this.device.limits?.maxTextureArrayLayers ?? 256;
    const old = this.arrays;
    const previous = this.smallArrays;
    const compact = this.compactTextures && !this.oneSet;
    const fit = [];
    let next = 0;

    if (compact) {
      const baseCount = usesBase && this.baker.layerCount > 0 ? this.baker.layerCount : 0;
      const plan = this._planCompact([...this.sets], baseCount, maxDim, maxLayers);
      size = plan.size;
      const split = plan.split;
      this.separate = Boolean(usesBase);
      const packCompact = (specs, sz, includePageBase, isSmallPage) => {
        const pageBase = includePageBase ? baseCount : 0;
        const tight = !plan.hasComp || split;
        let normalLayers = Math.max(1, pageBase), ormLayers = Math.max(1, pageBase);
        if (tight) {
          const rank = (s) => (s.mr || s.occ || s.trans || s.aniso || s.thick || s.irid || s.iridThick ? 0 : s.normal || s.ccNormal ? 1 : 2);
          specs.sort((a, b) => rank(a) - rank(b));
          let at = pageBase;
          for (const s of specs) {
            s.baseLayer = at;
            at += s.size;
            if (rank(s) <= 1) normalLayers = at;
            if (rank(s) === 0) ormLayers = at;
          }
        } else {
          let at = pageBase;
          for (const s of specs) { s.baseLayer = at; at += s.size; }
        }
        const halfOrm = !isSmallPage && split && sz === 2048 && !includePageBase && specs.every((s) => !s.trans && !s.aniso && !s.thick && !s.irid && !s.iridThick &&
          [s.mr, s.occ].every((src) => !src || this.sizeOf(src) <= 1024));
        return bakerModCache.createExternalMaterialArrays(this.device, this.baker, specs, {
          size: sz, includeBase: includePageBase, halfOrm,
          spareLayers: Number(isSmallPage && this.wantsClip), maxLayers, decodedCache: this.images,
          ...(tight ? { normalLayers, ormLayers } : null),
        });
      };
      if (split) {
        const smallSet = new Set(plan.small);
        for (const s of this.sets) { s.noRoom = false; s.small = smallSet.has(s); fit.push(s); }
        this.smallArrays = packCompact([...plan.small], plan.smallSize, baseCount > 0, true);
        const smallUsed = this.smallArrays.baseCount + plan.small.reduce((n, s) => n + s.size, 0);
        this.clipLayer = this.wantsClip && this.smallArrays.layerCount > smallUsed ? this.smallArrays.layerCount - 1 : -1;
        this.arrays = packCompact([...plan.large], size, false, false);
        next = this.arrays.layerCount;
      } else {
        for (const s of this.sets) {
          s.small = false;
          s.noRoom = next + s.size > maxLayers;
          s.baseLayer = s.noRoom ? -1 : next;
          if (s.noRoom) this.fail(s.label, 'texture', null, `No texture layer left for material "${s.label}" (this graphics card allows ${maxLayers}); it is drawn without its textures.`);
          else { next += s.size; fit.push(s); }
        }
        this.smallArrays = null;
        this.clipLayer = -1;
        this.arrays = packCompact([...fit], size, false, false);
      }
    } else {
      const hasCompressed = [...this.sets].some((s) => sourcesOf(s).some((src) => src.compressed && src.gpuFormat));
      this.separate = usesBase && !this.oneSet && (size > 1024 || hasCompressed);
      const includeBase = usesBase && !this.separate && this.baker.layerCount > 0;
      next = includeBase ? this.baker.layerCount : 0;
      for (const s of this.sets) {
        s.small = false;
        s.noRoom = next + s.size > maxLayers;
        s.baseLayer = s.noRoom ? -1 : next;
        if (s.noRoom) this.fail(s.label, 'texture', null, `No texture layer left for material "${s.label}" (this graphics card allows ${maxLayers}); it is drawn without its textures.`);
        else { next += s.size; fit.push(s); }
      }
      this.smallArrays = null;
      this.clipLayer = -1;
      this.arrays = bakerModCache.createExternalMaterialArrays(this.device, this.baker, fit, {
        size, includeBase, spareLayers: Math.min(8, maxLayers - next), maxLayers, decodedCache: this.images,
      });
      if (!this.oneSet && !this._warnedEnlarged && this.arrays && this.arrays.size > 1024) {
        const smallCount = fit.filter((s) => sourcesOf(s).every((src) => { const d = this.sizeOf(src); return d > 0 && d <= 1024; })).length;
        if (smallCount > 0 && smallCount < fit.length) {
          this._warnedEnlarged = true;
          const mib = Math.round(arrayBytes(this.arrays) / (1024 * 1024));
          const msg = `External material texture array enlarged ${smallCount} smaller material(s) (<= 1024 px) to ${this.arrays.size}x${this.arrays.size} across ${this.arrays.layerCount} layers (~${mib} MiB GPU memory). Pass compactTextures: true to split small and large pictures into separate pages and trim unused normal/ORM layers.`;
          if (typeof this.onWarning === 'function') this.onWarning('texture-atlas-enlarged', msg);
          else console.warn(`[Gelatin] (texture-atlas-enlarged) ${msg}`);
        }
      }
    }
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
          this.arrays?.size > 1024 && this.sizeOf(src) === 0) this.outdated = true;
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
