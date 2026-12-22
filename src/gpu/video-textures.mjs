// @gelatin/engine/gpu/video-textures — Lazy-loaded B1 Live Video & Dynamic Canvas Texture Manager + In-Place Atlas Slice Uploader (0 B in /gpu).
// Supports:
//   - Path A: Zero-copy `device.importExternalTexture({ source })` for HTMLVideoElement / VideoFrame on @group(2) & sprites,
//             with automatic graceful fallback to cached `rgba8unorm` texture_2d when paused / mipmaps / unsupported.
//   - Path B: In-place `queue.copyExternalImageToTexture` / compute resize+mip streaming into MaterialTextures 2D-array slices
//             (0 atlas rebuilds, 0 CPU getImageData readbacks, frame-deduplicated via requestVideoFrameCallback / currentTime).
//   - Shared in-place slice uploader also drives B3 UV2 `lightmapTexture` slices (`baseLayer + 1` or `baseLayer + 2`).
import { pictureSize } from './texture-source.mjs';

export const VIDEO_RESIZE_MIP_WGSL = `struct VideoBlitParams{w:u32,h:u32,flags:u32,pad:u32};
@group(0)@binding(0)var<uniform>u_vid:VideoBlitParams;
@group(0)@binding(1)var srcTex:texture_2d<f32>;
@group(0)@binding(2)var smp:sampler;
@group(0)@binding(3)var dstTex:texture_storage_2d<rgba8unorm,write>;
fn lin2srgb(c:vec3f)->vec3f{
  let x=clamp(c,vec3f(0.0),vec3f(1.0));
  return select(1.055*pow(max(x,vec3f(1e-6)),vec3f(1.0/2.4))-0.055,x*12.92,x<=vec3f(0.0031308));
}
fn srgb2lin(c:vec3f)->vec3f{
  let x=clamp(c,vec3f(0.0),vec3f(1.0));
  return select(pow((x+0.055)/1.055,vec3f(2.4)),x/12.92,x<=vec3f(0.04045));
}
@compute @workgroup_size(8,8,1)fn cs_video_blit(@builtin(global_invocation_id)g:vec3u){
  if(g.x>=u_vid.w||g.y>=u_vid.h){return;}
  var uv=(vec2f(g.xy)+vec2f(0.5))/vec2f(f32(u_vid.w),f32(u_vid.h));
  if((u_vid.flags&2u)!=0u){uv.y=1.0-uv.y;}
  var c=textureSampleLevel(srcTex,smp,uv,0.0);
  if((u_vid.flags&1u)!=0u){c=vec4f(lin2srgb(c.rgb),c.a);}
  textureStore(dstTex,vec2i(g.xy),c);
}
@compute @workgroup_size(8,8,1)fn cs_video_mip(@builtin(global_invocation_id)g:vec3u){
  if(g.x>=u_vid.w||g.y>=u_vid.h){return;}
  let sw=max(u_vid.w*2u,1u);let sh=max(u_vid.h*2u,1u);
  let mx=vec2i(i32(sw)-1,i32(sh)-1);let b=vec2i(g.xy)*2;
  var c0=textureLoad(srcTex,min(b,mx),0);
  var c1=textureLoad(srcTex,min(b+vec2i(1,0),mx),0);
  var c2=textureLoad(srcTex,min(b+vec2i(0,1),mx),0);
  var c3=textureLoad(srcTex,min(b+vec2i(1,1),mx),0);
  var avg:vec4f;
  if((u_vid.flags&4u)!=0u){
    let rgb=(srgb2lin(c0.rgb)+srgb2lin(c1.rgb)+srgb2lin(c2.rgb)+srgb2lin(c3.rgb))*0.25;
    avg=vec4f(lin2srgb(rgb),(c0.a+c1.a+c2.a+c3.a)*0.25);
  }else{
    avg=(c0+c1+c2+c3)*0.25;
  }
  textureStore(dstTex,vec2i(g.xy),avg);
}`;

const isVideoEl = (v) => Boolean(v && ((typeof HTMLVideoElement !== 'undefined' && v instanceof HTMLVideoElement) || (typeof v.readyState === 'number' && typeof v.videoWidth === 'number')));
const isVideoFrame = (v) => Boolean(v && ((typeof VideoFrame !== 'undefined' && v instanceof VideoFrame) || (typeof v.codedWidth === 'number' && typeof v.timestamp === 'number' && typeof v.close === 'function')));
const isCanvasLike = (v) => Boolean(v && ((typeof HTMLCanvasElement !== 'undefined' && v instanceof HTMLCanvasElement) || (typeof OffscreenCanvas !== 'undefined' && v instanceof OffscreenCanvas) || (typeof v.getContext === 'function' && typeof v.width === 'number')));
const isVideoReady = (v) => (isVideoFrame(v) ? (v.displayWidth ?? v.codedWidth ?? 0) > 0 : isVideoEl(v) ? v.readyState >= 2 && (v.videoWidth | 0) > 0 && (v.videoHeight | 0) > 0 : true);

const DEV_CTX = /* @__PURE__ */ new WeakMap();
function getBlitCtx(device) {
  let c = DEV_CTX.get(device);
  if (c) return c;
  const mod = device.createShaderModule({ label: 'video-blit-shader', code: VIDEO_RESIZE_MIP_WGSL });
  const bgl = device.createBindGroupLayout({
    label: 'video-blit-bgl',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d' } },
    ],
  });
  const pl = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  c = {
    bgl,
    blitPipe: device.createComputePipeline({ label: 'video-blit-pipe', layout: pl, compute: { module: mod, entryPoint: 'cs_video_blit' } }),
    mipPipe: device.createComputePipeline({ label: 'video-mip-pipe', layout: pl, compute: { module: mod, entryPoint: 'cs_video_mip' } }),
    sampler: device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' }),
    uni: device.createBuffer({ label: 'video-blit-uni', size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
    u32: new Uint32Array(4),
  };
  DEV_CTX.set(device, c);
  return c;
}

const v2d = (tex, layer, mip, extra) => tex.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: mip, mipLevelCount: 1, ...extra });

function runMipChain(device, ctx, dstTex, w0, h0, mipCount, layer, isSrgbTarget) {
  if (mipCount <= 1) return;
  const extraRead = isSrgbTarget ? { format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING } : undefined;
  const extraWrite = isSrgbTarget ? { format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING } : undefined;
  const flags = isSrgbTarget ? 4 : 0;
  for (let m = 1; m < mipCount; m++) {
    const w = Math.max(1, w0 >> m), h = Math.max(1, h0 >> m);
    ctx.u32[0] = w; ctx.u32[1] = h; ctx.u32[2] = flags; ctx.u32[3] = 0;
    device.queue.writeBuffer(ctx.uni, 0, ctx.u32);
    const enc = device.createCommandEncoder({ label: 'video-mip' });
    const pass = enc.beginComputePass();
    pass.setPipeline(ctx.mipPipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: ctx.bgl,
      entries: [
        { binding: 0, resource: { buffer: ctx.uni, offset: 0, size: 16 } },
        { binding: 1, resource: v2d(dstTex, layer, m - 1, extraRead) },
        { binding: 2, resource: ctx.sampler },
        { binding: 3, resource: v2d(dstTex, layer, m, extraWrite) },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);
    pass.end();
    device.queue.submit([enc.finish()]);
  }
}

/**
 * Stream any live source (HTMLVideoElement, VideoFrame, Canvas, ImageBitmap, RGBA Uint8Array, or GPUTexture)
 * directly into slice `layer` of an existing 2D-array atlas texture (`0` atlas rebuilds, `0` CPU readbacks).
 */
export function uploadSliceInPlace(device, dstArrayTex, dstSize, dstMips, layer, src, opts = null) {
  if (!device || !dstArrayTex || !src || layer < 0) return false;
  const isSrgbTarget = opts?.isSrgbTarget !== false;
  const flipY = Boolean(opts?.flipY ?? src.flipY);
  const wantMips = dstMips > 1 && opts?.mipmaps !== false;
  const encodeLin = Boolean(isSrgbTarget && src.srgb === false);
  const stagingRef = opts?.stagingRef ?? null;

  const ensureStaging = (w, h) => {
    const cur = stagingRef?.tex;
    if (cur && cur.width === w && cur.height === h) return cur;
    if (cur) try { cur.destroy(); } catch { /* old staging gone */ }
    const tex = device.createTexture({
      label: 'live-tex-staging',
      size: [w, h, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    if (stagingRef) stagingRef.tex = tex;
    return tex;
  };

  let srcTex = null;
  let tempTex = null;
  const bm = opts?.decoded ?? src.bitmap;
  if (bm) {
    if (!isVideoReady(bm)) return false;
    const [w, h] = pictureSize(bm);
    if (!(w > 0 && h > 0)) return false;
    if (typeof device.queue.copyExternalImageToTexture === 'function') {
      if (w === dstSize && h === dstSize && !encodeLin && !wantMips) {
        device.queue.copyExternalImageToTexture({ source: bm, flipY }, { texture: dstArrayTex, mipLevel: 0, origin: [0, 0, layer] }, [dstSize, dstSize]);
        return true;
      }
      const st = ensureStaging(w, h);
      if (!stagingRef) tempTex = st;
      device.queue.copyExternalImageToTexture({ source: bm, flipY: false }, { texture: st }, [w, h]);
      srcTex = st;
    } else {
      return false;
    }
  } else if (src.rgba) {
    const w = src.width | 0, h = src.height | 0;
    if (!(w > 0 && h > 0)) return false;
    if (w === dstSize && h === dstSize && !encodeLin && !flipY) {
      device.queue.writeTexture({ texture: dstArrayTex, mipLevel: 0, origin: [0, 0, layer] }, src.rgba, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
      if (wantMips) runMipChain(device, getBlitCtx(device), dstArrayTex, dstSize, dstSize, dstMips, layer, isSrgbTarget);
      return true;
    }
    const st = ensureStaging(w, h);
    if (!stagingRef) tempTex = st;
    device.queue.writeTexture({ texture: st }, src.rgba, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
    srcTex = st;
  } else if (src.gpuTexture) {
    srcTex = src.gpuTexture;
  } else {
    return false;
  }

  const ctx = getBlitCtx(device);
  const extraWrite = isSrgbTarget ? { format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING } : undefined;
  ctx.u32[0] = dstSize; ctx.u32[1] = dstSize; ctx.u32[2] = (encodeLin ? 1 : 0) | (flipY ? 2 : 0); ctx.u32[3] = 0;
  device.queue.writeBuffer(ctx.uni, 0, ctx.u32);
  const enc = device.createCommandEncoder({ label: 'live-slice-blit' });
  const pass = enc.beginComputePass();
  pass.setPipeline(ctx.blitPipe);
  pass.setBindGroup(0, device.createBindGroup({
    layout: ctx.bgl,
    entries: [
      { binding: 0, resource: { buffer: ctx.uni, offset: 0, size: 16 } },
      { binding: 1, resource: srcTex.createView({ dimension: '2d' }) },
      { binding: 2, resource: ctx.sampler },
      { binding: 3, resource: v2d(dstArrayTex, layer, 0, extraWrite) },
    ],
  }));
  pass.dispatchWorkgroups(Math.ceil(dstSize / 8), Math.ceil(dstSize / 8), 1);
  pass.end();
  device.queue.submit([enc.finish()]);
  if (wantMips) runMipChain(device, ctx, dstArrayTex, dstSize, dstSize, dstMips, layer, isSrgbTarget);
  if (tempTex) try { tempTex.destroy(); } catch { /* staging gone */ }
  return true;
}

/** In-place PBR 2D-array atlas slice upload across matching `MaterialTextures` sets (`0` atlas rebuilds!). */
export function updateAtlasLayer(texSys, srcOrKey, opts = null) {
  const up = opts?.uploadFn ?? uploadSliceInPlace;
  if (!texSys?.arrays || !up || texSys.disposed) return false;
  const key = srcOrKey?.key ?? srcOrKey?.source ?? srcOrKey;
  let did = false;
  for (const s of texSys.sets) {
    if ((opts?.set && s !== opts.set) || s.baseLayer < 0) continue;
    const page = s.small && texSys.smallArrays ? texSys.smallArrays : texSys.arrays;
    for (const [k, arr, off, srgb] of [
      ['baseColor', page.albedoArray, 0, true],
      ['emissive', page.albedoArray, 1, true],
      ['lightmap', page.albedoArray, s.lightmapOffset, true],
      ['mr', page.ormArray, 0, false],
    ]) {
      if (opts?.slot && opts.slot !== k) continue;
      const src = s[k];
      if (!src || (src.key !== key && src.bitmap !== key && src !== key)) continue;
      if (up(texSys.device, arr, page.size, page.mipCount, s.baseLayer + off, src, { ...opts, decoded: texSys.images.get(src.key), isSrgbTarget: srgb })) did = true;
    }
  }
  return did;
}

/**
 * Manages live zero-copy video (`GPUExternalTexture`) and dynamic canvas textures (`queue.copyExternalImageToTexture`),
 * frame-deduplicated via `requestVideoFrameCallback` / `currentTime`, with 0 atlas rebuilds and full TDR recovery.
 */
export class LiveTextureManager {
  constructor(device) {
    this.device = device;
    this.handles = new Set();
    this.atlasEntries = new Map(); // srcKey -> Set<entry>
    this.disposed = false;
  }

  get count() {
    let n = this.handles.size;
    for (const s of this.atlasEntries.values()) n += s.size;
    return n;
  }

  _hookVideo(el, onFrame) {
    if (!isVideoEl(el) || typeof el.requestVideoFrameCallback !== 'function') return null;
    const state = { id: 0, active: true };
    const cb = () => {
      if (!state.active || this.disposed) return;
      onFrame();
      try { state.id = el.requestVideoFrameCallback(cb); } catch { /* detached */ }
    };
    try { state.id = el.requestVideoFrameCallback(cb); } catch { /* unavailable */ }
    return {
      cancel() {
        state.active = false;
        if (state.id && typeof el.cancelVideoFrameCallback === 'function') {
          try { el.cancelVideoFrameCallback(state.id); } catch { /* gone */ }
        }
      },
    };
  }

  /** Create a live `ExternalTextureHandle` supporting Path A (`importExternalTexture`) + automatic `texture_2d` fallback. */
  createExternalTexture(source, opts = {}) {
    const src = source?.source ?? source;
    const autoUpdate = opts.autoUpdate ?? true;
    const flipY = Boolean(opts.flipY);
    const mipmaps = Boolean(opts.mipmaps);
    const srgb = opts.srgb !== false;
    const isVid = isVideoEl(src) || isVideoFrame(src);
    const mgr = this;

    const entry = {
      source: src,
      autoUpdate,
      flipY,
      mipmaps,
      srgb,
      isVid,
      dirty: true,
      lastTime: -1,
      fallbackTex: null,
      fallbackView: null,
      width: 1,
      height: 1,
      disposed: false,
      rvfc: null,
    };

    const ensureFallback = (dev, w, h) => {
      const tw = Math.max(1, w | 0), th = Math.max(1, h | 0);
      if (entry.fallbackTex && entry.width === tw && entry.height === th) return entry.fallbackTex;
      if (entry.fallbackTex) try { entry.fallbackTex.destroy(); } catch { /* replaced */ }
      const mips = mipmaps ? Math.floor(Math.log2(Math.max(tw, th))) + 1 : 1;
      const tex = dev.createTexture({
        label: 'live-external-fallback',
        size: [tw, th, 1],
        mipLevelCount: mips,
        format: 'rgba8unorm',
        ...(srgb ? { viewFormats: ['rgba8unorm-srgb'] } : null),
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | (mips > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
      });
      if (tw === 1 && th === 1) {
        dev.queue.writeTexture({ texture: tex }, new Uint8Array([0, 0, 0, 0]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
      }
      entry.fallbackTex = tex;
      entry.fallbackView = tex.createView({ dimension: '2d', ...(srgb ? { format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING } : null) });
      entry.width = tw;
      entry.height = th;
      entry.mipCount = mips;
      return tex;
    };

    const uploadFallback = (dev = mgr.device) => {
      if (!dev || entry.disposed) return false;
      if (!isVideoReady(src)) { ensureFallback(dev, 1, 1); return false; }
      const [w, h] = pictureSize(src);
      if (!(w > 0 && h > 0)) { ensureFallback(dev, 1, 1); return false; }
      const tex = ensureFallback(dev, w, h);
      if (typeof dev.queue.copyExternalImageToTexture === 'function') {
        dev.queue.copyExternalImageToTexture({ source: src, flipY }, { texture: tex }, [w, h]);
        if (mipmaps && entry.mipCount > 1) {
          runMipChain(dev, getBlitCtx(dev), tex, w, h, entry.mipCount, 0, srgb);
        }
        entry.dirty = false;
        if (isVideoEl(src)) entry.lastTime = src.currentTime ?? 0;
        return true;
      }
      return false;
    };

    entry.rvfc = this._hookVideo(src, () => { entry.dirty = true; });
    ensureFallback(this.device, ...pictureSize(src).map((v) => v || 1));
    uploadFallback(this.device);

    const handle = {
      source: src,
      dynamic: true,
      autoUpdate,
      flipY,
      mipmaps,
      srgb,
      get isExternal() { return Boolean(isVid && !mipmaps && typeof mgr.device?.importExternalTexture === 'function'); },
      get texture() { return entry.fallbackTex; },
      get view() { return entry.fallbackView; },
      get width() { return entry.width; },
      get height() { return entry.height; },
      get dirty() { return entry.dirty; },
      markDirty() { entry.dirty = true; },
      update(dev = mgr.device) { entry.dirty = true; return uploadFallback(dev); },
      /** Path A zero-copy `GPUExternalTexture` per-frame import (falls back to `texture_2d` view if paused/mipmaps/unsupported). */
      getExternalTexture(dev = mgr.device) {
        if (entry.disposed || !dev) return null;
        if (isVid && !mipmaps && isVideoReady(src) && typeof dev.importExternalTexture === 'function') {
          try {
            return { resource: dev.importExternalTexture({ source: src }), isExternal: true };
          } catch { /* fallback to 2D texture on cross-origin or unsupported video codec */ }
        }
        if (entry.dirty || (isVideoEl(src) && src.currentTime !== entry.lastTime)) uploadFallback(dev);
        return { resource: entry.fallbackView, isExternal: false };
      },
      dispose() {
        if (entry.disposed) return;
        entry.disposed = true;
        entry.rvfc?.cancel();
        if (entry.fallbackTex) try { entry.fallbackTex.destroy(); } catch { /* gone */ }
        entry.fallbackTex = entry.fallbackView = null;
        mgr.handles.delete(entry);
      },
    };
    entry.handle = handle;
    entry.uploadFallback = uploadFallback;
    entry.ensureFallback = ensureFallback;
    this.handles.add(entry);
    return handle;
  }

  /** Register a dynamic PBR atlas source (video or canvas) for Path B in-place streaming without atlas rebuilds. */
  registerAtlas(set, slot, src, layerOffset = 0, opts = {}) {
    if (!set || !src) return null;
    const key = src.key ?? src.bitmap ?? src;
    let bucket = this.atlasEntries.get(key);
    if (!bucket) this.atlasEntries.set(key, (bucket = new Set()));
    for (const existing of bucket) if (existing.set === set && existing.slot === slot) return existing;
    const bm = src.bitmap;
    const isVid = isVideoEl(bm) || isVideoFrame(bm);
    const entry = {
      set, slot, src, layerOffset,
      isVid,
      autoUpdate: opts.autoUpdate ?? (isVid ? true : 'manual'),
      flipY: Boolean(opts.flipY ?? src.flipY),
      mipmaps: opts.mipmaps !== false,
      dirty: false,
      lastTime: isVideoEl(bm) ? (bm.currentTime ?? -1) : -1,
      stagingRef: { tex: null },
      rvfc: null,
    };
    entry.rvfc = this._hookVideo(bm, () => { entry.dirty = true; });
    bucket.add(entry);
    return entry;
  }

  unregisterSet(set) {
    for (const [k, bucket] of this.atlasEntries) {
      for (const e of bucket) {
        if (e.set !== set) continue;
        e.rvfc?.cancel();
        if (e.stagingRef.tex) try { e.stagingRef.tex.destroy(); } catch { /* gone */ }
        bucket.delete(e);
      }
      if (!bucket.size) this.atlasEntries.delete(k);
    }
  }

  /** Mark matching handles and/or PBR atlas slices dirty and upload in-place immediately (`0` atlas rebuilds!). */
  updateTexture(targetOrSource, slot = null, world = null) {
    let updated = 0;
    const texSys = world?.textures ?? world;
    const keys = new Set();
    if (targetOrSource != null) {
      keys.add(targetOrSource);
      if (targetOrSource.source) keys.add(targetOrSource.source);
      if (targetOrSource.key) keys.add(targetOrSource.key);
    }
    // Resolve object id or material id/name -> material texture sources
    if (world?.records && (typeof targetOrSource === 'string' || typeof targetOrSource === 'number')) {
      const rec = typeof targetOrSource === 'string' ? world.records.byId.get(targetOrSource) : null;
      const mat = rec?.material ?? world.findMaterial?.(targetOrSource);
      const set = mat?.textures;
      if (set) {
        const slots = slot ? [slot] : ['baseColor', 'emissive', 'lightmap', 'normal', 'mr', 'occ', 'trans', 'aniso', 'thick', 'sheenColor', 'sheenRough', 'irid', 'iridThick'];
        const slotAlias = { baseColorTexture: 'baseColor', emissiveTexture: 'emissive', lightmapTexture: 'lightmap', normalTexture: 'normal', metallicRoughnessTexture: 'mr', occlusionTexture: 'occ', transmissionTexture: 'trans', anisotropyTexture: 'aniso', thicknessTexture: 'thick', sheenColorTexture: 'sheenColor', sheenRoughnessTexture: 'sheenRough', iridescenceTexture: 'irid', iridescenceThicknessTexture: 'iridThick' };
        for (const sl of slots) {
          const k = slotAlias[sl] ?? sl;
          const src = set[k];
          if (src) {
            keys.add(src.key);
            if (texSys?.updateTextureLayer?.(src.key, { set, slot: k, stagingRef: null, updateFn: updateAtlasLayer, uploadFn: uploadSliceInPlace })) updated++;
          }
        }
      }
    }
    // Check ExternalTextureHandles
    for (const h of this.handles) {
      if (keys.has(h.handle) || keys.has(h.source)) {
        h.dirty = true;
        if (h.uploadFallback(this.device)) updated++;
      }
    }
    // Check registered PBR atlas entries or direct MaterialTextures in-place slice update
    for (const k of keys) {
      const bucket = this.atlasEntries.get(k);
      if (bucket) {
        for (const e of bucket) {
          if (slot && e.slot !== slot) continue;
          e.dirty = true;
          if (texSys?.updateTextureLayer?.(k, { set: e.set, slot: e.slot, stagingRef: e.stagingRef, flipY: e.flipY, mipmaps: e.mipmaps, updateFn: updateAtlasLayer, uploadFn: uploadSliceInPlace })) {
            e.dirty = false;
            updated++;
          }
        }
      } else if (texSys?.updateTextureLayer && texSys.updateTextureLayer(k, { slot, updateFn: updateAtlasLayer, uploadFn: uploadSliceInPlace })) {
        updated++;
      }
    }
    return updated > 0;
  }

  /** Per-frame zero-overhead tick (`0.00 ms` when `count === 0` or video is paused!). */
  tick(rendererOrWorld) {
    if (this.disposed || this.count === 0) return 0;
    const world = rendererOrWorld?._world ?? rendererOrWorld?.world ?? rendererOrWorld;
    const texSys = world?.textures ?? null;
    let updated = 0;

    for (const h of this.handles) {
      if (h.disposed) continue;
      let need = h.dirty;
      if (!need && h.autoUpdate === 'always') need = true;
      else if (!need && h.autoUpdate && isVideoEl(h.source) && isVideoReady(h.source)) {
        const ct = h.source.currentTime ?? 0;
        if (ct !== h.lastTime) need = true;
      }
      if (need && h.uploadFallback(this.device)) updated++;
    }

    if (texSys?.arrays) {
      for (const [k, bucket] of this.atlasEntries) {
        for (const e of bucket) {
          let need = e.dirty;
          if (!need && e.autoUpdate === 'always') need = true;
          else if (!need && e.autoUpdate && isVideoEl(e.src.bitmap) && isVideoReady(e.src.bitmap)) {
            const ct = e.src.bitmap.currentTime ?? 0;
            if (ct !== e.lastTime) { need = true; e.lastTime = ct; }
          }
          if (need) {
            if (texSys.updateTextureLayer(k, { set: e.set, slot: e.slot, stagingRef: e.stagingRef, flipY: e.flipY, mipmaps: e.mipmaps, updateFn: updateAtlasLayer, uploadFn: uploadSliceInPlace })) {
              e.dirty = false;
              if (isVideoEl(e.src.bitmap)) e.lastTime = e.src.bitmap.currentTime ?? e.lastTime;
              updated++;
            }
          }
        }
      }
    }
    return updated;
  }

  /** TDR recovery: release stale GPU textures from lost device and mark all live sources dirty for re-upload. */
  recover(newDevice) {
    this.device = newDevice;
    for (const h of this.handles) {
      if (h.fallbackTex) try { h.fallbackTex.destroy(); } catch { /* lost device */ }
      h.fallbackTex = h.fallbackView = null;
      h.dirty = true;
      h.ensureFallback(newDevice, ...pictureSize(h.source).map((v) => v || 1));
      h.uploadFallback(newDevice);
    }
    for (const bucket of this.atlasEntries.values()) {
      for (const e of bucket) {
        if (e.stagingRef.tex) try { e.stagingRef.tex.destroy(); } catch { /* lost device */ }
        e.stagingRef.tex = null;
        e.dirty = true;
        e.lastTime = -1;
      }
    }
  }

  destroy() {
    this.disposed = true;
    for (const h of [...this.handles]) h.handle.dispose();
    for (const bucket of this.atlasEntries.values()) {
      for (const e of bucket) {
        e.rvfc?.cancel();
        if (e.stagingRef.tex) try { e.stagingRef.tex.destroy(); } catch { /* gone */ }
      }
    }
    this.handles.clear();
    this.atlasEntries.clear();
  }
}

export const createLiveTextureManager = (device) => new LiveTextureManager(device);
export { isVideoEl, isVideoFrame, isCanvasLike };
