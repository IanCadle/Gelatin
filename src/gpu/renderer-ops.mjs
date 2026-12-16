// @gelatin/engine/gpu/renderer-ops — Lazy-loaded async GPU operations (picking, scatter readback, GPU benchmark, exponential-backoff TDR recovery, ocean/HDRI setup, G3 staged pass execution, G4 zero-copy GPU RTT)
import { clamp, mat4, warnOnce } from '../core/index.mjs';
import { R1_FEATURES, buildGpuDeviceDesc } from '../core/names.mjs';
import { extractReversedZFrustumPlanes } from './frustum.mjs';
import { shadowSphere, sunAreas, sunMatrix } from './sun-shadow.mjs';

const DEFAULT_BACKOFF_MS = [200, 600, 1500];

export const RTT_MIP_WGSL = `@group(0)@binding(0)var srcTex:texture_2d<f32>;@group(0)@binding(1)var srcSmp:sampler;
struct MOut{@builtin(position)pos:vec4f,@location(0)uv:vec2f};
@vertex fn vs_mip(@builtin(vertex_index)v:u32)->MOut{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return MOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));}
@fragment fn fs_mip(i:MOut)->@location(0)vec4f{return textureSampleLevel(srcTex,srcSmp,i.uv,0.0);}`;

/** Update sun shadow cascade matrices, dirty latch, and static/fixed-bounds freeze state. */
export function updateSunShadows(r, e, sun, eyeRel, targetRel, useRte, ox, oy, oz) {
  const [sun0, sun1] = r._sunMatrices;
  const sunMoved = Math.abs(sun[0] - r._lastSunDir[0]) > 1e-6 || Math.abs(sun[1] - r._lastSunDir[1]) > 1e-6 || Math.abs(sun[2] - r._lastSunDir[2]) > 1e-6;
  const cfgChanged = r._lastShadowBounds !== e.shadowBounds || r._lastShadowRange !== e.shadowRange;
  if (r._aside && r._staticSunCount > 0 && !r._sunShadowInvalid && r._lastShadowVer === r._world.shadowVersion && r._lastShadowSize === r._shadowSize && !sunMoved) {
    sun0.set(r._lastSunMat0); sun1.set(r._lastSunMat1);
    return { singleCascade: r._activeSunCascades === 1, sharpRadius: r._lastSharpR || 1, sharpAhead: r._lastSharpA || 1, wideRadius: r._lastWideR || 1, sunDirty: false };
  }
  if (e.shadowAutoUpdate === false && !e.shadowBounds && !cfgChanged && r._staticSunCount > 0 && !r._sunShadowInvalid
    && r._lastShadowVer === r._world.shadowVersion && r._lastShadowSize === r._shadowSize && !sunMoved) {
    sun0.set(r._lastSunMat0); sun1.set(r._lastSunMat1);
    return { singleCascade: r._activeSunCascades === 1, sharpRadius: r._lastSharpR || 1, sharpAhead: r._lastSharpA || 1, wideRadius: r._lastWideR || 1, sunDirty: false };
  }
  r._lastShadowBounds = e.shadowBounds; r._lastShadowRange = e.shadowRange;
  let sharp, wide;
  const fb = e.shadowBounds;
  if (fb) {
    const c = fb.center ? [fb.center[0] - ox, fb.center[1] - oy, fb.center[2] - oz] : [-ox, -oy, -oz];
    const hasBox = fb.left != null && fb.right != null && fb.bottom != null && fb.top != null;
    const rad = hasBox ? Math.max(Math.abs(fb.left), Math.abs(fb.right), Math.abs(fb.bottom), Math.abs(fb.top)) : Math.max(0.5, Number(fb.radius) || 40);
    const back = fb.back ?? fb.distance ?? Math.max(rad * 2.5, 128);
    sharp = wide = {
      center: c, radius: rad, ahead: rad, back, near: fb.near ?? Math.max(0.05, back * 0.02), far: fb.far ?? back * 2.5,
      ...(hasBox ? { left: fb.left, right: fb.right, bottom: fb.bottom, top: fb.top } : null),
      singleCascade: fb.singleCascade !== false,
    };
  } else {
    const rawBox = r._world.shadowBox();
    const shiftedBox = useRte
      ? { lo: [rawBox.lo[0] - ox, rawBox.lo[1] - oy, rawBox.lo[2] - oz], hi: [rawBox.hi[0] - ox, rawBox.hi[1] - oy, rawBox.hi[2] - oz] }
      : rawBox;
    [sharp, wide] = sunAreas(shadowSphere(shiftedBox, r._shadowBounds.values()), eyeRel, targetRel, e.shadowRange, { isTbdr: r._isTbdr });
  }
  const singleCascade = Boolean(sharp.singleCascade);
  r._activeSunCascades = singleCascade ? 1 : 2;
  const sharpRadius = (r._lastSharpR = sharp.radius), sharpAhead = (r._lastSharpA = sharp.ahead), wideRadius = (r._lastWideR = wide.radius);
  r._shadowArea = { center: [wide.center[0] + ox, wide.center[1] + oy, wide.center[2] + oz], radius: wide.radius };
  sunMatrix(sharp, sun, r._shadowSize, mat4.ortho01, sun0);
  extractReversedZFrustumPlanes(sun0, r._sunPlanes[0]);
  r._clipGrids?.[0]?.update(sharp, sun, r._shadowSize);
  if (singleCascade) {
    sun1.set(sun0);
    r._sunPlanes[1].set(r._sunPlanes[0]);
  } else {
    sunMatrix(wide, sun, r._shadowSize, mat4.ortho01, sun1);
    extractReversedZFrustumPlanes(sun1, r._sunPlanes[1]);
    r._clipGrids?.[1]?.update(wide, sun, r._shadowSize);
  }
  let changed = r._sunShadowInvalid || r._lastShadowVer !== r._world.shadowVersion || r._lastShadowSize !== r._shadowSize || sunMoved;
  if (!changed) {
    for (let i = 0; i < 16; i++) {
      if (Math.abs(sun0[i] - r._lastSunMat0[i]) > 1e-6 || (!singleCascade && Math.abs(sun1[i] - r._lastSunMat1[i]) > 1e-6)) { changed = true; break; }
    }
  }
  const latch = (e.shadowAutoUpdate === false || Boolean(e.shadowBounds)) ? 1 : 8;
  const sunDirty = changed ? (r._staticSunCount = 0, true) : r._staticSunCount < latch;
  return { singleCascade, sharpRadius, sharpAhead, wideRadius, sunDirty };
}

/** Tiny inline 1x1 black HDRI fallback so minimal 1-ball scenes never fetch hdri.mjs. */
export function makeInlineHdriFallback(device) {
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  const zero = new Uint16Array(4);
  const mk = () => {
    const t = device.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage });
    device.queue.writeTexture({ texture: t }, zero, { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
    return t;
  };
  const envTex = mk(), irrTex = mk();
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge' });
  return {
    envTex, envView: envTex.createView(), irrTex, irrView: irrTex.createView(), sampler,
    width: 1, height: 1, mipCount: 1, isActive: false,
    destroy() { try { envTex.destroy(); } catch { /* gone */ } try { irrTex.destroy(); } catch { /* gone */ } },
  };
}

export function getFrameGraphTargetsOp(r) {
  const rt = r._rt, msaa1 = r._settings.msaa === 1;
  let normalView = rt.nv ?? null, motionView = rt.mvv ?? null;
  for (const p of r._visProviders.values()) {
    if (!normalView && p.getNormalView) normalView = p.getNormalView() ?? null;
    if (!motionView && p.getMotionView) motionView = p.getMotionView() ?? null;
  }
  const directSwap = Boolean(r._currentSwapView);
  return {
    width: r.width, height: r.height, msaa: r._settings.msaa, swapFormat: r.swapFormat,
    isDirectSwapchain: directSwap, swapView: r._currentSwapView, clearDepthFirst: Boolean(r._visClearDepthFirst),
    colorTexture: rt.h ?? null, colorView: r._currentSwapView ?? rt.hv ?? null,
    opaqueColorTexture: rt.oc ?? null, opaqueColorView: rt.ocv ?? null,
    depthTexture: rt.d ?? null, depthView: rt.dv ?? null,
    resolvedDepthTexture: (r._depthInDv && msaa1 ? rt.d : rt.od) ?? (msaa1 ? rt.d ?? null : null),
    resolvedDepthView: (r._depthInDv && msaa1 ? rt.dv : rt.odv) ?? (msaa1 ? rt.dv ?? null : null),
    motionTexture: rt.mv ?? null, motionView,
    normalTexture: rt.n ?? null, normalView,
    reactiveTexture: rt.rx ?? null, reactiveView: rt.rxv ?? null,
    frameUniformBuffer: r._frameBuffer ?? null,
    mainSceneBindGroupLayout: r._pipes?.layouts.mainScene ?? null,
    mainSceneBindGroup: r._bg.mainScene ?? null,
    prevViewProj: r._prevViewProj ?? r._steadyViewProj, viewProj: r._steadyViewProj,
    hasValidPrevDepth: r.hasValidPrevDepth(),
  };
}

export function rebuildForMsaaOp(r, nextMsaa, kinds) {
  if (r._settings.msaa === nextMsaa) return;
  r._settings.msaa = nextMsaa;
  if (!r.device || r.deviceLost || r.disposed) return;
  const w = r.width, h = r.height;
  r._destroyCaches();
  r._pipes = r._makePipes(r._pipes?.layouts ?? null);
  r._freeTargets(); r.width = r.height = 0; r.resize(w, h);
  if (r._world) {
    r._world.layouts = r._pipes.layouts; r._pipes.traits = r._world.traits;
    r._pipes.simpleFlags = r._computeSimpleFlags(r._world); r._world.regroup();
  }
  for (const kind of kinds) for (const { desc } of [...r._passes[kind].values()]) r._addPass(kind, desc);
}

/** Build rich G3 PassContext with lazily resolved HDR/opaque/depth/velocity views. */
export function makePassCtx(r, baseCtx, extra = null) {
  const rt = r._rt, msaa1 = r._settings.msaa === 1;
  let velocityView = rt.mvv ?? null;
  if (!velocityView && r._visProviders?.size) {
    for (const vp of r._visProviders.values()) {
      if (vp.getMotionView) { velocityView = vp.getMotionView() ?? null; if (velocityView) break; }
    }
  }
  const out = {
    ...baseCtx,
    hdrColorView: r._currentSwapView ?? rt.hv ?? null,
    opaqueColorView: rt.ocv ?? null,
    resolvedDepthView: (r._depthInDv && msaa1 ? rt.dv : rt.odv) ?? (msaa1 ? rt.dv ?? null : null),
    velocityView,
    frameBuffer: r._frameBuffer ?? null,
    frame: r._frame,
  };
  if (extra) Object.assign(out, extra);
  return out;
}

/** Execute all active compute passes registered for `stage` (`'preShadow' | 'preOpaque' | 'postOpaque' | 'postProcess'`). */
export function runStageComputes(r, enc, stage, baseCtx) {
  const computes = r._working('compute');
  if (!computes.length) return 0;
  let count = 0;
  for (const c of computes) {
    if (r._aside && !c.runInRtt) continue;
    if ((c.stage ?? 'preShadow') !== stage) continue;
    const own = makePassCtx(r, baseCtx, { resources: c.resources, pipeline: c.pipeline });
    c.beforeDispatch?.(own);
    if (c.shouldDispatch && !c.shouldDispatch(own)) continue;
    if (typeof c.execute === 'function') {
      c.execute(enc, own);
      count++;
      continue;
    }
    if (!c.pipeline) continue;
    const p = enc.beginComputePass();
    p.setPipeline(c.pipeline);
    (c.resources.bindGroups ?? [c.resources.bindGroup]).forEach((group, k) => { if (group) p.setBindGroup(k, group); });
    if (c.dispatch) c.dispatch(p, own);
    else p.dispatchWorkgroups(...(typeof c.workgroups === 'function' ? c.workgroups(own) : c.workgroups));
    p.end();
    count++;
  }
  return count;
}

/** Execute all active `'postProcess'` custom render passes over the 1x HDR color target (`rt.hv`). */
export function runPostRenderPasses(r, enc, baseCtx) {
  const custom = r._working('render');
  if (!custom.length) return 0;
  const rt = r._rt, bg = r._bg, pipes = r._pipes;
  let calls = 0;
  for (const c of custom) {
    if (c.stage !== 'postProcess') continue;
    const own = makePassCtx(r, baseCtx, { pipeline: c.pipeline, resources: c.resources });
    if (typeof c.execute === 'function') {
      c.execute(enc, own);
      calls++;
      continue;
    }
    if (!c.pipeline || !rt.hv) continue;
    const p = enc.beginRenderPass({ colorAttachments: [{ view: rt.hv, loadOp: 'load', storeOp: 'store' }] });
    const pipe = c.desc?.traits ? pipes.trimmed(`pass ${c.serial}`, c.pipeline, () => c.described) : c.pipeline;
    p.setPipeline(pipe);
    if (c.includeMainSceneBindGroup) p.setBindGroup(0, bg.mainScene);
    else if (c.includeFrameBindGroup) p.setBindGroup(0, bg.frameOnly);
    c.draw?.(p, { ...own, pipeline: pipe });
    p.end();
    calls++;
  }
  return calls;
}

/**
 * Exact Lengyel (2005) oblique clip-plane matrix for WebGPU Reversed-Z (`[1, 0]` depth).
 * Keeps the half-space `dot(planeWorld.xyz, P) + planeWorld.w >= 0` while strictly preserving Reversed-Z depth ordering:
 * - Camera on clipped side (`cw <= 0`, e.g. planar reflection/portal): oblique near plane (`z_ndc = 1` on plane, `z_ndc > 1` clipped, `0 <= z_ndc < 1` kept).
 * - Camera on kept side (`cw > 0`, e.g. clipping below water from above): oblique far plane (`z_ndc = 0` on plane, `z_ndc < 0` clipped, `0 < z_ndc <= 1` kept).
 */
export function applyObliqueClipPlaneReversedZ(proj, view, planeWorld, rteOrigin = null) {
  if (!planeWorld || planeWorld.length < 4) return proj;
  const nx = Number(planeWorld[0]) || 0, ny = Number(planeWorld[1]) || 0, nz = Number(planeWorld[2]) || 0;
  const nLen = Math.hypot(nx, ny, nz);
  if (!(nLen > 1e-6)) return proj;
  const ux = nx / nLen, uy = ny / nLen, uz = nz / nLen;
  let d = (Number(planeWorld[3]) || 0) / nLen;
  if (rteOrigin) d += ux * (rteOrigin[0] || 0) + uy * (rteOrigin[1] || 0) + uz * (rteOrigin[2] || 0);
  // Transform plane from world (RTE) into view space via (V^-1)^T: for rigid lookAt V, n_v = R*n_w and d_v = d_w - dot(n_v, t_v).
  const cx = view[0] * ux + view[4] * uy + view[8] * uz;
  const cy = view[1] * ux + view[5] * uy + view[9] * uz;
  const cz = view[2] * ux + view[6] * uy + view[10] * uz;
  const cw = d - (cx * view[12] + cy * view[13] + cz * view[14]);
  const out = Float32Array.from(proj);
  const invP = mat4.invert(out, new Float32Array(16));
  const asNear = cw <= 0;
  const qx = cx < 0 ? -1 : 1, qy = cy < 0 ? -1 : 1, qz = asNear ? (out[10] > 1e-9 ? 0 : 1e-4) : 1;
  const vx = invP[0] * qx + invP[4] * qy + invP[8] * qz + invP[12];
  const vy = invP[1] * qx + invP[5] * qy + invP[9] * qz + invP[13];
  const vz = invP[2] * qx + invP[6] * qy + invP[10] * qz + invP[14];
  const vw = invP[3] * qx + invP[7] * qy + invP[11] * qz + invP[15];
  if (Math.abs(vw) < 1e-9) return out;
  const qvx = vx / vw, qvy = vy / vw, qvz = vz / vw;
  const denom = cx * qvx + cy * qvy + cz * qvz + cw;
  if (!(denom > 1e-6)) return out;
  const p3q = out[3] * qvx + out[7] * qvy + out[11] * qvz + out[15];
  const s = p3q / denom;
  if (asNear) {
    out[2] = out[3] - s * cx;
    out[6] = out[7] - s * cy;
    out[10] = out[11] - s * cz;
    out[14] = out[15] - s * cw;
  } else {
    out[2] = s * cx;
    out[6] = s * cy;
    out[10] = s * cz;
    out[14] = s * cw;
  }
  return out;
}

function getRttMipState(r, format) {
  const d = r.device;
  if (!r._rttMip || r._rttMip.device !== d) {
    const mod = d.createShaderModule({ code: RTT_MIP_WGSL });
    const bgl = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const sampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    r._rttMip = { device: d, mod, bgl, layout, sampler, pipes: new Map(), destroy() { this.pipes.clear(); } };
    r._registerCache(r._rttMip);
  }
  let pipe = r._rttMip.pipes.get(format);
  if (!pipe) {
    pipe = d.createRenderPipeline({
      layout: r._rttMip.layout,
      vertex: { module: r._rttMip.mod, entryPoint: 'vs_mip' },
      fragment: { module: r._rttMip.mod, entryPoint: 'fs_mip', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    r._rttMip.pipes.set(format, pipe);
  }
  return { pipe, bgl: r._rttMip.bgl, sampler: r._rttMip.sampler };
}

/** Synchronous 1x direct/linear render straight into an offscreen renderToTexture target. */
export function drawToRtt(r, enc, to, lists, opts, clearValue) {
  if (!r._rttDepth || r._rttDepth.width !== to.width || r._rttDepth.height !== to.height) {
    r._rttDepth?.destroy();
    r._rttDepth = r._texture(to.width, to.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT, 1);
    r._rttDepthView = r._rttDepth.createView();
  }
  let calls = 0;
  const solid = enc.beginRenderPass({
    colorAttachments: [{ view: to.createView({ baseMipLevel: 0, mipLevelCount: 1 }), clearValue, loadOp: opts.clear === false ? 'load' : 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: r._rttDepthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  });
  solid.setBindGroup(0, r._bg.mainScene);
  calls += r._draw(solid, lists.main, false, to.format);
  const skyP = r._pipes.rtt('sky', to.format);
  if (skyP) { solid.setPipeline(skyP); solid.setBindGroup(0, r._bg.sky); solid.draw(3); calls++; }
  solid.end();
  return calls;
}

/** G4 zero-copy GPU renderToTexture with rgba8unorm/rgba16float, mipmaps, oblique clipPlane & excludeIds. */
export function runRtt(r, camera, time, opts = {}, homeOf) {
  if (!r.initialized || r.disposed || r.deviceLost) return null;
  const { width = 512, height = 512, texture = null, format = 'rgba8unorm', mipmaps = false, clipPlane = null, excludeIds = null, gpuTexture = false } = opts ?? {};
  const d = r.device, maxDim = d.limits?.maxTextureDimension2D ?? 8192;
  const size = [clamp(Math.round(width) || 1, 1, maxDim), clamp(Math.round(height) || 1, 1, maxDim)];
  const fmt = format || 'rgba8unorm';
  const mipLevelCount = mipmaps ? (Math.floor(Math.log2(Math.max(size[0], size[1]))) + 1) : 1;
  const prevTex = texture && typeof texture === 'object' && texture.texture && typeof texture.texture.createView === 'function' ? texture.texture : texture;
  let to = homeOf.get(prevTex) === d && prevTex.width === size[0] && prevTex.height === size[1] && prevTex.format === fmt && (prevTex.mipLevelCount ?? prevTex._mipLevelCount ?? prevTex.d?.mipLevelCount ?? 1) === mipLevelCount
    ? prevTex : null;
  if (!to) {
    prevTex?.destroy?.();
    to = d.createTexture({
      size, mipLevelCount, format: fmt,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    to._mipLevelCount = mipLevelCount;
    homeOf.set(to, d);
  }

  // Optional oblique clipPlane projection (Lengyel Reversed-Z) without mutating caller's camera object.
  let renderCam = camera;
  if (clipPlane && clipPlane.length >= 4) {
    const eye = camera.pos ?? camera.position ?? camera.eye ?? [0, 3, 10];
    const target = camera.target ?? camera.lookAt ?? [0, 0, 0];
    const up = camera.up ?? [0, 1, 0];
    const given = camera.fovY ?? camera.fov ?? 48, fov = given > 3.2 ? (given * Math.PI) / 180 : given;
    const aspect = size[0] / size[1], near = camera.near ?? 0.05, far = camera.far ?? 1500;
    const ox = r._rteActive ? r._rteOrigin[0] : 0, oy = r._rteActive ? r._rteOrigin[1] : 0, oz = r._rteActive ? r._rteOrigin[2] : 0;
    const eyeRel = [eye[0] - ox, eye[1] - oy, eye[2] - oz];
    const targetRel = [target[0] - ox, target[1] - oy, target[2] - oz];
    const view = camera.view ? Float32Array.from(camera.view) : mat4.lookAt(eyeRel, targetRel, up, new Float32Array(16));
    const baseProj = camera.projReversedZ ?? camera.proj ?? mat4.perspectiveReversedZ(fov, aspect, near, far, new Float32Array(16), camera.principalOffset ?? null);
    const obliqueProj = applyObliqueClipPlaneReversedZ(baseProj, view, clipPlane, r._rteActive ? r._rteOrigin : null);
    const obliqueVp = mat4.multiply(obliqueProj, view, new Float32Array(16));
    renderCam = { ...camera, view, projReversedZ: obliqueProj, viewProjReversedZ: obliqueVp };
  }

  // Optional O(k) visibility exclusion without mutating scene records or rebuilding draw lists.
  const excludedRecs = [], w = r._world;
  let savedScatter = null;
  if (excludeIds && w) {
    const exSet = excludeIds instanceof Set ? excludeIds : new Set(excludeIds);
    if (exSet.size > 0) {
      for (const id of exSet) {
        const rec = w.records?.find?.(id);
        if (rec && rec.visible && rec.slot >= 0) {
          w.visibilityChanged(rec, false);
          excludedRecs.push(rec);
        }
      }
      if (excludedRecs.length) w.instances.flush();
      if (w.scatter?.some((sc) => exSet.has(sc.id))) {
        savedScatter = w.scatter;
        w.scatter = w.scatter.filter((sc) => !exSet.has(sc.id));
      }
    }
  }

  const main = r._camera, savedTime = r._time, savedPrevTime = r._prevTime, savedPose = r._lastPose;
  const savedHasDepth = r._hasDepth, savedSunInvalid = r._sunShadowInvalid, savedStaticSun = r._staticSunCount, savedSunDirty = r._sunShadowDirty;
  const savedTaaReset = r._taaReset, savedTaaIndex = r._taaIndex;
  const savedSun0 = r._sunMatrices[0].slice(), savedSun1 = r._sunMatrices[1].slice();
  const steady = r._steadyViewProj.slice(), previous = r._prevViewProj?.slice() ?? null, prev64 = r._prevViewProj64?.slice() ?? null;
  r._aside = true;
  r._rttClobberedDepth = false;
  try {
    r.render(renderCam, time, { force: true, viewport: [0, 0, ...size], targetTexture: to, targetFormat: fmt });
    if (mipLevelCount > 1) {
      const { pipe, bgl, sampler } = getRttMipState(r, fmt);
      const enc = d.createCommandEncoder();
      for (let m = 1; m < mipLevelCount; m++) {
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: to.createView({ baseMipLevel: m, mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
        });
        pass.setPipeline(pipe);
        pass.setBindGroup(0, d.createBindGroup({
          layout: bgl,
          entries: [
            { binding: 0, resource: to.createView({ baseMipLevel: m - 1, mipLevelCount: 1 }) },
            { binding: 1, resource: sampler },
          ],
        }));
        pass.draw(3);
        pass.end();
      }
      d.queue.submit([enc.finish()]);
    }
    if (main) { r._camera = main; r._writeFrame(main, savedTime, null); }
  } finally {
    r._aside = false;
    if (excludedRecs.length) {
      for (const rec of excludedRecs) w.visibilityChanged(rec, true);
      w.instances.flush();
    }
    if (savedScatter) w.scatter = savedScatter;
    r._camera = main; r._time = savedTime; r._prevTime = savedPrevTime; r._lastPose = savedPose;
    r._steadyViewProj.set(steady); r._prevViewProj = previous; r._prevViewProj64 = prev64;
    r._hasDepth = r._rttClobberedDepth ? false : savedHasDepth; r._rttClobberedDepth = false; r._sunShadowInvalid = savedSunInvalid; r._staticSunCount = savedStaticSun; r._sunShadowDirty = savedSunDirty;
    r._taaReset = savedTaaReset; r._taaIndex = savedTaaIndex;
    r._sunMatrices[0].set(savedSun0); r._sunMatrices[1].set(savedSun1);
  }
  if (gpuTexture) {
    const view = to.createView({ baseMipLevel: 0, mipLevelCount });
    return { texture: to, view, width: size[0], height: size[1], format: fmt, mipLevelCount, dispose() { to.destroy(); } };
  }
  return to;
}

/** Cold custom pass registration moved out of renderer.mjs into lazy renderer-ops.mjs (supports G3 stages + execute()). */
export function runAddPass(r, kind, idOrDesc, opts, BLEND, shaderProblem) {
  const name = `add${kind[0].toUpperCase()}${kind.slice(1)}Pass`;
  if (!r.initialized && !r._world && !r.deviceLost) throw new Error(`[Gelatin] ${name} before init`);
  if (r.initialized) r._ensureWorld();
  const desc = typeof idOrDesc === 'string' ? { ...opts, id: idOrDesc } : idOrDesc, d = r.device, l = r._pipes?.layouts;
  const hasExec = typeof desc?.execute === 'function', hasPipe = Boolean(desc?.pipeline);
  if (!desc?.id || (kind !== 'pick' && !desc.wgsl && !hasExec && !hasPipe)) throw new Error(`[Gelatin] ${name} requires {id${kind === 'pick' ? '' : ', wgsl'}}`);
  r._dropPass(kind, desc.id);
  if (!l || r.deviceLost) {
    const waiting = { id: desc.id, kind, desc, broken: true, resources: {} };
    r._passes[kind].set(desc.id, waiting);
    return waiting;
  }
  const stage = kind === 'compute'
    ? (['preShadow', 'preOpaque', 'postOpaque', 'postProcess'].includes(desc.stage) ? desc.stage : 'preShadow')
    : (desc.stage === 'transparent' || desc.stage === 'postProcess' ? desc.stage : 'postOpaque');
  let supportsDirect = (kind === 'render' && stage === 'postOpaque' && !hasExec && Boolean(desc.directFragmentEntry || desc.directWgsl || desc.directPipeline))
    || (kind === 'compute' && Boolean(desc.supportsDirect));
  if ((kind === 'render' && !supportsDirect) || (kind === 'compute' && !supportsDirect && (stage === 'postOpaque' || stage === 'postProcess' || desc.needsOpaqueColor || desc.needsVelocity))) r._ensureOptionalTargets(true);
  const all = Boolean(desc.includeMainSceneBindGroup), frame = !all && (kind === 'pick' ? desc.includeFrameBindGroup !== false : Boolean(desc.includeFrameBindGroup));
  const first = kind === 'shadow' ? l.sh : kind === 'compute' ? null : all ? l.mainScene : frame ? l.frameOnly : null;
  let pipeline = desc.pipeline ?? null, directPipeline = desc.directPipeline ?? null, directDescribed = null, own = null, directOwn = null, module = null, problem = null, described = null, autoDirectConflict = false;
  if (desc.wgsl && !pipeline) {
    d.pushErrorScope?.('validation');
    module = d.createShaderModule({ code: desc.wgsl });
    own = Array.isArray(desc.bindGroupLayoutEntries) ? d.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries }) : null;
    const groups = [first, own].filter(Boolean), layout = groups.length ? d.createPipelineLayout({ bindGroupLayouts: groups }) : 'auto';
    if (kind === 'compute') pipeline = d.createComputePipeline({ layout, compute: { module, entryPoint: desc.entryPoint ?? 'main' } });
    else {
      const blend = typeof desc.blend === 'string' ? BLEND[desc.blend] : desc.blend ?? undefined;
      const depth = kind === 'shadow' ? { depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 }
        : { depthWriteEnabled: kind === 'pick' || Boolean(desc.depthWrite), depthCompare: (kind === 'render' && desc.depthCompare) || 'greater-equal' };
      const entry = { render: ['vs_main', 'fs_main'], shadow: ['vs_shadow', null], pick: ['vs_pick', 'fs_pick'] }[kind], fragment = desc.fragmentEntry ?? entry[1];
      const useDepth = !(kind === 'render' && stage === 'postProcess' && !desc.depthCompare && !desc.depthWrite);
      described = {
        layout, vertex: { module, entryPoint: desc.vertexEntry ?? entry[0], buffers: desc.vertexBuffers ?? [] },
        ...(fragment ? { fragment: { module, entryPoint: fragment, targets: kind === 'shadow' ? [] : [{ format: kind === 'pick' ? 'r32uint' : 'rgba16float', blend }] } } : {}),
        primitive: { topology: desc.topology ?? 'triangle-list', cullMode: desc.cullMode ?? (kind === 'render' ? 'none' : 'back'), frontFace: desc.frontFace ?? 'ccw' },
        ...(useDepth ? { depthStencil: { format: kind === 'shadow' ? 'depth16unorm' : 'depth32float', ...depth } } : {}),
        ...(kind === 'render' ? { multisample: desc.multisample ?? { count: stage === 'transparent' || stage === 'postProcess' ? 1 : r._settings.msaa } } : {}),
      };
      pipeline = d.createRenderPipeline(described);
      if (supportsDirect && !directPipeline) {
        const dMod = desc.directWgsl ? d.createShaderModule({ code: desc.directWgsl }) : module;
        directDescribed = {
          ...described,
          vertex: { ...described.vertex, module: dMod },
          fragment: { module: dMod, entryPoint: desc.directFragmentEntry ?? fragment, targets: [{ format: r.swapFormat, blend }] },
        };
        directPipeline = d.createRenderPipeline(directDescribed);
        autoDirectConflict = layout === 'auto' && (/@group\s*\(\s*\d+\s*\)/.test(desc.wgsl) || Boolean(desc.directWgsl && /@group\s*\(\s*\d+\s*\)/.test(desc.directWgsl)));
      }
    }
    if (!own) try { own = pipeline.getBindGroupLayout(first ? 1 : 0); } catch { own = null; }
    directOwn = own;
    if (directPipeline && layout === 'auto') try { directOwn = directPipeline.getBindGroupLayout(first ? 1 : 0); } catch { directOwn = null; }
    problem = shaderProblem(d, module);
  } else {
    if (pipeline) try { own = pipeline.getBindGroupLayout?.(first ? 1 : 0) ?? null; } catch { own = null; }
    if (directPipeline) try { directOwn = directPipeline.getBindGroupLayout?.(first ? 1 : 0) ?? null; } catch { directOwn = null; }
  }
  let readDirectLayout = false;
  const resCtx = {
    device: d, queue: d.queue, pipeline, directPipeline, bindGroupLayout: own, frameUniformBuffer: r._frameBuffer, mainSceneBindGroupLayout: l.mainScene,
    mainSceneBindGroup: r._bg.mainScene, msaa: stage === 'transparent' || stage === 'postProcess' ? 1 : r._settings.msaa, renderer: r,
    get directBindGroupLayout() { readDirectLayout = true; return directOwn; },
  };
  const resources = desc.createResources?.(resCtx) ?? {};
  if (autoDirectConflict && !readDirectLayout && !resources.directBindGroup) {
    warnOnce(`addRenderPass("${desc.id}"): directFragmentEntry with layout:'auto' builds separate bind-group layouts; pass bindGroupLayoutEntries or read ctx.directBindGroupLayout. Falling back to HDR pass.`);
    supportsDirect = false;
    r._ensureOptionalTargets(true);
  }
  const entry = {
    id: desc.id, kind, desc, pipeline, described, directPipeline, directDescribed, supportsDirect, serial: ++r._passCount, bindGroupLayout: own, directBindGroupLayout: directOwn, broken: false, stage, depthWrite: Boolean(desc.depthWrite),
    needsOpaqueColor: Boolean(desc.needsOpaqueColor), needsDepth: Boolean(desc.needsDepth), needsVelocity: Boolean(desc.needsVelocity), runInRtt: Boolean(desc.runInRtt), execute: hasExec ? desc.execute : null,
    includeFrameBindGroup: frame, includeMainSceneBindGroup: all, workgroups: desc.workgroups ?? [1, 1, 1],
    updateUniforms: desc.updateUniforms ?? null, beforeDispatch: desc.beforeDispatch ?? null, shouldDispatch: desc.shouldDispatch ?? null, dispatch: desc.dispatch ?? null, draw: desc.draw ?? null, resolvePick: desc.resolvePick ?? null,
    resources,
  };
  if (entry.needsVelocity) r.requestMotionVectors(true);
  if (entry.needsDepth) r.requestDepthResolve(true);
  problem?.then((why) => { if (why) { entry.broken = true; console.error(`[Gelatin] Custom ${kind} pass "${desc.id}" does not compile and is skipped: ${why}`); } });
  r._passes[kind].set(desc.id, entry);
  if (kind === 'shadow') r.invalidateSunShadow();
  return entry;
}

/** G6: in-place `queue.writeBuffer` sub-range scatter update (`0` buffer reallocations, `GPURenderBundle` stays valid). */
export function runUpdateScatter(w, id, packedSubArray, recordOffset = 0, warn = console.warn) {
  if (!w) return false;
  const s = typeof id === 'number' ? w.scatter[id] : w.scatter.find((x) => x.id === id || x.name === id);
  if (!s?.records) { warn(`updateScatter("${id}"): unknown scatter layer.`); return false; }
  if (!packedSubArray || !(packedSubArray instanceof ArrayBuffer || ArrayBuffer.isView(packedSubArray))) { warn(`updateScatter("${id}"): expected packed ArrayBuffer or TypedArray.`); return false; }
  const off = Math.max(0, recordOffset | 0), count = Math.floor(packedSubArray.byteLength / 32);
  if (count <= 0 || off + count > s.count) { warn(`updateScatter("${id}"): sub-range [${off}, ${off + count}) out of bounds for count ${s.count}.`); return false; }
  const srcBuf = ArrayBuffer.isView(packedSubArray) ? packedSubArray.buffer : packedSubArray;
  const srcOff = ArrayBuffer.isView(packedSubArray) ? packedSubArray.byteOffset : 0;
  const words = new Uint32Array(count * 8);
  new Uint8Array(words.buffer).set(new Uint8Array(srcBuf, srcOff, count * 32));
  const f = new Float32Array(words.buffer), layerIdx = w.scatter.indexOf(s);
  for (let k = 0; k < count; k++) {
    const i = off + k, base = k * 8;
    const matIdx = words[base + 6] >>> 16;
    const mat = s.named.get(matIdx) ?? s.material;
    const pickLo = (s.exactPick ? s.pickAt : layerIdx - i) & 0xffff;
    words[base + 6] = ((mat.slot & 0xffff) << 16) | pickLo;
    const sc = Math.abs(f[base + 3]);
    if (sc > s.size) s.size = sc;
    for (let c = 0; c < 3; c++) { const p = f[base + c]; if (p < s.low[c]) s.low[c] = p; if (p > s.high[c]) s.high[c] = p; }
  }
  w.device.queue.writeBuffer(s.records, off * 32, words);
  w.scatterVersion++;
  if (s.castShadow) { w.boundsDirty = true; w.shadowVersion++; }
  return true;
}

/** G5-Mat: bind or hot-swap external 2D/3D/cube `GPUTextureView`s in `@group(2)` for a `defineMaterial({ textures })` material. */
export function runSetMaterialTextures(w, ref, viewsMap, warn = console.warn) {
  if (!w || !viewsMap || typeof viewsMap !== 'object') return false;
  const x = typeof ref === 'string' ? w.records.byId.get(ref) ?? w.scatter.find((s) => s.id === ref) : undefined;
  const m = x ? x.material : w.findMaterial(ref);
  if (!m?.look?.fieldGraph?.textures) { warn(`setMaterialTextures("${ref}"): material has no defineMaterial({ textures }) bindings.`); return false; }
  m.extTexViews = { ...(m.extTexViews ?? {}), ...viewsMap };
  const apply = (mod) => {
    if (w.disposed) return;
    if (!m.extTexSpecs?.length) m.extTexSpecs = mod.normalizeExtTextureSpecs(m.look.fieldGraph.textures, m.look.fieldGraph.texturesUsed, w.device.limits?.maxSampledTexturesPerShaderStage ?? 16);
    m.uniformGroup = mod.buildFieldGroup2(w, m);
    for (const r of w.records) if (r.material === m && r.group) { r.group.uniforms = m.uniformGroup; if (r.group.items) for (const it of r.group.items) it.uniforms = m.uniformGroup; }
    for (const s of w.scatter) if (s.material === m) s.uniformGroup = m.uniformGroup;
    w.bundlesDirty = true;
  };
  if (w._fieldMod) apply(w._fieldMod);
  else w.waits.add(import('./extra-shaders.mjs').then((mod) => { w._fieldMod = mod; apply(mod); }));
  return true;
}

function sleepBackoff(r, ms) {
  if (!(ms > 0)) return Promise.resolve();
  return new Promise((resolve) => {
    const done = () => { r._backoffTimer = null; resolve(); };
    r._backoffTimer = { cancel: () => { clearTimeout(id); done(); } };
    const id = setTimeout(done, ms);
  });
}

async function replayLiveState(r) {
  const live = r._live;
  if (!live || r.disposed || r.deviceLost) return;
  const jobs = [];
  if (live.gi) jobs.push(r.setGI(live.gi.mode, live.gi.opts));
  if (live.vsm) jobs.push(r.setVsm(live.vsm));
  if (live.rvt) jobs.push(r.setRvt(live.rvt));
  if (live.planetAtmo) jobs.push(r.setPlanetAtmosphere(live.planetAtmo));
  if (live.shoreMap || live.oceanIfft) {
    jobs.push((async () => {
      if (live.shoreMap) await r.bakeShoreBathymetry(live.shoreMap.source, live.shoreMap.opts);
      if (live.oceanIfft) await r.setOceanIfft(live.oceanIfft);
    })());
  }
  for (const [name, arg] of [...live.ext.entries()]) jobs.push(runExtOp(r, name, arg));
  if (jobs.length) await Promise.all(jobs);
}

export async function runRecover(r, kinds) {
  const backoff = r.opts.recoveryBackoffMs;
  const delays = Array.isArray(backoff) && backoff.length ? backoff : DEFAULT_BACKOFF_MS;
  let lastError = null;
  for (let attempt = 0; attempt < delays.length && r.deviceLost && !r.disposed; attempt++) {
    await sleepBackoff(r, delays[attempt]);
    if (r.disposed || !r.deviceLost) return;
    try {
      r.opts.gpu = null; r.deviceLost = false;
      const savedScene = r._pendingScene ?? r._world?.scene ?? { objects: [] };
      const savedShadowBounds = [...r._shadowBounds.entries()];
      r._pendingScene = null;
      await r._boot();
      for (const [k, fn] of savedShadowBounds) r._shadowBounds.set(k, fn);
      const savedPasses = kinds.map((kind) => [kind, [...r._passes[kind].values()].map((p) => p.desc)]);
      r._world = r._makeWorld(savedScene);
      r._world.traits |= r._computeSceneTraits(r._world);
      r._pipes.traits = r._world.traits;
      r._pipes.simpleFlags = r._computeSimpleFlags(r._world);
      const loading = r._sync(), hdri = r._loadHdri();
      await replayLiveState(r);
      if (r.deviceLost || r.disposed) continue;
      r._world.traits |= r._computeSceneTraits(r._world);
      r._pipes.traits = r._world.traits;
      r._pipes.simpleFlags = r._computeSimpleFlags(r._world);
      for (const [kind, descs] of savedPasses) {
        for (const desc of descs) if (desc.id !== '__g4_planet_atmo_sky__') r._addPass(kind, desc);
      }
      r._ensureOptionalTargets();
      r._writePost();
      r._bind();
      await Promise.all([loading, hdri, r._loaded()]);
      if (r.deviceLost || r.disposed) continue;
      r.initialized = true;
      if (r._pendingScene) { const late = r._pendingScene; r._pendingScene = null; await r.setScene(late); }
      r.opts.onDeviceRestored?.({ device: r.device, lostCount: r._lostCount, invalidateTextures: true });
      if (r._camera) r.render(r._camera, r._time, { force: true });
      return;
    } catch (e) {
      if (r.disposed) { r._free(); return; }
      lastError = e;
      r.deviceLost = true;
      console.error(`[Gelatin] WebGPU device recovery attempt ${attempt + 1}/${delays.length} failed:`, e);
    }
  }
  if (r.deviceLost && !r.disposed) {
    r.opts.onDeviceLostPermanent?.(lastError ?? new Error('WebGPU device recovery exhausted'));
  }
}

export async function runReadScatter(r, world) {
  if (!world?.scatter?.length || r._readingBack || !r.device || r.deviceLost) return;
  r._readingBack = true;
  try {
    const active = world.scatter.filter((c) => !c.hidden);
    let culled = world.scatter.reduce((sum, s) => (s.hidden ? ((s.visible = 0), sum + s.count) : sum), 0);
    if (active.length) {
      const enc = r.device.createCommandEncoder();
      for (const c of active) enc.copyBufferToBuffer(c.draw, 0, c.readback, 0, 20);
      r.device.queue.submit([enc.finish()]);
      await Promise.all(active.map(async (s) => {
        try { await s.readback.mapAsync(GPUMapMode.READ); } catch { return; /* scene replaced or device lost */ }
        s.visible = new Uint32Array(s.readback.getMappedRange(0, 20))[1]; s.readback.unmap(); culled += Math.max(0, s.count - s.visible);
      }));
    }
    if (world === r._world) r._counts.culledInstances = culled;
  } finally { r._readingBack = false; }
}

export async function runPick(r, x, y) {
  if (r._blocked()) return r._miss(x, y, r._blocked());
  r._sync();
  await r._pipes.start([...new Set([...r._world.lists.pick.map((it) => it.pipe), ...r._world.scatter.map((s) => s.pick)])]);
  if (r._blocked()) return r._miss(x, y, r._blocked());
  r._sync();
  if (!r._rt.pk) {
    r._target('pk', r.width, r.height, 'r32uint', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
    r._target('pd', r.width, r.height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT);
  }
  const d = r.device, rt = r._rt, w = r._world, buffer = r._pickBuffer, bg = r._bg, passes = r._working('pick');
  const enc = d.createCommandEncoder();
  const p = enc.beginRenderPass({
    colorAttachments: [{ view: rt.pkv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: rt.pdv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  p.setBindGroup(0, bg.pk);
  r._draw(p, w.lists.pick);
  r._drawScatter(p, (s) => s.pick, (s) => { p.setBindGroup(1, s.drawGroup); p.drawIndexedIndirect(s.draw, 0); });
  for (const c of passes) {
    if (c.pipeline) {
      p.setPipeline(c.pipeline);
      if (c.includeMainSceneBindGroup) p.setBindGroup(0, bg.mainScene); else if (c.includeFrameBindGroup) p.setBindGroup(0, bg.frameOnly);
    }
    c.draw?.(p, {
      device: d, queue: d.queue, encoder: enc, renderer: r, width: r.width, height: r.height, camera: r._camera, frustumPlanes: r._frustum,
      frameBindGroup: bg.frameOnly, mainSceneBindGroup: bg.mainScene, pickColorFormat: 'r32uint', pickDepthFormat: 'depth32float', pipeline: c.pipeline, resources: c.resources,
    });
  }
  p.end();
  enc.copyTextureToBuffer({ texture: rt.pk, origin: [x, y, 0] }, { buffer, bytesPerRow: 256 }, [1, 1, 1]);
  d.queue.submit([enc.finish()]);
  try { await buffer.mapAsync(GPUMapMode.READ); } catch { return r._miss(x, y, r._blocked() ?? 'the graphics card is lost'); }
  const pickId = new Uint32Array(buffer.getMappedRange(0, 4))[0];
  buffer.unmap();
  if (!pickId) return r._miss(x, y);
  let found = w.picked(pickId);
  for (const c of passes) found ??= c.resolvePick?.(pickId) ?? null;
  return r._hit(x, y, pickId, found);
}

export async function runBenchmark(r, frames, camera) {
  const n = Math.max(1, Number(frames) | 0);
  if (!r.initialized) return { frames: 0, totalMs: 0, wallMsPerFrame: 0, uncappedFps: 0 };
  const cam = camera ?? r._camera ?? { eye: [0, 3, 10], target: [0, 0, 0] }, t = r._time, q = r.device.queue;
  r._benchmarking = true;
  try {
    r.render(cam, t); r.render(cam, t + 1 / 60); await q.onSubmittedWorkDone();
    const start = performance.now();
    for (let k = 0; k < n; k++) r.render(cam, t + (k + 2) / 60);
    await q.onSubmittedWorkDone();
    const ms = Math.max(0.001, performance.now() - start);
    return { frames: n, totalMs: Number(ms.toFixed(2)), wallMsPerFrame: Number((ms / n).toFixed(3)), uncappedFps: Number(((1000 * n) / ms).toFixed(1)) };
  } finally { r._benchmarking = false; r._inFlight = 0; }
}

export function getOceanDebugViewsOp(r) {
  const sim = r._oceanIfft;
  if (!sim || sim.disposed) return null;
  return {
    displacementView: sim.dispView,
    slopeView: sim.slopeView,
    foamView: sim.foamView,
    causticView: sim.causticView,
    shoreView: r._shoreMap?.view ?? r._oceanFallback?.shoreView ?? null,
    size: sim.size,
    cascades: sim.cascades,
    cascadeLengths: [...sim.cascadeLengths],
    sampleSpectrumPreview: (outRgba, res, time, cascade) => sim.sampleSpectrumPreview(outRgba, res, time, cascade),
  };
}

export async function runSetOceanIfft(r, opts, loadHdrFrame) {
  if (r.disposed) return null;
  const turn = ++r._oceanReq;
  if (!opts) {
    if (r._oceanIfft) { r._oceanIfft.destroy(); r._oceanIfft = null; r._bind(); r.opts.onNeedsFrame?.(); }
    return null;
  }
  if (!r.device || r.deviceLost) return null;
  const dev = r.device, cfg = typeof opts === 'object' ? opts : {};
  const mod = r._oceanMod ?? (r._oceanMod = await import('./ocean-ifft.mjs'));
  if (r.disposed || r.deviceLost || r.device !== dev || turn !== r._oceanReq) return null;
  const reqSize = cfg.size ?? cfg.resolution, reqCasc = cfg.cascades;
  const canReuse = r._oceanIfft && !r._oceanIfft.disposed
    && (reqSize == null || (1 << Math.max(5, Math.min(8, Math.round(Math.log2(reqSize))))) === r._oceanIfft.size)
    && (reqCasc == null || Math.max(1, Math.min(3, Math.round(reqCasc))) === r._oceanIfft.cascades);
  if (canReuse) r._oceanIfft.configure(cfg);
  else {
    r._oceanIfft?.destroy();
    const sim = new mod.OceanIfftSimulation(dev, cfg);
    if (r._shoreMap) sim.setShoreInfo(r._shoreMap);
    r._oceanIfft = sim;
  }
  await loadHdrFrame();
  if (r.disposed || r.deviceLost || r.device !== dev || turn !== r._oceanReq) return null;
  r._oceanDebugFn = () => getOceanDebugViewsOp(r);
  r._ensureOptionalTargets(true);
  r._bind();
  r.opts.onNeedsFrame?.();
  return r._oceanIfft;
}

export async function runBakeShore(r, source, opts = {}) {
  if (r.disposed || !r.device || r.deviceLost) return null;
  if (!source) {
    r._shoreMap?.destroy(); r._shoreMap = null; r._oceanIfft?.setShoreInfo(null);
    r._bind(); r.opts.onNeedsFrame?.();
    return null;
  }
  const dev = r.device;
  const mod = r._oceanMod ?? (r._oceanMod = await import('./ocean-ifft.mjs'));
  if (r.disposed || r.deviceLost || r.device !== dev) return null;
  const baked = mod.uploadShoreBathymetry(dev, source, { waterLevel: r._settings.environment.waterLevel, ...opts });
  r._shoreMap?.destroy(); r._shoreMap = baked; r._oceanIfft?.setShoreInfo(baked);
  r._bind(); r.opts.onNeedsFrame?.();
  return { texture: baked.texture, view: baked.view, extent: baked.extent, resolution: baked.resolution, center: baked.center };
}

export async function runLoadHdri(r, source, turn, device, hdriTraitBit) {
  try {
    const { createHdriEnvironment } = await import('./hdri.mjs');
    const made = await createHdriEnvironment(device, source, { keepBg: true, ...r._hdriOptions });
    if (r.disposed || turn !== r._hdriLoad || device !== r.device) { made?.destroy(); return null; }
    r._hdri?.destroy(); r._hdri = made; r._taaReset = true; r._bind();
    if (made?.isActive && r._world && r._pipes) {
      r._world.traits |= hdriTraitBit;
      if (r._pipes.traits !== r._world.traits) { r._pipes.traits = r._world.traits; r._invalidateBundles(); }
      const active = r._activeTrimPipes();
      if (active.length) await r._pipes.ensureTrimmed(active, r._world.traits);
    }
    return made;
  } catch (e) {
    console.error('[Gelatin] HDRI load failed:', e);
    r._textures?.errors.push({ materialId: '', slot: 'hdri', url: typeof source === 'string' ? source : null, error: `HDRI load failed: ${e.message}` });
    return null;
  }
}

export async function openGpuDevice(r) {
  const given = r.opts.gpu ? await r.opts.gpu : null;
  if (given?.adapter && given?.device) {
    r.adapter = given.adapter; r.device = given.device; r._ownsDevice = Boolean(given.ownsDevice);
    r._enabledFeatures = r.opts.forceBaseline ? [] : R1_FEATURES.filter((f) => r.device.features?.has?.(f));
    return;
  }
  if (given?.adapter) r.adapter = given.adapter;
  else {
    const windows = navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || '');
    r.adapter = (await navigator.gpu.requestAdapter(windows ? undefined : { powerPreference: r.opts.powerPreference ?? 'high-performance' }))
      ?? (windows ? null : await navigator.gpu.requestAdapter());
  }
  if (!r.adapter) throw new Error('No WebGPU adapter');
  const desc = buildGpuDeviceDesc(r.adapter, Boolean(r.opts.forceBaseline));
  r.device = await r.adapter.requestDevice(desc);
  r._enabledFeatures = (desc.requiredFeatures ?? []).filter((f) => r.device.features?.has?.(f));
  r._ownsDevice = true;
}

export function setupDeviceLifecycle(r, d) {
  const ai = r.adapter?.info, infoStr = ai ? `${ai.vendor ?? ''} ${ai.architecture ?? ''} ${ai.device ?? ''} ${ai.description ?? ''}`.trim() : '';
  const ua = typeof navigator !== 'undefined' ? (navigator.userAgent || '') : '';
  r._isMobileTbdr = /mali|adreno|powervr|immortalis/i.test(infoStr) || /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
  r._isTbdr = r._isMobileTbdr || /\bapple\b/i.test(infoStr) || (!infoStr && /Macintosh|Mac OS X/i.test(ua));
  r._detachDeviceError?.();
  const onUncaptured = (ev) => {
    if (r.disposed || r.device !== d) return;
    const err = ev?.error;
    const msg = err?.message || String(err ?? 'Unknown WebGPU uncaptured error');
    r._uncapturedErrors++;
    r._lastUncapturedError = msg;
    r._reportWarning('webgpu-uncaptured-error', msg, err);
  };
  d.addEventListener?.('uncapturederror', onUncaptured);
  r._detachDeviceError = () => d.removeEventListener?.('uncapturederror', onUncaptured);
  d.lost.then((info) => {
    if (r.disposed || r.device !== d) return;
    r.deviceLost = true; r.initialized = false; r._lostCount++;
    console.warn('[Gelatin] WebGPU device lost:', info.reason, info.message);
    r.opts.onDeviceLost?.(info);
    if (r._world || r._info) {
      r._recovery ??= r._recover().finally(() => { r._recovery = null; });
    }
  });
}

export function makeStubBakerOp(r, device) {
  const reqSize = Number(r.opts.pbrTexSize) || 512;
  let up = null;
  const stub = {
    isStub: true, albedoArray: null, normalArray: null, ormArray: null,
    albedoView: r._plain.albedo.view, normalView: r._plain.normal.view, ormView: r._plain.orm.view,
    layerCount: 0, mipCount: 1, size: reqSize, customLayerMap: new Map(),
    bakeTimeMs: 0, totalInitMs: 0, _extCtx: null, _mipCtx: null, _mipUniformBuf: null,
    ensureLayers(refs) {
      if (r.disposed || r.device !== device) return Promise.resolve();
      up ??= upgradeStubBaker(r, device, stub, refs).catch((e) => { up = null; throw e; });
      return up.then(() => (stub.isStub ? undefined : stub.ensureLayers(refs)));
    },
    destroy() {
      for (const x of [stub._extCtx?.wTex, stub._extCtx?.nTex, ...(stub._extCtx?.mipCtx?.dummies ?? [])]) { try { x?.destroy(); } catch { /* gone */ } }
    },
  };
  return stub;
}

export function makeStubTexturesOp(r, device, baker, textureSlots) {
  const pending = [];
  let up = null;
  const needsReal = (m) => m && (m.look.texture != null || textureSlots.some((k) => m.look[k] != null));
  const stub = {
    isStub: true, arrays: null, errors: [], ready: Promise.resolve(),
    restart() { stub.errors = []; pending.length = 0; stub.ready = Promise.resolve(); },
    detach() {},
    views() { return { main: baker, ext: null }; },
    dispose() { pending.length = 0; },
    attach(mat, scene, again) { if (!needsReal(mat)) return; pending.push([mat, scene, again]); stub._upgrade(); },
    place(materials) { return { replaced: false, changed: [], baked: materials.some(needsReal) ? stub._upgrade() : null }; },
    _upgrade() {
      if (up) return up;
      up = upgradeStubTextures(r, device, baker, stub, pending, needsReal).catch((e) => { up = null; throw e; });
      stub.ready = up.then(() => (r._textures && r._textures !== stub ? r._textures.ready : undefined));
      return up;
    },
  };
  return stub;
}

export function updateClusterZBounds(r, eyeRel, ahead, near, far, maxClusterLights, clusterCount) {
  const ex = eyeRel[0], ey = eyeRel[1], ez = eyeRel[2];
  const fx = ahead[0], fy = ahead[1], fz = ahead[2];
  const fl = r._lightData, nL = Math.min(r._settings.lights.length, maxClusterLights);
  let minZ = far, maxZ = near, hasDir = 0;
  for (let i = 0; i < nL; i++) {
    const o = i * 16, kind = fl[o + 15];
    if (kind < 0.5) continue;
    if (kind > 1.5) { hasDir = 1; continue; }
    const rn = Math.max(fl[o + 3], 0.25);
    const vz = (fl[o] - ex) * fx + (fl[o + 1] - ey) * fy + (fl[o + 2] - ez) * fz;
    if (vz + rn <= near || vz - rn >= far) continue;
    if (vz - rn < minZ) minZ = vz - rn;
    if (vz + rn > maxZ) maxZ = vz + rn;
  }
  const zFar = hasDir ? far : (maxZ <= near ? Math.min(far, near * 4) : clamp(maxZ, Math.min(far, near * 8), far));
  const zBias = Math.max(clamp(minZ, near, zFar * 0.5), Math.min(zFar * 0.05, 1.5));
  const zScale = 31 / Math.log(Math.max(zFar / Math.max(zBias, 0.01), 1.001));
  if (Math.abs(zBias - r._clusterZBias) > 1e-3 || Math.abs(zFar - r._clusterZFar) > 0.05 || hasDir !== r._clusterHasDir || r._frame === 0) {
    r._clusterZBias = zBias; r._clusterZFar = zFar; r._clusterHasDir = hasDir;
    r._clusterMetaF[0] = zBias; r._clusterMetaF[1] = zFar; r._clusterMetaF[2] = zScale; r._clusterMetaU[3] = hasDir;
    r.device.queue.writeBuffer(r._clusterBuffer, clusterCount * 8, r._clusterMetaBuf);
  }
}

export async function runWhenLoaded(r) {
  if (!r._pipes || r.deviceLost) return;
  if (!r._world) { await r._pipes.idle(); return; }
  for (let pass = 0; pass < 6; pass++) {
    const t0 = r._textures;
    await r._sync();
    if (r.disposed || r.deviceLost) return;
    await t0.ready;
    if (r.disposed || r.deviceLost) return;
    await r._hdrReady;
    if (r.disposed || r.deviceLost) return;
    await r._hdriReady;
    if (r.disposed || r.deviceLost || !r._world || !r._pipes) return;
    r._world.traits |= r._computeSceneTraits(r._world);
    if (r._pipes.traits !== r._world.traits) {
      r._pipes.traits = r._world.traits;
      r._invalidateBundles();
      const active = r._activeTrimPipes();
      if (active.length) await r._pipes.ensureTrimmed(active, r._world.traits);
    }
    if (r._wantHdr()) {
      const hdrTrim = r._activeTrimPipes(true);
      if (hdrTrim.length) await r._pipes.ensureTrimmed(hdrTrim, r._world.traits);
    }
    await r._pipes.idle();
    if (r.disposed || r.deviceLost || !r._world || !r._pipes) return;
    if (r._textures !== t0 || r._world.texturesDirty || r._world.listsDirty || r._world.waits.size || r._pipes.building.size) continue;
    break;
  }
}

const EXT_LABELS = {
  taau: 'setTAAU()', xegtao: 'setXeGTAO()', froxelFog: 'setFroxelFog()', decals: 'setDecals() / scene.addDecal()',
  areaLights: 'setAreaLights() / scene.addAreaLight()', dof: 'setDoF()', reflectionProbes: 'setReflectionProbes()',
  style: 'setStyle() / scene.setStyle()', gi: 'setGI() / scene.addGiVolume()', preSkin: 'setPreSkin()', autoExposure: 'autoExposure',
};

export function applyInitOptions(r) {
  if (r.disposed) return;
  const o = r.opts;
  for (const [opt, fn] of [
    ['taau', 'setTAAU'], ['xegtao', 'setXeGTAO'], ['froxelFog', 'setFroxelFog'],
    ['decals', 'setDecals'], ['areaLights', 'setAreaLights'], ['dof', 'setDoF'], ['reflectionProbes', 'setReflectionProbes'],
    ['preSkin', 'setPreSkin'], ['oceanIfft', 'setOceanIfft'], ['rvt', 'setRvt'],
  ]) if (o[opt]) r[fn](o[opt]);
  if (o.gi && o.gi !== 'off') r.setGI(o.gi);
  if (o.shadows === 'vsm' || (o.shadows && typeof o.shadows === 'object')) r.setVsm(o.shadows === 'vsm' ? true : o.shadows);
  if (o.atmosphere === 'planet' || (typeof o.atmosphere === 'object' && o.atmosphere)) r.setPlanetAtmosphere(o.atmosphere);
  const st = typeof o.style === 'string' ? o.style : o.style?.mode;
  if (st && st !== 'pbr') r.setStyle(o.style);
  if (o.cameraExposure) r._extOp('cameraExposure', o.cameraExposure);
  if (o.autoExposure) r._deferredExt('autoExposure', o.autoExposure);
}

export async function runDeferredExt(r, name, arg, warnOnceFn) {
  if (r.disposed) return null;
  const active = Array.isArray(arg)
    ? arg.length > 0
    : (name === 'style' ? Boolean(arg && (typeof arg === 'string' ? arg !== 'pbr' : arg.mode && arg.mode !== 'pbr')) : Boolean(arg));
  if (!active) {
    r._live?.ext?.delete(name);
    return r._ext ? r._ext.configure(name, arg) : null;
  }
  if (!(arg && typeof arg === 'object' && !Array.isArray(arg) && (arg.preview || arg.instantiatePreview))) {
    warnOnceFn(`${EXT_LABELS[name] ?? name} is a preview/standalone module scheduled for live forward/post shader wiring in v1.2+ (no live render pass or GPU allocation is activated in v1.1).`);
    return null;
  }
  return runExtOp(r, name, arg);
}

export function loadSkyBakerOp(r) {
  const d = r.device;
  return import('./sky-baker.mjs').then(({ DynamicSkyBaker }) => {
    if (r.disposed || r.device !== d) return;
    r._skyBaker = r._registerCache(new DynamicSkyBaker(d, r._frameBuffer));
    r._bind();
    r.opts.onNeedsFrame?.();
  }).catch((e) => { r._skyLoading = null; r._reportWarning('sky-baker-load-failed', e?.message ?? String(e), e); });
}

export function loadCullerOp(r) {
  const d = r.device;
  return import('./cull-instances.mjs').then(({ InstanceCuller }) => {
    if (r.disposed || r.device !== d || !r._pipes) return;
    r._culler = r._registerCache(new InstanceCuller(d, r._pipes.layouts.mainScene, r._pipes.layouts.sc, r._settings.msaa, r.swapFormat, () => {
      r._invalidateBundles();
      r.opts.onNeedsFrame?.();
    }));
    if (r._world) r._world.cullDirty = true;
    r.opts.onNeedsFrame?.();
  }).catch((e) => { r._cullerLoading = null; r._reportWarning('instance-culler-load-failed', e?.message ?? String(e), e); });
}

export function loadRibbonsOp(r) {
  const d = r.device;
  return import('./ribbon-lines.mjs').then(({ RibbonLineDrawer }) => {
    if (r.disposed || r.device !== d || !r._pipes) return;
    r._ribbons = r._registerCache(new RibbonLineDrawer(d, r._pipes.layouts.mainScene, r._settings.msaa, r.swapFormat));
    r._invalidateBundles();
    r.opts.onNeedsFrame?.();
  }).catch((e) => { r._ribbonsLoading = null; r._reportWarning('ribbon-lines-load-failed', e?.message ?? String(e), e); });
}

export async function runExtOp(r, name, arg) {
  if (r.disposed) return null;
  if (name !== 'pathTrace' && r._live?.ext) {
    const active = Array.isArray(arg)
      ? arg.length > 0
      : (name === 'style' ? Boolean(arg && (typeof arg === 'string' ? arg !== 'pbr' : arg.mode && arg.mode !== 'pbr')) : Boolean(arg));
    if (active) r._live.ext.set(name, arg);
    else r._live.ext.delete(name);
  }
  r._extLoading ??= import('./phase3-ext.mjs').then(({ Phase3Extension }) => {
    if (r.disposed) return null;
    r._ext = r._registerCache(new Phase3Extension({
      getDevice: () => r.device,
      getCaps: () => r.capabilities(),
      getTargets: () => r.getFrameGraphTargets(),
      getScene: () => r._world?.scene ?? null,
      getWorld: () => r._world,
      getEnvironment: () => r._settings.environment,
      setExposure: (ev) => r.setEnvironment({ exposure: ev }),
      requestMotionVectors: (en) => r.requestMotionVectors(en),
      onNeedsFrame: () => r.opts.onNeedsFrame?.(),
    }));
    return r._ext;
  }, (e) => { r._extLoading = null; r._reportWarning('phase3-ext-load-failed', e?.message ?? String(e), e); throw e; });
  const ext = await r._extLoading;
  return ext?.configure(name, arg) ?? null;
}

export async function upgradeStubBaker(r, device, stub, refs) {
  const { bakeProceduralMaterialArrays } = await import('./pbr-baker.mjs');
  if (r.disposed || r.device !== device) return;
  const real = await bakeProceduralMaterialArrays(device, r.opts.extraFieldMaterials ?? [], { size: r.opts.pbrTexSize, layers: refs ?? [] });
  if (r.disposed || r.device !== device) { real.destroy(); return; }
  const oldExt = stub._extCtx;
  Object.assign(stub, real, { isStub: false });
  if (oldExt && !stub._extCtx) stub._extCtx = oldExt;
  r._bind();
  r.opts.onNeedsFrame?.();
}

export async function upgradeStubTextures(r, device, baker, stub, pending, needsReal) {
  const { MaterialTextures } = await import('./material-textures.mjs');
  if (r.disposed || r.device !== device) return;
  const real = new MaterialTextures(device, baker, {
    lazyBase: true,
    onReady: () => { if (r._world) { r._world.texturesDirty = true; r._sync(); } r._invalidateBundles(); r.opts.onNeedsFrame?.(); },
  });
  if (stub.errors.length) real.errors.push(...stub.errors);
  r._textures = real;
  if (r._world) r._world.textures = real;
  const seen = new Set();
  for (const [m, sc, again] of pending) { real.attach(m, sc, again); seen.add(m); }
  if (r._world) {
    for (const m of r._world.bySource.values()) if (!seen.has(m) && needsReal(m)) real.attach(m, r._world.scene, false);
    r._world.texturesDirty = true;
    r._sync();
  }
  r.opts.onNeedsFrame?.();
}
