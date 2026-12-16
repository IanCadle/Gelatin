// @gelatin/engine/gpu/hdr-frame — Lazy-loaded HDR cinema frame graph (MSAA resolve, SSAO/SSGI, 1x transparents, SSR, TAA, bloom, AgX composite, G3 staged custom passes)
import { BLOOM_UNIFORM_BYTES, SSAO_BLUR_UNIFORM_BYTES } from './shaders-core.mjs';
import { runPostRenderPasses, runStageComputes } from './renderer-ops.mjs';

/** Tiny inline 1x1 neutral ocean fallback (< 128 B VRAM) allocated lazily on first HDR bind. */
export function makeInlineOceanFallback(device, anisoSmp) {
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  const uni = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const arrZero = new Uint16Array(12);
  const mkArr = () => {
    const t = device.createTexture({ size: [1, 1, 3], format: 'rgba16float', usage });
    device.queue.writeTexture({ texture: t }, arrZero, { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 3]);
    return t;
  };
  const dispTex = mkArr(), slopeTex = mkArr();
  const foamTex = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage });
  device.queue.writeTexture({ texture: foamTex }, new Uint8Array([0, 0, 128, 128]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
  const shoreTex = device.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage });
  device.queue.writeTexture({ texture: shoreTex }, new Uint16Array([0xd380, 0x63d0, 0, 0]), { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
  const causticTex = device.createTexture({ size: [1, 1, 1], format: 'rgba16float', usage });
  device.queue.writeTexture({ texture: causticTex }, new Uint16Array([0x3c00, 0x3c00, 0x3c00, 0]), { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
  const autoExpBuf = device.createBuffer({ label: 'auto-exp-fallback', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(autoExpBuf, 0, new Float32Array([1.0, 0.18, 1.0, 0.0]));
  const linSmp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  return {
    waterUniBuf: uni, autoExpBuf, linSmp, anisoSmp,
    dispView: dispTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 3 }),
    slopeView: slopeTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 3 }),
    foamView: foamTex.createView({ dimension: '2d' }),
    shoreView: shoreTex.createView({ dimension: '2d' }),
    causticView: causticTex.createView({ dimension: '2d' }),
    destroy() {
      for (const r of [uni, autoExpBuf, dispTex, slopeTex, foamTex, shoreTex, causticTex]) {
        try { r.destroy(); } catch { /* gone with device */ }
      }
    },
  };
}

export async function runSetPost(r, name) {
  if (r.disposed || r.deviceLost || !r._pipes) return;
  r._ensureOptionalTargets(true); r._bind();
  const need = name === 'taa' ? ['taa', 'taaComp', 'comp']
    : name === 'ssr' ? ['ssr', 'ssrBlr', 'comp']
    : (name === 'ssao' || name === 'ssgi') ? (r._settings.ssgi ? ['sGen', 'sBlr', 'comp'] : ['sGenR8', 'sBlrR8', 'comp'])
    : [name, 'comp'];
  if (r._settings.msaa > 1) need.push('dRes');
  const trimNeed = r._world ? r._activeTrimPipes() : [];
  const extraNeed = [];
  if (r._world?.lists) {
    for (const it of r._world.lists.main) if (!trimNeed.includes(it.pipe)) extraNeed.push(it.pipe);
    for (const sc of r._world.scatter) if (sc.pipe) trimNeed.push(sc.pipe);
  }
  await Promise.all([
    r._pipes.ensure([...new Set([...need, ...extraNeed])]),
    trimNeed.length ? r._pipes.ensureTrimmed([...new Set(trimNeed)], r._world.traits) : null,
  ]);
  r._taaReset = true;
  r._invalidateBundles();
}

export function ensureHdrTargets(r, needTransDepth = false) {
  const rt = r._rt, settings = r._settings, width = r.width, height = r.height, halves = r._halves;
  const lists = r._world?.lists, ext = r._ext, vsmOn = Boolean(r._worldPasses?.vsmActive);
  const needWboit = Boolean(lists?.wboit?.length), needMotion = r._motionRequests > 0, needContact = Boolean(settings.contactShadows || vsmOn);
  const needTrBg = Boolean(lists && (lists.water.length > 0 || lists.glass.length > 0));
  const seeThrough = Boolean(lists && (lists.water.length + lists.glass.length + lists.blend.length + (lists.wboit?.length ?? 0) > 0))
    || r._working('render').some((c) => c.stage === 'transparent');
  const customNeedsOpq = r._working('compute').some((c) => c.needsOpaqueColor) || r._working('render').some((c) => c.needsOpaqueColor);
  const customNeedsDepth = r._working('compute').some((c) => c.needsDepth) || r._working('render').some((c) => c.needsDepth);
  const target = (nm, tw, th, fmt, u, sm) => r._target(nm, tw, th, fmt, u, sm);
  const e = settings.environment, msaa = settings.msaa;
  const DRAW = GPUTextureUsage.RENDER_ATTACHMENT, READ = GPUTextureUsage.TEXTURE_BINDING, SRC = GPUTextureUsage.COPY_SRC, DST = GPUTextureUsage.COPY_DST;
  const xeActive = Boolean(ext?.xegtaoView);
  const ao = (settings.ssao || settings.ssgi) && !xeActive, bloom = e.bloomStrength > 0.001;
  // Lazy `oc` / `od` allocation (`P0-5`, `26.05`): save up to ~95 MiB at 4K when refraction / SSGI / depth-copy are unused!
  const needOc = needTrBg || (settings.ssgi && seeThrough) || customNeedsOpq || Boolean(r._preLightingHook) || Boolean(ext?.needsOpaqueColor);
  const needOd = msaa > 1 || needTrBg || ao || xeActive || needContact || r._visProviders.size > 0 || Boolean(r._preLightingHook) || Boolean(r._worldPasses?.needsDepth) || Boolean(ext?.needsDepth) || customNeedsDepth || r._depthRequests > 0;
  let added = false;
  if (msaa > 1 && !rt.hm) { target('hm', width, height, 'rgba16float', DRAW, msaa); added = true; }
  if (!rt.h) { target('h', width, height, 'rgba16float', DRAW | READ | SRC | DST); added = true; }
  if (needOc && !rt.oc) { target('oc', width, height, 'rgba16float', DRAW | READ | SRC | DST); added = true; }
  if (needOd && !rt.od) { target('od', width, height, 'depth32float', DRAW | READ | SRC | DST); added = true; }
  if (msaa > 1 && needTransDepth && !rt.td) { target('td', width, height, 'depth32float', DRAW | DST); added = true; }
  if (needWboit && !rt.wbA) {
    target('wbA', width, height, 'rgba16float', DRAW | READ);
    target('wbR', width, height, 'r8unorm', DRAW | READ);
    added = true;
  }
  if (needContact && !rt.cs) { target('cs', width, height, 'r8unorm', DRAW | READ); added = true; }
  else if (!needContact && rt.cs) { rt.cs.destroy(); rt.cs = rt.csv = null; added = true; }
  if (needMotion && !rt.mv) { target('mv', width, height, 'rg16float', DRAW | READ); added = true; }
  else if (!needMotion && rt.mv) { rt.mv.destroy(); rt.mv = rt.mvv = null; added = true; }
  // `r8unorm` half-res SSAO when `ssgi === false` (8x smaller VRAM & bandwidth!), `rgba16float` only when `ssgi === true` (`26.05`).
  const wantAoFmt = settings.ssgi ? 'rgba16float' : 'r8unorm';
  if (ao) {
    if (!rt.sA || (rt.sA.width === 1 && halves[0][0] > 1) || rt.sA.format !== wantAoFmt) {
      rt.sA?.destroy(); rt.sB?.destroy();
      target('sA', ...halves[0], wantAoFmt, DRAW | READ | DST);
      target('sB', ...halves[0], wantAoFmt, DRAW | READ | DST);
      added = true;
    }
  } else if (!rt.sA) {
    target('sA', 1, 1, 'r8unorm', DRAW | READ | DST);
    target('sB', 1, 1, 'r8unorm', DRAW | READ | DST);
    added = true;
  }
  const STO = GPUTextureUsage.STORAGE_BINDING;
  if (bloom) {
    if (!rt.b0 || !rt.bOut || (rt.b0.width === 1 && halves[0][0] > 1)) {
      rt.b0?.destroy(); rt.b1?.destroy(); rt.b2?.destroy(); rt.bOut?.destroy();
      halves.forEach((sz, k) => target(`b${k}`, ...sz, 'rgba16float', READ | STO));
      target('bOut', ...halves[1], 'rgba16float', READ | STO);
      added = true;
    }
  } else if (!rt.bOut) {
    target('bOut', 1, 1, 'rgba16float', DRAW | READ);
    added = true;
  }
  if (settings.ssr && !rt.ssr) { target('ssr', ...halves[0], 'rgba16float', DRAW | READ); target('ssrB', ...halves[0], 'rgba16float', DRAW | READ); added = true; }
  if (settings.taa && !rt.tA) { for (const k of ['tA', 'tB']) target(k, width, height, 'rgba16float', DRAW | READ); added = true; }
  return added;
}

export function writePostUniforms(r) {
  const [a, b, c] = r._halves;
  r._bloomTmp.set([1 / r.width, 1 / r.height, 0, 0, r._settings.environment.bloomThreshold, 0.55, 1, 0], 0);
  r._bloomTmp.set([1 / a[0], 1 / a[1], 1 / b[0], 1 / b[1], 1 / c[0], 1 / c[1], 0, 0], 64);
  r._blurTmp[0] = 1 / a[0]; r._blurTmp[1] = 0; r._blurTmp[64] = 0; r._blurTmp[65] = 1 / a[1];
  r.device.queue.writeBuffer(r._bloomBuffer, 0, r._bloomTmp);
  r.device.queue.writeBuffer(r._blurBuffer, 0, r._blurTmp);
}

export function bindHdrGroups(r, { g, part, frame, materials, ext, main, xA, xO, lights, matrices, envSrc, sun, local, bg }) {
  const rt = r._rt, rep = r._sRep, clm = r._sClm, sCmp = r._sCmp, bloomBuffer = r._bloomBuffer, blurBuffer = r._blurBuffer, msaa = r._settings.msaa;
  r._oceanFallback ??= makeInlineOceanFallback(r.device, rep);
  const oceanSrc = r._oceanIfft ?? r._oceanFallback;
  const shoreView = r._shoreMap?.view ?? r._oceanFallback?.shoreView ?? null;
  const ssr = rt.ssrv ?? rt.sAv;
  const postDepth = msaa === 1 && rt.dv && (!rt.d || (rt.d.sampleCount ?? 1) === 1) ? rt.dv : rt.odv;
  const aoDepth = rt.odv ?? postDepth;
  const bloomView = rt.bOutv ?? rt.b0v;
  const blur = (slot, view) => g('sb', frame, view, aoDepth, part(blurBuffer, slot, SSAO_BLUR_UNIFORM_BYTES), clm);
  bg.tr = rt.ocv && aoDepth ? g('tr', frame, materials, rt.ocv, aoDepth, clm, sun, sCmp, envSrc.envView, envSrc.sampler, ...lights, main.albedoView, main.ormView, rep, xA, xO, ext, matrices, local) : null;
  bg.water = oceanSrc ? g('water', { buffer: oceanSrc.waterUniBuf }, oceanSrc.linSmp, oceanSrc.anisoSmp, oceanSrc.dispView, oceanSrc.slopeView, oceanSrc.foamView, shoreView ?? oceanSrc.shoreView, oceanSrc.causticView) : null;
  bg.occlusion = aoDepth ? { behind: g('sg', frame, aoDepth, rt.ocv ?? rt.hv, clm), all: g('sg', frame, aoDepth, rt.hv, clm) } : null;
  bg.blur = aoDepth ? [blur(0, rt.sAv), blur(1, rt.sBv)] : null;
  bg.ssr = rt.ssrv && postDepth ? g('ssr', frame, rt.hv, postDepth, clm) : null;
  bg.ssrBlur = rt.ssrv && rt.ssrBv && postDepth ? [
    g('sb', frame, rt.ssrv, postDepth, part(blurBuffer, 0, SSAO_BLUR_UNIFORM_BYTES), clm),
    g('sb', frame, rt.ssrBv, postDepth, part(blurBuffer, 1, SSAO_BLUR_UNIFORM_BYTES), clm),
  ] : null;
  const aoView = r._ext?.xegtaoView ?? rt.sAv;
  const autoExpBuf = r._ext?.autoExposureBuffer ?? r._oceanFallback.autoExpBuf;
  bg.taa = rt.tAv && postDepth ? [rt.tAv, rt.tBv].map((history) => g('taa', frame, rt.hv, history, postDepth, ssr, clm, aoView, bloomView)) : null;
  const hasBloomRt = Boolean(rt.b0v && rt.b1v && rt.b2v && rt.bOutv);
  bg.bloomDn = hasBloomRt ? [rt.hv, rt.tAv, rt.tBv].map((v) => (v ? g('blDn', part(bloomBuffer, 0, BLOOM_UNIFORM_BYTES), v, clm, rt.b0v, rt.b1v, rt.b2v) : null)) : null;
  bg.bloomUp = hasBloomRt ? g('blUp', part(bloomBuffer, 1, BLOOM_UNIFORM_BYTES), rt.b0v, rt.b1v, rt.b2v, clm, rt.bOutv) : null;
  bg.comp = oceanSrc && postDepth
    ? [rt.hv, rt.tAv, rt.tBv].map((v) => (v ? g('cp', frame, v, bloomView, clm, aoView, ssr, rt.csv ?? bloomView, postDepth, oceanSrc.causticView, { buffer: oceanSrc.waterUniBuf }, { buffer: autoExpBuf }) : null))
    : null;
  bg.wboitRes = rt.wbAv && rt.wbRv ? g('wboitRes', frame, rt.wbAv, rt.wbRv) : null;
  bg.ssContact = rt.csv && aoDepth ? g('cs', frame, aoDepth) : null;
}

export function renderHdrPath(r, c) {
  const { enc, lists, opts, viewport, eye, msaa, seeThrough, ao, ssr, taa, smooth, needsDepth, useGpuCull, clearValue, wantZPrepass, drawCulledMain, drawCustom, worldDepth, hasCustom } = c;
  const rt = r._rt, bg = r._bg, pipes = r._pipes, s = r._settings, e = s.environment, width = r.width, height = r.height;
  const ext = r._ext, vsmOn = Boolean(r._worldPasses?.vsmActive), rvtOn = Boolean(r._worldPasses?.rvtActive);
  const customNeedsOpq = Boolean(c.customNeedsOpq);
  const needTrBg = lists.water.length > 0 || lists.glass.length > 0;
  // Split `needOcCopy` from `needOdCopy`: SSAO-only (`ssgi: false`) with wboit/blend skips `rgba16float` `h -> oc` copy completely (`P0-5`)!
  const captureOpq = Boolean(rt.oc && (needTrBg || (s.ssgi && seeThrough) || customNeedsOpq || Boolean(r._preLightingHook) || Boolean(ext?.needsOpaqueColor)));
  const drsActive = !viewport && !r._aside && (r._drsScale ?? 1) < 0.999;
  const drsW = drsActive ? (width >= 2 ? Math.max(2, Math.round(width * r._drsScale) & ~1) : 1) : width;
  const drsH = drsActive ? (height >= 2 ? Math.max(2, Math.round(height * r._drsScale) & ~1) : 1) : height;
  const drsVp = drsActive ? [0, 0, drsW, drsH] : null;
  const drsHalfVp = drsActive ? [0, 0, Math.max(1, Math.min(r._halves[0][0], drsW >> 1)), Math.max(1, Math.min(r._halves[0][1], drsH >> 1))] : null;
  const applyDrsVp = (pass) => { if (drsActive) { pass.setViewport?.(0, 0, drsW, drsH, 0, 1); pass.setScissorRect?.(0, 0, drsW, drsH); } };
  const ts = (name) => r._tsWrites?.(name);
  const oceanWl = r._oceanIfft ? (r._oceanIfft.waterLevelOverride != null ? r._oceanIfft.waterLevelOverride - r._rteOrigin[1] : e.waterLevel - r._rteOrigin[1]) : 0;
  const oceanUnderwater = Boolean(r._oceanIfft && eye[1] < oceanWl + 0.15);
  let calls = 0, triangles = 0;

  const activeVis = r._activeVisProviders();
  const visCtx = activeVis.length ? { ...c.ctx, targets: r.getFrameGraphTargets() } : null;
  for (const vp of activeVis) vp.prepare?.(visCtx);

  // Optional vertex-only opaque Z-prepass under heavy clustered lighting (> 8 lights) eliminates 2x-4x overdraw via HW Early-Z!
  let prepassRan = false;
  if (wantZPrepass) {
    let zCalls = 0;
    if (useGpuCull && r._culler) {
      zCalls = r._culler.drawDepthPrepass(enc, rt.dv, r._world, bg.mainScene);
    } else {
      const pO = pipes.use('zPreO'), pOCW = pipes.use('zPreOCW'), pD = pipes.use('zPreD');
      const zPipe = (it) => (!it.n || it.sk || it.uniforms || it.back ? null : it.pipe === 'pO' ? pO : it.pipe === 'pOCW' ? pOCW : (it.pipe === 'pD' || it.pipe === 'pDCW') ? pD : null);
      if ((pO || pOCW || pD) && lists.main.some(zPipe)) {
        const emitZ = (t) => {
          t.setBindGroup(0, bg.mainScene); t.setBindGroup(1, bg.mi);
          t.setVertexBuffer(0, r._world.vertexBuffer); t.setVertexBuffer(1, r._world.extraBuffer);
          let curP = null, curFmt = null, zc = 0;
          for (const it of lists.main) {
            const dp = zPipe(it);
            if (!dp) continue;
            const fmt = it.mesh.indexFormat ?? 'uint32';
            if (fmt !== curFmt) { curFmt = fmt; t.setIndexBuffer(fmt === 'uint16' ? r._world.indexBuffer16 : r._world.indexBuffer, fmt); }
            if (dp !== curP) { curP = dp; t.setPipeline(dp); }
            t.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
            zc++;
          }
          return zc;
        };
        if (typeof r.device.createRenderBundleEncoder === 'function') {
          let cached = r._bundles.zPre;
          if (!cached) {
            const bEnc = r.device.createRenderBundleEncoder({ colorFormats: [], depthStencilFormat: 'depth32float', sampleCount: s.msaa });
            const zc = emitZ(bEnc);
            cached = (r._bundles.zPre = { bundle: bEnc.finish(), calls: zc });
          }
          zCalls = cached.calls;
          if (zCalls > 0) {
            const zp = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
            zp.executeBundles([cached.bundle]);
            zp.end();
          }
        } else {
          const zp = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
          zCalls = emitZ(zp);
          zp.end();
        }
      }
    }
    if (zCalls > 0) { prepassRan = true; calls += zCalls; }
  }

  const wantCullPass2 = Boolean(useGpuCull && !msaa && r._culler?.hasPass2Pending);
  if (r._aside) r._rttClobberedDepth = true;
  // Full HDR cinema path — ALWAYS enforces TBDR storeOp: 'discard' on transient 4x MSAA color!
  const solid = enc.beginRenderPass({
    label: 'hdr-opaque',
    ...(ts('opaque') ?? {}),
    colorAttachments: [msaa ? { view: rt.hmv, resolveTarget: captureOpq ? rt.ocv : rt.hv, clearValue, loadOp: 'clear', storeOp: 'discard' } : { view: rt.hv, clearValue, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: prepassRan ? 'load' : 'clear', depthStoreOp: needsDepth || activeVis.length || wantCullPass2 ? 'store' : 'discard' },
  });
  applyDrsVp(solid);
  solid.setBindGroup(0, bg.mainScene);
  if (useGpuCull) {
    calls += drawCulledMain(solid, false, !prepassRan);
  } else {
    const bc = !drsActive ? r._tryExecuteBundle(solid, 'main', lists.main, ['rgba16float'], s.msaa, bg.mainScene, false) : -1;
    calls += bc >= 0 ? bc : r._draw(solid, lists.main, false, null, Boolean(hasCustom || viewport || drsActive));
  }
  solid.setBindGroup(0, bg.mainScene);
  calls += r._drawScatter(solid, (sc) => sc.pipe, (sc) => {
    solid.setBindGroup(1, sc.drawGroup); if (sc.uniformGroup) solid.setBindGroup(2, sc.uniformGroup);
    solid.drawIndexedIndirect(sc.draw, 0); triangles += Math.round((sc.mesh.count / 3) * sc.visible);
  });
  calls += drawCustom(solid, 'postOpaque', true);
  const skyP = pipes.use('sky') ?? pipes.get('sky');
  if (skyP) { solid.setPipeline(skyP); solid.setBindGroup(0, bg.sky); solid.draw(3); calls++; }
  calls += drawCustom(solid, 'postOpaque', false);
  solid.end();

  // True two-pass Hi-Z rescue for normal GPU-culled instances: rebuild HZB from Pass-1 depth, rescue disoccluded instances, draw into rt.hv + rt.dv!
  if (wantCullPass2 && rt.dv) {
    r._culler.dispatchPass2(enc, r._steadyViewProj, rt.dv, drsW, drsH, r._fF[55]);
    const p2 = enc.beginRenderPass({
      label: 'hdr-opaque-pass2',
      colorAttachments: [{ view: rt.hv, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: rt.dv, depthLoadOp: 'load', depthStoreOp: needsDepth || activeVis.length ? 'store' : 'discard' },
    });
    applyDrsVp(p2);
    p2.setBindGroup(0, bg.mainScene);
    calls += drawCulledMain(p2, false, true, true);
    p2.end();
  }

  // VisBuffer provider hooks (rasterPass/renderVisBuffer -> resolvePass/resolveShading for meshlet CLOD/VisBuffer).
  for (const vp of activeVis) {
    (vp.rasterPass ?? vp.renderVisBuffer)?.(enc, visCtx);
    (vp.resolvePass ?? vp.resolveShading)?.(enc, visCtx);
    calls++;
  }

  const size = [drsW, drsH, 1], fullSize = [width, height, 1];
  // When msaa === 1 and only TAA/SSR/postProcess need depth (no water/glass/AO/contact/preLighting/inline depth reads), read rt.dv directly — skip the 8.3 MB depth copy!
  const inlineDepthCustom = r._working('render').some((x) => x.needsDepth && (x.stage === 'postOpaque' || x.stage === 'transparent'));
  const needOdCopy = Boolean(rt.od && needsDepth && (msaa || needTrBg || ao || Boolean(ext?.xegtaoView) || s.contactShadows || vsmOn || rvtOn || activeVis.length > 0 || Boolean(r._preLightingHook) || worldDepth || inlineDepthCustom || Boolean(ext?.needsDepth)));
  if (needOdCopy) {
    if (msaa) {
      const p = enc.beginRenderPass({ label: 'depth-resolve', colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      applyDrsVp(p);
      const drPipe = pipes.get('dRes');
      if (drPipe) { p.setPipeline(drPipe); p.setBindGroup(0, bg.dRes); p.draw(3); calls++; }
      p.end();
    } else enc.copyTextureToTexture({ texture: rt.d }, { texture: rt.od }, fullSize);
    r._depthInDv = false;
    if (!r._aside) r._hasDepth = !viewport;
  } else if (needsDepth) {
    r._depthInDv = !msaa && Boolean(rt.dv);
    if (!r._aside) r._hasDepth = !viewport;
  }
  const postDepth = !msaa && rt.dv && (!rt.d || (rt.d.sampleCount ?? 1) === 1) ? rt.dv : rt.odv;
  const aoDepth = rt.odv ?? postDepth;
  if (worldDepth) r._worldPasses.encodePostDepth(enc, c.ctx, aoDepth);
  if (captureOpq) {
    if (msaa) enc.copyTextureToTexture({ texture: rt.oc }, { texture: rt.h }, size);
    else enc.copyTextureToTexture({ texture: rt.h }, { texture: rt.oc }, size);
  }
  // Live RVT world shading, projected OBB decals & Heitz LTC area lights onto rt.hv (0 passes when disabled!).
  if (rvtOn && !r._aside) calls += r._worldPasses.encodeRvtShade(enc, { depthView: aoDepth, targetView: rt.hv, width, height, drsW, drsH });
  if (ext && !r._aside) calls += ext.encodePostOpaque(enc, r, { depthView: aoDepth, opaqueView: rt.ocv ?? rt.hv, targetView: rt.hv, width, height, drsW, drsH });
  // G3 postOpaque compute passes (after opaque + depth resolve + lazy opaqueColor capture, before SSAO/transparents).
  calls += runStageComputes(r, enc, 'postOpaque', c.ctx);
  // Pre-lighting G-Buffer / depth-resolved hook for custom deferred decals or probe overlays.
  if (r._preLightingHook) r._preLightingHook({ encoder: enc, targets: r.getFrameGraphTargets(), frameUniformBuffer: c.ctx.frameUniformBuffer, time: c.ctx.time, camera: c.ctx.camera });
  if (ext?.motionPass && rt.mvv) {
    const mc = ext.motionPass.encode(enc, ext.motionCtx(r, c.ctx));
    calls += mc;
    if (mc > 0) ext.stats.motion++;
  }
  if (s.contactShadows && rt.csv && bg.ssContact) calls += r._fullscreen(enc, rt.csv, 'ssContact', bg.ssContact, 'clear', drsVp, width, height);
  if (vsmOn && rt.csv && !r._aside) {
    calls += r._worldPasses.encodeVsmShadow(enc, { depthView: aoDepth, targetView: rt.csv, blendMul: Boolean(s.contactShadows), width, height, drsW, drsH });
  }

  if (ext?.xegtaoView && smooth && !r._aside) {
    calls += ext.encodeAo(enc, r, { depthView: aoDepth, colorView: (seeThrough && !ext.state.xegtao.aoOnly && rt.ocv) ? rt.ocv : rt.hv, width, height });
  } else if (ao && bg.occlusion && bg.blur) {
    const aoR8 = !s.ssgi && rt.sA?.format === 'r8unorm';
    const sGenPipe = aoR8 ? 'sGenR8' : 'sGen', sBlrPipe = aoR8 ? 'sBlrR8' : 'sBlr';
    const [hw, hh] = r._halves[0];
    calls += r._fullscreen(enc, rt.sAv, sGenPipe, (seeThrough && s.ssgi && rt.ocv) ? bg.occlusion.behind : bg.occlusion.all, 'clear', drsHalfVp, hw, hh)
      + r._fullscreen(enc, rt.sBv, sBlrPipe, bg.blur[0], 'clear', drsHalfVp, hw, hh)
      + r._fullscreen(enc, rt.sAv, sBlrPipe, bg.blur[1], 'clear', drsHalfVp, hw, hh);
  }
  const hasWboit = lists.wboit?.length > 0;
  if (seeThrough) {
    // 1x transparent pass over resolved opaque color (rt.hv). Never alias writable depthStencilAttachment with sampled rt.odv:
    const writesDepth = lists.water.length > 0 || Boolean(c.transWritesDepth);
    const keepPostDepth = hasWboit || ssr || taa || oceanUnderwater || (needsDepth && !needOdCopy);
    let transDepth;
    let wboitDepthView;
    if (!msaa) {
      transDepth = { view: rt.dv, depthLoadOp: 'load', depthStoreOp: keepPostDepth ? 'store' : 'discard' };
      wboitDepthView = rt.dv;
    } else if (writesDepth && rt.td && rt.tdv && rt.od) {
      enc.copyTextureToTexture({ texture: rt.od }, { texture: rt.td }, fullSize);
      transDepth = { view: rt.tdv, depthLoadOp: 'load', depthStoreOp: hasWboit ? 'store' : 'discard' };
      wboitDepthView = rt.tdv;
    } else {
      transDepth = { view: rt.odv ?? rt.dv, depthReadOnly: true };
      wboitDepthView = rt.odv ?? rt.dv;
    }
    const p = enc.beginRenderPass({
      label: 'hdr-transparent',
      ...(ts('transparent') ?? {}),
      colorAttachments: [{ view: rt.hv, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: transDepth,
    });
    applyDrsVp(p);
    if (bg.tr) {
      p.setBindGroup(0, bg.tr);
      if (lists.water.length && bg.water) {
        p.setBindGroup(2, bg.water);
        calls += r._draw(p, lists.water);
      }
      calls += r._draw(p, r._sorted(lists.glass, eye));
    }
    p.setBindGroup(0, bg.mainScene);
    calls += r._draw(p, r._sorted(lists.blend, eye)) + drawCustom(p, 'transparent');
    p.end();
    // True Weighted Blended OIT MRT (rgba16float accum + r8unorm fragment revealage -> fullscreen resolve).
    if (hasWboit && rt.wbAv && rt.wbRv && bg.wboitRes) {
      const wp = enc.beginRenderPass({
        label: 'hdr-wboit',
        colorAttachments: [
          { view: rt.wbAv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
          { view: rt.wbRv, clearValue: { r: 1, g: 1, b: 1, a: 1 }, loadOp: 'clear', storeOp: 'store' },
        ],
        depthStencilAttachment: { view: wboitDepthView, depthReadOnly: true },
      });
      applyDrsVp(wp);
      wp.setBindGroup(0, bg.mainScene);
      calls += r._draw(wp, lists.wboit);
      wp.end();
      calls += r._fullscreen(enc, rt.hv, 'wboitRes', bg.wboitRes, 'load', drsVp, width, height);
    }
  }
  if (ssr && bg.ssr) {
    const [hw, hh] = r._halves[0];
    calls += r._fullscreen(enc, rt.ssrv, 'ssr', bg.ssr, 'clear', drsHalfVp, hw, hh);
    if (bg.ssrBlur && pipes.use('ssrBlr')) {
      calls += r._fullscreen(enc, rt.ssrBv, 'ssrBlr', bg.ssrBlur[0], 'clear', drsHalfVp, hw, hh)
        + r._fullscreen(enc, rt.ssrv, 'ssrBlr', bg.ssrBlur[1], 'clear', drsHalfVp, hw, hh);
    }
  }
  if (ext && !r._aside) {
    calls += ext.encodePostProcess(enc, r, { ctx: c.ctx, eye, depthView: postDepth, motionView: rt.mvv ?? null, width, height, drsW, drsH });
  }
  // G3 postProcess compute & render passes (after transparents/SSR, before TAA/bloom/AgX composite).
  calls += runStageComputes(r, enc, 'postProcess', c.ctx);
  calls += runPostRenderPasses(r, enc, c.ctx);

  const runBloom = (srcIdx) => {
    const pDn = pipes.use('bCsDn') ?? pipes.get('bCsDn');
    const pUp = pipes.use('bCsUp') ?? pipes.get('bCsUp');
    if (pDn && pUp && r._halves && bg.bloomUp && bg.bloomDn?.[srcIdx]) {
      const bp = enc.beginComputePass({ label: 'post-bloom', ...(ts('bloom') ?? {}) });
      bp.setPipeline(pDn); bp.setBindGroup(0, bg.bloomDn[srcIdx]);
      bp.dispatchWorkgroups(Math.ceil(r._halves[0][0] / 16), Math.ceil(r._halves[0][1] / 16), 1);
      bp.setPipeline(pUp); bp.setBindGroup(0, bg.bloomUp);
      bp.dispatchWorkgroups(Math.ceil(r._halves[1][0] / 16), Math.ceil(r._halves[1][1] / 16), 1);
      bp.end();
      return 2;
    }
    return 0;
  };

  let from = 0, composited = false;
  const wantBloom = smooth && e.bloomStrength > 0.001 && Boolean(bg.bloomUp && bg.bloomDn);
  if (taa && !ext?.state?.taau && bg.taa?.[r._taaIndex]) {
    const to = 1 - r._taaIndex, histOut = to ? rt.tBv : rt.tAv;
    // Allow fused 2-target MRT TAA + AO/SSGI + mild bloom + AgX composite (`26.04`)!
    const canFuseTaaComp = smooth && !s.contactShadows && !vsmOn && !ext?.hasPostEffects && !oceanUnderwater && !drsActive
      && opts.targetTexture === undefined && !viewport && opts.clear !== false && (!wantBloom || e.bloomStrength <= 0.45);
    const taaCompPipe = canFuseTaaComp ? pipes.use('taaComp') : null;
    if (taaCompPipe) {
      if (wantBloom) calls += runBloom(0);
      const swapView = r.context.getCurrentTexture().createView();
      const tp = enc.beginRenderPass({
        label: 'post-taa-composite',
        ...(ts('composite') ?? {}),
        colorAttachments: [
          { view: histOut, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
          { view: swapView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
        ],
      });
      tp.setPipeline(taaCompPipe); tp.setBindGroup(0, bg.taa[r._taaIndex]); tp.draw(3); tp.end();
      calls++; composited = true;
    } else {
      calls += r._fullscreen(enc, histOut, 'taa', bg.taa[r._taaIndex], 'clear', drsVp, width, height);
    }
    r._taaIndex = to; r._taaReset = false; from = 1 + to;
  }
  if (!composited && wantBloom) calls += runBloom(from);
  if (!composited && opts.targetTexture !== null && bg.comp?.[from]) {
    const target = opts.targetTexture ?? r.context.getCurrentTexture(), isTexture = typeof target.createView === 'function';
    const format = opts.targetTexture ? (isTexture ? target.format : opts.targetFormat) : undefined;
    const tw = isTexture && target.width > 0 ? target.width : width, th = isTexture && target.height > 0 ? target.height : height;
    const targetView = isTexture ? target.createView((target.mipLevelCount ?? target._mipLevelCount ?? 1) > 1 ? { baseMipLevel: 0, mipLevelCount: 1 } : undefined) : target;
    calls += r._fullscreen(enc, targetView, pipes.composite(format), bg.comp[from], opts.clear === false ? 'load' : 'clear', viewport, tw, th, 'post-composite', ts('composite'));
  }
  if (ext?.motionPass && !r._aside && !r._preSkinActive) ext.snapshotInstanceHistory(enc, r._world);
  return { calls, triangles };
}
