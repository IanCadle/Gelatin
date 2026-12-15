// @gelatin/engine/gpu/hdr-frame — Lazy-loaded HDR cinema frame graph (MSAA resolve, SSAO/SSGI, 1x transparents, SSR, TAA, bloom, AgX composite)
import { BLOOM_UNIFORM_BYTES, SSAO_BLUR_UNIFORM_BYTES } from './shaders-core.mjs';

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
  const linSmp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
  return {
    waterUniBuf: uni, linSmp, anisoSmp,
    dispView: dispTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 3 }),
    slopeView: slopeTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 3 }),
    foamView: foamTex.createView({ dimension: '2d' }),
    shoreView: shoreTex.createView({ dimension: '2d' }),
    causticView: causticTex.createView({ dimension: '2d' }),
    destroy() {
      for (const r of [uni, dispTex, slopeTex, foamTex, shoreTex, causticTex]) {
        try { r.destroy(); } catch { /* gone with device */ }
      }
    },
  };
}

export async function runSetPost(r, name) {
  if (r.disposed || r.deviceLost || !r._pipes) return;
  r._ensureOptionalTargets(true); r._bind();
  const need = name === 'taa' ? ['taa', 'taaComp', 'comp'] : name === 'ssr' ? ['ssr', 'ssrBlr', 'comp'] : [name, 'comp'];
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

export function ensureHdrTargets({ rt, settings, width, height, halves, target, needWboit = false, needMotion = false, needContact = false, needTransDepth = false }) {
  const e = settings.environment, msaa = settings.msaa;
  const DRAW = GPUTextureUsage.RENDER_ATTACHMENT, READ = GPUTextureUsage.TEXTURE_BINDING, SRC = GPUTextureUsage.COPY_SRC, DST = GPUTextureUsage.COPY_DST;
  const ao = settings.ssao || settings.ssgi, bloom = e.bloomStrength > 0.001;
  let added = false;
  if (msaa > 1 && !rt.hm) { target('hm', width, height, 'rgba16float', DRAW, msaa); added = true; }
  if (!rt.h) { target('h', width, height, 'rgba16float', DRAW | READ | SRC | DST); added = true; }
  if (!rt.oc) { target('oc', width, height, 'rgba16float', DRAW | READ | SRC | DST); added = true; }
  if (!rt.od) { target('od', width, height, 'depth32float', DRAW | READ | SRC | DST); added = true; }
  if (msaa > 1 && needTransDepth && !rt.td) { target('td', width, height, 'depth32float', DRAW | DST); added = true; }
  if (needWboit && !rt.wbA) {
    target('wbA', width, height, 'rgba16float', DRAW | READ);
    target('wbR', width, height, 'r8unorm', DRAW | READ);
    added = true;
  }
  if (needContact && !rt.cs) { target('cs', width, height, 'r8unorm', DRAW | READ); added = true; }
  if (needMotion && !rt.mv) { target('mv', width, height, 'rg16float', DRAW | READ); added = true; }
  if (ao) {
    if (!rt.sA || (rt.sA.width === 1 && halves[0][0] > 1)) {
      rt.sA?.destroy(); rt.sB?.destroy();
      target('sA', ...halves[0], 'rgba16float', DRAW | READ | DST);
      target('sB', ...halves[0], 'rgba16float', DRAW | READ | DST);
      added = true;
    }
  } else if (!rt.sA) {
    target('sA', 1, 1, 'rgba16float', DRAW | READ | DST);
    target('sB', 1, 1, 'rgba16float', DRAW | READ | DST);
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

export function writePostUniforms({ device, width, height, halves, bloomThreshold, bloomTmp, blurTmp, bloomBuffer, blurBuffer }) {
  const [a, b, c] = halves;
  bloomTmp.set([1 / width, 1 / height, 0, 0, bloomThreshold, 0.55, 1, 0], 0);
  bloomTmp.set([1 / a[0], 1 / a[1], 1 / b[0], 1 / b[1], 1 / c[0], 1 / c[1], 0, 0], 64);
  blurTmp[0] = 1 / a[0]; blurTmp[1] = 0; blurTmp[64] = 0; blurTmp[65] = 1 / a[1];
  device.queue.writeBuffer(bloomBuffer, 0, bloomTmp);
  device.queue.writeBuffer(blurBuffer, 0, blurTmp);
}

export function bindHdrGroups({ rt, g, part, frame, materials, ext, main, xA, xO, lights, matrices, rep, clm, envSrc, sun, local, sCmp, bloomBuffer, blurBuffer, bg, msaa = 1, oceanSrc = null, shoreView = null }) {
  const ssr = rt.ssrv ?? rt.sAv;
  const postDepth = msaa === 1 && rt.dv && (!rt.d || (rt.d.sampleCount ?? 1) === 1) ? rt.dv : rt.odv;
  const blur = (slot, view) => g('sb', frame, view, rt.odv, part(blurBuffer, slot, SSAO_BLUR_UNIFORM_BYTES), clm);
  bg.tr = g('tr', frame, materials, rt.ocv, rt.odv, clm, sun, sCmp, envSrc.envView, envSrc.sampler, ...lights, main.albedoView, main.ormView, rep, xA, xO, ext, matrices, local);
  bg.water = oceanSrc ? g('water', { buffer: oceanSrc.waterUniBuf }, oceanSrc.linSmp, oceanSrc.anisoSmp, oceanSrc.dispView, oceanSrc.slopeView, oceanSrc.foamView, shoreView ?? oceanSrc.shoreView, oceanSrc.causticView) : null;
  bg.occlusion = { behind: g('sg', frame, rt.odv, rt.ocv, clm), all: g('sg', frame, rt.odv, rt.hv, clm) };
  bg.blur = [blur(0, rt.sAv), blur(1, rt.sBv)];
  bg.ssr = rt.ssrv ? g('ssr', frame, rt.hv, postDepth, clm) : null;
  bg.ssrBlur = rt.ssrv && rt.ssrBv ? [
    g('sb', frame, rt.ssrv, postDepth, part(blurBuffer, 0, SSAO_BLUR_UNIFORM_BYTES), clm),
    g('sb', frame, rt.ssrBv, postDepth, part(blurBuffer, 1, SSAO_BLUR_UNIFORM_BYTES), clm),
  ] : null;
  bg.taa = rt.tAv ? [rt.tAv, rt.tBv].map((history) => g('taa', frame, rt.hv, history, postDepth, ssr, clm)) : null;
  const hasBloomRt = Boolean(rt.b0v && rt.b1v && rt.b2v && rt.bOutv);
  bg.bloomDn = hasBloomRt ? [rt.hv, rt.tAv, rt.tBv].map((v) => (v ? g('blDn', part(bloomBuffer, 0, BLOOM_UNIFORM_BYTES), v, clm, rt.b0v, rt.b1v, rt.b2v) : null)) : null;
  bg.bloomUp = hasBloomRt ? g('blUp', part(bloomBuffer, 1, BLOOM_UNIFORM_BYTES), rt.b0v, rt.b1v, rt.b2v, clm, rt.bOutv) : null;
  const bloomView = rt.bOutv ?? rt.b0v;
  bg.comp = oceanSrc
    ? [rt.hv, rt.tAv, rt.tBv].map((v) => (v ? g('cp', frame, v, bloomView, clm, rt.sAv, ssr, rt.csv ?? bloomView, postDepth, oceanSrc.causticView, { buffer: oceanSrc.waterUniBuf }) : null))
    : null;
  bg.wboitRes = rt.wbAv && rt.wbRv ? g('wboitRes', frame, rt.wbAv, rt.wbRv) : null;
  bg.ssContact = rt.csv && rt.odv ? g('cs', frame, rt.odv) : null;
}

export function renderHdrPath(c) {
  const { enc, rt, bg, pipes, settings: s, lists, opts, viewport, eye, msaa, seeThrough, ao, ssr, taa, smooth, needsDepth, useGpuCull, width, height, clearValue } = c;
  const e = s.environment;
  let calls = 0, triangles = 0;

  const activeVis = [];
  if (c.visProviders?.size) {
    for (const vp of c.visProviders.values()) {
      const on = vp.isActive ? vp.isActive() : vp.enabled ? vp.enabled() : true;
      if (on) activeVis.push(vp);
    }
  }
  const visCtx = activeVis.length ? { ...c.ctx, targets: c.getFrameGraphTargets() } : null;
  for (const vp of activeVis) vp.prepare?.(visCtx);

  // Optional vertex-only opaque Z-prepass under heavy clustered lighting (> 8 lights) eliminates 2x-4x overdraw via HW Early-Z!
  let prepassRan = false;
  if (c.wantZPrepass) {
    let zCalls = 0;
    if (useGpuCull && c.culler) {
      zCalls = c.culler.drawDepthPrepass(enc, rt.dv, c.world, bg.mainScene);
    } else {
      const pO = pipes.use('zPreO'), pOCW = pipes.use('zPreOCW'), pD = pipes.use('zPreD');
      if (pO) {
        const zp = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
        const emitZ = (t) => {
          t.setBindGroup(0, bg.mainScene); t.setBindGroup(1, bg.mi);
          t.setVertexBuffer(0, c.world.vertexBuffer); t.setVertexBuffer(1, c.world.extraBuffer); t.setIndexBuffer(c.world.indexBuffer, 'uint32');
          let curP = null, zc = 0;
          for (const it of lists.main) {
            if (!it.n || it.sk || it.uniforms || it.back) continue;
            const dp = it.pipe === 'pO' ? pO : it.pipe === 'pOCW' ? pOCW : (it.pipe === 'pD' || it.pipe === 'pDCW') ? pD : null;
            if (!dp) continue;
            if (dp !== curP) { curP = dp; t.setPipeline(dp); }
            t.drawIndexed(it.mesh.count, it.n, it.mesh.firstIndex, it.mesh.baseVertex, it.first);
            zc++;
          }
          return zc;
        };
        if (typeof c.device.createRenderBundleEncoder === 'function') {
          let cached = c.bundles.zPre;
          if (!cached) {
            const bEnc = c.device.createRenderBundleEncoder({ colorFormats: [], depthStencilFormat: 'depth32float', sampleCount: s.msaa });
            const zc = emitZ(bEnc);
            cached = (c.bundles.zPre = { bundle: bEnc.finish(), calls: zc });
          }
          if (cached.calls > 0) zp.executeBundles([cached.bundle]);
          zCalls = cached.calls;
        } else {
          zCalls = emitZ(zp);
        }
        zp.end();
      }
    }
    if (zCalls > 0) { prepassRan = true; calls += zCalls; }
  }

  // Full HDR cinema path — ALWAYS enforces TBDR storeOp: 'discard' on transient 4x MSAA color!
  const solid = enc.beginRenderPass({
    colorAttachments: [msaa ? { view: rt.hmv, resolveTarget: seeThrough ? rt.ocv : rt.hv, clearValue, loadOp: 'clear', storeOp: 'discard' } : { view: rt.hv, clearValue, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: prepassRan ? 'load' : 'clear', depthStoreOp: needsDepth || activeVis.length ? 'store' : 'discard' },
  });
  solid.setBindGroup(0, bg.mainScene);
  if (useGpuCull) {
    calls += c.drawCulledMain(solid, false, !prepassRan);
  } else {
    const bc = c.tryExecuteBundle(solid, 'main', lists.main, ['rgba16float'], s.msaa, bg.mainScene, false);
    calls += bc >= 0 ? bc : c.draw(solid, lists.main, false, Boolean(c.hasCustom || viewport));
  }
  solid.setBindGroup(0, bg.mainScene);
  calls += c.drawScatter(solid, (sc) => sc.pipe, (sc) => {
    solid.setBindGroup(1, sc.drawGroup); if (sc.uniformGroup) solid.setBindGroup(2, sc.uniformGroup);
    solid.drawIndexedIndirect(sc.draw, 0); triangles += Math.round((sc.mesh.count / 3) * sc.visible);
  });
  calls += c.drawCustom(solid, 'postOpaque', true);
  const skyP = pipes.use('sky') ?? pipes.get('sky');
  if (skyP) { solid.setPipeline(skyP); solid.setBindGroup(0, bg.sky); solid.draw(3); calls++; }
  calls += c.drawCustom(solid, 'postOpaque', false);
  solid.end();

  // VisBuffer provider hooks (rasterPass/renderVisBuffer -> resolvePass/resolveShading for meshlet CLOD/VisBuffer).
  for (const vp of activeVis) {
    (vp.rasterPass ?? vp.renderVisBuffer)?.(enc, visCtx);
    (vp.resolvePass ?? vp.resolveShading)?.(enc, visCtx);
    calls++;
  }

  const size = [width, height, 1];
  // When msaa === 1 and only TAA/SSR need depth (no seeThrough/AO/contact/external depth requests), bg.taa/bg.ssr read rt.dv directly — skip the 3.7 MB depth copy!
  const needOdCopy = needsDepth && (msaa || seeThrough || ao || s.contactShadows || c.depthRequested || activeVis.length > 0 || Boolean(c.preLightingHook));
  if (needOdCopy) {
    if (msaa) {
      const p = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      const drPipe = pipes.get('dRes');
      if (drPipe) { p.setPipeline(drPipe); p.setBindGroup(0, bg.dRes); p.draw(3); calls++; }
      p.end();
    } else enc.copyTextureToTexture({ texture: rt.d }, { texture: rt.od }, size);
    c.setHasDepth(!viewport);
  } else if (needsDepth) {
    c.setHasDepth(!viewport);
  }
  if (seeThrough) {
    if (msaa) enc.copyTextureToTexture({ texture: rt.oc }, { texture: rt.h }, size);
    else enc.copyTextureToTexture({ texture: rt.h }, { texture: rt.oc }, size);
  }
  // Pre-lighting G-Buffer / depth-resolved hook for custom deferred decals or probe overlays.
  if (c.preLightingHook) c.preLightingHook({ encoder: enc, targets: c.getFrameGraphTargets(), frameUniformBuffer: c.ctx.frameUniformBuffer, time: c.ctx.time, camera: c.ctx.camera });
  if (c.motionPass && rt.mvv) calls += c.motionPass.encode(enc, c.motionCtx);
  if (s.contactShadows && rt.csv && bg.ssContact) calls += c.fullscreen(enc, rt.csv, 'ssContact', bg.ssContact);

  if (ao) {
    calls += c.fullscreen(enc, rt.sAv, 'sGen', seeThrough ? bg.occlusion.behind : bg.occlusion.all)
      + c.fullscreen(enc, rt.sBv, 'sBlr', bg.blur[0]) + c.fullscreen(enc, rt.sAv, 'sBlr', bg.blur[1]);
  }
  const hasWboit = lists.wboit?.length > 0;
  if (seeThrough) {
    // 1x transparent pass over resolved opaque color (rt.hv). Never alias writable depthStencilAttachment with sampled rt.odv:
    // - 1x (!msaa): rt.d is already 1x and distinct from rt.od (copied above), so attach rt.dv directly.
    // - MSAA + depth-writing water/custom: copy rt.od -> rt.td and attach rt.tdv while bg.tr/soft-particles read rt.odv.
    // - MSAA + read-only transparents (glass/blend/soft-particles): attach rt.odv with depthReadOnly: true (zero extra copy!).
    const writesDepth = lists.water.length > 0 || Boolean(c.transWritesDepth);
    const keepPostDepth = hasWboit || ssr || taa || Boolean(c.oceanUnderwater);
    let transDepth;
    let wboitDepthView;
    if (!msaa) {
      transDepth = { view: rt.dv, depthLoadOp: 'load', depthStoreOp: keepPostDepth ? 'store' : 'discard' };
      wboitDepthView = rt.dv;
    } else if (writesDepth && rt.td && rt.tdv) {
      enc.copyTextureToTexture({ texture: rt.od }, { texture: rt.td }, size);
      transDepth = { view: rt.tdv, depthLoadOp: 'load', depthStoreOp: hasWboit ? 'store' : 'discard' };
      wboitDepthView = rt.tdv;
    } else {
      transDepth = { view: rt.odv, depthReadOnly: true };
      wboitDepthView = rt.odv;
    }
    const p = enc.beginRenderPass({
      colorAttachments: [{ view: rt.hv, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: transDepth,
    });
    p.setBindGroup(0, bg.tr);
    if (lists.water.length && bg.water) {
      p.setBindGroup(2, bg.water);
      calls += c.draw(p, lists.water);
    }
    calls += c.draw(p, c.sorted(lists.glass, eye));
    p.setBindGroup(0, bg.mainScene);
    calls += c.draw(p, c.sorted(lists.blend, eye)) + c.drawCustom(p, 'transparent');
    p.end();
    // True Weighted Blended OIT MRT (rgba16float accum + r8unorm fragment revealage -> fullscreen resolve).
    if (hasWboit && rt.wbAv && rt.wbRv && bg.wboitRes) {
      const wp = enc.beginRenderPass({
        colorAttachments: [
          { view: rt.wbAv, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
          { view: rt.wbRv, clearValue: { r: 1, g: 1, b: 1, a: 1 }, loadOp: 'clear', storeOp: 'store' },
        ],
        depthStencilAttachment: { view: wboitDepthView, depthReadOnly: true },
      });
      wp.setBindGroup(0, bg.mainScene);
      calls += c.draw(wp, lists.wboit);
      wp.end();
      calls += c.fullscreen(enc, rt.hv, 'wboitRes', bg.wboitRes, 'load');
    }
  }
  if (ssr) {
    calls += c.fullscreen(enc, rt.ssrv, 'ssr', bg.ssr);
    if (bg.ssrBlur && pipes.use('ssrBlr')) {
      calls += c.fullscreen(enc, rt.ssrBv, 'ssrBlr', bg.ssrBlur[0])
        + c.fullscreen(enc, rt.ssrv, 'ssrBlr', bg.ssrBlur[1]);
    }
  }
  if (c.runPhase3Passes) calls += c.runPhase3Passes(enc, c.ctx);

  let from = 0, composited = false;
  if (taa) {
    const to = 1 - c.taaIndex, histOut = to ? rt.tBv : rt.tAv;
    const canFuseTaaComp = smooth && !ao && !s.contactShadows && e.bloomStrength <= 0.001 && !c.hasExtPost && !c.oceanUnderwater
      && opts.targetTexture === undefined && !viewport && opts.clear !== false;
    const taaCompPipe = canFuseTaaComp ? pipes.use('taaComp') : null;
    if (taaCompPipe && bg.taa?.[c.taaIndex]) {
      // Fused 2-target MRT TAA + AgX/PBR-Neutral composite: writes HDR history + final swapchain in ONE pass (skips comp pass + 7.4 MB readback!).
      const swapView = c.context.getCurrentTexture().createView();
      const tp = enc.beginRenderPass({
        colorAttachments: [
          { view: histOut, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
          { view: swapView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
        ],
      });
      tp.setPipeline(taaCompPipe); tp.setBindGroup(0, bg.taa[c.taaIndex]); tp.draw(3); tp.end();
      calls++; composited = true;
    } else {
      calls += c.fullscreen(enc, histOut, 'taa', bg.taa[c.taaIndex]);
    }
    c.commitTaa(to); from = 1 + to;
  }
  if (!composited && smooth && e.bloomStrength > 0.001 && bg.bloomUp && bg.bloomDn?.[from]) {
    const pDn = pipes.use('bCsDn') ?? pipes.get('bCsDn');
    const pUp = pipes.use('bCsUp') ?? pipes.get('bCsUp');
    if (pDn && pUp && c.halves) {
      const bp = enc.beginComputePass();
      bp.setPipeline(pDn); bp.setBindGroup(0, bg.bloomDn[from]);
      bp.dispatchWorkgroups(Math.ceil(c.halves[0][0] / 16), Math.ceil(c.halves[0][1] / 16), 1);
      bp.setPipeline(pUp); bp.setBindGroup(0, bg.bloomUp);
      bp.dispatchWorkgroups(Math.ceil(c.halves[1][0] / 16), Math.ceil(c.halves[1][1] / 16), 1);
      bp.end();
      calls += 2;
    }
  }
  if (!composited && opts.targetTexture !== null) {
    const target = opts.targetTexture ?? c.context.getCurrentTexture(), isTexture = typeof target.createView === 'function';
    const format = opts.targetTexture ? (isTexture ? target.format : opts.targetFormat) : undefined;
    const tw = isTexture && target.width > 0 ? target.width : width, th = isTexture && target.height > 0 ? target.height : height;
    calls += c.fullscreen(enc, isTexture ? target.createView() : target, pipes.composite(format), bg.comp[from], opts.clear === false ? 'load' : 'clear', viewport, tw, th);
  }
  return { calls, triangles };
}
