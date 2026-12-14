// @gelatin/engine/gpu/hdr-frame — Lazy-loaded HDR cinema frame graph (MSAA resolve, SSAO/SSGI, 1x transparents, SSR, TAA, bloom, AgX composite)
import { BLOOM_UNIFORM_BYTES, SSAO_BLUR_UNIFORM_BYTES } from './shaders-core.mjs';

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
  if (bloom) {
    if (!rt.b0 || (rt.b0.width === 1 && halves[0][0] > 1)) {
      rt.b0?.destroy(); rt.b1?.destroy(); rt.b2?.destroy();
      halves.forEach((sz, k) => target(`b${k}`, ...sz, 'rgba16float', DRAW | READ));
      added = true;
    }
  } else if (!rt.b0) {
    target('b0', 1, 1, 'rgba16float', DRAW | READ);
    added = true;
  }
  if (settings.ssr && !rt.ssr) { target('ssr', ...halves[0], 'rgba16float', DRAW | READ); added = true; }
  if (settings.taa && !rt.tA) { for (const k of ['tA', 'tB']) target(k, width, height, 'rgba16float', DRAW | READ); added = true; }
  return added;
}

export function writePostUniforms({ device, width, height, halves, bloomThreshold, bloomTmp, blurTmp, bloomBuffer, blurBuffer }) {
  const [a, b, c] = halves;
  bloomTmp.set([1 / width, 1 / height, 0, 0, bloomThreshold, 0.55, 1, 0], 0);
  bloomTmp.set([1 / a[0], 1 / a[1], 0, 0, bloomThreshold, 0.55, 1, 0], 64);
  bloomTmp.set([1 / b[0], 1 / b[1], 0, 0, bloomThreshold, 0.55, 1, 0], 128);
  bloomTmp.set([1 / c[0], 1 / c[1], 0, 0, bloomThreshold, 0.55, 0.75, 0], 192);
  bloomTmp.set([1 / b[0], 1 / b[1], 0, 0, bloomThreshold, 0.55, 0.75, 0], 256);
  blurTmp[0] = 1 / a[0]; blurTmp[1] = 0; blurTmp[64] = 0; blurTmp[65] = 1 / a[1];
  device.queue.writeBuffer(bloomBuffer, 0, bloomTmp);
  device.queue.writeBuffer(blurBuffer, 0, blurTmp);
}

export function bindHdrGroups({ rt, g, part, frame, materials, ext, main, xA, xO, lights, matrices, rep, clm, envSrc, sun, local, sCmp, bloomBuffer, blurBuffer, bg, msaa = 1 }) {
  const ssr = rt.ssrv ?? rt.sAv;
  const postDepth = msaa === 1 && rt.dv ? rt.dv : rt.odv;
  const bloom = (slot, view) => g('bl', part(bloomBuffer, slot, BLOOM_UNIFORM_BYTES), view, clm);
  const blur = (slot, view) => g('sb', frame, view, rt.odv, part(blurBuffer, slot, SSAO_BLUR_UNIFORM_BYTES), clm);
  bg.tr = g('tr', frame, materials, rt.ocv, rt.odv, clm, sun, sCmp, envSrc.envView, envSrc.sampler, ...lights, main.albedoView, main.ormView, rep, xA, xO, ext, matrices, local);
  bg.occlusion = { behind: g('sg', frame, rt.odv, rt.ocv, clm), all: g('sg', frame, rt.odv, rt.hv, clm) };
  bg.blur = [blur(0, rt.sAv), blur(1, rt.sBv)];
  bg.ssr = rt.ssrv ? g('ssr', frame, rt.hv, postDepth, clm) : null;
  bg.taa = rt.tAv ? [rt.tAv, rt.tBv].map((history) => g('taa', frame, rt.hv, history, postDepth, ssr, clm)) : null;
  bg.bright = [rt.hv, rt.tAv, rt.tBv].map((v) => (v ? bloom(0, v) : null));
  bg.bloom = rt.b1v && rt.b2v ? [bloom(1, rt.b0v), bloom(2, rt.b1v), bloom(3, rt.b2v), bloom(4, rt.b1v)] : null;
  bg.comp = [rt.hv, rt.tAv, rt.tBv].map((v) => (v ? g('cp', frame, v, rt.b0v, clm, rt.sAv, ssr, rt.csv ?? rt.b0v) : null));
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

  // Full HDR cinema path — ALWAYS enforces TBDR storeOp: 'discard' on transient 4x MSAA color!
  const solid = enc.beginRenderPass({
    colorAttachments: [msaa ? { view: rt.hmv, resolveTarget: seeThrough ? rt.ocv : rt.hv, clearValue, loadOp: 'clear', storeOp: 'discard' } : { view: rt.hv, clearValue, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: needsDepth || activeVis.length ? 'store' : 'discard' },
  });
  solid.setBindGroup(0, bg.mainScene);
  if (useGpuCull) {
    calls += c.drawCulledMain(solid, false);
  } else {
    const bc = c.tryExecuteBundle(solid, 'main', lists.main, ['rgba16float'], s.msaa, bg.mainScene, false);
    calls += bc >= 0 ? bc : c.draw(solid, lists.main, false, Boolean(c.hasCustom));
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
    let transDepth;
    let wboitDepthView;
    if (!msaa) {
      transDepth = { view: rt.dv, depthLoadOp: 'load', depthStoreOp: hasWboit ? 'store' : 'discard' };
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
    calls += c.draw(p, lists.water) + c.draw(p, c.sorted(lists.glass, eye));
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
  if (ssr) calls += c.fullscreen(enc, rt.ssrv, 'ssr', bg.ssr);
  if (c.runPhase3Passes) calls += c.runPhase3Passes(enc, c.ctx);

  let from = 0, composited = false;
  if (taa) {
    const to = 1 - c.taaIndex, histOut = to ? rt.tBv : rt.tAv;
    const canFuseTaaComp = smooth && !ao && !ssr && e.bloomStrength <= 0.001 && e.vignette <= 0.001 && !c.hasExtPost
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
  if (!composited && smooth && e.bloomStrength > 0.001 && bg.bloom) {
    calls += c.fullscreen(enc, rt.b0v, 'bBr', bg.bright[from]) + c.fullscreen(enc, rt.b1v, 'bDn', bg.bloom[0]) + c.fullscreen(enc, rt.b2v, 'bDn', bg.bloom[1])
      + c.fullscreen(enc, rt.b1v, 'bUp', bg.bloom[2], 'load') + c.fullscreen(enc, rt.b0v, 'bUp', bg.bloom[3], 'load');
  }
  if (!composited && opts.targetTexture !== null) {
    const target = opts.targetTexture ?? c.context.getCurrentTexture(), isTexture = typeof target.createView === 'function';
    const format = opts.targetTexture ? (isTexture ? target.format : opts.targetFormat) : undefined;
    calls += c.fullscreen(enc, isTexture ? target.createView() : target, pipes.composite(format), bg.comp[from], opts.clear === false ? 'load' : 'clear', viewport);
  }
  return { calls, triangles };
}
