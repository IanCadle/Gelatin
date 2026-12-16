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

export function ensureHdrTargets(r, needTransDepth = false) {
  const rt = r._rt, settings = r._settings, width = r.width, height = r.height, halves = r._halves;
  const needWboit = Boolean(r._world?.lists?.wboit?.length), needMotion = r._motionRequests > 0, needContact = Boolean(settings.contactShadows);
  const target = (nm, tw, th, fmt, u, sm) => r._target(nm, tw, th, fmt, u, sm);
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

export function renderHdrPath(r, c) {
  const { enc, lists, opts, viewport, eye, msaa, seeThrough, ao, ssr, taa, smooth, needsDepth, useGpuCull, clearValue, wantZPrepass, drawCulledMain, drawCustom, worldDepth, hasCustom } = c;
  const rt = r._rt, bg = r._bg, pipes = r._pipes, s = r._settings, e = s.environment, width = r.width, height = r.height;
  const customNeedsOpq = Boolean(c.customNeedsOpq);
  const needTrBg = lists.water.length > 0 || lists.glass.length > 0;
  const captureOpq = needTrBg || (ao && seeThrough) || customNeedsOpq || Boolean(r._preLightingHook);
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
          t.setVertexBuffer(0, r._world.vertexBuffer); t.setVertexBuffer(1, r._world.extraBuffer); t.setIndexBuffer(r._world.indexBuffer, 'uint32');
          let curP = null, zc = 0;
          for (const it of lists.main) {
            const dp = zPipe(it);
            if (!dp) continue;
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
    colorAttachments: [msaa ? { view: rt.hmv, resolveTarget: captureOpq ? rt.ocv : rt.hv, clearValue, loadOp: 'clear', storeOp: 'discard' } : { view: rt.hv, clearValue, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: rt.dv, depthClearValue: 0, depthLoadOp: prepassRan ? 'load' : 'clear', depthStoreOp: needsDepth || activeVis.length || wantCullPass2 ? 'store' : 'discard' },
  });
  solid.setBindGroup(0, bg.mainScene);
  if (useGpuCull) {
    calls += drawCulledMain(solid, false, !prepassRan);
  } else {
    const bc = r._tryExecuteBundle(solid, 'main', lists.main, ['rgba16float'], s.msaa, bg.mainScene, false);
    calls += bc >= 0 ? bc : r._draw(solid, lists.main, false, null, Boolean(hasCustom || viewport));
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
    r._culler.dispatchPass2(enc, r._steadyViewProj, rt.dv, width, height, r._fF[55]);
    const p2 = enc.beginRenderPass({
      colorAttachments: [{ view: rt.hv, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: rt.dv, depthLoadOp: 'load', depthStoreOp: needsDepth || activeVis.length ? 'store' : 'discard' },
    });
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

  const size = [width, height, 1];
  // When msaa === 1 and only TAA/SSR/postProcess need depth (no water/glass/AO/contact/preLighting/inline depth reads), read rt.dv directly — skip the 8.3 MB depth copy!
  const inlineDepthCustom = r._working('render').some((x) => x.needsDepth && (x.stage === 'postOpaque' || x.stage === 'transparent'));
  const needOdCopy = needsDepth && (msaa || needTrBg || ao || s.contactShadows || activeVis.length > 0 || Boolean(r._preLightingHook) || worldDepth || inlineDepthCustom);
  if (needOdCopy) {
    if (msaa) {
      const p = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      const drPipe = pipes.get('dRes');
      if (drPipe) { p.setPipeline(drPipe); p.setBindGroup(0, bg.dRes); p.draw(3); calls++; }
      p.end();
    } else enc.copyTextureToTexture({ texture: rt.d }, { texture: rt.od }, size);
    r._depthInDv = false;
    if (!r._aside) r._hasDepth = !viewport;
  } else if (needsDepth) {
    r._depthInDv = !msaa && Boolean(rt.dv);
    if (!r._aside) r._hasDepth = !viewport;
  }
  if (worldDepth) r._worldPasses.encodePostDepth(enc, c.ctx, rt.odv ?? (!msaa ? rt.dv : null));
  if (captureOpq) {
    if (msaa) enc.copyTextureToTexture({ texture: rt.oc }, { texture: rt.h }, size);
    else enc.copyTextureToTexture({ texture: rt.h }, { texture: rt.oc }, size);
  }
  // G3 postOpaque compute passes (after opaque + depth resolve + lazy opaqueColor capture, before SSAO/transparents).
  calls += runStageComputes(r, enc, 'postOpaque', c.ctx);
  // Pre-lighting G-Buffer / depth-resolved hook for custom deferred decals or probe overlays.
  if (r._preLightingHook) r._preLightingHook({ encoder: enc, targets: r.getFrameGraphTargets(), frameUniformBuffer: c.ctx.frameUniformBuffer, time: c.ctx.time, camera: c.ctx.camera });
  if (r._ext?.motionPass && rt.mvv) calls += r._ext.motionPass.encode(enc, r._ext.motionCtx?.(r, c.ctx) ?? null);
  if (s.contactShadows && rt.csv && bg.ssContact) calls += r._fullscreen(enc, rt.csv, 'ssContact', bg.ssContact);

  if (ao) {
    calls += r._fullscreen(enc, rt.sAv, 'sGen', seeThrough ? bg.occlusion.behind : bg.occlusion.all)
      + r._fullscreen(enc, rt.sBv, 'sBlr', bg.blur[0]) + r._fullscreen(enc, rt.sAv, 'sBlr', bg.blur[1]);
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
      calls += r._draw(p, lists.water);
    }
    calls += r._draw(p, r._sorted(lists.glass, eye));
    p.setBindGroup(0, bg.mainScene);
    calls += r._draw(p, r._sorted(lists.blend, eye)) + drawCustom(p, 'transparent');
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
      calls += r._draw(wp, lists.wboit);
      wp.end();
      calls += r._fullscreen(enc, rt.hv, 'wboitRes', bg.wboitRes, 'load');
    }
  }
  if (ssr) {
    calls += r._fullscreen(enc, rt.ssrv, 'ssr', bg.ssr);
    if (bg.ssrBlur && pipes.use('ssrBlr')) {
      calls += r._fullscreen(enc, rt.ssrBv, 'ssrBlr', bg.ssrBlur[0])
        + r._fullscreen(enc, rt.ssrv, 'ssrBlr', bg.ssrBlur[1]);
    }
  }
  if (r._ext && !r._aside) calls += r._ext.encode(enc, c.ctx);
  // G3 postProcess compute & render passes (after transparents/SSR, before TAA/bloom/AgX composite).
  calls += runStageComputes(r, enc, 'postProcess', c.ctx);
  calls += runPostRenderPasses(r, enc, c.ctx);

  let from = 0, composited = false;
  if (taa) {
    const to = 1 - r._taaIndex, histOut = to ? rt.tBv : rt.tAv;
    const canFuseTaaComp = smooth && !ao && !s.contactShadows && e.bloomStrength <= 0.001 && !r._ext?.needsHdr && !oceanUnderwater
      && opts.targetTexture === undefined && !viewport && opts.clear !== false;
    const taaCompPipe = canFuseTaaComp ? pipes.use('taaComp') : null;
    if (taaCompPipe && bg.taa?.[r._taaIndex]) {
      // Fused 2-target MRT TAA + AgX/PBR-Neutral composite: writes HDR history + final swapchain in ONE pass (skips comp pass + 7.4 MB readback!).
      const swapView = r.context.getCurrentTexture().createView();
      const tp = enc.beginRenderPass({
        colorAttachments: [
          { view: histOut, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
          { view: swapView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
        ],
      });
      tp.setPipeline(taaCompPipe); tp.setBindGroup(0, bg.taa[r._taaIndex]); tp.draw(3); tp.end();
      calls++; composited = true;
    } else {
      calls += r._fullscreen(enc, histOut, 'taa', bg.taa[r._taaIndex]);
    }
    r._taaIndex = to; r._taaReset = false; from = 1 + to;
  }
  if (!composited && smooth && e.bloomStrength > 0.001 && bg.bloomUp && bg.bloomDn?.[from]) {
    const pDn = pipes.use('bCsDn') ?? pipes.get('bCsDn');
    const pUp = pipes.use('bCsUp') ?? pipes.get('bCsUp');
    if (pDn && pUp && r._halves) {
      const bp = enc.beginComputePass();
      bp.setPipeline(pDn); bp.setBindGroup(0, bg.bloomDn[from]);
      bp.dispatchWorkgroups(Math.ceil(r._halves[0][0] / 16), Math.ceil(r._halves[0][1] / 16), 1);
      bp.setPipeline(pUp); bp.setBindGroup(0, bg.bloomUp);
      bp.dispatchWorkgroups(Math.ceil(r._halves[1][0] / 16), Math.ceil(r._halves[1][1] / 16), 1);
      bp.end();
      calls += 2;
    }
  }
  if (!composited && opts.targetTexture !== null) {
    const target = opts.targetTexture ?? r.context.getCurrentTexture(), isTexture = typeof target.createView === 'function';
    const format = opts.targetTexture ? (isTexture ? target.format : opts.targetFormat) : undefined;
    const tw = isTexture && target.width > 0 ? target.width : width, th = isTexture && target.height > 0 ? target.height : height;
    const targetView = isTexture ? target.createView((target.mipLevelCount ?? target._mipLevelCount ?? 1) > 1 ? { baseMipLevel: 0, mipLevelCount: 1 } : undefined) : target;
    calls += r._fullscreen(enc, targetView, pipes.composite(format), bg.comp[from], opts.clear === false ? 'load' : 'clear', viewport, tw, th);
  }
  return { calls, triangles };
}
