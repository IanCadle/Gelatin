// @gelatin/engine/gpu/renderer-ops — Lazy-loaded async GPU operations (picking, scatter readback, GPU benchmark, exponential-backoff TDR recovery, ocean/HDRI setup, G3 staged pass execution, G4 zero-copy GPU RTT)
import { applyCameraRoll, applyExtractedHdriSun, clamp, computeBounds, ENV_MODES, hasExplicitSun, mat4, vec3, warnOnce } from '../core/index.mjs';
import { R1_FEATURES, buildGpuDeviceDesc } from '../core/names.mjs';
import { extractReversedZFrustumPlanes } from './frustum.mjs';
import { MAX_SUN_CASCADES, shadowSphere, sunAreas, sunMatrix, sunShadowBias } from './sun-shadow.mjs';
import { traitBits, traitConstants, filterStageConstants, rememberShaderCode, clipShadowPipe, hasFieldVertex } from './pbr-include.mjs';
import { hasLightExt, MAX_LOCAL_SHADOWS, MAX_UNIFORM_LIGHTS, packLights } from './light-pack.mjs';
import { bindPipelineGroups23, hasCustomRenderState, SHADOW_DEPTH_STENCIL } from './pipelines.mjs';
import {
  CLUSTER_COUNT, CLUSTER_MAX_LIGHTS, CLUSTER_PICK_MASK_OFFSET, CLUSTER_TOTAL_GRID_ENTRIES, FRAME_UNIFORM_BYTES, MAX_CLUSTER_LIGHTS,
} from './shaders-core.mjs';
import { bakeReflectionProbesOp, runMrtRtt, runRenderToCubemapOp } from './cubemap-probes.mjs';

const DEFAULT_BACKOFF_MS = [200, 600, 1500];
const DEFAULT_SUN_BIAS = /* @__PURE__ */ Object.freeze({ normalBias: 0.001, depthBias: 1 / 65535 });
const DEFAULT_SUN_BIAS_FAR = /* @__PURE__ */ Object.freeze({ normalBias: 0.0015, depthBias: 1.5 / 65535 });
const HALTON_X = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625, 0.3125, 0.8125, 0.1875, 0.6875, 0.4375, 0.9375, 0.03125];
const HALTON_Y = [0.333333, 0.666667, 0.111111, 0.444444, 0.777778, 0.222222, 0.555556, 0.888889, 0.037037, 0.37037, 0.703704, 0.148148, 0.481481, 0.814815, 0.259259, 0.592593];

export const RTT_MIP_WGSL = `@group(0)@binding(0)var srcTex:texture_2d<f32>;@group(0)@binding(1)var srcSmp:sampler;
struct MOut{@builtin(position)pos:vec4f,@location(0)uv:vec2f};
@vertex fn vs_mip(@builtin(vertex_index)v:u32)->MOut{let p=vec2f(f32((v<<1u)&2u),f32(v&2u))*2.0-1.0;return MOut(vec4f(p,0.0,1.0),vec2f(p.x*0.5+0.5,0.5-p.y*0.5));}
@fragment fn fs_mip(i:MOut)->@location(0)vec4f{return textureSampleLevel(srcTex,srcSmp,i.uv,0.0);}`;

/** Plan frame-0 pipelines for `setScene()` (moved to lazy renderer-ops.mjs to keep `/gpu` boot bundle lean). */
export function planBootPipesOp(r, direct, lists, directPipeRe, directScatterRe, zpreMap, maxUniformLights) {
  const s = r._settings, e = s.environment, trimNeed = [direct ? 'skyDirect' : 'sky'], plainNeed = [];
  const customNeedsDepth = r._depthRequests > 0 || r._working('compute').some((c) => c.needsDepth) || r._working('render').some((c) => c.needsDepth);
  if (direct) {
    for (const it of lists.main) {
      if (/^p(O|C|D)(CW)?$/.test(it.pipe)) trimNeed.push(`${it.pipe}Direct`);
      else if (directPipeRe.test(it.pipe)) plainNeed.push(`${it.pipe}Direct`);
    }
    for (const sc of r._world.scatter) {
      if (directScatterRe.test(sc.pipe)) { trimNeed.push(`${sc.pipe}Direct`); plainNeed.push('cull'); }
    }
    if (s.msaa > 1 && customNeedsDepth) plainNeed.push('dRes');
  } else {
    const contactSun = Boolean(s.contactShadows && s.aov === 0 && e.sunIntensity > 1e-4);
    plainNeed.push('comp');
    if (s.msaa > 1 && (s.ssao || s.ssgi || s.ssr || s.taa || contactSun || customNeedsDepth || lists.water.length + lists.glass.length + lists.blend.length + (lists.wboit?.length ?? 0) > 0)) plainNeed.push('dRes');
    if (s.msaa > 1 && r._wantSurfaceGbuf?.()) plainNeed.push('gbufRes');
    if (s.msaa <= 1 && r._stencilActive && contactSun) plainNeed.push('dCopy1x');
    if (lists.wboit?.length > 0) plainNeed.push('wboitRes');
    if (s.ssao || s.ssgi) plainNeed.push(...(s.ssgi ? ['sGen', 'sBlr'] : ['sGenR8', 'sBlrR8']));
    if (s.ssr && !r._wantSsrVndf?.()) plainNeed.push('ssr', 'ssrBlr');
    if (s.taa) plainNeed.push('taa', 'taaComp');
    if (e.bloomStrength > 0.001) plainNeed.push('bCsDn', 'bCsUp');
    if (contactSun || s.lights.length > maxUniformLights || (s.msaa <= 1 && lists.main.length >= 24 && r._world.triangles >= 40000)) {
      const hasGlobalClip = (r._clipPlanes?.length ?? 0) > 0;
      for (const it of lists.main) {
        if (it.sk || (it.uniforms && !it.zPre) || it.back) continue;
        const look = it.r?.material?.look;
        if (look?.depthWrite === false || look?.depthTest === false || look?.polygonOffset || look?.hashedAlpha || look?.relief === 'pom' || look?.fieldGraph?.relief === 'pom') continue;
        const zk = it.zPre || zpreMap[it.pipe];
        if (!zk) continue;
        const clip = hasGlobalClip || Boolean(look?.clipPlanes?.length > 0 || (it.n > 1 && it.r?.group?.records?.some((rec) => rec.material?.look?.clipPlanes?.length > 0)));
        plainNeed.push(clip ? `${zk}Clip` : zk);
      }
    }
  }
  return { trimNeed, plainNeed };
}

/** Zero-GC numeric snapshot check + GPU cluster light/decal sort & scatter frustum cull dispatch. */
export function runScatterAndClusterOp(r, enc, eye, w, s, pipes, bg, maxUniformLights, clusterCount) {
  const d = r.device, svp = r._steadyViewProj;
  const sortLights = s.lights.length > maxUniformLights && pipes.use('cl');
  if (sortLights) {
    const ln = r._lcSnap;
    const lcChanged = !r._lcValid || r._frame === 0 || ln[0] !== r._lightsVersion || ln[1] !== s.lights.length
      || Math.abs(ln[2] - r._clusterZBias) > 1e-3 || Math.abs(ln[3] - r._clusterZFar) > 1e-2
      || Math.abs(ln[4] - svp[0]) > 1e-4 || Math.abs(ln[5] - svp[5]) > 1e-4
      || Math.abs(ln[6] - svp[12]) > 1e-3 || Math.abs(ln[7] - svp[13]) > 1e-3 || Math.abs(ln[8] - svp[14]) > 1e-3;
    if (lcChanged) {
      ln[0] = r._lightsVersion; ln[1] = s.lights.length; ln[2] = r._clusterZBias; ln[3] = r._clusterZFar;
      ln[4] = svp[0]; ln[5] = svp[5]; ln[6] = svp[12]; ln[7] = svp[13]; ln[8] = svp[14];
      r._lcValid = true;
      const p = enc.beginComputePass({ label: 'cluster-lights' }); p.setPipeline(sortLights); p.setBindGroup(0, bg.cl); p.dispatchWorkgroups(Math.ceil(clusterCount / 64), 1, 1); p.end();
    }
  }
  if (r._ext?.hasActiveDecals) {
    const dm = r._ext.state.decals;
    const dn = r._dcSnap;
    const dcVer = dm?.version ?? 0, dcCnt = dm?.count ?? 0;
    const dcChanged = Boolean(r._aside) || !r._dcValid || r._frame === 0 || dn[0] !== dcVer || dn[1] !== dcCnt
      || Math.abs(dn[2] - r._clusterZBias) > 1e-3 || Math.abs(dn[3] - r._clusterZFar) > 1e-2
      || Math.abs(dn[4] - svp[0]) > 1e-4 || Math.abs(dn[5] - svp[1]) > 1e-4 || Math.abs(dn[6] - svp[5]) > 1e-4
      || Math.abs(dn[7] - svp[10]) > 1e-4 || Math.abs(dn[8] - svp[12]) > 1e-3 || Math.abs(dn[9] - svp[13]) > 1e-3 || Math.abs(dn[10] - svp[14]) > 1e-3;
    if (dcChanged) {
      if (r._aside) {
        r._dcValid = false;
      } else {
        dn[0] = dcVer; dn[1] = dcCnt; dn[2] = r._clusterZBias; dn[3] = r._clusterZFar;
        dn[4] = svp[0]; dn[5] = svp[1]; dn[6] = svp[5]; dn[7] = svp[10]; dn[8] = svp[12]; dn[9] = svp[13]; dn[10] = svp[14];
        r._dcValid = true;
      }
      r._ext.encodeClusterDecals(enc, d, r._frameBuffer, r._clusterBuffer, r._clusterList, clusterCount);
    }
  }
  // A reflection often uses just one visibility layer. Indirect
  // commands for other colour layers are never read on this pass.
  // Preserve the ranges consumed by the dedicated shadow pass.
  const mask = r._activeLayerMask ?? 1;
  const needsCull = (sc) => !sc.hidden && (sc.castShadow || ((sc.layerMask ?? 1) & mask) !== 0);
  const hasScatter = w.scatter.some(needsCull);
  if (!hasScatter) return;
  const cull = pipes.use('cull'), sn = r._scSnap;
  const scChanged = !r._scValid || r._scMask !== mask || sn[0] !== w.scatterVersion || sn[1] !== w.scatter.length
    || Math.abs(sn[2] - svp[0]) > 1e-4 || Math.abs(sn[3] - svp[1]) > 1e-4 || Math.abs(sn[4] - svp[2]) > 1e-4
    || Math.abs(sn[5] - svp[5]) > 1e-4 || Math.abs(sn[6] - svp[6]) > 1e-4 || Math.abs(sn[7] - svp[9]) > 1e-4
    || Math.abs(sn[8] - svp[10]) > 1e-4 || Math.abs(sn[9] - svp[12]) > 1e-3 || Math.abs(sn[10] - svp[13]) > 1e-3
    || Math.abs(sn[11] - svp[14]) > 1e-3 || Math.abs(sn[12] - eye[0]) > 1e-3 || Math.abs(sn[13] - eye[1]) > 1e-3 || Math.abs(sn[14] - eye[2]) > 1e-3;
  if (!cull || scChanged) {
    const atlas = w.scatterCullAtlas;
    for (const c of w.scatter) {
      if (c.hidden) continue;
      const f = c.cullF ?? r._cullF, i = c.cullI ?? r._cullI;
      f.set(r._frustum, 0);
      // Indirect draw arguments are already in drawReset. Reuse the spare CU lanes for instance LOD.
      i[24] = c.count; f[25] = c.minDistance ?? 0; i[26] = c.rangeFromOrigin ? 1 : 0; i[27] = 0;
      f[28] = eye[0]; f[29] = eye[1]; f[30] = eye[2]; f[31] = c.maxDistance;
      f[32] = c.mesh.bounds.center[0]; f[33] = c.mesh.bounds.center[1]; f[34] = c.mesh.bounds.center[2]; f[35] = c.mesh.bounds.radius;
      if (!atlas) {
        d.queue.writeBuffer(c.cull, 0, r._cullData);
        r._uploadBytesFrame += r._cullData.byteLength;
      }
      enc.copyBufferToBuffer(c.drawReset, 0, c.draw, 0, 20);
    }
    if (atlas) {
      d.queue.writeBuffer(atlas.buffer, 0, atlas.data);
      r._uploadBytesFrame += atlas.data.byteLength;
    }
    if (cull) {
      const p = enc.beginComputePass({ label: 'scatter-cull' }); p.setPipeline(cull);
      for (const c of w.scatter) if (needsCull(c)) { p.setBindGroup(0, c.cullGroup); p.dispatchWorkgroups(Math.ceil(c.count / 64), 1, 1); }
      p.end();
      r._scMask = mask; sn[0] = w.scatterVersion; sn[1] = w.scatter.length;
      sn[2] = svp[0]; sn[3] = svp[1]; sn[4] = svp[2]; sn[5] = svp[5]; sn[6] = svp[6]; sn[7] = svp[9]; sn[8] = svp[10];
      sn[9] = svp[12]; sn[10] = svp[13]; sn[11] = svp[14]; sn[12] = eye[0]; sn[13] = eye[1]; sn[14] = eye[2];
      r._scValid = true;
    }
  }
}

/** Optional direct-path post-opaque tail: Pass-2 Hi-Z rescue, VisBuffer providers, MSAA depth resolve, postOpaque computes, world depth. */
export function finishDirectPathOp(r, { enc, ctx, swapView, activeVis, visCtx, wantCullPass2, keepDepth, hasDirectPostOpq, worldDepth, msaa, viewport, drawCulledMain }) {
  const rt = r._rt, bg = r._bg, pipes = r._pipes;
  let calls = 0;
  const p2Depth = rt.dDepthV ?? rt.dv;
  if (wantCullPass2 && p2Depth) {
    r._culler.dispatchPass2(enc, r._steadyViewProj, p2Depth, r.width, r.height, r._fF[55]);
    const p2 = enc.beginRenderPass({
      label: 'direct-opaque-pass2',
      colorAttachments: [{ view: swapView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: {
        view: rt.dv, depthLoadOp: 'load', depthStoreOp: keepDepth ? 'store' : 'discard',
        ...(r._stencilActive ? { stencilLoadOp: 'load', stencilStoreOp: hasDirectPostOpq ? 'store' : 'discard' } : null),
      },
    });
    p2.setBindGroup(0, bg.mainScene);
    calls += drawCulledMain(p2, true, true, true);
    p2.end();
  }
  for (const vp of activeVis) {
    (vp.rasterPass ?? vp.renderVisBuffer)?.(enc, visCtx);
    (vp.resolvePass ?? vp.resolveShading)?.(enc, visCtx);
    calls++;
  }
  let depthResolved = !msaa;
  if ((r._depthRequests > 0 || worldDepth || hasDirectPostOpq) && msaa && rt.odv && bg.dRes) {
    const drPipe = pipes.use('dRes') ?? (pipes.described.dRes ? pipes.get('dRes') : null);
    if (drPipe) {
      const dp = enc.beginRenderPass({ label: 'direct-depth-resolve', colorAttachments: [], depthStencilAttachment: { view: rt.odv, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      dp.setPipeline(drPipe); dp.setBindGroup(0, bg.dRes); dp.draw(3); calls++;
      dp.end();
      depthResolved = true;
    } else {
      pipes.start(['dRes']);
    }
  }
  if (hasDirectPostOpq) calls += runStageComputes(r, enc, 'postOpaque', ctx);
  if (worldDepth && depthResolved) r._worldPasses.encodePostDepth(enc, ctx, msaa ? rt.odv : rt.dv);
  if (!r._aside && keepDepth && (activeVis.length > 0 || depthResolved)) {
    r._hasDepth = !viewport;
    if (!viewport) { r._lastDepthW = r.width; r._lastDepthH = r.height; }
  }
  return calls;
}

/** True when bounding sphere `(cx, cy, cz, r)` lies strictly outside any of the 6 inward frustum planes. */
export function sphereOutsideFrustum(planes, cx, cy, cz, r) {
  for (let p = 0; p < 24; p += 4) {
    if (planes[p] * cx + planes[p + 1] * cy + planes[p + 2] * cz + planes[p + 3] < -r) return true;
  }
  return false;
}

/** True when a scatter layer's world AABB sphere intersects the 6 RTE-space frustum planes. */
export function scatterInFrustumOp(s, planes, ox, oy, oz) {
  if (!planes || !s?.low || !s?.high) return true;
  const cx = (s.low[0] + s.high[0]) * 0.5 - ox;
  const cy = (s.low[1] + s.high[1]) * 0.5 - oy;
  const cz = (s.low[2] + s.high[2]) * 0.5 - oz;
  const rad = Math.hypot(s.high[0] - s.low[0], s.high[1] - s.low[1], s.high[2] - s.low[2]) * 0.5 + (s.mesh?.bounds?.radius ?? 0) * Math.max(s.size || 1, 1);
  return !sphereOutsideFrustum(planes, cx, cy, cz, rad);
}

function itemInShadowFrustum(it, planes, ox, oy, oz, hasDirtyPos, instF32, shadowVer) {
  const r0 = it.r;
  if (!r0) return true;
  if (it.n <= 1) {
    let cx, cy, cz;
    if (hasDirtyPos && r0.slot >= 0) {
      const off = r0.slot * 16;
      cx = instF32[off + 3] + (r0._lc0 || 0);
      cy = instF32[off + 7] + (r0._lc1 || 0);
      cz = instF32[off + 11] + (r0._lc2 || 0);
    } else {
      const c = r0.center;
      cx = c[0] - ox; cy = c[1] - oy; cz = c[2] - oz;
    }
    return !sphereOutsideFrustum(planes, cx, cy, cz, r0.radius || 0.05);
  }
  const g = r0.group, recs = g?.records;
  if (!recs?.length) return true;
  if (recs.length <= 32) {
    for (let i = 0; i < recs.length; i++) {
      const rec = recs[i];
      if (!rec.visible) continue;
      let cx, cy, cz;
      if (hasDirtyPos && rec.slot >= 0) {
        const off = rec.slot * 16;
        cx = instF32[off + 3] + (rec._lc0 || 0);
        cy = instF32[off + 7] + (rec._lc1 || 0);
        cz = instF32[off + 11] + (rec._lc2 || 0);
      } else {
        const c = rec.center;
        cx = c[0] - ox; cy = c[1] - oy; cz = c[2] - oz;
      }
      if (!sphereOutsideFrustum(planes, cx, cy, cz, rec.radius || 0.05)) return true;
    }
    return false;
  }
  if (hasDirtyPos) return true;
  let sp = g._shSphere;
  if (!sp || sp.ver !== shadowVer) {
    let lo0 = Infinity, lo1 = Infinity, lo2 = Infinity, hi0 = -Infinity, hi1 = -Infinity, hi2 = -Infinity;
    for (let i = 0; i < recs.length; i++) {
      const rec = recs[i];
      if (!rec.visible) continue;
      const c = rec.center, q = rec.radius || 0.05;
      if (c[0] - q < lo0) lo0 = c[0] - q; if (c[0] + q > hi0) hi0 = c[0] + q;
      if (c[1] - q < lo1) lo1 = c[1] - q; if (c[1] + q > hi1) hi1 = c[1] + q;
      if (c[2] - q < lo2) lo2 = c[2] - q; if (c[2] + q > hi2) hi2 = c[2] + q;
    }
    if (!(lo0 <= hi0)) return false;
    sp = g._shSphere = {
      ver: shadowVer,
      cx: (lo0 + hi0) * 0.5, cy: (lo1 + hi1) * 0.5, cz: (lo2 + hi2) * 0.5,
      r: Math.max(0.05, Math.hypot(hi0 - lo0, hi1 - lo1, hi2 - lo2) * 0.5),
    };
  }
  return !sphereOutsideFrustum(planes, sp.cx - ox, sp.cy - oy, sp.cz - oz, sp.r);
}

/** Frustum-cull & optional layerMask-filter shadow caster items into pre-allocated `out` array (`P1-2`, `20.02`, Wave 6 B2). */
export function filterShadowItemsOp(r, items, planes, out, layerMask = 0xffffffff) {
  out.length = 0;
  if (!items?.length) return { allVisible: true, culled: 0, hasDynamic: false };
  const w = r._world, ox = r._rteActive ? r._rteOrigin[0] : 0, oy = r._rteActive ? r._rteOrigin[1] : 0, oz = r._rteActive ? r._rteOrigin[2] : 0;
  const hasDirtyPos = Boolean(w?._dirtyPosPlans?.size), instF32 = w?.instances?.f32, shVer = w?.shadowVersion ?? 0;
  const checkLayer = layerMask !== 0xffffffff && Boolean(w?.hasCustomLayers || layerMask !== 1);
  let hasDynamic = false;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    if (!it.n) continue;
    if (checkLayer && (((it.layerMask ?? 1) & layerMask) === 0)) continue;
    if (!planes || itemInShadowFrustum(it, planes, ox, oy, oz, hasDirtyPos, instF32, shVer)) {
      out.push(it);
      if (it.hasWind || it.hasDynamicVtx) hasDynamic = true;
    }
  }
  return { allVisible: out.length === items.length, culled: items.length - out.length, hasDynamic };
}

/** Per-face/spot frustum culling, layerMask filtering & static local shadow map caching (`P1-2`, `20.02`, `20.04`, Wave 6 B2). */
export function renderLocalShadowsOp(r, enc, ctx) {
  const count = r._localShadows | 0;
  const cache = r._localShadowCache;
  if (count <= 0 || !r._localShadowSlices) {
    for (let i = 0; i < cache.length; i++) if (cache[i]) cache[i].valid = false;
    r._localShadowInvalid = true;
    return 0;
  }
  const w = r._world, lists = w.lists, pipes = r._pipes, mats = r._lightMatrices;
  const ox = r._rteActive ? r._rteOrigin[0] : 0, oy = r._rteActive ? r._rteOrigin[1] : 0, oz = r._rteActive ? r._rteOrigin[2] : 0;
  const shVer = w.shadowVersion;
  // A change to a wind material does not bump shadowVersion. Check the
  // potentially moving layers once, before any per-light frustum work.
  const hasDeformer = r._working('compute').some((c) => c.deformsShadowCasters);
  let windMask = 0;
  for (const it of lists.shadow) if (it.n && (it.hasWind || it.hasDynamicVtx)) windMask |= it.layerMask ?? 1;
  for (const sc of w.scatter) {
    if (!sc.hidden && sc.castShadow && (sc.material?.look?.wind > 0.001 || sc.hasDynamicVtx)) windMask |= sc.obj?.shadowLayerMask ?? sc.layerMask ?? 1;
  }
  let calls = 0, allLocalReady = true;
  for (let k = 0; k < count; k++) {
    let entry = cache[k];
    if (!entry) entry = cache[k] = { mat: new Float32Array(16), planes: new Float32Array(24), shadowVer: -1, layerMask: 1, valid: false };
    const off = k * 16;
    const sliceMask = (r._localShadowMasks?.[k] ?? 1) >>> 0;
    let matChanged = !entry.valid || entry.layerMask !== sliceMask;
    for (let i = 0; !matChanged && i < 16; i++) {
      if (Math.abs(mats[off + i] - entry.mat[i]) > 1e-6) { matChanged = true; break; }
    }
    const cached = entry.valid && !matChanged && !r._localShadowInvalid && !entry.dynamic && !hasDeformer
      && (entry.shadowVer === shVer || w.unchangedCasterLayers?.(entry.shadowVer, sliceMask));
    if (cached && !(windMask & sliceMask)) {
      r._shadowStats.localCacheHits++;
      continue;
    }
    if (matChanged) {
      for (let i = 0; i < 16; i++) entry.mat[i] = mats[off + i];
      entry.layerMask = sliceMask;
      extractReversedZFrustumPlanes(entry.mat, entry.planes);
    }
    const { culled, hasDynamic: itemDyn } = filterShadowItemsOp(r, lists.shadow, entry.planes, r._shVisTmp, sliceMask);
    let hasDynamic = itemDyn || hasDeformer;
    if (!hasDynamic && w.scatter.length) {
      for (let i = 0; i < w.scatter.length; i++) {
        const sc = w.scatter[i];
        if (!sc.hidden && sc.castShadow && ((sc.obj?.shadowLayerMask ?? sc.layerMask ?? 1) & sliceMask) && (sc.material?.look?.wind > 0.001 || sc.hasDynamicVtx) && scatterInFrustumOp(sc, entry.planes, ox, oy, oz)) {
          hasDynamic = true; break;
        }
      }
    }
    if (cached && !hasDynamic) {
      r._shadowStats.localCacheHits++;
      continue;
    }
    calls += r._drawShadow(enc, MAX_SUN_CASCADES + k, r._localShadowSlices[k], ctx, entry.planes, r._shVisTmp, sliceMask);
    r._shadowStats.localDraws++;
    r._shadowStats.localCulled += culled;
    const allReady = r._shVisTmp.every((it) => Boolean((r._preSkinActive && it.sk && r._preSkin?.outCur) || pipes.use(r.hasClipPlanes ? clipShadowPipe(it.pipe) : it.pipe)))
      && w.scatter.every((sc) => sc.hidden || !sc.shadow || Boolean(pipes.use(r.hasClipPlanes ? clipShadowPipe(sc.shadow) : sc.shadow)));
    if (allReady && (!r._aside || r._shareRttShadows)) {
      entry.valid = true;
      entry.shadowVer = shVer;
      entry.dynamic = hasDynamic;
    } else {
      entry.valid = false;
      allLocalReady = false;
    }
  }
  for (let k = count; k < cache.length; k++) if (cache[k]) cache[k].valid = false;
  if (allLocalReady && (!r._aside || r._shareRttShadows)) r._localShadowInvalid = false;
  return calls;
}

/** Update sun shadow cascade matrices, dirty latch, and static/fixed-bounds freeze state. */
export function updateSunShadows(r, e, sun, eyeRel, targetRel, useRte, ox, oy, oz) {
  const mats = r._sunMatrices;
  const lastMats = r._lastSunMats ?? [r._lastSunMat0, r._lastSunMat1];
  const sunCascades = r._settings?.sunCascades ?? 2;
  const sunMoved = Math.abs(sun[0] - r._lastSunDir[0]) > 1e-6 || Math.abs(sun[1] - r._lastSunDir[1]) > 1e-6 || Math.abs(sun[2] - r._lastSunDir[2]) > 1e-6;
  const cfgChanged = r._lastShadowBounds !== e.shadowBounds || r._lastShadowRange !== e.shadowRange || r._lastSunCascades !== sunCascades;
  const windSpd = e.windSpeed ?? 0;
  const hasWindCasters = windSpd > 0.001 && (
    (r._world?.lists?.shadow?.some((it) => it.n > 0 && (it.hasWind || (it.r?.material?.look?.wind ?? 0) > 0.001)) ?? false)
    || (r._world?.scatter?.some((sc) => !sc.hidden && sc.castShadow && (sc.material?.look?.wind ?? 0) > 0.001) ?? false)
  );
  const hasDynVtxCasters = (r._world?.lists?.shadow?.some((it) => it.n > 0 && it.hasDynamicVtx) ?? false)
    || (r._world?.scatter?.some((sc) => !sc.hidden && sc.castShadow && sc.hasDynamicVtx) ?? false);
  const timeMoved = Math.abs((r._time ?? 0) - (r._lastShadowTime ?? -1e9)) > 1e-4;
  const windMoved = (hasWindCasters && (timeMoved || Math.abs(windSpd - (r._lastShadowWind ?? -1)) > 1e-4))
    || (hasDynVtxCasters && timeMoved);
  const cachedRet = () => {
    for (let k = 0; k < mats.length && k < lastMats.length; k++) mats[k].set(lastMats[k]);
    return {
      singleCascade: r._activeSunCascades === 1, activeCascades: r._activeSunCascades || 1,
      sharpRadius: r._lastSharpR || 1, sharpAhead: r._lastSharpA || 1, wideRadius: r._lastWideR || 1,
      splits: r._lastSunSplits ?? [1e9, 1e9, 1e9], fades: r._lastSunFades ?? [1, 1, 1],
      biases: r._lastSunBiases ?? [r._lastSharpBias ?? DEFAULT_SUN_BIAS, r._lastWideBias ?? DEFAULT_SUN_BIAS_FAR],
      sharpBias: r._lastSharpBias ?? DEFAULT_SUN_BIAS, wideBias: r._lastWideBias ?? DEFAULT_SUN_BIAS_FAR, sunDirty: false,
    };
  };
  // A fixed light-space projection can reuse its last depth map briefly
  // while casters move. New lighting, origin changes and manual invalidation
  // still take effect on the very next frame.
  const reuseMs = Math.min(100, Math.max(0, Number(r.opts?.shadowRefreshMs) || 0));
  const dt = (r._time - r._lastShadowTime) * 1000;
  if (reuseMs > 0 && e.shadowBounds && !cfgChanged && !sunMoved && !r._rteShifted &&
      !r._sunShadowInvalid && r._staticSunCount > 0 && r._lastShadowSize === r._shadowSize &&
      dt >= 0 && dt < reuseMs && !r._working('compute').some((c) => c.deformsShadowCasters)) {
    return cachedRet();
  }
  if (r._aside && !cfgChanged && !r._rteShifted && r._staticSunCount > 0 && !r._sunShadowInvalid && !windMoved && r._lastShadowVer === r._world.shadowVersion && r._lastShadowSize === r._shadowSize && !sunMoved) {
    return cachedRet();
  }
  const hasDeformer = r._working('compute').some((c) => c.deformsShadowCasters);
  if (e.shadowAutoUpdate === false && !e.shadowBounds && !cfgChanged && r._staticSunCount > 0 && !r._sunShadowInvalid && !hasDeformer
    && r._lastShadowVer === r._world.shadowVersion && r._lastShadowSize === r._shadowSize && !sunMoved) {
    return cachedRet();
  }
  r._lastShadowBounds = e.shadowBounds; r._lastShadowRange = e.shadowRange; r._lastSunCascades = sunCascades;
  let areas;
  const fb = e.shadowBounds;
  if (fb) {
    const c = fb.center ? [fb.center[0] - ox, fb.center[1] - oy, fb.center[2] - oz] : [-ox, -oy, -oz];
    const hasBox = fb.left != null && fb.right != null && fb.bottom != null && fb.top != null;
    const rad = hasBox ? Math.max(Math.abs(fb.left), Math.abs(fb.right), Math.abs(fb.bottom), Math.abs(fb.top)) : Math.max(0.5, Number(fb.radius) || 40);
    const back = fb.back ?? fb.distance ?? Math.max(rad * 2.5, 128);
    const sharp = {
      center: c, radius: rad, ahead: rad, back, near: fb.near ?? Math.max(0.05, back * 0.02), far: fb.far ?? back * 2.5,
      ...(hasBox ? { left: fb.left, right: fb.right, bottom: fb.bottom, top: fb.top } : null),
      singleCascade: fb.singleCascade !== false,
    };
    let wide = sharp;
    const land = fb.landscape;
    if (land?.radius > 0 && land.center && fb.focus?.[2] > 0) {
      const radius = land.radius, landBack = land.back ?? radius * 1.2;
      sharp.singleCascade = false;
      wide = {
        center: [land.center[0] - ox, land.center[1] - oy, land.center[2] - oz],
        radius, back: landBack, near: land.near ?? 0.5, far: land.far ?? 2 * landBack,
      };
    }
    areas = [sharp, wide];
  } else {
    const rawBox = r._world.shadowBox();
    const shiftedBox = useRte
      ? { lo: [rawBox.lo[0] - ox, rawBox.lo[1] - oy, rawBox.lo[2] - oz], hi: [rawBox.hi[0] - ox, rawBox.hi[1] - oy, rawBox.hi[2] - oz] }
      : rawBox;
    areas = sunAreas(shadowSphere(shiftedBox, r._shadowBounds.values()), eyeRel, targetRel, e.shadowRange, { isTbdr: r._isTbdr, cascades: sunCascades });
  }
  const sharp = areas[0], wide = areas[areas.length - 1];
  const singleCascade = Boolean(sharp.singleCascade);
  const activeCascades = singleCascade ? 1 : Math.min(areas.length, r._sunSlices?.length || sunCascades, mats.length);
  r._activeSunCascades = activeCascades;
  const sharpRadius = (r._lastSharpR = sharp.radius), sharpAhead = (r._lastSharpA = sharp.ahead), wideRadius = (r._lastWideR = wide.radius);
  const biases = areas.map((a, k) => sunShadowBias(a, r._shadowSize, k > 0));
  const sharpBias = (r._lastSharpBias = biases[0]);
  const wideBias = (r._lastWideBias = biases[biases.length - 1]);
  r._lastSunBiases = biases;
  const splits = [
    singleCascade ? 1e9 : (areas[0].split ?? (sharpAhead + sharpRadius * 0.85)),
    activeCascades > 2 ? areas[1].split : 1e9,
    activeCascades > 3 ? areas[2].split : 1e9,
  ];
  const fades = [
    singleCascade ? 1.0 : (areas[0].fade ?? (sharpRadius * 0.3)),
    activeCascades > 2 ? areas[1].fade : 1.0,
    activeCascades > 3 ? areas[2].fade : 1.0,
  ];
  r._lastSunSplits = splits; r._lastSunFades = fades;
  r._shadowArea = { center: [wide.center[0] + ox, wide.center[1] + oy, wide.center[2] + oz], radius: wide.radius };
  for (let k = 0; k < activeCascades; k++) {
    sunMatrix(areas[k], sun, r._shadowSize, mat4.ortho01, mats[k]);
    extractReversedZFrustumPlanes(mats[k], r._sunPlanes[k]);
    r._clipGrids?.[k]?.update(areas[k], sun, r._shadowSize);
  }
  for (let k = activeCascades; k < mats.length; k++) {
    mats[k].set(mats[activeCascades - 1]);
    r._sunPlanes[k].set(r._sunPlanes[activeCascades - 1]);
  }
  // The two maps use different caster lists. Only the local map tracks live
  // edits and wind. Never retain a partial bake from a cold pipeline or
  // another view (including a clipped reflection capture).
  const landscape = !singleCascade && activeCascades === 2 && fb?.landscape;
  r._reuseLandscape = !!(landscape && landscape === r._bakedLandscape &&
    !sunMoved && !r._sunShadowInvalid && !r._rteShifted && r._lastShadowSize === r._shadowSize &&
    (!r._aside || r._shareRttShadows) && r._bakedLandscapeView === r._sunSlices?.[1] &&
    mats[1].every((v, i) => v === lastMats[1][i]));
  let changed = r._sunShadowInvalid || r._lastShadowVer !== r._world.shadowVersion || r._lastShadowSize !== r._shadowSize || sunMoved || (landscape && !r._reuseLandscape);
  if (!changed) {
    for (let k = 0; k < activeCascades && !changed; k++) {
      const m = mats[k], lm = lastMats[k];
      for (let i = 0; i < 16; i++) {
        if (Math.abs(m[i] - lm[i]) > 1e-6) { changed = true; break; }
      }
    }
  }
  const hasDynShadow = Boolean(hasDeformer || windMoved);
  const latch = (e.shadowAutoUpdate === false || Boolean(e.shadowBounds)) ? 1 : 8;
  const sunDirty = (changed || hasDynShadow) ? (r._staticSunCount = 0, true) : r._staticSunCount < latch;
  return { singleCascade, activeCascades, sharpRadius, sharpAhead, wideRadius, splits, fades, biases, sharpBias, wideBias, sunDirty };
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
    stencilView: r._stencilActive ? (rt.dStencilV ?? null) : null,
    ssssDiffuseView: rt.ssssDiffv ?? null,
    motionTexture: rt.mv ?? null, motionView,
    normalTexture: rt.n ?? null, normalView,
    gbufAlbedoMetalTexture: rt.gb0 ?? null, gbufAlbedoMetalView: rt.gb0v ?? null,
    gbufNormalRoughTexture: rt.gb1 ?? null, gbufNormalRoughView: rt.gb1v ?? null,
    reactiveTexture: rt.rx ?? null, reactiveView: rt.rxv ?? null,
    frameUniformBuffer: r._frameBuffer ?? null,
    mainSceneBindGroupLayout: r._pipes?.layouts.mainScene ?? null,
    mainSceneBindGroup: r._bg.mainScene ?? null,
    prevViewProj: r._prevViewProj ?? r._steadyViewProj, viewProj: r._steadyViewProj,
    hasValidPrevDepth: r.hasValidPrevDepth(),
  };
}

export function rebuildForStateOp(r, kinds, { startStencilCopy = false } = {}) {
  if (!r.device || r.deviceLost || r.disposed) return;
  const w = r.width, h = r.height;
  const hadH = Boolean(r._rt.h), hadTransDepth = Boolean(r._rt.td);
  const lists = r._world?.lists;
  const hadSeeThrough = Boolean(lists && (lists.water.length + lists.glass.length + lists.blend.length + (lists.wboit?.length ?? 0) + (lists.overlay?.length ?? 0) > 0));
  const savedMirrors = r._planarMirrors, savedCookies = r._lightCookies, savedCookiesMod = r._lightCookiesMod;
  if (savedMirrors) r._cacheRegistry.delete(savedMirrors);
  if (savedCookies) r._cacheRegistry.delete(savedCookies);
  r._destroyCaches();
  r._planarMirrors = savedMirrors; r._lightCookies = savedCookies; r._lightCookiesMod = savedCookiesMod;
  r._pipes = r._makePipes(r._pipes?.layouts ?? null);
  r._syncGbufState?.();
  if (startStencilCopy && r._stencilActive) r._pipes.start(['dCopy1x', 'dCopyToTd']);
  r._freeTargets(); r.width = r.height = 0; r.resize(w, h);
  if (hadH || hadSeeThrough || hadTransDepth) r._ensureOptionalTargets(hadH, hadSeeThrough, hadTransDepth);
  if (r._world) {
    r._world.layouts = r._pipes.layouts; r._pipes.traits = r._world.traits;
    r._pipes.simpleFlags = r._computeSimpleFlags(r._world); r._world.regroup();
    for (const s of r._world.scatter) if (s.material?.look?.fieldGraph?.wgsl) r._world.dressScatter(s);
  }
  for (const kind of kinds) {
    for (const { desc } of [...r._passes[kind].values()]) {
      if (desc.id !== '__g4_planet_atmo_sky__') r._addPass(kind, desc);
    }
  }
  initTimestampProfilerOp(r);
  const gen = (r._rebuildGen = (r._rebuildGen | 0) + 1);
  const replay = replayLiveState(r, { sameDevice: true });
  const job = replay.then(async () => {
    if (r.disposed || r.deviceLost || r._rebuildGen !== gen) return;
    if (r._world && r._pipes) {
      r._world.traits = r._computeSceneTraits(r._world);
      r._pipes.traits = r._world.traits;
      r._pipes.simpleFlags = r._computeSimpleFlags(r._world);
      await r._sync();
      if (r.disposed || r.deviceLost || r._rebuildGen !== gen) return;
    }
    r._ensureOptionalTargets(hadH || r._wantHdr(), hadSeeThrough, hadTransDepth);
    r._writePost(); r._bind();
    if (r._world && r._pipes) {
      const active = r._activeTrimPipes();
      if (active.length) await r._pipes.ensureTrimmed(active, r._world.traits);
      if (r._wantHdr()) {
        const hdrTrim = r._activeTrimPipes(true);
        if (hdrTrim.length) await r._pipes.ensureTrimmed(hdrTrim, r._world.traits);
      }
    }
    r.opts.onNeedsFrame?.();
  }).catch((e) => {
    if (!r.disposed && !r.deviceLost) r._reportWarning('rebuild-replay-failed', e?.message ?? String(e), e);
  }).finally(() => {
    if (r._rebuildReady === job) r._rebuildReady = null;
  });
  r._rebuildReady = job;
}

export function rebuildForMsaaOp(r, nextMsaa, kinds) {
  if (r._settings.msaa === nextMsaa) return;
  r._settings.msaa = nextMsaa;
  rebuildForStateOp(r, kinds);
}

export function rebuildForStencilOp(r, kinds) {
  rebuildForStateOp(r, kinds, { startStencilCopy: true });
}

/** Public runtime MSAA switcher (`1 | 4`); disables incompatible TAA when switching to 4x and rebuilds pipelines & custom passes. */
export function setMsaaCountOp(r, count, kinds) {
  const next = Number(count) >= 2 ? 4 : 1;
  if (count !== 1 && count !== 4) warnOnce(`setMsaaCount: expected 1 or 4, got ${count}; using ${next}.`);
  if (next > 1 && r._settings.taa) {
    r._settings.taa = false;
    if (r._world) r._world.motionActive = r._motionRequests > 0;
  }
  rebuildForMsaaOp(r, next, kinds);
  return r._settings.msaa;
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
    preSkinOutBuf: r._preSkin?.outCur ?? null,
    preSkinPrevBuf: r._preSkin?.outPrev ?? null,
    getPreSkinSlot: (id) => r._preSkin?.getSlot?.(id) ?? null,
    preSkinOut: r._preSkin?.outDesc ?? null,
    invalidateShadows: () => {
      if (r._world) r._world.shadowVersion++;
      r._sunShadowDirty = true;
      r.invalidateSunShadow?.();
    },
  };
  if (extra) Object.assign(out, extra);
  return out;
}

const STAGE_TS_SLOT = {
  preShadow: 'customPreShadow',
  preOpaque: 'customPreOpaque',
  postOpaque: 'customPostOpaque',
  postProcess: 'customPostProcess',
};

/** Execute all active compute passes registered for `stage` (`'preShadow' | 'preOpaque' | 'postOpaque' | 'postProcess'`). */
export function runStageComputes(r, enc, stage, baseCtx) {
  const computes = r._working('compute');
  if (!computes.length) return 0;
  const slotName = STAGE_TS_SLOT[stage] ?? null;
  let count = 0;
  for (const c of computes) {
    if (r._aside && !c.runInRtt) continue;
    if ((c.stage ?? 'preShadow') !== stage) continue;
    const own = makePassCtx(r, baseCtx, {
      resources: c.resources, pipeline: c.pipeline,
      acquireTimestampWrites: () => (slotName && r._tsProf ? (r._tsProf.passWrites(slotName)?.timestampWrites ?? null) : null),
      acquireTimestampSlot: () => (slotName && r._tsProf ? r._tsProf.acquireSlot(slotName) : null),
    });
    c.beforeDispatch?.(own);
    if (c.shouldDispatch && !c.shouldDispatch(own)) continue;
    if (typeof c.execute === 'function') {
      c.execute(enc, own);
      count++;
      continue;
    }
    if (!c.pipeline) continue;
    const tsW = slotName ? r._tsWrites(slotName) : null;
    const p = enc.beginComputePass(tsW ? { label: `custom-compute-${c.id}`, ...tsW } : undefined);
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
export function runPostRenderPasses(r, enc, baseCtx, applyViewport = null) {
  const custom = r._working('render');
  if (!custom.length) return 0;
  const rt = r._rt, bg = r._bg, pipes = r._pipes;
  let calls = 0;
  for (const c of custom) {
    if (c.stage !== 'postProcess') continue;
    const own = makePassCtx(r, baseCtx, {
      pipeline: c.pipeline, resources: c.resources,
      acquireTimestampWrites: () => (r._tsProf ? (r._tsProf.passWrites('customPostProcess')?.timestampWrites ?? null) : null),
      acquireTimestampSlot: () => (r._tsProf ? r._tsProf.acquireSlot('customPostProcess') : null),
    });
    if (typeof c.execute === 'function') {
      c.execute(enc, own);
      calls++;
      continue;
    }
    if (!c.pipeline || !rt.hv) continue;
    const tsW = r._tsWrites('customPostProcess');
    let dsAtt;
    if (c.described?.depthStencil) {
      const stOn = Boolean(r._stencilActive);
      const msaa = r._settings.msaa > 1;
      const dView = !msaa ? rt.dv : (stOn ? (rt.tdv ?? rt.odv) : (rt.odv ?? rt.dv));
      if (dView) {
        dsAtt = {
          view: dView,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
          ...(stOn && dView !== rt.odv ? { stencilLoadOp: 'load', stencilStoreOp: 'store' } : null),
        };
      }
    }
    const p = enc.beginRenderPass({ ...(tsW ?? {}), colorAttachments: [{ view: rt.hv, loadOp: 'load', storeOp: 'store' }], ...(dsAtt ? { depthStencilAttachment: dsAtt } : null) });
    applyViewport?.(p);
    const pipe = c.desc?.traits ? pipes.trimmed(`pass ${c.serial}`, c.pipeline, c.describedFn ?? (() => c.described)) : c.pipeline;
    p.setPipeline(pipe);
    if (c.stencilRef != null && r._stencilActive) p.setStencilReference?.(c.stencilRef);
    if (c.includeMainSceneBindGroup) p.setBindGroup(0, bg.mainScene);
    else if (c.includeFrameBindGroup) p.setBindGroup(0, bg.frameOnly);
    c.draw?.(p, { ...own, pipeline: pipe, stencilReference: c.stencilRef ?? 0 });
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

/** Target-sized HDR draw rect clamped inside the renderer's canvas targets (`seen` reserved for Stage 2.1 sub-rect). */
export function partOf(r, [w, h], seen = null) {
  const W = clamp(Math.floor(w) || 1, 1, Math.max(1, r.width | 0));
  const H = clamp(Math.floor(h) || 1, 1, Math.max(1, r.height | 0));
  void seen;
  return { w: W, h: H, x: 0, y: 0, sw: W, sh: H, out: null };
}

// Two mirrors at different scales can alternate every frame. Keep their
// cleared depth attachments hot, with at most 32 MiB held in the spare slot.
function rttDepthView(r, width, height) {
  const entries = r._rttDepths;
  const active = entries[0], spare = entries[1];
  if (active?.texture.width === width && active.texture.height === height) return active.view;
  const hit = spare?.texture.width === width && spare.texture.height === height;
  if (active && active.texture.width * active.texture.height > 8 * 1024 * 1024) {
    active.texture.destroy();
    if (hit) entries.length = 1;
  } else if (active) {
    if (spare && !hit) spare.texture.destroy();
    entries[1] = active;
  }
  if (hit) entries[0] = spare;
  else {
    const texture = r._texture(width, height, 'depth32float', GPUTextureUsage.RENDER_ATTACHMENT, 1);
    entries[0] = { texture, view: texture.createView() };
  }
  return entries[0].view;
}

/** Synchronous 1x direct/linear render straight into an offscreen renderToTexture target. */
export function drawToRtt(r, enc, to, lists, opts, clearValue, opaqueHdr = false) {
  const depthView = rttDepthView(r, to.width, to.height);
  let calls = 0;
  const mask = (opts?.layerMask ?? r._activeLayerMask ?? 1) >>> 0;
  const solid = enc.beginRenderPass({
    label: opaqueHdr ? 'rtt-opaque-hdr' : 'rtt-direct',
    colorAttachments: [{ view: to.createView({ baseMipLevel: 0, mipLevelCount: 1 }), clearValue, loadOp: opts.clear === false ? 'load' : 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: depthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  });
  solid.setViewport?.(0, 0, to.width, to.height, 0, 1);
  solid.setScissorRect?.(0, 0, to.width, to.height);
  solid.setBindGroup(0, r._bg.mainScene);
  if (opaqueHdr) {
    // The target matches the ordinary 1x HDR pipelines. Keep their full
    // materials and field bindings, and use an isolated depth attachment.
    const prevGb = Boolean(r._pipes?._gbufActive);
    if (prevGb) r._pipes._gbufActive = false;
    try {
      calls += r._draw(solid, lists.main, false, null, false, { layerMask: mask });
      solid.setBindGroup(0, r._bg.mainScene);
      calls += r._drawScatter(solid, (sc) => ((sc.layerMask ?? 1) & mask) ? sc.pipe : null, (sc, p) => {
        if (!bindPipelineGroups23(solid, r._pipes, p, sc.uniformGroup, r._bg.empty, (l) => r._getGroup3ForLayout(l, sc.receiveSkyMap === false ? { scatterSky: false } : null))) return false;
        solid.setBindGroup(1, sc.drawGroup);
        solid.drawIndexedIndirect(sc.draw, 0);
      });
      const skyP = r._pipes.use('sky');
      if (skyP) { solid.setPipeline(skyP); solid.setBindGroup(0, r._bg.sky); solid.draw(3); calls++; }
    } finally {
      if (prevGb) r._pipes._gbufActive = true;
    }
  } else {
    calls += r._draw(solid, lists.main, false, to.format, false, { layerMask: mask });
    if (r._world.scatter.length) {
      const ex = r._asideExclude;
      solid.setBindGroup(0, r._bg.mainScene);
      let scCalls = 0, curIdxFmt = null;
      for (const sc of r._world.scatter) {
        if (sc.hidden || (ex && ex.has(sc.id)) || (sc.layerMask != null && ((sc.layerMask & mask) === 0))) continue;
        const p = sc.pipe && r._pipes.rtt(sc.pipe, to.format);
        if (!p || !bindPipelineGroups23(solid, r._pipes, p, sc.uniformGroup, r._bg.empty, (l) => r._getGroup3ForLayout(l, sc.receiveSkyMap === false ? { scatterSky: false } : null))) continue;
        if (!scCalls) { solid.setVertexBuffer(0, r._world.vertexBuffer); solid.setVertexBuffer(1, r._world.extraBuffer); }
        const idxFmt = sc.mesh.indexFormat ?? 'uint32';
        if (idxFmt !== curIdxFmt) { curIdxFmt = idxFmt; solid.setIndexBuffer(idxFmt === 'uint16' ? r._world.indexBuffer16 : r._world.indexBuffer, idxFmt); }
        solid.setPipeline(p);
        solid.setBindGroup(1, sc.drawGroup);
        solid.drawIndexedIndirect(sc.draw, 0);
        scCalls++;
      }
      calls += scCalls;
    }
    const skyP = r._pipes.rtt('sky', to.format);
    if (skyP) { solid.setPipeline(skyP); solid.setBindGroup(0, r._bg.sky); solid.draw(3); calls++; }
  }
  solid.end();
  return calls;
}

/** G4/W5 zero-copy GPU renderToTexture with single-target rgba8unorm/rgba16float, mipmaps, oblique clipPlane, excludeIds, AND multi-attachment MRT `colorAttachments[]`. */
export function runRtt(r, camera, time, opts = {}, homeOf) {
  if (!r.initialized || r.disposed || r.deviceLost) return null;
  const { width = 512, height = 512, texture = null, format = 'rgba8unorm', mipmaps = false, clipPlane = null, clipPlanes = null, excludeIds = null, gpuTexture = false, colorAttachments = null, layerMask = null } = opts ?? {};
  const d = r.device, maxDim = d.limits?.maxTextureDimension2D ?? 8192;
  const size = [clamp(Math.round(width) || 1, 1, maxDim), clamp(Math.round(height) || 1, 1, maxDim)];

  // Optional oblique clipPlane projection (Lengyel Reversed-Z) without mutating caller's camera object.
  let renderCam = layerMask != null ? { ...camera, layerMask: layerMask >>> 0 } : camera;
  if (clipPlane && clipPlane.length >= 4) {
    const eye = camera.pos ?? camera.position ?? camera.eye ?? [0, 3, 10];
    const target = camera.target ?? camera.lookAt ?? [0, 0, 0];
    const up = camera.up ?? [0, 1, 0];
    const given = camera.fovY ?? camera.fov ?? 48, fov = given > 3.2 ? (given * Math.PI) / 180 : given;
    const aspect = size[0] / size[1], near = camera.near ?? 0.05, far = camera.far ?? 1500;
    const hasCallerView = Boolean(camera.view);
    const view = hasCallerView ? Float32Array.from(camera.view) : mat4.lookAt(eye, target, up, new Float32Array(16));
    const baseProj = camera.projReversedZ ?? camera.proj ?? mat4.perspectiveReversedZ(fov, aspect, near, far, new Float32Array(16), camera.principalOffset ?? null);
    // Camera-space oblique clip plane is invariant to RTE origin when view & plane share the same frame; let writeFrameOp build view for its chosen origin unless caller passed view.
    const obliqueProj = applyObliqueClipPlaneReversedZ(baseProj, view, clipPlane, hasCallerView && r._rteActive ? r._rteOrigin : null);
    renderCam = hasCallerView
      ? { ...renderCam, view, projReversedZ: obliqueProj, viewProjReversedZ: mat4.multiply(obliqueProj, view, new Float32Array(16)) }
      : { ...renderCam, projReversedZ: obliqueProj };
  }

  // Multi-attachment MRT path (`1..8` attachments, `<= 32` B/sample); single-target path untouched when omitted.
  if (Array.isArray(colorAttachments) && colorAttachments.length > 0) {
    return runMrtRtt(r, renderCam, time, { ...opts, width: size[0], height: size[1] });
  }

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

  // Optional O(k) visibility exclusion without mutating scene records or rebuilding draw lists.
  const excludedRecs = [], w = r._world;
  let savedScatter = null, exSet = null;
  if (excludeIds && w) {
    exSet = excludeIds instanceof Set ? excludeIds : new Set(excludeIds);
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
  const savedHasDepth = r._hasDepth, savedSunInvalid = r._sunShadowInvalid, savedLocalInvalid = r._localShadowInvalid, savedStaticSun = r._staticSunCount, savedSunDirty = r._sunShadowDirty;
  const savedBounds = r._lastShadowBounds, savedRange = r._lastShadowRange;
  const savedTaaReset = r._taaReset, savedTaaIndex = r._taaIndex;
  const savedSunMats = r._sunMatrices.map((m) => m.slice()), savedActiveSun = r._activeSunCascades;
  const steady = r._steadyViewProj.slice(), previous = r._prevViewProj?.slice() ?? null, prev64 = r._prevViewProj64?.slice() ?? null;
  const savedClips = Array.isArray(clipPlanes) && clipPlanes.length ? r._clipPlanes : undefined;
  const savedExclude = r._asideExclude;
  if (Array.isArray(clipPlanes) && clipPlanes.length) runSetClipPlanes(r, clipPlanes);
  r._aside = true;
  r._asideExclude = exSet?.size ? exSet : null;
  // Oblique near-plane projection changes only the camera, not light space.
  // Share a completed fixed projection only if the capture sees the same
  // casters at the same time. A change of origin below cancels sharing.
  const alteredCasters = excludedRecs.some((rec) => rec.castShadow)
    || Boolean(savedScatter?.some((sc) => sc.castShadow && exSet.has(sc.id)));
  r._shareRttShadows = Boolean(main && time === savedTime && opts?.opaqueOnly && !opts.stencil
    && r._settings.environment.shadowBounds && !r._clipPlanes?.length && !alteredCasters
    && !r._rteActive && !r._worldPasses?.vsmActive && !w.skinned?.some((item) => item.castShadow && item.visible)
    && !r._working('shadow').length && !r._working('compute').some((c) => c.deformsShadowCasters));
  r._rttClobberedDepth = false;
  let submitted = false;
  try {
    submitted = r.render(renderCam, time, { force: true, viewport: [0, 0, ...size], targetTexture: to, targetFormat: fmt,
      opaqueOnly: opts?.opaqueOnly === true && !opts.stencil, ...(layerMask != null ? { layerMask: layerMask >>> 0 } : null) });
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
    r._part = null;
    if (main) { r._camera = main; r._writeFrame(main, savedTime, null); }
  } finally {
    r._aside = false; r._part = null;
    r._asideExclude = savedExclude;
    if (Array.isArray(clipPlanes) && clipPlanes.length) runSetClipPlanes(r, savedClips ?? []);
    if (excludedRecs.length) {
      for (const rec of excludedRecs) w.visibilityChanged(rec, true);
      w.instances.flush();
    }
    if (savedScatter) w.scatter = savedScatter;
    r._camera = main; r._time = savedTime; r._prevTime = savedPrevTime; r._lastPose = savedPose;
    r._steadyViewProj.set(steady); r._prevViewProj = previous; r._prevViewProj64 = prev64;
    r._hasDepth = r._rttClobberedDepth ? false : savedHasDepth; r._rttClobberedDepth = false;
    r._taaReset = savedTaaReset; r._taaIndex = savedTaaIndex;
    if (!submitted || !r._shareRttShadows) {
      r._lastShadowBounds = savedBounds; r._lastShadowRange = savedRange;
      r._sunShadowInvalid = savedSunInvalid; r._localShadowInvalid = savedLocalInvalid; r._staticSunCount = savedStaticSun; r._sunShadowDirty = savedSunDirty;
      for (let k = 0; k < savedSunMats.length; k++) r._sunMatrices[k].set(savedSunMats[k]);
      r._activeSunCascades = savedActiveSun;
      if (r._shareRttShadows || r._rteShifted) r.invalidateSunShadow();
    }
    r._shareRttShadows = false;
  }
  if (gpuTexture) {
    const view = to.createView({ baseMipLevel: 0, mipLevelCount });
    const destroy = () => { to.destroy(); };
    return {
      texture: to, view, textures: [to], views: [view], depthTexture: null, depthView: null,
      width: size[0], height: size[1], format: fmt, formats: [fmt], mipLevelCount, destroy, dispose: destroy,
    };
  }
  return to;
}

function resolveCustomStencil(s) {
  if (!s || typeof s !== 'object') return null;
  const face = (q) => ({
    compare: q?.compare ?? s.compare ?? 'always',
    failOp: q?.failOp ?? s.failOp ?? 'keep',
    depthFailOp: q?.depthFailOp ?? s.depthFailOp ?? 'keep',
    passOp: q?.passOp ?? s.passOp ?? 'keep',
  });
  return {
    stencilFront: face(s.front),
    stencilBack: face(s.back),
    stencilReadMask: (s.readMask ?? 255) & 255,
    stencilWriteMask: (s.writeMask ?? 255) & 255,
    reference: (s.reference ?? s.ref ?? 0) & 255,
  };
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
  if (kind === 'render' && desc.stencil && !r._stencilActive) r._ensureStencilFormat(true);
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
  const depthFmt = kind === 'shadow' ? SHADOW_DEPTH_STENCIL.format : kind === 'render' ? (r._depthFormat ?? (r._stencilActive ? 'depth24plus-stencil8' : 'depth32float')) : 'depth32float';
  const stCfg = kind === 'render' && depthFmt === 'depth24plus-stencil8' ? resolveCustomStencil(desc.stencil) : null;
  let pipeline = desc.pipeline ?? null, directPipeline = desc.directPipeline ?? null, directDescribed = null, describedFn = null, directDescribedFn = null, own = null, directOwn = null, module = null, problem = null, described = null, autoDirectConflict = false;
  if (desc.wgsl && !pipeline) {
    d.pushErrorScope?.('validation');
    const makeMod = (codeStr) => (kind === 'render' && r._pipes?.ddgiWgsl && codeStr.includes('/*G4_DDGI_FN*/')
      ? r._pipes._mod(codeStr)
      : rememberShaderCode(d.createShaderModule({ code: codeStr }), codeStr));
    module = makeMod(desc.wgsl);
    own = Array.isArray(desc.bindGroupLayoutEntries) ? d.createBindGroupLayout({ entries: desc.bindGroupLayoutEntries }) : null;
    const extraBgls = Array.isArray(desc.extraBindGroupLayouts) ? desc.extraBindGroupLayouts.filter(Boolean) : [];
    const groups = [first, own, ...extraBgls].filter(Boolean), layout = groups.length ? d.createPipelineLayout({ bindGroupLayouts: groups }) : 'auto';
    if (layout !== 'auto') r._pipes?._plGroups?.set(layout, groups);
    if (kind === 'compute') pipeline = d.createComputePipeline({ layout, compute: { module, entryPoint: desc.entryPoint ?? 'main' } });
    else {
      const blend = typeof desc.blend === 'string' ? BLEND[desc.blend] : desc.blend ?? undefined;
      const topo = desc.topology ?? 'triangle-list', tri = topo.startsWith('triangle');
      const bias = kind === 'render' && tri ? (desc.depthBias ?? (desc.polygonOffset ? -Math.round(desc.polygonOffsetUnits || 0) : 0)) : 0;
      const slope = kind === 'render' && tri ? (desc.depthBiasSlopeScale ?? (desc.polygonOffset ? -(desc.polygonOffsetFactor || 0) : 0)) : 0;
      const depth = kind === 'shadow' ? SHADOW_DEPTH_STENCIL
        : {
          depthWriteEnabled: kind === 'pick' || Boolean(desc.depthWrite),
          depthCompare: (kind === 'render' && desc.depthCompare) || 'greater-equal',
          ...(bias || slope ? { depthBias: bias, depthBiasSlopeScale: slope } : null),
        };
      const entry = { render: ['vs_main', 'fs_main'], shadow: ['vs_shadow', null], pick: ['vs_pick', 'fs_pick'] }[kind], fragment = desc.fragmentEntry ?? entry[1];
      const useDepth = !(kind === 'render' && stage === 'postProcess' && !desc.depthCompare && !desc.depthWrite && !desc.stencil);
      const writeMask = kind === 'render' && (desc.colorWrite === false || desc.writeMask != null) ? (desc.writeMask != null ? desc.writeMask : 0) : undefined;
      const targetExtra = { ...(blend ? { blend } : null), ...(writeMask !== undefined ? { writeMask } : null) };
      const passTraits = kind === 'render' && desc.traits && r._pipes && r._pipes.traits >= 0 ? (r._pipes.traits | (typeof desc.traits === 'function' ? (desc.traits() || 0) : 0)) : -1;
      const baseConsts = passTraits >= 0 ? traitConstants(passTraits) : null;
      const fc = fragment && baseConsts ? filterStageConstants(module, fragment, baseConsts) : undefined;
      const ownFragTex = Array.isArray(desc.bindGroupLayoutEntries)
        ? desc.bindGroupLayoutEntries.filter((e) => e?.texture && (((e.visibility ?? GPUShaderStage.FRAGMENT) & GPUShaderStage.FRAGMENT) !== 0)).length
        : (extraBgls[0]?.entries ? extraBgls[0].entries.filter((e) => e?.texture).length : 0);
      const mkDescFn = (baseDesc, codeStr, noCs = Boolean(desc.noContactShadows)) => Object.assign((overrideMod = null) => (overrideMod
        ? { ...baseDesc, vertex: { ...baseDesc.vertex, module: overrideMod }, ...(baseDesc.fragment ? { fragment: { ...baseDesc.fragment, module: overrideMod } } : null) }
        : baseDesc), { fs: baseDesc.fragment?.entryPoint ?? null, code: codeStr, extTexCount: (desc.extTexCount ?? 0) + ownFragTex, noContactShadows: noCs, label: desc.id ?? 'custom' });
      described = {
        layout, vertex: { module, entryPoint: desc.vertexEntry ?? entry[0], buffers: desc.vertexBuffers ?? [] },
        ...(fragment ? { fragment: { module, entryPoint: fragment, ...(fc ? { constants: fc } : null), targets: kind === 'shadow' ? [] : [{ format: kind === 'pick' ? 'r32uint' : 'rgba16float', ...targetExtra }] } } : {}),
        primitive: { topology: topo, cullMode: desc.cullMode ?? (kind === 'render' ? 'none' : 'back'), frontFace: desc.frontFace ?? 'ccw' },
        ...(useDepth ? { depthStencil: { format: depthFmt, ...depth, ...(stCfg ? { stencilFront: stCfg.stencilFront, stencilBack: stCfg.stencilBack, stencilReadMask: stCfg.stencilReadMask, stencilWriteMask: stCfg.stencilWriteMask } : null) } } : {}),
        ...(kind === 'render' ? { multisample: desc.multisample ?? { count: stage === 'transparent' || stage === 'postProcess' ? 1 : r._settings.msaa } } : {}),
      };
      if (kind === 'render' && (desc.traits || desc.builtinOpaqueGbuf)) describedFn = mkDescFn(described, desc.wgsl);
      const initDesc = describedFn && passTraits >= 0 ? r._pipes._desc(describedFn, passTraits) : described;
      const initFc = initDesc !== described && initDesc.fragment && baseConsts ? filterStageConstants(initDesc.fragment.module, initDesc.fragment.entryPoint, baseConsts) : undefined;
      const pipeDesc = initFc ? { ...initDesc, fragment: { ...initDesc.fragment, constants: initFc } } : initDesc;
      pipeline = d.createRenderPipeline(pipeDesc);
      r._pipes?.tagPipeline?.(pipeline, pipeDesc.layout);
      if (supportsDirect && !directPipeline) {
        const dCode = desc.directWgsl ?? desc.wgsl;
        const dMod = desc.directWgsl ? makeMod(desc.directWgsl) : module;
        const dEp = desc.directFragmentEntry ?? fragment;
        const dfc = dEp && baseConsts ? filterStageConstants(dMod, dEp, baseConsts) : undefined;
        directDescribed = {
          ...described,
          vertex: { ...described.vertex, module: dMod },
          fragment: { module: dMod, entryPoint: dEp, ...(dfc ? { constants: dfc } : null), targets: [{ format: r.swapFormat, ...targetExtra }] },
        };
        if (kind === 'render' && desc.traits) directDescribedFn = mkDescFn(directDescribed, dCode, true);
        const initDirect = directDescribedFn && passTraits >= 0 ? r._pipes._desc(directDescribedFn, passTraits, r._pipes._sunVisActive, false, false, r._pipes._decalsActive) : directDescribed;
        const initDFc = initDirect !== directDescribed && initDirect.fragment && baseConsts ? filterStageConstants(initDirect.fragment.module, initDirect.fragment.entryPoint, baseConsts) : undefined;
        const dPipeDesc = initDFc ? { ...initDirect, fragment: { ...initDirect.fragment, constants: initDFc } } : initDirect;
        directPipeline = d.createRenderPipeline(dPipeDesc);
        r._pipes?.tagPipeline?.(directPipeline, dPipeDesc.layout);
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
  const stencilRef = stCfg ? stCfg.reference : (desc.stencil?.reference != null ? (desc.stencil.reference & 255) : null);
  const resCtx = {
    device: d, queue: d.queue, pipeline, directPipeline, described, directDescribed, stencilRef, bindGroupLayout: own, frameUniformBuffer: r._frameBuffer, mainSceneBindGroupLayout: l.mainScene,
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
    id: desc.id, kind, desc, pipeline, described, describedFn, directPipeline, directDescribed, directDescribedFn, supportsDirect, serial: ++r._passCount, bindGroupLayout: own, directBindGroupLayout: directOwn, broken: false, stage, depthWrite: Boolean(desc.depthWrite),
    stencilRef: stCfg ? stCfg.reference : (desc.stencil?.reference != null ? (desc.stencil.reference & 255) : null),
    stencilWriteMask: stCfg ? stCfg.stencilWriteMask : 0,
    needsOpaqueColor: Boolean(desc.needsOpaqueColor), needsDepth: Boolean(desc.needsDepth), needsVelocity: Boolean(desc.needsVelocity),
    deformsShadowCasters: Boolean(desc.deformsShadowCasters), runInRtt: Boolean(desc.runInRtt), execute: hasExec ? desc.execute : null,
    includeFrameBindGroup: frame, includeMainSceneBindGroup: all, workgroups: desc.workgroups ?? [1, 1, 1],
    updateUniforms: desc.updateUniforms ?? null, beforeDispatch: desc.beforeDispatch ?? null, shouldDispatch: desc.shouldDispatch ?? null, dispatch: desc.dispatch ?? null, draw: desc.draw ?? null, resolvePick: desc.resolvePick ?? null,
    resources,
  };
  if (entry.needsVelocity) r.requestMotionVectors(true);
  if (entry.needsDepth) r.requestDepthResolve(true);
  problem?.then((why) => { if (why) { entry.broken = true; console.error(`[Gelatin] Custom ${kind} pass "${desc.id}" does not compile and is skipped: ${why}`); } });
  r._passes[kind].set(desc.id, entry);
  if (kind === 'shadow' || (kind === 'compute' && (stage === 'preShadow' || entry.deformsShadowCasters))) r.invalidateSunShadow();
  if (kind === 'compute' && r._world) syncAutoPhase0Op(r, r._world);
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
  w.uploadScatter(s, words, off);
  w.scatterVersion++;
  if (s.castShadow) { w.boundsDirty = true; w.shadowVersion++; }
  return true;
}

/** G5-Mat: bind or hot-swap external 2D/3D/cube `GPUTextureView`s in `@group(2)` for a `defineMaterial({ textures })` material. */
export function runSetMaterialTextures(w, ref, viewsMap, warn = console.warn) {
  if (!w || !viewsMap || typeof viewsMap !== 'object') return false;
  const x = w.findRecordOrSub ? w.findRecordOrSub(ref) : (typeof ref === 'string' ? w.records.byId.get(ref) ?? w.scatter.find((s) => s.id === ref) : undefined);
  let m = x ? x.material : w.findMaterial(ref);
  if (x?.subRecords?.length && !m?.look?.fieldGraph?.textures) {
    const fgSubs = [...new Set(x.subRecords.map((s) => s.material).filter((sm) => sm?.look?.fieldGraph?.textures))];
    if (fgSubs.length === 1) m = fgSubs[0];
  }
  if (!m?.look?.fieldGraph?.textures) { warn(`setMaterialTextures("${ref}"): material has no defineMaterial({ textures }) bindings.`); return false; }
  m.extTexViews = { ...(m.extTexViews ?? {}), ...viewsMap };
  const apply = (mod) => {
    if (w.disposed) return;
    m.extTexSpecs = mod.resolveExtTexSpecs(w, m.look.fieldGraph, m.label);
    m.uniformGroup = mod.buildFieldGroup2(w, m);
    for (const u of w.wearers(m)) {
      if (u.isScatter) u.uniformGroup = m.uniformGroup;
      else if (u.group) {
        u.group.uniforms = m.uniformGroup;
        if (u.group.items) for (const it of u.group.items) it.uniforms = m.uniformGroup;
      }
    }
    if (hasFieldVertex(m.look.fieldGraph)) w.shadowVersion++;
    w.listsDirty = true;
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

async function replayLiveState(r, { sameDevice = false } = {}) {
  const live = r._live;
  if (!live || r.disposed || r.deviceLost) return;
  const jobs = [];
  if (live.gi) jobs.push(r.setGI(live.gi.mode, live.gi.opts));
  if (live.vsm) jobs.push(r.setVsm(live.vsm));
  if (live.rvt) jobs.push(r.setRvt(live.rvt));
  if (live.planetAtmo) jobs.push(r.setPlanetAtmosphere(live.planetAtmo));
  if (live.preSkin || r._preSkinActive) jobs.push(r.setPreSkin(live.preSkin ?? true));
  if (r._motionRequests > 0) jobs.push(loadMotionPassOp(r));
  if (r._worldHasSsss?.()) jobs.push(loadSsssOp(r));
  if (r._wantSsrVndf?.()) jobs.push(loadSsrVndfOp(r));
  if (live.clipPlanes) runSetClipPlanes(r, live.clipPlanes);
  if (live.selection?.ids?.length) jobs.push(runSetSelection(r, live.selection.ids, live.selection.opts));
  if (live.scatterSkyMap && (!sameDevice || !r._scatterSkyGpu)) jobs.push(runSetScatterSkyMap(r, live.scatterSkyMap));
  if (!sameDevice && r._liveTex?.recover) r._liveTex.recover(r.device);
  if (r._planarMirrors) {
    if (!sameDevice || r._planarMirrors.disposed) r._planarMirrors.rebuild();
    else for (const entry of r._planarMirrors.entries.values()) entry.lastFrame = -1;
    r._registerCache(r._planarMirrors);
  }
  if (r._lightCookies && r._lightCookiesMod) {
    r._pipes?.setLightExtInjector?.(r._lightCookiesMod.injectLightExtWgsl);
    if (!sameDevice || r._lightCookies.disposed || r._lightCookies.layout !== r._pipes.layouts.lightExt) {
      r._lightCookies.rebuild(r.device, r._pipes.layouts.lightExt);
    }
    r._registerCache(r._lightCookies);
    const bg = r._lightCookies.sync(r._settings.lights, r._settings.environment, r._rteActive ? r._rteOrigin : null, r._world);
    if (bg) r._bg.lightExt = bg;
    r._lightsDirty = true;
  }
  if ((!sameDevice && (live.shoreMap || live.oceanIfft)) || (live.shoreMap && !r._shoreMap) || (live.oceanIfft && !r._oceanIfft)) {
    jobs.push((async () => {
      if (live.shoreMap && (!sameDevice || !r._shoreMap)) await r.bakeShoreBathymetry(live.shoreMap.source, live.shoreMap.opts);
      if (live.oceanIfft && (!sameDevice || !r._oceanIfft)) await r.setOceanIfft(live.oceanIfft);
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
      const savedMirrors = r._planarMirrors, savedCookies = r._lightCookies, savedCookiesMod = r._lightCookiesMod, savedLiveTex = r._liveTex;
      r._pendingScene = null;
      await r._boot();
      r._planarMirrors = savedMirrors; r._lightCookies = savedCookies; r._lightCookiesMod = savedCookiesMod; r._liveTex = savedLiveTex;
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

export async function runPick(r, x, y, opts = null) {
  if (r._blocked()) return r._miss(x, y, r._blocked());
  r._sync();
  const layerMask = opts?.layerMask != null ? (opts.layerMask >>> 0) : (r.getCameraLayerMask?.() ?? 1);
  const pickItems = r._world.lists.pick;
  const needPt = r._world.hasPoints || pickItems.some((it) => it.pipe === 'pPoint' || it.pipe === 'pSprite' || it.isPoint || it.isSprite);
  const needRib = r._world.hasLines || pickItems.some((it) => it.pipe === 'pLine' || it.pipe === 'pLineStrip' || it.pipe === 'pWire' || it.r?.material?.look?.wireframe);
  const pipeNames = [...new Set([
    ...pickItems.map((it) => it.pipe).filter((k) => k && !/^p(?:Point|Sprite|Line|LineStrip|Wire)$/.test(k)),
    ...r._world.scatter.map((s) => s.pick),
  ])];
  await Promise.all([
    pipeNames.length ? r._pipes.start(pipeNames) : null,
    needPt && !r._pointCloud ? (r._pointCloudLoading ??= loadPointCloudOp(r)) : null,
    needRib && !r._ribbons ? (r._ribbonsLoading ??= loadRibbonsOp(r)) : null,
  ]);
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
  r._draw(p, w.lists.pick, false, null, false, {
    pick: true,
    pickLayout: r._pipes.layouts.pk,
    depthFormat: 'depth32float',
    sampleCount: 1,
    ...(opts?.layerMask != null || layerMask !== 1 || w.hasCustomLayers ? { layerMask } : null),
  });
  r._drawScatter(p, (s) => ((s.layerMask != null && ((s.layerMask & layerMask) === 0)) ? null : s.pick), (s, pipe) => {
    if (!bindPipelineGroups23(p, r._pipes, pipe, s.uniformGroup, r._bg.empty, null)) return false;
    p.setBindGroup(1, s.drawGroup);
    p.drawIndexedIndirect(s.draw, 0);
  });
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
    const sim = new mod.OceanIfftSimulation(dev, { ...cfg, anisotropy: r._settings.anisotropy });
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
    r._hdri?.destroy(); r._hdri = made; r._taaReset = true;
    if (made?.extractedSun && !r._authorSetSun) {
      r._settings.environment = applyExtractedHdriSun(r._settings.environment, made.extractedSun);
      r._sunShadowInvalid = true; r._staticSunCount = 0;
      r._skyBaker?.invalidate();
    }
    r._bind();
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
  const wantTs = Boolean(r.opts.timestampQueries && !r.opts.forceBaseline);
  if (given?.adapter && given?.device) {
    r.adapter = given.adapter; r.device = given.device; r._ownsDevice = Boolean(given.ownsDevice);
    r._enabledFeatures = r.opts.forceBaseline ? [] : R1_FEATURES.filter((f) => r.device.features?.has?.(f));
    if (wantTs && r.device.features?.has?.('timestamp-query') && !r._enabledFeatures.includes('timestamp-query')) r._enabledFeatures.push('timestamp-query');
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
  if (wantTs && r.adapter.features?.has?.('timestamp-query')) {
    desc.requiredFeatures = [...(desc.requiredFeatures ?? []), 'timestamp-query'];
  }
  r.device = await r.adapter.requestDevice(desc);
  r._enabledFeatures = (desc.requiredFeatures ?? []).filter((f) => r.device.features?.has?.(f));
  r._ownsDevice = true;
}

const TS_SLOTS = {
  preSkin: 0, cull: 1, shadow0: 2, shadow1: 3, opaque: 4, transparent: 5, bloom: 6, composite: 7,
  customPreShadow: 8, customPreOpaque: 9, customPostOpaque: 10, customPostProcess: 11,
  contactShadow: 12, aoPrefilter: 13, aoMain: 14, aoDenoise: 15,
};
const TS_SLOT_COUNT = 16;
const TS_COUNT = TS_SLOT_COUNT * 2;
const TS_RING = 3;

/** Opt-in WebGPU `timestamp-query` 3-slot ring GPU profiler covering built-in & custom passes (`02.02`, `G-01`). */
export function initTimestampProfilerOp(r) {
  r._tsProf?.destroy?.();
  r._tsProf = null;
  const d = r.device;
  if (!r.opts.timestampQueries || r.opts.forceBaseline || !d?.features?.has?.('timestamp-query') || typeof d.createQuerySet !== 'function') return null;
  try {
    const querySet = d.createQuerySet({ label: 'frame-timestamps', type: 'timestamp', count: TS_COUNT });
    const resolveBuf = d.createBuffer({ label: 'ts-resolve', size: TS_COUNT * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const ring = Array.from({ length: TS_RING }, (_, i) => ({
      buf: d.createBuffer({ label: `ts-readback-${i}`, size: TS_COUNT * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
      mapping: false, pending: false, mask: 0, frameId: -1,
    }));
    const prof = {
      querySet, resolveBuf, ring,
      usedMask: 0, curFrameId: -1, disposed: false,
      gpuFrameMs: null, gpuFrameSpanMs: null, sampleFrameId: null, droppedSamples: 0,
      recentSamples: [],
      passTimingsMs: { preSkin: 0, cull: 0, shadow: 0, opaque: 0, contactShadow: 0, ao: 0, transparent: 0, bloom: 0, composite: 0, custom: 0 },
      beginFrame(frameId = -1) { this.usedMask = 0; this.curFrameId = frameId; },
      passWrites(name) {
        const slot = TS_SLOTS[name];
        if (slot === undefined || (this.usedMask & (1 << slot))) return null;
        this.usedMask |= 1 << slot;
        return { timestampWrites: { querySet, beginningOfPassWriteIndex: slot * 2, endOfPassWriteIndex: slot * 2 + 1 } };
      },
      acquireSlot(name) {
        const slot = TS_SLOTS[name];
        if (slot === undefined || (this.usedMask & (1 << slot))) return null;
        this.usedMask |= 1 << slot;
        return { querySet, beginIndex: slot * 2, endIndex: slot * 2 + 1 };
      },
      resolve(enc) {
        if (!this.usedMask || this.disposed) return;
        const entry = ring.find((e) => !e.mapping && !e.pending && (!e.buf.mapState || e.buf.mapState === 'unmapped'));
        if (!entry) { this.droppedSamples++; return; }
        entry.mask = this.usedMask;
        entry.frameId = this.curFrameId;
        entry.pending = true;
        enc.resolveQuerySet(querySet, 0, TS_COUNT, resolveBuf, 0);
        enc.copyBufferToBuffer(resolveBuf, 0, entry.buf, 0, TS_COUNT * 8);
      },
      readback() {
        if (this.disposed) return;
        for (const entry of ring) {
          if (!entry.pending || entry.mapping || (entry.buf.mapState && entry.buf.mapState !== 'unmapped')) continue;
          const mask = entry.mask, frameId = entry.frameId;
          entry.pending = false;
          entry.mapping = true;
          entry.buf.mapAsync(GPUMapMode.READ).then(() => {
            try {
              if (this.disposed) { try { entry.buf.unmap(); } catch { /* gone */ } return; }
              const raw = new BigUint64Array(entry.buf.getMappedRange(0, TS_COUNT * 8));
              let minB = null, maxE = null;
              const dur = (slot) => {
                if (!(mask & (1 << slot)) || slot * 2 + 1 >= raw.length) return 0;
                const a = raw[slot * 2], b = raw[slot * 2 + 1];
                if (b <= a) return 0;
                if (minB === null || a < minB) minB = a;
                if (maxE === null || b > maxE) maxE = b;
                return Number(b - a) * 1e-6;
              };
              const tPre = dur(0), tCull = dur(1), tSh = dur(2) + dur(3), tOpq = dur(4), tTr = dur(5), tBl = dur(6), tCp = dur(7);
              const tCustom = dur(8) + dur(9) + dur(10) + dur(11);
              const tCs = dur(12), tAo = dur(13) + dur(14) + dur(15);
              entry.buf.unmap();
              const round = (v) => Number(v.toFixed(3));
              const passTimingsMs = {
                preSkin: round(tPre), cull: round(tCull), shadow: round(tSh),
                opaque: round(tOpq), contactShadow: round(tCs), ao: round(tAo),
                transparent: round(tTr), bloom: round(tBl), composite: round(tCp),
                custom: round(tCustom),
              };
              const gpuFrameMs = round(tPre + tCull + tSh + tOpq + tCs + tAo + tTr + tBl + tCp + tCustom);
              const gpuFrameSpanMs = minB !== null && maxE !== null && maxE > minB ? round(Number(maxE - minB) * 1e-6) : gpuFrameMs;
              const sid = frameId >= 0 ? frameId : (this.sampleFrameId ?? 0) + 1;
              this.recentSamples.push({ frameId: sid, gpuFrameMs, gpuFrameSpanMs, passTimingsMs });
              if (this.recentSamples.length > 32) this.recentSamples.shift();
              if (this.sampleFrameId === null || frameId < 0 || frameId >= this.sampleFrameId) {
                this.passTimingsMs = passTimingsMs;
                this.gpuFrameMs = gpuFrameMs;
                this.gpuFrameSpanMs = gpuFrameSpanMs;
                this.sampleFrameId = sid;
              }
            } finally {
              entry.mapping = false;
            }
          }, () => { entry.mapping = false; });
        }
      },
      destroy() {
        if (this.disposed) return;
        this.disposed = true;
        for (const x of [querySet, resolveBuf, ...ring.map((e) => e.buf)]) { try { x?.destroy?.(); } catch { /* gone */ } }
      },
    };
    r._tsProf = r._registerCache(prof);
    return prof;
  } catch {
    return null;
  }
}

/** Live GPU `PreSkinSystem` activation (`35.03`): deforms skinned meshes ONCE per frame before shadows! */
export async function runSetPreSkin(r, opts) {
  if (r.disposed) return null;
  const enable = Boolean(opts);
  if (!enable) {
    r._preSkinActive = false;
    r._preSkin?.destroy?.();
    r._preSkin = null;
    if (r._preSkinMotionReq) { r._preSkinMotionReq = false; r.requestMotionVectors(false); }
    r._invalidateBundles();
    r.opts.onNeedsFrame?.();
    return null;
  }
  const dev = r.device;
  if (!dev || r.deviceLost) return null;
  if (!r._preSkin || r._preSkin.device !== dev) {
    const { PreSkinSystem } = await import('./pre-skin.mjs');
    if (r.disposed || r.deviceLost || r.device !== dev) return null;
    r._preSkin?.destroy?.();
    r._preSkin = r._registerCache(new PreSkinSystem(dev));
  }
  r._preSkinActive = true;
  if (!r._preSkinMotionReq) { r._preSkinMotionReq = true; r.requestMotionVectors(true); }
  const waits = [];
  if (r._world?.hasCsrDeform || r._world?.hasManyMorphs) waits.push(r._preSkin.ensureCsr());
  if (r._motionPassLoading) waits.push(r._motionPassLoading);
  if (waits.length) await Promise.all(waits);
  r._ensureOptionalTargets(true);
  r._invalidateBundles();
  r.opts.onNeedsFrame?.();
  return r._preSkin;
}

const MOTION_VB = /* @__PURE__ */ Object.freeze([
  { arrayStride: 48, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }, { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' }] },
  { arrayStride: 16, stepMode: 'vertex', attributes: [{ shaderLocation: 4, offset: 0, format: 'unorm8x4' }, { shaderLocation: 5, offset: 4, format: 'float32x2' }, { shaderLocation: 6, offset: 12, format: 'snorm8x4' }] },
]);

export function loadPreSkinOp(r) {
  return runSetPreSkin(r, true).catch((e) => { r._preSkinLoading = null; r._reportWarning('pre-skin-load-failed', e?.message ?? String(e), e); return null; });
}

export function loadMotionPassOp(r) {
  const d = r.device;
  return import('./pre-skin.mjs').then(({ MotionVectorPass }) => {
    if (r.disposed || r.device !== d || !r._pipes || r._motionRequests <= 0) return null;
    r._motionPass = r._registerCache(new MotionVectorPass(d, r._pipes.layouts.mainScene, MOTION_VB));
    r._ensureOptionalTargets(true);
    r.opts.onNeedsFrame?.();
    return r._motionPass;
  }).catch((e) => { r._motionPassLoading = null; r._reportWarning('motion-pass-load-failed', e?.message ?? String(e), e); return null; });
}

export function snapshotMotionInstancesOp(r, enc, world) {
  const src = world?.instances?.buffer;
  if (!src?.size || !r.device) return;
  if (!r._prevInstanceBuf || r._prevInstanceBytes < src.size) {
    const old = r._prevInstanceBuf;
    if (old) {
      const box = { destroy() { try { old.destroy(); } catch { /* gone */ } } };
      r._registerCache?.(box);
      queueMicrotask(() => {
        const drop = () => { box.destroy(); r._cacheRegistry?.delete?.(box); };
        const done = r.device?.queue?.onSubmittedWorkDone?.();
        if (done && typeof done.then === 'function') done.then(drop, drop);
        else drop();
      });
    }
    r._prevInstanceBytes = src.size;
    r._prevInstanceBuf = r.device.createBuffer({ label: 'mv-prev-instances', size: src.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  }
  enc.copyBufferToBuffer(src, 0, r._prevInstanceBuf, 0, src.size);
}

export function loadSsssOp(r) {
  const d = r.device;
  return import('./ssss.mjs').then((mod) => {
    if (r.disposed || r.device !== d || !r._pipes) return null;
    r._ssss = r._registerCache(new mod.SsssPass(d));
    r._ensureOptionalTargets(true);
    r._invalidateBundles();
    r.opts.onNeedsFrame?.();
    return r._ssss;
  }).catch((e) => { r._ssssLoading = null; r._reportWarning('ssss-load-failed', e?.message ?? String(e), e); return null; });
}

export function runRequestMotionVectorsOp(r, enable = true) {
  r._motionRequests = Math.max(0, r._motionRequests + (enable ? 1 : -1));
  if (r._world) r._world.motionActive = r._motionRequests > 0 || Boolean(r._settings.taa);
  if (r._motionRequests > 0) {
    r._ensureOptionalTargets(true);
    r._loadOp('_motionPass', '_motionPassLoading', 'loadMotionPassOp');
  } else {
    if (r._rt.mv) { r._rt.mv.destroy(); r._rt.mv = r._rt.mvv = null; r._bind(); }
    r._motionPass?.destroy?.(); r._motionPass = r._motionPassLoading = null;
    r._prevInstanceBuf?.destroy?.(); r._prevInstanceBuf = null; r._prevInstanceBytes = 0;
  }
}

export function syncAutoPhase0Op(r, w, bootWaits = null) {
  if (!w) return;
  const needPs = Boolean(w.hasCsrDeform || w.hasManyMorphs || (w.skinned?.length > 0 && r._working('compute').some((c) => (c.stage ?? 'preShadow') === 'preShadow')));
  if (needPs || r._preSkinActive) {
    if (!r._preSkinActive || !r._preSkin) {
      r._preSkinActive = true;
      const p = r._loadOp('_preSkin', '_preSkinLoading', 'loadPreSkinOp');
      if (bootWaits) bootWaits.push(p);
    } else if ((w.hasCsrDeform || w.hasManyMorphs) && !r._preSkin._csr) {
      const p = r._preSkin.ensureCsr();
      if (bootWaits) bootWaits.push(p);
    }
  }
  if (r._worldHasSsss(w) && !r._ssss) {
    const p = r._loadOp('_ssss', '_ssssLoading', 'loadSsssOp');
    if (bootWaits) bootWaits.push(p);
  }
}

export function drawPreSkinOp(r, pass, it, w, rttFormat, opts) {
  const pc = r._preSkin.drawItem(pass, it, w, r._pipes, r._bg.mi, rttFormat, {
    ...opts, emptyBg: r._bg.empty,
    onStencilWrite: (m) => { r._opaqueStencilMask |= m; },
  });
  if (pc < 0) warnOnce(`PreSkinSystem fell back to vertex skinning for "${it.r?.id ?? it.pipe}".`);
  return pc;
}

/** Slab-safe skinned bind-group sync (`<= 128 MiB` storage slice per draw, offloaded from eager `gpu-scene.mjs`). */
export function syncSkinnedGroupsOp(w, SLOT, SKIN_META_BYTES) {
  let skinRealloc = false;
  const joints = w.joints.flush(), morphs = w.morphMeta.flush();
  if (w.skinGroupsStale || joints || morphs) {
    for (const r of w.records) { r.skinGroup = null; if (r.subRecords) for (const s of r.subRecords) s.skinGroup = null; }
    w.crowdSkinGroup = null;
    skinRealloc = true;
  }
  w.skinGroupsStale = false;
  w.morphBuffer ??= w.makeBuffer(32, w.storageUsage, null, 'scene-morph-deltas');
  const maxBind = Math.min(134217728, w.device.limits?.maxStorageBufferBindingSize ?? 134217728);
  const mAlign = Math.max(256, w.device.limits?.minStorageBufferOffsetAlignment ?? 256);
  if (w.hasCrowdSkinned && !w.crowdSkinGroup) {
    skinRealloc = true;
    w.crowdSkinGroup = w.device.createBindGroup({
      label: 'crowd-skin-bg',
      layout: w.layouts.ms,
      entries: [
        { buffer: w.instances.buffer }, { buffer: w.joints.buffer },
        { buffer: w.morphBuffer, offset: 0, size: Math.min(w.morphBuffer.size, maxBind) }, { buffer: w.morphMeta.buffer, offset: 0, size: SKIN_META_BYTES },
      ].map((resource, binding) => ({ binding, resource })),
    });
  }
  for (const r of w.singleSkinned ?? w.skinned) if (!r.skinGroup) {
    skinRealloc = true;
    const mRawOff = (r.mesh.morphAt ?? 0) * 16;
    const mOff = (w.morphBuffer.size > maxBind && r.mesh.morphRoom > 0) ? Math.floor(mRawOff / mAlign) * mAlign : 0;
    const mWant = r.mesh.morphRoom > 0 ? Math.max(16, (mRawOff - mOff) + r.mesh.morphRoom * 16) : Math.min(w.morphBuffer.size, 256);
    const mSz = w.morphBuffer.size > maxBind ? Math.min(maxBind, w.morphBuffer.size - mOff, mWant) : w.morphBuffer.size;
    const bindBase = mOff >> 4;
    if ((r.mesh._morphBindBase ?? 0) !== bindBase) { r.mesh._morphBindBase = bindBase; if (r.morphSlot >= 0) w.morphed(r.parent ?? r); }
    r.skinGroup = w.device.createBindGroup({ layout: w.layouts.ms, entries: [
      { buffer: w.instances.buffer }, { buffer: w.joints.buffer, offset: r.skin.at * SLOT, size: r.skin.joints * 64 },
      { buffer: w.morphBuffer, offset: mOff, size: mSz }, { buffer: w.morphMeta.buffer, offset: r.morphSlot * SLOT, size: SKIN_META_BYTES },
    ].map((resource, binding) => ({ binding, resource })) });
  }
  w.morphMeta.flush();
  return skinRealloc;
}

const FORMAT_BPP = {
  r8unorm: 1, r8snorm: 1, r8uint: 1, r8sint: 1,
  rg8unorm: 2, rg8snorm: 2, r16float: 2, depth16unorm: 2,
  rgba8unorm: 4, 'rgba8unorm-srgb': 4, bgra8unorm: 4, 'bgra8unorm-srgb': 4, rgb10a2unorm: 4,
  rg16float: 4, r32float: 4, r32uint: 4, depth32float: 4, 'depth24plus-stencil8': 4,
  rgba16float: 8, rg32float: 8, rgba32float: 16,
};
function texBytes(t) {
  if (!t || !t.width || !t.height) return 0;
  const fmt = t.format || 'rgba8unorm';
  const layers = t.depthOrArrayLayers ?? t.layers ?? 1;
  const samples = t.sampleCount ?? 1;
  const mips = t.mipLevelCount ?? t.d?.mipLevelCount ?? 1;
  const mipFactor = mips > 1 ? 1.334 : 1;
  if (fmt.startsWith('bc1') || fmt.startsWith('bc4') || fmt.startsWith('etc2-rgb8')) {
    return Math.ceil(t.width / 4) * Math.ceil(t.height / 4) * 8 * layers * mipFactor;
  }
  if (fmt.startsWith('bc') || fmt.startsWith('etc2') || fmt.startsWith('astc-4x4')) {
    return Math.ceil(t.width / 4) * Math.ceil(t.height / 4) * 16 * layers * mipFactor;
  }
  if (fmt.startsWith('astc-6x6')) return Math.ceil(t.width / 6) * Math.ceil(t.height / 6) * 16 * layers * mipFactor;
  if (fmt.startsWith('astc-8x8')) return Math.ceil(t.width / 8) * Math.ceil(t.height / 8) * 16 * layers * mipFactor;
  return t.width * t.height * (FORMAT_BPP[fmt] ?? 4) * samples * layers * mipFactor;
}
function arraySetBytes(a) {
  if (!a || !(a.layerCount > 0)) return 0;
  if (a.albedoArray || a.normalArray || a.ormArray) {
    return texBytes(a.albedoArray) + texBytes(a.normalArray) + texBytes(a.ormArray);
  }
  const sz = a.size || 512;
  return sz * sz * 10 * 1.334 * a.layerCount;
}

/** Honest WebGPU capabilities snapshot (`42.08`): every `true` flag is live-wired; deferred features report `false`. */
export function buildCapabilitiesOp(r, AOV_NAMES, MAX_CLUSTER_LIGHTS) {
  const s = r._settings;
  const nh = typeof globalThis !== 'undefined' ? globalThis.gelatinNative : null;
  const rq = nh?.rayQuery;
  const up = nh?.upscaler;
  const taau = r._phase3?.state?.taau;
  const activeUpscaler = up?.active ?? (taau && !taau.disposed ? (taau.mode ?? 'taau') : null);
  return {
    backend: 'webgpu', instancing: true, shadows: true, shadowCascades: s.sunCascades, shadowSize: s.shadowSize,
    msaa: s.msaa, anisotropy: s.anisotropy, ssao: s.ssao, ssgi: s.ssgi, ssr: true, taa: true, hdri: true,
    computePasses: true, skinning: true, liveFieldMaterials: true, clusteredLighting: true,
    maxLights: MAX_CLUSTER_LIGHTS, externalTextures: true, autoInstancing: true, aovModes: AOV_NAMES,
    spotShadows: true, pointShadows: true, alphaBlend: true, renderTarget: true, viewports: true,
    gpuCulling: true, directSwapchain: true, rteFloat64: true, optionalFeatures: [...r._enabledFeatures],
    isMobileTbdr: r._isMobileTbdr, isTbdr: r._isTbdr, forceBaseline: Boolean(r.opts.forceBaseline), adapterInfo: r.adapter?.info ?? null,
    hdrCanvas: r._hdrCanvas, wboit: true, preSkinning: Boolean(r._preSkinActive && r._preSkin), timestampQueries: Boolean(r._tsProf),
    taau: true, xegtao: true, froxelFog: true, autoExposure: true, dof: true, decals: true, areaLights: true, style: true, vsm: true, rvt: true,
    reflectionProbes: true, zBinning: false, visBufferHook: true, ssss: true, strands: true, deepOpacityMaps: true,
    nativeHost: Boolean(nh), rayQuery: Boolean(rq?.supported), rayQueryBackend: rq?.supported ? (rq.backend ?? null) : null,
    nativeUpscalers: Array.isArray(up?.available) ? [...up.available] : [], activeUpscaler, nativeHud: Boolean(nh?.hud),
  };
}

/** Exact per-category VRAM breakdown + upload byte counters + optional GPU timestamp timings (`30.01`, `31.01`, `02.02`). */
export function buildTelemetryOp(r, AOV_NAMES, KINDS) {
  const s = r._settings, w = r._world, c = r._counts;
  let targetB = 0;
  for (const entry of r._rttDepths) targetB += texBytes(entry.texture);
  for (const [k, v] of Object.entries(r._rt ?? {})) if (!k.endsWith('v') && v && v.width) targetB += texBytes(v);
  const shadowB = texBytes(r._sunShadow) + texBytes(r._localShadow);
  const textureB = arraySetBytes(r.pbrBaker) + arraySetBytes(r._textures?.arrays) + arraySetBytes(r._textures?.smallArrays)
    + texBytes(r._hdri?.envTex) + texBytes(r._hdri?.irrTex)
    + texBytes(r._skyBaker?.envTex) + texBytes(r._skyBaker?.irrTex)
    + texBytes(r._shoreMap?.texture) + texBytes(r._scatterSkyGpu?.texture);
  const geomB = (w?.vertexBuffer?.size ?? 0) + (w?.extraBuffer?.size ?? 0) + (w?.indexBuffer16?.size ?? 0)
    + (w?.indexBuffer?.size ?? 0) + (w?.skinBuffer?.size ?? 0) + (w?.morphBuffer?.size ?? 0);
  let instB = (w?.instances?.buffer?.size ?? 0) + (w?.materials?.buffer?.size ?? 0) + (w?.materialExt?.buffer?.size ?? 0)
    + (w?.joints?.buffer?.size ?? 0) + (w?.morphMeta?.buffer?.size ?? 0);
  if (w?.scatter?.length) {
    for (const sc of w.scatter) {
      instB += (sc.records?.size ?? 0) + (sc.visibleIndices?.size ?? 0) + (sc.drawReset?.size ?? 0)
        + (sc.draw?.size ?? 0) + (sc.readback?.size ?? 0) + (sc.cullOffset ? 0 : sc.cull?.size ?? 0);
    }
  }
  const otherB = (r._frameBuffer?.size ?? 0) + (r._cascadeBuffer?.size ?? 0) + (r._blurBuffer?.size ?? 0)
    + (r._bloomBuffer?.size ?? 0) + (r._lightMatrixBuffer?.size ?? 0) + (r._lightBuffer?.size ?? 0)
    + (r._clusterBuffer?.size ?? 0) + (r._clusterList?.size ?? 0) + (r._pickBuffer?.size ?? 0)
    + (r._ddgiFallbackBuf?.size ?? 0) + (r._preSkin?.outBuf?.size ?? 0) + (r._preSkin?.outPrev?.size ?? 0)
    + (r._preSkin?.prevInstanceBuf?.size ?? 0) + (r._prevInstanceBuf?.size ?? 0) + (r._culler?.boundsBuf?.size ?? 0) + (r._culler?.visibleBuf?.size ?? 0);
  const mb = (b) => Number((b / 1048576).toFixed(3));
  const totalB = targetB + shadowB + textureB + geomB + instB + otherB;
  return {
    backend: 'webgpu', width: r.width, height: r.height, drsScale: r._drsScale,
    ...r._times.stats(), cpuSubmitMs: Number(c.cpuSubmitMs.toFixed(2)),
    gpuFrameMs: r._tsProf?.gpuFrameMs ?? null,
    gpuFrameSpanMs: r._tsProf?.gpuFrameSpanMs ?? null,
    gpuSampleFrameId: r._tsProf?.sampleFrameId ?? null,
    gpuDroppedSamples: r._tsProf?.droppedSamples ?? 0,
    passTimingsMs: r._tsProf ? { ...r._tsProf.passTimingsMs } : null,
    drawCalls: c.drawCalls, triangles: c.triangles, totalInstances: w?.instanceCount ?? 0, culledInstances: c.culledInstances,
    batches: w?.lists ? ['main', 'water', 'glass', 'blend', 'wboit'].reduce((n, k) => n + (w.lists[k]?.length ?? 0), w.scatter.length) : 0,
    customPasses: KINDS.reduce((n, k) => n + r._passes[k].size, 0),
    vramEstimateMB: Number((totalB / 1048576).toFixed(2)),
    vramBreakdownMB: { targets: mb(targetB), shadows: mb(shadowB), textures: mb(textureB), geometry: mb(geomB), instances: mb(instB), other: mb(otherB) },
    vramLedger: r._vramLedger ? r._vramLedger.snapshot() : null,
    uploadBytesLastFrame: r._uploadBytesFrame | 0,
    uploadBytesTotal: r._uploadBytesTotal | 0,
    shadowStats: { ...r._shadowStats },
    subgroupsCulling: Boolean(r._culler?.usesSubgroups),
    preSkinning: Boolean(r._preSkinActive && r._preSkin),
    aovMode: AOV_NAMES[s.aov],
    msaa: s.msaa, ssao: s.ssao, ssgi: s.ssgi, ssr: s.ssr, taa: s.taa, hdri: Boolean(r._hdri),
    shadowCascades: s.shadows ? r._activeSunCascades : 0,
    deviceLost: r.deviceLost || Boolean(r._recovery), uncapturedErrors: r._uncapturedErrors,
  };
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

export function updateClusterZBounds(r, eyeRel, ahead, near, far, maxClusterLights, clusterCount, decalF32 = null, decalCount = 0) {
  const ex = eyeRel[0], ey = eyeRel[1], ez = eyeRel[2];
  const fx = ahead[0], fy = ahead[1], fz = ahead[2];
  const fl = r._lightData, nL = r._settings.lights.length > MAX_UNIFORM_LIGHTS ? Math.min(r._settings.lights.length, maxClusterLights) : 0;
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
  if (decalF32 && decalCount > 0) {
    for (let i = 0; i < decalCount; i++) {
      const o = i * 36 + 20;
      const rn = Math.max(decalF32[o + 3], 0.05);
      const vz = (decalF32[o] - ex) * fx + (decalF32[o + 1] - ey) * fy + (decalF32[o + 2] - ez) * fz;
      if (vz + rn <= near || vz - rn >= far) continue;
      if (vz - rn < minZ) minZ = vz - rn;
      if (vz + rn > maxZ) maxZ = vz + rn;
    }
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
  if (r._rebuildReady) await r._rebuildReady;
  if (!r._pipes || r.deviceLost || r.disposed) return;
  if (!r._world) { await r._pipes.idle(); return; }
  for (let pass = 0; pass < 6; pass++) {
    const t0 = r._textures;
    await r._sync();
    if (r.disposed || r.deviceLost) return;
    if (r._ensureStencilFormat(r._worldNeedsStencil()) && r._rebuildReady) await r._rebuildReady;
    if (r._rebuildReady) await r._rebuildReady;
    if (r.disposed || r.deviceLost) return;
    await t0.ready;
    if (r.disposed || r.deviceLost) return;
    await r._hdrReady;
    if (r.disposed || r.deviceLost) return;
    await r._hdriReady;
    if (r.disposed || r.deviceLost || !r._world || !r._pipes) return;
    const lxW = prepLightExtOp(r);
    if (lxW) await lxW;
    if (r._worldHasSsss?.() && !r._ssss && !r._ssssLoading) await r._loadOp('_ssss', '_ssssLoading', 'loadSsssOp');
    if (r._lightCookiesLoading) await r._lightCookiesLoading;
    if (r._preSkinLoading) await r._preSkinLoading;
    if (r._preSkin?._csrLoading) await r._preSkin._csrLoading;
    if (r._motionPassLoading) await r._motionPassLoading;
    if (r._ssssLoading) await r._ssssLoading;
    if (r._ssrVndfLoading) await r._ssrVndfLoading;
    if (r._strandsLoading) await r._strandsLoading;
    if (r._ribbonsLoading) await r._ribbonsLoading;
    if (r._pointCloudLoading) await r._pointCloudLoading;
    if (r._extLoading) await r._extLoading;
    if (r._worldPassesProm) await r._worldPassesProm;
    if (r._rebuildReady) await r._rebuildReady;
    if (r.disposed || r.deviceLost || !r._world || !r._pipes) return;
    r._world.traits = r._computeSceneTraits(r._world);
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
    if (r._textures !== t0 || r._world.texturesDirty || r._world.listsDirty || r._world.waits.size || r._pipes.building.size || r._rebuildReady) continue;
    break;
  }
}

const EXT_LABELS = {
  taau: 'setTAAU()', xegtao: 'setXeGTAO()', froxelFog: 'setFroxelFog()', decals: 'setDecals() / scene.addDecal()',
  areaLights: 'setAreaLights() / scene.addAreaLight()', dof: 'setDoF()', reflectionProbes: 'setReflectionProbes()',
  style: 'setStyle() / scene.setStyle()', gi: 'setGI() / scene.addGiVolume()', autoExposure: 'autoExposure',
};

const VSM_EXPERIMENTAL_WARN = 'shadows: "vsm" / setVsm() is experimental: pages can leave unshadowed gaps and stale shadows on moving objects, skip scattered plants, skinned characters, and streaming terrain casters, darken lamp light, emissives, and haze, use coarse far-level bias, and omit sun shadows in reflections. Use standard sun shadows (shadows: true, with optional shadowBounds) instead.';
const RVT_EXPERIMENTAL_WARN = 'rvt / setRvt() (Runtime Virtual Texturing) is experimental: its screen-space overlay repaints upward-facing surfaces without a per-object mask and wipes out normal sun shadows and lamp lighting. Use standard PBR or defineMaterial() ground materials instead.';
const GI_VOLUME_EXPERIMENTAL_WARN = 'scene.addGiVolume() / setGI({ volumes }) is an experimental preview: room-bounded GI volumes are not wired into live scene shading and activate no bounced light. Use gi: "ddgi" (or viewer.setGI("ddgi")) for live bounced light instead.';
const LOCAL_SHADOW_ATLAS_WARN = 'localShadowAtlas is experimental and not yet wired into live lamp shadows: the renderer still uses the fixed 12-slice local shadow map array. Use default shadows: true (up to 12 spotlight shadows or 2 point-light shadows) instead.';

/** Lazily load and cache the GGX VNDF importance-sampled glossy SSR pass (`ssrVndf: true`). */
export function loadSsrVndfOp(r) {
  if (!r._wantSsrVndf?.() || r.disposed || r.deviceLost || !r.device) return Promise.resolve(null);
  if (r._ssrVndfPass && !r._ssrVndfPass.disposed) return Promise.resolve(r._ssrVndfPass);
  if (r._ssrVndfLoading) return r._ssrVndfLoading;
  const d = r.device;
  const p = import('./ssr-probes.mjs').then(({ SsrHybridPass }) => {
    if (r._ssrVndfLoading === p) r._ssrVndfLoading = null;
    if (r.disposed || r.deviceLost || r.device !== d || !r._wantSsrVndf?.()) return null;
    const opt = typeof r._ssrVndfOpt === 'object' && r._ssrVndfOpt ? r._ssrVndfOpt : {};
    const drs = (r._drsScale ?? 1) < 0.999;
    const initW = drs ? (r.width >= 2 ? Math.max(2, Math.round(r.width * r._drsScale) & ~1) : 2) : Math.max(2, r.width | 0);
    const initH = drs ? (r.height >= 2 ? Math.max(2, Math.round(r.height * r._drsScale) & ~1) : 2) : Math.max(2, r.height | 0);
    const pass = new SsrHybridPass(d, { width: initW, height: initH, ...opt, octNormalRough: true });
    r._ssrVndfPass = r._registerCache(pass);
    r._syncGbufState?.();
    r._ensureOptionalTargets(true);
    r._bind();
    r.opts.onNeedsFrame?.();
    return pass;
  }).catch((e) => {
    if (r._ssrVndfLoading === p) r._ssrVndfLoading = null;
    r._reportWarning('ssr-vndf-load-failed', e?.message ?? String(e), e);
    return null;
  });
  return (r._ssrVndfLoading = p);
}

/** Build/retrieve a 3-target G-buffer compatible pipeline for built-in `postOpaque` passes (`builtinOpaqueGbuf: true`). */
export function getCustomGbufPipeOp(r, c) {
  const pipes = r._pipes, d = r.device;
  if (!pipes || !d) return null;
  if (!c._gbufPipeline) {
    if (c.describedFn) {
      const useTraits = Boolean(c.desc?.traits);
      const gDesc = pipes._desc(c.describedFn, useTraits ? pipes.traits : -1, pipes._sunVisActive, pipes._contactShadowActive, true, pipes._decalsActive);
      const baseConsts = useTraits && pipes.traits >= 0 ? traitConstants(pipes.traits) : null;
      const fc = baseConsts && gDesc.fragment ? filterStageConstants(gDesc.fragment.module, gDesc.fragment.entryPoint, baseConsts) : undefined;
      const pipeDesc = fc ? { ...gDesc, fragment: { ...gDesc.fragment, constants: fc } } : gDesc;
      c.gbufDescribed = pipeDesc;
      c._gbufPipeline = d.createRenderPipeline(pipeDesc);
      pipes.tagPipeline(c._gbufPipeline, pipeDesc.layout);
    } else if (c.described?.fragment?.targets) {
      const gDesc = {
        ...c.described,
        fragment: {
          ...c.described.fragment,
          targets: [...c.described.fragment.targets, { format: 'rgba8unorm', writeMask: 0 }, { format: 'rgb10a2unorm', writeMask: 0 }],
        },
      };
      c.gbufDescribed = gDesc;
      c._gbufPipeline = d.createRenderPipeline(gDesc);
      pipes.tagPipeline(c._gbufPipeline, gDesc.layout);
    } else {
      return c.pipeline;
    }
  }
  return c.desc?.traits && c.describedFn ? pipes.trimmed(`passGb ${c.serial}`, c._gbufPipeline, c.describedFn, true) : c._gbufPipeline;
}

export function applyInitOptions(r) {
  if (r.disposed) return;
  const o = r.opts;
  for (const [opt, fn] of [
    ['taau', 'setTAAU'], ['xegtao', 'setXeGTAO'], ['froxelFog', 'setFroxelFog'],
    ['decals', 'setDecals'], ['areaLights', 'setAreaLights'], ['dof', 'setDoF'], ['reflectionProbes', 'setReflectionProbes'],
    ['preSkin', 'setPreSkin'], ['oceanIfft', 'setOceanIfft'],
  ]) if (o[opt]) r[fn](o[opt]);
  if (o.rvt && o.rvt !== 'off') { warnOnce(RVT_EXPERIMENTAL_WARN); r.setRvt(o.rvt); }
  if (o.gi && o.gi !== 'off') r.setGI(o.gi);
  if (o.shadows === 'vsm' || (o.shadows && typeof o.shadows === 'object')) { warnOnce(VSM_EXPERIMENTAL_WARN); r.setVsm(o.shadows === 'vsm' ? true : o.shadows); }
  if (o.localShadowAtlas && o.localShadowAtlas !== 'off') warnOnce(LOCAL_SHADOW_ATLAS_WARN);
  if (r._wantSsrVndf?.()) loadSsrVndfOp(r);
  if (o.atmosphere === 'planet' || (typeof o.atmosphere === 'object' && o.atmosphere)) r.setPlanetAtmosphere(o.atmosphere);
  const st = typeof o.style === 'string' ? o.style : o.style?.mode;
  if (st && st !== 'pbr') r.setStyle(o.style);
  if (o.cameraExposure) r._extOp('cameraExposure', o.cameraExposure);
  if (o.autoExposure) r.setAutoExposure(o.autoExposure);
  if (o.scatterSkyMap) r.setScatterSkyMap(o.scatterSkyMap);
  if (r._motionRequests > 0) r._loadOp('_motionPass', '_motionPassLoading', 'loadMotionPassOp');
  if (r._resetPrevInstAll) runResetHistory(r, null);
  else if (r._resetHistoryIds?.size) for (const id of [...r._resetHistoryIds]) runResetHistory(r, id);
}

export async function runDeferredExt(r, name, arg, warnOnceFn) {
  if (r.disposed) return null;
  if (name === 'reflectionProbes') return runExtOp(r, name, arg);
  const active = Array.isArray(arg)
    ? arg.length > 0
    : (name === 'style' ? Boolean(arg && (typeof arg === 'string' ? arg !== 'pbr' : arg.mode && arg.mode !== 'pbr')) : Boolean(arg));
  if (!active) {
    r._live?.ext?.delete(name);
    return r._ext ? r._ext.configure(name, arg) : null;
  }
  if (!(arg && typeof arg === 'object' && !Array.isArray(arg) && (arg.preview || arg.instantiatePreview))) {
    if (name === 'gi') warnOnceFn(GI_VOLUME_EXPERIMENTAL_WARN);
    else warnOnceFn(`${EXT_LABELS[name] ?? name} is an experimental preview module not yet wired into live scene shading.`);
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
    }, Boolean(r.opts.forceBaseline), r._pipes));
    if (r._world) r._world.cullDirty = true;
    r.opts.onNeedsFrame?.();
  }).catch((e) => { r._cullerLoading = null; r._reportWarning('instance-culler-load-failed', e?.message ?? String(e), e); });
}

export function loadRibbonsOp(r) {
  const d = r.device;
  return import('./ribbon-lines.mjs').then(({ RibbonLineDrawer }) => {
    if (r.disposed || r.device !== d || !r._pipes) return;
    r._ribbons = r._registerCache(new RibbonLineDrawer(d, r._pipes.layouts.mainScene, r._settings.msaa, r.swapFormat));
    r._ribbons.setPickLayout?.(r._pipes.layouts.pk);
    r._invalidateBundles();
    r.opts.onNeedsFrame?.();
  }).catch((e) => { r._ribbonsLoading = null; r._reportWarning('ribbon-lines-load-failed', e?.message ?? String(e), e); });
}

export async function runExtOp(r, name, arg) {
  if (r.disposed) return null;
  if (name !== 'pathTrace' && r._live?.ext) {
    const active = Array.isArray(arg)
      ? arg.length > 0
      : (name === 'style'
        ? Boolean(arg && (typeof arg === 'string' ? arg !== 'pbr' : arg.mode && arg.mode !== 'pbr'))
        : ((name === 'decals' || name === 'areaLights' || name === 'reflectionProbes') && arg && typeof arg === 'object' && Array.isArray(arg.items)
          ? arg.items.length > 0
          : Boolean(arg && !(typeof arg === 'object' && arg.enabled === false))));
    if (active) r._live.ext.set(name, arg);
    else {
      r._live.ext.delete(name);
      if (name !== 'cameraExposure' && !r._ext && !r._extLoading) return null;
    }
  }
  let loadP = r._extLoading;
  if (!loadP) {
    loadP = import('./phase3-ext.mjs').then(({ Phase3Extension }) => {
      if (r.disposed || r._extLoading !== loadP) return null;
      r._ext = r._registerCache(new Phase3Extension({
      getDevice: () => r.device,
      getRenderer: () => r,
      getCaps: () => r.capabilities(),
      getTargets: () => r.getFrameGraphTargets(),
      getScene: () => r._world?.scene ?? null,
      getWorld: () => r._world,
      getEnvironment: () => r._settings.environment,
      setExposure: (ev) => r.setEnvironment({ exposure: ev }),
      requestMotionVectors: (en) => r.requestMotionVectors(en),
      onExtTargetsChanged: (needHdr) => {
        if (!r.disposed && !r.deviceLost) {
          r._syncGbufState?.();
          r._ensureOptionalTargets(Boolean(needHdr));
          r._bind();
          r.opts.onNeedsFrame?.();
        }
      },
      syncDecalsState: (active, injectFn) => syncDecalsStateOp(r, active, injectFn),
      syncLocalProbesState: (active, injectFn) => syncLocalProbesStateOp(r, active, injectFn),
      syncWorld: () => r._sync(),
      onNeedsFrame: () => r.opts.onNeedsFrame?.(),
    }));
      return r._ext;
    }, (e) => { if (r._extLoading === loadP) r._extLoading = null; r._reportWarning('phase3-ext-load-failed', e?.message ?? String(e), e); throw e; });
    r._extLoading = loadP;
  }
  const ext = await loadP;
  if (r.disposed || r._extLoading !== loadP) return null;
  const res = ext ? await ext.configure(name, arg) : null;
  if (!r.disposed && !r.deviceLost && ext?.needsHdr && r._hdrReady) await r._hdrReady;
  return res;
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
    compactTextures: r.opts.compactTextures === true,
    maxExternalTextureSize: r.opts.maxExternalTextureSize,
    lazyBase: true,
    onWarning: (code, msg) => r._reportWarning(code, msg),
    onReady: () => { if (r._world) { r._world.texturesDirty = true; r._sync(); } r._invalidateBundles(); r.opts.onNeedsFrame?.(); },
  });
  if (stub.errors.length) real.errors.push(...stub.errors);
  r._textures = real;
  if (r._world) r._world.textures = real;
  const seen = new Set();
  for (const [m, sc, again] of pending) { real.attach(m, sc, again); seen.add(m); }
  if (r._world) {
    for (const m of r._world.bySource.values()) if (!seen.has(m) && needsReal(m)) real.attach(m, r._world.scene, false);
    for (const m of r._world.decalMaterials ?? []) if (!seen.has(m) && needsReal(m)) real.attach(m, r._world.scene, false);
    r._world.texturesDirty = true;
    r._sync();
  }
  r.opts.onNeedsFrame?.();
}

// ============================================================================
// Wave 5 Primitives Ops (Cubemap/Probes, Clip Planes, Dynamic Vertex Streaming,
// Attributed Point Clouds, Camera-Facing Sprites, & Unique-Edge Wireframe)
// ============================================================================

let _vStreamScratch = null;
let _eStreamScratch = null;
let _nrmAccumScratch = null;

function resolveMeshEntry(w, ref) {
  if (!w || ref == null) return null;
  if (typeof ref === 'object') return w.meshes?.get?.(ref) ?? null;
  const rec = w.records?.find?.(ref) ?? (typeof ref === 'string' ? w.records?.byId?.get?.(ref) : null);
  if (rec?.mesh) return rec.mesh;
  const sc = w.scatter?.find?.((s) => s.id === ref || s.name === ref);
  return sc?.mesh ?? null;
}

function recomputeSmoothNormals(positions, indices, outNormals, vc) {
  if (!_nrmAccumScratch || _nrmAccumScratch.length < vc * 3) {
    _nrmAccumScratch = new Float32Array(Math.max(vc * 3, 1024));
  }
  const acc = _nrmAccumScratch.subarray(0, vc * 3);
  acc.fill(0);
  const ic = indices ? indices.length : vc;
  for (let i = 0; i + 2 < ic; i += 3) {
    const i0 = indices ? indices[i] : i;
    const i1 = indices ? indices[i + 1] : i + 1;
    const i2 = indices ? indices[i + 2] : i + 2;
    if (i0 >= vc || i1 >= vc || i2 >= vc) continue;
    const a = i0 * 3, b = i1 * 3, c = i2 * 3;
    const e1x = positions[b] - positions[a], e1y = positions[b + 1] - positions[a + 1], e1z = positions[b + 2] - positions[a + 2];
    const e2x = positions[c] - positions[a], e2y = positions[c + 1] - positions[a + 1], e2z = positions[c + 2] - positions[a + 2];
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    acc[a] += nx; acc[a + 1] += ny; acc[a + 2] += nz;
    acc[b] += nx; acc[b + 1] += ny; acc[b + 2] += nz;
    acc[c] += nx; acc[c + 1] += ny; acc[c + 2] += nz;
  }
  for (let v = 0; v < vc; v++) {
    const o = v * 3;
    const len = Math.hypot(acc[o], acc[o + 1], acc[o + 2]);
    if (len > 1e-8) {
      outNormals[o] = acc[o] / len; outNormals[o + 1] = acc[o + 1] / len; outNormals[o + 2] = acc[o + 2] / len;
    } else {
      outNormals[o] = 0; outNormals[o + 1] = 1; outNormals[o + 2] = 0;
    }
  }
}

/** Wave 5 Primitive 1: In-place partial/full vertex slab streaming (`0` index/pipeline/bundle rebuilds). */
export function runUpdateMeshVertices(r, ref, patch, opts = {}) {
  if (!r || r.disposed || r.deviceLost || !r._world || !patch || typeof patch !== 'object') return false;
  const w = r._world;
  if (typeof w.updateVerticesInPlace === 'function') {
    const ok = w.updateVerticesInPlace(ref, patch, opts);
    if (ok) {
      if (opts?.resetTaa) r.resetTAA?.();
      r.opts?.onNeedsFrame?.();
    }
    return ok;
  }
  let e = resolveMeshEntry(w, ref);
  if (!e || !e.vertices) return false;
  if (opts?.isolate && e.users > 1 && typeof ref !== 'object' && typeof r.setMesh === 'function') {
    const src = e.source;
    const cloned = {
      ...src,
      positions: src.positions ? Float32Array.from(src.positions) : src.positions,
      normals: src.normals ? Float32Array.from(src.normals) : src.normals,
      uvs: src.uvs ? Float32Array.from(src.uvs) : src.uvs,
      uvs1: src.uvs1 ? Float32Array.from(src.uvs1) : src.uvs1,
      attributes: src.attributes ? Float32Array.from(src.attributes) : src.attributes,
      colors: src.colors ? (src.colors instanceof Uint8Array ? Uint8Array.from(src.colors) : Float32Array.from(src.colors)) : src.colors,
      tangents: src.tangents ? Float32Array.from(src.tangents) : src.tangents,
      sizes: src.sizes ? Float32Array.from(src.sizes) : src.sizes,
    };
    r.setMesh(ref, cloned);
    e = resolveMeshEntry(w, ref);
    if (!e) return false;
  }
  const pPos = patch.positions ?? patch.pos ?? null;
  const pNrm = patch.normals ?? patch.norm ?? null;
  const pUv = patch.uvs ?? patch.uv ?? null;
  const pUv1 = patch.uvs1 ?? null;
  const pAttr = patch.attributes ?? patch.attr ?? null;
  const pCol = patch.colors ?? patch.col ?? null;
  const pTan = patch.tangents ?? null;
  const pSz = patch.sizes ?? null;

  const start = Math.max(0, (opts?.startVertex ?? 0) | 0);
  if (start >= e.vertices) {
    warnOnce(`updateMeshVertices: startVertex (${start}) >= vertexCount (${e.vertices}).`);
    return false;
  }
  let inferred = 0;
  if (pPos) inferred = Math.floor(pPos.length / 3);
  else if (pNrm) inferred = Math.floor(pNrm.length / 3);
  else if (pUv) inferred = Math.floor(pUv.length / 2);
  else if (pUv1) inferred = Math.floor(pUv1.length / 2);
  else if (pAttr) inferred = Math.floor(pAttr.length / 4);
  else if (pTan) inferred = Math.floor(pTan.length / 4);
  else if (pSz) inferred = pSz.length;
  else if (pCol) inferred = Math.floor(pCol.length / (pCol instanceof Uint8Array || pCol.length === e.vertices * 4 ? 4 : 3));

  const reqCount = opts?.vertexCount != null ? (opts.vertexCount | 0) : (inferred > 0 ? inferred : (e.vertices - start));
  const count = Math.min(Math.max(0, reqCount), e.vertices - start);
  if (count <= 0) return false;

  const src = e.source;
  const vc = e.vertices;
  const copySlice = (dstKey, patchArr, stride, Ctor = Float32Array) => {
    if (!patchArr) return;
    if (!src[dstKey] || src[dstKey].length < vc * stride) {
      src[dstKey] = new Ctor(vc * stride);
    }
    const dst = src[dstKey];
    if (dst === patchArr) return;
    const n = count * stride;
    const srcOff = patchArr.length >= (start + count) * stride && start > 0 && patchArr.length === vc * stride ? start * stride : 0;
    for (let i = 0; i < n; i++) dst[start * stride + i] = patchArr[srcOff + i];
  };

  copySlice('positions', pPos, 3);
  copySlice('normals', pNrm, 3);
  copySlice('uvs', pUv, 2);
  copySlice('uvs1', pUv1, 2);
  copySlice('attributes', pAttr, 4);
  copySlice('tangents', pTan, 4);
  copySlice('sizes', pSz, 1);
  if (pCol) {
    const isU8 = pCol instanceof Uint8Array;
    const comp = isU8 ? 4 : (pCol.length >= count * 4 && pCol.length !== count * 3 ? 4 : 3);
    if (!src.colors || src.colors.length < vc * comp) src.colors = isU8 ? new Uint8Array(vc * 4) : new Float32Array(vc * comp);
    if (src.colors !== pCol) {
      const dstComp = src.colors.length >= vc * 4 ? 4 : 3;
      const srcOff = pCol.length === vc * comp && start > 0 ? start * comp : 0;
      for (let i = 0; i < count; i++) {
        const s0 = srcOff + i * comp, d0 = (start + i) * dstComp;
        src.colors[d0] = pCol[s0];
        src.colors[d0 + 1] = pCol[s0 + 1];
        src.colors[d0 + 2] = pCol[s0 + 2];
        if (dstComp === 4) src.colors[d0 + 3] = comp === 4 ? pCol[s0 + 3] : (isU8 ? 255 : 1);
      }
    }
  }

  let upStart = start;
  let upCount = count;
  if (opts?.recomputeNormals && src.positions) {
    if (!src.normals || src.normals.length < vc * 3) src.normals = new Float32Array(vc * 3);
    recomputeSmoothNormals(src.positions, src.indices, src.normals, vc);
    upStart = 0;
    upCount = vc;
  }

  const mainDirty = Boolean(pPos || pNrm || pUv || pAttr || pSz || opts?.recomputeNormals);
  const extraDirty = Boolean(pCol || pUv1 || pTan || (pUv && !src.uvs1));
  if (mainDirty && w.vertexBuffer) {
    const needF = upCount * 12;
    if (!_vStreamScratch || _vStreamScratch.length < needF) _vStreamScratch = new Float32Array(Math.max(needF, 1024));
    const out = _vStreamScratch.subarray(0, needF);
    const pos = src.positions, nrm = src.normals, uv = src.uvs, attr = src.attributes, sz = src.sizes;
    for (let i = 0; i < upCount; i++) {
      const v = upStart + i, o = i * 12;
      out[o] = pos[v * 3] ?? 0; out[o + 1] = pos[v * 3 + 1] ?? 0; out[o + 2] = pos[v * 3 + 2] ?? 0;
      out[o + 3] = nrm?.[v * 3] ?? 0; out[o + 4] = nrm?.[v * 3 + 1] ?? 1; out[o + 5] = nrm?.[v * 3 + 2] ?? 0;
      out[o + 6] = uv?.[v * 2] ?? 0; out[o + 7] = uv?.[v * 2 + 1] ?? 0;
      out[o + 8] = attr?.[v * 4] ?? 0; out[o + 9] = attr?.[v * 4 + 1] ?? 1; out[o + 10] = attr?.[v * 4 + 2] ?? 0;
      out[o + 11] = sz ? (sz[v] ?? 1) : (attr?.[v * 4 + 3] ?? 1);
    }
    w.device.queue.writeBuffer(w.vertexBuffer, (e.baseVertex + upStart) * 48, out);
  }
  if (extraDirty && w.extraBuffer) {
    const needU = upCount * 4;
    if (!_eStreamScratch || _eStreamScratch.length < needU) _eStreamScratch = new ArrayBuffer(Math.max(needU, 256) * 4);
    const f32 = new Float32Array(_eStreamScratch, 0, needU);
    const u8 = new Uint8Array(_eStreamScratch, 0, needU * 4);
    const i8 = new Int8Array(_eStreamScratch, 0, needU * 4);
    const col = src.colors, uv1 = src.uvs1 ?? src.uvs, tan = src.tangents;
    const isU8 = col instanceof Uint8Array, cStride = col ? (col.length >= vc * 4 ? 4 : 3) : 0;
    for (let i = 0; i < upCount; i++) {
      const v = upStart + i, b = i * 16;
      if (col) {
        const co = v * cStride;
        const mul = isU8 ? 1 : 255;
        u8[b] = clamp(Math.round((col[co] ?? 1) * mul), 0, 255);
        u8[b + 1] = clamp(Math.round((col[co + 1] ?? 1) * mul), 0, 255);
        u8[b + 2] = clamp(Math.round((col[co + 2] ?? 1) * mul), 0, 255);
        u8[b + 3] = cStride === 4 ? clamp(Math.round((col[co + 3] ?? 1) * mul), 0, 255) : 255;
      } else {
        u8[b] = u8[b + 1] = u8[b + 2] = u8[b + 3] = 255;
      }
      f32[i * 4 + 1] = uv1?.[v * 2] ?? 0;
      f32[i * 4 + 2] = uv1?.[v * 2 + 1] ?? 0;
      if (tan) {
        const to = v * 4;
        i8[b + 12] = clamp(Math.round((tan[to] ?? 0) * 127), -127, 127);
        i8[b + 13] = clamp(Math.round((tan[to + 1] ?? 0) * 127), -127, 127);
        i8[b + 14] = clamp(Math.round((tan[to + 2] ?? 0) * 127), -127, 127);
        i8[b + 15] = (tan[to + 3] ?? 1) < 0 ? -127 : 127;
      } else {
        i8[b + 12] = i8[b + 13] = i8[b + 14] = i8[b + 15] = 0;
      }
    }
    w.device.queue.writeBuffer(w.extraBuffer, (e.baseVertex + upStart) * 16, new Uint8Array(_eStreamScratch, 0, needU * 4));
  }

  if (pPos || opts?.bounds) {
    if (opts?.bounds) {
      const ob = opts.bounds;
      if (ob.min && ob.max) {
        const cx = (ob.min[0] + ob.max[0]) * 0.5, cy = (ob.min[1] + ob.max[1]) * 0.5, cz = (ob.min[2] + ob.max[2]) * 0.5;
        const hx = (ob.max[0] - ob.min[0]) * 0.5, hy = (ob.max[1] - ob.min[1]) * 0.5, hz = (ob.max[2] - ob.min[2]) * 0.5;
        e.bounds = { center: [cx, cy, cz], half: [hx, hy, hz], radius: Math.hypot(hx, hy, hz) };
      } else if (ob.center) {
        const rad = Number(ob.radius) || 1;
        e.bounds = { center: [...ob.center], half: ob.half ? [...ob.half] : [rad, rad, rad], radius: rad };
      }
    } else if ((upStart === 0 && upCount === vc) || opts?.tightBounds) {
      const b = computeBounds(src.positions);
      e.bounds = { center: b.center, half: b.size.map((s) => s * 0.5), radius: b.radius };
    } else if (e.bounds) {
      let lo0 = e.bounds.min ? e.bounds.min[0] : e.bounds.center[0] - e.bounds.half[0];
      let lo1 = e.bounds.min ? e.bounds.min[1] : e.bounds.center[1] - e.bounds.half[1];
      let lo2 = e.bounds.min ? e.bounds.min[2] : e.bounds.center[2] - e.bounds.half[2];
      let hi0 = e.bounds.max ? e.bounds.max[0] : e.bounds.center[0] + e.bounds.half[0];
      let hi1 = e.bounds.max ? e.bounds.max[1] : e.bounds.center[1] + e.bounds.half[1];
      let hi2 = e.bounds.max ? e.bounds.max[2] : e.bounds.center[2] + e.bounds.half[2];
      const pos = src.positions;
      for (let i = 0; i < upCount; i++) {
        const o = (upStart + i) * 3;
        if (pos[o] < lo0) lo0 = pos[o]; if (pos[o] > hi0) hi0 = pos[o];
        if (pos[o + 1] < lo1) lo1 = pos[o + 1]; if (pos[o + 1] > hi1) hi1 = pos[o + 1];
        if (pos[o + 2] < lo2) lo2 = pos[o + 2]; if (pos[o + 2] > hi2) hi2 = pos[o + 2];
      }
      const hx = (hi0 - lo0) * 0.5, hy = (hi1 - lo1) * 0.5, hz = (hi2 - lo2) * 0.5;
      e.bounds = { center: [(lo0 + hi0) * 0.5, (lo1 + hi1) * 0.5, (lo2 + hi2) * 0.5], half: [hx, hy, hz], radius: Math.hypot(hx, hy, hz) };
    }
    w.boundsDirty = true;
    w.cullDirty = true;
    let castsShadow = false;
    for (const rec of w.records ?? []) {
      if (rec.mesh === e) {
        w.placeRecord?.(rec);
        if (rec.visible && rec.castShadow) castsShadow = true;
      }
    }
    for (const sc of w.scatter ?? []) {
      if (sc.mesh === e) {
        w.rescattered?.(sc);
        if (sc.castShadow) castsShadow = true;
      }
    }
    if (castsShadow) w.shadowVersion++;
  }
  if (opts?.resetTaa) r.resetTAA?.();
  r.opts?.onNeedsFrame?.();
  return true;
}

/** Cold `GpuScene.updateGeometryInPlace` helper extracted to lazy `renderer-ops.mjs` for `/gpu` Brotli budget headroom. */
export function runUpdateGeometryInPlace(w, rec, source, placeRecord, packSurfaceMasks = null) {
  const e = rec.mesh;
  if (!e || !source?.positions?.length) return false;
  const again = e.source === source;
  if (!again && (e.users !== 1 || w.meshes.has(source))) return false;
  const vc = source.vertexCount ?? Math.floor(source.positions.length / 3);
  const ix = source.indices, ic = source.indexCount ?? ix?.length ?? vc;
  if (vc !== e.vertices || ic !== e.count) return false;
  const newTargets = source.morphTargets ?? [];
  if (newTargets.length * vc * 2 !== e.morphRoom || Boolean(source.joints) !== e.hasJoints) return false;
  // Sparse skins and morphs have buffers of their own, sized by their content.
  if (source.skinOffsets || source.morphOffsets || e.hasCsrSkin || e.hasCsrMorph) return false;
  const newTop = rec.obj.topology ?? source.topology ?? 'triangle-list';
  if (newTop !== rec.topology) return false;

  e.targets = newTargets;
  if (!again) {
    w.meshes.delete(e.source);
    e.source = source;
    w.meshes.set(source, e);
    rec.obj.mesh = source;
  }
  const vn = vc * 12, en = vc * 4;
  if (!w._vScratch || w._vScratch.length < vn) w._vScratch = new Float32Array(Math.max(vn, 1024));
  if (!w._eScratch || w._eScratch.length < en) w._eScratch = new Float32Array(Math.max(en, 256));
  const packed = w._vScratch.subarray(0, vn);
  e.bounds = packWithBounds(source, vc, packed);
  w.put(w.vertexBuffer, e.baseVertex * 48, packed);
  w.putExtras(e, w._eScratch.subarray(0, en));
  if (packSurfaceMasks) {
    if (source.surfaceMasks?.length) w.put(w.ensureSurfaceMasksBuffer(), e.baseVertex * 4, packSurfaceMasks(source, vc));
    else if (w.surfaceMasksBuffer) w.put(w.surfaceMasksBuffer, e.baseVertex * 4, new Uint32Array(vc).fill(0x0000ffff));
  }
  // An animated mesh mostly keeps its triangles. Comparing them costs less than an upload, and far less than finding the edges again.
  if (!sameIndices(ix, e.lastIndices, ic)) {
    w.checkIndices(e); e.lastIndices = ix?.slice(0, ic) ?? null;
    if (e.indexFormat === 'uint16') w.put(w.indexBuffer16, e.firstIndex * 2, w._packIndices16(ix, ic, e.indexAlloc ?? ((ic + 1) & ~1)));
    else w.put(w.indexBuffer, e.firstIndex * 4, w._packIndices(ix, ic));
    for (const x of w.wired(e)) x.wireStale = true;
  }
  if (e.deforms) runWriteSkinInPlace(w, e);
  for (const x of again ? w.records : [rec]) if (x.mesh === e) { placeRecord(x); if (x.morphSlot >= 0) w.morphed(x); }
  if (again) for (const s of w.scatter) if (s.mesh === e) w.rescattered(s);
  w.cullDirty = true;
  return true;
}

/** Cold `GpuScene._writeSkinInPlace` helper extracted to lazy `renderer-ops.mjs`. */
export function runWriteSkinInPlace(w, e) {
  const { joints: j, weights: wt } = e.source, vc = e.vertices;
  if (w.skinBuffer) {
    const f32 = new Float32Array(vc * 6), u16 = new Uint16Array(f32.buffer);
    if (j) for (let v = 0; v < vc; v++) for (let k = 0; k < 4; k++) { u16[v * 12 + k] = j[v * 4 + k] ?? 0; f32[v * 6 + 2 + k] = wt ? (wt[v * 4 + k] ?? 0) : Number(k === 0); }
    w.put(w.skinBuffer, e.baseVertex * 24, f32);
  }
  if (e.targets.length && w.morphBuffer) {
    const d = new Float32Array(e.targets.length * vc * 8);
    e.targets.forEach((t, k) => {
      const dp = t?.positions, dn = t?.normals;
      for (let v = 0; v < vc; v++) for (let c = 0; c < 3; c++) { const o = (k * vc + v) * 8 + c; d[o] = dp?.[v * 3 + c] ?? 0; d[o + 4] = dn?.[v * 3 + c] ?? 0; }
    });
    w.put(w.morphBuffer, e.morphAt * 16, d);
  }
}

/** What `packVertices()` of gpu-scene.mjs and `computeBounds()` do, reading the positions once less: in an animated mesh this pays for `sameIndices()`. It goes in runs of 1,024 vertices because functions called that often are compiled in the first frame. */
function packWithBounds(m, count, data) {
  const pos = m.positions, n = pos.length, RUN = 1024, box = new Float64Array(6).fill(Infinity, 0, 3).fill(-Infinity, 3);
  for (let v = 0; v < count; v += RUN) packRun(m, v, Math.min(count, v + RUN), data, box);
  if (n !== count * 3 || box[0] > box[3]) { const b = computeBounds(pos); return { center: b.center, half: b.size.map((s) => s / 2), radius: b.radius }; }
  const center = [0, 1, 2].map((k) => (box[k] + box[k + 3]) * 0.5);
  let r2 = 0;
  for (let i = 0; i < n; i += RUN * 3) r2 = farthest(pos, i, Math.min(n, i + RUN * 3), center, r2);
  return { center, half: [0, 1, 2].map((k) => (box[k + 3] - box[k]) / 2), radius: Math.sqrt(r2) };
}
function packRun(m, i, end, data, box) {
  const pos = m.positions, nrm = m.normals, uv = m.uvs, attr = m.attributes, sz = m.sizes;
  let x0 = box[0], y0 = box[1], z0 = box[2], x1 = box[3], y1 = box[4], z1 = box[5];
  for (let d = i * 12; i < end; i++, d += 12) {
    const p = i * 3, t = i * 2, a = i * 4, x = pos[p], y = pos[p + 1], z = pos[p + 2];
    if ((x + y + z) * 0 === 0) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z; }
    data[d] = x; data[d + 1] = y; data[d + 2] = z;
    if (nrm) { data[d + 3] = nrm[p]; data[d + 4] = nrm[p + 1]; data[d + 5] = nrm[p + 2]; } else { data[d + 3] = 0; data[d + 4] = 1; data[d + 5] = 0; }
    if (uv) { data[d + 6] = uv[t]; data[d + 7] = uv[t + 1]; } else { data[d + 6] = 0; data[d + 7] = 0; }
    if (attr) { data[d + 8] = attr[a]; data[d + 9] = attr[a + 1]; data[d + 10] = attr[a + 2]; data[d + 11] = attr[a + 3]; }
    else { data[d + 8] = 0; data[d + 9] = 1; data[d + 10] = 0; data[d + 11] = 1; }
    if (sz) data[d + 11] = sz[i] ?? 1;
  }
  box[0] = x0; box[1] = y0; box[2] = z0; box[3] = x1; box[4] = y1; box[5] = z1;
}
function farthest(pos, from, to, [cx, cy, cz], r2) {
  for (let i = from; i < to; i += 3) {
    const x = pos[i] - cx, y = pos[i + 1] - cy, z = pos[i + 2] - cz, d = x * x + y * y + z * z;
    if (d > r2 && d < Infinity) r2 = d;
  }
  return r2;
}

/** Whether the first `n` indices are those of `last`, the copy made when `setMesh()` last uploaded them: null for a mesh without indices, undefined when there is none. */
function sameIndices(ix, last, n) {
  if (!ix || !last) return (ix ?? null) === last;
  // This runs in every frame of an animated mesh, and reading two at a time is faster. (As a float, an index of 2 ** 31 may pass for 0, but no mesh is that large.)
  const Pair = ix.constructor !== last.constructor ? null : ix instanceof Uint32Array ? Float64Array : ix instanceof Uint16Array ? Int32Array : null;
  let i = 0;
  if (Pair && ix.byteOffset % Pair.BYTES_PER_ELEMENT === 0 && ix.length >= n && last.length >= n) {
    const pairs = n >> 1, a = new Pair(ix.buffer, ix.byteOffset, pairs), b = new Pair(last.buffer, last.byteOffset, pairs);
    while (i < pairs && a[i] === b[i]) i++;
    if (i < pairs) return false;
    i *= 2;
  }
  while (i < n && ix[i] === last[i]) i++;
  return i === n;
}

/** Edge lists for the wireframes about to be drawn. Runs in `_sync()`, and once more `inFrame`, when callbacks may have set a mesh. */
export function prepareWireframesOp(w, inFrame = false) {
  for (const list of [w.lists.lines, w.lists.overlay]) for (const it of list) if (it.pipe === 'pWire') ensureWireframeIndices(w, it.mesh, inFrame);
}

/** Lazily extract unique undirected triangle edges into `w.indexBuffer` for WebGPU 1.0 wireframe rendering. `e` is a mesh or the part of one that a material group draws. Without users it has given its edges back and gets no new ones. */
export function ensureWireframeIndices(w, e, inFrame = false) {
  if (!w || !e || e.users <= 0 || (e.wireCount > 0 && !e.wireStale)) return e?.wireCount ?? 0;
  const ix = e.lastIndices ?? e.source?.indices, at = e.sliceStart ?? 0, end = Math.min(at + (e.count | 0), ix?.length ?? Infinity);
  const triCount = Math.max(0, Math.floor((end - at) / 3)), had = e.wireCount ?? 0;
  let cap = 64;
  while (cap < triCount * 6) cap <<= 1;
  const mask = cap - 1;
  const kA = new Uint32Array(cap);
  const kB = new Uint32Array(cap);
  const used = new Uint8Array(cap);
  const edges = new Uint32Array(triCount * 6);
  let outLen = 0;
  const addEdge = (u, v) => {
    const a = u < v ? u : v, b = u < v ? v : u;
    let h = ((a * 73856093) ^ (b * 19349663)) & mask;
    while (used[h]) {
      if (kA[h] === a && kB[h] === b) return;
      h = (h + 1) & mask;
    }
    used[h] = 1; kA[h] = a; kB[h] = b;
    edges[outLen++] = a; edges[outLen++] = b;
  };
  for (let i = at; i + 2 < end; i += 3) {
    const a = ix ? ix[i] : i, b = ix ? ix[i + 1] : i + 1, c = ix ? ix[i + 2] : i + 2;
    addEdge(a, b); addEdge(b, c); addEdge(c, a);
  }
  if (outLen > had) {
    // A frame under way uses the index buffer, so it must not grow now. Free room may hold what a callback just took away and this
    // frame still draws. So the old edges are drawn until the next `_sync()`, unless the mesh was read again: they do not fit its new vertices.
    if (inFrame && (e.lastIndices || !w.indices.free.some((f) => f.n >= outLen))) return had;
    if (had) w.indices.release(e.wireFirstIndex, had);
    e.wireFirstIndex = w.reserve(w.indices, outLen, (size) => {
      w.indexBuffer = w.grown(w.indexBuffer, size * 4, w.indexUsage);
      w.bundlesDirty = true;
    });
  } else if (had) w.indices.release(e.wireFirstIndex + outLen, had - outLen);
  e.wireCount = outLen; e.wireStale = false;
  w.put(w.indexBuffer, e.wireFirstIndex * 4, edges.subarray(0, outLen));
  return outLen;
}

let _pointAutoId = 0;

/** Wave 5 Primitive 2: First-class attributed point cloud helper (`PointCloudDrawer` / `point-list`). */
export function runDrawPoints(r, pointsOrOpts, opts = {}) {
  if (!r || r.disposed) return null;
  const isCfg = pointsOrOpts && !Array.isArray(pointsOrOpts) && !ArrayBuffer.isView(pointsOrOpts) && typeof pointsOrOpts === 'object';
  const cfg = isCfg ? { ...pointsOrOpts, ...(opts ?? {}) } : { ...(opts ?? {}), positions: pointsOrOpts };
  const id = String(cfg.id ?? `points_${++_pointAutoId}`);
  const rawPos = cfg.positions;
  const positions = rawPos instanceof Float32Array
    ? rawPos
    : Float32Array.from(Array.isArray(rawPos) ? rawPos.flat() : rawPos ?? []);
  const vertexCount = Math.floor(positions.length / 3);
  if (vertexCount <= 0) return id;
  const mesh = {
    positions,
    vertexCount,
    topology: 'point-list',
    ...(cfg.colors ? { colors: cfg.colors instanceof Uint8Array || cfg.colors instanceof Float32Array ? cfg.colors : Float32Array.from(cfg.colors) } : null),
    ...(cfg.sizes ? { sizes: cfg.sizes instanceof Float32Array ? cfg.sizes : Float32Array.from(cfg.sizes) } : null),
  };
  const material = {
    color: cfg.color ?? '#ffffff',
    unlit: true,
    pointSize: cfg.size ?? 4,
    sizeAttenuation: Boolean(cfg.sizeAttenuation),
    pointShape: cfg.shape ?? 'disc',
    ...(cfg.opacity !== undefined ? { opacity: cfg.opacity } : null),
    ...(cfg.texture !== undefined ? { baseColorTexture: cfg.texture } : null),
    ...(cfg.blending !== undefined ? { blending: cfg.blending } : null),
    ...(cfg.blend !== undefined ? { blend: cfg.blend } : null),
    ...(cfg.depthTest !== undefined ? { depthTest: cfg.depthTest } : null),
    ...(cfg.depthWrite !== undefined ? { depthWrite: cfg.depthWrite } : null),
  };
  const existing = r._world?.records?.find?.(id);
  if (existing) {
    if (existing.mesh?.vertices === vertexCount) runUpdateMeshVertices(r, id, mesh);
    else r.setMesh?.(id, mesh);
    r.updateMaterial?.(id, material);
    if (cfg.transform) r.updateTransform?.(id, cfg.transform);
  } else {
    r.addObject?.({ id, mesh, material, transform: cfg.transform, castShadow: false, receiveShadow: false });
  }
  return id;
}

const SPRITE_QUAD_POS = /* @__PURE__ */ new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]);
const SPRITE_QUAD_NRM = /* @__PURE__ */ new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
const SPRITE_QUAD_UV = /* @__PURE__ */ new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]);
const SPRITE_QUAD_IDX = /* @__PURE__ */ new Uint16Array([0, 1, 2, 0, 2, 3]);

/** Wave 5 Primitive 2: First-class camera-facing `Sprite` helper (`SpriteDrawer` / `billboard`). */
export function runAddSprite(r, id, opts = {}) {
  if (!r || r.disposed) return null;
  const key = String(id ?? `sprite_${++_pointAutoId}`);
  const o = opts ?? {};
  const sc = o.scale == null ? [1, 1, 1]
    : typeof o.scale === 'number' ? [o.scale, o.scale, 1]
    : [o.scale[0] ?? 1, o.scale[1] ?? o.scale[0] ?? 1, o.scale[2] ?? 1];
  const transform = { pos: o.pos ?? [0, 0, 0], scale: sc };
  const mesh = {
    positions: SPRITE_QUAD_POS,
    normals: SPRITE_QUAD_NRM,
    uvs: SPRITE_QUAD_UV,
    indices: SPRITE_QUAD_IDX,
    topology: 'sprite',
  };
  const material = {
    color: o.color ?? '#ffffff',
    unlit: true,
    doubleSided: true,
    billboard: o.cylindrical ? 'cylindrical' : true,
    spriteRotation: Number(o.rotation) || 0,
    spriteCenter: o.center ? [o.center[0] ?? 0.5, o.center[1] ?? 0.5] : [0.5, 0.5],
    sizeAttenuation: o.sizeAttenuation !== false,
    ...(o.opacity !== undefined ? { opacity: o.opacity } : null),
    ...(o.texture !== undefined ? { baseColorTexture: o.texture } : null),
    ...(o.uvOffset !== undefined ? { uvOffset: o.uvOffset } : null),
    ...(o.uvScale !== undefined ? { uvScale: o.uvScale } : null),
    ...(o.alphaCutoff !== undefined ? { alphaCutoff: o.alphaCutoff } : null),
    ...(o.blending !== undefined ? { blending: o.blending } : null),
    ...(o.blend !== undefined ? { blend: o.blend } : null),
    ...(o.depthTest !== undefined ? { depthTest: o.depthTest } : null),
    ...(o.depthWrite !== undefined ? { depthWrite: o.depthWrite } : null),
  };
  const existing = r._world?.records?.find?.(key);
  if (existing) {
    r.updateTransform?.(key, transform);
    r.updateMaterial?.(key, material);
  } else {
    r.addObject?.({ id: key, mesh, material, transform, castShadow: false, receiveShadow: false });
  }
  return key;
}

/** Wave 5 Primitive 3: Scene-wide user clip planes (`<= 6` normalized `[nx, ny, nz, d]` planes, Float64 RTE shifted in `_writeFrame`). */
export function runSetClipPlanes(r, planes) {
  if (!r || r.disposed) return null;
  const list = Array.isArray(planes) ? planes : [];
  if (list.length > 6) warnOnce(`setClipPlanes: received ${list.length} planes; baseline WebGPU 1.0 supports up to 6 active clip planes per frame.`);
  const normalized = [];
  for (let i = 0; i < Math.min(6, list.length); i++) {
    const p = list[i];
    if (!p) continue;
    let nx, ny, nz, d;
    if (Array.isArray(p) || ArrayBuffer.isView(p)) {
      nx = Number(p[0]) || 0; ny = Number(p[1]) || 0; nz = Number(p[2]) || 0; d = Number(p[3]) || 0;
    } else if (p.normal) {
      nx = Number(p.normal[0] ?? p.normal.x) || 0;
      ny = Number(p.normal[1] ?? p.normal.y) || 0;
      nz = Number(p.normal[2] ?? p.normal.z) || 0;
      d = Number(p.constant) || 0;
    } else continue;
    const len = Math.hypot(nx, ny, nz);
    if (!(len > 1e-8)) continue;
    normalized.push([nx / len, ny / len, nz / len, d / len]);
  }
  const hadClip = Boolean(r._clipPlanes?.length);
  r._clipPlanes = normalized.length ? normalized : null;
  if (r._live) r._live.clipPlanes = r._clipPlanes ? r._clipPlanes.map((p) => [...p]) : null;
  if (Boolean(r._clipPlanes?.length) !== hadClip) r._invalidateBundles?.();
  const clipBit = traitBits({ CLIP: 1 });
  if (clipBit > 0 && clipBit < 0x40000000 && r._world && r._pipes) {
    if (r._clipPlanes) r._world.traits |= clipBit;
    if (r._pipes.traits !== r._world.traits) {
      r._pipes.traits = r._world.traits;
      r._invalidateBundles?.();
    }
  }
  r.opts?.onNeedsFrame?.();
  return r._clipPlanes;
}

/** Wave 5 Primitive 4: Synchronous 6-face right-handed cubemap capture + optional GPU FIS PMREM & L2 SH. */
export function runRenderToCubemap(r, position, timeSec = 0, opts = {}) {
  return runRenderToCubemapOp(r, position, timeSec, opts);
}

/** Wave 5 Primitive 4: Live BPCEM local reflection probes setup & auto-bake. */
export function runSetReflectionProbes(r, probes) {
  return runExtOp(r, 'reflectionProbes', probes);
}

/** Wave 5 Primitive 4: Re-bake all (or selected `ids`) local reflection probes on demand. */
export async function runBakeReflectionProbes(r, ids = null) {
  if (!r || r.disposed || r.deviceLost) return 0;
  if (!r._ext && r._extLoading) await r._extLoading;
  return bakeReflectionProbesOp(r, r._ext?.state?.reflectionProbes, ids);
}

/** Wave 5 Primitive 2: Lazy loader for `PointCloudDrawer` & `SpriteDrawer` (`./point-cloud.mjs`). */
export function loadPointCloudOp(r) {
  const d = r.device;
  return import('./point-cloud.mjs').then((mod) => {
    if (r.disposed || r.device !== d || !r._pipes) return null;
    if (mod.PointCloudDrawer) {
      r._pointCloud = r._registerCache(new mod.PointCloudDrawer(d, r._pipes.layouts.mainScene, r._settings.msaa, r.swapFormat));
      r._pointCloud.setPickLayout?.(r._pipes.layouts.pk);
    }
    if (mod.SpriteDrawer) {
      r._sprites = r._registerCache(new mod.SpriteDrawer(d, r._pipes.layouts.mainScene, r._settings.msaa, r.swapFormat));
      r._sprites.setPickLayout?.(r._pipes.layouts.pk);
    }
    r._invalidateBundles?.();
    r.opts?.onNeedsFrame?.();
    return { pointCloud: r._pointCloud, sprites: r._sprites };
  }).catch((e) => { r._pointCloudLoading = null; r._reportWarning('point-cloud-load-failed', e?.message ?? String(e), e); return null; });
}

// ============================================================================
// Wave 6 Lane 6B Ops (Lightmap WGSL, Light Cookies/IES @group(3), Planar
// Mirrors, Live External/Video Textures, Clip-Plane Packing & Selection Outline)
// ============================================================================

const PBR_VSOUT_BASE = 'struct PbrVsOut{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)materialId:u32,@location(6)@interpolate(flat)pickId:u32,@location(7)@interpolate(flat)instSeed:f32};';
const PBR_VSOUT_UV1 = 'struct PbrVsOut{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)materialId:u32,@location(6)@interpolate(flat)pickId:u32,@location(7)@interpolate(flat)instSeed:f32,@location(8)uv1:vec2f};';
const PV_CALL_BASE = 'let pv=PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.materialId,i.pickId,i.instSeed);';
const PV_CALL_UV1 = 'let pv=PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.materialId,i.pickId,i.instSeed,i.uv1);';

/** Inject Wave 6 B3 UV2 lightmap WGSL into PBR shaders (0 B in eager /gpu and /meshlet; 0 ALU when G4_LIGHTMAP == false). */
export function injectLightmapWgsl(code) {
  if (!code || !code.includes('/*G4_LIGHTMAP*/')) return code;
  const hasUv1 = code.includes(PV_CALL_BASE) && code.includes(PBR_VSOUT_BASE);
  let out = code;
  if (hasUv1) out = out.replace(PBR_VSOUT_BASE, PBR_VSOUT_UV1).replace(PV_CALL_BASE, PV_CALL_UV1);
  const uvExpr = hasUv1 ? 'select(i.uv1,i.uv,(lF&4u)!=0u)' : 'i.uv';
  const body = `if(G4_LIGHTMAP){let lb=i.materialId*16u;if(lb+15u<arrayLength(&matExt)){let lF=u32(round(max(matExt[lb+3u].w,0.0)));let lO=lF&3u;let lI=matExt[lb+3u].z;let lL=i32(round(m.texMapping.x));let lEx=(mf0&16u)!=0u;let lMx=select(textureNumLayers(albedoTex),textureNumLayers(extAlbedoTex),lEx);if(lO>0u&&lL>=0&&u32(lL)+lO<lMx){let lR=matExt[lb+7u].w;let lS0=matExt[lb+11u].zw;let lS=select(lS0,vec2f(1.0),dot(lS0,lS0)<1e-8);let lP=${uvExpr}*lS;var lU=lP+matExt[lb+9u].zw;if(abs(lR)>1e-6){let lc=cos(lR);let ls=sin(lR);lU=vec2f(lP.x*lc+lP.y*ls,lP.y*lc-lP.x*ls)+matExt[lb+9u].zw;}var lC=vec3f(0.0);if(lEx){lC=textureSampleLevel(extAlbedoTex,texSampler,lU,u32(lL)+lO,0.0).rgb;}else{lC=textureSampleLevel(albedoTex,texSampler,lU,u32(lL)+lO,0.0).rgb;}let lD=al*(1.0-mt)*lC*(lI*INV_PI);if((lF&8u)!=0u){indRd=lD;}else{indRd+=lD;}}}}`;
  return out.replace('/*G4_LIGHTMAP*/', body);
}

/** Pack scene + per-material clip planes into frame uniform slots 324..351 (moved out of eager renderer.mjs for /gpu budget). */
export function packClipPlanesOp(r, ox, oy, oz, useRte) {
  const f = r._fF, u = r._fU, cp = r._clipPlanes?.length ? r._clipPlanes.slice(0, 6) : [];
  const sceneMask = cp.length ? (1 << cp.length) - 1 : 0, byS = r._world?.bySource, mf = r._world?.materials?.f32;
  let dirty = false;
  if (byS) for (const me of byS.values()) {
    let mask = 0;
    if ((me.users > 0 || me.declared) && me.look?.clipPlanes?.length) for (const p of me.look.clipPlanes) {
      let i = cp.findIndex((q) => Math.abs(q[0] - p[0]) + Math.abs(q[1] - p[1]) + Math.abs(q[2] - p[2]) + Math.abs(q[3] - p[3]) < 1e-5);
      if (i < 0 && cp.length < 6) i = cp.push(p) - 1;
      if (i >= 0) mask |= 1 << i;
    }
    if (mask !== (me._clipMask ?? 0)) {
      me._clipMask = mask;
      if (me.slot >= 0 && mf) { const o = me.slot * 40 + 38; mf[o] = ((mf[o] | 0) & ~(63 << 16)) | (mask << 16); r._world.materials.touch(me.slot); dirty = true; }
    }
  }
  if (dirty) r._world.materials.flush();
  u[324] = cp.length; u[325] = sceneMask; u[326] = u[327] = 0;
  f.fill(0, 328, 352);
  for (let i = 0; i < cp.length; i++) { const p = cp[i]; f.set([p[0], p[1], p[2], useRte ? p[3] + p[0] * ox + p[1] * oy + p[2] * oz : p[3]], 328 + i * 4); }
}

/** Wave 6 B4/B2: Pre-warm or sync `@group(3)` LightCookieSystem before frame 0 so initial `setScene()` has zero blank frames. */
export function prepLightExtOp(r) {
  const want = hasLightExt(r._settings.lights, r._settings.environment);
  r._hasLightExt = want;
  if (!want) return null;
  if (r._lightCookies) {
    r._bg.lightExt = r._lightCookies.sync(r._settings.lights, r._settings.environment, r._rteActive ? r._rteOrigin : null, r._world);
    r._pipes?.rememberGroup3?.(r._pipes.layouts.lightExt, r._bg.lightExt);
    return null;
  }
  return r._loadOp('_lightCookies', '_lightCookiesLoading', 'loadLightCookiesOp');
}

/** Wave 6 B4/B2: Lazy load `LightCookieSystem` (`./light-cookies.mjs`) & install `@group(3)` injector. */
export function loadLightCookiesOp(r) {
  const d = r.device;
  return import('./light-cookies.mjs').then(async (mod) => {
    if (r.disposed || r.device !== d || !r._pipes) return null;
    r._lightCookiesMod = mod;
    r._pipes.setLightExtInjector(mod.injectLightExtWgsl);
    r._lightCookies = r._registerCache(new mod.LightCookieSystem(d, r._pipes.layouts.lightExt, {
      onReady: () => { r._lightsDirty = true; r.opts.onNeedsFrame?.(); },
    }));
    const bg = r._lightCookies.sync(r._settings.lights, r._settings.environment, r._rteActive ? r._rteOrigin : null, r._world);
    if (bg) { r._bg.lightExt = bg; r._pipes.rememberGroup3(r._pipes.layouts.lightExt, bg); }
    if (r._world && r._pipes) {
      r._world.traits = r._computeSceneTraits(r._world);
      r._pipes.traits = r._world.traits;
      r._invalidateBundles();
      const active = r._activeTrimPipes();
      for (const arr of [r._world.lists.blend, r._world.lists.wboit, r._world.lists.overlay]) {
        if (arr) for (const it of arr) if (it.pipe && r._pipes.isTrimmable(it.pipe) && !active.includes(it.pipe)) active.push(it.pipe);
      }
      if (active.length) await r._pipes.ensureTrimmed(active, r._world.traits);
    }
    r.opts.onNeedsFrame?.();
    return r._lightCookies;
  }).catch((e) => { r._lightCookiesLoading = null; r._reportWarning('light-cookies-load-failed', e?.message ?? String(e), e); return null; });
}

/** Wave 6 B1: Lazy `LiveTextureManager` loader & `createExternalTexture` / `updateTexture` hooks (`./video-textures.mjs`). */
async function ensureLiveTex(r) {
  if (r._liveTex) return r._liveTex;
  const d = r.device;
  if (!d || r.disposed || r.deviceLost) return null;
  r._liveTexLoading ??= import('./video-textures.mjs').then((mod) => {
    if (r.disposed || r.device !== d) return null;
    const mgr = typeof mod.createLiveTextureManager === 'function' ? mod.createLiveTextureManager(d) : new mod.LiveTextureManager(d);
    r._liveTex = mgr;
    return mgr;
  }, (e) => { r._liveTexLoading = null; r._reportWarning('video-textures-load-failed', e?.message ?? String(e), e); return null; });
  return r._liveTexLoading;
}

export async function runCreateExternalTexture(r, source, opts = {}) {
  if (!r || r.disposed || r.deviceLost) return null;
  const mgr = await ensureLiveTex(r);
  if (!mgr || r.disposed) return null;
  const handle = mgr.createExternalTexture(source, opts);
  r.opts?.onNeedsFrame?.();
  return handle;
}

export async function runUpdateTexture(r, targetOrSource, slot = null) {
  if (!r || r.disposed || r.deviceLost) return false;
  const mgr = await ensureLiveTex(r);
  if (!mgr || r.disposed) return false;
  const ok = await mgr.updateTexture(targetOrSource, slot, r._world);
  if (ok) r.opts?.onNeedsFrame?.();
  return Boolean(ok);
}

/** Wave 6 B5: Lazy `PlanarMirrorManager` hooks (`./planar-mirror.mjs`). */
export async function runCreatePlanarReflection(r, opts = {}) {
  if (!r || r.disposed || r.deviceLost) return null;
  const mod = await import('./planar-mirror.mjs');
  if (r.disposed || r.deviceLost) return null;
  return mod.createPlanarReflection(r, opts);
}

export async function runAddPlanarMirror(r, id, opts = {}) {
  if (!r || r.disposed || r.deviceLost) return null;
  const mod = await import('./planar-mirror.mjs');
  if (r.disposed || r.deviceLost) return null;
  return mod.addPlanarMirror(r, id, opts);
}

/** Wave 6 B7: Lazy JFA selection outline pass (`./style-toon.mjs`, 0 cost when selection is empty). */
export async function runSetSelection(r, ids, opts = {}) {
  if (!r || r.disposed) return null;
  const list = ids == null ? [] : typeof ids === 'string' ? [ids] : [...ids].filter(Boolean);
  if (list.length === 0) {
    r._selectionIds = null;
    r._selectionOpts = null;
    if (r._live) r._live.selection = null;
    r._selectionPass?.destroy?.();
    r._selectionPass = null;
    r.opts?.onNeedsFrame?.();
    return null;
  }
  const idSet = new Set(list.map(String));
  r._selectionIds = idSet;
  r._selectionOpts = { ...(opts ?? {}) };
  if (r._live) r._live.selection = { ids: [...idSet], opts: { ...r._selectionOpts } };
  if (!r.device || r.deviceLost) return idSet;
  r._ensureOptionalTargets(true);
  const dev = r.device;
  try {
    const mod = await import('./style-toon.mjs');
    if (r.disposed || r.deviceLost || r.device !== dev || !r._selectionIds?.size) return null;
    if (!r._selectionPass) {
      const PassCtor = mod.SelectionOutlinePass;
      if (typeof mod.createSelectionOutlinePass === 'function') {
        r._selectionPass = r._registerCache(mod.createSelectionOutlinePass(dev, r.width, r.height, r._selectionOpts));
      } else if (typeof PassCtor === 'function') {
        r._selectionPass = r._registerCache(new PassCtor(dev, r.width, r.height, r._selectionOpts));
      }
    }
    r._selectionPass?.setSelection?.(r._selectionIds, r._selectionOpts);
    r._selectionPass?.configure?.(r._selectionOpts);
    r._pipes?.start?.(['pk', 'pkCW', 'pkC', 'pkS', 'pkSCW', 'pkSC']);
    r.opts?.onNeedsFrame?.();
  } catch (e) {
    r._reportWarning('selection-outline-load-failed', e?.message ?? String(e), e);
  }
  return idSet;
}

/** Cold `_boot()` GPU resource setup moved to lazy `renderer-ops.mjs` (`opsMod` is already loaded by `_openDevice`). */
export function bootResourcesOp(r, d, s) {
  const single = (rgba) => {
    const texture = d.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    d.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
    return { texture, view: texture.createView({ dimension: '2d-array' }) };
  };
  r._plain = { albedo: single([255, 255, 255, 255]), normal: single([128, 128, 255, 255]), orm: single([255, 255, 255, 255]) };
  const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const DEPTH = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, smooth = { magFilter: 'linear', minFilter: 'linear' };
  const clamped = { ...smooth, addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' };
  r._sRep = d.createSampler({ ...smooth, mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: s.anisotropy ?? 4 });
  r._sClm = d.createSampler({ ...clamped, mipmapFilter: 'linear' });
  r._sCmp = d.createSampler({ ...clamped, compare: 'less-equal' });
  for (const [k, sz, u, lb] of [
    ['_frameBuffer', FRAME_UNIFORM_BYTES, UNIFORM, 'frame-uniforms'],
    ['_lightMatrixBuffer', MAX_LOCAL_SHADOWS * 64, UNIFORM, 'local-shadow-mats'], ['_lightBuffer', MAX_CLUSTER_LIGHTS * 64, STORAGE, 'cluster-lights'],
    ['_clusterBuffer', CLUSTER_TOTAL_GRID_ENTRIES * 8, STORAGE, 'cluster-grid'], ['_clusterList', (CLUSTER_PICK_MASK_OFFSET + 1) * 4, STORAGE, 'cluster-indices'],
    ['_pickBuffer', 256, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'pick-readback'], ['_ddgiFallbackBuf', 144, UNIFORM, 'ddgi-fallback'],
  ]) r[k] = r._buffer(sz, u, null, lb);
  r._blurBuffer = r._bloomBuffer = null;
  const cascades = new Uint32Array((MAX_SUN_CASCADES + MAX_LOCAL_SHADOWS) * 64);
  for (let k = 0; k < MAX_SUN_CASCADES + MAX_LOCAL_SHADOWS; k++) cascades[k * 64] = k;
  r._cascadeBuffer = r._buffer(cascades.byteLength, UNIFORM, cascades, 'shadow-cascades');
  const sunLayers = s.sunCascades ?? 2;
  r._sunShadow = r._texture(s.shadows ? r._shadowSize : 1, s.shadows ? r._shadowSize : 1, 'depth16unorm', DEPTH, 1, sunLayers, 'sun-shadow-map');
  r._localShadow = r._texture(1, 1, 'depth16unorm', DEPTH, 1, 1, 'local-shadow-map');
  r._sunSlices = r._slices(r._sunShadow, sunLayers); r._localShadowSlices = null;
  r._lightsDirty = true; r._localShadows = 0; r._prevViewProj = null;
}

// The unused final uniform record carries a conservative box for short
// local-light lists. Only a negative range marks a box. spotExtra.w stays
// zero so the record is also a disabled lamp to every other shader.
function packUniformLightBounds(data, count) {
  if (count >= MAX_UNIFORM_LIGHTS) return;
  const base = (MAX_UNIFORM_LIGHTS - 1) * 16;
  data.fill(0, base, base + 8);
  if (count < 2) return;
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < count * 16; i += 16) {
    if (data[i + 15] < 0.5) continue;
    if (data[i + 15] > 1.5) return; // Directional illumination has no finite range.
    // Use the same rebased f32 positions and minimum radius as evPtFast.
    // Expand outwards to cover rounding in the box, difference and dot product.
    const x = data[i], y = data[i + 1], z = data[i + 2], range = Math.max(data[i + 3], 0.25);
    const scale = Math.max(Math.abs(x), Math.abs(y), Math.abs(z), range);
    if (!(scale < 1e19)) return; // Unrepresentable or unsafe f32 squared distance.
    const reach = range + scale * 2e-6;
    x0 = Math.min(x0, x - reach); y0 = Math.min(y0, y - reach); z0 = Math.min(z0, z - reach);
    x1 = Math.max(x1, x + reach); y1 = Math.max(y1, y + reach); z1 = Math.max(z1, z + reach);
  }
  if (x0 === Infinity) return;
  data[base] = x0; data[base + 1] = y0; data[base + 2] = z0; data[base + 3] = -1;
  data[base + 4] = x1; data[base + 5] = y1; data[base + 6] = z1;
}

/** Cold `_writeLights()` moved to lazy `renderer-ops.mjs` (runs synchronously via `opsMod`). */
export function writeLightsOp(r, localShadowSize = 512) {
  const { lights, shadows, environment } = r._settings, q = r.device.queue;
  r._lightsDirty = false;
  const prevLocal = r._localShadows;
  let used = packLights(lights, shadows, r._lightData, r._lightMatrices, r._rteOrigin, r._localShadowMasks);
  const alMgr = r._ext?.state?.areaLights;
  if (alMgr && !alMgr.disposed) {
    const rte = r._rteActive ? r._rteOrigin : null;
    const alUsed = alMgr.syncSurface(rte, shadows ? { matrices: r._lightMatrices, sliceMasks: r._localShadowMasks, startSlice: used, maxSlices: MAX_LOCAL_SHADOWS } : null);
    if (shadows && alUsed > used) used = alUsed;
  }
  r._localShadows = used;
  packUniformLightBounds(r._lightData, lights.length);
  if ((prevLocal === 0) !== (r._localShadows === 0)) r._syncSimpleFlags();
  if (r._localShadows) {
    if (!r._localShadowSlices) {
      r._localShadow.destroy();
      r._localShadow = r._texture(localShadowSize, localShadowSize, 'depth16unorm', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, 1, MAX_LOCAL_SHADOWS, 'local-shadow-map');
      r._localShadowSlices = r._slices(r._localShadow, MAX_LOCAL_SHADOWS);
      r._localShadowInvalid = true;
      r._bind();
    }
    q.writeBuffer(r._lightMatrixBuffer, 0, r._lightMatrices);
    r._uploadBytesFrame += r._lightMatrices.byteLength;
  }
  if (lights.length > MAX_UNIFORM_LIGHTS) {
    q.writeBuffer(r._lightBuffer, 0, r._lightData, 0, lights.length * 16);
    r._uploadBytesFrame += lights.length * 64;
  }
  r._hasLightExt = hasLightExt(lights, environment);
  if (r._hasLightExt) {
    if (r._lightCookies) {
      const prev = r._bg.lightExt;
      r._bg.lightExt = r._lightCookies.sync(lights, environment, r._rteActive ? r._rteOrigin : null, r._world);
      if (r._bg.lightExt !== prev) {
        r._pipes?.rememberGroup3?.(r._pipes.layouts.lightExt, r._bg.lightExt);
        r._invalidateBundles();
      }
    } else r._loadOp('_lightCookies', '_lightCookiesLoading', 'loadLightCookiesOp');
  }
}

// CPU-fed compact scatter windows reserve spare slots for dense areas.
// A zero uniform scale collapses the whole object. Ignore only the unused
// suffix, retaining record indices and holes, including mirrored instances.
export function shadowDrawCount(s) {
  let n = s.count;
  if (s.words) while (n && !(s.words[n * 8 - 5] & 0x7fffffff)) n--;
  return n;
}

/** Cold `_drawShadow()` moved to lazy `renderer-ops.mjs` (runs synchronously via `opsMod`). */
export function drawShadowOp(r, enc, slot, view, ctx, planes = null, prefiltered = null, layerMask = null) {
  const isSun = slot < MAX_SUN_CASCADES;
  const shPlanes = planes ?? (isSun ? r._sunPlanes[slot] : null);
  const outerMask = slot === 1 ? r._settings.environment?.shadowBounds?.landscape?.layerMask : null;
  const shMask = (layerMask ?? outerMask ?? (isSun ? (r._settings.environment?.sunLayerMask ?? 1) : 1)) >>> 0;
  let drawList = prefiltered, allVisible = false;
  if (!drawList) {
    if (shPlanes) {
      const res = filterShadowItemsOp(r, r._world.lists.shadow, shPlanes, r._shVisTmp, shMask);
      drawList = r._shVisTmp; allVisible = res.allVisible;
      if (isSun) r._shadowStats.sunCulled += res.culled;
    } else {
      drawList = r._world.lists.shadow; allVisible = true;
    }
  }
  const p = enc.beginRenderPass({
    label: isSun ? `sun-shadow-c${slot}` : `local-shadow-${slot - MAX_SUN_CASCADES}`,
    ...(r._tsWrites(slot === 0 ? 'shadow0' : slot === 1 ? 'shadow1' : null) ?? {}),
    colorAttachments: [], depthStencilAttachment: { view, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  const bgSh = r._bg.shadow[slot];
  let calls = isSun && allVisible ? r._tryExecuteBundle(p, slot, r._world.lists.shadow, [], 1, bgSh, false, shMask) : -1;
  if (calls < 0) {
    p.setBindGroup(0, bgSh);
    calls = r._draw(p, drawList, false, null, false, { isShadow: true, layerMask: shMask });
  }
  const ox = r._rteActive ? r._rteOrigin[0] : 0, oy = r._rteActive ? r._rteOrigin[1] : 0, oz = r._rteActive ? r._rteOrigin[2] : 0;
  const trim = slot === 0 && r._settings.environment?.shadowBounds?.landscape && !r._working('compute').length;
  const clipSh = r.hasClipPlanes;
  const farSlot = isSun && r._activeSunCascades > 1 && slot === r._activeSunCascades - 1;
  calls += r._drawScatter(
    p,
    (s) => ((((s.obj?.shadowLayerMask ?? s.layerMask ?? 1) & shMask) === 0) || (farSlot && s.mesh.bounds.radius < r._farTexel * 0.5) || (shPlanes && !scatterInFrustumOp(s, shPlanes, ox, oy, oz)) ? null : (clipSh ? clipShadowPipe(s.shadow) : s.shadow)),
    (s, pipe) => {
      const count = trim ? shadowDrawCount(s) : s.count;
      if (!count) return false;
      if (!bindPipelineGroups23(p, r._pipes, pipe, s.uniformGroup, r._bg.empty, null)) return false;
      p.setBindGroup(1, s.shadowGroup);
      p.drawIndexed(s.mesh.count, count, s.mesh.firstIndex, s.mesh.baseVertex, 0);
    },
  );
  if (isSun) for (const c of r._working('shadow')) {
    p.setPipeline(c.pipeline);
    c.draw?.(p, { ...ctx, cascadeIndex: slot, shadowViewProj: r._sunMatrices[slot], shadowFrustumPlanes: r._sunPlanes[slot], pipeline: c.pipeline, resources: c.resources }); calls++;
  }
  p.end();
  return calls;
}

// ============================================================================
// PR 0.5 Ops: Lazy Curve-Expanded Strands, 4-Layer DOM @group(3) & resetHistory
// ============================================================================

function ensureDomLayoutsOp(r) {
  const pipes = r._pipes;
  if (!pipes) return null;
  pipes.ensureGroup3Layout(2);
  pipes.ensureGroup3Layout(3);
  return pipes.layouts;
}

function getContactDepthViewOp(r) {
  if (r._rt?.odv) return r._rt.odv;
  if (!r._plain) return null;
  if (!r._plain.depth && r.device) {
    const texture = r.device.createTexture({
      label: 'plain-contact-depth',
      size: [1, 1, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    r._plain.depth = { texture, view: texture.createView() };
  }
  return r._plain.depth?.view ?? null;
}

/** Synchronize surface-shader contact-shadow active flag with `contactShadows` option and sun elevation (`sunIntensity > 0`). */
export function syncContactShadowStateOp(r) {
  const pipes = r?._pipes;
  if (!pipes) return false;
  const s = r._settings;
  const want = Boolean(s.contactShadows && s.aov === 0 && s.environment.sunIntensity > 1e-4);
  if (Boolean(pipes._contactShadowActive) === want) return false;
  pipes.setContactShadowActive(want);
  if (r._world) r._world._contactShadowActive = want;
  r._invalidateBundles();
  return true;
}

/** Unified `@group(3)` bind group combining `lightExt` (0..3), 4-layer DOM `domVis` (4..7), contact-shadow depth (8), surface area lights (9..10), `u_decals` (11), local reflection probes (12..13), and scatter sky map (14..15). */
export function getGroup3BgOp(r, lightExtBit) {
  const bg = r._bg, pipes = r._pipes;
  if (!bg || !pipes || !r.device) return null;
  const useLx = Boolean(bg.lightExt && r._lightCookies && !r._lightCookies.disposed && (pipes.traits & lightExtBit));
  const useSv = Boolean(pipes._sunVisActive && r._strands && !r._strands.disposed);
  const useCs = Boolean(pipes._contactShadowActive);
  const mgr = r._ext?.state?.areaLights;
  const useAl = Boolean(r._areaLightsActive && mgr && !mgr.disposed && mgr.count > 0);
  const useDc = Boolean(pipes._decalsActive && r._ext?.decalUniformBuffer);
  const rp = r._ext?.state?.reflectionProbes;
  const useLp = Boolean(!useLx && r._localProbesActive && rp?.pool?.count > 0 && rp.pass && !rp.pass.disposed && rp.pass.probeEnvView && rp.pool.gpuBuffer);
  const mode = (useLx ? 1 : 0) | (useSv ? 2 : 0) | (useCs ? 4 : 0) | (useAl ? (8 | 16) : 0) | (useDc ? 32 : 0) | (useLp ? 64 : 0);
  if (!mode) return null;
  if (useSv) ensureDomLayoutsOp(r);
  const layout = pipes.ensureGroup3Layout(mode);
  return layout ? getGroup3ForLayoutOp(r, layout) : null;
}

/** Resolve a live `@group(3)` bind group matching exact `layout`, keeping the last valid group per layout until its pipelines or resources are gone. */
export function getGroup3ForLayoutOp(r, layout, opts = null) {
  const bg = r._bg, pipes = r._pipes;
  if (!layout || !bg || !pipes || !r.device) return null;
  const l = pipes.layouts;
  const mask = pipes._g3MaskOf?.get(layout) ?? (layout === l.lightExt ? 1 : layout === l.domVis ? 2 : layout === l.lxDomVis ? 3 : layout === l.csVis ? 4 : layout === l.decals ? 32 : layout === l.localProbes ? 64 : layout === l.scatterSky ? 128 : 0);
  if (!mask) return pipes.getCachedGroup3(layout);
  if (mask === 1) {
    if (!r._lightCookies || r._lightCookies.disposed) return pipes.rememberGroup3(layout, null);
    const cur = r._lightCookies.getBindGroup?.() ?? bg.lightExt ?? null;
    if (cur) { bg.lightExt = cur; return pipes.rememberGroup3(layout, cur); }
    return pipes.getCachedGroup3(layout);
  }
  const needLx = (mask & 1) !== 0, needSv = (mask & 2) !== 0, needCs = (mask & 4) !== 0, needAl = (mask & 8) !== 0, needAlLut = (mask & 16) !== 0, needDc = (mask & 32) !== 0, needLp = (mask & 64) !== 0, needSsm = (mask & 128) !== 0;
  let lcBg = null, lc = null, domEntries = null, csView = null, alMgr = null, alEntries = null, dcBuf = null, lpEntries = null, lpView = null, lpBuf = null, ssmView = null, ssmBuf = null;
  if (needLx) {
    if (!r._lightCookies || r._lightCookies.disposed) return pipes.rememberGroup3(layout, null);
    lc = r._lightCookies; lcBg = lc.getBindGroup?.() ?? bg.lightExt ?? null;
    if (!lcBg || !lc._lightExtBuf || !lc._pickMaskBuf || !lc._atlasView || !lc._sampler) return pipes.getCachedGroup3(layout);
    bg.lightExt = lcBg;
  }
  if (needSv) {
    if (!r._strands || r._strands.disposed) return pipes.rememberGroup3(layout, null);
    domEntries = r._strands.getDomEntries();
    if (!domEntries) return pipes.getCachedGroup3(layout);
  }
  if (needCs) {
    csView = getContactDepthViewOp(r);
    if (!csView) return pipes.getCachedGroup3(layout);
  }
  if (needAl) {
    alMgr = r._ext?.state?.areaLights;
    if (!alMgr || alMgr.disposed) return pipes.rememberGroup3(layout, null);
    alEntries = alMgr.getSurfaceEntries(needAlLut);
    if (!alEntries) return pipes.getCachedGroup3(layout);
  }
  if (needDc) {
    dcBuf = r._ext?.decalUniformBuffer ?? null;
    if (!dcBuf) return pipes.rememberGroup3(layout, null);
  }
  if (needLp) {
    const rp = r._ext?.state?.reflectionProbes;
    if (!rp || !rp.pass || rp.pass.disposed || !rp.pool?.count) return pipes.rememberGroup3(layout, null);
    lpEntries = rp.pass.getSurfaceEntries?.(rp.pool) ?? null;
    if (!lpEntries) return pipes.getCachedGroup3(layout);
    lpView = rp.pass.probeEnvView;
    lpBuf = rp.pool.gpuBuffer;
  }
  const ssmOff = Boolean(needSsm && opts?.scatterSky === false);
  if (needSsm) {
    const sg = r._scatterSkyGpu;
    if (!sg || sg.disposed || !sg.view || !sg.activeUniBuf || !sg.disabledUniBuf) return pipes.rememberGroup3(layout, null);
    ssmView = sg.view;
    ssmBuf = ssmOff ? sg.disabledUniBuf : sg.activeUniBuf;
  }
  const cacheKey = ssmOff ? (mask | 256) : mask;
  const cache = (bg._g3Map ??= new Map());
  const prev = cache.get(cacheKey);
  const domRef = needSv ? r._strands : null;
  const alBuf = alMgr?.surfaceBuf ?? null;
  if (!prev || prev.layout !== layout || prev.lcBg !== lcBg || prev.domRef !== domRef || prev.csView !== csView || prev.alMgr !== alMgr || prev.alBuf !== alBuf || prev.dcBuf !== dcBuf || prev.lpView !== lpView || prev.lpBuf !== lpBuf || prev.ssmView !== ssmView || prev.ssmBuf !== ssmBuf) {
    const entries = [];
    if (needLx) {
      entries.push(
        { binding: 0, resource: { buffer: lc._lightExtBuf } },
        { binding: 1, resource: { buffer: lc._pickMaskBuf } },
        { binding: 2, resource: lc._atlasView },
        { binding: 3, resource: lc._sampler },
      );
    }
    if (needSv) entries.push(...domEntries);
    if (needCs) entries.push({ binding: 8, resource: csView });
    if (needAl) entries.push(...alEntries);
    if (needDc) entries.push({ binding: 11, resource: { buffer: dcBuf } });
    if (needLp) entries.push(...lpEntries);
    if (needSsm) {
      entries.push(
        { binding: 14, resource: ssmView },
        { binding: 15, resource: { buffer: ssmBuf } },
      );
    }
    const created = r.device.createBindGroup({ label: `g3-bg-m${mask}${ssmOff ? '-off' : ''}`, layout, entries });
    cache.set(cacheKey, { bg: created, layout, lcBg, domRef, csView, alMgr, alBuf, dcBuf, lpView, lpBuf, ssmView, ssmBuf });
    if (mask === 2) bg.domVis = created;
    else if (mask === 3) bg.lxDomVis = created;
  }
  const outBg = cache.get(cacheKey).bg;
  return ssmOff ? outBg : pipes.rememberGroup3(layout, outBg);
}

/** Lazy bind/upload/clear for opt-in `@group(3) @binding(14..15)` top-down scatter sky-visibility map. */
export async function runSetScatterSkyMap(r, map) {
  if (!r || r.disposed) return null;
  const clearGpu = () => {
    if (r._scatterSkyGpu) {
      r._cacheRegistry?.delete?.(r._scatterSkyGpu);
      r._scatterSkyGpu.destroy();
      r._scatterSkyGpu = null;
    }
  };
  if (!map) {
    clearGpu();
    r._scatterSkyMap = null;
    const wasActive = Boolean(r._scatterSkyActive);
    r._scatterSkyActive = false;
    if (r._live) r._live.scatterSkyMap = null;
    if (r._world) r._world._scatterSkyActive = false;
    if (r._bg?._g3Map) r._bg._g3Map.clear();
    if (r._pipes) {
      if (r._pipes._g3Layouts) {
        for (const [m, lay] of r._pipes._g3Layouts) if (m & 128) r._pipes.rememberGroup3(lay, null);
      }
      r._pipes.setScatterSkyActive(false);
    }
    if (wasActive && r._world && r._pipes) {
      syncFieldExtGroupsOp(r);
      r._invalidateBundles();
    }
    r.opts?.onNeedsFrame?.();
    return null;
  }
  const mod = await import('../bake/scatter-sky-map.mjs');
  if (r.disposed) return null;
  const norm = mod.normalizeScatterSkyMap(map);
  if (!norm) {
    warnOnce('setScatterSkyMap: expected { width, height, bounds: [minX, minZ, maxX, maxZ], data: Uint8Array, strength? }.');
    return runSetScatterSkyMap(r, null);
  }
  r._scatterSkyMap = norm;
  r._scatterSkyInject = mod.injectScatterSkyMapWgsl;
  if (r._live) r._live.scatterSkyMap = norm;
  if (!r.device || r.deviceLost) return norm;

  const d = r.device;
  clearGpu();
  const { width: w, height: h, bounds, data, strength } = norm;
  const texture = d.createTexture({
    label: 'scatter-sky-map',
    size: [w, h, 1],
    format: 'r8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  d.queue.writeTexture({ texture }, data, { bytesPerRow: w, rowsPerImage: h }, [w, h, 1]);
  const invX = 1 / Math.max(bounds[2] - bounds[0], 1e-6);
  const invZ = 1 / Math.max(bounds[3] - bounds[1], 1e-6);
  const activeData = new Float32Array([bounds[0], bounds[1], invX, invZ, strength, 1.0, 0.5 / w, 0.5 / h]);
  const disabledData = new Float32Array(8);
  const activeUniBuf = r._buffer(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, activeData, 'scatter-sky-uni-on');
  const disabledUniBuf = r._buffer(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, disabledData, 'scatter-sky-uni-off');
  const gpuRes = {
    texture,
    view: texture.createView(),
    activeUniBuf,
    disabledUniBuf,
    width: w,
    height: h,
    disposed: false,
    destroy() {
      if (this.disposed) return;
      this.disposed = true;
      try { texture.destroy(); } catch { /* gone with device */ }
      try { activeUniBuf.destroy(); } catch { /* gone with device */ }
      try { disabledUniBuf.destroy(); } catch { /* gone with device */ }
    },
  };
  r._scatterSkyGpu = r._registerCache(gpuRes);
  r._scatterSkyActive = true;
  if (r._world) r._world._scatterSkyActive = true;
  if (r._bg?._g3Map) r._bg._g3Map.clear();
  if (r._pipes) {
    r._pipes.setScatterSkyInjector(mod.injectScatterSkyMapWgsl);
    r._pipes.ensureGroup3Layout(128);
    r._pipes.setScatterSkyActive(true);
    if (r._world) syncFieldExtGroupsOp(r);
    r._invalidateBundles();
    if (r._world?.scatter?.length) {
      const trim = [], plain = [];
      const direct = r._canUseDirectPath(r._world.lists, r._working('render'), {}, null);
      for (const sc of r._world.scatter) {
        const pk = direct && /^pSc[OCD]$/.test(sc.pipe) ? `${sc.pipe}Direct` : sc.pipe;
        if (!pk) continue;
        if (r._pipes.isTrimmable(pk)) trim.push(pk);
        else plain.push(pk);
      }
      const waits = [];
      if (trim.length) waits.push(r._pipes.ensureTrimmed([...new Set(trim)], r._world.traits));
      if (plain.length) waits.push(r._pipes.start([...new Set(plain)]));
      if (waits.length) await Promise.all(waits);
    }
  }
  r.opts?.onNeedsFrame?.();
  return norm;
}

/** Lazily bake a top-down sky-visibility map from the active scene and bind it on this renderer. */
export async function runBakeScatterSkyMap(r, opts = {}) {
  if (!r || r.disposed) return null;
  const mod = await import('../bake/scatter-sky-map.mjs');
  if (r.disposed) return null;
  const scene = r._world?.scene ?? r._pendingScene ?? { objects: [], scatterLayers: [] };
  const baked = await mod.bakeScatterSkyMap(scene, opts);
  if (r.disposed) return baked;
  await runSetScatterSkyMap(r, baked);
  return baked;
}

/** Per-frame sync for surface area lights (re-packs on RTE shift or dirty edits, counts shaded frames). */
export function syncAreaLightsFrameOp(r) {
  const mgr = r._ext?.state?.areaLights;
  if (!mgr || mgr.disposed || !mgr.count) return;
  const ox = r._rteActive ? (Number(r._rteOrigin?.[0]) || 0) : 0;
  const oy = r._rteActive ? (Number(r._rteOrigin?.[1]) || 0) : 0;
  const oz = r._rteActive ? (Number(r._rteOrigin?.[2]) || 0) : 0;
  if (r._rteShifted || mgr._surfaceDirty || ox !== mgr._surfaceOrigin[0] || oy !== mgr._surfaceOrigin[1] || oz !== mgr._surfaceOrigin[2]) {
    r._lightsDirty = true;
    r._writeLights();
  }
  if (!r._aside && r._ext?.stats) r._ext.stats.areaLights++;
}

/** Sync surface area-light shader injection, traits, local shadow slices, and trimmed pipelines. */
export async function syncAreaLightsStateOp(r, mod = null) {
  if (!r || r.disposed) return;
  const mgr = r._ext?.state?.areaLights;
  const wantAl = Boolean(mgr && !mgr.disposed && mgr.count > 0);
  const wantSh = Boolean(wantAl && mgr.hasShadowCasters);
  if (mod?.injectAreaLightWgsl) {
    r._areaLightsInject = mod.injectAreaLightWgsl;
    r._pipes?.setAreaLightInjector?.(mod.injectAreaLightWgsl);
  }
  const changed = r._areaLightsActive !== wantAl || r._hasAreaShadowCasters !== wantSh;
  r._areaLightsActive = wantAl;
  r._hasAreaShadowCasters = wantSh;
  if (r._world) r._world._areaLightsActive = wantAl;
  if (r._bg?._g3Map) r._bg._g3Map.clear();
  if (!wantAl && r._pipes?._g3Layouts) {
    for (const [m, lay] of r._pipes._g3Layouts) if (m & 8) r._pipes.rememberGroup3(lay, null);
  }
  r._lightsDirty = true;
  r._localShadowInvalid = true;
  if (r.device && !r.deviceLost && r._world) {
    r._writeLights();
    r._world.traits = r._computeSceneTraits(r._world);
    if (r._pipes) {
      r._pipes.traits = r._world.traits;
      r._pipes.simpleFlags = r._computeSimpleFlags(r._world);
      if (changed) r._pipes._dropSurfaceReady?.();
    }
    r._invalidateBundles();
    if (changed && r._pipes && r._world.lists) {
      const active = r._activeTrimPipes();
      for (const arr of [r._world.lists.blend, r._world.lists.wboit, r._world.lists.overlay]) {
        if (arr) for (const it of arr) if (it.pipe && r._pipes.isTrimmable(it.pipe) && !active.includes(it.pipe)) active.push(it.pipe);
      }
      if (active.length) await r._pipes.ensureTrimmed(active, r._world.traits);
    }
  }
  r.opts?.onNeedsFrame?.();
}

async function syncDecalsStateOp(r, active, injectFn) {
  if (!r || r.disposed || r.deviceLost || !r._pipes) return;
  if (injectFn) {
    r._decalsInject = injectFn;
    r._pipes.setDecalsInjector(injectFn);
  }
  const want = Boolean(active && r._decalsInject);
  const changed = Boolean(r._pipes._decalsActive) !== want;
  if (want) r._pipes.ensureGroup3Layout(32);
  r._pipes.setDecalsActive(want);
  if (r._bg?._g3Map) r._bg._g3Map.clear();
  if (!want && r._pipes._g3Layouts) {
    for (const [m, lay] of r._pipes._g3Layouts) if (m & 32) r._pipes.rememberGroup3(lay, null);
  }
  r._dcValid = false;
  if (!changed) return;
  r._invalidateBundles();
  if (r._world?.lists) {
    const activePipes = r._activeTrimPipes(r._wantHdr());
    for (const arr of [r._world.lists.blend, r._world.lists.wboit, r._world.lists.overlay]) {
      if (arr) for (const it of arr) if (it.pipe && r._pipes.isTrimmable(it.pipe) && !activePipes.includes(it.pipe)) activePipes.push(it.pipe);
    }
    if (activePipes.length) await r._pipes.ensureTrimmed(activePipes, r._world.traits);
  }
}

async function syncLocalProbesStateOp(r, active, injectFn) {
  if (!r || r.disposed) return;
  if (injectFn) {
    r._localProbesInject = injectFn;
    r._pipes?.setLocalProbeInjector?.(injectFn);
  }
  const rp = r._ext?.state?.reflectionProbes;
  const want = Boolean(active && r._localProbesInject && rp?.pool?.count > 0 && rp.pass && !rp.pass.disposed);
  const changed = Boolean(r._localProbesActive) !== want;
  r._localProbesActive = want;
  if (r._world) r._world._localProbesActive = want;
  if (want) r._pipes?.ensureGroup3Layout?.(64);
  if (r._bg?._g3Map) r._bg._g3Map.clear();
  if (!want && r._pipes?._g3Layouts) {
    for (const [m, lay] of r._pipes._g3Layouts) if (m & 64) r._pipes.rememberGroup3(lay, null);
  }
  if (r.device && !r.deviceLost && r._world && r._pipes) {
    r._syncGbufState?.();
    r._world.traits = r._computeSceneTraits(r._world);
    r._pipes.traits = r._world.traits;
    if (changed) {
      r._pipes._dropSurfaceReady?.();
      r._pipes.rtts?.clear?.();
      r._invalidateBundles();
    }
    syncFieldExtGroupsOp(r);
    if (changed && r._world.lists) {
      const activePipes = r._activeTrimPipes(r._wantHdr());
      for (const arr of [r._world.lists.blend, r._world.lists.wboit, r._world.lists.overlay]) {
        if (arr) for (const it of arr) if (it.pipe && r._pipes.isTrimmable(it.pipe) && !activePipes.includes(it.pipe)) activePipes.push(it.pipe);
      }
      if (activePipes.length) await r._pipes.ensureTrimmed(activePipes, r._world.traits);
    }
  }
  r.opts?.onNeedsFrame?.();
}

function syncDecalPickMasksOp(r, w) {
  if (!w?.hasCustomLayers || typeof w.getPickLayerMasks !== 'function') return 0;
  const pm = w.getPickLayerMasks();
  const len = pm?.data?.length ?? 0;
  if (!len) return 0;
  const needBytes = (CLUSTER_PICK_MASK_OFFSET + len) * 4;
  if (!r._clusterList || r._clusterList.size < needBytes) {
    let cap = Math.max(needBytes, r._clusterList ? r._clusterList.size * 2 : needBytes);
    cap = Math.ceil(cap / 256) * 256;
    const old = r._clusterList;
    r._clusterList = r._buffer(cap, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, null, 'cluster-indices');
    try { old?.destroy?.(); } catch { /* gone */ }
    r._pickMaskVer = -1;
    r._lcValid = false;
    r._dcValid = false;
    r._bind();
  }
  if (pm.version !== r._pickMaskVer) {
    r.device.queue.writeBuffer(r._clusterList, CLUSTER_PICK_MASK_OFFSET * 4, pm.data);
    r._pickMaskVer = pm.version;
  }
  return len;
}

export function syncFieldExtGroupsOp(r) {
  const w = r?._world, pipes = r?._pipes;
  if (!w || !pipes || !w.hasExtFieldTextures) return false;
  const lx = Boolean((pipes.traits >= 0 && (pipes.traits & traitBits({ LIGHT_EXT: true }))) || r._lightCookies?.active);
  const sv = Boolean(pipes._sunVisActive);
  const cs = Boolean(pipes._contactShadowActive);
  const al = Boolean(r._areaLightsActive);
  const lp = Boolean(r._localProbesActive && !lx);
  const ssm = Boolean(r._scatterSkyActive);
  if (w._lightExtActive === lx && w._sunVisActive === sv && w._contactShadowActive === cs && w._areaLightsActive === al && w._localProbesActive === lp && w._scatterSkyActive === ssm) return false;
  w._lightExtActive = lx;
  w._sunVisActive = sv;
  w._contactShadowActive = cs;
  w._areaLightsActive = al;
  w._localProbesActive = lp;
  w._scatterSkyActive = ssm;
  pipes.evictFieldExtPipelines();
  const apply = (mod) => {
    if (w.disposed) return;
    const scMats = new Set(w.scatter.map((s) => s.material));
    for (const m of w.bySource.values()) {
      if (!m?.look?.fieldGraph?.textures) continue;
      m.extTexSpecs = mod.resolveExtTexSpecs(w, m.look.fieldGraph, m.label, scMats.has(m) ? 'scatter' : 'mesh');
      m.uniformGroup = mod.buildFieldGroup2(w, m);
    }
    for (const s of w.scatter) if (s.material?.look?.fieldGraph?.textures) s.uniformGroup = s.material.uniformGroup;
    w.regroup((y) => Boolean(y.material?.look?.fieldGraph?.textures));
    r._invalidateBundles();
  };
  if (w._fieldMod) { apply(w._fieldMod); w.sync(); }
  else w.waits.add(import('./extra-shaders.mjs').then((mod) => { w._fieldMod = mod; apply(mod); }));
  return true;
}

async function syncSunVisStateOp(r) {
  const wantDom = Boolean(r._strands && !r._strands.disposed && r._strands.hasDomCasters);
  if (!r._pipes || Boolean(r._pipes._sunVisActive) === wantDom) return;
  if (wantDom) ensureDomLayoutsOp(r);
  r._pipes.setSunVisActive(wantDom);
  if (r._bg && (!r._strands || r._strands.disposed)) {
    r._bg.domVis = r._bg.lxDomVis = r._bg.domCsVis = r._bg.lxDomCsVis = null;
    for (const ln of ['domVis', 'lxDomVis', 'domCsVis', 'lxDomCsVis']) r._pipes.rememberGroup3(r._pipes.layouts[ln], null);
  }
  syncFieldExtGroupsOp(r);
  r._invalidateBundles();
  if (r._world?.lists) {
    const active = r._activeTrimPipes(true);
    for (const arr of [r._world.lists.blend, r._world.lists.wboit, r._world.lists.overlay]) {
      if (arr) for (const it of arr) if (it.pipe && r._pipes.isTrimmable(it.pipe) && !active.includes(it.pipe)) active.push(it.pipe);
    }
    if (active.length) await r._pipes.ensureTrimmed(active, r._world.traits);
  }
}

async function ensureStrandsSystemOp(r, opts = {}) {
  if (r.disposed || r.deviceLost || !r.device || !r._pipes) return null;
  if (r._strands && !r._strands.disposed && r._strands.device === r.device) return r._strands;
  const d = r.device;
  r._strandsLoading ??= import('./strands.mjs').then((mod) => {
    if (r.disposed || r.deviceLost || r.device !== d || !r._pipes) return null;
    r._strandsMod = mod;
    r._pipes.setSunVisInjector(mod.injectSunVisWgsl);
    r._strands = new mod.StrandSystem(d, r._pipes.layouts, opts);
    return r._strands;
  }, (e) => { r._strandsLoading = null; r._reportWarning('strands-load-failed', e?.message ?? String(e), e); throw e; });
  return r._strandsLoading;
}

export async function runAddStrands(r, id, desc = {}) {
  if (!r || r.disposed || r.deviceLost) return null;
  if (desc?.surfaceBinding?.targetId != null && !r._preSkinActive && r._world) {
    const rec = r._world.records?.byId?.get?.(String(desc.surfaceBinding.targetId)) ?? r._world.records?.find?.(desc.surfaceBinding.targetId);
    if (rec?.skin) await r.setPreSkin(true);
  }
  const sys = await ensureStrandsSystemOp(r, desc);
  if (!sys || r.disposed || r.deviceLost) return null;
  const key = sys.addStrands(id, desc, r._world);
  await syncSunVisStateOp(r);
  r._ensureOptionalTargets(true, sys.hasSoftTips);
  if (sys.hasSoftTips) r._pipes?.start?.(['wboitRes']);
  r._bind();
  r.opts?.onNeedsFrame?.();
  return key;
}

export async function runUpdateStrands(r, id, patch = {}) {
  if (!r || r.disposed || !r._strands) return false;
  if (patch?.surfaceBinding?.targetId != null && !r._preSkinActive && r._world) {
    const rec = r._world.records?.byId?.get?.(String(patch.surfaceBinding.targetId)) ?? r._world.records?.find?.(patch.surfaceBinding.targetId);
    if (rec?.skin) await r.setPreSkin(true);
  }
  const ok = r._strands.updateStrands(id, patch);
  if (ok) {
    await syncSunVisStateOp(r);
    if (r._strands?.hasSoftTips) { r._ensureOptionalTargets(true, true); r._pipes?.start?.(['wboitRes']); }
    r.opts?.onNeedsFrame?.();
  }
  return ok;
}

export async function runRemoveStrands(r, id) {
  if (!r || r.disposed || !r._strands) return false;
  const ok = r._strands.removeStrands(id);
  if (ok) {
    await syncSunVisStateOp(r);
    r.opts?.onNeedsFrame?.();
  }
  return ok;
}

export function runSetStrandBuffers(r, id, curBuf, prevBuf = null, opts = null) {
  if (!r || r.disposed || !r._strands) return false;
  const ok = r._strands.setStrandBuffers(id, curBuf, prevBuf, opts);
  if (ok) r.opts?.onNeedsFrame?.();
  return ok;
}

/** Reset temporal history for one object/strand id (preserving background TAA/TAAU!) or everything (`id == null`). */
export function runResetHistory(r, id = null) {
  if (!r || r.disposed) return false;
  if (id == null) {
    r._preSkin?.resetHistory?.(null);
    r._strands?.resetHistory?.(null);
    r.resetTAA?.();
    r._prevViewProj = r._prevViewProj64 = null;
    r._resetPrevInstAll = true;
    r._resetHistoryIds?.clear?.();
    if (r._ext?.state?.taau) r._ext.state.taau.reset = true;
    return true;
  }
  const key = String(id);
  let hit = !r.initialized || !r._world;
  if (r._preSkin?.resetHistory?.(key)) hit = true;
  if (r._strands?.resetHistory?.(key)) hit = true;
  const rec = r._world?.records?.byId?.get?.(key) ?? r._world?.records?.find?.(id);
  if (rec) hit = true;
  (r._resetHistoryIds ??= new Set()).add(key);
  return hit;
}

/** Flush queued `resetHistory(id?)` buffer copies right before `MotionVectorPass.encode()`. */
export function applyPendingHistoryResetsOp(r, enc, prevInstanceBuf) {
  const w = r._world, src = w?.instances?.buffer;
  if (!w || !src) return;
  if (r._resetPrevInstAll) {
    r._resetPrevInstAll = false;
    if (prevInstanceBuf && prevInstanceBuf.size >= src.size) enc.copyBufferToBuffer(src, 0, prevInstanceBuf, 0, src.size);
    for (const m of w.meshes?.values?.() ?? []) {
      if (m.prevPosBuf && m.source?.positions) {
        const s32 = m.source.positions instanceof Float32Array ? m.source.positions : Float32Array.from(m.source.positions);
        r.device.queue.writeBuffer(m.prevPosBuf, 0, s32, 0, Math.min(s32.length, m.vertices * 3));
        m._prevPosDirty = m._prevPosNeedsSync = false;
      }
    }
    r._resetHistoryIds?.clear?.();
    return;
  }
  if (!r._resetHistoryIds?.size) return;
  const copySlot = (slot) => {
    if (slot >= 0 && prevInstanceBuf && (slot + 1) * 64 <= Math.min(src.size, prevInstanceBuf.size)) {
      enc.copyBufferToBuffer(src, slot * 64, prevInstanceBuf, slot * 64, 64);
    }
  };
  for (const id of r._resetHistoryIds) {
    const rec = w.records?.byId?.get?.(id) ?? w.records?.find?.(id);
    if (!rec) continue;
    copySlot(rec.slot);
    if (rec.subRecords) for (const s of rec.subRecords) copySlot(s.slot);
    const m = rec.mesh;
    if (m?.prevPosBuf && m.source?.positions) {
      const s32 = m.source.positions instanceof Float32Array ? m.source.positions : Float32Array.from(m.source.positions);
      r.device.queue.writeBuffer(m.prevPosBuf, 0, s32, 0, Math.min(s32.length, m.vertices * 3));
      m._prevPosDirty = m._prevPosNeedsSync = false;
    }
  }
  if (r._resetHistoryIds.size) r._resetHistoryIds.clear();
}

/** Rebuild all scene bind groups (moved from eager renderer.mjs to lazy renderer-ops.mjs; runs sync via opsMod). */
export function bindSceneOp(r, hdrFrameMod) {
  const rt = r._rt, w = r._world;
  if (!r._pipes || !w?.instances.buffer || w.device !== r.device) return;
  const l = r._pipes.layouts, g = (layout, ...resources) => r._group(l[layout], resources), part = (buffer, slot, size) => ({ buffer, offset: slot * 256, size });
  const frame = { buffer: r._frameBuffer }, materials = { buffer: w.materials.buffer }, ext = { buffer: w.materialExt.buffer };
  const { main, ext: apart } = r._textures.views(), plain = r._plain;
  const xA = apart?.albedoView ?? plain.albedo.view, xN = apart?.normalView ?? plain.normal.view, xO = apart?.ormView ?? plain.orm.view;
  const lights = [r._lightBuffer, r._clusterBuffer, r._clusterList].map((buffer) => ({ buffer }));
  const matrices = { buffer: r._lightMatrixBuffer }, rep = r._sRep;
  const envSrc = r._hdri ?? r._skyBaker ?? r._hdriFallback;
  const sun = r._sunShadow.createView({ dimension: '2d-array' }), local = r._localShadow.createView({ dimension: '2d-array' });
  const dg = r._worldPasses?.getDdgiBindings?.();
  const bg = {
    frameOnly: g('frameOnly', frame),
    sky: g('sky', frame, envSrc.bgView ?? envSrc.envView, envSrc.sampler),
    shadow: Array.from({ length: MAX_SUN_CASCADES + MAX_LOCAL_SHADOWS }, (_, k) => g('sh', frame, materials, main.albedoView, rep, part(r._cascadeBuffer, k, 16), matrices, xA, ext)),
    mainScene: g('mainScene', frame, materials, main.albedoView, main.normalView, main.ormView, rep, sun, r._sCmp, ...lights, envSrc.envView, envSrc.irrView, envSrc.sampler, xA, xN, xO, ext, matrices, local, [23, dg?.irrView ?? plain.albedo.view], [24, dg?.distView ?? plain.albedo.view], [25, { buffer: dg?.uniformBuf ?? r._ddgiFallbackBuf }]),
    cl: g('cl', frame, ...lights),
    mi: g('mi', { buffer: w.instances.buffer }),
    pk: g('pk', frame, materials, main.albedoView, rep, xA, ext),
    dRes: r._settings.msaa > 1 && (rt.dDepthV ?? rt.dv) ? g('dr', rt.dDepthV ?? rt.dv) : null,
    dCopy1x: r._stencilActive && r._settings.msaa === 1 && rt.dDepthV ? g('dCopy', rt.dDepthV) : null,
    dCopyToTd: r._stencilActive && r._settings.msaa > 1 && rt.odv ? g('dCopy', rt.odv) : null,
    stRes: r._stencilActive && r._settings.msaa > 1 && rt.dStencilV ? g('stRes', rt.dStencilV) : null,
    empty: g('empty'),
    lightExt: r._lightCookies?.getBindGroup?.() ?? null,
  };
  if (rt.h && hdrFrameMod) {
    hdrFrameMod.bindHdrGroups(r, { g, part, frame, materials, ext, main, xA, xN, xO, lights, matrices, envSrc, sun, local, bg });
  }
  r._bg = bg;
  for (const ln of ['csVis', 'lxCsVis', 'domCsVis', 'lxDomCsVis']) r._pipes.rememberGroup3(r._pipes.layouts[ln], null);
  if (bg.lightExt) r._pipes.rememberGroup3(r._pipes.layouts.lightExt, bg.lightExt);
  r._invalidateBundles();
}

/** Build or reuse a cached GPURenderBundle for static opaque or shadow draw lists (moved to lazy renderer-ops.mjs). */
export function tryExecuteBundleOp(r, pass, slotKey, items, colorFormats, sampleCount, mainGroup, direct, layerMask, directPipeRe) {
  if (typeof r.device.createRenderBundleEncoder !== 'function' || !items.length || r._preSkinActive || r._asideExclude) return -1;
  const isShadow = typeof slotKey === 'number';
  if (isShadow && (r.hasClipPlanes || r._pipes?.depthOnlyBundles === false)) return -1;
  for (const it of items) {
    const l = it.r?.material?.look;
    if (it.noBundle || it.pipe === 'pLine' || it.pipe === 'pLineStrip' || it.pipe === 'pPoint' || it.pipe === 'pSprite' || (!isShadow && (l?.wireframe || l?.billboard || hasCustomRenderState(l)))) return -1;
  }
  const useMap = Boolean(r._world?.hasCustomLayers || layerMask !== 1);
  const mapKey = useMap ? `${slotKey}:${layerMask >>> 0}` : null;
  let cached = useMap ? r._bundles.byLayer?.get(mapKey) : (isShadow ? r._bundles.shadow[slotKey] : r._bundles[slotKey]);
  if (!cached) {
    if (items.some((it) => !r._pipes.use(direct && directPipeRe.test(it.pipe) ? `${it.pipe}Direct` : it.pipe))) return -1;
    const enc = r.device.createRenderBundleEncoder({ label: isShadow ? `bundle-sh-${slotKey}` : `bundle-${slotKey}`, colorFormats, depthStencilFormat: isShadow ? 'depth16unorm' : r._depthFormat, sampleCount });
    enc.setBindGroup(0, mainGroup);
    const bOpts = { isShadow, depthFormat: isShadow ? 'depth16unorm' : r._depthFormat, sampleCount, layerMask, isBundle: true, skippedG3: false };
    const calls = r._draw(enc, items, direct, null, false, bOpts);
    cached = { bundle: enc.finish(), calls };
    if (!bOpts.skippedG3) {
      if (useMap) (r._bundles.byLayer ??= new Map()).set(mapKey, cached);
      else if (isShadow) r._bundles.shadow[slotKey] = cached;
      else r._bundles[slotKey] = cached;
    }
  }
  pass.executeBundles([cached.bundle]);
  pass.setBindGroup(0, mainGroup);
  return cached.calls;
}

/** Cold GPU device boot & initial resource setup (moved to lazy renderer-ops.mjs to keep eager `/gpu` lean). */
export async function bootRendererOp(r, loadHdrFrame, textureSlots) {
  r._textures?.dispose(); r._textures = r._pipes = null;
  r._oceanIfft?.destroy(); r._oceanIfft = null;
  r._shoreMap?.destroy(); r._shoreMap = null;
  r._oceanFallback?.destroy(); r._oceanFallback = null;
  r._scatterSkyGpu?.destroy?.(); r._scatterSkyGpu = null;
  r._prevInstanceBuf?.destroy?.(); r._prevInstanceBuf = null; r._prevInstanceBytes = 0;
  r._destroyCaches();
  r._liveTex?.destroy?.(); r._liveTex = null;
  r._planarMirrors?.destroy?.(); r._planarMirrors = null;
  r._strands?.destroy?.(); r._strands = r._strandsLoading = null; r._freeTargets(); r._inFlight = 0; r._fullWarmed = false; r._scValid = r._lcValid = r._dcValid = false; r._pickMaskVer = -1; r._localShadowCache.length = 0;
  r._sunShadowDirty = r._sunShadowInvalid = r._localShadowInvalid = true; r._staticSunCount = 0; r._lastShadowVer = -1;
  await r._openDevice();
  r._stillWanted();
  const d = r.device, s = r._settings;
  if (r.opts.trackVram) {
    const { installGpuVramLedger } = await import('./vram-ledger.mjs');
    r._stillWanted();
    r._vramLedger = installGpuVramLedger(d);
  } else {
    r._vramLedger = null;
  }
  setupDeviceLifecycle(r, d);
  initTimestampProfilerOp(r);
  const most = d.limits?.maxTextureDimension2D ?? 8192;
  if (s.shadows && s.shadowSize > most) warnOnce(`shadowSize ${s.shadowSize} is more than this graphics card allows; ${most} is used.`);
  r._shadowSize = s.shadows ? clamp(s.shadowSize, 256, most) : 64;

  r.context = r.canvas.getContext('webgpu');
  if (!r.context) throw new Error('No WebGPU context');
  r._configureCanvas();
  bootResourcesOp(r, d, s);
  const wantLayers = Array.isArray(r.opts.pbrLayers) ? r.opts.pbrLayers : [];
  const wantExtras = Array.isArray(r.opts.extraFieldMaterials) ? r.opts.extraFieldMaterials : [];
  const baking = (wantLayers.length > 0 || wantExtras.length > 0)
    ? import('./pbr-baker.mjs').then(({ bakeProceduralMaterialArrays }) => bakeProceduralMaterialArrays(d, wantExtras, { size: r.opts.pbrTexSize, layers: wantLayers }))
    : Promise.resolve(makeStubBakerOp(r, d));
  r._hdri = null;

  const pipes = r._makePipes();
  pipes.setGbufActive(Boolean(r._wantSurfaceGbuf?.()));
  const prewarm = (r.opts.prewarmPipelines ?? []).filter((k) => pipes.hasKnownName(k));
  const eagerHdr = Boolean(s.ssao || s.ssgi || s.ssr || r._wantSsrVndf?.() || s.taa || (s.contactShadows && s.environment.sunIntensity > 1e-4) || r.opts?.edgeSmoothing || s.aov !== 0 || (r.opts.environment != null && s.environment.bloomStrength > 0.001));
  const [baker] = await Promise.all([
    baking,
    eagerHdr ? loadHdrFrame() : null,
    eagerHdr ? pipes._ensureDescribed('comp') : null,
    prewarm.length ? pipes.ensure([...new Set(prewarm)]) : Promise.resolve(),
  ]);
  r.pbrBaker = baker;
  r._stillWanted();
  r._hdriFallback = makeInlineHdriFallback(d);
  r._pipes = pipes;
  r._textures = makeStubTexturesOp(r, d, baker, textureSlots);
  r.resize(r.width, r.height);
}

/** Cold GPU teardown (moved to lazy renderer-ops.mjs). */
export function freeRendererOp(r, destroyAll) {
  for (const id of [...r._visProviders.keys()]) r.unregisterVisBufferProvider(id);
  r.clearCustomPasses(); r._shadowBounds.clear();
  r._destroyCaches();
  r._liveTex?.destroy?.(); r._liveTex = null;
  r._planarMirrors?.destroy?.(); r._planarMirrors = null;
  r._strands?.destroy?.(); r._strands = r._strandsLoading = null;
  r._world?.dispose(); r._textures?.dispose(); r._freeTargets();
  destroyAll([
    r.pbrBaker, r._hdri, r._hdriFallback, r._oceanIfft, r._shoreMap, r._oceanFallback, r._scatterSkyGpu, r._sunShadow, r._localShadow, r._frameBuffer, r._cascadeBuffer, r._blurBuffer, r._bloomBuffer,
    r._lightMatrixBuffer, r._lightBuffer, r._clusterBuffer, r._clusterList, r._pickBuffer, r._ddgiFallbackBuf, r._prevInstanceBuf, ...Object.values(r._plain ?? {}).map((p) => p.texture),
  ]);
  r._oceanIfft = r._shoreMap = r._oceanFallback = r._scatterSkyGpu = r._prevInstanceBuf = null; r._prevInstanceBytes = 0;
  r._freeDevice();
}

const AUTO_COMPACT_MIN_BYTES = 2 * 1024 * 1024;
const AUTO_COMPACT_MAX_OCCUPANCY = 0.25;
/** Every buffer indexed by `baseVertex`, with its bytes per vertex. They share one allocator, so they move and shrink together. */
const VERTEX_SLABS = [['vertexBuffer', 48, 'scene-vertices'], ['extraBuffer', 16, 'scene-extras'], ['skinBuffer', 24, 'scene-skin-weights'], ['surfaceMasksBuffer', 4, 'scene-surface-masks']];

function shouldShrinkSlab(allocUnits, usedUnits, unitBytes, minUnits, force) {
  const curBytes = allocUnits * unitBytes;
  const targetUnits = Math.max(minUnits, Math.ceil(usedUnits * 1.25) + Math.min(minUnits, 256));
  const alignedTarget = unitBytes === 2 ? ((targetUnits + 1) & ~1) : targetUnits;
  if (alignedTarget >= allocUnits) return 0;
  const savedBytes = (allocUnits - alignedTarget) * unitBytes;
  if (force) return savedBytes >= 65536 || alignedTarget <= allocUnits * 0.5 ? alignedTarget : 0;
  if (curBytes >= AUTO_COMPACT_MIN_BYTES && (usedUnits / Math.max(1, allocUnits)) < AUTO_COMPACT_MAX_OCCUPANCY && savedBytes >= 512 * 1024) {
    return alignedTarget;
  }
  return 0;
}

/**
 * Compact oversized GPU geometry slabs (`vertexBuffer`, `extraBuffer`, `skinBuffer`, `surfaceMasksBuffer`, `indexBuffer16`, `indexBuffer`, `morphBuffer`)
 * and external texture atlases after removals so peak VRAM genuinely drops back down.
 */
export function runCompactMemoryOp(r, opts = null) {
  const force = opts?.force !== false;
  const w = r._world, d = r.device;
  if (!w || !d || r.disposed || r.deviceLost) return { compacted: false, freedBytes: 0, freedMB: 0 };

  const entries = [...w.meshes.values()];
  let usedV = 0, usedI16 = 0, usedI32 = 0, usedMorph = 0;
  for (const e of entries) {
    usedV += e.vertices | 0;
    if (e.indexFormat === 'uint16') usedI16 += (e.indexAlloc ?? ((e.count + 1) & ~1)) | 0;
    else usedI32 += (e.indexAlloc ?? e.count) | 0;
    for (const x of w.wired(e)) usedI32 += x.wireCount;
    usedMorph += e.morphRoom | 0;
  }

  const slabs = VERTEX_SLABS.filter(([key]) => w[key]);
  const newVerts = shouldShrinkSlab(w.verts.size, usedV, slabs.reduce((sum, [, stride]) => sum + stride, 0), 4096, force);
  const newI16 = shouldShrinkSlab(w.indices16.size, usedI16, 2, 256, force);
  const newI32 = shouldShrinkSlab(w.indices.size, usedI32, 4, usedI32 > 0 ? 1024 : 64, force);
  const newMorph = w.morphBuffer ? (usedMorph === 0 ? -1 : shouldShrinkSlab(w.morphs.size, usedMorph, 16, 64, force)) : 0;

  let freedBytes = 0;
  let compacted = false;
  const retire = [];

  if (newVerts || newI16 || newI32 || newMorph) {
    const enc = d.createCommandEncoder();
    const { RangeAllocator } = w.verts.constructor ? { RangeAllocator: w.verts.constructor } : {};

    if (newVerts) {
      const next = slabs.map(([, stride, label]) => w.makeBuffer(newVerts * stride, w.vertexUsage, null, label));
      const ra = new RangeAllocator(newVerts);
      for (const e of entries) {
        const vc = e.vertices | 0;
        const dst = vc > 0 ? ra.alloc(vc) : 0;
        if (vc > 0) slabs.forEach(([key, stride], i) => enc.copyBufferToBuffer(w[key], e.baseVertex * stride, next[i], dst * stride, vc * stride));
        e.baseVertex = dst;
      }
      slabs.forEach(([key], i) => { freedBytes += w[key].size - next[i].size; retire.push(w[key]); w[key] = next[i]; });
      w.verts = ra;
      compacted = true;
    }

    if (newI16) {
      const oldI16 = w.indexBuffer16;
      const nextI16 = w.makeBuffer(newI16 * 2, w.index16Usage, null, 'scene-indices-u16');
      const ra = new RangeAllocator(newI16);
      for (const e of entries) {
        if (e.indexFormat !== 'uint16') continue;
        const n = (e.indexAlloc ?? ((e.count + 1) & ~1)) | 0;
        const dst = n > 0 ? ra.alloc(n) : 0;
        if (n > 0) enc.copyBufferToBuffer(oldI16, e.firstIndex * 2, nextI16, dst * 2, n * 2);
        e.firstIndex = dst;
      }
      freedBytes += oldI16.size - nextI16.size;
      w.indexBuffer16 = nextI16; w.indices16 = ra;
      retire.push(oldI16);
      compacted = true;
    }

    if (newI32) {
      const oldI32 = w.indexBuffer;
      const nextI32 = w.makeBuffer(newI32 * 4, w.indexUsage, null, 'scene-indices-u32');
      const ra = new RangeAllocator(newI32);
      for (const e of entries) {
        if (e.indexFormat !== 'uint16') {
          const n = (e.indexAlloc ?? e.count) | 0;
          const dst = n > 0 ? ra.alloc(n) : 0;
          if (n > 0) enc.copyBufferToBuffer(oldI32, e.firstIndex * 4, nextI32, dst * 4, n * 4);
          e.firstIndex = dst;
        }
        for (const x of w.wired(e)) {
          const dstW = ra.alloc(x.wireCount);
          enc.copyBufferToBuffer(oldI32, x.wireFirstIndex * 4, nextI32, dstW * 4, x.wireCount * 4);
          x.wireFirstIndex = dstW;
        }
      }
      freedBytes += oldI32.size - nextI32.size;
      w.indexBuffer = nextI32; w.indices = ra;
      retire.push(oldI32);
      compacted = true;
    }

    if (newMorph === -1 && w.morphBuffer) {
      freedBytes += w.morphBuffer.size;
      retire.push(w.morphBuffer);
      w.morphBuffer = null;
      w.morphs = new RangeAllocator(0);
      w.skinGroupsStale = true;
      compacted = true;
    } else if (newMorph > 0 && w.morphBuffer) {
      const oldM = w.morphBuffer;
      const nextM = w.makeBuffer(newMorph * 16, w.storageUsage, null, 'scene-morph-deltas');
      const ra = new RangeAllocator(newMorph);
      for (const e of entries) {
        if (e.morphRoom > 0) {
          const dst = ra.alloc(e.morphRoom);
          enc.copyBufferToBuffer(oldM, e.morphAt * 16, nextM, dst * 16, e.morphRoom * 16);
          e.morphAt = dst;
        }
      }
      freedBytes += oldM.size - nextM.size;
      w.morphBuffer = nextM; w.morphs = ra; w.skinGroupsStale = true;
      retire.push(oldM);
      compacted = true;
    }

    d.queue.submit([enc.finish()]);
    for (const oldBuf of retire) { try { oldBuf.destroy(); } catch { /* already gone */ } }

    // Refresh indirect scatter draws and morph metadata that reference baseVertex / firstIndex / morphAt
    for (const s of w.scatter) {
      if (s?.mesh) w.rescattered(s); // the draws start at 0 copies: the culling shader has to count them again
    }
    for (const rec of w.records) if (rec.morphSlot >= 0) w.morphed(rec);
    w.skinGroupsStale = true;
    w.bundlesDirty = true;
    w.regroup();
    r._invalidateBundles();
    r._bind();
  }

  // Also shrink oversized external texture atlas if remaining materials require a smaller resolution
  if (r._textures?.arrays && w.bySource) {
    const mats = w.decalMaterials?.length ? [...w.bySource.values(), ...w.decalMaterials] : [...w.bySource.values()];
    const usesBase = mats.some((m) => !m.textures && m.look?.texture);
    const wanted = r._textures.wantedSize(usesBase);
    if (wanted < r._textures.arrays.size) {
      const before = arraySetBytes(r._textures.arrays) + arraySetBytes(r._textures.smallArrays);
      r._textures.outdated = true;
      r._textures.place(mats);
      const after = arraySetBytes(r._textures.arrays) + arraySetBytes(r._textures.smallArrays);
      if (before > after) { freedBytes += (before - after); compacted = true; }
      r._bind();
    }
  }

  return { compacted, freedBytes: Math.max(0, Math.round(freedBytes)), freedMB: Number((Math.max(0, freedBytes) / 1048576).toFixed(3)) };
}

/** Automatic hysteresis compaction after `removeObject` — zero thrashing, reclaims >=2 MB slabs under 25% occupancy. */
export function maybeAutoCompactOp(r) {
  return runCompactMemoryOp(r, { force: false });
}

export function setToneMappingOp(r, mode, toneModes, kinds) {
  if (!(mode in toneModes)) return false;
  const prevExt = r._toneName === 'extended', prevSwap = r.swapFormat;
  r._toneName = mode;
  r._toneMode = toneModes[mode];
  r._syncSimpleFlags();
  if (r.context && r.device && (mode === 'extended' || prevExt)) {
    r._configureCanvas();
    if (r.swapFormat !== prevSwap && kinds) rebuildForStateOp(r, kinds);
  }
  return true;
}

export function configureCanvasOp(r) {
  const d = r.device, alphaMode = r.opts.alphaMode ?? 'opaque';
  if (r._toneName === 'extended') {
    try {
      r.context.configure({ device: d, format: 'rgba16float', toneMapping: { mode: 'extended' }, alphaMode });
      r.swapFormat = 'rgba16float'; r._hdrCanvas = true; return;
    } catch { /* fallback to SDR canvas format when extended HDR is unsupported */ }
  }
  r.swapFormat = navigator.gpu.getPreferredCanvasFormat();
  r._hdrCanvas = false;
  r.context.configure({ device: d, format: r.swapFormat, alphaMode });
}

export function registerVisBufferProviderOp(r, provider) {
  if (!provider?.id) throw new Error('[Gelatin] registerVisBufferProvider requires { id }');
  r._visProviders.set(provider.id, provider);
  const needHdr = !provider.supportsDirectSwapchain || r._settings.msaa > 1 || r._wantHdr();
  r._ensureOptionalTargets(needHdr);
  return () => r.unregisterVisBufferProvider(provider.id);
}

export function unregisterVisBufferProviderOp(r, id) {
  const p = r._visProviders.get(id);
  if (!p) return;
  r._visProviders.delete(id);
  try { (p.dispose ?? p.destroy)?.(); } catch { /* provider gone */ }
}

/** Cold renderer helpers offloaded from eager renderer.mjs for `/gpu` Brotli budget headroom. */
export function activeTrimPipesOp(r, forceHdr, pbrBaseRe, directScatterRe) {
  const l = r._world?.lists, p = r._pipes;
  if (!l || !p) return [];
  const dr = !forceHdr && r._canUseDirectPath(l, r._working('render'), {}, null), o = [dr ? 'skyDirect' : 'sky'];
  const add = (k) => { if (k && p.isTrimmable(k)) o.push(k); };
  for (const it of l.main) add(dr && pbrBaseRe.test(it.pipe) ? `${it.pipe}Direct` : it.pipe);
  for (const sc of r._world.scatter) add(dr && directScatterRe.test(sc.pipe) ? `${sc.pipe}Direct` : sc.pipe);
  for (const g of l.glass) { add(g.back); add(g.pipe); }
  return [...new Set(o)];
}

export function setAOVModeOp(r, mode, aovNameFn, aovModes) {
  const name = aovNameFn(mode);
  if (name) {
    const next = aovModes[name];
    r._settings.aov = next;
    const wantMv = next === aovModes.motion;
    if (wantMv !== Boolean(r._aovNeedsMotion)) {
      r._aovNeedsMotion = wantMv;
      r.requestMotionVectors(wantMv);
    }
    if (r._pipes && r._world) r._pipes.traits = (r._world.traits = r._computeSceneTraits(r._world));
    r._invalidateBundles();
    if (next !== 0) r._ensureOptionalTargets(true);
  }
  return Boolean(name);
}

export function ensureOptionalTargetsOp(r, needHdr, needSeeThrough, needTransDepth, hdrFrameMod) {
  if (!r._pipes || r.deviceLost || r.disposed || !r._halves) return false;
  const rt = r._rt, s = r._settings, w = r.width, h = r.height, msaa = s.msaa;
  const DRAW = GPUTextureUsage.RENDER_ATTACHMENT, READ = GPUTextureUsage.TEXTURE_BINDING, SRC = GPUTextureUsage.COPY_SRC, DST = GPUTextureUsage.COPY_DST;
  const wantHdr = needHdr || needSeeThrough || r._wantHdr(r._world != null || r.opts.environment != null);
  let added = false;

  if (!rt.d) {
    r._target('d', w, h, r._depthFormat, DRAW | READ | (msaa === 1 && !r._stencilActive ? SRC : 0), msaa);
    rt.dDepthV = r._stencilActive ? rt.d.createView({ aspect: 'depth-only' }) : rt.dv;
    rt.dStencilV = r._stencilActive ? rt.d.createView({ aspect: 'stencil-only' }) : null;
    added = true;
  }
  if (wantHdr) {
    const hadH = Boolean(rt.h);
    if (hdrFrameMod) {
      added ||= hdrFrameMod.ensureHdrTargets(r, needTransDepth);
      if (!hadH && rt.h) r._kickHdr(needSeeThrough, needTransDepth, true);
    } else {
      r._kickHdr(needSeeThrough, needTransDepth, true);
    }
    if (rt.h && rt.sm && r._pipes?.described?.comp) { rt.sm.destroy(); rt.sm = rt.smv = null; }
  } else if (msaa > 1 && !rt.sm) {
    r._target('sm', w, h, r.swapFormat, DRAW, msaa);
    added = true;
  }
  if (r._depthRequests > 0 && msaa > 1 && !rt.od) {
    r._target('od', w, h, 'depth32float', DRAW | READ | SRC | DST);
    if (!r._pipes.described.dRes) r._pipes.start(['dRes']);
    added = true;
  }
  if (added) { r._writePost(); r._bind(); }
  return added;
}

export function resizeOp(r, width, height) {
  const most = r.device?.limits?.maxTextureDimension2D ?? 8192, [w, h] = [width, height].map((v) => clamp(Math.floor(v) || 1, 1, most));
  if (Math.max(width, height) > most) warnOnce(`A picture of ${width} x ${height} pixels is more than this graphics card can draw; ${w} x ${h} is used.`);
  if (w === r.width && h === r.height && r._rt.d) return;
  r.width = w; r.height = h;
  if (r.canvas) { if (r.canvas.width !== w) r.canvas.width = w; if (r.canvas.height !== h) r.canvas.height = h; }
  if (!r._pipes || r.deviceLost || r.disposed) return;
  r._freeTargets();
  r._invalidateBundles();
  r._halves = [1, 2, 3].map((k) => [Math.max(1, w >> k), Math.max(1, h >> k)]);
  r._taaReset = true; r._hasDepth = false; r.invalidateSunShadow();
  r._ensureOptionalTargets();
  r._ext?.resize?.(w, h);
  r._ssrVndfPass?.resize?.(w, h);
  r._selectionPass?.resize?.(w, h);
  r._writePost(); r._bind();
}

export function dropPassOp(r, kind, id, freePass) {
  const entry = r._passes[kind].get(id);
  if (entry) {
    r._passes[kind].delete(id);
    if (entry.needsVelocity) r.requestMotionVectors(false);
    if (entry.needsDepth) r.requestDepthResolve(false);
    freePass(entry);
    if (kind === 'shadow' || (kind === 'compute' && (entry.stage === 'preShadow' || entry.deformsShadowCasters))) r.invalidateSunShadow();
  }
}

export async function runInitOp(r, canvas, opts) {
  if (r.initialized) return r._info;
  if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU unavailable');
  r.canvas = canvas;
  r._readOptions(opts);
  r.width = Math.max(1, opts.width ?? canvas.width ?? canvas.clientWidth ?? 1280);
  r.height = Math.max(1, opts.height ?? canvas.height ?? canvas.clientHeight ?? 720);
  for (let left = 3; ; left--) {
    r.deviceLost = false;
    try {
      await r._boot();
      r._stillWanted();
      if (!r.deviceLost) break;
      throw new Error('[Gelatin] The graphics card was lost while the renderer was starting.');
    } catch (e) {
      if (!r.deviceLost || r.disposed || left === 1) { r._free(); throw e; }
      r.opts.gpu = null;
    }
  }
  r.initialized = true;
  applyInitOptions(r);
  r._loadHdri();
  return (r._info = {
    backend: 'webgpu', swapFormat: r.swapFormat, bakeTimeMs: r.pbrBaker.bakeTimeMs, materialLayers: r.pbrBaker.layerCount,
    msaa: r._settings.msaa, ssao: r._settings.ssao, ssgi: r._settings.ssgi, shadowCascades: r._settings.sunCascades, adapterInfo: r.adapter.info ?? null,
  });
}

export function runSetSceneOp(r, input, { asScene, normalizeEnvironment, loadHdrFrame, DIRECT_PIPE_RE, DIRECT_SCATTER_RE, ZPRE_MAP, MAX_UNIFORM_LIGHTS }) {
  const scene = asScene(input), envInput = scene.environment ?? r.opts.environment, env = normalizeEnvironment(envInput);
  r._sourceScene = scene;
  r._authorSetSun = hasExplicitSun(envInput);
  if (!r.initialized) {
    r._pendingScene = scene;
    r._applyEnvironment(env); r.setLights(scene.lights);
    return Promise.resolve(r._recovery);
  }
  r._world?.dispose(); r._strands?.destroy?.(); r._strands = r._strandsLoading = null; r._pipes?.setSunVisActive?.(false);
  if (r._bg) r._bg.domVis = r._bg.lxDomVis = r._bg.domCsVis = r._bg.lxDomCsVis = null;
  if (r._pipes) {
    for (const ln of ['domVis', 'lxDomVis', 'domCsVis', 'lxDomCsVis']) r._pipes.rememberGroup3(r._pipes.layouts[ln], null);
  }
  r._textures.restart(); r._invalidateBundles();
  r._resetOrigin(r.opts.floatingOrigin?.update ? r.opts.floatingOrigin : { sectorSize: r._floatingOrigin.sectorSize });
  r._prevViewProj64 = null;
  try { r._world = r._makeWorld(scene); } catch (e) { r._world = r._makeWorld({ objects: [] }); r._sync(); throw e; }
  r._world._localProbesActive = Boolean(r._localProbesActive);
  r._world._areaLightsActive = Boolean(r._areaLightsActive);
  r._world._scatterSkyActive = Boolean(r._scatterSkyActive);
  for (const c of [...r._passes.render.values()]) c.desc?.onSceneChanged?.(r._world);
  r._world.motionActive = r._motionRequests > 0 || Boolean(r._settings.taa);
  const wantStencil = r._worldNeedsStencil();
  r._ensureStencilFormat(wantStencil);
  r._applyEnvironment(env); r.setLights(scene.lights);
  syncContactShadowStateOp(r);
  const lxWait = prepLightExtOp(r);
  r._world.traits = r._computeSceneTraits(r._world);
  r._pipes.traits = r._world.traits;
  r._pipes.simpleFlags = r._computeSimpleFlags(r._world);
  r._scValid = r._lcValid = r._dcValid = false; r._pickMaskVer = -1; r._localShadowCache.length = 0;
  r._taaReset = true; r._hasDepth = false; r._fullWarmed = false; r._sunShadowDirty = r._sunShadowInvalid = r._localShadowInvalid = true; r._staticSunCount = 0; r._lastShadowVer = -1;
  if (r._clipGrids) for (const g of r._clipGrids) g.invalidateAll();
  const owned = (r._sceneOwned ??= new Set()), sceneWaits = [];
  const sm = typeof scene.style === 'string' ? scene.style : scene.style?.mode;
  if (sm && sm !== 'pbr') {
    sceneWaits.push(r.setStyle(scene.style));
    owned.add('style');
  } else if (owned.has('style')) {
    owned.delete('style');
    const initSm = typeof r.opts.style === 'string' ? r.opts.style : r.opts.style?.mode;
    sceneWaits.push(r.setStyle(initSm && initSm !== 'pbr' ? r.opts.style : null));
  }
  if (scene.giVolumes?.length) r.setGI({ volumes: scene.giVolumes });
  if (scene.decals?.length) {
    sceneWaits.push(r.setDecals(scene.decals));
    owned.add('decals');
  } else if (owned.has('decals')) {
    owned.delete('decals');
    sceneWaits.push(r.setDecals(r.opts.decals ?? null));
  }
  if (scene.areaLights?.length) {
    sceneWaits.push(r.setAreaLights(scene.areaLights));
    owned.add('areaLights');
  } else if (owned.has('areaLights')) {
    owned.delete('areaLights');
    sceneWaits.push(r.setAreaLights(r.opts.areaLights ?? null));
  }
  if (scene.scatterSkyMap) {
    sceneWaits.push(runSetScatterSkyMap(r, scene.scatterSkyMap));
    owned.add('scatterSkyMap');
  } else if (owned.has('scatterSkyMap')) {
    owned.delete('scatterSkyMap');
    sceneWaits.push(runSetScatterSkyMap(r, r.opts.scatterSkyMap ?? null));
  }
  const wantDirectBoot = !r._wantHdr() && !r._working('render').length
    && r._world.scatter.every((sc) => !sc.material.look.fieldGraph?.wgsl)
    && [...r._world.records].every((rec) => !rec.visible || (!rec.mesh.deforms && !rec.material.look.fieldGraph?.wgsl && (rec.layer ?? rec.material.look.layer) === 'opaque'));
  r._preferDirect = wantDirectBoot;
  let syncWait;
  try { syncWait = r._sync(); } finally { r._preferDirect = false; }
  const bootWaits = [...sceneWaits];
  syncAutoPhase0Op(r, r._world, bootWaits);
  r._syncGbufState?.();
  const lists = r._world.lists, direct = r._canUseDirectPath(lists, r._working('render'), {}, null);
  const { trimNeed, plainNeed } = planBootPipesOp(r, direct, lists, DIRECT_PIPE_RE, DIRECT_SCATTER_RE, ZPRE_MAP, MAX_UNIFORM_LIGHTS);
  if (r._wantSsrVndf?.() && r._ssrVndfLoading) bootWaits.push(r._ssrVndfLoading);
  const trimU = [...new Set(trimNeed)];
  const warmCustomPasses = () => {
    if (r.disposed || r.deviceLost || !r._pipes || !r._world) return;
    for (const c of r._working('render')) {
      if (!c.desc?.traits) continue;
      if (direct && c.directPipeline && c.directDescribedFn) r._pipes.trimmed(`passD ${c.serial}`, c.directPipeline, c.directDescribedFn);
      else if (c.pipeline && c.describedFn) r._pipes.trimmed(`pass ${c.serial}`, c.pipeline, c.describedFn);
    }
  };
  bootWaits.push(syncWait, lxWait ? lxWait.then(() => { warmCustomPasses(); return !r.disposed && !r.deviceLost && r._pipes && r._world ? r._pipes.ensureTrimmed(trimU, r._world.traits) : undefined; }) : (warmCustomPasses(), r._pipes.ensureTrimmed(trimU, r._world.traits)));
  if (!direct || wantStencil) {
    bootWaits.push(loadHdrFrame().then(() => {
      if (!r.disposed && !r.deviceLost && r._pipes) { r._ensureOptionalTargets(!direct); r._bind(); }
    }));
  }
  r._ensureOptionalTargets(!direct);
  if (plainNeed.length) bootWaits.push(r._pipes.start([...new Set(plainNeed)]));
  return Promise.all(bootWaits).then(() => undefined);
}

export function writeFrameOp(r, cam, time, viewport, rttTarget) {
  if (rttTarget !== undefined) {
    r._part = r._aside && rttTarget
      ? (r._part ?? partOf(r, viewport ? [viewport[2], viewport[3]] : [rttTarget.width, rttTarget.height]))
      : null;
  }
  const s = r._settings, e = s.environment, eye = cam.pos ?? cam.position ?? cam.eye ?? [0, 3, 10], target = cam.target ?? cam.lookAt ?? [0, 0, 0], rawUp = cam.up ?? [0, 1, 0];
  const roll = Number.isFinite(cam.roll) ? cam.roll : 0;
  const camUp = roll && !cam.view ? applyCameraRoll(eye, target, rawUp, roll) : rawUp;
  const principalOffset = cam.principalOffset ?? null;
  const given = cam.fovY ?? cam.fov ?? 48, fov = given > 3.2 ? (given * Math.PI) / 180 : given;
  const aspect = Math.max(1, viewport?.[2] ?? r.width) / Math.max(1, viewport?.[3] ?? r.height), near = cam.near ?? 0.05, far = cam.far ?? 1500;
  const steady = r._steadyViewProj, vp = r._viewProj, taa = r._has('taa') && !viewport;

  const fo = r._floatingOrigin, sSec = fo.sectorSize, prevOx = r._rteOrigin[0], prevOy = r._rteOrigin[1], prevOz = r._rteOrigin[2];
  const maxAbs = Math.max(Math.abs(Number(eye[0] ?? 0)), Math.abs(Number(eye[1] ?? 0)), Math.abs(Number(eye[2] ?? 0)));
  const useRte = r._rteActive ? maxAbs >= sSec * 0.5 : maxAbs >= sSec;
  r._rteActive = useRte;
  const upd = fo.update(eye, useRte);
  const ox = useRte ? upd.rteOrigin64[0] : 0, oy = useRte ? upd.rteOrigin64[1] : 0, oz = useRte ? upd.rteOrigin64[2] : 0;
  const rteChanged = ox !== prevOx || oy !== prevOy || oz !== prevOz;
  r._trueAltitudeY64 = Number(eye[1] ?? 0);
  r._rteShifted = rteChanged;
  if (rteChanged) {
    if (r._aside) r._shareRttShadows = false;
    if (r._world.setRteOrigin(ox, oy, oz)) {
      for (const sc of r._world._allScatter) r._uploadBytesFrame += sc.words.byteLength;
    }
    r._world.instances.flush();
    r._lightsDirty = true;
    r._lightsVersion++;
    r._scValid = false;
    r.invalidateSunShadow();
    fo.packParticleShiftDelta(r._particleShiftDelta);
  } else {
    r._particleShiftDelta.fill(0);
  }
  const eyeRel = useRte ? [eye[0] - ox, eye[1] - oy, eye[2] - oz] : eye;
  const targetRel = useRte ? [target[0] - ox, target[1] - oy, target[2] - oz] : target;

  if (r._prevViewProj) {
    if (rteChanged && r._prevViewProj64) fo.rebasePrevViewProj(r._prevViewProj64, r._prevViewProj);
    else r._prevViewProj.set(steady);
  }
  const activeProj = cam.projReversedZ ?? cam.proj ?? mat4.perspectiveReversedZ(fov, aspect, near, far, r._projection, principalOffset);
  if (useRte) {
    mat4.lookAt(eyeRel, targetRel, camUp, r._v64);
    mat4.multiply(activeProj, r._v64, r._vp64);
    for (let i = 0; i < 16; i++) steady[i] = r._vp64[i];
  } else {
    const whole = cam.viewProjReversedZ ?? cam.viewProj;
    if (whole) steady.set(whole);
    else mat4.multiply(activeProj, cam.view ?? mat4.lookAt(eye, target, camUp, r._view), steady);
    for (let i = 0; i < 16; i++) r._vp64[i] = steady[i];
  }
  r._prevViewProj ??= Float32Array.from(steady);
  r._prevViewProj64 ??= new Float64Array(16);
  r._prevViewProj64.set(r._vp64);
  vp.set(steady);
  const part = r._part, drsActive = Boolean(part) || (!viewport && !r._aside && r._drsScale < 0.999);
  const drsW = part ? part.w : drsActive ? (r.width >= 2 ? Math.max(2, Math.round(r.width * r._drsScale) & ~1) : 1) : r.width;
  const drsH = part ? part.h : drsActive ? (r.height >= 2 ? Math.max(2, Math.round(r.height * r._drsScale) & ~1) : 1) : r.height;
  let jx = 0, jy = 0;
  const tu = !viewport ? r._ext?.state?.taau : null;
  if (tu) { const j = tu.getJitter(r._frame, drsW, drsH); r._taauJitter = j; jx = j.ndcX; jy = j.ndcY; }
  else {
    r._taauJitter = null;
    if (taa) { const k = r._frame & 15, spread = r.opts?.taaJitterScale ?? 1; jx = (HALTON_X[k] - 0.5) * (2 * spread / drsW); jy = (HALTON_Y[k] - 0.5) * (2 * spread / drsH); }
  }
  if (jx || jy) for (let c = 0; c < 16; c += 4) { vp[c] += jx * steady[c + 3]; vp[c + 1] += jy * steady[c + 3]; }
  mat4.invert(vp, r._invViewProj);

  const ahead = vec3.normalize(vec3.sub(targetRel, eyeRel)), right = vec3.normalize(vec3.cross(ahead, camUp)), up = vec3.cross(right, ahead), tan = Math.tan(fov / 2);
  const offX = principalOffset ? (Number(principalOffset[0]) || 0) : (activeProj[15] === 0 ? -(activeProj[8] || 0) : 0);
  const offY = principalOffset ? (Number(principalOffset[1]) || 0) : (activeProj[15] === 0 ? -(activeProj[9] || 0) : 0);
  const vsmOn = Boolean(r._worldPasses?.vsmActive);
  const sun = e.sunDir, shadow = s.shadows && !vsmOn ? e.shadowStrength : 0, distance = Math.max(0.2, vec3.dist(eyeRel, targetRel)), last = r._lastPose;
  if (!r._aside) {
    if (last && (vec3.dist(eye, last.eye) > distance * 0.5 || vec3.dot(ahead, last.ahead) < 0.7)) r._hasDepth = false;
    r._lastPose = { eye: [eye[0], eye[1], eye[2]], ahead };
  }

  const [sun0, sun1, sun2, sun3] = r._sunMatrices;
  let sharpRadius = 1, sharpAhead = 1, wideRadius = 1, activeCascades = 1, splits = [1e9, 1e9, 1e9], fades = [1, 1, 1], biases = [DEFAULT_SUN_BIAS, DEFAULT_SUN_BIAS_FAR], sharpBias = DEFAULT_SUN_BIAS, wideBias = DEFAULT_SUN_BIAS_FAR, singleCascade = false, sunDirty = false;
  if (shadow > 0.001) {
    ({ singleCascade, activeCascades, sharpRadius, sharpAhead, wideRadius, splits, fades, biases, sharpBias, wideBias, sunDirty } = updateSunShadows(r, e, sun, eyeRel, targetRel, useRte, ox, oy, oz));
  } else {
    r._shadowArea = null;
    r._activeSunCascades = 0;
  }
  r._sunShadowDirty = sunDirty;
  extractReversedZFrustumPlanes(steady, r._frustum);

  const f = r._fF, u = r._fU, smooth = s.aov === 0, hdri = r._hdri?.isActive ? r._hdri : null;
  const skyBaked = !hdri && e.preset !== 'studio' && e.cloudCoverage > 0.01 && Boolean(r._skyBaker);
  f.set(vp, 0); f.set(r._invViewProj, 16); f.set(sun0, 32);
  const sx = tan * aspect, rx = right[0] * sx, ry = right[1] * sx, rz = right[2] * sx, ux = up[0] * tan, uy = up[1] * tan, uz = up[2] * tan;
  const vpW = part ? part.w : (r._aside && viewport ? viewport[2] : drsW), vpH = part ? part.h : (r._aside && viewport ? viewport[3] : drsH);
  const bgCol = e.backgroundColor, isStudio = e.preset === 'studio', szC = isStudio && bgCol ? bgCol : e.skyZenith;
  f.set([
    eyeRel[0], eyeRel[1], eyeRel[2], time, rx, ry, rz, near, ux, uy, uz, far,
    ahead[0] - offX * rx - offY * ux, ahead[1] - offX * ry - offY * uy, ahead[2] - offX * rz - offY * uz, fov,
    vpW, vpH, 1 / vpW, 1 / vpH, sun[0], sun[1], sun[2], e.sunIntensity,
    e.sunColor[0], e.sunColor[1], e.sunColor[2], e.ambientIntensity,
    szC[0], szC[1], szC[2], e.cloudCoverage,
    e.skyHorizon[0], e.skyHorizon[1], e.skyHorizon[2], e.fogDensity,
    e.groundColor[0], e.groundColor[1], e.groundColor[2], e.fogHeightFalloff,
    e.waterLevel - oy, e.windSpeed, e.windDir[0], e.windDir[1],
    e.exposure, e.bloomStrength, e.bloomThreshold, e.vignette,
  ], 48);
  const wetH = r._oceanIfft?.shoreWetness ?? 0;
  const wetBits = wetH > 0.001 ? ((1 << 27) | ((clamp(Math.round(wetH / 0.2), 1, 15) & 15) << 28)) : 0;
  const csSurfBit = r._contactShadowBitReady ? (1 << 21) : 0;
  const vsmCompBit = vsmOn && smooth && !r._aside ? (1 << 26) : 0;
  u[96] = ENV_MODES[e.preset]; u[97] = s.aov; u[98] = s.lights.length; u[99] = ((r._frame & 0x001fffff) | csSurfBit | (r._hdrCanvas ? (1 << 22) : 0) | (bgCol ? (1 << 23) : 0) | ((r._toneMode & 3) << 24) | vsmCompBit | wetBits) >>> 0;
  for (let k = 0; k < 3; k++) {
    const b = e.softboxes[k], o = 100 + k * 8;
    f.set(b ? [...b.dir, b.intensity, ...b.color, b.width] : [0, 1, 0, 0, 0, 0, 0, 0.28], o);
  }
  if (!isStudio && bgCol) f.set(bgCol, 120);
  const hasSunCasters = Boolean(r._shadowArea && r._world && (r._world.lists.shadow.length + r._working('shadow').length > 0 || r._world.scatter.some((sc) => !sc.hidden && sc.castShadow)));
  r._hasSunCasters = hasSunCasters;
  f.set([r._shadowSize, e.shadowNormalBias ?? sharpBias.normalBias, sharpBias.depthBias, hasSunCasters ? shadow : 0], 124);
  const ld = r._lightsDirty;
  if (ld) { r._writeLights(); r._hadLights = s.lights.length > 0; }
  if (ld || r._hadLights) f.set(r._lightData.subarray(0, MAX_UNIFORM_LIGHTS * 16), 128);
  let decalSync = null;
  if (r._ext?.hasActiveDecals) {
    const pmLen = syncDecalPickMasksOp(r, r._world);
    decalSync = r._ext.syncDecalsForFrame(r.device, r._world, useRte ? r._rteOrigin : null, pmLen);
  }
  if (s.lights.length > MAX_UNIFORM_LIGHTS || (decalSync && decalSync.count > 0)) {
    updateClusterZBounds(r, eyeRel, ahead, near, far, MAX_CLUSTER_LIGHTS, CLUSTER_COUNT, decalSync?.f32 ?? null, decalSync?.count ?? 0);
  }
  f.set(sun0, 256); f.set(sun1, 272);
  const xe = r._ext?.state?.xegtao, prevT = r._aside ? time : r._prevTime;
  // ssaoParams.x: 0 = off, 1 = AO in .r (r8unorm AO-only targets), 2 = AO in .a (rgba16float AO+GI targets) — independent of the GI add gain in .z.
  const aoOn = (s.ssao || s.ssgi || Boolean(xe)) && smooth, aoInA = xe ? !xe.aoOnly : (s.ssgi || r._rt.sA?.format !== 'r8unorm');
  const b1 = biases[1] ?? wideBias;
  f.set([
    singleCascade ? 1e9 : splits[0], e.shadowNormalBias ?? b1.normalBias, b1.depthBias, singleCascade ? 1.0 : fades[0],
    aoOn ? (aoInA ? 2 : 1) : 0, xe ? (e.ssaoStrength || 1.0) : (s.ssao ? e.ssaoStrength : 0), xe ? (xe.aoOnly ? 0 : (xe.giGain ?? 1.0)) : (s.ssgi ? e.ssgiStrength : 0), e.ssaoRadius,
  ], 288);
  // A negative split encodes the landscape radius. The horizontal focus
  // can move freely between updates to the local atlas.
  const focusXZ = (singleCascade || e.shadowBounds?.landscape) && e.shadowBounds?.focus;
  if (focusXZ && Number.isFinite(focusXZ[0]) && Number.isFinite(focusXZ[1]) && focusXZ[2] > 0) {
    if (!singleCascade) f[288] = -wideRadius;
    f[289] = focusXZ[0] - ox; f[290] = focusXZ[1] - oz; f[291] = -focusXZ[2];
  }
  f.set(r._prevViewProj, 296);
  const taauUp = Boolean(tu && !tu.disposed && !r._aside);
  // Depth reprojection follows the opaque hit behind transparent glass.
  // Promptly retire stale reflected colour under translation or rotation.
  let response = 0.1;
  if (taa && !r._aside && last && r.opts?.taaMotionWeight > 0.1) {
    const delta = Math.max(vec3.dist(eye, last.eye) * 125, vec3.dist(ahead, last.ahead) * 450);
    response += Math.min(1, delta) * (Math.min(0.5, r.opts.taaMotionWeight) - 0.1);
  }
  f.set([
    hdri ? e.hdriIntensity : skyBaked ? 1.0 : 0, hdri ? e.hdriRotation : 0, hdri ? Math.max(0, (hdri.mipCount || 6) - 1) : skyBaked ? Math.max(0, r._skyBaker.mipCount - 1) : 0, hdri ? (e.hdriBackground ? 2 : 1) : skyBaked ? 0.5 : 0,
    r._has('ssr') ? e.ssrStrength : 0, taauUp ? -1 : (taa ? (r._taaReset ? 1 : response) : 0),
    // With temporal sampling off, the unused horizontal jitter slot toggles
    // the spatial resolve. Never change the camera projection for this pass.
    !taa && !tu && r.opts?.edgeSmoothing ? 1 : jx, jy,
    prevT, Math.max(0, time - prevT), drsActive ? drsW / r.width : 1.0, drsActive ? drsH / r.height : 1.0,
  ], 312);
  r._packClipPlanes(ox, oy, oz, useRte);
  f[352] = ox; f[353] = oy; f[354] = oz; f[355] = 0;
  if (sun2) f.set(sun2, 356);
  if (sun3) f.set(sun3, 372);
  if (activeCascades > 2 && !e.shadowBounds) {
    const b2 = biases[2] ?? wideBias, b3 = biases[3] ?? wideBias;
    f.set([splits[1], fades[1], activeCascades > 3 ? splits[2] : 1e9, activeCascades > 3 ? fades[2] : 1.0], 388);
    f.set([
      e.shadowNormalBias ?? b2.normalBias, b2.depthBias,
      activeCascades > 3 ? (e.shadowNormalBias ?? b3.normalBias) : 0, activeCascades > 3 ? b3.depthBias : 0,
    ], 392);
  } else if (s.sunCascades > 2 && !e.shadowBounds && shadow > 0.001) {
    // Small-scene single-cascade shortcut with opt-in sunCascades > 2 still enables physical 0.533 deg solar softness (shadowExtra.x = 1e9 > 0).
    f.set([1e9, 1.0, 1e9, 1.0], 388);
    f.set([0, 0, 0, 0], 392);
  } else {
    f.set([0, 0, 0, 0], 388);
    f.set([0, 0, 0, 0], 392);
  }
  const froxel = !r._aside && r._ext?.froxelFogActive ? r._ext.state.froxelFog : null;
  f[396] = froxel ? Math.max(froxel.maxDistance || 120, near + 1) : 0;
  f[397] = 0; f[398] = 0; f[399] = 0;
  const hasSurfaceGbuf = Boolean(r._pipes?._gbufActive && r._rt?.gb0 && r._rt?.gb1 && (s.msaa <= 1 || (r._rt.gb0m && r._rt.gb1m)));
  const vndfActive = Boolean(!r._aside && r._wantSsrVndf?.() && r._ssrVndfPass && !r._ssrVndfPass.disposed);
  f[408] = hasSurfaceGbuf ? 1.0 : 0.0;
  f[409] = vndfActive ? 1.0 : 0.0;
  f[410] = 0.0;
  f[411] = 0.0;
  const rp = r._ext?.state?.reflectionProbes;
  const lpOn = Boolean(!r._bakingProbes && r._localProbesActive && rp?.pool?.count > 0 && rp.pass && !rp.pass.disposed);
  if (lpOn) {
    const activeRte = useRte ? r._rteOrigin : null;
    const lr = rp.lastRte ?? (rp.lastRte = [0, 0, 0]);
    if (rp.pool.dirty || !rp.pool.gpuBuffer || ox !== lr[0] || oy !== lr[1] || oz !== lr[2]) {
      const prevBuf = rp.pool.gpuBuffer;
      rp.pool.upload(r.device, activeRte);
      lr[0] = ox; lr[1] = oy; lr[2] = oz;
      if (rp.pool.gpuBuffer !== prevBuf) r._bg?._g3Map?.clear?.();
    }
    f[412] = rp.pool.count;
    f[413] = Math.max(0, (rp.pass.octMips | 0) - 1);
    f[414] = rp.pass.strength ?? 1.0;
    f[415] = 0.0;
  } else {
    f[412] = 0.0;
    f[413] = 0.0;
    f[414] = 0.0;
    f[415] = 0.0;
  }
  r.device.queue.writeBuffer(r._frameBuffer, 0, r._frameData);
  r._uploadBytesFrame += r._frameData.byteLength;

  r._world.traits = r._computeSceneTraits(r._world, e, s, Boolean(hdri), shadow, u[324] > 0);
  r._farTexel = (2 * wideRadius) / Math.max(r._shadowSize, 256);
  return eyeRel;
}
