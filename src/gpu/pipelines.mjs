// Every bind group layout and pipeline of the WebGPU renderer. Core pipelines live in shaders-core.mjs;
// optional post-FX, water/glass, skinned/scatter/custom-field shaders are lazily dynamic-imported on demand.
import { VERTEX_STRIDE_BYTES, warnOnce } from '../core/index.mjs';
import { traitBits, traitConstants, LEAN_DIRECT_FORBIDDEN, LEAN_SKY_FORBIDDEN, buildLeanDirectPbrWgsl, buildLeanSkyDirectWgsl, buildLeanShadowOpaqueWgsl, injectDdgiWgsl } from './pbr-include.mjs';
import { SHADOW_WGSL, SHADOW_OPAQUE_WGSL, SKY_WGSL, PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL } from './shaders-core.mjs';

const HDRI_TRAIT_BIT = traitBits({ HDRI: true });
const KHR_EXT_BIT = traitBits({ KHR_EXT: true });
const TRIM_FS_RE = /^fs_(pbr|sky|meshlet|glass)/;
const trimDesc = (desc, eff) => ({
  ...desc,
  ...(/^vs_pbr/.test(desc.vertex?.entryPoint) ? { vertex: { ...desc.vertex, constants: { G4_KHR_EXT: (eff & KHR_EXT_BIT) ? 1 : 0 } } } : null),
  fragment: { ...desc.fragment, constants: traitConstants(eff) },
});

const VB_STD = /* @__PURE__ */ Object.freeze({
  arrayStride: VERTEX_STRIDE_BYTES, stepMode: 'vertex',
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'float32x3' },
    { shaderLocation: 2, offset: 24, format: 'float32x2' },
    { shaderLocation: 3, offset: 32, format: 'float32x4' },
  ],
});
const colorUv = (shaderLocation) => Object.freeze({
  arrayStride: 16, stepMode: 'vertex',
  attributes: [
    { shaderLocation, offset: 0, format: 'unorm8x4' },
    { shaderLocation: shaderLocation + 1, offset: 4, format: 'float32x2' },
    { shaderLocation: shaderLocation + 2, offset: 12, format: 'snorm8x4' },
  ],
});
const VB_SKIN = /* @__PURE__ */ Object.freeze({
  arrayStride: 24, stepMode: 'vertex',
  attributes: [
    { shaderLocation: 4, offset: 0, format: 'uint16x4' },
    { shaderLocation: 5, offset: 8, format: 'float32x4' },
  ],
});

export const BLEND = {
  additive: { color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } },
  alpha: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } },
  premultiplied: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } },
};

// Lazy chunk loaders (paths do not match /gpu/, so esbuild splits them out of the minimal 1-ball bundle).
const POST_KEYS = new Set(['dRes', 'comp', 'ssContact', 'sGen', 'sBlr', 'sGenR8', 'sBlrR8', 'ssr', 'ssrBlr', 'taa', 'taaComp', 'bCsDn', 'bCsUp']);
const TRANS_KEYS = new Set(['w', 'gB', 'gBCW', 'gF', 'gFCW', 'gSB', 'gSBCW', 'gSF', 'gSFCW', 'wboit', 'wboitCW', 'wboitRes', 'shCatch', 'shCatchCW', 'shCatchDS']);
const EXTRA_KEYS = new Set([
  'shSO', 'shSOCW', 'shSC', 'shSD', 'shScO', 'shScC', 'shScD',
  'pSO', 'pSOCW', 'pSC', 'pSD', 'pSCCW', 'pSDCW', 'pSTr', 'pSTrCW', 'pSTrDS', 'pSTrDSCW',
  'pScO', 'pScC', 'pScD', 'pScODirect', 'pScCDirect', 'pScDDirect', 'cull', 'cl', 'tileLights', 'zPreO', 'zPreOCW', 'zPreD', 'pk', 'pkCW', 'pkC', 'pkS', 'pkSCW', 'pkSC', 'pkScO', 'pkScC',
]);

/** Retryable lazy chunk loader: clears cached promise on rejection so transient import errors recover (`32.09`). */
export function createRetryableLoader(loadFn) {
  let mod = null, prom = null;
  return () => (mod ? Promise.resolve(mod) : (prom ??= Promise.resolve().then(loadFn).then((m) => (mod = m), (e) => { prom = null; throw e; })));
}

let postModCache = null, transModCache = null, extraModCache = null;
const loadPost = /* @__PURE__ */ createRetryableLoader(() => import('./post-shaders.mjs').then((m) => (postModCache = m)));
const loadTrans = /* @__PURE__ */ createRetryableLoader(() => import('./trans-shaders.mjs').then((m) => (transModCache = m)));
const loadExtra = /* @__PURE__ */ createRetryableLoader(() => import('./extra-shaders.mjs').then((m) => (extraModCache = m)));

function createLayouts(device) {
  const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, VF = V | F, C = GPUShaderStage.COMPUTE;
  const bU = { buffer: { type: 'uniform' } }, bR = { buffer: { type: 'read-only-storage' } }, bS = { buffer: { type: 'storage' } };
  const t2 = { texture: { sampleType: 'float', viewDimension: '2d' } }, tA = { texture: { sampleType: 'float', viewDimension: '2d-array' } };
  const d2 = { texture: { sampleType: 'depth', viewDimension: '2d' } }, dA = { texture: { sampleType: 'depth', viewDimension: '2d-array' } };
  const dM = { texture: { sampleType: 'depth', viewDimension: '2d', multisampled: true } };
  const sF = { sampler: { type: 'filtering' } }, sC = { sampler: { type: 'comparison' } };
  const s2d16 = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };
  const mk = (l) => device.createBindGroupLayout({ entries: l.map(([visibility, sp, b], binding) => ({ binding: b ?? binding, visibility, ...sp })) });
  const extG2 = new Map();
  const out = {
    frameOnly: mk([[VF, bU]]),
    sky: mk([[VF, bU], [F, t2], [F, sF]]),
    sh: mk([[VF, bU], [VF, bR], [F, tA], [F, sF], [V, bU], [V, bU], [F, tA], [F, bR]]),
    mainScene: mk([
      [VF, bU], [VF, bR], [F, tA], [F, tA], [F, tA], [F, sF], [F, dA], [F, sC],
      [F, bR], [F, bR], [F, bR], [F, t2], [F, t2], [F, sF],
      [F, tA], [F, tA], [F, tA], [F, bR], [F, bU], [F, dA],
      [F, tA, 23], [F, tA, 24], [F, bU, 25],
    ]),
    tr: mk([
      [VF, bU], [VF, bR], [F, t2], [F, d2], [F, sF], [F, dA], [F, sC], [F, t2], [F, sF],
      [F, bR], [F, bR], [F, bR], [F, tA], [F, tA], [F, sF], [F, tA], [F, tA], [F, bR], [F, bU], [F, dA],
    ]),
    water: mk([
      [VF, bU], [VF, sF], [F, sF],
      [VF, tA], [VF, tA], [F, t2], [VF, t2], [F, t2],
    ]),
    mi: mk([[V, bR]]), ms: mk([[V, bR], [V, bR], [V, bR], [V, bU]]), sc: mk([[V, bR], [V, bR]]), ss: mk([[V, bR], [V, bU]]),
    fUni: mk([[VF, bU]]),
    cl: mk([[C, bU], [C, bR], [C, bS], [C, bS]]), dr: mk([[F, dM]]),
    sg: mk([[F, bU], [F, d2], [F, t2], [F, sF]]), sb: mk([[F, bU], [F, t2], [F, d2], [F, bU], [F, sF]]),
    ssr: mk([[F, bU], [F, t2], [F, d2], [F, sF]]),
    taa: mk([[F, bU], [F, t2], [F, t2], [F, d2], [F, t2], [F, sF], [F, t2], [F, t2]]),
    blDn: mk([[C, bU], [C, t2], [C, sF], [C, s2d16], [C, s2d16], [C, s2d16]]),
    blUp: mk([[C, bU], [C, t2], [C, t2], [C, t2], [C, sF], [C, s2d16]]),
    cp: mk([[F, bU], [F, t2], [F, t2], [F, sF], [F, t2], [F, t2], [F, t2], [F, d2], [F, t2], [F, bU], [F, bR]]),
    cs: mk([[F, bU], [F, d2]]), wboitRes: mk([[F, bU], [F, t2], [F, t2]]), tileL: mk([[C, bU], [C, bR], [C, bS], [C, bU]]),
    pk: mk([[VF, bU], [VF, bR], [F, tA], [F, sF], [F, tA], [F, bR]]),
  };
  out.fieldGroup2 = (extSpecs) => {
    if (!extSpecs?.length) return out.fUni;
    const key = extSpecs.map((t) => `${t.dimension}:${t.sampleType}`).join('|');
    let bgl = extG2.get(key);
    if (!bgl) {
      bgl = device.createBindGroupLayout({
        entries: [{ binding: 0, visibility: VF, ...bU }, ...extSpecs.flatMap((t) => [
          { binding: t.bindingTex, visibility: VF, texture: { sampleType: t.sampleType, viewDimension: t.dimension } },
          { binding: t.bindingSmp, visibility: VF, sampler: { type: t.sampleType === 'unfilterable-float' ? 'non-filtering' : 'filtering' } },
        ])],
      });
      extG2.set(key, bgl);
    }
    return bgl;
  };
  return out;
}

export { injectDdgiWgsl };

/** Patch skinned vertex shaders to add per-instance joint palette base + clamped bone count from `n.ids.x` (`35.05`). */
export function patchCrowdSkinWgsl(code) {
  if (!code || !code.includes('fn evSkCore(')) return code;
  return code
    .replace(
      'fn evSkCore(pos:vec3f,nrm:vec3f,tan:vec4f,jts:vec4u,wts:vec4f,vi:u32)->SkG{',
      'fn evSkCore(pos:vec3f,nrm:vec3f,tan:vec4f,jts:vec4u,wts:vec4f,vi:u32,jPack:u32)->SkG{',
    )
    .replace(
      /let mj=max\(arrayLength\(&jointMatrices\),1u\)-1u;\s*let sm=jointMatrices\[min\(jts\.x,mj\)\]\*\(wts\.x\*iw\)\+jointMatrices\[min\(jts\.y,mj\)\]\*\(wts\.y\*iw\)\+jointMatrices\[min\(jts\.z,mj\)\]\*\(wts\.z\*iw\)\+jointMatrices\[min\(jts\.w,mj\)\]\*\(wts\.w\*iw\);/,
      'let mj=max(arrayLength(&jointMatrices),1u)-1u;let jB=jPack&0xfffffu;let jC=jPack>>20u;let jL=select(mj,min(jC-1u,mj),jC>0u);\nlet sm=jointMatrices[min(jB+min(jts.x,jL),mj)]*(wts.x*iw)+jointMatrices[min(jB+min(jts.y,jL),mj)]*(wts.y*iw)+jointMatrices[min(jB+min(jts.z,jL),mj)]*(wts.z*iw)+jointMatrices[min(jB+min(jts.w,jL),mj)]*(wts.w*iw);',
    )
    .replace(
      'fn evSk(v:VertexInSkinned,vi:u32)->SkG{return evSkCore(v.position,v.normal,v.tangent,v.joints,v.weights,vi);}',
      'fn evSk(v:VertexInSkinned,vi:u32,jPack:u32)->SkG{return evSkCore(v.position,v.normal,v.tangent,v.joints,v.weights,vi,jPack);}',
    )
    .replaceAll('evSk(v,vi)', 'evSk(v,vi,n.ids.x)');
}

function makeBuilders(device, layouts, msaa, swapFormat, getDdgiWgsl) {
  const d = device, samples = { count: msaa }, oneSample = { count: 1 };
  const vb1 = [VB_STD], vbC = [VB_STD, colorUv(4)], vbSC = [VB_STD, VB_SKIN, colorUv(6)];
  const mods = new Map(), mod = (code) => {
    const dg = getDdgiWgsl?.() || '';
    const patched = patchCrowdSkinWgsl(code);
    const src = dg ? injectDdgiWgsl(patched, dg) : patched;
    let m = mods.get(src);
    if (!m) { m = d.createShaderModule({ code: src }); mods.set(src, m); }
    return m;
  };
  const pl = (...l) => d.createPipelineLayout({ bindGroupLayouts: l }), b = layouts;
  const plSh = pl(b.sh, b.mi), plShS = pl(b.sh, b.ms), plShSc = pl(b.sh, b.ss);
  const plP = pl(b.mainScene, b.mi), plPS = pl(b.mainScene, b.ms), plPSc = pl(b.mainScene, b.sc);
  const plTr = pl(b.tr, b.mi), plWater = pl(b.tr, b.mi, b.water), plTrS = pl(b.tr, b.ms), plCl = pl(b.cl);
  const plPk = pl(b.pk, b.mi), plPkS = pl(b.pk, b.ms), plPkSc = pl(b.pk, b.sc);

  const dsSh = { format: 'depth16unorm', depthWriteEnabled: true, depthCompare: 'less-equal', depthBias: 2, depthBiasSlopeScale: 1.5 };
  const dsM = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' };
  const dsR = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater-equal' };
  const dsEq = { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'equal' };
  const dsA = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' };
  const hdr = [{ format: 'rgba16float' }], hdrBl = [{ format: 'rgba16float', blend: BLEND.alpha }], hdrPre = [{ format: 'rgba16float', blend: BLEND.premultiplied }], swapT = [{ format: swapFormat }], pkT = [{ format: 'r32uint' }];
  const addB = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
  const revB = { color: { srcFactor: 'zero', dstFactor: 'one-minus-src', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' } };
  const samplesA2c = msaa > 1 ? { count: msaa, alphaToCoverageEnabled: true } : samples;
  const rp = (layout, code, vs, fs, o = {}) => {
    const fn = (overrideMod = null) => {
      const m = overrideMod ?? mod(code);
      return {
        layout, vertex: { module: m, entryPoint: vs, buffers: o.vb ?? [] },
        ...(fs ? { fragment: { module: m, entryPoint: fs, targets: o.t ?? hdr } } : {}),
        primitive: { topology: o.top ?? 'triangle-list', cullMode: o.c ?? 'none', frontFace: o.ff ?? 'ccw', ...(o.top === 'line-strip' ? { stripIndexFormat: 'uint32' } : {}) },
        ...(o.ds ? { depthStencil: o.ds } : {}), ...(o.m === 2 ? { multisample: samplesA2c } : o.m === 1 ? { multisample: samples } : o.m === 0 ? { multisample: oneSample } : {}),
      };
    };
    fn.fs = fs;
    return fn;
  };
  const cp = (layout, code, entryPoint) => () => ({ _c: 1, layout, compute: { module: mod(code), entryPoint } });

  const described = {
    shO: rp(plSh, SHADOW_OPAQUE_WGSL, 'vs_shadow_mesh', null, { vb: vbC, c: 'back', ds: dsSh }),
    shOCW: rp(plSh, SHADOW_OPAQUE_WGSL, 'vs_shadow_mesh', null, { vb: vbC, c: 'back', ff: 'cw', ds: dsSh }),
    shC: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', 'fs_shadow_cutout', { vb: vbC, t: [], ds: dsSh }),
    shD: rp(plSh, SHADOW_OPAQUE_WGSL, 'vs_shadow_mesh', null, { vb: vbC, ds: dsSh }),
    sky: rp(pl(b.sky), SKY_WGSL, 'vs_sky', 'fs_sky', { ds: dsEq, m: 1 }),
    skyDirect: rp(pl(b.sky), SKY_WGSL, 'vs_sky', 'fs_sky_direct', { t: swapT, ds: dsEq, m: 1 }),
    pLine: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, top: 'line-list', ds: dsM, m: 1 }),
    pLineStrip: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, top: 'line-strip', ds: dsM, m: 1 }),
    pPoint: rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, top: 'point-list', ds: dsM, m: 1 }),
    pLineDirect: rp(plP, PBR_DIRECT_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_direct', { vb: vbC, top: 'line-list', t: swapT, ds: dsM, m: 1 }),
    pLineStripDirect: rp(plP, PBR_DIRECT_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_direct', { vb: vbC, top: 'line-strip', t: swapT, ds: dsM, m: 1 }),
    pPointDirect: rp(plP, PBR_DIRECT_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_direct', { vb: vbC, top: 'point-list', t: swapT, ds: dsM, m: 1 }),
  };
  for (const [k, fs, c, ff] of [['O', 'fs_pbr', 'back'], ['OCW', 'fs_pbr', 'back', 'cw'], ['C', 'fs_pbr_cutout'], ['D', 'fs_pbr'], ['CCW', 'fs_pbr_cutout', null, 'cw'], ['DCW', 'fs_pbr', null, 'cw']]) {
    described[`p${k}`] = rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', fs, { vb: vbC, c: c ?? undefined, ff, ds: dsM, m: 1 });
    described[`p${k}Direct`] = rp(plP, PBR_DIRECT_MESH_WGSL, 'vs_pbr_mesh', `${fs}_direct`, { vb: vbC, c: c ?? undefined, ff, t: swapT, ds: dsM, m: fs === 'fs_pbr_cutout' ? 2 : 1 });
  }
  for (const [k, c, ff] of [['Tr', 'back'], ['TrCW', 'back', 'cw'], ['TrDS'], ['TrDSCW', null, 'cw']]) {
    described[`p${k}`] = rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_blend', { vb: vbC, c: c ?? undefined, ff, t: hdrBl, ds: dsR, m: 0 });
  }

  const registerPost = (m) => {
    if (described.comp) return;
    Object.assign(described, {
      dRes: rp(pl(b.dr), m.DEPTH_RESOLVE_WGSL, 'vs_resolve_depth', 'fs_resolve_depth', { t: [], ds: dsA }),
      comp: rp(pl(b.cp), m.COMPOSITE_AGX_WGSL, 'vs_post', 'fs_composite', { t: swapT }),
      ssContact: rp(pl(b.cs), m.SS_CONTACT_SHADOW_WGSL, 'vs_post', 'fs_contact_shadow', { t: [{ format: 'r8unorm' }] }),
      sGen: rp(pl(b.sg), m.SSAO_GEN_WGSL, 'vs_post', 'fs_ssao_gen'),
      sBlr: rp(pl(b.sb), m.SSAO_BLUR_WGSL, 'vs_post', 'fs_ssao_blur'),
      sGenR8: rp(pl(b.sg), m.SSAO_GEN_WGSL, 'vs_post', 'fs_ssao_gen_r8', { t: [{ format: 'r8unorm' }] }),
      sBlrR8: rp(pl(b.sb), m.SSAO_BLUR_WGSL, 'vs_post', 'fs_ssao_blur_r8', { t: [{ format: 'r8unorm' }] }),
      ssr: rp(pl(b.ssr), m.SSR_WGSL, 'vs_post', 'fs_ssr'),
      ssrBlr: rp(pl(b.sb), m.SSR_BLUR_WGSL, 'vs_post', 'fs_ssr_blur'),
      taa: rp(pl(b.taa), m.TAA_WGSL, 'vs_post', 'fs_taa'),
      taaComp: rp(pl(b.taa), m.TAA_WGSL, 'vs_post', 'fs_taa_composite', { t: [{ format: 'rgba16float' }, { format: swapFormat }] }),
      bCsDn: cp(pl(b.blDn), m.BLOOM_WGSL, 'cs_bloom_down'),
      bCsUp: cp(pl(b.blUp), m.BLOOM_UP_WGSL, 'cs_bloom_up'),
    });
  };
  const registerTrans = (m) => {
    if (described.w) return;
    Object.assign(described, {
      w: rp(plWater, m.WATER_WGSL, 'vs_water', 'fs_water', { vb: vb1, ds: dsM, m: 0 }),
      gB: rp(plTr, m.GLASS_WGSL, 'vs_glass', 'fs_glass_back', { vb: vbC, c: 'front', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 0 }),
      gBCW: rp(plTr, m.GLASS_WGSL, 'vs_glass', 'fs_glass_back', { vb: vbC, c: 'front', ff: 'cw', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 0 }),
      gF: rp(plTr, m.GLASS_WGSL, 'vs_glass', 'fs_glass_front', { vb: vbC, c: 'back', ds: dsR, m: 0 }),
      gFCW: rp(plTr, m.GLASS_WGSL, 'vs_glass', 'fs_glass_front', { vb: vbC, c: 'back', ff: 'cw', ds: dsR, m: 0 }),
      gSB: rp(plTrS, m.GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_back', { vb: vbSC, c: 'front', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 0 }),
      gSBCW: rp(plTrS, m.GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_back', { vb: vbSC, c: 'front', ff: 'cw', t: [{ format: 'rgba16float', blend: addB }], ds: dsR, m: 0 }),
      gSF: rp(plTrS, m.GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_front', { vb: vbSC, c: 'back', ds: dsR, m: 0 }),
      gSFCW: rp(plTrS, m.GLASS_SKINNED_WGSL, 'vs_glass_skinned', 'fs_glass_front', { vb: vbSC, c: 'back', ff: 'cw', ds: dsR, m: 0 }),
      wboit: rp(plP, m.WBOIT_ACCUM_WGSL, 'vs_pbr_mesh', 'fs_wboit_accum', { vb: vbC, t: [{ format: 'rgba16float', blend: addB }, { format: 'r8unorm', blend: revB }], ds: dsR, m: 0 }),
      wboitCW: rp(plP, m.WBOIT_ACCUM_WGSL, 'vs_pbr_mesh', 'fs_wboit_accum', { vb: vbC, ff: 'cw', t: [{ format: 'rgba16float', blend: addB }, { format: 'r8unorm', blend: revB }], ds: dsR, m: 0 }),
      wboitRes: rp(pl(b.wboitRes), m.WBOIT_RESOLVE_WGSL, 'vs_post', 'fs_wboit_resolve', { t: hdrBl }),
      shCatch: rp(plP, m.SHADOW_CATCHER_WGSL, 'vs_pbr_mesh', 'fs_shadow_catcher', { vb: vbC, c: 'back', t: hdrPre, ds: dsR, m: 0 }),
      shCatchCW: rp(plP, m.SHADOW_CATCHER_WGSL, 'vs_pbr_mesh', 'fs_shadow_catcher', { vb: vbC, c: 'back', ff: 'cw', t: hdrPre, ds: dsR, m: 0 }),
      shCatchDS: rp(plP, m.SHADOW_CATCHER_WGSL, 'vs_pbr_mesh', 'fs_shadow_catcher', { vb: vbC, t: hdrPre, ds: dsR, m: 0 }),
    });
  };
  const registerExtra = (m) => {
    if (described.pSO) return;
    Object.assign(described, {
      shSO: rp(plShS, m.SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbSC, c: 'back', ds: dsSh }),
      shSOCW: rp(plShS, m.SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbSC, c: 'back', ff: 'cw', ds: dsSh }),
      shSC: rp(plShS, m.SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', 'fs_shadow_cutout', { vb: vbSC, t: [], ds: dsSh }),
      shSD: rp(plShS, m.SHADOW_SKINNED_WGSL, 'vs_shadow_mesh_skinned', null, { vb: vbSC, ds: dsSh }),
      shScO: rp(plShSc, m.SHADOW_SCATTER_RANGE_WGSL, 'vs_shadow_scatter', null, { vb: vbC, c: 'back', ds: dsSh }),
      shScC: rp(plShSc, m.SHADOW_SCATTER_RANGE_WGSL, 'vs_shadow_scatter', 'fs_shadow_cutout', { vb: vbC, t: [], ds: dsSh }),
      shScD: rp(plShSc, m.SHADOW_SCATTER_RANGE_WGSL, 'vs_shadow_scatter', null, { vb: vbC, ds: dsSh }),
      pSO: rp(plPS, m.PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, c: 'back', ds: dsM, m: 1 }),
      pSOCW: rp(plPS, m.PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, c: 'back', ff: 'cw', ds: dsM, m: 1 }),
      pSC: rp(plPS, m.PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_cutout', { vb: vbSC, ds: dsM, m: 1 }),
      pSD: rp(plPS, m.PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, ds: dsM, m: 1 }),
      pSCCW: rp(plPS, m.PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_cutout', { vb: vbSC, ff: 'cw', ds: dsM, m: 1 }),
      pSDCW: rp(plPS, m.PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr', { vb: vbSC, ff: 'cw', ds: dsM, m: 1 }),
      pSTr: rp(plPS, m.PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, c: 'back', t: hdrBl, ds: dsR, m: 0 }),
      pSTrCW: rp(plPS, m.PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, c: 'back', ff: 'cw', t: hdrBl, ds: dsR, m: 0 }),
      pSTrDS: rp(plPS, m.PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, t: hdrBl, ds: dsR, m: 0 }),
      pSTrDSCW: rp(plPS, m.PBR_MESH_SKINNED_WGSL, 'vs_pbr_mesh_skinned', 'fs_pbr_blend', { vb: vbSC, ff: 'cw', t: hdrBl, ds: dsR, m: 0 }),
      pScO: rp(plPSc, m.PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr', { vb: vbC, c: 'back', ds: dsM, m: 1 }),
      pScC: rp(plPSc, m.PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr_cutout', { vb: vbC, ds: dsM, m: 1 }),
      pScD: rp(plPSc, m.PBR_SCATTER_WGSL, 'vs_pbr_scatter', 'fs_pbr', { vb: vbC, ds: dsM, m: 1 }),
      pScODirect: rp(plPSc, m.PBR_SCATTER_DIRECT_WGSL, 'vs_pbr_scatter', 'fs_pbr_direct', { vb: vbC, c: 'back', t: swapT, ds: dsM, m: 1 }),
      pScCDirect: rp(plPSc, m.PBR_SCATTER_DIRECT_WGSL, 'vs_pbr_scatter', 'fs_pbr_cutout_direct', { vb: vbC, t: swapT, ds: dsM, m: 2 }),
      pScDDirect: rp(plPSc, m.PBR_SCATTER_DIRECT_WGSL, 'vs_pbr_scatter', 'fs_pbr_direct', { vb: vbC, t: swapT, ds: dsM, m: 1 }),
      cull: cp(plCl, m.CULL_COMPUTE_WGSL, 'cs_cull_scatter'),
      cl: cp(plCl, m.CLUSTER_LIGHTS_WGSL, 'cs_cluster_lights'),
      tileLights: cp(pl(b.tileL), m.ZBIN_TILE_LIGHTS_WGSL, 'cs_tile_light_masks'),
      zPreO: rp(plP, m.DEPTH_PREPASS_WGSL, 'vs_depth_prepass', null, { vb: vbC, c: 'back', ds: dsM, m: 1 }),
      zPreOCW: rp(plP, m.DEPTH_PREPASS_WGSL, 'vs_depth_prepass', null, { vb: vbC, c: 'back', ff: 'cw', ds: dsM, m: 1 }),
      zPreD: rp(plP, m.DEPTH_PREPASS_WGSL, 'vs_depth_prepass', null, { vb: vbC, ds: dsM, m: 1 }),
      pk: rp(plPk, m.PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick', { vb: vbC, c: 'back', t: pkT, ds: dsM }),
      pkCW: rp(plPk, m.PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick', { vb: vbC, c: 'back', ff: 'cw', t: pkT, ds: dsM }),
      pkC: rp(plPk, m.PICK_MESH_WGSL, 'vs_pick_mesh', 'fs_pick_cutout', { vb: vbC, t: pkT, ds: dsM }),
      pkS: rp(plPkS, m.PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick', { vb: vbSC, c: 'back', t: pkT, ds: dsM }),
      pkSCW: rp(plPkS, m.PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick', { vb: vbSC, c: 'back', ff: 'cw', t: pkT, ds: dsM }),
      pkSC: rp(plPkS, m.PICK_SKINNED_WGSL, 'vs_pick_mesh_skinned', 'fs_pick_cutout', { vb: vbSC, t: pkT, ds: dsM }),
      pkScO: rp(plPkSc, m.PICK_SCATTER_WGSL, 'vs_pick_scatter', 'fs_pick', { vb: vbC, c: 'back', t: pkT, ds: dsM }),
      pkScC: rp(plPkSc, m.PICK_SCATTER_WGSL, 'vs_pick_scatter', 'fs_pick_cutout', { vb: vbC, t: pkT, ds: dsM }),
    });
  };
  if (postModCache) registerPost(postModCache);
  if (transModCache) registerTrans(transModCache);
  if (extraModCache) registerExtra(extraModCache);

  return { described, registerPost, registerTrans, registerExtra };
}

/** Compile errors of `module` and of everything since the matching pushErrorScope, as one text, or null. */
export async function shaderProblem(device, module, onWarning = null) {
  let infoErr = null;
  const [error, info] = await Promise.all([
    device.popErrorScope?.() ?? null,
    module?.getCompilationInfo?.().catch((e) => { infoErr = e; return null; }) ?? null,
  ]);
  if (infoErr) {
    const msg = `getCompilationInfo() failed: ${infoErr?.message ?? infoErr}`;
    if (typeof onWarning === 'function') onWarning({ code: 'shader-compilation-info-failed', message: msg, error: infoErr });
    else warnOnce(msg);
  }
  const lines = (info?.messages ?? []).filter((m) => m.type === 'error').map((m) => `L${m.lineNum}:${m.linePos} ${m.message}`);
  return lines.length ? lines.join('; ') : error ? error.message || 'WGSL validation error' : null;
}

/** Let the material shader read its uniforms from a buffer, 16 bytes each, instead of the defaults written into it. */
function withLiveUniforms(wgsl, fields) {
  if (!fields.length) return wgsl;
  const read = { f32: '.x', vec2: '.xy', vec3: '.xyz', vec4: '', bool: '.x>0.5' };
  return `${wgsl.replace(/\bfn\s+g4_default_uniforms\b/, 'fn g4_declared_uniforms')}
@group(2)@binding(0)var<uniform>u_g4f:array<vec4f,${fields.length}>;
fn g4_default_uniforms()->G4FieldUniforms{return G4FieldUniforms(${fields.map((f, k) => `u_g4f[${k}]${read[f.type]}`).join(',')});}`;
}

export class Pipelines {
  /** `onReady` runs when a pipeline that a frame can use has been compiled. */
  constructor(device, { msaa, swapFormat, layouts = null, maxFieldPipelines = 64, onReady = () => {} }) {
    this.device = device; this.onReady = onReady; this.msaa = msaa; this.swapFormat = swapFormat;
    this.maxFieldPipelines = Math.max(8, maxFieldPipelines | 0);
    this.layouts = layouts ?? createLayouts(device);
    this.ddgiWgsl = '';
    const built = makeBuilders(device, this.layouts, msaa, swapFormat, () => this.ddgiWgsl);
    this.described = built.described;
    this._regPost = built.registerPost; this._regTrans = built.registerTrans; this._regExtra = built.registerExtra;
    this.ready = new Map(); this.building = new Map(); this._bgWarm = new Map(); this.small = new Map(); this.traits = -1; this.simpleFlags = 0; this.currentFrame = 0;
    this._nameIds = new Map(); this._nextId = 1;
    this._lastTrimmed = new Map();
    this._leanMods = new Map();
    this.composites = new Map(); this.rtts = new Map(); this.fields = new Map(); this.ownerOf = new Map();
  }

  setDdgiWgsl(wgsl = '') {
    if (this.ddgiWgsl === wgsl) return;
    this.ddgiWgsl = wgsl;
    this.small.clear();
    this._lastTrimmed.clear();
  }

  _leanMod(k, traits) {
    if (traits < 0) return null;
    const sf = this.simpleFlags;
    if ((/^p(O|D)(CW)?Direct$/.test(k) || /^pSc[OD]Direct$/.test(k)) && (traits & LEAN_DIRECT_FORBIDDEN) === 0) {
      const isSc = k.startsWith('pSc');
      const simpleMat = !isSc && (sf & 1) !== 0 && k !== 'pDDirect' && k !== 'pDCWDirect';
      const agxOnly = (sf & 2) !== 0;
      const mk = `${isSc ? 'pbrSc' : 'pbr'}:${traits}:${simpleMat ? 1 : 0}:${agxOnly ? 1 : 0}`;
      let mod = this._leanMods.get(mk);
      if (!mod) { mod = this.device.createShaderModule({ code: buildLeanDirectPbrWgsl(traits, isSc, { simpleMat, agxOnly }) }); this._leanMods.set(mk, mod); }
      return mod;
    }
    if (k === 'skyDirect' && (traits & LEAN_SKY_FORBIDDEN) === 0) {
      const agxOnly = (sf & 2) !== 0;
      const mk = `sky:${traits}:${agxOnly ? 1 : 0}`;
      let mod = this._leanMods.get(mk);
      if (!mod) { mod = this.device.createShaderModule({ code: buildLeanSkyDirectWgsl(traits, agxOnly) }); this._leanMods.set(mk, mod); }
      return mod;
    }
    if ((k === 'shO' || k === 'shOCW' || k === 'shD') && (sf & 5) === 5) {
      let mod = this._leanMods.get('shOLean');
      if (!mod) { mod = this.device.createShaderModule({ code: buildLeanShadowOpaqueWgsl() }); this._leanMods.set('shOLean', mod); }
      return mod;
    }
    return null;
  }

  _leanDesc(k, descOrFn, traits) {
    const mod = this._leanMod(k, traits);
    if (!mod) return null;
    if (typeof descOrFn === 'function') return descOrFn(mod);
    return { ...descOrFn, vertex: { ...descOrFn.vertex, module: mod }, ...(descOrFn.fragment ? { fragment: { ...descOrFn.fragment, module: mod } } : {}) };
  }

  isTrimmable(k) {
    const fn = this.described[k];
    if (!fn) return /^pSc[OCD](Direct)?$/.test(k) || /^gS?[BF](CW)?$/.test(k) || this.ownerOf.has(k);
    if (fn.fs && TRIM_FS_RE.test(fn.fs)) return true;
    return (k === 'shO' || k === 'shOCW' || k === 'shD') && (this.simpleFlags & 5) === 5;
  }

  _isLeanCandidate(k, traits) {
    if (traits < 0) return false;
    if ((/^p(O|D)(CW)?Direct$/.test(k) || /^pSc[OD]Direct$/.test(k)) && (traits & LEAN_DIRECT_FORBIDDEN) === 0) return true;
    if (k === 'skyDirect' && (traits & LEAN_SKY_FORBIDDEN) === 0) return true;
    if ((k === 'shO' || k === 'shOCW' || k === 'shD') && (this.simpleFlags & 5) === 5) return true;
    return false;
  }

  /**
   * Canonicalize traits for non-lean trimmed pipelines: strip G4_HDRI because full PBR shaders always bind HDRI/fallback
   * textures and branch cheaply on u_frame.hdriParams.w > 0.75 — so calling setHDRI() after mountViewer() hits the
   * already-compiled pipeline in 0 ms (eliminates ~1.2 s Dawn/FXC recompile!). Lean 1-ball direct scenes stay unaffected.
   */
  _effTraits(k, traits) {
    if (traits < 0 || this._isLeanCandidate(k, traits)) return traits;
    return traits & ~HDRI_TRAIT_BIT;
  }

  /** Integer key `(nameId * 0x800000) + (leanBit << 21) + (simpleFlags << 18) + effTraits` (18 traits, zero collision). */
  _key(name, traits) {
    let id = this._nameIds.get(name);
    if (id === undefined) { id = this._nextId++; this._nameIds.set(name, id); }
    const isLean = this._isLeanCandidate(name, traits);
    const eff = this._effTraits(name, traits);
    return id * 8388608 + (eff < 0 ? 8388607 : ((eff & 0x3ffff) | ((this.simpleFlags & 7) << 18) | (isLean ? 2097152 : 0)));
  }

  hasKnownName(k) { return k in this.described || POST_KEYS.has(k) || TRANS_KEYS.has(k) || EXTRA_KEYS.has(k) || this.ownerOf.has(k); }

  async _ensureDescribed(k) {
    if (this.described[k]) return true;
    const own = this.ownerOf.get(k);
    if (own?.prep) await own.prep;
    if (this.described[k]) return true;
    if (POST_KEYS.has(k)) { this._regPost(postModCache = await loadPost()); return Boolean(this.described[k]); }
    if (TRANS_KEYS.has(k)) { this._regTrans(transModCache = await loadTrans()); return Boolean(this.described[k]); }
    if (EXTRA_KEYS.has(k)) { this._regExtra(extraModCache = await loadExtra()); return Boolean(this.described[k]); }
    return false;
  }

  /** Compile a list of pipelines in the background. Rejects when one fails, after saying so. */
  ensure(names) {
    return Promise.all(names.filter((k) => !this.ready.has(k)).map((k) => {
      let p = this.building.get(k);
      if (!p) {
        p = (async () => {
          const ok = await this._ensureDescribed(k);
          if (!ok) { this.building.delete(k); return; }
          const { _c: compute, ...desc } = this.described[k]();
          const made = await (compute ? this.device.createComputePipelineAsync(desc) : this.device.createRenderPipelineAsync(desc));
          this.ready.set(k, made); this.building.delete(k); this.onReady();
        })().catch(async (e) => {
          // Clear building entry on transient chunk load failure so retries succeed; keep broken compiled shaders latched.
          if (!this.described[k]) this.building.delete(k);
          const own = this.ownerOf.get(k);
          if (own) { await own.ready?.catch((err) => warnOnce(`Field shader "${k}" prep failed: ${err?.message ?? err}`)); own.fail(e.message); } else console.error(`[Gelatin] The shader "${k}" does not compile, so what it draws is left out: ${e.message}`);
          throw e;
        });
        this.building.set(k, p);
      }
      return p;
    })).then(() => undefined);
  }

  /**
   * Single-pass trait compile: compiles ONLY the trimmed variant matching `traits` (no wasted full compile before frame 0!).
   */
  ensureTrimmed(names, traits) {
    return Promise.all(names.map((k) => {
      const key = this._key(k, traits);
      if (this.small.has(key)) return null;
      let p = this.building.get(key);
      if (!p) {
        p = (async () => {
          const ok = await this._ensureDescribed(k);
          if (!ok) { this.building.delete(key); return; }
          const eff = this._effTraits(k, traits);
          const lean = this._leanDesc(k, this.described[k], traits);
          const desc = lean ?? this.described[k]();
          const canTrim = !lean && eff >= 0 && TRIM_FS_RE.test(desc.fragment?.entryPoint);
          const finalDesc = lean ?? (canTrim ? trimDesc(desc, eff) : desc);
          const made = await this.device.createRenderPipelineAsync(finalDesc);
          this.small.set(key, made);
          this._lastTrimmed.set(k, made);
          if (!canTrim && !lean) this.ready.set(k, made);
          this.building.delete(key);
          this.onReady();
        })().catch((e) => {
          this.building.delete(key);
          console.warn(`[Gelatin] The short version of the shader "${k}" does not compile, falling back: ${e.message}`);
          return this.start([k]);
        });
        this.building.set(key, p);
      }
      return p;
    })).then(() => undefined);
  }

  /** The same for what can be left out of a frame: never rejects. */
  start(names) { return Promise.all(names.map((k) => this.ensure([k]).catch(() => { /* ensure() has said so */ }))).then(() => undefined); }

  /** Speculative low-priority warmup (e.g. full untrimmed fallback): never blocks idle()/whenTexturesReady(). */
  warmBackground(k) {
    if (this.ready.has(k) || this.building.has(k) || this._bgWarm.has(k)) return;
    const p = (async () => {
      const ok = await this._ensureDescribed(k);
      if (!ok) return;
      const { _c: compute, ...desc } = this.described[k]();
      const made = await (compute ? this.device.createComputePipelineAsync(desc) : this.device.createRenderPipelineAsync(desc));
      this.ready.set(k, made); this.onReady();
    })().catch(() => { /* best-effort background warmup */ }).finally(() => this._bgWarm.delete(k));
    this._bgWarm.set(k, p);
  }

  /** Touch custom field owner recency & currentFrame so active-frame pipelines are never evicted (`17.11`). */
  _touchField(k) {
    const own = this.ownerOf.get(k);
    if (!own) return;
    own.lastUsedFrame = this.currentFrame;
    if (own.id && this.fields.has(own.id)) {
      this.fields.delete(own.id);
      this.fields.set(own.id, own);
    }
  }

  /** The pipeline called `k`, or null while it is on its way or when it is broken: leave the draw out then. */
  use(k) {
    this._touchField(k);
    const key = this._key(k, this.traits);
    const exact = this.small.get(key);
    if (exact) return exact;
    const p = this.ready.get(k);
    if (p) return this.trimmed(k, p, this.described[k]);
    // Single-pass boot path: if a trimmed variant was compiled for earlier traits and full `p` isn't warmed yet, kick off new trimmed + fallback!
    const prev = this._lastTrimmed.get(k);
    if (prev && this.described[k]) {
      const fs = this.described[k].fs;
      if (this.traits >= 0 && fs && TRIM_FS_RE.test(fs)) {
        this.ensureTrimmed([k], this.traits);
        return prev;
      }
    }
    if (!this.building.has(k) && !this.building.has(key)) {
      if (this.traits >= 0 && this.isTrimmable(k)) {
        this.ensureTrimmed([k], this.traits);
      } else {
        this.start([k]);
      }
    }
    return null;
  }

  /**
   * `full` with only what the scene uses of the surface shader (`traits`), or `full` itself until that has been compiled.
   */
  trimmed(name, full, describe) {
    const id = this._key(name, this.traits), known = this.small.get(id);
    if (known) return known;
    this.small.set(id, full);
    const lean = this._leanDesc(name, describe, this.traits);
    if (!lean) {
      if (!this.isTrimmable(name)) return full;
      const eff = this._effTraits(name, this.traits);
      const desc = describe();
      if (eff === -1 || !TRIM_FS_RE.test(desc.fragment?.entryPoint)) return full;
      this.building.set(id, this.device.createRenderPipelineAsync(trimDesc(desc, eff))
        .then((made) => { this.small.set(id, made); this._lastTrimmed.set(name, made); this.onReady(); }, (e) => console.warn(`[Gelatin] The short version of the shader "${name}" does not compile, so the full one stays in use: ${e.message}`))
        .finally(() => this.building.delete(id)));
      return full;
    }
    this.building.set(id, this.device.createRenderPipelineAsync(lean)
      .then((made) => { this.small.set(id, made); this._lastTrimmed.set(name, made); this.onReady(); }, (e) => console.warn(`[Gelatin] The short version of the shader "${name}" does not compile, so the full one stays in use: ${e.message}`))
      .finally(() => this.building.delete(id)));
    return full;
  }

  /** Resolves when nothing is being compiled any more. */
  async idle() { while (this.building.size) { const now = [...this.building.values()]; await Promise.allSettled(now); if (now.length === this.building.size) return; } }

  /** The pipeline called `k` for a step that no frame can do without. Compiled on the spot when it is not there yet. */
  get(k) {
    this._touchField(k);
    const key = this._key(k, this.traits);
    const t = this.small.get(key);
    if (t) return t;
    let p = this.ready.get(k);
    if (!p && this.described[k]) {
      const lean = this._leanDesc(k, this.described[k], this.traits);
      if (lean) {
        p = this.device.createRenderPipeline(lean);
        this.small.set(key, p);
        this._lastTrimmed.set(k, p);
        return p;
      }
      const { _c: compute, ...desc } = this.described[k]();
      if (!compute && this.traits >= 0 && TRIM_FS_RE.test(desc.fragment?.entryPoint)) {
        p = this.device.createRenderPipeline(trimDesc(desc, this._effTraits(k, this.traits)));
        this.small.set(key, p);
        this._lastTrimmed.set(k, p);
        return p;
      }
      p = compute ? this.device.createComputePipeline(desc) : this.device.createRenderPipeline(desc);
      this.ready.set(k, p);
    }
    return p ?? this._lastTrimmed.get(k) ?? null;
  }

  /** The last pass, for a target that is not the canvas. */
  composite(format) {
    if (!this.described.comp) { this.start(['comp']); return null; }
    if (!format || format === this.swapFormat) return this.get('comp');
    let p = this.composites.get(format);
    if (!p) {
      const desc = this.described.comp();
      p = this.device.createRenderPipeline({ ...desc, fragment: { ...desc.fragment, targets: [{ format }] } });
      this.composites.set(format, p);
    }
    return p;
  }

  /** Synchronous 1x pipeline for offscreen renderToTexture targets (linear HDR for `rgba16float`, tone-mapped SDR otherwise). */
  rtt(name, format = 'rgba8unorm') {
    const hdr = format === 'rgba16float';
    const dk = name === 'sky' ? (hdr ? 'sky' : 'skyDirect') : (/^(p(O|C|D)(CW)?|pLine|pLineStrip|pPoint)$/.test(name) ? (hdr ? name : `${name}Direct`) : null);
    if (!dk || !this.described[dk]) return null;
    const key = `${dk}:${format}:${this.traits}`;
    let p = this.rtts.get(key);
    if (!p) {
      const desc = this.described[dk]();
      const lean = hdr ? null : this._leanDesc(dk, desc, this.traits);
      const base = lean ?? desc;
      const consts = !lean && this.traits >= 0 && /^fs_(pbr|sky)/.test(base.fragment?.entryPoint) ? traitConstants(this.traits) : undefined;
      p = this.device.createRenderPipeline({
        ...base,
        fragment: { ...base.fragment, targets: [{ format }], ...(consts ? { constants: consts } : {}) },
        multisample: { count: 1 },
      });
      this.rtts.set(key, p);
    }
    return p;
  }

  /** Evict least-recently-used custom field pipeline entry not used in the current frame (`17.11`). */
  _evictLruField() {
    while (this.fields.size >= this.maxFieldPipelines) {
      let victimKey;
      for (const [k, entry] of this.fields) {
        if (this.currentFrame <= 0 || (entry.lastUsedFrame ?? -1) < this.currentFrame) {
          victimKey = k;
          break;
        }
      }
      if (victimKey === undefined) return false;
      const entry = this.fields.get(victimKey);
      this.fields.delete(victimKey);
      if (entry?.variantKeys) {
        for (const vk of entry.variantKeys) {
          delete this.described[vk];
          this.ready.delete(vk);
          this.ownerOf.delete(vk);
          this._lastTrimmed.delete(vk);
          const nid = this._nameIds.get(vk);
          if (nid !== undefined) {
            const lo = nid * 8388608, hi = lo + 8388608;
            for (const sk of [...this.small.keys()]) if (sk >= lo && sk < hi) this.small.delete(sk);
          }
        }
      }
    }
    return true;
  }

  /**
   * A defineMaterial() shader for 'mesh', 'skinned' or 'scatter' with frame-safe LRU cache eviction.
   */
  field(graph, mode, label, onBroken) {
    const id = `${mode}:${graph.hash ?? graph.wgsl}`, known = this.fields.get(id);
    if (known) {
      known.lastUsedFrame = this.currentFrame;
      // LRU touch: move to MRU end of Map
      this.fields.delete(id);
      this.fields.set(id, known);
      return known.broken ? null : known;
    }
    this._evictLruField();
    const variantKeys = [];
    const made = {
      id, lastUsedFrame: this.currentFrame, broken: false, ready: null, prep: null, variantKeys,
      name: (variant) => `${id} ${variant}`,
      fail(why) { if (made.broken) return; made.broken = true; console.error(`[Gelatin] The shader of material "${label}" does not compile, so it is drawn without it: ${why}`); onBroken(); },
    };
    this.fields.set(id, made);
    const d = this.device, l = this.layouts;
    const variants = [
      ['opaque', 'fs_pbr', { format: 'rgba16float' }, true, 'back', this.msaa],
      ['cutout', 'fs_pbr', { format: 'rgba16float' }, true, 'none', this.msaa],
      ['blend', 'fs_pbr_blend', { format: 'rgba16float', blend: BLEND.alpha }, false, 'back', 1],
      ['blendDS', 'fs_pbr_blend', { format: 'rgba16float', blend: BLEND.alpha }, false, 'none', 1],
    ];
    for (const [variant] of variants) for (const suffix of ['', 'CW']) {
      const k = made.name(variant + suffix);
      variantKeys.push(k);
      this.ownerOf.set(k, made);
    }
    const buildFromMod = (m) => {
      this._regExtra(m);
      const fields = m.extractFieldUniforms(graph);
      const extTextures = m.normalizeExtTextureSpecs(graph.textures, graph.texturesUsed, d.limits?.maxSampledTexturesPerShaderStage ?? 16);
      const group2Layout = fields.length || extTextures.length ? l.fieldGroup2(extTextures) : null;
      made.group2Layout = group2Layout;
      made.extTextures = extTextures;
      d.pushErrorScope?.('validation');
      const code = injectDdgiWgsl(patchCrowdSkinWgsl(m.buildCustomFieldPbrWgsl(withLiveUniforms(graph.wgsl, fields), mode, {
        ast: graph.ast,
        hasAnalyticalHeightGrad: graph.hasAnalyticalHeightGrad,
        heightGradFn: graph.heightGradFn,
        displacementSpace: graph.vertexCompiled?.displacementSpace,
        extTextures,
      })), this.ddgiWgsl);
      const module = d.createShaderModule({ code });
      const layout = d.createPipelineLayout({ bindGroupLayouts: [l.mainScene, { mesh: l.mi, skinned: l.ms, scatter: l.sc }[mode], ...(group2Layout ? [group2Layout] : [])] });
      const like = this.described[{ mesh: 'pO', skinned: 'pSO', scatter: 'pScO' }[mode]];
      for (const [variant, entryPoint, target, depthWriteEnabled, cullMode, sampleCount] of variants) {
        for (const [suffix, frontFace] of [['', 'ccw'], ['CW', 'cw']]) {
          const k = made.name(variant + suffix);
          this.described[k] = Object.assign(() => {
            const base = like();
            return {
              ...base, layout, vertex: { ...base.vertex, module }, fragment: { module, entryPoint, targets: [target] },
              primitive: { topology: 'triangle-list', cullMode, frontFace },
              depthStencil: { ...base.depthStencil, depthWriteEnabled },
              multisample: { count: sampleCount },
            };
          }, { fs: entryPoint });
        }
      }
      return shaderProblem(d, module).then((why) => { if (why) made.fail(why); });
    };
    if (extraModCache) {
      made.ready = buildFromMod(extraModCache);
    } else {
      made.prep = loadExtra().then((m) => buildFromMod(extraModCache = m));
      made.ready = made.prep;
    }
    return made;
  }
}
