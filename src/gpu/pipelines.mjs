// Every bind group layout and pipeline of the WebGPU renderer. Core pipelines live in shaders-core.mjs;
// optional post-FX, water/glass, skinned/scatter/custom-field shaders are lazily dynamic-imported on demand.
import { VERTEX_STRIDE_BYTES, warnOnce } from '../core/index.mjs';
import { traitBits, traitConstants, filterStageConstants, rememberShaderCode, LEAN_DIRECT_FORBIDDEN, LEAN_SKY_FORBIDDEN, buildLeanDirectPbrWgsl, buildLeanSkyDirectWgsl, buildLeanShadowOpaqueWgsl, injectDdgiWgsl, injectClipWgsl, hasFieldVertex } from './pbr-include.mjs';
import { SHADOW_WGSL, SHADOW_OPAQUE_WGSL, SKY_WGSL, PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL } from './shaders-core.mjs';

const HDRI_TRAIT_BIT = traitBits({ HDRI: true }), KHR_EXT_BIT = traitBits({ KHR_EXT: true }), CLIP_TRAIT_BIT = traitBits({ CLIP: true }), LIGHTMAP_BIT = traitBits({ LIGHTMAP: true }), LIGHT_EXT_BIT = traitBits({ LIGHT_EXT: true });
const TRIM_FS_RE = /^fs_(pbr|sky|meshlet|glass|wboit_accum|shadow_catcher)/;
const MATERIAL_BITS = /* @__PURE__ */ traitBits({ ANISO: 1, COAT: 1, SSS: 1, PICTURES: 1, TRIPLANAR: 1, KHR_EXT: 1 });
const TRAIT_SPAN = 4294967296;
/** Integer pipeline-key span per shader name (`2^38`): `_key()` packs and `_evictFieldKey()` unpacks with this one constant. */
export const KEY_SPAN = 274877906944;
/** Shared 16-bit depth-stencil state for built-in and custom (`addShadowPass`) shadow casters (kept identical for sun and lamp shadows). */
export const SHADOW_DEPTH_STENCIL = /* @__PURE__ */ Object.freeze({
  format: 'depth16unorm',
  depthWriteEnabled: true,
  depthCompare: 'less-equal',
  depthBias: 2,
  depthBiasSlopeScale: 1.5,
});
const trimDesc = (desc, eff) => {
  const vc = /^vs_pbr/.test(desc.vertex?.entryPoint)
    ? filterStageConstants(desc.vertex.module, desc.vertex.entryPoint, { G4_KHR_EXT: (eff & KHR_EXT_BIT) ? 1 : 0 })
    : undefined;
  const fc = desc.fragment
    ? filterStageConstants(desc.fragment.module, desc.fragment.entryPoint, traitConstants(eff))
    : undefined;
  return {
    ...desc,
    ...(vc ? { vertex: { ...desc.vertex, constants: vc } } : null),
    ...(desc.fragment ? { fragment: { ...desc.fragment, ...(fc ? { constants: fc } : null) } } : null),
  };
};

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

const bf = (s, d, o = 'add') => ({ srcFactor: s, dstFactor: d, operation: o });
const ba = /* @__PURE__ */ bf('one', 'one-minus-src-alpha');
const bAlpha = /* @__PURE__ */ Object.freeze({ color: bf('src-alpha', 'one-minus-src-alpha'), alpha: ba });
export const BLEND = /* @__PURE__ */ Object.freeze({
  normal: bAlpha, alpha: bAlpha,
  additive: { color: bf('src-alpha', 'one'), alpha: bf('one', 'one') },
  multiply: { color: bf('dst', 'one-minus-src-alpha'), alpha: ba },
  subtractive: { color: bf('src-alpha', 'one', 'reverse-subtract'), alpha: bf('zero', 'one') },
  premultiplied: { color: ba, alpha: ba },
});

export const hasCustomRenderState = (l) => Boolean(l && (l.depthTest === false || typeof l.depthWrite === 'boolean' || l.colorWrite === false || (l.blending && l.blending !== 'normal') || l.blend || l.polygonOffset || l.stencil));
export const resolveBlendState = (l) => (!l ? null : l.blend && (l.blend.color || l.blend.alpha) ? { color: l.blend.color ?? BLEND.alpha.color, alpha: l.blend.alpha ?? BLEND.alpha.alpha } : (l.blending && l.blending !== 'normal' ? (BLEND[l.blending] ?? BLEND.alpha) : null));

/** Bind `@group(2)` and `@group(3)` for `pipe` from its recorded layouts; returns `false` (skip draw) if a required `@group(3)` bind group is missing. */
export function bindPipelineGroups23(pass, pipes, pipe, group2Bg, emptyBg, getGroup3ForLayout) {
  if (!pipe) return false;
  const groups = pipes?._pipeGroups?.get(pipe);
  const g2 = groups?.[2] ?? null, g3 = groups?.[3] ?? null, emptyL = pipes?.layouts?.empty ?? null;
  const ownsG2 = Boolean(g2 && g2 !== emptyL);
  let g3Bg = null;
  if (g3) {
    g3Bg = typeof getGroup3ForLayout === 'function' ? getGroup3ForLayout(g3) : pipes?.getCachedGroup3?.(g3) ?? null;
    if (!g3Bg) return false;
  }
  if (group2Bg) {
    if (ownsG2 || !groups) pass.setBindGroup(2, group2Bg);
  } else if (!ownsG2 && g2 && g2 === emptyL) {
    if (!emptyBg) return false;
    pass.setBindGroup(2, emptyBg);
  }
  if (g3Bg) pass.setBindGroup(3, g3Bg);
  return true;
}

// Lazy chunk loaders (paths do not match /gpu/, so esbuild splits them out of the minimal 1-ball bundle).
const POST_RE = /^(dRes|comp|ssContact|s(Gen|Blr)(R8)?|ssr(Blr)?|taa(Comp)?|bCs(Dn|Up))$/;
const TRANS_RE = /^(w|gS?[BF](CW)?|wboitS?(CW|Res)?|shCatch(CW|DS)?)$/;
const EXTRA_RE = /^(sh(S|[OCD](CW)?Clip)|dCopy|p(Tr|S[OCDT]|Sc)|cull$|cl$|tileLights$|zPre|pk)/;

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
  return {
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
    water: mk([[VF, bU], [VF, sF], [F, sF], [VF, tA], [VF, tA], [F, t2], [VF, t2], [F, t2]]),
    glass: mk([[F, tA], [F, tA]]),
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
    dCopy: mk([[F, d2]]),
    stRes: mk([[F, { texture: { sampleType: 'uint', viewDimension: '2d', multisampled: true } }]]),
    empty: mk([]),
    lightExt: mk([[F, bR], [F, bR], [F, tA], [F, sF]]),
  };
}

export { injectDdgiWgsl };

/** Patch skinned vertex shaders to add per-instance joint palette base + clamped bone count from `n.ids.x` (`35.05`). */
export function patchCrowdSkinWgsl(code) {
  if (!code || !code.includes('fn evSkCore(')) return code;
  return code
    .replace('vi:u32)->SkG{', 'vi:u32,jPack:u32)->SkG{')
    .replace('let mj=max(arrayLength(&jointMatrices),1u)-1u;', 'let mj=max(arrayLength(&jointMatrices),1u)-1u;let jB=jPack&0xfffffu;let jC=jPack>>20u;let jL=select(mj,min(jC-1u,mj),jC>0u);')
    .replace(/min\(jts\.([xyzw]),mj\)/g, 'min(jB+min(jts.$1,jL),mj)')
    .replace('fn evSk(v:VertexInSkinned,vi:u32)->SkG{return evSkCore(v.position,v.normal,v.tangent,v.joints,v.weights,vi);}', 'fn evSk(v:VertexInSkinned,vi:u32,jPack:u32)->SkG{return evSkCore(v.position,v.normal,v.tangent,v.joints,v.weights,vi,jPack);}')
    .replaceAll('evSk(v,vi)', 'evSk(v,vi,n.ids.x)');
}

function makeBuilders(device, layouts, msaa, swapFormat, getDdgiWgsl, depthFormat = 'depth32float') {
  const d = device, samples = { count: msaa }, oneSample = { count: 1 }, vbC = [VB_STD, colorUv(4)];
  const mods = new Map(), mod = (code) => {
    const dg = getDdgiWgsl?.() || '', patched = patchCrowdSkinWgsl(code), src = dg ? injectDdgiWgsl(patched, dg) : patched;
    let m = mods.get(src);
    if (!m) { m = rememberShaderCode(d.createShaderModule({ code: src }), src); mods.set(src, m); }
    return m;
  };
  const plGroups = new WeakMap(), pl = (...l) => { const p = d.createPipelineLayout({ bindGroupLayouts: l }); plGroups.set(p, l); return p; };
  const b = layouts, plSh = pl(b.sh, b.mi), plP = pl(b.mainScene, b.mi);
  const dsSh = SHADOW_DEPTH_STENCIL;
  const dsM = { format: depthFormat, depthWriteEnabled: true, depthCompare: 'greater-equal' };
  const dsEq = { format: depthFormat, depthWriteEnabled: false, depthCompare: 'equal' };
  const hdr = [{ format: 'rgba16float' }], swapT = [{ format: swapFormat }];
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
    fn.fs = fs; fn.code = code; return fn;
  };

  const described = {
    shO: rp(plSh, SHADOW_OPAQUE_WGSL, 'vs_shadow_mesh', null, { vb: vbC, c: 'back', ds: dsSh }),
    shOCW: rp(plSh, SHADOW_OPAQUE_WGSL, 'vs_shadow_mesh', null, { vb: vbC, c: 'back', ff: 'cw', ds: dsSh }),
    shC: rp(plSh, SHADOW_WGSL, 'vs_shadow_mesh', 'fs_shadow_cutout', { vb: vbC, t: [], ds: dsSh }),
    shD: rp(plSh, SHADOW_OPAQUE_WGSL, 'vs_shadow_mesh', null, { vb: vbC, ds: dsSh }),
    sky: rp(pl(b.sky), SKY_WGSL, 'vs_sky', 'fs_sky', { ds: dsEq, m: 1 }),
    skyDirect: rp(pl(b.sky), SKY_WGSL, 'vs_sky', 'fs_sky_direct', { t: swapT, ds: dsEq, m: 1 }),
  };
  for (const [k, top] of [['Line', 'line-list'], ['LineStrip', 'line-strip'], ['Point', 'point-list']]) {
    described[`p${k}`] = rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr', { vb: vbC, top, ds: dsM, m: 1 });
    described[`p${k}Direct`] = rp(plP, PBR_DIRECT_MESH_WGSL, 'vs_pbr_mesh', 'fs_pbr_direct', { vb: vbC, top, t: swapT, ds: dsM, m: 1 });
  }
  for (const [k, fs, c, ff] of [['O', 'fs_pbr', 'back'], ['OCW', 'fs_pbr', 'back', 'cw'], ['C', 'fs_pbr_cutout'], ['D', 'fs_pbr'], ['CCW', 'fs_pbr_cutout', null, 'cw'], ['DCW', 'fs_pbr', null, 'cw']]) {
    described[`p${k}`] = rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', fs, { vb: vbC, c: c ?? undefined, ff, ds: dsM, m: 1 });
    described[`p${k}Direct`] = rp(plP, PBR_DIRECT_MESH_WGSL, 'vs_pbr_mesh', `${fs}_direct`, { vb: vbC, c: c ?? undefined, ff, t: swapT, ds: dsM, m: fs === 'fs_pbr_cutout' ? 2 : 1 });
  }

  const regArgs = { msaa, rp, mod, pl, b, plSh, plP, vbStd: VB_STD, colorUv, vbC, dsSh, dsM, swapT, depthFormat, BLEND };
  const registerPost = (pm, em) => em.registerPostDescribed(described, pm, regArgs);
  const registerTrans = (tm, em) => em.registerTransDescribed(described, tm, regArgs);
  const registerExtra = (em) => em.registerExtraDescribed(described, regArgs);
  if (extraModCache) {
    registerExtra(extraModCache);
    if (postModCache) registerPost(postModCache, extraModCache);
    if (transModCache) registerTrans(transModCache, extraModCache);
  }

  return { described, registerPost, registerTrans, registerExtra, mod, plGroups };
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

export class Pipelines {
  /** `onReady` runs when a pipeline that a frame can use has been compiled. */
  constructor(device, { msaa, swapFormat, depthFormat = 'depth32float', layouts = null, maxFieldPipelines = 64, onReady = () => {} }) {
    this.device = device; this.onReady = onReady; this.msaa = msaa; this.swapFormat = swapFormat; this.depthFormat = depthFormat;
    this.maxFieldPipelines = Math.max(8, maxFieldPipelines | 0);
    this.layouts = layouts ?? createLayouts(device);
    this.ddgiWgsl = ''; this._lmInject = null; this._lxInject = null; this._svInject = null; this._sunVisActive = false; this._extLayouts = new Map(); this._cacheGen = 0;
    this._pipeGroups = new WeakMap(); this._group3Cache = new Map();
    const built = makeBuilders(device, this.layouts, msaa, swapFormat, () => this.ddgiWgsl, depthFormat);
    this.described = built.described; this._mod = built.mod; this._plGroups = built.plGroups;
    this._regPost = built.registerPost; this._regTrans = built.registerTrans; this._regExtra = built.registerExtra;
    this.ready = new Map(); this.building = new Map(); this.small = new Map(); this.traits = -1; this.simpleFlags = 0; this.currentFrame = 0;
    this._nameIds = new Map(); this._nextId = 1;
    this._lastTrimmed = new Map();
    this._leanMods = new Map();
    this._stateVariants = new Map(); this._stBitPipes = new Array(8).fill(null);
    this.depthOnlyBundles = null; this._depthBundleProbe = null;
    this.composites = new Map(); this.rtts = new Map(); this.fields = new Map(); this.ownerOf = new Map();
  }

  _clearCaches() {
    this.small.clear(); this._lastTrimmed.clear(); this._stateVariants.clear(); this._failedMaterialKeys?.clear(); this._cacheGen++;
    const q = this._deferredMaterials;
    if (q) { q.jobs.clear(); q.generation++; }
  }
  setDdgiWgsl(wgsl = '') { if (this.ddgiWgsl !== wgsl) { this.ddgiWgsl = wgsl; this._clearCaches(); } }
  setLightmapInjector(fn) { if (this._lmInject !== fn) { this._lmInject = fn; this._clearCaches(); } }
  setLightExtInjector(fn) { if (this._lxInject !== fn) { this._lxInject = fn; this._clearCaches(); } }
  setSunVisInjector(fn) { if (this._svInject !== fn) { this._svInject = fn; if (this._sunVisActive) this._dropSunVisCaches(true); } }
  setSunVisActive(on) { const v = Boolean(on); if (this._sunVisActive !== v) { this._sunVisActive = v; this._dropSunVisCaches(false); } }
  _dropSunVisCaches(clearSmall = true) {
    if (clearSmall) { this._clearCaches(); this.rtts.clear(); }
    else { this._lastTrimmed.clear(); this._cacheGen++; }
    for (const k of [...this.ready.keys()]) {
      const c = this.described[k]?.code;
      if (c && (c.includes('fn shadePbrSurfaceEx(') || c.includes('fn fs_shadow_catcher('))) this.ready.delete(k);
    }
  }
  _extLayoutFor(base, lx = true, sv = false) {
    const mode = (lx ? 1 : 0) | (sv ? 2 : 0);
    let byM = this._extLayouts.get(base);
    if (!byM) this._extLayouts.set(base, (byM = []));
    let ext = byM[mode];
    if (!ext) {
      const g = this._plGroups.get(base);
      const g3 = mode === 3 ? this.layouts.lxDomVis : mode === 2 ? this.layouts.domVis : this.layouts.lightExt;
      if (!g || g[0] !== this.layouts.mainScene || !g3) return base;
      const groups = [g[0], g[1], g[2] ?? this.layouts.empty, g3];
      ext = byM[mode] = this.device.createPipelineLayout({ bindGroupLayouts: groups });
      this._plGroups.set(ext, groups);
    }
    return ext;
  }
  tagPipeline(pipe, layout) {
    const g = pipe && layout ? (this._plGroups.get(layout) ?? layout.bindGroupLayouts) : null;
    if (g) this._pipeGroups.set(pipe, g);
    return pipe;
  }
  group3LayoutOf(pipe) { return this._pipeGroups.get(pipe)?.[3] ?? null; }
  ownsGroup2(pipe) { const g2 = this._pipeGroups.get(pipe)?.[2]; return Boolean(g2 && g2 !== this.layouts.empty); }
  rememberGroup3(layout, bg) { if (!layout) return bg ?? null; if (bg) this._group3Cache.set(layout, bg); else this._group3Cache.delete(layout); return bg ?? null; }
  getCachedGroup3(layout) { return layout ? (this._group3Cache.get(layout) ?? null) : null; }

  _leanKind(k, traits) {
    if (traits < 0 || this._sunVisActive) return 0;
    if ((/^p(O|D)(CW)?Direct$/.test(k) || /^pSc[OD]Direct$/.test(k)) && (traits & LEAN_DIRECT_FORBIDDEN) === 0) return k.startsWith('pSc') ? 2 : 1;
    if (k === 'skyDirect' && (traits & LEAN_SKY_FORBIDDEN) === 0) return 3;
    return (k === 'shO' || k === 'shOCW' || k === 'shD') && (this.simpleFlags & 5) === 5 ? 4 : 0;
  }

  _leanMod(k, traits) {
    const kind = this._leanKind(k, traits);
    if (!kind) return null;
    const sf = this.simpleFlags, agxOnly = (sf & 2) !== 0;
    const mk = kind <= 2
      ? `${kind === 2 ? 'pbrSc' : 'pbr'}:${traits}:${kind === 1 && (sf & 1) && k !== 'pDDirect' && k !== 'pDCWDirect' ? 1 : 0}:${+agxOnly}`
      : kind === 3 ? `sky:${traits}:${+agxOnly}` : 'shOLean';
    let mod = this._leanMods.get(mk);
    if (!mod) {
      const code = kind <= 2 ? buildLeanDirectPbrWgsl(traits, kind === 2, { simpleMat: kind === 1 && (sf & 1) !== 0 && k !== 'pDDirect' && k !== 'pDCWDirect', agxOnly })
        : kind === 3 ? buildLeanSkyDirectWgsl(traits, agxOnly) : buildLeanShadowOpaqueWgsl();
      this._leanMods.set(mk, (mod = rememberShaderCode(this.device.createShaderModule({ code }), code)));
    }
    return mod;
  }

  _leanDesc(k, descOrFn, traits) {
    const mod = this._leanMod(k, traits);
    if (!mod) return null;
    return typeof descOrFn === 'function' ? descOrFn(mod) : { ...descOrFn, vertex: { ...descOrFn.vertex, module: mod }, ...(descOrFn.fragment ? { fragment: { ...descOrFn.fragment, module: mod } } : {}) };
  }

  isTrimmable(k) {
    const fn = this.described[k];
    if (!fn) return /^p(Tr|Sc[OCD](Direct)?)$/.test(k) || /^gS?[BF](CW)?$/.test(k) || this.ownerOf.has(k);
    return (fn.fs && TRIM_FS_RE.test(fn.fs)) || ((k === 'shO' || k === 'shOCW' || k === 'shD') && (this.simpleFlags & 5) === 5);
  }

  _isLeanCandidate(k, traits) { return this._leanKind(k, traits) > 0; }

  /**
   * Canonicalize traits for non-lean trimmed pipelines: strip G4_HDRI because full PBR shaders always bind HDRI/fallback
   * textures and branch cheaply on u_frame.hdriParams.w > 0.75 — so calling setHDRI() after mountViewer() hits the
   * already-compiled pipeline in 0 ms (eliminates ~1.2 s Dawn/FXC recompile!). Lean 1-ball direct scenes stay unaffected.
   */
  _effTraits(k, traits) {
    if (traits < 0 || this._isLeanCandidate(k, traits)) return traits;
    return (traits & ~HDRI_TRAIT_BIT) >>> 0;
  }

  /** Integer key `(nameId * 2^38) + (flags * 2^32) + effTraits` (32 unsigned trait bits + simpleFlags + lean + sunVis + untrimmed, zero collision). */
  _key(name, traits) {
    let id = this._nameIds.get(name);
    if (id === undefined) { id = this._nextId++; this._nameIds.set(name, id); }
    const isLean = this._isLeanCandidate(name, traits);
    const eff = this._effTraits(name, traits);
    const flags = (this._sunVisActive ? 16 : 0) + (eff < 0 ? 32 : ((this.simpleFlags & 7) + (isLean ? 8 : 0)));
    return id * KEY_SPAN + flags * TRAIT_SPAN + (eff < 0 ? 0 : (eff >>> 0));
  }

  hasKnownName(k) { return k in this.described || POST_RE.test(k) || TRANS_RE.test(k) || EXTRA_RE.test(k) || this.ownerOf.has(k); }

  async _ensureDescribed(k) {
    if (this.described[k]) return true;
    const own = this.ownerOf.get(k);
    if (own?.prep) await own.prep;
    if (this.described[k]) return true;
    if (POST_RE.test(k)) { const [pm, em] = await Promise.all([loadPost(), loadExtra()]); this._regPost(pm, em); return Boolean(this.described[k]); }
    if (TRANS_RE.test(k)) { const [tm, em] = await Promise.all([loadTrans(), loadExtra()]); this._regTrans(tm, em); return Boolean(this.described[k]); }
    if (EXTRA_RE.test(k)) { this._regExtra(await loadExtra()); return Boolean(this.described[k]); }
    return false;
  }

  _desc(fn, traits = this.traits, svOn = this._sunVisActive) {
    if (traits < 0 || !fn.code) return fn();
    let code = fn.code, ch = false, lx = false, sv = false;
    if ((traits & CLIP_TRAIT_BIT) && code.includes('/*G4_CLIP*/')) { code = injectClipWgsl(code); ch = true; }
    if ((traits & LIGHTMAP_BIT) && this._lmInject && code.includes('/*G4_LIGHTMAP*/')) { code = this._lmInject(code); ch = true; }
    if ((traits & LIGHT_EXT_BIT) && this._lxInject && code.includes('/*G4_LEXT*/')) { code = this._lxInject(code); ch = true; lx = true; }
    if (svOn && this._svInject) {
      const nxt = this._svInject(code);
      if (nxt !== code) { code = nxt; ch = true; sv = true; }
    }
    const desc = ch ? fn(this._mod(code)) : fn();
    const out = (lx || sv) ? { ...desc, layout: this._extLayoutFor(desc.layout, lx, sv) } : desc;
    if (ch) out._code = code;
    return out;
  }

  /** Probe once per device whether depth-only (no fragment) pipelines are accepted in GPURenderBundleEncoder (Safari 26 WebKit bugs fixed in eefdc13c & 442e2c0e). */
  _probeDepthBundle(desc, made) {
    if (this.depthOnlyBundles !== null) return null;
    const isDepthOnly = !desc?.fragment && Boolean(desc?.depthStencil?.format);
    const isTrans = !isDepthOnly && Boolean(desc?.depthStencil?.format) && desc.depthStencil.depthWriteEnabled === false && desc.multisample?.count === 1 && this.msaa > 1;
    if (!isDepthOnly && !isTrans) return null;
    if (this._depthBundleProbe) return this._depthBundleProbe;
    if (typeof this.device.createRenderBundleEncoder !== 'function'
      || typeof this.device.pushErrorScope !== 'function'
      || typeof this.device.popErrorScope !== 'function') return null;
    return (this._depthBundleProbe = (async () => {
      let probePipe = made;
      const dsFmt = isDepthOnly ? desc.depthStencil.format : 'depth32float';
      const sc = isDepthOnly ? (desc.multisample?.count ?? 1) : 1;
      if (!isDepthOnly) {
        try {
          const m = this.device.createShaderModule({ code: '@vertex fn v()->@builtin(position)vec4f{return vec4f(0.);}' });
          probePipe = await this.device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: m, entryPoint: 'v' }, depthStencil: { format: dsFmt, depthWriteEnabled: true, depthCompare: 'always' } });
        } catch {
          // Probe pipeline creation failed on mock/minimal device; leave default bundle support enabled.
          this.depthOnlyBundles = true;
          return;
        }
      }
      this.device.pushErrorScope('validation');
      try {
        const b = this.device.createRenderBundleEncoder({ label: 'probe-depth-bundle', colorFormats: [], depthStencilFormat: dsFmt, sampleCount: sc });
        b.setPipeline(probePipe);
        b.finish();
      } catch {
        // Device rejected depth-only render bundle synchronously; fall back to direct pass encoding.
        this.depthOnlyBundles = false;
        await this.device.popErrorScope().catch(() => null);
        return;
      }
      this.depthOnlyBundles = !(await this.device.popErrorScope().catch(() => null));
    })());
  }

  /** Compile a list of pipelines in the background. Rejects when one fails, after saying so. */
  ensure(names) {
    const sv = this._sunVisActive;
    return Promise.all(names.filter((k) => !this.ready.has(k)).map((k) => {
      const bk = sv ? `${k}\0sv` : k;
      let p = this.building.get(bk);
      if (!p) {
        p = (async () => {
          const ok = await this._ensureDescribed(k);
          if (!ok) { this.building.delete(bk); return; }
          const { _c: compute, ...desc } = this._desc(this.described[k], this.traits, sv);
          const made = await (compute ? this.device.createComputePipelineAsync(desc) : this.device.createRenderPipelineAsync(desc));
          if (!compute) { this.tagPipeline(made, desc.layout); await this._probeDepthBundle(desc, made); }
          if (this._sunVisActive === sv) this.ready.set(k, made);
          this.building.delete(bk); this.onReady();
        })().catch(async (e) => {
          // Clear building entry on transient chunk load failure so retries succeed; keep broken compiled shaders latched.
          if (!this.described[k]) this.building.delete(bk);
          const own = this.ownerOf.get(k);
          if (own) { await own.ready?.catch((err) => warnOnce(`Field shader "${k}" prep failed: ${err?.message ?? err}`)); own.fail(e.message); } else console.error(`[Gelatin] The shader "${k}" does not compile, so what it draws is left out: ${e.message}`);
          throw e;
        });
        this.building.set(bk, p);
      }
      return p;
    })).then(() => undefined);
  }

  _compileTrim(k, key, traits, fallbackStart, local = false) {
    const sv = this._sunVisActive, eff = this._effTraits(k, traits);
    const background = local && this._deferredMaterials, generation = background?.generation;
    const p = (async () => {
      if (!(await this._ensureDescribed(k))) { this.building.delete(key); return; }
      const lean = sv ? null : this._leanDesc(k, this.described[k], traits);
      const desc = lean ?? this._desc(this.described[k], traits, sv);
      const canTrim = !lean && eff >= 0 && TRIM_FS_RE.test(desc.fragment?.entryPoint);
      const target = lean ?? (canTrim ? trimDesc(desc, eff) : desc);
      const made = this.tagPipeline(await this.device.createRenderPipelineAsync(target), target.layout);
      await this._probeDepthBundle(target, made);
      if (background && (generation !== background.generation || !background.live())) { this.building.delete(key); return; }
      this.small.set(key, made);
      if (!local && this._sunVisActive === sv) {
        this._lastTrimmed.set(k, made);
        if (!canTrim && !lean) this.ready.set(k, made);
      }
      this.building.delete(key);
      // Bounds draws never use these specializations in a render bundle.
      // Avoid rebuilding the entire shadow and depth cache for each arrival.
      if (background) background.onReady();
      else this.onReady();
    })().catch((e) => {
      this.building.delete(key);
      console.warn(`[Gelatin] The short version of the shader "${k}" does not compile, falling back: ${e.message}`);
      if (local && generation === background?.generation) (this._failedMaterialKeys ??= new Set()).add(key);
      return fallbackStart ? this.start([k]) : undefined;
    });
    this.building.set(key, p);
    return p;
  }

  /** Single-pass trait compile: compiles ONLY the trimmed variant matching `traits` (no wasted full compile before frame 0!). */
  ensureTrimmed(names, traits) {
    return Promise.all(names.map((k) => {
      const key = this._key(k, traits);
      return this.small.has(key) ? null : (this.building.get(key) ?? this._compileTrim(k, key, traits, true));
    })).then(() => undefined);
  }

  deferMaterials({ live, resumed, onReady }) {
    this._deferredMaterials = { live, resumed, onReady, jobs: new Map(), busy: false, generation: 0 };
  }

  // One asynchronous specialization at a time, yielding between jobs. Only
  // draws made after resume enqueue work, so loading views never fill the queue.
  _scheduleMaterial(q) {
    if (q.busy || !q.jobs.size || !q.live()) return;
    q.busy = true;
    const run = async () => {
      try {
        if (!q.live()) { q.jobs.clear(); return; }
        for (const [key, { k, traits, scene }] of q.jobs) {
          q.jobs.delete(key);
          if (scene !== this.traits || key !== this._key(k, traits) || this.small.has(key)
              || this.building.has(key) || this._failedMaterialKeys?.has(key)) continue;
          await this._compileTrim(k, key, traits, false, true);
          break;
        }
      } finally {
        q.busy = false;
        this._scheduleMaterial(q);
      }
    };
    if (typeof globalThis.requestIdleCallback === 'function') globalThis.requestIdleCallback(run, { timeout: 250 });
    else setTimeout(run, 16);
  }

  /** Single-material opaque draws can omit features belonging only to other
   * materials. Keep the scene variant as the fallback for mixed draws and
   * during compilation. Lighting, clip planes and pass features stay global. */
  useMaterial(k, m, mesh) {
    if (this.traits < 0 || m?.localTraits == null || mesh?.source?.tangents?.length) return this.use(k);
    const q = this._deferredMaterials;
    if (q && !q.resumed()) return this.use(k);
    const traits = this.traits & (~MATERIAL_BITS | m.localTraits);
    if (traits === this.traits) return this.use(k);
    const key = this._key(k, traits), exact = this.small.get(key);
    if (exact) return exact;
    if (!this.building.has(key) && !this._failedMaterialKeys?.has(key)) {
      if (!q) this._compileTrim(k, key, traits, false, true);
      else if (q.jobs.get(key)?.scene !== this.traits) {
        q.jobs.set(key, { k, traits, scene: this.traits });
        this._scheduleMaterial(q);
      }
    }
    return this.use(k);
  }

  /** The same for what can be left out of a frame: never rejects. */
  start(names) { return Promise.all(names.map((k) => this.ensure([k]).catch(() => { /* ensure() has said so */ }))).then(() => undefined); }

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
    const bk = this._sunVisActive ? `${k}\0sv` : k;
    if (!this.building.has(bk) && !this.building.has(key)) {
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
    const sv = this._sunVisActive, id = this._key(name, this.traits), known = this.small.get(id);
    if (known) return known;
    this.small.set(id, full);
    let target = this._leanDesc(name, describe, this.traits);
    if (!target) {
      if (!this.isTrimmable(name) && !/^passD? /.test(name)) return full;
      const eff = this._effTraits(name, this.traits), desc = this._desc(describe, this.traits, sv);
      if (eff === -1 || !TRIM_FS_RE.test(desc.fragment?.entryPoint)) return full;
      target = trimDesc(desc, eff);
    }
    this.building.set(id, this.device.createRenderPipelineAsync(target)
      .then((m) => { this.tagPipeline(m, target.layout); this.small.set(id, m); if (this._sunVisActive === sv) this._lastTrimmed.set(name, m); this.onReady(); }, (e) => console.warn(`[Gelatin] The short version of the shader "${name}" does not compile, so the full one stays in use: ${e.message}`))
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
      const raw = lean ? null : this._desc(this.described[k], this.traits);
      if (lean || (!raw._c && this.traits >= 0 && TRIM_FS_RE.test(raw.fragment?.entryPoint))) {
        const target = lean ?? trimDesc(raw, this._effTraits(k, this.traits));
        p = this.tagPipeline(this.device.createRenderPipeline(target), target.layout);
        this.small.set(key, p); this._lastTrimmed.set(k, p);
        return p;
      }
      const { _c: compute, ...desc } = raw;
      p = compute ? this.device.createComputePipeline(desc) : this.tagPipeline(this.device.createRenderPipeline(desc), desc.layout);
      this.ready.set(k, p);
    }
    return p ?? this._lastTrimmed.get(k) ?? null;
  }

  stateVariant(baseKey, look, opts = null) {
    if (!hasCustomRenderState(look)) return this.use(baseKey);
    const fn = this.described[baseKey];
    if (!fn) { this.start([baseKey]); return null; }
    const eff = this._effTraits(baseKey, this.traits), b = this._desc(fn, eff), ds0 = b.depthStencil;
    const tri = !b.primitive?.topology || b.primitive.topology.startsWith('triangle');
    const dt = look.depthTest !== false, dw = dt && (typeof look.depthWrite === 'boolean' ? look.depthWrite : (ds0?.depthWriteEnabled ?? true));
    const dc = dt ? (ds0?.depthCompare ?? 'greater-equal') : 'always';
    const bias = tri && look.polygonOffset ? -Math.round(look.polygonOffsetUnits || 0) : 0, slope = tri && look.polygonOffset ? -(look.polygonOffsetFactor || 0) : 0;
    const blend = resolveBlendState(look), cw = look.colorWrite === false ? 0 : (globalThis.GPUColorWrite?.ALL ?? 15);
    const dsFmt = opts?.depthFormat ?? ds0?.format ?? this.depthFormat, sc = opts?.sampleCount ?? b.multisample?.count ?? 1;
    const st = dsFmt === 'depth24plus-stencil8' ? look.stencil : null;
    const vKey = `${baseKey}:${eff}:${dsFmt}:${opts?.colorFormat ?? ''}:${sc}:${dc}:${+dw}:${cw}:${bias}:${slope}:${blend ? JSON.stringify(blend) : ''}:${st ? JSON.stringify(st) : ''}:${+this._sunVisActive}`;
    let p = this._stateVariants.get(vKey);
    if (!p) {
      const ep = blend && b.fragment?.entryPoint === 'fs_pbr' ? 'fs_pbr_blend' : b.fragment?.entryPoint;
      const tb = eff >= 0 && b.fragment && TRIM_FS_RE.test(ep) ? trimDesc({ ...b, fragment: { ...b.fragment, entryPoint: ep } }, eff) : { ...b, ...(b.fragment ? { fragment: { ...b.fragment, entryPoint: ep } } : null) };
      p = this.tagPipeline(this.device.createRenderPipeline({
        ...tb,
        ...(tb.fragment ? { fragment: { ...tb.fragment, targets: tb.fragment.targets.map((t) => ({ ...t, ...(opts?.colorFormat ? { format: opts.colorFormat } : null), ...(blend ? { blend } : null), writeMask: cw })) } } : null),
        ...(ds0 ? { depthStencil: { ...ds0, format: dsFmt, depthWriteEnabled: dw, depthCompare: dc, ...(bias || slope ? { depthBias: bias, depthBiasSlopeScale: slope } : null), ...(st ? { stencilFront: st.front, stencilBack: st.back, stencilReadMask: st.readMask, stencilWriteMask: st.writeMask } : null) } } : null),
        multisample: { count: sc },
      }), tb.layout);
      this._stateVariants.set(vKey, p);
    }
    return p;
  }

  /** Lazy 1-bit stencil resolve pipeline (bit 0..7) copying 4x MSAA rt.dStencilV bit-plane into 1x rt.td. */
  stencilResolveBit(bit) {
    if (extraModCache) return extraModCache.getStencilResolveBitPipe(this, bit);
    loadExtra().then((m) => { this._regExtra(m); this.onReady(); }).catch(() => { /* extra chunk retry */ });
    return null;
  }

  /** Synchronous 1x pipeline for offscreen renderToTexture targets (linear HDR for `rgba16float`, tone-mapped SDR otherwise). */
  rtt(name, format = 'rgba8unorm') {
    const hdr = format === 'rgba16float';
    const dk = name === 'sky' ? (hdr ? 'sky' : 'skyDirect') : (/^(p(O|C|D)(CW)?|pSc[OCD]|pLine|pLineStrip|pPoint)$/.test(name) ? (hdr ? name : `${name}Direct`) : null);
    if (!dk || !this.described[dk]) return null;
    const key = `${dk}:${format}:${this.traits}:${+this._sunVisActive}`;
    let p = this.rtts.get(key);
    if (!p) {
      const desc = this._desc(this.described[dk], this.traits);
      const lean = hdr ? null : this._leanDesc(dk, desc, this.traits);
      const base = lean ?? desc;
      const consts = !lean && this.traits >= 0 && /^fs_(pbr|sky)/.test(base.fragment?.entryPoint)
        ? filterStageConstants(base.fragment.module, base.fragment.entryPoint, traitConstants(this.traits))
        : undefined;
      p = this.tagPipeline(this.device.createRenderPipeline({
        ...base,
        ...(base.depthStencil ? { depthStencil: { ...base.depthStencil, format: 'depth32float' } } : {}),
        fragment: { ...base.fragment, targets: [{ format }], ...(consts ? { constants: consts } : {}) },
        multisample: { count: 1 },
      }), base.layout);
      this.rtts.set(key, p);
    }
    return p;
  }

  _evictFieldKey(k) {
    const entry = this.fields.get(k);
    this.fields.delete(k);
    for (const vk of entry?.variantKeys ?? []) {
      delete this.described[vk]; this.ready.delete(vk); this.ownerOf.delete(vk); this._lastTrimmed.delete(vk);
      const nid = this._nameIds.get(vk);
      if (nid !== undefined) for (const sk of [...this.small.keys()]) if (sk >= nid * KEY_SPAN && sk < (nid + 1) * KEY_SPAN) this.small.delete(sk);
    }
  }
  evictFieldExtPipelines() {
    for (const [k, e] of [...this.fields]) if (e?.hasExtTextures) this._evictFieldKey(k);
    this._stateVariants.clear();
  }
  _evictLruField() {
    while (this.fields.size >= this.maxFieldPipelines) {
      let vk0;
      for (const [k, e] of this.fields) if (this.currentFrame <= 0 || (e.lastUsedFrame ?? -1) < this.currentFrame) { vk0 = k; break; }
      if (vk0 === undefined) return false;
      this._evictFieldKey(vk0);
    }
    return true;
  }

  /** A defineMaterial() shader for 'mesh', 'skinned' or 'scatter' with frame-safe LRU cache eviction. */
  field(graph, mode, label, onBroken) {
    const id = `${mode}:${graph.hash ?? graph.wgsl}`, known = this.fields.get(id);
    if (known) { known.lastUsedFrame = this.currentFrame; this.fields.delete(id); this.fields.set(id, known); return known.broken ? null : known; }
    this._evictLruField();
    const variantKeys = [], made = {
      id, lastUsedFrame: this.currentFrame, broken: false, ready: null, prep: null, variantKeys,
      name: (v) => `${id} ${v}`,
      fail(why) { if (!made.broken) { made.broken = true; console.error(`[Gelatin] The shader of material "${label}" does not compile, so it is drawn without it: ${why}`); onBroken(); } },
    };
    this.fields.set(id, made);
    for (const v of ['opaque', 'cutout', 'blend', 'blendDS', 'wboit']) for (const s of ['', 'CW']) {
      const k = made.name(v + s); variantKeys.push(k); this.ownerOf.set(k, made);
    }
    if (hasFieldVertex(graph)) {
      const shV = mode === 'scatter'
        ? ['shO', 'shC', 'shD', 'shOClip', 'shCClip', 'shDClip']
        : ['shO', 'shOCW', 'shC', 'shD', 'shOClip', 'shOCWClip', 'shCClip', 'shDClip'];
      const pkV = mode === 'scatter' ? ['pkO', 'pkC'] : ['pk', 'pkCW', 'pkC'];
      const zV = mode === 'mesh' ? ['zPreO', 'zPreOCW', 'zPreD', 'zPreOClip', 'zPreOCWClip', 'zPreDClip'] : [];
      for (const v of [...shV, ...zV, ...pkV]) {
        const k = made.name(v); variantKeys.push(k); this.ownerOf.set(k, made);
      }
    }
    const build = (m) => { this._regExtra(m); return m.buildFieldPipelines(this, graph, mode, made, BLEND, injectDdgiWgsl, patchCrowdSkinWgsl, shaderProblem); };
    made.ready = extraModCache ? build(extraModCache) : (made.prep = loadExtra().then((m) => build(extraModCache = m)));
    return made;
  }
}
