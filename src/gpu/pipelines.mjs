// Every bind group layout and pipeline of the WebGPU renderer. Core pipelines live in shaders-core.mjs;
// optional post-FX, water/glass, skinned/scatter/custom-field shaders are lazily dynamic-imported on demand.
import { VERTEX_STRIDE_BYTES, warnOnce } from '../core/index.mjs';
import { AREA_LIGHTS_BIT, LOCAL_PROBES_BIT, SCATTER_SKY_MAP_BIT, traitBits, traitConstants, filterStageConstants, rememberShaderCode, LEAN_DIRECT_FORBIDDEN, LEAN_SKY_FORBIDDEN, buildLeanDirectPbrWgsl, buildLeanSkyDirectWgsl, buildLeanShadowOpaqueWgsl, injectDdgiWgsl, injectClipWgsl, hasFieldVertex } from './pbr-include.mjs';
import { SHADOW_WGSL, SHADOW_OPAQUE_WGSL, SKY_WGSL, PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL } from './shaders-core.mjs';

const HDRI_TRAIT_BIT = traitBits({ HDRI: true }), KHR_EXT_BIT = traitBits({ KHR_EXT: true }), CLIP_TRAIT_BIT = traitBits({ CLIP: true }), LIGHTMAP_BIT = traitBits({ LIGHTMAP: true }), LIGHT_EXT_BIT = traitBits({ LIGHT_EXT: true });
const TRIM_FS_RE = /^fs_(pbr|sky|meshlet|terrain|glass|wboit_accum|shadow_catcher)/;
const GBUF_KEY_RE = /^(sky|w|gS?[BF](CW)?|p(O|C|D)(CW)?|pLine|pLineStrip|pPoint|pS[OCD](CW)?|pSc([OCD]|Leaf))$/;
const GBUF_FIELD_RE = / (opaque|cutout)(CW)?$/;
const GBUF_CLEAR_FS_RE = /^(fs_water|fs_glass_front|fs_glass_back|fs_terrain)$/;
const GBUF_EXTRA_FULL = /* @__PURE__ */ Object.freeze([{ format: 'rgba8unorm' }, { format: 'rgb10a2unorm' }]);
const GBUF_EXTRA_MASK = /* @__PURE__ */ Object.freeze([{ format: 'rgba8unorm', writeMask: 0 }, { format: 'rgb10a2unorm', writeMask: 0 }]);
const GBUF_EXTRA_CLEAR = /* @__PURE__ */ Object.freeze([{ format: 'rgba8unorm', writeMask: 0 }, { format: 'rgb10a2unorm' }]);
const ZERO_ALPHA_BLEND = /* @__PURE__ */ Object.freeze({ srcFactor: 'zero', dstFactor: 'zero', operation: 'add' });
const MATERIAL_BITS = /* @__PURE__ */ traitBits({ ANISO: 1, COAT: 1, SSS: 1, PICTURES: 1, TRIPLANAR: 1, KHR_EXT: 1 });
const TRAIT_SPAN = 4294967296;
/** Integer pipeline-key span per shader name (`2^40`): `_key()` packs and `_evictFieldKey()` unpacks with this one constant. */
export const KEY_SPAN = 1099511627776;
/** Shared 16-bit depth-stencil state for built-in and custom (`addShadowPass`) shadow casters (kept identical for sun and lamp shadows). */
export const SHADOW_DEPTH_STENCIL = /* @__PURE__ */ Object.freeze({
  format: 'depth16unorm',
  depthWriteEnabled: true,
  depthCompare: 'less-equal',
  depthBias: 2,
  depthBiasSlopeScale: 1.5,
});

/**
 * Plan §1.4 Rule 2 optional built-in sampled-texture shedding on constrained devices (e.g. 16-slot WebGPU 1.0 baseline).
 * Never drops the material's own shader or its external textures while optional built-in features can be switched off.
 * Exact drop order: 1. surface local probes (1, G-buffer fallback), 2. contact shadows (1), 3. area light table (1), 4. lamp patterns (1), 5. strand DOM (2), 6. scatter sky map (1).
 */
const isScatterPipe = (k) => Boolean(k && (k.startsWith('pSc') || k.startsWith('scatter:')));

export function resolveOptionalTextureSlots(maxTex, extCount, opts = {}, baseTex = 12) {
  const limit = Math.max(16, maxTex | 0);
  const ext = Math.max(0, extCount | 0);
  let localProbes = Boolean(opts.localProbes);
  let contactShadows = Boolean(opts.contactShadows);
  let areaLights = Boolean(opts.areaLights);
  let lightCookies = Boolean(opts.lightCookies);
  let strandDom = Boolean(opts.strandDom);
  let scatterSkyMap = Boolean(opts.scatterSkyMap);
  const droppedFeatures = [];
  const total = () => baseTex + ext + (localProbes ? 1 : 0) + (contactShadows ? 1 : 0) + (areaLights ? 1 : 0) + (lightCookies ? 1 : 0) + (strandDom ? 2 : 0) + (scatterSkyMap ? 1 : 0);
  if (total() > limit && localProbes) { localProbes = false; droppedFeatures.push('surface local probes'); }
  if (total() > limit && contactShadows) { contactShadows = false; droppedFeatures.push('contact shadows'); }
  if (total() > limit && areaLights) { areaLights = false; droppedFeatures.push('area light table'); }
  if (total() > limit && lightCookies) { lightCookies = false; droppedFeatures.push('lamp patterns'); }
  if (total() > limit && strandDom) { strandDom = false; droppedFeatures.push('strand DOM'); }
  if (total() > limit && scatterSkyMap) { scatterSkyMap = false; droppedFeatures.push('scatter sky map'); }
  return { localProbes, contactShadows, areaLights, lightCookies, strandDom, scatterSkyMap, droppedFeatures, total: total() };
}

const CONTACT_SHADOW_WGSL_DECL = `@group(3)@binding(8)var g4_csDepth:texture_depth_2d;
fn evalContactShadow(wp:vec3f,Ng:vec3f,clip:vec4f)->f32{
if((u_frame.modeParams.w&(1u<<21u))==0u||u_frame.sunDirPower.w<=1e-4){return 1.0;}
let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
if(dot(Ng,sd)<=0.0){return 1.0;}
let dims=vec2i(textureDimensions(g4_csDepth));let mx=dims-vec2i(1);if(mx.x<=0||mx.y<=0){return 1.0;}
let vp=u_frame.viewport.xy;let vpMax=min(vec2i(vp)-vec2i(1),mx);if(vpMax.x<=0||vpMax.y<=0){return 1.0;}
let fp=clamp(vec2i(clip.xy),vec2i(0),vpMax);
let np=u_frame.camRightNear.w;let fpl=u_frame.camUpFar.w;let z0=rzLin(clip.z,np,fpl);
let rayLen=clamp(z0*0.035,0.06,0.45);
let jit=fract(52.982919*fract(dot(clip.xy,vec2f(0.06711056,0.00583715))));
let wp0=wp+Ng*max(0.004,z0*0.0012);
for(var s=1u;s<=8u;s++){
  let t=((f32(s)-0.5+0.5*jit)/8.0)*rayLen;let p=wp0+sd*t;
  let hc=u_frame.viewProj*vec4f(p,1.0);if(hc.w<=1e-5){break;}
  let suv=vec2f((hc.x/hc.w)*0.5+0.5,0.5-(hc.y/hc.w)*0.5);
  if(suv.x<=0.002||suv.x>=0.998||suv.y<=0.002||suv.y>=0.998){break;}
  let sp=clamp(vec2i(suv*vp),vec2i(0),vpMax);
  if(sp.x==fp.x&&sp.y==fp.y){continue;}
  let ds=textureLoad(g4_csDepth,sp,0);
  if(ds>1e-6){let rz=rzLin(hc.z/hc.w,np,fpl);let gz=rzLin(ds,np,fpl);let df=rz-gz;
  if(df>max(0.006,z0*0.0025)&&df<max(0.08,z0*0.018)){return 0.15;}}
}
return 1.0;}
`;

const CS_SHADE_CALL = 'sh*=mix(1.0,smoothstep(0.12,0.68,ao),';
const CS_SHADE_POM_CALL = 'sh*=g4_pomSh*mix(1.0,smoothstep(0.12,0.68,ao),';
const CS_LEAF_CALL = 'let flux=u_frame.sunColorAmb.rgb*(sun.w*INV_PI*shadow);';
const CS_TERRAIN_CALL = 'let sh = select(1.0, terrainPcfShadow(wp, N), nl > 0.0);';
const CS_SC_CALL = 'if(G4_LAMP_SHADOWS&&G4_LAMPS){';

/**
 * Inject `@group(3) @binding(8)` direct-sun-only screen-space contact shadow evaluation (`evalContactShadow`)
 * into PBR, `defineMaterial`, leaf scatter, CDLOD terrain, and shadow-catcher fragment shaders without
 * altering `light-cookies`, `ssss`, or `strands` anchors or touching glass/water/meshlets.
 */
export function injectContactShadowWgsl(code) {
  if (!code || code.includes('fn evalContactShadow(') || code.includes('fn fs_meshlet(')) return code;
  let out = code, injected = false, declInserted = false;
  const insertBefore = (anchor) => {
    if (declInserted || !out.includes(anchor)) return;
    out = out.replace(anchor, `${CONTACT_SHADOW_WGSL_DECL}${anchor}`);
    declInserted = true;
  };
  if (out.includes('fn shadePbrSurfaceEx(')) {
    const shadeAnchor = out.includes(CS_SHADE_CALL) ? CS_SHADE_CALL : (out.includes(CS_SHADE_POM_CALL) ? CS_SHADE_POM_CALL : null);
    if (shadeAnchor) {
      insertBefore('fn shadePbrSurfaceEx(');
      out = out.replace(shadeAnchor, `if(rS&&sh>0.001){sh*=evalContactShadow(wp,Ng,i.clip);}${shadeAnchor}`);
      injected = true;
    }
  }
  if (out.includes('fn leafLight(') && out.includes(CS_LEAF_CALL)) {
    insertBefore('fn leafLight(');
    out = out.replace(CS_LEAF_CALL, `if(i.instSeed>=-0.0005&&shadow>0.001){shadow*=evalContactShadow(i.worldPos,n,i.clip);}${CS_LEAF_CALL}`);
    injected = true;
  }
  if (out.includes('fn evalTerrainColor(') && out.includes(CS_TERRAIN_CALL)) {
    insertBefore('fn evalTerrainColor(');
    out = out.replace(CS_TERRAIN_CALL, 'let sh = select(1.0, terrainPcfShadow(wp, N) * evalContactShadow(wp, N, i.clip), nl > 0.0);');
    injected = true;
  }
  if (out.includes('@fragment fn fs_shadow_catcher(') && out.includes(CS_SC_CALL)) {
    insertBefore('@fragment fn fs_shadow_catcher(');
    out = out.replace(CS_SC_CALL, `if(dot(N,sd)>0.0&&shadowVis>0.001){shadowVis*=evalContactShadow(i.worldPos,N,i.clip);}${CS_SC_CALL}`);
    injected = true;
  }
  return injected ? out : code;
}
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
const POST_RE = /^(dRes|gbufRes|comp|ssContact|s(Gen|Blr)(R8)?|ssr(Blr)?|taa(Comp)?|bCs(Dn|Up))$/;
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
  const fM = { texture: { sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: true } };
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
    cl: mk([[C, bU], [C, bR], [C, bS], [C, bS]]), dr: mk([[F, dM]]), gbRes: mk([[F, fM], [F, fM]]),
    sg: mk([[F, bU], [F, d2], [F, t2], [F, sF]]), sb: mk([[F, bU], [F, t2], [F, d2], [F, bU], [F, sF]]),
    ssr: mk([[F, bU], [F, t2], [F, d2], [F, sF], [F, t2], [F, t2]]),
    taa: mk([[F, bU], [F, t2], [F, t2], [F, d2], [F, t2], [F, sF], [F, t2], [F, t2], [F, t2], [F, t2], [F, t2], [F, sF]]),
    blDn: mk([[C, bU], [C, t2], [C, sF], [C, s2d16], [C, s2d16], [C, s2d16]]),
    blUp: mk([[C, bU], [C, t2], [C, t2], [C, t2], [C, sF], [C, s2d16]]),
    cp: mk([[F, bU], [F, t2], [F, t2], [F, sF], [F, t2], [F, t2], [F, t2], [F, d2], [F, t2], [F, bU], [F, bR], [F, t2], [F, t2], [F, t2], [F, sF]]),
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
  const cutFs = msaa === 4 ? 'fs_pbr_cutout4' : 'fs_pbr_cutout';
  const cutDirectFs = msaa > 1 ? 'fs_pbr_cutout_direct' : 'fs_pbr_cutout_direct1';
  for (const [k, fs, fsDirect, c, ff] of [
    ['O', 'fs_pbr', 'fs_pbr_direct', 'back'],
    ['OCW', 'fs_pbr', 'fs_pbr_direct', 'back', 'cw'],
    ['C', cutFs, cutDirectFs],
    ['D', 'fs_pbr', 'fs_pbr_direct'],
    ['CCW', cutFs, cutDirectFs, null, 'cw'],
    ['DCW', 'fs_pbr', 'fs_pbr_direct', null, 'cw'],
  ]) {
    described[`p${k}`] = rp(plP, PBR_MESH_WGSL, 'vs_pbr_mesh', fs, { vb: vbC, c: c ?? undefined, ff, ds: dsM, m: 1 });
    described[`p${k}Direct`] = rp(plP, PBR_DIRECT_MESH_WGSL, 'vs_pbr_mesh', fsDirect, { vb: vbC, c: c ?? undefined, ff, t: swapT, ds: dsM, m: (k === 'C' || k === 'CCW') ? 2 : 1 });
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
    this.ddgiWgsl = ''; this._lmInject = null; this._lxInject = null; this._svInject = null; this._alInject = null; this._dcInject = null; this._lpInject = null; this._ssmInject = null;
    this._sunVisActive = false; this._contactShadowActive = false; this._decalsActive = false; this._scatterSkyActive = false;
    this._gbufInject = null; this._gbufClearInject = null; this._gbufActive = false;
    this._extLayouts = new Map(); this._g3Layouts = new Map(); this._g3MaskOf = new WeakMap(); this._cacheGen = 0;
    if (this.layouts?.lightExt) { this._g3Layouts.set(1, this.layouts.lightExt); this._g3MaskOf.set(this.layouts.lightExt, 1); }
    this._pipeGroups = new WeakMap(); this._pipeMasks = new WeakSet(); this._group3Cache = new Map();
    const built = makeBuilders(device, this.layouts, msaa, swapFormat, () => this.ddgiWgsl, depthFormat);
    this.described = built.described; this._mod = built.mod; this._plGroups = built.plGroups;
    this._regPost = built.registerPost; this._regTrans = built.registerTrans; this._regExtra = built.registerExtra;
    this.ready = new Map(); this.building = new Map(); this.small = new Map();
    this._gbufReady = new Map(); this._gbufSmall = new Map(); this._gbufLastTrimmed = new Map();
    this.traits = -1; this.simpleFlags = 0; this.currentFrame = 0;
    this._nameIds = new Map(); this._nextId = 1;
    this._lastTrimmed = new Map();
    this._leanMods = new Map();
    this._stateVariants = new Map(); this._stBitPipes = new Array(8).fill(null);
    this.depthOnlyBundles = null; this._depthBundleProbe = null;
    this.composites = new Map(); this.rtts = new Map(); this.fields = new Map(); this.ownerOf = new Map();
    if (postModCache?.injectGbufWgsl) this._gbufInject = postModCache.injectGbufWgsl;
    if (postModCache?.injectGbufClearWgsl) this._gbufClearInject = postModCache.injectGbufClearWgsl;
  }

  _clearCaches() {
    this.small.clear(); this._lastTrimmed.clear();
    this._gbufSmall.clear(); this._gbufLastTrimmed.clear();
    this._stateVariants.clear(); this._failedMaterialKeys?.clear(); this._cacheGen++;
    const q = this._deferredMaterials;
    if (q) { q.jobs.clear(); q.generation++; }
  }
  setDdgiWgsl(wgsl = '') { if (this.ddgiWgsl !== wgsl) { this.ddgiWgsl = wgsl; this._clearCaches(); } }
  setLightmapInjector(fn) { if (this._lmInject !== fn) { this._lmInject = fn; this._clearCaches(); } }
  setLightExtInjector(fn) { if (this._lxInject !== fn) { this._lxInject = fn; this._clearCaches(); } }
  setAreaLightInjector(fn) { if (this._alInject !== fn) { this._alInject = fn; this._clearCaches(); this._dropSurfaceReady(); } }
  setLocalProbeInjector(fn) { if (this._lpInject !== fn) { this._lpInject = fn; this._clearCaches(); this._dropSurfaceReady(); } }
  setSunVisInjector(fn) { if (this._svInject !== fn) { this._svInject = fn; if (this._sunVisActive) this._dropSunVisCaches(true); } }
  setSunVisActive(on) { const v = Boolean(on); if (this._sunVisActive !== v) { this._sunVisActive = v; this._dropSunVisCaches(false); } }
  setContactShadowActive(on) { const v = Boolean(on); if (this._contactShadowActive !== v) { this._contactShadowActive = v; this._dropSunVisCaches(false); } }
  setDecalsInjector(fn) { if (this._dcInject !== fn) { this._dcInject = fn; if (this._decalsActive) this._dropDecalCaches(true); } }
  setDecalsActive(on) { const v = Boolean(on); if (this._decalsActive !== v) { this._decalsActive = v; this._dropDecalCaches(false); } }
  setScatterSkyInjector(fn) { if (this._ssmInject !== fn) { this._ssmInject = fn; if (this._scatterSkyActive) this._dropScatterCaches(true); } }
  setScatterSkyActive(on) { const v = Boolean(on); if (this._scatterSkyActive !== v) { this._scatterSkyActive = v; this._dropScatterCaches(false); } }
  _dropScatterCaches(clearSmall = false) {
    for (const map of [this.ready, this._gbufReady, this._lastTrimmed, this._gbufLastTrimmed]) {
      for (const k of [...map.keys()]) if (isScatterPipe(k)) map.delete(k);
    }
    if (clearSmall) {
      for (const [k, id] of this._nameIds) {
        if (!isScatterPipe(k)) continue;
        for (const sk of [...this.small.keys()]) if (sk >= id * KEY_SPAN && sk < (id + 1) * KEY_SPAN) this.small.delete(sk);
        for (const sk of [...this._gbufSmall.keys()]) if (sk >= id * KEY_SPAN && sk < (id + 1) * KEY_SPAN) this._gbufSmall.delete(sk);
      }
    }
    for (const rk of [...this.rtts.keys()]) if (rk.startsWith('pSc')) this.rtts.delete(rk);
    this._stateVariants.clear();
    this._cacheGen++;
  }
  setGbufInjector(fn) {
    if (this._gbufInject !== fn) {
      this._gbufInject = fn;
      this._gbufReady.clear(); this._gbufSmall.clear(); this._gbufLastTrimmed.clear(); this._stateVariants.clear(); this._cacheGen++;
    }
  }
  setGbufActive(on) {
    const v = Boolean(on);
    if (this._gbufActive !== v) { this._gbufActive = v; this._cacheGen++; return true; }
    return false;
  }
  _isGbufKey(k) { return Boolean(k && (GBUF_KEY_RE.test(k) || GBUF_FIELD_RE.test(k))); }
  _dropSurfaceReady() {
    for (const map of [this.ready, this._gbufReady]) {
      for (const k of [...map.keys()]) {
        const c = this.described[k]?.code;
        if (c && (c.includes('fn shadePbrSurfaceEx(') || c.includes('fn leafLight(') || c.includes('fn evalTerrainColor(') || c.includes('fn fs_shadow_catcher('))) map.delete(k);
      }
    }
  }
  _dropSunVisCaches(clearSmall = true) {
    if (clearSmall) { this._clearCaches(); this.rtts.clear(); }
    else { this._lastTrimmed.clear(); this._gbufLastTrimmed.clear(); this._cacheGen++; }
    this._dropSurfaceReady();
  }
  _dropDecalCaches(clearSmall = true) {
    if (clearSmall) { this._clearCaches(); this.rtts.clear(); }
    else { this._lastTrimmed.clear(); this._gbufLastTrimmed.clear(); this._cacheGen++; }
    this._dropSurfaceReady();
  }
  ensureGroup3Layout(mask) {
    const m = mask & 255;
    if (!m) return null;
    const l = this.layouts;
    if (m === 1) { if (l.lightExt) this._g3MaskOf.set(l.lightExt, 1); return l.lightExt; }
    if (m === 2 && l.domVis) { this._g3MaskOf.set(l.domVis, 2); return l.domVis; }
    if (m === 3 && l.lxDomVis) { this._g3MaskOf.set(l.lxDomVis, 3); return l.lxDomVis; }
    let g3 = this._g3Layouts.get(m);
    if (!g3) {
      const F = GPUShaderStage.FRAGMENT, entries = [];
      if (m & 1) entries.push(
        { binding: 0, visibility: F, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: F, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 3, visibility: F, sampler: { type: 'filtering' } },
      );
      if (m & 2) entries.push(
        { binding: 4, visibility: F, buffer: { type: 'uniform' } },
        { binding: 5, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 6, visibility: F, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
        { binding: 7, visibility: F, sampler: { type: 'filtering' } },
      );
      if (m & 4) entries.push({ binding: 8, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d' } });
      if (m & 8) entries.push({ binding: 9, visibility: F, buffer: { type: 'uniform' } });
      if (m & 16) entries.push({ binding: 10, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } });
      if (m & 32) entries.push({ binding: 11, visibility: F, buffer: { type: 'uniform' } });
      if (m & 64) entries.push(
        { binding: 12, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 13, visibility: F, buffer: { type: 'read-only-storage' } },
      );
      if (m & 128) entries.push(
        { binding: 14, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 15, visibility: F, buffer: { type: 'uniform' } },
      );
      g3 = this.device.createBindGroupLayout({ label: `g3-bgl-m${m}`, entries });
      this._g3Layouts.set(m, g3);
      this._g3MaskOf.set(g3, m);
      if (m === 2) l.domVis = g3;
      else if (m === 3) l.lxDomVis = g3;
      else if (m === 4) l.csVis = g3;
      else if (m === 32) l.decals = g3;
      else if (m === 64) l.localProbes = g3;
      else if (m === 128) l.scatterSky = g3;
    }
    return g3;
  }
  _ensureGroup3Layout(mask) { return this.ensureGroup3Layout(mask); }
  _group3Layout(mask) { return this.ensureGroup3Layout(mask); }
  _extLayoutFor(base, lx = true, sv = false, cs = false, al = 0, dc = false, lp = false, ssm = false) {
    const mode = (lx ? 1 : 0) | (sv ? 2 : 0) | (cs ? 4 : 0) | (al ? (8 | (al > 1 ? 16 : 0)) : 0) | (dc ? 32 : 0) | (lp ? 64 : 0) | (ssm ? 128 : 0);
    if (!mode) return base;
    let byM = this._extLayouts.get(base);
    if (!byM) this._extLayouts.set(base, (byM = []));
    let ext = byM[mode];
    if (!ext) {
      const g = this._plGroups.get(base);
      const g3 = this.ensureGroup3Layout(mode);
      if (!g || g[0] !== this.layouts.mainScene || !g3) return base;
      const groups = [g[0], g[1], g[2] ?? this.layouts.empty, g3];
      ext = byM[mode] = this.device.createPipelineLayout({ bindGroupLayouts: groups });
      this._plGroups.set(ext, groups);
    }
    return ext;
  }
  tagPipeline(pipe, layout, descOrMasks = false) {
    const g = pipe && layout ? (this._plGroups.get(layout) ?? layout.bindGroupLayouts) : null;
    if (g) this._pipeGroups.set(pipe, g);
    const hasMasks = typeof descOrMasks === 'boolean' ? descOrMasks : Boolean(descOrMasks?.vertex?.buffers?.some((b) => b.arrayStride === 4));
    if (pipe && hasMasks) this._pipeMasks.add(pipe);
    return pipe;
  }
  needsSurfaceMasks(pipe) { return Boolean(pipe && this._pipeMasks.has(pipe)); }
  group3LayoutOf(pipe) { return this._pipeGroups.get(pipe)?.[3] ?? null; }
  ownsGroup2(pipe) { const g2 = this._pipeGroups.get(pipe)?.[2]; return Boolean(g2 && g2 !== this.layouts.empty); }
  rememberGroup3(layout, bg) { if (!layout) return bg ?? null; if (bg) this._group3Cache.set(layout, bg); else this._group3Cache.delete(layout); return bg ?? null; }
  getCachedGroup3(layout) { return layout ? (this._group3Cache.get(layout) ?? null) : null; }

  _leanKind(k, traits) {
    if (traits < 0 || this._sunVisActive || this._contactShadowActive || this._decalsActive) return 0;
    if (/^pSc[OD]Direct$/.test(k) && ((traits & SCATTER_SKY_MAP_BIT) !== 0 || this._scatterSkyActive)) return 0;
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
    if (traits < 0) return traits;
    if (this._isLeanCandidate(k, traits)) return traits;
    return (traits & ~HDRI_TRAIT_BIT) >>> 0;
  }

  /** Integer key `(nameId * 2^40) + (flags * 2^32) + effTraits` (32 unsigned trait bits + simpleFlags + lean + sunVis + untrimmed + contactShadow + decals, zero collision). */
  _key(name, traits) {
    let id = this._nameIds.get(name);
    if (id === undefined) { id = this._nextId++; this._nameIds.set(name, id); }
    const isLean = this._isLeanCandidate(name, traits);
    const eff = this._effTraits(name, traits);
    const ssmBit = (this._scatterSkyActive && isScatterPipe(name)) ? SCATTER_SKY_MAP_BIT : 0;
    const flags = (this._decalsActive ? 128 : 0) + (this._contactShadowActive ? 64 : 0) + (this._sunVisActive ? 16 : 0) + (eff < 0 ? 32 : ((this.simpleFlags & 7) + (isLean ? 8 : 0)));
    return id * KEY_SPAN + flags * TRAIT_SPAN + (eff < 0 ? 0 : ((eff | ssmBit) >>> 0));
  }

  hasKnownName(k) { return k in this.described || POST_RE.test(k) || TRANS_RE.test(k) || EXTRA_RE.test(k) || this.ownerOf.has(k); }

  async _ensureDescribed(k) {
    if (this.described[k]) return true;
    const own = this.ownerOf.get(k);
    if (own?.prep) await own.prep;
    if (this.described[k]) return true;
    if (POST_RE.test(k)) { const [pm, em] = await Promise.all([loadPost(), loadExtra()]); if (pm?.injectGbufWgsl && !this._gbufInject) this._gbufInject = pm.injectGbufWgsl; if (pm?.injectGbufClearWgsl && !this._gbufClearInject) this._gbufClearInject = pm.injectGbufClearWgsl; this._regPost(pm, em); return Boolean(this.described[k]); }
    if (TRANS_RE.test(k)) { const [tm, em] = await Promise.all([loadTrans(), loadExtra()]); this._regTrans(tm, em); return Boolean(this.described[k]); }
    if (EXTRA_RE.test(k)) { this._regExtra(await loadExtra()); return Boolean(this.described[k]); }
    return false;
  }

  _desc(fn, traits = this.traits, svOn = this._sunVisActive, csOn = this._contactShadowActive, gbufOn = false, dcOn = this._decalsActive) {
    if (!fn.code) {
      const d0 = fn();
      if (gbufOn && d0?.fragment?.targets?.length === 1) {
        return { ...d0, fragment: { ...d0.fragment, targets: [d0.fragment.targets[0], ...GBUF_EXTRA_MASK] } };
      }
      return d0;
    }
    const hasTraits = traits >= 0;
    let code = fn.code, ch = false, lx = false, sv = false, cs = false, al = 0, dc = false, lp = false, ssm = false, gbTargets = null;
    if (hasTraits && (traits & CLIP_TRAIT_BIT) && code.includes('/*G4_CLIP*/')) { code = injectClipWgsl(code); ch = true; }
    if (hasTraits && (traits & LIGHTMAP_BIT) && this._lmInject && code.includes('/*G4_LIGHTMAP*/')) { code = this._lmInject(code); ch = true; }
    const lxWant = Boolean(hasTraits && (traits & LIGHT_EXT_BIT) && this._lxInject && code.includes('/*G4_LEXT*/'));
    const svWant = Boolean(svOn && this._svInject && fn.fs !== 'fs_meshlet' && (code.includes('fn shadePbrSurfaceEx(') || code.includes('@fragment fn fs_shadow_catcher(')));
    const csWant = Boolean(csOn && !fn.noContactShadows && !/^(fs_meshlet|.*_direct)$/.test(fn.fs || '') && (code.includes('fn shadePbrSurfaceEx(') || code.includes('fn leafLight(') || code.includes('fn evalTerrainColor(') || code.includes('@fragment fn fs_shadow_catcher(')));
    const alWant = Boolean(hasTraits && (traits & AREA_LIGHTS_BIT) && this._alInject && !/^(fs_meshlet|fs_water)/.test(fn.fs || '') && code.includes('fn shadePbrSurfaceEx('));
    const dcWant = Boolean(dcOn && this._dcInject && (code.includes('fn shadePbrSurfaceEx(') || code.includes('fn evalTerrainColor(')));
    const lpWant = Boolean(
      hasTraits && (traits & LOCAL_PROBES_BIT) && this._lpInject && !lxWant
      && !/^(fs_meshlet|fs_water|.*_direct)$/.test(fn.fs || '')
      && !code.includes('fn vs_pbr_scatter(')
      && code.includes('fn shadePbrSurfaceEx(') && code.includes('fn envSp('),
    );
    const ssmWant = Boolean((this._scatterSkyActive || (hasTraits && (traits & SCATTER_SKY_MAP_BIT))) && this._ssmInject && code.includes('scatterRecords') && (code.includes('fn shadePbrSurfaceEx(') || code.includes('fn leafLight(')));
    const maxTex = this.device?.limits?.maxSampledTexturesPerShaderStage ?? 16;
    const slotPlan = (lxWant || svWant || csWant || alWant || lpWant || ssmWant)
      ? resolveOptionalTextureSlots(maxTex, fn.extTexCount ?? 0, { localProbes: lpWant, contactShadows: csWant, areaLights: alWant, lightCookies: lxWant, strandDom: svWant, scatterSkyMap: ssmWant })
      : null;
    const warnDropped = slotPlan?.droppedFeatures?.filter((f) => f !== 'surface local probes');
    if (warnDropped?.length) {
      warnOnce(`Material "${fn.label || 'custom'}" needs ${fn.extTexCount ?? 0} texture slot(s) on a ${maxTex}-slot device; disabled optional ${warnDropped.join(', ')} to keep the material's shader.`);
    }
    if (slotPlan?.lightCookies && this._lxInject) { code = this._lxInject(code); ch = true; lx = true; }
    if (slotPlan?.strandDom && this._svInject) {
      const nxt = this._svInject(code);
      if (nxt !== code) { code = nxt; ch = true; sv = true; }
    }
    if (slotPlan?.contactShadows) {
      const nxt = injectContactShadowWgsl(code);
      if (nxt !== code) { code = nxt; ch = true; cs = true; }
    }
    if (dcWant && this._dcInject) {
      const nxt = this._dcInject(code);
      if (nxt !== code) { code = nxt; ch = true; dc = true; }
    }
    if (alWant && this._alInject) {
      const useLut = Boolean(slotPlan?.areaLights);
      const nxt = this._alInject(code, useLut);
      if (nxt !== code) { code = nxt; ch = true; al = useLut ? 2 : 1; }
    }
    if (slotPlan?.localProbes && this._lpInject) {
      const nxt = this._lpInject(code);
      if (nxt !== code) { code = nxt; ch = true; lp = true; }
    }
    if (slotPlan?.scatterSkyMap && this._ssmInject) {
      const nxt = this._ssmInject(code);
      if (nxt !== code) { code = nxt; ch = true; ssm = true; }
    }
    let gbClearBack = false;
    if (gbufOn) {
      const canEmit = (fn.fs === 'fs_pbr' || fn.fs === 'fs_pbr_cutout' || fn.fs === 'fs_pbr_cutout4' || fn.fs === 'fs_meshlet') && this._gbufInject && code.includes('fn shadePbrSurfaceEx(');
      if (canEmit) {
        const nxt = this._gbufInject(code);
        if (nxt !== code) { code = nxt; ch = true; gbTargets = GBUF_EXTRA_FULL; }
        else gbTargets = GBUF_EXTRA_MASK;
      } else if (fn.fs && GBUF_CLEAR_FS_RE.test(fn.fs) && this._gbufClearInject) {
        const nxt = this._gbufClearInject(code, fn.fs);
        if (nxt !== code) { code = nxt; ch = true; gbTargets = GBUF_EXTRA_CLEAR; gbClearBack = fn.fs === 'fs_glass_back'; }
        else gbTargets = GBUF_EXTRA_MASK;
      } else {
        gbTargets = GBUF_EXTRA_MASK;
      }
    }
    const desc = ch ? fn(this._mod(code)) : fn();
    let out = (lx || sv || cs || al || dc || lp || ssm) ? { ...desc, layout: this._extLayoutFor(desc.layout, lx, sv, cs, al, dc, lp, ssm) } : desc;
    if (gbTargets && out.fragment?.targets?.length === 1) {
      const t0 = gbClearBack && out.fragment.targets[0]?.blend
        ? { ...out.fragment.targets[0], blend: { ...out.fragment.targets[0].blend, alpha: ZERO_ALPHA_BLEND } }
        : out.fragment.targets[0];
      out = { ...out, fragment: { ...out.fragment, targets: [t0, ...gbTargets] } };
    }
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
    const sv = this._sunVisActive, cs = this._contactShadowActive, dc = this._decalsActive, ssm = this._scatterSkyActive, gba = this._gbufActive;
    const g3Tag = (sv ? 1 : 0) | (cs ? 2 : 0) | (dc ? 4 : 0) | (ssm ? 8 : 0);
    return Promise.all(names.filter((k) => !(gba && this._isGbufKey(k) ? this._gbufReady : this.ready).has(k)).map((k) => {
      const gb = gba && this._isGbufKey(k);
      const bk = `${k}${g3Tag ? `\0g${g3Tag}` : ''}${gb ? '\0gb' : ''}`;
      let p = this.building.get(bk);
      if (!p) {
        p = (async () => {
          if (gb && (!this._gbufInject || !this._gbufClearInject)) await this._ensureDescribed('comp');
          const ok = await this._ensureDescribed(k);
          if (!ok) { this.building.delete(bk); return; }
          const { _c: compute, ...desc } = this._desc(this.described[k], this.traits, sv, cs, gb, dc);
          const made = await (compute ? this.device.createComputePipelineAsync(desc) : this.device.createRenderPipelineAsync(desc));
          if (!compute) { this.tagPipeline(made, desc.layout, desc); await this._probeDepthBundle(desc, made); }
          if (this._sunVisActive === sv && this._contactShadowActive === cs && this._decalsActive === dc && (this._scatterSkyActive === ssm || !isScatterPipe(k))) (gb ? this._gbufReady : this.ready).set(k, made);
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

  _compileTrim(k, key, traits, fallbackStart, local = false, gb = this._gbufActive && this._isGbufKey(k)) {
    const sv = this._sunVisActive, cs = this._contactShadowActive, dc = this._decalsActive, ssm = this._scatterSkyActive, eff = this._effTraits(k, traits);
    const bKey = gb ? `${key}\0gb` : key;
    const background = local && this._deferredMaterials, generation = background?.generation;
    const p = (async () => {
      if (gb && (!this._gbufInject || !this._gbufClearInject)) await this._ensureDescribed('comp');
      if (!(await this._ensureDescribed(k))) { this.building.delete(bKey); return; }
      const lean = (sv || cs || dc || gb) ? null : this._leanDesc(k, this.described[k], traits);
      const desc = lean ?? this._desc(this.described[k], traits, sv, cs, gb, dc);
      const canTrim = !lean && eff >= 0 && TRIM_FS_RE.test(desc.fragment?.entryPoint);
      const target = lean ?? (canTrim ? trimDesc(desc, eff) : desc);
      const made = this.tagPipeline(await this.device.createRenderPipelineAsync(target), target.layout, target);
      await this._probeDepthBundle(target, made);
      if (background && (generation !== background.generation || !background.live())) { this.building.delete(bKey); return; }
      (gb ? this._gbufSmall : this.small).set(key, made);
      if (!local && this._sunVisActive === sv && this._contactShadowActive === cs && this._decalsActive === dc && (!isScatterPipe(k) || this._scatterSkyActive === ssm)) {
        (gb ? this._gbufLastTrimmed : this._lastTrimmed).set(k, made);
        if (!canTrim && !lean) (gb ? this._gbufReady : this.ready).set(k, made);
      }
      this.building.delete(bKey);
      // Bounds draws never use these specializations in a render bundle.
      // Avoid rebuilding the entire shadow and depth cache for each arrival.
      if (background) background.onReady();
      else this.onReady();
    })().catch((e) => {
      this.building.delete(bKey);
      console.warn(`[Gelatin] The short version of the shader "${k}" does not compile, falling back: ${e.message}`);
      if (local && generation === background?.generation) (this._failedMaterialKeys ??= new Set()).add(bKey);
      return fallbackStart ? this.start([k]) : undefined;
    });
    this.building.set(bKey, p);
    return p;
  }

  /** Single-pass trait compile: compiles ONLY the trimmed variant matching `traits` (no wasted full compile before frame 0!). */
  ensureTrimmed(names, traits) {
    return Promise.all(names.map((k) => {
      const gb = this._gbufActive && this._isGbufKey(k);
      const key = this._key(k, traits), bKey = gb ? `${key}\0gb` : key;
      const smallMap = gb ? this._gbufSmall : this.small;
      return smallMap.has(key) ? null : (this.building.get(bKey) ?? this._compileTrim(k, key, traits, true, false, gb));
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
        for (const [bKey, { k, traits, scene, gb, key }] of q.jobs) {
          q.jobs.delete(bKey);
          const smallMap = gb ? this._gbufSmall : this.small;
          if (scene !== this.traits || Boolean(gb) !== Boolean(this._gbufActive && this._isGbufKey(k))
              || key !== this._key(k, traits) || smallMap.has(key)
              || this.building.has(bKey) || this._failedMaterialKeys?.has(bKey)) continue;
          await this._compileTrim(k, key, traits, false, true, gb);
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
    const gb = this._gbufActive && this._isGbufKey(k);
    const key = this._key(k, traits), bKey = gb ? `${key}\0gb` : key;
    const exact = (gb ? this._gbufSmall : this.small).get(key);
    if (exact) return exact;
    if (!this.building.has(bKey) && !this._failedMaterialKeys?.has(bKey)) {
      if (!q) this._compileTrim(k, key, traits, false, true, gb);
      else if (q.jobs.get(bKey)?.scene !== this.traits) {
        q.jobs.set(bKey, { k, traits, scene: this.traits, gb, key });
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
    const gb = this._gbufActive && this._isGbufKey(k);
    const smallMap = gb ? this._gbufSmall : this.small;
    const readyMap = gb ? this._gbufReady : this.ready;
    const lastMap = gb ? this._gbufLastTrimmed : this._lastTrimmed;
    const key = this._key(k, this.traits), bKey = gb ? `${key}\0gb` : key;
    const exact = smallMap.get(key);
    if (exact) return exact;
    const p = readyMap.get(k);
    if (p) return this.trimmed(k, p, this.described[k], gb);
    // Single-pass boot path: if a trimmed variant was compiled for earlier traits and full `p` isn't warmed yet, kick off new trimmed + fallback!
    const prev = lastMap.get(k);
    if (prev && this.described[k]) {
      const fs = this.described[k].fs;
      if (this.traits >= 0 && fs && TRIM_FS_RE.test(fs)) {
        this.ensureTrimmed([k], this.traits);
        return prev;
      }
    }
    const g3Tag = (this._sunVisActive ? 1 : 0) | (this._contactShadowActive ? 2 : 0) | (this._decalsActive ? 4 : 0) | (this._scatterSkyActive ? 8 : 0);
    const bk = `${k}${g3Tag ? `\0g${g3Tag}` : ''}${gb ? '\0gb' : ''}`;
    if (!this.building.has(bk) && !this.building.has(bKey)) {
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
  trimmed(name, full, describe, gb = this._gbufActive && this._isGbufKey(name)) {
    const sv = this._sunVisActive, cs = this._contactShadowActive, dc = this._decalsActive, ssm = this._scatterSkyActive, id = this._key(name, this.traits), bId = gb ? `${id}\0gb` : id;
    const smallMap = gb ? this._gbufSmall : this.small;
    const lastMap = gb ? this._gbufLastTrimmed : this._lastTrimmed;
    const known = smallMap.get(id);
    if (known) return known;
    smallMap.set(id, full);
    let target = gb ? null : this._leanDesc(name, describe, this.traits);
    if (!target) {
      if (!this.isTrimmable(name) && !/^pass(?:D|Gb)? /.test(name)) return full;
      const eff = this._effTraits(name, this.traits), desc = this._desc(describe, this.traits, sv, cs, gb, dc);
      const canTrimEp = TRIM_FS_RE.test(desc.fragment?.entryPoint);
      const layoutDiff = Boolean(this._pipeGroups.get(full) && desc.layout && this._plGroups.get(desc.layout) !== this._pipeGroups.get(full));
      if (eff === -1 || (!canTrimEp && !desc._code && !layoutDiff)) return full;
      target = canTrimEp ? trimDesc(desc, eff) : desc;
    }
    this.building.set(bId, this.device.createRenderPipelineAsync(target)
      .then((m) => { this.tagPipeline(m, target.layout, target); smallMap.set(id, m); if (this._sunVisActive === sv && this._contactShadowActive === cs && this._decalsActive === dc && (!isScatterPipe(name) || this._scatterSkyActive === ssm)) lastMap.set(name, m); this.onReady(); }, (e) => console.warn(`[Gelatin] The short version of the shader "${name}" does not compile, so the full one stays in use: ${e.message}`))
      .finally(() => this.building.delete(bId)));
    return full;
  }

  /** Resolves when nothing is being compiled any more. */
  async idle() { while (this.building.size) { const now = [...this.building.values()]; await Promise.allSettled(now); if (now.length === this.building.size) return; } }

  /** The pipeline called `k` for a step that no frame can do without. Compiled on the spot when it is not there yet. */
  get(k) {
    this._touchField(k);
    const gb = this._gbufActive && this._isGbufKey(k);
    const smallMap = gb ? this._gbufSmall : this.small;
    const readyMap = gb ? this._gbufReady : this.ready;
    const lastMap = gb ? this._gbufLastTrimmed : this._lastTrimmed;
    const key = this._key(k, this.traits);
    const t = smallMap.get(key);
    if (t) return t;
    let p = readyMap.get(k);
    if (!p && this.described[k]) {
      const lean = gb ? null : this._leanDesc(k, this.described[k], this.traits);
      const raw = lean ? null : this._desc(this.described[k], this.traits, this._sunVisActive, this._contactShadowActive, gb, this._decalsActive);
      if (lean || (!raw._c && this.traits >= 0 && TRIM_FS_RE.test(raw.fragment?.entryPoint))) {
        const target = lean ?? trimDesc(raw, this._effTraits(k, this.traits));
        p = this.tagPipeline(this.device.createRenderPipeline(target), target.layout, target);
        smallMap.set(key, p); lastMap.set(k, p);
        return p;
      }
      const { _c: compute, ...desc } = raw;
      p = compute ? this.device.createComputePipeline(desc) : this.tagPipeline(this.device.createRenderPipeline(desc), desc.layout, desc);
      readyMap.set(k, p);
    }
    return p ?? lastMap.get(k) ?? null;
  }

  stateVariant(baseKey, look, opts = null) {
    if (!hasCustomRenderState(look)) return this.use(baseKey);
    const fn = this.described[baseKey];
    if (!fn) { this.start([baseKey]); return null; }
    const blend = resolveBlendState(look);
    const isWgTrans = Boolean(opts?.gbufTrans);
    const csOn = Boolean((!opts?.colorFormat || opts.colorFormat === 'rgba16float') && this._contactShadowActive);
    const gb = Boolean(this._gbufActive && (!opts?.isTransparent || isWgTrans) && (!opts?.colorFormat || opts.colorFormat === 'rgba16float') && this._isGbufKey(baseKey));
    const dcOn = Boolean(this._decalsActive);
    const eff = this._effTraits(baseKey, this.traits), b = this._desc(fn, eff, this._sunVisActive, csOn, gb && (!blend || isWgTrans), dcOn), ds0 = b.depthStencil;
    const tri = !b.primitive?.topology || b.primitive.topology.startsWith('triangle');
    const dt = look.depthTest !== false, dw = dt && (typeof look.depthWrite === 'boolean' ? look.depthWrite : (ds0?.depthWriteEnabled ?? true));
    const dc = dt ? (ds0?.depthCompare ?? 'greater-equal') : 'always';
    const bias = tri && look.polygonOffset ? -Math.round(look.polygonOffsetUnits || 0) : 0, slope = tri && look.polygonOffset ? -(look.polygonOffsetFactor || 0) : 0;
    const cw = look.colorWrite === false ? 0 : (globalThis.GPUColorWrite?.ALL ?? 15);
    const dsFmt = opts?.depthFormat ?? ds0?.format ?? this.depthFormat, sc = opts?.sampleCount ?? b.multisample?.count ?? 1;
    const st = dsFmt === 'depth24plus-stencil8' ? look.stencil : null;
    const vKey = `${baseKey}:${eff}:${dsFmt}:${opts?.colorFormat ?? ''}:${sc}:${dc}:${+dw}:${cw}:${bias}:${slope}:${blend ? JSON.stringify(blend) : ''}:${st ? JSON.stringify(st) : ''}:${+this._sunVisActive}:${+csOn}:${+gb}:${+dcOn}:${+(this._scatterSkyActive && isScatterPipe(baseKey))}`;
    let p = this._stateVariants.get(vKey);
    if (!p) {
      let ep = blend && b.fragment?.entryPoint === 'fs_pbr' ? 'fs_pbr_blend' : b.fragment?.entryPoint;
      if (sc <= 1) {
        if (ep === 'fs_pbr_cutout4') ep = (b._code ?? b.fragment?.module?.code ?? fn.code ?? '').includes('fn fs_pbr_cutout(') ? 'fs_pbr_cutout' : 'fs_pbr';
        else if (ep === 'fs_pbr_cutout_direct') ep = 'fs_pbr_cutout_direct1';
      }
      const tb = eff >= 0 && b.fragment && TRIM_FS_RE.test(ep) ? trimDesc({ ...b, fragment: { ...b.fragment, entryPoint: ep } }, eff) : { ...b, ...(b.fragment ? { fragment: { ...b.fragment, entryPoint: ep } } : null) };
      const baseTargets = tb.fragment ? (gb && blend && !isWgTrans && tb.fragment.targets.length === 1 ? [...tb.fragment.targets, ...GBUF_EXTRA_MASK] : tb.fragment.targets) : null;
      p = this.tagPipeline(this.device.createRenderPipeline({
        ...tb,
        ...(tb.fragment ? { fragment: { ...tb.fragment, targets: baseTargets.map((t, idx) => ({ ...t, ...(idx === 0 && opts?.colorFormat ? { format: opts.colorFormat } : null), ...(idx === 0 && blend ? { blend } : null), writeMask: cw === 0 || (idx > 0 && blend && !isWgTrans) ? 0 : (t.writeMask ?? cw) })) } } : null),
        ...(ds0 ? { depthStencil: { ...ds0, format: dsFmt, depthWriteEnabled: dw, depthCompare: dc, ...(bias || slope ? { depthBias: bias, depthBiasSlopeScale: slope } : null), ...(st ? { stencilFront: st.front, stencilBack: st.back, stencilReadMask: st.readMask, stencilWriteMask: st.writeMask } : null) } } : null),
        multisample: { count: sc },
      }), tb.layout, tb);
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
    const key = `${dk}:${format}:${this.traits}:${+this._sunVisActive}:${+this._decalsActive}:${+(this._scatterSkyActive && isScatterPipe(dk))}`;
    let p = this.rtts.get(key);
    if (!p) {
      const desc = this._desc(this.described[dk], this.traits, this._sunVisActive, false, false, this._decalsActive);
      const lean = hdr ? null : this._leanDesc(dk, desc, this.traits);
      const base = lean ?? desc;
      let ep = base.fragment?.entryPoint;
      if (ep === 'fs_pbr_cutout4') ep = 'fs_pbr_cutout';
      else if (ep === 'fs_pbr_cutout_direct') ep = 'fs_pbr_cutout_direct1';
      const consts = !lean && this.traits >= 0 && /^fs_(pbr|sky)/.test(ep)
        ? filterStageConstants(base.fragment.module, ep, traitConstants(this.traits))
        : undefined;
      p = this.tagPipeline(this.device.createRenderPipeline({
        ...base,
        ...(base.depthStencil ? { depthStencil: { ...base.depthStencil, format: 'depth32float' } } : {}),
        fragment: { ...base.fragment, entryPoint: ep, targets: [{ format }], ...(consts ? { constants: consts } : {}) },
        multisample: { count: 1 },
      }), base.layout, base);
      this.rtts.set(key, p);
    }
    return p;
  }

  _evictFieldKey(k) {
    const entry = this.fields.get(k);
    this.fields.delete(k);
    for (const vk of entry?.variantKeys ?? []) {
      delete this.described[vk]; this.ready.delete(vk); this._gbufReady.delete(vk); this.ownerOf.delete(vk); this._lastTrimmed.delete(vk); this._gbufLastTrimmed.delete(vk);
      const nid = this._nameIds.get(vk);
      if (nid !== undefined) {
        for (const sk of [...this.small.keys()]) if (sk >= nid * KEY_SPAN && sk < (nid + 1) * KEY_SPAN) this.small.delete(sk);
        for (const sk of [...this._gbufSmall.keys()]) if (sk >= nid * KEY_SPAN && sk < (nid + 1) * KEY_SPAN) this._gbufSmall.delete(sk);
      }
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
      id, label, lastUsedFrame: this.currentFrame, broken: false, ready: null, prep: null, variantKeys,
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
