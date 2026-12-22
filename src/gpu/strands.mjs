// @gelatin/engine/gpu/strands — Lazy Curve-Expanded Strands, d'Eon/Chiang 3-Lobe BSDF, Zinke Dual Scattering & 4-Layer Deep Opacity Maps
// Zero bytes in eager @gelatin/engine/gpu boot bundle; 100% baseline WebGPU 1.0 legal (<= 8 storage buffers, <= 16 sampled textures,
// r32float read strictly via unfilterable-float textureLoad, zero-copy external GPUBuffer support, deferred retirement & 0 leaks on destroy).
import { clamp, entryTransform, mat4, normalizeLight, parseColorLinear, warnOnce } from '../core/index.mjs';
import { COMMON_WGSL, PBR_GROUP0_BINDINGS_WGSL } from './shaders-core.mjs';
import { computeStrandAbsorption } from './strand-math.mjs';
export { computeStrandAbsorption };

export const STRAND_UNIFORM_BYTES = 256; // 16 x vec4 (rootMat, prevRootMat, baseColor+melanin, absorption+ior, rough+tilt+dual, radii+flags, jitter+tip, domParams)
export const MAX_DOM_LIGHTS = 4;         // Slot 0 = sun (-1), Slots 1..3 = up to 3 shadow-casting local lights
export const DOM_SLOT_BYTES = 96;        // mat4x4f viewProj (64) + vec4f layerDepths (16) + vec4f params (16)
export const DOM_PASS_STRIDE = 256;      // minUniformBufferOffsetAlignment = 256 B per dynamic DOM pass slot
export const DOM_UNIFORM_BYTES = 400;    // slots: array<DomSlot, 4> (384 B) + lightIds: vec4i (16 B)

// Shared 4-layer x 4-light Deep Opacity Map atlas WGSL snippet injected into @group(3) bindings 4..7 on PBR/defineMaterial/shadow-catcher shaders.
// Uses unfilterable-float r32float 2d-array front depth via textureLoad + filtered rgba16float 2d-array 4-slab cumulative optical depth (0 extra texture bindings!).
export const DOM_SUN_VIS_WGSL_DECL = `struct DomSlot{viewProj:mat4x4f,layerDepths:vec4f,params:vec4f};
struct DomAtlasUniforms{slots:array<DomSlot,4>,lightIds:vec4i};
@group(3)@binding(4)var<uniform>u_dom:DomAtlasUniforms;
@group(3)@binding(5)var domOpacityTex:texture_2d_array<f32>;
@group(3)@binding(6)var domDepthTex:texture_2d_array<f32>;
@group(3)@binding(7)var domSampler:sampler;
var<private> g4_curLi:i32=-1;
fn evalDomSlotTau(slot:i32,wp:vec3f,N:vec3f)->f32{
  let s=u_dom.slots[slot];
  if(s.params.w<0.5){return 0.0;}
  let p=s.viewProj*vec4f(wp+N*s.params.y,1.0);
  if(p.w<=1e-6){return 0.0;}
  let ndc=p.xyz/p.w;
  let uv=vec2f(ndc.x*0.5+0.5,0.5-ndc.y*0.5);
  if(uv.x<=0.002||uv.x>=0.998||uv.y<=0.002||uv.y>=0.998||ndc.z<=0.0||ndc.z>=1.0){return 0.0;}
  let dims=vec2i(textureDimensions(domDepthTex));
  let px=clamp(vec2i(uv*vec2f(dims)),vec2i(0),max(dims-vec2i(1),vec2i(0)));
  let z0=textureLoad(domDepthTex,px,slot,0).r;
  if(z0>=0.9999||ndc.z<=z0){return 0.0;}
  let slabs=textureSampleLevel(domOpacityTex,domSampler,clamp(uv,vec2f(0.001),vec2f(0.999)),slot,0.0);
  let dz=ndc.z-z0;
  let ld=s.layerDepths;
  let f0=clamp(dz/max(ld.x,1e-5),0.0,1.0);
  let f1=clamp((dz-ld.x)/max(ld.y-ld.x,1e-5),0.0,1.0);
  let f2=clamp((dz-ld.y)/max(ld.z-ld.y,1e-5),0.0,1.0);
  let f3=clamp((dz-ld.z)/max(ld.w-ld.z,1e-5),0.0,1.0);
  return max(slabs.x*f0+slabs.y*f1+slabs.z*f2+slabs.w*f3,0.0)*s.params.x;
}
fn findDomSlot(lightIdx:i32)->i32{
  if(lightIdx<0){return select(-1,0,u_dom.lightIds.x==-1&&u_dom.slots[0].params.w>=0.5);}
  if(u_dom.lightIds.y==lightIdx){return 1;}
  if(u_dom.lightIds.z==lightIdx){return 2;}
  if(u_dom.lightIds.w==lightIdx){return 3;}
  return -1;
}
fn evalDomTau(wp:vec3f,N:vec3f)->f32{return evalDomSlotTau(0,wp,N);}
fn evalLightVis(lightIdx:i32,wp:vec3f,N:vec3f)->f32{
  let sl=findDomSlot(lightIdx);
  if(sl<0){return 1.0;}
  return exp(-evalDomSlotTau(sl,wp,N));
}
fn evalSunVis(wp:vec3f,N:vec3f)->f32{return evalLightVis(-1,wp,N);}
`;

const SHADE_ANCHOR = 'fn shadePbrSurfaceEx(';
const PT_FAST_ANCHOR = 'fn evPtFast(';
const PT_EXT_ANCHOR = 'fn evPtFastExt(';
const SH_CALL_ORIG = 'sh=evSh(wp,Ng,i.clip.xy,dx,dy);}';
const SH_CALL_HOOK = 'sh=evSh(wp,Ng,i.clip.xy,dx,dy)*evalSunVis(wp,Ng);}';
const PT_RET_ORIG = 'return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*at);}';
const PT_RET_HOOK = 'if(recSh&&g4_curLi>=0){at*=evalLightVis(g4_curLi,wp,Ng);}return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*at);}';
const PT_EXT_RET_ORIG = 'return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*em.rgb*at);}';
const PT_EXT_RET_HOOK = 'if(recSh){at*=evalLightVis(i32(li),wp,Ng);}return evalBrdfFast(N,T,B,V,L,dot(N,L),bp)*(lt.colorPower.rgb*em.rgb*at);}';
const PT_UNI_CALL = 'dR+=evPtFast(u_frame.lights[li],wp,Ng,N,T,B,V,bp,rS);';
const PT_UNI_HOOK = 'g4_curLi=i32(li);dR+=evPtFast(u_frame.lights[li],wp,Ng,N,T,B,V,bp,rS);';
const PT_CL_CALL = 'dR+=evPtFast(clusterLights[clusterIndices[cl.x+ci]],wp,Ng,N,T,B,V,bp,rS);';
const PT_CL_HOOK = 'let g4_ci=clusterIndices[cl.x+ci];g4_curLi=i32(g4_ci);dR+=evPtFast(clusterLights[g4_ci],wp,Ng,N,T,B,V,bp,rS);';
const PT_CL_EXT_CALL = 'else{dR+=evPtFast(clusterLights[cI],wp,Ng,N,T,B,V,bp,rS);}';
const PT_CL_EXT_HOOK = 'else{g4_curLi=i32(cI);dR+=evPtFast(clusterLights[cI],wp,Ng,N,T,B,V,bp,rS);}';
const SC_SH_ORIG = 'shadowVis=evSh(i.worldPos,N,i.clip.xy,dx,dy);}';
const SC_SH_HOOK = 'shadowVis=evSh(i.worldPos,N,i.clip.xy,dx,dy)*evalSunVis(i.worldPos,N);}';
const SC_LOC_RET_ORIG = 'return mix(1.0,evLocSh(wp,N,lt.spotExtra.z,lt.posRange.xyz),clamp(w,0.0,1.0));';
const SC_LOC_RET_HOOK = 'return mix(1.0,evLocSh(wp,N,lt.spotExtra.z,lt.posRange.xyz)*evalLightVis(g4_curLi,wp,N),clamp(w,0.0,1.0));';
const SC_UNI_CALL = 'shadowVis=min(shadowVis,scLocVis(u_frame.lights[li],i.worldPos,N));';
const SC_UNI_HOOK = 'g4_curLi=i32(li);shadowVis=min(shadowVis,scLocVis(u_frame.lights[li],i.worldPos,N));';
const SC_CL_CALL = 'shadowVis=min(shadowVis,scLocVis(clusterLights[clusterIndices[cl.x+ci]],i.worldPos,N));';
const SC_CL_HOOK = 'let g4_sci=clusterIndices[cl.x+ci];g4_curLi=i32(g4_sci);shadowVis=min(shadowVis,scLocVis(clusterLights[g4_sci],i.worldPos,N));';

/**
 * Inject generic `@group(3)` per-light strand DOM visibility receiver (`evalLightVis(lightIdx, wp, Ng)` & `evalSunVis(wp, Ng)`)
 * into any PBR, `defineMaterial`, WBOIT, SSSS, or shadow-catcher WGSL shader without adding bytes to `pbr-include.mjs`.
 * Strictly modulates direct light irradiance for sun (`lightIdx == -1`) and up to 3 shadow-casting local lights (never darkens IBL/ambient).
 */
export function injectSunVisWgsl(code) {
  if (!code || code.includes('fn evalLightVis(')) return code;
  let out = code, declInserted = false, injected = false;
  const insertDecl = () => {
    if (declInserted) return;
    if (out.includes(PT_EXT_ANCHOR)) out = out.replace(PT_EXT_ANCHOR, `${DOM_SUN_VIS_WGSL_DECL}${PT_EXT_ANCHOR}`);
    else if (out.includes(PT_FAST_ANCHOR)) out = out.replace(PT_FAST_ANCHOR, `${DOM_SUN_VIS_WGSL_DECL}${PT_FAST_ANCHOR}`);
    else if (out.includes(SHADE_ANCHOR)) out = out.replace(SHADE_ANCHOR, `${DOM_SUN_VIS_WGSL_DECL}${SHADE_ANCHOR}`);
    else if (out.includes('@fragment fn fs_shadow_catcher(')) out = out.replace('@fragment fn fs_shadow_catcher(', `${DOM_SUN_VIS_WGSL_DECL}@fragment fn fs_shadow_catcher(`);
    declInserted = true;
  };
  const hasShade = out.includes(SHADE_ANCHOR);
  const hasSc = out.includes('@fragment fn fs_shadow_catcher(');
  if (hasShade && out.includes(SH_CALL_ORIG)) {
    insertDecl();
    out = out.replace(SH_CALL_ORIG, SH_CALL_HOOK);
    if (out.includes(PT_RET_ORIG)) out = out.replace(PT_RET_ORIG, PT_RET_HOOK);
    if (out.includes(PT_EXT_RET_ORIG)) out = out.replace(PT_EXT_RET_ORIG, PT_EXT_RET_HOOK);
    if (out.includes(PT_UNI_CALL)) out = out.replace(PT_UNI_CALL, PT_UNI_HOOK);
    if (out.includes(PT_CL_CALL)) out = out.replace(PT_CL_CALL, PT_CL_HOOK);
    if (out.includes(PT_CL_EXT_CALL)) out = out.replace(PT_CL_EXT_CALL, PT_CL_EXT_HOOK);
    injected = true;
  }
  if (out.includes(SC_SH_ORIG)) {
    insertDecl();
    out = out.replace(SC_SH_ORIG, SC_SH_HOOK);
    if (out.includes(SC_LOC_RET_ORIG)) out = out.replace(SC_LOC_RET_ORIG, SC_LOC_RET_HOOK);
    if (out.includes(SC_UNI_CALL)) out = out.replace(SC_UNI_CALL, SC_UNI_HOOK);
    if (out.includes(SC_CL_CALL)) out = out.replace(SC_CL_CALL, SC_CL_HOOK);
    injected = true;
  }
  if (!injected && (hasShade || hasSc || out.includes('fn evSh('))) {
    warnOnce('injectSunVisWgsl: expected PBR/shadow-catcher sun-visibility anchor not found; strand DOM shadows were not injected into this shader.');
  }
  return out;
}

// ============================================================================
// Energy-Conserving d'Eon (2011) / Chiang (2016) / Marschner 3-Lobe Strand BSDF
// 1:1 shared mathematics between WGSL fragment shader & exported CPU evaluator!
// ============================================================================

const GL4_H = /* @__PURE__ */ [-0.86113631, -0.33998104, 0.33998104, 0.86113631];
const GL4_W = /* @__PURE__ */ [0.17392742, 0.32607258, 0.32607258, 0.17392742]; // sum = 1.0 (0.5 * [-1,1] integral)

function logI0Cpu(xIn) {
  const x = Math.abs(xIn);
  if (x <= 3.75) {
    const t = (x / 3.75) ** 2;
    const i0 = 1.0 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))));
    return Math.log(Math.max(i0, 1.0));
  }
  const t = 3.75 / x;
  const scaled = (0.39894228 + t * (0.01328592 + t * (0.00225319 + t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377)))))))) / Math.sqrt(x);
  return x + Math.log(Math.max(scaled, 1e-30));
}

function longitudinalMCpu(vIn, sinTi, cosTi, sinTo, cosTo) {
  const v = Math.max(vIn, 1e-4);
  const invV = 1.0 / v;
  const a = (cosTi * cosTo) * invV;
  const b = (sinTi * sinTo) * invV;
  const logNorm = -invV - Math.log(v) - Math.log(Math.max(1.0 - Math.exp(-2.0 * invV), 1e-12));
  const expo = logI0Cpu(a) - b + logNorm;
  return expo < -60.0 ? 0.0 : Math.exp(Math.min(expo, 40.0));
}

function logisticPdfCpu(x, s) {
  const e = Math.exp(-Math.abs(x) / s);
  const d = 1.0 + e;
  return e / (s * d * d);
}

function trimmedLogisticCpu(xIn, sIn) {
  const s = Math.max(sIn, 1e-3);
  let x = xIn;
  while (x > Math.PI) x -= 2 * Math.PI;
  while (x < -Math.PI) x += 2 * Math.PI;
  const cdfPi = 1.0 / (1.0 + Math.exp(-Math.PI / s));
  const norm = Math.max(2.0 * cdfPi - 1.0, 1e-6);
  return logisticPdfCpu(x, s) / norm;
}

function fresnelDielectricCpu(cosThetaI, eta) {
  const c = clamp(Math.abs(cosThetaI), 0.0, 1.0);
  const sin2I = Math.max(0.0, 1.0 - c * c);
  const sin2T = sin2I / (eta * eta);
  if (sin2T >= 1.0) return 1.0;
  const cosT = Math.sqrt(Math.max(0.0, 1.0 - sin2T));
  const rs = (c - eta * cosT) / Math.max(c + eta * cosT, 1e-6);
  const rp = (eta * c - cosT) / Math.max(eta * c + cosT, 1e-6);
  return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

// `computeStrandAbsorption` is imported & re-exported from `./strand-math.mjs` (tree-shakeable in `@gelatin/engine/gpu`).

/**
 * Exact 1:1 CPU reference evaluator for the energy-conserving 3-lobe d'Eon/Chiang strand BSDF (R + TT + TRT).
 * Integrates over the full 4*pi sphere against dOmega_i to `<= 1.0` for all incident angles & parameters!
 */
export function evalStrandBsdfCpu(wi, wo, tangent, params = {}) {
  const norm3 = (v, fb) => { const l = Math.hypot(v[0], v[1], v[2]); return l > 1e-8 ? [v[0] / l, v[1] / l, v[2] / l] : fb; };
  const T = norm3(tangent, [0, 1, 0]);
  const L = norm3(wi, [0, 0, 1]);
  const V = norm3(wo, [0, 0, 1]);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

  const sinTi = clamp(dot(T, L), -0.999999, 0.999999);
  const cosTi = Math.sqrt(Math.max(1.0 - sinTi * sinTi, 1e-12));
  const sinTo = clamp(dot(T, V), -0.999999, 0.999999);
  const cosTo = Math.sqrt(Math.max(1.0 - sinTo * sinTo, 1e-12));
  const thetaO = Math.asin(sinTo);

  // Azimuthal relative angle phi in [-pi, pi] in the normal plane perpendicular to T
  const lp = [L[0] - T[0] * sinTi, L[1] - T[1] * sinTi, L[2] - T[2] * sinTi];
  const vp = [V[0] - T[0] * sinTo, V[1] - T[1] * sinTo, V[2] - T[2] * sinTo];
  const lpLen = Math.hypot(lp[0], lp[1], lp[2]);
  const vpLen = Math.hypot(vp[0], vp[1], vp[2]);
  let cosPhi = 1.0, sinPhi = 0.0;
  if (lpLen > 1e-6 && vpLen > 1e-6) {
    cosPhi = clamp(dot(lp, vp) / (lpLen * vpLen), -1.0, 1.0);
    const cr = [vp[1] * lp[2] - vp[2] * lp[1], vp[2] * lp[0] - vp[0] * lp[2], vp[0] * lp[1] - vp[1] * lp[0]];
    sinPhi = clamp(dot(cr, T) / (lpLen * vpLen), -1.0, 1.0);
  }
  const phi = Math.atan2(sinPhi, cosPhi);

  const bm = clamp(Number(params.roughness ?? params.betaM ?? 0.28), 0.05, 1.0);
  const bn = clamp(Number(params.azimuthalRoughness ?? params.betaN ?? 0.35), 0.05, 1.0);
  const alphaRad = ((Number(params.cuticleTilt ?? params.alpha ?? 2.5)) * Math.PI) / 180;
  const ior = Math.max(Number(params.ior ?? 1.55), 1.01);
  const sigmaA = computeStrandAbsorption(params);

  const vBase = (0.726 * bm + 0.812 * bm * bm + 3.7 * (bm ** 20)) ** 2;
  const vLobes = [vBase, 0.25 * vBase, 4.0 * vBase];
  const sAzi = Math.sqrt(Math.PI / 8.0) * (0.265 * bn + 1.194 * bn * bn + 5.372 * (bn ** 22));
  const tilts = [-2.0 * alphaRad, alphaRad, 4.0 * alphaRad];

  const M = [0, 0, 0];
  for (let p = 0; p < 3; p++) {
    const toP = clamp(thetaO - tilts[p], -1.569, 1.569);
    M[p] = longitudinalMCpu(vLobes[p], sinTi, cosTi, Math.sin(toP), Math.cos(toP));
  }

  const etaP = Math.sqrt(Math.max(ior * ior - sinTo * sinTo, 1e-4)) / Math.max(cosTo, 1e-4);
  const cosThetaT = Math.sqrt(Math.max(1.0 - (sinTo * sinTo) / (ior * ior), 0.01));

  let rR = 0, rG = 0, rB = 0;
  let ttR = 0, ttG = 0, ttB = 0;
  let trtR = 0, trtG = 0, trtB = 0;
  for (let q = 0; q < 4; q++) {
    const h = GL4_H[q], wq = GL4_W[q];
    const gammaI = Math.asin(h);
    const cosGi = Math.sqrt(Math.max(1.0 - h * h, 1e-6));
    const sinGt = clamp(h / Math.max(etaP, 1.001), -0.999999, 0.999999);
    const gammaT = Math.asin(sinGt);
    const cosGt = Math.sqrt(Math.max(1.0 - sinGt * sinGt, 1e-6));

    const f = fresnelDielectricCpu(cosTo * cosGi, ior);
    const pathLen = (2.0 * cosGt) / cosThetaT;
    const t0 = Math.exp(-sigmaA[0] * pathLen);
    const t1 = Math.exp(-sigmaA[1] * pathLen);
    const t2 = Math.exp(-sigmaA[2] * pathLen);
    const omf2 = (1.0 - f) * (1.0 - f);

    const n0 = trimmedLogisticCpu(phi - (-2.0 * gammaI), sAzi) * M[0] * wq;
    const n1 = trimmedLogisticCpu(phi - (2.0 * gammaT - 2.0 * gammaI + Math.PI), sAzi) * M[1] * wq;
    const n2 = trimmedLogisticCpu(phi - (4.0 * gammaT - 2.0 * gammaI + 2.0 * Math.PI), sAzi) * M[2] * wq;

    rR += f * n0; rG += f * n0; rB += f * n0;
    ttR += omf2 * t0 * n1; ttG += omf2 * t1 * n1; ttB += omf2 * t2 * n1;
    trtR += omf2 * f * t0 * t0 * n2; trtG += omf2 * f * t1 * t1 * n2; trtB += omf2 * f * t2 * t2 * n2;
  }
  return {
    total: [rR + ttR + trtR, rG + ttG + trtG, rB + ttB + trtB],
    R: [rR, rG, rB],
    TT: [ttR, ttG, ttB],
    TRT: [trtR, trtG, trtB],
  };
}

// ============================================================================
// WGSL Shaders (100% Baseline WebGPU 1.0 + Naga 31.0.1 Verified!)
// ============================================================================

const STRAND_UNIFORM_STRUCT = `struct StrandUniforms{
  rootMat:mat4x4f,
  prevRootMat:mat4x4f,
  baseColor:vec4f,   // rgb=linear base color, w=colorVariation
  absorption:vec4f,  // rgb=sigma_a, w=ior
  bsdfParams:vec4f,  // x=betaM, y=betaN, z=cuticleTiltRad, w=dualScatter
  radii:vec4f,       // x=defaultRadius, y=opacity, z=minPixelWidth, w=domDensity
  flags:vec4u,       // x=strideFloats(3|4), y=softTips(0|1), z=receiveShadow(0|1), w=seed
  extra:vec4f,       // x=jitterX, y=jitterY, z=tipFadeStart, w=isWboitPass(0|1)
  pigment:vec4u,     // x=flags(1=sMel,2=sRed,4=sSeed,8=cvCol,16=cvMel,32=cvAlpha), y=strandCount, z=cvColOff, w=cvMelOff
  pigExtra:vec4f,    // x=defaultRedness, yzw=reserved
};`;

// GPU compute pass binding strand roots to a deformed (preSkin outCur) or rigid target mesh surface (GE-131).
// Uses 1 uniform + 4 storage buffers (<= 8 baseline WebGPU 1.0) reading 48 B/vert (pos at floats 0..2).
export const STRAND_BIND_WGSL = `struct StrandBindUniforms{
  counts:vec4u, // x=cvCount, y=relVertBase, z=vertCount, w=strandCount
};
struct StrandBindRoot{
  tri:vec4u,  // x=v0, y=v1, z=v2 (local vertex indices), w=flags
  bary:vec4f, // x=w0, y=w1, z=w2, w=0
};
struct StrandRestCv{
  localPos:vec4f, // xyz=rest CV in root-local orthonormal (T,B,N) frame, w=radius
  info:vec4u,     // x=strandIdx, yzw=0
};
@group(0)@binding(0)var<uniform>u_bind:StrandBindUniforms;
@group(0)@binding(1)var<storage,read>srcVerts:array<f32>;
@group(0)@binding(2)var<storage,read>bindRoots:array<StrandBindRoot>;
@group(0)@binding(3)var<storage,read>restCvs:array<StrandRestCv>;
@group(0)@binding(4)var<storage,read_write>outCur:array<f32>;
fn sbNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-24);}
fn sbReadPos(localIdx:u32)->vec3f{
  let lim=max(u_bind.counts.z,1u)-1u;
  let vi=u_bind.counts.y+min(localIdx,lim);
  let b=vi*12u;
  return vec3f(srcVerts[b],srcVerts[b+1u],srcVerts[b+2u]);
}
@compute @workgroup_size(64,1,1)
fn cs_bind_strands(@builtin(global_invocation_id)gid:vec3u){
  let ci=gid.x;
  if(ci>=u_bind.counts.x){return;}
  let cv=restCvs[ci];
  let si=min(cv.info.x,max(u_bind.counts.w,1u)-1u);
  let rt=bindRoots[si];
  let p0=sbReadPos(rt.tri.x);
  let p1=sbReadPos(rt.tri.y);
  let p2=sbReadPos(rt.tri.z);
  let rootP=p0*rt.bary.x+p1*rt.bary.y+p2*rt.bary.z;
  let e1=p1-p0;
  let e2=p2-p0;
  let N=sbNorm(cross(e1,e2),vec3f(0.0,1.0,0.0));
  let fbT=sbNorm(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(N.y)>0.94),N),vec3f(1.0,0.0,0.0));
  let T=sbNorm(e1-N*dot(e1,N),fbT);
  let B=cross(N,T);
  let lp=cv.localPos.xyz;
  let wp=rootP+T*lp.x+B*lp.y+N*lp.z;
  let ob=ci*4u;
  outCur[ob]=wp.x;
  outCur[ob+1u]=wp.y;
  outCur[ob+2u]=wp.z;
  outCur[ob+3u]=cv.localPos.w;
}`;

const READ_CUR_CV = `fn readCurCv(idx:u32,stride:u32,defR:f32)->vec4f{
  let b=idx*stride;
  let p=vec3f(curPts[b],curPts[b+1u],curPts[b+2u]);
  let r=select(defR,curPts[b+3u],stride>=4u);
  return vec4f(p,max(r,1e-5));
}`;

const STRAND_BSDF_WGSL = `fn strandLogI0(xIn:f32)->f32{
  let x=abs(xIn);
  if(x<=3.75){
    let t=(x*(1.0/3.75))*(x*(1.0/3.75));
    let i0=1.0+t*(3.5156229+t*(3.0899424+t*(1.2067492+t*(0.2659732+t*(0.0360768+t*0.0045813)))));
    return log(max(i0,1.0));
  }
  let t=3.75/x;
  let sc=(0.39894228+t*(0.01328592+t*(0.00225319+t*(-0.00157565+t*(0.00916281+t*(-0.02057706+t*(0.02635537+t*(-0.01647633+t*0.00392377))))))))*inverseSqrt(x);
  return x+log(max(sc,1e-30));
}
fn strandM(vIn:f32,sinTi:f32,cosTi:f32,sinTo:f32,cosTo:f32)->f32{
  let v=max(vIn,1e-4);let invV=1.0/v;
  let a=(cosTi*cosTo)*invV;let b=(sinTi*sinTo)*invV;
  let logN=-invV-log(v)-log(max(1.0-exp(-2.0*invV),1e-12));
  let ex=strandLogI0(a)-b+logN;
  return select(exp(min(ex,40.0)),0.0,ex<-60.0);
}
fn strandTrimLog(xIn:f32,sIn:f32)->f32{
  let s=max(sIn,1e-3);
  let x=xIn-TWO_PI*round(xIn*(1.0/TWO_PI));
  let e=exp(-abs(x)/s);
  let pdf=e/(s*(1.0+e)*(1.0+e));
  let cdfPi=1.0/(1.0+exp(-PI/s));
  return pdf/max(2.0*cdfPi-1.0,1e-6);
}
fn strandFresnel(cosI:f32,eta:f32)->f32{
  let c=clamp(abs(cosI),0.0,1.0);
  let s2t=max(0.0,1.0-c*c)/(eta*eta);
  if(s2t>=1.0){return 1.0;}
  let ct=sqrt(max(0.0,1.0-s2t));
  let rs=(c-eta*ct)/max(c+eta*ct,1e-6);
  let rp=(eta*c-ct)/max(eta*c+ct,1e-6);
  return clamp(0.5*(rs*rs+rp*rp),0.0,1.0);
}
fn evalStrandBsdf(L:vec3f,V:vec3f,T:vec3f,sigmaA:vec3f,bm:f32,bn:f32,alphaRad:f32,ior:f32)->vec3f{
  let sinTi=clamp(dot(T,L),-0.99999,0.99999);let cosTi=sqrt(max(1.0-sinTi*sinTi,1e-10));
  let sinTo=clamp(dot(T,V),-0.99999,0.99999);let cosTo=sqrt(max(1.0-sinTo*sinTo,1e-10));
  let thO=asin(sinTo);
  let lp=L-T*sinTi;let vp=V-T*sinTo;
  let ll=length(lp);let vl=length(vp);
  var phi=0.0;
  if(ll>1e-5&&vl>1e-5){
    let cp=clamp(dot(lp,vp)/(ll*vl),-1.0,1.0);
    let sp=clamp(dot(cross(vp,lp),T)/(ll*vl),-1.0,1.0);
    phi=atan2(sp,cp);
  }
  let bm2=bm*bm;let bm4=bm2*bm2;let bm20=bm4*bm4*bm4*bm4*bm4;
  let v0=(0.726*bm+0.812*bm2+3.7*bm20)*(0.726*bm+0.812*bm2+3.7*bm20);
  let bn2=bn*bn;let bn4=bn2*bn2;let bn22=bn4*bn4*bn4*bn4*bn4*bn2;
  let sA=0.62665707*(0.265*bn+1.194*bn2+5.372*bn22);
  let to0=clamp(thO+2.0*alphaRad,-1.569,1.569);
  let to1=clamp(thO-alphaRad,-1.569,1.569);
  let to2=clamp(thO-4.0*alphaRad,-1.569,1.569);
  let m0=strandM(v0,sinTi,cosTi,sin(to0),cos(to0));
  let m1=strandM(0.25*v0,sinTi,cosTi,sin(to1),cos(to1));
  let m2=strandM(4.0*v0,sinTi,cosTi,sin(to2),cos(to2));
  let etaP=sqrt(max(ior*ior-sinTo*sinTo,1e-4))/max(cosTo,1e-4);
  let cosTt=sqrt(max(1.0-(sinTo*sinTo)/(ior*ior),0.01));
  var hs=array<f32,4>(-0.86113631,-0.33998104,0.33998104,0.86113631);
  var ws=array<f32,4>(0.17392742,0.32607258,0.32607258,0.17392742);
  var acc=vec3f(0.0);
  for(var q=0u;q<4u;q=q+1u){
    let h=hs[q];let wq=ws[q];
    let gi=asin(h);let cgi=sqrt(max(1.0-h*h,1e-6));
    let sgt=clamp(h/max(etaP,1.001),-0.99999,0.99999);
    let gt=asin(sgt);let cgt=sqrt(max(1.0-sgt*sgt,1e-6));
    let f=strandFresnel(cosTo*cgi,ior);
    let Tatt=exp(-sigmaA*(2.0*cgt/cosTt));
    let omf2=(1.0-f)*(1.0-f);
    let n0=strandTrimLog(phi+2.0*gi,sA)*m0*wq;
    let n1=strandTrimLog(phi-(2.0*gt-2.0*gi+PI),sA)*m1*wq;
    let n2=strandTrimLog(phi-(4.0*gt-2.0*gi+TWO_PI),sA)*m2*wq;
    acc+=vec3f(f*n0)+Tatt*(omf2*n1)+Tatt*Tatt*(omf2*f*n2);
  }
  return acc;
}`;

const STRAND_DOM_EVAL_LOCAL = `fn evalLocalDomSlotTau(slot:i32,wp:vec3f,N:vec3f)->f32{
  let s=u_dom.slots[slot];
  if(s.params.w<0.5){return 0.0;}
  let p=s.viewProj*vec4f(wp+N*s.params.y,1.0);
  if(p.w<=1e-6){return 0.0;}
  let ndc=p.xyz/p.w;
  let uv=vec2f(ndc.x*0.5+0.5,0.5-ndc.y*0.5);
  if(uv.x<=0.002||uv.x>=0.998||uv.y<=0.002||uv.y>=0.998||ndc.z<=0.0||ndc.z>=1.0){return 0.0;}
  let dims=vec2i(textureDimensions(domDepthTex));
  let px=clamp(vec2i(uv*vec2f(dims)),vec2i(0),max(dims-vec2i(1),vec2i(0)));
  let z0=textureLoad(domDepthTex,px,slot,0).r;
  if(z0>=0.9999||ndc.z<=z0){return 0.0;}
  let slabs=textureSampleLevel(domOpacityTex,domSampler,clamp(uv,vec2f(0.001),vec2f(0.999)),slot,0.0);
  let dz=ndc.z-z0;
  let ld=s.layerDepths;
  let f0=clamp(dz/max(ld.x,1e-5),0.0,1.0);
  let f1=clamp((dz-ld.x)/max(ld.y-ld.x,1e-5),0.0,1.0);
  let f2=clamp((dz-ld.y)/max(ld.z-ld.y,1e-5),0.0,1.0);
  let f3=clamp((dz-ld.z)/max(ld.w-ld.z,1e-5),0.0,1.0);
  return max(slabs.x*f0+slabs.y*f1+slabs.z*f2+slabs.w*f3,0.0)*s.params.x;
}
fn findLocalDomSlot(lightIdx:i32)->i32{
  if(lightIdx<0){return select(-1,0,u_dom.lightIds.x==-1&&u_dom.slots[0].params.w>=0.5);}
  if(u_dom.lightIds.y==lightIdx){return 1;}
  if(u_dom.lightIds.z==lightIdx){return 2;}
  if(u_dom.lightIds.w==lightIdx){return 3;}
  return -1;
}
fn evalLocalDomTau(wp:vec3f,N:vec3f)->f32{return evalLocalDomSlotTau(0,wp,N);}
fn evalLocalLightVis(lightIdx:i32,wp:vec3f,N:vec3f)->f32{
  let sl=findLocalDomSlot(lightIdx);
  if(sl<0){return 1.0;}
  return exp(-evalLocalDomSlotTau(sl,wp,N));
}`;

export const STRAND_MAIN_WGSL = `${COMMON_WGSL}${PBR_GROUP0_BINDINGS_WGSL}
${STRAND_UNIFORM_STRUCT}
struct DomSlot{viewProj:mat4x4f,layerDepths:vec4f,params:vec4f};
struct DomAtlasUniforms{slots:array<DomSlot,4>,lightIds:vec4i};
@group(1)@binding(0)var<uniform>u_strand:StrandUniforms;
@group(1)@binding(1)var<storage,read>curPts:array<f32>;
@group(1)@binding(2)var<storage,read>segments:array<vec4u>;
@group(1)@binding(3)var<uniform>u_dom:DomAtlasUniforms;
@group(1)@binding(4)var domOpacityTex:texture_2d_array<f32>;
@group(1)@binding(5)var domDepthTex:texture_2d_array<f32>;
@group(1)@binding(6)var domSampler:sampler;
@group(1)@binding(7)var<storage,read>pigmentBuf:array<vec4f>;
${READ_CUR_CV}
${STRAND_BSDF_WGSL}
${STRAND_DOM_EVAL_LOCAL}
struct StrandVsOut{
  @builtin(position)clip:vec4f,
  @location(0)worldPos:vec3f,
  @location(1)tangent:vec3f,
  @location(2)cylNorm:vec3f,
  @location(3)uvCov:vec4f, // x=u[-1..1], y=v[0..1], z=coverage, w=strandSeed
  @location(4)@interpolate(flat)strandId:u32,
  @location(5)pigment:vec4f, // rgb=cvColor linear tint, w=melanin(<0 unset, >=0 override)
  @location(6)pigMeta:vec2f, // x=redness, y=cvAlpha
};
fn strandHash(v:u32)->u32{
  var x=v*747796405u+2891336453u;
  x=((x>>((x>>28u)+4u))^x)*277803737u;
  return (x>>22u)^x;
}
fn strandIgn(p:vec2f,f:u32,sid:u32)->f32{
  let h=strandHash(sid);
  let o=vec2f(f32(h&63u)*5.588238,f32((h>>6u)&63u)*1.718281);
  let sOff=f32((h>>12u)&65535u)*(1.0/65536.0);
  let base=fract(52.9829189*fract(dot(p+o,vec2f(0.06711056,0.00583715)))+sOff);
  return fract(base+f32(f&255u)*0.61803399);
}
fn strandEnv(d:vec3f,lod:f32)->vec3f{
  if(u_frame.hdriParams.w>0.25){return textureSampleLevel(hdriEnvTex,hdriSampler,hdriUv(d,u_frame.hdriParams.y),clamp(lod,0.0,u_frame.hdriParams.z)).rgb*u_frame.hdriParams.x;}
  return evalSkyRadiance(d,u_frame,false);
}
fn strandSunSh(wp:vec3f,N:vec3f)->f32{
  let st=u_frame.shadowParams.w;if(st<=0.001){return 1.0;}
  let p=vec4f(wp+N*u_frame.shadowParams.y,1.0);
  let c0=u_frame.shadowViewProj0*p;let s0=c0.xyz/max(c0.w,1e-6);let u0=vec2f(s0.x*0.5+0.5,0.5-s0.y*0.5);
  let i0=u0.x>0.01&&u0.x<0.99&&u0.y>0.01&&u0.y<0.99&&s0.z>0.0&&s0.z<1.0;
  if(i0||u_frame.shadowCascade.x>=1e8){
    return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u0,vec2f(0.001),vec2f(0.999)),0,clamp(s0.z-u_frame.shadowParams.z,0.0,1.0)),st),i0);
  }
  let c1=u_frame.shadowViewProj1*p;let s1=c1.xyz/max(c1.w,1e-6);let u1=vec2f(s1.x*0.5+0.5,0.5-s1.y*0.5);
  let i1=u1.x>0.005&&u1.x<0.995&&u1.y>0.005&&u1.y<0.995&&s1.z>0.0&&s1.z<1.0;
  if(i1||u_frame.shadowExtra.x<=0.0||u_frame.shadowExtra.x>=1e8){return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u1,vec2f(0.001),vec2f(0.999)),1,clamp(s1.z-u_frame.shadowCascade.z,0.0,1.0)),st),i1);}
  let c2=u_frame.shadowViewProj2*p;let s2=c2.xyz/max(c2.w,1e-6);let u2=vec2f(s2.x*0.5+0.5,0.5-s2.y*0.5);
  let i2=u2.x>0.005&&u2.x<0.995&&u2.y>0.005&&u2.y<0.995&&s2.z>0.0&&s2.z<1.0;
  if(i2||u_frame.shadowExtra.z<=0.0||u_frame.shadowExtra.z>=1e8){return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u2,vec2f(0.001),vec2f(0.999)),2,clamp(s2.z-u_frame.shadowBiasExtra.y,0.0,1.0)),st),i2);}
  let c3=u_frame.shadowViewProj3*p;let s3=c3.xyz/max(c3.w,1e-6);let u3=vec2f(s3.x*0.5+0.5,0.5-s3.y*0.5);
  let i3=u3.x>0.005&&u3.x<0.995&&u3.y>0.005&&u3.y<0.995&&s3.z>0.0&&s3.z<1.0;
  return select(1.0,mix(1.0,textureSampleCompareLevel(shadowMap,shadowSampler,clamp(u3,vec2f(0.001),vec2f(0.999)),3,clamp(s3.z-u_frame.shadowBiasExtra.w,0.0,1.0)),st),i3);
}
@vertex fn vs_strand(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->StrandVsOut{
  let seg=segments[ii];
  let st=u_strand.flags.x;let defR=u_strand.radii.x;
  let c0=readCurCv(seg.x,st,defR);let c1=readCurCv(seg.y,st,defR);
  let w0=(u_strand.rootMat*vec4f(c0.xyz,1.0)).xyz;
  let w1=(u_strand.rootMat*vec4f(c1.xyz,1.0)).xyz;
  let T=safeNormalize(w1-w0,vec3f(0.0,1.0,0.0));
  let endB=vi==1u||vi==2u||vi==4u;
  let sideS=select(-1.0,1.0,vi==2u||vi==4u||vi==5u);
  let wp=select(w0,w1,endB);
  let r=select(c0.w,c1.w,endB);
  let vp=unpack2x16unorm(seg.z);
  let vParam=select(vp.x,vp.y,endB);
  let V=safeNormalize(u_frame.camPosTime.xyz-wp,vec3f(0.0,0.0,1.0));
  let side=safeNormalize(cross(V,T),safeNormalize(cross(vec3f(0.0,1.0,0.0),T),vec3f(1.0,0.0,0.0)));
  let cMid=u_frame.viewProj*vec4f(wp,1.0);
  let cEdg=u_frame.viewProj*vec4f(wp+side*r,1.0);
  let nMid=cMid.xy/max(abs(cMid.w),1e-5);
  let nEdg=cEdg.xy/max(abs(cEdg.w),1e-5);
  let trueW=length((nEdg-nMid)*u_frame.viewport.xy);
  let minW=max(u_strand.radii.z,2.0);
  let clampW=max(trueW,minW);
  let effR=r*(clampW/max(trueW,1e-4));
  let cov=clamp(trueW/clampW,0.002,1.0);
  let wpExp=wp+side*(sideS*effR);
  let cExp=u_frame.viewProj*vec4f(wpExp,1.0);
  let clipPos=select(cExp,vec4f((cExp.xy/cExp.w)*cMid.w,cMid.z,cMid.w),cMid.w>1e-5&&cExp.w>1e-5);
  let wpPhys=wp+side*(sideS*r);
  let front=safeNormalize(cross(T,side),V);
  let cylN=safeNormalize(side*sideS+front*0.65,V);
  let cvIdx=select(seg.x,seg.y,endB);
  let pf=u_strand.pigment.x;
  let pLen=arrayLength(&pigmentBuf);
  var strandKey=(seg.w+1u)^(u_strand.flags.w*2654435761u);
  var sid=f32(strandKey&1023u)*(1.0/1023.0);
  var melOut=-1.0;
  var redOut=u_strand.pigExtra.x;
  if((pf&7u)!=0u&&seg.w<u_strand.pigment.y&&seg.w<pLen){
    let sp=pigmentBuf[seg.w];
    if((pf&1u)!=0u){melOut=clamp(sp.x,0.0,1.0);}
    if((pf&2u)!=0u){redOut=clamp(sp.y,0.0,1.0);}
    if((pf&4u)!=0u){sid=clamp(sp.z,0.0,1.0);strandKey=bitcast<u32>(sp.w)^(u_strand.flags.w*2654435761u);}
  }
  var cvRgb=vec3f(1.0);
  var cvA=1.0;
  if((pf&8u)!=0u){
    let ci=u_strand.pigment.z+cvIdx;
    if(ci<pLen){let cc=pigmentBuf[ci];cvRgb=max(cc.rgb,vec3f(0.0));if((pf&32u)!=0u){cvA=clamp(cc.a,0.0,1.0);}}
  }
  if((pf&16u)!=0u){
    let mi=u_strand.pigment.w+(cvIdx>>2u);
    if(mi<pLen){melOut=clamp(pigmentBuf[mi][cvIdx&3u],0.0,1.0);}
  }
  return StrandVsOut(clipPos,wpPhys,T,cylN,vec4f(sideS,vParam,cov,sid),strandKey,vec4f(cvRgb,melOut),vec2f(redOut,cvA));
}
fn shadeStrand(i:StrandVsOut)->vec3f{
  let wp=i.worldPos;
  let T=safeNormalize(i.tangent,vec3f(0.0,1.0,0.0));
  let N=safeNormalize(i.cylNorm,vec3f(0.0,1.0,0.0));
  let V=safeNormalize(u_frame.camPosTime.xyz-wp,vec3f(0.0,0.0,1.0));
  let vVar=(i.uvCov.w-0.5)*2.0*u_strand.baseColor.w;
  let bn=clamp(u_strand.bsdfParams.y,0.05,1.0);
  let pf=u_strand.pigment.x;
  var baseSig=u_strand.absorption.rgb;
  let hasMel=i.pigment.w>=0.0;
  if(hasMel){
    let pm=clamp(i.pigment.w,0.0,1.0);
    let pr=clamp(i.pigMeta.x,0.0,1.0);
    baseSig=(pm*pm*8.0)*mix(vec3f(0.419,0.697,1.37),vec3f(0.187,0.4,1.05),pr);
  }
  if((pf&8u)!=0u){
    let c=clamp(i.pigment.rgb,vec3f(1e-4),vec3f(1.0));
    let bn2=bn*bn;let bn3=bn2*bn;let bn4=bn2*bn2;
    let dn=max(5.969-0.215*bn+2.532*bn2-10.73*bn3+5.574*bn4+0.245*bn4*bn,0.5);
    let k=log(c)/dn;
    let dyeSig=k*k;
    baseSig=select(dyeSig,baseSig+dyeSig,hasMel);
  }
  let sigA=max(baseSig*exp(vVar*1.5),vec3f(0.0));
  let bm=clamp(u_strand.bsdfParams.x+vVar*0.08,0.05,1.0);
  let tilt=u_strand.bsdfParams.z;
  let ior=max(u_strand.absorption.w,1.01);
  let dualK=clamp(u_strand.bsdfParams.w,0.0,1.0);
  let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));
  let recSh=u_strand.flags.z!=0u;
  let shMap=select(1.0,strandSunSh(wp,N),recSh);
  let tau=select(0.0,evalLocalDomTau(wp,N),recSh);
  let visDom=exp(-tau);
  let sunIrr=u_frame.sunColorAmb.rgb*u_frame.sunDirPower.w;
  // Direct 3-lobe d'Eon/Chiang single scattering
  var col=evalStrandBsdf(sd,V,T,sigA,bm,bn,tilt,ior)*(sunIrr*(shMap*visDom));
  // Zinke (2008) dual scattering driven by 4-layer DOM optical depth tau
  if(dualK>0.001&&tau>0.001){
    let bodyAlb=clamp(exp(-sigA*1.35),vec3f(0.02),vec3f(0.95));
    let tf=exp(-vec3f(tau)*(vec3f(1.0)-bodyAlb));
    let msVis=max(tf-vec3f(visDom),vec3f(0.0));
    let sinTi=clamp(dot(T,sd),-1.0,1.0);let cosTi=sqrt(max(1.0-sinTi*sinTi,0.05));
    col+=msVis*(bodyAlb*bodyAlb)*(dualK*INV_PI*(0.35+0.65*cosTi))*sunIrr*shMap;
  }
  // Local point/spot/directional lights (direct uniform array <= 8 + clustered > 8)
  let tl=min(u_frame.modeParams.z,256u);
  if(tl<=8u){
    for(var li=0u;li<tl;li=li+1u){
      let lt=u_frame.lights[li];if(lt.spotExtra.w<0.5){continue;}
      var L:vec3f;var at=lt.colorPower.w;
      if(lt.spotExtra.w>1.5){L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));}
      else{
        let dl=lt.posRange.xyz-wp;let d2=dot(dl,dl);let rn=max(lt.posRange.w,0.25);
        if(d2>=rn*rn){continue;}
        L=dl*inverseSqrt(max(d2,1e-4));
        let rr=d2/(rn*rn);let wn=max(1.0-rr*rr,0.0);
        at=(at*wn*wn)/(d2+max(lt.spotExtra.y*lt.spotExtra.y,0.08));
        if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
      }
      if(recSh){at*=evalLocalLightVis(i32(li),wp,N);}
      if(at>1e-4){col+=evalStrandBsdf(L,V,T,sigA,bm,bn,tilt,ior)*(lt.colorPower.rgb*at);}
    }
  }else{
    let uv=clamp(i.clip.xy*u_frame.viewport.zw,vec2f(0.0),vec2f(0.999999));
    let zn=max(u_frame.camRightNear.w,0.01);let zf0=max(u_frame.camUpFar.w,zn+1.0);
    let lz=rzLin(i.clip.z,zn,zf0);let m0=clusterGrid[4608u];let m1=clusterGrid[4609u];
    let z0=bitcast<f32>(m0.x);let z1=bitcast<f32>(m0.y);let uM=z1>z0&&z0>=0.005;
    let zb=select(zn,z0,uM);let zf=select(zf0,z1,uM);
    let zs=select(31.0/log(max(zf/max(zb,0.01),1.001)),bitcast<f32>(m1.x),uM);
    if(!uM||m1.y!=0u||lz<=zf){
      let cz=select(min(1u+u32(max(log(max(lz/max(zb,0.01),1.0))*zs,0.0)),31u),0u,lz<zb);
      let cl=clusterGrid[min(u32(uv.x*16.0),15u)+min(u32(uv.y*9.0),8u)*16u+cz*144u];
      let cn=min(cl.y,64u);
      for(var ci=0u;ci<cn;ci=ci+1u){
        let lIdx=clusterIndices[cl.x+ci];
        let lt=clusterLights[lIdx];if(lt.spotExtra.w<0.5){continue;}
        var L:vec3f;var at=lt.colorPower.w;
        if(lt.spotExtra.w>1.5){L=safeNormalize(-lt.dirCos.xyz,vec3f(0.0,1.0,0.0));}
        else{
          let dl=lt.posRange.xyz-wp;let d2=dot(dl,dl);let rn=max(lt.posRange.w,0.25);
          if(d2>=rn*rn){continue;}
          L=dl*inverseSqrt(max(d2,1e-4));
          let rr=d2/(rn*rn);let wn=max(1.0-rr*rr,0.0);
          at=(at*wn*wn)/(d2+max(lt.spotExtra.y*lt.spotExtra.y,0.08));
          if(lt.dirCos.w>-1.5){at*=smoothstep(lt.dirCos.w,max(lt.spotExtra.x,lt.dirCos.w+0.001),dot(-L,safeNormalize(lt.dirCos.xyz,vec3f(0.0,-1.0,0.0))));}
        }
        if(recSh){at*=evalLocalLightVis(i32(lIdx),wp,N);}
        if(at>1e-4){col+=evalStrandBsdf(L,V,T,sigA,bm,bn,tilt,ior)*(lt.colorPower.rgb*at);}
      }
    }
  }
  // Energy-conserving ambient IBL reflection + body scatter (modulated gently by root AO & DOM depth)
  let bodyCol=clamp(exp(-sigA*1.6),vec3f(0.01),vec3f(0.95));
  let R=reflect(-V,N);
  let envD=strandEnv(N,max(u_frame.hdriParams.z-1.0,2.0));
  let envS=strandEnv(R,bm*u_frame.hdriParams.z);
  let ambVis=mix(1.0,0.45+0.55*visDom,0.6)*mix(0.65,1.0,smoothstep(0.0,0.25,i.uvCov.y));
  col+=(envD*bodyCol*0.45+envS*0.08)*(u_frame.sunColorAmb.w*ambVis);
  return max(col,vec3f(0.0));
}
fn evalStrandOpaque(i:StrandVsOut)->vec4f{
  let tipStart=clamp(u_strand.extra.z,0.05,0.99);
  let soft=u_strand.flags.y!=0u;
  if(soft&&i.uvCov.y>=tipStart){discard;}
  let a=clamp(i.uvCov.z*u_strand.radii.y*i.pigMeta.y*2.0*max(1.0-abs(i.uvCov.x),0.0),0.0,1.0);
  let temporal=u_strand.extra.w>0.5||u_frame.postParams.y>0.001;
  let th=strandIgn(i.clip.xy,select(0u,u_frame.modeParams.w&255u,temporal),i.strandId);
  if(a<=0.002||a<th){discard;}
  return vec4f(shadeStrand(i),160.0);
}
fn evalStrandOpaqueA2c(i:StrandVsOut)->vec4f{
  let tipStart=clamp(u_strand.extra.z,0.05,0.99);
  if(u_strand.flags.y!=0u&&i.uvCov.y>=tipStart){discard;}
  let a=clamp(i.uvCov.z*u_strand.radii.y*i.pigMeta.y*2.0*max(1.0-abs(i.uvCov.x),0.0),0.0,1.0);
  if(a<=0.002){discard;}
  let temporal=u_strand.extra.w>0.5||u_frame.postParams.y>0.001;
  let d=(strandIgn(i.clip.xy,select(0u,u_frame.modeParams.w&255u,temporal),i.strandId)-0.5)*0.25;
  return vec4f(shadeStrand(i),clamp(a+d,0.0,1.0));
}
struct StrandGbufOut{@location(0)c:vec4f,@location(2)gb1:vec4f};
@fragment fn fs_strand_opaque(i:StrandVsOut)->@location(0)vec4f{return evalStrandOpaque(i);}
@fragment fn fs_strand_opaque_gbuf(i:StrandVsOut)->StrandGbufOut{return StrandGbufOut(evalStrandOpaque(i),vec4f(0.0));}
@fragment fn fs_strand_opaque_a2c(i:StrandVsOut)->@location(0)vec4f{return evalStrandOpaqueA2c(i);}
@fragment fn fs_strand_opaque_a2c_gbuf(i:StrandVsOut)->StrandGbufOut{return StrandGbufOut(evalStrandOpaqueA2c(i),vec4f(0.0));}
@fragment fn fs_strand_blend(i:StrandVsOut)->@location(0)vec4f{
  let tipStart=clamp(u_strand.extra.z,0.05,0.99);
  if(u_strand.flags.y!=0u&&i.uvCov.y>=tipStart){discard;}
  let a=clamp(i.uvCov.z*u_strand.radii.y*i.pigMeta.y*2.0*max(1.0-abs(i.uvCov.x),0.0),0.0,1.0);
  if(a<=0.002){discard;}
  return vec4f(shadeStrand(i),a);
}
struct WboitOut{@location(0)accum:vec4f,@location(1)reveal:vec4f};
@fragment fn fs_strand_wboit(i:StrandVsOut)->WboitOut{
  let tipStart=clamp(u_strand.extra.z,0.05,0.99);
  if(i.uvCov.y<tipStart){discard;}
  let tipFade=1.0-smoothstep(tipStart,1.0,i.uvCov.y);
  let edgeFade=1.0-smoothstep(0.55,1.0,abs(i.uvCov.x));
  let a=clamp(i.uvCov.z*u_strand.radii.y*i.pigMeta.y*tipFade*edgeFade,0.0,1.0);
  if(a<=0.002){discard;}
  let col=shadeStrand(i);
  let lz=rzLin(i.clip.z,u_frame.camRightNear.w,u_frame.camUpFar.w);
  let w=clamp(pow(a,1.2)*max(1e-2,min(512.0,0.03/(1e-5+pow(lz/200.0,4.0)))),1e-2,512.0);
  return WboitOut(vec4f(col*a,a)*w,vec4f(a));
}`;

export const STRAND_DOM_DEPTH_WGSL = `${STRAND_UNIFORM_STRUCT}
struct DomUniforms{viewProj:mat4x4f,layerDepths:vec4f,params:vec4f};
@group(0)@binding(0)var<uniform>u_strand:StrandUniforms;
@group(0)@binding(1)var<storage,read>curPts:array<f32>;
@group(0)@binding(2)var<storage,read>segments:array<vec4u>;
@group(0)@binding(3)var<uniform>u_dom:DomUniforms;
${READ_CUR_CV}
struct DomVsOut{@builtin(position)clip:vec4f,@location(0)cov:f32};
fn safeN(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-30);}
@vertex fn vs_dom(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->DomVsOut{
  let seg=segments[ii];
  let st=u_strand.flags.x;let defR=u_strand.radii.x;
  let c0=readCurCv(seg.x,st,defR);let c1=readCurCv(seg.y,st,defR);
  let w0=(u_strand.rootMat*vec4f(c0.xyz,1.0)).xyz;
  let w1=(u_strand.rootMat*vec4f(c1.xyz,1.0)).xyz;
  let T=safeN(w1-w0,vec3f(0.0,1.0,0.0));
  let endB=vi==1u||vi==2u||vi==4u;
  let sideS=select(-1.0,1.0,vi==2u||vi==4u||vi==5u);
  let wp=select(w0,w1,endB);let r=select(c0.w,c1.w,endB);
  let lDir=safeN(vec3f(u_dom.viewProj[0].z,u_dom.viewProj[1].z,u_dom.viewProj[2].z),vec3f(0.0,1.0,0.0));
  let side=safeN(cross(lDir,T),safeN(cross(vec3f(0.0,1.0,0.0),T),vec3f(1.0,0.0,0.0)));
  let cMid=u_dom.viewProj*vec4f(wp,1.0);
  let cEdg=u_dom.viewProj*vec4f(wp+side*r,1.0);
  let domSz=max(1.0/max(u_dom.params.z,1e-5),64.0);
  let nMid=cMid.xy/max(abs(cMid.w),1e-5);
  let nEdg=cEdg.xy/max(abs(cEdg.w),1e-5);
  let trueTx=length((nEdg-nMid)*domSz);
  let clampTx=max(trueTx,1.25);
  let effR=r*(clampTx/max(trueTx,1e-4));
  let cov=clamp(trueTx/clampTx,0.002,1.0);
  let wpExp=wp+side*(sideS*effR);
  let cExp=u_dom.viewProj*vec4f(wpExp,1.0);
  let clipDom=select(cExp,vec4f((cExp.xy/cExp.w)*cMid.w,cMid.z,cMid.w),cMid.w>1e-5&&cExp.w>1e-5);
  return DomVsOut(clipDom,cov);
}
@fragment fn fs_dom_depth(i:DomVsOut)->@location(0)f32{return i.clip.z;}`;

export const STRAND_DOM_OPACITY_WGSL = `${STRAND_DOM_DEPTH_WGSL}
@group(0)@binding(4)var domDepthTex:texture_2d_array<f32>;
@fragment fn fs_dom_opacity(i:DomVsOut)->@location(0)vec4f{
  let dims=vec2i(textureDimensions(domDepthTex));
  let px=clamp(vec2i(i.clip.xy),vec2i(0),max(dims-vec2i(1),vec2i(0)));
  let ly=clamp(i32(round(u_dom.params.w)),0,3);
  let z0=textureLoad(domDepthTex,px,ly,0).r;
  let dz=max(i.clip.z-z0,0.0);
  let ld=u_dom.layerDepths;
  let tau=i.cov*u_strand.radii.y*u_strand.radii.w;
  var slabs=vec4f(0.0);
  if(dz<=ld.x){slabs.x=tau;}
  else if(dz<=ld.y){slabs.y=tau;}
  else if(dz<=ld.z){slabs.z=tau;}
  else{slabs.w=tau;}
  return slabs;
}`;

export const STRAND_MOTION_WGSL = `${COMMON_WGSL}
@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;
${STRAND_UNIFORM_STRUCT}
@group(1)@binding(0)var<uniform>u_strand:StrandUniforms;
@group(1)@binding(1)var<storage,read>curPts:array<f32>;
@group(1)@binding(2)var<storage,read>prevPts:array<f32>;
@group(1)@binding(3)var<storage,read>segments:array<vec4u>;
${READ_CUR_CV}
fn readPrevCv(idx:u32,stride:u32,defR:f32)->vec4f{
  let b=idx*stride;
  let p=vec3f(prevPts[b],prevPts[b+1u],prevPts[b+2u]);
  let r=select(defR,prevPts[b+3u],stride>=4u);
  return vec4f(p,max(r,1e-5));
}
struct StrandMvOut{@builtin(position)clip:vec4f,@location(0)curClip:vec4f,@location(1)prevClip:vec4f};
@vertex fn vs_strand_motion(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->StrandMvOut{
  let seg=segments[ii];
  let st=u_strand.flags.x;let defR=u_strand.radii.x;
  let c0=readCurCv(seg.x,st,defR);let c1=readCurCv(seg.y,st,defR);
  let p0=readPrevCv(seg.x,st,defR);let p1=readPrevCv(seg.y,st,defR);
  let w0=(u_strand.rootMat*vec4f(c0.xyz,1.0)).xyz;
  let w1=(u_strand.rootMat*vec4f(c1.xyz,1.0)).xyz;
  let pw0=(u_strand.prevRootMat*vec4f(p0.xyz,1.0)).xyz;
  let pw1=(u_strand.prevRootMat*vec4f(p1.xyz,1.0)).xyz;
  let T=safeNormalize(w1-w0,vec3f(0.0,1.0,0.0));
  let endB=vi==1u||vi==2u||vi==4u;
  let sideS=select(-1.0,1.0,vi==2u||vi==4u||vi==5u);
  let wp=select(w0,w1,endB);let pwp=select(pw0,pw1,endB);
  let r=select(c0.w,c1.w,endB);
  let V=safeNormalize(u_frame.camPosTime.xyz-wp,vec3f(0.0,0.0,1.0));
  let side=safeNormalize(cross(V,T),safeNormalize(cross(vec3f(0.0,1.0,0.0),T),vec3f(1.0,0.0,0.0)));
  let cMid=u_frame.viewProj*vec4f(wp,1.0);
  let cEdg=u_frame.viewProj*vec4f(wp+side*r,1.0);
  let trueW=length(((cEdg.xy/max(abs(cEdg.w),1e-5))-(cMid.xy/max(abs(cMid.w),1e-5)))*u_frame.viewport.xy);
  let clampW=max(trueW,max(u_strand.radii.z,2.0));
  let effR=r*(clampW/max(trueW,1e-4));
  let off=side*(sideS*effR);
  let cExp=u_frame.viewProj*vec4f(wp+off,1.0);
  let cc=select(cExp,vec4f((cExp.xy/cExp.w)*cMid.w,cMid.z,cMid.w),cMid.w>1e-5&&cExp.w>1e-5);
  let pMid=u_frame.prevViewProj*vec4f(pwp,1.0);
  let pExp=u_frame.prevViewProj*vec4f(pwp+off,1.0);
  let pc=select(pExp,vec4f((pExp.xy/pExp.w)*pMid.w,pMid.z,pMid.w),pMid.w>1e-5&&pExp.w>1e-5);
  return StrandMvOut(cc,cc,pc);
}
@fragment fn fs_strand_motion(i:StrandMvOut)->@location(0)vec2f{
  let cNdc=i.curClip.xy/max(abs(i.curClip.w),1e-6)*sign(i.curClip.w)-u_strand.extra.xy;
  let pNdc=i.prevClip.xy/max(abs(i.prevClip.w),1e-6)*sign(i.prevClip.w);
  let cUv=vec2f(cNdc.x*0.5+0.5,0.5-cNdc.y*0.5);
  let pUv=vec2f(pNdc.x*0.5+0.5,0.5-pNdc.y*0.5);
  return pUv-cUv;
}`;

// ============================================================================
// Geometry Packing & Bounds Helpers
// ============================================================================

function packCurveOffsets(desc, totalCvs) {
  const raw = desc.curveOffsets ?? desc.strandOffsets;
  if (raw && raw.length >= 2) {
    return raw instanceof Uint32Array ? raw : Uint32Array.from(raw);
  }
  const pps = Math.max(2, (desc.pointsPerStrand | 0) || totalCvs);
  const count = Math.max(1, Math.floor(totalCvs / pps));
  const out = new Uint32Array(count + 1);
  for (let i = 0; i <= count; i++) out[i] = Math.min(totalCvs, i * pps);
  return out;
}

function buildSegments(offsets) {
  let segCount = 0;
  const strandCount = Math.max(0, offsets.length - 1);
  for (let s = 0; s < strandCount; s++) {
    const len = (offsets[s + 1] | 0) - (offsets[s] | 0);
    if (len >= 2) segCount += len - 1;
  }
  const segs = new Uint32Array(Math.max(1, segCount) * 4);
  let at = 0;
  for (let s = 0; s < strandCount; s++) {
    const a = offsets[s] | 0, b = offsets[s + 1] | 0, len = b - a;
    if (len < 2) continue;
    const inv = 1 / (len - 1);
    for (let k = 0; k < len - 1; k++) {
      const v0 = Math.round(clamp(k * inv, 0, 1) * 65535) & 0xffff;
      const v1 = Math.round(clamp((k + 1) * inv, 0, 1) * 65535) & 0xffff;
      segs[at++] = a + k;
      segs[at++] = a + k + 1;
      segs[at++] = (v0 | (v1 << 16)) >>> 0;
      segs[at++] = s & 0x00ffffff;
    }
  }
  return { segs, segCount, strandCount };
}

function packCvArray(positions, radii, offsets, defaultRadius, rootRadius, tipRadius) {
  const totalCvs = Math.floor((positions?.length ?? 0) / 3);
  const out = new Float32Array(Math.max(1, totalCvs) * 4);
  let lo0 = Infinity, lo1 = Infinity, lo2 = Infinity, hi0 = -Infinity, hi1 = -Infinity, hi2 = -Infinity;
  const hasArrR = radii && typeof radii !== 'number' && radii.length > 0;
  const scalarR = typeof radii === 'number' ? radii : defaultRadius;
  const hasTaper = !hasArrR && (rootRadius != null || tipRadius != null);
  const r0 = rootRadius ?? scalarR, r1 = tipRadius ?? scalarR * 0.25;
  const vParam = hasTaper ? new Float32Array(totalCvs) : null;
  if (hasTaper && offsets) {
    for (let s = 0; s < offsets.length - 1; s++) {
      const a = offsets[s] | 0, b = offsets[s + 1] | 0, len = b - a;
      if (len < 2) continue;
      const inv = 1 / (len - 1);
      for (let k = 0; k < len; k++) vParam[a + k] = k * inv;
    }
  }
  for (let i = 0; i < totalCvs; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    const r = hasArrR ? (radii[i] ?? scalarR) : hasTaper ? (r0 + (r1 - r0) * vParam[i]) : scalarR;
    out[i * 4] = x; out[i * 4 + 1] = y; out[i * 4 + 2] = z; out[i * 4 + 3] = Math.max(r, 1e-5);
    if (x < lo0) lo0 = x; if (x > hi0) hi0 = x;
    if (y < lo1) lo1 = y; if (y > hi1) hi1 = y;
    if (z < lo2) lo2 = z; if (z > hi2) hi2 = z;
  }
  const cx = lo0 <= hi0 ? (lo0 + hi0) * 0.5 : 0;
  const cy = lo1 <= hi1 ? (lo1 + hi1) * 0.5 : 0;
  const cz = lo2 <= hi2 ? (lo2 + hi2) * 0.5 : 0;
  const rad = lo0 <= hi0 ? Math.max(0.05, Math.hypot(hi0 - lo0, hi1 - lo1, hi2 - lo2) * 0.5) : 1.0;
  return { data: out, totalCvs, bounds: { center: [cx, cy, cz], radius: rad } };
}

function packPigmentData(e, strandCount, totalCvs) {
  const hasSMel = Boolean(e.strandMelanin?.length);
  const hasSRed = Boolean(e.strandRedness?.length);
  const hasSSeed = Boolean(e.strandSeed?.length);
  const hasCvCol = Boolean(e.cvColors?.length >= Math.max(1, totalCvs) * 3);
  const hasCvMel = Boolean(e.cvMelanin?.length);
  if (!hasSMel && !hasSRed && !hasSSeed && !hasCvCol && !hasCvMel) {
    return { flags: 0, strandLen: 0, cvColOff: 0, cvMelOff: 0, data: null };
  }
  const hasCvAlpha = hasCvCol && e.cvColors.length >= totalCvs * 4;
  const flags = (hasSMel ? 1 : 0) | (hasSRed ? 2 : 0) | (hasSSeed ? 4 : 0) | (hasCvCol ? 8 : 0) | (hasCvMel ? 16 : 0) | (hasCvAlpha ? 32 : 0);
  const strandLen = (flags & 7) !== 0 ? Math.max(1, strandCount) : 0;
  const cvColOff = strandLen;
  const cvColLen = hasCvCol ? Math.max(1, totalCvs) : 0;
  const cvMelOff = cvColOff + cvColLen;
  const cvMelVecs = hasCvMel ? Math.max(1, Math.ceil(totalCvs / 4)) : 0;
  const totalVecs = Math.max(1, cvMelOff + cvMelVecs);
  const ab = new ArrayBuffer(totalVecs * 16);
  const f32 = new Float32Array(ab);
  const u32 = new Uint32Array(ab);
  const defRed = clamp(Number(e.melaninRedness ?? 0.35), 0, 1);
  if (strandLen > 0) {
    const isU32Seed = e.strandSeed instanceof Uint32Array || e.strandSeed instanceof Int32Array || e.strandSeed instanceof Uint16Array;
    for (let s = 0; s < strandCount; s++) {
      const o = s * 4;
      f32[o] = hasSMel ? clamp(Number(e.strandMelanin[s] ?? 0.5) || 0, 0, 1) : -1;
      f32[o + 1] = hasSRed ? clamp(Number(e.strandRedness[s] ?? defRed) || 0, 0, 1) : defRed;
      if (hasSSeed) {
        const raw = Number(e.strandSeed[s] ?? s) || 0;
        const asInt = isU32Seed || raw > 1.0001 || raw < 0;
        const seedU = asInt ? (Math.floor(Math.abs(raw)) >>> 0) : (Math.round(clamp(raw, 0, 1) * 16777215) >>> 0);
        f32[o + 2] = asInt ? ((seedU & 1023) / 1023) : clamp(raw, 0, 1);
        u32[o + 3] = seedU;
      } else {
        f32[o + 2] = 0;
        u32[o + 3] = s + 1;
      }
    }
  }
  if (hasCvCol) {
    const ch = hasCvAlpha ? 4 : 3;
    const src = e.cvColors;
    for (let i = 0; i < totalCvs; i++) {
      const o = (cvColOff + i) * 4, k = i * ch;
      f32[o] = Math.max(0, Number(src[k]) || 0);
      f32[o + 1] = Math.max(0, Number(src[k + 1]) || 0);
      f32[o + 2] = Math.max(0, Number(src[k + 2]) || 0);
      f32[o + 3] = hasCvAlpha ? clamp(Number(src[k + 3] ?? 1), 0, 1) : 1;
    }
  }
  if (hasCvMel) {
    const src = e.cvMelanin;
    for (let i = 0; i < totalCvs; i++) {
      f32[cvMelOff * 4 + i] = clamp(Number(src[i] ?? 0.5) || 0, 0, 1);
    }
  }
  return { flags, strandLen, cvColOff, cvMelOff, data: f32 };
}

function sbNorm3(x, y, z, fx, fy, fz) {
  const l2 = x * x + y * y + z * z;
  if (l2 > 1e-24) { const inv = 1 / Math.sqrt(l2); return [x * inv, y * inv, z * inv]; }
  return [fx, fy, fz];
}

function evalTriFrameCpu(p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z, w0, w1, w2, fbN = null, fbT = null) {
  const rx = p0x * w0 + p1x * w1 + p2x * w2;
  const ry = p0y * w0 + p1y * w1 + p2y * w2;
  const rz = p0z * w0 + p1z * w1 + p2z * w2;
  const e1x = p1x - p0x, e1y = p1y - p0y, e1z = p1z - p0z;
  const e2x = p2x - p0x, e2y = p2y - p0y, e2z = p2z - p0z;
  const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
  const [nx, ny, nz] = sbNorm3(cx, cy, cz, fbN?.[0] ?? 0, fbN?.[1] ?? 1, fbN?.[2] ?? 0);
  const ux = Math.abs(ny) > 0.94 ? 1 : 0, uy = Math.abs(ny) > 0.94 ? 0 : 1, uz = 0;
  const ftx = uy * nz - uz * ny, fty = uz * nx - ux * nz, ftz = ux * ny - uy * nx;
  const [ft0, ft1, ft2] = sbNorm3(ftx, fty, ftz, fbT?.[0] ?? 1, fbT?.[1] ?? 0, fbT?.[2] ?? 0);
  const d = e1x * nx + e1y * ny + e1z * nz;
  const [tx, ty, tz] = sbNorm3(e1x - nx * d, e1y - ny * d, e1z - nz * d, ft0, ft1, ft2);
  const bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx;
  return { root: [rx, ry, rz], T: [tx, ty, tz], B: [bx, by, bz], N: [nx, ny, nz] };
}

/** Build rest-pose surface-binding GPU tables (`bindRoots` + root-local `restCvs`) once per bound strand set (GE-131). */
export function buildSurfaceBindingData(binding, restCvData, offsets, targetMesh = null) {
  const strandCount = Math.max(0, (offsets?.length ?? 1) - 1);
  const totalCvs = Math.floor((restCvData?.length ?? 0) / 4);
  if (!binding || strandCount <= 0 || totalCvs <= 0) return null;
  const pos = binding.restPositions ?? targetMesh?.source?.positions ?? targetMesh?.positions;
  if (!pos || pos.length < 9) return null;
  const idx = targetMesh?.source?.indices ?? targetMesh?.indices ?? null;
  const vCount = Math.floor(pos.length / 3);
  const triCount = idx ? Math.floor(idx.length / 3) : Math.floor(vCount / 3);
  if (triCount <= 0) return null;
  const tris = binding.triangleIndices ?? [];
  const barys = binding.barycentrics ?? [];
  const bary3 = barys.length >= strandCount * 3;
  const restN = binding.restNormals ?? targetMesh?.source?.normals ?? null;
  const restT = binding.restTangents ?? targetMesh?.source?.tangents ?? null;

  const rootsAb = new ArrayBuffer(Math.max(1, strandCount) * 32);
  const rootsU = new Uint32Array(rootsAb);
  const rootsF = new Float32Array(rootsAb);
  const cvsAb = new ArrayBuffer(Math.max(1, totalCvs) * 32);
  const cvsF = new Float32Array(cvsAb);
  const cvsU = new Uint32Array(cvsAb);

  for (let s = 0; s < strandCount; s++) {
    const tIdx = clamp((tris[s] ?? 0) | 0, 0, triCount - 1);
    const v0 = clamp((idx ? idx[tIdx * 3] : tIdx * 3) | 0, 0, vCount - 1);
    const v1 = clamp((idx ? idx[tIdx * 3 + 1] : tIdx * 3 + 1) | 0, 0, vCount - 1);
    const v2 = clamp((idx ? idx[tIdx * 3 + 2] : tIdx * 3 + 2) | 0, 0, vCount - 1);
    let w0, w1, w2;
    if (bary3) {
      w0 = Number(barys[s * 3] ?? 1); w1 = Number(barys[s * 3 + 1] ?? 0); w2 = Number(barys[s * 3 + 2] ?? 0);
      const sum = w0 + w1 + w2;
      if (Math.abs(sum) > 1e-6) { w0 /= sum; w1 /= sum; w2 /= sum; } else { w0 = 1; w1 = 0; w2 = 0; }
    } else {
      const u = Number(barys[s * 2] ?? 0), v = Number(barys[s * 2 + 1] ?? 0);
      w0 = 1 - u - v; w1 = u; w2 = v;
    }
    const ro = s * 8;
    rootsU[ro] = v0; rootsU[ro + 1] = v1; rootsU[ro + 2] = v2; rootsU[ro + 3] = 0;
    rootsF[ro + 4] = w0; rootsF[ro + 5] = w1; rootsF[ro + 6] = w2; rootsF[ro + 7] = 0;

    const fbN = restN?.length >= (v0 + 1) * 3 ? [restN[v0 * 3], restN[v0 * 3 + 1], restN[v0 * 3 + 2]] : null;
    const fbT = restT?.length >= (v0 + 1) * 4 ? [restT[v0 * 4], restT[v0 * 4 + 1], restT[v0 * 4 + 2]] : null;
    const fr = evalTriFrameCpu(
      pos[v0 * 3], pos[v0 * 3 + 1], pos[v0 * 3 + 2],
      pos[v1 * 3], pos[v1 * 3 + 1], pos[v1 * 3 + 2],
      pos[v2 * 3], pos[v2 * 3 + 1], pos[v2 * 3 + 2],
      w0, w1, w2, fbN, fbT,
    );
    const a = offsets[s] | 0, b = Math.min(totalCvs, offsets[s + 1] | 0);
    for (let ci = a; ci < b; ci++) {
      const dx = restCvData[ci * 4] - fr.root[0];
      const dy = restCvData[ci * 4 + 1] - fr.root[1];
      const dz = restCvData[ci * 4 + 2] - fr.root[2];
      const co = ci * 8;
      cvsF[co] = dx * fr.T[0] + dy * fr.T[1] + dz * fr.T[2];
      cvsF[co + 1] = dx * fr.B[0] + dy * fr.B[1] + dz * fr.B[2];
      cvsF[co + 2] = dx * fr.N[0] + dy * fr.N[1] + dz * fr.N[2];
      cvsF[co + 3] = restCvData[ci * 4 + 3];
      cvsU[co + 4] = s; cvsU[co + 5] = cvsU[co + 6] = cvsU[co + 7] = 0;
    }
  }
  return { rootsAb, cvsAb, strandCount, totalCvs };
}

function mulMat4(a, b, out) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    out[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function buildDomViewProj(center, radius, sunDir, out) {
  const sl = Math.hypot(sunDir[0], sunDir[1], sunDir[2]) || 1;
  const sx = sunDir[0] / sl, sy = sunDir[1] / sl, sz = sunDir[2] / sl;
  const padR = Math.max(radius * 1.15, 0.15);
  const back = padR * 2.5;
  const eye = [center[0] + sx * back, center[1] + sy * back, center[2] + sz * back];
  const up = Math.abs(sy) > 0.96 ? [1, 0, 0] : [0, 1, 0];
  const v = new Float32Array(16), p = new Float32Array(16);
  mat4.lookAt(eye, center, up, v);
  mat4.ortho01(-padR, padR, -padR, padR, 0.05, back * 2.5, p);
  mulMat4(p, v, out);
  return { dRatio: clamp((padR * 2.0) / Math.max(back * 2.5 - 0.05, 0.1), 0.05, 0.9) };
}

function buildDomPerspViewProj(center, radius, lightPos, spotDir, outerCone, out) {
  const dx = center[0] - lightPos[0], dy = center[1] - lightPos[1], dz = center[2] - lightPos[2];
  const dist = Math.hypot(dx, dy, dz);
  const padR = Math.max(radius * 1.15, 0.15);
  if (dist <= padR * 0.35) {
    const fallbackDir = spotDir ? [-spotDir[0], -spotDir[1], -spotDir[2]] : [0, 1, 0];
    return buildDomViewProj(center, radius, fallbackDir, out);
  }
  const lx = dx / dist, ly = dy / dist, lz = dz / dist;
  const halfAngle = Math.asin(clamp(padR / Math.max(dist, padR * 1.04), 0.03, 0.96));
  if (spotDir && outerCone != null) {
    const sl = Math.hypot(spotDir[0], spotDir[1], spotDir[2]) || 1;
    const cosAng = (lx * spotDir[0] + ly * spotDir[1] + lz * spotDir[2]) / sl;
    if (cosAng < Math.cos(Math.min(Math.PI, outerCone + halfAngle + 0.05))) return null;
  }
  const fovY = clamp(halfAngle * 2.0, 0.12, 2.85);
  const near = Math.max(0.05, dist - padR * 1.15);
  const far = Math.max(near + Math.max(padR * 2.5, 0.5), dist + padR * 1.35);
  const up = Math.abs(ly) > 0.96 ? [1, 0, 0] : [0, 1, 0];
  const v = new Float32Array(16), p = new Float32Array(16);
  mat4.lookAt(lightPos, center, up, v);
  const f = 1 / Math.tan(fovY * 0.5), nf = 1 / (near - far);
  p[0] = p[5] = f; p[10] = far * nf; p[11] = -1; p[14] = near * far * nf;
  mulMat4(p, v, out);
  const zNdc = (d) => (far / (far - near)) * (1 - near / Math.max(d, near));
  const d0 = zNdc(Math.max(near + 1e-3, dist - radius));
  const d1 = zNdc(Math.min(far - 1e-3, dist + radius));
  return { dRatio: clamp(d1 - d0, 0.04, 0.95) };
}

// ============================================================================
// StrandSystem: Lazy WebGPU 1.0 Curve-Expanded Strands + 4-Layer DOM Manager
// ============================================================================

export class StrandSystem {
  constructor(device, layouts, opts = {}) {
    this.device = device;
    this.layouts = layouts;
    this.domSize = clamp((opts.domSize | 0) || 512, 128, 1024);
    this.disposed = false;
    this.entries = new Map();
    this._retired = [];
    this._mainPipes = new Map();
    this._wboitPipes = new Map();
    this._motionPipes = new Map();
    this._domMat = new Float32Array(16);
    this._asideMat = new Float32Array(16);
    this._syncedEnc = null;
    this._domAtlasAb = new ArrayBuffer(DOM_UNIFORM_BYTES);
    this._domAtlasF = new Float32Array(this._domAtlasAb);
    this._domUniF = this._domAtlasF;
    this._domAtlasI = new Int32Array(this._domAtlasAb);
    this._domPassAb = new ArrayBuffer(MAX_DOM_LIGHTS * DOM_PASS_STRIDE);
    this._domPassF = new Float32Array(this._domPassAb);
    this._domDirty = true;
    this._domActive = false;
    this._domVersion = 1;
    this.activeDomLights = [];
    this.domLayerCount = 0;
    this.domDraws = 0;
    this.opaqueDraws = 0;
    this.wboitDraws = 0;
    this.motionDraws = 0;
    this.surfaceBindDispatches = 0;
    this._bindBgl = null;
    this._bindPipe = null;
    this._dummyPigmentBuf = device.createBuffer({ label: 'strand-pigment-dummy', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this._dummyPigmentBuf, 0, new Float32Array([0, 0, 0, 0]));

    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, VF = V | F;
    this.domSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.domUniBuf = device.createBuffer({ label: 'strand-dom-uni', size: DOM_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.domPassUniBuf = device.createBuffer({ label: 'strand-dom-pass-uni', size: MAX_DOM_LIGHTS * DOM_PASS_STRIDE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    const RT_TEX = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    this.domDepthTex = device.createTexture({ label: 'strand-dom-depth', size: [this.domSize, this.domSize, MAX_DOM_LIGHTS], format: 'r32float', usage: RT_TEX });
    this.domDepthView = this.domDepthTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: MAX_DOM_LIGHTS });
    this.domDepthLayerViews = Array.from({ length: MAX_DOM_LIGHTS }, (_, k) => this.domDepthTex.createView({ dimension: '2d', baseArrayLayer: k, arrayLayerCount: 1 }));
    this.domZTex = device.createTexture({ label: 'strand-dom-z', size: [this.domSize, this.domSize, 1], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.domZView = this.domZTex.createView();
    this.domOpacityTex = device.createTexture({ label: 'strand-dom-opacity', size: [this.domSize, this.domSize, MAX_DOM_LIGHTS], format: 'rgba16float', usage: RT_TEX });
    this.domOpacityView = this.domOpacityTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: MAX_DOM_LIGHTS });
    this.domOpacityLayerViews = Array.from({ length: MAX_DOM_LIGHTS }, (_, k) => this.domOpacityTex.createView({ dimension: '2d', baseArrayLayer: k, arrayLayerCount: 1 }));

    this.g1MainBgl = device.createBindGroupLayout({
      label: 'strand-main-g1-bgl',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: F, buffer: { type: 'uniform' } },
        { binding: 4, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 5, visibility: F, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
        { binding: 6, visibility: F, sampler: { type: 'filtering' } },
        { binding: 7, visibility: V, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.domDepthBgl = device.createBindGroupLayout({
      label: 'strand-dom-depth-bgl',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: V, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    });
    this.domOpBgl = device.createBindGroupLayout({
      label: 'strand-dom-op-bgl',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: VF, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 4, visibility: F, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
      ],
    });
    this.motionG1Bgl = device.createBindGroupLayout({
      label: 'strand-motion-g1-bgl',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: V, buffer: { type: 'read-only-storage' } },
      ],
    });

    this._mainMod = device.createShaderModule({ label: 'strand-main-wgsl', code: STRAND_MAIN_WGSL });
    this._domDepthMod = device.createShaderModule({ label: 'strand-dom-depth-wgsl', code: STRAND_DOM_DEPTH_WGSL });
    this._domOpMod = device.createShaderModule({ label: 'strand-dom-op-wgsl', code: STRAND_DOM_OPACITY_WGSL });
    this._motionMod = device.createShaderModule({ label: 'strand-motion-wgsl', code: STRAND_MOTION_WGSL });

    this._mainPl = device.createPipelineLayout({ bindGroupLayouts: [layouts.mainScene, this.g1MainBgl] });
    this._motionPl = device.createPipelineLayout({ bindGroupLayouts: [layouts.frameOnly, this.motionG1Bgl] });
    this._domDepthPipe = device.createRenderPipeline({
      label: 'strand-dom-depth-pipe',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.domDepthBgl] }),
      vertex: { module: this._domDepthMod, entryPoint: 'vs_dom' },
      fragment: { module: this._domDepthMod, entryPoint: 'fs_dom_depth', targets: [{ format: 'r32float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    const addB = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
    this._domOpPipe = device.createRenderPipeline({
      label: 'strand-dom-opacity-pipe',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.domOpBgl] }),
      vertex: { module: this._domOpMod, entryPoint: 'vs_dom' },
      fragment: { module: this._domOpMod, entryPoint: 'fs_dom_opacity', targets: [{ format: 'rgba16float', blend: addB }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
  }

  get count() { return this.entries.size; }
  get hasActive() {
    for (const e of this.entries.values()) if (e.visible && e.segCount > 0) return true;
    return false;
  }
  get hasSoftTips() {
    for (const e of this.entries.values()) if (e.visible && e.softTips && e.segCount > 0) return true;
    return false;
  }
  get hasDomCasters() {
    for (const e of this.entries.values()) if (e.visible && e.castShadow && e.segCount > 0) return true;
    return false;
  }

  /** Return `@group(3)` bindings 4..7 for the generic per-light sun visibility hook. */
  getDomEntries() {
    if (this.disposed || !this.domUniBuf || !this.domOpacityView || !this.domDepthView) return null;
    return [
      { binding: 4, resource: { buffer: this.domUniBuf } },
      { binding: 5, resource: this.domOpacityView },
      { binding: 6, resource: this.domDepthView },
      { binding: 7, resource: this.domSampler },
    ];
  }

  _retire(buf) {
    if (!buf) return;
    this._retired.push(buf);
    queueMicrotask(() => {
      const drop = () => {
        const i = this._retired.indexOf(buf);
        if (i >= 0) this._retired.splice(i, 1);
        try { buf.destroy(); } catch { /* gone */ }
      };
      const done = this.device?.queue?.onSubmittedWorkDone?.();
      if (done && typeof done.then === 'function') done.then(drop, drop);
      else drop();
    });
  }

  _getMainPipe(msaa, depthFormat, temporal = false, gbuf = false) {
    const mode = msaa > 1 ? 'a2c' : (temporal ? 'taa' : 'blend');
    const k = `${msaa}:${depthFormat}:${mode}:${gbuf ? 1 : 0}`;
    let p = this._mainPipes.get(k);
    if (!p) {
      const isBlend = mode === 'blend';
      const clearGb = Boolean(gbuf && !isBlend);
      const ep = mode === 'a2c'
        ? (clearGb ? 'fs_strand_opaque_a2c_gbuf' : 'fs_strand_opaque_a2c')
        : (isBlend ? 'fs_strand_blend' : (clearGb ? 'fs_strand_opaque_gbuf' : 'fs_strand_opaque'));
      const target = isBlend
        ? {
          format: 'rgba16float',
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        }
        : (clearGb && mode === 'a2c')
          ? {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'one', dstFactor: 'zero', operation: 'add' },
              alpha: { srcFactor: 'zero', dstFactor: 'zero', operation: 'add' },
            },
          }
          : { format: 'rgba16float' };
      const targets = gbuf
        ? [target, { format: 'rgba8unorm', writeMask: 0 }, clearGb ? { format: 'rgb10a2unorm' } : { format: 'rgb10a2unorm', writeMask: 0 }]
        : [target];
      p = this.device.createRenderPipeline({
        label: `strand-opaque-${k}`,
        layout: this._mainPl,
        vertex: { module: this._mainMod, entryPoint: 'vs_strand' },
        fragment: { module: this._mainMod, entryPoint: ep, targets },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: depthFormat, depthWriteEnabled: !isBlend, depthCompare: 'greater-equal' },
        multisample: mode === 'a2c' ? { count: msaa, alphaToCoverageEnabled: true } : { count: msaa },
      });
      this._mainPipes.set(k, p);
    }
    return p;
  }

  _getWboitPipe(depthFormat) {
    let p = this._wboitPipes.get(depthFormat);
    if (!p) {
      const addB = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
      const revB = { color: { srcFactor: 'zero', dstFactor: 'one-minus-src', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' } };
      p = this.device.createRenderPipeline({
        label: `strand-wboit-${depthFormat}`,
        layout: this._mainPl,
        vertex: { module: this._mainMod, entryPoint: 'vs_strand' },
        fragment: { module: this._mainMod, entryPoint: 'fs_strand_wboit', targets: [{ format: 'rgba16float', blend: addB }, { format: 'r8unorm', blend: revB }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'greater-equal' },
      });
      this._wboitPipes.set(depthFormat, p);
    }
    return p;
  }

  _getMotionPipe(depthFormat) {
    let p = this._motionPipes.get(depthFormat);
    if (!p) {
      p = this.device.createRenderPipeline({
        label: `strand-motion-${depthFormat}`,
        layout: this._motionPl,
        vertex: { module: this._motionMod, entryPoint: 'vs_strand_motion' },
        fragment: { module: this._motionMod, entryPoint: 'fs_strand_motion', targets: [{ format: 'rg16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'greater-equal' },
      });
      this._motionPipes.set(depthFormat, p);
    }
    return p;
  }

  _rebuildEntryBindGroups(e) {
    const cur = e.externalCurBuf ?? e.curBuf;
    const prev = e.externalPrevBuf ?? e.externalCurBuf ?? e.prevBuf ?? cur;
    if (!cur || !e.segBuf || !e.uniBuf) return;
    e.mainBg = this.device.createBindGroup({
      label: `strand-main-bg:${e.id}`,
      layout: this.g1MainBgl,
      entries: [
        { binding: 0, resource: { buffer: e.uniBuf } },
        { binding: 1, resource: { buffer: cur } },
        { binding: 2, resource: { buffer: e.segBuf } },
        { binding: 3, resource: { buffer: this.domUniBuf } },
        { binding: 4, resource: this.domOpacityView },
        { binding: 5, resource: this.domDepthView },
        { binding: 6, resource: this.domSampler },
        { binding: 7, resource: { buffer: e.pigmentBuf ?? this._dummyPigmentBuf } },
      ],
    });
    e.domDepthBg = this.device.createBindGroup({
      label: `strand-dom-depth-bg:${e.id}`,
      layout: this.domDepthBgl,
      entries: [
        { binding: 0, resource: { buffer: e.uniBuf } },
        { binding: 1, resource: { buffer: cur } },
        { binding: 2, resource: { buffer: e.segBuf } },
        { binding: 3, resource: { buffer: this.domPassUniBuf, offset: 0, size: DOM_SLOT_BYTES } },
      ],
    });
    e.domOpBg = this.device.createBindGroup({
      label: `strand-dom-op-bg:${e.id}`,
      layout: this.domOpBgl,
      entries: [
        { binding: 0, resource: { buffer: e.uniBuf } },
        { binding: 1, resource: { buffer: cur } },
        { binding: 2, resource: { buffer: e.segBuf } },
        { binding: 3, resource: { buffer: this.domPassUniBuf, offset: 0, size: DOM_SLOT_BYTES } },
        { binding: 4, resource: this.domDepthView },
      ],
    });
    e.motionBg = this.device.createBindGroup({
      label: `strand-motion-bg:${e.id}`,
      layout: this.motionG1Bgl,
      entries: [
        { binding: 0, resource: { buffer: e.uniBuf } },
        { binding: 1, resource: { buffer: cur } },
        { binding: 2, resource: { buffer: prev } },
        { binding: 3, resource: { buffer: e.segBuf } },
      ],
    });
    e.bgDirty = false;
  }

  _applyParams(e, patch) {
    if (patch.visible !== undefined) e.visible = patch.visible !== false;
    if (patch.castShadow !== undefined) e.castShadow = patch.castShadow !== false;
    if (patch.receiveShadow !== undefined) e.receiveShadow = patch.receiveShadow !== false;
    if (patch.softTips !== undefined) e.softTips = Boolean(patch.softTips);
    if (patch.tipFadeStart !== undefined) e.tipFadeStart = clamp(Number(patch.tipFadeStart) || 0.78, 0.05, 0.99);
    if (patch.minPixelWidth !== undefined) e.minPixelWidth = Math.max(2.0, Number(patch.minPixelWidth) || 2.0);
    if (patch.opacity !== undefined) e.opacity = clamp(Number(patch.opacity), 0, 1);
    if (patch.domDensity !== undefined) e.domDensity = Math.max(0, Number(patch.domDensity) || 1.0);
    if (patch.roughness !== undefined || patch.betaM !== undefined) e.betaM = clamp(Number(patch.roughness ?? patch.betaM), 0.05, 1.0);
    if (patch.azimuthalRoughness !== undefined || patch.betaN !== undefined) e.betaN = clamp(Number(patch.azimuthalRoughness ?? patch.betaN), 0.05, 1.0);
    if (patch.cuticleTilt !== undefined || patch.alpha !== undefined) e.cuticleTiltRad = ((Number(patch.cuticleTilt ?? patch.alpha)) * Math.PI) / 180;
    if (patch.ior !== undefined) e.ior = Math.max(1.01, Number(patch.ior) || 1.55);
    if (patch.dualScatter !== undefined) e.dualScatter = clamp(Number(patch.dualScatter), 0, 1);
    if (patch.colorVariation !== undefined) e.colorVariation = clamp(Number(patch.colorVariation), 0, 0.5);
    if (patch.layerMask !== undefined) e.layerMask = (patch.layerMask >>> 0);
    if (patch.seed !== undefined) e.seed = (patch.seed >>> 0);
    if (patch.rootSkinId !== undefined) e.rootSkinId = patch.rootSkinId;
    if (patch.rootJointIndex !== undefined) e.rootJointIndex = Math.max(0, patch.rootJointIndex | 0);
    if (patch.radius !== undefined || patch.defaultRadius !== undefined) e.defaultRadius = Math.max(1e-5, Number(patch.radius ?? patch.defaultRadius) || 0.0005);
    if (patch.curveRadii !== undefined) e.curveRadii = patch.curveRadii == null ? null : (typeof patch.curveRadii === 'number' ? patch.curveRadii : Float32Array.from(patch.curveRadii));
    if (patch.rootRadius !== undefined) e.rootRadius = patch.rootRadius == null ? null : Math.max(1e-5, Number(patch.rootRadius));
    if (patch.tipRadius !== undefined) e.tipRadius = patch.tipRadius == null ? null : Math.max(1e-5, Number(patch.tipRadius));
    if (patch.color !== undefined || patch.baseColor !== undefined || patch.melanin !== undefined || patch.melaninRedness !== undefined || patch.absorption !== undefined) {
      if (patch.color !== undefined || patch.baseColor !== undefined) e.baseColor = parseColorLinear(patch.color ?? patch.baseColor, e.baseColor);
      if (patch.melanin !== undefined) e.melanin = patch.melanin;
      if (patch.melaninRedness !== undefined) e.melaninRedness = patch.melaninRedness;
      if (patch.absorption !== undefined) e.explicitAbsorption = patch.absorption;
      e.absorption = computeStrandAbsorption({
        color: e.baseColor, melanin: e.melanin, melaninRedness: e.melaninRedness,
        absorption: e.explicitAbsorption, betaN: e.betaN,
      });
    }
    if (patch.transform !== undefined || patch.pos !== undefined || patch.rot !== undefined || patch.scale !== undefined || patch.matrix !== undefined) {
      e.localMat.set(entryTransform(patch.transform ? { transform: patch.transform } : patch, `strands "${e.id}"`).matrix);
    }
    if (patch.strandMelanin !== undefined) { e.strandMelanin = patch.strandMelanin; e.pigmentDirty = true; }
    if (patch.strandRedness !== undefined) { e.strandRedness = patch.strandRedness; e.pigmentDirty = true; }
    if (patch.strandSeed !== undefined) { e.strandSeed = patch.strandSeed; e.pigmentDirty = true; }
    if (patch.cvColors !== undefined) { e.cvColors = patch.cvColors; e.pigmentDirty = true; }
    if (patch.cvMelanin !== undefined) { e.cvMelanin = patch.cvMelanin; e.pigmentDirty = true; }
    if (patch.surfaceBinding !== undefined) {
      e.surfaceBinding = patch.surfaceBinding || null;
      e.bindDirty = true;
      e.bindHistoryValid = false;
    }
    if (patch.bounds?.center && Number.isFinite(patch.bounds.radius)) {
      e.bounds = { center: [patch.bounds.center[0], patch.bounds.center[1], patch.bounds.center[2]], radius: Math.max(0.05, Number(patch.bounds.radius)) };
    }
  }

  _syncPigmentBuffer(e) {
    const packed = packPigmentData(e, e.strandCount, e.totalCvs);
    e.pigFlags = packed.flags;
    e.pigStrandLen = packed.strandLen;
    e.pigCvColOff = packed.cvColOff;
    e.pigCvMelOff = packed.cvMelOff;
    if (!packed.data) {
      if (e.pigmentBuf) { this._retire(e.pigmentBuf); e.pigmentBuf = null; e.bgDirty = true; }
      e.pigmentDirty = false;
      return;
    }
    if (e.pigmentBuf && e.pigmentBuf.size === packed.data.byteLength) {
      this.device.queue.writeBuffer(e.pigmentBuf, 0, packed.data);
    } else {
      this._retire(e.pigmentBuf);
      e.pigmentBuf = this.device.createBuffer({ label: `strand-pigment:${e.id}`, size: packed.data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(e.pigmentBuf, 0, packed.data);
      e.bgDirty = true;
    }
    e.pigmentDirty = false;
  }

  _ensureBindPipe() {
    if (this._bindPipe) return this._bindPipe;
    const C = GPUShaderStage.COMPUTE;
    this._bindBgl = this.device.createBindGroupLayout({
      label: 'strand-bind-bgl',
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: C, buffer: { type: 'storage' } },
      ],
    });
    this._bindPipe = this.device.createComputePipeline({
      label: 'strand-bind-pipe',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this._bindBgl] }),
      compute: { module: this.device.createShaderModule({ label: 'strand-bind-wgsl', code: STRAND_BIND_WGSL }), entryPoint: 'cs_bind_strands' },
    });
    return this._bindPipe;
  }

  _ensureSurfaceBindingGpu(e, world = null) {
    if (!e.surfaceBinding) {
      for (const k of ['bindUniBuf', 'bindRootsBuf', 'restCvsBuf']) { if (e[k]) { this._retire(e[k]); e[k] = null; } }
      e.bindDirty = false; e._bindMeshId = null; e._bindBgCache = null;
      return false;
    }
    const rec = world?.records?.byId?.get?.(String(e.surfaceBinding.targetId)) ?? world?.records?.find?.(e.surfaceBinding.targetId) ?? null;
    const targetMesh = rec?.mesh ?? null;
    const meshKey = targetMesh ? `${targetMesh.id ?? ''}:${targetMesh.vertices ?? 0}` : 'inline';
    if (!e.bindDirty && e.bindRootsBuf && e.restCvsBuf && e._bindMeshId === meshKey) return true;
    if (!e.restCvData || !e.offsets) return false;
    const built = buildSurfaceBindingData(e.surfaceBinding, e.restCvData, e.offsets, targetMesh);
    if (!built) return false;
    const d = this.device, ST = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this._retire(e.bindRootsBuf);
    this._retire(e.restCvsBuf);
    e.bindRootsBuf = d.createBuffer({ label: `strand-bind-roots:${e.id}`, size: built.rootsAb.byteLength, usage: ST });
    e.restCvsBuf = d.createBuffer({ label: `strand-bind-rest:${e.id}`, size: built.cvsAb.byteLength, usage: ST });
    e.bindUniBuf ??= d.createBuffer({ label: `strand-bind-uni:${e.id}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(e.bindRootsBuf, 0, built.rootsAb);
    d.queue.writeBuffer(e.restCvsBuf, 0, built.cvsAb);
    e._bindMeshId = meshKey;
    e._bindBgCache = null;
    e.bindDirty = false;
    return true;
  }

  /** Dispatch GPU compute binding (`cs_bind_strands`) after preSkin / before strand DOM & opaque passes (GE-131). */
  dispatchSurfaceBinding(enc, r) {
    if (this.disposed || !this.entries.size || !r?._world) return 0;
    const w = r._world;
    const active = [];
    for (const e of this.entries.values()) {
      if (!e.visible || e.segCount <= 0 || !e.surfaceBinding || e.externalCurBuf || !e.curBuf || !e.prevBuf) continue;
      if (!this._ensureSurfaceBindingGpu(e, w)) continue;
      const rec = w.records?.byId?.get?.(String(e.surfaceBinding.targetId)) ?? w.records?.find?.(e.surfaceBinding.targetId) ?? null;
      const slot = r._preSkinActive ? r._preSkin?.getSlot?.(rec ?? e.surfaceBinding.targetId) : null;
      let srcBuf = null, vertBase = 0, vertCount = 0;
      if (slot?.buffer && slot.count > 0) {
        srcBuf = slot.buffer; vertBase = slot.offset; vertCount = slot.count;
      } else if (rec?.mesh && w.vertexBuffer && rec.mesh.vertices > 0) {
        srcBuf = w.vertexBuffer; vertBase = rec.mesh.baseVertex; vertCount = rec.mesh.vertices;
      }
      if (!srcBuf || vertCount <= 0) continue;
      // Ping-pong curBuf <-> prevBuf once history is valid so TAAU motion vectors track exact per-CV deformation.
      if (e.bindHistoryValid && !e.needsPrevSync) {
        const tmp = e.prevBuf; e.prevBuf = e.curBuf; e.curBuf = tmp;
        e.bgDirty = true;
      }
      const maxBind = this.device.limits?.maxStorageBufferBindingSize ?? 134217728;
      // 48 B/vert; lcm(256, 48) = 768 B = 16 verts -> guarantees 256-byte aligned storage offset!
      const blkStart = Math.floor(vertBase / 16) * 16;
      const byteOff = blkStart * 48;
      const relBase = vertBase - blkStart;
      const bindSize = Math.min(srcBuf.size - byteOff, Math.min(maxBind, Math.max(48, (relBase + vertCount) * 48)));
      const u = e._bindUniU ?? (e._bindUniU = new Uint32Array(4));
      u[0] = e.totalCvs; u[1] = relBase; u[2] = vertCount; u[3] = e.strandCount;
      this.device.queue.writeBuffer(e.bindUniBuf, 0, u);
      active.push({ e, srcBuf, byteOff, bindSize });
    }
    if (!active.length) return 0;
    const pipe = this._ensureBindPipe();
    const pass = enc.beginComputePass({ label: 'strand-surface-bind' });
    pass.setPipeline(pipe);
    for (let i = 0; i < active.length; i++) {
      const { e, srcBuf, byteOff, bindSize } = active[i];
      const bg = this.device.createBindGroup({
        label: `strand-bind-bg:${e.id}`,
        layout: this._bindBgl,
        entries: [
          { binding: 0, resource: { buffer: e.bindUniBuf } },
          { binding: 1, resource: { buffer: srcBuf, offset: byteOff, size: bindSize } },
          { binding: 2, resource: { buffer: e.bindRootsBuf } },
          { binding: 3, resource: { buffer: e.restCvsBuf } },
          { binding: 4, resource: { buffer: e.curBuf } },
        ],
      });
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(e.totalCvs / 64), 1, 1);
    }
    pass.end();
    for (let i = 0; i < active.length; i++) {
      const { e } = active[i];
      if (!e.bindHistoryValid || e.needsPrevSync) {
        enc.copyBufferToBuffer(e.curBuf, 0, e.prevBuf, 0, Math.min(e.curBuf.size, e.prevBuf.size));
        e.bindHistoryValid = true;
        e.needsPrevSync = false;
      }
      e.updatedThisFrame = true;
      e.prevDirty = false;
      if (e.bgDirty) this._rebuildEntryBindGroups(e);
    }
    this.surfaceBindDispatches += active.length;
    return active.length;
  }

  addStrands(id, desc = {}, world = null) {
    if (this.disposed) return null;
    const key = String(id ?? `strands_${this.entries.size}`);
    if (this.entries.has(key)) this.removeStrands(key);

    const d = this.device;
    const baseColor = parseColorLinear(desc.color ?? desc.baseColor, [0.18, 0.11, 0.06]);
    const betaN = clamp(Number(desc.azimuthalRoughness ?? desc.betaN ?? 0.35), 0.05, 1.0);
    const e = {
      id: key,
      visible: desc.visible !== false,
      castShadow: desc.castShadow !== false,
      receiveShadow: desc.receiveShadow !== false,
      softTips: Boolean(desc.softTips),
      tipFadeStart: clamp(Number(desc.tipFadeStart ?? 0.78), 0.05, 0.99),
      minPixelWidth: Math.max(2.0, Number(desc.minPixelWidth ?? 2.0)),
      opacity: clamp(Number(desc.opacity ?? 1.0), 0, 1),
      domDensity: Math.max(0, Number(desc.domDensity ?? 1.0)),
      betaM: clamp(Number(desc.roughness ?? desc.betaM ?? 0.28), 0.05, 1.0),
      betaN,
      cuticleTiltRad: ((Number(desc.cuticleTilt ?? desc.alpha ?? 2.5)) * Math.PI) / 180,
      ior: Math.max(1.01, Number(desc.ior ?? 1.55)),
      dualScatter: clamp(Number(desc.dualScatter ?? 0.85), 0, 1),
      baseColor,
      melanin: desc.melanin ?? null,
      melaninRedness: desc.melaninRedness ?? 0.35,
      explicitAbsorption: desc.absorption ?? null,
      absorption: computeStrandAbsorption({ color: baseColor, melanin: desc.melanin, melaninRedness: desc.melaninRedness, absorption: desc.absorption, betaN }),
      colorVariation: clamp(Number(desc.colorVariation ?? 0.08), 0, 0.5),
      defaultRadius: Math.max(1e-5, Number(desc.radius ?? desc.defaultRadius ?? 0.0005)),
      curveRadii: desc.curveRadii != null ? (typeof desc.curveRadii === 'number' ? desc.curveRadii : Float32Array.from(desc.curveRadii)) : null,
      rootRadius: desc.rootRadius != null ? Math.max(1e-5, Number(desc.rootRadius)) : null,
      tipRadius: desc.tipRadius != null ? Math.max(1e-5, Number(desc.tipRadius)) : null,
      layerMask: desc.layerMask != null ? (desc.layerMask >>> 0) : 1,
      seed: (desc.seed ?? this.entries.size + 1) >>> 0,
      rootSkinId: desc.rootSkinId ?? null,
      rootJointIndex: Math.max(0, (desc.rootJointIndex ?? 0) | 0),
      surfaceBinding: desc.surfaceBinding ?? null,
      bindDirty: Boolean(desc.surfaceBinding),
      bindHistoryValid: false,
      _bindMeshId: null,
      _bindUniU: null,
      bindUniBuf: null, bindRootsBuf: null, restCvsBuf: null,
      restCvData: null,
      strandMelanin: desc.strandMelanin ?? null,
      strandRedness: desc.strandRedness ?? null,
      strandSeed: desc.strandSeed ?? null,
      cvColors: desc.cvColors ?? null,
      cvMelanin: desc.cvMelanin ?? null,
      pigmentDirty: true,
      pigmentBuf: null,
      pigFlags: 0, pigStrandLen: 0, pigCvColOff: 0, pigCvMelOff: 0,
      localMat: new Float32Array(entryTransform(desc.transform ? { transform: desc.transform } : desc, `strands "${key}"`).matrix),
      rootMat: new Float32Array(16),
      prevRootMat: new Float32Array(16),
      historyValid: false,
      needsPrevSync: false,
      updatedThisFrame: Boolean(desc.prevCurvePositions),
      prevDirty: Boolean(desc.prevCurvePositions),
      strideFloats: desc.curveBuffer ? ((desc.bufferStrideFloats | 0) === 3 ? 3 : 4) : 4,
      totalCvs: 0,
      segCount: 0,
      strandCount: 0,
      offsets: null,
      bounds: desc.bounds?.center ? { center: [...desc.bounds.center], radius: Math.max(0.05, Number(desc.bounds.radius) || 1) } : { center: [0, 0, 0], radius: 1 },
      uniBuf: d.createBuffer({ label: `strand-uni:${key}`, size: STRAND_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      uniAb: new ArrayBuffer(STRAND_UNIFORM_BYTES),
      uniF: null, uniU: null,
      curBuf: null, prevBuf: null, segBuf: null,
      externalCurBuf: desc.curveBuffer ?? null,
      externalPrevBuf: desc.prevCurveBuffer ?? null,
      mainBg: null, domDepthBg: null, domOpBg: null, motionBg: null, bgDirty: true,
    };
    e.uniF = new Float32Array(e.uniAb);
    e.uniU = new Uint32Array(e.uniAb);
    e.rootMat.set(e.localMat);
    e.prevRootMat.set(e.localMat);

    const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    if (desc.curveBuffer) {
      const totalCvs = (desc.vertexCount ?? desc.cvCount ?? Math.floor((desc.curveBuffer.size || 0) / (e.strideFloats * 4))) | 0;
      const offs = packCurveOffsets(desc, totalCvs);
      const { segs, segCount, strandCount } = buildSegments(offs);
      e.totalCvs = totalCvs; e.offsets = offs; e.segCount = segCount; e.strandCount = strandCount;
      e.segBuf = d.createBuffer({ label: `strand-segs:${key}`, size: segs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(e.segBuf, 0, segs);
    } else {
      const pos = desc.curvePositions instanceof Float32Array ? desc.curvePositions : Float32Array.from(desc.curvePositions ?? []);
      const totalCvs = Math.floor(pos.length / 3);
      const offs = packCurveOffsets(desc, totalCvs);
      const { segs, segCount, strandCount } = buildSegments(offs);
      const packed = packCvArray(pos, desc.curveRadii, offs, e.defaultRadius, desc.rootRadius, desc.tipRadius);
      e.totalCvs = packed.totalCvs; e.offsets = offs; e.segCount = segCount; e.strandCount = strandCount;
      if (e.surfaceBinding) e.restCvData = packed.data;
      if (!desc.bounds?.center) e.bounds = packed.bounds;
      e.curBuf = d.createBuffer({ label: `strand-cur:${key}`, size: packed.data.byteLength, usage: STORAGE });
      e.prevBuf = d.createBuffer({ label: `strand-prev:${key}`, size: packed.data.byteLength, usage: STORAGE });
      e.segBuf = d.createBuffer({ label: `strand-segs:${key}`, size: segs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(e.curBuf, 0, packed.data);
      if (desc.prevCurvePositions) {
        const prevPacked = packCvArray(desc.prevCurvePositions, desc.curveRadii, offs, e.defaultRadius, desc.rootRadius, desc.tipRadius);
        d.queue.writeBuffer(e.prevBuf, 0, prevPacked.data);
      } else {
        d.queue.writeBuffer(e.prevBuf, 0, packed.data);
      }
      d.queue.writeBuffer(e.segBuf, 0, segs);
    }

    this._syncPigmentBuffer(e);
    if (e.surfaceBinding) this._ensureSurfaceBindingGpu(e, world);
    this._rebuildEntryBindGroups(e);
    this.entries.set(key, e);
    this._domDirty = true;
    return key;
  }

  updateStrands(id, patch = {}) {
    const e = this.entries.get(String(id));
    if (!e || this.disposed) return false;
    this._applyParams(e, patch);

    if (patch.curveBuffer !== undefined) {
      this.setStrandBuffers(id, patch.curveBuffer, patch.prevCurveBuffer ?? null, patch);
      return true;
    }
    if (patch.curvePositions) {
      const pos = patch.curvePositions instanceof Float32Array ? patch.curvePositions : Float32Array.from(patch.curvePositions);
      const totalCvs = Math.floor(pos.length / 3);
      const patchOffs = patch.curveOffsets ?? patch.strandOffsets;
      const offs = patchOffs ? packCurveOffsets(patch, totalCvs) : (totalCvs === e.totalCvs && e.offsets ? e.offsets : packCurveOffsets(patch, totalCvs));
      const radii = typeof e.curveRadii === 'number' ? e.curveRadii
        : (e.curveRadii && e.curveRadii.length >= totalCvs ? e.curveRadii : null);
      const packed = packCvArray(pos, radii, offs, e.defaultRadius, e.rootRadius, e.tipRadius);
      if (!patch.bounds?.center) e.bounds = packed.bounds;
      const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      e.externalCurBuf = e.externalPrevBuf = null;
      e.strideFloats = 4;
      if (e.curBuf && e.prevBuf && e.curBuf.size === packed.data.byteLength) {
        // Copy previous frame positions via CPU/buffer swap by retiring or copying on next encode; swap curBuf <-> prevBuf!
        if (patch.prevCurvePositions) {
          const pp = packCvArray(patch.prevCurvePositions, radii, offs, e.defaultRadius, e.rootRadius, e.tipRadius);
          this.device.queue.writeBuffer(e.prevBuf, 0, pp.data);
          this.device.queue.writeBuffer(e.curBuf, 0, packed.data);
          e.updatedThisFrame = true; e.prevDirty = true; e.needsPrevSync = false;
        } else {
          // Ping-pong swap so previous curBuf becomes prevBuf with ZERO copy!
          const tmp = e.prevBuf; e.prevBuf = e.curBuf; e.curBuf = tmp;
          this.device.queue.writeBuffer(e.curBuf, 0, packed.data);
          e.updatedThisFrame = true; e.prevDirty = true; e.needsPrevSync = false;
          e.bgDirty = true;
        }
      } else {
        this._retire(e.curBuf); this._retire(e.prevBuf);
        e.curBuf = this.device.createBuffer({ label: `strand-cur:${e.id}`, size: packed.data.byteLength, usage: STORAGE });
        e.prevBuf = this.device.createBuffer({ label: `strand-prev:${e.id}`, size: packed.data.byteLength, usage: STORAGE });
        this.device.queue.writeBuffer(e.curBuf, 0, packed.data);
        this.device.queue.writeBuffer(e.prevBuf, 0, packed.data);
        e.updatedThisFrame = false; e.prevDirty = false; e.needsPrevSync = false;
        e.bgDirty = true;
      }
      if (e.surfaceBinding) { e.restCvData = packed.data; e.bindDirty = true; }
      if (patchOffs || totalCvs !== e.totalCvs) {
        const { segs, segCount, strandCount } = buildSegments(offs);
        this._retire(e.segBuf);
        e.segBuf = this.device.createBuffer({ label: `strand-segs:${e.id}`, size: segs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        this.device.queue.writeBuffer(e.segBuf, 0, segs);
        e.totalCvs = packed.totalCvs; e.offsets = offs; e.segCount = segCount; e.strandCount = strandCount;
        e.pigmentDirty = true;
        e.bgDirty = true;
      }
    }
    if (e.pigmentDirty) this._syncPigmentBuffer(e);
    if (e.bgDirty) this._rebuildEntryBindGroups(e);
    this._domDirty = true;
    return true;
  }

  /** Zero-copy external GPUBuffer hot-swap for GPU strand solvers (PBD/XPBD compute passes). */
  setStrandBuffers(id, curBuf, prevBuf = null, opts = null) {
    const e = this.entries.get(String(id));
    if (!e || this.disposed || !curBuf) return false;
    if (opts?.bufferStrideFloats === 3 || opts?.bufferStrideFloats === 4) e.strideFloats = opts.bufferStrideFloats;
    if (opts?.bounds?.center && Number.isFinite(opts.bounds.radius)) {
      e.bounds = { center: [opts.bounds.center[0], opts.bounds.center[1], opts.bounds.center[2]], radius: Math.max(0.05, Number(opts.bounds.radius)) };
    }
    if (e.externalCurBuf !== curBuf || e.externalPrevBuf !== (prevBuf ?? curBuf)) {
      e.externalCurBuf = curBuf;
      e.externalPrevBuf = prevBuf ?? curBuf;
      this._syncPigmentBuffer(e);
      this._rebuildEntryBindGroups(e);
    }
    this._domDirty = true;
    return true;
  }

  removeStrands(id) {
    const key = String(id);
    const e = this.entries.get(key);
    if (!e) return false;
    this.entries.delete(key);
    this._retire(e.uniBuf);
    this._retire(e.curBuf);
    this._retire(e.prevBuf);
    this._retire(e.segBuf);
    this._retire(e.pigmentBuf);
    this._retire(e.bindUniBuf);
    this._retire(e.bindRootsBuf);
    this._retire(e.restCvsBuf);
    this._domDirty = true;
    return true;
  }

  /** Reset temporal history for one strand set (`id`) or all strands (`id == null`) so teleports emit zero ghost velocity. */
  resetHistory(id = null) {
    if (id == null) {
      for (const e of this.entries.values()) { e.historyValid = false; e.bindHistoryValid = false; e.needsPrevSync = true; e.updatedThisFrame = false; e.prevDirty = false; }
      return true;
    }
    const e = this.entries.get(String(id));
    if (!e) return false;
    e.historyValid = false;
    e.bindHistoryValid = false;
    e.needsPrevSync = true;
    e.updatedThisFrame = false;
    e.prevDirty = false;
    return true;
  }

  _resolveRootMatrix(e, r, out) {
    const rte = r._rteActive ? r._rteOrigin : [0, 0, 0];
    let worldMat = e.localMat;
    if (e.rootSkinId != null && r._world) {
      const w = r._world;
      const rec = w.records?.find?.(e.rootSkinId) ?? w.records?.byId?.get?.(String(e.rootSkinId));
      const skin = rec?.skin ?? [...(w.skins?.values?.() ?? [])].find((s) => s.id === e.rootSkinId || s.name === e.rootSkinId);
      if (skin && w.joints?.f32) {
        const jIdx = clamp(e.rootJointIndex, 0, Math.max(0, skin.joints - 1));
        const jOff = (skin.at * 64) + jIdx * 16; // SLOT=256B = 64 floats
        const jMat = w.joints.f32.subarray(jOff, jOff + 16);
        const tmp = new Float32Array(16);
        if (rec?.matrix) {
          mulMat4(rec.matrix, jMat, tmp);
          mulMat4(tmp, e.localMat, out);
        } else {
          mulMat4(jMat, e.localMat, out);
        }
        out[12] -= rte[0]; out[13] -= rte[1]; out[14] -= rte[2];
        return out;
      }
    }
    if (e.surfaceBinding && e.rootSkinId == null && r._world) {
      const rec = r._world.records?.byId?.get?.(String(e.surfaceBinding.targetId)) ?? r._world.records?.find?.(e.surfaceBinding.targetId);
      if (rec?.matrix) {
        mulMat4(rec.matrix, e.localMat, out);
        out[12] -= rte[0]; out[13] -= rte[1]; out[14] -= rte[2];
        return out;
      }
    }
    out.set(worldMat);
    out[12] -= rte[0]; out[13] -= rte[1]; out[14] -= rte[2];
    return out;
  }

  /** Sync strand uniforms, root-joint transforms, and held-strand prevBuf copy once per encoder (runs even on `r._aside` mirror/probe renders). */
  syncUniforms(enc, r) {
    if (this.disposed || !this.entries.size || this._syncedEnc === enc) return;
    this._syncedEnc = enc;
    this._syncEntryUniforms(enc, r, Boolean(r?._aside));
  }

  _syncEntryUniforms(enc, r, isAside = false) {
    const jx = r._taauJitter?.ndcX ?? r._fF?.[318] ?? 0;
    const jy = r._taauJitter?.ndcY ?? r._fF?.[319] ?? 0;
    const temporal = Boolean((r._settings?.taa && r._settings?.aov === 0) || r._ext?.state?.taau);
    for (const e of this.entries.values()) {
      if (!e.visible || e.segCount <= 0) continue;
      let curMat = e.rootMat;
      if (isAside) {
        curMat = this._resolveRootMatrix(e, r, this._asideMat);
      } else {
        if ((e.needsPrevSync || (!e.updatedThisFrame && e.prevDirty)) && e.curBuf && e.prevBuf && !e.externalCurBuf) {
          enc.copyBufferToBuffer(e.curBuf, 0, e.prevBuf, 0, Math.min(e.curBuf.size, e.prevBuf.size));
          e.needsPrevSync = false;
          e.prevDirty = false;
        }
        e.updatedThisFrame = false;
        if (e.historyValid) e.prevRootMat.set(e.rootMat);
        this._resolveRootMatrix(e, r, e.rootMat);
        if (!e.historyValid) { e.prevRootMat.set(e.rootMat); e.historyValid = true; }
      }
      const f = e.uniF, u = e.uniU;
      f.set(curMat, 0);
      f.set(isAside ? curMat : e.prevRootMat, 16);
      f[32] = e.baseColor[0]; f[33] = e.baseColor[1]; f[34] = e.baseColor[2]; f[35] = e.colorVariation;
      f[36] = e.absorption[0]; f[37] = e.absorption[1]; f[38] = e.absorption[2]; f[39] = e.ior;
      f[40] = e.betaM; f[41] = e.betaN; f[42] = e.cuticleTiltRad; f[43] = e.dualScatter;
      f[44] = e.defaultRadius; f[45] = e.opacity; f[46] = e.minPixelWidth; f[47] = e.domDensity;
      u[48] = e.strideFloats; u[49] = e.softTips ? 1 : 0; u[50] = e.receiveShadow ? 1 : 0; u[51] = e.seed;
      f[52] = jx; f[53] = jy; f[54] = e.tipFadeStart; f[55] = temporal ? 1 : 0;
      u[56] = e.pigFlags >>> 0; u[57] = e.pigStrandLen >>> 0; u[58] = e.pigCvColOff >>> 0; u[59] = e.pigCvMelOff >>> 0;
      f[60] = clamp(Number(e.melaninRedness ?? 0.35), 0, 1); f[61] = f[62] = f[63] = 0;
      this.device.queue.writeBuffer(e.uniBuf, 0, e.uniAb);
      if (e.bgDirty) this._rebuildEntryBindGroups(e);
    }
  }

  /** Encode 4-layer x up-to-4-light Deep Opacity Map atlas (slot 0 = sun, slots 1..3 = up to 3 shadow-casting local lights). */
  encodeDom(enc, r) {
    if (this.disposed || !this.entries.size) return 0;
    this.syncUniforms(enc, r);
    const casters = [];
    let lo0 = Infinity, lo1 = Infinity, lo2 = Infinity, hi0 = -Infinity, hi1 = -Infinity, hi2 = -Infinity;
    for (const e of this.entries.values()) {
      if (!e.visible || !e.castShadow || e.segCount <= 0) continue;
      casters.push(e);
      const m = e.rootMat, c = e.bounds.center;
      const wx = m[0] * c[0] + m[4] * c[1] + m[8] * c[2] + m[12];
      const wy = m[1] * c[0] + m[5] * c[1] + m[9] * c[2] + m[13];
      const wz = m[2] * c[0] + m[6] * c[1] + m[10] * c[2] + m[14];
      const sc = Math.max(Math.hypot(m[0], m[1], m[2]), Math.hypot(m[4], m[5], m[6]), Math.hypot(m[8], m[9], m[10]), 1e-3);
      const rad = e.bounds.radius * sc;
      if (wx - rad < lo0) lo0 = wx - rad; if (wx + rad > hi0) hi0 = wx + rad;
      if (wy - rad < lo1) lo1 = wy - rad; if (wy + rad > hi1) hi1 = wy + rad;
      if (wz - rad < lo2) lo2 = wz - rad; if (wz + rad > hi2) hi2 = wz + rad;
    }
    const env = r._settings?.environment;
    const shStrength = r._settings?.shadows ? (env?.shadowStrength ?? 1) : 0;
    this._domAtlasF.fill(0);
    this._domAtlasI[96] = this._domAtlasI[97] = this._domAtlasI[98] = this._domAtlasI[99] = -2;
    this.activeDomLights = [];
    this.domLayerCount = 0;

    if (!casters.length || shStrength <= 0.001) {
      this.device.queue.writeBuffer(this.domUniBuf, 0, this._domAtlasAb);
      this._domActive = false;
      return 0;
    }

    const center = [(lo0 + hi0) * 0.5, (lo1 + hi1) * 0.5, (lo2 + hi2) * 0.5];
    const radius = Math.max(0.1, Math.hypot(hi0 - lo0, hi1 - lo1, hi2 - lo2) * 0.5);
    const nBias = clamp(radius * 0.003, 0.0005, 0.015);
    const invDom = 1 / this.domSize;
    const activeSlots = [];
    const writeSlot = (slotIdx, lightId, mat, dRatio) => {
      const aOff = slotIdx * 24;
      const pOff = slotIdx * 64;
      this._domAtlasF.set(mat, aOff);
      this._domAtlasF[aOff + 16] = dRatio * 0.08;
      this._domAtlasF[aOff + 17] = dRatio * 0.24;
      this._domAtlasF[aOff + 18] = dRatio * 0.55;
      this._domAtlasF[aOff + 19] = dRatio * 1.05;
      this._domAtlasF[aOff + 20] = shStrength;
      this._domAtlasF[aOff + 21] = nBias;
      this._domAtlasF[aOff + 22] = invDom;
      this._domAtlasF[aOff + 23] = 1.0;
      this._domAtlasI[96 + slotIdx] = lightId;
      this._domPassF.set(this._domAtlasF.subarray(aOff, aOff + 24), pOff);
      this._domPassF[pOff + 23] = slotIdx;
      activeSlots.push(slotIdx);
      this.activeDomLights.push(lightId);
    };

    // Slot 0: directional sun
    const sunDom = buildDomViewProj(center, radius, env?.sunDir ?? [0.4, 0.8, 0.4], this._domMat);
    writeSlot(0, -1, this._domMat, sunDom.dRatio);

    // Slots 1..3: up to 3 highest-priority shadow-casting local lights (directional, spot, point)
    const rawLights = r._settings?.lights;
    if (Array.isArray(rawLights) && rawLights.length > 0) {
      const ox = r._rteActive ? r._rteOrigin[0] : 0, oy = r._rteActive ? r._rteOrigin[1] : 0, oz = r._rteActive ? r._rteOrigin[2] : 0;
      const cands = [];
      for (let li = 0; li < rawLights.length; li++) {
        const raw = rawLights[li];
        if (!raw || raw.enabled === false || !raw.castShadow) continue;
        const l = normalizeLight(raw, li);
        if (!l || l.intensity <= 1e-4) continue;
        const posRel = [l.pos[0] - ox, l.pos[1] - oy, l.pos[2] - oz];
        let score = l.intensity;
        if (l.type !== 'directional') {
          const dist = Math.hypot(center[0] - posRel[0], center[1] - posRel[1], center[2] - posRel[2]);
          const range = l.range ?? clamp(Math.sqrt(Math.max(l.intensity, 0.1) / 0.002), 45, 5000);
          if (dist > range + radius) continue;
          score = l.intensity / (dist * dist + 0.25);
        }
        cands.push({ li, l, posRel, score });
      }
      cands.sort((a, b) => (b.score - a.score) || (a.li - b.li));
      let nextSlot = 1;
      for (let ci = 0; ci < cands.length && nextSlot < MAX_DOM_LIGHTS; ci++) {
        const { li, l, posRel } = cands[ci];
        let res = null;
        if (l.type === 'directional') {
          res = buildDomViewProj(center, radius, [-l.dir[0], -l.dir[1], -l.dir[2]], this._domMat);
        } else {
          res = buildDomPerspViewProj(center, radius, posRel, l.type === 'spot' ? l.dir : null, l.type === 'spot' ? l.outerCone : null, this._domMat);
        }
        if (res) writeSlot(nextSlot++, li, this._domMat, res.dRatio);
      }
    }

    this.device.queue.writeBuffer(this.domUniBuf, 0, this._domAtlasAb);
    this.device.queue.writeBuffer(this.domPassUniBuf, 0, this._domPassAb);
    this._domActive = true;
    this.domLayerCount = activeSlots.length;

    let calls = 0;
    for (let s = 0; s < activeSlots.length; s++) {
      const slot = activeSlots[s];
      const dynOff = slot * DOM_PASS_STRIDE;
      // Subpass 1: Front-most depth z0 into r32float layer `slot` + hardware depth32float Z-buffer
      const dp = enc.beginRenderPass({
        label: slot === 0 ? 'strand-dom-depth' : `strand-dom-depth-l${slot}`,
        colorAttachments: [{ view: this.domDepthLayerViews[slot], clearValue: { r: 1, g: 1, b: 1, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: this.domZView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      });
      dp.setPipeline(this._domDepthPipe);
      for (let i = 0; i < casters.length; i++) {
        const e = casters[i];
        dp.setBindGroup(0, e.domDepthBg, [dynOff]);
        dp.draw(6, e.segCount, 0, 0);
        calls++;
      }
      dp.end();

      // Subpass 2: Additive 4-slab opacity into rgba16float layer `slot` reading z0 via unfilterable-float textureLoad
      const op = enc.beginRenderPass({
        label: slot === 0 ? 'strand-dom-opacity' : `strand-dom-opacity-l${slot}`,
        colorAttachments: [{ view: this.domOpacityLayerViews[slot], clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      });
      op.setPipeline(this._domOpPipe);
      for (let i = 0; i < casters.length; i++) {
        const e = casters[i];
        op.setBindGroup(0, e.domOpBg, [dynOff]);
        op.draw(6, e.segCount, 0, 0);
        calls++;
      }
      op.end();
    }
    this.domDraws += calls;
    return calls;
  }

  /** Draw opaque / IGN stochastic-alpha strand cores inside `hdr-opaque`. */
  encodeOpaque(pass, r, layerMask = 1) {
    if (this.disposed || !this.entries.size || !r._bg?.mainScene) return 0;
    const temporal = Boolean((r._settings?.taa && r._settings?.aov === 0) || r._ext?.state?.taau);
    const pipe = this._getMainPipe(r._settings.msaa, r._depthFormat, temporal, Boolean(r._pipes?._gbufActive));
    let calls = 0;
    for (const e of this.entries.values()) {
      if (!e.visible || e.segCount <= 0 || ((e.layerMask & layerMask) === 0)) continue;
      if (!calls) { pass.setPipeline(pipe); pass.setBindGroup(0, r._bg.mainScene); }
      pass.setBindGroup(1, e.mainBg);
      pass.draw(6, e.segCount, 0, 0);
      calls++;
    }
    this.opaqueDraws += calls;
    return calls;
  }

  /** Draw optional `softTips: true` feathered tips into `hdr-wboit` (`depthReadOnly: true`). */
  encodeWboit(pass, r, layerMask = 1, depthFormat = 'depth32float') {
    if (this.disposed || !this.entries.size || !r._bg?.mainScene) return 0;
    const pipe = this._getWboitPipe(depthFormat);
    let calls = 0;
    for (const e of this.entries.values()) {
      if (!e.visible || !e.softTips || e.segCount <= 0 || ((e.layerMask & layerMask) === 0)) continue;
      if (!calls) { pass.setPipeline(pipe); pass.setBindGroup(0, r._bg.mainScene); }
      pass.setBindGroup(1, e.mainBg);
      pass.draw(6, e.segCount, 0, 0);
      calls++;
    }
    this.wboitDraws += calls;
    return calls;
  }

  /** Emit exact unjittered per-strand velocity into `rt.mv` (`loadOp: 'load'`, `depthCompare: 'greater-equal'`). */
  encodeMotion(enc, r, { motionView, depthView, depthFormat = 'depth32float', layerMask = 1, width = 0, height = 0, drsW = 0, drsH = 0 }) {
    if (this.disposed || !this.entries.size || !motionView || !depthView || !r._bg?.frameOnly) return 0;
    const list = [];
    for (const e of this.entries.values()) {
      if (e.visible && e.segCount > 0 && ((e.layerMask & layerMask) !== 0)) list.push(e);
    }
    if (!list.length) return 0;
    const pipe = this._getMotionPipe(depthFormat);
    const stFmt = depthFormat === 'depth24plus-stencil8';
    const p = enc.beginRenderPass({
      label: 'strand-motion-vectors',
      colorAttachments: [{ view: motionView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: depthView, depthReadOnly: true, ...(stFmt ? { stencilReadOnly: true } : null) },
    });
    if (drsW > 0 && drsH > 0 && ((width > 0 && drsW < width) || (height > 0 && drsH < height))) {
      p.setViewport?.(0, 0, drsW, drsH, 0, 1);
      p.setScissorRect?.(0, 0, drsW, drsH);
    }
    p.setPipeline(pipe);
    p.setBindGroup(0, r._bg.frameOnly);
    let calls = 0;
    for (let i = 0; i < list.length; i++) {
      p.setBindGroup(1, list[i].motionBg);
      p.draw(6, list[i].segCount, 0, 0);
      calls++;
    }
    p.end();
    this.motionDraws += calls;
    return calls;
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const e of this.entries.values()) {
      for (const b of [e.uniBuf, e.curBuf, e.prevBuf, e.segBuf, e.pigmentBuf, e.bindUniBuf, e.bindRootsBuf, e.restCvsBuf]) { try { b?.destroy?.(); } catch { /* gone */ } }
    }
    this.entries.clear();
    for (const b of [this.domUniBuf, this.domPassUniBuf, this.domDepthTex, this.domZTex, this.domOpacityTex, this._dummyPigmentBuf, ...this._retired]) {
      try { b?.destroy?.(); } catch { /* gone */ }
    }
    this._retired.length = 0;
    this._mainPipes.clear(); this._wboitPipes.clear(); this._motionPipes.clear();
    this.domUniBuf = this.domPassUniBuf = this.domDepthTex = this.domZTex = this.domOpacityTex = this._dummyPigmentBuf = null;
  }
}
