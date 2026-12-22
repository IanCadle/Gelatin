// @gelatin/engine/gpu/ltc-decals — Heitz (2016) LTC Area Lights (rect/disk/tube), Physical Camera/DoF,
// Clustered GPU OBB Decals, Jimenez (2014) 5-Mip 13-Tap Karis Bloom, and 64-Bin Log-Luminance Histogram Auto-Exposure.
// Strictly WebGPU 1.0 legal: rgba16float storage textures, <= 16 KB workgroup memory, deterministic auto-exposure default off.

import { clamp, eulerToQuat, mat4, parseColorLinear, warnOnce } from '../core/index.mjs';
import { float32ToFloat16Array } from './hdri.mjs';
import {
  COMMON_WGSL, G0_F, POST_VS,
  CLUSTER_COUNT, CLUSTER_DECAL_GRID_OFFSET, CLUSTER_DECAL_INDEX_OFFSET, CLUSTER_MAX_DECALS, CLUSTER_PICK_MASK_OFFSET,
} from './shaders-core.mjs';

const STRIDE = 256;

// --- 1. Heitz (2016) LTC Area Lights ---

export const MAX_SURFACE_AREA_LIGHTS = 64;
export const SURFACE_AREA_LIGHT_STRIDE = 24; // 6 x vec4f = 96 bytes per light
export const SURFACE_AREA_LIGHTS_UNIFORM_BYTES = 16 + MAX_SURFACE_AREA_LIGHTS * SURFACE_AREA_LIGHT_STRIDE * 4; // 6160 B <= 16 KB
export const MAX_AREA_LIGHT_SHADOWS = 4;

function evalAnalyticalLtcCoeffs(roughness, cosTheta) {
  const r = clamp(roughness, 0.02, 1.0);
  const ct = clamp(cosTheta, 0.001, 1.0);
  const st = Math.sqrt(Math.max(0, 1.0 - ct * ct));
  // GGX dominant specular reflection direction D = normalize(mix(R, N, off)) where R = (-st, 0, ct).
  const off = r * r * (0.29 + 0.71 * r);
  const dx = -st * (1.0 - off);
  const dz = ct * (1.0 - off) + off;
  const dl = Math.hypot(dx, dz) || 1.0;
  const sinD = -dx / dl;
  const cosD = dz / dl;
  const a = Math.max(r * r, 0.025);
  // M^-1 rotates dominant reflection D onto (0,0,1) and scales z by lobe width a (entries strictly in [-1, 1]).
  const m00 = cosD;
  const m02 = sinD;
  const m20 = -a * sinD;
  const m22 = a * cosD;

  // Karis / Hill GGX directional albedo (norm) and Fresnel integral (fresnel) in [0, 1].
  const c0 = r * -1.0 + 1.0;
  const c1 = r * -0.0275 + 0.0425;
  const c2 = r * -0.572 + 1.04;
  const c3 = r * 0.022 - 0.04;
  const ka = Math.min(c0 * c0, Math.pow(2, -9.28 * ct)) * c0 + c1;
  const scaleF = Math.max(0, Math.min(1, -1.04 * ka + c2));
  const biasF = Math.max(0, Math.min(1, 1.04 * ka + c3));
  const norm = Math.max(0.01, Math.min(1.0, scaleF + biasF));
  const fresnel = Math.max(0.0, Math.min(norm, biasF));
  const sphereFactor = Math.max(0.0, Math.min(1.0, 0.5 + 0.5 * ct));
  return [m00, m02, m20, m22, norm, fresnel, sphereFactor, 1.0];
}

/**
 * Generates compact 64x64 Heitz (2016) LTC inverse-matrix (ltc1) and GGX BRDF amplitude/Fresnel (ltc2) LUT data.
 * Parameterization: x = roughness in [0,1], y = sqrt(1 - cosTheta) in [0,1].
 */
export function buildLtcLutData(size = 64) {
  const n = Math.max(8, size | 0);
  const ltc1Float = new Float32Array(n * n * 4);
  const ltc2Float = new Float32Array(n * n * 4);

  for (let y = 0; y < n; y++) {
    const v = (y + 0.5) / n;
    const cosTheta = Math.max(0.001, 1.0 - v * v);
    for (let x = 0; x < n; x++) {
      const r = Math.max(0.02, (x + 0.5) / n);
      const o = (y * n + x) * 4;
      const c = evalAnalyticalLtcCoeffs(r, cosTheta);
      ltc1Float[o + 0] = c[0];
      ltc1Float[o + 1] = c[1];
      ltc1Float[o + 2] = c[2];
      ltc1Float[o + 3] = c[3];
      ltc2Float[o + 0] = c[4];
      ltc2Float[o + 1] = c[5];
      ltc2Float[o + 2] = c[6];
      ltc2Float[o + 3] = c[7];
    }
  }

  return {
    size: n,
    ltc1Float,
    ltc2Float,
    ltc1Half: float32ToFloat16Array(ltc1Float),
    ltc2Half: float32ToFloat16Array(ltc2Float),
  };
}

export function createLtcLutTextures(device, size = 64) {
  const lut = buildLtcLutData(size);
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  // Pack both ltc1 (layer 0) and ltc2 (layer 1) into ONE 64x64x2 rgba16float 2d-array (1 texture slot, zero seam bleed).
  const tableTex = device.createTexture({ label: 'ltc-table-array', size: [lut.size, lut.size, 2], format: 'rgba16float', usage });
  device.queue.writeTexture({ texture: tableTex, origin: [0, 0, 0] }, lut.ltc1Half, { bytesPerRow: lut.size * 8, rowsPerImage: lut.size }, [lut.size, lut.size, 1]);
  device.queue.writeTexture({ texture: tableTex, origin: [0, 0, 1] }, lut.ltc2Half, { bytesPerRow: lut.size * 8, rowsPerImage: lut.size }, [lut.size, lut.size, 1]);
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  const tableView = tableTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 2 });
  const ltc1View = tableTex.createView({ dimension: '2d', baseArrayLayer: 0, arrayLayerCount: 1 });
  const ltc2View = tableTex.createView({ dimension: '2d', baseArrayLayer: 1, arrayLayerCount: 1 });
  return {
    size: lut.size,
    tableTex,
    tableView,
    ltc1Tex: tableTex,
    ltc2Tex: tableTex,
    ltc1View,
    ltc2View,
    sampler,
    destroy() {
      try { tableTex.destroy(); } catch { /* gone with device */ }
    },
  };
}

// Heitz (2016) LTC analytic area light WGSL library: supports rect (kind=0), disk (kind=1), and tube (kind=2)
// with exact upper-hemisphere horizon clipping.
export const LTC_AREA_LIGHT_WGSL = `
struct AreaLightGpu {
  posKind: vec4f,
  colorIntensity: vec4f,
  rightHalfW: vec4f,
  upHalfH: vec4f,
};

const LTC_LUT_SIZE: f32 = 64.0;
const LTC_LUT_SCALE: f32 = 63.0 / 64.0;
const LTC_LUT_BIAS: f32 = 0.5 / 64.0;
const LTC_INV_TWO_PI: f32 = 0.15915494;

fn ltcUv(roughness: f32, nDotV: f32) -> vec2f {
  let coords = vec2f(clamp(roughness, 0.02, 1.0), sqrt(clamp(1.0 - clamp(nDotV, 0.0, 1.0), 0.0, 1.0)));
  return coords * LTC_LUT_SCALE + vec2f(LTC_LUT_BIAS);
}

fn ltcEdgeVector(v1: vec3f, v2: vec3f) -> vec3f {
  let x = clamp(dot(v1, v2), -0.9999, 0.9999);
  let y = abs(x);
  let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
  let b = 3.4175940 + (4.1616724 + y) * y;
  let v = a / max(b, 1e-5);
  let thetaSintheta = select(0.5 * inverseSqrt(max(1.0 - x * x, 1e-6)) - v, v, x > 0.0);
  return cross(v1, v2) * thetaSintheta;
}

fn ltcFormFactor(fVec: vec3f) -> f32 {
  return clamp(abs(fVec.z), 0.0, 1.0);
}

fn ltcClipHorizon(qIn: array<vec3f, 4>, outV: ptr<function, array<vec3f, 6>>) -> u32 {
  var q = qIn;
  var n: u32 = 0u;
  for (var k: u32 = 0u; k < 4u; k++) {
    let a = q[k];
    let b = q[(k + 1u) & 3u];
    let aIn = a.z >= 0.0;
    let bIn = b.z >= 0.0;
    if (aIn) {
      if (n < 6u) { (*outV)[n] = a; n += 1u; }
      if (!bIn && n < 6u) {
        let t = a.z / max(a.z - b.z, 1e-6);
        (*outV)[n] = mix(a, b, t);
        n += 1u;
      }
    } else if (bIn && n < 6u) {
      let t = -a.z / max(b.z - a.z, 1e-6);
      (*outV)[n] = mix(a, b, t);
      n += 1u;
    }
  }
  return n;
}

fn ltcClipPoly6(inVerts: array<vec3f, 6>, inN: u32, outV: ptr<function, array<vec3f, 7>>) -> u32 {
  var v = inVerts;
  var n: u32 = 0u;
  for (var k: u32 = 0u; k < inN; k++) {
    let a = v[k];
    let b = v[select(k + 1u, 0u, k + 1u >= inN)];
    let aIn = a.z >= 0.0;
    let bIn = b.z >= 0.0;
    if (aIn) {
      if (n < 7u) { (*outV)[n] = a; n += 1u; }
      if (!bIn && n < 7u) {
        let t = a.z / max(a.z - b.z, 1e-6);
        (*outV)[n] = mix(a, b, t);
        n += 1u;
      }
    } else if (bIn && n < 7u) {
      let t = -a.z / max(b.z - a.z, 1e-6);
      (*outV)[n] = mix(a, b, t);
      n += 1u;
    }
  }
  return n;
}

fn ltcEvalPoly4(nrm: vec3f, viewDir: vec3f, pos: vec3f, minv: mat3x3f, p0: vec3f, p1: vec3f, p2: vec3f, p3: vec3f, twoSided: bool) -> f32 {
  let vProj = viewDir - nrm * dot(viewDir, nrm);
  let vp2 = dot(vProj, vProj);
  let fbT = cross(select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(nrm.y) > 0.9), nrm);
  let fbL2 = dot(fbT, fbT);
  let t1 = select(select(vec3f(1.0, 0.0, 0.0), fbT * inverseSqrt(max(fbL2, 1e-12)), fbL2 > 1e-12), vProj * inverseSqrt(max(vp2, 1e-12)), vp2 > 1e-8);
  let t2 = cross(nrm, t1);
  let tang = transpose(mat3x3f(t1, t2, nrm));

  let q = array<vec3f, 4>(tang * (p0 - pos), tang * (p1 - pos), tang * (p2 - pos), tang * (p3 - pos));
  var clipped: array<vec3f, 6>;
  let n = ltcClipHorizon(q, &clipped);
  if (n < 3u) { return 0.0; }

  var xf: array<vec3f, 6>;
  for (var k: u32 = 0u; k < n; k++) { xf[k] = minv * clipped[k]; }
  var cosClip: array<vec3f, 7>;
  let cn = ltcClipPoly6(xf, n, &cosClip);
  if (cn < 3u) { return 0.0; }

  for (var k: u32 = 0u; k < cn; k++) {
    let l2 = dot(cosClip[k], cosClip[k]);
    cosClip[k] = select(vec3f(0.0, 0.0, 1.0), cosClip[k] * inverseSqrt(max(l2, 1e-12)), l2 > 1e-12);
  }
  var fVec = vec3f(0.0);
  for (var k: u32 = 0u; k < cn; k++) {
    fVec += ltcEdgeVector(cosClip[k], cosClip[select(k + 1u, 0u, k + 1u >= cn)]);
  }
  let res = select(max(fVec.z, 0.0), abs(fVec.z), twoSided);
  return clamp(res, 0.0, 1.0);
}

fn evalLtcRectLight(
  lt: AreaLightGpu,
  worldPos: vec3f,
  nrm: vec3f,
  viewDir: vec3f,
  albedo: vec3f,
  f0: vec3f,
  roughness: f32,
  metallic: f32,
  ltc1Tex: texture_2d<f32>,
  ltc2Tex: texture_2d<f32>,
  ltcSamp: sampler
) -> vec3f {
  let nv = max(dot(nrm, viewDir), 1e-4);
  let uv = ltcUv(roughness, nv);
  let t1 = textureSampleLevel(ltc1Tex, ltcSamp, uv, 0.0);
  let t2 = textureSampleLevel(ltc2Tex, ltcSamp, uv, 0.0);
  let minv = mat3x3f(vec3f(t1.x, 0.0, t1.z), vec3f(0.0, 1.0, 0.0), vec3f(t1.y, 0.0, t1.w));
  let idMat = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));

  let c = lt.posKind.xyz;
  let ex = lt.rightHalfW.xyz * lt.rightHalfW.w;
  let ey = lt.upHalfH.xyz * lt.upHalfH.w;
  let p0 = c - ex - ey;
  let p1 = c + ex - ey;
  let p2 = c + ex + ey;
  let p3 = c - ex + ey;

  let specIrr = ltcEvalPoly4(nrm, viewDir, worldPos, minv, p0, p1, p2, p3, true);
  let diffIrr = ltcEvalPoly4(nrm, viewDir, worldPos, idMat, p0, p1, p2, p3, true);
  let specBrdf = f0 * max(t2.x - t2.y, 0.0) + vec3f(t2.y);
  let diffBrdf = albedo * (1.0 - metallic);
  return lt.colorIntensity.rgb * lt.colorIntensity.w * (specBrdf * specIrr + diffBrdf * diffIrr);
}

fn evalLtcDiskLight(
  lt: AreaLightGpu,
  worldPos: vec3f,
  nrm: vec3f,
  viewDir: vec3f,
  albedo: vec3f,
  f0: vec3f,
  roughness: f32,
  metallic: f32,
  ltc1Tex: texture_2d<f32>,
  ltc2Tex: texture_2d<f32>,
  ltcSamp: sampler
) -> vec3f {
  // Inscribed/circumscribed area-matched octagon/quad LTC disk approximation scaled by pi/4.
  let c = lt.posKind.xyz;
  let radius = max(lt.rightHalfW.w, 0.01);
  let ex = lt.rightHalfW.xyz * (radius * 0.8862269);
  let ey = lt.upHalfH.xyz * (radius * 0.8862269);
  var eqRect = lt;
  eqRect.rightHalfW = vec4f(lt.rightHalfW.xyz, length(ex));
  eqRect.upHalfH = vec4f(lt.upHalfH.xyz, length(ey));
  return evalLtcRectLight(eqRect, worldPos, nrm, viewDir, albedo, f0, roughness, metallic, ltc1Tex, ltc2Tex, ltcSamp);
}

fn evalLtcTubeLight(
  lt: AreaLightGpu,
  worldPos: vec3f,
  nrm: vec3f,
  viewDir: vec3f,
  albedo: vec3f,
  f0: vec3f,
  roughness: f32,
  metallic: f32,
  ltc1Tex: texture_2d<f32>,
  ltc2Tex: texture_2d<f32>,
  ltcSamp: sampler
) -> vec3f {
  // Capsule / tube light oriented ribbon perpendicular to view vector + spherical endcap energy.
  let c = lt.posKind.xyz;
  let axis = normalize(lt.rightHalfW.xyz);
  let halfLen = max(lt.rightHalfW.w, 0.01);
  let tubeRad = max(lt.upHalfH.w, 0.02);
  let toCenter = c - worldPos;
  let ortho = cross(axis, toCenter);
  let orthoLen = length(ortho);
  let perp = select(lt.upHalfH.xyz, ortho / orthoLen, orthoLen > 1e-4);

  var ribbon = lt;
  ribbon.rightHalfW = vec4f(axis, halfLen);
  ribbon.upHalfH = vec4f(perp, tubeRad);
  return evalLtcRectLight(ribbon, worldPos, nrm, viewDir, albedo, f0, roughness, metallic, ltc1Tex, ltc2Tex, ltcSamp);
}

fn evalLtcAreaLight(
  lt: AreaLightGpu,
  worldPos: vec3f,
  nrm: vec3f,
  viewDir: vec3f,
  albedo: vec3f,
  f0: vec3f,
  roughness: f32,
  metallic: f32,
  ltc1Tex: texture_2d<f32>,
  ltc2Tex: texture_2d<f32>,
  ltcSamp: sampler
) -> vec3f {
  let kind = u32(round(max(lt.posKind.w, 0.0)));
  if (kind == 1u) {
    return evalLtcDiskLight(lt, worldPos, nrm, viewDir, albedo, f0, roughness, metallic, ltc1Tex, ltc2Tex, ltcSamp);
  }
  if (kind == 2u) {
    return evalLtcTubeLight(lt, worldPos, nrm, viewDir, albedo, f0, roughness, metallic, ltc1Tex, ltc2Tex, ltcSamp);
  }
  return evalLtcRectLight(lt, worldPos, nrm, viewDir, albedo, f0, roughness, metallic, ltc1Tex, ltc2Tex, ltcSamp);
}
`;

// --- 2. Physical Camera Exposure & Opt-in Half-Res Bokeh DoF ---

/**
 * Lagarde & de Rousiers (2014) physical camera EV100 exposure & thin-lens CoC helper.
 */
export function computePhysicalExposure({
  ev100,
  aperture = 8.0,
  shutterSpeed = 1 / 125,
  iso = 100,
  focalLengthMm = 50,
  focusDistance = 5.0,
  sensorHeightMm = 24,
} = {}) {
  const N = Math.max(0.7, Number(aperture) || 8.0);
  const t = Math.max(1e-5, Number(shutterSpeed) || (1 / 125));
  const S = Math.max(12, Number(iso) || 100);
  const fMm = Math.max(4, Number(focalLengthMm) || 50);
  const fDist = Math.max(0.05, Number(focusDistance) || 5.0);
  const sensorH = Math.max(4, Number(sensorHeightMm) || 24);

  const computedEv100 = Number.isFinite(ev100)
    ? ev100
    : Math.log2((N * N) / t) - Math.log2(S / 100);

  // SBS standard 1.2 * 2^EV100 -> linear exposure scale = 1 / maxLuminance
  const maxLuminance = 1.2 * Math.pow(2, computedEv100);
  const exposure = 1.0 / Math.max(maxLuminance, 1e-6);

  const focalM = fMm * 0.001;
  const sensorHM = sensorH * 0.001;
  const denom = Math.max(N * Math.max(fDist - focalM, 0.01), 1e-4);
  const cocScale = (focalM * focalM) / (denom * sensorHM);

  return {
    ev100: computedEv100,
    maxLuminance,
    exposure,
    aperture: N,
    shutterSpeed: t,
    iso: S,
    focalLengthMm: fMm,
    focusDistance: fDist,
    cocScale,
  };
}

export const BOKEH_DOF_WGSL = `
struct DofUniforms {
  fullSize: vec2f,
  invFullSize: vec2f,
  halfSize: vec2f,
  invHalfSize: vec2f,
  nearZ: f32,
  farZ: f32,
  focusDistance: f32,
  cocScale: f32,
  maxCocPx: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> u_dof: DofUniforms;
@group(0) @binding(1) var colorTex: texture_2d<f32>;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var dstTex: texture_storage_2d<rgba16float, write>;

fn rzLinDof(d: f32, n: f32, f: f32) -> f32 {
  return (f * n) / max(n + d * (f - n), 1e-6);
}

fn signedCoc(linZ: f32) -> f32 {
  let raw = ((linZ - u_dof.focusDistance) / max(linZ, 0.05)) * u_dof.cocScale * u_dof.halfSize.y;
  return clamp(raw, -u_dof.maxCocPx, u_dof.maxCocPx);
}

@compute @workgroup_size(8, 8, 1)
fn cs_dof_coc(@builtin(global_invocation_id) gid: vec3u) {
  let hw = u32(u_dof.halfSize.x);
  let hh = u32(u_dof.halfSize.y);
  if (gid.x >= hw || gid.y >= hh) { return; }
  let uv = (vec2f(gid.xy) + 0.5) * u_dof.invHalfSize;
  let mx = vec2i(u_dof.fullSize) - vec2i(1);
  let fp = clamp(vec2i(uv * u_dof.fullSize), vec2i(0), mx);
  let d = textureLoad(depthTex, fp, 0);
  let linZ = select(u_dof.farZ, rzLinDof(d, u_dof.nearZ, u_dof.farZ), d > 1e-6);
  let col = max(textureSampleLevel(colorTex, linSamp, uv, 0.0).rgb, vec3f(0.0));
  textureStore(dstTex, vec2i(gid.xy), vec4f(col, signedCoc(linZ)));
}

const BOKEH_TAPS = array<vec2f, 12>(
  vec2f(0.35, 0.0), vec2f(0.175, 0.303), vec2f(-0.175, 0.303),
  vec2f(-0.35, 0.0), vec2f(-0.175, -0.303), vec2f(0.175, -0.303),
  vec2f(0.85, 0.0), vec2f(0.425, 0.736), vec2f(-0.425, 0.736),
  vec2f(-0.85, 0.0), vec2f(-0.425, -0.736), vec2f(0.425, -0.736)
);

@compute @workgroup_size(8, 8, 1)
fn cs_dof_bokeh(@builtin(global_invocation_id) gid: vec3u) {
  let hw = u32(u_dof.halfSize.x);
  let hh = u32(u_dof.halfSize.y);
  if (gid.x >= hw || gid.y >= hh) { return; }
  let uv = (vec2f(gid.xy) + 0.5) * u_dof.invHalfSize;
  let center = textureSampleLevel(colorTex, linSamp, uv, 0.0);
  let cCoc = abs(center.a);
  if (cCoc < 0.35) {
    textureStore(dstTex, vec2i(gid.xy), center);
    return;
  }
  var acc = center.rgb;
  var wSum: f32 = 1.0;
  for (var i: u32 = 0u; i < 12u; i++) {
    let su = clamp(uv + BOKEH_TAPS[i] * (cCoc * u_dof.invHalfSize), vec2f(0.001), vec2f(0.999));
    let tap = textureSampleLevel(colorTex, linSamp, su, 0.0);
    let w = smoothstep(0.0, 1.0, abs(tap.a) / max(cCoc, 0.5));
    acc += tap.rgb * w;
    wSum += w;
  }
  textureStore(dstTex, vec2i(gid.xy), vec4f(acc / max(wSum, 1e-4), center.a));
}
`;

export const DOF_COMPOSITE_WGSL = `
struct DofCompVsOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
};
@group(0) @binding(0) var bokehTex: texture_2d<f32>;
@group(0) @binding(1) var linSamp: sampler;
@vertex fn vs_dof_comp(@builtin(vertex_index) v: u32) -> DofCompVsOut {
  let p = vec2f(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0;
  return DofCompVsOut(vec4f(p, 0.0, 1.0), vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}
@fragment fn fs_dof_comp(i: DofCompVsOut) -> @location(0) vec4f {
  let bk = textureSampleLevel(bokehTex, linSamp, i.uv, 0.0);
  let w = smoothstep(0.35, 2.0, abs(bk.a));
  return vec4f(max(bk.rgb, vec3f(0.0)), clamp(w, 0.0, 1.0));
}
`;

export class BokehDofPass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.enabled = Boolean(opts.enabled); // opt-in (default false)
    this.width = Math.max(16, (opts.width ?? 640) | 0);
    this.height = Math.max(16, (opts.height ?? 360) | 0);
    this.halfW = Math.max(8, this.width >> 1);
    this.halfH = Math.max(8, this.height >> 1);
    this.focusDistance = opts.focusDistance ?? 5.0;
    this.aperture = opts.aperture ?? 4.0;
    this.focalLengthMm = opts.focalLengthMm ?? 50;
    this.maxCocPx = opts.maxCocPx ?? 10.0;

    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.uniBuf = device.createBuffer({ size: STRIDE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniData = new Float32Array(16);

    const C = GPUShaderStage.COMPUTE;
    const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };
    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: C, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 3, visibility: C, sampler: { type: 'filtering' } },
        { binding: 4, visibility: C, ...sto2d },
      ],
    });
    const mod = device.createShaderModule({ code: BOKEH_DOF_WGSL });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.pCoc = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_dof_coc' } });
    this.pBokeh = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_dof_bokeh' } });

    this.cocTex = null;
    this.cocView = null;
    this.bokehTex = null;
    this.bokehView = null;
    this.bglComp = null;
    this.pComp = null;
    this.allocateTargets();
  }

  _ensureCompPass() {
    if (this.pComp || this.disposed) return;
    const d = this.device, F = GPUShaderStage.FRAGMENT;
    this.bglComp = d.createBindGroupLayout({
      label: 'dof-comp-bgl',
      entries: [
        { binding: 0, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 1, visibility: F, sampler: { type: 'filtering' } },
      ],
    });
    const mod = d.createShaderModule({ label: 'dof-comp-wgsl', code: DOF_COMPOSITE_WGSL });
    this.pComp = d.createRenderPipeline({
      label: 'dof-comp-pipe',
      layout: d.createPipelineLayout({ bindGroupLayouts: [this.bglComp] }),
      vertex: { module: mod, entryPoint: 'vs_dof_comp' },
      fragment: {
        module: mod,
        entryPoint: 'fs_dof_comp',
        targets: [{
          format: 'rgba16float',
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  executeComposite(encoder, { targetView, width = this.width, height = this.height, drsW = width, drsH = height }) {
    if (this.disposed || !this.enabled || !targetView || !this.bokehView) return 0;
    this._ensureCompPass();
    const bg = this.device.createBindGroup({
      layout: this.bglComp,
      entries: [
        { binding: 0, resource: this.bokehView },
        { binding: 1, resource: this.sampler },
      ],
    });
    const pass = encoder.beginRenderPass({
      label: 'post-dof-composite',
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
    });
    if (drsW < width || drsH < height) {
      pass.setViewport?.(0, 0, drsW, drsH, 0, 1);
      pass.setScissorRect?.(0, 0, drsW, drsH);
    }
    pass.setPipeline(this.pComp);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
    return 1;
  }

  allocateTargets() {
    try { this.cocTex?.destroy(); } catch { /* gone with device */ }
    try { this.bokehTex?.destroy(); } catch { /* gone with device */ }
    const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    this.cocTex = this.device.createTexture({ size: [this.halfW, this.halfH, 1], format: 'rgba16float', usage: STO });
    this.cocView = this.cocTex.createView({ dimension: '2d' });
    this.bokehTex = this.device.createTexture({ size: [this.halfW, this.halfH, 1], format: 'rgba16float', usage: STO });
    this.bokehView = this.bokehTex.createView({ dimension: '2d' });
  }

  resize(width, height) {
    const w = Math.max(16, width | 0);
    const h = Math.max(16, height | 0);
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.halfW = Math.max(8, w >> 1);
    this.halfH = Math.max(8, h >> 1);
    this.allocateTargets();
  }

  execute(encoder, inputs) {
    if (this.disposed || !this.enabled) return { enabled: false, outputView: inputs?.colorView ?? null };
    const phys = computePhysicalExposure({
      aperture: inputs.aperture ?? this.aperture,
      focalLengthMm: inputs.focalLengthMm ?? this.focalLengthMm,
      focusDistance: inputs.focusDistance ?? this.focusDistance,
    });
    const u = this.uniData;
    u[0] = this.width; u[1] = this.height;
    u[2] = 1.0 / this.width; u[3] = 1.0 / this.height;
    u[4] = this.halfW; u[5] = this.halfH;
    u[6] = 1.0 / this.halfW; u[7] = 1.0 / this.halfH;
    u[8] = inputs.near ?? 0.1; u[9] = inputs.far ?? 1000.0;
    u[10] = phys.focusDistance; u[11] = phys.cocScale;
    u[12] = inputs.maxCocPx ?? this.maxCocPx;
    u[13] = 0; u[14] = 0; u[15] = 0;
    this.device.queue.writeBuffer(this.uniBuf, 0, u);

    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pCoc);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 64 } },
        { binding: 1, resource: inputs.colorView },
        { binding: 2, resource: inputs.depthView },
        { binding: 3, resource: this.sampler },
        { binding: 4, resource: this.cocView },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(this.halfW / 8), Math.ceil(this.halfH / 8), 1);

    pass.setPipeline(this.pBokeh);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 64 } },
        { binding: 1, resource: this.cocView },
        { binding: 2, resource: inputs.depthView },
        { binding: 3, resource: this.sampler },
        { binding: 4, resource: this.bokehView },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(this.halfW / 8), Math.ceil(this.halfH / 8), 1);
    pass.end();
    return { enabled: true, outputView: this.bokehView, cocView: this.cocView };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.cocTex, this.bokehTex, this.uniBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}

// --- 3. Clustered GPU Projected OBB Decals ---

export const DECAL_STRIDE_FLOATS = 36; // 144 bytes per decal (9 x vec4)
export const DECAL_STRIDE_BYTES = DECAL_STRIDE_FLOATS * 4;
export const DECAL_MAX_UNIFORM = 112; // 16 + 112 * 144 = 16,144 B <= 16,384 B WebGPU 1.0 uniform limit
export const DECAL_UNIFORM_BYTES = 16 + DECAL_MAX_UNIFORM * DECAL_STRIDE_BYTES;

export const DECAL_FLAGS = /* @__PURE__ */ Object.freeze({
  HAS_ALBEDO_TEX: 1,
  HAS_NORMAL_TEX: 2,
  HAS_MR_TEX: 4,
  HAS_EMISSIVE_TEX: 8,
  USE_EXT_ARRAY: 16,
  WRITE_ROUGHNESS: 32,
  WRITE_METALLIC: 64,
  WRITE_EMISSIVE: 128,
});

function quatToBasis(q) {
  const len = Math.hypot(q[0] || 0, q[1] || 0, q[2] || 0, q[3] ?? 1) || 1;
  const x = (q[0] || 0) / len, y = (q[1] || 0) / len, z = (q[2] || 0) / len, w = (q[3] ?? 1) / len;
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  return [1 - (yy + zz), xy + wz, xz - wy, xy - wz, 1 - (xx + zz), yz + wx, xz + wy, yz - wx, 1 - (xx + yy)];
}

function eulerOrQuatToBasis(rot) {
  if (!rot) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (rot.length === 4) return quatToBasis(rot);
  return quatToBasis(eulerToQuat(Number(rot[0]) || 0, Number(rot[1]) || 0, Number(rot[2]) || 0));
}

function resolveDecalScale(scale) {
  if (scale == null) return [1, 1, 1];
  if (typeof scale === 'number') {
    const v = Number.isFinite(scale) ? Math.abs(scale) : 1;
    return [v, v, v];
  }
  return [
    Math.abs(Number.isFinite(Number(scale[0])) ? Number(scale[0]) : 1),
    Math.abs(Number.isFinite(Number(scale[1])) ? Number(scale[1]) : 1),
    Math.abs(Number.isFinite(Number(scale[2])) ? Number(scale[2]) : 1),
  ];
}

function resolveDecalHalfExtents(d) {
  if (d.halfExtents != null) {
    if (typeof d.halfExtents === 'number') {
      const h = Math.max(Math.abs(d.halfExtents) || 0.5, 1e-4);
      return [h, h, h];
    }
    return [
      Math.max(Math.abs(Number(d.halfExtents[0])) || 0.5, 1e-4),
      Math.max(Math.abs(Number(d.halfExtents[1])) || 0.5, 1e-4),
      Math.max(Math.abs(Number(d.halfExtents[2])) || 0.5, 1e-4),
    ];
  }
  if (d.size != null) {
    if (typeof d.size === 'number') {
      const h = Math.max(Math.abs(d.size) * 0.5 || 0.5, 1e-4);
      return [h, h, h];
    }
    return [
      Math.max(Math.abs(Number(d.size[0])) * 0.5 || 0.5, 1e-4),
      Math.max(Math.abs(Number(d.size[1])) * 0.5 || 0.5, 1e-4),
      Math.max(Math.abs(Number(d.size[2])) * 0.5 || 0.5, 1e-4),
    ];
  }
  return [0.5, 0.5, 0.5];
}

/**
 * Packs visible projected OBB decals into a GPU-ready Float32Array (144 bytes/decal):
 * invRow0..2 (world RTE -> unit OBB [-0.5, 0.5]^3), albedoOpacity, pbrParams, boundsSphere,
 * projAxisPriority, emissiveData, meta(texLayer, flags, layerMask, aux).
 */
export function packDecals(decals = [], rteOrigin = null) {
  const list = [];
  for (let i = 0; i < decals.length; i++) {
    const d = decals[i];
    if (d && d.visible !== false) list.push(d);
  }
  list.sort((a, b) => (a.priority ?? 0) - (b.priority ?? 0));
  const count = list.length;
  const buf = new ArrayBuffer(Math.max(1, count) * DECAL_STRIDE_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  const ox = Number(rteOrigin?.[0] || 0);
  const oy = Number(rteOrigin?.[1] || 0);
  const oz = Number(rteOrigin?.[2] || 0);

  for (let i = 0; i < count; i++) {
    const d = list[i];
    const o = i * DECAL_STRIDE_FLOATS;
    const pos = d.position ?? d.pos ?? [0, 0, 0];
    const px = (Number(pos[0]) || 0) - ox;
    const py = (Number(pos[1]) || 0) - oy;
    const pz = (Number(pos[2]) || 0) - oz;
    const baseHe = resolveDecalHalfExtents(d);
    const sc = resolveDecalScale(d.scale);
    const hx = Math.max(baseHe[0] * sc[0], 1e-4);
    const hy = Math.max(baseHe[1] * sc[1], 1e-4);
    const hz = Math.max(baseHe[2] * sc[2], 1e-4);
    const sx = hx * 2;
    const sy = hy * 2;
    const sz = hz * 2;
    const b = eulerOrQuatToBasis(d.quat ?? d.rotation ?? d.rot);
    // Orthonormal basis columns: rx=(b0,b1,b2), ry=(b3,b4,b5), rz=(b6,b7,b8)
    // World (RTE) -> local OBB [-0.5, 0.5]: dot(p - posRel, axis) / size
    const r0x = b[0] / sx, r0y = b[1] / sx, r0z = b[2] / sx;
    const r1x = b[3] / sy, r1y = b[4] / sy, r1z = b[5] / sy;
    const r2x = b[6] / sz, r2y = b[7] / sz, r2z = b[8] / sz;

    f32[o + 0] = r0x; f32[o + 1] = r0y; f32[o + 2] = r0z; f32[o + 3] = -(r0x * px + r0y * py + r0z * pz);
    f32[o + 4] = r1x; f32[o + 5] = r1y; f32[o + 6] = r1z; f32[o + 7] = -(r1x * px + r1y * py + r1z * pz);
    f32[o + 8] = r2x; f32[o + 9] = r2y; f32[o + 10] = r2z; f32[o + 11] = -(r2x * px + r2y * py + r2z * pz);

    const col = d.color != null ? parseColorLinear(d.color, [1, 1, 1], 'decal color') : [1, 1, 1];
    f32[o + 12] = col[0]; f32[o + 13] = col[1]; f32[o + 14] = col[2];
    f32[o + 15] = clamp(Number(d.opacity ?? 1.0), 0, 1);

    const texLayer = d.layerIndex != null && Number(d.layerIndex) >= 0 ? (Number(d.layerIndex) >>> 0) : 0xffffffff;
    const texFlags = (d.texFlags ?? 0) & 31;
    const hasMrTex = (texFlags & DECAL_FLAGS.HAS_MR_TEX) !== 0;
    const hasEmTex = (texFlags & DECAL_FLAGS.HAS_EMISSIVE_TEX) !== 0;
    const hasRough = d.roughness != null || hasMrTex;
    const hasMetal = d.metallic != null || hasMrTex;
    const em = d.emissive != null ? parseColorLinear(d.emissive, [0, 0, 0], 'decal emissive') : null;
    const hasEm = em != null || hasEmTex;

    const roughVal = d.roughness != null ? clamp(Number(d.roughness), 0.03, 0.98) : (hasMrTex ? 1.0 : 0.65);
    const metalVal = d.metallic != null ? clamp(Number(d.metallic), 0, 1) : (hasMrTex ? 1.0 : 0.0);
    const normalStr = clamp(Number(d.normalStrength ?? 1.0), 0, 4);
    const fadeDeg = clamp(Number(d.fadeAngle ?? d.angleFade ?? d.fadeAngleDeg ?? 75), 0.5, 180);

    f32[o + 16] = roughVal;
    f32[o + 17] = metalVal;
    f32[o + 18] = normalStr;
    f32[o + 19] = Math.cos((fadeDeg * Math.PI) / 180);

    const boundR = Math.hypot(hx, hy, hz);
    f32[o + 20] = px; f32[o + 21] = py; f32[o + 22] = pz; f32[o + 23] = boundR;
    // Projection normal axis (local +Y in world space)
    f32[o + 24] = b[3]; f32[o + 25] = b[4]; f32[o + 26] = b[5]; f32[o + 27] = d.priority ?? 0;

    if (em) {
      f32[o + 28] = em[0]; f32[o + 29] = em[1]; f32[o + 30] = em[2]; f32[o + 31] = 1.0;
    } else if (hasEmTex) {
      f32[o + 28] = 1.0; f32[o + 29] = 1.0; f32[o + 30] = 1.0; f32[o + 31] = 1.0;
    } else {
      f32[o + 28] = 0; f32[o + 29] = 0; f32[o + 30] = 0; f32[o + 31] = 0;
    }

    const flags = (texLayer !== 0xffffffff ? texFlags : 0)
      | (hasRough ? DECAL_FLAGS.WRITE_ROUGHNESS : 0)
      | (hasMetal ? DECAL_FLAGS.WRITE_METALLIC : 0)
      | (hasEm ? DECAL_FLAGS.WRITE_EMISSIVE : 0);
    const layerMask = (d.layerMask == null ? 0xffffffff : d.layerMask) >>> 0;
    u32[o + 32] = texLayer;
    u32[o + 33] = flags >>> 0;
    u32[o + 34] = layerMask;
    u32[o + 35] = 0;
  }

  return { buffer: buf, f32, u32, count };
}

export class DecalManager {
  constructor(opts = {}) {
    this.maxDecals = Math.max(1, (opts.maxDecals ?? 256) | 0);
    this.decals = new Map();
    this.gpuBuffer = null;
    this.uniformBuffer = null;
    this._uniData = new ArrayBuffer(DECAL_UNIFORM_BYTES);
    this._uniF32 = new Float32Array(this._uniData);
    this._uniU32 = new Uint32Array(this._uniData);
    this._uniRte = [NaN, NaN, NaN];
    this._uniPickLen = -1;
    this._uniDev = null;
    this.version = 0;
    this.dirty = true;
    this.count = 0;
    this._lastPackedF32 = null;
    this._ovPipe = null;
    this._ovBgl = null;
    this._ovUni = null;
    this._ovU32 = new Uint32Array(4);
    this._ovDev = null;
    this._lastRte = [0, 0, 0];
  }

  addDecal(desc) {
    const d = desc ?? {};
    const id = String(d.id ?? `decal_${this.decals.size}`);
    const pos = d.position ?? d.pos;
    const rot = d.rotation ?? d.rot;
    const he = resolveDecalHalfExtents(d);
    const sc = resolveDecalScale(d.scale);
    const color = d.color != null ? parseColorLinear(d.color, [1, 1, 1], `decal "${id}" color`) : [1, 1, 1];
    const emissive = d.emissive != null ? parseColorLinear(d.emissive, [0, 0, 0], `decal "${id}" emissive`) : null;
    const fadeDeg = clamp(Number(d.fadeAngle ?? d.angleFade ?? d.fadeAngleDeg ?? 75), 0.5, 180);
    const rec = {
      id,
      position: pos ? [Number(pos[0]) || 0, Number(pos[1]) || 0, Number(pos[2]) || 0] : [0, 0, 0],
      rotation: rot ? [...rot] : [0, 0, 0],
      ...(d.quat ? { quat: [...d.quat] } : null),
      halfExtents: he,
      scale: sc,
      color,
      opacity: clamp(Number(d.opacity ?? 1.0), 0, 1),
      roughness: d.roughness != null ? clamp(Number(d.roughness), 0.03, 0.98) : null,
      metallic: d.metallic != null ? clamp(Number(d.metallic), 0, 1) : null,
      normalStrength: d.normalStrength != null ? clamp(Number(d.normalStrength), 0, 4) : 1.0,
      emissive,
      fadeAngleDeg: fadeDeg,
      priority: Number.isFinite(Number(d.priority)) ? Number(d.priority) : 0,
      layerMask: (d.layerMask == null ? 0xffffffff : d.layerMask) >>> 0,
      visible: d.visible !== false,
      baseColorTexture: d.baseColorTexture ?? d.texture ?? null,
      normalTexture: d.normalTexture ?? null,
      metallicRoughnessTexture: d.metallicRoughnessTexture ?? null,
      emissiveTexture: d.emissiveTexture ?? null,
      layerIndex: d.layerIndex != null ? (Number(d.layerIndex) | 0) : -1,
      texFlags: (d.texFlags ?? 0) >>> 0,
      flags: (d.flags ?? 1) >>> 0,
    };
    this.decals.set(id, rec);
    this.dirty = true;
    this._recountVisible();
    return rec;
  }

  _recountVisible() {
    let n = 0;
    for (const d of this.decals.values()) if (d.visible !== false) n++;
    this.count = Math.min(n, this.maxDecals);
    return this.count;
  }

  removeDecal(id) {
    const ok = this.decals.delete(String(id));
    if (ok) { this.dirty = true; this._recountVisible(); }
    return ok;
  }

  getDecal(id) {
    return this.decals.get(String(id)) ?? null;
  }

  listDecals() {
    return [...this.decals.values()];
  }

  pack(rteOrigin = null) {
    const res = packDecals(this.listDecals().slice(0, this.maxDecals), rteOrigin);
    this._lastPackedF32 = res.f32;
    this.count = res.count;
    return res;
  }

  /** Upload <= 16 KB uniform block (`u_decals` at `@group(3) @binding(11)`) for surface decal shading & clustering. */
  uploadUniform(device, rteOrigin = null, pickMaskLen = 0) {
    const ox = Number(rteOrigin?.[0] || 0), oy = Number(rteOrigin?.[1] || 0), oz = Number(rteOrigin?.[2] || 0);
    const pmLen = Math.max(0, pickMaskLen | 0);
    const rteChanged = ox !== this._uniRte[0] || oy !== this._uniRte[1] || oz !== this._uniRte[2];
    const needsCreate = !this.uniformBuffer || this._uniDev !== device;
    if (!this.dirty && !rteChanged && pmLen === this._uniPickLen && !needsCreate) {
      return { buffer: this.uniformBuffer, count: this.count, changed: false };
    }
    if (needsCreate) {
      try { this.uniformBuffer?.destroy(); } catch { /* gone with device */ }
      this.uniformBuffer = device.createBuffer({
        label: 'surface-decals-uniform',
        size: DECAL_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this._uniDev = device;
    }
    const { f32, count } = this.pack(rteOrigin);
    const clamped = Math.min(count, DECAL_MAX_UNIFORM);
    this._uniU32[0] = clamped >>> 0;
    this._uniU32[1] = CLUSTER_DECAL_GRID_OFFSET >>> 0;
    this._uniU32[2] = CLUSTER_PICK_MASK_OFFSET >>> 0;
    this._uniU32[3] = pmLen >>> 0;
    if (clamped > 0) this._uniF32.set(f32.subarray(0, clamped * DECAL_STRIDE_FLOATS), 4);
    const writeBytes = 16 + clamped * DECAL_STRIDE_BYTES;
    device.queue.writeBuffer(this.uniformBuffer, 0, this._uniData, 0, writeBytes);
    this._uniRte[0] = ox; this._uniRte[1] = oy; this._uniRte[2] = oz;
    this._uniPickLen = pmLen;
    this.dirty = false;
    this.count = clamped;
    this.version++;
    return { buffer: this.uniformBuffer, count: clamped, changed: true };
  }

  upload(device, rteOrigin = null) {
    const { buffer, count } = this.pack(rteOrigin);
    const minBytes = Math.max(DECAL_STRIDE_BYTES, buffer.byteLength);
    if (!this.gpuBuffer || this.gpuBuffer.size < minBytes) {
      try { this.gpuBuffer?.destroy(); } catch { /* gone with device */ }
      this.gpuBuffer = device.createBuffer({
        size: minBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    }
    device.queue.writeBuffer(this.gpuBuffer, 0, buffer);
    this._lastRte[0] = Number(rteOrigin?.[0] || 0);
    this._lastRte[1] = Number(rteOrigin?.[1] || 0);
    this._lastRte[2] = Number(rteOrigin?.[2] || 0);
    this.dirty = false;
    this.count = count;
    return { buffer: this.gpuBuffer, count };
  }

  encodeOverlay(encoder, device, { frameBuf, depthView, targetView, width, height, drsW = width, drsH = height, rteOrigin = null }) {
    if (!this.decals.size || !device || !frameBuf || !depthView || !targetView) return 0;
    const ox = Number(rteOrigin?.[0] || 0), oy = Number(rteOrigin?.[1] || 0), oz = Number(rteOrigin?.[2] || 0);
    const rteChanged = ox !== this._lastRte[0] || oy !== this._lastRte[1] || oz !== this._lastRte[2];
    if (this.dirty || rteChanged || !this.gpuBuffer || this._ovDev !== device) this.upload(device, rteOrigin);
    if (!this.count) return 0;
    if (!this._ovPipe || this._ovDev !== device) {
      this._ovDev = device;
      const F = GPUShaderStage.FRAGMENT;
      this._ovUni?.destroy?.();
      this._ovUni = device.createBuffer({ label: 'decal-overlay-uni', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this._ovBgl = device.createBindGroupLayout({
        label: 'decal-overlay-bgl',
        entries: [
          { binding: 0, visibility: F, buffer: { type: 'uniform' } },
          { binding: 1, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d' } },
          { binding: 2, visibility: F, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: F, buffer: { type: 'uniform' } },
        ],
      });
      const mod = device.createShaderModule({ label: 'decal-overlay-wgsl', code: DECAL_OVERLAY_WGSL });
      this._ovPipe = device.createRenderPipeline({
        label: 'decal-overlay-pipe',
        layout: device.createPipelineLayout({ bindGroupLayouts: [this._ovBgl] }),
        vertex: { module: mod, entryPoint: 'vs_post' },
        fragment: {
          module: mod,
          entryPoint: 'fs_decal_overlay',
          targets: [{
            format: 'rgba16float',
            blend: {
              // fs_decal_overlay emits premultiplied color (colAcc = sum(color * a * (1 - alphaAcc))), so blend with srcFactor 'one'.
              color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
            },
          }],
        },
        primitive: { topology: 'triangle-list' },
      });
    }
    this._ovU32[0] = this.count;
    device.queue.writeBuffer(this._ovUni, 0, this._ovU32);
    const bg = device.createBindGroup({
      layout: this._ovBgl,
      entries: [
        { binding: 0, resource: { buffer: frameBuf } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: { buffer: this.gpuBuffer } },
        { binding: 3, resource: { buffer: this._ovUni, offset: 0, size: 16 } },
      ],
    });
    const pass = encoder.beginRenderPass({
      label: 'post-decals',
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
    });
    if (drsW < width || drsH < height) {
      pass.setViewport?.(0, 0, drsW, drsH, 0, 1);
      pass.setScissorRect?.(0, 0, drsW, drsH);
    }
    pass.setPipeline(this._ovPipe);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
    return 1;
  }

  destroy() {
    try { this.gpuBuffer?.destroy(); } catch { /* gone with device */ }
    try { this.uniformBuffer?.destroy(); } catch { /* gone with device */ }
    try { this._ovUni?.destroy(); } catch { /* gone with device */ }
    this.gpuBuffer = null;
    this.uniformBuffer = null;
    this._ovUni = null;
    this._ovPipe = null;
    this._ovBgl = null;
    this._uniDev = null;
    this._lastPackedF32 = null;
    this.count = 0;
    this.decals.clear();
  }
}

const SURFACE_DECAL_STRUCTS = `struct SurfaceDecalGpu{invRow0:vec4f,invRow1:vec4f,invRow2:vec4f,albedoOpacity:vec4f,pbrParams:vec4f,boundsSphere:vec4f,projAxisPriority:vec4f,emissiveData:vec4f,layerFlags:vec4u};
struct SurfaceDecalUniforms{info:vec4u,items:array<SurfaceDecalGpu,${DECAL_MAX_UNIFORM}>};`;

// 16x9x32 clustered decal assignment compute shader: writes decal lists after the 2 MiB sun-tile reserve
// at clusterGrid[CLUSTER_DECAL_GRID_OFFSET..+4607] and clusterIndices[CLUSTER_DECAL_INDEX_OFFSET..], never
// touching light clusters [0..4607], Z-bounds meta [4608..4609], or sun tiles [4610..266753].
export const CLUSTER_DECALS_WGSL = `${COMMON_WGSL}${G0_F}
${SURFACE_DECAL_STRUCTS}
@group(0)@binding(1)var<uniform>u_decals:SurfaceDecalUniforms;
@group(0)@binding(2)var<storage,read_write>clusterGrid:array<vec2u>;
@group(0)@binding(3)var<storage,read_write>clusterIndices:array<u32>;
@compute @workgroup_size(64,1,1)fn cs_cluster_decals(@builtin(global_invocation_id)g:vec3u){
  let ci=g.x;
  if(ci>=${CLUSTER_COUNT}u){return;}
  let cx=ci%16u;let cy=(ci/16u)%9u;let cz=min(ci/144u,31u);
  let rV=u_frame.camRightNear.xyz;let uV=u_frame.camUpFar.xyz;
  let rL=max(length(rV),1e-5);let uL=max(length(uV),1e-5);
  let rU=rV/rL;let uU=uV/uL;
  let fU=safeNormalize(u_frame.camFwdFov.xyz,vec3f(0.0,0.0,-1.0));
  let zn=max(u_frame.camRightNear.w,0.01);let zfCam=max(u_frame.camUpFar.w,zn+1.0);
  let m0=clusterGrid[4608u];let zBiasRaw=bitcast<f32>(m0.x);let zFarRaw=bitcast<f32>(m0.y);
  let useMeta=zFarRaw>zBiasRaw&&zBiasRaw>=0.005;
  let zBias=select(zn,zBiasRaw,useMeta);let zFar=select(zfCam,zFarRaw,useMeta);
  let zr=max(zFar/max(zBias,0.01),1.001);
  let z0=select(zBias*pow(zr,f32(cz-1u)*(1.0/31.0)),0.0,cz==0u);
  let z1=select(zBias*pow(zr,f32(cz)*(1.0/31.0)),zBias,cz==0u);
  let x0=(f32(cx)*0.125-1.0)*rL;let x1=(f32(cx+1u)*0.125-1.0)*rL;
  let yt=(1.0-f32(cy)*(2.0/9.0))*uL;let yb=(1.0-f32(cy+1u)*(2.0/9.0))*uL;
  let wR=vec3f(u_frame.viewProj[0].w,u_frame.viewProj[1].w,u_frame.viewProj[2].w);
  let isOrtho=dot(wR,wR)<1e-8;
  let mn=vec3f(min(x0*z0,x0*z1),min(yb*z0,yb*z1),z0);
  let mx=vec3f(max(x1*z0,x1*z1),max(yt*z0,yt*z1),z1);
  let tx0=f32(cx)*0.125-1.0;let tx1=f32(cx+1u)*0.125-1.0;
  let ty1=1.0-f32(cy)*(2.0/9.0);let ty0=1.0-f32(cy+1u)*(2.0/9.0);
  let oxS=length(vec3f(u_frame.viewProj[0].x,u_frame.viewProj[1].x,u_frame.viewProj[2].x));
  let oyS=length(vec3f(u_frame.viewProj[0].y,u_frame.viewProj[1].y,u_frame.viewProj[2].y));
  let nL=normalize(vec2f(1.0,-x0));let nR=normalize(vec2f(-1.0,x1));
  let nB=normalize(vec2f(1.0,-yb));let nT=normalize(vec2f(-1.0,yt));
  let tot=min(u_decals.info.x,${DECAL_MAX_UNIFORM}u);
  let bs=${CLUSTER_DECAL_INDEX_OFFSET}u+ci*${CLUSTER_MAX_DECALS}u;
  var cn=0u;
  for(var j=0u;j<tot;j++){
    let spW=u_decals.items[j].boundsSphere;
    let rn=max(spW.w,1e-4);
    var hit=false;
    if(isOrtho){
      let cNdc=(u_frame.viewProj*vec4f(spW.xyz,1.0)).xy;
      let rxN=oxS*rn;let ryN=oyS*rn;
      hit=cNdc.x+rxN>=tx0&&cNdc.x-rxN<=tx1&&cNdc.y+ryN>=ty0&&cNdc.y-ryN<=ty1;
    }else{
      let rl=spW.xyz-u_frame.camPosTime.xyz;
      let sp=vec3f(dot(rl,rU),dot(rl,uU),dot(rl,fU));
      if(sp.z+rn>=z0&&sp.z-rn<=z1&&sp.x*nL.x+sp.z*nL.y>=-rn&&sp.x*nR.x+sp.z*nR.y>=-rn&&sp.y*nB.x+sp.z*nB.y>=-rn&&sp.y*nT.x+sp.z*nT.y>=-rn){
        let d=sp-clamp(sp,mn,mx);
        hit=dot(d,d)<=rn*rn;
      }
    }
    if(hit&&cn<${CLUSTER_MAX_DECALS}u){
      clusterIndices[bs+cn]=j;
      cn+=1u;
    }
  }
  clusterGrid[${CLUSTER_DECAL_GRID_OFFSET}u+ci]=vec2u(bs,cn);
}`;

const SURFACE_DECAL_WGSL_BODY = `${SURFACE_DECAL_STRUCTS}
@group(3)@binding(11)var<uniform>u_decals:SurfaceDecalUniforms;
struct G4DecalOut{al:vec3f,N:vec3f,rg:f32,mt:f32,em:vec3f};
fn g4DecalMask(pid:u32)->u32{
  let pmLen=u_decals.info.w;
  if(pmLen==0u){return 1u;}
  let pi=pid&0xfffffu;
  let off=u_decals.info.z+pi;
  if(pi<pmLen&&off<arrayLength(&clusterIndices)){return clusterIndices[off];}
  return 1u;
}
fn g4ApplyDecals(wp:vec3f,clipXY:vec2f,clipZ:f32,Ng:vec3f,NIn:vec3f,dx:vec3f,dy:vec3f,alIn:vec3f,rgIn:f32,mtIn:f32,emIn:vec3f,pid:u32)->G4DecalOut{
  var al=alIn;var N=NIn;var rg=rgIn;var mt=mtIn;var em=emIn;
  let tot=min(u_decals.info.x,${DECAL_MAX_UNIFORM}u);
  if(tot==0u){return G4DecalOut(al,N,rg,mt,em);}
  let uv=clamp(clipXY*u_frame.viewport.zw,vec2f(0.0),vec2f(0.999999));
  let zn=max(u_frame.camRightNear.w,0.01);let zf0=max(u_frame.camUpFar.w,zn+1.0);
  let lz=rzLin(clipZ,zn,zf0);
  let m0=clusterGrid[4608u];let m1=clusterGrid[4609u];
  let z0=bitcast<f32>(m0.x);let z1=bitcast<f32>(m0.y);
  let uM=z1>z0&&z0>=0.005;
  let zb=select(zn,z0,uM);let zf=select(zf0,z1,uM);
  let zs=select(31.0/log(max(zf/max(zb,0.01),1.001)),bitcast<f32>(m1.x),uM);
  let wR=vec3f(u_frame.viewProj[0].w,u_frame.viewProj[1].w,u_frame.viewProj[2].w);
  let isOrtho=dot(wR,wR)<1e-8;
  if(!isOrtho&&uM&&m1.y==0u&&lz>zf){return G4DecalOut(al,N,rg,mt,em);}
  let cz=select(select(min(1u+u32(max(log(max(lz/max(zb,0.01),1.0))*zs,0.0)),31u),0u,lz<zb),0u,isOrtho);
  let gridIdx=u_decals.info.y+min(u32(uv.x*16.0),15u)+min(u32(uv.y*9.0),8u)*16u+cz*144u;
  if(gridIdx>=arrayLength(&clusterGrid)){return G4DecalOut(al,N,rg,mt,em);}
  let cl=clusterGrid[gridIdx];
  let cnt=min(cl.y,${CLUSTER_MAX_DECALS}u);
  if(cnt==0u){return G4DecalOut(al,N,rg,mt,em);}
  let rMask=g4DecalMask(pid);
  let p4=vec4f(wp,1.0);
  let aLayers0=textureNumLayers(albedoTex);let aLayers1=textureNumLayers(extAlbedoTex);
  let nLayers0=textureNumLayers(normalTex);let nLayers1=textureNumLayers(extNormalTex);
  let oLayers0=textureNumLayers(ormTex);let oLayers1=textureNumLayers(extOrmTex);
  for(var k=0u;k<cnt;k++){
    let idxPos=cl.x+k;
    if(idxPos>=arrayLength(&clusterIndices)){break;}
    let di=clusterIndices[idxPos];
    if(di>=tot){continue;}
    let d=u_decals.items[di];
    if((rMask&d.layerFlags.z)==0u){continue;}
    let lp=vec3f(dot(d.invRow0,p4),dot(d.invRow1,p4),dot(d.invRow2,p4));
    if(abs(lp.x)>0.5||abs(lp.y)>0.5||abs(lp.z)>0.5){continue;}
    let pAxis=safeNormalize(d.projAxisPriority.xyz,vec3f(0.0,1.0,0.0));
    let angCos=abs(dot(Ng,pAxis));
    let cosF=d.pbrParams.w;
    let loC=min(cosF,0.999);
    let angFade=select(smoothstep(loC,min(loC+0.15,1.0),angCos),1.0,cosF<=-0.999);
    let yFade=1.0-smoothstep(0.42,0.5,abs(lp.y));
    var a=d.albedoOpacity.a*angFade*yFade;
    if(a<=0.001){continue;}
    let fl=d.layerFlags.y;let ly=d.layerFlags.x;let hasTex=ly!=0xffffffffu;let uExt=(fl&16u)!=0u;
    let duv=lp.xz+vec2f(0.5);
    let dux=vec2f(dot(d.invRow0.xyz,dx),dot(d.invRow2.xyz,dx));
    let duy=vec2f(dot(d.invRow0.xyz,dy),dot(d.invRow2.xyz,dy));
    var dAlb=d.albedoOpacity.rgb;
    if(hasTex&&(fl&1u)!=0u&&ly<select(aLayers0,aLayers1,uExt)){
      var sa:vec4f;
      if(uExt){sa=textureSampleGrad(extAlbedoTex,texSampler,duv,ly,dux,duy);}
      else{sa=textureSampleGrad(albedoTex,texSampler,duv,ly,dux,duy);}
      dAlb*=sa.rgb;a*=sa.a;
    }
    a=clamp(a,0.0,1.0);
    if(a<=0.001){continue;}
    al=mix(al,dAlb,a);
    var dOrm=vec4f(1.0);
    if(hasTex&&(fl&4u)!=0u&&ly<select(oLayers0,oLayers1,uExt)){
      if(uExt){dOrm=textureSampleGrad(extOrmTex,texSampler,duv,ly,dux,duy);}
      else{dOrm=textureSampleGrad(ormTex,texSampler,duv,ly,dux,duy);}
    }
    if((fl&32u)!=0u){rg=mix(rg,clamp(d.pbrParams.x*dOrm.g,0.03,0.98),a);}
    if((fl&64u)!=0u){mt=mix(mt,clamp(d.pbrParams.y*dOrm.b,0.0,1.0),a);}
    if(hasTex&&(fl&2u)!=0u&&d.pbrParams.z>0.001&&ly<select(nLayers0,nLayers1,uExt)){
      var sn:vec2f;
      if(uExt){sn=textureSampleGrad(extNormalTex,texSampler,duv,ly,dux,duy).xy;}
      else{sn=textureSampleGrad(normalTex,texSampler,duv,ly,dux,duy).xy;}
      let dxy=sn*2.0-1.0;
      let dn=vec3f(dxy,sqrt(max(1.0-dot(dxy,dxy),0.0025)));
      let dT0=safeNormalize(d.invRow0.xyz,vec3f(1.0,0.0,0.0));
      let dT=safeNormalize(dT0-Ng*dot(dT0,Ng),safeNormalize(cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(Ng.y)>0.9),Ng),vec3f(1.0,0.0,0.0)));
      let dB0=safeNormalize(d.invRow2.xyz,vec3f(0.0,0.0,1.0));
      let dB=cross(Ng,dT)*select(1.0,-1.0,dot(cross(Ng,dT),dB0)<0.0);
      let dNs=d.pbrParams.z;
      let dNw=safeNormalize(dT*(dn.x*dNs)+dB*(dn.y*dNs)+N*max(dn.z,0.05),N);
      N=safeNormalize(mix(N,dNw,a),Ng);
    }
    if((fl&128u)!=0u){
      var dEm=d.emissiveData.rgb;
      if(hasTex&&(fl&8u)!=0u&&(ly+1u)<select(aLayers0,aLayers1,uExt)){
        if(uExt){dEm*=textureSampleGrad(extAlbedoTex,texSampler,duv,ly+1u,dux,duy).rgb;}
        else{dEm*=textureSampleGrad(albedoTex,texSampler,duv,ly+1u,dux,duy).rgb;}
      }
      em=mix(em,dEm,a);
    }
  }
  return G4DecalOut(al,N,rg,mt,em);
}
`;

const TERRAIN_EXTRA_G0 = `@group(0)@binding(2)var albedoTex:texture_2d_array<f32>;@group(0)@binding(3)var normalTex:texture_2d_array<f32>;@group(0)@binding(4)var ormTex:texture_2d_array<f32>;@group(0)@binding(5)var texSampler:sampler;@group(0)@binding(9)var<storage,read>clusterGrid:array<vec2u>;@group(0)@binding(10)var<storage,read>clusterIndices:array<u32>;@group(0)@binding(14)var extAlbedoTex:texture_2d_array<f32>;@group(0)@binding(15)var extNormalTex:texture_2d_array<f32>;@group(0)@binding(16)var extOrmTex:texture_2d_array<f32>;\n`;

const PBR_SHADE_SIG = 'fn shadePbrSurfaceEx(i:PbrVsOut,m:MaterialGpu,Ng:vec3f,N:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f,alIn:vec3f,rgIn:f32,mt:f32,ccIn:f32,crIn:f32,ao:f32,em:vec3f,vT:vec3f,vB:vec3f,hasVT:bool,anMap:vec3f)->vec4f{';
const PBR_SHADE_SIG_DC = 'fn shadePbrSurfaceEx(i:PbrVsOut,m:MaterialGpu,Ng:vec3f,NIn:vec3f,dx:vec3f,dy:vec3f,ux:vec2f,uy:vec2f,alIn:vec3f,rgIn:f32,mtIn:f32,ccIn:f32,crIn:f32,ao:f32,emIn:vec3f,vT:vec3f,vB:vec3f,hasVT:bool,anMap:vec3f)->vec4f{';
const PBR_SHADE_VARS = 'let wp=i.worldPos;var al=alIn;var rg=clamp(rgIn,0.03,0.98);var cc=ccIn;var cr=crIn;';
const PBR_SHADE_VARS_DC = `${PBR_SHADE_VARS}var N=NIn;var mt=mtIn;var em=emIn;if(u_decals.info.x>0u){let g4_dc=g4ApplyDecals(wp,i.clip.xy,i.clip.z,Ng,N,dx,dy,al,rg,mt,em,i.pickId);al=g4_dc.al;N=g4_dc.N;rg=g4_dc.rg;mt=g4_dc.mt;em=g4_dc.em;}`;

/**
 * Inject clustered surface decals (`@group(3) @binding(11) u_decals`) BEFORE lighting into any
 * PBR, skinned, scatter, defineMaterial, culled, meshlet (forward or VisBuffer), or CDLOD terrain shader.
 * Preserves cold startup shader size (0 bytes when off) and all light-cookies / strands / SSSS patch anchors.
 */
export function injectSurfaceDecalsWgsl(code) {
  if (!code || code.includes('fn g4ApplyDecals(')) return code;
  if (code.includes(PBR_SHADE_SIG) && code.includes(PBR_SHADE_VARS)) {
    let out = code
      .replace(PBR_SHADE_SIG, `${SURFACE_DECAL_WGSL_BODY}${PBR_SHADE_SIG_DC}`)
      .replace(PBR_SHADE_VARS, PBR_SHADE_VARS_DC);
    if (out.includes('let base=i.vCol.rgb*m.baseColorRough.rgb*sampleColor.rgb;')) {
      out = out
        .replace('let n=safeNormalize(i.worldNorm,vec3f(0.,1.,0.));', 'let n0=safeNormalize(i.worldNorm,vec3f(0.,1.,0.));var n=n0;var g4_lBase=i.vCol.rgb*m.baseColorRough.rgb*sampleColor.rgb;var g4_lEm=m.emissiveStrength.rgb*m.emissiveStrength.w;if(u_decals.info.x>0u){let g4_ld=g4ApplyDecals(i.worldPos,i.clip.xy,i.clip.z,n0,n,dx,dy,g4_lBase,0.7,0.0,g4_lEm,i.pickId);g4_lBase=g4_ld.al;n=g4_ld.N;g4_lEm=g4_ld.em;}')
        .replace('let base=i.vCol.rgb*m.baseColorRough.rgb*sampleColor.rgb;', 'let base=g4_lBase;')
        .replace('let lit=flux*gloss+base*(indirect+direct)+m.emissiveStrength.rgb*m.emissiveStrength.w;', 'let lit=flux*gloss+base*(indirect+direct)+g4_lEm;');
    }
    return out;
  }
  if (code.includes('fn evalTerrainColor(i: TerrainVsOut) -> vec4f {')) {
    return code
      .replace('fn evalTerrainColor(i: TerrainVsOut) -> vec4f {', `${TERRAIN_EXTRA_G0}${SURFACE_DECAL_WGSL_BODY}fn evalTerrainColor(i: TerrainVsOut) -> vec4f {`)
      .replace(
        '  if (i.tMeta.x > 0.5) { discard; }\n  let N = safeNormalize(i.worldNorm, vec3f(0.0, 1.0, 0.0));',
        '  let g4_dx = dpdx(i.worldPos);\n  let g4_dy = dpdy(i.worldPos);\n  if (i.tMeta.x > 0.5) { discard; }\n  let Ng = safeNormalize(i.worldNorm, vec3f(0.0, 1.0, 0.0));\n  var N = Ng;',
      )
      .replace(
        '  let rg = clamp(mix(u_terrain.biomeLow.w, 0.92, rockW) - snowW * 0.18, 0.08, 0.98);\n  let ao = clamp(0.75 + 0.25 * N.y, 0.25, 1.0);',
        '  var rg = clamp(mix(u_terrain.biomeLow.w, 0.92, rockW) - snowW * 0.18, 0.08, 0.98);\n  var mt = 0.0;\n  var em = vec3f(0.0);\n  if (u_decals.info.x > 0u) {\n    let g4_dc = g4ApplyDecals(wp, i.clip.xy, i.clip.z, Ng, N, g4_dx, g4_dy, al, rg, mt, em, 0u);\n    al = g4_dc.al; N = g4_dc.N; rg = g4_dc.rg; mt = g4_dc.mt; em = g4_dc.em;\n  }\n  let ao = clamp(0.75 + 0.25 * N.y, 0.25, 1.0);',
      )
      .replace('  let F0 = vec3f(0.04);', '  let F0 = mix(vec3f(0.04), al, mt);')
      .replace(
        '  let dirRd = ((vec3f(1.0) - F) * al * INV_PI + F * (dGgx(nh, a) * vGgx(nv, max(nl, 1e-4), a))) * (nl * u_frame.sunDirPower.w * sh) * u_frame.sunColorAmb.rgb;',
        '  let dirRd = ((vec3f(1.0) - F) * (1.0 - mt) * al * INV_PI + F * (dGgx(nh, a) * vGgx(nv, max(nl, 1e-4), a))) * (nl * u_frame.sunDirPower.w * sh) * u_frame.sunColorAmb.rgb;',
      )
      .replace('  let indRd = al * di * (ap * ao);', '  let indRd = (1.0 - mt) * al * di * (ap * ao);')
      .replace('  let rd = applyAerialFog(max(dirRd + indRd, vec3f(0.0)), wp, u_frame);', '  let rd = applyAerialFog(max(dirRd + indRd + em, vec3f(0.0)), wp, u_frame);');
  }
  return code;
}

// Clustered projected OBB decal application reusing 16x9x16 Z-binned tile clusters.
export const DECAL_APPLY_WGSL = `
struct DecalGpu {
  invRow0: vec4f,
  invRow1: vec4f,
  invRow2: vec4f,
  albedoOpacity: vec4f,
  pbrParams: vec4f,
  boundsSphere: vec4f,
  projAxisPriority: vec4f,
  emissiveData: vec4f,
  layerFlags: vec4u,
};

struct DecalApplyResult {
  albedo: vec3f,
  roughness: f32,
  metallic: f32,
  weight: f32,
};

fn decalClusterIndex(screenUv: vec2f, linearZ: f32, nearZ: f32, farZ: f32) -> u32 {
  let tx = min(u32(clamp(screenUv.x, 0.0, 0.9999) * 16.0), 15u);
  let ty = min(u32(clamp(screenUv.y, 0.0, 0.9999) * 9.0), 8u);
  let lz = max(linearZ, nearZ);
  let slice = min(u32(max(log(lz / max(nearZ, 1e-4)) / max(log(farZ / max(nearZ, 1e-4)), 1e-4) * 16.0, 0.0)), 15u);
  return tx + ty * 16u + slice * 144u;
}

fn evalClusteredDecals(
  worldPos: vec3f,
  worldNormal: vec3f,
  screenUv: vec2f,
  linearZ: f32,
  nearZ: f32,
  farZ: f32,
  baseAlbedo: vec3f,
  baseRough: f32,
  baseMetal: f32
) -> DecalApplyResult {
  var albedo = baseAlbedo;
  var rough = baseRough;
  var metal = baseMetal;
  var totalW: f32 = 0.0;

  let cIdx = decalClusterIndex(screenUv, linearZ, nearZ, farZ);
  if (cIdx >= arrayLength(&clusterGrid)) {
    return DecalApplyResult(albedo, rough, metal, 0.0);
  }
  let cl = clusterGrid[cIdx];
  let count = min(cl.y, 32u);
  let p4 = vec4f(worldPos, 1.0);

  for (var i: u32 = 0u; i < count; i++) {
    let idxPos = cl.x + i;
    if (idxPos >= arrayLength(&clusterIndices)) { break; }
    let dIdx = clusterIndices[idxPos];
    if (dIdx >= arrayLength(&decals)) { continue; }
    let d = decals[dIdx];
    let localPos = vec3f(dot(d.invRow0, p4), dot(d.invRow1, p4), dot(d.invRow2, p4));
    if (abs(localPos.x) > 0.5 || abs(localPos.y) > 0.5 || abs(localPos.z) > 0.5) {
      continue;
    }
    let angleCos = dot(worldNormal, normalize(d.projAxisPriority.xyz));
    let angleFade = smoothstep(d.pbrParams.w, min(d.pbrParams.w + 0.25, 1.0), angleCos);
    let edgeFade = clamp((0.5 - max(abs(localPos.x), max(abs(localPos.y), abs(localPos.z)))) * 8.0, 0.0, 1.0);
    let alpha = clamp(d.albedoOpacity.a * angleFade * edgeFade, 0.0, 1.0);
    if (alpha > 1e-4) {
      albedo = mix(albedo, d.albedoOpacity.rgb, alpha);
      rough = mix(rough, d.pbrParams.x, alpha);
      metal = mix(metal, d.pbrParams.y, alpha);
      totalW = max(totalW, alpha);
    }
  }
  return DecalApplyResult(albedo, rough, metal, totalW);
}
`;

// Live deferred screen-space projected OBB decal overlay (reads depth + u_frame, alpha-blends onto rt.hv preserving rt.hv.a).
export const DECAL_OVERLAY_WGSL = `${COMMON_WGSL}${G0_F}
struct DecalGpu {
  invRow0: vec4f,
  invRow1: vec4f,
  invRow2: vec4f,
  albedoOpacity: vec4f,
  pbrParams: vec4f,
  boundsSphere: vec4f,
  projAxisPriority: vec4f,
  emissiveData: vec4f,
  layerFlags: vec4u,
};
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var<storage, read> decals: array<DecalGpu>;
@group(0) @binding(3) var<uniform> u_dcInfo: vec4u;
${POST_VS}
fn unpDecal(uv: vec2f, dz: f32) -> vec3f {
  let h = u_frame.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, dz, 1.0);
  return h.xyz / max(h.w, 1e-6);
}
@fragment fn fs_decal_overlay(i: PostOut) -> @location(0) vec4f {
  let vp = u_frame.viewport.xy;
  let mx = vec2i(vp) - vec2i(1);
  let fp = clamp(vec2i(i.clip.xy), vec2i(0), mx);
  let d0 = textureLoad(depthTex, fp, 0);
  if (d0 <= 1e-6 || u_dcInfo.x == 0u) { return vec4f(0.0); }
  let iv = u_frame.viewport.zw;
  let u0 = (vec2f(fp) + 0.5) * iv;
  let wp = unpDecal(u0, d0);
  let dL = textureLoad(depthTex, max(fp - vec2i(1, 0), vec2i(0)), 0);
  let dR = textureLoad(depthTex, min(fp + vec2i(1, 0), mx), 0);
  let dU = textureLoad(depthTex, max(fp - vec2i(0, 1), vec2i(0)), 0);
  let dD = textureLoad(depthTex, min(fp + vec2i(0, 1), mx), 0);
  let np = u_frame.camRightNear.w;
  let fpl = u_frame.camUpFar.w;
  let z0 = rzLin(d0, np, fpl);
  let zL = select(fpl, rzLin(dL, np, fpl), dL > 1e-6);
  let zR = select(fpl, rzLin(dR, np, fpl), dR > 1e-6);
  let zU = select(fpl, rzLin(dU, np, fpl), dU > 1e-6);
  let zD = select(fpl, rzLin(dD, np, fpl), dD > 1e-6);
  let dx = select(wp - unpDecal(u0 - vec2f(iv.x, 0.0), dL), unpDecal(u0 + vec2f(iv.x, 0.0), dR) - wp, abs(zR - z0) < abs(zL - z0));
  let dy = select(wp - unpDecal(u0 - vec2f(0.0, iv.y), dU), unpDecal(u0 + vec2f(0.0, iv.y), dD) - wp, abs(zD - z0) < abs(zU - z0));
  let viewDir = safeNormalize(u_frame.camPosTime.xyz - wp, vec3f(0.0, 0.0, 1.0));
  var N = safeNormalize(cross(dy, dx), viewDir);
  if (dot(N, viewDir) < 0.0) { N = -N; }
  let p4 = vec4f(wp, 1.0);
  let cnt = min(u_dcInfo.x, arrayLength(&decals));
  var col = vec3f(0.0);
  var alphaAcc: f32 = 0.0;
  for (var k: u32 = 0u; k < cnt; k++) {
    let d = decals[k];
    let lp = vec3f(dot(d.invRow0, p4), dot(d.invRow1, p4), dot(d.invRow2, p4));
    if (abs(lp.x) > 0.5 || abs(lp.y) > 0.5 || abs(lp.z) > 0.5) { continue; }
    let angleCos = dot(N, safeNormalize(d.projAxisPriority.xyz, vec3f(0.0, 1.0, 0.0)));
    let angleFade = smoothstep(d.pbrParams.w, min(d.pbrParams.w + 0.25, 1.0), angleCos);
    let edgeFade = clamp((0.5 - max(abs(lp.x), max(abs(lp.y), abs(lp.z)))) * 8.0, 0.0, 1.0);
    let a = clamp(d.albedoOpacity.a * angleFade * edgeFade, 0.0, 1.0);
    if (a > 1e-4) {
      col = mix(col, d.albedoOpacity.rgb, a);
      alphaAcc = 1.0 - (1.0 - alphaAcc) * (1.0 - a);
    }
  }
  if (alphaAcc <= 1e-4) { return vec4f(0.0); }
  let sunDir = safeNormalize(u_frame.sunDirPower.xyz, vec3f(0.4, 0.6, 0.7));
  let ndl = max(dot(N, sunDir), 0.0);
  let lit = u_frame.sunColorAmb.rgb * (u_frame.sunDirPower.w * ndl * (1.0 / PI)) + u_frame.skyHorizon.rgb * max(u_frame.sunColorAmb.w, 0.15);
  return vec4f(max(col * lit, vec3f(0.0)), alphaAcc);
}
`;

// Live deferred Heitz (2016) LTC area light overlay (rect/disk/tube additive pass onto rt.hv preserving rt.hv.a).
export const LTC_AREA_OVERLAY_WGSL = `${COMMON_WGSL}${G0_F}
${LTC_AREA_LIGHT_WGSL}
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var opaqueTex: texture_2d<f32>;
@group(0) @binding(3) var ltc1Tex: texture_2d<f32>;
@group(0) @binding(4) var ltc2Tex: texture_2d<f32>;
@group(0) @binding(5) var ltcSamp: sampler;
@group(0) @binding(6) var<storage, read> areaLights: array<AreaLightGpu>;
@group(0) @binding(7) var<uniform> u_alInfo: vec4u;
${POST_VS}
fn unpArea(uv: vec2f, dz: f32) -> vec3f {
  let h = u_frame.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, dz, 1.0);
  return h.xyz / max(h.w, 1e-6);
}
@fragment fn fs_area_lights(i: PostOut) -> @location(0) vec4f {
  let vp = u_frame.viewport.xy;
  let mx = vec2i(vp) - vec2i(1);
  let fp = clamp(vec2i(i.clip.xy), vec2i(0), mx);
  let d0 = textureLoad(depthTex, fp, 0);
  if (d0 <= 1e-6 || u_alInfo.x == 0u) { return vec4f(0.0); }
  let iv = u_frame.viewport.zw;
  let u0 = (vec2f(fp) + 0.5) * iv;
  let wp = unpArea(u0, d0);
  let dL = textureLoad(depthTex, max(fp - vec2i(1, 0), vec2i(0)), 0);
  let dR = textureLoad(depthTex, min(fp + vec2i(1, 0), mx), 0);
  let dU = textureLoad(depthTex, max(fp - vec2i(0, 1), vec2i(0)), 0);
  let dD = textureLoad(depthTex, min(fp + vec2i(0, 1), mx), 0);
  let np = u_frame.camRightNear.w;
  let fpl = u_frame.camUpFar.w;
  let z0 = rzLin(d0, np, fpl);
  let zL = select(fpl, rzLin(dL, np, fpl), dL > 1e-6);
  let zR = select(fpl, rzLin(dR, np, fpl), dR > 1e-6);
  let zU = select(fpl, rzLin(dU, np, fpl), dU > 1e-6);
  let zD = select(fpl, rzLin(dD, np, fpl), dD > 1e-6);
  let dx = select(wp - unpArea(u0 - vec2f(iv.x, 0.0), dL), unpArea(u0 + vec2f(iv.x, 0.0), dR) - wp, abs(zR - z0) < abs(zL - z0));
  let dy = select(wp - unpArea(u0 - vec2f(0.0, iv.y), dU), unpArea(u0 + vec2f(0.0, iv.y), dD) - wp, abs(zD - z0) < abs(zU - z0));
  let V = safeNormalize(u_frame.camPosTime.xyz - wp, vec3f(0.0, 0.0, 1.0));
  var N = safeNormalize(cross(dy, dx), V);
  if (dot(N, V) < 0.0) { N = -N; }
  let dSc = max(u_frame.timeInfo.zw, vec2f(0.5));
  let baseRad = max(textureSampleLevel(opaqueTex, ltcSamp, i.uv * dSc, 0.0).rgb, vec3f(0.0));
  let baseLuma = max(dot(baseRad, vec3f(0.2126, 0.7152, 0.0722)), 0.04);
  let surfAlbedo = clamp((baseRad / (baseLuma + 0.35)) * 0.65 + vec3f(0.18), vec3f(0.08), vec3f(0.92));
  let cnt = min(u_alInfo.x, arrayLength(&areaLights));
  var acc = vec3f(0.0);
  for (var k: u32 = 0u; k < cnt; k++) {
    acc += evalLtcAreaLight(areaLights[k], wp, N, V, surfAlbedo, vec3f(0.04), 0.42, 0.0, ltc1Tex, ltc2Tex, ltcSamp);
  }
  return vec4f(max(acc, vec3f(0.0)), 1.0);
}
`;

function areaCross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function areaNorm3(v, fb) {
  if (!v || v.length < 3) return fb;
  const x = Number(v[0]), y = Number(v[1]), z = Number(v[2]);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return fb;
  const l = Math.hypot(x, y, z);
  return l > 1e-8 ? [x / l, y / l, z / l] : fb;
}
function areaOrtho(v, axis, fb) {
  const d = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
  const p = [v[0] - axis[0] * d, v[1] - axis[1] * d, v[2] - axis[2] * d];
  if (Math.hypot(p[0], p[1], p[2]) > 1e-6) return areaNorm3(p, fb);
  const d2 = fb[0] * axis[0] + fb[1] * axis[1] + fb[2] * axis[2];
  const p2 = [fb[0] - axis[0] * d2, fb[1] - axis[1] * d2, fb[2] - axis[2] * d2];
  return areaNorm3(p2, Math.abs(axis[0]) > 0.9 ? [0, 0, 1] : [1, 0, 0]);
}

function areaPerspective01(fovY, near, far) {
  const f = 1 / Math.tan(fovY * 0.5), nf = 1 / (near - far), out = new Float32Array(16);
  out[0] = out[5] = f; out[10] = far * nf; out[11] = -1; out[14] = near * far * nf;
  return out;
}

/** Normalize any area light descriptor (from scene.addAreaLight or setAreaLights). Returns null when disabled. */
export function normalizeAreaLightSpec(lt) {
  if (!lt || typeof lt !== 'object' || lt.enabled === false) return null;
  const rawShape = lt.shape ?? (lt.type && lt.type !== 'area' ? lt.type : 'rect');
  const shape = String(rawShape).trim().toLowerCase();
  const kind = shape === 'disk' ? 1 : shape === 'tube' ? 2 : 0;
  const p = lt.pos ?? lt.position ?? [0, 2, 0];
  const pos = [Number(p[0]) || 0, Number(p[1]) || 0, Number(p[2]) || 0];
  const color = lt.color != null ? parseColorLinear(lt.color, [1, 1, 1]) : [1, 1, 1];
  const rawI = lt.intensity === undefined ? 10.0 : Number(lt.intensity);
  const intensity = Number.isFinite(rawI) && rawI >= 0 ? rawI : 10.0;
  const rawDir = lt.dir ?? lt.direction ?? lt.normal;
  const hasDir = rawDir != null, hasRight = lt.right != null, hasUp = lt.up != null;
  let dir, right, up;
  if (!hasDir && hasRight && hasUp) {
    right = areaNorm3(lt.right, [1, 0, 0]);
    up = areaOrtho(areaNorm3(lt.up, [0, 0, 1]), right, Math.abs(right[1]) > 0.9 ? [0, 0, 1] : [0, 1, 0]);
    dir = areaNorm3(areaCross3(right, up), [0, -1, 0]);
  } else if (!hasDir && hasRight) {
    right = areaNorm3(lt.right, [1, 0, 0]);
    dir = areaOrtho([0, -1, 0], right, [0, 0, -1]);
    up = areaNorm3(areaCross3(dir, right), [0, 0, 1]);
  } else {
    dir = areaNorm3(rawDir, [0, -1, 0]);
    if (hasRight) {
      right = areaOrtho(areaNorm3(lt.right, [1, 0, 0]), dir, Math.abs(dir[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0]);
      up = areaNorm3(areaCross3(dir, right), [0, 0, 1]);
    } else {
      const defUp = Math.abs(dir[1]) > 0.98 ? [0, 0, 1] : [0, 1, 0];
      up = areaOrtho(hasUp ? areaNorm3(lt.up, defUp) : defUp, dir, defUp);
      right = areaNorm3(areaCross3(up, dir), [1, 0, 0]);
    }
  }
  const hw = kind === 1
    ? Math.max(Number(lt.radius ?? ((lt.width ?? 1) * 0.5)) || 0.5, 0.01)
    : kind === 2
      ? Math.max(Number(lt.halfLength ?? ((lt.length ?? lt.width ?? 2) * 0.5)) || 0.5, 0.01)
      : Math.max(Number(lt.halfWidth ?? ((lt.width ?? 2) * 0.5)) || 0.5, 0.01);
  const hh = kind === 2
    ? Math.max(Number(lt.radius ?? 0.1) || 0.02, 0.01)
    : kind === 1
      ? hw
      : Math.max(Number(lt.halfHeight ?? ((lt.height ?? lt.width ?? 1) * 0.5)) || 0.5, 0.01);
  const rawRange = lt.range != null ? Number(lt.range) : 0;
  const range = Number.isFinite(rawRange) && rawRange > 0 ? rawRange : 0;
  return {
    kind,
    shape: kind === 1 ? 'disk' : kind === 2 ? 'tube' : 'rect',
    pos,
    color,
    intensity,
    dir,
    right,
    up,
    hw,
    hh,
    range,
    twoSided: Boolean(lt.twoSided),
    castShadow: Boolean(lt.castShadow),
    layerMask: lt.layerMask == null ? 1 : (lt.layerMask >>> 0),
  };
}

export function packAreaLights(lights = [], rteOrigin = null) {
  const ox = rteOrigin?.[0] ?? 0, oy = rteOrigin?.[1] ?? 0, oz = rteOrigin?.[2] ?? 0;
  const active = [];
  for (let i = 0; i < (lights?.length ?? 0); i++) {
    const sp = normalizeAreaLightSpec(lights[i]);
    if (sp) active.push(sp);
  }
  const count = active.length;
  const f32 = new Float32Array(Math.max(1, count) * 16);
  for (let i = 0; i < count; i++) {
    const sp = active[i];
    const o = i * 16;
    f32[o + 0] = sp.pos[0] - ox; f32[o + 1] = sp.pos[1] - oy; f32[o + 2] = sp.pos[2] - oz; f32[o + 3] = sp.kind;
    f32[o + 4] = sp.color[0]; f32[o + 5] = sp.color[1]; f32[o + 6] = sp.color[2]; f32[o + 7] = sp.intensity;
    f32[o + 8] = sp.right[0]; f32[o + 9] = sp.right[1]; f32[o + 10] = sp.right[2]; f32[o + 11] = sp.hw;
    f32[o + 12] = sp.up[0]; f32[o + 13] = sp.up[1]; f32[o + 14] = sp.up[2]; f32[o + 15] = sp.hh;
  }
  return { f32, count };
}

/**
 * Pack up to 64 enabled area lights into a single 6160-byte uniform block (`<= 16 KB` guaranteed WebGPU 1.0 limit),
 * optionally claiming soft-shadow slices from the shared 12 local lamp shadow slots (`shadowCtx`).
 */
export function packSurfaceAreaLights(lights = [], rteOrigin = null, shadowCtx = null, outBuffer = null) {
  const buffer = outBuffer && outBuffer.byteLength >= SURFACE_AREA_LIGHTS_UNIFORM_BYTES
    ? outBuffer
    : new ArrayBuffer(SURFACE_AREA_LIGHTS_UNIFORM_BYTES);
  const f32 = new Float32Array(buffer);
  const u32 = new Uint32Array(buffer);
  f32.fill(0);
  const ox = Number(rteOrigin?.[0]) || 0, oy = Number(rteOrigin?.[1]) || 0, oz = Number(rteOrigin?.[2]) || 0;
  let count = 0;
  let shadowCount = 0;
  let slice = shadowCtx ? (shadowCtx.startSlice | 0) : 0;
  const maxSlices = shadowCtx ? (shadowCtx.maxSlices ?? 12) : 0;
  const maxAreaSh = shadowCtx ? (shadowCtx.maxAreaShadows ?? MAX_AREA_LIGHT_SHADOWS) : 0;

  for (let i = 0; i < (lights?.length ?? 0); i++) {
    const sp = normalizeAreaLightSpec(lights[i]);
    if (!sp) continue;
    if (count >= MAX_SURFACE_AREA_LIGHTS) {
      warnOnce(`Area lights truncated to ${MAX_SURFACE_AREA_LIGHTS}: surface uniform block holds at most ${MAX_SURFACE_AREA_LIGHTS} enabled area lights.`);
      break;
    }
    const cx = sp.pos[0] - ox, cy = sp.pos[1] - oy, cz = sp.pos[2] - oz;
    const o = 4 + count * SURFACE_AREA_LIGHT_STRIDE;
    f32[o + 0] = cx; f32[o + 1] = cy; f32[o + 2] = cz; f32[o + 3] = sp.kind;
    f32[o + 4] = sp.color[0]; f32[o + 5] = sp.color[1]; f32[o + 6] = sp.color[2]; f32[o + 7] = sp.intensity;
    f32[o + 8] = sp.right[0]; f32[o + 9] = sp.right[1]; f32[o + 10] = sp.right[2]; f32[o + 11] = sp.hw;
    f32[o + 12] = sp.up[0]; f32[o + 13] = sp.up[1]; f32[o + 14] = sp.up[2]; f32[o + 15] = sp.hh;
    f32[o + 16] = sp.dir[0]; f32[o + 17] = sp.dir[1]; f32[o + 18] = sp.dir[2]; f32[o + 19] = sp.range;
    let shSlice = 0;
    const ext = Math.max(sp.hw, sp.hh);
    const softness = clamp(ext * 0.85, 0.12, 1.8);
    if (sp.castShadow && shadowCtx?.matrices) {
      if (shadowCount < maxAreaSh && slice < maxSlices) {
        const pullback = Math.max(ext * 0.85, 0.25);
        const ex = cx - sp.dir[0] * pullback;
        const ey = cy - sp.dir[1] * pullback;
        const ez = cz - sp.dir[2] * pullback;
        const near = Math.max(0.05, pullback * 0.92);
        const area = Math.max(sp.hw * sp.hh * 4, 0.25);
        const effRange = sp.range > 0 ? sp.range : clamp(Math.sqrt(Math.max(sp.intensity, 1) * area / 0.004), 12, 80);
        const far = pullback + effRange;
        const proj = areaPerspective01(2.25, near, far);
        const view = mat4.lookAt([ex, ey, ez], [ex + sp.dir[0], ey + sp.dir[1], ez + sp.dir[2]], sp.up);
        shadowCtx.matrices.set(mat4.multiply(proj, view), slice * 16);
        if (shadowCtx.sliceMasks) shadowCtx.sliceMasks[slice] = sp.layerMask;
        shSlice = slice + 1;
        slice++;
        shadowCount++;
      } else {
        warnOnce(`Area light shadow skipped: local shadow budget is full (up to ${maxAreaSh} shadow-casting area lights sharing the ${maxSlices} local lamp shadow slots).`);
      }
    }
    f32[o + 20] = sp.twoSided ? 1.0 : 0.0;
    f32[o + 21] = shSlice;
    f32[o + 22] = softness;
    f32[o + 23] = 1.0;
    count++;
  }
  u32[0] = count;
  u32[1] = shadowCount;
  return { buffer, f32, u32, count, shadowCount, usedSlices: slice };
}

function cpuClipHorizon(verts) {
  const out = [];
  const n = verts.length;
  for (let k = 0; k < n; k++) {
    const a = verts[k];
    const b = verts[(k + 1) % n];
    const aIn = a[2] >= 0;
    const bIn = b[2] >= 0;
    if (aIn) {
      out.push(a);
      if (!bIn) {
        const t = a[2] / Math.max(a[2] - b[2], 1e-6);
        out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0]);
      }
    } else if (bIn) {
      const t = -a[2] / Math.max(b[2] - a[2], 1e-6);
      out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0]);
    }
  }
  return out;
}

function cpuEdgeVec(v1, v2) {
  const x = clamp(v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2], -0.9999, 0.9999);
  const y = Math.abs(x);
  const a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
  const b = 3.4175940 + (4.1616724 + y) * y;
  let v = a / Math.max(b, 1e-5);
  if (x <= 0) v = 0.5 / Math.sqrt(Math.max(1.0 - x * x, 1e-6)) - v;
  const c = areaCross3(v1, v2);
  return [c[0] * v, c[1] * v, c[2] * v];
}

function cpuIntegratePoly(verts) {
  if (verts.length < 3) return 0;
  const normV = verts.map((v) => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return l > 1e-12 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 0, 1];
  });
  let fz = 0;
  for (let k = 0; k < normV.length; k++) {
    fz += cpuEdgeVec(normV[k], normV[(k + 1) % normV.length])[2];
  }
  return clamp(Math.abs(fz), 0, 1);
}

/** Exact CPU reference matching surface-shader Heitz LTC area-light evaluation (horizon-clipped). */
export function evaluateAreaLightCpu(lt, surf) {
  const sp = normalizeAreaLightSpec(lt);
  if (!sp || sp.intensity <= 0) return [0, 0, 0];
  const wp = surf.pos ?? [0, 0, 0];
  const N = areaNorm3(surf.normal, [0, 1, 0]);
  const V = areaNorm3(surf.view, [0, 0, 1]);
  const al = surf.albedo ?? [0.8, 0.8, 0.8];
  const rg = clamp(Number(surf.roughness ?? 0.5), 0.03, 0.98);
  const mt = clamp(Number(surf.metallic ?? 0.0), 0.0, 1.0);
  const rel = [wp[0] - sp.pos[0], wp[1] - sp.pos[1], wp[2] - sp.pos[2]];

  if (!sp.twoSided && (rel[0] * sp.dir[0] + rel[1] * sp.dir[1] + rel[2] * sp.dir[2]) <= 1e-5) return [0, 0, 0];

  // Closest-point range attenuation
  let dist = 0;
  if (sp.kind === 0) {
    const u = clamp(rel[0] * sp.right[0] + rel[1] * sp.right[1] + rel[2] * sp.right[2], -sp.hw, sp.hw);
    const v = clamp(rel[0] * sp.up[0] + rel[1] * sp.up[1] + rel[2] * sp.up[2], -sp.hh, sp.hh);
    dist = Math.hypot(rel[0] - sp.right[0] * u - sp.up[0] * v, rel[1] - sp.right[1] * u - sp.up[1] * v, rel[2] - sp.right[2] * u - sp.up[2] * v);
  } else if (sp.kind === 1) {
    const pu = rel[0] * sp.right[0] + rel[1] * sp.right[1] + rel[2] * sp.right[2];
    const pv = rel[0] * sp.up[0] + rel[1] * sp.up[1] + rel[2] * sp.up[2];
    const pr = Math.hypot(pu, pv);
    const sc = pr > sp.hw && pr > 1e-6 ? sp.hw / pr : 1;
    dist = Math.hypot(rel[0] - sp.right[0] * pu * sc - sp.up[0] * pv * sc, rel[1] - sp.right[1] * pu * sc - sp.up[1] * pv * sc, rel[2] - sp.right[2] * pu * sc - sp.up[2] * pv * sc);
  } else {
    const u = clamp(rel[0] * sp.right[0] + rel[1] * sp.right[1] + rel[2] * sp.right[2], -sp.hw, sp.hw);
    dist = Math.max(0, Math.hypot(rel[0] - sp.right[0] * u, rel[1] - sp.right[1] * u, rel[2] - sp.right[2] * u) - sp.hh);
  }
  let rangeAtten = 1;
  if (sp.range > 0) {
    if (dist >= sp.range) return [0, 0, 0];
    const r2 = (dist / sp.range) * (dist / sp.range);
    const wn = Math.max(1 - r2 * r2, 0);
    rangeAtten = wn * wn;
  }

  let ax = sp.right, ay = sp.up, hw = sp.hw, hh = sp.hh;
  if (sp.kind === 1) {
    hw *= 0.8862269;
    hh *= 0.8862269;
  } else if (sp.kind === 2) {
    const ortho = areaCross3(sp.right, [-rel[0], -rel[1], -rel[2]]);
    ay = Math.hypot(ortho[0], ortho[1], ortho[2]) > 1e-5 ? areaNorm3(ortho, sp.up) : sp.up;
  }
  const ex = [ax[0] * hw, ax[1] * hw, ax[2] * hw];
  const ey = [ay[0] * hh, ay[1] * hh, ay[2] * hh];
  const corners = [
    [sp.pos[0] - ex[0] - ey[0] - wp[0], sp.pos[1] - ex[1] - ey[1] - wp[1], sp.pos[2] - ex[2] - ey[2] - wp[2]],
    [sp.pos[0] + ex[0] - ey[0] - wp[0], sp.pos[1] + ex[1] - ey[1] - wp[1], sp.pos[2] + ex[2] - ey[2] - wp[2]],
    [sp.pos[0] + ex[0] + ey[0] - wp[0], sp.pos[1] + ex[1] + ey[1] - wp[1], sp.pos[2] + ex[2] + ey[2] - wp[2]],
    [sp.pos[0] - ex[0] + ey[0] - wp[0], sp.pos[1] - ex[1] + ey[1] - wp[1], sp.pos[2] - ex[2] + ey[2] - wp[2]],
  ];

  const nvRaw = N[0] * V[0] + N[1] * V[1] + N[2] * V[2];
  const vProj = [V[0] - N[0] * nvRaw, V[1] - N[1] * nvRaw, V[2] - N[2] * nvRaw];
  const fb = areaCross3(Math.abs(N[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0], N);
  const T1 = Math.hypot(vProj[0], vProj[1], vProj[2]) > 1e-4 ? areaNorm3(vProj, [1, 0, 0]) : areaNorm3(fb, [1, 0, 0]);
  const T2 = areaCross3(N, T1);
  const q = corners.map((d) => [
    d[0] * T1[0] + d[1] * T1[1] + d[2] * T1[2],
    d[0] * T2[0] + d[1] * T2[1] + d[2] * T2[2],
    d[0] * N[0] + d[1] * N[1] + d[2] * N[2],
  ]);

  const clipped = cpuClipHorizon(q);
  if (clipped.length < 3) return [0, 0, 0];
  const diffIrr = cpuIntegratePoly(clipped);

  const c = evalAnalyticalLtcCoeffs(rg, Math.max(nvRaw, 1e-4));
  const [m00, m02, m20, m22, norm, fresnel] = c;
  const specPoly = cpuClipHorizon(clipped.map((p) => [m00 * p[0] + m02 * p[2], p[1], m20 * p[0] + m22 * p[2]]));
  const specIrr = cpuIntegratePoly(specPoly);

  const F0 = [0.04 * (1 - mt) + al[0] * mt, 0.04 * (1 - mt) + al[1] * mt, 0.04 * (1 - mt) + al[2] * mt];
  const scale = sp.intensity * rangeAtten;
  return [0, 1, 2].map((ch) => {
    const spBrdf = F0[ch] * Math.max(norm - fresnel, 0) + fresnel;
    const dfBrdf = Math.max(1 - spBrdf, 0) * (1 - mt) * al[ch];
    return sp.color[ch] * scale * (spBrdf * specIrr + dfBrdf * diffIrr);
  });
}

function buildSurfaceAreaLightWgsl(useLut) {
  const lutBinding = useLut ? '@group(3)@binding(10)var t_ltcTable:texture_2d_array<f32>;\n' : '';
  const lutFn = useLut
    ? `fn alLtcCoeffs(rg:f32,nv:f32)->AlLtc{let uv=vec2f(clamp(rg,0.02,1.0),sqrt(clamp(1.0-clamp(nv,0.0,1.0),0.0,1.0)))*(63.0/64.0)+vec2f(0.5/64.0);return AlLtc(textureSampleLevel(t_ltcTable,hdriSampler,uv,0,0.0),textureSampleLevel(t_ltcTable,hdriSampler,uv,1,0.0));}`
    : `fn alLtcCoeffs(rgIn:f32,nvIn:f32)->AlLtc{let r=clamp(rgIn,0.02,1.0);let ct=clamp(nvIn,0.001,1.0);let st=sqrt(max(1.0-ct*ct,0.0));let off=r*r*(0.29+0.71*r);let dx=-st*(1.0-off);let dz=ct*(1.0-off)+off;let invL=inverseSqrt(max(dx*dx+dz*dz,1e-12));let sD=-dx*invL;let cD=dz*invL;let a=max(r*r,0.025);let c0=1.0-r;let c1=r*-0.0275+0.0425;let c2=r*-0.572+1.04;let c3=r*0.022-0.04;let ka=min(c0*c0,exp2(-9.28*ct))*c0+c1;let sF=clamp(-1.04*ka+c2,0.0,1.0);let bF=clamp(1.04*ka+c3,0.0,1.0);let nm=clamp(sF+bF,0.01,1.0);return AlLtc(vec4f(cD,sD,-a*sD,a*cD),vec4f(nm,clamp(bF,0.0,nm),clamp(0.5+0.5*ct,0.0,1.0),1.0));}`;
  return `struct SurfaceAreaLightGpu{posKind:vec4f,colorIntensity:vec4f,rightHalfW:vec4f,upHalfH:vec4f,dirRange:vec4f,extra:vec4f};
struct SurfaceAreaLightsUniform{countFlags:vec4u,lights:array<SurfaceAreaLightGpu,64>};
@group(3)@binding(9)var<uniform>u_areaLights:SurfaceAreaLightsUniform;
${lutBinding}struct AlLtc{t1:vec4f,t2:vec4f};
var<private> g4_alSp:vec3f=vec3f(0.0);
${lutFn}
fn alEdgeVec(v1:vec3f,v2:vec3f)->vec3f{let x=clamp(dot(v1,v2),-0.9999,0.9999);let y=abs(x);let a=0.8543985+(0.4965155+0.0145206*y)*y;let b=3.4175940+(4.1616724+y)*y;let v=a/max(b,1e-5);return cross(v1,v2)*select(0.5*inverseSqrt(max(1.0-x*x,1e-6))-v,v,x>0.0);}
fn ltcClipHorizon(qIn:array<vec3f,4>,outV:ptr<function,array<vec3f,6>>)->u32{var q=qIn;var n=0u;for(var k=0u;k<4u;k++){let a=q[k];let b=q[(k+1u)&3u];let aI=a.z>=0.0;let bI=b.z>=0.0;if(aI){if(n<6u){(*outV)[n]=a;n+=1u;}if(!bI&&n<6u){(*outV)[n]=mix(a,b,a.z/max(a.z-b.z,1e-6));n+=1u;}}else if(bI&&n<6u){(*outV)[n]=mix(a,b,-a.z/max(b.z-a.z,1e-6));n+=1u;}}return n;}
fn alClipPoly6(inV:array<vec3f,6>,inN:u32,outV:ptr<function,array<vec3f,7>>)->u32{var v=inV;var n=0u;for(var k=0u;k<inN;k++){let a=v[k];let b=v[select(k+1u,0u,k+1u>=inN)];let aI=a.z>=0.0;let bI=b.z>=0.0;if(aI){if(n<7u){(*outV)[n]=a;n+=1u;}if(!bI&&n<7u){(*outV)[n]=mix(a,b,a.z/max(a.z-b.z,1e-6));n+=1u;}}else if(bI&&n<7u){(*outV)[n]=mix(a,b,-a.z/max(b.z-a.z,1e-6));n+=1u;}}return n;}
fn alIntegrate6(inV:array<vec3f,6>,n:u32)->f32{if(n<3u){return 0.0;}var v=inV;for(var k=0u;k<n;k++){let l2=dot(v[k],v[k]);v[k]=select(vec3f(0.0,0.0,1.0),v[k]*inverseSqrt(max(l2,1e-12)),l2>1e-12);}var fz=0.0;for(var k=0u;k<n;k++){fz+=alEdgeVec(v[k],v[select(k+1u,0u,k+1u>=n)]).z;}return clamp(abs(fz),0.0,1.0);}
fn alIntegrate7(inV:array<vec3f,7>,n:u32)->f32{if(n<3u){return 0.0;}var v=inV;for(var k=0u;k<n;k++){let l2=dot(v[k],v[k]);v[k]=select(vec3f(0.0,0.0,1.0),v[k]*inverseSqrt(max(l2,1e-12)),l2>1e-12);}var fz=0.0;for(var k=0u;k<n;k++){fz+=alEdgeVec(v[k],v[select(k+1u,0u,k+1u>=n)]).z;}return clamp(abs(fz),0.0,1.0);}
fn alEvalSpecClipped(clipped:array<vec3f,6>,n:u32,t1:vec4f)->f32{var cl=clipped;let minv=mat3x3f(vec3f(t1.x,0.0,t1.z),vec3f(0.0,1.0,0.0),vec3f(t1.y,0.0,t1.w));var xf:array<vec3f,6>;for(var k=0u;k<n;k++){xf[k]=minv*cl[k];}var sc:array<vec3f,7>;let sn=alClipPoly6(xf,n,&sc);return alIntegrate7(sc,sn);}
fn evalAreaShadow(wp:vec3f,Ng:vec3f,lt:SurfaceAreaLightGpu,fc:vec2f)->f32{if(!G4_LAMP_SHADOWS||lt.extra.y<0.5){return 1.0;}let idx=min(u32(round(lt.extra.y))-1u,11u);let sc=localShadowMats[idx]*vec4f(wp+Ng*0.015,1.0);if(sc.w<=1e-4){return 1.0;}let sp=sc.xyz/sc.w;let su=vec2f(sp.x*0.5+0.5,0.5-sp.y*0.5);let mg=min(min(su.x,1.0-su.x),min(su.y,1.0-su.y));if(mg<=0.002||sp.z<=0.0||sp.z>=1.0){return 1.0;}let rd=clamp(sp.z-0.0008,0.0,1.0);let fr=clamp((lt.extra.z/max(sc.w,0.5))*0.06,2.0/512.0,12.0/512.0);let ra=ign(fc)*TWO_PI;let ca=cos(ra)*fr;let sa=sin(ra)*fr;var sm=0.0;for(var k=0u;k<8u;k++){sm+=textureSampleCompareLevel(localShadowMap,shadowSampler,cUv(su+rot2(VOGEL8[k],ca,sa)),i32(idx),rd);}return mix(1.0,sm*0.125,smoothstep(0.002,0.06,mg));}
fn evalSurfaceAreaLights(wp:vec3f,Ng:vec3f,N:vec3f,V:vec3f,bp:BrdfPrep,recSh:bool,fc:vec2f)->vec3f{
g4_alSp=vec3f(0.0);let cnt=min(u_areaLights.countFlags.x,64u);if(cnt==0u){return vec3f(0.0);}
let ltc=alLtcCoeffs(bp.rg,bp.nv);let vP=V-N*dot(V,N);let vp2=dot(vP,vP);let fbT=cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(N.y)>0.9),N);let T1=select(safeNormalize(fbT,vec3f(1.0,0.0,0.0)),vP*inverseSqrt(max(vp2,1e-12)),vp2>1e-8);let T2=cross(N,T1);let tang=transpose(mat3x3f(T1,T2,N));
var spF0=bp.F0;if(G4_KHR_EXT&&bp.irK>0.001){spF0=mix(spF0,bp.irF,bp.irK);}
let spBrdf=(spF0*max(ltc.t2.x-ltc.t2.y,0.0)+vec3f(bp.f90*ltc.t2.y))*bp.ms;
let dfBrdf=max(vec3f(1.0)-clamp(spBrdf,vec3f(0.0),vec3f(1.0)),vec3f(0.0))*(1.0-bp.mt)*bp.al;
var ccLtc=AlLtc(vec4f(1.0,0.0,0.0,1.0),vec4f(1.0,0.0,1.0,1.0));var ccTang=tang;
if(G4_COAT&&bp.cc>0.005){ccLtc=alLtcCoeffs(sqrt(bp.ca),bp.nvC);let cvP=V-bp.Nc*dot(V,bp.Nc);let cvp2=dot(cvP,cvP);let cfb=cross(select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(bp.Nc.y)>0.9),bp.Nc);let cT1=select(safeNormalize(cfb,vec3f(1.0,0.0,0.0)),cvP*inverseSqrt(max(cvp2,1e-12)),cvp2>1e-8);ccTang=transpose(mat3x3f(cT1,cross(bp.Nc,cT1),bp.Nc));}
var acc=vec3f(0.0);
for(var k=0u;k<cnt;k++){
let lt=u_areaLights.lights[k];let pw=lt.colorIntensity.w;if(pw<=1e-5){continue;}
let c=lt.posKind.xyz;let rel=wp-c;let twoSided=lt.extra.x>0.5;
if(!twoSided&&dot(rel,lt.dirRange.xyz)<=1e-5){continue;}
let kind=u32(round(max(lt.posKind.w,0.0)));let ax=lt.rightHalfW.xyz;let ay=lt.upHalfH.xyz;let hw0=lt.rightHalfW.w;let hh0=lt.upHalfH.w;
var rAtt=1.0;let rng=lt.dirRange.w;
if(rng>0.0){var dist=0.0;if(kind==0u){let u=clamp(dot(rel,ax),-hw0,hw0);let v=clamp(dot(rel,ay),-hh0,hh0);dist=length(rel-ax*u-ay*v);}else if(kind==1u){let pu=dot(rel,ax);let pv=dot(rel,ay);let pr=length(vec2f(pu,pv));let sc=select(1.0,hw0/max(pr,1e-6),pr>hw0);dist=length(rel-ax*(pu*sc)-ay*(pv*sc));}else{let u=clamp(dot(rel,ax),-hw0,hw0);dist=max(length(rel-ax*u)-hh0,0.0);}if(dist>=rng){continue;}let r2=(dist/rng)*(dist/rng);let wn=max(1.0-r2*r2,0.0);rAtt=wn*wn;}
var eX=ax*hw0;var eY=ay*hh0;
if(kind==1u){eX=ax*(hw0*0.8862269);eY=ay*(hw0*0.8862269);}
else if(kind==2u){let ort=cross(ax,-rel);let o2=dot(ort,ort);eY=select(ay,ort*inverseSqrt(max(o2,1e-12)),o2>1e-8)*hh0;}
let p0=c-eX-eY;let p1=c+eX-eY;let p2=c+eX+eY;let p3=c-eX+eY;
let q=array<vec3f,4>(tang*(p0-wp),tang*(p1-wp),tang*(p2-wp),tang*(p3-wp));
var clipped:array<vec3f,6>;let n=ltcClipHorizon(q,&clipped);
if(n<3u){continue;}
let diffIrr=alIntegrate6(clipped,n);let specIrr=alEvalSpecClipped(clipped,n,ltc.t1);
var df=dfBrdf*(diffIrr*g4_m.y);var sp=spBrdf*(specIrr*g4_m.z);
if(G4_COAT&&bp.cc>0.005){let cAtt=1.0-bp.cE*g4_m.x;df*=cAtt;sp*=cAtt;let cq=array<vec3f,4>(ccTang*(p0-wp),ccTang*(p1-wp),ccTang*(p2-wp),ccTang*(p3-wp));var cCl:array<vec3f,6>;let cn=ltcClipHorizon(cq,&cCl);if(cn>=3u){let cIrr=alEvalSpecClipped(cCl,cn,ccLtc.t1);let cBrdf=(bp.ccF0*max(ccLtc.t2.x-ccLtc.t2.y,0.0)+ccLtc.t2.y)*bp.cMs*bp.cc;sp+=vec3f(cBrdf*cIrr*g4_m.z);}}
let shV=select(1.0,evalAreaShadow(wp,Ng,lt,fc),recSh);
let rad=lt.colorIntensity.rgb*(pw*rAtt*shV);
g4_alSp+=sp*rad;acc+=(df+sp)*rad;}
return acc;}
`;
}

/** Inject surface-shader Heitz LTC area lighting into any PBR WGSL containing `fn shadePbrSurfaceEx(`. */
export function injectAreaLightWgsl(code, useLut = true) {
  if (!code || !code.includes('fn shadePbrSurfaceEx(') || code.includes('fn evalSurfaceAreaLights(')) return code;
  const anchor = 'let ap=max(u_frame.sunColorAmb.w,0.05);';
  if (!code.includes(anchor)) return code;
  return code
    .replace('fn shadePbrSurfaceEx(', `${buildSurfaceAreaLightWgsl(useLut)}fn shadePbrSurfaceEx(`)
    .replace(anchor, `dR+=evalSurfaceAreaLights(wp,Ng,N,V,bp,rS,i.clip.xy);${anchor}`);
}

export class LtcAreaLightManager {
  constructor(device, lights = []) {
    this.device = device;
    this.disposed = false;
    this.lut = createLtcLutTextures(device);
    this.lights = [];
    this.count = 0;
    this.shadowCount = 0;
    this.hasShadowCasters = false;
    this.lightBuf = null;
    this.surfaceAb = new ArrayBuffer(SURFACE_AREA_LIGHTS_UNIFORM_BYTES);
    this.surfaceBuf = device.createBuffer({ label: 'ltc-surface-area-lights', size: SURFACE_AREA_LIGHTS_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniBuf = device.createBuffer({ label: 'ltc-area-uni', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniU32 = new Uint32Array(4);
    this._bgl = null;
    this._pipe = null;
    this._uploadedOrigin = [0, 0, 0];
    this._surfaceOrigin = [NaN, NaN, NaN];
    this._surfaceDirty = true;
    this._surfaceVersion = 0;
    this.setLights(lights);
  }

  setLights(lights = [], rteOrigin = null) {
    this.lights = Array.isArray(lights) ? lights : [];
    const { f32, count } = packAreaLights(this.lights, rteOrigin);
    this.count = count;
    this.hasShadowCasters = this.lights.some((lt) => lt && lt.enabled !== false && Boolean(lt.castShadow));
    const need = Math.max(64, f32.byteLength);
    if (!this.lightBuf || this.lightBuf.size < need) {
      try { this.lightBuf?.destroy(); } catch { /* gone */ }
      this.lightBuf = this.device.createBuffer({ label: 'ltc-area-lights', size: need, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    }
    if (count > 0) this.device.queue.writeBuffer(this.lightBuf, 0, f32);
    this._uploadedOrigin[0] = Number(rteOrigin?.[0]) || 0;
    this._uploadedOrigin[1] = Number(rteOrigin?.[1]) || 0;
    this._uploadedOrigin[2] = Number(rteOrigin?.[2]) || 0;
    this._surfaceDirty = true;
    this._surfaceVersion++;
    this.syncSurface(rteOrigin, null);
    return count;
  }

  /** Sync the 6160-byte surface uniform buffer (and optional local shadow slices) to GPU. Returns total local shadow slices used. */
  syncSurface(rteOrigin = null, shadowCtx = null) {
    if (this.disposed || !this.surfaceBuf) return shadowCtx ? (shadowCtx.startSlice | 0) : 0;
    const ox = Number(rteOrigin?.[0]) || 0, oy = Number(rteOrigin?.[1]) || 0, oz = Number(rteOrigin?.[2]) || 0;
    const originChanged = ox !== this._surfaceOrigin[0] || oy !== this._surfaceOrigin[1] || oz !== this._surfaceOrigin[2];
    if (!this._surfaceDirty && !originChanged && !shadowCtx) {
      return 0;
    }
    const packed = packSurfaceAreaLights(this.lights, rteOrigin, shadowCtx, this.surfaceAb);
    this.count = packed.count;
    this.shadowCount = packed.shadowCount;
    this.device.queue.writeBuffer(this.surfaceBuf, 0, this.surfaceAb);
    this._surfaceOrigin[0] = ox; this._surfaceOrigin[1] = oy; this._surfaceOrigin[2] = oz;
    this._surfaceDirty = false;
    return packed.usedSlices;
  }

  /** `@group(3)` bind-group entries for surface shading (`@binding(9)` uniform buffer + optional `@binding(10)` packed LTC table). */
  getSurfaceEntries(useLut = true) {
    if (this.disposed || !this.surfaceBuf) return null;
    if (useLut && !this.lut?.tableView) return null;
    return useLut
      ? [{ binding: 9, resource: { buffer: this.surfaceBuf } }, { binding: 10, resource: this.lut.tableView }]
      : [{ binding: 9, resource: { buffer: this.surfaceBuf } }];
  }

  _ensurePass() {
    if (this._pipe || this.disposed) return;
    const d = this.device, F = GPUShaderStage.FRAGMENT;
    this._bgl = d.createBindGroupLayout({
      label: 'ltc-area-bgl',
      entries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 2, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 3, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 4, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 5, visibility: F, sampler: { type: 'filtering' } },
        { binding: 6, visibility: F, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: F, buffer: { type: 'uniform' } },
      ],
    });
    const mod = d.createShaderModule({ label: 'ltc-area-overlay-wgsl', code: LTC_AREA_OVERLAY_WGSL });
    this._pipe = d.createRenderPipeline({
      label: 'ltc-area-overlay-pipe',
      layout: d.createPipelineLayout({ bindGroupLayouts: [this._bgl] }),
      vertex: { module: mod, entryPoint: 'vs_post' },
      fragment: {
        module: mod,
        entryPoint: 'fs_area_lights',
        targets: [{
          format: 'rgba16float',
          blend: {
            color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  encode(encoder, { frameBuf, depthView, opaqueView, targetView, width, height, drsW = width, drsH = height, rteOrigin = null }) {
    if (this.disposed || !this.count || !frameBuf || !depthView || !opaqueView || !targetView) return 0;
    const ox = Number(rteOrigin?.[0]) || 0, oy = Number(rteOrigin?.[1]) || 0, oz = Number(rteOrigin?.[2]) || 0;
    if (ox !== this._uploadedOrigin[0] || oy !== this._uploadedOrigin[1] || oz !== this._uploadedOrigin[2]) {
      const { f32 } = packAreaLights(this.lights, rteOrigin);
      this.device.queue.writeBuffer(this.lightBuf, 0, f32);
      this._uploadedOrigin[0] = ox; this._uploadedOrigin[1] = oy; this._uploadedOrigin[2] = oz;
    }
    this._ensurePass();
    this.uniU32[0] = this.count;
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniU32);
    const bg = this.device.createBindGroup({
      layout: this._bgl,
      entries: [
        { binding: 0, resource: { buffer: frameBuf } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: opaqueView },
        { binding: 3, resource: this.lut.ltc1View },
        { binding: 4, resource: this.lut.ltc2View },
        { binding: 5, resource: this.lut.sampler },
        { binding: 6, resource: { buffer: this.lightBuf } },
        { binding: 7, resource: { buffer: this.uniBuf, offset: 0, size: 16 } },
      ],
    });
    const pass = encoder.beginRenderPass({
      label: 'post-area-lights',
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
    });
    if (drsW < width || drsH < height) {
      pass.setViewport?.(0, 0, drsW, drsH, 0, 1);
      pass.setScissorRect?.(0, 0, drsW, drsH);
    }
    pass.setPipeline(this._pipe);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
    return 1;
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    try { this.lut?.destroy(); } catch { /* gone */ }
    try { this.surfaceBuf?.destroy(); } catch { /* gone */ }
    try { this.lightBuf?.destroy(); } catch { /* gone */ }
    try { this.uniBuf?.destroy(); } catch { /* gone */ }
    this.surfaceBuf = null;
    this.lightBuf = null;
    this.uniBuf = null;
    this._pipe = null;
    this._bgl = null;
    this.count = 0;
    this.shadowCount = 0;
    this.hasShadowCasters = false;
  }
}

// --- 4. Jimenez (2014) 5-Mip 13-Tap Energy-Conserving Compute Bloom with Karis Average on Mip 0 ---

export const JIMENEZ_BLOOM_WGSL = `
struct BloomParams {
  dstSize: vec2u,
  invSrcSize: vec2f,
  threshold: f32,
  knee: f32,
  radius: f32,
  intensity: f32,
};

@group(0) @binding(0) var<uniform> u_bl: BloomParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var prevUpTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var dstTex: texture_storage_2d<rgba16float, write>;

fn blLuma(c: vec3f) -> f32 {
  return dot(max(c, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
}

fn karisWeight(c: vec3f) -> f32 {
  return 1.0 / (1.0 + blLuma(c));
}

fn softThreshold(c: vec3f, thresh: f32, knee: f32) -> vec3f {
  let br = max(c.r, max(c.g, c.b));
  let k = max(thresh * knee, 1e-4);
  let soft = clamp(br - thresh + k, 0.0, 2.0 * k);
  let contrib = max((soft * soft) / (4.0 * k), br - thresh);
  return min(c * clamp(contrib / max(br, 1e-4), 0.0, 1.0), vec3f(24.0));
}

fn fetch13(uv: vec2f, d: vec2f, useKaris: bool) -> vec3f {
  let a = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-2.0 * d.x, -2.0 * d.y), 0.0).rgb, vec3f(0.0));
  let b = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(0.0, -2.0 * d.y), 0.0).rgb, vec3f(0.0));
  let c = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(2.0 * d.x, -2.0 * d.y), 0.0).rgb, vec3f(0.0));
  let dd = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-d.x, -d.y), 0.0).rgb, vec3f(0.0));
  let e = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(d.x, -d.y), 0.0).rgb, vec3f(0.0));
  let f = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-2.0 * d.x, 0.0), 0.0).rgb, vec3f(0.0));
  let g = max(textureSampleLevel(srcTex, linSamp, uv, 0.0).rgb, vec3f(0.0));
  let h = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(2.0 * d.x, 0.0), 0.0).rgb, vec3f(0.0));
  let ii = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-d.x, d.y), 0.0).rgb, vec3f(0.0));
  let j = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(d.x, d.y), 0.0).rgb, vec3f(0.0));
  let k = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(-2.0 * d.x, 2.0 * d.y), 0.0).rgb, vec3f(0.0));
  let l = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(0.0, 2.0 * d.y), 0.0).rgb, vec3f(0.0));
  let m = max(textureSampleLevel(srcTex, linSamp, uv + vec2f(2.0 * d.x, 2.0 * d.y), 0.0).rgb, vec3f(0.0));

  let g0 = (dd + e + ii + j) * 0.25;
  let g1 = (a + b + f + g) * 0.25;
  let g2 = (b + c + g + h) * 0.25;
  let g3 = (f + g + k + l) * 0.25;
  let g4 = (g + h + l + m) * 0.25;

  if (useKaris) {
    let w0 = 0.5 * karisWeight(g0);
    let w1 = 0.125 * karisWeight(g1);
    let w2 = 0.125 * karisWeight(g2);
    let w3 = 0.125 * karisWeight(g3);
    let w4 = 0.125 * karisWeight(g4);
    return (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-4);
  }
  return g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
}

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_down_karis(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_bl.dstSize.x || gid.y >= u_bl.dstSize.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(u_bl.dstSize);
  let avg = fetch13(uv, u_bl.invSrcSize, true);
  textureStore(dstTex, vec2i(gid.xy), vec4f(softThreshold(avg, u_bl.threshold, u_bl.knee), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_down(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_bl.dstSize.x || gid.y >= u_bl.dstSize.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(u_bl.dstSize);
  let avg = fetch13(uv, u_bl.invSrcSize, false);
  textureStore(dstTex, vec2i(gid.xy), vec4f(max(avg, vec3f(0.0)), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_up(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_bl.dstSize.x || gid.y >= u_bl.dstSize.y) { return; }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(u_bl.dstSize);
  let d = u_bl.invSrcSize * u_bl.radius;
  var tent = vec3f(0.0);
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(-d.x, -d.y), 0.0).rgb * 1.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(0.0, -d.y), 0.0).rgb * 2.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(d.x, -d.y), 0.0).rgb * 1.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(-d.x, 0.0), 0.0).rgb * 2.0;
  tent += textureSampleLevel(srcTex, linSamp, uv, 0.0).rgb * 4.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(d.x, 0.0), 0.0).rgb * 2.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(-d.x, d.y), 0.0).rgb * 1.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(0.0, d.y), 0.0).rgb * 2.0;
  tent += textureSampleLevel(srcTex, linSamp, uv + vec2f(d.x, d.y), 0.0).rgb * 1.0;
  let baseCol = max(textureSampleLevel(prevUpTex, linSamp, uv, 0.0).rgb, vec3f(0.0));
  let res = baseCol + max(tent * (1.0 / 16.0), vec3f(0.0)) * u_bl.intensity;
  textureStore(dstTex, vec2i(gid.xy), vec4f(res, 1.0));
}
`;

const BLOOM_MIPS = 5;

export class JimenezBloomPass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.width = Math.max(32, (opts.width ?? 640) | 0);
    this.height = Math.max(32, (opts.height ?? 360) | 0);
    this.mipCount = BLOOM_MIPS;
    this.threshold = opts.threshold ?? 1.0;
    this.knee = opts.knee ?? 0.5;
    this.radius = opts.radius ?? 1.0;
    this.intensity = opts.intensity ?? 0.65;

    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.uniBuf = device.createBuffer({ size: STRIDE * (BLOOM_MIPS * 2), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniData = new ArrayBuffer(STRIDE * (BLOOM_MIPS * 2));

    const C = GPUShaderStage.COMPUTE;
    const sto2d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } };
    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 3, visibility: C, sampler: { type: 'filtering' } },
        { binding: 4, visibility: C, ...sto2d },
      ],
    });
    const mod = device.createShaderModule({ code: JIMENEZ_BLOOM_WGSL });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.pDownKaris = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_bloom_down_karis' } });
    this.pDown = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_bloom_down' } });
    this.pUp = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_bloom_up' } });

    this.downTex = null;
    this.upTex = null;
    this.downViews = [];
    this.upViews = [];
    this.allocateTargets();
  }

  allocateTargets() {
    try { this.downTex?.destroy(); } catch { /* gone with device */ }
    try { this.upTex?.destroy(); } catch { /* gone with device */ }
    const hw = Math.max(16, this.width >> 1);
    const hh = Math.max(16, this.height >> 1);
    const STO = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    this.downTex = this.device.createTexture({ size: [hw, hh, 1], mipLevelCount: BLOOM_MIPS, format: 'rgba16float', usage: STO });
    this.upTex = this.device.createTexture({ size: [hw, hh, 1], mipLevelCount: BLOOM_MIPS, format: 'rgba16float', usage: STO });
    this.downViews = Array.from({ length: BLOOM_MIPS }, (_, m) => this.downTex.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1 }));
    this.upViews = Array.from({ length: BLOOM_MIPS }, (_, m) => this.upTex.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1 }));
  }

  resize(width, height) {
    const w = Math.max(32, width | 0);
    const h = Math.max(32, height | 0);
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.allocateTargets();
  }

  execute(encoder, inputView, opts = {}) {
    if (this.disposed) return null;
    const hw = Math.max(16, this.width >> 1);
    const hh = Math.max(16, this.height >> 1);
    const threshold = opts.threshold ?? this.threshold;
    const knee = opts.knee ?? this.knee;
    const radius = opts.radius ?? this.radius;
    const intensity = opts.intensity ?? this.intensity;

    const writeSlot = (slot, dstW, dstH, srcW, srcH) => {
      const u32 = new Uint32Array(this.uniData, slot * STRIDE, 8);
      const f32 = new Float32Array(this.uniData, slot * STRIDE, 8);
      u32[0] = dstW; u32[1] = dstH;
      f32[2] = 1.0 / Math.max(srcW, 1); f32[3] = 1.0 / Math.max(srcH, 1);
      f32[4] = threshold; f32[5] = knee; f32[6] = radius; f32[7] = intensity;
    };

    for (let m = 0; m < BLOOM_MIPS; m++) {
      const dw = Math.max(1, hw >> m);
      const dh = Math.max(1, hh >> m);
      const sw = m === 0 ? this.width : Math.max(1, hw >> (m - 1));
      const sh = m === 0 ? this.height : Math.max(1, hh >> (m - 1));
      writeSlot(m, dw, dh, sw, sh);
    }
    for (let m = BLOOM_MIPS - 2; m >= 0; m--) {
      const dw = Math.max(1, hw >> m);
      const dh = Math.max(1, hh >> m);
      const sw = Math.max(1, hw >> (m + 1));
      const sh = Math.max(1, hh >> (m + 1));
      writeSlot(BLOOM_MIPS + m, dw, dh, sw, sh);
    }
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    const pass = encoder.beginComputePass();
    // Downsample chain: mip 0 uses Karis average, mips 1..4 use 13-tap energy-conserving filter.
    for (let m = 0; m < BLOOM_MIPS; m++) {
      const dw = Math.max(1, hw >> m);
      const dh = Math.max(1, hh >> m);
      const srcV = m === 0 ? inputView : this.downViews[m - 1];
      pass.setPipeline(m === 0 ? this.pDownKaris : this.pDown);
      pass.setBindGroup(0, this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: m * STRIDE, size: 32 } },
          { binding: 1, resource: srcV },
          { binding: 2, resource: srcV },
          { binding: 3, resource: this.sampler },
          { binding: 4, resource: this.downViews[m] },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(dw / 8), Math.ceil(dh / 8), 1);
    }

    // Upsample tent chain: mip 4 -> 3 -> 2 -> 1 -> 0 into upViews (never reading & writing same mip!).
    pass.setPipeline(this.pUp);
    for (let m = BLOOM_MIPS - 2; m >= 0; m--) {
      const dw = Math.max(1, hw >> m);
      const dh = Math.max(1, hh >> m);
      const lowerV = m === BLOOM_MIPS - 2 ? this.downViews[m + 1] : this.upViews[m + 1];
      pass.setBindGroup(0, this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniBuf, offset: (BLOOM_MIPS + m) * STRIDE, size: 32 } },
          { binding: 1, resource: lowerV },
          { binding: 2, resource: this.downViews[m] },
          { binding: 3, resource: this.sampler },
          { binding: 4, resource: this.upViews[m] },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(dw / 8), Math.ceil(dh / 8), 1);
    }
    pass.end();
    return { outputView: this.upViews[0], mipCount: BLOOM_MIPS };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.downTex, this.upTex, this.uniBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}

// --- 5. Compute 64-Bin Log-Luminance Histogram Auto-Exposure (default enabled: false) ---

export const AUTO_EXPOSURE_WGSL = `
struct AutoExpParams {
  imgSize: vec2u,
  minLogLum: f32,
  invLogLumRange: f32,
  logLumRange: f32,
  dt: f32,
  adaptSpeedUp: f32,
  adaptSpeedDown: f32,
  keyValue: f32,
  minExposure: f32,
  maxExposure: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> u_ae: AutoExpParams;
@group(0) @binding(1) var hdrTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> histBins: array<atomic<u32>, 64>;
@group(0) @binding(3) var<storage, read_write> expState: vec4f;

// 64 * 4 B = 256 B workgroup memory (far under 16 KB WebGPU 1.0 limit).
var<workgroup> localHist: array<atomic<u32>, 64>;
var<workgroup> wgWeightSum: array<f32, 64>;
var<workgroup> wgCountSum: array<f32, 64>;

@compute @workgroup_size(8, 8, 1)
fn cs_lum_histogram(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lid: u32
) {
  atomicStore(&localHist[lid], 0u);
  workgroupBarrier();

  if (gid.x < u_ae.imgSize.x && gid.y < u_ae.imgSize.y) {
    let col = max(textureLoad(hdrTex, vec2i(gid.xy), 0).rgb, vec3f(0.0));
    let lum = dot(col, vec3f(0.2126, 0.7152, 0.0722));
    var bin: u32 = 0u;
    if (lum > 1e-5) {
      let norm = clamp((log2(lum) - u_ae.minLogLum) * u_ae.invLogLumRange, 0.0, 1.0);
      bin = min(u32(norm * 62.0) + 1u, 63u);
    }
    atomicAdd(&localHist[bin], 1u);
  }
  workgroupBarrier();

  let count = atomicLoad(&localHist[lid]);
  if (count > 0u) {
    atomicAdd(&histBins[lid], count);
  }
}

@compute @workgroup_size(64, 1, 1)
fn cs_lum_adapt(@builtin(local_invocation_index) lid: u32) {
  let c = f32(atomicLoad(&histBins[lid]));
  atomicStore(&histBins[lid], 0u);
  wgCountSum[lid] = select(c, 0.0, lid == 0u);
  wgWeightSum[lid] = select(c * f32(lid), 0.0, lid == 0u);
  workgroupBarrier();

  for (var s: u32 = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      wgCountSum[lid] += wgCountSum[lid + s];
      wgWeightSum[lid] += wgWeightSum[lid + s];
    }
    workgroupBarrier();
  }

  if (lid == 0u) {
    let nonZero = max(wgCountSum[0], 1.0);
    let weightedBin = wgWeightSum[0] / nonZero;
    let avgLogLum = u_ae.minLogLum + ((weightedBin - 1.0) / 62.0) * u_ae.logLumRange;
    let avgLum = exp2(avgLogLum);
    let targetExp = clamp(u_ae.keyValue / max(avgLum, 1e-4), u_ae.minExposure, u_ae.maxExposure);
    let prevExp = select(targetExp, expState.x, expState.x > 1e-4);
    let speed = select(u_ae.adaptSpeedDown, u_ae.adaptSpeedUp, targetExp > prevExp);
    let nextExp = prevExp + (targetExp - prevExp) * (1.0 - exp(-max(u_ae.dt, 0.0) * speed));
    expState = vec4f(nextExp, avgLum, targetExp, 1.0);
  }
}
`;

export class AutoExposurePass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.enabled = Boolean(opts.enabled ?? false); // default OFF for deterministic rendering
    this.minLogLum = opts.minLogLum ?? -8.0;
    this.maxLogLum = opts.maxLogLum ?? 8.0;
    this.adaptSpeedUp = opts.adaptSpeedUp ?? 3.0;
    this.adaptSpeedDown = opts.adaptSpeedDown ?? 1.5;
    this.keyValue = opts.keyValue ?? 0.18;
    this.minExposure = opts.minExposure ?? 0.05;
    this.maxExposure = opts.maxExposure ?? 8.0;

    this.uniBuf = device.createBuffer({ size: STRIDE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.histBuf = device.createBuffer({ size: 64 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.exposureBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(this.exposureBuf, 0, new Float32Array([1.0, 0.18, 1.0, 0.0]));

    this.uniData = new ArrayBuffer(48);
    const C = GPUShaderStage.COMPUTE;
    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: C, buffer: { type: 'storage' } },
        { binding: 3, visibility: C, buffer: { type: 'storage' } },
      ],
    });
    const mod = device.createShaderModule({ code: AUTO_EXPOSURE_WGSL });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.pHist = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_lum_histogram' } });
    this.pAdapt = device.createComputePipeline({ layout, compute: { module: mod, entryPoint: 'cs_lum_adapt' } });
  }

  setEnabled(flag) {
    this.enabled = Boolean(flag);
  }

  isEnabled() {
    return this.enabled;
  }

  getExposureBuffer() {
    return this.exposureBuf;
  }

  resetHistory() {
    if (this.disposed) return;
    this.device.queue.writeBuffer(this.exposureBuf, 0, new Float32Array([1.0, 0.18, 1.0, 0.0]));
    this.device.queue.writeBuffer(this.histBuf, 0, new Uint32Array(64));
  }

  execute(encoder, hdrView, width, height, dt = 0.016) {
    if (this.disposed || !this.enabled) {
      return { enabled: false, exposureBuffer: this.exposureBuf };
    }
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    const logRange = Math.max(this.maxLogLum - this.minLogLum, 1.0);
    const u32 = new Uint32Array(this.uniData);
    const f32 = new Float32Array(this.uniData);
    u32[0] = w; u32[1] = h;
    f32[2] = this.minLogLum;
    f32[3] = 1.0 / logRange;
    f32[4] = logRange;
    f32[5] = dt;
    f32[6] = this.adaptSpeedUp;
    f32[7] = this.adaptSpeedDown;
    f32[8] = this.keyValue;
    f32[9] = this.minExposure;
    f32[10] = this.maxExposure;
    f32[11] = 0;
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    const bg = this.device.createBindGroup({
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: 48 } },
        { binding: 1, resource: hdrView },
        { binding: 2, resource: { buffer: this.histBuf } },
        { binding: 3, resource: { buffer: this.exposureBuf } },
      ],
    });

    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pHist);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);

    pass.setPipeline(this.pAdapt);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(1, 1, 1);
    pass.end();
    return { enabled: true, exposureBuffer: this.exposureBuf };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [this.uniBuf, this.histBuf, this.exposureBuf]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}
