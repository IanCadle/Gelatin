// @gelatin/engine/gpu/froxel-fog — 160x90x64 3D rgba16float Froxel Volumetric Fog
// Temporal media/light injection with CSM sun shadows + nearby lamps + analytical front-to-back transmittance integration.
// Strictly WebGPU 1.0 legal: 0 workgroup shared bytes (<= 16 KB), rgba16float 3D storage textures, <= 16/8/12 bindings.

export const FROXEL_GRID = /* @__PURE__ */ Object.freeze({ width: 160, height: 90, depth: 64 });
export const MAX_FROXEL_LIGHTS = 64;

const UNIFORM_FLOATS = 148;
const UNIFORM_BYTES = UNIFORM_FLOATS * 4; // 592 bytes (16-byte aligned)
const INV_FOUR_PI = 1 / (4 * Math.PI);

/** Exponential Z-slice distribution matching Hillaire (2015) Frostbite volumetric fog. */
export function froxelSliceToLinearZ(slice, depthSlices = 64, nearZ = 0.1, maxDistance = 120.0) {
  const n = Math.max(nearZ, 0.01);
  const f = Math.max(maxDistance, n + 1.0);
  const t = Math.max(0, Math.min(1, slice / Math.max(depthSlices, 1)));
  return n * Math.pow(f / n, t);
}

export function froxelLinearZToSlice(linearZ, depthSlices = 64, nearZ = 0.1, maxDistance = 120.0) {
  const n = Math.max(nearZ, 0.01);
  const f = Math.max(maxDistance, n + 1.0);
  const z = Math.max(n, Math.min(f, linearZ));
  return (Math.log(z / n) / Math.log(f / n)) * depthSlices;
}

const FROXEL_UNI_STRUCT = `struct FroxelUniforms {
  invViewProj: mat4x4f,
  prevViewProj: mat4x4f,
  camPosTime: vec4f,
  sunDirPower: vec4f,
  sunColor: vec4f,
  ambientColor: vec4f,
  fogColorDensity: vec4f,
  gridDims: vec4u,
  nearMaxFalloffG: vec4f,
  blendJitter: vec4f,
  shadowViewProj0: mat4x4f,
  shadowViewProj1: mat4x4f,
  shadowParams: vec4f,
  shadowCascade: vec4f,
  rteOrigin: vec4f,
  shadowViewProj2: mat4x4f,
  shadowViewProj3: mat4x4f,
  shadowExtra: vec4f,
  shadowBiasExtra: vec4f,
};`;

export const FROXEL_INJECT_WGSL = `
${FROXEL_UNI_STRUCT}

struct FroxelLight {
  posRange: vec4f,
  colorPower: vec4f,
  dirCos: vec4f,
  spotExtra: vec4f,
};

@group(0) @binding(0) var<uniform> u_fx: FroxelUniforms;
@group(0) @binding(1) var prevMediaTex: texture_3d<f32>;
@group(0) @binding(2) var linSamp: sampler;
@group(0) @binding(3) var dstMediaTex: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var shadowMap: texture_depth_2d_array;
@group(0) @binding(5) var shadowSampler: sampler_comparison;
@group(0) @binding(6) var<storage, read> fogLights: array<FroxelLight>;
@group(0) @binding(7) var localShadowMap: texture_depth_2d_array;
@group(0) @binding(8) var<uniform> localShadowMats: array<mat4x4f, 12>;

const INV_FOUR_PI: f32 = 0.07957747;

fn fxSafeNorm(v: vec3f, fb: vec3f) -> vec3f {
  let d = dot(v, v);
  return select(fb, v * inverseSqrt(d), d > 1e-12);
}

fn hgPhase(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
  return INV_FOUR_PI * (1.0 - g2) / (denom * sqrt(denom));
}

fn sliceToLinZ(s: f32, depthF: f32, n: f32, f: f32) -> f32 {
  return n * pow(f / max(n, 1e-4), clamp(s / max(depthF, 1.0), 0.0, 1.0));
}

fn linZToNormSlice(z: f32, n: f32, f: f32) -> f32 {
  return clamp(log(max(z, n) / max(n, 1e-4)) / max(log(f / max(n, 1e-4)), 1e-4), 0.0, 1.0);
}

fn hash31(p: vec3f) -> f32 {
  var q = fract(p * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

fn noise3(p: vec3f) -> f32 {
  let i = floor(p);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  let n00 = mix(hash31(i + vec3f(0.0, 0.0, 0.0)), hash31(i + vec3f(1.0, 0.0, 0.0)), u.x);
  let n10 = mix(hash31(i + vec3f(0.0, 1.0, 0.0)), hash31(i + vec3f(1.0, 1.0, 0.0)), u.x);
  let n01 = mix(hash31(i + vec3f(0.0, 0.0, 1.0)), hash31(i + vec3f(1.0, 0.0, 1.0)), u.x);
  let n11 = mix(hash31(i + vec3f(0.0, 1.0, 1.0)), hash31(i + vec3f(1.0, 1.0, 1.0)), u.x);
  return mix(mix(n00, n10, u.y), mix(n01, n11, u.y), u.z);
}

fn froxelRayDir(uv: vec2f) -> vec3f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let nearH = u_fx.invViewProj * vec4f(ndc, 1.0, 1.0);
  let farH = u_fx.invViewProj * vec4f(ndc, 0.001, 1.0);
  return fxSafeNorm(farH.xyz / max(farH.w, 1e-6) - nearH.xyz / max(nearH.w, 1e-6), vec3f(0.0, 0.0, -1.0));
}

fn froxelCamFwd() -> vec3f {
  let nearH = u_fx.invViewProj * vec4f(0.0, 0.0, 1.0, 1.0);
  let farH = u_fx.invViewProj * vec4f(0.0, 0.0, 0.001, 1.0);
  return fxSafeNorm(farH.xyz / max(farH.w, 1e-6) - nearH.xyz / max(nearH.w, 1e-6), vec3f(0.0, 0.0, -1.0));
}

fn froxelWorldPos(uv: vec2f, linZ: f32, n: f32, f: f32) -> vec3f {
  let rayDir = froxelRayDir(uv);
  let camFwd = froxelCamFwd();
  let cosTheta = max(dot(rayDir, camFwd), 0.15);
  let rayT = linZ / cosTheta;
  return u_fx.camPosTime.xyz + rayDir * clamp(rayT, n, f / cosTheta);
}

fn sampleSunCascade(wp: vec3f, sv: mat4x4f, ly: i32, db: f32) -> vec2f {
  let sc = sv * vec4f(wp, 1.0);
  let sp = sc.xyz / max(sc.w, 1e-6);
  let su = vec2f(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5);
  let mg = min(min(su.x, 1.0 - su.x), min(su.y, 1.0 - su.y));
  if (mg <= 0.004 || sp.z <= 0.0 || sp.z >= 1.0) { return vec2f(1.0, 0.0); }
  let rd = clamp(sp.z - max(db, 0.0005), 0.0, 1.0);
  let vis = textureSampleCompareLevel(shadowMap, shadowSampler, clamp(su, vec2f(0.001), vec2f(0.999)), ly, rd);
  return vec2f(vis, smoothstep(0.004, 0.08, mg));
}

fn evFroxelSunSh(wp: vec3f, linZ: f32) -> f32 {
  var st = u_fx.blendJitter.w;
  if (st <= 0.001) { return 1.0; }
  let sd = u_fx.shadowCascade.x;
  let reach = -u_fx.shadowCascade.w;
  var cw = 1.0;
  if (reach > 0.0) {
    let off = wp.xz - u_fx.shadowCascade.yz;
    let radial = 1.0 - smoothstep(0.483 * reach * reach, reach * reach, dot(off, off));
    if (sd < 0.0) { cw = radial; } else { st *= radial; }
  } else if (sd < 1e8) {
    cw = 1.0 - smoothstep(sd - max(u_fx.shadowCascade.w, 0.01), sd, linZ);
  }
  var c0 = vec2f(1.0, 0.0);
  if (cw > 0.001) {
    c0 = sampleSunCascade(wp, u_fx.shadowViewProj0, 0, u_fx.shadowParams.z);
  }
  if (sd >= 1e8) { return mix(1.0, mix(1.0, c0.x, c0.y), st); }
  let w0 = c0.y * cw;
  if (w0 >= 0.999) { return mix(1.0, c0.x, st); }
  let sd1 = u_fx.shadowExtra.x;
  if (sd < 0.0 || sd1 <= 0.0 || sd1 >= 1e8) {
    let c1 = sampleSunCascade(wp, u_fx.shadowViewProj1, 1, u_fx.shadowParams.w);
    return mix(1.0, mix(mix(1.0, c1.x, c1.y), c0.x, w0), st);
  }
  let cw1 = 1.0 - smoothstep(sd1 - max(u_fx.shadowExtra.y, 0.01), sd1, linZ);
  var c1 = vec2f(1.0, 0.0);
  if (cw1 > 0.001) {
    c1 = sampleSunCascade(wp, u_fx.shadowViewProj1, 1, u_fx.shadowParams.w);
  }
  let w1 = c1.y * cw1;
  if (w1 >= 0.999) { return mix(1.0, mix(c1.x, c0.x, w0), st); }
  let sd2 = u_fx.shadowExtra.z;
  var farV = 1.0;
  if (sd2 <= 0.0 || sd2 >= 1e8) {
    let c2 = sampleSunCascade(wp, u_fx.shadowViewProj2, 2, u_fx.shadowBiasExtra.y);
    farV = mix(1.0, c2.x, c2.y);
  } else {
    let cw2 = 1.0 - smoothstep(sd2 - max(u_fx.shadowExtra.w, 0.01), sd2, linZ);
    var c2 = vec2f(1.0, 0.0);
    if (cw2 > 0.001) {
      c2 = sampleSunCascade(wp, u_fx.shadowViewProj2, 2, u_fx.shadowBiasExtra.y);
    }
    let w2 = c2.y * cw2;
    farV = c2.x;
    if (w2 < 0.999) {
      let c3 = sampleSunCascade(wp, u_fx.shadowViewProj3, 3, u_fx.shadowBiasExtra.w);
      farV = mix(mix(1.0, c3.x, c3.y), c2.x, w2);
    }
  }
  return mix(1.0, mix(mix(farV, c1.x, w1), c0.x, w0), st);
}

fn evFroxelLocSh(wp: vec3f, shC: f32, lp: vec3f) -> f32 {
  if (abs(shC) < 0.5 || u_fx.rteOrigin.w < 0.5) { return 1.0; }
  let r = u32(round(abs(shC)));
  var idx = (r & 15u) - 1u;
  let db = select(0.0005, max(f32((r >> 13u) & 511u) * 0.00004, 0.0004), r >= 16u);
  if (shC < 0.0) {
    let dv = wp - lp;
    let av = abs(dv);
    idx += select(
      select(select(5u, 4u, dv.z >= 0.0), select(3u, 2u, dv.y >= 0.0), av.y >= av.x && av.y >= av.z),
      select(1u, 0u, dv.x >= 0.0),
      av.x >= av.y && av.x >= av.z
    );
  }
  idx = min(idx, 11u);
  let sc = localShadowMats[idx] * vec4f(wp, 1.0);
  if (sc.w <= 1e-4) { return 1.0; }
  let sp = sc.xyz / sc.w;
  let su = vec2f(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5);
  if (min(min(su.x, 1.0 - su.x), min(su.y, 1.0 - su.y)) <= 0.002 || sp.z <= 0.0 || sp.z >= 1.0) { return 1.0; }
  let rd = clamp(sp.z - db, 0.0, 1.0);
  return textureSampleCompareLevel(localShadowMap, shadowSampler, clamp(su, vec2f(0.001), vec2f(0.999)), i32(idx), rd);
}

fn evalFroxelLamps(wp: vec3f, viewDir: vec3f, g: f32) -> vec3f {
  let cnt = min(u_fx.gridDims.w, min(arrayLength(&fogLights), ${MAX_FROXEL_LIGHTS}u));
  if (cnt == 0u) { return vec3f(0.0); }
  var sum = vec3f(0.0);
  for (var li: u32 = 0u; li < cnt; li = li + 1u) {
    let lt = fogLights[li];
    if (lt.spotExtra.w < 0.5) { continue; }
    var L: vec3f;
    var at = lt.colorPower.w;
    if (lt.spotExtra.w > 1.5) {
      L = fxSafeNorm(-lt.dirCos.xyz, vec3f(0.0, 1.0, 0.0));
    } else {
      let tl = lt.posRange.xyz - wp;
      let d2 = dot(tl, tl);
      let rn = max(lt.posRange.w, 0.25);
      let rn2 = rn * rn;
      if (d2 >= rn2) { continue; }
      L = tl * inverseSqrt(max(d2, 1e-4));
      let rr = d2 / rn2;
      let wn = max(1.0 - rr * rr, 0.0);
      at = (at * wn * wn) / (d2 + max(lt.spotExtra.y * lt.spotExtra.y, 0.08));
      if (lt.dirCos.w > -1.5) {
        let spotD = fxSafeNorm(lt.dirCos.xyz, vec3f(0.0, -1.0, 0.0));
        at *= smoothstep(lt.dirCos.w, max(lt.spotExtra.x, lt.dirCos.w + 0.001), dot(-L, spotD));
      }
      if (at <= 1e-4) { continue; }
      if (abs(lt.spotExtra.z) > 0.5) {
        at *= evFroxelLocSh(wp, lt.spotExtra.z, lt.posRange.xyz);
      }
    }
    let phaseL = hgPhase(dot(viewDir, L), g);
    sum += lt.colorPower.rgb * (at * phaseL);
  }
  return sum;
}

@compute @workgroup_size(4, 4, 4)
fn cs_froxel_inject(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_fx.gridDims.x || gid.y >= u_fx.gridDims.y || gid.z >= u_fx.gridDims.z) { return; }

  let dimsF = vec3f(u_fx.gridDims.xyz);
  let zJitter = u_fx.blendJitter.y;
  let uv = (vec2f(gid.xy) + 0.5) / dimsF.xy;
  let n = max(u_fx.nearMaxFalloffG.x, 0.01);
  let maxDist = max(u_fx.nearMaxFalloffG.y, n + 1.0);
  let linZ = sliceToLinZ(f32(gid.z) + 0.5 + zJitter, dimsF.z, n, maxDist);
  let wp = froxelWorldPos(uv, linZ, n, maxDist);

  let baseDensity = max(u_fx.fogColorDensity.w, 0.0);
  let heightFalloff = max(u_fx.nearMaxFalloffG.z, 0.0);
  let trueY = wp.y + u_fx.rteOrigin.y - u_fx.sunColor.w;
  let heightFactor = exp(-max(trueY, 0.0) * heightFalloff);
  let ws = clamp(u_fx.blendJitter.z, 0.0, 0.95);
  let wisp = (1.0 - ws) + ws * noise3((wp + u_fx.rteOrigin.xyz) * 0.08 + vec3f(u_fx.camPosTime.w * 0.12, 0.0, u_fx.camPosTime.w * 0.07));
  let sigmaT = baseDensity * heightFactor * wisp;

  let viewDir = fxSafeNorm(wp - u_fx.camPosTime.xyz, vec3f(0.0, 0.0, -1.0));
  let sunDir = fxSafeNorm(u_fx.sunDirPower.xyz, vec3f(0.4, 0.6, 0.7));
  let g = clamp(u_fx.nearMaxFalloffG.w, -0.85, 0.85);
  let phase = hgPhase(dot(viewDir, sunDir), g);
  let sunVis = select(1.0, evFroxelSunSh(wp, linZ), u_fx.sunDirPower.w > 1e-4);
  let sunScat = u_fx.sunColor.rgb * (u_fx.sunDirPower.w * phase * sunVis);
  // Isotropic sky radiance integrated over 4*pi with normalized phase equals ambientColor (no extra 1/(4*pi)!).
  let ambScat = u_fx.ambientColor.rgb;
  let lampScat = evalFroxelLamps(wp, viewDir, g);
  let inScat = (sunScat + ambScat + lampScat) * u_fx.fogColorDensity.rgb * sigmaT;
  var cur = vec4f(max(inScat, vec3f(0.0)), sigmaT);

  // Temporal reprojection into previous 3D froxel volume.
  let tBlend = u_fx.blendJitter.x;
  if (tBlend > 0.001) {
    let prevH = u_fx.prevViewProj * vec4f(wp, 1.0);
    if (prevH.w > 1e-4) {
      let prevNdc = prevH.xyz / prevH.w;
      let prevUv = vec2f(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      let prevW = linZToNormSlice(prevH.w, n, maxDist);
      if (prevUv.x >= 0.0 && prevUv.x <= 1.0 && prevUv.y >= 0.0 && prevUv.y <= 1.0 && prevW >= 0.0 && prevW <= 1.0) {
        let prev = textureSampleLevel(prevMediaTex, linSamp, vec3f(prevUv, prevW), 0.0);
        cur = mix(cur, prev, clamp(tBlend, 0.0, 0.95));
      }
    }
  }

  textureStore(dstMediaTex, vec3i(gid), cur);
}
`;

export const FROXEL_INTEGRATE_WGSL = `
${FROXEL_UNI_STRUCT}

@group(0) @binding(0) var<uniform> u_fx: FroxelUniforms;
@group(0) @binding(1) var mediaTex: texture_3d<f32>;
@group(0) @binding(2) var dstIntegratedTex: texture_storage_3d<rgba16float, write>;

fn sliceEdgeZ(s: u32, depthF: f32, n: f32, f: f32) -> f32 {
  return n * pow(f / max(n, 1e-4), f32(s) / max(depthF, 1.0));
}

fn froxelInvCos(uv: vec2f) -> f32 {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let nH = u_fx.invViewProj * vec4f(ndc, 1.0, 1.0);
  let fH = u_fx.invViewProj * vec4f(ndc, 0.001, 1.0);
  let rayDir = normalize(fH.xyz / max(fH.w, 1e-6) - nH.xyz / max(nH.w, 1e-6));
  let cnH = u_fx.invViewProj * vec4f(0.0, 0.0, 1.0, 1.0);
  let cfH = u_fx.invViewProj * vec4f(0.0, 0.0, 0.001, 1.0);
  let camFwd = normalize(cfH.xyz / max(cfH.w, 1e-6) - cnH.xyz / max(cnH.w, 1e-6));
  return 1.0 / max(dot(rayDir, camFwd), 0.15);
}

@compute @workgroup_size(8, 8, 1)
fn cs_froxel_integrate(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u_fx.gridDims.x || gid.y >= u_fx.gridDims.y) { return; }

  let depthN = u_fx.gridDims.z;
  let depthF = f32(depthN);
  let n = max(u_fx.nearMaxFalloffG.x, 0.01);
  let maxDist = max(u_fx.nearMaxFalloffG.y, n + 1.0);
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(u_fx.gridDims.xy);
  // Physical ray distance per view-Z slice scales by 1/cos(theta) off-axis.
  let invCos = froxelInvCos(uv);

  var accumScat = vec3f(0.0);
  var accumTrans: f32 = 1.0;

  for (var z: u32 = 0u; z < depthN; z++) {
    let media = textureLoad(mediaTex, vec3i(i32(gid.x), i32(gid.y), i32(z)), 0);
    let inScat = max(media.rgb, vec3f(0.0));
    let sigmaT = max(media.a, 0.0);

    let z0 = sliceEdgeZ(z, depthF, n, maxDist);
    let z1 = sliceEdgeZ(z + 1u, depthF, n, maxDist);
    let stepLen = max((z1 - z0) * invCos, 1e-4);

    let sliceTrans = exp(-sigmaT * stepLen);
    let sliceScat = select(inScat * stepLen, (inScat - inScat * sliceTrans) / sigmaT, sigmaT > 1e-5);
    accumScat += accumTrans * sliceScat;
    accumTrans *= sliceTrans;

    textureStore(dstIntegratedTex, vec3i(i32(gid.x), i32(gid.y), i32(z)), vec4f(accumScat, accumTrans));
  }
}
`;

export const FROXEL_SAMPLE_WGSL = `
fn sampleFroxelFog(
  screenUv: vec2f,
  linearZ: f32,
  nearZ: f32,
  maxDist: f32,
  froxelTex: texture_3d<f32>,
  linSamp: sampler
) -> vec4f {
  let n = max(nearZ, 0.01);
  let f = max(maxDist, n + 1.0);
  let w = clamp(log(max(linearZ, n) / n) / max(log(f / n), 1e-4), 0.0, 1.0);
  return textureSampleLevel(froxelTex, linSamp, vec3f(clamp(screenUv, vec2f(0.001), vec2f(0.999)), w), 0.0);
}

fn applyFroxelFog(
  sceneColor: vec3f,
  screenUv: vec2f,
  linearZ: f32,
  nearZ: f32,
  maxDist: f32,
  froxelTex: texture_3d<f32>,
  linSamp: sampler
) -> vec3f {
  let fog = sampleFroxelFog(screenUv, linearZ, nearZ, maxDist, froxelTex, linSamp);
  return max(sceneColor * clamp(fog.a, 0.0, 1.0) + max(fog.rgb, vec3f(0.0)), vec3f(0.0));
}
`;

export const FROXEL_APPLY_WGSL = `
struct FroxelApplyUniforms {
  depthRange: vec4f, // x=nearZ, y=farZ, z=maxDist, w=0
  screenDims: vec4f, // x=fullW, y=fullH, z=drsW, w=drsH
};
struct FroxelVsOut {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
};
@group(0) @binding(0) var<uniform> u_fa: FroxelApplyUniforms;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var froxelTex: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
${FROXEL_SAMPLE_WGSL}
fn rzLinFx(d: f32, n: f32, f: f32) -> f32 {
  return (f * n) / max(n + d * (f - n), 1e-6);
}
@vertex fn vs_froxel_apply(@builtin(vertex_index) v: u32) -> FroxelVsOut {
  let p = vec2f(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0;
  return FroxelVsOut(vec4f(p, 0.0, 1.0), vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5));
}
@fragment fn fs_froxel_apply(i: FroxelVsOut) -> @location(0) vec4f {
  let mx = vec2i(max(u_fa.screenDims.xy, vec2f(1.0))) - vec2i(1);
  let px = clamp(vec2i(i.clip.xy), vec2i(0), mx);
  let d0 = textureLoad(depthTex, px, 0);
  let n = max(u_fa.depthRange.x, 0.01);
  let f = max(u_fa.depthRange.y, n + 1.0);
  let maxD = max(u_fa.depthRange.z, n + 1.0);
  let linZ = select(maxD, rzLinFx(d0, n, f), d0 > 1e-6);
  let fog = sampleFroxelFog(i.uv, linZ, n, maxD, froxelTex, linSamp);
  return vec4f(max(fog.rgb, vec3f(0.0)), clamp(fog.a, 0.0, 1.0));
}
`;

function norm3(v, fb) {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-12 ? [v[0] / l, v[1] / l, v[2] / l] : fb;
}

function hgPhaseCpu(cosT, g) {
  const g2 = g * g;
  const d = Math.max(1 + g2 - 2 * g * cosT, 1e-4);
  return INV_FOUR_PI * (1 - g2) / (d * Math.sqrt(d));
}

function smoothstepCpu(e0, e1, x) {
  const t = Math.max(0, Math.min(1, (x - e0) / Math.max(e1 - e0, 1e-8)));
  return t * t * (3 - 2 * t);
}

/** CPU mirror of cs_froxel_inject + cs_froxel_integrate along a single view ray (exact radiative-transfer parity). */
export function evalFroxelColumnCpu(opts = {}) {
  const depthN = Math.max(8, (opts.depth ?? FROXEL_GRID.depth) | 0);
  const nearZ = Math.max(opts.near ?? 0.1, 0.01);
  const maxDist = Math.max(opts.maxDistance ?? 120, nearZ + 1);
  const limitZ = Math.min(opts.distance ?? maxDist, maxDist);
  const baseDensity = Math.max(opts.density ?? 0.015, 0);
  const heightFalloff = Math.max(opts.heightFalloff ?? 0.08, 0);
  const baseHeight = opts.baseHeight ?? 0;
  const g = Math.max(-0.85, Math.min(0.85, opts.anisotropy ?? 0.55));
  const cam = opts.camPos ?? [0, 2, 0];
  const rayDir = norm3(opts.rayDir ?? [0, 0, -1], [0, 0, -1]);
  const camFwd = norm3(opts.camFwd ?? rayDir, rayDir);
  const cosRay = Math.max(rayDir[0] * camFwd[0] + rayDir[1] * camFwd[1] + rayDir[2] * camFwd[2], 0.15);
  const invCos = 1 / cosRay;
  const sunDir = norm3(opts.sunDir ?? [0.4, 0.6, 0.7], [0.4, 0.6, 0.7]);
  const sunPower = opts.sunPower ?? 4.0;
  const sunCol = opts.sunColor ?? [1, 0.94, 0.84];
  const ambCol = opts.ambientColor ?? [0.62, 0.76, 0.90];
  const fogCol = opts.fogColor ?? [1, 1, 1];
  const sunVisFn = typeof opts.sunVisibilityFn === 'function' ? opts.sunVisibilityFn : null;
  const lights = Array.isArray(opts.lights) ? opts.lights : [];

  const phaseSun = hgPhaseCpu(rayDir[0] * sunDir[0] + rayDir[1] * sunDir[1] + rayDir[2] * sunDir[2], g);
  let rAcc = 0, gAcc = 0, bAcc = 0, trans = 1;

  for (let z = 0; z < depthN; z++) {
    const z0 = froxelSliceToLinearZ(z, depthN, nearZ, maxDist);
    const z1Full = froxelSliceToLinearZ(z + 1, depthN, nearZ, maxDist);
    if (z0 >= limitZ) break;
    const z1 = Math.min(z1Full, limitZ);
    const zMid = 0.5 * (z0 + z1);
    const stepLen = Math.max((z1 - z0) * invCos, 1e-4);
    const rayT = zMid * invCos;
    const wx = cam[0] + rayDir[0] * rayT, wy = cam[1] + rayDir[1] * rayT, wz = cam[2] + rayDir[2] * rayT;
    const hFac = Math.exp(-Math.max(wy - baseHeight, 0) * heightFalloff);
    const sigmaT = baseDensity * hFac;
    const sunVis = sunPower > 1e-4 ? (sunVisFn ? sunVisFn([wx, wy, wz], zMid) : 1) : 1;
    let sr = sunCol[0] * (sunPower * phaseSun * sunVis) + ambCol[0];
    let sg = sunCol[1] * (sunPower * phaseSun * sunVis) + ambCol[1];
    let sb = sunCol[2] * (sunPower * phaseSun * sunVis) + ambCol[2];

    for (let i = 0; i < lights.length; i++) {
      const lt = lights[i];
      if (!lt || lt.enabled === false) continue;
      const col = lt.color ?? [1, 0.85, 0.55];
      const pw = lt.intensity ?? 10;
      let lx, ly, lz, at = pw;
      if (lt.type === 'directional') {
        const d = norm3(lt.dir ?? [0, -1, 0], [0, -1, 0]);
        lx = -d[0]; ly = -d[1]; lz = -d[2];
      } else {
        const lp = lt.pos ?? [0, 5, 0];
        const dx = lp[0] - wx, dy = lp[1] - wy, dz = lp[2] - wz;
        const d2 = dx * dx + dy * dy + dz * dz;
        const rn = Math.max(lt.range ?? 45, 0.25), rn2 = rn * rn;
        if (d2 >= rn2) continue;
        const invD = 1 / Math.sqrt(Math.max(d2, 1e-4));
        lx = dx * invD; ly = dy * invD; lz = dz * invD;
        const rr = d2 / rn2, wn = Math.max(1 - rr * rr, 0);
        const rad = lt.radius ?? 0.25;
        at = (at * wn * wn) / (d2 + Math.max(rad * rad, 0.08));
        if (lt.type === 'spot' || lt.dir) {
          const sd = norm3(lt.dir ?? [0, -1, 0], [0, -1, 0]);
          const outer = Math.cos(lt.outerCone ?? 0.45);
          const inner = Math.cos(lt.innerCone ?? (lt.outerCone ?? 0.45) * 0.65);
          at *= smoothstepCpu(outer, Math.max(inner, outer + 0.001), -(lx * sd[0] + ly * sd[1] + lz * sd[2]));
        }
        if (at <= 1e-4) continue;
      }
      const pL = hgPhaseCpu(rayDir[0] * lx + rayDir[1] * ly + rayDir[2] * lz, g);
      sr += col[0] * at * pL; sg += col[1] * at * pL; sb += col[2] * at * pL;
    }

    const inR = Math.max(sr * fogCol[0] * sigmaT, 0);
    const inG = Math.max(sg * fogCol[1] * sigmaT, 0);
    const inB = Math.max(sb * fogCol[2] * sigmaT, 0);
    const sliceTrans = Math.exp(-sigmaT * stepLen);
    const k = sigmaT > 1e-5 ? (1 - sliceTrans) / sigmaT : stepLen;
    rAcc += trans * inR * k;
    gAcc += trans * inG * k;
    bAcc += trans * inB * k;
    trans *= sliceTrans;
  }
  return { inScatter: [rAcc, gAcc, bAcc], transmittance: trans };
}

/** CPU mirror of the two-segment join: surface applyAerialFog beyond maxDistance + post-froxel-apply over [near, maxDistance]. */
export function evalJoinedFogHazeCpu({
  distance = 100,
  maxDistance = 120,
  froxelDensity = 0.015,
  hazeDensity = 0.003,
  horizonColor = [0.62, 0.76, 0.90],
  surfaceColor = [0.1, 0.1, 0.1],
  height = 0,
  waterLevel = 0,
  fogHeightFalloff = 0.03,
} = {}) {
  const dsE = Math.max(distance - maxDistance, 0);
  let c0 = surfaceColor[0], c1 = surfaceColor[1], c2 = surfaceColor[2];
  if (dsE > 1e-4 && hazeDensity > 1e-5) {
    const hf = Math.exp(-Math.max(height - waterLevel, 0) * Math.max(fogHeightFalloff, 0.002));
    const f = Math.max(0, Math.min(0.96, 1 - Math.exp(-dsE * hazeDensity * (0.35 + 0.65 * hf))));
    c0 += (horizonColor[0] - c0) * f;
    c1 += (horizonColor[1] - c1) * f;
    c2 += (horizonColor[2] - c2) * f;
  }
  const col = evalFroxelColumnCpu({
    distance: Math.min(distance, maxDistance),
    maxDistance,
    density: froxelDensity,
    heightFalloff: 0,
    wispStrength: 0,
    ambientColor: horizonColor,
    sunPower: 0,
  });
  return [
    c0 * col.transmittance + col.inScatter[0],
    c1 * col.transmittance + col.inScatter[1],
    c2 * col.transmittance + col.inScatter[2],
  ];
}

function packStandaloneLights(lights, out, cam, maxDist) {
  let n = 0;
  for (let i = 0; i < lights.length && n < MAX_FROXEL_LIGHTS; i++) {
    const l = lights[i];
    if (!l || l.enabled === false) continue;
    const o = n * 16;
    const col = Array.isArray(l.color) ? l.color : [1, 0.85, 0.55];
    const pw = Number.isFinite(l.intensity) ? l.intensity : 10;
    const type = l.type ?? (l.dir != null ? 'spot' : 'point');
    out.fill(0, o, o + 16);
    out[o + 4] = col[0] ?? 1; out[o + 5] = col[1] ?? 0.85; out[o + 6] = col[2] ?? 0.55; out[o + 7] = pw;
    if (type === 'directional') {
      const d = norm3(l.dir ?? [0, -1, 0], [0, -1, 0]);
      out[o + 3] = 1e6; out[o + 8] = d[0]; out[o + 9] = d[1]; out[o + 10] = d[2];
      out[o + 11] = out[o + 12] = -2; out[o + 13] = 0.25; out[o + 15] = 2;
    } else {
      const p = l.pos ?? [0, 5, 0];
      const rn = Math.max(Number.isFinite(l.range) ? l.range : Math.min(5000, Math.max(45, Math.sqrt(Math.max(pw, 0.1) / 0.002))), 0.25);
      const dx = p[0] - cam[0], dy = p[1] - cam[1], dz = p[2] - cam[2];
      if (dx * dx + dy * dy + dz * dz > (maxDist + rn) * (maxDist + rn)) continue;
      out[o] = p[0]; out[o + 1] = p[1]; out[o + 2] = p[2]; out[o + 3] = rn;
      out[o + 11] = out[o + 12] = -2; out[o + 13] = Number.isFinite(l.radius) ? l.radius : 0.25; out[o + 15] = 1;
      if (type === 'spot') {
        const d = norm3(l.dir ?? [0, -1, 0], [0, -1, 0]);
        const outer = Number.isFinite(l.outerCone) ? l.outerCone : 0.45;
        const inner = Number.isFinite(l.innerCone) ? l.innerCone : outer * 0.65;
        out[o + 8] = d[0]; out[o + 9] = d[1]; out[o + 10] = d[2];
        out[o + 11] = Math.cos(outer); out[o + 12] = Math.cos(inner);
      }
    }
    n++;
  }
  return n;
}

export class FroxelFogPass {
  constructor(device, opts = {}) {
    this.device = device;
    this.disposed = false;
    this.width = Math.max(16, (opts.width ?? FROXEL_GRID.width) | 0);
    this.height = Math.max(16, (opts.height ?? FROXEL_GRID.height) | 0);
    this.depth = Math.max(8, (opts.depth ?? FROXEL_GRID.depth) | 0);
    this.maxDistance = opts.maxDistance ?? 120.0;
    this.density = opts.density ?? 0.015;
    this.heightFalloff = opts.heightFalloff ?? 0.08;
    this.baseHeight = opts.baseHeight ?? 0.0;
    this.anisotropy = opts.anisotropy ?? 0.55;
    this.temporalBlend = opts.temporalBlend ?? 0.88;
    this.wispStrength = opts.wispStrength ?? 0.28;
    this.color = opts.color ?? opts.fogColor ?? null;
    this.historyIdx = 0;
    this.hasHistory = false;
    this.frameIndex = 0;

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    this.uniBuf = device.createBuffer({
      size: UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniData = new ArrayBuffer(UNIFORM_BYTES);
    this._uniF32 = new Float32Array(this.uniData);
    this._uniU32 = new Uint32Array(this.uniData);

    this.lightBuf = device.createBuffer({
      label: 'froxel-lights',
      size: MAX_FROXEL_LIGHTS * 64,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this._lightUpload = new Float32Array(MAX_FROXEL_LIGHTS * 16);

    const SH_USAGE = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
    this._dummyShadowTex = device.createTexture({
      label: 'froxel-dummy-csm',
      size: [1, 1, 4],
      format: 'depth16unorm',
      usage: SH_USAGE,
    });
    this._dummyShadowView = this._dummyShadowTex.createView({ dimension: '2d-array' });
    this._dummyLocalShadowTex = device.createTexture({
      label: 'froxel-dummy-local-sh',
      size: [1, 1, 2],
      format: 'depth16unorm',
      usage: SH_USAGE,
    });
    this._dummyLocalShadowView = this._dummyLocalShadowTex.createView({ dimension: '2d-array' });
    this._dummyShadowSamp = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      compare: 'less-equal',
    });
    this._dummyLocalMatsBuf = device.createBuffer({
      label: 'froxel-dummy-local-mats',
      size: 12 * 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const USAGE_3D = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
    this.mediaTex = [
      device.createTexture({ dimension: '3d', size: [this.width, this.height, this.depth], format: 'rgba16float', usage: USAGE_3D }),
      device.createTexture({ dimension: '3d', size: [this.width, this.height, this.depth], format: 'rgba16float', usage: USAGE_3D }),
    ];
    this.mediaView = this.mediaTex.map((t) => t.createView({ dimension: '3d' }));
    this.integratedTex = device.createTexture({
      dimension: '3d',
      size: [this.width, this.height, this.depth],
      format: 'rgba16float',
      usage: USAGE_3D,
    });
    this.integratedView = this.integratedTex.createView({ dimension: '3d' });

    const C = GPUShaderStage.COMPUTE;
    const sto3d = { storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } };
    this.bglInject = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 2, visibility: C, sampler: { type: 'filtering' } },
        { binding: 3, visibility: C, ...sto3d },
        { binding: 4, visibility: C, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
        { binding: 5, visibility: C, sampler: { type: 'comparison' } },
        { binding: 6, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: C, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
        { binding: 8, visibility: C, buffer: { type: 'uniform' } },
      ],
    });
    this.bglIntegrate = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 2, visibility: C, ...sto3d },
      ],
    });

    this.pInject = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglInject] }),
      compute: { module: device.createShaderModule({ code: FROXEL_INJECT_WGSL }), entryPoint: 'cs_froxel_inject' },
    });
    this.pIntegrate = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bglIntegrate] }),
      compute: { module: device.createShaderModule({ code: FROXEL_INTEGRATE_WGSL }), entryPoint: 'cs_froxel_integrate' },
    });

    this._sunTex = null;
    this._sunView = null;
    this._locTex = null;
    this._locView = null;
    this._boundShView = null;
    this._boundShSamp = null;
    this._boundLocShView = null;
    this._boundLocMatsBuf = null;
    this.bgInject = [null, null];
    this._syncInjectBindGroups(this._dummyShadowView, this._dummyShadowSamp, this._dummyLocalShadowView, this._dummyLocalMatsBuf);

    this.bgIntegrate = [0, 1].map((srcIdx) => device.createBindGroup({
      layout: this.bglIntegrate,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: UNIFORM_BYTES } },
        { binding: 1, resource: this.mediaView[srcIdx] },
        { binding: 2, resource: this.integratedView },
      ],
    }));
    this.applyUniBuf = null;
    this.applyUniF32 = new Float32Array(8);
    this.bglApply = null;
    this.pApply = null;
    this._applyDepthView = null;
    this._applyBg = null;
  }

  _syncInjectBindGroups(shView, shSamp, locShView, locMatsBuf) {
    if (
      this.bgInject[0]
      && this._boundShView === shView
      && this._boundShSamp === shSamp
      && this._boundLocShView === locShView
      && this._boundLocMatsBuf === locMatsBuf
    ) return;
    this._boundShView = shView;
    this._boundShSamp = shSamp;
    this._boundLocShView = locShView;
    this._boundLocMatsBuf = locMatsBuf;
    this.bgInject = [0, 1].map((dstIdx) => this.device.createBindGroup({
      layout: this.bglInject,
      entries: [
        { binding: 0, resource: { buffer: this.uniBuf, offset: 0, size: UNIFORM_BYTES } },
        { binding: 1, resource: this.mediaView[1 - dstIdx] },
        { binding: 2, resource: this.sampler },
        { binding: 3, resource: this.mediaView[dstIdx] },
        { binding: 4, resource: shView },
        { binding: 5, resource: shSamp },
        { binding: 6, resource: { buffer: this.lightBuf, offset: 0, size: MAX_FROXEL_LIGHTS * 64 } },
        { binding: 7, resource: locShView },
        { binding: 8, resource: { buffer: locMatsBuf, offset: 0, size: 12 * 64 } },
      ],
    }));
  }

  _resolveArrayView(texOrView, cacheKeyTex, cacheKeyView, fallbackView) {
    if (!texOrView) return fallbackView;
    if (typeof texOrView.createView === 'function') {
      if (this[cacheKeyTex] !== texOrView) {
        this[cacheKeyTex] = texOrView;
        this[cacheKeyView] = texOrView.createView({ dimension: '2d-array' });
      }
      return this[cacheKeyView];
    }
    return texOrView;
  }

  _uploadLights(params, cam, maxDist) {
    const q = this.device.queue;
    if (params.lightData && params.lightCount > 0) {
      const total = params.lightCount | 0;
      const src = params.lightData;
      if (total <= MAX_FROXEL_LIGHTS) {
        q.writeBuffer(this.lightBuf, 0, src, 0, total * 16);
        return total;
      }
      // Pick up to MAX_FROXEL_LIGHTS closest/brightest lamps within froxel reach (directional lights kept first).
      const picked = [];
      const cx = cam[0], cy = cam[1], cz = cam[2];
      for (let i = 0; i < total; i++) {
        const o = i * 16;
        const kind = src[o + 15];
        if (kind < 0.5) continue;
        if (kind > 1.5) {
          picked.push([i, 1e12 + (src[o + 7] || 0)]);
        } else {
          const rn = Math.max(src[o + 3] || 0.25, 0.25);
          const dx = src[o] - cx, dy = src[o + 1] - cy, dz = src[o + 2] - cz;
          const d2 = dx * dx + dy * dy + dz * dz;
          const reach = maxDist + rn;
          if (d2 > reach * reach) continue;
          picked.push([i, (src[o + 7] || 0) / (d2 + 1.0)]);
        }
      }
      picked.sort((a, b) => b[1] - a[1]);
      const cnt = Math.min(picked.length, MAX_FROXEL_LIGHTS);
      const dst = this._lightUpload;
      for (let k = 0; k < cnt; k++) {
        const sOff = picked[k][0] * 16;
        dst.set(src.subarray(sOff, sOff + 16), k * 16);
      }
      if (cnt > 0) q.writeBuffer(this.lightBuf, 0, dst, 0, cnt * 16);
      return cnt;
    }
    if (Array.isArray(params.lights) && params.lights.length > 0) {
      const cnt = packStandaloneLights(params.lights, this._lightUpload, cam, maxDist);
      if (cnt > 0) q.writeBuffer(this.lightBuf, 0, this._lightUpload, 0, cnt * 16);
      return cnt;
    }
    return 0;
  }

  _ensureApplyPass() {
    if (this.pApply || this.disposed) return;
    const d = this.device, F = GPUShaderStage.FRAGMENT;
    this.applyUniBuf = d.createBuffer({ label: 'froxel-apply-uni', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bglApply = d.createBindGroupLayout({
      label: 'froxel-apply-bgl',
      entries: [
        { binding: 0, visibility: F, buffer: { type: 'uniform' } },
        { binding: 1, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 2, visibility: F, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 3, visibility: F, sampler: { type: 'filtering' } },
      ],
    });
    const mod = d.createShaderModule({ label: 'froxel-apply-wgsl', code: FROXEL_APPLY_WGSL });
    this.pApply = d.createRenderPipeline({
      label: 'froxel-apply-pipe',
      layout: d.createPipelineLayout({ bindGroupLayouts: [this.bglApply] }),
      vertex: { module: mod, entryPoint: 'vs_froxel_apply' },
      fragment: {
        module: mod,
        entryPoint: 'fs_froxel_apply',
        targets: [{
          format: 'rgba16float',
          blend: {
            color: { srcFactor: 'one', dstFactor: 'src-alpha', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  executeApply(encoder, { targetView, depthView, width, height, drsW = width, drsH = height, near = 0.1, far = 1000.0, maxDistance = this.maxDistance }) {
    if (this.disposed || !targetView || !depthView) return 0;
    this._ensureApplyPass();
    const u = this.applyUniF32;
    u[0] = near; u[1] = far; u[2] = maxDistance; u[3] = 0;
    u[4] = width; u[5] = height; u[6] = drsW; u[7] = drsH;
    this.device.queue.writeBuffer(this.applyUniBuf, 0, u);
    if (!this._applyBg || this._applyDepthView !== depthView) {
      this._applyDepthView = depthView;
      this._applyBg = this.device.createBindGroup({
        layout: this.bglApply,
        entries: [
          { binding: 0, resource: { buffer: this.applyUniBuf, offset: 0, size: 32 } },
          { binding: 1, resource: depthView },
          { binding: 2, resource: this.integratedView },
          { binding: 3, resource: this.sampler },
        ],
      });
    }
    const pass = encoder.beginRenderPass({
      label: 'post-froxel-apply',
      colorAttachments: [{ view: targetView, loadOp: 'load', storeOp: 'store' }],
    });
    if (drsW < width || drsH < height) {
      pass.setViewport?.(0, 0, drsW, drsH, 0, 1);
      pass.setScissorRect?.(0, 0, drsW, drsH);
    }
    pass.setPipeline(this.pApply);
    pass.setBindGroup(0, this._applyBg);
    pass.draw(3);
    pass.end();
    return 1;
  }

  resetHistory() {
    this.hasHistory = false;
  }

  execute(encoder, params = {}) {
    if (this.disposed) return null;
    const f32 = this._uniF32;
    const u32 = this._uniU32;
    f32.fill(0);
    if (params.invViewProj) f32.set(params.invViewProj, 0);
    if (params.prevViewProj) f32.set(params.prevViewProj, 16);
    const cam = params.camPos ?? [0, 2, 0];
    f32[32] = cam[0]; f32[33] = cam[1]; f32[34] = cam[2]; f32[35] = params.time ?? 0;
    const sunDir = params.sunDir ?? [0.4, 0.6, 0.7];
    f32[36] = sunDir[0]; f32[37] = sunDir[1]; f32[38] = sunDir[2]; f32[39] = params.sunPower ?? 4.0;
    const sunCol = params.sunColor ?? [1.0, 0.94, 0.84];
    f32[40] = sunCol[0]; f32[41] = sunCol[1]; f32[42] = sunCol[2]; f32[43] = params.baseHeight ?? this.baseHeight;
    const ambCol = params.ambientColor ?? [0.62, 0.76, 0.90];
    f32[44] = ambCol[0]; f32[45] = ambCol[1]; f32[46] = ambCol[2]; f32[47] = 1.0;
    const fogCol = params.fogColor ?? this.color ?? [1.0, 1.0, 1.0];
    const maxDist = params.maxDistance ?? this.maxDistance;
    f32[48] = fogCol[0]; f32[49] = fogCol[1]; f32[50] = fogCol[2]; f32[51] = params.density ?? this.density;
    const lampCount = this._uploadLights(params, cam, maxDist);
    u32[52] = this.width; u32[53] = this.height; u32[54] = this.depth; u32[55] = lampCount;
    f32[56] = params.near ?? 0.1;
    f32[57] = maxDist;
    f32[58] = params.heightFalloff ?? this.heightFalloff;
    f32[59] = params.anisotropy ?? this.anisotropy;
    const frame = params.frameIndex ?? this.frameIndex++;
    const jitter = ((frame * 0.61803399) % 1) - 0.5;
    const shStrength = params.shadowMap ? Math.max(0, Math.min(1, params.shadowStrength ?? 0)) : 0;
    f32[60] = (this.hasHistory && !params.reset) ? (params.temporalBlend ?? this.temporalBlend) : 0.0;
    f32[61] = jitter * 0.5;
    f32[62] = params.wispStrength ?? this.wispStrength;
    f32[63] = shStrength;
    if (params.shadowViewProj0) f32.set(params.shadowViewProj0, 64);
    if (params.shadowViewProj1) f32.set(params.shadowViewProj1, 80);
    f32[96] = params.shadowSize ?? 1024;
    f32[97] = params.shadowNormalBias ?? 0;
    f32[98] = params.shadowBias0 ?? 0.00055;
    f32[99] = params.shadowBias1 ?? 0.00075;
    if (params.shadowCascade) f32.set(params.shadowCascade, 100);
    else { f32[100] = 1e9; f32[101] = 0; f32[102] = 0; f32[103] = 1.0; }
    const rte = params.rteOrigin;
    const locShCount = params.localShadowMap && params.localShadowMatrices ? (params.localShadowCount ?? 0) : 0;
    f32[104] = rte ? rte[0] : 0;
    f32[105] = rte ? rte[1] : 0;
    f32[106] = rte ? rte[2] : 0;
    f32[107] = locShCount;
    if (params.shadowViewProj2) f32.set(params.shadowViewProj2, 108);
    if (params.shadowViewProj3) f32.set(params.shadowViewProj3, 124);
    if (params.shadowExtra) f32.set(params.shadowExtra, 140);
    if (params.shadowBiasExtra) f32.set(params.shadowBiasExtra, 144);
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData);

    const shView = shStrength > 0.001
      ? this._resolveArrayView(params.shadowMap, '_sunTex', '_sunView', this._dummyShadowView)
      : this._dummyShadowView;
    const shSamp = params.shadowSampler ?? this._dummyShadowSamp;
    const locShView = locShCount > 0
      ? this._resolveArrayView(params.localShadowMap, '_locTex', '_locView', this._dummyLocalShadowView)
      : this._dummyLocalShadowView;
    const locMatsBuf = locShCount > 0 ? params.localShadowMatrices : this._dummyLocalMatsBuf;
    this._syncInjectBindGroups(shView, shSamp, locShView, locMatsBuf);

    const dstIdx = 1 - this.historyIdx;
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pInject);
    pass.setBindGroup(0, this.bgInject[dstIdx]);
    pass.dispatchWorkgroups(Math.ceil(this.width / 4), Math.ceil(this.height / 4), Math.ceil(this.depth / 4));

    pass.setPipeline(this.pIntegrate);
    pass.setBindGroup(0, this.bgIntegrate[dstIdx]);
    pass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8), 1);
    pass.end();

    this.historyIdx = dstIdx;
    this.hasHistory = true;
    return {
      volumeView: this.integratedView,
      sampler: this.sampler,
      width: this.width,
      height: this.height,
      depth: this.depth,
      maxDistance: maxDist,
    };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    for (const r of [
      this.mediaTex[0], this.mediaTex[1], this.integratedTex,
      this.uniBuf, this.applyUniBuf, this.lightBuf,
      this._dummyShadowTex, this._dummyLocalShadowTex, this._dummyLocalMatsBuf,
    ]) {
      try { r?.destroy(); } catch { /* gone with device */ }
    }
  }
}
