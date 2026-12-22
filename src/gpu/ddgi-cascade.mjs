// @gelatin/engine/gpu/ddgi-cascade — 2-Cascade Toroidal `gi: 'ddgi'` (24 m Indoor + 160 m Outdoor)
// Pillar 6A of Huge Worlds v1.4:
// - Cascade 0 (Near): 16x8x16 = 2,048 probes @ 1.5 m spacing (24 m x 12 m x 24 m), 24 probes/frame x 64 rays
// - Cascade 1 (Far):  16x8x16 = 2,048 probes @ 10.0 m spacing (160 m x 80 m x 160 m), 16 probes/frame x 64 rays
// - Fixed 10.0 MiB VRAM: ddgiIrrArray (2048x64x2 rgba16float = 2 MiB) + ddgiDistStateArray (4096x128x2 rgba16float = 8 MiB)
// - Relocated probe offsets + stateFlag packed in .ba corner texels (0,0) & (1,0) of ddgiDistStateArray (0 storage bufs in PBR!)
// - Fixes all 3 PATHTRACE_PROBES_WGSL bugs: scheduled probe list, relocated origins, and trace/blend Fibonacci rayRotation parity
//
// 100% Baseline WebGPU 1.0 & Naga 31.0.1 Legal:
// - DDGI_TRACE_CASCADE_WGSL: 7 CWBVH + 1 outRay = 8/8 storage buffers, 7/16 sampled textures, 4/12 uniform buffers, 4/16 samplers, 0 B LDS
// - DDGI_BLEND_CASCADE_WGSL: 1 storage buffer, 2 sampled snapshot textures, 2 rgba16float write storage textures, <= 3.1 KiB LDS
// - DDGI_SAMPLE_INCLUDE_WGSL: 0 storage buffers, 2 sampled texture arrays (@binding(23, 24)) + 1 uniform (@binding(25))

import { warnOnce } from '../core/index.mjs';
import { CWBVH_TRAVERSE_WGSL } from './scene-buffers.mjs';
import { VSM_UNIFORMS_WGSL } from './vsm.mjs';

export const DDGI_CASCADE_COUNT = 2;
export const DDGI_GRID_X = 16;
export const DDGI_GRID_Y = 8;
export const DDGI_GRID_Z = 16;
export const DDGI_PROBES_PER_CASCADE = DDGI_GRID_X * DDGI_GRID_Y * DDGI_GRID_Z; // 2,048

export const DDGI_NEAR_SPACING_M = 1.5;  // 24 m x 12 m x 24 m
export const DDGI_FAR_SPACING_M = 10.0;  // 160 m x 80 m x 160 m
export const DDGI_NEAR_BUDGET_PROBES = 24;
export const DDGI_FAR_BUDGET_PROBES = 16;
export const DDGI_MAX_PROBES_PER_FRAME = DDGI_NEAR_BUDGET_PROBES + DDGI_FAR_BUDGET_PROBES; // 40
export const DDGI_RAYS_PER_PROBE = 64;

export const DDGI_IRR_TILE = 8;   // 6x6 interior + 1-texel border
export const DDGI_DIST_TILE = 16; // 14x14 interior + 1-texel border
export const DDGI_IRR_ATLAS_W = DDGI_GRID_X * DDGI_GRID_Z * DDGI_IRR_TILE;   // 2,048
export const DDGI_IRR_ATLAS_H = DDGI_GRID_Y * DDGI_IRR_TILE;                 // 64
export const DDGI_DIST_ATLAS_W = DDGI_GRID_X * DDGI_GRID_Z * DDGI_DIST_TILE; // 4,096
export const DDGI_DIST_ATLAS_H = DDGI_GRID_Y * DDGI_DIST_TILE;               // 128

export const DDGI_CASCADE_UNIFORM_BYTES = 144; // 9 x vec4 (2 cascades x 4 vec4 + 1 global vec4)
export const DDGI_TRACE_UNIFORM_BYTES = 304;   // 19 x vec4 (rayRot[3], sky[4], counts[1], scheduledProbes[10], hdriParams[1])
export const DDGI_MAX_LIGHTS = 64;             // Uniform-safe cap (64 x 64 B + 16 B = 4,112 B <= 64 KiB, 0 extra storage bufs!)
export const DDGI_LIGHT_UNIFORM_BYTES = 16 + DDGI_MAX_LIGHTS * 64; // 4,112 B

const MULTI_BOUNCE_CLAMP_WARN = 'CascadedDdgiSystem: multiBounceGain > 1.0 was clamped to 1.0 (multi-bounce probe irradiance is energy-conserving; values above 1.0 can diverge to infinity).';

function clampMultiBounceGain(raw) {
  const v = raw === undefined ? 1.0 : Number(raw);
  if (!Number.isFinite(v)) {
    if (v > 1.0) {
      warnOnce(MULTI_BOUNCE_CLAMP_WARN);
      return 1.0;
    }
    return v < 0 ? 0.0 : 1.0;
  }
  if (v > 1.0) {
    warnOnce(MULTI_BOUNCE_CLAMP_WARN);
    return 1.0;
  }
  return v < 0 ? 0.0 : v;
}

export const DDGI_PROBE_STATE_ACTIVE = 0;
export const DDGI_PROBE_STATE_SLEEPING = 1;
export const DDGI_PROBE_STATE_INSIDE_SOLID = 2;

// ============================================================================
// Pure CPU Math Helpers: Toroidal Indexing, Reloc Corner Packing & Fibonacci Rotation
// ============================================================================

export function ddgiMod(v, n) {
  const r = v % n;
  return r < 0 ? r + n : r;
}

/**
 * Map a logical grid coordinate `(gx, gy, gz)` + cascade toroidal scroll offset `scrollMod`
 * to a physical probe index in `[0..2047]`.
 */
export function logicalToPhysicalProbe(gx, gy, gz, scrollMod, counts = [DDGI_GRID_X, DDGI_GRID_Y, DDGI_GRID_Z]) {
  const px = ddgiMod(gx + scrollMod[0], counts[0]);
  const py = ddgiMod(gy + scrollMod[1], counts[1]);
  const pz = ddgiMod(gz + scrollMod[2], counts[2]);
  return {
    px,
    py,
    pz,
    physIdx: (pz * counts[1] + py) * counts[0] + px,
  };
}

/**
 * Inverse mapping from physical probe index `[0..2047]` + `scrollMod` back to logical grid `(gx, gy, gz)`.
 */
export function physicalToLogicalProbe(physIdx, scrollMod, counts = [DDGI_GRID_X, DDGI_GRID_Y, DDGI_GRID_Z]) {
  const xy = counts[0] * counts[1];
  const pz = (physIdx / xy) | 0;
  const rem = physIdx - pz * xy;
  const py = (rem / counts[0]) | 0;
  const px = rem - py * counts[0];
  return {
    px,
    py,
    pz,
    gx: ddgiMod(px - scrollMod[0], counts[0]),
    gy: ddgiMod(py - scrollMod[1], counts[1]),
    gz: ddgiMod(pz - scrollMod[2], counts[2]),
  };
}

/**
 * Quantize a number to IEEE-754 binary16 (half float) for bit-exact CPU testing of
 * `rgba16float` corner-texel probe relocation packing.
 */
export function roundToF16(x) {
  if (typeof Math.f16round === 'function') return Math.f16round(x);
  // Portable IEEE-754 f16 roundtrip fallback
  const f32 = new Float32Array([x]);
  const u32 = new Uint32Array(f32.buffer)[0];
  const sign = (u32 >>> 31) ? -1 : 1;
  const exp = ((u32 >>> 23) & 0xff) - 127;
  const mant = u32 & 0x7fffff;
  if (exp > 15) return sign * 65504;
  if (exp < -14) return 0;
  const mant10 = Math.round(mant / 8192);
  return sign * (1 + mant10 / 1024) * Math.pow(2, exp);
}

/**
 * Pack relocated probe offset `[ox, oy, oz]` and `stateFlag` (`0=ACTIVE, 1=SLEEPING, 2=INSIDE_SOLID`)
 * into the `.ba` channels of tile corner texels `(0, 0)` and `(1, 0)` of `ddgiDistStateArray`.
 */
export function packProbeRelocCornerTexels(offset, stateFlag = DDGI_PROBE_STATE_ACTIVE, distRG0 = [1, 1], distRG1 = [1, 1]) {
  return {
    texel00: [roundToF16(distRG0[0]), roundToF16(distRG0[1]), roundToF16(offset[0]), roundToF16(offset[1])],
    texel10: [roundToF16(distRG1[0]), roundToF16(distRG1[1]), roundToF16(offset[2]), roundToF16(stateFlag)],
  };
}

/**
 * Unpack relocated probe offset and `stateFlag` from corner texels `(0, 0)` and `(1, 0)`.
 */
export function unpackProbeRelocCornerTexels(texel00, texel10) {
  return {
    offset: [texel00[2], texel00[3], texel10[2]],
    stateFlag: Math.round(texel10[3]),
  };
}

/**
 * Build a deterministic, uniform Haar-measure SO(3) orthogonal 3x3 rotation matrix
 * (Shoemake / Arvo 1992) shared identically by BOTH `DDGI_TRACE_CASCADE_WGSL` and
 * `DDGI_BLEND_CASCADE_WGSL` so ray directions match 100.0% every frame!
 */
export function buildSphericalFibRotation3x3(frameIndex) {
  // Low-discrepancy R3 quasirandom sequence in [0, 1)^3
  const n = (frameIndex >>> 0) + 1;
  const u1 = (n * 0.7548776662466927) % 1;
  const u2 = (n * 0.5698402909980532) % 1;
  const u3 = (n * 0.4301597090019468) % 1;

  // Shoemake uniform unit quaternion -> exact 3x3 orthogonal rotation matrix
  const s1 = Math.sqrt(Math.max(0, 1 - u1));
  const s2 = Math.sqrt(Math.max(0, u1));
  const t1 = Math.PI * 2 * u2;
  const t2 = Math.PI * 2 * u3;
  const qx = s1 * Math.sin(t1);
  const qy = s1 * Math.cos(t1);
  const qz = s2 * Math.sin(t2);
  const qw = s2 * Math.cos(t2);

  const xx = qx * qx, yy = qy * qy, zz = qz * qz;
  const xy = qx * qy, xz = qx * qz, yz = qy * qz;
  const wx = qw * qx, wy = qw * qy, wz = qw * qz;

  // Row-major 3x3 stored as 3 vec4 rows for WGSL alignment
  return {
    row0: [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
    row1: [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
    row2: [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
  };
}

/**
 * Deterministic golden-angle Fibonacci sphere direction multiplied by `rot3x3`
 * (1:1 CPU mirror of WGSL `ddgiFibRayDir`).
 */
export function ddgiFibonacciRayDir(rayIdx, raysPerProbe = DDGI_RAYS_PER_PROBE, rot3x3 = null) {
  const phi = Math.PI * (Math.sqrt(5) - 1);
  const y = 1 - ((rayIdx + 0.5) / Math.max(1, raysPerProbe)) * 2;
  const r = Math.sqrt(Math.max(0, 1 - y * y));
  const theta = phi * rayIdx;
  const dx = Math.cos(theta) * r;
  const dz = Math.sin(theta) * r;
  if (!rot3x3) return [dx, y, dz];
  const { row0, row1, row2 } = rot3x3;
  return [
    row0[0] * dx + row0[1] * y + row0[2] * dz,
    row1[0] * dx + row1[1] * y + row1[2] * dz,
    row2[0] * dx + row2[1] * y + row2[2] * dz,
  ];
}

// ============================================================================
// Shared DDGI WGSL Structs, Octahedral Math & Sampling Core
// ============================================================================

export const DDGI_UNIFORMS_WGSL = `
struct DdgiCascadeDesc {
  // xyz = RTE anchor (min corner of logical grid in current RTE space), w = spacing
  anchorSpacing: vec4f,
  // xyz = counts (16, 8, 16), w = maxRelocDist (0.45 * spacing)
  countsReloc: vec4f,
  // xyz = toroidal scrollMod (0..15, 0..7, 0..15), w = cascade flags
  scrollFlags: vec4i,
  // x = normalBias (0.20), y = viewBias (0.15), z = hysteresis (0.96), w = maxRayDist
  biasHystMaxD: vec4f,
};

struct DdgiCascadeUniform {
  cascades: array<DdgiCascadeDesc, 2>,
  // x = enabled (1|0), y = intensity, z = multiBounceGain (1.0, clamped <= 1.0), w = cascadeBlendFrac (0.20)
  globalParams: vec4f,
};
`;

const DDGI_OCT_HELPERS_WGSL = `
const DDGI_PI: f32 = 3.14159265359;

fn ddgiSignNz(v: vec2f) -> vec2f {
  return vec2f(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn ddgiOctEncode(nIn: vec3f) -> vec2f {
  let l1 = abs(nIn.x) + abs(nIn.y) + abs(nIn.z);
  var p = nIn.xy / max(l1, 1e-8);
  if (nIn.z < 0.0) {
    p = (vec2f(1.0) - abs(p.yx)) * ddgiSignNz(p);
  }
  return p;
}

fn ddgiOctDecode(e: vec2f) -> vec3f {
  var v = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let w = (vec2f(1.0) - abs(v.yx)) * ddgiSignNz(v.xy);
    v.x = w.x;
    v.y = w.y;
  }
  let len = length(v);
  return select(vec3f(0.0, 1.0, 0.0), v / len, len > 1e-8);
}

fn ddgiFibRayDir(rayIdx: u32, rayCount: u32, r0: vec3f, r1: vec3f, r2: vec3f) -> vec3f {
  let phi = 2.39996322973; // pi * (sqrt(5) - 1)
  let y = 1.0 - ((f32(rayIdx) + 0.5) / f32(max(rayCount, 1u))) * 2.0;
  let rad = sqrt(max(0.0, 1.0 - y * y));
  let th = phi * f32(rayIdx);
  let d = vec3f(cos(th) * rad, y, sin(th) * rad);
  return normalize(vec3f(dot(r0, d), dot(r1, d), dot(r2, d)));
}

fn ddgiTileOrigin(physIdx: u32, tileSize: u32) -> vec2i {
  let xy = ${DDGI_GRID_X * DDGI_GRID_Y}u;
  let pz = physIdx / xy;
  let rem = physIdx - pz * xy;
  let py = rem / ${DDGI_GRID_X}u;
  let px = rem - py * ${DDGI_GRID_X}u;
  let col = px + pz * ${DDGI_GRID_X}u;
  return vec2i(i32(col * tileSize), i32(py * tileSize));
}

fn ddgiLoadProbeReloc(distTex: texture_2d_array<f32>, physIdx: u32, cascade: u32) -> vec4f {
  let org = ddgiTileOrigin(physIdx, ${DDGI_DIST_TILE}u);
  let t0 = textureLoad(distTex, org, i32(cascade), 0i);
  let t1 = textureLoad(distTex, org + vec2i(1, 0), i32(cascade), 0i);
  return vec4f(t0.z, t0.w, t1.z, t1.w);
}

fn ddgiProbeOctUv(physIdx: u32, dir: vec3f, tileSize: u32, atlasSize: vec2f) -> vec2f {
  let oct = ddgiOctEncode(normalize(dir)) * 0.5 + vec2f(0.5);
  let inner = f32(tileSize - 2u);
  let org = vec2f(ddgiTileOrigin(physIdx, tileSize));
  return (org + vec2f(1.0) + oct * inner) / atlasSize;
}

fn ddgiSampleSingleCascade(
  irrTex: texture_2d_array<f32>,
  distTex: texture_2d_array<f32>,
  linSamp: sampler,
  desc: DdgiCascadeDesc,
  cascadeIdx: u32,
  worldPos: vec3f,
  N: vec3f,
  V: vec3f,
  blendFrac: f32,
) -> vec4f {
  let spacing = max(desc.anchorSpacing.w, 0.05);
  let countsF = desc.countsReloc.xyz;
  let countsI = vec3i(i32(countsF.x), i32(countsF.y), i32(countsF.z));
  let maxGrid = countsF - vec3f(1.0);

  let pBias = worldPos + (N * desc.biasHystMaxD.x + V * desc.biasHystMaxD.y) * spacing;
  let gridF = (pBias - desc.anchorSpacing.xyz) / spacing;

  // Smooth cascade fade in the outer 20% border margin
  let edgeDist = min(gridF, maxGrid - gridF);
  let minEdge = min(edgeDist.x, min(edgeDist.y, edgeDist.z));
  let fadeSpan = max(min(countsF.x, min(countsF.y, countsF.z)) * blendFrac, 0.5);
  let cascadeWeight = smoothstep(0.0, fadeSpan, minEdge);
  if (cascadeWeight <= 0.001) {
    return vec4f(0.0);
  }

  let baseCoord = clamp(vec3i(floor(gridF)), vec3i(0), countsI - vec3i(2));
  let alpha = clamp(gridF - vec3f(baseCoord), vec3f(0.0), vec3f(1.0));
  let scroll = desc.scrollFlags.xyz;
  let irrSize = vec2f(${DDGI_IRR_ATLAS_W}.0, ${DDGI_IRR_ATLAS_H}.0);
  let distSize = vec2f(${DDGI_DIST_ATLAS_W}.0, ${DDGI_DIST_ATLAS_H}.0);

  var sumIrr = vec3f(0.0);
  var sumW = 0.0;

  for (var i: u32 = 0u; i < 8u; i++) {
    let offI = vec3i(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
    let gc = baseCoord + offI;
    let physC = vec3u(
      u32((gc.x + scroll.x) & 15),
      u32((gc.y + scroll.y) & 7),
      u32((gc.z + scroll.z) & 15),
    );
    let physIdx = (physC.z * ${DDGI_GRID_Y}u + physC.y) * ${DDGI_GRID_X}u + physC.x;

    let reloc = ddgiLoadProbeReloc(distTex, physIdx, cascadeIdx);
    // Skip probes classified INSIDE_SOLID (state >= 1.5)
    if (reloc.w > 1.5) { continue; }

    let probePos = desc.anchorSpacing.xyz + vec3f(gc) * spacing + reloc.xyz;
    let trilin = mix(vec3f(1.0) - alpha, alpha, vec3f(offI));
    var w = max(trilin.x * trilin.y * trilin.z, 1e-4);

    let toProbe = probePos - worldPos;
    let toProbeLen = max(length(toProbe), 1e-4);
    let toProbeDir = toProbe / toProbeLen;

    // Smooth backface wrap weight
    let wrapDot = (dot(toProbeDir, N) + 1.0) * 0.5;
    w *= (wrapDot * wrapDot) + 0.02;

    // Chebyshev visibility against biased surface-to-probe distance
    let biasToProbe = probePos - pBias;
    let distToProbe = max(length(biasToProbe), 1e-4);
    let dirFromProbe = -biasToProbe / distToProbe;
    let distUv = ddgiProbeOctUv(physIdx, dirFromProbe, ${DDGI_DIST_TILE}u, distSize);
    let moments = textureSampleLevel(distTex, linSamp, distUv, i32(cascadeIdx), 0.0).xy;
    let meanD = moments.x;
    if (distToProbe > meanD) {
      let variance = max(abs(moments.y - meanD * meanD), 1e-4);
      let diff = distToProbe - meanD;
      let cheb = variance / (variance + diff * diff);
      w *= max(cheb * cheb * cheb, 0.005);
    }

    // Crush tiny weights to eliminate thin-wall light leaks
    if (w < 0.05) {
      w *= (w * w) * 400.0;
    }

    let irrUv = ddgiProbeOctUv(physIdx, N, ${DDGI_IRR_TILE}u, irrSize);
    let encIrr = max(textureSampleLevel(irrTex, linSamp, irrUv, i32(cascadeIdx), 0.0).rgb, vec3f(0.0));
    let decIrr = pow(encIrr, vec3f(2.5));
    sumIrr += decIrr * w;
    sumW += w;
  }

  if (sumW <= 1e-5) {
    return vec4f(0.0);
  }
  let linearIrr = pow(sumIrr / sumW, vec3f(2.0));
  return vec4f(linearIrr, cascadeWeight);
}

fn ddgiSampleTwoCascades(
  irrTex: texture_2d_array<f32>,
  distTex: texture_2d_array<f32>,
  linSamp: sampler,
  cfg: DdgiCascadeUniform,
  worldPos: vec3f,
  N: vec3f,
  V: vec3f,
  skyFallbackIrr: vec3f,
) -> vec3f {
  if (cfg.globalParams.x < 0.5) {
    return skyFallbackIrr;
  }
  let blendFrac = max(cfg.globalParams.w, 0.05);
  let c0 = ddgiSampleSingleCascade(irrTex, distTex, linSamp, cfg.cascades[0], 0u, worldPos, N, V, blendFrac);
  if (c0.a >= 0.999) {
    return c0.rgb * cfg.globalParams.y;
  }
  let c1 = ddgiSampleSingleCascade(irrTex, distTex, linSamp, cfg.cascades[1], 1u, worldPos, N, V, blendFrac);
  let farIrr = mix(skyFallbackIrr, c1.rgb * cfg.globalParams.y, c1.a);
  return mix(farIrr, c0.rgb * cfg.globalParams.y, c0.a);
}
`;

// ============================================================================
// 1. Drop-In PBR / VisBuffer Resolve Sampling Include (`@binding(23, 24, 25)`)
//    0 storage buffers, 2 sampled texture arrays, 1 uniform (reuses Group 0 hdriSampler!)
// ============================================================================

export const DDGI_SAMPLE_INCLUDE_WGSL = `
${DDGI_UNIFORMS_WGSL}
${DDGI_OCT_HELPERS_WGSL}

@group(0) @binding(23) var ddgiIrrArray: texture_2d_array<f32>;
@group(0) @binding(24) var ddgiDistStateArray: texture_2d_array<f32>;
@group(0) @binding(25) var<uniform> u_ddgi: DdgiCascadeUniform;

fn sampleDdgiCascades(worldPos: vec3f, N: vec3f, V: vec3f, skyFallbackIrr: vec3f) -> vec3f {
  return ddgiSampleTwoCascades(
    ddgiIrrArray,
    ddgiDistStateArray,
    hdriSampler,
    u_ddgi,
    worldPos,
    N,
    V,
    skyFallbackIrr,
  );
}
`;

// ============================================================================
// 2. Pass 1: 1-Ray CWBVH + VSM + Scene Lamps + HDRI Sky + Infinite-Bounce DDGI Trace Kernel
//    Explicit Compute Stage Slot Table (WebGPU 1.0 Baseline):
//    - Group 0 (7/8 storage): b1 vertices, b2 indices, b3 materials, b4 blasNodes, b5 blasTriIndices, b6 tlasNodes, b7 tlasInstances
//    - Group 1 (1/8 storage, 4/12 uniform, 7/16 sampled tex, 4/16 samplers):
//        b0 u_trace (U1), b1 u_ddgi (U2), b2 u_vsm (U3), b3 outRayRadianceDist (S8),
//        b4 ddgiIrrArray (T1), b5 ddgiDistStateArray (T2), b6 ddgiSampler (P1),
//        b7 shadowMap (T3), b8 shadowSampler (P2), b9 vsmPageTable (T4),
//        b10 hdriEnvTex (T5), b11 hdriSampler (P3), b12 u_lights (U4),
//        b13 sceneAlbedoTex (T6), b14 sceneExtAlbedoTex (T7), b15 sceneTexSampler (P4)
//    - Workgroup LDS: 0 B / 16,384 B, Storage textures: 0 / 4, Bind groups: 2 / 4
// ============================================================================

const DDGI_TRACE_UNIFORM_STRUCT_WGSL = `
struct DdgiTraceUniform {
  rayRotRow0: vec4f,      // xyz = row 0 of SO(3) Fibonacci rotation
  rayRotRow1: vec4f,      // xyz = row 1
  rayRotRow2: vec4f,      // xyz = row 2
  sunDirPower: vec4f,     // xyz = sunDir (toward sun), w = power
  sunColorAmb: vec4f,     // rgb = sunColor, w = ambStrength
  skyZenith: vec4f,       // rgb = zenith radiance, w = 0
  skyHorizon: vec4f,      // rgb = horizon radiance, w = 0
  counts: vec4u,          // x = scheduledCount (<=40), y = raysPerProbe (64), z = tlasInstanceCount, w = frameIndex
  // Packed scheduled probe entries: each u32 holds
  //   bits 0..10: physIdx (0..2047)
  //   bit  11:    cascadeIdx (0 | 1)
  //   bit  12:    resetHysteresisFlag (1 = newly scrolled boundary probe -> hyst=0 & reloc=0)
  // 10 x vec4u = 40 scheduled probes!
  scheduledProbes: array<vec4u, 10>,
  // x = hdriIntensity, y = hdriRotation (rad), z = hdriMaxMip, w = hdriMode (>0.25 skyBaked, >0.75 hdri)
  hdriParams: vec4f,
};

fn ddgiGetScheduledPacked(u: DdgiTraceUniform, slot: u32) -> u32 {
  let v = u.scheduledProbes[min(slot >> 2u, 9u)];
  let lane = slot & 3u;
  if (lane == 0u) { return v.x; }
  if (lane == 1u) { return v.y; }
  if (lane == 2u) { return v.z; }
  return v.w;
}
`;

export const DDGI_TRACE_CASCADE_WGSL = `
${CWBVH_TRAVERSE_WGSL}
${VSM_UNIFORMS_WGSL}
${DDGI_UNIFORMS_WGSL}
${DDGI_OCT_HELPERS_WGSL}
${DDGI_TRACE_UNIFORM_STRUCT_WGSL}

const DDGI_TWO_PI: f32 = 6.28318530718;
const DDGI_INV_PI: f32 = 0.31830988618;

struct DdgiLightGpu {
  posRange: vec4f,   // xyz = RTE position, w = range
  colorPower: vec4f, // rgb = linear color, w = intensity
  dirCos: vec4f,     // xyz = travel direction (spot/directional), w = cos(outerCone) or -2.0
  spotExtra: vec4f,  // x = cos(innerCone) or -2.0, y = radius, z = shadow/unused, w = type (0=off, 1=point/spot, 2=dir)
};

struct DdgiLightUniform {
  lightInfo: vec4u, // x = active light count (<= ${DDGI_MAX_LIGHTS})
  lights: array<DdgiLightGpu, ${DDGI_MAX_LIGHTS}>,
};

// Group 0: Exact Gelatin CWBVH scene buffers (7 read-only storage buffers)
@group(0) @binding(1) var<storage, read> vertices: array<SceneVertex>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<SceneMaterial>;
@group(0) @binding(4) var<storage, read> blasNodes: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> blasTriIndices: array<u32>;
@group(0) @binding(6) var<storage, read> tlasNodes: array<TlasNode>;
@group(0) @binding(7) var<storage, read> tlasInstances: array<TlasInstance>;

// Group 1: 1 storage buffer (total 8/8 <= 8!), 7 sampled textures (<= 16!), 4 uniforms (<= 12!), 4 samplers (<= 16!)
@group(1) @binding(0) var<uniform> u_trace: DdgiTraceUniform;
@group(1) @binding(1) var<uniform> u_ddgi: DdgiCascadeUniform;
@group(1) @binding(2) var<uniform> u_vsm: VsmUniforms;
@group(1) @binding(3) var<storage, read_write> outRayRadianceDist: array<vec4f>;
@group(1) @binding(4) var ddgiIrrArray: texture_2d_array<f32>;
@group(1) @binding(5) var ddgiDistStateArray: texture_2d_array<f32>;
@group(1) @binding(6) var ddgiSampler: sampler;
@group(1) @binding(7) var shadowMap: texture_depth_2d_array;
@group(1) @binding(8) var shadowSampler: sampler_comparison;
@group(1) @binding(9) var vsmPageTable: texture_2d_array<u32>;
@group(1) @binding(10) var hdriEnvTex: texture_2d<f32>;
@group(1) @binding(11) var hdriSampler: sampler;
@group(1) @binding(12) var<uniform> u_lights: DdgiLightUniform;
@group(1) @binding(13) var sceneAlbedoTex: texture_2d_array<f32>;
@group(1) @binding(14) var sceneExtAlbedoTex: texture_2d_array<f32>;
@group(1) @binding(15) var sceneTexSampler: sampler;

fn ddgiSafeNorm(v: vec3f, fb: vec3f) -> vec3f {
  let d = dot(v, v);
  return select(fb, v * inverseSqrt(d), d > 1e-24);
}

fn ddgiHdriUv(dir: vec3f, rot: f32) -> vec2f {
  let s = ddgiSafeNorm(dir, vec3f(0.0, 1.0, 0.0));
  let az = select(atan2(s.z, s.x), 0.0, abs(s.x) + abs(s.z) < 1e-7);
  return vec2f(fract((az + rot) * (1.0 / DDGI_TWO_PI) + 0.5), acos(clamp(s.y, -1.0, 1.0)) * DDGI_INV_PI);
}

fn ddgiEvalSkyMip(dir: vec3f, mipLevel: f32) -> vec3f {
  if (u_trace.hdriParams.w > 0.25) {
    let uv = ddgiHdriUv(dir, u_trace.hdriParams.y);
    let lod = clamp(mipLevel, 0.0, max(u_trace.hdriParams.z, 0.0));
    let sampleCol = textureSampleLevel(hdriEnvTex, hdriSampler, uv, lod).rgb;
    return max(sampleCol * max(u_trace.hdriParams.x, 0.0), vec3f(0.0));
  }
  let h = 1.0 - max(dir.y, 0.0);
  let h2 = h * h;
  var c = mix(u_trace.skyZenith.rgb, u_trace.skyHorizon.rgb, h2 * h);
  if (dir.y < 0.0) {
    c = mix(c, u_trace.skyHorizon.rgb * 0.25, smoothstep(0.0, -0.35, dir.y));
  }
  return max(c, vec3f(0.0));
}

fn ddgiEvalSky(dir: vec3f) -> vec3f {
  return ddgiEvalSkyMip(dir, 0.0);
}

fn ddgiEvalLamps(hitPos: vec3f, worldN: vec3f, albedo: vec3f) -> vec3f {
  let count = min(u_lights.lightInfo.x, ${DDGI_MAX_LIGHTS}u);
  if (count == 0u) {
    return vec3f(0.0);
  }
  let diffBrdf = albedo * DDGI_INV_PI;
  var sum = vec3f(0.0);
  for (var li: u32 = 0u; li < count; li++) {
    let lt = u_lights.lights[li];
    if (lt.spotExtra.w < 0.5) { continue; }
    var L: vec3f;
    var at = lt.colorPower.w;
    var maxShadowDist = 1e4;
    if (lt.spotExtra.w > 1.5) {
      L = ddgiSafeNorm(-lt.dirCos.xyz, vec3f(0.0, 1.0, 0.0));
    } else {
      let tl = lt.posRange.xyz - hitPos;
      let d2 = dot(tl, tl);
      let rn = max(lt.posRange.w, 0.25);
      let rn2 = rn * rn;
      if (d2 >= rn2) { continue; }
      let dist = sqrt(max(d2, 1e-6));
      L = tl / dist;
      maxShadowDist = max(dist - max(lt.spotExtra.y, 0.04), 0.0);
      let rr = d2 / rn2;
      let wn = max(1.0 - rr * rr, 0.0);
      at = (at * wn * wn) / (d2 + max(lt.spotExtra.y * lt.spotExtra.y, 0.08));
      if (lt.dirCos.w > -1.5) {
        let spotDir = ddgiSafeNorm(lt.dirCos.xyz, vec3f(0.0, -1.0, 0.0));
        at *= smoothstep(lt.dirCos.w, max(lt.spotExtra.x, lt.dirCos.w + 0.001), dot(-L, spotDir));
      }
    }
    let nl = max(dot(worldN, L), 0.0);
    if (nl <= 0.0001 || at <= 1e-4) { continue; }
    var sh = 1.0;
    if (u_trace.counts.z > 0u && maxShadowDist > 0.02) {
      let shHit = tlas_trace_scene(hitPos + worldN * 0.03, L, maxShadowDist, u_trace.counts.z, true);
      sh = select(1.0, 0.0, shHit.hit != 0u);
    }
    sum += diffBrdf * lt.colorPower.rgb * (at * nl * sh);
  }
  return sum;
}

fn ddgiEvalVsm1Tap(wp: vec3f, N: vec3f) -> f32 {
  if ((u_vsm.cfg.w & 1u) == 0u || u_vsm.filterParams.x <= 0.001) {
    return 1.0;
  }
  let lvlCnt = min(u_vsm.cfg.x, 8u);
  let atlasPages = f32(max(u_vsm.cfg.y, 1u));
  let invPages = 1.0 / atlasPages;
  let texel = 1.0 / (atlasPages * f32(max(u_vsm.cfg.z, 1u)));
  for (var l: u32 = 0u; l < lvlCnt; l++) {
    let sc = u_vsm.lightViewProj[l] * vec4f(wp + N * (u_vsm.levelParams[l].w * 2.0), 1.0);
    let suv = vec2f(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
    if (suv.x <= 0.01 || suv.x >= 0.99 || suv.y <= 0.01 || suv.y >= 0.99 || sc.z <= 0.0 || sc.z >= 1.0) {
      continue;
    }
    let vpF = suv * 64.0;
    let vp = clamp(vec2i(floor(vpF)), vec2i(0), vec2i(63));
    let org = u_vsm.levelOrigin[l];
    let tp = vec2i((vp.x + org.x) & 63, (vp.y + org.y) & 63);
    let entry = textureLoad(vsmPageTable, tp, i32(l), 0i).r;
    if ((entry & 0x80000000u) == 0u) { continue; }
    let physX = f32(entry & 31u);
    let physY = f32((entry >> 5u) & 31u);
    let pageMin = vec2f(physX, physY) * invPages;
    let localUv = clamp(vpF - vec2f(vp), vec2f(0.0), vec2f(1.0));
    let uv = clamp(pageMin + localUv * invPages, pageMin + vec2f(texel), pageMin + vec2f(invPages - texel));
    let rd = clamp(sc.z - u_vsm.filterParams.z, 0.0, 1.0);
    return textureSampleCompareLevel(shadowMap, shadowSampler, uv, 0i, rd);
  }
  return 1.0;
}

@compute @workgroup_size(64, 1, 1)
fn cs_ddgi_trace_cascade(@builtin(global_invocation_id) gid: vec3u) {
  let raysPerProbe = max(u_trace.counts.y, 1u);
  let totalRays = u_trace.counts.x * raysPerProbe;
  if (gid.x >= totalRays) { return; }

  let slot = gid.x / raysPerProbe;
  let rayIdx = gid.x - slot * raysPerProbe;
  let packed = ddgiGetScheduledPacked(u_trace, slot);
  let physIdx = packed & 0x7ffu;
  let cascadeIdx = (packed >> 11u) & 1u;
  let resetFlag = (packed >> 12u) & 1u;

  let desc = u_ddgi.cascades[cascadeIdx];
  let spacing = desc.anchorSpacing.w;
  let scroll = desc.scrollFlags.xyz;

  // Map physical probe index -> current toroidal logical grid coordinate
  let xy = ${DDGI_GRID_X * DDGI_GRID_Y}u;
  let pz = i32(physIdx / xy);
  let rem = physIdx - u32(pz) * xy;
  let py = i32(rem / ${DDGI_GRID_X}u);
  let px = i32(rem - u32(py) * ${DDGI_GRID_X}u);
  let gc = vec3i((px - scroll.x) & 15, (py - scroll.y) & 7, (pz - scroll.z) & 15);

  // Bug Fix #2: trace from REAL relocated probe offset (zeroed when newly scrolled!)
  var relocOffset = vec3f(0.0);
  if (resetFlag == 0u) {
    relocOffset = ddgiLoadProbeReloc(ddgiDistStateArray, physIdx, cascadeIdx).xyz;
  }
  let origin = desc.anchorSpacing.xyz + vec3f(gc) * spacing + relocOffset;

  // Bug Fix #3: exact rotated Fibonacci sphere ray direction shared with blend pass!
  let dir = ddgiFibRayDir(rayIdx, raysPerProbe, u_trace.rayRotRow0.xyz, u_trace.rayRotRow1.xyz, u_trace.rayRotRow2.xyz);

  let maxRayDist = max(desc.biasHystMaxD.w, spacing * 16.0);
  let hit = tlas_trace_scene(origin, dir, maxRayDist, u_trace.counts.z, false);

  if (hit.hit == 0u) {
    outRayRadianceDist[gid.x] = vec4f(ddgiEvalSky(dir), maxRayDist);
    return;
  }

  let i0 = indices[hit.triIndex * 3u];
  let i1 = indices[hit.triIndex * 3u + 1u];
  let i2 = indices[hit.triIndex * 3u + 2u];
  let v0 = vertices[i0];
  let v1 = vertices[i1];
  let v2 = vertices[i2];
  let w0 = 1.0 - hit.u - hit.v;
  let ln = normalize(v0.normal * w0 + v1.normal * hit.u + v2.normal * hit.v);
  let gnLocal = normalize(cross(v1.pos - v0.pos, v2.pos - v0.pos));
  let inst = tlasInstances[hit.instanceIndex];
  var worldN = normalize(vec3f(
    inst.invRow0.x * ln.x + inst.invRow1.x * ln.y + inst.invRow2.x * ln.z,
    inst.invRow0.y * ln.x + inst.invRow1.y * ln.y + inst.invRow2.y * ln.z,
    inst.invRow0.z * ln.x + inst.invRow1.z * ln.y + inst.invRow2.z * ln.z,
  ));
  let geoN = normalize(vec3f(
    inst.invRow0.x * gnLocal.x + inst.invRow1.x * gnLocal.y + inst.invRow2.x * gnLocal.z,
    inst.invRow0.y * gnLocal.x + inst.invRow1.y * gnLocal.y + inst.invRow2.y * gnLocal.z,
    inst.invRow0.z * gnLocal.x + inst.invRow1.z * gnLocal.y + inst.invRow2.z * gnLocal.z,
  ));

  let mat = materials[min(hit.materialId, max(arrayLength(&materials), 1u) - 1u)];
  let matFlags = u32(round(max(mat.clearcoatFlags.w, 0.0)));

  // Backface hit: single-sided solids store negative distance so blend pass relocates probes out of walls;
  // double-sided cards/foliage/cutout grilles flip normal and shade normally from both sides.
  if (dot(geoN, dir) > 0.0) {
    if ((matFlags & 2u) == 0u) {
      outRayRadianceDist[gid.x] = vec4f(0.0, 0.0, 0.0, -hit.t * 0.2);
      return;
    }
    worldN = -worldN;
  }

  let hitPos = origin + dir * hit.t;
  let surf = cwbvh_eval_hit_surface(hit);
  let albedo = max(surf.albedo, vec3f(0.0)) * (1.0 - clamp(surf.metallic, 0.0, 1.0));
  let emissive = surf.emissive;
  let sunDir = ddgiSafeNorm(u_trace.sunDirPower.xyz, vec3f(0.4, 0.8, 0.45));
  let nl = max(dot(worldN, sunDir), 0.0);

  var directSun = vec3f(0.0);
  if (nl > 0.001 && u_trace.sunDirPower.w > 0.0001) {
    var sh = 1.0;
    if ((u_vsm.cfg.w & 1u) != 0u && u_vsm.filterParams.x > 0.001) {
      sh = ddgiEvalVsm1Tap(hitPos, worldN);
    } else if (u_trace.counts.z > 0u) {
      let shHit = tlas_trace_scene(hitPos + worldN * 0.03, sunDir, 1e4, u_trace.counts.z, true);
      sh = select(1.0, 0.0, shHit.hit != 0u);
    }
    directSun = (albedo * DDGI_INV_PI) * u_trace.sunColorAmb.rgb * (u_trace.sunDirPower.w * nl * sh);
  }

  let directLamps = ddgiEvalLamps(hitPos, worldN, albedo);

  // Infinite multi-bounce feedback from previous frame's 2-cascade DDGI volume.
  // Probe irradiance already stores cosine-weighted irradiance / PI (L_avg = E / PI),
  // so Lambertian bounce radiance is albedo * prevIrr * gain (no extra division by PI).
  let skyFbScale = select(max(u_trace.sunColorAmb.w, 0.1), 1.0, u_trace.hdriParams.w > 0.75);
  let skyFb = ddgiEvalSkyMip(worldN, u_trace.hdriParams.z) * skyFbScale;
  var fbCfg = u_ddgi;
  fbCfg.globalParams.y = 1.0;
  let prevIrr = ddgiSampleTwoCascades(ddgiIrrArray, ddgiDistStateArray, ddgiSampler, fbCfg, hitPos, worldN, -dir, skyFb);
  let multiBounce = albedo * prevIrr * clamp(u_ddgi.globalParams.z, 0.0, 1.0);

  outRayRadianceDist[gid.x] = vec4f(max(emissive + directSun + directLamps + multiBounce, vec3f(0.0)), hit.t);
}
`;

// ============================================================================
// 3. Pass 2: Octahedral Irradiance + Distance Update, Border Gutter Copy & Probe Relocation
//    Storage buffers: 1 (<= 8), Sampled snap textures: 2 (<= 16), Storage textures: 2 (<= 4), LDS: <= 3.1 KiB
// ============================================================================

export const DDGI_BLEND_CASCADE_WGSL = `
${DDGI_UNIFORMS_WGSL}
${DDGI_OCT_HELPERS_WGSL}
${DDGI_TRACE_UNIFORM_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> u_trace: DdgiTraceUniform;
@group(0) @binding(1) var<uniform> u_ddgi: DdgiCascadeUniform;
@group(0) @binding(2) var<storage, read> inRayRadianceDist: array<vec4f>;
@group(0) @binding(3) var ddgiIrrSnap: texture_2d<f32>;
@group(0) @binding(4) var ddgiDistSnap: texture_2d<f32>;
@group(0) @binding(5) var ddgiIrrOut: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(6) var ddgiDistOut: texture_storage_2d_array<rgba16float, write>;

var<workgroup> wgRays: array<vec4f, ${DDGI_RAYS_PER_PROBE}>;
var<workgroup> wgTileIrr: array<vec4f, ${DDGI_IRR_TILE * DDGI_IRR_TILE}>;
var<workgroup> wgTileDist: array<vec2f, ${DDGI_DIST_TILE * DDGI_DIST_TILE}>;
var<workgroup> wgReloc: vec4f;

fn ddgiBorderMirrorCoord(lx: i32, ly: i32, tileSize: i32) -> vec2i {
  let inner = tileSize - 2;
  var ix = lx - 1;
  var iy = ly - 1;
  let outX = ix < 0 || ix >= inner;
  let outY = iy < 0 || iy >= inner;
  if (outX && outY) {
    ix = select(0, inner - 1, ix < 0);
    iy = select(0, inner - 1, iy < 0);
  } else if (outX) {
    ix = select(inner - 1, 0, ix < 0);
    iy = (inner - 1) - iy;
  } else if (outY) {
    iy = select(inner - 1, 0, iy < 0);
    ix = (inner - 1) - ix;
  }
  return vec2i(ix + 1, iy + 1);
}

@compute @workgroup_size(${DDGI_IRR_TILE}, ${DDGI_IRR_TILE}, 1)
fn cs_ddgi_update_irradiance(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
) {
  let slot = wid.x;
  let validSlot = slot < u_trace.counts.x;
  let raysPerProbe = min(max(u_trace.counts.y, 1u), ${DDGI_RAYS_PER_PROBE}u);

  if (validSlot && lidx < raysPerProbe) {
    wgRays[lidx] = inRayRadianceDist[slot * raysPerProbe + lidx];
  }
  workgroupBarrier();
  if (!validSlot) { return; }

  let packed = ddgiGetScheduledPacked(u_trace, slot);
  let physIdx = packed & 0x7ffu;
  let cascadeIdx = (packed >> 11u) & 1u;
  let resetFlag = (packed >> 12u) & 1u;
  let desc = u_ddgi.cascades[cascadeIdx];

  let isInterior = lid.x >= 1u && lid.x < ${DDGI_IRR_TILE - 1}u && lid.y >= 1u && lid.y < ${DDGI_IRR_TILE - 1}u;
  if (isInterior) {
    let octU = ((f32(lid.x - 1u) + 0.5) / ${DDGI_IRR_TILE - 2}.0) * 2.0 - 1.0;
    let octV = ((f32(lid.y - 1u) + 0.5) / ${DDGI_IRR_TILE - 2}.0) * 2.0 - 1.0;
    let texDir = ddgiOctDecode(vec2f(octU, octV));

    var accum = vec3f(0.0);
    var wSum = 0.0;
    for (var r: u32 = 0u; r < raysPerProbe; r++) {
      let rayData = wgRays[r];
      if (rayData.w < 0.0) { continue; } // Skip backface hits
      let rayDir = ddgiFibRayDir(r, raysPerProbe, u_trace.rayRotRow0.xyz, u_trace.rayRotRow1.xyz, u_trace.rayRotRow2.xyz);
      let w = max(dot(texDir, rayDir), 0.0);
      if (w > 1e-4) {
        accum += rayData.rgb * w;
        wSum += w;
      }
    }
    let newLinear = select(vec3f(0.0), accum / wSum, wSum > 1e-5);
    let newEnc = pow(max(newLinear, vec3f(0.0)), vec3f(0.2));

    let snapCoord = vec2i(i32(slot * ${DDGI_IRR_TILE}u + lid.x), i32(lid.y));
    let prevEnc = textureLoad(ddgiIrrSnap, snapCoord, 0i).rgb;
    let hyst = select(desc.biasHystMaxD.z, 0.0, resetFlag != 0u);
    let blended = mix(newEnc, prevEnc, hyst);
    wgTileIrr[lid.y * ${DDGI_IRR_TILE}u + lid.x] = vec4f(blended, 1.0);
  }
  workgroupBarrier();

  var outVal = wgTileIrr[lid.y * ${DDGI_IRR_TILE}u + lid.x];
  if (!isInterior) {
    let src = ddgiBorderMirrorCoord(i32(lid.x), i32(lid.y), ${DDGI_IRR_TILE});
    outVal = wgTileIrr[u32(src.y) * ${DDGI_IRR_TILE}u + u32(src.x)];
  }
  let tileOrg = ddgiTileOrigin(physIdx, ${DDGI_IRR_TILE}u);
  textureStore(ddgiIrrOut, tileOrg + vec2i(lid.xy), i32(cascadeIdx), outVal);
}

@compute @workgroup_size(${DDGI_DIST_TILE}, ${DDGI_DIST_TILE}, 1)
fn cs_ddgi_update_dist_reloc(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lidx: u32,
) {
  let slot = wid.x;
  let validSlot = slot < u_trace.counts.x;
  let raysPerProbe = min(max(u_trace.counts.y, 1u), ${DDGI_RAYS_PER_PROBE}u);

  if (validSlot && lidx < raysPerProbe) {
    wgRays[lidx] = inRayRadianceDist[slot * raysPerProbe + lidx];
  }
  workgroupBarrier();
  if (!validSlot) { return; }

  let packed = ddgiGetScheduledPacked(u_trace, slot);
  let physIdx = packed & 0x7ffu;
  let cascadeIdx = (packed >> 11u) & 1u;
  let resetFlag = (packed >> 12u) & 1u;
  let desc = u_ddgi.cascades[cascadeIdx];
  let spacing = desc.anchorSpacing.w;
  let maxReloc = desc.countsReloc.w;

  // Thread 0 executes probe backface relocation & classification (Majercik 2021)
  if (lidx == 0u) {
    let snapBase = vec2i(i32(slot * ${DDGI_DIST_TILE}u), 0);
    let prevT0 = textureLoad(ddgiDistSnap, snapBase, 0i);
    let prevT1 = textureLoad(ddgiDistSnap, snapBase + vec2i(1, 0), 0i);
    var offset = select(vec3f(prevT0.z, prevT0.w, prevT1.z), vec3f(0.0), resetFlag != 0u);

    var bfCount: u32 = 0u;
    var closestBfDist = 1e9;
    var closestBfDir = vec3f(0.0);
    var closestFfDist = 1e9;
    var closestFfDir = vec3f(0.0);
    var farthestFfDist = 0.0;
    var farthestFfDir = vec3f(0.0, 1.0, 0.0);

    for (var r: u32 = 0u; r < raysPerProbe; r++) {
      let d = wgRays[r].w;
      let rayDir = ddgiFibRayDir(r, raysPerProbe, u_trace.rayRotRow0.xyz, u_trace.rayRotRow1.xyz, u_trace.rayRotRow2.xyz);
      if (d < 0.0) {
        bfCount++;
        let bd = -d * 5.0; // undo 0.2 scaling
        if (bd < closestBfDist) {
          closestBfDist = bd;
          closestBfDir = rayDir;
        }
      } else {
        if (d < closestFfDist) {
          closestFfDist = d;
          closestFfDir = rayDir;
        }
        if (d > farthestFfDist) {
          farthestFfDist = d;
          farthestFfDir = rayDir;
        }
      }
    }

    let bfFrac = f32(bfCount) / f32(max(raysPerProbe, 1u));
    var stateFlag = 0.0; // ACTIVE
    if (bfFrac > 0.25) {
      let push = closestBfDir * (closestBfDist + spacing * 0.15);
      let cand = offset + push;
      if (length(cand) <= maxReloc) {
        offset = cand;
      } else {
        offset = normalize(cand) * maxReloc;
        stateFlag = 2.0; // INSIDE_SOLID
      }
    } else if (closestFfDist < spacing * 0.12) {
      let nudge = farthestFfDir * min(spacing * 0.12 - closestFfDist, spacing * 0.15);
      let cand = offset + nudge;
      offset = select(normalize(cand) * maxReloc, cand, length(cand) <= maxReloc);
    }
    wgReloc = vec4f(offset, stateFlag);
  }

  let isInterior = lid.x >= 1u && lid.x < ${DDGI_DIST_TILE - 1}u && lid.y >= 1u && lid.y < ${DDGI_DIST_TILE - 1}u;
  if (isInterior) {
    let octU = ((f32(lid.x - 1u) + 0.5) / ${DDGI_DIST_TILE - 2}.0) * 2.0 - 1.0;
    let octV = ((f32(lid.y - 1u) + 0.5) / ${DDGI_DIST_TILE - 2}.0) * 2.0 - 1.0;
    let texDir = ddgiOctDecode(vec2f(octU, octV));
    let maxDist = spacing * 1.5;

    var sumD = 0.0;
    var sumD2 = 0.0;
    var wSum = 0.0;
    for (var r: u32 = 0u; r < raysPerProbe; r++) {
      let rawD = wgRays[r].w;
      let d = clamp(abs(rawD), 0.0, maxDist);
      let rayDir = ddgiFibRayDir(r, raysPerProbe, u_trace.rayRotRow0.xyz, u_trace.rayRotRow1.xyz, u_trace.rayRotRow2.xyz);
      let w = pow(max(dot(texDir, rayDir), 0.0), 32.0);
      if (w > 1e-5) {
        sumD += d * w;
        sumD2 += (d * d) * w;
        wSum += w;
      }
    }
    let newMoments = select(vec2f(maxDist, maxDist * maxDist), vec2f(sumD / wSum, sumD2 / wSum), wSum > 1e-5);
    let snapCoord = vec2i(i32(slot * ${DDGI_DIST_TILE}u + lid.x), i32(lid.y));
    let prevMoments = textureLoad(ddgiDistSnap, snapCoord, 0i).xy;
    let hyst = select(desc.biasHystMaxD.z, 0.0, resetFlag != 0u);
    wgTileDist[lid.y * ${DDGI_DIST_TILE}u + lid.x] = mix(newMoments, prevMoments, hyst);
  }
  workgroupBarrier();

  var moments = wgTileDist[lid.y * ${DDGI_DIST_TILE}u + lid.x];
  if (!isInterior) {
    let src = ddgiBorderMirrorCoord(i32(lid.x), i32(lid.y), ${DDGI_DIST_TILE});
    moments = wgTileDist[u32(src.y) * ${DDGI_DIST_TILE}u + u32(src.x)];
  }

  // Pack relocated offset + stateFlag into .zw of corner texels (0,0) and (1,0)!
  var extra = vec2f(0.0);
  if (lid.x == 0u && lid.y == 0u) {
    extra = wgReloc.xy;
  } else if (lid.x == 1u && lid.y == 0u) {
    extra = wgReloc.zw;
  }

  let tileOrg = ddgiTileOrigin(physIdx, ${DDGI_DIST_TILE}u);
  textureStore(ddgiDistOut, tileOrg + vec2i(lid.xy), i32(cascadeIdx), vec4f(moments.x, moments.y, extra.x, extra.y));
}
`;

// ============================================================================
// CascadedDdgiSystem Controller (Toroidal 3D Scrolling + Priority Ring Scheduler)
// ============================================================================

const BUF_STORAGE = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.STORAGE : 0x80);
const BUF_UNIFORM = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.UNIFORM : 0x40);
const BUF_COPY_DST = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.COPY_DST : 0x08);
const TEX_SAMPLED = (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.TEXTURE_BINDING : 0x04);
const TEX_STORAGE = (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.STORAGE_BINDING : 0x08);
const TEX_COPY_DST = (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.COPY_DST : 0x02);
const TEX_COPY_SRC = (typeof GPUTextureUsage !== 'undefined' ? GPUTextureUsage.COPY_SRC : 0x01);

export class CascadedDdgiSystem {
  /**
   * @param {GPUDevice|null} device
   * @param {{
   *   nearSpacingM?: number,
   *   farSpacingM?: number,
   *   nearBudget?: number,
   *   farBudget?: number,
   *   hysteresis?: number,
   *   intensity?: number,
   *   multiBounceGain?: number,
   * }} [opts]
   */
  constructor(device = null, opts = {}) {
    const KNOWN_DDGI_KEYS = new Set([
      'nearSpacing', 'farSpacing', 'nearSpacingM', 'farSpacingM',
      'nearBudget', 'farBudget', 'probesPerFrame', 'raysPerProbe',
      'hysteresis', 'normalBias', 'viewBias', 'intensity', 'multiBounceGain',
    ]);
    for (const k of Object.keys(opts ?? {})) {
      if (!KNOWN_DDGI_KEYS.has(k)) warnOnce(`CascadedDdgiSystem: unknown option "${k}" ignored.`);
    }
    this.device = device;
    this.queue = device?.queue ?? null;
    this.enabled = true;
    this.intensity = opts.intensity ?? 1.0;
    this.multiBounceGain = clampMultiBounceGain(opts.multiBounceGain);
    this.cascadeBlendFrac = 0.20;
    this.hysteresis = opts.hysteresis ?? 0.96;
    this.normalBias = Number.isFinite(opts.normalBias) ? opts.normalBias : 0.20;
    this.viewBias = Number.isFinite(opts.viewBias) ? opts.viewBias : 0.15;
    this.raysPerProbe = Math.max(1, Math.min(DDGI_RAYS_PER_PROBE, (opts.raysPerProbe ?? DDGI_RAYS_PER_PROBE) | 0));
    this.frameIndex = 0;

    const nearSpacing = opts.nearSpacing ?? opts.nearSpacingM ?? DDGI_NEAR_SPACING_M;
    const farSpacing = opts.farSpacing ?? opts.farSpacingM ?? DDGI_FAR_SPACING_M;
    const totalProbes = Number.isFinite(opts.probesPerFrame) ? Math.max(2, Math.min(DDGI_MAX_PROBES_PER_FRAME, opts.probesPerFrame | 0)) : null;
    const nearBudget = opts.nearBudget ?? (totalProbes != null ? Math.max(1, Math.ceil(totalProbes * 0.6)) : DDGI_NEAR_BUDGET_PROBES);
    const farBudget = opts.farBudget ?? (totalProbes != null ? Math.max(1, totalProbes - nearBudget) : DDGI_FAR_BUDGET_PROBES);

    this.cascades = [
      this._createCascadeState(0, nearSpacing, nearBudget),
      this._createCascadeState(1, farSpacing, farBudget),
    ];

    this.scheduledProbes = []; // Array<{ cascadeIdx, physIdx, resetHysteresis, packed }>
    this.lastRayRotation = buildSphericalFibRotation3x3(0);

    this._cascadeUniBuf = new ArrayBuffer(DDGI_CASCADE_UNIFORM_BYTES);
    this._cascadeF32 = new Float32Array(this._cascadeUniBuf);
    this._cascadeI32 = new Int32Array(this._cascadeUniBuf);
    this._traceUniBuf = new ArrayBuffer(DDGI_TRACE_UNIFORM_BYTES);
    this._traceF32 = new Float32Array(this._traceUniBuf);
    this._traceU32 = new Uint32Array(this._traceUniBuf);
    this._lightUniBuf = new ArrayBuffer(DDGI_LIGHT_UNIFORM_BYTES);
    this._lightMetaU32 = new Uint32Array(this._lightUniBuf, 0, 4);
    this._lightSlotsF32 = new Float32Array(this._lightUniBuf, 16, DDGI_MAX_LIGHTS * 16);

    this.ddgiIrrTex = null;
    this.ddgiIrrView = null;
    this.ddgiDistTex = null;
    this.ddgiDistView = null;
    this.ddgiIrrSnapTex = null;
    this.ddgiIrrSnapView = null;
    this.ddgiDistSnapTex = null;
    this.ddgiDistSnapView = null;
    this.ddgiSampler = null;
    this.cascadeUniformBuf = null;
    this.traceUniformBuf = null;
    this.lightUniformBuf = null;
    this.rayResultsBuf = null;

    this._pipelinesReady = false;
    this._traceReady = false;
    this._blendBgl = null;
    this._irrPipe = null;
    this._distPipe = null;
    this._traceSceneBgl = null;
    this._traceSysBgl = null;
    this._tracePipe = null;
    this._dummyVsmBuf = null;
    this._dummyShadowTex = null;
    this._dummyShadowView = null;
    this._dummyVsmPageTex = null;
    this._dummyVsmPageView = null;
    this._dummyCmpSamp = null;
    this._dummyHdriTex = null;
    this._dummyHdriView = null;
    this._dummyHdriSamp = null;
    this._dummyAlbedoTex = null;
    this._dummyAlbedoView = null;
    this._dummyAlbedoSamp = null;
    this._hwTracePipe = null;
    this._hwTraceBgl = null;
    const rq = typeof globalThis !== 'undefined' ? globalThis.gelatinNative?.rayQuery : null;
    this.hwRayQuery = Boolean(rq?.supported && rq?.wgsl?.ddgi);
    this.hwRayBudget = this.hwRayQuery
      ? Object.freeze({ nearBudget: 256, farBudget: 128, raysPerProbe: 128, totalRaysPerFrame: 49152 })
      : null;
    this._disposed = false;

    if (this.device) {
      this._initGpuResources();
    }
  }

  /** Lazily compile the native hardware `enable wgpu_ray_query;` DDGI trace pipeline when running under `gelatin-native`. */
  getHwTracePipeline() {
    if (this._hwTracePipe) return { pipeline: this._hwTracePipe, bgl: this._hwTraceBgl };
    const rq = typeof globalThis !== 'undefined' ? globalThis.gelatinNative?.rayQuery : null;
    if (!this.device || !rq?.supported || !rq?.wgsl?.ddgi) return null;
    const C = GPUShaderStage.COMPUTE;
    this._hwTraceBgl = this.device.createBindGroupLayout({
      label: 'ddgi-hw-rt-bgl',
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: C, accelerationStructure: {} },
        { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: C, buffer: { type: 'storage' } },
      ],
    });
    const mod = this.device.createShaderModule({ label: 'ddgi-hw-rt-wgsl', code: rq.wgsl.ddgi });
    this._hwTracePipe = this.device.createComputePipeline({
      label: 'ddgi-hw-rt-pipe',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this._hwTraceBgl] }),
      compute: { module: mod, entryPoint: 'cs_ddgi_rt_trace' },
    });
    return { pipeline: this._hwTracePipe, bgl: this._hwTraceBgl };
  }

  _createCascadeState(index, spacing, budget) {
    return {
      index,
      spacing,
      budget: Math.min(budget, DDGI_MAX_PROBES_PER_FRAME),
      counts: [DDGI_GRID_X, DDGI_GRID_Y, DDGI_GRID_Z],
      anchorCell: null, // integer [ax, ay, az] in Float64 world probe units
      anchor64: [0, 0, 0],
      rteAnchor: [0, 0, 0],
      scrollMod: [0, 0, 0],
      dirtyQueue: [],     // FIFO of physical probe indices from newly scrolled edge planes
      dirtySet: new Uint8Array(DDGI_PROBES_PER_CASCADE),
      rrCursor: 0,
      lastInvalidatedCount: 0,
    };
  }

  _initGpuResources() {
    const dev = this.device;
    // Exact 10.0 MiB primary DDGI atlases (2 MiB + 8 MiB)
    this.ddgiIrrTex = dev.createTexture({
      label: 'ddgi-irr-array-2048x64x2',
      size: [DDGI_IRR_ATLAS_W, DDGI_IRR_ATLAS_H, DDGI_CASCADE_COUNT],
      format: 'rgba16float',
      usage: TEX_SAMPLED | TEX_STORAGE | TEX_COPY_SRC | TEX_COPY_DST,
    });
    this.ddgiIrrView = this.ddgiIrrTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 2 });

    this.ddgiDistTex = dev.createTexture({
      label: 'ddgi-dist-state-array-4096x128x2',
      size: [DDGI_DIST_ATLAS_W, DDGI_DIST_ATLAS_H, DDGI_CASCADE_COUNT],
      format: 'rgba16float',
      usage: TEX_SAMPLED | TEX_STORAGE | TEX_COPY_SRC | TEX_COPY_DST,
    });
    this.ddgiDistView = this.ddgiDistTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 2 });

    // Tiny 92 KiB previous-tile snapshot staging textures for WebGPU 1.0 legal write-only storage updates
    this.ddgiIrrSnapTex = dev.createTexture({
      label: 'ddgi-irr-snap',
      size: [DDGI_MAX_PROBES_PER_FRAME * DDGI_IRR_TILE, DDGI_IRR_TILE, 1],
      format: 'rgba16float',
      usage: TEX_SAMPLED | TEX_COPY_DST,
    });
    this.ddgiIrrSnapView = this.ddgiIrrSnapTex.createView({ dimension: '2d' });

    this.ddgiDistSnapTex = dev.createTexture({
      label: 'ddgi-dist-snap',
      size: [DDGI_MAX_PROBES_PER_FRAME * DDGI_DIST_TILE, DDGI_DIST_TILE, 1],
      format: 'rgba16float',
      usage: TEX_SAMPLED | TEX_COPY_DST,
    });
    this.ddgiDistSnapView = this.ddgiDistSnapTex.createView({ dimension: '2d' });

    this.ddgiSampler = dev.createSampler?.({
      label: 'ddgi-linear-clamp',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    }) ?? null;

    this.cascadeUniformBuf = dev.createBuffer({
      label: 'ddgi-cascade-uniforms',
      size: DDGI_CASCADE_UNIFORM_BYTES,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    this.traceUniformBuf = dev.createBuffer({
      label: 'ddgi-trace-uniforms',
      size: DDGI_TRACE_UNIFORM_BYTES,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    this.lightUniformBuf = dev.createBuffer({
      label: 'ddgi-trace-lights',
      size: DDGI_LIGHT_UNIFORM_BYTES,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    this.rayResultsBuf = dev.createBuffer({
      label: 'ddgi-ray-results',
      size: DDGI_MAX_PROBES_PER_FRAME * DDGI_RAYS_PER_PROBE * 16, // 40 * 64 * 16 B = 40 KiB
      usage: BUF_STORAGE | BUF_COPY_DST,
    });
  }

  _ensurePipelines() {
    if (this._pipelinesReady || !this.device) return;
    const dev = this.device;
    const STAGE_COMPUTE = typeof GPUShaderStage !== 'undefined' ? GPUShaderStage.COMPUTE : 4;

    this._blendBgl = dev.createBindGroupLayout({
      label: 'ddgi-blend-bgl',
      entries: [
        { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } },
        { binding: 2, visibility: STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: STAGE_COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 4, visibility: STAGE_COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 5, visibility: STAGE_COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' } },
        { binding: 6, visibility: STAGE_COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' } },
      ],
    });

    const blendMod = dev.createShaderModule({ label: 'ddgi-blend-cascade', code: DDGI_BLEND_CASCADE_WGSL });
    const blendLayout = dev.createPipelineLayout({ bindGroupLayouts: [this._blendBgl] });
    this._irrPipe = dev.createComputePipeline({
      label: 'ddgi-update-irr-pipe',
      layout: blendLayout,
      compute: { module: blendMod, entryPoint: 'cs_ddgi_update_irradiance' },
    });
    this._distPipe = dev.createComputePipeline({
      label: 'ddgi-update-dist-reloc-pipe',
      layout: blendLayout,
      compute: { module: blendMod, entryPoint: 'cs_ddgi_update_dist_reloc' },
    });
    this._pipelinesReady = true;
  }

  _ensureTracePipeline() {
    if (this._traceReady || !this.device) return;
    const dev = this.device;
    const C = typeof GPUShaderStage !== 'undefined' ? GPUShaderStage.COMPUTE : 4;
    const rBuf = { buffer: { type: 'read-only-storage' } };
    this._traceSceneBgl = dev.createBindGroupLayout({
      label: 'ddgi-trace-scene-bgl',
      entries: [1, 2, 3, 4, 5, 6, 7].map((binding) => ({ binding, visibility: C, ...rBuf })),
    });
    this._traceSysBgl = dev.createBindGroupLayout({
      label: 'ddgi-trace-sys-bgl',
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'uniform' } },
        { binding: 2, visibility: C, buffer: { type: 'uniform' } },
        { binding: 3, visibility: C, buffer: { type: 'storage' } },
        { binding: 4, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 5, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 6, visibility: C, sampler: { type: 'filtering' } },
        { binding: 7, visibility: C, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
        { binding: 8, visibility: C, sampler: { type: 'comparison' } },
        { binding: 9, visibility: C, texture: { sampleType: 'uint', viewDimension: '2d-array' } },
        { binding: 10, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 11, visibility: C, sampler: { type: 'filtering' } },
        { binding: 12, visibility: C, buffer: { type: 'uniform' } },
        { binding: 13, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 14, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 15, visibility: C, sampler: { type: 'filtering' } },
      ],
    });
    const traceMod = dev.createShaderModule({ label: 'ddgi-trace-cascade', code: DDGI_TRACE_CASCADE_WGSL });
    this._tracePipe = dev.createComputePipeline({
      label: 'ddgi-trace-pipe',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this._traceSceneBgl, this._traceSysBgl] }),
      compute: { module: traceMod, entryPoint: 'cs_ddgi_trace_cascade' },
    });
    this._dummyVsmBuf = dev.createBuffer({ label: 'ddgi-dummy-vsm-uni', size: 816, usage: BUF_UNIFORM | BUF_COPY_DST });
    this._dummyShadowTex = dev.createTexture({ label: 'ddgi-dummy-sh', size: [1, 1, 1], format: 'depth16unorm', usage: TEX_SAMPLED });
    this._dummyShadowView = this._dummyShadowTex.createView({ dimension: '2d-array' });
    this._dummyVsmPageTex = dev.createTexture({ label: 'ddgi-dummy-vsm-pt', size: [1, 1, 1], format: 'r32uint', usage: TEX_SAMPLED });
    this._dummyVsmPageView = this._dummyVsmPageTex.createView({ dimension: '2d-array' });
    this._dummyCmpSamp = dev.createSampler?.({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' }) ?? null;
    this._dummyHdriTex = dev.createTexture({ label: 'ddgi-dummy-hdri', size: [1, 1, 1], format: 'rgba16float', usage: TEX_SAMPLED });
    this._dummyHdriView = this._dummyHdriTex.createView({ dimension: '2d' });
    this._dummyHdriSamp = dev.createSampler?.({
      label: 'ddgi-dummy-hdri-samp',
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
    }) ?? null;
    this._dummyAlbedoTex = dev.createTexture({ label: 'ddgi-dummy-albedo', size: [1, 1, 1], format: 'rgba8unorm', usage: TEX_SAMPLED | TEX_COPY_DST });
    dev.queue?.writeTexture?.({ texture: this._dummyAlbedoTex }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
    this._dummyAlbedoView = this._dummyAlbedoTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 1 });
    this._dummyAlbedoSamp = dev.createSampler?.({
      label: 'ddgi-dummy-albedo-samp',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      magFilter: 'linear',
      minFilter: 'linear',
    }) ?? null;
    this._traceReady = true;
  }

  /**
   * Dispatch 1-ray CWBVH + VSM/shadow-ray + scene lamps + HDRI sky + scene albedo/cutout textures
   * + multi-bounce DDGI probe trace pass into `this.rayResultsBuf`.
   * Must be encoded BEFORE `encodeUpdatePass()` so `ddgiIrrTex`/`ddgiDistTex` stay read-only in this pass.
   */
  encodeTracePass(encoder, cwbvhGpu, vsm = null, env = null, matTex = null) {
    if (this._disposed || !this.device || !cwbvhGpu || this.scheduledProbes.length === 0) return false;
    this._ensureTracePipeline();
    const dev = this.device;
    const sceneBg = dev.createBindGroup({
      label: 'ddgi-trace-scene-bg',
      layout: this._traceSceneBgl,
      entries: [
        { binding: 1, resource: { buffer: cwbvhGpu.vertexBuffer } },
        { binding: 2, resource: { buffer: cwbvhGpu.indexBuffer } },
        { binding: 3, resource: { buffer: cwbvhGpu.materialBuffer } },
        { binding: 4, resource: { buffer: cwbvhGpu.blasNodesBuffer } },
        { binding: 5, resource: { buffer: cwbvhGpu.blasTriIndicesBuffer } },
        { binding: 6, resource: { buffer: cwbvhGpu.tlasNodesBuffer } },
        { binding: 7, resource: { buffer: cwbvhGpu.instancesBuffer } },
      ],
    });
    const albedoView = matTex?.albedoView ?? cwbvhGpu.albedoView ?? this._dummyAlbedoView;
    const extAlbedoView = matTex?.extAlbedoView ?? cwbvhGpu.extAlbedoView ?? albedoView ?? this._dummyAlbedoView;
    const texSampler = matTex?.sampler ?? cwbvhGpu.texSampler ?? this._dummyAlbedoSamp;
    const sysBg = dev.createBindGroup({
      label: 'ddgi-trace-sys-bg',
      layout: this._traceSysBgl,
      entries: [
        { binding: 0, resource: { buffer: this.traceUniformBuf } },
        { binding: 1, resource: { buffer: this.cascadeUniformBuf } },
        { binding: 2, resource: { buffer: vsm?.uniformBuf ?? this._dummyVsmBuf } },
        { binding: 3, resource: { buffer: this.rayResultsBuf } },
        { binding: 4, resource: this.ddgiIrrView },
        { binding: 5, resource: this.ddgiDistView },
        { binding: 6, resource: this.ddgiSampler },
        { binding: 7, resource: vsm?.shadowAtlasView ?? this._dummyShadowView },
        { binding: 8, resource: vsm?.shadowSampler ?? this._dummyCmpSamp },
        { binding: 9, resource: vsm?.pageTableView ?? this._dummyVsmPageView },
        { binding: 10, resource: env?.envView ?? this._dummyHdriView },
        { binding: 11, resource: env?.sampler ?? this._dummyHdriSamp },
        { binding: 12, resource: { buffer: this.lightUniformBuf } },
        { binding: 13, resource: albedoView },
        { binding: 14, resource: extAlbedoView },
        { binding: 15, resource: texSampler },
      ],
    });
    const totalRays = this.scheduledProbes.length * DDGI_RAYS_PER_PROBE;
    const pass = encoder.beginComputePass({ label: 'ddgi-trace-cascade' });
    pass.setPipeline(this._tracePipe);
    pass.setBindGroup(0, sceneBg);
    pass.setBindGroup(1, sysBg);
    pass.dispatchWorkgroups(Math.ceil(totalRays / 64), 1, 1);
    pass.end();
    return true;
  }

  /** Mark all probes across both cascades dirty (camera-nearest first) so hysteresis resets cleanly (e.g. after switching HDRI). */
  invalidateAllProbes() {
    for (let ci = 0; ci < DDGI_CASCADE_COUNT; ci++) {
      const c = this.cascades[ci];
      c.dirtyQueue.length = 0;
      c.dirtySet.fill(0);
      const [nx, ny, nz] = c.counts;
      const hx = nx >> 1, hy = ny >> 1, hz = nz >> 1;
      const ordered = [];
      for (let gz = 0; gz < nz; gz++) {
        for (let gy = 0; gy < ny; gy++) {
          for (let gx = 0; gx < nx; gx++) {
            const { physIdx } = logicalToPhysicalProbe(gx, gy, gz, c.scrollMod, c.counts);
            const d2 = (gx - hx) ** 2 + (gy - hy) ** 2 + (gz - hz) ** 2;
            ordered.push({ physIdx, d2 });
          }
        }
      }
      ordered.sort((a, b) => a.d2 - b.d2);
      for (let i = 0; i < ordered.length; i++) {
        const p = ordered[i].physIdx;
        c.dirtySet[p] = 1;
        c.dirtyQueue.push(p);
      }
    }
  }

  /**
   * Snap both cascades in Float64 world space, invalidate ONLY newly scrolled boundary probe planes,
   * and build the prioritized per-frame probe update schedule (`<= 40` probes/frame).
   */
  updateOrigin64(camPos64, rteOrigin64 = [0, 0, 0], envOpts = {}) {
    this.frameIndex++;
    const cx = Number(camPos64?.[0] ?? 0);
    const cy = Number(camPos64?.[1] ?? 0);
    const cz = Number(camPos64?.[2] ?? 0);
    const ox = Number(rteOrigin64?.[0] ?? 0);
    const oy = Number(rteOrigin64?.[1] ?? 0);
    const oz = Number(rteOrigin64?.[2] ?? 0);

    for (let ci = 0; ci < DDGI_CASCADE_COUNT; ci++) {
      const c = this.cascades[ci];
      const [nx, ny, nz] = c.counts;
      const sp = c.spacing;
      const newCell = [
        Math.floor(cx / sp),
        Math.floor(cy / sp),
        Math.floor(cz / sp),
      ];
      c.anchor64 = [
        (newCell[0] - (nx >> 1)) * sp,
        (newCell[1] - (ny >> 1)) * sp,
        (newCell[2] - (nz >> 1)) * sp,
      ];
      // Float64 subtraction BEFORE Float32 downcast => zero collapse at 10,000,000 m!
      c.rteAnchor = [
        c.anchor64[0] - ox,
        c.anchor64[1] - oy,
        c.anchor64[2] - oz,
      ];

      let invalidated = 0;
      const markDirtyPhys = (physIdx) => {
        if (c.dirtySet[physIdx] === 0) {
          c.dirtySet[physIdx] = 1;
          c.dirtyQueue.push(physIdx);
        }
        invalidated++;
      };

      if (!c.anchorCell) {
        c.scrollMod = [
          ddgiMod(newCell[0], nx),
          ddgiMod(newCell[1], ny),
          ddgiMod(newCell[2], nz),
        ];
        // Prioritize camera-nearest logical probes first so indoor rooms converge in the first few frames!
        const ordered = [];
        const hx = nx >> 1, hy = ny >> 1, hz = nz >> 1;
        for (let gz = 0; gz < nz; gz++) {
          for (let gy = 0; gy < ny; gy++) {
            for (let gx = 0; gx < nx; gx++) {
              const { physIdx } = logicalToPhysicalProbe(gx, gy, gz, c.scrollMod, c.counts);
              const d2 = (gx - hx) ** 2 + (gy - hy) ** 2 + (gz - hz) ** 2;
              ordered.push({ physIdx, d2 });
            }
          }
        }
        ordered.sort((a, b) => a.d2 - b.d2);
        for (let i = 0; i < ordered.length; i++) markDirtyPhys(ordered[i].physIdx);
      } else {
        const dx = newCell[0] - c.anchorCell[0];
        const dy = newCell[1] - c.anchorCell[1];
        const dz = newCell[2] - c.anchorCell[2];
        c.scrollMod = [
          ddgiMod(c.scrollMod[0] + dx, nx),
          ddgiMod(c.scrollMod[1] + dy, ny),
          ddgiMod(c.scrollMod[2] + dz, nz),
        ];

        if (Math.abs(dx) >= nx || Math.abs(dy) >= ny || Math.abs(dz) >= nz) {
          for (let p = 0; p < DDGI_PROBES_PER_CASCADE; p++) markDirtyPhys(p);
        } else if (dx !== 0 || dy !== 0 || dz !== 0) {
          const seen = new Set();
          const markLogical = (gx, gy, gz) => {
            const { physIdx } = logicalToPhysicalProbe(gx, gy, gz, c.scrollMod, c.counts);
            if (!seen.has(physIdx)) {
              seen.add(physIdx);
              markDirtyPhys(physIdx);
            }
          };
          if (dx > 0) {
            for (let i = 0; i < dx; i++) {
              const gx = nx - 1 - i;
              for (let gy = 0; gy < ny; gy++) for (let gz = 0; gz < nz; gz++) markLogical(gx, gy, gz);
            }
          } else if (dx < 0) {
            for (let i = 0; i < -dx; i++) {
              for (let gy = 0; gy < ny; gy++) for (let gz = 0; gz < nz; gz++) markLogical(i, gy, gz);
            }
          }
          if (dy > 0) {
            for (let j = 0; j < dy; j++) {
              const gy = ny - 1 - j;
              for (let gx = 0; gx < nx; gx++) for (let gz = 0; gz < nz; gz++) markLogical(gx, gy, gz);
            }
          } else if (dy < 0) {
            for (let j = 0; j < -dy; j++) {
              for (let gx = 0; gx < nx; gx++) for (let gz = 0; gz < nz; gz++) markLogical(gx, j, gz);
            }
          }
          if (dz > 0) {
            for (let k = 0; k < dz; k++) {
              const gz = nz - 1 - k;
              for (let gx = 0; gx < nx; gx++) for (let gy = 0; gy < ny; gy++) markLogical(gx, gy, gz);
            }
          } else if (dz < 0) {
            for (let k = 0; k < -dz; k++) {
              for (let gx = 0; gx < nx; gx++) for (let gy = 0; gy < ny; gy++) markLogical(gx, gy, k);
            }
          }
        }
      }
      c.anchorCell = newCell;
      c.lastInvalidatedCount = invalidated;
    }

    // Build prioritized per-frame schedule (newly scrolled dirty planes first, then round-robin)
    this.scheduledProbes.length = 0;
    for (let ci = 0; ci < DDGI_CASCADE_COUNT; ci++) {
      const c = this.cascades[ci];
      let picked = 0;
      while (picked < c.budget && this.scheduledProbes.length < DDGI_MAX_PROBES_PER_FRAME) {
        let physIdx;
        let resetHysteresis = 0;
        if (c.dirtyQueue.length > 0) {
          physIdx = c.dirtyQueue.shift();
          c.dirtySet[physIdx] = 0;
          resetHysteresis = 1;
        } else {
          physIdx = c.rrCursor;
          c.rrCursor = (c.rrCursor + 1) % DDGI_PROBES_PER_CASCADE;
        }
        const packed = ((physIdx & 0x7ff) | ((ci & 1) << 11) | ((resetHysteresis & 1) << 12)) >>> 0;
        this.scheduledProbes.push({ cascadeIdx: ci, physIdx, resetHysteresis: Boolean(resetHysteresis), packed });
        picked++;
      }
    }

    this.lastRayRotation = buildSphericalFibRotation3x3(this.frameIndex);

    const cascadeBytes = this.packCascadeUniforms();
    const traceBytes = this.packTraceUniforms(envOpts);
    const lightBytes = envOpts.packedLights
      ? this.packPackedLightUniforms(envOpts.packedLights, envOpts.packedLightCount ?? (envOpts.packedLights.length >> 4), camPos64, rteOrigin64)
      : this.packLightUniforms(envOpts.lights ?? null, rteOrigin64, camPos64);
    if (this.queue && this.cascadeUniformBuf) {
      this.queue.writeBuffer(this.cascadeUniformBuf, 0, cascadeBytes);
    }
    if (this.queue && this.traceUniformBuf) {
      this.queue.writeBuffer(this.traceUniformBuf, 0, traceBytes);
    }
    if (this.queue && this.lightUniformBuf) {
      this.queue.writeBuffer(this.lightUniformBuf, 0, lightBytes);
    }

    return {
      frameIndex: this.frameIndex,
      scheduledCount: this.scheduledProbes.length,
      cascade0Invalidated: this.cascades[0].lastInvalidatedCount,
      cascade1Invalidated: this.cascades[1].lastInvalidatedCount,
      rayRotation: this.lastRayRotation,
    };
  }

  packCascadeUniforms() {
    const f = this._cascadeF32;
    const i32 = this._cascadeI32;
    f.fill(0);
    for (let ci = 0; ci < DDGI_CASCADE_COUNT; ci++) {
      const c = this.cascades[ci];
      const b = ci * 16;
      f[b] = c.rteAnchor[0];
      f[b + 1] = c.rteAnchor[1];
      f[b + 2] = c.rteAnchor[2];
      f[b + 3] = c.spacing;

      f[b + 4] = c.counts[0];
      f[b + 5] = c.counts[1];
      f[b + 6] = c.counts[2];
      f[b + 7] = c.spacing * 0.45; // maxRelocDist

      i32[b + 8] = c.scrollMod[0] | 0;
      i32[b + 9] = c.scrollMod[1] | 0;
      i32[b + 10] = c.scrollMod[2] | 0;
      i32[b + 11] = 0;

      f[b + 12] = this.normalBias;
      f[b + 13] = this.viewBias;
      f[b + 14] = this.hysteresis;
      f[b + 15] = c.spacing * 20.0; // maxRayDist
    }
    f[32] = this.enabled ? 1.0 : 0.0;
    f[33] = this.intensity;
    f[34] = clampMultiBounceGain(this.multiBounceGain);
    f[35] = this.cascadeBlendFrac;
    return this._cascadeUniBuf;
  }

  packTraceUniforms(envOpts = {}) {
    const f = this._traceF32;
    const u = this._traceU32;
    f.fill(0);
    const rot = this.lastRayRotation;
    f[0] = rot.row0[0]; f[1] = rot.row0[1]; f[2] = rot.row0[2];
    f[4] = rot.row1[0]; f[5] = rot.row1[1]; f[6] = rot.row1[2];
    f[8] = rot.row2[0]; f[9] = rot.row2[1]; f[10] = rot.row2[2];

    const sunDir = envOpts.sunDir ?? [0.4, 0.8, 0.45];
    const sunColor = envOpts.sunColor ?? [1.0, 0.96, 0.9];
    const skyZenith = envOpts.skyZenith ?? [0.16, 0.36, 0.78];
    const skyHorizon = envOpts.skyHorizon ?? [0.68, 0.78, 0.92];
    f[12] = sunDir[0]; f[13] = sunDir[1]; f[14] = sunDir[2]; f[15] = envOpts.sunPower ?? 3.5;
    f[16] = sunColor[0]; f[17] = sunColor[1]; f[18] = sunColor[2]; f[19] = envOpts.ambStrength ?? 0.35;
    f[20] = skyZenith[0]; f[21] = skyZenith[1]; f[22] = skyZenith[2];
    f[24] = skyHorizon[0]; f[25] = skyHorizon[1]; f[26] = skyHorizon[2];

    u[28] = this.scheduledProbes.length >>> 0;
    u[29] = this.raysPerProbe >>> 0;
    u[30] = (envOpts.tlasInstanceCount ?? 0) >>> 0;
    u[31] = this.frameIndex >>> 0;

    for (let i = 0; i < this.scheduledProbes.length && i < DDGI_MAX_PROBES_PER_FRAME; i++) {
      u[32 + i] = this.scheduledProbes[i].packed >>> 0;
    }
    f[72] = Number.isFinite(envOpts.hdriIntensity) ? envOpts.hdriIntensity : 0;
    f[73] = Number.isFinite(envOpts.hdriRotation) ? envOpts.hdriRotation : 0;
    f[74] = Number.isFinite(envOpts.hdriMaxMip) ? Math.max(0, envOpts.hdriMaxMip) : 0;
    f[75] = Number.isFinite(envOpts.hdriMode) ? envOpts.hdriMode : 0;
    return this._traceUniBuf;
  }

  /**
   * Copy up to `DDGI_MAX_LIGHTS` (64) active pre-packed `PointLightGpu` records (16 floats/light, RTE space)
   * into the uniform buffer consumed by `DDGI_TRACE_CASCADE_WGSL` (0 extra storage buffers, 0 GC).
   */
  packPackedLightUniforms(packedF32, totalCount, camPos64 = null, rteOrigin64 = [0, 0, 0]) {
    this._lightMetaU32.fill(0);
    const dst = this._lightSlotsF32;
    const cap = Math.min(totalCount | 0, packedF32 ? (packedF32.length >> 4) : 0);
    if (!packedF32 || cap <= 0) {
      dst.fill(0);
      return this._lightUniBuf;
    }
    const activeIdx = [];
    for (let i = 0; i < cap; i++) {
      const o = i * 16;
      if (packedF32[o + 15] >= 0.5 && packedF32[o + 7] > 0) activeIdx.push(i);
    }
    let chosen = activeIdx;
    if (activeIdx.length > DDGI_MAX_LIGHTS) {
      const rx = Number(camPos64?.[0] ?? 0) - Number(rteOrigin64?.[0] ?? 0);
      const ry = Number(camPos64?.[1] ?? 0) - Number(rteOrigin64?.[1] ?? 0);
      const rz = Number(camPos64?.[2] ?? 0) - Number(rteOrigin64?.[2] ?? 0);
      chosen = activeIdx
        .map((idx) => {
          const o = idx * 16;
          if (packedF32[o + 15] > 1.5) return { idx, score: 1e30 };
          const dx = packedF32[o] - rx, dy = packedF32[o + 1] - ry, dz = packedF32[o + 2] - rz;
          return { idx, score: packedF32[o + 7] / (dx * dx + dy * dy + dz * dz + 1) };
        })
        .sort((a, b) => b.score - a.score)
        .slice(0, DDGI_MAX_LIGHTS)
        .map((s) => s.idx);
    }
    for (let j = 0; j < chosen.length; j++) {
      const so = chosen[j] * 16, doff = j * 16;
      for (let k = 0; k < 16; k++) dst[doff + k] = packedF32[so + k];
    }
    if (chosen.length < DDGI_MAX_LIGHTS) dst.fill(0, chosen.length * 16);
    this._lightMetaU32[0] = chosen.length >>> 0;
    return this._lightUniBuf;
  }

  /**
   * Pack up to `DDGI_MAX_LIGHTS` (64) active scene lamps (point / spot / directional) in RTE space
   * into the uniform buffer layout consumed by `DDGI_TRACE_CASCADE_WGSL` (0 extra storage buffers).
   */
  packLightUniforms(lights = null, rteOrigin64 = [0, 0, 0], camPos64 = null) {
    this._lightMetaU32.fill(0);
    const dst = this._lightSlotsF32;
    if (!Array.isArray(lights) || lights.length === 0) {
      dst.fill(0);
      return this._lightUniBuf;
    }
    const ox = Number(rteOrigin64?.[0] ?? 0);
    const oy = Number(rteOrigin64?.[1] ?? 0);
    const oz = Number(rteOrigin64?.[2] ?? 0);
    const active = [];
    for (let i = 0; i < lights.length; i++) {
      const l = lights[i];
      if (!l || l.enabled === false) continue;
      if (typeof l.intensity === 'number' && !(l.intensity > 0)) continue;
      active.push(l);
    }
    let selected = active;
    if (active.length > DDGI_MAX_LIGHTS) {
      const refX = Number(camPos64?.[0] ?? ox);
      const refY = Number(camPos64?.[1] ?? oy);
      const refZ = Number(camPos64?.[2] ?? oz);
      selected = active
        .map((l) => {
          if (l.type === 'directional') return { l, score: 1e30 };
          const p = l.pos;
          const dx = (p?.[0] ?? 0) - refX, dy = (p?.[1] ?? 5) - refY, dz = (p?.[2] ?? 0) - refZ;
          const pwr = typeof l.intensity === 'number' && Number.isFinite(l.intensity) ? l.intensity : 10;
          return { l, score: pwr / (dx * dx + dy * dy + dz * dz + 1) };
        })
        .sort((a, b) => b.score - a.score)
        .slice(0, DDGI_MAX_LIGHTS)
        .map((s) => s.l);
    }
    const srgbCh = (u) => (u <= 0.04045 ? u / 12.92 : Math.pow((u + 0.055) / 1.055, 2.4));
    for (let i = 0; i < selected.length; i++) {
      const l = selected[i], o = i * 16;
      const type = l.type ?? (l.dir != null ? 'spot' : 'point');
      const power = Number.isFinite(l.intensity) ? Math.max(0, l.intensity) : 10;
      let c0 = 1, c1 = 0.85, c2 = 0.55;
      const col = l.color;
      if (col && typeof col === 'object' && col.length >= 3) {
        c0 = Math.max(0, Number(col[0]) || 0); c1 = Math.max(0, Number(col[1]) || 0); c2 = Math.max(0, Number(col[2]) || 0);
      } else if (typeof col === 'string' && /^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/i.test(col)) {
        const h = col.slice(1);
        const r = h.length === 3 ? parseInt(h[0] + h[0], 16) : parseInt(h.slice(0, 2), 16);
        const g = h.length === 3 ? parseInt(h[1] + h[1], 16) : parseInt(h.slice(2, 4), 16);
        const b = h.length === 3 ? parseInt(h[2] + h[2], 16) : parseInt(h.slice(4, 6), 16);
        c0 = srgbCh(r / 255); c1 = srgbCh(g / 255); c2 = srgbCh(b / 255);
      }
      const dir = l.dir;
      let d0 = 0, d1 = -1, d2 = 0;
      if (dir && dir.length >= 3) {
        const dl = Math.hypot(dir[0], dir[1], dir[2]);
        if (dl > 1e-8) { d0 = dir[0] / dl; d1 = dir[1] / dl; d2 = dir[2] / dl; }
      }
      dst[o + 4] = c0; dst[o + 5] = c1; dst[o + 6] = c2; dst[o + 7] = power;
      dst[o + 8] = type === 'point' ? 0 : d0;
      dst[o + 9] = type === 'point' ? -1 : d1;
      dst[o + 10] = type === 'point' ? 0 : d2;
      dst[o + 11] = dst[o + 12] = -2;
      dst[o + 13] = Number.isFinite(l.radius) ? Math.max(0, l.radius) : 0.25;
      dst[o + 14] = 0;
      if (type === 'directional') {
        dst[o] = 0; dst[o + 1] = 0; dst[o + 2] = 0; dst[o + 3] = 1e6;
        dst[o + 13] = 0.25; dst[o + 15] = 2;
      } else {
        const p = l.pos;
        dst[o] = (p?.[0] ?? 0) - ox;
        dst[o + 1] = (p?.[1] ?? 5) - oy;
        dst[o + 2] = (p?.[2] ?? 0) - oz;
        const autoRange = Math.min(5000, Math.max(45, Math.sqrt(Math.max(power, 0.1) / 0.002)));
        dst[o + 3] = Number.isFinite(l.range) && l.range >= 0.001 ? l.range : autoRange;
        dst[o + 15] = 1;
        if (type === 'spot') {
          const outer = Number.isFinite(l.outerCone) ? l.outerCone : 0.45;
          const inner = Number.isFinite(l.innerCone) ? l.innerCone : outer * 0.65;
          dst[o + 11] = Math.cos(outer);
          dst[o + 12] = Math.cos(inner);
        }
      }
    }
    if (selected.length < DDGI_MAX_LIGHTS) dst.fill(0, selected.length * 16);
    this._lightMetaU32[0] = selected.length >>> 0;
    return this._lightUniBuf;
  }

  /**
   * Encode previous-tile snapshot copies (strict WebGPU 1.0 legal src != dst) +
   * octahedral irradiance & Chebyshev distance/relocation blend passes for all scheduled probes.
   */
  encodeUpdatePass(encoder) {
    if (this._disposed || !this.device || this.scheduledProbes.length === 0) return false;
    this._ensurePipelines();

    // 1. Copy previous tiles of ONLY the <= 40 scheduled probes into 92 KiB snap textures
    for (let i = 0; i < this.scheduledProbes.length; i++) {
      const p = this.scheduledProbes[i];
      const xy = DDGI_GRID_X * DDGI_GRID_Y;
      const pz = (p.physIdx / xy) | 0;
      const rem = p.physIdx - pz * xy;
      const py = (rem / DDGI_GRID_X) | 0;
      const px = rem - py * DDGI_GRID_X;
      const col = px + pz * DDGI_GRID_X;

      encoder.copyTextureToTexture(
        { texture: this.ddgiIrrTex, origin: [col * DDGI_IRR_TILE, py * DDGI_IRR_TILE, p.cascadeIdx] },
        { texture: this.ddgiIrrSnapTex, origin: [i * DDGI_IRR_TILE, 0, 0] },
        [DDGI_IRR_TILE, DDGI_IRR_TILE, 1],
      );
      encoder.copyTextureToTexture(
        { texture: this.ddgiDistTex, origin: [col * DDGI_DIST_TILE, py * DDGI_DIST_TILE, p.cascadeIdx] },
        { texture: this.ddgiDistSnapTex, origin: [i * DDGI_DIST_TILE, 0, 0] },
        [DDGI_DIST_TILE, DDGI_DIST_TILE, 1],
      );
    }

    // 2. Dispatch octahedral irradiance + Chebyshev distance & probe relocation compute passes
    const bg = this.device.createBindGroup({
      label: 'ddgi-blend-bg',
      layout: this._blendBgl,
      entries: [
        { binding: 0, resource: { buffer: this.traceUniformBuf } },
        { binding: 1, resource: { buffer: this.cascadeUniformBuf } },
        { binding: 2, resource: { buffer: this.rayResultsBuf } },
        { binding: 3, resource: this.ddgiIrrSnapView },
        { binding: 4, resource: this.ddgiDistSnapView },
        { binding: 5, resource: this.ddgiIrrView },
        { binding: 6, resource: this.ddgiDistView },
      ],
    });

    const pass = encoder.beginComputePass({ label: 'ddgi-blend-and-relocate' });
    pass.setBindGroup(0, bg);
    pass.setPipeline(this._irrPipe);
    pass.dispatchWorkgroups(this.scheduledProbes.length, 1, 1);
    pass.setPipeline(this._distPipe);
    pass.dispatchWorkgroups(this.scheduledProbes.length, 1, 1);
    pass.end();
    return true;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this.ddgiIrrTex?.destroy?.();
    this.ddgiDistTex?.destroy?.();
    this.ddgiIrrSnapTex?.destroy?.();
    this.ddgiDistSnapTex?.destroy?.();
    this.cascadeUniformBuf?.destroy?.();
    this.traceUniformBuf?.destroy?.();
    this.lightUniformBuf?.destroy?.();
    this.rayResultsBuf?.destroy?.();
    this._dummyVsmBuf?.destroy?.();
    this._dummyShadowTex?.destroy?.();
    this._dummyVsmPageTex?.destroy?.();
    this._dummyHdriTex?.destroy?.();
    this._dummyAlbedoTex?.destroy?.();
    this.ddgiIrrTex = null;
    this.ddgiDistTex = null;
    this.ddgiIrrSnapTex = null;
    this.ddgiDistSnapTex = null;
    this.cascadeUniformBuf = null;
    this.traceUniformBuf = null;
    this.lightUniformBuf = null;
    this.rayResultsBuf = null;
    this._dummyVsmBuf = null;
    this._dummyShadowTex = null;
    this._dummyVsmPageTex = null;
    this._dummyHdriTex = null;
    this._dummyHdriView = null;
    this._dummyHdriSamp = null;
    this._dummyAlbedoTex = null;
    this._dummyAlbedoView = null;
    this._dummyAlbedoSamp = null;
  }
}
