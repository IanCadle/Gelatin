// @gelatin/engine/gpu/gi-probes — Phase 3 Event-Driven Room-Bounded DDGI Probes.
// Baseline WebGPU 1.0 ONLY: rgba16float storage textures (or rg16float via fragment RENDER_ATTACHMENT —
// ZERO STORAGE_BINDING on rg16float!), <= 4 storage buffers/stage, <= 16 KB var<workgroup>.
// Cache-first dirty tracking with tiny rotating background probe budget (default 4 probes/frame).

import { computeBounds, entryTransform, mat4, transformBounds } from '../core/index.mjs';

export const PROBE_STATE = /* @__PURE__ */ Object.freeze({
  ACTIVE: 0,
  SLEEPING: 1,
  INSIDE_SOLID: 2,
});

export const DDGI_UNIFORM_BYTES = 80; // 5 x vec4

// ============================================================================
// Octahedral Mapping & Fibonacci Sphere Sampling (CPU + WGSL 1:1 Parity)
// ============================================================================

/** Sign-not-zero helper matching WGSL signNotZero. */
function signNotZero(v) {
  return v >= 0 ? 1 : -1;
}

/** Encode a unit 3D direction to octahedral UV in [-1, 1]^2 (Cigolle et al. 2014). */
export function octEncode(dir) {
  const x = dir[0], y = dir[1], z = dir[2];
  const l1 = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
  let ox = x / l1;
  let oy = y / l1;
  if (z < 0) {
    const tmpX = (1 - Math.abs(oy)) * signNotZero(ox);
    const tmpY = (1 - Math.abs(ox)) * signNotZero(oy);
    ox = tmpX;
    oy = tmpY;
  }
  return [ox, oy];
}

/** Decode octahedral coordinates in [-1, 1]^2 back to a unit 3D direction. */
export function octDecode(oct) {
  let x = oct[0], y = oct[1];
  const z = 1 - Math.abs(x) - Math.abs(y);
  if (z < 0) {
    const tmpX = (1 - Math.abs(y)) * signNotZero(x);
    const tmpY = (1 - Math.abs(x)) * signNotZero(y);
    x = tmpX;
    y = tmpY;
  }
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

/** Map a texel coordinate (tx, ty) in [0, octSize-1]^2 (with 1-texel border gutter) to interior oct [-1, 1]^2. */
function octTexelToDir(tx, ty, octSize) {
  const inner = Math.max(2, octSize - 2);
  let ix = tx - 1;
  let iy = ty - 1;
  // Reflect 1-texel border gutter across octahedral edges (Majercik et al. 2019)
  const outX = ix < 0 || ix >= inner;
  const outY = iy < 0 || iy >= inner;
  if (outX && outY) {
    // Corner wraps diagonally to opposite corner
    ix = ix < 0 ? inner - 1 : 0;
    iy = iy < 0 ? inner - 1 : 0;
  } else if (outX) {
    ix = ix < 0 ? 0 : inner - 1;
    iy = (inner - 1) - iy;
  } else if (outY) {
    iy = iy < 0 ? 0 : inner - 1;
    ix = (inner - 1) - ix;
  }
  const u = ((ix + 0.5) / inner) * 2 - 1;
  const v = ((iy + 0.5) / inner) * 2 - 1;
  return octDecode([u, v]);
}

/** Deterministic golden-angle Fibonacci sphere direction for probe ray `index` of `count`. */
export function fibonacciSphereDir(index, count, randomRotation = null) {
  const phi = Math.PI * (Math.sqrt(5) - 1);
  const y = 1 - ((index + 0.5) / Math.max(1, count)) * 2;
  const r = Math.sqrt(Math.max(0, 1 - y * y));
  const theta = phi * index;
  const dx = Math.cos(theta) * r;
  const dz = Math.sin(theta) * r;
  if (!randomRotation) return [dx, y, dz];
  const m = randomRotation;
  return [
    m[0] * dx + m[3] * y + m[6] * dz,
    m[1] * dx + m[4] * y + m[7] * dz,
    m[2] * dx + m[5] * y + m[8] * dz,
  ];
}

// ============================================================================
// Baseline WGSL 1.0 Shaders: Sample, Update, Relocate & Optional rg16float Fragment Pass
// ============================================================================

const DDGI_COMMON_WGSL = `struct DdgiVolumeUniform {
  originSpacingX: vec4<f32>, // xyz = minOrigin, w = spacingX
  maxSpacingY: vec4<f32>,    // xyz = maxCorner, w = spacingY
  countsSpacingZ: vec4<f32>, // xyz = bitcast<f32>(counts.xyz) or float counts, w = spacingZ
  atlasParams: vec4<u32>,    // x = irrOctSize, y = distOctSize, z = raysPerProbe, w = updateCount
  biasHyst: vec4<f32>,       // x = normalBias, y = viewBias, z = hysteresis, w = maxRelocFrac
};

fn ddgi_sign_nz(v: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn ddgi_oct_encode(n: vec3<f32>) -> vec2<f32> {
  let l1 = abs(n.x) + abs(n.y) + abs(n.z);
  var p = n.xy / max(l1, 1e-8);
  if (n.z < 0.0) {
    p = (vec2<f32>(1.0) - abs(p.yx)) * ddgi_sign_nz(p);
  }
  return p;
}

fn ddgi_oct_decode(e: vec2<f32>) -> vec3<f32> {
  var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let wrapped = (vec2<f32>(1.0) - abs(v.yx)) * ddgi_sign_nz(v.xy);
    v.x = wrapped.x;
    v.y = wrapped.y;
  }
  return normalize(v);
}

fn ddgi_probe_index(gridCoord: vec3<u32>, counts: vec3<u32>) -> u32 {
  return (gridCoord.z * counts.y + gridCoord.y) * counts.x + gridCoord.x;
}

fn ddgi_probe_coord(probeIdx: u32, counts: vec3<u32>) -> vec3<u32> {
  let xy = counts.x * counts.y;
  let z = probeIdx / xy;
  let rem = probeIdx - z * xy;
  let y = rem / counts.x;
  let x = rem - y * counts.x;
  return vec3<u32>(x, y, z);
}

fn ddgi_probe_world_pos(gridCoord: vec3<u32>, vol: DdgiVolumeUniform, offset: vec3<f32>) -> vec3<f32> {
  let spacing = vec3<f32>(vol.originSpacingX.w, vol.maxSpacingY.w, vol.countsSpacingZ.w);
  return vol.originSpacingX.xyz + vec3<f32>(gridCoord) * spacing + offset;
}

fn ddgi_atlas_texel_origin(probeIdx: u32, counts: vec3<u32>, octSize: u32) -> vec2<u32> {
  let c = ddgi_probe_coord(probeIdx, counts);
  let col = c.x + c.z * counts.x;
  let row = c.y;
  return vec2<u32>(col * octSize, row * octSize);
}

fn ddgi_probe_oct_uv(probeIdx: u32, dir: vec3<f32>, counts: vec3<u32>, octSize: u32, texSize: vec2<f32>) -> vec2<f32> {
  let oct = ddgi_oct_encode(normalize(dir)) * 0.5 + vec2<f32>(0.5);
  let inner = f32(max(2u, octSize - 2u));
  let origin = vec2<f32>(ddgi_atlas_texel_origin(probeIdx, counts, octSize));
  let px = origin + vec2<f32>(1.0) + oct * inner;
  return px / texSize;
}
`;

/**
 * Reusable baseline WGSL 1.0 DDGI sampling snippet with room-bounded bounds check,
 * probe relocation, classification skipping (INSIDE_SOLID), smooth backface weight,
 * and Chebyshev variance visibility (prevents light leaking across walls).
 */
export const DDGI_SAMPLE_WGSL = `${DDGI_COMMON_WGSL}
fn ddgi_sample_irradiance(
  worldPos: vec3<f32>,
  normal: vec3<f32>,
  viewDir: vec3<f32>,
  vol: DdgiVolumeUniform,
  irrTex: texture_2d<f32>,
  distTex: texture_2d<f32>,
  linSampler: sampler
) -> vec3<f32> {
  let bMin = vol.originSpacingX.xyz;
  let bMax = vol.maxSpacingY.xyz;
  if (any(worldPos < bMin) || any(worldPos > bMax)) {
    return vec3<f32>(0.0);
  }

  let spacing = vec3<f32>(vol.originSpacingX.w, vol.maxSpacingY.w, vol.countsSpacingZ.w);
  let counts = vec3<u32>(u32(vol.countsSpacingZ.x), u32(vol.countsSpacingZ.y), u32(vol.countsSpacingZ.z));
  let biasedPos = worldPos + normal * vol.biasHyst.x + viewDir * vol.biasHyst.y;

  let gridF = clamp((biasedPos - bMin) / max(spacing, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(counts - vec3<u32>(1u)));
  let baseCoord = min(vec3<u32>(floor(gridF)), counts - vec3<u32>(2u));
  let alpha = clamp(gridF - vec3<f32>(baseCoord), vec3<f32>(0.0), vec3<f32>(1.0));

  let irrSize = vec2<f32>(textureDimensions(irrTex));
  let distSize = vec2<f32>(textureDimensions(distTex));
  let irrOct = vol.atlasParams.x;
  let distOct = vol.atlasParams.y;

  var sumIrr = vec3<f32>(0.0);
  var sumW: f32 = 0.0;

  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let off = vec3<u32>(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
    let pc = min(baseCoord + off, counts - vec3<u32>(1u));
    let pIdx = ddgi_probe_index(pc, counts);
    let stateVec = probeStates[pIdx];
    let pState = u32(round(stateVec.w));
    if (pState == 2u) { continue; } // Skip INSIDE_SOLID probes

    let probePos = ddgi_probe_world_pos(pc, vol, stateVec.xyz);
    let toProbe = probePos - worldPos;
    let dirToProbe = normalize(toProbe + vec3<f32>(1e-6));

    // Trilinear cage weight
    let tri = select(vec3<f32>(1.0) - alpha, alpha, off == vec3<u32>(1u));
    var w = max(0.001, tri.x * tri.y * tri.z);

    // Smooth backface weight (RTXGI 2021: zero behind-wall floor)
    let wrapDot = max(0.0001, (dot(dirToProbe, normal) + 1.0) * 0.5);
    w = w * (wrapDot * wrapDot);

    // Chebyshev variance visibility (prevents light leaks across walls)
    let biasedToProbe = biasedPos - probePos;
    let distToProbe = length(biasedToProbe);
    let probeToPointDir = biasedToProbe / max(distToProbe, 1e-5);
    let distUv = ddgi_probe_oct_uv(pIdx, probeToPointDir, counts, distOct, distSize);
    let moments = textureSampleLevel(distTex, linSampler, distUv, 0.0).rg;
    let meanDist = moments.x;
    let meanDistSq = moments.y;
    var cheb: f32 = 1.0;
    if (distToProbe > meanDist) {
      let variance = max(abs(meanDistSq - meanDist * meanDist), 1e-6);
      let d = distToProbe - meanDist;
      cheb = variance / (variance + d * d);
      cheb = cheb * cheb * cheb;
    }
    w = w * max(cheb, 0.0);

    // Crush tiny residual weights (RTXGI crushThreshold = 0.2) to eliminate wall leaks
    let crushThresh = 0.2;
    if (w < crushThresh) {
      w = w * (w * w) / (crushThresh * crushThresh);
    }
    if (w <= 1e-7) { continue; }

    let irrUv = ddgi_probe_oct_uv(pIdx, normal, counts, irrOct, irrSize);
    let encIrr = max(textureSampleLevel(irrTex, linSampler, irrUv, 0.0).rgb, vec3<f32>(0.0));
    sumIrr = sumIrr + (encIrr * encIrr) * w;
    sumW = sumW + w;
  }

  if (sumW <= 1e-6) {
    return vec3<f32>(0.0);
  }
  return sumIrr / sumW;
}
`;

/**
 * Compute shader updating octahedral irradiance (`rgba16float`) + octahedral distance moments (`rgba16float`)
 * for ONLY the scheduled probe indices in `updateProbeList` (cache-first event-driven + rotating budget).
 * 4 storage buffers (<= 8), 2 sampled textures (<= 16), 2 rgba16float storage textures (<= 4), 0 B workgroup mem.
 */
export const DDGI_UPDATE_WGSL = `${DDGI_COMMON_WGSL}
@group(0) @binding(0) var<uniform> uVol: DdgiVolumeUniform;
@group(0) @binding(1) var<storage, read> rayRadianceDist: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rayDirs: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> probeStates: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> updateProbeList: array<u32>;
@group(0) @binding(5) var prevIrrTex: texture_2d<f32>;
@group(0) @binding(6) var prevDistTex: texture_2d<f32>;
@group(0) @binding(7) var outIrrTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var outDistTex: texture_storage_2d<rgba16float, write>;

fn ddgi_texel_dir(localPx: vec2<u32>, octSize: u32) -> vec3<f32> {
  let inner = i32(max(2u, octSize - 2u));
  var ix = i32(localPx.x) - 1;
  var iy = i32(localPx.y) - 1;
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
  let uv = (vec2<f32>(f32(ix) + 0.5, f32(iy) + 0.5) / f32(inner)) * 2.0 - vec2<f32>(1.0);
  return ddgi_oct_decode(uv);
}

@compute @workgroup_size(8, 8, 1)
fn cs_ddgi_update_irradiance(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let slot = wid.z;
  if (slot >= uVol.atlasParams.w) { return; }
  let octSize = uVol.atlasParams.x;
  let localPx = wid.xy * 8u + lid.xy;
  if (localPx.x >= octSize || localPx.y >= octSize) { return; }

  let probeIdx = updateProbeList[slot];
  let counts = vec3<u32>(u32(uVol.countsSpacingZ.x), u32(uVol.countsSpacingZ.y), u32(uVol.countsSpacingZ.z));
  let texDir = ddgi_texel_dir(localPx, octSize);
  let raysPerProbe = uVol.atlasParams.z;
  let rayBase = slot * raysPerProbe;

  var sumRad = vec3<f32>(0.0);
  var sumW: f32 = 0.0;
  for (var r: u32 = 0u; r < raysPerProbe; r = r + 1u) {
    let rd = rayRadianceDist[rayBase + r];
    if (rd.w < 0.0) { continue; } // Ignore backface hits when integrating irradiance
    let dir = normalize(rayDirs[rayBase + r].xyz);
    let w = max(0.0, dot(dir, texDir));
    if (w > 1e-4) {
      sumRad = sumRad + max(rd.rgb, vec3<f32>(0.0)) * w;
      sumW = sumW + w;
    }
  }

  let newIrr = select(vec3<f32>(0.0), sqrt(sumRad / max(sumW, 1e-6)), sumW > 1e-6);
  let px = ddgi_atlas_texel_origin(probeIdx, counts, octSize) + localPx;
  let prev = textureLoad(prevIrrTex, vec2<i32>(px), 0).rgb;
  let hyst = clamp(uVol.biasHyst.z, 0.0, 0.99);
  let blended = mix(newIrr, prev, hyst);
  textureStore(outIrrTex, vec2<i32>(px), vec4<f32>(blended, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_ddgi_update_distance(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let slot = wid.z;
  if (slot >= uVol.atlasParams.w) { return; }
  let octSize = uVol.atlasParams.y;
  let localPx = wid.xy * 8u + lid.xy;
  if (localPx.x >= octSize || localPx.y >= octSize) { return; }

  let probeIdx = updateProbeList[slot];
  let counts = vec3<u32>(u32(uVol.countsSpacingZ.x), u32(uVol.countsSpacingZ.y), u32(uVol.countsSpacingZ.z));
  let texDir = ddgi_texel_dir(localPx, octSize);
  let raysPerProbe = uVol.atlasParams.z;
  let rayBase = slot * raysPerProbe;
  let spacing = vec3<f32>(uVol.originSpacingX.w, uVol.maxSpacingY.w, uVol.countsSpacingZ.w);
  let maxDist = length(spacing) * 1.5;

  var sumD: f32 = 0.0;
  var sumD2: f32 = 0.0;
  var sumW: f32 = 0.0;
  for (var r: u32 = 0u; r < raysPerProbe; r = r + 1u) {
    let rd = rayRadianceDist[rayBase + r];
    let dir = normalize(rayDirs[rayBase + r].xyz);
    let cosA = max(0.0, dot(dir, texDir));
    let w = pow(cosA, 64.0);
    if (w > 1e-6) {
      let d = clamp(abs(rd.w), 0.0, maxDist);
      sumD = sumD + d * w;
      sumD2 = sumD2 + (d * d) * w;
      sumW = sumW + w;
    }
  }

  let newMoments = select(vec2<f32>(maxDist, maxDist * maxDist), vec2<f32>(sumD / sumW, sumD2 / sumW), sumW > 1e-6);
  let px = ddgi_atlas_texel_origin(probeIdx, counts, octSize) + localPx;
  let prev = textureLoad(prevDistTex, vec2<i32>(px), 0).rg;
  let hyst = clamp(uVol.biasHyst.z, 0.0, 0.99);
  let blended = mix(newMoments, prev, hyst);
  textureStore(outDistTex, vec2<i32>(px), vec4<f32>(blended, 0.0, 1.0));
}
`;

/**
 * Optional fragment RENDER_ATTACHMENT shader for writing `rg16float` distance moments
 * without EVER using `STORAGE_BINDING` on `rg16float` (100% baseline WebGPU 1.0 legal).
 */
export const DDGI_DISTANCE_FRAGMENT_WGSL = `${DDGI_COMMON_WGSL}
@group(0) @binding(0) var<uniform> uVol: DdgiVolumeUniform;
@group(0) @binding(1) var<storage, read> rayRadianceDist: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rayDirs: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> updateProbeList: array<u32>;
@group(0) @binding(4) var prevDistTex: texture_2d<f32>;

struct FsOut {
  @location(0) moments: vec2<f32>,
};

@vertex
fn vs_ddgi_fullscreen(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  let x = f32((vid & 1u) << 2u) - 1.0;
  let y = f32((vid & 2u) << 1u) - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_ddgi_distance(@builtin(position) fragPos: vec4<f32>) -> FsOut {
  let px = vec2<u32>(u32(fragPos.x), u32(fragPos.y));
  let octSize = uVol.atlasParams.y;
  let counts = vec3<u32>(u32(uVol.countsSpacingZ.x), u32(uVol.countsSpacingZ.y), u32(uVol.countsSpacingZ.z));
  let prev = textureLoad(prevDistTex, vec2<i32>(px), 0).rg;
  let col = px.x / octSize;
  let row = px.y / octSize;
  let probeZ = col / counts.x;
  let probeX = col - probeZ * counts.x;
  let probeIdx = ddgi_probe_index(vec3<u32>(probeX, row, probeZ), counts);

  var matchedSlot = 0xffffffffu;
  for (var s: u32 = 0u; s < uVol.atlasParams.w; s = s + 1u) {
    if (updateProbeList[s] == probeIdx) {
      matchedSlot = s;
      break;
    }
  }
  if (matchedSlot == 0xffffffffu) {
    return FsOut(prev);
  }

  let inner = i32(max(2u, octSize - 2u));
  let localPx = vec2<u32>(px.x % octSize, px.y % octSize);
  let ix = clamp(i32(localPx.x) - 1, 0, inner - 1);
  let iy = clamp(i32(localPx.y) - 1, 0, inner - 1);
  let uv = (vec2<f32>(f32(ix) + 0.5, f32(iy) + 0.5) / f32(inner)) * 2.0 - vec2<f32>(1.0);
  let texDir = ddgi_oct_decode(uv);
  let raysPerProbe = uVol.atlasParams.z;
  let rayBase = matchedSlot * raysPerProbe;
  let spacing = vec3<f32>(uVol.originSpacingX.w, uVol.maxSpacingY.w, uVol.countsSpacingZ.w);
  let maxDist = length(spacing) * 1.5;

  var sumD: f32 = 0.0;
  var sumD2: f32 = 0.0;
  var sumW: f32 = 0.0;
  for (var r: u32 = 0u; r < raysPerProbe; r = r + 1u) {
    let rd = rayRadianceDist[rayBase + r];
    let dir = normalize(rayDirs[rayBase + r].xyz);
    let w = pow(max(0.0, dot(dir, texDir)), 64.0);
    if (w > 1e-6) {
      let d = clamp(abs(rd.w), 0.0, maxDist);
      sumD = sumD + d * w;
      sumD2 = sumD2 + (d * d) * w;
      sumW = sumW + w;
    }
  }
  let newMoments = select(vec2<f32>(maxDist, maxDist * maxDist), vec2<f32>(sumD / sumW, sumD2 / sumW), sumW > 1e-6);
  let hyst = clamp(uVol.biasHyst.z, 0.0, 0.99);
  return FsOut(mix(newMoments, prev, hyst));
}
`;

/**
 * Compute shader performing DDGI probe relocation (pushes probes out of geometry using backface
 * hit fractions and close frontface hits) and probe classification (ACTIVE / SLEEPING / INSIDE_SOLID).
 * 4 storage buffers (<= 8), 0 B workgroup memory.
 */
export const DDGI_RELOCATE_WGSL = `${DDGI_COMMON_WGSL}
@group(0) @binding(0) var<uniform> uVol: DdgiVolumeUniform;
@group(0) @binding(1) var<storage, read> rayRadianceDist: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rayDirs: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> updateProbeList: array<u32>;
@group(0) @binding(4) var<storage, read_write> probeStates: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn cs_ddgi_relocate_classify(@builtin(global_invocation_id) gid: vec3<u32>) {
  let slot = gid.x;
  if (slot >= uVol.atlasParams.w) { return; }

  let probeIdx = updateProbeList[slot];
  let raysPerProbe = uVol.atlasParams.z;
  let rayBase = slot * raysPerProbe;
  let spacing = vec3<f32>(uVol.originSpacingX.w, uVol.maxSpacingY.w, uVol.countsSpacingZ.w);
  let maxOffset = spacing * clamp(uVol.biasHyst.w, 0.1, 0.49);
  let minFrontDist = min(spacing.x, min(spacing.y, spacing.z)) * 0.2;
  let sleepDist = length(spacing) * 1.5;

  var backfaceCount: u32 = 0u;
  var closestBackDist: f32 = 1e30;
  var closestBackDir = vec3<f32>(0.0);
  var closestFrontDist: f32 = 1e30;
  var closestFrontDir = vec3<f32>(0.0);
  var farthestFrontDist: f32 = 0.0;
  var farthestFrontDir = vec3<f32>(0.0);

  for (var r: u32 = 0u; r < raysPerProbe; r = r + 1u) {
    let dRaw = rayRadianceDist[rayBase + r].w;
    let dir = normalize(rayDirs[rayBase + r].xyz);
    if (dRaw < 0.0) {
      backfaceCount = backfaceCount + 1u;
      let bd = -dRaw;
      if (bd < closestBackDist) {
        closestBackDist = bd;
        closestBackDir = dir;
      }
    } else {
      if (dRaw < closestFrontDist) {
        closestFrontDist = dRaw;
        closestFrontDir = dir;
      }
      if (dRaw > farthestFrontDist) {
        farthestFrontDist = dRaw;
        farthestFrontDir = dir;
      }
    }
  }

  let cur = probeStates[probeIdx];
  var offset = cur.xyz;
  let backfaceFrac = f32(backfaceCount) / max(f32(raysPerProbe), 1.0);
  var nextState: u32 = 0u; // ACTIVE

  if (backfaceFrac > 0.25) {
    // Push probe through the closest backface wall to escape solid geometry
    let push = closestBackDir * (closestBackDist + minFrontDist * 0.5);
    let candidate = offset + push;
    if (all(abs(candidate) <= maxOffset)) {
      offset = candidate;
    } else {
      offset = clamp(candidate, -maxOffset, maxOffset);
    }
    if (backfaceFrac > 0.5) {
      nextState = 2u; // INSIDE_SOLID
    }
  } else if (closestFrontDist < minFrontDist) {
    // Nudge probe away from very close frontface toward open space
    let away = normalize(farthestFrontDir - closestFrontDir + vec3<f32>(1e-5));
    let push = away * (minFrontDist - closestFrontDist);
    offset = clamp(offset + push, -maxOffset, maxOffset);
  } else if (closestFrontDist > sleepDist && backfaceCount == 0u) {
    nextState = 1u; // SLEEPING (open space far from geometry)
  }

  probeStates[probeIdx] = vec4<f32>(offset, f32(nextState));
}
`;

// ============================================================================
// Volume Normalization & Scene-Bounds Fallback
// ============================================================================

function computeSceneBoundsFallback(scene) {
  const objects = Array.isArray(scene?.objects) ? scene.objects : [];
  let mnX = Infinity, mnY = Infinity, mnZ = Infinity;
  let mxX = -Infinity, mxY = -Infinity, mxZ = -Infinity;
  for (let i = 0; i < objects.length; i++) {
    const obj = objects[i];
    if (!obj || obj.visible === false || !obj.mesh?.positions) continue;
    const lb = obj.mesh.bounds?.min && obj.mesh.bounds?.max
      ? obj.mesh.bounds
      : computeBounds(obj.mesh.positions);
    let m;
    try {
      m = entryTransform(obj).matrix;
    } catch {
      // Fallback to identity matrix for plain non-standard entries.
      m = mat4.identity();
    }
    const wb = transformBounds(lb, m);
    if (wb.min[0] < mnX) mnX = wb.min[0];
    if (wb.min[1] < mnY) mnY = wb.min[1];
    if (wb.min[2] < mnZ) mnZ = wb.min[2];
    if (wb.max[0] > mxX) mxX = wb.max[0];
    if (wb.max[1] > mxY) mxY = wb.max[1];
    if (wb.max[2] > mxZ) mxZ = wb.max[2];
  }
  if (!Number.isFinite(mnX)) {
    return { min: [-8, 0, -8], max: [8, 6, 8] };
  }
  const pad = 0.5;
  return {
    min: [mnX - pad, mnY - pad, mnZ - pad],
    max: [mxX + pad, mxY + pad, mxZ + pad],
  };
}

function normalizeGiVolume(raw, idx = 0, defaults = {}) {
  const minRaw = raw?.bounds?.min ?? raw?.min ?? [-8, 0, -8];
  const maxRaw = raw?.bounds?.max ?? raw?.max ?? [8, 6, 8];
  const min = [Number(minRaw[0]), Number(minRaw[1]), Number(minRaw[2])];
  const max = [Number(maxRaw[0]), Number(maxRaw[1]), Number(maxRaw[2])];
  for (let a = 0; a < 3; a++) {
    if (!(max[a] > min[a])) max[a] = min[a] + 1;
  }
  const size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];

  let counts;
  const rawCounts = raw?.counts ?? raw?.probeCounts ?? defaults?.counts ?? defaults?.probeCounts;
  if (Array.isArray(rawCounts) && rawCounts.length >= 3) {
    counts = [
      Math.max(2, Math.round(rawCounts[0])),
      Math.max(2, Math.round(rawCounts[1])),
      Math.max(2, Math.round(rawCounts[2])),
    ];
  } else {
    const density = Number(raw?.density ?? defaults.density);
    const spacing = Number.isFinite(density) && density > 0
      ? 1 / density
      : Number(raw?.probeSpacing ?? defaults.probeSpacing ?? 1.5);
    const safeSpacing = Math.max(0.1, Number.isFinite(spacing) ? spacing : 1.5);
    counts = [
      Math.max(2, Math.min(32, Math.ceil(size[0] / safeSpacing) + 1)),
      Math.max(2, Math.min(32, Math.ceil(size[1] / safeSpacing) + 1)),
      Math.max(2, Math.min(32, Math.ceil(size[2] / safeSpacing) + 1)),
    ];
  }
  const spacing = [
    size[0] / Math.max(1, counts[0] - 1),
    size[1] / Math.max(1, counts[1] - 1),
    size[2] / Math.max(1, counts[2] - 1),
  ];

  return {
    id: raw?.id != null ? String(raw.id) : `gi_${idx}`,
    bounds: { min, max },
    min,
    max,
    counts,
    spacing,
    irradianceOctSize: Math.max(4, Math.round(raw?.irradianceOctSize ?? defaults.irradianceOctSize ?? 8)),
    distanceOctSize: Math.max(4, Math.round(raw?.distanceOctSize ?? defaults.distanceOctSize ?? 16)),
    raysPerProbe: Math.max(16, Math.round(raw?.raysPerProbe ?? defaults.raysPerProbe ?? 64)),
    priority: Number.isFinite(raw?.priority) ? raw.priority : 0,
    fadeDistance: Number.isFinite(raw?.fadeDistance) ? Math.max(0, raw.fadeDistance) : 0.25,
    normalBias: Number.isFinite(raw?.normalBias) ? Math.max(0, raw.normalBias) : 0.05,
    viewBias: Number.isFinite(raw?.viewBias) ? Math.max(0, raw.viewBias) : 0.15,
    hysteresis: Number.isFinite(raw?.hysteresis) ? Math.max(0, Math.min(0.99, raw.hysteresis)) : 0.95,
    maxRelocationFraction: Number.isFinite(raw?.maxRelocationFraction) ? raw.maxRelocationFraction : 0.45,
    rotatingProbesPerFrame: Math.max(0, Math.round(raw?.rotatingProbesPerFrame ?? defaults.rotatingProbesPerFrame ?? 4)),
    maxProbesPerFrame: Math.max(1, Math.round(raw?.maxProbesPerFrame ?? defaults.maxProbesPerFrame ?? 64)),
    distanceMode: raw?.distanceMode ?? defaults.distanceMode ?? 'storage',
    enabled: raw?.enabled !== false,
  };
}

// ============================================================================
// DdgiProbeGrid Class (Cache-First Event-Driven + Rotating Budget + GPU/CPU)
// ============================================================================

export class DdgiProbeGrid {
  constructor(device, volumeDesc = {}, opts = {}) {
    const v = normalizeGiVolume(volumeDesc, opts.index ?? 0, opts);
    this.device = device ?? null;
    this.disposed = false;
    this.id = v.id;
    this.bounds = v.bounds;
    this.min = v.min;
    this.max = v.max;
    this.counts = v.counts;
    this.spacing = v.spacing;
    this.irradianceOctSize = v.irradianceOctSize;
    this.distanceOctSize = v.distanceOctSize;
    this.raysPerProbe = v.raysPerProbe;
    this.priority = v.priority;
    this.fadeDistance = v.fadeDistance;
    this.normalBias = v.normalBias;
    this.viewBias = v.viewBias;
    this.hysteresis = v.hysteresis;
    this.maxRelocationFraction = v.maxRelocationFraction;
    this.rotatingProbesPerFrame = v.rotatingProbesPerFrame;
    this.maxProbesPerFrame = v.maxProbesPerFrame;
    this.distanceMode = v.distanceMode;
    this.enabled = v.enabled;

    this.probeCount = this.counts[0] * this.counts[1] * this.counts[2];
    this.atlasCols = this.counts[0] * this.counts[2];
    this.atlasRows = this.counts[1];
    this.irradianceWidth = this.atlasCols * this.irradianceOctSize;
    this.irradianceHeight = this.atlasRows * this.irradianceOctSize;
    this.distanceWidth = this.atlasCols * this.distanceOctSize;
    this.distanceHeight = this.atlasRows * this.distanceOctSize;

    // CPU mirror buffers for deterministic CPU baking, relocation, classification & evaluation
    const maxDist = Math.hypot(this.spacing[0], this.spacing[1], this.spacing[2]) * 1.5;
    this.maxDistance = maxDist;
    this.irradianceData = new Float32Array(this.irradianceWidth * this.irradianceHeight * 4);
    this.distanceData = new Float32Array(this.distanceWidth * this.distanceHeight * 4);
    for (let i = 0; i < this.distanceWidth * this.distanceHeight; i++) {
      this.distanceData[i * 4] = maxDist;
      this.distanceData[i * 4 + 1] = maxDist * maxDist;
      this.distanceData[i * 4 + 3] = 1;
    }
    this.probeStates = new Float32Array(this.probeCount * 4); // [offX, offY, offZ, state]

    // Event-driven cache-first state
    this.dirty = true;
    this.dirtyReasons = new Set(['init']);
    this.dirtyCursor = 0;
    this.rotatingCursor = 0;
    this.dirtyUpdates = 0;
    this.backgroundUpdates = 0;
    this.lastUpdatedProbeCount = 0;
    this.ping = 0;

    // Optional GPU resources (strictly baseline WebGPU 1.0 legal!)
    this.irradianceTex = null;
    this.distanceTex = null;
    this.probeStateBuf = null;
    this.updateListBuf = null;
    this.uniformBuf = null;
    this.sampler = null;
    this.updateIrrBgl = this.updateDistBgl = this.relocateBgl = this.distFragBgl = null;
    this.updateIrrPipe = this.updateDistPipe = this.relocatePipe = this.distFragPipe = null;

    if (this.device) {
      this.initGpu(this.device);
    }
  }

  initGpu(device) {
    this.device = device;
    const T = GPUTextureUsage;
    const B = GPUBufferUsage;
    const C = GPUShaderStage.COMPUTE;
    const F = GPUShaderStage.FRAGMENT;

    const mkIrr = () => device.createTexture({
      size: [this.irradianceWidth, this.irradianceHeight, 1],
      format: 'rgba16float',
      usage: T.TEXTURE_BINDING | T.STORAGE_BINDING | T.RENDER_ATTACHMENT | T.COPY_DST | T.COPY_SRC,
    });
    // CRITICAL WebGPU 1.0 legality: NEVER put STORAGE_BINDING on rg16float!
    const useFragRg16 = this.distanceMode === 'fragment';
    const mkDist = () => device.createTexture({
      size: [this.distanceWidth, this.distanceHeight, 1],
      format: useFragRg16 ? 'rg16float' : 'rgba16float',
      usage: useFragRg16
        ? (T.TEXTURE_BINDING | T.RENDER_ATTACHMENT | T.COPY_DST | T.COPY_SRC)
        : (T.TEXTURE_BINDING | T.STORAGE_BINDING | T.COPY_DST | T.COPY_SRC),
    });

    this.irradianceTex = [mkIrr(), mkIrr()];
    this.distanceTex = [mkDist(), mkDist()];
    this.distanceFormat = useFragRg16 ? 'rg16float' : 'rgba16float';
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.probeStateBuf = device.createBuffer({ size: Math.max(16, this.probeCount * 16), usage: B.STORAGE | B.COPY_DST | B.COPY_SRC });
    this.updateListBuf = device.createBuffer({ size: Math.max(16, Math.max(this.maxProbesPerFrame, this.rotatingProbesPerFrame, 1) * 4), usage: B.STORAGE | B.COPY_DST });
    this.uniformBuf = device.createBuffer({ size: DDGI_UNIFORM_BYTES, usage: B.UNIFORM | B.COPY_DST });
    device.queue.writeBuffer(this.probeStateBuf, 0, this.probeStates);

    this.updateIrrBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 7, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } },
      ],
    });
    const updateMod = device.createShaderModule({ code: DDGI_UPDATE_WGSL });
    this.updateIrrPipe = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.updateIrrBgl] }),
      compute: { module: updateMod, entryPoint: 'cs_ddgi_update_irradiance' },
    });
    if (!useFragRg16) {
      this.updateDistBgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 6, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
          { binding: 8, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } },
        ],
      });
      this.updateDistPipe = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.updateDistBgl] }),
        compute: { module: updateMod, entryPoint: 'cs_ddgi_update_distance' },
      });
    } else {
      this.distFragBgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: F, buffer: { type: 'uniform' } },
          { binding: 1, visibility: F, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: F, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: F, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: F, texture: { sampleType: 'float', viewDimension: '2d' } },
        ],
      });
      const fragMod = device.createShaderModule({ code: DDGI_DISTANCE_FRAGMENT_WGSL });
      this.distFragPipe = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [this.distFragBgl] }),
        vertex: { module: fragMod, entryPoint: 'vs_ddgi_fullscreen' },
        fragment: { module: fragMod, entryPoint: 'fs_ddgi_distance', targets: [{ format: 'rg16float' }] },
        primitive: { topology: 'triangle-list' },
      });
    }

    this.relocateBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: C, buffer: { type: 'storage' } },
      ],
    });
    const relocMod = device.createShaderModule({ code: DDGI_RELOCATE_WGSL });
    this.relocatePipe = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.relocateBgl] }),
      compute: { module: relocMod, entryPoint: 'cs_ddgi_relocate_classify' },
    });
  }

  probeIndex(gx, gy, gz) {
    return (gz * this.counts[1] + gy) * this.counts[0] + gx;
  }

  probeCoord(idx) {
    const xy = this.counts[0] * this.counts[1];
    const z = (idx / xy) | 0;
    const rem = idx - z * xy;
    const y = (rem / this.counts[0]) | 0;
    const x = rem - y * this.counts[0];
    return [x, y, z];
  }

  getProbePosition(idx) {
    const [gx, gy, gz] = this.probeCoord(idx);
    const o = idx * 4;
    return [
      this.min[0] + gx * this.spacing[0] + this.probeStates[o],
      this.min[1] + gy * this.spacing[1] + this.probeStates[o + 1],
      this.min[2] + gz * this.spacing[2] + this.probeStates[o + 2],
    ];
  }

  getProbeState(idx) {
    return Math.round(this.probeStates[idx * 4 + 3]);
  }

  setProbeState(idx, offset, state) {
    const o = idx * 4;
    if (offset) {
      this.probeStates[o] = offset[0];
      this.probeStates[o + 1] = offset[1];
      this.probeStates[o + 2] = offset[2];
    }
    if (state !== undefined) this.probeStates[o + 3] = state;
  }

  containsPoint(pos) {
    return (
      pos[0] >= this.min[0] && pos[0] <= this.max[0] &&
      pos[1] >= this.min[1] && pos[1] <= this.max[1] &&
      pos[2] >= this.min[2] && pos[2] <= this.max[2]
    );
  }

  /** Event-driven dirty flag: triggers full volume refresh (bounded per frame by maxProbesPerFrame). */
  markDirty(reason = 'scene') {
    this.dirty = true;
    this.dirtyReasons.add(String(reason));
    this.dirtyCursor = 0;
  }

  /** Clear dirty flag manually (e.g. after CPU bake). */
  markClean() {
    this.dirty = false;
    this.dirtyReasons.clear();
    this.dirtyCursor = 0;
  }

  /**
   * Cache-first probe scheduler:
   * - When dirty: returns next slice up to `maxProbesPerFrame` probes, marking clean when complete.
   * - When clean: returns only `rotatingProbesPerFrame` (default 4) active/non-solid probes round-robin!
   */
  selectProbesToUpdate() {
    if (!this.enabled || this.probeCount === 0) {
      this.lastUpdatedProbeCount = 0;
      return { indices: new Uint32Array(0), isDirtyPass: false };
    }
    if (this.dirty) {
      const count = Math.min(this.maxProbesPerFrame, this.probeCount - this.dirtyCursor);
      const indices = new Uint32Array(count);
      for (let i = 0; i < count; i++) indices[i] = (this.dirtyCursor + i) >>> 0;
      this.dirtyCursor += count;
      this.dirtyUpdates++;
      if (this.dirtyCursor >= this.probeCount) {
        this.dirty = false;
        this.dirtyReasons.clear();
        this.dirtyCursor = 0;
      }
      this.lastUpdatedProbeCount = count;
      return { indices, isDirtyPass: true };
    }

    const budget = Math.min(this.rotatingProbesPerFrame, this.probeCount);
    if (budget <= 0) {
      this.lastUpdatedProbeCount = 0;
      return { indices: new Uint32Array(0), isDirtyPass: false };
    }
    const chosen = [];
    for (let tried = 0; tried < this.probeCount && chosen.length < budget; tried++) {
      const idx = (this.rotatingCursor + tried) % this.probeCount;
      if (this.getProbeState(idx) !== PROBE_STATE.INSIDE_SOLID) {
        chosen.push(idx);
      }
    }
    this.rotatingCursor = (this.rotatingCursor + Math.max(1, budget)) % this.probeCount;
    this.backgroundUpdates++;
    this.lastUpdatedProbeCount = chosen.length;
    return { indices: Uint32Array.from(chosen), isDirtyPass: false };
  }

  packUniform(updateCount, overrideHysteresis = null) {
    const ab = new ArrayBuffer(DDGI_UNIFORM_BYTES);
    const f32 = new Float32Array(ab);
    const u32 = new Uint32Array(ab);
    f32[0] = this.min[0]; f32[1] = this.min[1]; f32[2] = this.min[2]; f32[3] = this.spacing[0];
    f32[4] = this.max[0]; f32[5] = this.max[1]; f32[6] = this.max[2]; f32[7] = this.spacing[1];
    f32[8] = this.counts[0]; f32[9] = this.counts[1]; f32[10] = this.counts[2]; f32[11] = this.spacing[2];
    u32[12] = this.irradianceOctSize >>> 0;
    u32[13] = this.distanceOctSize >>> 0;
    u32[14] = this.raysPerProbe >>> 0;
    u32[15] = updateCount >>> 0;
    f32[16] = this.normalBias;
    f32[17] = this.viewBias;
    f32[18] = overrideHysteresis ?? this.hysteresis;
    f32[19] = this.maxRelocationFraction;
    return ab;
  }

  getActiveIrradianceTexture() {
    return this.irradianceTex ? this.irradianceTex[this.ping] : null;
  }

  getActiveDistanceTexture() {
    return this.distanceTex ? this.distanceTex[this.ping] : null;
  }

  /** Encode GPU probe relocation + irradiance + distance atlas update for selected probes. */
  dispatchUpdate(encoder, rayRadianceDistBuffer, rayDirsBuffer, opts = {}) {
    if (!this.device || !this.enabled) return { updatedProbes: 0, isDirtyPass: false };
    const { indices, isDirtyPass } = opts.probeIndices
      ? { indices: opts.probeIndices, isDirtyPass: Boolean(opts.isDirtyPass) }
      : this.selectProbesToUpdate();
    const count = indices.length;
    if (count === 0) return { updatedProbes: 0, isDirtyPass };

    if (count * 4 > this.updateListBuf.size) {
      this.updateListBuf.destroy();
      this.updateListBuf = this.device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    }
    this.device.queue.writeBuffer(this.updateListBuf, 0, indices);
    const hyst = isDirtyPass && opts.resetHysteresisOnDirty !== false ? 0.0 : this.hysteresis;
    this.device.queue.writeBuffer(this.uniformBuf, 0, this.packUniform(count, hyst));

    const srcIdx = this.ping;
    const dstIdx = 1 - this.ping;

    // 1. Relocate & classify probes
    if (opts.relocate !== false) {
      const relocBg = this.device.createBindGroup({
        layout: this.relocateBgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: rayRadianceDistBuffer } },
          { binding: 2, resource: { buffer: rayDirsBuffer } },
          { binding: 3, resource: { buffer: this.updateListBuf } },
          { binding: 4, resource: { buffer: this.probeStateBuf } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.relocatePipe);
      pass.setBindGroup(0, relocBg);
      pass.dispatchWorkgroups(Math.ceil(count / 64), 1, 1);
      pass.end();
    }

    // Preserve untouched probes by copying src -> dst before writing updated slice
    encoder.copyTextureToTexture(
      { texture: this.irradianceTex[srcIdx] },
      { texture: this.irradianceTex[dstIdx] },
      [this.irradianceWidth, this.irradianceHeight, 1],
    );
    if (this.distanceMode !== 'fragment') {
      encoder.copyTextureToTexture(
        { texture: this.distanceTex[srcIdx] },
        { texture: this.distanceTex[dstIdx] },
        [this.distanceWidth, this.distanceHeight, 1],
      );
    }

    // 2. Update octahedral irradiance (+ compute distance moments when using rgba16float storage)
    const updateIrrBg = this.device.createBindGroup({
      layout: this.updateIrrBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: rayRadianceDistBuffer } },
        { binding: 2, resource: { buffer: rayDirsBuffer } },
        { binding: 3, resource: { buffer: this.probeStateBuf } },
        { binding: 4, resource: { buffer: this.updateListBuf } },
        { binding: 5, resource: this.irradianceTex[srcIdx].createView() },
        { binding: 7, resource: this.irradianceTex[dstIdx].createView() },
      ],
    });
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.updateIrrPipe);
      pass.setBindGroup(0, updateIrrBg);
      const irrTiles = Math.ceil(this.irradianceOctSize / 8);
      pass.dispatchWorkgroups(irrTiles, irrTiles, count);
      if (this.updateDistPipe && this.updateDistBgl) {
        const updateDistBg = this.device.createBindGroup({
          layout: this.updateDistBgl,
          entries: [
            { binding: 0, resource: { buffer: this.uniformBuf } },
            { binding: 1, resource: { buffer: rayRadianceDistBuffer } },
            { binding: 2, resource: { buffer: rayDirsBuffer } },
            { binding: 3, resource: { buffer: this.probeStateBuf } },
            { binding: 4, resource: { buffer: this.updateListBuf } },
            { binding: 6, resource: this.distanceTex[srcIdx].createView() },
            { binding: 8, resource: this.distanceTex[dstIdx].createView() },
          ],
        });
        pass.setPipeline(this.updateDistPipe);
        pass.setBindGroup(0, updateDistBg);
        const groupsXY = Math.ceil(this.distanceOctSize / 8);
        pass.dispatchWorkgroups(groupsXY, groupsXY, count);
      }
      pass.end();
    }

    // Optional fragment RENDER_ATTACHMENT pass for rg16float distance atlas
    if (this.distFragPipe) {
      const fragBg = this.device.createBindGroup({
        layout: this.distFragBgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: rayRadianceDistBuffer } },
          { binding: 2, resource: { buffer: rayDirsBuffer } },
          { binding: 3, resource: { buffer: this.updateListBuf } },
          { binding: 4, resource: this.distanceTex[srcIdx].createView() },
        ],
      });
      const rpass = encoder.beginRenderPass({
        colorAttachments: [{
          view: this.distanceTex[dstIdx].createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: this.maxDistance, g: this.maxDistance * this.maxDistance, b: 0, a: 1 },
        }],
      });
      rpass.setPipeline(this.distFragPipe);
      rpass.setBindGroup(0, fragBg);
      rpass.draw(3, 1, 0, 0);
      rpass.end();
    }

    this.ping = dstIdx;
    return { updatedProbes: count, isDirtyPass };
  }

  getClassificationStats() {
    let active = 0, sleeping = 0, insideSolid = 0;
    for (let i = 0; i < this.probeCount; i++) {
      const st = this.getProbeState(i);
      if (st === PROBE_STATE.INSIDE_SOLID) insideSolid++;
      else if (st === PROBE_STATE.SLEEPING) sleeping++;
      else active++;
    }
    return { total: this.probeCount, active, sleeping, insideSolid };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    const all = [
      ...(this.irradianceTex ?? []),
      ...(this.distanceTex ?? []),
      this.probeStateBuf,
      this.updateListBuf,
      this.uniformBuf,
    ];
    for (const r of all) {
      try { r?.destroy(); } catch { /* already freed with device */ }
    }
  }
}

// ============================================================================
// CPU Probe Baker, Relocator & Evaluator (Deterministic Verification & Parity)
// ============================================================================

/**
 * Update a `DdgiProbeGrid` on CPU by tracing `raysPerProbe` Fibonacci rays per probe
 * via `traceRay(origin, dir)` returning `{ radiance: [r, g, b], distance: number, backface?: boolean }`.
 * Performs relocation, classification, and octahedral irradiance + distance moment integration.
 */
export function updateProbeGridCpu(grid, traceRay, opts = {}) {
  const raysPerProbe = opts.raysPerProbe ?? grid.raysPerProbe;
  const hyst = opts.hysteresis ?? 0.0;
  const doRelocate = opts.relocate !== false;
  const maxOffset = [
    grid.spacing[0] * grid.maxRelocationFraction,
    grid.spacing[1] * grid.maxRelocationFraction,
    grid.spacing[2] * grid.maxRelocationFraction,
  ];
  const minFrontDist = Math.min(grid.spacing[0], grid.spacing[1], grid.spacing[2]) * 0.2;
  const sleepDist = grid.maxDistance;
  const rot = opts.rayRotation ?? null;
  const rayDirs = Array.from({ length: raysPerProbe }, (_, r) => {
    const d = fibonacciSphereDir(r, raysPerProbe);
    if (!rot) return d;
    const rx = rot.row0[0] * d[0] + rot.row0[1] * d[1] + rot.row0[2] * d[2];
    const ry = rot.row1[0] * d[0] + rot.row1[1] * d[1] + rot.row1[2] * d[2];
    const rz = rot.row2[0] * d[0] + rot.row2[1] * d[1] + rot.row2[2] * d[2];
    const l = Math.hypot(rx, ry, rz) || 1;
    return [rx / l, ry / l, rz / l];
  });

  const indices = opts.probeIndices ?? Array.from({ length: grid.probeCount }, (_, i) => i);

  for (let s = 0; s < indices.length; s++) {
    const pIdx = indices[s];
    const [gx, gy, gz] = grid.probeCoord(pIdx);
    const origin = grid.getProbePosition(pIdx);

    const hits = new Array(raysPerProbe);
    let backfaceCount = 0;
    let closestBackDist = Infinity, closestBackDir = [0, 0, 0];
    let closestFrontDist = Infinity, closestFrontDir = [0, 0, 0];
    let farthestFrontDist = 0, farthestFrontDir = [0, 1, 0];

    for (let r = 0; r < raysPerProbe; r++) {
      const dir = rayDirs[r];
      const h = traceRay(origin, dir, pIdx, r) ?? { radiance: [0, 0, 0], distance: grid.maxDistance, backface: false };
      const dist = Number.isFinite(h.distance) ? Math.max(0, h.distance) : grid.maxDistance;
      const bf = Boolean(h.backface);
      hits[r] = { radiance: h.radiance ?? [0, 0, 0], distance: dist, backface: bf };
      if (bf) {
        backfaceCount++;
        if (dist < closestBackDist) { closestBackDist = dist; closestBackDir = dir; }
      } else {
        if (dist < closestFrontDist) { closestFrontDist = dist; closestFrontDir = dir; }
        if (dist > farthestFrontDist) { farthestFrontDist = dist; farthestFrontDir = dir; }
      }
    }

    if (doRelocate) {
      const o = pIdx * 4;
      let ox = grid.probeStates[o], oy = grid.probeStates[o + 1], oz = grid.probeStates[o + 2];
      const bfFrac = backfaceCount / Math.max(1, raysPerProbe);
      let state = PROBE_STATE.ACTIVE;
      if (bfFrac > 0.25) {
        const pushScale = closestBackDist + minFrontDist * 0.5;
        ox = Math.max(-maxOffset[0], Math.min(maxOffset[0], ox + closestBackDir[0] * pushScale));
        oy = Math.max(-maxOffset[1], Math.min(maxOffset[1], oy + closestBackDir[1] * pushScale));
        oz = Math.max(-maxOffset[2], Math.min(maxOffset[2], oz + closestBackDir[2] * pushScale));
        if (bfFrac > 0.5) state = PROBE_STATE.INSIDE_SOLID;
      } else if (closestFrontDist < minFrontDist) {
        let ax = farthestFrontDir[0] - closestFrontDir[0];
        let ay = farthestFrontDir[1] - closestFrontDir[1];
        let az = farthestFrontDir[2] - closestFrontDir[2];
        const al = Math.hypot(ax, ay, az) || 1;
        const push = minFrontDist - closestFrontDist;
        ox = Math.max(-maxOffset[0], Math.min(maxOffset[0], ox + (ax / al) * push));
        oy = Math.max(-maxOffset[1], Math.min(maxOffset[1], oy + (ay / al) * push));
        oz = Math.max(-maxOffset[2], Math.min(maxOffset[2], oz + (az / al) * push));
      } else if (closestFrontDist > sleepDist && backfaceCount === 0) {
        state = PROBE_STATE.SLEEPING;
      }
      grid.probeStates[o] = ox;
      grid.probeStates[o + 1] = oy;
      grid.probeStates[o + 2] = oz;
      grid.probeStates[o + 3] = state;
    }

    const col = gx + gz * grid.counts[0];
    const row = gy;

    // Integrate octahedral irradiance atlas (with border gutter + sqrt perceptual encoding)
    const irrOct = grid.irradianceOctSize;
    const irrOx = col * irrOct;
    const irrOy = row * irrOct;
    for (let ty = 0; ty < irrOct; ty++) {
      for (let tx = 0; tx < irrOct; tx++) {
        const tDir = octTexelToDir(tx, ty, irrOct);
        let sr = 0, sg = 0, sb = 0, sw = 0;
        for (let r = 0; r < raysPerProbe; r++) {
          if (hits[r].backface) continue;
          const d = rayDirs[r];
          const w = Math.max(0, d[0] * tDir[0] + d[1] * tDir[1] + d[2] * tDir[2]);
          if (w > 1e-4) {
            const rad = hits[r].radiance;
            sr += Math.max(0, rad[0]) * w;
            sg += Math.max(0, rad[1]) * w;
            sb += Math.max(0, rad[2]) * w;
            sw += w;
          }
        }
        const nr = sw > 1e-6 ? Math.sqrt(sr / sw) : 0;
        const ng = sw > 1e-6 ? Math.sqrt(sg / sw) : 0;
        const nb = sw > 1e-6 ? Math.sqrt(sb / sw) : 0;
        const off = ((irrOy + ty) * grid.irradianceWidth + (irrOx + tx)) * 4;
        grid.irradianceData[off] = nr * (1 - hyst) + grid.irradianceData[off] * hyst;
        grid.irradianceData[off + 1] = ng * (1 - hyst) + grid.irradianceData[off + 1] * hyst;
        grid.irradianceData[off + 2] = nb * (1 - hyst) + grid.irradianceData[off + 2] * hyst;
        grid.irradianceData[off + 3] = 1;
      }
    }

    // Integrate octahedral distance moments atlas (mean, meanSq) with sharp cosine lobe
    const distOct = grid.distanceOctSize;
    const distOx = col * distOct;
    const distOy = row * distOct;
    for (let ty = 0; ty < distOct; ty++) {
      for (let tx = 0; tx < distOct; tx++) {
        const tDir = octTexelToDir(tx, ty, distOct);
        let sd = 0, sd2 = 0, sw = 0;
        for (let r = 0; r < raysPerProbe; r++) {
          const d = rayDirs[r];
          const cosA = Math.max(0, d[0] * tDir[0] + d[1] * tDir[1] + d[2] * tDir[2]);
          const w = Math.pow(cosA, 64);
          if (w > 1e-6) {
            const dist = Math.min(grid.maxDistance, Math.max(0, hits[r].distance));
            sd += dist * w;
            sd2 += dist * dist * w;
            sw += w;
          }
        }
        const m1 = sw > 1e-6 ? sd / sw : grid.maxDistance;
        const m2 = sw > 1e-6 ? sd2 / sw : grid.maxDistance * grid.maxDistance;
        const off = ((distOy + ty) * grid.distanceWidth + (distOx + tx)) * 4;
        grid.distanceData[off] = m1 * (1 - hyst) + grid.distanceData[off] * hyst;
        grid.distanceData[off + 1] = m2 * (1 - hyst) + grid.distanceData[off + 1] * hyst;
        grid.distanceData[off + 2] = 0;
        grid.distanceData[off + 3] = 1;
      }
    }
  }

  if (!opts.probeIndices) grid.markClean();
  return grid;
}

function sampleAtlasBilinear(data, width, height, px, py) {
  const x = Math.max(0, Math.min(width - 1, px - 0.5));
  const y = Math.max(0, Math.min(height - 1, py - 0.5));
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const fx = x - x0, fy = y - y0;
  const o00 = (y0 * width + x0) * 4;
  const o10 = (y0 * width + x1) * 4;
  const o01 = (y1 * width + x0) * 4;
  const o11 = (y1 * width + x1) * 4;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;
  return [
    data[o00] * w00 + data[o10] * w10 + data[o01] * w01 + data[o11] * w11,
    data[o00 + 1] * w00 + data[o10 + 1] * w10 + data[o01 + 1] * w01 + data[o11 + 1] * w11,
    data[o00 + 2] * w00 + data[o10 + 2] * w10 + data[o01 + 2] * w01 + data[o11 + 2] * w11,
  ];
}

function sampleProbeOctCpu(data, width, height, grid, probeIdx, octSize, dir) {
  const [gx, gy, gz] = grid.probeCoord(probeIdx);
  const oct = octEncode(dir);
  const u = oct[0] * 0.5 + 0.5;
  const v = oct[1] * 0.5 + 0.5;
  const inner = Math.max(2, octSize - 2);
  const col = gx + gz * grid.counts[0];
  const row = gy;
  const px = col * octSize + 1 + u * inner;
  const py = row * octSize + 1 + v * inner;
  return sampleAtlasBilinear(data, width, height, px, py);
}

/**
 * Deterministic CPU DDGI irradiance evaluator matching `DDGI_SAMPLE_WGSL` 1:1.
 * Accepts either a single `DdgiProbeGrid` or a multi-volume `DdgiSystem` from `createDdgiSystem()`.
 * Implements room-bounded isolation, probe relocation offsets, INSIDE_SOLID skipping,
 * smooth backface weighting, and Chebyshev variance visibility (zero light leak across walls).
 */
export function evaluateProbeGridCpu(gridOrSystem, pos, normal, viewDir = null) {
  let grid = gridOrSystem;
  if (gridOrSystem && Array.isArray(gridOrSystem.volumes)) {
    grid = gridOrSystem.findVolumeForPoint(pos);
    if (!grid) return [0, 0, 0];
  }
  if (!grid || !grid.enabled || !grid.containsPoint(pos)) {
    return [0, 0, 0];
  }

  const nl = Math.hypot(normal[0], normal[1], normal[2]) || 1;
  const nx = normal[0] / nl, ny = normal[1] / nl, nz = normal[2] / nl;
  let vx = 0, vy = 0, vz = 0;
  if (viewDir) {
    const vl = Math.hypot(viewDir[0], viewDir[1], viewDir[2]) || 1;
    vx = viewDir[0] / vl; vy = viewDir[1] / vl; vz = viewDir[2] / vl;
  }

  const bpX = pos[0] + nx * grid.normalBias + vx * grid.viewBias;
  const bpY = pos[1] + ny * grid.normalBias + vy * grid.viewBias;
  const bpZ = pos[2] + nz * grid.normalBias + vz * grid.viewBias;

  const gxF = Math.max(0, Math.min(grid.counts[0] - 1, (bpX - grid.min[0]) / Math.max(1e-4, grid.spacing[0])));
  const gyF = Math.max(0, Math.min(grid.counts[1] - 1, (bpY - grid.min[1]) / Math.max(1e-4, grid.spacing[1])));
  const gzF = Math.max(0, Math.min(grid.counts[2] - 1, (bpZ - grid.min[2]) / Math.max(1e-4, grid.spacing[2])));

  const bx = Math.min(Math.floor(gxF), Math.max(0, grid.counts[0] - 2));
  const by = Math.min(Math.floor(gyF), Math.max(0, grid.counts[1] - 2));
  const bz = Math.min(Math.floor(gzF), Math.max(0, grid.counts[2] - 2));
  const ax = Math.max(0, Math.min(1, gxF - bx));
  const ay = Math.max(0, Math.min(1, gyF - by));
  const az = Math.max(0, Math.min(1, gzF - bz));

  let sr = 0, sg = 0, sb = 0, sumW = 0;

  for (let i = 0; i < 8; i++) {
    const ox = i & 1, oy = (i >> 1) & 1, oz = (i >> 2) & 1;
    const cx = Math.min(bx + ox, grid.counts[0] - 1);
    const cy = Math.min(by + oy, grid.counts[1] - 1);
    const cz = Math.min(bz + oz, grid.counts[2] - 1);
    const pIdx = grid.probeIndex(cx, cy, cz);

    if (grid.getProbeState(pIdx) === PROBE_STATE.INSIDE_SOLID) continue;

    const pPos = grid.getProbePosition(pIdx);
    const tx = pPos[0] - pos[0], ty = pPos[1] - pos[1], tz = pPos[2] - pos[2];
    const tLen = Math.hypot(tx, ty, tz) || 1e-6;
    const dirToProbeX = tx / tLen, dirToProbeY = ty / tLen, dirToProbeZ = tz / tLen;

    // Trilinear cage weight
    const wx = ox ? ax : (1 - ax);
    const wy = oy ? ay : (1 - ay);
    const wz = oz ? az : (1 - az);
    let w = Math.max(0.001, wx * wy * wz);

    // Smooth backface weight (RTXGI 2021: zero behind-wall floor)
    const wrapDot = Math.max(0.0001, (dirToProbeX * nx + dirToProbeY * ny + dirToProbeZ * nz + 1) * 0.5);
    w *= wrapDot * wrapDot;

    // Chebyshev variance visibility (prevents light leaking across separating walls)
    const bdx = bpX - pPos[0], bdy = bpY - pPos[1], bdz = bpZ - pPos[2];
    const distToProbe = Math.hypot(bdx, bdy, bdz);
    const invD = distToProbe > 1e-5 ? 1 / distToProbe : 1;
    const probeToPt = [bdx * invD, bdy * invD, bdz * invD];
    const moments = sampleProbeOctCpu(grid.distanceData, grid.distanceWidth, grid.distanceHeight, grid, pIdx, grid.distanceOctSize, probeToPt);
    const meanDist = moments[0];
    const meanDistSq = moments[1];
    let cheb = 1.0;
    if (distToProbe > meanDist) {
      const variance = Math.max(Math.abs(meanDistSq - meanDist * meanDist), 1e-6);
      const diff = distToProbe - meanDist;
      cheb = variance / (variance + diff * diff);
      cheb = cheb * cheb * cheb;
    }
    w *= Math.max(cheb, 0);

    const crushThresh = 0.2;
    if (w < crushThresh) {
      w *= (w * w) / (crushThresh * crushThresh);
    }
    if (w <= 1e-7) continue;

    const enc = sampleProbeOctCpu(grid.irradianceData, grid.irradianceWidth, grid.irradianceHeight, grid, pIdx, grid.irradianceOctSize, [nx, ny, nz]);
    const er = Math.max(0, enc[0]);
    const eg = Math.max(0, enc[1]);
    const eb = Math.max(0, enc[2]);
    sr += (er * er) * w;
    sg += (eg * eg) * w;
    sb += (eb * eb) * w;
    sumW += w;
  }

  if (sumW <= 1e-6) return [0, 0, 0];
  return [sr / sumW, sg / sumW, sb / sumW];
}

// ============================================================================
// Multi-Volume Room-Bounded DDGI System Factory
// ============================================================================

/**
 * Create an event-driven room-bounded DDGI system consuming `scene.giVolumes`
 * (or an explicit volume list, with automatic scene-bounds fallback if omitted).
 */
export function createDdgiSystem(device, sceneOrVolumes, opts = {}) {
  let rawVolumes = [];
  if (Array.isArray(sceneOrVolumes)) {
    rawVolumes = sceneOrVolumes;
  } else if (Array.isArray(sceneOrVolumes?.giVolumes) && sceneOrVolumes.giVolumes.length > 0) {
    rawVolumes = sceneOrVolumes.giVolumes;
  } else if (sceneOrVolumes?.bounds || (sceneOrVolumes?.min && sceneOrVolumes?.max)) {
    rawVolumes = [sceneOrVolumes];
  } else {
    const fb = computeSceneBoundsFallback(sceneOrVolumes);
    rawVolumes = [{ id: 'scene_default', bounds: fb }];
  }

  const volumes = rawVolumes.map((v, idx) => new DdgiProbeGrid(device, v, { ...opts, index: idx }));
  const byId = new Map(volumes.map((g) => [g.id, g]));

  return {
    device: device ?? null,
    volumes,
    byId,
    disposed: false,
    get totalProbes() {
      let sum = 0;
      for (const g of volumes) sum += g.probeCount;
      return sum;
    },
    get isDirty() {
      return volumes.some((g) => g.dirty);
    },
    getVolume(id) {
      return byId.get(String(id)) ?? null;
    },
    /** Select highest-priority enabled room volume containing `pos` (strict room isolation). */
    findVolumeForPoint(pos) {
      let best = null;
      for (const g of volumes) {
        if (!g.enabled || !g.containsPoint(pos)) continue;
        if (!best || g.priority > best.priority) best = g;
      }
      return best;
    },
    /** Mark ALL volumes dirty (e.g. environment / global light change). */
    markDirty(reason = 'scene') {
      for (const g of volumes) g.markDirty(reason);
    },
    /** Mark a single room volume dirty by id without invalidating other cached rooms. */
    markVolumeDirty(id, reason = 'volume') {
      const g = byId.get(String(id));
      if (!g) return false;
      g.markDirty(reason);
      return true;
    },
    /** Select scheduled probe indices per volume for the current frame. */
    scheduleFrame() {
      const plan = [];
      let totalSelected = 0;
      for (const g of volumes) {
        const res = g.selectProbesToUpdate();
        plan.push({ id: g.id, grid: g, ...res });
        totalSelected += res.indices.length;
      }
      return { plan, totalSelected };
    },
    /** Dispatch GPU updates across volumes given per-volume ray trace buffers. */
    update(encoder, rayBuffersByVolume = {}, updateOpts = {}) {
      let totalUpdated = 0;
      const perVolume = {};
      for (const g of volumes) {
        const bufs = rayBuffersByVolume[g.id] ?? rayBuffersByVolume.default ?? null;
        if (!bufs || !bufs.rayRadianceDist || !bufs.rayDirs) {
          perVolume[g.id] = { updatedProbes: 0, isDirtyPass: false };
          continue;
        }
        const res = g.dispatchUpdate(encoder, bufs.rayRadianceDist, bufs.rayDirs, updateOpts);
        perVolume[g.id] = res;
        totalUpdated += res.updatedProbes;
      }
      return { totalUpdated, perVolume };
    },
    evaluateCpu(pos, normal, viewDir = null) {
      return evaluateProbeGridCpu(this, pos, normal, viewDir);
    },
    destroy() {
      if (this.disposed) return;
      this.disposed = true;
      for (const g of volumes) g.destroy();
    },
  };
}
