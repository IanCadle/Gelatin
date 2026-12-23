// @gelatin/engine/gpu/pathtrace — Phase 3 Compact Bounded-Slice WGSL Path Tracer.
// Baseline WebGPU 1.0 ONLY: <= 8 storage buffers/stage, <= 16 sampled textures/stage,
// <= 4 storage textures/stage (rgba16float), <= 16 KB var<workgroup>.
// Uses CWBVH 6-entry short-stack + restart trail, piecewise-constant 2D HDRI importance table,
// Veach balance-heuristic MIS, Russian roulette, progressive accumulation & bounded tile slicing.
// Strictly compact: NO SHaRC, NO ReSTIR DI.

import { CWBVH_TRAVERSE_WGSL, traceSceneRayCpu } from './scene-buffers.mjs';

export const PT_UNIFORM_BYTES = 144; // 9 x vec4
export const PT_UNIFORM_STRIDE = 256; // WebGPU 1.0 minUniformBufferOffsetAlignment
export const PT_PROBE_UNIFORM_BYTES = 1408; // 8 x vec4 + 16 x vec4u (64 scheduled probes) + 64 x vec4f (relocated offsets)
export const PT_PROBE_UNIFORM_STRIDE = 1536; // 6 x 256 B aligned dynamic offset stride
export const PT_MAX_SLICE_SLOTS = 64;
export const PT_MAX_PROBE_SLOTS = 16;

const TWO_PI = Math.PI * 2;
const INV_PI = 1 / Math.PI;
const INV_TWO_PI = 1 / TWO_PI;

// ============================================================================
// Piecewise-Constant 2D HDRI Importance Table (sin(theta) Solid-Angle Weighted)
// ============================================================================

/** Convert unit world direction (Y-up) to equirectangular UV in [0, 1]^2. */
export function dirToEquirectUv(dir) {
  const l = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const dx = dir[0] / l, dy = Math.max(-1, Math.min(1, dir[1] / l)), dz = dir[2] / l;
  let phi = Math.atan2(dz, dx);
  if (phi < 0) phi += TWO_PI;
  const theta = Math.acos(dy);
  return [phi * INV_TWO_PI, theta * INV_PI];
}

/** Convert equirectangular UV in [0, 1]^2 to unit world direction (Y-up). */
export function equirectUvToDir(u, v) {
  const phi = u * TWO_PI;
  const theta = v * Math.PI;
  const sinT = Math.sin(theta);
  return [sinT * Math.cos(phi), Math.cos(theta), sinT * Math.sin(phi)];
}

/** Veach balance heuristic MIS weight: pdfA / (pdfA + pdfB). */
export function balanceHeuristic(pdfA, pdfB) {
  const denom = pdfA + pdfB;
  return denom > 1e-12 ? pdfA / denom : 0;
}

/**
 * Build an exact piecewise-constant 2D marginal/conditional CDF importance table from linear
 * RGBA32F equirectangular HDRI pixels with exact `sin(theta)` solid-angle weighting.
 */
export function buildHdriImportanceTable(rgba32f, width, height) {
  const w = width | 0;
  const h = height | 0;
  if (!(w > 0 && h > 0)) {
    throw new RangeError(`buildHdriImportanceTable: invalid dimensions ${width}x${height}`);
  }
  if (!rgba32f || rgba32f.length < w * h * 4) {
    throw new RangeError(`buildHdriImportanceTable: expected >= ${w * h * 4} floats, got ${rgba32f?.length ?? 0}`);
  }

  const dPhi = TWO_PI / w;
  const rowSolidAngles = new Float64Array(h);
  const pixelWeights = new Float64Array(w * h);
  const rowSums = new Float64Array(h);

  let totalWeight = 0;
  let weightedLumSum = 0;
  for (let y = 0; y < h; y++) {
    // Exact integral of sin(theta) dtheta across row y: cos(theta0) - cos(theta1)
    const theta0 = (y / h) * Math.PI;
    const theta1 = ((y + 1) / h) * Math.PI;
    const dOmega = dPhi * Math.max(1e-12, Math.cos(theta0) - Math.cos(theta1));
    rowSolidAngles[y] = dOmega;

    let rSum = 0;
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const p4 = (rowOff + x) * 4;
      const r = Number.isFinite(rgba32f[p4]) ? Math.max(0, rgba32f[p4]) : 0;
      const g = Number.isFinite(rgba32f[p4 + 1]) ? Math.max(0, rgba32f[p4 + 1]) : 0;
      const b = Number.isFinite(rgba32f[p4 + 2]) ? Math.max(0, rgba32f[p4 + 2]) : 0;
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const pw = lum * dOmega;
      pixelWeights[rowOff + x] = pw;
      rSum += pw;
      weightedLumSum += lum * dOmega;
    }
    rowSums[y] = rSum;
    totalWeight += rSum;
  }

  // Fallback to pure solid-angle uniform distribution when HDRI is completely black
  const fallbackUniform = !(totalWeight > 1e-18);
  if (fallbackUniform) {
    totalWeight = 0;
    for (let y = 0; y < h; y++) {
      const dOmega = rowSolidAngles[y];
      const rowOff = y * w;
      for (let x = 0; x < w; x++) pixelWeights[rowOff + x] = dOmega;
      rowSums[y] = dOmega * w;
      totalWeight += rowSums[y];
    }
  }

  const marginalCdf = new Float32Array(h);
  const conditionalCdf = new Float32Array(w * h);
  const pmfTable = new Float32Array(w * h);
  const pdfTable = new Float32Array(w * h);

  let runRow = 0;
  let sumPmf = 0;
  for (let y = 0; y < h; y++) {
    const rSum = rowSums[y];
    const dOmega = rowSolidAngles[y];
    const rowOff = y * w;
    runRow += rSum;
    marginalCdf[y] = y === h - 1 ? 1.0 : Math.min(1.0, runRow / totalWeight);

    let runCol = 0;
    for (let x = 0; x < w; x++) {
      const idx = rowOff + x;
      const pw = pixelWeights[idx];
      const pmf = pw / totalWeight;
      pmfTable[idx] = pmf;
      pdfTable[idx] = pmf / dOmega;
      sumPmf += pmf;

      if (rSum > 1e-18) {
        runCol += pw;
        conditionalCdf[idx] = x === w - 1 ? 1.0 : Math.min(1.0, runCol / rSum);
      } else {
        conditionalCdf[idx] = x === w - 1 ? 1.0 : (x + 1) / w;
      }
    }
  }

  return {
    width: w,
    height: h,
    rgba: rgba32f instanceof Float32Array ? rgba32f : Float32Array.from(rgba32f),
    marginalCdf,
    conditionalCdf,
    pmfTable,
    pdfTable,
    rowSolidAngles: Float32Array.from(rowSolidAngles),
    totalWeight,
    sumPmf,
    avgLuminance: weightedLumSum / (4 * Math.PI),
    isUniformFallback: fallbackUniform,
  };
}

/** Verify HDRI 2D marginal/conditional CDF invariants: monotonicity, end == 1.0, sum(PMF) == 1.0, solid-angle integral == 1.0. */
export function verifyHdriCdf(table) {
  const { width: w, height: h, marginalCdf, conditionalCdf, pmfTable, pdfTable, rowSolidAngles } = table;
  let marginalMonotonic = true;
  let prevM = 0;
  for (let y = 0; y < h; y++) {
    const cur = marginalCdf[y];
    if (!Number.isFinite(cur) || cur < prevM - 1e-6 || cur > 1 + 1e-6) marginalMonotonic = false;
    prevM = cur;
  }
  const marginalEnd = marginalCdf[h - 1];

  let conditionalMonotonic = true;
  let maxRowEndError = 0;
  let pmfSum = 0;
  let solidAngleIntegral = 0;
  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    let prevC = 0;
    const dOmega = rowSolidAngles
      ? rowSolidAngles[y]
      : (TWO_PI / w) * (Math.cos((y / h) * Math.PI) - Math.cos(((y + 1) / h) * Math.PI));
    for (let x = 0; x < w; x++) {
      const c = conditionalCdf[rowOff + x];
      if (!Number.isFinite(c) || c < prevC - 1e-6 || c > 1 + 1e-6) conditionalMonotonic = false;
      prevC = c;
      pmfSum += pmfTable[rowOff + x];
      solidAngleIntegral += pdfTable[rowOff + x] * dOmega;
    }
    maxRowEndError = Math.max(maxRowEndError, Math.abs(conditionalCdf[rowOff + w - 1] - 1.0));
  }

  const valid =
    marginalMonotonic &&
    conditionalMonotonic &&
    Math.abs(marginalEnd - 1.0) <= 1e-5 &&
    maxRowEndError <= 1e-5 &&
    Math.abs(pmfSum - 1.0) <= 1e-4 &&
    Math.abs(solidAngleIntegral - 1.0) <= 1e-4;

  return {
    valid,
    marginalMonotonic,
    conditionalMonotonic,
    marginalEnd,
    maxRowEndError,
    pmfSum,
    solidAngleIntegral,
  };
}

function binarySearchCdf(arr, offset, len, u) {
  let lo = 0;
  let hi = len - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[offset + mid] <= u) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Sample a world direction & radiance from `table` using `(u1, u2) in [0, 1)^2` with exact solid-angle PDF. */
export function sampleHdriImportanceCpu(table, u1, u2) {
  const { width: w, height: h, marginalCdf, conditionalCdf, pdfTable, rgba } = table;
  const c1 = Math.max(0, Math.min(0.9999999, u1));
  const c2 = Math.max(0, Math.min(0.9999999, u2));

  const y = binarySearchCdf(marginalCdf, 0, h, c1);
  const x = binarySearchCdf(conditionalCdf, y * w, w, c2);

  const prevM = y > 0 ? marginalCdf[y - 1] : 0;
  const spanM = Math.max(1e-12, marginalCdf[y] - prevM);
  const dv = Math.max(0, Math.min(1, (c1 - prevM) / spanM));

  const rowOff = y * w;
  const prevC = x > 0 ? conditionalCdf[rowOff + x - 1] : 0;
  const spanC = Math.max(1e-12, conditionalCdf[rowOff + x] - prevC);
  const du = Math.max(0, Math.min(1, (c2 - prevC) / spanC));

  // Sample cos(theta) uniformly across row y's solid-angle band for exact piecewise-constant density
  const cos0 = Math.cos((y / h) * Math.PI);
  const cos1 = Math.cos(((y + 1) / h) * Math.PI);
  const cosT = cos0 + dv * (cos1 - cos0);
  const sinT = Math.sqrt(Math.max(0, 1 - cosT * cosT));
  const phi = ((x + du) / w) * TWO_PI;
  const dir = [sinT * Math.cos(phi), cosT, sinT * Math.sin(phi)];

  const idx = rowOff + x;
  const p4 = idx * 4;
  return {
    dir,
    radiance: [rgba[p4], rgba[p4 + 1], rgba[p4 + 2]],
    pdf: pdfTable[idx],
    x,
    y,
  };
}

/** Evaluate exact solid-angle PDF and radiance of `table` along world direction `dir`. */
export function evaluateHdriPdfCpu(table, dir) {
  const { width: w, height: h, pdfTable, rgba } = table;
  const [u, v] = dirToEquirectUv(dir);
  const x = Math.min(w - 1, Math.max(0, Math.floor(u * w)));
  const y = Math.min(h - 1, Math.max(0, Math.floor(v * h)));
  const idx = y * w + x;
  const p4 = idx * 4;
  return {
    radiance: [rgba[p4], rgba[p4 + 1], rgba[p4 + 2]],
    pdf: pdfTable[idx],
    x,
    y,
  };
}

// ============================================================================
// Compact Baseline WGSL 1.0 Path Tracer — Explicit Compute Stage Slot Tables:
//
// PATHTRACE_WGSL (`cs_pathtrace_slice`):
//   Group 0: b0 ptUni (uniform 1/12), b1..7 CWBVH scene (storage 7/8)
//   Group 1: b0..2 HDRI (sampled 3), b3 accumPrev (sampled 4), b4 accumOut (storageTex 1/4),
//            b5 sceneAlbedoTex (sampled 5), b6 sceneExtAlbedoTex (sampled 6/16), b7 sceneTexSampler (sampler 1/16)
//   Totals : 7/8 storage, 6/16 sampled tex, 1/4 storage tex, 1/12 uniform, 1/16 sampler, 0 B LDS
//
// PATHTRACE_PROBES_WGSL (`cs_pathtrace_probes`):
//   Group 0: b0 ptUni (uniform 1), b1..7 CWBVH scene (storage 7)
//   Group 1: b0..2 HDRI (sampled 3), b3 probeUni (uniform 2/12), b4 outRayRadianceDist (storage 8/8),
//            b5 sceneAlbedoTex (sampled 4), b6 sceneExtAlbedoTex (sampled 5/16), b7 sceneTexSampler (sampler 1/16)
//   Totals : 8/8 storage, 5/16 sampled tex, 0/4 storage tex, 2/12 uniform, 1/16 sampler, 0 B LDS
// ============================================================================

const PATHTRACE_CORE_WGSL = `${CWBVH_TRAVERSE_WGSL}
const PT_PI: f32 = 3.14159265359;
const PT_TWO_PI: f32 = 6.28318530718;

struct PtUniforms {
  camOriginFov: vec4<f32>,
  camRightAspect: vec4<f32>,
  camUpNear: vec4<f32>,
  camForwardFar: vec4<f32>,
  frameTile: vec4<u32>,    // x = width, y = height, z = tileX, w = tileY
  sliceParams: vec4<u32>,  // x = tileW, y = tileH, z = sampleIndex, w = maxBounces
  sceneCounts: vec4<u32>,  // x = instanceCount, y = hdriW, z = hdriH, w = flags
  envParams: vec4<f32>,    // x = envIntensity, y = rrMinBounce, z = fireflyClamp, w = envTotalWeight
  pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> ptUni: PtUniforms;
@group(0) @binding(1) var<storage, read> vertices: array<SceneVertex>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<SceneMaterial>;
@group(0) @binding(4) var<storage, read> blasNodes: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> blasTriIndices: array<u32>;
@group(0) @binding(6) var<storage, read> tlasNodes: array<TlasNode>;
@group(0) @binding(7) var<storage, read> tlasInstances: array<TlasInstance>;

@group(1) @binding(0) var hdriTex: texture_2d<f32>;
@group(1) @binding(1) var hdriMarginalTex: texture_2d<f32>;
@group(1) @binding(2) var hdriCondTex: texture_2d<f32>;
@group(1) @binding(5) var sceneAlbedoTex: texture_2d_array<f32>;
@group(1) @binding(6) var sceneExtAlbedoTex: texture_2d_array<f32>;
@group(1) @binding(7) var sceneTexSampler: sampler;

fn pt_pcg(state: ptr<function, u32>) -> f32 {
  let old = *state;
  *state = old * 747796405u + 2891336453u;
  let word = (((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u);
  let res = (word >> 22u) ^ word;
  return f32(res) * 2.3283064365e-10;
}

fn pt_balance_heuristic(pdfA: f32, pdfB: f32) -> f32 {
  return pdfA / max(pdfA + pdfB, 1e-8);
}

fn pt_onb(n: vec3<f32>) -> mat3x3<f32> {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z);
  let b = n.x * n.y * a;
  let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
  let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
  return mat3x3<f32>(t, bt, n);
}

fn pt_dir_to_uv(d: vec3<f32>) -> vec2<f32> {
  var phi = atan2(d.z, d.x);
  if (phi < 0.0) { phi = phi + PT_TWO_PI; }
  let theta = acos(clamp(d.y, -1.0, 1.0));
  return vec2<f32>(phi / PT_TWO_PI, theta / PT_PI);
}

struct PtEnvSample {
  dir: vec3<f32>,
  pdf: f32,
  radiance: vec3<f32>,
  pad: f32,
};

fn pt_eval_hdri(dir: vec3<f32>) -> vec4<f32> {
  let w = max(1u, ptUni.sceneCounts.y);
  let h = max(1u, ptUni.sceneCounts.z);
  let uv = pt_dir_to_uv(normalize(dir));
  let ix = min(w - 1u, u32(uv.x * f32(w)));
  let iy = min(h - 1u, u32(uv.y * f32(h)));
  let rad = textureLoad(hdriTex, vec2<i32>(i32(ix), i32(iy)), 0).rgb * ptUni.envParams.x;
  let curM = textureLoad(hdriMarginalTex, vec2<i32>(i32(iy), 0), 0).r;
  let prevM = select(0.0, textureLoad(hdriMarginalTex, vec2<i32>(i32(iy) - 1, 0), 0).r, iy > 0u);
  let curC = textureLoad(hdriCondTex, vec2<i32>(i32(ix), i32(iy)), 0).r;
  let prevC = select(0.0, textureLoad(hdriCondTex, vec2<i32>(i32(ix) - 1, i32(iy)), 0).r, ix > 0u);
  let pmf = max(0.0, curM - prevM) * max(0.0, curC - prevC);
  let cos0 = cos((f32(iy) / f32(h)) * PT_PI);
  let cos1 = cos((f32(iy + 1u) / f32(h)) * PT_PI);
  let dOmega = (PT_TWO_PI / f32(w)) * max(1e-8, cos0 - cos1);
  let pdf = pmf / dOmega;
  return vec4<f32>(rad, pdf);
}

fn pt_sample_hdri(u1: f32, u2: f32) -> PtEnvSample {
  let w = max(1u, ptUni.sceneCounts.y);
  let h = max(1u, ptUni.sceneCounts.z);
  var loY: u32 = 0u;
  var hiY: u32 = h - 1u;
  for (var it: u32 = 0u; it < 14u; it = it + 1u) {
    if (loY >= hiY) { break; }
    let mid = (loY + hiY) >> 1u;
    let c = textureLoad(hdriMarginalTex, vec2<i32>(i32(mid), 0), 0).r;
    if (c <= u1) { loY = mid + 1u; } else { hiY = mid; }
  }
  let iy = loY;

  var loX: u32 = 0u;
  var hiX: u32 = w - 1u;
  for (var it: u32 = 0u; it < 14u; it = it + 1u) {
    if (loX >= hiX) { break; }
    let mid = (loX + hiX) >> 1u;
    let c = textureLoad(hdriCondTex, vec2<i32>(i32(mid), i32(iy)), 0).r;
    if (c <= u2) { loX = mid + 1u; } else { hiX = mid; }
  }
  let ix = loX;

  let curM = textureLoad(hdriMarginalTex, vec2<i32>(i32(iy), 0), 0).r;
  let prevM = select(0.0, textureLoad(hdriMarginalTex, vec2<i32>(i32(iy) - 1, 0), 0).r, iy > 0u);
  let curC = textureLoad(hdriCondTex, vec2<i32>(i32(ix), i32(iy)), 0).r;
  let prevC = select(0.0, textureLoad(hdriCondTex, vec2<i32>(i32(ix) - 1, i32(iy)), 0).r, ix > 0u);
  let dv = clamp((u1 - prevM) / max(curM - prevM, 1e-8), 0.0, 1.0);
  let du = clamp((u2 - prevC) / max(curC - prevC, 1e-8), 0.0, 1.0);

  let cos0 = cos((f32(iy) / f32(h)) * PT_PI);
  let cos1 = cos((f32(iy + 1u) / f32(h)) * PT_PI);
  let cosT = cos0 + dv * (cos1 - cos0);
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  let phi = ((f32(ix) + du) / f32(w)) * PT_TWO_PI;
  let dir = vec3<f32>(sinT * cos(phi), cosT, sinT * sin(phi));
  let pmf = max(0.0, curM - prevM) * max(0.0, curC - prevC);
  let dOmega = (PT_TWO_PI / f32(w)) * max(1e-8, cos0 - cos1);
  let pdf = pmf / dOmega;
  let rad = textureLoad(hdriTex, vec2<i32>(i32(ix), i32(iy)), 0).rgb * ptUni.envParams.x;
  return PtEnvSample(dir, pdf, rad, 0.0);
}

fn pt_sample_cosine_hemisphere(u1: f32, u2: f32) -> vec3<f32> {
  let r = sqrt(max(0.0, u1));
  let phi = PT_TWO_PI * u2;
  return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
}

fn pt_ggx_d(ndh: f32, a2: f32) -> f32 {
  let d = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(PT_PI * d * d, 1e-8);
}

fn pt_smith_g1(ndv: f32, a2: f32) -> f32 {
  return (2.0 * ndv) / max(ndv + sqrt(a2 + (1.0 - a2) * ndv * ndv), 1e-6);
}

fn pt_fresnel_schlick(voh: f32, f0: vec3<f32>) -> vec3<f32> {
  let x = clamp(1.0 - voh, 0.0, 1.0);
  let x2 = x * x;
  return f0 + (vec3<f32>(1.0) - f0) * (x2 * x2 * x);
}

fn pt_sample_ggx_half(u1: f32, u2: f32, alpha: f32) -> vec3<f32> {
  let phi = PT_TWO_PI * u2;
  let cosT = sqrt(max(0.0, (1.0 - u1) / max(1.0 + (alpha * alpha - 1.0) * u1, 1e-6)));
  let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
  return vec3<f32>(sinT * cos(phi), sinT * sin(phi), cosT);
}

fn pt_eval_bsdf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, albedo: vec3<f32>, rough: f32, metallic: f32) -> vec4<f32> {
  let ndl = dot(n, l);
  let ndv = dot(n, v);
  if (ndl <= 1e-5 || ndv <= 1e-5) {
    return vec4<f32>(0.0);
  }
  let h = normalize(v + l);
  let ndh = max(dot(n, h), 1e-5);
  let voh = max(dot(v, h), 1e-5);
  let alpha = max(0.04, rough * rough);
  let a2 = alpha * alpha;
  let f0 = mix(vec3<f32>(0.04), albedo, metallic);
  let F = pt_fresnel_schlick(voh, f0);
  let D = pt_ggx_d(ndh, a2);
  let G = pt_smith_g1(ndv, a2) * pt_smith_g1(ndl, a2);
  let spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-6);
  let diff = (albedo * (1.0 - metallic) * (vec3<f32>(1.0) - F)) / PT_PI;
  let specProb = clamp(mix(0.25, 0.9, metallic), 0.1, 0.95);
  let pdfDiff = ndl / PT_PI;
  let pdfSpec = (D * ndh) / max(4.0 * voh, 1e-6);
  let pdf = mix(pdfDiff, pdfSpec, specProb);
  return vec4<f32>(diff + spec, pdf);
}

fn pt_trace_path(rayOriginIn: vec3<f32>, rayDirIn: vec3<f32>, rng: ptr<function, u32>) -> vec4<f32> {
  var ro = rayOriginIn;
  var rd = normalize(rayDirIn);
  var throughput = vec3<f32>(1.0);
  var radiance = vec3<f32>(0.0);
  var prevBsdfPdf: f32 = 0.0;
  var firstHitDist: f32 = 1e6;
  let maxBounces = max(1u, min(ptUni.sliceParams.w, 8u));
  let instCount = ptUni.sceneCounts.x;
  let rrMinBounce = u32(max(1.0, ptUni.envParams.y));

  for (var bounce: u32 = 0u; bounce < maxBounces; bounce = bounce + 1u) {
    let hit = tlas_trace_scene(ro, rd, 1e30, instCount, false);
    if (hit.hit == 0u) {
      let env = pt_eval_hdri(rd);
      var misW: f32 = 1.0;
      if (bounce > 0u && prevBsdfPdf > 0.0) {
        misW = pt_balance_heuristic(prevBsdfPdf, env.w);
      }
      radiance = radiance + throughput * env.rgb * misW;
      break;
    }

    if (bounce == 0u) {
      firstHitDist = hit.t;
    }

    let i0 = indices[hit.triIndex * 3u];
    let i1 = indices[hit.triIndex * 3u + 1u];
    let i2 = indices[hit.triIndex * 3u + 2u];
    let w0 = 1.0 - hit.u - hit.v;
    let ln = normalize(vertices[i0].normal * w0 + vertices[i1].normal * hit.u + vertices[i2].normal * hit.v);
    let inst = tlasInstances[hit.instanceIndex];
    // World normal via transpose(invMatrix) * ln
    let wnRaw = vec3<f32>(
      inst.invRow0.x * ln.x + inst.invRow1.x * ln.y + inst.invRow2.x * ln.z,
      inst.invRow0.y * ln.x + inst.invRow1.y * ln.y + inst.invRow2.y * ln.z,
      inst.invRow0.z * ln.x + inst.invRow1.z * ln.y + inst.invRow2.z * ln.z
    );
    var n = normalize(wnRaw);
    let frontFace = dot(n, rd) < 0.0;
    if (!frontFace) {
      n = -n;
      if (bounce == 0u) {
        firstHitDist = -hit.t; // Negative distance encodes backface hit for DDGI relocation
      }
    }

    let hitPos = ro + rd * hit.t;
    let surf = cwbvh_eval_hit_surface(hit);
    let albedo = surf.albedo;
    let rough = surf.roughness;
    let metallic = surf.metallic;
    let emissive = surf.emissive;

    radiance = radiance + throughput * emissive;

    let v = -rd;
    let offsetPos = hitPos + n * 1e-3;

    // Next-Event Estimation (NEE) against HDRI importance table + Veach balance-heuristic MIS
    let envS = pt_sample_hdri(pt_pcg(rng), pt_pcg(rng));
    let ndlEnv = dot(n, envS.dir);
    if (ndlEnv > 1e-5 && envS.pdf > 1e-8) {
      let sh = tlas_trace_scene(offsetPos, envS.dir, 1e30, instCount, true);
      if (sh.hit == 0u) {
        let bsdfEval = pt_eval_bsdf(n, v, envS.dir, albedo, rough, metallic);
        if (bsdfEval.w > 1e-8) {
          let misEnv = pt_balance_heuristic(envS.pdf, bsdfEval.w);
          radiance = radiance + throughput * bsdfEval.rgb * envS.radiance * (ndlEnv * misEnv / envS.pdf);
        }
      }
    }

    // BSDF importance sampling (diffuse + GGX lobe mixture)
    let onb = pt_onb(n);
    let specProb = clamp(mix(0.25, 0.9, metallic), 0.1, 0.95);
    let uLobe = pt_pcg(rng);
    var nextDir: vec3<f32>;
    if (uLobe < specProb) {
      let hLocal = pt_sample_ggx_half(pt_pcg(rng), pt_pcg(rng), max(0.04, rough * rough));
      let h = normalize(onb * hLocal);
      nextDir = reflect(-v, h);
    } else {
      let lLocal = pt_sample_cosine_hemisphere(pt_pcg(rng), pt_pcg(rng));
      nextDir = normalize(onb * lLocal);
    }

    let ndl = dot(n, nextDir);
    if (ndl <= 1e-5) { break; }
    let bsdfSample = pt_eval_bsdf(n, v, nextDir, albedo, rough, metallic);
    if (bsdfSample.w <= 1e-8) { break; }
    throughput = throughput * (bsdfSample.rgb * ndl / bsdfSample.w);
    prevBsdfPdf = bsdfSample.w;

    // Russian roulette termination (unbiased)
    if (bounce >= rrMinBounce) {
      let pSurvive = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
      if (pt_pcg(rng) > pSurvive) { break; }
      throughput = throughput / pSurvive;
    }

    ro = offsetPos;
    rd = nextDir;
  }

  let ffClamp = ptUni.envParams.z;
  if (ffClamp > 0.0) {
    let maxC = max(radiance.x, max(radiance.y, radiance.z));
    if (maxC > ffClamp) {
      radiance = radiance * (ffClamp / maxC);
    }
  }
  return vec4<f32>(radiance, firstHitDist);
}
`;

export const PATHTRACE_WGSL = `${PATHTRACE_CORE_WGSL}
@group(1) @binding(3) var accumPrev: texture_2d<f32>;
@group(1) @binding(4) var accumOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_pathtrace_slice(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ptUni.sliceParams.x || gid.y >= ptUni.sliceParams.y) { return; }
  let px = ptUni.frameTile.z + gid.x;
  let py = ptUni.frameTile.w + gid.y;
  if (px >= ptUni.frameTile.x || py >= ptUni.frameTile.y) { return; }

  let sampleIdx = ptUni.sliceParams.z;
  var rng = (px * 1973u + py * 9277u + sampleIdx * 26699u + 911u) | 1u;

  let jx = pt_pcg(&rng);
  let jy = pt_pcg(&rng);
  let uv = vec2<f32>((f32(px) + jx) / f32(ptUni.frameTile.x), (f32(py) + jy) / f32(ptUni.frameTile.y));
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let tanHalfFov = tan(ptUni.camOriginFov.w * 0.5);
  let aspect = ptUni.camRightAspect.w;
  let rd = normalize(
    ptUni.camForwardFar.xyz +
    ptUni.camRightAspect.xyz * (ndc.x * aspect * tanHalfFov) +
    ptUni.camUpNear.xyz * (ndc.y * tanHalfFov)
  );

  let sampleRad = pt_trace_path(ptUni.camOriginFov.xyz, rd, &rng).rgb;
  let prev = textureLoad(accumPrev, vec2<i32>(i32(px), i32(py)), 0).rgb;
  let blend = 1.0 / f32(sampleIdx + 1u);
  let accum = select(mix(prev, sampleRad, blend), sampleRad, sampleIdx == 0u);
  textureStore(accumOut, vec2<i32>(i32(px), i32(py)), vec4<f32>(accum, 1.0));
}
`;

/**
 * Probe-baking compute variant reusing the exact same CWBVH short-stack + MIS core.
 * Storage buffers: 7 (Group 0) + 1 (outRayRadianceDist) = 8 <= 8!
 */
export const PATHTRACE_PROBES_WGSL = `${PATHTRACE_CORE_WGSL}
struct PtProbeUniform {
  originSpacingX: vec4<f32>,
  maxSpacingY: vec4<f32>,
  countsSpacingZ: vec4<f32>,
  rangeParams: vec4<u32>, // x = probeStart, y = probeCount, z = raysPerProbe, w = frameSeed
  listFlags: vec4<u32>,   // x = useScheduledList (0|1), y = useRelocOffsets (0|1), z = 0, w = 0
  rayRotRow0: vec4<f32>,
  rayRotRow1: vec4<f32>,
  rayRotRow2: vec4<f32>,
  scheduledProbes: array<vec4<u32>, 16>,
  probeRelocOffsets: array<vec4<f32>, 64>,
};

@group(1) @binding(3) var<uniform> probeUni: PtProbeUniform;
@group(1) @binding(4) var<storage, read_write> outRayRadianceDist: array<vec4<f32>>;

fn pt_fib_dir(idx: u32, count: u32) -> vec3<f32> {
  let phi = PT_PI * (sqrt(5.0) - 1.0);
  let y = 1.0 - ((f32(idx) + 0.5) / f32(max(1u, count))) * 2.0;
  let r = sqrt(max(0.0, 1.0 - y * y));
  let theta = phi * f32(idx);
  return vec3<f32>(cos(theta) * r, y, sin(theta) * r);
}

fn pt_fib_dir_rot(idx: u32, count: u32, r0: vec3<f32>, r1: vec3<f32>, r2: vec3<f32>) -> vec3<f32> {
  let d = pt_fib_dir(idx, count);
  return normalize(vec3<f32>(dot(r0, d), dot(r1, d), dot(r2, d)));
}

fn pt_scheduled_probe(slot: u32) -> u32 {
  let v = probeUni.scheduledProbes[min(slot >> 2u, 15u)];
  let lane = slot & 3u;
  if (lane == 0u) { return v.x; }
  if (lane == 1u) { return v.y; }
  if (lane == 2u) { return v.z; }
  return v.w;
}

@compute @workgroup_size(64, 1, 1)
fn cs_pathtrace_probes(@builtin(global_invocation_id) gid: vec3<u32>) {
  let raysPerProbe = probeUni.rangeParams.z;
  let totalRays = probeUni.rangeParams.y * raysPerProbe;
  if (gid.x >= totalRays) { return; }

  let slot = gid.x / raysPerProbe;
  let rayIdx = gid.x - slot * raysPerProbe;
  var probeIdx = probeUni.rangeParams.x + slot;
  if (probeUni.listFlags.x != 0u && slot < 64u) {
    probeIdx = pt_scheduled_probe(slot);
  }
  let counts = vec3<u32>(
    u32(probeUni.countsSpacingZ.x),
    u32(probeUni.countsSpacingZ.y),
    u32(probeUni.countsSpacingZ.z)
  );
  let xy = counts.x * counts.y;
  let pz = probeIdx / xy;
  let rem = probeIdx - pz * xy;
  let py = rem / counts.x;
  let px = rem - py * counts.x;
  let spacing = vec3<f32>(probeUni.originSpacingX.w, probeUni.maxSpacingY.w, probeUni.countsSpacingZ.w);
  var relocOff = vec3<f32>(0.0);
  if (probeUni.listFlags.y != 0u && slot < 64u) {
    relocOff = probeUni.probeRelocOffsets[slot].xyz;
  }
  let origin = probeUni.originSpacingX.xyz + vec3<f32>(f32(px), f32(py), f32(pz)) * spacing + relocOff;
  let dir = pt_fib_dir_rot(rayIdx, raysPerProbe, probeUni.rayRotRow0.xyz, probeUni.rayRotRow1.xyz, probeUni.rayRotRow2.xyz);
  var rng = (probeIdx * 1973u + rayIdx * 9277u + probeUni.rangeParams.w * 26699u + 17u) | 1u;
  outRayRadianceDist[gid.x] = pt_trace_path(origin, dir, &rng);
}
`;

// ============================================================================
// CPU Reference MIS Path Tracer (Energy Conservation & MIS Verification)
// ============================================================================

function pcgNext(stateArr) {
  const old = stateArr[0] >>> 0;
  stateArr[0] = (Math.imul(old, 747796405) + 2891336453) >>> 0;
  const shifted = ((old >>> (((old >>> 28) + 4) & 31)) ^ old) >>> 0;
  const word = Math.imul(shifted, 277803737) >>> 0;
  const res = ((word >>> 22) ^ word) >>> 0;
  return res * 2.3283064365386963e-10;
}

function buildOnbCpu(n) {
  const nx = n[0], ny = n[1], nz = n[2];
  const s = nz >= 0 ? 1 : -1;
  const a = -1 / (s + nz);
  const b = nx * ny * a;
  return {
    t: [1 + s * nx * nx * a, s * b, -s * nx],
    b: [b, s + ny * ny * a, -ny],
    n: [nx, ny, nz],
  };
}

function onbToWorld(onb, lx, ly, lz) {
  const x = onb.t[0] * lx + onb.b[0] * ly + onb.n[0] * lz;
  const y = onb.t[1] * lx + onb.b[1] * ly + onb.n[1] * lz;
  const z = onb.t[2] * lx + onb.b[2] * ly + onb.n[2] * lz;
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
}

/**
 * CPU reference path tracer implementing Veach balance-heuristic MIS + HDRI importance sampling +
 * cosine-weighted Lambertian / GGX BSDF + Russian roulette.
 * `sceneOrTracer` can be a `sceneToBuffers()` packed scene OR a custom `intersectFn(origin, dir, tMax, anyHit)`.
 */
export function traceRayMisCpu(sceneOrTracer, hdriTable, origin, dir, opts = {}) {
  const maxBounces = Math.max(1, opts.maxBounces ?? 4);
  const rrMinBounce = Math.max(1, opts.rrMinBounce ?? 2);
  const envIntensity = opts.envIntensity ?? 1.0;
  const rng = new Uint32Array([(opts.seed ?? 1337) >>> 0 || 1]);

  const intersect = typeof sceneOrTracer === 'function'
    ? sceneOrTracer
    : (ro, rd, tMax, anyHit) => traceSceneRayCpu(sceneOrTracer, ro, rd, tMax, anyHit);

  let ro = [origin[0], origin[1], origin[2]];
  const dl = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  let rd = [dir[0] / dl, dir[1] / dl, dir[2] / dl];

  let tpR = 1, tpG = 1, tpB = 1;
  let radR = 0, radG = 0, radB = 0;
  let prevBsdfPdf = 0;
  let bouncesTaken = 0;
  let neeHits = 0;
  let rrTerminated = false;

  for (let bounce = 0; bounce < maxBounces; bounce++) {
    const hit = intersect(ro, rd, 1e30, false);
    if (!hit || !hit.hit) {
      if (hdriTable) {
        const env = evaluateHdriPdfCpu(hdriTable, rd);
        const misW = bounce > 0 && prevBsdfPdf > 0 ? balanceHeuristic(prevBsdfPdf, env.pdf) : 1.0;
        radR += tpR * env.radiance[0] * envIntensity * misW;
        radG += tpG * env.radiance[1] * envIntensity * misW;
        radB += tpB * env.radiance[2] * envIntensity * misW;
      }
      break;
    }

    bouncesTaken++;
    let nx = hit.normal[0], ny = hit.normal[1], nz = hit.normal[2];
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    if (nx * rd[0] + ny * rd[1] + nz * rd[2] > 0) {
      nx = -nx; ny = -ny; nz = -nz;
    }

    const mat = hit.material
      ?? (sceneOrTracer?.materialList?.[hit.materialId])
      ?? { color: [0.8, 0.8, 0.8], roughness: 1.0, metallic: 0.0, emissive: [0, 0, 0], emissiveIntensity: 0 };
    const albedo = hit.albedo ?? mat.color ?? [0.8, 0.8, 0.8];
    const emissive = hit.emissive ?? (mat.emissive
      ? [mat.emissive[0] * (mat.emissiveIntensity ?? 0), mat.emissive[1] * (mat.emissiveIntensity ?? 0), mat.emissive[2] * (mat.emissiveIntensity ?? 0)]
      : [0, 0, 0]);

    radR += tpR * emissive[0];
    radG += tpG * emissive[1];
    radB += tpB * emissive[2];

    const hitPos = hit.pos ?? [ro[0] + rd[0] * hit.t, ro[1] + rd[1] * hit.t, ro[2] + rd[2] * hit.t];
    const offsetPos = [hitPos[0] + nx * 1e-3, hitPos[1] + ny * 1e-3, hitPos[2] + nz * 1e-3];

    // NEE against HDRI importance table with Veach balance-heuristic MIS
    if (hdriTable) {
      const envS = sampleHdriImportanceCpu(hdriTable, pcgNext(rng), pcgNext(rng));
      const ndl = nx * envS.dir[0] + ny * envS.dir[1] + nz * envS.dir[2];
      if (ndl > 1e-6 && envS.pdf > 1e-12) {
        const sh = intersect(offsetPos, envS.dir, 1e30, true);
        if (!sh || !sh.hit) {
          neeHits++;
          const bsdfPdf = ndl * INV_PI;
          const misEnv = balanceHeuristic(envS.pdf, bsdfPdf);
          // Lambertian f = albedo / PI; f * ndl / pdfEnv = albedo * (ndl / PI) / pdfEnv
          const factor = (ndl * INV_PI * misEnv) / envS.pdf;
          radR += tpR * albedo[0] * envS.radiance[0] * envIntensity * factor;
          radG += tpG * albedo[1] * envS.radiance[1] * envIntensity * factor;
          radB += tpB * albedo[2] * envS.radiance[2] * envIntensity * factor;
        }
      }
    }

    // Cosine-weighted hemisphere BSDF sample
    const u1 = pcgNext(rng);
    const u2 = pcgNext(rng);
    const r = Math.sqrt(Math.max(0, u1));
    const phi = TWO_PI * u2;
    const onb = buildOnbCpu([nx, ny, nz]);
    const nextDir = onbToWorld(onb, r * Math.cos(phi), r * Math.sin(phi), Math.sqrt(Math.max(0, 1 - u1)));
    const ndl = nx * nextDir[0] + ny * nextDir[1] + nz * nextDir[2];
    if (ndl <= 1e-6) break;

    // For cosine-weighted Lambertian: (albedo/PI) * ndl / (ndl/PI) = albedo
    tpR *= albedo[0];
    tpG *= albedo[1];
    tpB *= albedo[2];
    prevBsdfPdf = ndl * INV_PI;

    // Russian roulette
    if (bounce >= rrMinBounce) {
      const pSurvive = Math.max(0.05, Math.min(0.95, Math.max(tpR, tpG, tpB)));
      if (pcgNext(rng) > pSurvive) {
        rrTerminated = true;
        break;
      }
      const invP = 1 / pSurvive;
      tpR *= invP; tpG *= invP; tpB *= invP;
    }

    ro = offsetPos;
    rd = nextDir;
  }

  return {
    radiance: [radR, radG, radB],
    bouncesTaken,
    neeHits,
    rrTerminated,
  };
}

// ============================================================================
// BoundedPathTracer Class (Bounded Tile-Slice Still Renderer + Probe Baker)
// ============================================================================

export class BoundedPathTracer {
  constructor(device, opts = {}) {
    this.device = device ?? null;
    this.disposed = false;
    this.width = Math.max(1, (opts.width ?? 320) | 0);
    this.height = Math.max(1, (opts.height ?? 180) | 0);
    this.tileSize = Math.max(16, (opts.tileSize ?? 64) | 0);
    this.tilesPerFrame = Math.max(1, (opts.tilesPerFrame ?? 4) | 0);
    this.maxBounces = Math.max(1, Math.min(8, (opts.maxBounces ?? 4) | 0));
    this.rrMinBounce = Math.max(1, (opts.rrMinBounce ?? 2) | 0);
    this.fireflyClamp = opts.fireflyClamp ?? 25.0;
    this.envIntensity = opts.envIntensity ?? 1.0;

    this.sampleIndex = 0;
    this.tileCursor = 0;
    this.ping = 0;
    this.packedScene = null;
    this.hdriTable = null;
    this.materialTextures = null;

    this.uniformBuf = null;
    this.probeUniformBuf = null;
    this._sliceUniformSlot = 0;
    this._probeUniformSlot = 0;
    this.sceneBgl = this.stillBgl = this.probeBgl = null;
    this.stillPipe = this.probePipe = null;
    this.accumTex = null;
    this.hdriTex = this.hdriMarginalTex = this.hdriCondTex = null;
    this._dummyAlbedoTex = null;
    this._dummyAlbedoView = null;
    this._dummyAlbedoSamp = null;

    if (this.device) {
      this.initGpu(this.device);
    }
  }

  initGpu(device) {
    this.device = device;
    const C = GPUShaderStage.COMPUTE;
    const B = GPUBufferUsage;

    this.sceneBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: C, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.stillBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 1, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 2, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 3, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 4, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } },
        { binding: 5, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 6, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 7, visibility: C, sampler: { type: 'filtering' } },
      ],
    });
    this.probeBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 1, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 2, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 3, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 4, visibility: C, buffer: { type: 'storage' } },
        { binding: 5, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 6, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 7, visibility: C, sampler: { type: 'filtering' } },
      ],
    });

    this._dummyAlbedoTex = device.createTexture({
      label: 'pt-dummy-albedo-array',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: this._dummyAlbedoTex }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
    this._dummyAlbedoView = this._dummyAlbedoTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 1 });
    this._dummyAlbedoSamp = device.createSampler?.({
      label: 'pt-dummy-albedo-samp',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    }) ?? null;

    this.stillPipe = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.sceneBgl, this.stillBgl] }),
      compute: { module: device.createShaderModule({ code: PATHTRACE_WGSL }), entryPoint: 'cs_pathtrace_slice' },
    });
    this.probePipe = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.sceneBgl, this.probeBgl] }),
      compute: { module: device.createShaderModule({ code: PATHTRACE_PROBES_WGSL }), entryPoint: 'cs_pathtrace_probes' },
    });

    this.uniformBuf = device.createBuffer({ size: PT_MAX_SLICE_SLOTS * PT_UNIFORM_STRIDE, usage: B.UNIFORM | B.COPY_DST });
    this.probeUniformBuf = device.createBuffer({ size: PT_MAX_PROBE_SLOTS * PT_PROBE_UNIFORM_STRIDE, usage: B.UNIFORM | B.COPY_DST });
    this._sliceUniformSlot = 0;
    this._probeUniformSlot = 0;
    this.allocateAccumTargets(this.width, this.height);

    // Default 2x2 neutral studio HDRI until user provides one
    const defaultHdri = new Float32Array(2 * 2 * 4);
    for (let i = 0; i < 4; i++) {
      defaultHdri[i * 4] = 0.8; defaultHdri[i * 4 + 1] = 0.85; defaultHdri[i * 4 + 2] = 0.95; defaultHdri[i * 4 + 3] = 1.0;
    }
    this.setHdri(defaultHdri, 2, 2);
    const rq = typeof globalThis !== 'undefined' ? globalThis.gelatinNative?.rayQuery : null;
    this.hwRayQuery = Boolean(rq?.supported && rq?.wgsl?.pathtrace);
    this._hwStillPipe = null;
    this._hwSceneBgl = null;
    this._hwStillBgl = null;
  }

  /** Lazily compile the native hardware `enable wgpu_ray_query;` path tracer when running under `gelatin-native`. */
  getHwPathTracePipeline() {
    if (this._hwStillPipe) return { pipeline: this._hwStillPipe, sceneBgl: this._hwSceneBgl, stillBgl: this._hwStillBgl };
    const rq = typeof globalThis !== 'undefined' ? globalThis.gelatinNative?.rayQuery : null;
    if (!this.device || !rq?.supported || !rq?.wgsl?.pathtrace) return null;
    const C = GPUShaderStage.COMPUTE;
    this._hwSceneBgl = this.device.createBindGroupLayout({
      label: 'pt-hw-rt-scene-bgl',
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: C, accelerationStructure: {} },
      ],
    });
    this._hwStillBgl = this.device.createBindGroupLayout({
      label: 'pt-hw-rt-still-bgl',
      entries: [
        { binding: 0, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
        { binding: 1, visibility: C, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: C, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } },
      ],
    });
    const mod = this.device.createShaderModule({ label: 'pt-hw-rt-wgsl', code: rq.wgsl.pathtrace });
    this._hwStillPipe = this.device.createComputePipeline({
      label: 'pt-hw-rt-pipe',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this._hwSceneBgl, this._hwStillBgl] }),
      compute: { module: mod, entryPoint: 'cs_rt_pathtrace' },
    });
    return { pipeline: this._hwStillPipe, sceneBgl: this._hwSceneBgl, stillBgl: this._hwStillBgl };
  }

  allocateAccumTargets(width, height) {
    this.width = Math.max(1, width | 0);
    this.height = Math.max(1, height | 0);
    if (this.accumTex) {
      for (const t of this.accumTex) {
        try { t?.destroy(); } catch { /* freed on resize */ }
      }
    }
    if (!this.device) return;
    const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    this.accumTex = [
      this.device.createTexture({ size: [this.width, this.height, 1], format: 'rgba16float', usage }),
      this.device.createTexture({ size: [this.width, this.height, 1], format: 'rgba16float', usage }),
    ];
    this.reset();
  }

  resize(width, height) {
    if ((width | 0) === this.width && (height | 0) === this.height) return;
    this.allocateAccumTargets(width, height);
  }

  setScene(packedScene) {
    this.packedScene = packedScene;
    if (this.device && packedScene && !packedScene.gpu) {
      packedScene.uploadToGpu(this.device);
    }
    this.reset();
  }

  /** Bind external MaterialTextures albedo views (`{ albedoView, extAlbedoView, sampler }`) from a live renderer. */
  setMaterialTextures(matTex) {
    this.materialTextures = matTex ?? null;
  }

  _resolveMatTexBindings(gpu, overrideTex = null) {
    const src = overrideTex ?? this.materialTextures;
    const albedoView = src?.albedoView ?? gpu?.albedoView ?? this._dummyAlbedoView;
    const extAlbedoView = src?.extAlbedoView ?? gpu?.extAlbedoView ?? albedoView ?? this._dummyAlbedoView;
    const sampler = src?.sampler ?? gpu?.texSampler ?? this._dummyAlbedoSamp;
    return { albedoView, extAlbedoView, sampler };
  }

  setHdri(rgba32f, width, height) {
    const table = buildHdriImportanceTable(rgba32f, width, height);
    this.hdriTable = table;
    if (this.device) {
      for (const t of [this.hdriTex, this.hdriMarginalTex, this.hdriCondTex]) {
        try { t?.destroy(); } catch { /* replaced by new HDRI */ }
      }
      const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
      this.hdriTex = this.device.createTexture({ size: [table.width, table.height, 1], format: 'rgba32float', usage });
      this.hdriMarginalTex = this.device.createTexture({ size: [table.height, 1, 1], format: 'r32float', usage });
      this.hdriCondTex = this.device.createTexture({ size: [table.width, table.height, 1], format: 'r32float', usage });
      this.device.queue.writeTexture({ texture: this.hdriTex }, table.rgba, { bytesPerRow: table.width * 16 }, [table.width, table.height, 1]);
      this.device.queue.writeTexture({ texture: this.hdriMarginalTex }, table.marginalCdf, { bytesPerRow: table.height * 4 }, [table.height, 1, 1]);
      this.device.queue.writeTexture({ texture: this.hdriCondTex }, table.conditionalCdf, { bytesPerRow: table.width * 4 }, [table.width, table.height, 1]);
    }
    this.reset();
    return table;
  }

  reset() {
    this.sampleIndex = 0;
    this.tileCursor = 0;
    this.ping = 0;
  }

  getTileGrid() {
    const cols = Math.max(1, Math.ceil(this.width / this.tileSize));
    const rows = Math.max(1, Math.ceil(this.height / this.tileSize));
    return { cols, rows, totalTiles: cols * rows };
  }

  /** Compute the next bounded tile slice batch (contiguous row strip, <= tilesPerFrame). */
  nextTileBatch() {
    const { cols, totalTiles } = this.getTileGrid();
    const startRow = (this.tileCursor / cols) | 0;
    const rowEnd = (startRow + 1) * cols;
    const count = Math.min(this.tilesPerFrame, rowEnd - this.tileCursor, totalTiles - this.tileCursor);
    const tiles = [];
    for (let i = 0; i < count; i++) {
      const idx = this.tileCursor + i;
      const ty = (idx / cols) | 0;
      const tx = idx - ty * cols;
      const x = tx * this.tileSize;
      const y = ty * this.tileSize;
      tiles.push({
        index: idx,
        x,
        y,
        w: Math.min(this.tileSize, this.width - x),
        h: Math.min(this.tileSize, this.height - y),
      });
    }
    const sampleForBatch = this.sampleIndex;
    this.tileCursor += count;
    let completedSample = false;
    if (this.tileCursor >= totalTiles) {
      this.tileCursor = 0;
      this.sampleIndex++;
      completedSample = true;
    }
    return { tiles, sampleIndex: sampleForBatch, completedSample, totalTiles };
  }

  packUniforms(camera, tile, sampleIndex) {
    const ab = new ArrayBuffer(PT_UNIFORM_BYTES);
    const f32 = new Float32Array(ab);
    const u32 = new Uint32Array(ab);
    const eye = camera?.eye ?? [0, 1.5, 4];
    const target = camera?.target ?? [0, 0, 0];
    const upIn = camera?.up ?? [0, 1, 0];
    const fov = camera?.fov ?? 0.84;

    let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;
    let rx = fy * upIn[2] - fz * upIn[1];
    let ry = fz * upIn[0] - fx * upIn[2];
    let rz = fx * upIn[1] - fy * upIn[0];
    const rl = Math.hypot(rx, ry, rz) || 1;
    rx /= rl; ry /= rl; rz /= rl;
    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    f32[0] = eye[0]; f32[1] = eye[1]; f32[2] = eye[2]; f32[3] = fov;
    f32[4] = rx; f32[5] = ry; f32[6] = rz; f32[7] = this.width / Math.max(1, this.height);
    f32[8] = ux; f32[9] = uy; f32[10] = uz; f32[11] = camera?.near ?? 0.05;
    f32[12] = fx; f32[13] = fy; f32[14] = fz; f32[15] = camera?.far ?? 1000;
    u32[16] = this.width >>> 0;
    u32[17] = this.height >>> 0;
    u32[18] = tile.x >>> 0;
    u32[19] = tile.y >>> 0;
    u32[20] = tile.w >>> 0;
    u32[21] = tile.h >>> 0;
    u32[22] = sampleIndex >>> 0;
    u32[23] = this.maxBounces >>> 0;
    u32[24] = (this.packedScene?.instanceCount ?? 0) >>> 0;
    u32[25] = (this.hdriTable?.width ?? 1) >>> 0;
    u32[26] = (this.hdriTable?.height ?? 1) >>> 0;
    u32[27] = 0;
    f32[28] = this.envIntensity;
    f32[29] = this.rrMinBounce;
    f32[30] = this.fireflyClamp;
    f32[31] = this.hdriTable?.totalWeight ?? 1.0;
    return ab;
  }

  /** Dispatch one bounded tile slice batch into `encoder` for progressive `pathTrace: true` stills. */
  renderSlice(encoder, camera, opts = {}) {
    if (!this.device || !this.packedScene) return { dispatchedTiles: 0, sampleIndex: this.sampleIndex, completedSample: false };
    const gpu = this.packedScene.gpu ?? this.packedScene.uploadToGpu(this.device);
    const tlasBuf = opts.tlasNodesBuffer ?? gpu.tlasNodesBuffer;
    const batch = this.nextTileBatch();

    const sceneBg = this.device.createBindGroup({
      layout: this.sceneBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: PT_UNIFORM_BYTES } },
        { binding: 1, resource: { buffer: gpu.vertexBuffer } },
        { binding: 2, resource: { buffer: gpu.indexBuffer } },
        { binding: 3, resource: { buffer: gpu.materialBuffer } },
        { binding: 4, resource: { buffer: gpu.blasNodesBuffer } },
        { binding: 5, resource: { buffer: gpu.blasTriIndicesBuffer } },
        { binding: 6, resource: { buffer: tlasBuf } },
        { binding: 7, resource: { buffer: gpu.instancesBuffer } },
      ],
    });

    const srcIdx = this.ping;
    const dstIdx = 1 - this.ping;
    encoder.copyTextureToTexture(
      { texture: this.accumTex[srcIdx] },
      { texture: this.accumTex[dstIdx] },
      [this.width, this.height, 1],
    );

    const matTex = this._resolveMatTexBindings(gpu, opts.materialTextures);
    const stillBg = this.device.createBindGroup({
      layout: this.stillBgl,
      entries: [
        { binding: 0, resource: this.hdriTex.createView() },
        { binding: 1, resource: this.hdriMarginalTex.createView() },
        { binding: 2, resource: this.hdriCondTex.createView() },
        { binding: 3, resource: this.accumTex[srcIdx].createView() },
        { binding: 4, resource: this.accumTex[dstIdx].createView() },
        { binding: 5, resource: matTex.albedoView },
        { binding: 6, resource: matTex.extAlbedoView },
        { binding: 7, resource: matTex.sampler },
      ],
    });

    // Per-slice 256 B dynamic uniform slot prevents queue.writeBuffer overwrite races inside a shared encoder (`28.09`)!
    const first = batch.tiles[0];
    const last = batch.tiles[batch.tiles.length - 1];
    const rect = first && last && first.y === last.y
      ? { x: first.x, y: first.y, w: (last.x + last.w) - first.x, h: first.h }
      : first ?? { x: 0, y: 0, w: this.width, h: this.height };
    const sliceOffset = (this._sliceUniformSlot++ % PT_MAX_SLICE_SLOTS) * PT_UNIFORM_STRIDE;
    this.device.queue.writeBuffer(this.uniformBuf, sliceOffset, this.packUniforms(camera, rect, batch.sampleIndex));

    const pass = encoder.beginComputePass();
    pass.setPipeline(this.stillPipe);
    pass.setBindGroup(0, sceneBg, [sliceOffset]);
    pass.setBindGroup(1, stillBg);
    pass.dispatchWorkgroups(Math.ceil(rect.w / 8), Math.ceil(rect.h / 8), 1);
    pass.end();

    this.ping = dstIdx;
    return { dispatchedTiles: batch.tiles.length, sampleIndex: batch.sampleIndex, completedSample: batch.completedSample, rect, uniformOffset: sliceOffset };
  }

  /** Dispatch probe-ray tracing into `outRayRadianceDistBuffer` for DDGI probe / lightmap baking.
   *  Supports scheduled `updateProbeList` (`opts.probeIndices`), relocated probe origins (`ddgiGrid.probeStates`),
   *  and shared SO(3) Fibonacci ray rotation (`opts.rayRotation`) for 1:1 trace/blend parity.
   */
  bakeProbes(encoder, ddgiGrid, outRayRadianceDistBuffer, opts = {}) {
    if (!this.device || !this.packedScene || !ddgiGrid) return { tracedRays: 0, rayRotation: null };
    const gpu = this.packedScene.gpu ?? this.packedScene.uploadToGpu(this.device);
    const tlasBuf = opts.tlasNodesBuffer ?? gpu.tlasNodesBuffer;
    const probeIndices = opts.probeIndices ?? null;
    const useScheduledList = Boolean(probeIndices && probeIndices.length > 0 && probeIndices.length <= 64);
    const probeStart = (opts.probeStart ?? 0) | 0;
    const probeCount = useScheduledList
      ? probeIndices.length
      : Math.max(0, (opts.probeCount ?? ddgiGrid.probeCount) | 0);
    const raysPerProbe = Math.max(1, (opts.raysPerProbe ?? ddgiGrid.raysPerProbe) | 0);
    const totalRays = probeCount * raysPerProbe;
    if (totalRays <= 0) return { tracedRays: 0, rayRotation: null };

    const rot = opts.rayRotation ?? { row0: [1, 0, 0], row1: [0, 1, 0], row2: [0, 0, 1] };
    const useReloc = opts.useRelocation !== false && Boolean(ddgiGrid.probeStates) && probeCount <= 64;

    const uniformOffset = (this._sliceUniformSlot++ % PT_MAX_SLICE_SLOTS) * PT_UNIFORM_STRIDE;
    const probeOffset = (this._probeUniformSlot++ % PT_MAX_PROBE_SLOTS) * PT_PROBE_UNIFORM_STRIDE;
    this.device.queue.writeBuffer(this.uniformBuf, uniformOffset, this.packUniforms(null, { x: 0, y: 0, w: 1, h: 1 }, opts.frameSeed ?? 0));
    const pAb = new ArrayBuffer(PT_PROBE_UNIFORM_BYTES);
    const pF = new Float32Array(pAb);
    const pU = new Uint32Array(pAb);
    pF[0] = ddgiGrid.min[0]; pF[1] = ddgiGrid.min[1]; pF[2] = ddgiGrid.min[2]; pF[3] = ddgiGrid.spacing[0];
    pF[4] = ddgiGrid.max[0]; pF[5] = ddgiGrid.max[1]; pF[6] = ddgiGrid.max[2]; pF[7] = ddgiGrid.spacing[1];
    pF[8] = ddgiGrid.counts[0]; pF[9] = ddgiGrid.counts[1]; pF[10] = ddgiGrid.counts[2]; pF[11] = ddgiGrid.spacing[2];
    pU[12] = probeStart >>> 0;
    pU[13] = probeCount >>> 0;
    pU[14] = raysPerProbe >>> 0;
    pU[15] = (opts.frameSeed ?? 0) >>> 0;
    pU[16] = useScheduledList ? 1 : 0;
    pU[17] = useReloc ? 1 : 0;
    pF[20] = rot.row0[0]; pF[21] = rot.row0[1]; pF[22] = rot.row0[2];
    pF[24] = rot.row1[0]; pF[25] = rot.row1[1]; pF[26] = rot.row1[2];
    pF[28] = rot.row2[0]; pF[29] = rot.row2[1]; pF[30] = rot.row2[2];
    const relocSlots = Math.min(probeCount, 64);
    for (let s = 0; s < relocSlots; s++) {
      const pIdx = useScheduledList ? (probeIndices[s] >>> 0) : ((probeStart + s) >>> 0);
      if (useScheduledList) pU[32 + s] = pIdx;
      if (useReloc) {
        const ro = pIdx * 4;
        const dst = 96 + s * 4;
        pF[dst] = ddgiGrid.probeStates[ro] ?? 0;
        pF[dst + 1] = ddgiGrid.probeStates[ro + 1] ?? 0;
        pF[dst + 2] = ddgiGrid.probeStates[ro + 2] ?? 0;
        pF[dst + 3] = ddgiGrid.probeStates[ro + 3] ?? 0;
      }
    }
    this.device.queue.writeBuffer(this.probeUniformBuf, probeOffset, pAb);

    const sceneBg = this.device.createBindGroup({
      layout: this.sceneBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: PT_UNIFORM_BYTES } },
        { binding: 1, resource: { buffer: gpu.vertexBuffer } },
        { binding: 2, resource: { buffer: gpu.indexBuffer } },
        { binding: 3, resource: { buffer: gpu.materialBuffer } },
        { binding: 4, resource: { buffer: gpu.blasNodesBuffer } },
        { binding: 5, resource: { buffer: gpu.blasTriIndicesBuffer } },
        { binding: 6, resource: { buffer: tlasBuf } },
        { binding: 7, resource: { buffer: gpu.instancesBuffer } },
      ],
    });
    const matTex = this._resolveMatTexBindings(gpu, opts.materialTextures);
    const probeBg = this.device.createBindGroup({
      layout: this.probeBgl,
      entries: [
        { binding: 0, resource: this.hdriTex.createView() },
        { binding: 1, resource: this.hdriMarginalTex.createView() },
        { binding: 2, resource: this.hdriCondTex.createView() },
        { binding: 3, resource: { buffer: this.probeUniformBuf, offset: 0, size: PT_PROBE_UNIFORM_BYTES } },
        { binding: 4, resource: { buffer: outRayRadianceDistBuffer } },
        { binding: 5, resource: matTex.albedoView },
        { binding: 6, resource: matTex.extAlbedoView },
        { binding: 7, resource: matTex.sampler },
      ],
    });

    const pass = encoder.beginComputePass();
    pass.setPipeline(this.probePipe);
    pass.setBindGroup(0, sceneBg, [uniformOffset]);
    pass.setBindGroup(1, probeBg, [probeOffset]);
    pass.dispatchWorkgroups(Math.ceil(totalRays / 64), 1, 1);
    pass.end();
    return { tracedRays: totalRays, rayRotation: rot, usedScheduledList: useScheduledList, usedRelocation: useReloc, uniformOffset, probeUniformOffset: probeOffset };
  }

  getAccumTexture() {
    return this.accumTex ? this.accumTex[this.ping] : null;
  }

  getProgress() {
    const { totalTiles } = this.getTileGrid();
    return {
      sampleIndex: this.sampleIndex,
      tileCursor: this.tileCursor,
      totalTiles,
      sliceProgress: this.tileCursor / totalTiles,
    };
  }

  destroy() {
    if (this.disposed) return;
    this.disposed = true;
    const all = [
      this.uniformBuf,
      this.probeUniformBuf,
      ...(this.accumTex ?? []),
      this.hdriTex,
      this.hdriMarginalTex,
      this.hdriCondTex,
      this._dummyAlbedoTex,
    ];
    for (const r of all) {
      try { r?.destroy(); } catch { /* already freed with device */ }
    }
    this._dummyAlbedoTex = null;
    this._dummyAlbedoView = null;
    this._dummyAlbedoSamp = null;
  }
}
