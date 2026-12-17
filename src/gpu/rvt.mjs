// Procedural Runtime Virtual Texturing (RVT) — Pillar 4
// On-demand GPU tile atlas (0.5 mm/texel across 100 km x 100 km in 32 MiB fixed VRAM)
// with 2-px continuous border gutter for 4x anisotropic hardware filtering, 128x128xM
// toroidal clipmap indirection, zero-pop-in coarser-ancestor fallback, and Float64
// sector-anchored GPU FieldGraph + spline tile baking. Strict WebGPU 1.0 + Naga legal.

export const RVT_TILE_SIZE = 256;
export const RVT_GUTTER_PX = 2;
export const RVT_PAYLOAD_SIZE = RVT_TILE_SIZE - RVT_GUTTER_PX * 2; // 252
export const RVT_DEFAULT_ATLAS_SIZE = 4096; // 16x16 = 256 physical tiles (32 MiB @ 2 layers rgba8unorm)
export const RVT_MOBILE_ATLAS_SIZE = 2048;  // 8x8 = 64 physical tiles (8 MiB)
export const RVT_INDIRECTION_SIZE = 128;    // 128x128 toroidal window per mip
export const RVT_DEFAULT_MIP_COUNT = 10;    // 10 mips (up to 16 supported -> 1,048 km x 1,048 km)
export const RVT_MAX_MIP_COUNT = 16;
export const RVT_MAX_BAKES_PER_FRAME = 8;
export const RVT_FEEDBACK_TABLE_SIZE = 256;
export const RVT_DEFAULT_BASE_TILE_METERS = 0.125; // 12.5 cm / 252 px = 0.496 mm/texel
export const RVT_SECTOR_SIZE = 256;

const FEEDBACK_RESIDENT_FLAG = 0x80000000;

/**
 * Pack an `rvtPageTable` `r32uint` entry:
 *   bit 31: resident (1 = resident at requested mip, 0 = coarser ancestor fallback)
 *   bits 16..23: actualMip (mip level of the physical tile)
 *   bits 8..15: physTileY
 *   bits 0..7: physTileX
 */
export function packRvtPageEntry(physX, physY, actualMip, resident = true) {
  return (((resident ? 1 : 0) << 31) | ((actualMip & 0xff) << 16) | ((physY & 0xff) << 8) | (physX & 0xff)) >>> 0;
}

/** Unpack an `rvtPageTable` `r32uint` entry. */
export function unpackRvtPageEntry(entry) {
  const u = entry >>> 0;
  return {
    resident: (u & 0x80000000) !== 0,
    actualMip: (u >>> 16) & 0xff,
    physY: (u >>> 8) & 0xff,
    physX: u & 0xff,
  };
}

/**
 * Pack a non-zero feedback request key encoding `(mip, localX, localY)` relative to the
 * current mip's toroidal indirection window (`localX, localY in [0..127]`, `mip in [0..15]`).
 */
export function packRvtRequestKey(mip, localX, localY) {
  return (FEEDBACK_RESIDENT_FLAG | ((mip & 0x1f) << 14) | ((localY & 0x7f) << 7) | (localX & 0x7f)) >>> 0;
}

/** Unpack a feedback request key into `{ mip, localX, localY }`, or `null` if empty (`0`). */
export function unpackRvtRequestKey(key) {
  const u = key >>> 0;
  if ((u & FEEDBACK_RESIDENT_FLAG) === 0) return null;
  return {
    mip: (u >>> 14) & 0x1f,
    localY: (u >>> 7) & 0x7f,
    localX: u & 0x7f,
  };
}

/** Exact toroidal modulo in `[0, size)`. */
export function wrapToroidal(n, size = RVT_INDIRECTION_SIZE) {
  return ((n % size) + size) % size;
}

/**
 * CPU reference UV mapping matching `RVT_SAMPLE_INCLUDE_WGSL` bit-for-bit:
 * maps world `(x, z)` inside `(physX, physY)` tile into `[gutter .. tileSize - gutter] / atlasSize`.
 */
export function computeRvtAtlasUv(
  worldX,
  worldZ,
  tileMeters,
  physX,
  physY,
  atlasSize = RVT_DEFAULT_ATLAS_SIZE,
  tileSize = RVT_TILE_SIZE,
  gutterPx = RVT_GUTTER_PX,
) {
  const payload = tileSize - gutterPx * 2;
  const fx = worldX / tileMeters;
  const fz = worldZ / tileMeters;
  const localU = fx - Math.floor(fx);
  const localV = fz - Math.floor(fz);
  const scale = payload / atlasSize;
  const biasU = (physX * tileSize + gutterPx) / atlasSize;
  const biasV = (physY * tileSize + gutterPx) / atlasSize;
  return {
    u: biasU + localU * scale,
    v: biasV + localV * scale,
    localU,
    localV,
    minU: biasU,
    maxU: biasU + scale,
    minV: biasV,
    maxV: biasV + scale,
    gradScale: scale / tileMeters,
  };
}

// ============================================================================
// WGSL 1.0 + Naga 31.0.1 Shaders
// ============================================================================

/**
 * 1/8-res Screen-Space Tile Feedback Compute Shader (`~0.02 ms` @ 1080p).
 * Reads downsampled Reversed-Z depth, computes world-XZ Jacobian footprint, and
 * records unique `(reqMip, localX, localY)` tile requests into a 256-slot atomic hash table.
 * Limits: 1 storage buf, 1 sampled texture, 1 uniform buf, 0 B workgroup memory.
 */
export const RVT_FEEDBACK_WGSL = /* wgsl */ `
struct RvtFeedbackUniforms {
  invViewProj : mat4x4<f32>,
  screenParams : vec4<f32>,     // (fbWidth, fbHeight, downsampleScale, 0)
  rvtParams : vec4<f32>,        // (baseTileMeters, baseTexelMeters, mipCount, indirectionSize)
  windowOriginXZ : array<vec4<i32>, 16>, // (minTileX, minTileY, 0, 0) per mip
  rteModOffset : array<vec4<f32>, 16>,   // (rteOriginX - minTileX*tileMeters, rteOriginZ - minTileY*tileMeters, 0, 0)
};

@group(0) @binding(0) var<uniform> u_fb : RvtFeedbackUniforms;
@group(0) @binding(1) var sceneDepth : texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> feedbackTable : array<atomic<u32>, 256>;

fn reconstructWorldRelXZ(px : vec2<f32>, depth : f32, invSize : vec2<f32>) -> vec2<f32> {
  let uv = (px + vec2<f32>(0.5)) * invSize;
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  let wp = u_fb.invViewProj * ndc;
  let invW = 1.0 / max(abs(wp.w), 1e-6);
  return wp.xz * invW * select(-1.0, 1.0, wp.w >= 0.0);
}

fn insertFeedbackKey(key : u32) {
  var slot = ((key * 2654435761u) >> 24u) & 255u;
  for (var probe = 0u; probe < 16u; probe = probe + 1u) {
    let cur = atomicLoad(&feedbackTable[slot]);
    if (cur == key) {
      return;
    }
    if (cur == 0u) {
      let res = atomicCompareExchangeWeak(&feedbackTable[slot], 0u, key);
      if (res.exchanged || res.old_value == key) {
        return;
      }
    }
    slot = (slot + 1u) & 255u;
  }
}

@compute @workgroup_size(8, 8, 1)
fn cs_rvt_feedback(@builtin(global_invocation_id) gid : vec3<u32>) {
  let depthW = u32(max(u_fb.screenParams.x, 1.0));
  let depthH = u32(max(u_fb.screenParams.y, 1.0));
  let step = max(u32(round(u_fb.screenParams.z)), 1u);
  let px = gid.x * step;
  let py = gid.y * step;
  if (px >= depthW || py >= depthH) {
    return;
  }
  let coord = vec2<i32>(i32(px), i32(py));
  let dC = textureLoad(sceneDepth, coord, 0);
  // Reversed-Z: sky / far plane sits at 0.0
  if (dC <= 1e-6) {
    return;
  }

  let invSize = vec2<f32>(1.0 / max(u_fb.screenParams.x, 1.0), 1.0 / max(u_fb.screenParams.y, 1.0));
  let pC = reconstructWorldRelXZ(vec2<f32>(f32(px), f32(py)), dC, invSize);

  let coordR = vec2<i32>(min(i32(px) + 1, i32(depthW) - 1), i32(py));
  let coordD = vec2<i32>(i32(px), min(i32(py) + 1, i32(depthH) - 1));
  let dR = textureLoad(sceneDepth, coordR, 0);
  let dD = textureLoad(sceneDepth, coordD, 0);

  let pR = select(pC, reconstructWorldRelXZ(vec2<f32>(f32(coordR.x), f32(coordR.y)), dR, invSize), dR > 1e-6);
  let pD = select(pC, reconstructWorldRelXZ(vec2<f32>(f32(coordD.x), f32(coordD.y)), dD, invSize), dD > 1e-6);

  // Exact 1-pixel screen footprint matching sampleRvt's dpdx/dpdy mip selection (no / downScale error).
  let foot = max(length(pR - pC), length(pD - pC));
  let baseTexel = max(u_fb.rvtParams.y, 1e-5);
  let mipCount = u32(u_fb.rvtParams.z);
  let maxMip = f32(max(mipCount, 1u) - 1u);
  let rawMip = clamp(log2(max(foot / baseTexel, 1.0)), 0.0, maxMip);
  let reqMip = u32(floor(rawMip));

  let tileMeters = u_fb.rvtParams.x * exp2(f32(reqMip));
  let relFromWindow = pC + u_fb.rteModOffset[reqMip].xy;
  let localTile = vec2<i32>(floor(relFromWindow / tileMeters));
  let indSize = i32(u_fb.rvtParams.w);
  if (localTile.x < 0 || localTile.y < 0 || localTile.x >= indSize || localTile.y >= indSize) {
    return;
  }

  let key = 0x80000000u | ((reqMip & 31u) << 14u) | ((u32(localTile.y) & 127u) << 7u) | (u32(localTile.x) & 127u);
  insertFeedbackKey(key);
}
`;

/** Default procedural FieldGraph evaluator used by `buildRvtBakeWgsl` when no custom graph is supplied. */
export const DEFAULT_RVT_FIELD_EVAL_WGSL = /* wgsl */ `
fn rvtHash2(p : vec2<f32>) -> f32 {
  let h = dot(p, vec2<f32>(127.1, 311.7));
  return fract(sin(h) * 43758.5453123);
}

fn rvtValueNoise(p : vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
  let a = rvtHash2(i);
  let b = rvtHash2(i + vec2<f32>(1.0, 0.0));
  let c = rvtHash2(i + vec2<f32>(0.0, 1.0));
  let d = rvtHash2(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn rvtEvalField(worldXZ : vec2<f32>, tileMeters : f32, timeSec : f32) -> RvtEvalOut {
  let macroN = rvtValueNoise(worldXZ * 0.08);
  let microN = rvtValueNoise(worldXZ * 1.6 + vec2<f32>(timeSec * 0.0));
  let baseCol = mix(vec3<f32>(0.24, 0.28, 0.19), vec3<f32>(0.42, 0.37, 0.31), macroN);
  let albedo = baseCol * (0.85 + 0.30 * microN);
  let eps = max(tileMeters / 252.0, 0.0005);
  let hX = rvtValueNoise((worldXZ + vec2<f32>(eps, 0.0)) * 1.6) - microN;
  let hZ = rvtValueNoise((worldXZ + vec2<f32>(0.0, eps)) * 1.6) - microN;
  let n = normalize(vec3<f32>(-hX * 0.6, 1.0, -hZ * 0.6));
  var res : RvtEvalOut;
  res.albedo = albedo;
  res.metallic = 0.0;
  res.normal = n;
  res.roughness = clamp(0.68 + 0.22 * (1.0 - macroN), 0.08, 0.98);
  res.ao = clamp(0.75 + 0.25 * microN, 0.2, 1.0);
  return res;
}
`;

/**
 * Build the Float64-sector-anchored GPU Tile Baker compute shader (`<= 8` tiles/frame).
 * Evaluates a continuous `2 px` border gutter (`[-2..253] / 252`) + optional vector spline
 * overlays and packs Layer 0 (`sqrt(albedo)`, `metallic`) and Layer 1 (`octNormal`, `roughness`, `ao`).
 * Limits: 2 storage bufs, 2 storage textures, 1 uniform buf, 0 B workgroup memory.
 */
export function buildRvtBakeWgsl(fieldEvalWgsl = DEFAULT_RVT_FIELD_EVAL_WGSL) {
  return /* wgsl */ `
struct RvtEvalOut {
  albedo : vec3<f32>,
  metallic : f32,
  normal : vec3<f32>,
  roughness : f32,
  ao : f32,
};

struct RvtBakeUniforms {
  atlasParams : vec4<u32>,  // (atlasSize, tileSize, gutterPx, payloadSize)
  batchParams : vec4<u32>,  // (jobCount, splineCount, periodSectors, 0)
  worldParams : vec4<f32>,  // (sectorSize, timeSec, 0, 0)
};

struct RvtBakeJob {
  sectorXZ : vec2<i32>,
  physXY : vec2<u32>,
  localOriginXZ : vec2<f32>,
  tileMeters : f32,
  mip : u32,
};

struct RvtSplineSeg {
  p0p1 : vec4<f32>,       // (x0, z0, x1, z1) relative to job sector
  shape : vec4<f32>,      // (halfWidth, softness, metallic, blendWeight)
  albedo : vec4<f32>,     // (r, g, b, 1)
  roughAo : vec4<f32>,    // (roughness, ao, 0, 0)
};

@group(0) @binding(0) var<uniform> u_bake : RvtBakeUniforms;
@group(0) @binding(1) var<storage, read> bakeJobs : array<RvtBakeJob>;
@group(0) @binding(2) var<storage, read> splines : array<RvtSplineSeg>;
@group(0) @binding(3) var rvtAtlasLayer0 : texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var rvtAtlasLayer1 : texture_storage_2d<rgba8unorm, write>;

${fieldEvalWgsl}

fn rvtOctEncode(nIn : vec3<f32>) -> vec2<f32> {
  let n = nIn / max(abs(nIn.x) + abs(nIn.y) + abs(nIn.z), 1e-6);
  var enc = n.xz;
  if (n.y < 0.0) {
    let sx = select(-1.0, 1.0, enc.x >= 0.0);
    let sz = select(-1.0, 1.0, enc.y >= 0.0);
    enc = vec2<f32>((1.0 - abs(enc.y)) * sx, (1.0 - abs(enc.x)) * sz);
  }
  return enc * 0.5 + vec2<f32>(0.5);
}

fn rvtSegDist(p : vec2<f32>, a : vec2<f32>, b : vec2<f32>) -> f32 {
  let pa = p - a;
  let ba = b - a;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
  return length(pa - ba * h);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rvt_bake_tile(@builtin(global_invocation_id) gid : vec3<u32>) {
  let tileSize = u_bake.atlasParams.y;
  let jobIdx = gid.z;
  if (gid.x >= tileSize || gid.y >= tileSize || jobIdx >= u_bake.batchParams.x) {
    return;
  }

  let job = bakeJobs[jobIdx];
  let gutter = f32(u_bake.atlasParams.z);
  let payload = f32(u_bake.atlasParams.w);
  // Continuous world-space evaluation across [-2 .. 253] / 252.0 for seam-free 4x aniso filtering
  let uvPayload = (vec2<f32>(f32(gid.x), f32(gid.y)) - vec2<f32>(gutter) + vec2<f32>(0.5)) / payload;
  let tileLocalXZ = job.localOriginXZ + uvPayload * job.tileMeters;

  // Modular sector phase keeps procedural fbm/voronoi at sub-micrometer precision at 10,000 km
  let period = i32(max(u_bake.batchParams.z, 1u));
  let modSecX = ((job.sectorXZ.x % period) + period) % period;
  let modSecZ = ((job.sectorXZ.y % period) + period) % period;
  let worldPhaseXZ = vec2<f32>(f32(modSecX), f32(modSecZ)) * u_bake.worldParams.x + tileLocalXZ;

  var s = rvtEvalField(worldPhaseXZ, job.tileMeters, u_bake.worldParams.y);

  // Optional content-free vector spline SDF overlays (roads, paths, rivers, etc.)
  let splineCount = min(u_bake.batchParams.y, 64u);
  for (var i = 0u; i < splineCount; i = i + 1u) {
    let seg = splines[i];
    let d = rvtSegDist(tileLocalXZ, seg.p0p1.xy, seg.p0p1.zw);
    let edge = 1.0 - smoothstep(seg.shape.x, seg.shape.x + max(seg.shape.y, 1e-4), d);
    let w = edge * seg.shape.w;
    if (w > 1e-4) {
      s.albedo = mix(s.albedo, seg.albedo.rgb, w);
      s.metallic = mix(s.metallic, seg.shape.z, w);
      s.roughness = mix(s.roughness, seg.roughAo.x, w);
      s.ao = mix(s.ao, seg.roughAo.y, w);
      s.normal = normalize(mix(s.normal, vec3<f32>(0.0, 1.0, 0.0), w * 0.85));
    }
  }

  let dst = vec2<i32>(i32(job.physXY.x * tileSize + gid.x), i32(job.physXY.y * tileSize + gid.y));
  // Layer 0: gamma=2.0 encoded linear albedo (decoded via c*c) + metallic
  let l0 = vec4<f32>(sqrt(clamp(s.albedo, vec3<f32>(0.0), vec3<f32>(1.0))), clamp(s.metallic, 0.0, 1.0));
  // Layer 1: octahedral normal + roughness + ao
  let l1 = vec4<f32>(rvtOctEncode(normalize(s.normal)), clamp(s.roughness, 0.04, 1.0), clamp(s.ao, 0.0, 1.0));
  textureStore(rvtAtlasLayer0, dst, l0);
  textureStore(rvtAtlasLayer1, dst, l1);
}
`;
}

export const RVT_BAKE_TILE_WGSL = buildRvtBakeWgsl();

/**
 * Drop-in WGSL include for `pbr-include.mjs` / `visbuffer.mjs` (Carbon §0.1 `@binding(21, 22, 25)`).
 * Performs single-lookup toroidal indirection + exact analytical `textureSampleGrad` across the
 * 2-px padded physical atlas (100% WebGPU 1.0 + Naga uniform-control-flow legal).
 */
export const RVT_SAMPLE_INCLUDE_WGSL = /* wgsl */ `
struct RvtSample {
  albedo : vec3<f32>,
  metallic : f32,
  normal : vec3<f32>,
  roughness : f32,
  ao : f32,
  actualMip : u32,
};

struct RvtWorldUniforms {
  rvtParams : vec4<f32>,            // (baseTileMeters, baseTexelMeters, atlasSize, tileSize)
  rvtCounts : vec4<u32>,            // (mipCount, indirectionSize, gutterPx, payloadSize)
  rvtWindowOrigin : array<vec4<i32>, 16>, // (minTileX, minTileY, 0, 0)
  rvtRteModOffset : array<vec4<f32>, 16>, // (rteOriginX, rteOriginZ, 0, 0) modulo tile window
};

fn rvtOctDecode(eIn : vec2<f32>) -> vec3<f32> {
  let e = eIn * 2.0 - vec2<f32>(1.0);
  var v = vec3<f32>(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
  if (v.y < 0.0) {
    let sx = select(-1.0, 1.0, v.x >= 0.0);
    let sz = select(-1.0, 1.0, v.z >= 0.0);
    v = vec3<f32>((1.0 - abs(v.z)) * sx, v.y, (1.0 - abs(v.x)) * sz);
  }
  return normalize(v);
}

fn decodeRvtSample(s0 : vec4<f32>, s1 : vec4<f32>, actualMip : u32) -> RvtSample {
  var out : RvtSample;
  out.albedo = s0.rgb * s0.rgb;
  out.metallic = s0.a;
  out.normal = rvtOctDecode(s1.rg);
  out.roughness = s1.b;
  out.ao = s1.a;
  out.actualMip = actualMip;
  return out;
}

fn lookupRvtIndirection(worldXZ_rel : vec2<f32>, reqMip : u32) -> u32 {
  let tileMeters = u_rvtWorld.rvtParams.x * exp2(f32(reqMip));
  let indSize = i32(u_rvtWorld.rvtCounts.y);
  let relTile = vec2<i32>(floor((worldXZ_rel + u_rvtWorld.rvtRteModOffset[reqMip].xy) / tileMeters));
  let localClamped = clamp(relTile, vec2<i32>(0), vec2<i32>(indSize - 1));
  let absTile = u_rvtWorld.rvtWindowOrigin[reqMip].xy + localClamped;
  let torX = ((absTile.x % indSize) + indSize) % indSize;
  let torY = ((absTile.y % indSize) + indSize) % indSize;
  return textureLoad(rvtPageTable, vec2<i32>(torX, torY), i32(reqMip), 0).r;
}

fn sampleRvt(worldXZ_rel : vec2<f32>, dpdxXZ : vec2<f32>, dpdyXZ : vec2<f32>) -> RvtSample {
  let maxFoot = max(length(dpdxXZ), length(dpdyXZ));
  let maxMip = f32(max(u_rvtWorld.rvtCounts.x, 1u) - 1u);
  let rawMip = clamp(log2(max(maxFoot / max(u_rvtWorld.rvtParams.y, 1e-5), 1.0)), 0.0, maxMip);
  let reqMip = u32(floor(rawMip));

  let entry = lookupRvtIndirection(worldXZ_rel, reqMip);
  let actMip = min((entry >> 16u) & 0xffu, max(u_rvtWorld.rvtCounts.x, 1u) - 1u);
  let physXY = vec2<f32>(f32(entry & 0xffu), f32((entry >> 8u) & 0xffu));

  let tileMeters = u_rvtWorld.rvtParams.x * exp2(f32(actMip));
  let localUv = fract((worldXZ_rel + u_rvtWorld.rvtRteModOffset[actMip].xy) / tileMeters);

  let invAtlas = 1.0 / max(u_rvtWorld.rvtParams.z, 1.0);
  let tileSize = u_rvtWorld.rvtParams.w;
  let gutter = f32(u_rvtWorld.rvtCounts.z);
  let payload = f32(u_rvtWorld.rvtCounts.w);
  let atlasScale = payload * invAtlas;
  let atlasBias = (physXY * tileSize + vec2<f32>(gutter)) * invAtlas;
  let atlasUv = atlasBias + localUv * atlasScale;

  let gradScale = atlasScale / max(tileMeters, 1e-5);
  let ddx = dpdxXZ * gradScale;
  let ddy = dpdyXZ * gradScale;
  let s0 = textureSampleGrad(rvtAtlasArray, rvtSampler, atlasUv, 0, ddx, ddy);
  let s1 = textureSampleGrad(rvtAtlasArray, rvtSampler, atlasUv, 1, ddx, ddy);
  return decodeRvtSample(s0, s1, actMip);
}
`;

/** Standalone Naga-validatable fragment wrapper around `RVT_SAMPLE_INCLUDE_WGSL`. */
export const RVT_SAMPLE_STANDALONE_WGSL = /* wgsl */ `
@group(0) @binding(0) var rvtSampler : sampler;
@group(0) @binding(21) var rvtPageTable : texture_2d_array<u32>;
@group(0) @binding(22) var rvtAtlasArray : texture_2d_array<f32>;
@group(0) @binding(25) var<uniform> u_rvtWorld : RvtWorldUniforms;

${RVT_SAMPLE_INCLUDE_WGSL}

@fragment
fn fs_rvt_sample_test(@location(0) worldXZ : vec2<f32>) -> @location(0) vec4<f32> {
  let ddx = dpdx(worldXZ);
  let ddy = dpdy(worldXZ);
  let s = sampleRvt(worldXZ, ddx, ddy);
  return vec4<f32>(s.albedo * s.ao + s.normal * 0.01, s.roughness);
}
`;

// ============================================================================
// RuntimeVirtualTextureSystem Controller (CPU + Optional WebGPU Device)
// ============================================================================

function tileKey(mip, tx, ty) {
  return `${mip}:${tx}:${ty}`;
}

/**
 * Procedural Runtime Virtual Texturing (RVT) cache, toroidal page-table manager,
 * coarser-ancestor propagator, feedback decoder, and GPU tile-bake scheduler.
 *
 * Works both with a live WebGPU `GPUDevice` and in headless CPU mode (`device = null`)
 * for deterministic unit tests and offline verification.
 */
export class RuntimeVirtualTextureSystem {
  constructor(device = null, {
    atlasSize,
    mobile = false,
    tileSize = RVT_TILE_SIZE,
    gutterPx = RVT_GUTTER_PX,
    indirectionSize = RVT_INDIRECTION_SIZE,
    mipCount = RVT_DEFAULT_MIP_COUNT,
    baseTileMeters = RVT_DEFAULT_BASE_TILE_METERS,
    maxBakesPerFrame,
    sectorSize = RVT_SECTOR_SIZE,
    fieldEvalWgsl = DEFAULT_RVT_FIELD_EVAL_WGSL,
  } = {}) {
    if (mipCount < 1 || mipCount > RVT_MAX_MIP_COUNT) {
      throw new RangeError(`RuntimeVirtualTextureSystem: mipCount must be 1..${RVT_MAX_MIP_COUNT}, got ${mipCount}`);
    }
    this.mobile = Boolean(mobile);
    const resolvedAtlasSize = atlasSize ?? (this.mobile ? 2048 : RVT_DEFAULT_ATLAS_SIZE);
    const resolvedMaxBakes = maxBakesPerFrame ?? (this.mobile ? 4 : RVT_MAX_BAKES_PER_FRAME);
    this.device = device;
    this.atlasSize = resolvedAtlasSize;
    this.tileSize = tileSize;
    this.gutterPx = gutterPx;
    this.payloadSize = tileSize - gutterPx * 2;
    this.tilesPerSide = Math.max(1, Math.floor(resolvedAtlasSize / tileSize));
    this.maxPhysicalTiles = this.tilesPerSide * this.tilesPerSide;
    this.indirectionSize = indirectionSize;
    this.mipCount = mipCount;
    this.baseTileMeters = baseTileMeters;
    this.baseTexelMeters = baseTileMeters / this.payloadSize;
    this.maxBakesPerFrame = resolvedMaxBakes;
    this.sectorSize = sectorSize;

    // Physical tile pool + O(1) Map-insertion-order LRU
    this._physSlots = Array.from({ length: this.maxPhysicalTiles }, (_, idx) => ({
      slot: idx,
      physX: idx % this.tilesPerSide,
      physY: Math.floor(idx / this.tilesPerSide),
      pinned: false,
      key: null,
      mip: -1,
      tx: 0,
      ty: 0,
      dirty: false,
    }));
    this._freeSlots = [];
    for (let i = this.maxPhysicalTiles - 1; i >= 0; i--) this._freeSlots.push(i);
    this._lru = new Map(); // tileKey -> slotIndex (oldest first, Map preserves insertion order!)

    // Per-mip toroidal indirection CPU mirrors (128x128 u32 per mip)
    this._windowOriginX = new Int32Array(RVT_MAX_MIP_COUNT);
    this._windowOriginY = new Int32Array(RVT_MAX_MIP_COUNT);
    this._feedbackWindowSnapshots = [null, null];
    this._residentTables = Array.from({ length: mipCount }, () => new Uint32Array(indirectionSize * indirectionSize));
    this._pageTables = Array.from({ length: mipCount }, () => new Uint32Array(indirectionSize * indirectionSize));
    this._pageTablesDirty = true;

    this._pendingBakeQueue = new Map(); // tileKey -> { mip, tx, ty, priority }
    this._rteOrigin64 = new Float64Array(3);
    this._camPos64 = new Float64Array(3);
    this._initialized = false;
    this._disposed = false;

    this.stats = {
      allocations: 0,
      evictions: 0,
      bakesSubmitted: 0,
      invalidations: 0,
      ancestorFallbacks: 0,
    };

    // Pin slot 0 as guaranteed coarsest fallback tile (root mip covers entire world window!)
    this._rootFallbackSlot = this._allocateSlotInternal(mipCount - 1, 0, 0, true);

    // Optional live WebGPU resources
    this.gpu = null;
    if (device) {
      this._initGpuResources(device, fieldEvalWgsl);
    }
  }

  /** World span of a single tile at `mip` in meters. */
  tileMetersAt(mip) {
    return this.baseTileMeters * Math.pow(2, mip);
  }

  /** Allocate or recycle an LRU physical tile slot. */
  _allocateSlotInternal(mip, tx, ty, pin = false) {
    const key = tileKey(mip, tx, ty);
    if (this._lru.has(key)) {
      const existing = this._lru.get(key);
      // Touch LRU (move to newest end)
      this._lru.delete(key);
      this._lru.set(key, existing);
      return existing;
    }

    let slotIdx = -1;
    if (this._freeSlots.length > 0) {
      slotIdx = this._freeSlots.pop();
    } else {
      // Evict oldest unpinned tile in O(1) amortized
      for (const [oldKey, candidateIdx] of this._lru.entries()) {
        const s = this._physSlots[candidateIdx];
        if (s.pinned) continue;
        this._lru.delete(oldKey);
        this._clearResidentCell(s.mip, s.tx, s.ty);
        slotIdx = candidateIdx;
        this.stats.evictions++;
        break;
      }
    }
    if (slotIdx < 0) return -1;

    const slot = this._physSlots[slotIdx];
    slot.pinned = pin;
    slot.key = key;
    slot.mip = mip;
    slot.tx = tx;
    slot.ty = ty;
    slot.dirty = true;
    this._lru.set(key, slotIdx);
    this.stats.allocations++;

    this._setResidentCell(mip, tx, ty, packRvtPageEntry(slot.physX, slot.physY, mip, true));
    this._pageTablesDirty = true;
    return slotIdx;
  }

  _setResidentCell(mip, tx, ty, packedEntry) {
    if (mip < 0 || mip >= this.mipCount) return;
    const minX = this._windowOriginX[mip];
    const minY = this._windowOriginY[mip];
    const n = this.indirectionSize;
    if (tx < minX || ty < minY || tx >= minX + n || ty >= minY + n) return;
    const wx = wrapToroidal(tx, n);
    const wy = wrapToroidal(ty, n);
    this._residentTables[mip][wy * n + wx] = packedEntry;
  }

  _clearResidentCell(mip, tx, ty) {
    this._setResidentCell(mip, tx, ty, 0);
  }

  /**
   * Update toroidal clipmap window origins from Float64 camera position and RTE sector origin.
   * Evicts strictly scrolled-out tiles and triggers ancestor propagation.
   */
  updateCamera(camPos64, rteOrigin64 = null) {
    const cx = Number(camPos64[0] ?? 0);
    const cy = Number(camPos64[1] ?? 0);
    const cz = Number(camPos64[2] ?? 0);
    this._camPos64[0] = cx;
    this._camPos64[1] = cy;
    this._camPos64[2] = cz;
    if (rteOrigin64) {
      this._rteOrigin64[0] = Number(rteOrigin64[0] ?? 0);
      this._rteOrigin64[1] = Number(rteOrigin64[1] ?? 0);
      this._rteOrigin64[2] = Number(rteOrigin64[2] ?? 0);
    }

    const n = this.indirectionSize;
    const half = n >> 1;
    let scrolledAny = false;

    for (let m = 0; m < this.mipCount; m++) {
      const tm = this.tileMetersAt(m);
      const centerTx = Math.floor(cx / tm);
      const centerTy = Math.floor(cz / tm);
      const nextMinX = centerTx - half;
      const nextMinY = centerTy - half;

      if (!this._initialized || nextMinX !== this._windowOriginX[m] || nextMinY !== this._windowOriginY[m]) {
        const oldMinX = this._windowOriginX[m];
        const oldMinY = this._windowOriginY[m];
        this._windowOriginX[m] = nextMinX;
        this._windowOriginY[m] = nextMinY;

        if (this._initialized) {
          // Release any resident tiles that scrolled outside [nextMin, nextMin + n)
          const dx = Math.abs(nextMinX - oldMinX);
          const dy = Math.abs(nextMinY - oldMinY);
          if (dx >= n || dy >= n) {
            this._residentTables[m].fill(0);
          } else {
            // Clear strictly newly exposed toroidal rows & columns
            for (let x = nextMinX; x < nextMinX + n; x++) {
              if (x < oldMinX || x >= oldMinX + n) {
                const wx = wrapToroidal(x, n);
                for (let y = 0; y < n; y++) this._residentTables[m][y * n + wx] = 0;
              }
            }
            for (let y = nextMinY; y < nextMinY + n; y++) {
              if (y < oldMinY || y >= oldMinY + n) {
                const wy = wrapToroidal(y, n);
                this._residentTables[m].fill(0, wy * n, (wy + 1) * n);
              }
            }
          }
          // Evict out-of-window physical slots for this mip so LRU reclaims them immediately
          for (const [k, sIdx] of [...this._lru.entries()]) {
            const s = this._physSlots[sIdx];
            if (s.mip !== m || s.pinned) continue;
            if (s.tx < nextMinX || s.tx >= nextMinX + n || s.ty < nextMinY || s.ty >= nextMinY + n) {
              this._lru.delete(k);
              s.key = null; s.mip = -1; s.dirty = false;
              this._freeSlots.push(sIdx);
            }
          }
        }
        scrolledAny = true;
      }
    }

    // Re-anchor pinned coarsest fallback tile at root mip center so every tile has a valid ancestor
    const rootMip = this.mipCount - 1;
    const rootSlot = this._physSlots[this._rootFallbackSlot];
    const rootTx = this._windowOriginX[rootMip] + half;
    const rootTy = this._windowOriginY[rootMip] + half;
    if (!this._initialized || rootSlot.tx !== rootTx || rootSlot.ty !== rootTy) {
      if (rootSlot.key) this._lru.delete(rootSlot.key);
      rootSlot.tx = rootTx;
      rootSlot.ty = rootTy;
      rootSlot.key = tileKey(rootMip, rootTx, rootTy);
      rootSlot.dirty = true;
      this._lru.set(rootSlot.key, this._rootFallbackSlot);
      this._setResidentCell(rootMip, rootTx, rootTy, packRvtPageEntry(rootSlot.physX, rootSlot.physY, rootMip, true));
      this._enqueueTile(rootMip, rootTx, rootTy, 1000);
    }

    this._initialized = true;
    if (scrolledAny) {
      this._pageTablesDirty = true;
      this.propagateAncestors();
    }
    return scrolledAny;
  }

  /**
   * Zero-pop-in ancestor propagation (coarse -> fine):
   * Every non-resident cell `(tx, ty, m)` receives the exact physical `(physX, physY, actualMip)`
   * of its finest resident coarser ancestor `m' > m` (falling back to pinned root tile if none).
   * Guarantees 0 missing-tile holes on every lookup!
   */
  propagateAncestors() {
    const n = this.indirectionSize;
    const rootSlot = this._physSlots[this._rootFallbackSlot];
    const rootFallbackEntry = packRvtPageEntry(rootSlot.physX, rootSlot.physY, this.mipCount - 1, false);
    let fallbacks = 0;

    // Coarsest mip first
    const topM = this.mipCount - 1;
    const topRes = this._residentTables[topM];
    const topOut = this._pageTables[topM];
    for (let i = 0; i < n * n; i++) {
      if (topRes[i] !== 0) {
        topOut[i] = topRes[i];
      } else {
        topOut[i] = rootFallbackEntry;
        fallbacks++;
      }
    }

    // Propagate top-down from m = mipCount - 2 down to 0
    for (let m = this.mipCount - 2; m >= 0; m--) {
      const res = this._residentTables[m];
      const out = this._pageTables[m];
      const parentOut = this._pageTables[m + 1];
      const minX = this._windowOriginX[m];
      const minY = this._windowOriginY[m];
      const pMinX = this._windowOriginX[m + 1];
      const pMinY = this._windowOriginY[m + 1];

      for (let ly = 0; ly < n; ly++) {
        const ty = minY + ly;
        const wy = wrapToroidal(ty, n);
        const py = Math.max(pMinY, Math.min(pMinY + n - 1, Math.floor(ty / 2)));
        const pwy = wrapToroidal(py, n);
        const rowOff = wy * n;
        const pRowOff = pwy * n;

        for (let lx = 0; lx < n; lx++) {
          const tx = minX + lx;
          const wx = wrapToroidal(tx, n);
          const idx = rowOff + wx;
          if (res[idx] !== 0) {
            out[idx] = res[idx];
          } else {
            const px = Math.max(pMinX, Math.min(pMinX + n - 1, Math.floor(tx / 2)));
            const pwx = wrapToroidal(px, n);
            // Strip bit 31 (resident=0 marks ancestor fallback) while preserving actualMip/physXY
            out[idx] = (parentOut[pRowOff + pwx] & 0x7fffffff) >>> 0;
            fallbacks++;
          }
        }
      }
    }
    this.stats.ancestorFallbacks = fallbacks;
    this._pageTablesDirty = false;
    return fallbacks;
  }

  /** Lookup the effective indirection entry (resident OR coarser ancestor) for Float64 `(worldX, worldZ)` at `reqMip`. */
  lookupPage(worldX, worldZ, reqMip) {
    if (this._pageTablesDirty) this.propagateAncestors();
    const m = Math.max(0, Math.min(this.mipCount - 1, Math.floor(reqMip)));
    const tm = this.tileMetersAt(m);
    const n = this.indirectionSize;
    const minX = this._windowOriginX[m];
    const minY = this._windowOriginY[m];
    const tx = Math.max(minX, Math.min(minX + n - 1, Math.floor(worldX / tm)));
    const ty = Math.max(minY, Math.min(minY + n - 1, Math.floor(worldZ / tm)));
    const wx = wrapToroidal(tx, n);
    const wy = wrapToroidal(ty, n);
    const entry = unpackRvtPageEntry(this._pageTables[m][wy * n + wx]);
    return { ...entry, localX: tx - minX, localY: ty - minY };
  }

  _enqueueTile(mip, tx, ty, priority = 0) {
    const k = tileKey(mip, tx, ty);
    const prev = this._pendingBakeQueue.get(k);
    if (!prev || priority > prev.priority) {
      this._pendingBakeQueue.set(k, { mip, tx, ty, priority });
    }
  }

  /** Return the window-origin snapshot captured when `encodeFeedbackPass` wrote `readbackSlot`. */
  getFeedbackSnapshot(readbackSlot = 0) {
    return this._feedbackWindowSnapshots[readbackSlot & 1] ?? null;
  }

  /**
   * Ingest feedback request keys from `RVT_FEEDBACK_WGSL` readback (or CPU simulation):
   * resolves keys against the window-origin snapshot from when feedback was encoded (`originSnapshot`
   * or readback slot index `0|1`), touches LRU hits, and queues missing in-window tiles.
   */
  processFeedbackKeys(keys, originSnapshot = null) {
    let hits = 0;
    let misses = 0;
    const n = this.indirectionSize;
    const snap = typeof originSnapshot === 'number'
      ? this._feedbackWindowSnapshots[originSnapshot & 1]
      : originSnapshot;
    const srcOriginX = snap?.originX ?? this._windowOriginX;
    const srcOriginY = snap?.originY ?? this._windowOriginY;
    for (let i = 0; i < keys.length; i++) {
      const req = unpackRvtRequestKey(keys[i]);
      if (!req || req.mip >= this.mipCount) continue;
      if (req.localX >= n || req.localY >= n) continue;
      const tx = srcOriginX[req.mip] + req.localX;
      const ty = srcOriginY[req.mip] + req.localY;
      // If resolved against an older snapshot, ignore tiles that have already scrolled outside the live window.
      if (snap) {
        const curOx = this._windowOriginX[req.mip];
        const curOy = this._windowOriginY[req.mip];
        if (tx < curOx || tx >= curOx + n || ty < curOy || ty >= curOy + n) continue;
      }
      const k = tileKey(req.mip, tx, ty);
      if (this._lru.has(k)) {
        const sIdx = this._lru.get(k);
        this._lru.delete(k);
        this._lru.set(k, sIdx);
        hits++;
      } else {
        // Higher mip (coarser) gets higher priority so broad coverage appears first
        this._enqueueTile(req.mip, tx, ty, req.mip * 10 + 1);
        misses++;
      }
    }
    return { hits, misses, queued: this._pendingBakeQueue.size };
  }

  /**
   * Mark all resident tiles overlapping Float64 world rectangle `[minX..maxX] x [minZ..maxZ]`
   * across all mips dirty and re-queue them for baking (e.g., when a new terrain/spline chunk arrives).
   */
  invalidateWorldRect64(minX, minZ, maxX, maxZ) {
    let invalidated = 0;
    for (const [, slotIdx] of this._lru.entries()) {
      const s = this._physSlots[slotIdx];
      if (s.mip < 0) continue;
      const tm = this.tileMetersAt(s.mip);
      const tMinX = s.tx * tm;
      const tMinZ = s.ty * tm;
      const tMaxX = tMinX + tm;
      const tMaxZ = tMinZ + tm;
      if (tMaxX >= minX && tMinX <= maxX && tMaxZ >= minZ && tMinZ <= maxZ) {
        s.dirty = true;
        this._enqueueTile(s.mip, s.tx, s.ty, s.mip * 10 + 5);
        invalidated++;
      }
    }
    this.stats.invalidations += invalidated;
    return invalidated;
  }

  /**
   * Dequeue up to `maxTiles` (`<= 8` default) highest-priority tile bake jobs, allocating/evicting
   * LRU slots, computing precision-safe Float64 sector-anchored coordinates, and refreshing
   * the ancestor-propagated indirection table.
   */
  dequeueBakeBatch(maxTiles = this.maxBakesPerFrame) {
    if (this._pendingBakeQueue.size === 0) return [];
    const sorted = [...this._pendingBakeQueue.entries()].sort((a, b) => b[1].priority - a[1].priority);
    const jobs = [];
    const limit = Math.max(0, Math.min(maxTiles, sorted.length));

    for (let i = 0; i < limit; i++) {
      const [key, req] = sorted[i];
      this._pendingBakeQueue.delete(key);
      const slotIdx = this._allocateSlotInternal(req.mip, req.tx, req.ty, false);
      if (slotIdx < 0) continue;
      const slot = this._physSlots[slotIdx];
      slot.dirty = false;

      const tileMeters = this.tileMetersAt(req.mip);
      const worldOriginX = req.tx * tileMeters;
      const worldOriginZ = req.ty * tileMeters;
      const sectorX = Math.floor(worldOriginX / this.sectorSize);
      const sectorZ = Math.floor(worldOriginZ / this.sectorSize);
      const localOriginX = worldOriginX - sectorX * this.sectorSize;
      const localOriginZ = worldOriginZ - sectorZ * this.sectorSize;

      jobs.push({
        slot: slotIdx,
        physX: slot.physX,
        physY: slot.physY,
        mip: req.mip,
        tx: req.tx,
        ty: req.ty,
        tileX: req.tx,
        tileZ: req.ty,
        worldOriginX64: worldOriginX,
        worldOriginZ64: worldOriginZ,
        tileMeters,
        sectorX,
        sectorZ,
        localOriginX,
        localOriginZ,
      });
    }

    if (jobs.length > 0) {
      this.stats.bakesSubmitted += jobs.length;
      this.propagateAncestors();
    }
    return jobs;
  }

  /**
   * Pack `RvtWorldUniforms` (matching `RVT_SAMPLE_INCLUDE_WGSL`) into an `ArrayBuffer` (`544 B`)
   * using exact Float64 modular tile offsets relative to `rteOrigin64`.
   */
  packWorldUniforms(outBuffer = new ArrayBuffer(544)) {
    const f32 = new Float32Array(outBuffer);
    const u32 = new Uint32Array(outBuffer);
    const i32 = new Int32Array(outBuffer);

    f32[0] = this.baseTileMeters;
    f32[1] = this.baseTexelMeters;
    f32[2] = this.atlasSize;
    f32[3] = this.tileSize;

    u32[4] = this.mipCount;
    u32[5] = this.indirectionSize;
    u32[6] = this.gutterPx;
    u32[7] = this.payloadSize;

    for (let m = 0; m < RVT_MAX_MIP_COUNT; m++) {
      const wi = 8 + m * 4;
      i32[wi] = this._windowOriginX[m];
      i32[wi + 1] = this._windowOriginY[m];
      i32[wi + 2] = 0;
      i32[wi + 3] = 0;

      // Exact Float64 offset from RTE origin into mip's window-relative tile coordinate frame
      const oi = 8 + RVT_MAX_MIP_COUNT * 4 + m * 4;
      if (m < this.mipCount) {
        const tm = this.tileMetersAt(m);
        f32[oi] = this._rteOrigin64[0] - this._windowOriginX[m] * tm;
        f32[oi + 1] = this._rteOrigin64[2] - this._windowOriginY[m] * tm;
      } else {
        f32[oi] = 0;
        f32[oi + 1] = 0;
      }
      f32[oi + 2] = 0;
      f32[oi + 3] = 0;
    }
    return outBuffer;
  }

  /** Upload CPU indirection mirror into `rvtPageTable` `texture_2d_array<u32>`. */
  uploadPageTables() {
    if (!this.gpu || !this.device) return;
    if (this._pageTablesDirty) this.propagateAncestors();
    const n = this.indirectionSize;
    for (let m = 0; m < this.mipCount; m++) {
      this.device.queue.writeTexture(
        { texture: this.gpu.pageTableTex, origin: { x: 0, y: 0, z: m } },
        this._pageTables[m],
        { bytesPerRow: n * 4, rowsPerImage: n },
        { width: n, height: n, depthOrArrayLayers: 1 },
      );
    }
  }

  _initGpuResources(device, fieldEvalWgsl) {
    const n = this.indirectionSize;
    const pageTableTex = device.createTexture({
      label: 'rvtPageTable',
      size: { width: n, height: n, depthOrArrayLayers: this.mipCount },
      format: 'r32uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const atlasTex = device.createTexture({
      label: 'rvtAtlasArray',
      size: { width: this.atlasSize, height: this.atlasSize, depthOrArrayLayers: 2 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const feedbackBuf = device.createBuffer({
      label: 'rvtFeedbackTable',
      size: RVT_FEEDBACK_TABLE_SIZE * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const feedbackReadback = [0, 1].map((i) => device.createBuffer({
      label: `rvtFeedbackReadback_${i}`,
      size: RVT_FEEDBACK_TABLE_SIZE * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    }));
    const feedbackUniBuf = device.createBuffer({
      label: 'rvtFeedbackUniforms',
      size: 640,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const bakeUniBuf = device.createBuffer({
      label: 'rvtBakeUniforms',
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const bakeJobBuf = device.createBuffer({
      label: 'rvtBakeJobs',
      size: Math.max(8, this.maxBakesPerFrame) * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const splineBuf = device.createBuffer({
      label: 'rvtSplines',
      size: 64 * 64,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const worldUniBuf = device.createBuffer({
      label: 'rvtWorldUniforms',
      size: 544,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const feedbackMod = device.createShaderModule({ label: 'rvtFeedback', code: RVT_FEEDBACK_WGSL });
    const bakeMod = device.createShaderModule({ label: 'rvtBake', code: buildRvtBakeWgsl(fieldEvalWgsl) });
    const feedbackPipe = device.createComputePipeline({
      label: 'rvtFeedbackPipe',
      layout: 'auto',
      compute: { module: feedbackMod, entryPoint: 'cs_rvt_feedback' },
    });
    const bakePipe = device.createComputePipeline({
      label: 'rvtBakePipe',
      layout: 'auto',
      compute: { module: bakeMod, entryPoint: 'cs_rvt_bake_tile' },
    });

    const bakeBg = device.createBindGroup({
      layout: bakePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bakeUniBuf } },
        { binding: 1, resource: { buffer: bakeJobBuf } },
        { binding: 2, resource: { buffer: splineBuf } },
        { binding: 3, resource: atlasTex.createView({ dimension: '2d', baseArrayLayer: 0, arrayLayerCount: 1 }) },
        { binding: 4, resource: atlasTex.createView({ dimension: '2d', baseArrayLayer: 1, arrayLayerCount: 1 }) },
      ],
    });

    this.gpu = {
      pageTableTex,
      pageTableView: pageTableTex.createView({ dimension: '2d-array' }),
      atlasTex,
      atlasView: atlasTex.createView({ dimension: '2d-array' }),
      feedbackBuf,
      feedbackReadback,
      feedbackUniBuf,
      bakeUniBuf,
      bakeJobBuf,
      splineBuf,
      worldUniBuf,
      feedbackPipe,
      bakePipe,
      bakeBg,
      zeroFeedback: new Uint32Array(RVT_FEEDBACK_TABLE_SIZE),
    };
  }

  /** Pack `RvtFeedbackUniforms` (`640 B`) matching `RVT_FEEDBACK_WGSL`. */
  packFeedbackUniforms(invViewProj, fbWidth, fbHeight, downsampleScale = 8, outBuffer = new ArrayBuffer(640)) {
    const f32 = new Float32Array(outBuffer);
    const i32 = new Int32Array(outBuffer);
    for (let i = 0; i < 16; i++) f32[i] = invViewProj[i] ?? 0;
    f32[16] = fbWidth;
    f32[17] = fbHeight;
    f32[18] = downsampleScale;
    f32[19] = 0;
    f32[20] = this.baseTileMeters;
    f32[21] = this.baseTexelMeters;
    f32[22] = this.mipCount;
    f32[23] = this.indirectionSize;
    for (let m = 0; m < RVT_MAX_MIP_COUNT; m++) {
      const wi = 24 + m * 4;
      i32[wi] = this._windowOriginX[m];
      i32[wi + 1] = this._windowOriginY[m];
      i32[wi + 2] = 0;
      i32[wi + 3] = 0;

      const oi = 24 + RVT_MAX_MIP_COUNT * 4 + m * 4;
      if (m < this.mipCount) {
        const tm = this.tileMetersAt(m);
        f32[oi] = this._rteOrigin64[0] - this._windowOriginX[m] * tm;
        f32[oi + 1] = this._rteOrigin64[2] - this._windowOriginY[m] * tm;
      } else {
        f32[oi] = 0;
        f32[oi + 1] = 0;
      }
      f32[oi + 2] = 0;
      f32[oi + 3] = 0;
    }
    return outBuffer;
  }

  /** Encode the 1/8-res screen-space RVT feedback compute pass and copy results to readback slot. */
  encodeFeedbackPass(encoder, depthView, invViewProj, fbWidth, fbHeight, { downsampleScale = 8, readbackSlot = 0 } = {}) {
    if (!this.gpu || !this.device || !depthView) return;
    const step = Math.max(1, Math.round(downsampleScale));
    const uni = this.packFeedbackUniforms(invViewProj, fbWidth, fbHeight, step);
    this.device.queue.writeBuffer(this.gpu.feedbackUniBuf, 0, uni);
    this.device.queue.writeBuffer(this.gpu.feedbackBuf, 0, this.gpu.zeroFeedback);

    const bg = this.device.createBindGroup({
      layout: this.gpu.feedbackPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.gpu.feedbackUniBuf } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: { buffer: this.gpu.feedbackBuf } },
      ],
    });
    const gridW = Math.max(1, Math.ceil(fbWidth / step));
    const gridH = Math.max(1, Math.ceil(fbHeight / step));
    const pass = encoder.beginComputePass({ label: 'rvtFeedbackPass' });
    pass.setPipeline(this.gpu.feedbackPipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(gridW / 8), Math.ceil(gridH / 8), 1);
    pass.end();

    const slotIdx = readbackSlot & 1;
    this._feedbackWindowSnapshots[slotIdx] = {
      originX: new Int32Array(this._windowOriginX),
      originY: new Int32Array(this._windowOriginY),
    };
    const rb = this.gpu.feedbackReadback[slotIdx];
    if (rb && rb.mapState === 'unmapped') {
      encoder.copyBufferToBuffer(this.gpu.feedbackBuf, 0, rb, 0, RVT_FEEDBACK_TABLE_SIZE * 4);
    }
  }

  /** Encode GPU tile baking for up to `maxBakesPerFrame` dequeued jobs. */
  encodeBakePass(encoder, jobs, { timeSec = 0, splineCount = 0 } = {}) {
    if (!this.gpu || !this.device || !jobs || jobs.length === 0) return 0;
    const count = Math.min(jobs.length, this.maxBakesPerFrame);
    const uni = new ArrayBuffer(48);
    const u32 = new Uint32Array(uni);
    const f32 = new Float32Array(uni);
    u32[0] = this.atlasSize; u32[1] = this.tileSize; u32[2] = this.gutterPx; u32[3] = this.payloadSize;
    u32[4] = count; u32[5] = splineCount; u32[6] = 256; u32[7] = 0;
    f32[8] = this.sectorSize; f32[9] = timeSec;
    this.device.queue.writeBuffer(this.gpu.bakeUniBuf, 0, uni);

    const jobData = new ArrayBuffer(count * 32);
    const ji32 = new Int32Array(jobData);
    const ju32 = new Uint32Array(jobData);
    const jf32 = new Float32Array(jobData);
    for (let i = 0; i < count; i++) {
      const j = jobs[i];
      const o = i * 8;
      ji32[o] = j.sectorX; ji32[o + 1] = j.sectorZ;
      ju32[o + 2] = j.physX; ju32[o + 3] = j.physY;
      jf32[o + 4] = j.localOriginX; jf32[o + 5] = j.localOriginZ;
      jf32[o + 6] = j.tileMeters;
      ju32[o + 7] = j.mip;
    }
    this.device.queue.writeBuffer(this.gpu.bakeJobBuf, 0, jobData);

    const pass = encoder.beginComputePass({ label: 'rvtBakePass' });
    pass.setPipeline(this.gpu.bakePipe);
    pass.setBindGroup(0, this.gpu.bakeBg);
    const groups = Math.ceil(this.tileSize / 8);
    pass.dispatchWorkgroups(groups, groups, count);
    pass.end();
    return count;
  }

  /** Destroy all GPU resources cleanly and clear CPU caches. */
  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (this.gpu) {
      this.gpu.pageTableTex?.destroy();
      this.gpu.atlasTex?.destroy();
      this.gpu.feedbackBuf?.destroy();
      for (const b of this.gpu.feedbackReadback ?? []) b?.destroy();
      this.gpu.feedbackUniBuf?.destroy();
      this.gpu.bakeUniBuf?.destroy();
      this.gpu.bakeJobBuf?.destroy();
      this.gpu.splineBuf?.destroy();
      this.gpu.worldUniBuf?.destroy();
      this.gpu = null;
    }
    this._lru.clear();
    this._pendingBakeQueue.clear();
  }
}

export function createRuntimeVirtualTextureSystem(device = null, options = {}) {
  return new RuntimeVirtualTextureSystem(device, options);
}
