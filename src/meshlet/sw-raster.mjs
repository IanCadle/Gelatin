// @gelatin/engine/meshlet/sw-raster — Hybrid Compute Software + Hardware Visibility Buffer Rasterizer
// Pillar 1 of Huge Worlds v1.4: routes sub-24 px (desktop) / sub-8 px (mobile TBDR) micro-clusters
// into a 2-pass 32-bit atomic compute rasterizer + 16x16 tile-masked HW VisBuffer merge.
//
// 100% Baseline WebGPU 1.0 & Naga 31.0.1 Legal:
// - ZERO `atomic<u64>`, ZERO texture atomics
// - Pass 1 (`CS_SW_RASTER_DEPTH_WGSL`): 6 storage buffers (<= 8), 1 sampled tex (<= 16), ~1.1 KiB LDS (<= 16 KiB)
// - Pass 2 (`CS_SW_RASTER_VIS_WGSL`):   6 storage buffers (<= 8), 0 textures, 0 B LDS
// - Pass 3 (`FS_SW_VIS_MERGE_WGSL`):    3 storage buffers (<= 8), 0 textures (merges into r32uint visTex + depth32float)

import { warnOnce } from '../core/index.mjs';

export const SW_RASTER_DESKTOP_PX = 24;
export const SW_RASTER_MOBILE_PX = 8;
export const SW_RASTER_TILE_SIZE = 16;
export const SW_RASTER_MAX_TRI_SPAN_PX = 64;
export const SW_HIT_STRIDE_U32 = 3; // [pIdx, dBits, visId]
export const SW_UNIFORM_BYTES = 80; // 5 x vec4u/vec4f (geomOff, dynOff, screen, dims, limits/cfg)
export const SW_META_BYTES = 64;    // 16 x u32 (swDispatch[4], visDispatch[4], mergeDraw[4], stats[4])
export const SW_DEFAULT_HIT_MULTIPLIER = 2; // 2x viewport pixels hit-queue budget

// Bit flags in `u_sw.cfg.x`
export const SW_FLAG_DOUBLE_SIDED = 1 << 0;
export const SW_FLAG_HW_EARLY_Z = 1 << 1;

/**
 * Determine whether a GPU/renderer is a mobile / tile-based deferred renderer (TBDR)
 * where the SW raster cutoff narrows from 24 px down to 8 px.
 */
export function detectMobileTbdr(renderer = null) {
  const caps = renderer?.capabilities?.() ?? {};
  if (caps.isMobileTbdr === true || caps.isTbdr === true) return true;
  const ai = caps.adapterInfo ?? renderer?.adapter?.info ?? null;
  const infoStr = ai ? `${ai.vendor ?? ''} ${ai.architecture ?? ''} ${ai.device ?? ''} ${ai.description ?? ''}`.trim() : '';
  return /apple|mali|adreno|powervr|immortalis/i.test(infoStr);
}

/**
 * Resolve the screen-diameter SW routing threshold in pixels (24 px desktop, 8 px mobile TBDR).
 */
export function resolveSwPixelThreshold(renderer = null, opts = {}) {
  if (Number.isFinite(opts.swPixelThresholdPx) && opts.swPixelThresholdPx >= 0) {
    return opts.swPixelThresholdPx;
  }
  const isMobile = opts.isMobileTbdr ?? detectMobileTbdr(renderer);
  return isMobile ? SW_RASTER_MOBILE_PX : SW_RASTER_DESKTOP_PX;
}

/**
 * Pure CPU reference predicate matching `SW_CLUSTER_SPLIT_INCLUDE_WGSL::shouldRouteToSw()`.
 * Routes clusters whose projected screen diameter is below `thresholdPx` AND whose bounding
 * sphere stays strictly clear of the near clip plane (`ccW - radius > nearPlane * 1.10`) so
 * SW raster never needs near-plane polygon clipping.
 *
 * @param {number} diamPx Projected bounding-sphere diameter in viewport pixels
 * @param {number} clipW  Clip-space W of cluster center (linear view depth along forward axis)
 * @param {number} worldRadius Cluster world-space bounding sphere radius
 * @param {number} nearPlane Camera near clip plane distance (> 0)
 * @param {number} [thresholdPx=SW_RASTER_DESKTOP_PX] Screen-diameter threshold in pixels
 * @returns {boolean}
 */
export function shouldRouteClusterToSw(
  diamPx,
  clipW,
  worldRadius,
  nearPlane,
  thresholdPx = SW_RASTER_DESKTOP_PX,
) {
  if (!(diamPx > 0) || !(thresholdPx > 0)) return false;
  return diamPx < thresholdPx && (clipW - worldRadius) > nearPlane * 1.10;
}

const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

/**
 * Monotonic IEEE-754 Reversed-Z float [0, 1] -> u32 bit pattern for `atomicMax<u32>`.
 * Non-positive depths (including `-0.0` and NaN) canonicalize to `0u`.
 */
export function floatDepthToU32Bits(depth) {
  if (!(depth > 0)) return 0;
  _f32Scratch[0] = depth > 1 ? 1 : depth;
  return _u32Scratch[0] >>> 0;
}

/**
 * Exact inverse of `floatDepthToU32Bits` for non-negative IEEE-754 floats.
 */
export function u32BitsToFloatDepth(bits) {
  _u32Scratch[0] = bits >>> 0;
  return _f32Scratch[0];
}

/**
 * Encode Gelatin `r32uint` VisBuffer ID: `((visListSlot + 1) << 7) | (triId & 0x7f)`.
 * Both HW slots (`0..hwCount-1`) and SW slots (`maxVisClusters-1-swSlot`) live in one
 * unified `visList` namespace so `VISBUF_RESOLVE_WGSL` decodes both identically.
 */
export function encodeVisId(visListSlot, triId) {
  return ((((visListSlot + 1) << 7) | (triId & 0x7f)) >>> 0);
}

/**
 * Decode a Gelatin `r32uint` VisBuffer ID back to `{ visListSlot, triId }` (or `null` if 0).
 */
export function decodeVisId(visId) {
  const v = visId >>> 0;
  if (v === 0) return null;
  return { visListSlot: (v >>> 7) - 1, triId: v & 0x7f };
}

/**
 * Pure CPU bit-exact reference implementation of the 2-pass SW micro-triangle rasterizer
 * (24.8 fixed-point top-left fill rule, IEEE-754 Reversed-Z `atomicMax` depth, and
 * deterministic coplanar `atomicMax` visId tie-breaking). Used for verification and headless tests.
 *
 * @param {Array<{ v0: number[], v1: number[], v2: number[], visId: number }>} triangles
 *   Screen-space vertices `[sx, sy, ndcZ]` (pixel coordinates, Reversed-Z depth in `(0, 1]`)
 * @param {number} width Viewport width in pixels
 * @param {number} height Viewport height in pixels
 * @param {{ doubleSided?: boolean, hwDepth?: Float32Array|null, maxHits?: number }} [opts]
 */
export function rasterizeMicroTrianglesCpuRef(triangles, width, height, opts = {}) {
  const w = width | 0;
  const h = height | 0;
  const pixelCount = w * h;
  const doubleSided = Boolean(opts.doubleSided);
  const hwDepth = opts.hwDepth ?? null;
  const maxHits = opts.maxHits ?? Math.max(1, pixelCount * SW_DEFAULT_HIT_MULTIPLIER);

  const swDepthBuf = new Uint32Array(pixelCount);
  const swVisBuf = new Uint32Array(pixelCount);
  const swHitQueue = new Uint32Array(maxHits * SW_HIT_STRIDE_U32);
  let hitCount = 0;
  let overflowCount = 0;

  // Pass 1: Depth-only atomicMax + hit queue append
  for (let ti = 0; ti < triangles.length; ti++) {
    const tri = triangles[ti];
    const visId = tri.visId >>> 0;
    if (visId === 0) continue;

    let x0 = Math.round(tri.v0[0] * 256);
    let y0 = Math.round(tri.v0[1] * 256);
    let z0 = tri.v0[2];
    let x1 = Math.round(tri.v1[0] * 256);
    let y1 = Math.round(tri.v1[1] * 256);
    let z1 = tri.v1[2];
    let x2 = Math.round(tri.v2[0] * 256);
    let y2 = Math.round(tri.v2[1] * 256);
    let z2 = tri.v2[2];

    const minX = Math.min(x0, x1, x2);
    const maxX = Math.max(x0, x1, x2);
    const minY = Math.min(y0, y1, y2);
    const maxY = Math.max(y0, y1, y2);
    if ((maxX - minX) > SW_RASTER_MAX_TRI_SPAN_PX * 256 || (maxY - minY) > SW_RASTER_MAX_TRI_SPAN_PX * 256) {
      continue;
    }

    // Y-down screen space: CCW front-facing triangles have positive area2
    let area2 = (y1 - y0) * (x2 - x0) - (x1 - x0) * (y2 - y0);
    if (area2 === 0) continue;
    if (area2 < 0) {
      if (!doubleSided) continue;
      const tx = x1; x1 = x2; x2 = tx;
      const ty = y1; y1 = y2; y2 = ty;
      const tz = z1; z1 = z2; z2 = tz;
      area2 = -area2;
    }

    if (maxX < 128 || maxY < 128) continue;
    const minPx = Math.max(0, (minX + 127) >> 8);
    const maxPx = Math.min(w - 1, (maxX - 128) >> 8);
    const minPy = Math.max(0, (minY + 127) >> 8);
    const maxPy = Math.min(h - 1, (maxY - 128) >> 8);
    if (minPx > maxPx || minPy > maxPy) continue;

    // Top-left fill biases (exact match with WGSL Pass 1)
    const bias0 = ((y2 > y1) || (y2 === y1 && x2 < x1)) ? 0 : -1;
    const bias1 = ((y0 > y2) || (y0 === y2 && x0 < x2)) ? 0 : -1;
    const bias2 = ((y1 > y0) || (y1 === y0 && x1 < x0)) ? 0 : -1;
    const invArea2 = 1.0 / area2;

    for (let py = minPy; py <= maxPy; py++) {
      const pY = (py << 8) + 128;
      for (let px = minPx; px <= maxPx; px++) {
        const pX = (px << 8) + 128;
        const e0 = (y2 - y1) * (pX - x1) - (x2 - x1) * (pY - y1);
        const e1 = (y0 - y2) * (pX - x2) - (x0 - x2) * (pY - y2);
        const e2 = (y1 - y0) * (pX - x0) - (x1 - x0) * (pY - y0);
        if ((e0 + bias0) < 0 || (e1 + bias1) < 0 || (e2 + bias2) < 0) continue;

        const l0 = e0 * invArea2;
        const l1 = e1 * invArea2;
        const l2 = 1.0 - l0 - l1;
        const depth = l0 * z0 + l1 * z1 + l2 * z2;
        if (!(depth > 0.0) || depth > 1.0) continue;

        const pIdx = py * w + px;
        if (hwDepth && depth <= hwDepth[pIdx]) continue;

        const dBits = floatDepthToU32Bits(depth);
        const prev = swDepthBuf[pIdx];
        if (dBits >= prev) {
          if (dBits > prev) swDepthBuf[pIdx] = dBits;
          if (hitCount < maxHits) {
            const hb = hitCount * SW_HIT_STRIDE_U32;
            swHitQueue[hb] = pIdx;
            swHitQueue[hb + 1] = dBits;
            swHitQueue[hb + 2] = visId;
          } else {
            overflowCount++;
          }
          hitCount++;
        }
      }
    }
  }

  // Pass 2: Hit-queue winner selection + deterministic coplanar tie-break + 16x16 tile compaction
  const tilesX = Math.max(1, (w + SW_RASTER_TILE_SIZE - 1) >> 4);
  const tilesY = Math.max(1, (h + SW_RASTER_TILE_SIZE - 1) >> 4);
  const swTileVisited = new Uint8Array(tilesX * tilesY);
  const activeTiles = [];
  const clampedHits = Math.min(hitCount, maxHits);

  for (let i = 0; i < clampedHits; i++) {
    const hb = i * SW_HIT_STRIDE_U32;
    const pIdx = swHitQueue[hb];
    const dBits = swHitQueue[hb + 1];
    const visId = swHitQueue[hb + 2];
    if (swDepthBuf[pIdx] === dBits) {
      if (visId > swVisBuf[pIdx]) swVisBuf[pIdx] = visId;
      const px = pIdx % w;
      const py = (pIdx / w) | 0;
      const tIdx = (py >> 4) * tilesX + (px >> 4);
      if (swTileVisited[tIdx] === 0) {
        swTileVisited[tIdx] = 1;
        activeTiles.push(tIdx);
      }
    }
  }

  return {
    swDepthBuf,
    swVisBuf,
    activeTiles: new Uint32Array(activeTiles),
    hitCount,
    clampedHits,
    overflowCount,
    tilesX,
    tilesY,
  };
}

// ============================================================================
// Shared WGSL Headers (Aligned 1:1 with Gelatin `visbuffer.mjs` & `meshlet/index.mjs`)
// ============================================================================

const SW_MIN_FRAME_WGSL = `
struct PointLightGpu { posRange: vec4f, colorPower: vec4f, dirCos: vec4f, spotExtra: vec4f };
struct FrameUniforms {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  shadowViewProj: mat4x4f,
  camPosTime: vec4f,
  camRightNear: vec4f,
  camUpFar: vec4f,
  camFwdFov: vec4f,
  viewport: vec4f,
  sunDirPower: vec4f,
  sunColorAmb: vec4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
  groundFog: vec4f,
  waterWind: vec4f,
  renderParams: vec4f,
  modeParams: vec4u,
  studioBox0Pos: vec4f,
  studioBox0Col: vec4f,
  studioBox1Pos: vec4f,
  studioBox1Col: vec4f,
  studioBox2Pos: vec4f,
  studioBox2Col: vec4f,
  shadowParams: vec4f,
  lights: array<PointLightGpu, 8>,
  shadowViewProj0: mat4x4f,
  shadowViewProj1: mat4x4f,
  shadowCascade: vec4f,
  ssaoParams: vec4f,
  prevViewProj: mat4x4f,
  hdriParams: vec4f,
  postParams: vec4f,
};
`;

const SW_UNIFORMS_WGSL = `
struct SwRasterUniforms {
  geomOff: vec4u, // x=qVertWordOff, y=mVertWordOff, z=mTriWordOff, w=descWordOff
  dynOff: vec4u,  // x=instWordOff,  y=prevInstWordOff, z=infoWordOff, w=maxVisClusters
  screen: vec4f,  // x=width, y=height, z=1/width, w=1/height
  dims: vec4u,    // x=widthU, y=heightU, z=tilesX, w=tilesY
  limits: vec4u,  // x=maxHits, y=maxTiles, z=flags (bit0=doubleSided, bit1=hwEarlyZ), w=pixelThresholdBits
};
`;

const SW_META_STRUCT_WGSL = `
struct SwRasterMeta {
  // Byte 0..15: Indirect dispatch args for Pass 1 (cs_sw_raster_depth) + cluster count
  swDispatchX: u32,
  swDispatchY: u32,
  swDispatchZ: u32,
  swClusterCount: atomic<u32>,
  // Byte 16..31: Indirect dispatch args for Pass 2 (cs_sw_raster_vis) + hit queue counter
  visDispatchX: u32,
  visDispatchY: u32,
  visDispatchZ: u32,
  hitCount: atomic<u32>,
  // Byte 32..47: Indirect draw args for Pass 3 (fs_sw_tile_merge: 6 verts x activeTiles)
  mergeVertCount: u32,
  mergeInstanceCount: atomic<u32>,
  mergeFirstVertex: u32,
  mergeFirstInstance: u32,
  // Byte 48..63: Telemetry & HW cluster counter (used by optional split pass)
  overflowCount: atomic<u32>,
  hwClusterCount: atomic<u32>,
  activeTileCount: atomic<u32>,
  pad0: u32,
};
`;

const SW_QUANT_UNPACK_WGSL = `
fn swReadQuantPos(baseWord: u32, vIdx: u32, bMin: vec3f, bExt: f32) -> vec3f {
  let o = baseWord + vIdx * 4u;
  let w0 = geomSlab[o];
  let w1 = geomSlab[o + 1u];
  let sc = bExt * (1.0 / 65535.0);
  return bMin + vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) * sc;
}
fn swReadMat4x3Pos(baseWord: u32, p: vec3f) -> vec3f {
  let q = vec4f(p, 1.0);
  let r0 = vec4f(bitcast<f32>(dynSlab[baseWord]), bitcast<f32>(dynSlab[baseWord + 1u]), bitcast<f32>(dynSlab[baseWord + 2u]), bitcast<f32>(dynSlab[baseWord + 3u]));
  let r1 = vec4f(bitcast<f32>(dynSlab[baseWord + 4u]), bitcast<f32>(dynSlab[baseWord + 5u]), bitcast<f32>(dynSlab[baseWord + 6u]), bitcast<f32>(dynSlab[baseWord + 7u]));
  let r2 = vec4f(bitcast<f32>(dynSlab[baseWord + 8u]), bitcast<f32>(dynSlab[baseWord + 9u]), bitcast<f32>(dynSlab[baseWord + 10u]), bitcast<f32>(dynSlab[baseWord + 11u]));
  return vec3f(dot(r0, q), dot(r1, q), dot(r2, q));
}
fn swReadAssetQuantBounds(infoOff: u32, aIdx: u32) -> vec4f {
  let bo = infoOff + aIdx * 48u + 8u;
  return vec4f(bitcast<f32>(dynSlab[bo]), bitcast<f32>(dynSlab[bo + 1u]), bitcast<f32>(dynSlab[bo + 2u]), bitcast<f32>(dynSlab[bo + 3u]));
}
`;

// ============================================================================
// 0. Cluster Screen-Size Splitter Include + Standalone Compute Split Pass
// ============================================================================

export const SW_CLUSTER_SPLIT_INCLUDE_WGSL = `
// Drop-in cluster routing helper: returns true when a visible cluster's projected
// screen diameter is below thresholdPx AND its sphere stays clear of the near plane.
fn swShouldRouteCluster(
  worldCenter: vec3f,
  worldRadius: f32,
  viewProj: mat4x4f,
  viewportHeight: f32,
  projScaleY: f32,
  nearPlane: f32,
  thresholdPx: f32,
) -> bool {
  if (thresholdPx <= 0.0) { return false; }
  let cc = viewProj * vec4f(worldCenter, 1.0);
  if (cc.w <= 1e-4) { return false; }
  if ((cc.w - worldRadius) <= nearPlane * 1.10) { return false; }
  let diamPx = (worldRadius * 2.0 * projScaleY * viewportHeight) / max(cc.w, 1e-4);
  return diamPx > 0.0 && diamPx < thresholdPx;
}
`;

/**
 * Optional standalone compute pass that partitions an incoming `srcVisList[0..inCount]`
 * into the unified `dstVisList`:
 *   - HW clusters written upward:   `dstVisList[0 .. hwCount - 1]`
 *   - SW clusters written downward: `dstVisList[maxVisClusters - 1 - swSlot]`
 * Storage buffers: 5 (<= 8), Textures: 0.
 */
export const CS_SW_CLUSTER_SPLIT_WGSL = `
${SW_MIN_FRAME_WGSL}
${SW_UNIFORMS_WGSL}
${SW_META_STRUCT_WGSL}
${SW_CLUSTER_SPLIT_INCLUDE_WGSL}

@group(0) @binding(0) var<uniform> u_frame: FrameUniforms;
@group(1) @binding(0) var<uniform> u_sw: SwRasterUniforms;
@group(1) @binding(1) var<storage, read> geomSlab: array<u32>;
@group(1) @binding(2) var<storage, read> dynSlab: array<u32>;
@group(1) @binding(3) var<storage, read> srcVisList: array<vec2u>;
@group(1) @binding(4) var<storage, read_write> dstVisList: array<vec2u>;
@group(1) @binding(5) var<storage, read_write> swMeta: SwRasterMeta;
${SW_QUANT_UNPACK_WGSL}

@compute @workgroup_size(64, 1, 1)
fn cs_sw_split_clusters(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let idx = gid.y * (nwg.x * 64u) + gid.x;
  let maxVis = u_sw.dynOff.w;
  // Clamping inCount to maxVis guarantees hwCount + swCount <= maxVis (disjoint ends, zero collision!)
  let inCount = min(u_sw.dims.x, maxVis);
  if (idx >= inCount) { return; }
  let srcBase = u_sw.dims.y;
  let hwBase = u_sw.dims.z;
  let swBase = u_sw.dims.w;
  if (srcBase + idx >= maxVis) { return; }

  let pair = srcVisList[srcBase + idx];
  let instW = u_sw.dynOff.x + pair.x * 24u;
  let descW = u_sw.geomOff.w + pair.y * 20u;
  let bScale = bitcast<f32>(dynSlab[instW + 12u]);
  let localC = vec3f(
    bitcast<f32>(geomSlab[descW]),
    bitcast<f32>(geomSlab[descW + 1u]),
    bitcast<f32>(geomSlab[descW + 2u]),
  );
  let localR = bitcast<f32>(geomSlab[descW + 3u]);
  let worldC = swReadMat4x3Pos(instW, localC);
  let worldR = max(localR * abs(bScale), 1e-4);

  let thresholdPx = bitcast<f32>(u_sw.limits.w);
  let projScaleY = 0.5 / max(tan(max(u_frame.camFwdFov.w, 0.05) * 0.5), 1e-4);
  let nearPlane = max(u_frame.camRightNear.w, 0.01);

  if (swShouldRouteCluster(worldC, worldR, u_frame.viewProj, u_sw.screen.y, projScaleY, nearPlane, thresholdPx)) {
    let swSlot = atomicAdd(&swMeta.swClusterCount, 1u);
    let hwNow = hwBase + atomicLoad(&swMeta.hwClusterCount);
    let totalSw = swBase + swSlot;
    if (totalSw + hwNow < maxVis) {
      dstVisList[(maxVis - 1u) - totalSw] = pair;
    } else {
      atomicAdd(&swMeta.overflowCount, 1u);
    }
  } else {
    let hwSlot = atomicAdd(&swMeta.hwClusterCount, 1u);
    let swNow = swBase + atomicLoad(&swMeta.swClusterCount);
    let totalHw = hwBase + hwSlot;
    if (totalHw + swNow < maxVis) {
      dstVisList[totalHw] = pair;
    } else {
      atomicAdd(&swMeta.overflowCount, 1u);
    }
  }
}

@compute @workgroup_size(1, 1, 1)
fn cs_sw_prep_depth_dispatch() {
  let maxVis = u_sw.dynOff.w;
  let hwBase = min(u_sw.dims.z, maxVis);
  let swBase = min(u_sw.dims.w, maxVis - hwBase);
  let hwCnt = min(atomicLoad(&swMeta.hwClusterCount), maxVis - hwBase - swBase);
  let swAvail = maxVis - hwBase - swBase - hwCnt;
  let swCnt = min(atomicLoad(&swMeta.swClusterCount), swAvail);
  atomicStore(&swMeta.hwClusterCount, hwCnt);
  atomicStore(&swMeta.swClusterCount, swCnt);
  swMeta.pad0 = swBase;
  swMeta.swDispatchZ = 1u;
  if (swCnt <= 65535u) {
    swMeta.swDispatchX = swCnt;
    swMeta.swDispatchY = 1u;
  } else {
    swMeta.swDispatchX = 65535u;
    swMeta.swDispatchY = (swCnt + 65534u) / 65535u;
  }
  atomicStore(&swMeta.hitCount, 0u);
  atomicStore(&swMeta.overflowCount, 0u);
}
`;

// ============================================================================
// 1. Pass 1: Depth-Only Compute Micro-Triangle Rasterizer + Hit Queue Append
//    6 storage buffers (<= 8), 1 sampled texture (<= 16), ~1.06 KiB LDS (<= 16 KiB)
// ============================================================================

export const CS_SW_RASTER_DEPTH_WGSL = `
${SW_MIN_FRAME_WGSL}
${SW_UNIFORMS_WGSL}
${SW_META_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> u_frame: FrameUniforms;
@group(1) @binding(0) var<uniform> u_sw: SwRasterUniforms;
@group(1) @binding(1) var<storage, read> geomSlab: array<u32>;
@group(1) @binding(2) var<storage, read> dynSlab: array<u32>;
@group(1) @binding(3) var<storage, read> visList: array<vec2u>;
@group(1) @binding(4) var<storage, read_write> swDepthBuf: array<atomic<u32>>;
@group(1) @binding(5) var<storage, read_write> swHitQueue: array<u32>;
@group(1) @binding(6) var<storage, read_write> swMeta: SwRasterMeta;
@group(1) @binding(7) var visDepthTex: texture_depth_2d;
${SW_QUANT_UNPACK_WGSL}

// Workgroup LDS: 64 * 16 B + 9 * 4 B = 1,060 B (~1.04 KiB << 16 KiB WebGPU 1.0 limit!)
var<workgroup> wgVertScreen: array<vec4f, 64>;
var<workgroup> wgValid: u32;
var<workgroup> wgInstW: u32;
var<workgroup> wgVOff: u32;
var<workgroup> wgTOff: u32;
var<workgroup> wgVertCnt: u32;
var<workgroup> wgTriCnt: u32;
var<workgroup> wgAssetIdx: u32;
var<workgroup> wgFlipWinding: u32;
var<workgroup> wgVisBase: u32;

@compute @workgroup_size(128, 1, 1)
fn cs_sw_raster_depth(
  @builtin(workgroup_id) wid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(num_workgroups) nwg: vec3u,
) {
  let swSlot = wid.y * nwg.x + wid.x;
  if (lid.x == 0u) {
    let swCnt = atomicLoad(&swMeta.swClusterCount);
    let swBase = swMeta.pad0;
    let maxVis = u_sw.dynOff.w;
    if (swSlot < swCnt && swBase + swSlot < maxVis) {
      let visSlot = (maxVis - 1u) - (swBase + swSlot);
      let pair = visList[visSlot];
      let instW = u_sw.dynOff.x + pair.x * 24u;
      let descW = u_sw.geomOff.w + pair.y * 20u;
      let packedCnt = geomSlab[descW + 16u];
      wgInstW = instW;
      wgVOff = geomSlab[descW + 14u];
      wgTOff = geomSlab[descW + 15u];
      wgVertCnt = min(packedCnt & 0xffu, 64u);
      wgTriCnt = min((packedCnt >> 8u) & 0xffu, 124u);
      wgAssetIdx = dynSlab[instW + 23u];
      wgFlipWinding = select(0u, 1u, (dynSlab[instW + 22u] & 32u) != 0u);
      wgVisBase = (visSlot + 1u) << 7u;
      wgValid = 1u;
    } else {
      wgValid = 0u;
    }
  }
  workgroupBarrier();

  // Phase 1: Transform up to 64 cluster vertices once into workgroup LDS (keep workgroupBarrier in uniform control flow!)
  if (wgValid != 0u && lid.x < wgVertCnt) {
    let gv = geomSlab[u_sw.geomOff.y + wgVOff + lid.x];
    let qb = swReadAssetQuantBounds(u_sw.dynOff.z, wgAssetIdx);
    let lp = swReadQuantPos(u_sw.geomOff.x, gv, qb.xyz, qb.w);
    let wp = swReadMat4x3Pos(wgInstW, lp);
    let clip = u_frame.viewProj * vec4f(wp, 1.0);
    if (clip.w <= 1e-5) {
      wgVertScreen[lid.x] = vec4f(0.0, 0.0, -1.0, -1.0);
    } else {
      let invW = 1.0 / clip.w;
      let ndc = clip.xyz * invW;
      let sx = (ndc.x * 0.5 + 0.5) * u_sw.screen.x;
      let sy = (0.5 - ndc.y * 0.5) * u_sw.screen.y;
      wgVertScreen[lid.x] = vec4f(sx, sy, ndc.z, clip.w);
    }
  }
  workgroupBarrier();

  // Phase 2: 1 thread per micro-triangle (<= 124 tris/cluster)
  if (wgValid == 0u || lid.x >= wgTriCnt) { return; }
  let packedTri = geomSlab[u_sw.geomOff.z + wgTOff + lid.x];
  let i0 = packedTri & 0xffu;
  let rawI1 = (packedTri >> 8u) & 0xffu;
  let rawI2 = (packedTri >> 16u) & 0xffu;
  let i1 = select(rawI1, rawI2, wgFlipWinding != 0u);
  let i2 = select(rawI2, rawI1, wgFlipWinding != 0u);
  if (i0 >= wgVertCnt || i1 >= wgVertCnt || i2 >= wgVertCnt) { return; }

  let v0 = wgVertScreen[i0];
  let v1 = wgVertScreen[i1];
  let v2 = wgVertScreen[i2];
  if (v0.w <= 0.0 || v1.w <= 0.0 || v2.w <= 0.0) { return; }

  // Viewport reject before 24.8 fixed-point conversion (prevents i32 overflow on offscreen verts)
  let fMinX = min(v0.x, min(v1.x, v2.x));
  let fMaxX = max(v0.x, max(v1.x, v2.x));
  let fMinY = min(v0.y, min(v1.y, v2.y));
  let fMaxY = max(v0.y, max(v1.y, v2.y));
  if (fMaxX < 0.5 || fMaxY < 0.5 || fMinX >= u_sw.screen.x || fMinY >= u_sw.screen.y) { return; }
  if ((fMaxX - fMinX) > ${SW_RASTER_MAX_TRI_SPAN_PX}.0 || (fMaxY - fMinY) > ${SW_RASTER_MAX_TRI_SPAN_PX}.0) { return; }

  var x0 = i32(round(v0.x * 256.0));
  var y0 = i32(round(v0.y * 256.0));
  var z0 = v0.z;
  var x1 = i32(round(v1.x * 256.0));
  var y1 = i32(round(v1.y * 256.0));
  var z1 = v1.z;
  var x2 = i32(round(v2.x * 256.0));
  var y2 = i32(round(v2.y * 256.0));
  var z2 = v2.z;

  // Signed 2x area in Y-down screen space (positive = CCW front-facing)
  var area2 = (y1 - y0) * (x2 - x0) - (x1 - x0) * (y2 - y0);
  if (area2 == 0) { return; }
  let doubleSided = (u_sw.limits.z & 1u) != 0u;
  if (area2 < 0) {
    if (!doubleSided) { return; }
    let tx = x1; x1 = x2; x2 = tx;
    let ty = y1; y1 = y2; y2 = ty;
    let tz = z1; z1 = z2; z2 = tz;
    area2 = -area2;
  }

  let minX = min(x0, min(x1, x2));
  let maxX = max(x0, max(x1, x2));
  let minY = min(y0, min(y1, y2));
  let maxY = max(y0, max(y1, y2));
  if (maxX < 128 || maxY < 128) { return; }

  let wI = i32(u_sw.dims.x);
  let hI = i32(u_sw.dims.y);
  let minPx = max(0, (minX + 127) >> 8u);
  let maxPx = min(wI - 1, (maxX - 128) >> 8u);
  let minPy = max(0, (minY + 127) >> 8u);
  let maxPy = min(hI - 1, (maxY - 128) >> 8u);
  if (minPx > maxPx || minPy > maxPy) { return; }

  // Watertight top-left fill rule biases
  let bias0 = select(-1, 0, (y2 > y1) || (y2 == y1 && x2 < x1));
  let bias1 = select(-1, 0, (y0 > y2) || (y0 == y2 && x0 < x2));
  let bias2 = select(-1, 0, (y1 > y0) || (y1 == y0 && x1 < x0));

  let invArea2 = 1.0 / f32(area2);
  let hwEarlyZ = (u_sw.limits.z & 2u) != 0u;
  let widthU = u_sw.dims.x;
  let maxHits = u_sw.limits.x;
  let visId = wgVisBase | (lid.x & 0x7fu);

  // Edge incremental deltas along X (+256) and Y (+256)
  let dx0 = (y2 - y1) * 256;
  let dx1 = (y0 - y2) * 256;
  let dx2 = (y1 - y0) * 256;
  let dy0 = -(x2 - x1) * 256;
  let dy1 = -(x0 - x2) * 256;
  let dy2 = -(x1 - x0) * 256;

  let startPX = (minPx << 8u) + 128;
  let startPY = (minPy << 8u) + 128;
  var rowE0 = (y2 - y1) * (startPX - x1) - (x2 - x1) * (startPY - y1);
  var rowE1 = (y0 - y2) * (startPX - x2) - (x0 - x2) * (startPY - y2);
  var rowE2 = (y1 - y0) * (startPX - x0) - (x1 - x0) * (startPY - y0);

  for (var py = minPy; py <= maxPy; py++) {
    var e0 = rowE0;
    var e1 = rowE1;
    var e2 = rowE2;
    let rowBase = u32(py) * widthU;
    for (var px = minPx; px <= maxPx; px++) {
      if ((e0 + bias0) >= 0 && (e1 + bias1) >= 0 && (e2 + bias2) >= 0) {
        let l0 = f32(e0) * invArea2;
        let l1 = f32(e1) * invArea2;
        let l2 = 1.0 - l0 - l1;
        let depth = l0 * z0 + l1 * z1 + l2 * z2;
        if (depth > 0.0 && depth <= 1.0) {
          var passEarlyZ = true;
          if (hwEarlyZ) {
            let hwD = textureLoad(visDepthTex, vec2i(px, py), 0);
            passEarlyZ = depth > hwD;
          }
          if (passEarlyZ) {
            let pIdx = rowBase + u32(px);
            let dBits = bitcast<u32>(depth);
            let prev = atomicMax(&swDepthBuf[pIdx], dBits);
            if (dBits >= prev) {
              let hSlot = atomicAdd(&swMeta.hitCount, 1u);
              if (hSlot < maxHits) {
                let hb = hSlot * 3u;
                swHitQueue[hb] = pIdx;
                swHitQueue[hb + 1u] = dBits;
                swHitQueue[hb + 2u] = visId;
              } else {
                atomicAdd(&swMeta.overflowCount, 1u);
              }
            }
          }
        }
      }
      e0 += dx0;
      e1 += dx1;
      e2 += dx2;
    }
    rowE0 += dy0;
    rowE1 += dy1;
    rowE2 += dy2;
  }
}
`;

// ============================================================================
// 2. Pass 2: 1D Hit-Queue VisId Resolve + Deterministic Coplanar Tie-Break + 16x16 Tile Compaction
//    6 storage buffers (<= 8), 0 textures, 0 B LDS
// ============================================================================

export const CS_SW_RASTER_VIS_WGSL = `
${SW_UNIFORMS_WGSL}
${SW_META_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> u_sw: SwRasterUniforms;
@group(0) @binding(1) var<storage, read> swDepthBuf: array<u32>;
@group(0) @binding(2) var<storage, read> swHitQueue: array<u32>;
@group(0) @binding(3) var<storage, read_write> swVisBuf: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> swTileVisited: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> swActiveTiles: array<u32>;
@group(0) @binding(6) var<storage, read_write> swMeta: SwRasterMeta;

@compute @workgroup_size(1, 1, 1)
fn cs_sw_prep_vis_dispatch() {
  let clampedHits = min(atomicLoad(&swMeta.hitCount), u_sw.limits.x);
  let groups = (clampedHits + 255u) >> 8u;
  swMeta.visDispatchZ = 1u;
  if (groups <= 65535u) {
    swMeta.visDispatchX = groups;
    swMeta.visDispatchY = 1u;
  } else {
    swMeta.visDispatchX = 65535u;
    swMeta.visDispatchY = (groups + 65534u) / 65535u;
  }
  swMeta.mergeVertCount = 6u;
  atomicStore(&swMeta.mergeInstanceCount, 0u);
  swMeta.mergeFirstVertex = 0u;
  swMeta.mergeFirstInstance = 0u;
  atomicStore(&swMeta.activeTileCount, 0u);
}

@compute @workgroup_size(256, 1, 1)
fn cs_sw_raster_vis(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(num_workgroups) nwg: vec3u,
) {
  let hitIdx = gid.y * (nwg.x * 256u) + gid.x;
  let clampedHits = min(atomicLoad(&swMeta.hitCount), u_sw.limits.x);
  if (hitIdx >= clampedHits) { return; }

  let hb = hitIdx * 3u;
  let pIdx = swHitQueue[hb];
  let dBits = swHitQueue[hb + 1u];
  let visId = swHitQueue[hb + 2u];
  if (dBits == 0u || visId == 0u) { return; }

  // Only winning depth writes visId; deterministic atomicMax breaks exact coplanar ties
  if (swDepthBuf[pIdx] == dBits) {
    atomicMax(&swVisBuf[pIdx], visId);
    let widthU = max(u_sw.dims.x, 1u);
    let px = pIdx % widthU;
    let py = pIdx / widthU;
    let tIdx = (py >> 4u) * u_sw.dims.z + (px >> 4u);
    if (tIdx < u_sw.limits.y && atomicExchange(&swTileVisited[tIdx], 1u) == 0u) {
      let slot = atomicAdd(&swMeta.mergeInstanceCount, 1u);
      if (slot < u_sw.limits.y) {
        swActiveTiles[slot] = tIdx;
        atomicAdd(&swMeta.activeTileCount, 1u);
      }
    }
  }
}
`;

// ============================================================================
// 3. Pass 3: 16x16 Tile-Masked Indirect Fullscreen VisBuffer + Depth Merge
//    3 storage buffers (<= 8), 0 textures
//    Writes `@location(0) visId: u32` -> r32uint `visTex` and `@builtin(frag_depth)` -> depth32float (`greater`)
// ============================================================================

export const FS_SW_VIS_MERGE_WGSL = `
${SW_UNIFORMS_WGSL}

@group(0) @binding(0) var<uniform> u_sw: SwRasterUniforms;
@group(0) @binding(1) var<storage, read> swDepthBuf: array<u32>;
@group(0) @binding(2) var<storage, read> swVisBuf: array<u32>;
@group(0) @binding(3) var<storage, read> swActiveTiles: array<u32>;

const TILE_CORNERS = array<vec2f, 6>(
  vec2f(0.0, 0.0),
  vec2f(1.0, 0.0),
  vec2f(0.0, 1.0),
  vec2f(1.0, 0.0),
  vec2f(1.0, 1.0),
  vec2f(0.0, 1.0),
);

@vertex
fn vs_sw_tile_merge(
  @builtin(vertex_index) vi: u32,
  @builtin(instance_index) ii: u32,
) -> @builtin(position) vec4f {
  let tIdx = swActiveTiles[ii];
  let tilesX = max(u_sw.dims.z, 1u);
  let tx = tIdx % tilesX;
  let ty = tIdx / tilesX;
  let x0 = f32(tx * 16u);
  let y0 = f32(ty * 16u);
  let x1 = min(x0 + 16.0, u_sw.screen.x);
  let y1 = min(y0 + 16.0, u_sw.screen.y);
  let c = TILE_CORNERS[min(vi, 5u)];
  let px = mix(x0, x1, c.x);
  let py = mix(y0, y1, c.y);
  let ndcX = px * u_sw.screen.z * 2.0 - 1.0;
  let ndcY = 1.0 - py * u_sw.screen.w * 2.0;
  return vec4f(ndcX, ndcY, 0.0, 1.0);
}

struct SwMergeOut {
  @location(0) visId: u32,
  @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_sw_tile_merge(@builtin(position) pos: vec4f) -> SwMergeOut {
  let px = u32(pos.x);
  let py = u32(pos.y);
  if (px >= u_sw.dims.x || py >= u_sw.dims.y) { discard; }
  let pIdx = py * u_sw.dims.x + px;
  let dBits = swDepthBuf[pIdx];
  let visId = swVisBuf[pIdx];
  if (dBits == 0u || visId == 0u) { discard; }
  return SwMergeOut(visId, bitcast<f32>(dBits));
}
`;

// ============================================================================
// SwVisRasterizer GPU Runtime Controller
// ============================================================================

const BUF_STORAGE = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.STORAGE : 0x80);
const BUF_UNIFORM = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.UNIFORM : 0x40);
const BUF_COPY_DST = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.COPY_DST : 0x08);
const BUF_COPY_SRC = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.COPY_SRC : 0x04);
const BUF_INDIRECT = (typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.INDIRECT : 0x100);

/**
 * Self-contained WebGPU 1.0 Hybrid Software VisBuffer Rasterizer controller.
 * Manages lazy screen-sized atomic depth/vis buffers, hit queue, 16x16 active-tile compaction,
 * compute/render pipelines, and `encodePasses()` into Gelatin's existing VisBuffer targets.
 */
export class SwVisRasterizer {
  /**
   * @param {GPUDevice} device
   * @param {{
   *   width?: number,
   *   height?: number,
   *   hitQueueMultiplier?: number,
   *   swPixelThresholdPx?: number,
   *   isMobileTbdr?: boolean,
   *   renderer?: any,
   *   doubleSided?: boolean,
   *   hwEarlyZ?: boolean,
   *   visFormat?: GPUTextureFormat,
   *   depthFormat?: GPUTextureFormat,
   * }} [opts]
   */
  constructor(device, opts = {}) {
    this.device = device ?? null;
    this.queue = device?.queue ?? null;
    this.width = 0;
    this.height = 0;
    this.tilesX = 0;
    this.tilesY = 0;
    this.maxHits = 0;
    this.maxTiles = 0;
    this.hitQueueMultiplier = Math.max(1, opts.hitQueueMultiplier ?? SW_DEFAULT_HIT_MULTIPLIER);
    this.pixelThresholdPx = resolveSwPixelThreshold(opts.renderer ?? null, opts);
    this.doubleSided = Boolean(opts.doubleSided);
    this.hwEarlyZ = opts.hwEarlyZ !== false;
    this.visFormat = opts.visFormat ?? 'r32uint';
    this.depthFormat = opts.depthFormat ?? 'depth32float';

    this.uniformBuf = null;
    this.splitUniformBuf = null;
    this.splitUniformBuf2 = null;
    this.metaBuf = null;
    this.indirectArgsBuf = null;
    this.hwDrawIndirectBuf = null;
    this.hwDrawIndirectBuf2 = null;
    this.splitVisListBuf = null;
    this.statsReadbackBuf = null;
    this.swDepthBuf = null;
    this.swVisBuf = null;
    this.swHitQueueBuf = null;
    this.swTileVisitedBuf = null;
    this.swActiveTilesBuf = null;

    this._uniformScratch = new ArrayBuffer(SW_UNIFORM_BYTES);
    this._uniformU32 = new Uint32Array(this._uniformScratch);
    this._uniformF32 = new Float32Array(this._uniformScratch);
    this._metaInit = new Uint32Array(SW_META_BYTES / 4);

    this._pipelinesReady = false;
    this._frameBgl = null;
    this._depthBgl = null;
    this._visBgl = null;
    this._mergeBgl = null;
    this._splitBgl = null;
    this._depthPipe = null;
    this._prepVisPipe = null;
    this._visPipe = null;
    this._mergePipe = null;
    this._splitPipe = null;
    this._prepDepthPipe = null;
    this._visBg = null;
    this._mergeBg = null;
    this._disposed = false;

    if (this.device) {
      this._initStaticBuffers();
      if ((opts.width | 0) > 0 && (opts.height | 0) > 0) {
        this.resize(opts.width | 0, opts.height | 0);
      }
    }
  }

  _initStaticBuffers() {
    if (!this.device) return;
    if (!this.uniformBuf) {
      this.uniformBuf = this.device.createBuffer({
        label: 'sw-vis-uniforms',
        size: SW_UNIFORM_BYTES,
        usage: BUF_UNIFORM | BUF_COPY_DST,
      });
    }
    if (!this.metaBuf) {
      this.metaBuf = this.device.createBuffer({
        label: 'sw-vis-meta-indirect',
        size: SW_META_BYTES,
        usage: BUF_STORAGE | BUF_INDIRECT | BUF_COPY_DST | BUF_COPY_SRC,
      });
    }
    if (!this.indirectArgsBuf) {
      this.indirectArgsBuf = this.device.createBuffer({
        label: 'sw-vis-indirect-args',
        size: SW_META_BYTES,
        usage: BUF_INDIRECT | BUF_COPY_DST,
      });
    }
  }

  _ensurePipelines() {
    if (this._pipelinesReady || !this.device) return;
    const dev = this.device;

    const STAGE_COMPUTE = typeof GPUShaderStage !== 'undefined' ? GPUShaderStage.COMPUTE : 4;
    const STAGE_VERTEX = typeof GPUShaderStage !== 'undefined' ? GPUShaderStage.VERTEX : 1;
    const STAGE_FRAGMENT = typeof GPUShaderStage !== 'undefined' ? GPUShaderStage.FRAGMENT : 2;

    this._frameBgl = dev.createBindGroupLayout({
      label: 'sw-vis-frame-bgl',
      entries: [{ binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } }],
    });

    this._depthBgl = dev.createBindGroupLayout({
      label: 'sw-vis-depth-bgl',
      entries: [
        { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: STAGE_COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: STAGE_COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: STAGE_COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: STAGE_COMPUTE, texture: { sampleType: 'depth', viewDimension: '2d' } },
      ],
    });

    this._visBgl = dev.createBindGroupLayout({
      label: 'sw-vis-resolve-bgl',
      entries: [
        { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: STAGE_COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: STAGE_COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: STAGE_COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: STAGE_COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this._mergeBgl = dev.createBindGroupLayout({
      label: 'sw-vis-merge-bgl',
      entries: [
        { binding: 0, visibility: STAGE_VERTEX | STAGE_FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: STAGE_FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: STAGE_FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: STAGE_VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    this._splitBgl = dev.createBindGroupLayout({
      label: 'sw-vis-split-bgl',
      entries: [
        { binding: 0, visibility: STAGE_COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: STAGE_COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: STAGE_COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    const depthMod = dev.createShaderModule({ label: 'sw-raster-depth', code: CS_SW_RASTER_DEPTH_WGSL });
    const visMod = dev.createShaderModule({ label: 'sw-raster-vis', code: CS_SW_RASTER_VIS_WGSL });
    const mergeMod = dev.createShaderModule({ label: 'sw-vis-merge', code: FS_SW_VIS_MERGE_WGSL });
    const splitMod = dev.createShaderModule({ label: 'sw-cluster-split', code: CS_SW_CLUSTER_SPLIT_WGSL });

    this._depthPipe = dev.createComputePipeline({
      label: 'sw-raster-depth-pipe',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this._frameBgl, this._depthBgl] }),
      compute: { module: depthMod, entryPoint: 'cs_sw_raster_depth' },
    });

    const visLayout = dev.createPipelineLayout({ bindGroupLayouts: [this._visBgl] });
    this._prepVisPipe = dev.createComputePipeline({
      label: 'sw-prep-vis-pipe',
      layout: visLayout,
      compute: { module: visMod, entryPoint: 'cs_sw_prep_vis_dispatch' },
    });
    this._visPipe = dev.createComputePipeline({
      label: 'sw-raster-vis-pipe',
      layout: visLayout,
      compute: { module: visMod, entryPoint: 'cs_sw_raster_vis' },
    });

    this._mergePipe = dev.createRenderPipeline({
      label: 'sw-vis-merge-pipe',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [this._mergeBgl] }),
      vertex: { module: mergeMod, entryPoint: 'vs_sw_tile_merge' },
      fragment: {
        module: mergeMod,
        entryPoint: 'fs_sw_tile_merge',
        targets: [{ format: this.visFormat }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: this.depthFormat,
        depthWriteEnabled: true,
        depthCompare: 'greater', // Reversed-Z composition with HW VisBuffer depth
      },
    });

    const splitLayout = dev.createPipelineLayout({ bindGroupLayouts: [this._frameBgl, this._splitBgl] });
    this._splitPipe = dev.createComputePipeline({
      label: 'sw-cluster-split-pipe',
      layout: splitLayout,
      compute: { module: splitMod, entryPoint: 'cs_sw_split_clusters' },
    });
    this._prepDepthPipe = dev.createComputePipeline({
      label: 'sw-prep-depth-pipe',
      layout: splitLayout,
      compute: { module: splitMod, entryPoint: 'cs_sw_prep_depth_dispatch' },
    });

    this._pipelinesReady = true;
  }

  /**
   * Allocate or resize screen-dependent SW buffers (`swDepthBuf`, `swVisBuf`, `swHitQueue`,
   * `swTileVisited`, `swActiveTiles`). Safe to call repeatedly; no-ops when dimensions unchanged.
   */
  resize(width, height) {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    if (w === this.width && h === this.height && this.swDepthBuf) return;

    this.width = w;
    this.height = h;
    this.tilesX = Math.max(1, (w + SW_RASTER_TILE_SIZE - 1) >> 4);
    this.tilesY = Math.max(1, (h + SW_RASTER_TILE_SIZE - 1) >> 4);
    this.maxTiles = this.tilesX * this.tilesY;
    const strideBytes = SW_HIT_STRIDE_U32 * 4;
    const rawHits = Math.max(256, w * h * this.hitQueueMultiplier);
    const limStorage = this.device?.limits?.maxStorageBufferBindingSize ?? 134_217_728;
    const limBuf = this.device?.limits?.maxBufferSize ?? 268_435_456;
    const maxHitBytes = Math.max(256 * strideBytes, Math.min(limStorage, limBuf));
    const maxAllowedHits = Math.floor(maxHitBytes / strideBytes);
    if (rawHits > maxAllowedHits) {
      this.maxHits = maxAllowedHits;
      warnOnce(
        `SwVisRasterizer hit queue for ${w}x${h} (${((rawHits * strideBytes) / 1048576).toFixed(1)} MiB) ` +
        `exceeds device limit (${(maxHitBytes / 1048576).toFixed(1)} MiB); clamped to ${maxAllowedHits} hits.`,
      );
    } else {
      this.maxHits = rawHits;
    }

    if (!this.device) return;
    this._initStaticBuffers();
    this._destroyScreenBuffers();

    const dev = this.device;
    const pxBytes = w * h * 4;
    const hitBytes = this.maxHits * strideBytes;
    const tileBytes = this.maxTiles * 4;

    this.swDepthBuf = dev.createBuffer({ label: 'sw-vis-depth', size: pxBytes, usage: BUF_STORAGE | BUF_COPY_DST });
    this.swVisBuf = dev.createBuffer({ label: 'sw-vis-id', size: pxBytes, usage: BUF_STORAGE | BUF_COPY_DST });
    this.swHitQueueBuf = dev.createBuffer({ label: 'sw-vis-hit-queue', size: hitBytes, usage: BUF_STORAGE | BUF_COPY_DST });
    this.swTileVisitedBuf = dev.createBuffer({ label: 'sw-vis-tile-visited', size: tileBytes, usage: BUF_STORAGE | BUF_COPY_DST });
    this.swActiveTilesBuf = dev.createBuffer({ label: 'sw-vis-active-tiles', size: tileBytes, usage: BUF_STORAGE | BUF_COPY_DST });

    this._visBg = null;
    this._mergeBg = null;
  }

  /**
   * Pack `SwRasterUniforms` (`80 B`) matching `CS_SW_RASTER_DEPTH_WGSL` / `CS_SW_RASTER_VIS_WGSL` / `FS_SW_VIS_MERGE_WGSL`.
   */
  packUniforms(params = {}) {
    const u = this._uniformU32;
    const f = this._uniformF32;
    const gOff = params.geomOff ?? [0, 0, 0, 0];
    const dOff = params.dynOff ?? [0, 0, 0, 65536];
    const w = this.width || Math.max(1, params.width | 0);
    const h = this.height || Math.max(1, params.height | 0);
    const tx = this.tilesX || Math.max(1, (w + 15) >> 4);
    const ty = this.tilesY || Math.max(1, (h + 15) >> 4);
    const maxHits = this.maxHits || Math.max(256, w * h * this.hitQueueMultiplier);
    const maxTiles = this.maxTiles || (tx * ty);

    u[0] = gOff[0] >>> 0;
    u[1] = gOff[1] >>> 0;
    u[2] = gOff[2] >>> 0;
    u[3] = gOff[3] >>> 0;

    u[4] = dOff[0] >>> 0;
    u[5] = dOff[1] >>> 0;
    u[6] = dOff[2] >>> 0;
    u[7] = (params.maxVisClusters ?? dOff[3] ?? 65536) >>> 0;

    f[8] = w;
    f[9] = h;
    f[10] = 1.0 / w;
    f[11] = 1.0 / h;

    u[12] = w >>> 0;
    u[13] = h >>> 0;
    u[14] = tx >>> 0;
    u[15] = ty >>> 0;

    const flags =
      ((params.doubleSided ?? this.doubleSided) ? SW_FLAG_DOUBLE_SIDED : 0) |
      ((params.hwEarlyZ ?? this.hwEarlyZ) ? SW_FLAG_HW_EARLY_Z : 0);

    u[16] = maxHits >>> 0;
    u[17] = maxTiles >>> 0;
    u[18] = flags >>> 0;
    f[19] = params.pixelThresholdPx ?? this.pixelThresholdPx;

    return this._uniformScratch;
  }

  /**
   * Encode all three SW VisBuffer passes (Clear -> Depth Compute -> Prep + VisId Compute -> Tile Merge Render)
   * into an active `GPUCommandEncoder`.
   *
   * @param {GPUCommandEncoder} encoder
   * @param {{
   *   frameBuffer: GPUBuffer,
   *   geomSlabBuffer: GPUBuffer,
   *   dynSlabBuffer: GPUBuffer,
   *   visListBuffer: GPUBuffer,
   *   visTexView: GPUTextureView,
   *   visDepthTexView: GPUTextureView,
   *   width?: number,
   *   height?: number,
   *   geomOff?: number[],
   *   dynOff?: number[],
   *   maxVisClusters?: number,
   *   swClusterCount?: number,
   *   indirectDepthDispatch?: boolean,
   *   doubleSided?: boolean,
   *   hwEarlyZ?: boolean,
   * }} params
   */
  /**
   * Partition GPU-culled `srcVisListBuffer` into HW (`dstVisList[0..hwCount-1]`) and
   * SW (`dstVisList[maxVis-1-swSlot]`) ends using screen-diameter threshold (24 px desktop / 8 px mobile).
   * Uses pure GPU-to-GPU buffer copies (0 CPU stalls) for `inCount` and `hwClusterCount`.
   */
  encodeSplitPass(encoder, params) {
    if (this._disposed || !this.device || typeof encoder?.copyBufferToBuffer !== 'function') return null;
    const w = params.width ?? this.width;
    const h = params.height ?? this.height;
    if (w > 0 && h > 0 && (w !== this.width || h !== this.height || !this.swDepthBuf)) {
      this.resize(w, h);
    }
    if (!this.swDepthBuf) return null;
    this._ensurePipelines();

    const isPass2 = Boolean(params.pass2);
    const dev = this.device;
    if (!this.splitUniformBuf) {
      this.splitUniformBuf = dev.createBuffer({
        label: 'sw-vis-split-uniforms',
        size: SW_UNIFORM_BYTES,
        usage: BUF_UNIFORM | BUF_COPY_DST,
      });
    }
    if (isPass2 && !this.splitUniformBuf2) {
      this.splitUniformBuf2 = dev.createBuffer({
        label: 'sw-vis-split-uniforms-p2',
        size: SW_UNIFORM_BYTES,
        usage: BUF_UNIFORM | BUF_COPY_DST,
      });
    }
    if (!this.hwDrawIndirectBuf) {
      this.hwDrawIndirectBuf = dev.createBuffer({
        label: 'sw-vis-hw-draw-indirect',
        size: 16,
        usage: BUF_INDIRECT | BUF_COPY_DST,
      });
    }
    if (isPass2 && !this.hwDrawIndirectBuf2) {
      this.hwDrawIndirectBuf2 = dev.createBuffer({
        label: 'sw-vis-hw-draw-indirect-p2',
        size: 16,
        usage: BUF_INDIRECT | BUF_COPY_DST,
      });
    }
    const visBytes = Math.max(256, params.srcVisListBuffer?.size ?? (params.maxVisClusters ?? 65536) * 8);
    if (!this.splitVisListBuf || this.splitVisListBuf.size < visBytes) {
      this.splitVisListBuf?.destroy?.();
      this.splitVisListBuf = dev.createBuffer({
        label: 'sw-vis-split-list',
        size: visBytes,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
    }

    const splitUni = isPass2 ? this.splitUniformBuf2 : this.splitUniformBuf;
    const hwDrawInd = isPass2 ? this.hwDrawIndirectBuf2 : this.hwDrawIndirectBuf;
    const uBuf = this.packUniforms(params);
    // Clear dims.y/z/w (srcBase, hwBase, swBase) before GPU-side copies patch them.
    this._uniformU32[13] = 0;
    this._uniformU32[14] = 0;
    this._uniformU32[15] = 0;
    this.queue?.writeBuffer(splitUni, 0, uBuf);
    if (isPass2) {
      // Pass 2: append rescued clusters into the disjoint gap [hw1 .. maxVis-sw1-1] of splitVisListBuf!
      encoder.copyBufferToBuffer(params.srcDrawIndirectBuffer, 16, hwDrawInd, 0, 16);
      encoder.copyBufferToBuffer(params.srcDrawIndirectBuffer, 20, splitUni, 48, 4); // dims.x = ic2
      encoder.copyBufferToBuffer(params.srcDrawIndirectBuffer, 4, splitUni, 52, 4);  // dims.y = srcBase = ic1
      encoder.copyBufferToBuffer(this.metaBuf, 52, splitUni, 56, 4);                 // dims.z = hwBase = hw1
      encoder.copyBufferToBuffer(this.metaBuf, 12, splitUni, 60, 4);                 // dims.w = swBase = sw1
      if (params.pass2BaseUniformBuffer) {
        encoder.copyBufferToBuffer(this.metaBuf, 52, params.pass2BaseUniformBuffer, params.pass2BaseUniformOffset ?? 0, 4);
      }
    } else {
      // Pass 1: copy 16B drawIndirect template -> hwDrawIndirectBuf, live visible count (offset 4) -> dims.x (offset 48)
      encoder.copyBufferToBuffer(params.srcDrawIndirectBuffer, 0, hwDrawInd, 0, 16);
      encoder.copyBufferToBuffer(params.srcDrawIndirectBuffer, 4, splitUni, 48, 4);
    }
    encoder.clearBuffer(this.metaBuf);

    const frameBg = dev.createBindGroup({
      label: 'sw-vis-split-frame-bg',
      layout: this._frameBgl,
      entries: [{ binding: 0, resource: { buffer: params.frameBuffer } }],
    });
    const splitBg = dev.createBindGroup({
      label: 'sw-vis-split-bg',
      layout: this._splitBgl,
      entries: [
        { binding: 0, resource: { buffer: splitUni } },
        { binding: 1, resource: { buffer: params.geomSlabBuffer } },
        { binding: 2, resource: { buffer: params.dynSlabBuffer } },
        { binding: 3, resource: { buffer: params.srcVisListBuffer } },
        { binding: 4, resource: { buffer: this.splitVisListBuf } },
        { binding: 5, resource: { buffer: this.metaBuf } },
      ],
    });

    const maxVis = params.maxVisClusters ?? (visBytes >>> 3);
    const maxIn = Math.min(params.maxInputClusters ?? maxVis, maxVis);
    const groups = Math.max(1, Math.ceil(maxIn / 64));
    const gx = groups <= 65535 ? groups : 65535;
    const gy = groups <= 65535 ? 1 : Math.ceil(groups / 65535);

    const ps = encoder.beginComputePass({ label: isPass2 ? 'sw-vis-split-clusters-p2' : 'sw-vis-split-clusters' });
    ps.setBindGroup(0, frameBg);
    ps.setBindGroup(1, splitBg);
    ps.setPipeline(this._splitPipe);
    ps.dispatchWorkgroups(gx, gy, 1);
    ps.setPipeline(this._prepDepthPipe);
    ps.dispatchWorkgroups(1, 1, 1);
    ps.end();

    // Patch HW indirect draw instanceCount (offset 4) from swMeta.hwClusterCount (offset 52)
    encoder.copyBufferToBuffer(this.metaBuf, 52, hwDrawInd, 4, 4);
    return { visListBuffer: this.splitVisListBuf, hwDrawIndirectBuffer: hwDrawInd };
  }

  /** Async GPU readback of last frame's `SwRasterMeta` counters (`{ hwClusterCount, swClusterCount, hitCount, activeTileCount, overflowCount }`). */
  async readStats() {
    if (this._disposed || !this.device || !this.metaBuf) return null;
    const MAP_READ = typeof GPUMapMode !== 'undefined' ? GPUMapMode.READ : 1;
    const BUF_MAP_READ = typeof GPUBufferUsage !== 'undefined' ? GPUBufferUsage.MAP_READ : 1;
    if (!this.statsReadbackBuf) {
      this.statsReadbackBuf = this.device.createBuffer({
        label: 'sw-vis-stats-readback',
        size: SW_META_BYTES,
        usage: BUF_MAP_READ | BUF_COPY_DST,
      });
    }
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.metaBuf, 0, this.statsReadbackBuf, 0, SW_META_BYTES);
    this.queue.submit([enc.finish()]);
    await this.statsReadbackBuf.mapAsync(MAP_READ);
    const u = new Uint32Array(this.statsReadbackBuf.getMappedRange(0, SW_META_BYTES).slice(0));
    this.statsReadbackBuf.unmap();
    return {
      swDispatch: [u[0], u[1], u[2]],
      swClusterCount: u[3],
      visDispatch: [u[4], u[5], u[6]],
      hitCount: u[7],
      mergeInstanceCount: u[9],
      overflowCount: u[12],
      hwClusterCount: u[13],
      activeTileCount: u[14],
    };
  }

  encodePasses(encoder, params) {
    if (this._disposed || !this.device) return false;
    const w = params.width ?? this.width;
    const h = params.height ?? this.height;
    if (w > 0 && h > 0 && (w !== this.width || h !== this.height || !this.swDepthBuf)) {
      this.resize(w, h);
    }
    if (!this.swDepthBuf) return false;

    this._ensurePipelines();

    // Update uniforms
    const uBuf = this.packUniforms(params);
    this.queue?.writeBuffer(this.uniformBuf, 0, uBuf);

    // Optional CPU-seeded SW cluster count (when not preceded by GPU `cs_sw_split_clusters`)
    if (!params.indirectDepthDispatch) {
      const swCnt = Math.max(0, params.swClusterCount | 0);
      if (swCnt === 0) return false;
      const m = this._metaInit;
      m.fill(0);
      if (swCnt <= 65535) {
        m[0] = swCnt;
        m[1] = 1;
      } else {
        m[0] = 65535;
        m[1] = Math.ceil(swCnt / 65535);
      }
      m[2] = 1;
      m[3] = swCnt >>> 0;
      m[8] = 6; // mergeVertCount
      this.queue?.writeBuffer(this.metaBuf, 0, m);
    }

    // Native DMA clears (zero shader overhead, guaranteed clean state after resize or overflow)
    encoder.clearBuffer(this.swDepthBuf);
    encoder.clearBuffer(this.swVisBuf);
    encoder.clearBuffer(this.swTileVisitedBuf);

    const dev = this.device;
    const frameBg = dev.createBindGroup({
      label: 'sw-vis-frame-bg',
      layout: this._frameBgl,
      entries: [{ binding: 0, resource: { buffer: params.frameBuffer } }],
    });
    const depthBg = dev.createBindGroup({
      label: 'sw-vis-depth-bg',
      layout: this._depthBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: params.geomSlabBuffer } },
        { binding: 2, resource: { buffer: params.dynSlabBuffer } },
        { binding: 3, resource: { buffer: params.visListBuffer } },
        { binding: 4, resource: { buffer: this.swDepthBuf } },
        { binding: 5, resource: { buffer: this.swHitQueueBuf } },
        { binding: 6, resource: { buffer: this.metaBuf } },
        { binding: 7, resource: params.visDepthTexView },
      ],
    });

    if (!this._visBg) {
      this._visBg = dev.createBindGroup({
        label: 'sw-vis-resolve-bg',
        layout: this._visBgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.swDepthBuf } },
          { binding: 2, resource: { buffer: this.swHitQueueBuf } },
          { binding: 3, resource: { buffer: this.swVisBuf } },
          { binding: 4, resource: { buffer: this.swTileVisitedBuf } },
          { binding: 5, resource: { buffer: this.swActiveTilesBuf } },
          { binding: 6, resource: { buffer: this.metaBuf } },
        ],
      });
    }
    if (!this._mergeBg) {
      this._mergeBg = dev.createBindGroup({
        label: 'sw-vis-merge-bg',
        layout: this._mergeBgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.swDepthBuf } },
          { binding: 2, resource: { buffer: this.swVisBuf } },
          { binding: 3, resource: { buffer: this.swActiveTilesBuf } },
        ],
      });
    }

    const hasCopy = typeof encoder.copyBufferToBuffer === 'function' && Boolean(this.indirectArgsBuf);
    const indBuf = hasCopy ? this.indirectArgsBuf : this.metaBuf;

    // Pass 1: Depth-only atomicMax micro-triangle rasterizer (copy meta -> non-storage indirectArgsBuf for strict Dawn WebGPU 1.0 legality!)
    if (hasCopy) encoder.copyBufferToBuffer(this.metaBuf, 0, this.indirectArgsBuf, 0, 16);
    const p1 = encoder.beginComputePass({ label: 'sw-vis-pass1-depth' });
    p1.setPipeline(this._depthPipe);
    p1.setBindGroup(0, frameBg);
    p1.setBindGroup(1, depthBg);
    p1.dispatchWorkgroupsIndirect(indBuf, 0);
    p1.end();

    // Pass 2: Indirect dispatch prep -> copy -> Hit-Queue VisId tie-break + 16x16 active-tile compaction
    if (hasCopy) {
      const p2a = encoder.beginComputePass({ label: 'sw-vis-pass2a-prep' });
      p2a.setPipeline(this._prepVisPipe);
      p2a.setBindGroup(0, this._visBg);
      p2a.dispatchWorkgroups(1, 1, 1);
      p2a.end();
      encoder.copyBufferToBuffer(this.metaBuf, 16, this.indirectArgsBuf, 16, 16);
      const p2b = encoder.beginComputePass({ label: 'sw-vis-pass2b-vis' });
      p2b.setPipeline(this._visPipe);
      p2b.setBindGroup(0, this._visBg);
      p2b.dispatchWorkgroupsIndirect(this.indirectArgsBuf, 16);
      p2b.end();
      encoder.copyBufferToBuffer(this.metaBuf, 32, this.indirectArgsBuf, 32, 16);
    } else {
      const p2 = encoder.beginComputePass({ label: 'sw-vis-pass2-vis' });
      p2.setPipeline(this._prepVisPipe);
      p2.setBindGroup(0, this._visBg);
      p2.dispatchWorkgroups(1, 1, 1);
      p2.setPipeline(this._visPipe);
      p2.setBindGroup(0, this._visBg);
      p2.dispatchWorkgroupsIndirect(this.metaBuf, 16);
      p2.end();
    }

    // Pass 3: 16x16 tile-masked indirect merge into HW r32uint visTex + depth32float (Reversed-Z greater)
    const p3 = encoder.beginRenderPass({
      label: 'sw-vis-pass3-merge',
      colorAttachments: [{
        view: params.visTexView,
        loadOp: 'load',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: params.visDepthTexView,
        depthLoadOp: 'load',
        depthStoreOp: 'store',
      },
    });
    p3.setPipeline(this._mergePipe);
    p3.setBindGroup(0, this._mergeBg);
    p3.drawIndirect(indBuf, 32);
    p3.end();

    return true;
  }

  _destroyScreenBuffers() {
    this.swDepthBuf?.destroy?.();
    this.swVisBuf?.destroy?.();
    this.swHitQueueBuf?.destroy?.();
    this.swTileVisitedBuf?.destroy?.();
    this.swActiveTilesBuf?.destroy?.();
    this.swDepthBuf = null;
    this.swVisBuf = null;
    this.swHitQueueBuf = null;
    this.swTileVisitedBuf = null;
    this.swActiveTilesBuf = null;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._destroyScreenBuffers();
    this.uniformBuf?.destroy?.();
    this.splitUniformBuf?.destroy?.();
    this.splitUniformBuf2?.destroy?.();
    this.metaBuf?.destroy?.();
    this.indirectArgsBuf?.destroy?.();
    this.hwDrawIndirectBuf?.destroy?.();
    this.hwDrawIndirectBuf2?.destroy?.();
    this.splitVisListBuf?.destroy?.();
    this.statsReadbackBuf?.destroy?.();
    this.uniformBuf = null;
    this.splitUniformBuf = null;
    this.splitUniformBuf2 = null;
    this.metaBuf = null;
    this.indirectArgsBuf = null;
    this.hwDrawIndirectBuf = null;
    this.hwDrawIndirectBuf2 = null;
    this.splitVisListBuf = null;
    this.statsReadbackBuf = null;
    this._visBg = null;
    this._mergeBg = null;
  }
}
