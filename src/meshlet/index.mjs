// @gelatin/engine/meshlet — Late-2026 Virtual Geometry & Cluster-LOD DAG Runtime:
//   - Real Cluster LOD DAG via `#![no_std]` SIMD128 `crates/gelatin-meshlet` WASM / Blob Worker + JS fallback
//   - Quantised 16 B/vert + u8x3 Multi-Slab GPU Storage Pools (respects mobile 128 MiB limit)
//   - Single-Dispatch `var<workgroup>` 8-Way Group-BVH Traversal + Workgroup-Compacted Atomics (`G4_STATS`)
//   - Two-Pass Auto-Thresholded Hi-Z Occlusion Culling (persistent visibility bitmask + 2-pass `var<workgroup>` HZB)
//   - Lazy Desktop Fragment Depth-Equal `r32uint` VisBuffer (`visbuffer.mjs`) + Mobile TBDR 1x Forward
//   - Lazy Phase 5 Unique-Geometry DAG-Page Streaming (`stream.mjs`)
// 100% Baseline WebGPU 1.0 legal (<= 8 storage buffers/stage, <= 16 sampled textures/stage, <= 16 KB workgroup mem).

import { COMMON_WGSL, PBR_SHADING_INCLUDE_WGSL, materialTraits, injectDdgiWgsl } from '../gpu/pbr-include.mjs';
import { extractReversedZFrustumPlanes } from '../gpu/frustum.mjs';
import { packMaterialGpu } from '../gpu/material-pack.mjs';
import {
  ANYTHING, clamp, mat4, normalizeMaterial, normalizeTransform, numberFrom, oneOf,
  parseColorLinear, readOptions, resolveUniquePickId, TEXTURE_SLOTS, warnOnce, warnUnknownKeys,
} from '../core/index.mjs';
import {
  MESHLET_DESC_BYTES,
  MESHLET_QVERT_BYTES,
  MESHLET_BVH_BYTES,
  MESHLET_INSTANCE_BYTES,
  ROOT_PARENT_ERROR,
  DEFAULT_MAX_SLAB_BYTES,
  buildClodHierarchy,
  buildMeshletHierarchyAsync,
  primeMeshletWasm,
  computeSmoothNormals,
  computeMeshContentHash,
  openMeshletCache,
  packMultiSlabAssets,
} from './clod.mjs';

export {
  MESHLET_DESC_BYTES,
  MESHLET_QVERT_BYTES,
  MESHLET_BVH_BYTES,
  MESHLET_INSTANCE_BYTES,
  DEFAULT_MAX_SLAB_BYTES,
  buildMeshletHierarchyAsync,
  primeMeshletWasm,
  computeMeshContentHash,
  openMeshletCache,
  packMultiSlabAssets,
};

const MAX_VISIBLE_CLUSTERS = 1 << 20;
const MAX_WORK_QUEUE_TILES = 1 << 20;
const DEFAULT_HIZ_MIN_CLUSTERS = 500;
const DEFAULT_BVH_MIN_CLUSTERS = 128;
const GIANT_SINGLE_INSTANCE_BVH_THRESHOLD = 8192;
const len3 = (x, y, z) => Math.sqrt(x * x + y * y + z * z);
const prevPow2 = (n) => { let p = 1; while ((p << 1) <= n) p <<= 1; return p; };

// Lazy dynamic chunk loaders (0 KB in base @gelatin/engine/meshlet bundle; clear promise on rejection so retries succeed `32.09`!)
let _visBufMod = null, _visBufProm = null;
let _streamMod = null, _streamProm = null;
let _dagMod = null, _dagProm = null;
export function loadVisBufferModule() {
  return _visBufMod ? Promise.resolve(_visBufMod) : (_visBufProm ??= import('./visbuffer.mjs').then((m) => (_visBufMod = m), (e) => { _visBufProm = null; throw e; }));
}
export function loadMeshletStreamingModule() {
  return _streamMod ? Promise.resolve(_streamMod) : (_streamProm ??= import('./stream.mjs').then((m) => (_streamMod = m), (e) => { _streamProm = null; throw e; }));
}
export function loadDagStreamerModule() {
  return _dagMod ? Promise.resolve(_dagMod) : (_dagProm ??= import('./dag-streamer.mjs').then((m) => (_dagMod = m), (e) => { _dagProm = null; throw e; }));
}

/**
 * Build a real Cluster LOD DAG with 8-way group BVH, exact S^2 normal cones, un-inflated QEM errors,
 * 16 B/vert + u8x3 quantized buffers, and a 1-5% coarse CWBVH BLAS proxy (`asset.getBlasProxy()`).
 */
export function buildMeshletHierarchy(mesh, settings = {}) {
  return buildClodHierarchy(mesh, settings);
}

// ============================================================================
// Camera, Instances & Batch Bounds
// ============================================================================

function readCamera(camera, width, height) {
  const cam = camera ?? {}, v = cam.view;
  const eye = cam.pos ?? cam.position ?? cam.eye ?? (v ? [0, 4, 8].map((o) => -(v[o] * v[12] + v[o + 1] * v[13] + v[o + 2] * v[14])) : [0, 3, 10]);
  const given = cam.fovY ?? cam.fov ?? 48, fov = given > 3.2 ? (given * Math.PI) / 180 : given, near = cam.near ?? 0.05;
  const vp = cam.viewProjReversedZ ?? cam.viewProj ?? mat4.multiply(
    cam.projReversedZ ?? cam.proj ?? mat4.perspectiveReversedZ(fov, Math.max(1, width) / Math.max(1, height), near, cam.far ?? 1500),
    v ?? mat4.lookAt(eye, cam.target ?? cam.lookAt ?? [0, 0, 0], cam.up ?? [0, 1, 0]),
  );
  const isOrtho = len3(vp[3], vp[7], vp[11]) < 1e-5 && Math.abs(vp[15]) > 1e-5, fy = len3(vp[1], vp[5], vp[9]);
  return { vp, eye, near, isOrtho, projScale: fy > 1e-7 ? (height / 2) * fy : height / (2 * Math.tan(fov / 2)) };
}

const pack4x8Unorm = (a, b, c, d) => [a, b, c, d].reduce((n, v, i) => n | (Math.round(clamp(v, 0, 1) * 255) << (i * 8)), 0) >>> 0;

const INSTANCE_KEYS = [
  'id', 'assetIndex', 'pos', 'rot', 'quat', 'scale', 'matrix',
  'materialIndex', 'materialId', 'color', 'roughness', 'metallic',
  'pickId', 'errorScale', 'lodBias', 'disableConeCull',
];

function packInstancesBatch(assets, assetStarts, list, hasOwnMats = false, runtimeId = 'meshlet') {
  const arr = list ?? [{}];
  const buf = new ArrayBuffer(Math.max(1, arr.length) * MESHLET_INSTANCE_BYTES);
  const f32 = new Float32Array(buf), u32 = new Uint32Array(buf);
  const pos64 = new Float64Array(Math.max(1, arr.length) * 3);
  const largestLod = assets.map((a) => Math.max(a.stats.lod0Meshlets ?? 0, ...(a.lodRanges ?? []).map((l) => l.count)) || a.stats.totalMeshlets);
  const materials = new Uint32Array(arr.length), picks = new Map(), used = new Set();
  let work = 0, maxWorkTiles = 0, maxVisibleClusters = 0, lod0Tris = 0;

  for (let i = 0; i < arr.length; i++) {
    const inst = arr[i] ?? {}, aIdx = inst.assetIndex ?? 0, where = `meshlet instance ${inst.id ?? i}`;
    if (!assets[aIdx]) throw new RangeError(`[Gelatin] Meshlet instance ${i} has invalid assetIndex=${aIdx} (valid range: 0..${assets.length - 1}).`);
    warnUnknownKeys(inst, INSTANCE_KEYS, where);
    const mc = assets[aIdx].stats.totalMeshlets;
    const m = normalizeTransform(inst, null, where).matrix, o = i * 24;
    const s0 = len3(m[0], m[1], m[2]), s1 = len3(m[4], m[5], m[6]), s2 = len3(m[8], m[9], m[10]);
    const maxS = Math.max(s0, s1, s2, 1e-6), minS = Math.min(s0, s1, s2);
    const aspect = minS > 1e-6 ? maxS / minS : 1e6;
    const orth = Math.abs(m[0] * m[4] + m[1] * m[5] + m[2] * m[6]) + Math.abs(m[0] * m[8] + m[1] * m[9] + m[2] * m[10]) + Math.abs(m[4] * m[8] + m[5] * m[9] + m[6] * m[10]);
    const isSheared = orth > maxS * maxS * 0.02;
    const det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]);
    const material = inst.materialIndex ?? inst.materialId;
    const col = parseColorLinear(inst.color, null, where);
    const hasRough = inst.roughness != null, hasMetal = inst.metallic != null;
    const flags =
      ((det < 0 || aspect > 2.5 || isSheared || inst.disableConeCull) ? 1 : 0) |
      (col ? 2 : 0) | (hasRough ? 4 : 0) | (hasMetal ? 8 : 0) |
      (!hasOwnMats && material == null && (col || hasRough || hasMetal) ? 16 : 0) |
      (det < 0 ? 32 : 0);
    const id = inst.id != null ? String(inst.id) : `${runtimeId}_${i}`;
    const pickId = resolveUniquePickId(`${runtimeId}:${i}:${id}`, used, inst.pickId ?? null);
    picks.set(pickId, { id, instanceIndex: i });
    if (material != null && !(Number.isInteger(material) && material >= 0)) {
      warnOnce(`${where}: a material is given by its place in the list, not by ${JSON.stringify(material)}. The first one is used.`);
    }
    materials[i] = material ?? 0;
    const rawPos = inst.matrix?.length >= 16 ? [inst.matrix[12], inst.matrix[13], inst.matrix[14]] : inst.pos;
    pos64[i * 3] = Number(rawPos?.[0] ?? m[12] ?? 0);
    pos64[i * 3 + 1] = Number(rawPos?.[1] ?? m[13] ?? 0);
    pos64[i * 3 + 2] = Number(rawPos?.[2] ?? m[14] ?? 0);
    f32.set([m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14], maxS, inst.errorScale ?? 1, inst.lodBias ?? 0, aspect], o);
    u32.set([
      assetStarts[aIdx], mc, materials[i], pickId,
      pack4x8Unorm(...(col ?? [1, 1, 1]), hasRough ? clamp(Number(inst.roughness), 0.03, 0.98) : 0.42),
      pack4x8Unorm(hasMetal ? Number(inst.metallic) : 0, 0, 0, 0),
      flags, aIdx,
    ], o + 16);
    work += mc;
    lod0Tris += assets[aIdx].stats.lod0Tris ?? assets[aIdx].stats.lod0Triangles ?? 0;
    maxWorkTiles += Math.ceil(largestLod[aIdx] / 64);
    maxVisibleClusters += largestLod[aIdx];
  }
  return { buf, f32, u32, pos64, count: arr.length, totalWork: work, maxWorkTiles, maxVisibleClusters, lod0Tris, picks, materials, usedMaterials: [...new Set(materials)] };
}

function computeBatchWorldBounds(assets, batchData) {
  let mnX = Infinity, mnY = Infinity, mnZ = Infinity, mxX = -Infinity, mxY = -Infinity, mxZ = -Infinity;
  const f = batchData.f32, u = batchData.u32;
  for (let i = 0; i < batchData.count; i++) {
    const o = i * 24, a = assets[u[o + 23]];
    const bc = a.bounds.center, br = a.bounds.radius * f[o + 12];
    const wx = f[o] * bc[0] + f[o + 1] * bc[1] + f[o + 2] * bc[2] + f[o + 3];
    const wy = f[o + 4] * bc[0] + f[o + 5] * bc[1] + f[o + 6] * bc[2] + f[o + 7];
    const wz = f[o + 8] * bc[0] + f[o + 9] * bc[1] + f[o + 10] * bc[2] + f[o + 11];
    if (wx - br < mnX) mnX = wx - br; if (wx + br > mxX) mxX = wx + br;
    if (wy - br < mnY) mnY = wy - br; if (wy + br > mxY) mxY = wy + br;
    if (wz - br < mnZ) mnZ = wz - br; if (wz + br > mxZ) mxZ = wz + br;
  }
  if (!Number.isFinite(mnX)) return null;
  return {
    center: [(mnX + mxX) * 0.5, (mnY + mxY) * 0.5, (mnZ + mxZ) * 0.5],
    radius: Math.max(0.05, len3((mxX - mnX) * 0.5, (mxY - mnY) * 0.5, (mxZ - mnZ) * 0.5)),
  };
}

// ============================================================================
// CPU Reference Evaluator (True CLOD DAG 8-Way Group-BVH Cut + S^2 Cone Cull)
// ============================================================================

const CUT_SETTINGS = /* @__PURE__ */ (() => ({
  errorThresholdPx: numberFrom(0), enableConeCull: ANYTHING, enableFrustumCull: ANYTHING,
  enableLodCut: ANYTHING, forcedLod: numberFrom(-1, 11), maxDrawDist: numberFrom(0),
  cullMode: oneOf(['none', 'front', 'back']),
}))();

export function evaluateMeshletCutCPU(assetOrAssets, instances = [{}], camera = {}, settings = {}) {
  const opts = readOptions(settings, { ...CUT_SETTINGS, width: numberFrom(1), height: numberFrom(1) }, 'evaluateMeshletCutCPU');
  const assets = Array.isArray(assetOrAssets) ? assetOrAssets : [assetOrAssets];
  const width = camera.width ?? opts.width ?? 1280, height = camera.height ?? opts.height ?? 720;
  const { vp, eye: camPos, isOrtho, projScale } = readCamera(camera, width, height);
  const planes = new Float32Array(24);
  extractReversedZFrustumPlanes(vp, planes);

  const thresh = opts.errorThresholdPx ?? 1.5;
  const cullMode = opts.cullMode ?? 'back';
  const useFrustum = opts.enableFrustumCull !== false;
  const useCone = opts.enableConeCull !== false && cullMode === 'back' && !isOrtho;
  const useLod = opts.enableLodCut !== false;
  const forcedLod = opts.forcedLod != null ? (opts.forcedLod | 0) : -1;
  const maxDrawDist = opts.maxDrawDist ?? 0;

  const assetStarts = new Uint32Array(assets.length);
  let cursorM = 0, maxLods = 1;
  for (let a = 0; a < assets.length; a++) {
    assetStarts[a] = cursorM;
    cursorM += assets[a].stats.totalMeshlets;
    if (assets[a].stats.lodLevels > maxLods) maxLods = assets[a].stats.lodLevels;
  }
  const batch = packInstancesBatch(assets, assetStarts, instances);
  const iF32 = batch.f32, iU32 = batch.u32;

  const visible = [];
  const perLodVisible = new Array(maxLods).fill(0);
  const perLodTriangles = new Array(maxLods).fill(0);
  let visibleTriangles = 0, culledFrustum = 0, culledCone = 0, culledLod = 0, bvhNodesVisited = 0;
  const stack = new Int32Array(512);

  const projError = (err, wx, wy, wz, wr, errScale) => {
    if (err >= ROOT_PARENT_ERROR * 0.5) return 1e30;
    const dist = len3(wx - camPos[0], wy - camPos[1], wz - camPos[2]);
    const denom = isOrtho ? 1.0 : Math.max(dist - wr, 0.05);
    return ((err * errScale) / denom) * projScale;
  };
  const projErrorMin = (err, wx, wy, wz, wr, errScale) => {
    if (err >= ROOT_PARENT_ERROR * 0.5) return 1e30;
    const dist = len3(wx - camPos[0], wy - camPos[1], wz - camPos[2]);
    const denom = isOrtho ? 1.0 : Math.max(dist + wr, 0.05);
    return ((err * errScale) / denom) * projScale;
  };

  const outFrust = (x, y, z, r) => {
    if (!useFrustum) return false;
    for (let p = 0; p < 6; p++) if (planes[p * 4] * x + planes[p * 4 + 1] * y + planes[p * 4 + 2] * z + planes[p * 4 + 3] < -r) return true;
    return false;
  };
  for (let ii = 0; ii < batch.count; ii++) {
    const io = ii * 24;
    const aIdx = iU32[io + 23];
    const asset = assets[aIdx];
    const mF = asset.meshletDescriptors, mU = asset.meshletDescriptorsU32;
    const mc = asset.stats.totalMeshlets;
    const lrs = asset.lodRanges ?? [{ start: 0, count: mc, minErr: 0, maxParentErr: ROOT_PARENT_ERROR }];
    const maxAssetLod = Math.max(0, lrs.length - 1);
    const m00 = iF32[io], m01 = iF32[io + 1], m02 = iF32[io + 2], tx = iF32[io + 3];
    const m10 = iF32[io + 4], m11 = iF32[io + 5], m12 = iF32[io + 6], ty = iF32[io + 7];
    const m20 = iF32[io + 8], m21 = iF32[io + 9], m22 = iF32[io + 10], tz = iF32[io + 11];
    const bScale = iF32[io + 12], lodBias = iF32[io + 14];
    const errScale = bScale * iF32[io + 13] * Math.pow(2, -lodBias);
    const noConeInst = (iU32[io + 22] & 1) !== 0;

    // Instance-level frustum + subpixel rejection
    const bc = asset.bounds.center;
    const owx = m00 * bc[0] + m01 * bc[1] + m02 * bc[2] + tx;
    const owy = m10 * bc[0] + m11 * bc[1] + m12 * bc[2] + ty;
    const owz = m20 * bc[0] + m21 * bc[1] + m22 * bc[2] + tz;
    const owr = asset.bounds.radius * bScale;
    if (outFrust(owx, owy, owz, owr)) { culledFrustum += mc; continue; }
    const ods = len3(owx - camPos[0], owy - camPos[1], owz - camPos[2]);
    const pxR = isOrtho ? (owr * projScale) : ((owr / Math.max(ods, 0.05)) * projScale);
    if ((maxDrawDist > 0 && ods - owr > maxDrawDist) || (useFrustum && pxR < 0.45)) {
      culledFrustum += mc; continue;
    }

    const testCluster = (mi, checkDagCut) => {
      const mo = mi * 20;
      const wx = m00 * mF[mo] + m01 * mF[mo + 1] + m02 * mF[mo + 2] + tx;
      const wy = m10 * mF[mo] + m11 * mF[mo + 1] + m12 * mF[mo + 2] + ty;
      const wz = m20 * mF[mo] + m21 * mF[mo + 1] + m22 * mF[mo + 2] + tz;
      const wr = mF[mo + 3] * bScale;

      if (checkDagCut) {
        const pwx = m00 * mF[mo + 4] + m01 * mF[mo + 5] + m02 * mF[mo + 6] + tx;
        const pwy = m10 * mF[mo + 4] + m11 * mF[mo + 5] + m12 * mF[mo + 6] + ty;
        const pwz = m20 * mF[mo + 4] + m21 * mF[mo + 5] + m22 * mF[mo + 6] + tz;
        const pwr = mF[mo + 7] * bScale;
        const selfPx = projError(mF[mo + 12], wx, wy, wz, wr, errScale);
        const parentPx = projError(mF[mo + 13], pwx, pwy, pwz, pwr, errScale);
        if (!(selfPx <= thresh && parentPx > thresh)) { culledLod++; return; }
      }

      if (outFrust(wx, wy, wz, wr)) { culledFrustum++; return; }
      const dx = wx - camPos[0], dy = wy - camPos[1], dz = wz - camPos[2], dist = len3(dx, dy, dz);
      if (maxDrawDist > 0 && dist - wr > maxDrawDist) { culledFrustum++; return; }

      const cutoff = mF[mo + 11];
      if (useCone && !noConeInst && cutoff < 1.5) {
        const kp = Math.max(iF32[io + 15] || 1, 1);
        const effCut = kp > 1.005 ? (kp * cutoff) / Math.sqrt(Math.max(1 + (kp * kp - 1) * cutoff * cutoff, 1e-6)) : cutoff;
        if (effCut < 0.99) {
          const ax0 = mF[mo + 8], ay0 = mF[mo + 9], az0 = mF[mo + 10];
          const cx0 = m11 * m22 - m12 * m21, cx1 = m12 * m20 - m10 * m22, cx2 = m10 * m21 - m11 * m20;
          const cy0 = m21 * m02 - m22 * m01, cy1 = m22 * m00 - m20 * m02, cy2 = m20 * m01 - m21 * m00;
          const cz0 = m01 * m12 - m02 * m11, cz1 = m02 * m10 - m00 * m12, cz2 = m00 * m11 - m01 * m10;
          const sgn = (m00 * cx0 + m01 * cx1 + m02 * cx2) < 0 ? -1 : 1;
          const wax = (cx0 * ax0 + cx1 * ay0 + cx2 * az0) * sgn;
          const way = (cy0 * ax0 + cy1 * ay0 + cy2 * az0) * sgn;
          const waz = (cz0 * ax0 + cz1 * ay0 + cz2 * az0) * sgn;
          if ((dx * wax + dy * way + dz * waz) / (len3(wax, way, waz) || 1) > effCut * dist + wr) { culledCone++; return; }
        }
      }

      const lod = Math.min(Math.max(0, Math.round(mF[mo + 14])), maxLods - 1);
      const tc = mU[mo + 17];
      visible.push({ instanceIndex: ii, meshletIndex: assetStarts[aIdx] + mi, localMeshletIndex: mi, lodLevel: lod, triCount: tc });
      visibleTriangles += tc;
      perLodVisible[lod]++;
      perLodTriangles[lod] += tc;
    };

    if (!useLod || forcedLod >= 0) {
      const sel = forcedLod >= 0 ? Math.min(forcedLod, maxAssetLod) : 0;
      const lr = lrs[sel];
      if (mc > lr.count) culledLod += (mc - lr.count);
      for (let mi = lr.start; mi < lr.start + lr.count; mi++) testCluster(mi, false);
    } else if (asset.bvhNodes?.length >= 8) {
      // True 8-way Group-BVH traversal matching GPU `cs_bvh_traverse_pass1`!
      const bU = asset.bvhNodes;
      const bF = new Float32Array(bU.buffer, bU.byteOffset, bU.length);
      let sp = 0;
      stack[sp++] = 0;
      while (sp > 0) {
        const ni = stack[--sp];
        bvhNodesVisited++;
        const nb = ni * 8;
        const nwx = m00 * bF[nb] + m01 * bF[nb + 1] + m02 * bF[nb + 2] + tx;
        const nwy = m10 * bF[nb] + m11 * bF[nb + 1] + m12 * bF[nb + 2] + ty;
        const nwz = m20 * bF[nb] + m21 * bF[nb + 1] + m22 * bF[nb + 2] + tz;
        const nwr = bF[nb + 3] * bScale;
        if (projErrorMin(bF[nb + 4], nwx, nwy, nwz, nwr, errScale) > thresh || projError(bF[nb + 5], nwx, nwy, nwz, nwr, errScale) <= thresh || outFrust(nwx, nwy, nwz, nwr)) continue;
        const tag = bU[nb + 7];
        const start = bU[nb + 6];
        const cnt = tag & 0x7fffffff;
        if ((tag & 0x80000000) !== 0) {
          for (let c = start; c < start + cnt; c++) testCluster(c, true);
        } else {
          for (let c = cnt - 1; c >= 0; c--) {
            if (sp < stack.length) stack[sp++] = start + c;
          }
        }
      }
    } else {
      for (let mi = 0; mi < mc; mi++) testCluster(mi, true);
    }
  }

  const testedForCone = Math.max(1, visible.length + culledCone);
  return {
    visible,
    totalClusters: batch.totalWork,
    visibleClusters: visible.length,
    visibleTriangles,
    lod0Triangles: batch.lod0Tris,
    culledFrustum,
    culledCone,
    culledLod,
    bvhNodesVisited,
    cullPercent: batch.totalWork > 0 ? Number((((batch.totalWork - visible.length) / batch.totalWork) * 100).toFixed(2)) : 0,
    coneCullPercent: Number(((culledCone / testedForCone) * 100).toFixed(2)),
    perLodVisible,
    perLodTriangles,
  };
}

// ============================================================================
// Baseline WebGPU 1.0 WGSL Shaders:
//   1. 2-Pass `var<workgroup>` HZB Builder (< 16 KB workgroup mem, <= 4 storage tex)
//   2. Single-Dispatch `var<workgroup>` 8-Way Group-BVH Traversal + Workgroup-Compacted Atomics
//      + `override G4_STATS: bool = false` + 2-Pass Hi-Z Persistent Visibility Bitmask
//   3. Quantised 16 B/vert + u8x3 Forward, Shadow & Pick Shaders (<= 8 storage buffers/stage!)
// ============================================================================

const SHARED_WGSL = `struct MeshletDesc{bounds:vec4f,parentBounds:vec4f,cone:vec4f,errors:vec2f,vOff:u32,tOff:u32,packed:u32,gid:u32,pid:u32,cid:u32};struct MeshletInstanceGpu{m0:vec4f,m1:vec4f,m2:vec4f,params:vec4f,mdata:vec4u,work:vec4u};struct BvhNodeGpu{sphere:vec4f,minErr:f32,maxPErr:f32,childStart:u32,tag:u32};struct AssetInfoGpu{bounds:vec4f,info:vec4u,qBounds:vec4f,bvhInfo:vec4u,lods:array<vec4f,8>};fn mNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-10);}fn mXPos(i:MeshletInstanceGpu,p:vec3f)->vec3f{let q=vec4f(p,1.0);return vec3f(dot(i.m0,q),dot(i.m1,q),dot(i.m2,q));}fn mXDir(i:MeshletInstanceGpu,v:vec3f)->vec3f{return mNorm(vec3f(dot(i.m0.xyz,v),dot(i.m1.xyz,v),dot(i.m2.xyz,v)),vec3f(0.0,1.0,0.0));}fn mXNorm(i:MeshletInstanceGpu,n:vec3f)->vec3f{let a=i.m0.xyz;let b=i.m1.xyz;let c=i.m2.xyz;let x=cross(b,c);let y=cross(c,a);let z=cross(a,b);return mNorm(vec3f(dot(x,n),dot(y,n),dot(z,n))*select(1.0,-1.0,dot(a,x)<0.0),vec3f(0.0,1.0,0.0));}fn mOctDec(p:u32)->vec3f{let e=unpack2x16snorm(p);var v=vec3f(e.x,e.y,1.0-abs(e.x)-abs(e.y));if(v.z<0.0){v=vec3f((1.0-abs(v.y))*select(-1.0,1.0,v.x>=0.0),(1.0-abs(v.x))*select(-1.0,1.0,v.y>=0.0),v.z);}return mNorm(v,vec3f(0.0,1.0,0.0));}`;

const CULL_HDR = `override G4_STATS:bool=false;${SHARED_WGSL}struct MCU{planes:array<vec4f,6>,cam:vec4f,cp:vec4f,cnt:vec4u,ex:vec4u,pvp:mat4x4f,hz:vec4f};struct MIS{vc:atomic<u32>,ic:atomic<u32>,fv:u32,fi:u32,vc2:atomic<u32>,ic2:atomic<u32>,fv2:u32,fi2:u32,occlCnt:atomic<u32>,pad0:u32,pad1:u32,pad2:u32,st:array<atomic<u32>,12>};@group(0)@binding(0)var<uniform>u_cull:MCU;fn mFrust(c:vec3f,r:f32)->bool{if((u_cull.cnt.w&1u)!=0u){for(var p=0u;p<6u;p++){let pl=u_cull.planes[p];if(dot(pl.xyz,c)+pl.w<-r){return true;}}}return false;}fn mProjErr(e:f32,c:vec3f,r:f32,es:f32,isO:bool)->f32{if(e>=5e8){return 1e30;}let ds=length(c-u_cull.cam.xyz);let dn=select(max(ds-r,0.05),1.0,isO);return(e*es/dn)*u_cull.cam.w;}fn mProjErrMin(e:f32,c:vec3f,r:f32,es:f32,isO:bool)->f32{if(e>=5e8){return 1e30;}let ds=length(c-u_cull.cam.xyz);let dn=select(max(ds+r,0.05),1.0,isO);return(e*es/dn)*u_cull.cam.w;}`;

const HIZ_TEST_WGSL = `fn isHiZOccluded(c:vec3f,r:f32)->bool{if(u_cull.hz.w<0.5){return false;}let vp=u_cull.pvp;let cc=vp*vec4f(c,1.0);let wR=vec3f(vp[0].w,vp[1].w,vp[2].w);let isO=dot(wR,wR)<1e-8;if(!isO&&cc.w-r<=max(u_cull.cp.w,0.05)*1.15){return false;}let zR=vec3f(vp[0].z,vp[1].z,vp[2].z);let fw=select(mNorm(wR,vec3f(0.0,0.0,-1.0)),-mNorm(zR,vec3f(0.0,0.0,1.0)),isO);let nc=vp*vec4f(c-fw*r,1.0);if(nc.w<=1e-4){return false;}let nz=nc.z/nc.w;if(nz>=1.0){return false;}let rx=mNorm(cross(fw,select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(fw.y)>0.95)),vec3f(1.0,0.0,0.0));let ux=cross(rx,fw);let dR=vp*vec4f(rx*r,0.0);let dU=vp*vec4f(ux*r,0.0);let dF=vp*vec4f(fw*r,0.0);var mn=vec2f(2.0);var mx=vec2f(-1.0);for(var i=0u;i<8u;i++){let p=cc+dR*select(-1.0,1.0,(i&1u)!=0u)+dU*select(-1.0,1.0,(i&2u)!=0u)+dF*select(-1.0,1.0,(i&4u)!=0u);if(p.w<=1e-4){return false;}let nd=p.xy/p.w;let u=vec2f(nd.x*0.5+0.5,0.5-nd.y*0.5);mn=min(mn,u);mx=max(mx,u);}if(mx.x<=0.0||mn.x>=1.0||mx.y<=0.0||mn.y>=1.0){return false;}mn=clamp(mn,vec2f(0.0),vec2f(0.999999));mx=clamp(mx,vec2f(0.0),vec2f(0.999999));let hw=u_cull.hz.x;let hh=u_cull.hz.y;let mU=u32(clamp(ceil(log2(max(max((mx.x-mn.x)*hw,(mx.y-mn.y)*hh)*1.001,1.0))),0.0,u_cull.hz.z));let mI=i32(mU);let mw=max(1,i32(hw)>>mU);let mh=max(1,i32(hh)>>mU);let md=vec2i(mw,mh)-vec2i(1);let mf=vec2f(f32(mw),f32(mh));let a=clamp(vec2i(floor(mn*mf)),vec2i(0),md);let b=clamp(vec2i(floor(mx*mf)),vec2i(0),md);return nz<min(min(textureLoad(hiZTex,a,mI).x,textureLoad(hiZTex,vec2i(b.x,a.y),mI).x),min(textureLoad(hiZTex,vec2i(a.x,b.y),mI).x,textureLoad(hiZTex,b,mI).x))-1e-4;}`;

// Legacy single-mip Hi-Z & two-stage cull shaders (exported for compat/tests; @__PURE__ so tree-shaken from @gelatin/engine/meshlet)
const HIZ_HDR = `struct HZ{sw:u32,sh:u32,dw:u32,dh:u32};@group(0)@binding(0)var<uniform>u:HZ;@group(0)@binding(2)var dst:texture_storage_2d<r32float,write>;`;
export const HIZ_COPY_WGSL = /* @__PURE__ */ (() => `${HIZ_HDR}@group(0)@binding(1)var src:texture_depth_2d;@compute @workgroup_size(8,8,1)fn cs_hiz_copy(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.dw||g.y>=u.dh){return;}let dw=max(u.dw,1u);let dh=max(u.dh,1u);let x0=(g.x*u.sw)/dw;let x1=min(max(x0+1u,((g.x+1u)*u.sw+dw-1u)/dw),u.sw);let y0=(g.y*u.sh)/dh;let y1=min(max(y0+1u,((g.y+1u)*u.sh+dh-1u)/dh),u.sh);var d=1.0;for(var y=y0;y<y1;y++){for(var x=x0;x<x1;x++){d=min(d,textureLoad(src,vec2i(i32(x),i32(y)),0));}}textureStore(dst,vec2i(g.xy),vec4f(d,0.0,0.0,1.0));}`)();
export const HIZ_DOWN_WGSL = /* @__PURE__ */ (() => `${HIZ_HDR}@group(0)@binding(1)var src:texture_2d<f32>;@compute @workgroup_size(8,8,1)fn cs_hiz_down(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.dw||g.y>=u.dh){return;}let b=vec2i(g.xy)*2;let m=vec2i(max(i32(u.sw)-1,0),max(i32(u.sh)-1,0));textureStore(dst,vec2i(g.xy),vec4f(min(min(textureLoad(src,min(b,m),0).x,textureLoad(src,min(b+vec2i(1,0),m),0).x),min(textureLoad(src,min(b+vec2i(0,1),m),0).x,textureLoad(src,min(b+vec2i(1,1),m),0).x)),0.0,0.0,1.0));}`)();

// 2-Pass `var<workgroup>` Multi-Mip HZB Builder (4 mips/dispatch, <= 4 storage textures, 1 KB workgroup mem)
const HIZ_WG_HDR = `struct HzWgUniform{sw:u32,sh:u32,dw:u32,dh:u32,mipCount:u32,p0:u32,p1:u32,p2:u32};@group(0)@binding(0)var<uniform>u_hz:HzWgUniform;@group(0)@binding(2)var dst0:texture_storage_2d<r32float,write>;@group(0)@binding(3)var dst1:texture_storage_2d<r32float,write>;@group(0)@binding(4)var dst2:texture_storage_2d<r32float,write>;@group(0)@binding(5)var dst3:texture_storage_2d<r32float,write>;var<workgroup>hzTile:array<f32,256>;fn hzM(li:u32,s:u32)->f32{return min(min(hzTile[li],hzTile[li+s]),min(hzTile[li+s*16u],hzTile[li+s*17u]));}fn hzRed(lx:u32,ly:u32,gx:u32,gy:u32,d0:f32){let li=ly*16u+lx;hzTile[li]=d0;if(gx<u_hz.dw&&gy<u_hz.dh){textureStore(dst0,vec2i(i32(gx),i32(gy)),vec4f(d0,0.0,0.0,1.0));}workgroupBarrier();if(u_hz.mipCount>1u&&(lx&1u)==0u&&(ly&1u)==0u){let d=hzM(li,1u);hzTile[li]=d;if((gx>>1u)<max(1u,u_hz.dw>>1u)&&(gy>>1u)<max(1u,u_hz.dh>>1u)){textureStore(dst1,vec2i(i32(gx>>1u),i32(gy>>1u)),vec4f(d,0.0,0.0,1.0));}}workgroupBarrier();if(u_hz.mipCount>2u&&(lx&3u)==0u&&(ly&3u)==0u){let d=hzM(li,2u);hzTile[li]=d;if((gx>>2u)<max(1u,u_hz.dw>>2u)&&(gy>>2u)<max(1u,u_hz.dh>>2u)){textureStore(dst2,vec2i(i32(gx>>2u),i32(gy>>2u)),vec4f(d,0.0,0.0,1.0));}}workgroupBarrier();if(u_hz.mipCount>3u&&(lx&7u)==0u&&(ly&7u)==0u){let d=hzM(li,4u);if((gx>>3u)<max(1u,u_hz.dw>>3u)&&(gy>>3u)<max(1u,u_hz.dh>>3u)){textureStore(dst3,vec2i(i32(gx>>3u),i32(gy>>3u)),vec4f(d,0.0,0.0,1.0));}}}`;
export const HIZ_WORKGROUP_WGSL = `${HIZ_WG_HDR}@group(0)@binding(1)var srcDepth:texture_depth_2d;@compute @workgroup_size(16,16,1)fn cs_hiz_wg_depth(@builtin(global_invocation_id)g:vec3u,@builtin(local_invocation_id)l:vec3u){let dw=max(u_hz.dw,1u);let dh=max(u_hz.dh,1u);var d0=1.0;if(g.x<dw&&g.y<dh){let x0=(g.x*u_hz.sw)/dw;let x1=min(max(x0+1u,((g.x+1u)*u_hz.sw+dw-1u)/dw),u_hz.sw);let y0=(g.y*u_hz.sh)/dh;let y1=min(max(y0+1u,((g.y+1u)*u_hz.sh+dh-1u)/dh),u_hz.sh);for(var y=y0;y<y1;y++){for(var x=x0;x<x1;x++){d0=min(d0,textureLoad(srcDepth,vec2i(i32(x),i32(y)),0));}}}hzRed(l.x,l.y,g.x,g.y,d0);}`;
export const HIZ_WORKGROUP_CHAIN_WGSL = `${HIZ_WG_HDR}@group(0)@binding(1)var srcTex:texture_2d<f32>;@compute @workgroup_size(16,16,1)fn cs_hiz_wg_chain(@builtin(global_invocation_id)g:vec3u,@builtin(local_invocation_id)l:vec3u){let dw=max(u_hz.dw,1u);let dh=max(u_hz.dh,1u);var d0=1.0;if(g.x<dw&&g.y<dh){let b=vec2i(g.xy)*2;let m=vec2i(max(i32(u_hz.sw)-1,0),max(i32(u_hz.sh)-1,0));d0=min(min(textureLoad(srcTex,min(b,m),0).x,textureLoad(srcTex,min(b+vec2i(1,0),m),0).x),min(textureLoad(srcTex,min(b+vec2i(0,1),m),0).x,textureLoad(srcTex,min(b+vec2i(1,1),m),0).x));}hzRed(l.x,l.y,g.x,g.y,d0);}`;

// Single-Dispatch `var<workgroup>` 8-Way Group-BVH DFS LIFO Traversal + Race-Free Workgroup-Compacted Atomics
// + `override G4_STATS: bool = false` + True Two-Pass Hi-Z Instance/Internal-Node/Leaf Rescue + Overflow Fallback (`11.09`)
// Uses `workgroupUniformLoad` for 100% Tint & Naga 31.0.1 uniformity (WGSL §15.5, <= 8 storage buffers, ~7.8 KB wg mem).
export const MESHLET_BVH_CULL_WGSL = `${CULL_HDR}@group(0)@binding(1)var<storage,read>insts:array<MeshletInstanceGpu>;@group(0)@binding(2)var<storage,read>ais:array<AssetInfoGpu>;@group(0)@binding(3)var<storage,read>bvhNodes:array<BvhNodeGpu>;@group(0)@binding(4)var<storage,read>ms:array<MeshletDesc>;@group(0)@binding(5)var<storage,read_write>vl:array<vec2u>;@group(0)@binding(6)var<storage,read_write>occlQ:array<vec2u>;@group(0)@binding(7)var<storage,read_write>da:MIS;@group(0)@binding(8)var<storage,read_write>prevVis:array<atomic<u32>>;@group(0)@binding(9)var hiZTex:texture_2d<f32>;${HIZ_TEST_WGSL}var<workgroup>wgS:array<u32,1024>;var<workgroup>wgN:array<u32,512>;var<workgroup>wgH:u32;var<workgroup>wgNxt:u32;var<workgroup>wgNH:atomic<u32>;var<workgroup>wgVC:atomic<u32>;var<workgroup>wgVB:u32;var<workgroup>wgVOut:u32;var<workgroup>wgV:array<vec2u,128>;var<workgroup>wgOC:atomic<u32>;var<workgroup>wgOB:u32;var<workgroup>wgOOut:u32;var<workgroup>wgO:array<vec2u,64>;var<workgroup>wgMaxT:atomic<u32>;var<workgroup>wgSt:array<atomic<u32>,12>;var<workgroup>wgTkX:u32;var<workgroup>wgTkY:u32;fn aS(k:u32,v:u32){if(G4_STATS){atomicAdd(&wgSt[k],v);}}fn fS(lid:u32){if(G4_STATS&&lid<11u){let s=atomicLoad(&wgSt[lid]);if(s>0u){atomicAdd(&da.st[lid],s);}}}fn initWg(lid:u32){if(lid==0u){wgH=0u;wgNxt=0u;wgVOut=0u;wgOOut=0u;atomicStore(&wgNH,0u);atomicStore(&wgVC,0u);atomicStore(&wgOC,0u);atomicStore(&wgMaxT,0u);}if(G4_STATS&&lid<11u){atomicStore(&wgSt[lid],0u);}workgroupBarrier();}fn vB(ii:u32,mi:u32,n:u32)->vec2u{let b=ii*1024u+(mi&1023u);return vec2u((b>>5u)%max(n,1u),1u<<(b&31u));}fn pushOccl(item:vec2u){let os=atomicAdd(&wgOC,1u);if(os<64u){wgO[os]=item;}else{let gO=atomicAdd(&da.occlCnt,1u);if(gO<u_cull.ex.y){occlQ[gO]=item;}}}fn flushWg(lid:u32,isP2:bool){let mV=u_cull.cnt.z;let mO=u_cull.ex.y;workgroupBarrier();if(lid==0u){let vc=min(atomicLoad(&wgVC),128u);let oc=select(min(atomicLoad(&wgOC),64u),0u,isP2);let mt=atomicLoad(&wgMaxT);wgVOut=vc;wgOOut=oc;if(vc>0u){if(isP2){wgVB=min(atomicLoad(&da.ic),mV)+atomicAdd(&da.ic2,vc);}else{wgVB=atomicAdd(&da.ic,vc);}}if(mt>0u){if(isP2){atomicMax(&da.vc2,mt*3u);}else{atomicMax(&da.vc,mt*3u);}atomicStore(&wgMaxT,0u);}if(oc>0u){wgOB=atomicAdd(&da.occlCnt,oc);}atomicStore(&wgVC,0u);if(!isP2){atomicStore(&wgOC,0u);}}workgroupBarrier();let vc=wgVOut;let oc=wgOOut;for(var k=lid;k<vc;k+=64u){let sl=wgVB+k;if(sl<mV){vl[sl]=wgV[k];}else{aS(10u,1u);}}if(!isP2&&lid<oc){let sl=wgOB+lid;if(sl<mO){occlQ[sl]=wgO[lid];}}workgroupBarrier();}fn testCl(ii:u32,mi:u32,twoP:bool,isP2:bool){let inst=insts[ii];let fl=u_cull.cnt.w;let isO=(fl&256u)!=0u;let bS=inst.params.x;let es=bS*inst.params.y*exp2(-inst.params.z);let th=u_cull.cp.x;let mV=u_cull.cnt.z;let m=ms[mi];let cP=mXPos(inst,m.bounds.xyz);let cR=m.bounds.w*bS;if((fl&4u)!=0u){if((fl&8u)!=0u){if(((m.packed>>16u)&0xffu)!=((fl>>4u)&15u)){return;}}else if(!(mProjErr(m.errors.x,cP,cR,es,isO)<=th&&mProjErr(m.errors.y,mXPos(inst,m.parentBounds.xyz),m.parentBounds.w*bS,es,isO)>th)){aS(3u,1u);return;}}if(mFrust(cP,cR)){aS(1u,1u);return;}let toC=cP-u_cull.cam.xyz;let ds=length(toC);if((fl&512u)==0u&&u_cull.cp.y>0.0&&ds-cR>u_cull.cp.y){aS(1u,1u);return;}if((fl&2u)!=0u&&(inst.work.z&1u)==0u&&m.cone.w<1.5){let kp=max(inst.params.w,1.0);let cw=select(m.cone.w,(kp*m.cone.w)*inverseSqrt(max(1.0+(kp*kp-1.0)*m.cone.w*m.cone.w,1e-6)),kp>1.005);if(cw<0.99&&dot(toC,mXNorm(inst,m.cone.xyz))>cw*ds+cR){aS(2u,1u);return;}}if(isHiZOccluded(cP,cR)){if(twoP&&!isP2){pushOccl(vec2u(ii,mi));}else if(isP2){let vb=vB(ii,mi,arrayLength(&prevVis));atomicAnd(&prevVis[vb.x],~vb.y);}aS(8u,1u);return;}if(isP2){let vb=vB(ii,mi,arrayLength(&prevVis));atomicOr(&prevVis[vb.x],vb.y);}let tc=(m.packed>>8u)&0xffu;atomicMax(&wgMaxT,tc);let vs=atomicAdd(&wgVC,1u);if(vs<128u){wgV[vs]=vec2u(ii,mi);}else{var gV:u32;if(isP2){gV=min(atomicLoad(&da.ic),mV)+atomicAdd(&da.ic2,1u);}else{gV=atomicAdd(&da.ic,1u);}if(gV<mV){vl[gV]=vec2u(ii,mi);}else{aS(10u,1u);}}aS(0u,tc);aS(4u+min((m.packed>>16u)&0xffu,3u),1u);}fn ndOk(inst:MeshletInstanceGpu,nd:BvhNodeGpu)->bool{let fl=u_cull.cnt.w;let bS=inst.params.x;let nC=mXPos(inst,nd.sphere.xyz);let nR=nd.sphere.w*bS;if(mFrust(nC,nR)){return false;}if((fl&4u)==0u||(fl&8u)!=0u){return true;}let isO=(fl&256u)!=0u;let es=bS*inst.params.y*exp2(-inst.params.z);let th=u_cull.cp.x;return mProjErrMin(nd.minErr,nC,nR,es,isO)<=th&&mProjErr(nd.maxPErr,nC,nR,es,isO)>th;}fn fbSub(ii:u32,startNd:u32,twoP:bool,isP2:bool){atomicAdd(&da.st[11],1u);let inst=insts[ii];let bS=inst.params.x;var lS:array<u32,64>;var lH=1u;lS[0]=startNd;for(var st=0u;st<4096u;st++){if(lH==0u){break;}lH-=1u;let ni=lS[lH];let nd=bvhNodes[ni];if(ndOk(inst,nd)){if(isHiZOccluded(mXPos(inst,nd.sphere.xyz),nd.sphere.w*bS)){if(twoP&&!isP2){pushOccl(vec2u(ii,0x80000000u|ni));}aS(8u,1u);}else{let cnt=nd.tag&0x7fffffffu;if((nd.tag&0x80000000u)!=0u){for(var c=0u;c<cnt;c++){testCl(ii,nd.childStart+c,twoP,isP2);}}else{for(var c=0u;c<cnt;c++){if(lH<64u){lS[lH]=nd.childStart+c;lH+=1u;}else{atomicAdd(&da.st[11],1u);}}}}}}}fn travBvh(ii:u32,twoP:bool,isP2:bool,lid:u32){let inst=insts[ii];let bS=inst.params.x;for(var it=0u;it<2048u;it++){let cC=workgroupUniformLoad(&wgH);if(cC==0u){break;}let wC=select(1u,min(cC,64u),cC<=512u);let rem=cC-wC;if(lid<wC){let ni=wgS[rem+lid];let nd=bvhNodes[ni];if(ndOk(inst,nd)){if(isHiZOccluded(mXPos(inst,nd.sphere.xyz),nd.sphere.w*bS)){if(twoP&&!isP2){pushOccl(vec2u(ii,0x80000000u|ni));}aS(8u,1u);}else{let cnt=nd.tag&0x7fffffffu;if((nd.tag&0x80000000u)==0u){let db=atomicAdd(&wgNH,cnt);for(var c=0u;c<cnt;c++){if(db+c<512u){wgN[db+c]=nd.childStart+c;}else{fbSub(ii,nd.childStart+c,twoP,isP2);}}}else{for(var c=0u;c<cnt;c++){testCl(ii,nd.childStart+c,twoP,isP2);}}}}}workgroupBarrier();if(lid==0u){wgNxt=min(atomicLoad(&wgNH),512u);atomicStore(&wgNH,0u);wgVOut=select(0u,1u,atomicLoad(&wgVC)>=64u||(!isP2&&atomicLoad(&wgOC)>=32u));}let nxt=workgroupUniformLoad(&wgNxt);if(workgroupUniformLoad(&wgVOut)!=0u){flushWg(lid,isP2);}for(var k=lid;k<nxt;k+=64u){if(rem+k<1024u){wgS[rem+k]=wgN[k];}else{fbSub(ii,wgN[k],twoP,isP2);}}if(lid==0u){wgH=min(rem+nxt,1024u);}}let leftH=workgroupUniformLoad(&wgH);for(var k=lid;k<leftH;k+=64u){fbSub(ii,wgS[k],twoP,isP2);}flushWg(lid,isP2);}@compute @workgroup_size(1)fn cs_reset_clod(){atomicStore(&da.vc,3u);atomicStore(&da.ic,0u);da.fv=0u;da.fi=0u;atomicStore(&da.vc2,3u);atomicStore(&da.ic2,0u);da.fv2=0u;da.fi2=0u;atomicStore(&da.occlCnt,0u);da.pad0=0u;da.pad1=1u;da.pad2=1u;atomicStore(&da.st[11],0u);if(G4_STATS){for(var k=0u;k<11u;k++){atomicStore(&da.st[k],0u);}}}@compute @workgroup_size(64)fn cs_bvh_traverse_pass1(@builtin(workgroup_id)wid:vec3u,@builtin(local_invocation_id)lv:vec3u,@builtin(num_workgroups)nwg:vec3u){let ii=wid.y*nwg.x+wid.x;let lid=lv.x;if(ii>=u_cull.cnt.y){return;}initWg(lid);let inst=insts[ii];let am=ais[inst.work.w];let fl=u_cull.cnt.w;let twoP=(fl&2048u)!=0u;if(lid==0u){let wC=mXPos(inst,am.bounds.xyz);let wR=am.bounds.w*inst.params.x;let ds=length(wC-u_cull.cam.xyz);let pxR=select((wR/max(ds,0.05))*u_cull.cam.w,wR*u_cull.cam.w,(fl&256u)!=0u);if(mFrust(wC,wR)||((fl&512u)==0u&&((u_cull.cp.y>0.0&&ds-wR>u_cull.cp.y)||((fl&1u)!=0u&&pxR<0.45)))){aS(1u,am.info.y);}else if(isHiZOccluded(wC,wR)){if(twoP){pushOccl(vec2u(ii,select(0x40000000u,0x80000000u|am.info.w,am.bvhInfo.x>0u)));}aS(8u,am.info.y);}else if(am.bvhInfo.x>0u){wgS[0]=am.info.w;wgH=1u;}}travBvh(ii,twoP,false,lid);fS(lid);}@compute @workgroup_size(64)fn cs_cull_direct(@builtin(global_invocation_id)gid:vec3u,@builtin(local_invocation_id)lv:vec3u){let lid=lv.x;initWg(lid);let wi=gid.x;if(wi<u_cull.cnt.x){var acc=0u;for(var ii=0u;ii<u_cull.cnt.y;ii++){let inst=insts[ii];let cn=inst.mdata.y;if(wi<acc+cn){testCl(ii,inst.mdata.x+(wi-acc),(u_cull.cnt.w&2048u)!=0u,false);break;}acc+=cn;}}flushWg(lid,false);fS(lid);}@compute @workgroup_size(64)fn cs_hiz_retest_pass2(@builtin(workgroup_id)wid:vec3u,@builtin(local_invocation_id)lv:vec3u,@builtin(num_workgroups)nwg:vec3u){let lid=lv.x;let idx=(wid.y*nwg.x+wid.x)*64u+lid;initWg(lid);let ocTot=min(atomicLoad(&da.occlCnt),u_cull.ex.y);if(idx<ocTot){let p=occlQ[idx];if((p.y&0xc0000000u)==0u){testCl(p.x,p.y,false,true);}else{let ts=atomicAdd(&wgOC,1u);if(ts<64u){wgO[ts]=p;}}}flushWg(lid,true);if(lid==0u){wgOOut=min(atomicLoad(&wgOC),64u);atomicStore(&wgOC,0u);}let nT=workgroupUniformLoad(&wgOOut);for(var ti=0u;ti<nT;ti++){workgroupBarrier();if(lid==0u){let tk=wgO[ti];wgTkX=tk.x;wgTkY=tk.y;wgH=0u;wgNxt=0u;atomicStore(&wgNH,0u);}let ii=workgroupUniformLoad(&wgTkX);let ty=workgroupUniformLoad(&wgTkY);if((ty&0x40000000u)!=0u){let inst=insts[ii];for(var k=lid;k<inst.mdata.y;k+=64u){testCl(ii,inst.mdata.x+k,false,true);}flushWg(lid,true);}else{if(lid==0u){wgS[0]=ty&0x3fffffffu;wgH=1u;}travBvh(ii,false,true,lid);}}fS(lid);}@compute @workgroup_size(1)fn cs_clamp_clod(){let oc=min(atomicLoad(&da.occlCnt),u_cull.ex.y);da.pad0=(oc+63u)>>6u;da.pad1=1u;if(da.pad0>65535u){da.pad1=(da.pad0+65534u)/65535u;da.pad0=65535u;}da.pad2=1u;let c1=min(atomicLoad(&da.ic),u_cull.cnt.z);atomicStore(&da.ic,c1);let r2=u_cull.cnt.z-c1;if(atomicLoad(&da.ic2)>r2){atomicStore(&da.ic2,r2);}}`;

// Legacy multi-pass object+cluster shaders (exported for compat/tests; @__PURE__ so tree-shaken from @gelatin/engine/meshlet)
export const MESHLET_OBJECT_CULL_WGSL = /* @__PURE__ */ (() => `${CULL_HDR}struct DC{x:u32,y:u32,z:u32,tt:atomic<u32>};@group(0)@binding(1)var<storage,read>insts:array<MeshletInstanceGpu>;@group(0)@binding(2)var<storage,read>ais:array<AssetInfoGpu>;@group(0)@binding(3)var<storage,read_write>wq:array<vec4u>;@group(0)@binding(4)var<storage,read_write>cd:DC;@group(0)@binding(5)var<storage,read_write>da:MIS;@group(0)@binding(6)var hiZTex:texture_2d<f32>;${HIZ_TEST_WGSL}@compute @workgroup_size(1)fn cs_reset_meshlets(){atomicStore(&da.vc,max(u_cull.ex.x,3u));atomicStore(&da.ic,0u);da.fv=0u;da.fi=0u;cd.x=0u;cd.y=1u;cd.z=1u;atomicStore(&cd.tt,0u);if(G4_STATS){for(var k=0u;k<12u;k++){atomicStore(&da.st[k],0u);}}}@compute @workgroup_size(64)fn cs_cull_objects(@builtin(global_invocation_id)id:vec3u,@builtin(num_workgroups)nwg:vec3u){let ii=id.y*(nwg.x*64u)+id.x;if(ii>=u_cull.cnt.y){return;}let i=insts[ii];let am=ais[i.work.w];let bS=i.params.x;let fl=u_cull.cnt.w;let isO=(fl&256u)!=0u;let isSh=(fl&512u)!=0u;let wC=mXPos(i,am.bounds.xyz);let wR=am.bounds.w*bS;if(mFrust(wC,wR)){if(G4_STATS){atomicAdd(&da.st[1],am.info.y);}return;}let ds=length(wC-u_cull.cam.xyz);let ps=u_cull.cam.w;let pxR=select((wR/max(ds,0.05))*ps,wR*ps,isO);if(!isSh&&((u_cull.cp.y>0.0&&ds-wR>u_cull.cp.y)||((fl&1u)!=0u&&pxR<0.45))){if(G4_STATS){atomicAdd(&da.st[1],am.info.y);}return;}if(isHiZOccluded(wC,wR)){if(G4_STATS){atomicAdd(&da.st[8],am.info.y);}return;}let cn=am.info.y;let qc=u_cull.ex.y;let nT=(cn+63u)>>6u;let bs=atomicAdd(&cd.tt,nT);let gs=am.info.z;for(var t=0u;t<nT;t++){let sl=bs+t;if(sl<qc){wq[sl]=vec4u(ii,gs+t*64u,min(64u,cn-t*64u),0u);}else if(G4_STATS){atomicAdd(&da.st[9],1u);}}}@compute @workgroup_size(1)fn cs_prep_dispatch(){let tot=min(atomicLoad(&cd.tt),u_cull.ex.y);cd.z=1u;if(tot<=65535u){cd.x=tot;cd.y=1u;}else{cd.x=65535u;cd.y=(tot+65534u)/65535u;}}`)();

export const MESHLET_CULL_WGSL = /* @__PURE__ */ (() => `${CULL_HDR}struct DRO{x:u32,y:u32,z:u32,tt:u32};@group(0)@binding(1)var<storage,read>ms:array<MeshletDesc>;@group(0)@binding(2)var<storage,read>insts:array<MeshletInstanceGpu>;@group(0)@binding(3)var<storage,read>wq:array<vec4u>;@group(0)@binding(4)var<storage,read>cd:DRO;@group(0)@binding(5)var<storage,read_write>vl:array<vec2u>;@group(0)@binding(6)var<storage,read_write>da:MIS;@group(0)@binding(7)var hiZTex:texture_2d<f32>;${HIZ_TEST_WGSL}var<workgroup>wgC:atomic<u32>;var<workgroup>wgB:u32;var<workgroup>wgV:array<vec2u,64>;@compute @workgroup_size(64)fn cs_cull_meshlets(@builtin(workgroup_id)wid:vec3u,@builtin(local_invocation_id)lid:vec3u,@builtin(num_workgroups)nwg:vec3u){if(lid.x==0u){atomicStore(&wgC,0u);}workgroupBarrier();let ti=wid.y*nwg.x+wid.x;if(ti<min(cd.tt,u_cull.ex.y)){let tl=wq[ti];if(lid.x<tl.z){let ii=tl.x;let mi=tl.y+lid.x;let i=insts[ii];let m=ms[mi];let bS=i.params.x;let fl=u_cull.cnt.w;let isO=(fl&256u)!=0u;let isSh=(fl&512u)!=0u;let es=bS*i.params.y*exp2(-i.params.z);let wC=mXPos(i,m.bounds.xyz);let wR=m.bounds.w*bS;var keep=true;if((fl&4u)!=0u){if((fl&8u)!=0u){keep=(((m.packed>>16u)&0xffu)==((fl>>4u)&15u));}else{let pC=mXPos(i,m.parentBounds.xyz);let pR=m.parentBounds.w*bS;let sPx=mProjErr(m.errors.x,wC,wR,es,isO);let pPx=mProjErr(m.errors.y,pC,pR,es,isO);keep=(sPx<=u_cull.cp.x&&pPx>u_cull.cp.x);}}if(keep&&mFrust(wC,wR)){keep=false;}let toC=wC-u_cull.cam.xyz;let ds=length(toC);if(keep&&!isSh&&u_cull.cp.y>0.0&&ds-wR>u_cull.cp.y){keep=false;}if(keep&&(fl&2u)!=0u&&(i.work.z&1u)==0u&&m.cone.w<1.5&&dot(toC,mXDir(i,m.cone.xyz))>m.cone.w*ds+wR){keep=false;}if(keep&&isHiZOccluded(wC,wR)){keep=false;}if(keep){let ls=atomicAdd(&wgC,1u);wgV[ls]=vec2u(ii,mi);}}}workgroupBarrier();let cnt=atomicLoad(&wgC);if(lid.x==0u&&cnt>0u){wgB=atomicAdd(&da.ic,cnt);}workgroupBarrier();if(lid.x<cnt){let sl=wgB+lid.x;if(sl<u_cull.cnt.z){vl[sl]=wgV[lid.x];}}}@compute @workgroup_size(1)fn cs_clamp_draw(){let c=atomicLoad(&da.ic);if(c>u_cull.cnt.z){atomicStore(&da.ic,u_cull.cnt.z);}}`)();

// Quantized 16 B/vert + u8x3 vertex pulling helper (shared by Forward 1x, Shadow, and Pick passes;
// reads module-scope `geomSlab` directly for strict WGSL 1.0 / Firefox Naga validation).
const QPULL_TYPES = `struct QPullCfg{geomOff:vec4u,ren:vec4f};struct QVert{pos:vec3f,norm:vec3f,uv:vec2f,attr:vec4f};`;
const QPULL_POS_FN = `fn qPullPos(qOff:u32,gv:u32,qb:vec4f)->vec3f{let o=qOff+gv*4u;let w0=geomSlab[o];let w1=geomSlab[o+1u];return qb.xyz+vec3f(f32(w0&0xffffu),f32(w0>>16u),f32(w1&0xffffu))*(qb.w*(1.0/65535.0));}`;
const QPULL_FN = `fn qPullVert(qOff:u32,gv:u32,qb:vec4f)->QVert{let o=qOff+gv*4u;let w0=geomSlab[o];let w1=geomSlab[o+1u];let w2=geomSlab[o+2u];let w3=geomSlab[o+3u];let sc=qb.w*(1.0/65535.0);let pos=qb.xyz+vec3f(f32(w0&0xffffu),f32(w0>>16u),f32(w1&0xffffu))*sc;let ex=unpack4x8unorm(w1);return QVert(pos,mOctDec(w2),unpack2x16float(w3),vec4f(ex.z,ex.w,0.0,1.0));}`;
const QPULL_PRE = `@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;@group(1)@binding(0)var<uniform>u_pull:QPullCfg;@group(1)@binding(1)var<storage,read>vc:array<vec2u>;@group(1)@binding(2)var<storage,read>md:array<MeshletDesc>;@group(1)@binding(3)var<storage,read>geomSlab:array<u32>;@group(1)@binding(4)var<storage,read>mi:array<MeshletInstanceGpu>;@group(1)@binding(5)var<storage,read>ais:array<AssetInfoGpu>;`;
const QPULL_STEP = `let v=vc[u_pull.geomOff.w+ii];let n=mi[v.x];let m=md[v.y];let tc=(m.packed>>8u)&0xffu;let tri=vi/3u;if(tri>=tc){return`;
const QPULL_POS = `let lane=vi-tri*3u;let wL=select(lane,select(lane,3u-lane,lane!=0u),(n.work.z&32u)!=0u);let pTri=geomSlab[u_pull.geomOff.z+m.tOff+tri];let gv=geomSlab[u_pull.geomOff.y+m.vOff+extractBits(pTri,wL*8u,8u)];let qp=qPullPos(u_pull.geomOff.x,gv,ais[n.work.w].qBounds);`;
const QPULL_VERT = `let lane=vi-tri*3u;let wL=select(lane,select(lane,3u-lane,lane!=0u),(n.work.z&32u)!=0u);let pTri=geomSlab[u_pull.geomOff.z+m.tOff+tri];let gv=geomSlab[u_pull.geomOff.y+m.vOff+extractBits(pTri,wL*8u,8u)];let qv=qPullVert(u_pull.geomOff.x,gv,ais[n.work.w].qBounds);`;

export const MESHLET_SHADOW_WGSL = `${COMMON_WGSL}${SHARED_WGSL}${QPULL_TYPES}${QPULL_PRE}${QPULL_POS_FN}@group(0)@binding(4)var<uniform>u_cascade:vec4u;@vertex fn vs_meshlet_shadow(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{${QPULL_STEP} vec4f(0.0,0.0,2.0,1.0);}${QPULL_POS}let wp=mXPos(n,qp);var s=u_frame.shadowViewProj0;if(u_cascade.x!=0u){s=u_frame.shadowViewProj1;}return s*vec4f(wp,1.0);}`;

export const MESHLET_PICK_WGSL = `${COMMON_WGSL}${SHARED_WGSL}${QPULL_TYPES}${QPULL_PRE}${QPULL_POS_FN}struct MPO{@builtin(position)clip:vec4f,@location(0)@interpolate(flat)pid:u32};@vertex fn vs_meshlet_pick(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MPO{var o:MPO;${QPULL_STEP} MPO(vec4f(0.0,0.0,2.0,1.0),0u);}${QPULL_POS}o.clip=u_frame.viewProj*vec4f(mXPos(n,qp),1.0);o.pid=n.mdata.w;return o;}@fragment fn fs_meshlet_pick(i:MPO)->@location(0)vec4u{return vec4u(i.pid,0u,0u,1u);}`;

const MESHLET_VIZ = `let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let vz=u32(round(u_pull.ren.x));if(vz!=0u){let Nv=select(Ng0,-Ng0,!ff);let Vv=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));var c=mClC(i.mdata.z);if(vz==2u){var pal=array<vec3f,8>(vec3f(0.03,0.74,0.22),vec3f(0.02,0.56,0.92),vec3f(0.95,0.44,0.02),vec3f(0.82,0.05,0.58),vec3f(0.96,0.84,0.05),vec3f(0.55,0.18,0.95),vec3f(0.95,0.22,0.22),vec3f(0.92,0.92,0.92));c=pal[min(i.mdata.w,7u)]*(0.9+0.2*f32(mPcg(i.mdata.z)&255u)/255.0);}return vec4f(c*(0.28+0.72*max(dot(Nv,sd),0.0)+0.22*(Nv.y*0.5+0.5))*(0.46+0.54*clamp(i.attr.y,0.08,1.0))+c*(pow(1.0-max(dot(Nv,Vv),0.0),3.0)*0.16),1.0);}var m:MaterialGpu;if(u_pull.ren.y>0.5){m=meshletMaterials[min(i.mdata.x,max(arrayLength(&meshletMaterials),1u)-1u)];}else{m=materials[min(i.mdata.x,max(arrayLength(&materials),1u)-1u)];}let Ng=select(Ng0,-Ng0,!ff&&m.windFlags.z>0.5);`;

// Forward 1x PBR shader (auto-selected on mobile TBDR & small scenes; <= 8 storage buffers/stage: 5 in G0 + 1 in G1 F = 6 <= 8!)
const MESHLET_RENDER_PRE = `${PBR_SHADING_INCLUDE_WGSL}${SHARED_WGSL}${QPULL_TYPES}@group(1)@binding(0)var<uniform>u_pull:QPullCfg;@group(1)@binding(1)var<storage,read>geomSlab:array<u32>;@group(1)@binding(2)var<storage,read>md:array<MeshletDesc>;@group(1)@binding(3)var<storage,read>vc:array<vec2u>;@group(1)@binding(4)var<storage,read>mi:array<MeshletInstanceGpu>;@group(1)@binding(5)var<storage,read>ais:array<AssetInfoGpu>;@group(1)@binding(6)var<storage,read>meshletMaterials:array<MaterialGpu>;@group(1)@binding(7)var ownAlbedoTex:texture_2d_array<f32>;@group(1)@binding(8)var ownNormalTex:texture_2d_array<f32>;@group(1)@binding(9)var ownOrmTex:texture_2d_array<f32>;${QPULL_FN}struct MO{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)mdata:vec4u,@location(6)@interpolate(flat)ip:vec4u};@vertex fn vs_meshlet(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MO{var o:MO;${QPULL_STEP} MO(vec4f(0.0,0.0,2.0,1.0),vec3f(0.0),vec3f(0.0,1.0,0.0),vec2f(0.0),vec4f(0.0),vec3f(0.0),vec4u(0u),vec4u(0u));}${QPULL_VERT}let lr=qv.pos-qv.norm*dot(qv.pos,qv.norm);let wp=mXPos(n,qv.pos);o.clip=u_frame.viewProj*vec4f(wp,1.0);o.worldPos=wp;o.worldNorm=mXNorm(n,qv.norm);o.uv=qv.uv;o.attr=qv.attr;o.worldRad=vec3f(dot(n.m0.xyz,lr),dot(n.m1.xyz,lr),dot(n.m2.xyz,lr));o.mdata=vec4u(n.mdata.z,n.mdata.w,m.cid,(m.packed>>16u)&0xffu);o.ip=vec4u(n.work.x,n.work.y,n.work.z,v.x);return o;}fn mPcg(v:u32)->u32{let s=v*747796405u+2891336453u;let w=((s>>((s>>28u)+4u))^s)*277803737u;return(w>>22u)^w;}fn mClC(id:u32)->vec3f{let h=mPcg(id*2654435761u+1013904223u);let p=abs(fract(vec3f(f32(h&1023u)/1024.0)+vec3f(5.0,3.0,1.0)/6.0)*6.0-3.0);let c=(0.62+0.34*f32((h>>18u)&255u)/255.0)*mix(vec3f(1.0),clamp(p-1.0,vec3f(0.0),vec3f(1.0)),0.58+0.34*f32((h>>10u)&255u)/255.0);return c*c;}fn mUvD(d:vec2f,us:f32,mid:u32)->vec2f{if(u_pull.ren.y>0.5){return d*us;}return matUvD(d,us,mid);}fn mUv(uv:vec2f,us:f32,mid:u32,gx:vec2f,gy:vec2f)->vec2f{if(u_pull.ren.y>0.5){return uv*us;}return matUv(uv,us,mid,max(max(abs(gx.x),abs(gx.y)),max(abs(gy.x),abs(gy.y))));}fn mAlb(uv:vec2f,l:u32,gx:vec2f,gy:vec2f,mf:u32)->vec4f{if(u_pull.ren.z>0.5){return textureSampleGrad(ownAlbedoTex,texSampler,uv,l,gx,gy);}if((mf&16u)!=0u){return textureSampleGrad(extAlbedoTex,texSampler,uv,l,gx,gy);}return textureSampleGrad(albedoTex,texSampler,uv,l,gx,gy);}fn mNrm(uv:vec2f,l:u32,gx:vec2f,gy:vec2f,mf:u32)->vec4f{if((mf&64u)!=0u){return vec4f(0.5,0.5,1.0,1.0);}if(u_pull.ren.z>0.5){return textureSampleGrad(ownNormalTex,texSampler,uv,l,gx,gy);}if((mf&16u)!=0u){return textureSampleGrad(extNormalTex,texSampler,uv,l,gx,gy);}return textureSampleGrad(normalTex,texSampler,uv,l,gx,gy);}fn mOrm(uv:vec2f,l:u32,gx:vec2f,gy:vec2f,mf:u32)->vec4f{if((mf&128u)!=0u){return vec4f(1.0);}if(u_pull.ren.z>0.5){return textureSampleGrad(ownOrmTex,texSampler,uv,l,gx,gy);}if((mf&16u)!=0u){return textureSampleGrad(extOrmTex,texSampler,uv,l,gx,gy);}return textureSampleGrad(ormTex,texSampler,uv,l,gx,gy);}`;

const HOLES = 'if(m.optics.w>0.001&&ta.a<m.optics.w){discard;}';
const MESHLET_FS_ENTRIES = `@fragment fn fs_meshlet(i:MO,@builtin(front_facing)ff:bool)->@location(0)vec4f{return evalMeshletShade(i,ff);}@fragment fn fs_meshlet_direct(i:MO,@builtin(front_facing)ff:bool)->@location(0)vec4f{let c=evalMeshletShade(i,ff);return vec4f(directTm(c.rgb,i.clip.xy,u_frame.viewport.zw,u_frame.renderParams.x,u_frame.renderParams.w,(u_frame.modeParams.w>>24u)&3u),1.0);}`;
export const MESHLET_RENDER_WGSL = `${MESHLET_RENDER_PRE}fn evalMeshletShade(i:MO,ff:bool)->vec4f{${MESHLET_VIZ}let ifl=i.ip.z;let mf=u32(round(max(m.windFlags.w,0.0)));let ex=(mf&1u)!=0u;let us=max(m.texMapping.y,0.001);let li=i32(round(m.texMapping.x));let ht=G4_PICTURES&&((ifl&16u)==0u)&&li>=0;let lu=u32(max(li,0));let tw=clamp(m.texMapping.z,0.0,1.0);let ns=m.texMapping.w;var ta=vec4f(1.0);var to=vec4f(1.0,1.0,1.0,0.5);var N=Ng;if(ht){let gx=mUvD(ux,us,i.mdata.x);let gy=mUvD(uy,us,i.mdata.x);let uv=mUv(i.uv,us,i.mdata.x,gx,gy);if(!G4_TRIPLANAR||tw<0.01){ta=mAlb(uv,lu,gx,gy,mf);let tn=recN(mNrm(uv,lu,gx,gy,mf).xy);to=mOrm(uv,lu,gx,gy,mf);N=safeNormalize(cotF(Ng,dx,dy,gx,gy)*vec3f(tn.xy*ns,max(tn.z,0.05)),Ng);}else{let w0=pow(abs(Ng),vec3f(6.0));let bw=w0/max(w0.x+w0.y+w0.z,1e-5);let tp=i.worldPos*us;let px=dx*us;let py=dy*us;var tra=vec4f(0.0);var tro=vec4f(0.0);var tnS=vec3f(0.0);if(bw.x>0.015){tra+=mAlb(tp.zy,lu,px.zy,py.zy,mf)*bw.x;tro+=mOrm(tp.zy,lu,px.zy,py.zy,mf)*bw.x;let nX=recN(mNrm(tp.zy,lu,px.zy,py.zy,mf).xy);let tX=vec3f(nX.xy*ns+Ng.zy,abs(nX.z)*Ng.x);tnS+=vec3f(tX.z,tX.y,tX.x)*bw.x;}if(bw.y>0.015){tra+=mAlb(tp.xz,lu,px.xz,py.xz,mf)*bw.y;tro+=mOrm(tp.xz,lu,px.xz,py.xz,mf)*bw.y;let nY=recN(mNrm(tp.xz,lu,px.xz,py.xz,mf).xy);let tY=vec3f(nY.xy*ns+Ng.xz,abs(nY.z)*Ng.y);tnS+=vec3f(tY.x,tY.z,tY.y)*bw.y;}if(bw.z>0.015){tra+=mAlb(tp.xy,lu,px.xy,py.xy,mf)*bw.z;tro+=mOrm(tp.xy,lu,px.xy,py.xy,mf)*bw.z;let nZ=recN(mNrm(tp.xy,lu,px.xy,py.xy,mf).xy);tnS+=vec3f(nZ.xy*ns+Ng.xy,abs(nZ.z)*Ng.z)*bw.z;}let trN=safeNormalize(tnS,Ng);if(tw>0.99){ta=tra;to=tro;N=trN;}else{let ua=mAlb(uv,lu,gx,gy,mf);let uo=mOrm(uv,lu,gx,gy,mf);let un=recN(mNrm(uv,lu,gx,gy,mf).xy);ta=mix(ua,tra,tw);to=mix(uo,tro,tw);N=safeNormalize(mix(safeNormalize(cotF(Ng,dx,dy,gx,gy)*vec3f(un.xy*ns,max(un.z,0.05)),Ng),trN,tw),Ng);}}}${HOLES}let icr=unpack4x8unorm(i.ip.x);let imt=unpack4x8unorm(i.ip.y);var al=select(m.baseColorRough.rgb,icr.rgb,(ifl&2u)!=0u)*ta.rgb;let rB=select(m.baseColorRough.w,icr.a,(ifl&4u)!=0u);let mB=select(m.metalClearcoat.x,imt.x,(ifl&8u)!=0u);var rg=clamp(rB*select(select(1.0,mix(0.65,1.35,to.g),ht),to.g,ex&&ht),0.03,0.98);var mt=clamp(mB*select(select(1.0,mix(0.88,1.06,to.b),ht&&mB>0.5),to.b,ex&&ht),0.0,1.0);let cv=clamp(i.attr.y,0.05,1.0);let ew=clamp(i.attr.x*1.65,0.0,1.0)*m.wearCavity.x;if(ew>0.002){al=mix(al,m.wearColorAniso.rgb,ew*0.72);rg=clamp(rg+m.wearCavity.z*ew,0.04,0.98);}let ao=clamp(mix(1.0,to.r,clamp(m.wearCavity.w,0.0,1.0))*mix(1.0,cv,clamp(m.wearCavity.y,0.0,1.0)),0.1,1.0);al*=mix(1.0,0.45+0.55*cv,clamp(m.wearCavity.y*0.55,0.0,0.85));var cc=m.metalClearcoat.y;var cr=clamp(m.metalClearcoat.z,0.03,0.95);var em=m.emissiveStrength.rgb*m.emissiveStrength.w;if((mf&2u)!=0u&&ht){let eGx=mUvD(ux,us,i.mdata.x);let eGy=mUvD(uy,us,i.mdata.x);em*=mAlb(mUv(i.uv,us,i.mdata.x,eGx,eGy),lu+1u,eGx,eGy,mf).rgb;}return shadePbrSurface(PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.mdata.x,i.mdata.y,0.0),m,Ng,N,dx,dy,ux,uy,al,rg,mt,cc,cr,ao,em);}${MESHLET_FS_ENTRIES}`;

function buildMeshletFieldRenderWgsl(fieldWgsl) {
  const s = String(fieldWgsl || ''), hIn = /\bstruct\s+G4FieldInput\b/.test(s), hOut = /\bstruct\s+G4MaterialOut\b/.test(s);
  const pre = (!hIn ? 'struct G4FieldInput{pos:vec3f,normal:vec3f,uv:vec2f,time:f32,curvature:f32,cavity:f32,thickness:f32,viewDir:vec3f,cameraPos:vec3f};\n' : '')
    + (!hOut ? 'struct G4MaterialOut{color:vec3f,roughness:f32,metallic:f32,height:f32,emissive:vec3f,clearcoat:f32};\n' : '');
  const hCam = !hIn || /\bcameraPos\s*:/.test(s), hU = /\bstruct\s+G4FieldUniforms\b/.test(s), hAo = /\bao\s*:/.test(s), hNo = /\bnormalOffset\s*:/.test(s);
  const hH = !hOut || /\bheight\s*:/.test(s), hEm = !hOut || /\bemissive\s*:/.test(s), hCo = !hOut || /\bclearcoat\s*:/.test(s);
  return `${MESHLET_RENDER_PRE}\n${pre}${s}\nfn evalMeshletShade(i:MO,ff:bool)->vec4f{${MESHLET_VIZ}let Vf=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let fi=G4FieldInput(i.worldPos,Ng,i.uv,u_frame.camPosTime.w,i.attr.x,i.attr.y,i.attr.w${hCam ? ',Vf,u_frame.camPosTime.xyz' : ''});${hU ? (/\bfn\s+g4_default_uniforms\b/.test(s) ? 'var g4u=g4_default_uniforms();let fo=g4_eval_material(fi,g4u);' : 'var g4u:G4FieldUniforms;let fo=g4_eval_material(fi,g4u);') : 'let fo=g4_eval_material(fi);'}var N=Ng;${hH ? 'let dhx=dpdx(fo.height);let dhy=dpdy(fo.height);let r1=cross(dy,Ng);let r2=cross(Ng,dx);let dt=dot(dx,r1);N=safeNormalize(N-select(vec3f(0.0),(dhx*r1+dhy*r2)/dt,abs(dt)>1e-10)*(m.texMapping.w*0.35),Ng);' : ''}${hNo ? 'N=safeNormalize(N+fo.normalOffset,Ng);' : ''}let ao=clamp(mix(1.0,clamp(i.attr.y,0.05,1.0),clamp(m.wearCavity.y*0.45,0.0,1.0))${hAo ? '*clamp(fo.ao,0.05,1.0)' : ''},0.08,1.0);return shadePbrSurface(PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.mdata.x,i.mdata.y,0.0),m,Ng,N,dx,dy,ux,uy,max(fo.color,vec3f(0.0)),clamp(fo.roughness,0.03,0.98),clamp(fo.metallic,0.0,1.0),${hCo ? 'clamp(fo.clearcoat,0.0,1.0)' : 'm.metalClearcoat.y'},clamp(m.metalClearcoat.z,0.03,0.95),ao,${hEm ? 'max(fo.emissive,vec3f(0.0))*m.emissiveStrength.w' : '(m.emissiveStrength.rgb*m.emissiveStrength.w)'});}\n${MESHLET_FS_ENTRIES}`;
}

// ============================================================================
// GPU Runtime (`attachMeshletRuntime`): Multi-Slab Pools + Single-Dispatch WG BVH
// + 2-Pass Hi-Z + Lazy Desktop VisBuffer / Mobile TBDR 1x Forward + Streaming Hook
// ============================================================================

const VIZ_MODES = ['beauty', 'clusters', 'lod'];
const ATTACH_SETTINGS = /* @__PURE__ */ (() => ({
  ...CUT_SETTINGS,
  id: ANYTHING, assets: ANYTHING, instances: ANYTHING, materials: ANYTHING, useSceneMaterials: ANYTHING,
  castShadow: ANYTHING, occlusionCulling: ANYTHING, doubleSided: ANYTHING, maxVisibleClusters: numberFrom(1),
  visBuffer: ANYTHING, preferVisBuffer: ANYTHING, visBufferMinClusters: numberFrom(0),
  maxSlabBytes: numberFrom(4096), enableStats: ANYTHING, streamer: ANYTHING, dagStreamer: ANYTHING, swRaster: ANYTHING,
  hiZMinClusters: numberFrom(0), bvhMinClusters: numberFrom(0),
  vizMode: [(v) => VIZ_MODES.includes(v) || VIZ_MODES[v] !== undefined, `one of ${VIZ_MODES.join(', ')}, or its place in that list`, VIZ_MODES],
}))();

let _nextMeshletRuntimeId = 1;
const NO_STATS = {
  visibleClusters: 0, visibleTriangles: 0, cullPercent: 0, drawCalls: 0,
  culledFrustum: 0, culledCone: 0, culledLod: 0, culledOcclusion: 0,
  perLodVisible: [0, 0, 0, 0], overflow: 0, droppedTiles: 0, traversalOverflowCount: 0,
};

function sharedField(looks, id) {
  const fields = new Set(looks.map((m) => m.fieldGraph?.wgsl ?? null));
  if (fields.size === 1) return [...fields][0];
  if (fields.size > 1) warnOnce(`Meshlet runtime "${id}" mixes defineMaterial() materials with others; all are drawn as plain ones. Attach each defineMaterial() material on its own.`);
  return null;
}

export function attachMeshletRuntime(renderer, assetOrOpts = {}, maybeOpts = null) {
  const asList = (a) => (Array.isArray(a) ? a : a ? [a] : []);
  const opts = readOptions(
    maybeOpts ? { ...maybeOpts, assets: assetOrOpts } : Array.isArray(assetOrOpts) || assetOrOpts?.isClodDag || assetOrOpts?.vertexData ? { assets: assetOrOpts } : assetOrOpts,
    ATTACH_SETTINGS,
    'attachMeshletRuntime',
    { asset: 'assets' },
  );
  const assets = asList(opts.assets);
  if (!assets.length) throw new Error('attachMeshletRuntime requires opts.assets.');

  const id = String(opts.id ?? `meshlet_${_nextMeshletRuntimeId++}`);
  const cullId = `${id}-cull`, drawId = `${id}-draw`, pass2Id = `${id}-pass2`, shadowId = `${id}_shadow`, pickId = `${id}_pick`;
  const multiSlab = packMultiSlabAssets(assets, { maxSlabBytes: opts.maxSlabBytes });
  if (multiSlab.slabs.length > 1) {
    warnOnce(`attachMeshletRuntime("${id}"): packed assets span ${multiSlab.slabs.length} geometry slabs (> single-slab limit); v1.1 draws only slab 0. Split assets across separate attachMeshletRuntime() calls until multi-slab dispatch ships in v1.2+.`);
  }
  const own = opts.materials?.length
    ? opts.materials.map((source, i) => ({ source, look: normalizeMaterial(source), label: String(source.id ?? source.name ?? `${id}[${i}]`), textures: null, oldTextures: null, images: null }))
    : null;
  const useSceneMaterials = opts.useSceneMaterials ?? !own;
  const pack = (list) => packInstancesBatch(assets, multiSlab.starts, list, !useSceneMaterials, id);
  let batch = pack(opts.instances);

  const hiZThreshold = opts.hiZMinClusters ?? DEFAULT_HIZ_MIN_CLUSTERS;
  const bvhThreshold = opts.bvhMinClusters ?? DEFAULT_BVH_MIN_CLUSTERS;
  const defaultOccl = opts.occlusionCulling !== undefined ? Boolean(opts.occlusionCulling) : (batch.totalWork > hiZThreshold);
  const state = {
    vizMode: 0,
    errorThresholdPx: opts.errorThresholdPx ?? 1.5,
    enableConeCull: opts.enableConeCull !== false,
    enableFrustumCull: opts.enableFrustumCull !== false,
    enableLodCut: opts.enableLodCut !== false,
    forcedLod: opts.forcedLod != null ? (opts.forcedLod | 0) : -1,
    maxDrawDist: opts.maxDrawDist ?? 0,
    castShadow: opts.castShadow !== false,
    occlusionCulling: defaultOccl,
    useSceneMaterials,
    enableStats: Boolean(opts.enableStats),
    slabCount: multiSlab.slabCount,
    visBufferActive: false,
    renderPath: 'forward-1x',
  };
  const set = (key, value, where) => {
    const good = readOptions({ [key]: value }, ATTACH_SETTINGS, where)[key];
    if (good !== undefined) state[key] = key === 'vizMode' && typeof good === 'string' ? VIZ_MODES.indexOf(good) : good;
    return state[key];
  };
  set('vizMode', opts.vizMode, 'attachMeshletRuntime');

  let prevBatchBuf = new Uint8Array(batch.buf).slice();
  const rteOrigin = new Float64Array(3);
  let disposed = false, attached = false, reading = false, depthAsked = false, shadowDirty = true, runShadowCull = true, drawPassRegistered = false, visPending = false;
  let cullMode = 'back', holes = false, field = null, traits = 0, runHiZ = false, pass2Pending = false, skipMainCull = false, device = null, queue = null;
  let batchVer = 1, lastCullKey = '', steadyCullHits = 0, lastPullKey = '';
  let g = {}, textures = null, texturesProm = null, texturesDirty = false, lastStats = NO_STATS;
  let visController = null;
  const streamer = opts.streamer ?? null;
  const dagOpt = opts.dagStreamer ?? (typeof streamer?.encodeResetFeedback === 'function' ? streamer : null);
  let dagStreamer = typeof dagOpt?.beginFrame === 'function' ? dagOpt : null;
  let ownsDagStreamer = false, dagStreamerProm = null;
  const cullF32 = new Float32Array(60), cullU32 = new Uint32Array(cullF32.buffer);
  const cull2F32 = new Float32Array(60), cull2U32 = new Uint32Array(cull2F32.buffer);
  const shadowF32 = new Float32Array(60), shadowU32 = new Uint32Array(shadowF32.buffer);
  const pullU32 = new Uint32Array(8), pullF32 = new Float32Array(pullU32.buffer);

  const supported = typeof renderer?.addComputePass === 'function' && (renderer.backend ?? 'webgpu') === 'webgpu' && typeof GPUShaderStage !== 'undefined';
  if (renderer && !supported) warnOnce(`attachMeshletRuntime("${id}") needs WebGPU; this viewer draws with "${renderer.backend ?? 'unknown'}", so the meshlets are not shown. Add normal objects instead.`);
  const core = supported ? renderer.renderer ?? renderer : null;
  const host = core ?? renderer;

  const useBvhTraversal = () => batch.totalWork > bvhThreshold && multiSlab.bvhNodeCount > 0 && !(batch.count === 1 && multiSlab.bvhNodeCount > GIANT_SINGLE_INSTANCE_BVH_THRESHOLD);
  const useTwoPassHiZ = () => state.occlusionCulling && (opts.occlusionCulling === true || batch.totalWork > hiZThreshold);

  const bufferLimit = () => Math.min(device.limits?.maxStorageBufferBindingSize ?? DEFAULT_MAX_SLAB_BYTES, device.limits?.maxBufferSize ?? 268435456);
  const makeBuffer = (what, size, usage, data) => {
    if (size > bufferLimit()) {
      throw new Error(`[Gelatin] Meshlet ${what} buffer (${(size / 1048576).toFixed(1)} MiB) exceeds WebGPU device limit (${(bufferLimit() / 1048576).toFixed(1)} MiB).`);
    }
    const b = device.createBuffer({ size: Math.max(16, size), usage });
    if (data?.byteLength) queue.writeBuffer(b, 0, data);
    return b;
  };
  const computePipeline = (layout, module, entryPoint, constants = null) => device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module, entryPoint, ...(constants ? { constants } : {}) },
  });
  const group = (layout, buffers, views = []) => device.createBindGroup({
    layout,
    entries: [...buffers.map((b) => (b.buffer ? b : { buffer: b })), ...views].map((resource, binding) => ({ binding, resource })),
  });
  const bindings = (visibility, kinds) => [...kinds].map((k, binding) => ({
    binding,
    visibility: Array.isArray(visibility) ? visibility[binding] : visibility,
    buffer: { type: { u: 'uniform', s: 'storage', r: 'read-only-storage' }[k] },
  }));

  const warnRt = (code, e) => {
    const m = `attachMeshletRuntime("${id}"): ${code}: ${e?.message ?? e}`;
    if (host?.opts?.onWarning) host.opts.onWarning({ code, message: m, error: e }); else warnOnce(m);
    return null;
  };
  const mkCounts = (flags) => [batch.totalWork, batch.count, g.visible.size >>> 3, flags, multiSlab.maxTris * 3, g.occluded.size >>> 3, 0, 0];
  const cullGrids = () => [
    batch.count <= 65535 ? [batch.count, 1, 1] : [65535, Math.ceil(batch.count / 65535), 1],
    [Math.min(65535, Math.max(1, Math.ceil(batch.totalWork / 64))), 1, 1],
  ];
  const changed = (value) => { core?.opts?.onNeedsFrame?.(); return value; };
  const markShadowDirty = () => { shadowDirty = true; host?.invalidateSunShadow?.(); };
  const askDepth = (on) => { if (on !== depthAsked) { depthAsked = on; renderer.requestDepthResolve(on); } };

  const applyRteToBatch = (b, ox, oy, oz) => {
    const f = b.f32, p64 = b.pos64;
    for (let i = 0; i < b.count; i++) {
      const o = i * 24, p = i * 3;
      f[o + 3] = p64[p] - ox;
      f[o + 7] = p64[p + 1] - oy;
      f[o + 11] = p64[p + 2] - oz;
    }
  };
  const setRteOrigin = (ox = 0, oy = 0, oz = 0) => {
    const nx = Number(ox) || 0, ny = Number(oy) || 0, nz = Number(oz) || 0;
    if (nx === rteOrigin[0] && ny === rteOrigin[1] && nz === rteOrigin[2]) return false;
    const dx = nx - rteOrigin[0], dy = ny - rteOrigin[1], dz = nz - rteOrigin[2];
    rteOrigin[0] = nx; rteOrigin[1] = ny; rteOrigin[2] = nz;
    if (prevBatchBuf.byteLength === batch.buf.byteLength) {
      const pf = new Float32Array(prevBatchBuf.buffer, prevBatchBuf.byteOffset, batch.count * 24);
      for (let i = 0; i < batch.count; i++) {
        const o = i * 24;
        pf[o + 3] -= dx; pf[o + 7] -= dy; pf[o + 11] -= dz;
      }
    }
    applyRteToBatch(batch, nx, ny, nz);
    batchVer++;
    lastCullKey = '';
    steadyCullHits = 0;
    markShadowDirty();
    if (attached && g.instances) uploadInstances();
    return true;
  };
  const uploadInstances = () => {
    if (batch.count) {
      queue.writeBuffer(g.instances, 0, batch.buf);
      if (g.dynSlab) {
        queue.writeBuffer(g.dynSlab, g.dynOff.instByteOff, batch.buf);
        queue.writeBuffer(g.dynSlab, g.dynOff.prevInstByteOff, prevBatchBuf.byteLength === batch.buf.byteLength ? prevBatchBuf : batch.buf);
        prevBatchBuf = new Uint8Array(batch.buf).slice();
      }
    }
  };

  const fitBuffers = () => {
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, limit = bufferLimit();
    const visible = 8 * clamp(batch.maxVisibleClusters, 256, Math.max(256, Math.min(opts.maxVisibleClusters ?? MAX_VISIBLE_CLUSTERS, Math.floor(limit / 8))));
    const prevVisBytes = Math.max(256, Math.ceil(Math.max(256, batch.count * 1024) / 32) * 4);
    const fit = (name, what, size, usage) => {
      if (g[name]?.size >= size) return;
      g[name]?.destroy();
      g[name] = makeBuffer(what, size, usage);
      g.groups = null;
    };
    fit('instances', 'instance', Math.max(batch.buf.byteLength, MESHLET_INSTANCE_BYTES), S | CD);
    fit('visible', 'visible cluster', visible, S);
    fit('occluded', 'occluded queue', visible, S);
    fit('prevVis', 'persistent visibility bitmask', prevVisBytes, S | CD);

    // Packed dynamic ByteAddressBuffer slab for VisBuffer: [instances | prevInstances | assetInfo | ownMaterials]
    const instBytes = Math.max(batch.buf.byteLength, MESHLET_INSTANCE_BYTES);
    const infoBytes = multiSlab.assetInfo.byteLength;
    const matBytes = (own?.length ?? 1) * 160;
    g.dynOff = {
      instByteOff: 0,
      prevInstByteOff: instBytes,
      infoByteOff: instBytes * 2,
      matByteOff: instBytes * 2 + infoBytes,
      instWordOff: 0,
      prevInstWordOff: instBytes >>> 2,
      infoWordOff: (instBytes * 2) >>> 2,
      matWordOff: (instBytes * 2 + infoBytes) >>> 2,
    };
    fit('dynSlab', 'dynamic slab', instBytes * 2 + infoBytes + matBytes, S | CD);
    queue.writeBuffer(g.dynSlab, g.dynOff.infoByteOff, multiSlab.assetInfo);

    if (state.castShadow) {
      for (const k of [0, 1]) {
        fit(`shadowVisible${k}`, 'shadow', visible, S);
        fit(`shadowDraw${k}`, 'shadow draw', 96, S | GPUBufferUsage.INDIRECT | CD);
      }
    }
    uploadInstances();
  };

  const groups = () => {
    if (g.groups) return g.groups;
    const hiZ = [state.occlusionCulling && g.hiZ ? g.hiZ.view : g.noHiZ];
    const own3 = textures?.views().main ?? core.pbrBaker;
    const slab0 = g.geomSlabs[0];
    const cullP1 = { buffer: g.cull, offset: 0, size: 240 };
    const cullP2 = { buffer: g.cull, offset: 256, size: 240 };
    const pullP1 = { buffer: g.pullCfg, offset: 0, size: 32 };
    const pullP2 = { buffer: g.pullCfg, offset: 256, size: 32 };
    return (g.groups = {
      bvh: group(g.bvhLayout, [cullP1, g.instances, g.info, g.bvh, g.clusters, g.visible, g.occluded, g.draw, g.prevVis], hiZ),
      bvhPass2: group(g.bvhLayout, [cullP2, g.instances, g.info, g.bvh, g.clusters, g.visible, g.occluded, g.draw, g.prevVis], hiZ),
      draw: g.drawLayout ? group(g.drawLayout, [pullP1, slab0, g.clusters, g.visible, g.instances, g.info, g.materials], [own3.albedoView, own3.normalView, own3.ormView]) : null,
      drawPass2: g.drawLayout ? group(g.drawLayout, [pullP2, slab0, g.clusters, g.visible, g.instances, g.info, g.materials], [own3.albedoView, own3.normalView, own3.ormView]) : null,
      pick: group(g.pickLayout, [pullP1, g.visible, g.clusters, slab0, g.instances, g.info]),
      shadows: g.shadowVisible0 ? [0, 1].map((k) => {
        const cull = { buffer: g.shadowCull, offset: k * 256, size: 240 };
        const visible = g[`shadowVisible${k}`], indirect = g[`shadowDraw${k}`];
        return {
          indirect,
          bvh: group(g.bvhLayout, [cull, g.instances, g.info, g.bvh, g.clusters, visible, g.occluded, indirect, g.prevVis], [g.noHiZ]),
          draw: group(g.shadowLayout, [pullP1, visible, g.clusters, slab0, g.instances, g.info]),
        };
      }) : [],
    });
  };

  const placeMaterials = () => {
    texturesDirty = false;
    if (textures?.place(own).replaced) g.groups = null;
    const data = new Float32Array(own.length * 40);
    own.forEach((m, i) => {
      packMaterialGpu(m.look, data, i * 40, { images: m.images, customLayerMap: core.pbrBaker.customLayerMap });
      traits |= materialTraits(data, i * 40, Boolean(m.look.fieldGraph));
    });
    queue.writeBuffer(g.materials, 0, data);
    if (g.dynSlab && g.dynOff) queue.writeBuffer(g.dynSlab, g.dynOff.matByteOff, data);
  };

  const syncSceneMaterials = () => {
    const places = batch.usedMaterials.map((i) => {
      const found = core.sceneMaterial(i);
      if (!found && i > 0) warnOnce(`Meshlet runtime "${id}": the scene has no material ${i}.`);
      return found?.slot ?? 0;
    });
    if (batch.places?.every((p, i) => p === places[i])) return;
    batch.places = places;
    const slots = new Map(batch.usedMaterials.map((m, i) => [m, places[i]]));
    batch.materials.forEach((m, i) => { batch.u32[i * 24 + 18] = slots.get(m); });
    uploadInstances();
  };

  // 2-Pass `var<workgroup>` Hi-Z Pyramid Builder (4 mips per dispatch -> 2-3 dispatches total instead of 10!)
  const ensureHiZ = (srcW, srcH, depth) => {
    const w = clamp(prevPow2(Math.max(1, srcW >> 1)), 1, 512);
    const h = clamp(prevPow2(Math.max(1, srcH >> 1)), 1, 256);
    const C = GPUShaderStage.COMPUTE;
    if (!g.hiZPipes) {
      const wgPipe = (sampleType, code, entry) => {
        const layout = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: C, buffer: { type: 'uniform' } },
            { binding: 1, visibility: C, texture: { sampleType, viewDimension: '2d' } },
            { binding: 2, visibility: C, storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' } },
            { binding: 3, visibility: C, storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' } },
            { binding: 4, visibility: C, storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' } },
            { binding: 5, visibility: C, storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' } },
          ],
        });
        return { layout, pipeline: computePipeline(layout, device.createShaderModule({ code }), entry) };
      };
      g.hiZPipes = {
        wgDepth: wgPipe('depth', HIZ_WORKGROUP_WGSL, 'cs_hiz_wg_depth'),
        wgChain: wgPipe('unfilterable-float', HIZ_WORKGROUP_CHAIN_WGSL, 'cs_hiz_wg_chain'),
      };
    }
    if (g.hiZ?.w !== w || g.hiZ.h !== h || g.hiZ.srcW !== srcW || g.hiZ.srcH !== srcH) {
      g.hiZ?.destroy();
      const mips = Math.floor(Math.log2(Math.max(w, h))) + 1;
      const texture = device.createTexture({
        size: [w, h, 1], mipLevelCount: mips, dimension: '2d', format: 'r32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      const levels = Array.from({ length: mips }, (_, m) => texture.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1 }));
      const passStarts = [];
      for (let m = 0; m < mips; m += 4) passStarts.push(m);
      const data = new Uint32Array(passStarts.length * 64);
      passStarts.forEach((m, pi) => {
        const cnt = Math.min(4, mips - m);
        const sw = m === 0 ? srcW : Math.max(1, w >> (m - 1));
        const sh = m === 0 ? srcH : Math.max(1, h >> (m - 1));
        const dw = Math.max(1, w >> m), dh = Math.max(1, h >> m);
        data.set([sw, sh, dw, dh, cnt, 0, 0, 0], pi * 64);
      });
      const sizes = makeBuffer('Hi-Z', data.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, data);
      // Distinct 1x1 r32float scratch storage textures prevent WebGPU writable storage-texture subresource aliasing on tail mips!
      const dummyTex = [0, 1, 2].map(() => device.createTexture({
        size: [1, 1, 1], dimension: '2d', format: 'r32float', usage: GPUTextureUsage.STORAGE_BINDING,
      }));
      const dummyViews = dummyTex.map((t) => t.createView());
      const buildBg = (pi, from) => {
        const m = passStarts[pi];
        const v0 = levels[m];
        const v1 = m + 1 < mips ? levels[m + 1] : dummyViews[0];
        const v2 = m + 2 < mips ? levels[m + 2] : dummyViews[1];
        const v3 = m + 3 < mips ? levels[m + 3] : dummyViews[2];
        const pipe = pi === 0 ? g.hiZPipes.wgDepth : g.hiZPipes.wgChain;
        return group(pipe.layout, [{ buffer: sizes, offset: pi * 256, size: 32 }], [from, v0, v1, v2, v3]);
      };
      g.hiZ = {
        w, h, srcW, srcH, mips, passStarts, buildBg,
        steps: passStarts.map((m, pi) => (pi === 0 ? null : buildBg(pi, levels[m - 1]))),
        depth: null,
        view: texture.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: mips }),
        destroy() { texture.destroy(); sizes.destroy(); for (const dt of dummyTex) dt.destroy(); },
      };
      g.groups = null;
    }
    if (g.hiZ.depth !== depth) {
      g.hiZ.depth = depth;
      g.hiZ.steps[0] = g.hiZ.buildBg(0, depth);
    }
  };

  const freeAll = () => {
    visPending = false;
    if (visController) {
      host?.unregisterVisBufferProvider?.(id);
      visController.destroy?.();
      visController = null;
      state.visBufferActive = false;
    }
    if (ownsDagStreamer && dagStreamer) {
      dagStreamer.dispose?.();
      dagStreamer = null;
      ownsDagStreamer = false;
    }
    dagStreamerProm = null;
    if (g.geomSlabs) for (const sb of g.geomSlabs) sb?.destroy?.();
    for (const [k, made] of Object.entries(g)) {
      if (k !== 'geomSlabs') made?.destroy?.();
    }
    textures?.dispose();
    textures = null;
    texturesProm = null;
    g = {};
  };

  const createAll = (ctx) => {
    device = ctx.device;
    queue = ctx.queue;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    g.bvhLayout = ctx.bindGroupLayout;

    // Multi-slab quantized geometry GPU buffers (respects mobile 128 MiB maxStorageBufferBindingSize!)
    g.geomSlabs = multiSlab.slabs.map((slab) => makeBuffer(`geomSlab[${slab.index}]`, slab.geomSlab.byteLength, S, slab.geomSlab));
    g.clusters = makeBuffer('meshlet descriptor', multiSlab.descriptors.byteLength, S, multiSlab.descriptors);
    g.bvh = makeBuffer('group BVH8', multiSlab.bvhNodes.byteLength, S, multiSlab.bvhNodes);
    g.info = makeBuffer('asset', multiSlab.assetInfo.byteLength, S, multiSlab.assetInfo);
    g.draw = makeBuffer('draw', 96, GPUBufferUsage.INDIRECT | S | GPUBufferUsage.COPY_SRC);
    g.pass2Ind = makeBuffer('pass2 indirect', 16, GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST);
    g.readback = makeBuffer('readback', 96, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    g.cull = makeBuffer('cull', 512, U);
    g.shadowCull = makeBuffer('shadow cull', 512, U);
    g.pullCfg = makeBuffer('pull cfg', 512, U);
    g.noHiZTexture = device.createTexture({ size: [1, 1, 1], dimension: '2d', format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    queue.writeTexture({ texture: g.noHiZTexture }, new Float32Array([0]), { bytesPerRow: 4 }, [1, 1, 1]);
    g.noHiZ = g.noHiZTexture.createView();
    g.materials = makeBuffer('material', (own?.length ?? 1) * 160, S);
    batch.places = null;
    fitBuffers();
    if (own) {
      for (const m of own) { m.textures = m.oldTextures = m.images = null; }
      placeMaterials();
      const myDev = device;
      texturesProm = import('../gpu/material-textures.mjs').then(({ MaterialTextures }) => {
        if (disposed || device !== myDev) return null;
        textures = new MaterialTextures(device, core.pbrBaker, { lazyBase: true, oneSet: true, onReady: () => { texturesDirty = true; changed(); } });
        for (const m of own) textures.attach(m, null);
        placeMaterials();
        return textures.ready;
      }).catch(() => {
        // Keep scalar own-material PBR active if optional MaterialTextures chunk fails to load.
        return null;
      });
    }

    const statsConst = { G4_STATS: state.enableStats ? 1 : 0 };
    const bvhMod = device.createShaderModule({ code: MESHLET_BVH_CULL_WGSL });
    g.bvhMod = bvhMod;
    g.pipes = {
      bvhReset: computePipeline(g.bvhLayout, bvhMod, 'cs_reset_clod', statsConst),
      bvhPass1: computePipeline(g.bvhLayout, bvhMod, 'cs_bvh_traverse_pass1', statsConst),
      direct: computePipeline(g.bvhLayout, bvhMod, 'cs_cull_direct', statsConst),
      bvhPass2: computePipeline(g.bvhLayout, bvhMod, 'cs_hiz_retest_pass2', statsConst),
      bvhClamp: computePipeline(g.bvhLayout, bvhMod, 'cs_clamp_clod', statsConst),
    };
    attached = true;
    markShadowDirty();

    // Lazy Desktop VisBuffer activation (skipped cleanly on Mobile/Apple TBDR, Firefox/blank-adapter without primitive-index, MSAA > 1 & small scenes unless visBuffer: true!)
    const caps = host?.capabilities?.() ?? {};
    if (dagOpt && !dagStreamer && !dagStreamerProm) {
      const myDev = device;
      dagStreamerProm = loadDagStreamerModule().then(({ OutOfCoreDagStreamer }) => {
        if (disposed || device !== myDev) return null;
        const cfg = typeof dagOpt === 'object' ? dagOpt : {};
        dagStreamer = new OutOfCoreDagStreamer(device, { isMobile: Boolean(caps.isMobileTbdr), ...cfg });
        ownsDagStreamer = true;
        return dagStreamer;
      }).catch((e) => { dagStreamerProm = null; return warnRt('meshlet-dag-streamer-load-failed', e); });
    }
    const msaaNow = host?.getFrameGraphTargets?.()?.msaa ?? 1;
    const ai = caps.adapterInfo ?? host?.adapter?.info, infoStr = ai ? `${ai.vendor ?? ''} ${ai.architecture ?? ''} ${ai.device ?? ''} ${ai.description ?? ''}`.trim() : null;
    const hasPrim = !caps.forceBaseline && Boolean(device?.features?.has('primitive-index') || device?.features?.has('chromium-experimental-primitive-id'));
    const tbdrOrSlowVis = Boolean(caps.isMobileTbdr || caps.isTbdr || (infoStr && /apple|mali|adreno|powervr|immortalis/i.test(infoStr)) || (!hasPrim && (/Firefox\//i.test(typeof navigator !== 'undefined' ? navigator.userAgent : '') || (ai && !infoStr))));
    const wantVis = opts.visBuffer === true || (opts.visBuffer !== false && !tbdrOrSlowVis && msaaNow <= 1 && batch.totalWork >= (opts.visBufferMinClusters ?? 256) && typeof host?.registerVisBufferProvider === 'function');
    const dropFwd = () => { if (drawPassRegistered) { renderer.removeCustomPass?.(drawId); renderer.removeCustomPass?.(pass2Id); drawPassRegistered = false; } };
    const fallFwd = () => { if (!disposed && attached && !state.visBufferActive && !drawPassRegistered) registerForwardDraw(); };
    const mountVis = (visMod) => {
      if (disposed || !attached || visController || !visMod.shouldUseVisBuffer(host, opts, batch.totalWork, device)) return;
      const slab0 = multiSlab.slabs[0];
      visController = visMod.createVisBufferController({
        id, device, queue, renderer: host, fieldWgsl: field, cullMode,
        swRaster: opts.swRaster ?? host?.opts?.swRaster ?? false,
        getResources: () => {
          const own3 = textures?.views().main ?? core.pbrBaker;
          return {
            geomSlab: g.geomSlabs?.[0],
            dynSlab: g.dynSlab,
            visList: g.visible,
            drawIndirect: g.draw,
            maxVisClusters: g.visible ? (g.visible.size >>> 3) : 65536,
            qVertWordOff: slab0.qVertWordOff,
            mVertWordOff: slab0.mVertWordOff,
            mTriWordOff: slab0.mTriWordOff,
            descWordOff: slab0.descWordOff,
            instWordOff: g.dynOff.instWordOff,
            prevInstWordOff: g.dynOff.prevInstWordOff,
            infoWordOff: g.dynOff.infoWordOff,
            matWordOff: g.dynOff.matWordOff,
            ownAlbedoView: own3.albedoView,
            ownNormalView: own3.normalView,
            ownOrmView: own3.ormView,
          };
        },
        getMaterialBins: () => (useSceneMaterials ? (batch.places ?? batch.usedMaterials) : batch.usedMaterials),
        getDrawParams: () => ({ vizMode: state.vizMode, useOwnMat: !useSceneMaterials, hasOwnTex: !useSceneMaterials, matTraits }),
        onAfterPass1Depth: (enc, depthView, w, h) => encodePass2HiZ(enc, depthView, w, h),
      });
      host.registerVisBufferProvider?.(visController);
      state.visBufferActive = true;
      state.renderPath = visController.usePrimitiveIndex ? 'visbuffer-prim-index' : 'visbuffer-baseline';
      dropFwd();
      changed();
    };
    if (wantVis) {
      if (_visBufMod) mountVis(_visBufMod);
      else {
        visPending = true;
        loadVisBufferModule().then((visMod) => {
          visPending = false; mountVis(visMod); fallFwd();
        }).catch((e) => {
          visPending = false; warnRt('meshlet-visbuffer-load-failed', e); fallFwd();
        });
      }
    }

    return { destroy() { freeAll(); attached = false; } };
  };

  const updateUniforms = (ctx) => {
    if (texturesDirty) placeMaterials();
    if (useSceneMaterials) syncSceneMaterials();
    if (readLooks()) queueMicrotask(() => { if (attached && !disposed) { attach(); changed(); } });
    if (ctx.rteOrigin64) setRteOrigin(ctx.rteOrigin64[0], ctx.rteOrigin64[1], ctx.rteOrigin64[2]);
    if (dagStreamer) {
      dagStreamer.beginFrame?.();
      dagStreamer.uploadDirtyPageTable?.();
    }
    const { width, height } = ctx;
    const camIn = (ctx.viewProj && ctx.eyeRel && (rteOrigin[0] || rteOrigin[1] || rteOrigin[2]))
      ? { ...ctx.camera, viewProjReversedZ: ctx.viewProj, eye: ctx.eyeRel }
      : ctx.camera;
    const { vp, eye, near, isOrtho, projScale } = readCamera(camIn, width, height);
    const sunDirty = host?.isSunShadowDirty?.();
    runShadowCull = state.castShadow && (shadowDirty || sunDirty !== false);
    const opaqueVer = host?.opaqueVersion ?? -1;
    const cullKey = `${batchVer}:${opaqueVer}:${width}x${height}:${state.errorThresholdPx}:${state.enableConeCull ? 1 : 0}:${state.enableFrustumCull ? 1 : 0}:${state.enableLodCut ? 1 : 0}:${state.forcedLod}:${state.maxDrawDist}:${state.occlusionCulling ? 1 : 0}:${isOrtho ? 1 : 0}:${projScale.toFixed(2)}:${eye[0].toFixed(4)},${eye[1].toFixed(4)},${eye[2].toFixed(4)}:${vp[0].toFixed(5)},${vp[1].toFixed(5)},${vp[2].toFixed(5)},${vp[5].toFixed(5)},${vp[6].toFixed(5)},${vp[9].toFixed(5)},${vp[10].toFixed(5)},${vp[12].toFixed(4)},${vp[13].toFixed(4)},${vp[14].toFixed(4)}`;
    const lodFlags = (state.enableLodCut ? 4 : 0) | (state.forcedLod >= 0 ? 8 | ((state.forcedLod & 15) << 4) : 0) | (isOrtho ? 256 : 0) | (streamer ? 1024 : 0);
    // Cache static camera + static instances + static opaque occluders after 2 settled Hi-Z frames (matches renderer scatterCullKey!).
    if (!streamer && !state.enableStats && cullKey === lastCullKey && steadyCullHits >= 2) {
      skipMainCull = true;
      runHiZ = false;
      pass2Pending = false;
    } else {
      skipMainCull = false;
      if (cullKey === lastCullKey) steadyCullHits++;
      else { lastCullKey = cullKey; steadyCullHits = 0; }
      runHiZ = false;
      pass2Pending = false;
      cullF32[59] = 0;
      if (state.occlusionCulling) {
        const depth = renderer.getResolvedDepthView(), before = renderer.getPrevViewProj();
        if (depth && before && renderer.hasValidPrevDepth()) {
          ensureHiZ(width, height, depth);
          cullF32.set(before, 40);
          cullF32.set([g.hiZ.w, g.hiZ.h, g.hiZ.mips - 1, 1], 56);
          runHiZ = true;
          if (before.some((v, k) => v !== Math.fround(vp[k]))) changed();
        }
      }
      const twoPassFlag = (runHiZ && useTwoPassHiZ()) ? 2048 : 0;
      const baseFlags = lodFlags | (state.enableFrustumCull ? 1 : 0) | (state.enableConeCull && cullMode === 'back' && !isOrtho ? 2 : 0);

      if (ctx.frustumPlanes) cullF32.set(ctx.frustumPlanes);
      else extractReversedZFrustumPlanes(vp, cullF32);
      cullF32.set([...eye, projScale, state.errorThresholdPx, state.maxDrawDist, 0, near], 24);
      cullU32.set(mkCounts(baseFlags | twoPassFlag), 32);
      queue.writeBuffer(g.cull, 0, cullF32);
      if (twoPassFlag) {
        cull2F32.set(cullF32);
        cull2F32.set(vp, 40);
        cull2U32.set(mkCounts(baseFlags), 32);
        queue.writeBuffer(g.cull, 256, cull2F32);
      }
    }

    if (runShadowCull) {
      [ctx.shadowFrustumPlanes0, ctx.shadowFrustumPlanes1].forEach((planes, k) => {
        if (planes) shadowF32.set(planes);
        shadowF32.set([...eye, projScale, state.errorThresholdPx, 0, 0, near], 24);
        shadowU32.set(mkCounts((lodFlags & ~2048) | 512 | (planes ? 1 : 0)), 32);
        queue.writeBuffer(g.shadowCull, k * 256, shadowF32);
      });
    }

    const slab0 = multiSlab.slabs[0], ownFlag = useSceneMaterials ? 0 : 1;
    const pKey = `${slab0.qVertWordOff}:${slab0.mVertWordOff}:${slab0.mTriWordOff}:${state.vizMode}:${ownFlag}`;
    if (pKey !== lastPullKey) {
      lastPullKey = pKey;
      pullU32.set([slab0.qVertWordOff, slab0.mVertWordOff, slab0.mTriWordOff, 0]);
      pullF32.set([state.vizMode, ownFlag, ownFlag, 0], 4);
      queue.writeBuffer(g.pullCfg, 0, pullU32);
      queue.writeBuffer(g.pullCfg, 256, pullU32);
    }
  };

  const buildHiZPyramid = (encoder) => {
    const p = encoder.beginComputePass();
    g.hiZ.passStarts.forEach((m, pi) => {
      p.setPipeline(pi === 0 ? g.hiZPipes.wgDepth.pipeline : g.hiZPipes.wgChain.pipeline);
      p.setBindGroup(0, g.hiZ.steps[pi]);
      const dw = Math.max(1, g.hiZ.w >> m), dh = Math.max(1, g.hiZ.h >> m);
      p.dispatchWorkgroups(Math.ceil(dw / 16), Math.ceil(dh / 16), 1);
    });
    p.end();
  };

  // True Two-Pass Hi-Z step 2: called AFTER Pass-1 visible clusters have rasterized to `pass1DepthView`!
  // Rebuilds conservative HZB from Pass-1 depth, then runs bvhPass2 (rescuing occluded instances/BVH nodes/leaves) + clamp.
  const encodePass2HiZ = (encoder, pass1DepthView, w, h) => {
    if (!pass2Pending || !pass1DepthView || !g.draw || !g.pipes?.bvhPass2) return false;
    pass2Pending = false;
    ensureHiZ(w, h, pass1DepthView);
    buildHiZPyramid(encoder);
    if (g.pass2Ind && typeof encoder.copyBufferToBuffer === 'function') {
      encoder.copyBufferToBuffer(g.draw, 36, g.pass2Ind, 0, 12);
    }
    const bg2 = groups().bvhPass2;
    const p2 = encoder.beginComputePass();
    p2.setPipeline?.(g.pipes.bvhPass2);
    p2.setBindGroup(0, bg2);
    if (g.pass2Ind && typeof p2.dispatchWorkgroupsIndirect === 'function') {
      p2.dispatchWorkgroupsIndirect(g.pass2Ind, 0);
    } else {
      p2.dispatchWorkgroups(Math.ceil(Math.min(batch.maxVisibleClusters, 65535) / 64), 1, 1);
    }
    p2.setPipeline?.(g.pipes.bvhClamp);
    p2.setBindGroup(0, bg2);
    p2.dispatchWorkgroups(1, 1, 1);
    p2.end();
    return true;
  };

  // Run previous-frame HZB pyramid in beforeDispatch (writes storage hiZTex before Pass-1 compute reads it).
  const beforeDispatch = ({ encoder }) => {
    if (dagStreamer) dagStreamer.encodeResetFeedback?.(encoder);
    if (!runHiZ) return;
    buildHiZPyramid(encoder);
  };

  let matTraits = { hasPictures: true, hasCoat: true, hasAniso: true, hasSss: true, hasTriplanar: false };
  const looks = () => (own && !useSceneMaterials ? own.map((m) => m.look) : batch.usedMaterials.map((i) => core.sceneMaterial(i)?.look).filter(Boolean));
  const readLooks = () => {
    const now = looks(), was = [cullMode, holes, field];
    cullMode = opts.cullMode ?? (opts.doubleSided || now.some((m) => m.doubleSided) ? 'none' : 'back');
    holes = now.some((m) => m.alphaCutoff > 0.001);
    field = sharedField(now, id);
    if (now.length > 0) {
      matTraits = {
        hasPictures: now.some((m) => Boolean((m.texture && m.texture !== 'none') || TEXTURE_SLOTS.some((k) => Boolean(m[k])))),
        hasCoat: now.some((m) => (m.clearcoat ?? 0) > 0.001),
        hasAniso: now.some((m) => Math.abs(m.anisotropy ?? 0) > 0.001),
        hasSss: now.some((m) => (m.sss ?? 0) > 0.001),
        hasTriplanar: now.some((m) => (m.triplanar ?? 0) > 0.001),
      };
    }
    return cullMode !== was[0] || holes !== was[1] || field !== was[2];
  };

  const registerForwardDraw = (force = false) => {
    if (disposed || state.visBufferActive || (!force && drawPassRegistered)) return;
    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
    const drawable = () => batch.count > 0 && batch.totalWork > 0;
    const texture = (binding) => ({ binding, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } });
    const rawWgsl = field ? buildMeshletFieldRenderWgsl(field) : holes ? MESHLET_RENDER_WGSL : MESHLET_RENDER_WGSL.replace(HOLES, '');
    const dgWgsl = host?.getDdgiWgsl?.() || '';
    const fwdEntry = renderer.addRenderPass({
      id: drawId, stage: 'postOpaque', includeMainSceneBindGroup: true, depthWrite: true, depthCompare: 'greater-equal', cullMode,
      wgsl: dgWgsl ? injectDdgiWgsl(rawWgsl, dgWgsl) : rawWgsl,
      vertexEntry: 'vs_meshlet', fragmentEntry: 'fs_meshlet', directFragmentEntry: 'fs_meshlet_direct', traits: () => traits,
      bindGroupLayoutEntries: [...bindings([V | F, V, V, V, V, V, F], 'urrrrrr'), texture(7), texture(8), texture(9)],
      createResources({ bindGroupLayout }) { g.drawLayout = bindGroupLayout; g.pass2FwdPipe = null; return { get triangles() { return lastStats.visibleTriangles || batch.lod0Tris; } }; },
      draw(pass) {
        if (!drawable() || state.visBufferActive) return;
        pass.setBindGroup(1, groups().draw);
        pass.drawIndirect(g.draw, 0);
      },
    });
    renderer.addComputePass({
      id: pass2Id, stage: 'postOpaque', supportsDirect: true, bindGroupLayoutEntries: [], createResources: () => ({}),
      execute(enc, ctx) {
        if (!drawable() || state.visBufferActive || !pass2Pending) return;
        const targets = host?.getFrameGraphTargets?.();
        const depthView = ctx.resolvedDepthView ?? targets?.resolvedDepthView ?? targets?.depthView;
        if (!depthView || !encodePass2HiZ(enc, depthView, ctx.width, ctx.height)) return;
        const colorView = ctx.hdrColorView ?? targets?.colorView;
        const drawDepth = (ctx.msaa ?? 1) > 1 ? depthView : (targets?.depthView ?? depthView);
        if (!colorView || !drawDepth) return;
        enc.copyBufferToBuffer?.(g.draw, 4, g.pullCfg, 268, 4);
        const isDir = Boolean(targets?.isDirectSwapchain);
        const baseDesc = isDir ? fwdEntry?.directDescribed : fwdEntry?.described;
        let pipe = isDir ? fwdEntry?.directPipeline : fwdEntry?.pipeline;
        if ((ctx.msaa ?? 1) > 1 && baseDesc && device) {
          pipe = (g.pass2FwdPipe ??= device.createRenderPipeline({ ...baseDesc, multisample: { count: 1 } }));
        }
        if (!pipe) return;
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: colorView, loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: { view: drawDepth, depthLoadOp: 'load', depthStoreOp: 'store' },
        });
        rp.setPipeline(pipe);
        rp.setBindGroup(0, ctx.mainSceneBindGroup);
        rp.setBindGroup(1, groups().drawPass2);
        rp.drawIndirect(g.draw, 16);
        rp.end();
      },
    });
    drawPassRegistered = true;
  };

  const attach = () => {
    lastCullKey = '';
    steadyCullHits = 0;
    lastPullKey = '';
    readLooks();
    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, C = GPUShaderStage.COMPUTE;
    const drawable = () => batch.count > 0 && batch.totalWork > 0;

    renderer.addComputePass({
      id: cullId, wgsl: MESHLET_BVH_CULL_WGSL, entryPoint: 'cs_bvh_traverse_pass1',
      bindGroupLayoutEntries: [...bindings(C, 'urrrrssss'), { binding: 9, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } }],
      createResources: createAll, updateUniforms, beforeDispatch,
      shouldDispatch: () => runShadowCull || !skipMainCull,
      dispatch(pass) {
        const useBvh = useBvhTraversal(), [bvhGrid, dirGrid] = cullGrids();
        const runInPass = (bg, steps) => {
          for (const [pipe, ...size] of steps) {
            pass.setPipeline?.(pipe);
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(...size);
          }
        };
        const steps = [[g.pipes.bvhReset, 1, 1, 1], ...(batch.count ? [useBvh ? [g.pipes.bvhPass1, ...bvhGrid] : [g.pipes.direct, ...dirGrid], [g.pipes.bvhClamp, 1, 1, 1]] : [])];
        if (runShadowCull) {
          const shList = groups().shadows, shCount = Math.min(shList.length, Math.max(1, host?.activeSunCascades ?? shList.length));
          for (let k = 0; k < shCount; k++) runInPass(shList[k].bvh, steps);
          shadowDirty = false;
        }
        if (skipMainCull) return;
        runInPass(groups().bvh, steps);
        // Pass-2 Hi-Z retest runs AFTER Pass-1 visible clusters rasterize to depth (via VisBuffer onAfterPass1Depth or Forward pass2Id)!
        pass2Pending = Boolean(drawable() && runHiZ && useTwoPassHiZ());
      },
    });

    for (const m of looks()) {
      const say = (text) => warnOnce(`Meshlet runtime "${id}": material "${m.id ?? m.name ?? 'unnamed'}" ${text}`);
      if (m.transmission > 0.05) say('is see-through, but meshlets are drawn solid. Use scene.add() for glass.');
      if (TEXTURE_SLOTS.some((k) => m[k]?.texCoord === 1)) say('reads the second UV set, which meshlets do not have; they use the first.');
      if (own && !useSceneMaterials && (m.uvOffset.some(Boolean) || m.uvRotation || m.uvScale[0] !== m.uvScale[1] || m.wrapS || m.wrapT)) {
        say('moves, turns or clamps its pictures, which only a material of the scene can do here. Add it to the scene and leave out `materials`.');
      }
    }

    if (!state.visBufferActive && !visPending) {
      registerForwardDraw(true);
    } else if (state.visBufferActive && drawPassRegistered) {
      renderer.removeCustomPass?.(drawId);
      renderer.removeCustomPass?.(pass2Id);
      drawPassRegistered = false;
    }
    renderer.addShadowPass({
      id: shadowId, wgsl: MESHLET_SHADOW_WGSL, vertexEntry: 'vs_meshlet_shadow', cullMode,
      bindGroupLayoutEntries: bindings(V, 'urrrrr'),
      createResources({ bindGroupLayout }) { g.shadowLayout = bindGroupLayout; return {}; },
      draw(pass, { cascadeIndex }) {
        const s = state.castShadow && drawable() && groups().shadows[cascadeIndex];
        if (s) { pass.setBindGroup(1, s.draw); pass.drawIndirect(s.indirect, 0); }
      },
    });
    renderer.addPickPass({
      id: pickId, wgsl: MESHLET_PICK_WGSL, vertexEntry: 'vs_meshlet_pick', fragmentEntry: 'fs_meshlet_pick', cullMode,
      bindGroupLayoutEntries: bindings(V, 'urrrrr'),
      createResources({ bindGroupLayout }) { g.pickLayout = bindGroupLayout; return {}; },
      draw(pass) { if (drawable()) { pass.setBindGroup(1, groups().pick); pass.drawIndirect(g.draw, 0); } },
      resolvePick(pid) {
        const hit = batch.picks.get(pid);
        return hit ? { id: hit.id, objectId: hit.id, name: hit.id, runtimeId: id, instanceIndex: hit.instanceIndex } : null;
      },
    });
    renderer.registerShadowBounds(id, () => (state.castShadow && !disposed ? computeBatchWorldBounds(assets, batch) : null));
    askDepth(state.occlusionCulling);
  };
  if (supported) attach();

  return {
    get id() { return id; },
    get attached() { return attached; },
    get supported() { return attached; },
    get totalClusters() { return batch.totalWork; },
    get virtualTriangles() { return batch.lod0Tris; },
    get slabCount() { return multiSlab.slabCount; },
    get visBufferProvider() { return visController; },
    get streamer() { return streamer; },
    get dagStreamer() { return dagStreamer; },
    getDagStreamer() { return dagStreamer; },
    get rteOrigin64() { return rteOrigin; },
    setRteOrigin,
    async whenTexturesReady() {
      if (visPending && _visBufProm) await _visBufProm.catch((e) => warnRt('meshlet-visbuffer-load-failed', e));
      if (dagStreamerProm) await dagStreamerProm.catch((e) => warnRt('meshlet-dag-streamer-load-failed', e));
      await visController?.whenSwReady?.();
      await texturesProm;
      await textures?.ready;
    },
    getLoadErrors() { return [...(textures?.errors ?? [])]; },
    setVizMode(mode) { return changed(set('vizMode', mode, 'setVizMode')); },
    setErrorThreshold(px) { markShadowDirty(); return changed(set('errorThresholdPx', px, 'setErrorThreshold')); },
    setConeCull(enabled) { markShadowDirty(); return changed(state.enableConeCull = Boolean(enabled)); },
    setFrustumCull(enabled) { markShadowDirty(); return changed(state.enableFrustumCull = Boolean(enabled)); },
    setLodCut(enabled) { markShadowDirty(); return changed(state.enableLodCut = Boolean(enabled)); },
    setForcedLod(lod) { markShadowDirty(); return changed(set('forcedLod', lod ?? -1, 'setForcedLod')); },
    setCastShadow(enabled) {
      state.castShadow = Boolean(enabled);
      markShadowDirty();
      if (attached) fitBuffers();
      return changed(state.castShadow);
    },
    setOcclusionCulling(enabled) {
      state.occlusionCulling = Boolean(enabled);
      g.groups = null;
      if (attached) askDepth(state.occlusionCulling);
      return changed(state.occlusionCulling);
    },
    updateInstances(next) {
      if (disposed) return;
      batch = pack(next);
      if (rteOrigin[0] || rteOrigin[1] || rteOrigin[2]) applyRteToBatch(batch, rteOrigin[0], rteOrigin[1], rteOrigin[2]);
      batchVer++;
      lastCullKey = '';
      steadyCullHits = 0;
      markShadowDirty();
      if ((attached || core?.deviceLost) && readLooks()) attach();
      else if (attached) fitBuffers();
      changed();
    },
    updateMaterial(index, patch) {
      const m = own?.[index];
      if (!m || disposed) return false;
      m.source = { ...m.source, ...patch };
      m.look = normalizeMaterial(m.source);
      if (attached) { textures?.attach(m, null); texturesDirty = true; }
      return changed(true);
    },
    getState() {
      return {
        ...state, id, attached, supported: attached,
        instanceCount: batch.count, totalClusters: batch.totalWork, virtualTriangles: batch.lod0Tris,
        useBvhTraversal: useBvhTraversal(), twoPassHiZ: useTwoPassHiZ(),
        swRasterActive: Boolean(visController?.swRasterActive),
        swPixelThresholdPx: visController?.swPixelThresholdPx ?? 0,
        dagStreamerActive: Boolean(dagStreamer),
      };
    },
    async readStats() {
      const now = () => ({ totalClusters: batch.totalWork, virtualTriangles: batch.lod0Tris, ...lastStats });
      if (!attached || reading) return now();
      const { readback, visible } = g;
      reading = true;
      try {
        const enc = device.createCommandEncoder();
        // Keep production frames zero-overhead (G4_STATS=false), and run an on-demand G4_STATS=true telemetry pass inside readStats()!
        if (!state.enableStats && batch.count > 0 && g.bvhMod && typeof enc.beginComputePass === 'function') {
          if (!g.pipes.statsPass1) {
            const onC = { G4_STATS: 1 };
            g.pipes.statsReset = computePipeline(g.bvhLayout, g.bvhMod, 'cs_reset_clod', onC);
            g.pipes.statsPass1 = computePipeline(g.bvhLayout, g.bvhMod, 'cs_bvh_traverse_pass1', onC);
            g.pipes.statsDirect = computePipeline(g.bvhLayout, g.bvhMod, 'cs_cull_direct', onC);
          }
          const useBvh = useBvhTraversal(), [bvhGrid, dirGrid] = cullGrids();
          const p = enc.beginComputePass();
          const bg = groups().bvh;
          p.setPipeline(g.pipes.statsReset); p.setBindGroup(0, bg); p.dispatchWorkgroups(1, 1, 1);
          p.setPipeline(useBvh ? g.pipes.statsPass1 : g.pipes.statsDirect); p.setBindGroup(0, bg); p.dispatchWorkgroups(...(useBvh ? bvhGrid : dirGrid));
          p.setPipeline(g.pipes.bvhClamp); p.setBindGroup(0, bg); p.dispatchWorkgroups(1, 1, 1);
          p.end();
        }
        enc.copyBufferToBuffer(g.draw, 0, readback, 0, 96);
        queue.submit([enc.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const u = new Uint32Array(readback.getMappedRange(0, 96).slice(0));
        readback.unmap();
        const visibleClusters = u[1] + u[5];
        const visibleTriangles = u[12], culledFrustum = u[13], culledCone = u[14], culledLod = u[15];
        const l0 = u[16], l1 = u[17], l2 = u[18], l3 = u[19], culledOcclusion = u[20], droppedTiles = u[21], overflow = u[22], traversalOverflowCount = u[23];
        if (overflow) warnOnce(`Meshlet runtime "${id}" has room for ${visible.size >>> 3} visible clusters and dropped some. Raise errorThresholdPx or split it into several runtimes.`);
        if (droppedTiles) warnOnce(`Meshlet runtime "${id}" had more work than its queue holds and dropped some. Split it into several runtimes.`);
        if (traversalOverflowCount) warnOnce(`Meshlet runtime "${id}" triggered BVH traversal stack fallback ${traversalOverflowCount} times.`);
        lastStats = {
          visibleClusters, visibleTriangles,
          cullPercent: batch.totalWork > 0 ? Number((((batch.totalWork - visibleClusters) / batch.totalWork) * 100).toFixed(2)) : 0,
          drawCalls: u[5] > 0 ? 2 : 1,
          culledFrustum, culledCone, culledLod, culledOcclusion,
          perLodVisible: [l0, l1, l2, l3], overflow, droppedTiles, traversalOverflowCount,
        };
      } catch {
        // Buffer freed while waiting on dispose() or device loss; keep last stats snapshot.
      } finally {
        reading = false;
      }
      return now();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      if (!supported) return;
      askDepth(false);
      if (!attached) return;
      renderer.unregisterShadowBounds(id);
      for (const pass of [pickId, shadowId, pass2Id, drawId, cullId]) renderer.removeCustomPass(pass);
    },
  };
}

// ============================================================================
// Terrain / Large Mesh Tiling Helper (`splitMeshIntoTiles`, `buildTiledMeshletAssets`)
// ============================================================================

const TILE_SETTINGS = /* @__PURE__ */ (() => ({ tiles: numberFrom(1), tilesX: numberFrom(1), tilesZ: numberFrom(1) }))();

export function splitMeshIntoTiles(mesh, settings = {}) {
  const opts = readOptions(settings, TILE_SETTINGS, 'splitMeshIntoTiles');
  const tilesX = (opts.tilesX ?? opts.tiles ?? 4) | 0;
  const tilesZ = (opts.tilesZ ?? opts.tiles ?? 4) | 0;
  const pos = mesh?.positions;
  if (!pos || pos.length < 9) throw new Error('splitMeshIntoTiles requires mesh.positions.');
  const vCount = (pos.length / 3) | 0;
  let indices = mesh.indices;
  if (!indices || indices.length === 0) {
    indices = new Uint32Array(vCount);
    for (let i = 0; i < vCount; i++) indices[i] = i;
  }
  const nrm = mesh.normals?.length >= vCount * 3 ? mesh.normals : null;
  const uvs = mesh.uvs?.length >= vCount * 2 ? mesh.uvs : null;
  const attrs = mesh.attrs?.length >= vCount * 4 ? mesh.attrs : (mesh.attributes?.length >= vCount * 4 ? mesh.attributes : null);

  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let v = 0; v < vCount; v++) {
    const x = pos[v * 3], z = pos[v * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const invX = tilesX / Math.max(maxX - minX, 1e-6);
  const invZ = tilesZ / Math.max(maxZ - minZ, 1e-6);
  const buckets = Array.from({ length: tilesX * tilesZ }, () => []);
  const triCount = (indices.length / 3) | 0;
  for (let t = 0; t < triCount; t++) {
    const o = t * 3, a = indices[o], b = indices[o + 1], c = indices[o + 2];
    if (a >= vCount || b >= vCount || c >= vCount) continue;
    const cx = (pos[a * 3] + pos[b * 3] + pos[c * 3]) * (1 / 3);
    const cz = (pos[a * 3 + 2] + pos[b * 3 + 2] + pos[c * 3 + 2]) * (1 / 3);
    const tx = clamp(((cx - minX) * invX) | 0, 0, tilesX - 1);
    const tz = clamp(((cz - minZ) * invZ) | 0, 0, tilesZ - 1);
    buckets[tz * tilesX + tx].push(a, b, c);
  }
  const out = [];
  for (let bi = 0; bi < buckets.length; bi++) {
    const tris = buckets[bi];
    if (tris.length < 3) continue;
    const remap = new Map();
    const localIdx = new Uint32Array(tris.length);
    let nv = 0;
    for (let k = 0; k < tris.length; k++) {
      const ov = tris[k];
      let lv = remap.get(ov);
      if (lv === undefined) { lv = nv++; remap.set(ov, lv); }
      localIdx[k] = lv;
    }
    const cp = (src, st) => {
      if (!src) return null;
      const a = new Float32Array(nv * st);
      for (const [ov, lv] of remap) for (let c = 0; c < st; c++) a[lv * st + c] = src[ov * st + c];
      return a;
    };
    const lp = cp(pos, 3), ln = cp(nrm, 3), lu = cp(uvs, 2), la = cp(attrs, 4);
    out.push({ positions: lp, normals: ln ?? computeSmoothNormals(lp, localIdx, nv), uvs: lu, attrs: la, attributes: la, indices: localIdx, vertexCount: nv, indexCount: localIdx.length });
  }
  return out;
}

const TILED_BUILD_KEYS = { maxTrisPerMeshlet: numberFrom(16, 124), maxVertsPerMeshlet: numberFrom(16, 64), maxLodLevels: numberFrom(1, 16), autoLodLevels: [(v) => typeof v === 'boolean', 'true or false'], targetReduction: numberFrom(0.25, 0.75), coneWeight: numberFrom(0, 2), attrWeight: numberFrom(0, 4) };

export function buildTiledMeshletAssets(mesh, opts = {}) {
  readOptions(opts, { ...TILE_SETTINGS, ...TILED_BUILD_KEYS }, 'buildTiledMeshletAssets');
  const pick = (settings) => Object.fromEntries(Object.keys(settings).map((key) => [key, opts[key]]));
  const assets = splitMeshIntoTiles(mesh, pick(TILE_SETTINGS)).map((tile) => buildMeshletHierarchy(tile, pick(TILED_BUILD_KEYS)));
  const instances = assets.map((_, assetIndex) => ({ assetIndex }));
  return { assets, instances, tileCount: assets.length };
}
