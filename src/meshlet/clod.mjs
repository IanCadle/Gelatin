// @gelatin/engine/meshlet/clod — Real Cluster LOD DAG builder backed by `#![no_std]` SIMD128
// `crates/gelatin-meshlet` WASM / inline Blob Worker (with deterministic pure-JS fallback),
// 16 B/vert + u8x3 multi-slab GPU packing, 1-5% coarse CWBVH BLAS proxy, and SSR-safe OPFS/IDB cache.

import { clamp, numberFrom, readOptions, warnOnce } from '../core/index.mjs';
import {
  buildMeshletDagJs,
  getMeshletDagWasm,
  unpackQuantizedMeshletVertex,
  unpackMeshletTriangle,
  MESHLET_DESC_WORDS,
  MESHLET_BVH_WORDS,
} from '../wasm/meshlet-js.mjs';

// Lazy WASM loader keeps @gelatin/engine/meshlet free of terrain/solid/spatial JS fallbacks (<= 46 KB Brotli-11)
let _wasmMod = null;
let _wasmLoadProm = null;
async function getWasmModule() {
  if (_wasmMod) return _wasmMod;
  if (!_wasmLoadProm) {
    _wasmLoadProm = import('../wasm/index.mjs').then((m) => (_wasmMod = m));
  }
  return _wasmLoadProm;
}

/**
 * Lazily load the `#![no_std]` SIMD128 `meshlet.wasm` module so subsequent synchronous
 * `buildMeshletHierarchy()` calls run at native WASM speed without pulling other kernels into base bundles.
 */
export async function primeMeshletWasm() {
  const m = await getWasmModule();
  await m.loadMeshletWasm().catch(() => {
    // Allow clean pure-JS fallback when WASM binary is unavailable.
    return null;
  });
  return Boolean(m.isWasmLoaded?.()?.meshlet);
}

// True RMS + L2 quadrature QEM error calibration (preserves bit-identical `child.parentError === parent.selfError`
// across every DAG edge while matching meshoptimizer clusterlod cut density and subpixel sphere silhouettes).
const PEAK_TO_RMS_ERROR_SCALE = 0.65;

export const MESHLET_DESC_BYTES = 80;     // 5 x vec4
export const MESHLET_QVERT_BYTES = 16;    // 4 x u32 (u16x3 pos + u8x2 extras + snorm16x2 oct norm + f16x2 UV)
export const MESHLET_BVH_BYTES = 32;      // 8 x u32 (sphere.xyzw, minErr, maxParentErr, childOrStart, cnt|leafBit)
export const MESHLET_INSTANCE_BYTES = 96; // 6 x vec4
export const ROOT_PARENT_ERROR = 1e9;
export const DEFAULT_MAX_SLAB_BYTES = 128 * 1024 * 1024; // WebGPU 1.0 mobile maxStorageBufferBindingSize floor

const BUILD_SETTINGS = /* @__PURE__ */ (() => ({
  maxTrisPerMeshlet: numberFrom(16, 124),
  maxVertsPerMeshlet: numberFrom(16, 64),
  maxLodLevels: numberFrom(1, 16),
  autoLodLevels: [(v) => typeof v === 'boolean', 'true or false'],
  targetReduction: numberFrom(0.25, 0.75),
  coneWeight: numberFrom(0, 2),
  attrWeight: numberFrom(0, 4),
  forceJs: [(v) => typeof v === 'boolean', 'true or false'],
}))();

export function computeSmoothNormals(pos, indices, vCount) {
  const out = new Float32Array(vCount * 3);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    if (a + 2 >= pos.length || b + 2 >= pos.length || c + 2 >= pos.length) continue;
    const ax = pos[a], ay = pos[a + 1], az = pos[a + 2];
    const e1x = pos[b] - ax, e1y = pos[b + 1] - ay, e1z = pos[b + 2] - az;
    const e2x = pos[c] - ax, e2y = pos[c + 1] - ay, e2z = pos[c + 2] - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    out[a] += nx; out[a + 1] += ny; out[a + 2] += nz;
    out[b] += nx; out[b + 1] += ny; out[b + 2] += nz;
    out[c] += nx; out[c + 1] += ny; out[c + 2] += nz;
  }
  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const l = Math.hypot(out[o], out[o + 1], out[o + 2]);
    if (l > 1e-10) {
      const inv = 1 / l;
      out[o] *= inv; out[o + 1] *= inv; out[o + 2] *= inv;
    } else {
      out[o] = 0; out[o + 1] = 1; out[o + 2] = 0;
    }
  }
  return out;
}

export const CLOD_CACHE_SCHEMA_VERSION = 2;
export const CLOD_CACHE_STORAGE_NAME = 'gelatin-clod-v2';

/**
 * Deterministic 128-bit full-span FNV/xxh-mixed content hash for mesh geometry + CLOD build options
 * (hashes every word + trailing bytes, `targetReduction`, schema version, and backend key).
 */
export function computeMeshContentHash(mesh, opts = {}) {
  const pos = mesh?.positions;
  const idx = mesh?.indices;
  const nrm = mesh?.normals;
  const uvs = mesh?.uvs;
  const attrs = mesh?.attrs?.length ? mesh.attrs : (mesh?.attributes?.length ? mesh.attributes : null);
  let h0 = 0x811c9dc5 >>> 0, h1 = 0x9e3779b1 >>> 0, h2 = 0x85ebca77 >>> 0, h3 = 0xc2b2ae3d >>> 0;
  const feedU32 = (v) => {
    v >>>= 0;
    h0 = Math.imul(h0 ^ v, 0x01000193) >>> 0;
    h1 = Math.imul(h1 ^ ((v << 7) | (v >>> 25)), 0x85ebca6b) >>> 0;
    h2 = Math.imul(h2 ^ ((v << 13) | (v >>> 19)), 0xc2b2ae35) >>> 0;
    h3 = Math.imul(h3 ^ ((v << 19) | (v >>> 13)), 0x27d4eb2f) >>> 0;
  };
  const feedStr = (s) => {
    feedU32(s.length);
    for (let i = 0; i < s.length; i++) feedU32(s.charCodeAt(i));
  };
  const feedArr = (arr) => {
    if (!arr || !arr.byteLength) { feedU32(0); return; }
    const byteLen = arr.byteLength;
    feedU32(byteLen);
    const words = byteLen >>> 2;
    if ((arr.byteOffset & 3) === 0) {
      const u32 = new Uint32Array(arr.buffer, arr.byteOffset, words);
      for (let i = 0; i < words; i++) {
        const w = u32[i];
        h0 = Math.imul(h0 ^ w, 0x01000193) >>> 0;
        h1 = Math.imul(h1 ^ ((w << 5) | (w >>> 27)), 0x85ebca6b) >>> 0;
        h2 = Math.imul(h2 ^ ((w << 11) | (w >>> 21)), 0xc2b2ae35) >>> 0;
        h3 = Math.imul(h3 ^ ((w << 17) | (w >>> 15)), 0x27d4eb2f) >>> 0;
      }
    } else {
      const u8 = new Uint8Array(arr.buffer, arr.byteOffset, byteLen);
      for (let i = 0; i < words * 4; i += 4) {
        const w = (u8[i] | (u8[i + 1] << 8) | (u8[i + 2] << 16) | (u8[i + 3] << 24)) >>> 0;
        feedU32(w);
      }
    }
    const rem = byteLen & 3;
    if (rem > 0) {
      const u8 = new Uint8Array(arr.buffer, arr.byteOffset + words * 4, rem);
      let tail = 0;
      for (let i = 0; i < rem; i++) tail |= u8[i] << (i * 8);
      feedU32(tail);
    }
  };
  const asF32 = (a) => (!a ? null : (a instanceof Float32Array ? a : Float32Array.from(a)));
  const asU32 = (a) => (!a ? null : (a instanceof Uint32Array ? a : Uint32Array.from(a)));

  feedU32(CLOD_CACHE_SCHEMA_VERSION);
  feedArr(asF32(pos));
  feedArr(asU32(idx));
  feedArr(asF32(nrm));
  feedArr(asF32(uvs));
  feedArr(asF32(attrs));
  feedU32((opts.maxTrisPerMeshlet ?? 64) | 0);
  feedU32((opts.maxVertsPerMeshlet ?? 64) | 0);
  feedU32((opts.maxLodLevels ?? (opts.autoLodLevels === false ? 6 : 16)) | 0);
  feedU32(opts.autoLodLevels === false ? 0 : 1);
  feedU32(Math.round((opts.targetReduction ?? 0.5) * 10000));
  feedU32(Math.round((opts.coneWeight ?? 0.5) * 10000));
  feedU32(Math.round((opts.attrWeight ?? 0.5) * 10000));
  feedStr(String(opts.backend ?? (opts.forceJs ? 'js' : 'wasm')));
  // Final avalanche across lanes
  h0 ^= h2 >>> 16; h1 ^= h3 >>> 16; h2 ^= h0 >>> 16; h3 ^= h1 >>> 16;
  h0 = Math.imul(h0 ^ (h0 >>> 15), 0x85ebca6b) >>> 0;
  h1 = Math.imul(h1 ^ (h1 >>> 15), 0xc2b2ae35) >>> 0;
  h2 = Math.imul(h2 ^ (h2 >>> 15), 0x27d4eb2f) >>> 0;
  h3 = Math.imul(h3 ^ (h3 >>> 15), 0x01000193) >>> 0;
  return [h0, h1, h2, h3].map((v) => v.toString(16).padStart(8, '0')).join('');
}

function mergeSpheres(sp) {
  const n = sp.length;
  if (!n) return [0, 0, 0, 1e-5];
  let cx = 0, cy = 0, cz = 0, r = 0;
  for (let i = 0; i < n; i++) { cx += sp[i][0]; cy += sp[i][1]; cz += sp[i][2]; }
  cx /= n; cy /= n; cz /= n;
  for (let i = 0; i < n; i++) {
    const s = sp[i], d = Math.hypot(s[0] - cx, s[1] - cy, s[2] - cz) + s[3];
    if (d > r) r = d;
  }
  return [cx, cy, cz, Math.max(r * 1.0002 + 1e-5, 1e-5)];
}

const _f32 = new Float32Array(1), _u32 = new Uint32Array(_f32.buffer);
const f32Bits = (v) => ((_f32[0] = v), _u32[0]);

function buildGroupBvh8FromGroups(groups) {
  if (!groups.length) return new Uint32Array(0);
  const out = new Array(MESHLET_BVH_WORDS).fill(0);
  const build = (list, ni) => {
    const sp = mergeSpheres(list.map((i) => groups[i].sphere));
    let minE = Infinity, maxP = 0;
    const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    for (const gi of list) {
      const g = groups[gi];
      if (g.minError < minE) minE = g.minError;
      if (g.maxParentError > maxP) maxP = g.maxParentError;
      for (let a = 0; a < 3; a++) {
        if (g.sphere[a] < mn[a]) mn[a] = g.sphere[a];
        if (g.sphere[a] > mx[a]) mx[a] = g.sphere[a];
      }
    }
    const b = ni * MESHLET_BVH_WORDS;
    for (let k = 0; k < 4; k++) out[b + k] = f32Bits(sp[k]);
    out[b + 4] = f32Bits(Number.isFinite(minE) ? minE : 0);
    out[b + 5] = f32Bits(maxP);
    if (list.length <= 1) {
      const g = groups[list[0]];
      out[b + 6] = g.clusterStart >>> 0;
      out[b + 7] = (0x80000000 | (g.clusterCount & 0x7fffffff)) >>> 0;
      return;
    }
    const dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
    const ax = dy > dx ? (dz > dy ? 2 : 1) : (dz > dx ? 2 : 0);
    list.sort((a, b2) => groups[a].sphere[ax] - groups[b2].sphere[ax]);
    const cnt = Math.min(8, list.length), fc = (out.length / MESHLET_BVH_WORDS) | 0;
    for (let k = 0; k < cnt * MESHLET_BVH_WORDS; k++) out.push(0);
    out[b + 6] = fc >>> 0;
    out[b + 7] = cnt >>> 0;
    for (let c = 0; c < cnt; c++) {
      build(list.slice(((c * list.length) / cnt) | 0, (((c + 1) * list.length) / cnt) | 0), fc + c);
    }
  };
  build(Array.from({ length: groups.length }, (_, i) => i), 0);
  return Uint32Array.from(out);
}

function sanitizeMeshInputs(mesh) {
  const posIn = mesh?.positions;
  if (!posIn || posIn.length < 9) throw new Error('buildMeshletHierarchy requires mesh.positions (>= 3 vertices).');
  const vCount = (posIn.length / 3) | 0;
  let positions = posIn instanceof Float32Array ? posIn : Float32Array.from(posIn);
  let hasBadVert = false;
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let v = 0; v < vCount; v++) {
    const o = v * 3, x = positions[o], y = positions[o + 1], z = positions[o + 2];
    if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    } else {
      hasBadVert = true;
    }
  }
  let vValid = null;
  if (hasBadVert) {
    if (positions === posIn) positions = new Float32Array(posIn);
    vValid = new Uint8Array(vCount);
    for (let v = 0; v < vCount; v++) {
      const o = v * 3;
      if (Number.isFinite(positions[o]) && Number.isFinite(positions[o + 1]) && Number.isFinite(positions[o + 2])) {
        vValid[v] = 1;
      } else {
        positions[o] = positions[o + 1] = positions[o + 2] = 0;
      }
    }
  }
  if (!Number.isFinite(minX)) minX = minY = minZ = maxX = maxY = maxZ = 0;

  let rawIdx = mesh.indices;
  if (!rawIdx?.length) {
    rawIdx = new Uint32Array(vCount);
    for (let i = 0; i < vCount; i++) rawIdx[i] = i;
  }
  const rawTris = (rawIdx.length / 3) | 0;
  let allIdxClean = rawIdx instanceof Uint32Array && rawIdx.length === rawTris * 3 && !hasBadVert;
  if (allIdxClean) {
    for (let t = 0; t < rawTris; t++) {
      const o = t * 3, a = rawIdx[o], b = rawIdx[o + 1], c = rawIdx[o + 2];
      if (a === b || b === c || c === a || a >= vCount || b >= vCount || c >= vCount) {
        allIdxClean = false;
        break;
      }
    }
  }
  let indices, validTris;
  if (allIdxClean) {
    indices = rawIdx;
    validTris = rawTris;
  } else {
    const clean = new Uint32Array(rawTris * 3);
    validTris = 0;
    for (let t = 0; t < rawTris; t++) {
      const o = t * 3, a = rawIdx[o], b = rawIdx[o + 1], c = rawIdx[o + 2];
      if (a === b || b === c || c === a || a >= vCount || b >= vCount || c >= vCount || (vValid && (!vValid[a] || !vValid[b] || !vValid[c]))) continue;
      clean[validTris * 3] = a; clean[validTris * 3 + 1] = b; clean[validTris * 3 + 2] = c;
      validTris++;
    }
    indices = clean.subarray(0, validTris * 3);
  }
  const asF32 = (a) => (a instanceof Float32Array ? a : Float32Array.from(a));
  const normals = mesh.normals?.length >= vCount * 3 ? asF32(mesh.normals) : computeSmoothNormals(positions, indices, vCount);
  const uvs = mesh.uvs?.length >= vCount * 2 ? asF32(mesh.uvs) : new Float32Array(vCount * 2);
  const attrs = mesh.attrs?.length >= vCount * 4 ? mesh.attrs : (mesh.attributes?.length >= vCount * 4 ? mesh.attributes : null);
  const left = [['colors', 'vertex colours'], ['joints', 'bones'], ['morphTargets', 'morph targets']].filter(([k]) => mesh[k]?.length).map(([, w]) => w);
  if (left.length) warnOnce(`buildMeshletHierarchy: meshlets have no ${left.join(' or ')}; they are left out. Add the mesh with scene.add() to keep them.`);

  const cx = (minX + maxX) * 0.5, cy = (minY + maxY) * 0.5, cz = (minZ + maxZ) * 0.5;
  let r2 = 0;
  for (let v = 0; v < vCount; v++) {
    if (vValid && !vValid[v]) continue;
    const p3 = v * 3;
    const dx = positions[p3] - cx, dy = positions[p3 + 1] - cy, dz = positions[p3 + 2] - cz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > r2) r2 = d2;
  }
  return {
    positions, normals, uvs, attrs, indices, vCount, validTris,
    bounds: { min: [minX, minY, minZ], max: [maxX, maxY, maxZ], center: [cx, cy, cz], radius: Math.max(Math.sqrt(r2) * 1.0002 + 1e-5, 1e-4) },
  };
}

function buildLazyVertexData(positions, normals, uvs, attrs, vCount) {
  const vertexData = new Float32Array(vCount * 12);
  const fin = (v, fb) => (Number.isFinite(v) ? v : fb);
  for (let v = 0; v < vCount; v++) {
    const p3 = v * 3, o = v * 12;
    vertexData[o] = positions[p3]; vertexData[o + 1] = positions[p3 + 1]; vertexData[o + 2] = positions[p3 + 2];
    vertexData[o + 3] = fin(normals[p3], 0); vertexData[o + 4] = fin(normals[p3 + 1], 1); vertexData[o + 5] = fin(normals[p3 + 2], 0);
    vertexData[o + 6] = fin(uvs[v * 2], 0); vertexData[o + 7] = fin(uvs[v * 2 + 1], 0);
    if (attrs) {
      const a4 = v * 4;
      vertexData[o + 8] = fin(attrs[a4], 0); vertexData[o + 9] = fin(attrs[a4 + 1], 1);
      vertexData[o + 10] = fin(attrs[a4 + 2], 0); vertexData[o + 11] = fin(attrs[a4 + 3], 1);
    } else {
      vertexData[o + 9] = 1; vertexData[o + 11] = 1;
    }
  }
  return vertexData;
}

/**
 * Convert a raw `crates/gelatin-meshlet` / `buildMeshletDagJs` DAG output into a complete
 * Gelatin v4.0 CLOD MeshletAsset (quantized 16 B/vert + u8x3 + 8-way group BVH + coarse BLAS proxy
 * + full backward compatibility with `meshletDescriptors`, `lodRanges`, `vertexData`, `triangleIndices`).
 */
export function finalizeClodAsset(dag, sanitized, opts, contentHash, buildMs) {
  const maxTris = (opts.maxTrisPerMeshlet ?? 64) | 0;
  const maxLodLevels = (opts.maxLodLevels ?? (opts.autoLodLevels === false ? 6 : 16)) | 0;
  const { positions, normals, uvs, vCount, attrs, bounds } = sanitized;

  // 1. Pack curvature & cavityAO extras into upper 16 bits of quantVerts word 1 (`qz | curv<<16 | ao<<24`)
  //    Zero-copy fast path when `!attrs` (WASM/JS already packs default `curv=0, ao=255` into word 1!).
  let quantVerts = dag.quantVerts;
  if (attrs) {
    quantVerts = new Uint32Array(dag.quantVerts);
    for (let v = 0; v < vCount; v++) {
      const curv = clamp(attrs[v * 4], 0, 1);
      const ao = clamp(attrs[v * 4 + 1], 0, 1);
      const c8 = Math.round(curv * 255) & 0xff;
      const a8 = Math.round(ao * 255) & 0xff;
      const o = v * 4 + 1;
      quantVerts[o] = ((quantVerts[o] & 0xffff) | (c8 << 16) | (a8 << 24)) >>> 0;
    }
  } else if (vCount > 0 && (quantVerts[1] >>> 24) === 0) {
    quantVerts = new Uint32Array(dag.quantVerts);
    for (let v = 0; v < vCount; v++) {
      const o = v * 4 + 1;
      quantVerts[o] = ((quantVerts[o] & 0xffff) | 0xff000000) >>> 0;
    }
  }

  // 2. Bucket clusters by LOD level (respecting maxLodLevels cap cleanly if requested)
  const rawCount = dag.clusterCount;
  const rawF = dag.descriptorsF32;
  const rawU = dag.descriptors;
  const buckets = [];
  for (let c = 0; c < rawCount; c++) {
    const b = c * MESHLET_DESC_WORDS;
    const lod = (rawU[b + 16] >>> 16) & 0xff;
    if (lod >= maxLodLevels) continue;
    while (buckets.length <= lod) buckets.push([]);
    buckets[lod].push(c);
  }
  const activeLods = buckets.filter((arr) => arr.length > 0);
  const lodCount = activeLods.length;
  const topLod = Math.max(0, lodCount - 1);

  // Re-order clusters cleanly by LOD level, preserving contiguous group ordering within each LOD
  const totalClusters = activeLods.reduce((s, a) => s + a.length, 0);
  const clodDescBuf = new ArrayBuffer(totalClusters * MESHLET_DESC_BYTES);
  const clodF32 = new Float32Array(clodDescBuf);
  const clodU32 = new Uint32Array(clodDescBuf);

  const compatDescBuf = new ArrayBuffer(totalClusters * MESHLET_DESC_BYTES);
  const compatF32 = new Float32Array(compatDescBuf);
  const compatU32 = new Uint32Array(compatDescBuf);

  const perLodMeshlets = [];
  const perLodTriangles = [];
  const lodRanges = [];
  const groupsMap = new Map();

  let writeC = 0;
  let writeIdx = 0;
  let coneCullable = 0;
  const extent = Math.max(dag.boundsExtent, 1e-5);

  // Precompute monotonically non-decreasing per-LOD RMS shifts BEFORE writing descriptors so EVERY
  // `(child -> parent)` DAG edge keeps bit-identical `child.parentErr === parent.selfErr` (ZERO cracks/holes!).
  const levelFloors = new Float64Array(lodCount);
  const levelShifts = new Float64Array(lodCount);
  let prevLevelMinErr = 0;
  let prevShift = 0;
  for (let l = 0; l < lodCount; l++) {
    const list = activeLods[l];
    let rawMinErr = Infinity;
    for (let i = 0; i < list.length; i++) {
      const se = rawF[list[i] * MESHLET_DESC_WORDS + 12] * PEAK_TO_RMS_ERROR_SCALE;
      if (se < rawMinErr) rawMinErr = se;
    }
    if (!Number.isFinite(rawMinErr)) rawMinErr = 0;
    const floorErr = l === 0 ? 0 : Math.max(rawMinErr + prevShift, prevLevelMinErr * 1.15 + extent * 1e-5);
    const shift = l === 0 ? 0 : Math.max(prevShift, floorErr - rawMinErr);
    levelFloors[l] = floorErr;
    levelShifts[l] = shift;
    prevLevelMinErr = floorErr;
    prevShift = shift;
  }

  for (let l = 0; l < lodCount; l++) {
    const list = activeLods[l];
    // Sort within LOD by groupId so every group remains contiguous for 8-way BVH leaf ranges
    list.sort((a, b) => rawU[a * MESHLET_DESC_WORDS + 17] - rawU[b * MESHLET_DESC_WORDS + 17]);

    const startM = writeC;
    let levelTris = 0;
    const selfShift = levelShifts[l];
    const nextShift = l + 1 < lodCount ? levelShifts[l + 1] : 0;

    for (let li = 0; li < list.length; li++) {
      const oldC = list[li];
      const ob = oldC * MESHLET_DESC_WORDS;
      const nb = writeC * MESHLET_DESC_WORDS;

      const vOff = rawU[ob + 14];
      const tOff = rawU[ob + 15];
      const packed = rawU[ob + 16];
      const vCnt = packed & 0xff;
      const tCnt = (packed >>> 8) & 0xff;
      const origGid = rawU[ob + 17];
      const selfErr = l === 0 ? 0 : (rawF[ob + 12] * PEAK_TO_RMS_ERROR_SCALE + selfShift);
      const rawParent = rawF[ob + 13];
      // Preserve ROOT_PARENT_ERROR on un-simplified groups so orphan leaves NEVER vanish into holes!
      const parentErr = (l === topLod || rawParent >= ROOT_PARENT_ERROR * 0.5)
        ? ROOT_PARENT_ERROR
        : (rawParent * PEAK_TO_RMS_ERROR_SCALE + nextShift);

      // Copy bounds, parentBounds, cone
      for (let k = 0; k < 12; k++) {
        const val = rawF[ob + k];
        clodF32[nb + k] = val;
        compatF32[nb + k] = val;
      }
      if (rawF[ob + 11] < 0.999) coneCullable++;

      // Write CLOD descriptor (quantized vertex/tri offsets + packed counts + groupId + pageId)
      clodF32[nb + 12] = selfErr;
      clodF32[nb + 13] = parentErr;
      clodU32[nb + 14] = vOff;
      clodU32[nb + 15] = tOff;
      clodU32[nb + 16] = (vCnt & 0xff) | ((tCnt & 0xff) << 8) | ((l & 0xff) << 16);
      clodU32[nb + 17] = origGid;
      clodU32[nb + 18] = 0; // pageId (assigned by buildDagPages when streaming)
      clodU32[nb + 19] = writeC;

      const triStartIdx = writeIdx;
      writeIdx += tCnt * 3;

      // Write compat descriptor (expected by test/meshlet.test.mjs & CPU cut)
      compatF32[nb + 12] = selfErr;
      compatF32[nb + 13] = parentErr;
      compatF32[nb + 14] = l;
      compatF32[nb + 15] = origGid;
      compatU32[nb + 16] = triStartIdx;
      compatU32[nb + 17] = tCnt;
      compatU32[nb + 18] = 0;
      compatU32[nb + 19] = writeC;

      // Track group metadata for 8-way BVH & Phase 5 streaming (merge BOTH self & parent spheres!)
      const gKey = (l << 24) | (origGid & 0xffffff);
      let grp = groupsMap.get(gKey);
      if (!grp) {
        grp = {
          groupId: groupsMap.size,
          lodLevel: l,
          clusterStart: writeC,
          clusterCount: 0,
          spheres: [],
          minError: Infinity,
          maxParentError: 0,
        };
        groupsMap.set(gKey, grp);
      }
      grp.clusterCount++;
      grp.spheres.push([rawF[ob], rawF[ob + 1], rawF[ob + 2], rawF[ob + 3]]);
      if (rawF[ob + 7] > 0) grp.spheres.push([rawF[ob + 4], rawF[ob + 5], rawF[ob + 6], rawF[ob + 7]]);
      if (selfErr < grp.minError) grp.minError = selfErr;
      if (parentErr > grp.maxParentError) grp.maxParentError = parentErr;
      clodU32[nb + 17] = grp.groupId;

      levelTris += tCnt;
      writeC++;
    }

    perLodMeshlets.push(list.length);
    perLodTriangles.push(levelTris);
    lodRanges.push({
      start: startM,
      count: list.length,
      minErr: levelFloors[l],
      maxParentErr: l + 1 < lodCount ? levelFloors[l + 1] : ROOT_PARENT_ERROR,
    });
  }

  // Finalize groups + build 8-way group BVH over the exact finalized contiguous groups
  const groups = [];
  for (const grp of groupsMap.values()) {
    groups.push({
      groupId: grp.groupId,
      lodLevel: grp.lodLevel,
      clusterStart: grp.clusterStart,
      clusterCount: grp.clusterCount,
      sphere: mergeSpheres(grp.spheres),
      minError: Number.isFinite(grp.minError) ? grp.minError : 0,
      maxParentError: grp.maxParentError,
    });
  }
  const bvhNodes = buildGroupBvh8FromGroups(groups);
  const coneCullRatio = totalClusters > 0 ? coneCullable / totalClusters : 0;

  // Lazy getters for legacy unpacked CPU buffers (zero-cost on GPU/P-14 build path, 100% compatible when read!)
  let cachedVertexData = null;
  let cachedTriIndices = null;
  let cachedBlasProxy = null;
  const totalUnpackedIndices = writeIdx;
  const backend = dag.backend ?? 'js';
  const buildBackend = dag.buildBackend ?? (backend === 'wasm' ? 'wasm' : 'js');
  const asset = {
    isClodDag: true,
    contentHash,
    backend,
    get vertexData() {
      if (!cachedVertexData) cachedVertexData = buildLazyVertexData(positions, normals, uvs, attrs, vCount);
      return cachedVertexData;
    },
    get triangleIndices() {
      if (!cachedTriIndices) {
        const out = new Uint32Array(Math.max(3, totalUnpackedIndices));
        const mv = dag.meshletVerts, mt = dag.meshletTris;
        let wi = 0;
        for (let c = 0; c < totalClusters; c++) {
          const cb = c * MESHLET_DESC_WORDS;
          const vOff = clodU32[cb + 14];
          const tOff = clodU32[cb + 15];
          const tCnt = (clodU32[cb + 16] >>> 8) & 0xff;
          for (let ti = 0; ti < tCnt; ti++) {
            const w = mt[tOff + ti];
            out[wi++] = mv[vOff + (w & 0xff)];
            out[wi++] = mv[vOff + ((w >>> 8) & 0xff)];
            out[wi++] = mv[vOff + ((w >>> 16) & 0xff)];
          }
        }
        cachedTriIndices = out.subarray(0, wi);
      }
      return cachedTriIndices;
    },
    meshletDescriptorBuffer: compatDescBuf,
    meshletDescriptors: compatF32,
    meshletDescriptorsU32: compatU32,
    clodDescriptorBuffer: clodDescBuf,
    clodDescriptors: clodU32,
    clodDescriptorsF32: clodF32,
    bvhNodes,
    bvhNodeCount: (bvhNodes.length / MESHLET_BVH_WORDS) | 0,
    groups,
    quantized: {
      quantVerts,
      meshletVerts: dag.meshletVerts,
      meshletTris: dag.meshletTris,
      boundsMin: [...dag.boundsMin],
      boundsExtent: dag.boundsExtent,
      vertStrideBytes: MESHLET_QVERT_BYTES,
      triStrideBytes: 4,
      vertexCount: vCount,
    },
    maxTrisPerMeshlet: maxTris,
    maxVertsPerMeshlet: opts.maxVertsPerMeshlet ?? 64,
    coneCullRatio,
    lodRanges,
    bounds,
    stats: {
      totalTriangles: perLodTriangles.reduce((a, b) => a + b, 0),
      lod0Triangles: perLodTriangles[0] ?? 0,
      lod0Tris: perLodTriangles[0] ?? 0,
      lod0Meshlets: perLodMeshlets[0] ?? 0,
      rootClusters: perLodMeshlets[lodCount - 1] ?? 0,
      totalMeshlets: totalClusters,
      lodLevels: lodCount,
      groupCount: groups.length,
      bvhNodeCount: (bvhNodes.length / MESHLET_BVH_WORDS) | 0,
      coneCullRatio: Number(coneCullRatio.toFixed(4)),
      perLodMeshlets,
      perLodTriangles,
      vertexCount: vCount,
      quantizedBytes: quantVerts.byteLength + dag.meshletVerts.byteLength + dag.meshletTris.byteLength,
      uncompressedBytes: vCount * 48 + totalUnpackedIndices * 4,
      buildMs: Number(buildMs.toFixed(2)),
      buildBackend,
      backend: buildBackend,
    },
    /**
     * Extract a compact 1-5% coarse DAG proxy mesh for Phase 3 CWBVH BLAS ray tracing
     * (Nanite fallback proxy principle -> avoids building RT BVH over millions of leaf tris).
     */
    getBlasProxy(proxyOpts = {}) {
      const targetRatio = clamp(proxyOpts.targetRatio ?? 0.03, 0.005, 0.25);
      if (cachedBlasProxy && Math.abs(cachedBlasProxy.targetRatio - targetRatio) < 1e-6) {
        return cachedBlasProxy.proxy;
      }
      const lod0Tris = Math.max(1, perLodTriangles[0] ?? 1);
      const targetTris = Math.max(proxyOpts.minTriangles ?? 24, Math.round(lod0Tris * targetRatio));
      // Choose coarsest level whose triangle count is closest to [1%, 5%] of LOD 0 (never empty)
      let bestLod = lodCount - 1;
      let bestScore = Infinity;
      for (let l = 0; l < lodCount; l++) {
        const tc = perLodTriangles[l];
        if (tc < 4) continue;
        const r = tc / lod0Tris;
        // Prefer levels inside [0.008, 0.08] or closest in log-ratio space to targetRatio
        const logDist = Math.abs(Math.log(Math.max(r, 1e-4) / targetRatio));
        const inBand = r >= 0.008 && r <= 0.08 ? 0 : 1.0;
        const score = inBand + logDist;
        if (score < bestScore) { bestScore = score; bestLod = l; }
      }
      const lr = lodRanges[bestLod];
      const remap = new Map();
      const posArr = [];
      const nrmArr = [];
      const uvArr = [];
      const idxArr = [];
      for (let c = lr.start; c < lr.start + lr.count; c++) {
        const cb = c * MESHLET_DESC_WORDS;
        const vOff = clodU32[cb + 14];
        const tOff = clodU32[cb + 15];
        const tCnt = (clodU32[cb + 16] >>> 8) & 0xff;
        for (let ti = 0; ti < tCnt; ti++) {
          const [i0, i1, i2] = unpackMeshletTriangle(dag.meshletTris[tOff + ti]);
          const gTri = [dag.meshletVerts[vOff + i0], dag.meshletVerts[vOff + i1], dag.meshletVerts[vOff + i2]];
          for (let k = 0; k < 3; k++) {
            const gv = gTri[k];
            let lv = remap.get(gv);
            if (lv === undefined) {
              lv = remap.size;
              remap.set(gv, lv);
              const u = unpackQuantizedMeshletVertex(quantVerts, gv, dag.boundsMin, dag.boundsExtent);
              posArr.push(u.position[0], u.position[1], u.position[2]);
              nrmArr.push(u.normal[0], u.normal[1], u.normal[2]);
              uvArr.push(u.uv[0], u.uv[1]);
            }
            idxArr.push(lv);
          }
        }
      }
      const proxy = {
        positions: Float32Array.from(posArr),
        normals: Float32Array.from(nrmArr),
        uvs: Float32Array.from(uvArr),
        indices: Uint32Array.from(idxArr),
        vertexCount: remap.size,
        triangleCount: (idxArr.length / 3) | 0,
        lodLevel: bestLod,
        ratio: Number(((idxArr.length / 3) / lod0Tris).toFixed(4)),
        targetTris,
      };
      cachedBlasProxy = { targetRatio, proxy };
      return proxy;
    },
  };
  return asset;
}

/**
 * Synchronous Cluster LOD DAG builder (uses loaded `crates/gelatin-meshlet` SIMD128 WASM
 * when available, or deterministic pure-JS CLOD fallback).
 */
export function buildClodHierarchy(mesh, settings = {}) {
  const t0 = performance.now();
  const opts = readOptions(settings, BUILD_SETTINGS, 'buildMeshletHierarchy');
  const maxTris = (opts.maxTrisPerMeshlet ?? 64) | 0;
  const maxVerts = (opts.maxVertsPerMeshlet ?? 64) | 0;
  const coneWeight = opts.coneWeight ?? 0.5;
  const attrWeight = opts.attrWeight ?? 0.5;
  const sanitized = sanitizeMeshInputs(mesh);

  const dagOpts = { maxVerts, maxTris, coneWeight, attrWeight };
  const wasmBuild = opts.forceJs
    ? null
    : (getMeshletDagWasm() ?? (_wasmMod?.isWasmLoaded?.()?.meshlet ? _wasmMod.buildMeshletDagWasm : null));
  const contentHash = computeMeshContentHash(mesh, { ...opts, backend: wasmBuild ? 'wasm' : 'js' });
  const dag = wasmBuild
    ? wasmBuild(
        { positions: sanitized.positions, normals: sanitized.normals, uvs: sanitized.uvs, indices: sanitized.indices },
        dagOpts,
      )
    : buildMeshletDagJs(sanitized.positions, sanitized.normals, sanitized.uvs, sanitized.indices, dagOpts);

  return finalizeClodAsset(dag, sanitized, opts, contentHash, performance.now() - t0);
}

// ============================================================================
// SSR-Safe OPFS / IndexedDB Content-Hash Cache + Async Blob Worker Builder
// ============================================================================

const MEMORY_CACHE = new Map();
const MAX_MEM_CACHE = 16;
const CLOD_BLOB_MAGIC = 0x4734434c; // 'G4CL'
const CLOD_BLOB_HEADER_BYTES = 16;  // magic(4) + version(4) + metaLen(4) + crc32(4)
const CLOD_MAX_META_BYTES = 65536;
const CLOD_MAX_ARRAY_WORDS = 64_000_000;

let _clodCrcTable = null;
function clodCrc32WithZeroedSlot(bytes, zeroStart, zeroEnd) {
  if (!_clodCrcTable) {
    _clodCrcTable = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
      let c = i;
      for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      _clodCrcTable[i] = c >>> 0;
    }
  }
  const t = _clodCrcTable;
  let c = 0xffffffff;
  for (let i = 0; i < bytes.byteLength; i++) {
    const b = (i >= zeroStart && i < zeroEnd) ? 0 : bytes[i];
    c = t[(c ^ b) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function serializeClodCacheBlob(dag) {
  const meta = JSON.stringify({
    v: CLOD_CACHE_SCHEMA_VERSION,
    buildBackend: dag.buildBackend ?? (dag.backend === 'wasm' ? 'wasm' : 'js'),
    boundsMin: dag.boundsMin,
    boundsExtent: dag.boundsExtent,
    clusterCount: dag.clusterCount,
    groupCount: dag.groupCount,
    bvhNodeCount: dag.bvhNodeCount,
    vertexCount: dag.vertexCount,
    lodLevels: dag.lodLevels,
    leafCount: dag.leafCount,
    coneCullRatio: dag.coneCullRatio,
    qLen: dag.quantVerts.length,
    mvLen: dag.meshletVerts.length,
    mtLen: dag.meshletTris.length,
    dLen: dag.descriptors.length,
    bLen: dag.bvhNodes.length,
  });
  const metaBytes = new TextEncoder().encode(meta);
  const metaPad = (metaBytes.byteLength + 3) & ~3;
  const totalBytes = CLOD_BLOB_HEADER_BYTES + metaPad
    + dag.quantVerts.byteLength + dag.meshletVerts.byteLength
    + dag.meshletTris.byteLength + dag.descriptors.byteLength + dag.bvhNodes.byteLength;
  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, CLOD_BLOB_MAGIC, true);
  dv.setUint32(4, CLOD_CACHE_SCHEMA_VERSION, true);
  dv.setUint32(8, metaBytes.byteLength, true);
  dv.setUint32(12, 0, true);
  out.set(metaBytes, CLOD_BLOB_HEADER_BYTES);
  let off = CLOD_BLOB_HEADER_BYTES + metaPad;
  for (const arr of [dag.quantVerts, dag.meshletVerts, dag.meshletTris, dag.descriptors, dag.bvhNodes]) {
    out.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), off);
    off += arr.byteLength;
  }
  dv.setUint32(12, clodCrc32WithZeroedSlot(out, 12, 16), true);
  return out;
}

export function deserializeClodCacheBlob(bytes) {
  try {
    if (!bytes || bytes.byteLength < CLOD_BLOB_HEADER_BYTES) return null;
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    if (dv.getUint32(0, true) !== CLOD_BLOB_MAGIC) return null;
    if (dv.getUint32(4, true) !== CLOD_CACHE_SCHEMA_VERSION) return null;
    const metaLen = dv.getUint32(8, true);
    const storedCrc = dv.getUint32(12, true);
    if (metaLen === 0 || metaLen > CLOD_MAX_META_BYTES) return null;
    const metaPad = (metaLen + 3) & ~3;
    if (CLOD_BLOB_HEADER_BYTES + metaPad > u8.byteLength) return null;

    if (clodCrc32WithZeroedSlot(u8, 12, 16) !== storedCrc) return null;

    const meta = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(u8.subarray(CLOD_BLOB_HEADER_BYTES, CLOD_BLOB_HEADER_BYTES + metaLen)));
    if (!meta || typeof meta !== 'object' || meta.v !== CLOD_CACHE_SCHEMA_VERSION) return null;

    const isSafeLen = (n) => Number.isInteger(n) && n >= 0 && n <= CLOD_MAX_ARRAY_WORDS;
    const { qLen, mvLen, mtLen, dLen, bLen, clusterCount, vertexCount, bvhNodeCount, groupCount, lodLevels } = meta;
    if (![qLen, mvLen, mtLen, dLen, bLen, clusterCount, vertexCount, bvhNodeCount, groupCount, lodLevels].every(isSafeLen)) {
      return null;
    }
    if (!Array.isArray(meta.boundsMin) || meta.boundsMin.length !== 3 || !meta.boundsMin.every(Number.isFinite)) return null;
    if (!Number.isFinite(meta.boundsExtent) || meta.boundsExtent <= 0) return null;
    if (dLen !== clusterCount * MESHLET_DESC_WORDS || bLen !== bvhNodeCount * MESHLET_BVH_WORDS || qLen !== vertexCount * 4) {
      return null;
    }

    const payloadBytes = (qLen + mvLen + mtLen + dLen + bLen) * 4;
    if (CLOD_BLOB_HEADER_BYTES + metaPad + payloadBytes !== u8.byteLength) return null;

    let off = CLOD_BLOB_HEADER_BYTES + metaPad;
    const take = (len) => {
      const byteLen = len * 4;
      const slice = u8.slice(off, off + byteLen);
      off += byteLen;
      return new Uint32Array(slice.buffer);
    };
    const quantVerts = take(qLen);
    const meshletVerts = take(mvLen);
    const meshletTris = take(mtLen);
    const descriptors = take(dLen);
    const bvhNodes = take(bLen);
    return {
      backend: 'cache',
      buildBackend: meta.buildBackend ?? 'js',
      boundsMin: meta.boundsMin,
      boundsExtent: meta.boundsExtent,
      clusterCount,
      groupCount,
      bvhNodeCount,
      vertexCount,
      lodLevels,
      leafCount: meta.leafCount,
      coneCullRatio: meta.coneCullRatio,
      quantVerts,
      meshletVerts,
      meshletTris,
      descriptors,
      descriptorsF32: new Float32Array(descriptors.buffer, descriptors.byteOffset, descriptors.length),
      bvhNodes,
    };
  } catch {
    return null;
  }
}

/**
 * SSR-safe feature-detected OPFS / IndexedDB / memory cache adapter for compiled CLOD DAGs.
 */
export async function openMeshletCache(opts = {}) {
  if (opts.storage) return opts.storage;
  // 1. Try OPFS (Origin Private File System) when running in modern browsers
  if (typeof navigator !== 'undefined' && typeof navigator.storage?.getDirectory === 'function') {
    try {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle(opts.dirName ?? CLOD_CACHE_STORAGE_NAME, { create: true });
      return {
        kind: 'opfs',
        async get(key) {
          try {
            const fh = await dir.getFileHandle(`${key}.g4cl`);
            const file = await fh.getFile();
            return new Uint8Array(await file.arrayBuffer());
          } catch {
            // Cache miss in OPFS directory.
            return null;
          }
        },
        async set(key, bytes) {
          const fh = await dir.getFileHandle(`${key}.g4cl`, { create: true });
          const ws = await fh.createWritable();
          await ws.write(bytes);
          await ws.close();
        },
        async delete(key) {
          try { await dir.removeEntry(`${key}.g4cl`); } catch { /* absent */ }
        },
      };
    } catch {
      // Fall through to IndexedDB or in-memory cache if OPFS is unavailable or restricted.
    }
  }
  // 2. Try IndexedDB when available
  if (typeof globalThis.indexedDB !== 'undefined') {
    try {
      const dbName = opts.dbName ?? CLOD_CACHE_STORAGE_NAME;
      const db = await new Promise((resolve, reject) => {
        const req = globalThis.indexedDB.open(dbName, 1);
        req.onupgradeneeded = () => {
          if (!req.result.objectStoreNames.contains('dags')) req.result.createObjectStore('dags');
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
      return {
        kind: 'indexeddb',
        get(key) {
          return new Promise((resolve) => {
            const tx = db.transaction('dags', 'readonly');
            const req = tx.objectStore('dags').get(key);
            req.onsuccess = () => resolve(req.result ? new Uint8Array(req.result) : null);
            req.onerror = () => resolve(null);
          });
        },
        set(key, bytes) {
          return new Promise((resolve) => {
            const tx = db.transaction('dags', 'readwrite');
            tx.objectStore('dags').put(bytes, key);
            tx.oncomplete = () => resolve();
            tx.onerror = () => resolve();
          });
        },
        delete(key) {
          return new Promise((resolve) => {
            const tx = db.transaction('dags', 'readwrite');
            tx.objectStore('dags').delete(key);
            tx.oncomplete = () => resolve();
            tx.onerror = () => resolve();
          });
        },
      };
    } catch {
      // Fall through to bounded in-memory cache on SSR or restricted contexts.
    }
  }
  // 3. SSR / Node bounded in-memory LRU fallback
  return {
    kind: 'memory',
    async get(key) {
      const hit = MEMORY_CACHE.get(key);
      if (!hit) return null;
      MEMORY_CACHE.delete(key);
      MEMORY_CACHE.set(key, hit);
      return hit;
    },
    async set(key, bytes) {
      if (MEMORY_CACHE.has(key)) MEMORY_CACHE.delete(key);
      MEMORY_CACHE.set(key, bytes);
      while (MEMORY_CACHE.size > MAX_MEM_CACHE) {
        const oldest = MEMORY_CACHE.keys().next().value;
        MEMORY_CACHE.delete(oldest);
      }
    },
    async delete(key) { MEMORY_CACHE.delete(key); },
  };
}

/**
 * Async Cluster LOD DAG builder: checks OPFS/IDB content-hash cache first, ensures
 * `crates/gelatin-meshlet` WASM is loaded, runs off-thread inside an inline `Blob` Web Worker
 * when supported, and persists the compiled DAG back to the cache.
 */
export async function buildMeshletHierarchyAsync(mesh, settings = {}) {
  const t0 = performance.now();
  const useCache = settings.cache !== false;
  const cacheAdapter = settings.cacheAdapter ?? null;
  const cleanSettings = { ...settings };
  delete cleanSettings.cache;
  delete cleanSettings.cacheAdapter;
  const opts = readOptions(cleanSettings, BUILD_SETTINGS, 'buildMeshletHierarchyAsync');
  const maxTris = (opts.maxTrisPerMeshlet ?? 64) | 0;
  const maxVerts = (opts.maxVertsPerMeshlet ?? 64) | 0;
  const coneWeight = opts.coneWeight ?? 0.5;
  const attrWeight = opts.attrWeight ?? 0.5;

  const sanitized = sanitizeMeshInputs(mesh);
  let wasmMod = null;
  let backendKey = 'js';
  if (!opts.forceJs) {
    wasmMod = await getWasmModule().catch(() => null);
    if (wasmMod) {
      if (!wasmMod.isWasmLoaded().meshlet) {
        await wasmMod.loadMeshletWasm().catch(() => null);
      }
      if (wasmMod.isWasmLoaded().meshlet) backendKey = 'wasm';
    }
  }
  const contentHash = computeMeshContentHash(mesh, { ...opts, backend: backendKey });

  let cache = null;
  if (useCache) {
    cache = await openMeshletCache({ storage: cacheAdapter });
    const cachedBytes = await cache.get(contentHash);
    if (cachedBytes) {
      const dag = deserializeClodCacheBlob(cachedBytes);
      if (dag) {
        const asset = finalizeClodAsset(dag, sanitized, opts, contentHash, performance.now() - t0);
        asset.fromCache = true;
        asset.cacheKind = cache.kind ?? 'custom';
        return asset;
      }
    }
  }

  const dag = (opts.forceJs || !wasmMod)
    ? buildMeshletDagJs(sanitized.positions, sanitized.normals, sanitized.uvs, sanitized.indices, { maxVerts, maxTris, coneWeight, attrWeight })
    : await wasmMod.buildMeshletDagWorker(
        { positions: sanitized.positions, normals: sanitized.normals, uvs: sanitized.uvs, indices: sanitized.indices },
        { maxVerts, maxTris, coneWeight, attrWeight },
      );
  if (cache) {
    try {
      await cache.set(contentHash, serializeClodCacheBlob(dag));
    } catch {
      // Non-fatal if cache storage quota is full.
    }
  }
  const asset = finalizeClodAsset(dag, sanitized, opts, contentHash, performance.now() - t0);
  asset.fromCache = false;
  asset.cacheKind = cache?.kind ?? null;
  return asset;
}

// ============================================================================
// Multi-Slab Quantized GPU Storage Pool Packer (Respects Mobile 128 MiB Floor!)
// ============================================================================

/**
 * Pack one or more CLOD assets into multi-slab GPU storage buffers respecting `maxSlabBytes`
 * (mobile WebGPU 1.0 `maxStorageBufferBindingSize` = 128 MiB). Never fails on large multi-asset scenes!
 */
export function packMultiSlabAssets(assets, opts = {}) {
  const maxSlabBytes = Math.max(4096, Math.min(opts.maxSlabBytes ?? DEFAULT_MAX_SLAB_BYTES, 256 * 1024 * 1024));
  const slabs = [];
  const placements = [];

  const createSlab = () => ({
    index: slabs.length,
    qVertChunks: [], qVertCount: 0, qVertBytes: 0,
    mVertChunks: [], mVertCount: 0, mVertBytes: 0,
    mTriChunks: [], mTriCount: 0, mTriBytes: 0,
    descChunks: [], clusterCount: 0, descBytes: 0,
    bvhChunks: [], bvhNodeCount: 0, bvhBytes: 0,
  });

  let cur = createSlab();
  slabs.push(cur);

  let globalClusterCursor = 0;
  let globalBvhCursor = 0;
  const assetStarts = new Uint32Array(assets.length);
  const assetBvhStarts = new Uint32Array(assets.length);
  const assetSlabIds = new Uint32Array(assets.length);

  for (let aIdx = 0; aIdx < assets.length; aIdx++) {
    const a = assets[aIdx];
    const q = a.quantized;
    const qBytes = q.quantVerts.byteLength;
    const mvBytes = q.meshletVerts.byteLength;
    const mtBytes = q.meshletTris.byteLength;
    const dBytes = a.clodDescriptors.byteLength;
    const bBytes = a.bvhNodes.byteLength;
    const maxPart = Math.max(qBytes, mvBytes, mtBytes, dBytes, bBytes);

    const slabTotalNow = cur.qVertBytes + cur.mVertBytes + cur.mTriBytes + cur.descBytes;
    const assetSlabBytes = qBytes + mvBytes + mtBytes + dBytes;
    if (
      cur.clusterCount > 0 && (
        slabTotalNow + assetSlabBytes > maxSlabBytes ||
        cur.bvhBytes + bBytes > maxSlabBytes
      )
    ) {
      cur = createSlab();
      slabs.push(cur);
    }

    const vertBase = cur.qVertCount;
    const mVertBase = cur.mVertCount;
    const mTriBase = cur.mTriCount;
    const localClusterBase = cur.clusterCount;
    const localBvhBase = cur.bvhNodeCount;

    assetStarts[aIdx] = globalClusterCursor;
    assetBvhStarts[aIdx] = globalBvhCursor;
    assetSlabIds[aIdx] = cur.index;

    cur.qVertChunks.push(q.quantVerts);
    cur.qVertCount += q.vertexCount;
    cur.qVertBytes += qBytes;

    cur.mVertChunks.push({ data: q.meshletVerts, vertBase });
    cur.mVertCount += q.meshletVerts.length;
    cur.mVertBytes += mvBytes;

    cur.mTriChunks.push(q.meshletTris);
    cur.mTriCount += q.meshletTris.length;
    cur.mTriBytes += mtBytes;

    cur.descChunks.push({
      data: a.clodDescriptors,
      mVertBase,
      mTriBase,
      clusterBase: globalClusterCursor,
      slabIndex: cur.index,
      count: a.stats.totalMeshlets,
    });
    cur.clusterCount += a.stats.totalMeshlets;
    cur.descBytes += dBytes;

    cur.bvhChunks.push({
      data: a.bvhNodes,
      nodeBase: globalBvhCursor,
      clusterBase: globalClusterCursor,
      nodeCount: a.bvhNodeCount,
    });
    cur.bvhNodeCount += a.bvhNodeCount;
    cur.bvhBytes += bBytes;

    placements.push({
      assetIndex: aIdx,
      slabIndex: cur.index,
      vertBase,
      mVertBase,
      mTriBase,
      clusterBase: globalClusterCursor,
      localClusterBase,
      bvhBase: globalBvhCursor,
      localBvhBase,
      boundsMin: q.boundsMin,
      boundsExtent: q.boundsExtent,
      oversizedSingleBuffer: maxPart > maxSlabBytes,
    });

    globalClusterCursor += a.stats.totalMeshlets;
    globalBvhCursor += a.bvhNodeCount;
  }

  const patchDesc = (dst, base, ch) => {
    dst.set(ch.data, base);
    for (let m = 0; m < ch.count; m++) {
      const o = base + m * MESHLET_DESC_WORDS;
      dst[o + 14] += ch.mVertBase;
      dst[o + 15] += ch.mTriBase;
      dst[o + 16] = ((dst[o + 16] & 0x00ffffff) | ((ch.slabIndex & 0xff) << 24)) >>> 0;
      dst[o + 19] = (ch.clusterBase + m) >>> 0;
    }
  };

  // Materialize contiguous typed arrays + packed ByteAddressBuffer geomSlab per slab
  const descriptors = new Uint32Array(Math.max(1, globalClusterCursor) * MESHLET_DESC_WORDS);
  const descriptorsF32 = new Float32Array(descriptors.buffer);
  const materializedSlabs = slabs.map((s) => {
    const qVertWordOff = 0;
    const qLen = Math.max(4, s.qVertCount * 4);
    const mvLen = Math.max(1, s.mVertCount);
    const mtLen = Math.max(1, s.mTriCount);
    const dLen = Math.max(1, s.clusterCount) * MESHLET_DESC_WORDS;
    const mVertWordOff = qLen;
    const mTriWordOff = mVertWordOff + mvLen;
    const descWordOff = mTriWordOff + mtLen;
    const geomSlab = new Uint32Array(descWordOff + dLen);
    const quantVerts = geomSlab.subarray(qVertWordOff, qVertWordOff + qLen);
    const meshletVerts = geomSlab.subarray(mVertWordOff, mVertWordOff + mvLen);
    const meshletTris = geomSlab.subarray(mTriWordOff, mTriWordOff + mtLen);

    let off = 0;
    for (const chunk of s.qVertChunks) { quantVerts.set(chunk, off); off += chunk.length; }
    off = 0;
    for (const { data, vertBase } of s.mVertChunks) {
      for (let i = 0; i < data.length; i++) meshletVerts[off++] = data[i] + vertBase;
    }
    off = 0;
    for (const chunk of s.mTriChunks) { meshletTris.set(chunk, off); off += chunk.length; }
    let dOff = descWordOff;
    for (const ch of s.descChunks) {
      patchDesc(geomSlab, dOff, ch);
      patchDesc(descriptors, ch.clusterBase * MESHLET_DESC_WORDS, ch);
      dOff += ch.count * MESHLET_DESC_WORDS;
    }

    return {
      index: s.index, quantVerts, meshletVerts, meshletTris, geomSlab,
      qVertWordOff, mVertWordOff, mTriWordOff, descWordOff,
      vertexCount: s.qVertCount, clusterCount: s.clusterCount, totalBytes: geomSlab.byteLength,
    };
  });

  const bvhNodes = new Uint32Array(Math.max(1, globalBvhCursor) * MESHLET_BVH_WORDS);
  for (const s of slabs) {
    for (const ch of s.bvhChunks) {
      const baseU = ch.nodeBase * MESHLET_BVH_WORDS;
      bvhNodes.set(ch.data, baseU);
      for (let n = 0; n < ch.nodeCount; n++) {
        const o = baseU + n * MESHLET_BVH_WORDS;
        const isLeaf = (bvhNodes[o + 7] & 0x80000000) !== 0;
        bvhNodes[o + 6] = (bvhNodes[o + 6] + (isLeaf ? ch.clusterBase : ch.nodeBase)) >>> 0;
      }
    }
  }

  // Per-asset GPU info buffer: 48 floats (192 B) per asset:
  // [0..3] bounds(cx,cy,cz,r), [4..7] u32(lodCount, totalMeshlets, clusterBase, bvhBase),
  // [8..11] quantBounds(minX, minY, minZ, extent), [12..15] u32(bvhNodeCount, slabIndex, 0, 0),
  // [16..47] lods[0..7] (start, count, minErr, maxParentErr)
  const assetInfo = new Float32Array(Math.max(1, assets.length) * 48);
  const assetInfoU32 = new Uint32Array(assetInfo.buffer);
  for (let k = 0; k < assets.length; k++) {
    const a = assets[k];
    const p = placements[k];
    const o = k * 48;
    assetInfo.set([...a.bounds.center, a.bounds.radius], o);
    const lods = (a.lodRanges ?? [{ start: 0, count: a.stats.totalMeshlets, minErr: 0, maxParentErr: ROOT_PARENT_ERROR }]).slice(0, 8);
    assetInfoU32.set([lods.length, a.stats.totalMeshlets, p.clusterBase, p.bvhBase], o + 4);
    assetInfo.set([p.boundsMin[0], p.boundsMin[1], p.boundsMin[2], p.boundsExtent], o + 8);
    assetInfoU32.set([a.bvhNodeCount, p.slabIndex, 0, 0], o + 12);
    lods.forEach((l, n) => assetInfo.set([p.clusterBase + l.start, l.count, l.minErr, l.maxParentErr], o + 16 + n * 4));
  }

  return {
    slabs: materializedSlabs,
    slabCount: materializedSlabs.length,
    placements,
    descriptors,
    descriptorsF32,
    bvhNodes,
    bvhNodeCount: globalBvhCursor,
    totalClusters: globalClusterCursor,
    assetInfo,
    assetInfoU32,
    starts: assetStarts,
    bvhStarts: assetBvhStarts,
    slabIds: assetSlabIds,
    maxTris: Math.max(64, ...assets.map((a) => a.maxTrisPerMeshlet ?? 64)),
    maxSlabBytes,
  };
}
