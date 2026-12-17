// Binned-SAH (16-bin, Wald 2007) BVH over triangles with reentrant pooled traversal stacks,
// immediate pop-pruning, tight local-frame capsule AABBs, and best-first closestPoint().

import { HIT, KEPT, castOne, noHit, rayBox, rayTriangle, setHit, setRay, sweepCapsuleTriangle } from './casts.mjs';
import { checkNumber, checkVector, reject } from './checks.mjs';
import { VEC_A, VEC_B, hypot, max, min, sqrt, toLocal } from './math.mjs';
import { TRI_BARY, TRI_POINT, TRI_Q, closestOnTriangleIndexed, loadTriangle } from './shapes.mjs';

const SAH_BINS = 16;

// Reentrant stack pool: each traversal checks out its own stack pair and returns it in `finally`.
const STACK_POOL = [];
function rentStacks() {
  return STACK_POOL.length ? STACK_POOL.pop() : { nodes: new Int32Array(64), dists: new Float64Array(64) };
}
function ensureStackCap(st, needed) {
  if (needed <= st.nodes.length) return;
  const cap = max(needed, st.nodes.length * 2);
  const n = new Int32Array(cap);
  const d = new Float64Array(cap);
  n.set(st.nodes);
  d.set(st.dists);
  st.nodes = n;
  st.dists = d;
}
function releaseStacks(st) {
  if (STACK_POOL.length < 16) STACK_POOL.push(st);
}

// WeakMap cache so calling closestPoint(mesh, p) repeatedly on raw MeshData builds the SAH BVH once.
const MESH_BVH_CACHE = /* @__PURE__ */ new WeakMap();
const BVH_SIG_CACHE = /* @__PURE__ */ new WeakMap();
const BVH_PSEUDO_CACHE = /* @__PURE__ */ new WeakMap();

const SIG_SAMPLES = 24;
function writePosSig(points, dst) {
  const n = points.length;
  const stride = n <= SIG_SAMPLES ? 1 : (n - 1) / (SIG_SAMPLES - 1);
  const count = n <= SIG_SAMPLES ? n : SIG_SAMPLES;
  for (let i = 0; i < count; i++) dst[i] = points[Math.floor(i * stride)];
  return count;
}
function recordBvhSig(bvh, srcPositions, srcIndices) {
  let rec = BVH_SIG_CACHE.get(bvh);
  if (!rec) BVH_SIG_CACHE.set(bvh, (rec = { srcPositions, srcIndices, sig: new Float64Array(SIG_SAMPLES), count: 0, len: 0 }));
  rec.srcPositions = srcPositions;
  rec.srcIndices = srcIndices;
  rec.len = srcPositions.length;
  rec.count = writePosSig(srcPositions, rec.sig);
}
function isBvhStale(bvh, mesh) {
  const rec = BVH_SIG_CACHE.get(bvh);
  const pos = mesh.positions;
  if (!rec || rec.srcPositions !== pos || rec.srcIndices !== (mesh.indices ?? null) || rec.len !== pos.length) return true;
  const n = pos.length, count = rec.count, stride = n <= SIG_SAMPLES ? 1 : (n - 1) / (SIG_SAMPLES - 1);
  for (let i = 0; i < count; i++) {
    if (pos[Math.floor(i * stride)] !== rec.sig[i]) return true;
  }
  // Verify root bounds still contain sampled positions with relative float32-safe tolerance.
  const mn = bvh.bvhMin, mx = bvh.bvhMax;
  for (let i = 0; i < count; i++) {
    const idx = Math.floor(i * stride), ax = idx % 3, v = pos[idx];
    const tol = 1e-5 * (1 + (v < 0 ? -v : v));
    if (v < mn[ax] - tol || v > mx[ax] + tol) return true;
  }
  return false;
}

function buildOrRefreshPseudo(bvh) {
  let pn = BVH_PSEUDO_CACHE.get(bvh);
  if (pn && !pn.dirty) return pn;
  const { positions: pts, indices: corners, triCount } = bvh;
  const vertCount = (pts.length / 3) | 0;
  // Weld coincident geometric vertices + index unique edges once so refits refresh pseudo-normals with 0 allocations.
  if (!pn) {
    const gv = new Uint32Array(vertCount);
    const posMap = new Map();
    let gvCount = 0;
    for (let v = 0; v < vertCount; v++) {
      const o = v * 3;
      const key = `${Math.round(pts[o] * 1e5)},${Math.round(pts[o + 1] * 1e5)},${Math.round(pts[o + 2] * 1e5)}`;
      let id = posMap.get(key);
      if (id === undefined) { id = gvCount++; posMap.set(key, id); }
      gv[v] = id;
    }
    const edgeIdx = new Int32Array(triCount * 3);
    const edgeMap = new Map();
    const strideK = gvCount + 1;
    let edgeCount = 0;
    for (let t = 0; t < triCount; t++) {
      const ti = t * 3;
      const g0 = gv[corners[ti]], g1 = gv[corners[ti + 1]], g2 = gv[corners[ti + 2]];
      const k0 = (g0 < g1 ? g0 : g1) * strideK + (g0 < g1 ? g1 : g0);
      const k1 = (g1 < g2 ? g1 : g2) * strideK + (g1 < g2 ? g2 : g1);
      const k2 = (g2 < g0 ? g2 : g0) * strideK + (g2 < g0 ? g0 : g2);
      let e0 = edgeMap.get(k0); if (e0 === undefined) { e0 = edgeCount++; edgeMap.set(k0, e0); }
      let e1 = edgeMap.get(k1); if (e1 === undefined) { e1 = edgeCount++; edgeMap.set(k1, e1); }
      let e2 = edgeMap.get(k2); if (e2 === undefined) { e2 = edgeCount++; edgeMap.set(k2, e2); }
      edgeIdx[ti] = e0; edgeIdx[ti + 1] = e1; edgeIdx[ti + 2] = e2;
    }
    pn = {
      gv, gvCount, edgeIdx, edgeCount,
      vertPseudo: new Float32Array(gvCount * 3),
      edgePseudo: new Float32Array(triCount * 9),
      edgeSum: new Float32Array(edgeCount * 3),
      faceN: new Float32Array(triCount * 3),
      dirty: true,
    };
    BVH_PSEUDO_CACHE.set(bvh, pn);
  }
  const { gv, gvCount, edgeIdx, vertPseudo, edgePseudo, edgeSum, faceN } = pn;
  vertPseudo.fill(0);
  edgeSum.fill(0);
  faceN.fill(0);

  for (let t = 0; t < triCount; t++) {
    const ti = t * 3;
    const v0 = corners[ti], v1 = corners[ti + 1], v2 = corners[ti + 2];
    const i0 = v0 * 3, i1 = v1 * 3, i2 = v2 * 3;
    const x0 = pts[i0], y0 = pts[i0 + 1], z0 = pts[i0 + 2];
    const x1 = pts[i1], y1 = pts[i1 + 1], z1 = pts[i1 + 2];
    const x2 = pts[i2], y2 = pts[i2 + 1], z2 = pts[i2 + 2];
    const e01x = x1 - x0, e01y = y1 - y0, e01z = z1 - z0;
    const e02x = x2 - x0, e02y = y2 - y0, e02z = z2 - z0;
    const e12x = x2 - x1, e12y = y2 - y1, e12z = z2 - z1;
    const cnx = e01y * e02z - e01z * e02y, cny = e01z * e02x - e01x * e02z, cnz = e01x * e02y - e01y * e02x;
    const nLen = hypot(cnx, cny, cnz);
    if (!(nLen > 1e-12)) continue;
    const fnx = cnx / nLen, fny = cny / nLen, fnz = cnz / nLen;
    faceN[ti] = fnx; faceN[ti + 1] = fny; faceN[ti + 2] = fnz;

    const l01 = hypot(e01x, e01y, e01z) || 1, l02 = hypot(e02x, e02y, e02z) || 1, l12 = hypot(e12x, e12y, e12z) || 1;
    const c0 = (e01x * e02x + e01y * e02y + e01z * e02z) / (l01 * l02);
    const c1 = (-e01x * e12x - e01y * e12y - e01z * e12z) / (l01 * l12);
    const c2 = (e02x * e12x + e02y * e12y + e02z * e12z) / (l02 * l12);
    const a0 = Math.acos(c0 < -1 ? -1 : c0 > 1 ? 1 : c0);
    const a1 = Math.acos(c1 < -1 ? -1 : c1 > 1 ? 1 : c1);
    const a2 = Math.acos(c2 < -1 ? -1 : c2 > 1 ? 1 : c2);

    const o0 = gv[v0] * 3, o1 = gv[v1] * 3, o2 = gv[v2] * 3;
    vertPseudo[o0] += fnx * a0; vertPseudo[o0 + 1] += fny * a0; vertPseudo[o0 + 2] += fnz * a0;
    vertPseudo[o1] += fnx * a1; vertPseudo[o1 + 1] += fny * a1; vertPseudo[o1 + 2] += fnz * a1;
    vertPseudo[o2] += fnx * a2; vertPseudo[o2 + 1] += fny * a2; vertPseudo[o2 + 2] += fnz * a2;

    const eo0 = edgeIdx[ti] * 3, eo1 = edgeIdx[ti + 1] * 3, eo2 = edgeIdx[ti + 2] * 3;
    edgeSum[eo0] += fnx; edgeSum[eo0 + 1] += fny; edgeSum[eo0 + 2] += fnz;
    edgeSum[eo1] += fnx; edgeSum[eo1 + 1] += fny; edgeSum[eo1 + 2] += fnz;
    edgeSum[eo2] += fnx; edgeSum[eo2 + 1] += fny; edgeSum[eo2 + 2] += fnz;
  }
  for (let g = 0; g < gvCount; g++) {
    const o = g * 3, len = hypot(vertPseudo[o], vertPseudo[o + 1], vertPseudo[o + 2]);
    if (len > 1e-12) { vertPseudo[o] /= len; vertPseudo[o + 1] /= len; vertPseudo[o + 2] /= len; }
    else { vertPseudo[o] = 0; vertPseudo[o + 1] = 1; vertPseudo[o + 2] = 0; }
  }
  for (let t = 0; t < triCount; t++) {
    const ti = t * 3, eo = t * 9;
    for (let e = 0; e < 3; e++) {
      const es = edgeIdx[ti + e] * 3;
      const sx = edgeSum[es], sy = edgeSum[es + 1], sz = edgeSum[es + 2];
      const len = hypot(sx, sy, sz);
      if (len > 1e-12) { edgePseudo[eo + e * 3] = sx / len; edgePseudo[eo + e * 3 + 1] = sy / len; edgePseudo[eo + e * 3 + 2] = sz / len; }
      else { edgePseudo[eo + e * 3] = faceN[ti]; edgePseudo[eo + e * 3 + 1] = faceN[ti + 1]; edgePseudo[eo + e * 3 + 2] = faceN[ti + 2]; }
    }
  }
  pn.dirty = false;
  return pn;
}

export function buildTrimeshBVH(positions, indices = null) {
  return buildBVH(readTriangles(positions, indices, 'buildTrimeshBVH()'));
}

/**
 * In-place bottom-up AABB refit over deformed vertex positions with zero heap allocation.
 * Accepts either a `TrimeshBVH` built by `buildTrimeshBVH()` or a raw `MeshData` (refitting its
 * cached `TrimeshBVH` entry in place). Preserves exact BVH node topology (`bvhLeft`, `bvhRight`,
 * `triOrder`, `nodeCount`) for real-time XPBD / skinned / morph collision proxies.
 */
export function refitTrimeshBVH(meshOrBvh, positions = null) {
  if (!meshOrBvh || typeof meshOrBvh !== 'object') {
    throw new TypeError('refitTrimeshBVH(): expected a TrimeshBVH or MeshData object.');
  }
  let bvh = meshOrBvh;
  let meshRef = null;
  if (!bvh.bvhMin) {
    if (!meshOrBvh.positions) {
      throw new TypeError('refitTrimeshBVH(): expected a TrimeshBVH built by buildTrimeshBVH() or a MeshData object with positions.');
    }
    meshRef = meshOrBvh;
    const srcPos = positions ?? meshOrBvh.positions;
    const srcIdx = meshOrBvh.indices ?? null;
    let cached = MESH_BVH_CACHE.get(meshOrBvh);
    const triExpected = srcIdx ? ((srcIdx.length / 3) | 0) : ((srcPos.length / 9) | 0);
    if (!cached || cached.positions.length !== srcPos.length || cached.triCount !== triExpected || (srcIdx && BVH_SIG_CACHE.get(cached)?.srcIndices !== srcIdx)) {
      cached = buildTrimeshBVH(srcPos, srcIdx);
      MESH_BVH_CACHE.set(meshOrBvh, cached);
      recordBvhSig(cached, srcPos, srcIdx);
      return cached;
    }
    bvh = cached;
    positions = srcPos;
  }
  if (!bvh.bvhMin || !bvh.bvhMax || !bvh.bvhLeft || !bvh.bvhRight || !bvh.triOrder) {
    throw new TypeError('refitTrimeshBVH(): expected a TrimeshBVH built by buildTrimeshBVH().');
  }
  if (positions != null) {
    const expected = bvh.positions.length;
    if (!positions.length || positions.length < expected || positions.length % 3) {
      reject('refitTrimeshBVH()', 'positions', `a coordinate array of at least ${expected} numbers`, positions);
    }
    if (positions instanceof Float32Array) bvh.positions = positions;
    else if (bvh.positions.length === positions.length) bvh.positions.set(positions);
    else bvh.positions = new Float32Array(positions);
  }
  const { positions: points, indices: corners, bvhMin, bvhMax, bvhLeft, bvhRight, triOrder, nodeCount, triCount } = bvh;
  const pn = BVH_PSEUDO_CACHE.get(bvh);
  if (pn) pn.dirty = true;
  if (!triCount || !nodeCount) {
    if (meshRef) recordBvhSig(bvh, positions ?? meshRef.positions, meshRef.indices ?? null);
    return bvh;
  }
  // buildBVH emits strict pre-order indices (parent < left, right), so a reverse sweep visits all children first.
  for (let node = nodeCount - 1; node >= 0; node--) {
    const at = node * 3;
    const l = bvhLeft[node];
    if (l < 0) {
      const start = -l - 1;
      const end = start + bvhRight[node];
      let mnX = Infinity, mnY = Infinity, mnZ = Infinity;
      let mxX = -Infinity, mxY = -Infinity, mxZ = -Infinity;
      for (let k = start; k < end; k++) {
        const ti = triOrder[k] * 3;
        const i0 = corners[ti] * 3, i1 = corners[ti + 1] * 3, i2 = corners[ti + 2] * 3;
        const x0 = points[i0], y0 = points[i0 + 1], z0 = points[i0 + 2];
        const x1 = points[i1], y1 = points[i1 + 1], z1 = points[i1 + 2];
        const x2 = points[i2], y2 = points[i2 + 1], z2 = points[i2 + 2];
        if (x0 < mnX) mnX = x0; if (y0 < mnY) mnY = y0; if (z0 < mnZ) mnZ = z0;
        if (x0 > mxX) mxX = x0; if (y0 > mxY) mxY = y0; if (z0 > mxZ) mxZ = z0;
        if (x1 < mnX) mnX = x1; if (y1 < mnY) mnY = y1; if (z1 < mnZ) mnZ = z1;
        if (x1 > mxX) mxX = x1; if (y1 > mxY) mxY = y1; if (z1 > mxZ) mxZ = z1;
        if (x2 < mnX) mnX = x2; if (y2 < mnY) mnY = y2; if (z2 < mnZ) mnZ = z2;
        if (x2 > mxX) mxX = x2; if (y2 > mxY) mxY = y2; if (z2 > mxZ) mxZ = z2;
      }
      bvhMin[at] = mnX; bvhMin[at + 1] = mnY; bvhMin[at + 2] = mnZ;
      bvhMax[at] = mxX; bvhMax[at + 1] = mxY; bvhMax[at + 2] = mxZ;
    } else {
      const lAt = l * 3;
      const rAt = bvhRight[node] * 3;
      bvhMin[at] = bvhMin[lAt] < bvhMin[rAt] ? bvhMin[lAt] : bvhMin[rAt];
      bvhMin[at + 1] = bvhMin[lAt + 1] < bvhMin[rAt + 1] ? bvhMin[lAt + 1] : bvhMin[rAt + 1];
      bvhMin[at + 2] = bvhMin[lAt + 2] < bvhMin[rAt + 2] ? bvhMin[lAt + 2] : bvhMin[rAt + 2];
      bvhMax[at] = bvhMax[lAt] > bvhMax[rAt] ? bvhMax[lAt] : bvhMax[rAt];
      bvhMax[at + 1] = bvhMax[lAt + 1] > bvhMax[rAt + 1] ? bvhMax[lAt + 1] : bvhMax[rAt + 1];
      bvhMax[at + 2] = bvhMax[lAt + 2] > bvhMax[rAt + 2] ? bvhMax[lAt + 2] : bvhMax[rAt + 2];
    }
  }
  if (meshRef) recordBvhSig(bvh, positions ?? meshRef.positions, meshRef.indices ?? null);
  return bvh;
}

export function readTriangles(positions, indices, who) {
  if (!positions?.length || positions.length % 3) reject(who, 'positions', 'a list of x, y, z numbers', positions);
  const points = positions instanceof Float32Array ? positions : new Float32Array(positions);
  const pointCount = points.length / 3;
  for (let i = 0; i < points.length; i++) if (!Number.isFinite(points[i])) reject(who, `positions[${i}]`, 'a finite number', points[i]);
  if (indices)
    for (let i = 0; i < indices.length; i++)
      if (!(indices[i] >= 0 && indices[i] < pointCount)) reject(who, `indices[${i}]`, `a vertex number below ${pointCount}`, indices[i]);
  const corners = indices
    ? indices instanceof Uint32Array
      ? indices
      : new Uint32Array(indices)
    : Uint32Array.from({ length: pointCount }, (_, i) => i);
  if (corners.length % 3) reject(who, 'the number of indices', 'a multiple of 3', corners.length);
  return { positions: points, indices: corners };
}

/**
 * Build a flat 16-bin Surface Area Heuristic (SAH) BVH over triangles.
 * Internal node: `bvhLeft[n] >= 0` & `bvhRight[n] >= 0` are child node indices.
 * Leaf node: `bvhLeft[n] = -(start + 1)`, `bvhRight[n] = count` into `triOrder`.
 */
export function buildBVH({ positions: points, indices: corners }) {
  const triCount = (corners.length / 3) | 0;
  const maxNodes = max(1, triCount * 2);
  const bvhMin = new Float32Array(maxNodes * 3);
  const bvhMax = new Float32Array(maxNodes * 3);
  const bvhLeft = new Int32Array(maxNodes);
  const bvhRight = new Int32Array(maxNodes);
  const triOrder = new Uint32Array(triCount);

  if (triCount === 0) {
    bvhLeft[0] = -1;
    return {
      positions: points,
      indices: corners,
      triCount: 0,
      nodeCount: 1,
      triOrder,
      bvhMin: bvhMin.subarray(0, 3),
      bvhMax: bvhMax.subarray(0, 3),
      bvhLeft: bvhLeft.subarray(0, 1),
      bvhRight: bvhRight.subarray(0, 1),
    };
  }

  // Precompute per-triangle AABBs and centroids once (O(N) flat arrays, zero per-node vertex indirection).
  const triMin = new Float32Array(triCount * 3);
  const triMax = new Float32Array(triCount * 3);
  const triCent = new Float32Array(triCount * 3);
  for (let t = 0; t < triCount; t++) {
    triOrder[t] = t;
    const ti = t * 3;
    const i0 = corners[ti] * 3, i1 = corners[ti + 1] * 3, i2 = corners[ti + 2] * 3;
    const x0 = points[i0], y0 = points[i0 + 1], z0 = points[i0 + 2];
    const x1 = points[i1], y1 = points[i1 + 1], z1 = points[i1 + 2];
    const x2 = points[i2], y2 = points[i2 + 1], z2 = points[i2 + 2];
    const mnX = x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2);
    const mnY = y0 < y1 ? (y0 < y2 ? y0 : y2) : (y1 < y2 ? y1 : y2);
    const mnZ = z0 < z1 ? (z0 < z2 ? z0 : z2) : (z1 < z2 ? z1 : z2);
    const mxX = x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2);
    const mxY = y0 > y1 ? (y0 > y2 ? y0 : y2) : (y1 > y2 ? y1 : y2);
    const mxZ = z0 > z1 ? (z0 > z2 ? z0 : z2) : (z1 > z2 ? z1 : z2);
    triMin[ti] = mnX; triMin[ti + 1] = mnY; triMin[ti + 2] = mnZ;
    triMax[ti] = mxX; triMax[ti + 1] = mxY; triMax[ti + 2] = mxZ;
    triCent[ti] = (mnX + mxX) * 0.5;
    triCent[ti + 1] = (mnY + mxY) * 0.5;
    triCent[ti + 2] = (mnZ + mxZ) * 0.5;
  }

  // Reusable per-build SAH bin scratch (zero heap allocations during recursion).
  const binCount = new Int32Array(SAH_BINS);
  const binMinX = new Float32Array(SAH_BINS);
  const binMinY = new Float32Array(SAH_BINS);
  const binMinZ = new Float32Array(SAH_BINS);
  const binMaxX = new Float32Array(SAH_BINS);
  const binMaxY = new Float32Array(SAH_BINS);
  const binMaxZ = new Float32Array(SAH_BINS);
  const leftArea = new Float32Array(SAH_BINS - 1);
  const leftCount = new Int32Array(SAH_BINS - 1);

  let nodeCount = 0;

  function build(start, count) {
    const node = nodeCount++;
    const at = node * 3;
    let mnX = Infinity, mnY = Infinity, mnZ = Infinity;
    let mxX = -Infinity, mxY = -Infinity, mxZ = -Infinity;
    let cMnX = Infinity, cMnY = Infinity, cMnZ = Infinity;
    let cMxX = -Infinity, cMxY = -Infinity, cMxZ = -Infinity;

    const end = start + count;
    for (let i = start; i < end; i++) {
      const ti = triOrder[i] * 3;
      const a = triMin[ti], b = triMin[ti + 1], c = triMin[ti + 2];
      const d = triMax[ti], e = triMax[ti + 1], f = triMax[ti + 2];
      if (a < mnX) mnX = a; if (b < mnY) mnY = b; if (c < mnZ) mnZ = c;
      if (d > mxX) mxX = d; if (e > mxY) mxY = e; if (f > mxZ) mxZ = f;
      const cx = triCent[ti], cy = triCent[ti + 1], cz = triCent[ti + 2];
      if (cx < cMnX) cMnX = cx; if (cy < cMnY) cMnY = cy; if (cz < cMnZ) cMnZ = cz;
      if (cx > cMxX) cMxX = cx; if (cy > cMxY) cMxY = cy; if (cz > cMxZ) cMxZ = cz;
    }
    bvhMin[at] = mnX; bvhMin[at + 1] = mnY; bvhMin[at + 2] = mnZ;
    bvhMax[at] = mxX; bvhMax[at + 1] = mxY; bvhMax[at + 2] = mxZ;

    if (count <= 2) {
      bvhLeft[node] = -(start + 1);
      bvhRight[node] = count;
      return node;
    }

    const ex = mxX - mnX, ey = mxY - mnY, ez = mxZ - mnZ;
    const parentHalfArea = ex * ey + ey * ez + ez * ex;
    const leafCost = parentHalfArea * count;

    let bestAxis = -1;
    let bestSplit = 0;
    let bestCost = Infinity;

    for (let axis = 0; axis < 3; axis++) {
      const cMin = axis === 0 ? cMnX : axis === 1 ? cMnY : cMnZ;
      const cMax = axis === 0 ? cMxX : axis === 1 ? cMxY : cMxZ;
      const cExtent = cMax - cMin;
      if (cExtent <= 1e-7) continue;

      binCount.fill(0);
      binMinX.fill(Infinity); binMinY.fill(Infinity); binMinZ.fill(Infinity);
      binMaxX.fill(-Infinity); binMaxY.fill(-Infinity); binMaxZ.fill(-Infinity);

      const scale = SAH_BINS / cExtent;
      for (let i = start; i < end; i++) {
        const ti = triOrder[i] * 3;
        let bIdx = ((triCent[ti + axis] - cMin) * scale) | 0;
        if (bIdx >= SAH_BINS) bIdx = SAH_BINS - 1;
        else if (bIdx < 0) bIdx = 0;
        binCount[bIdx]++;
        const a = triMin[ti], b = triMin[ti + 1], c = triMin[ti + 2];
        const d = triMax[ti], e = triMax[ti + 1], f = triMax[ti + 2];
        if (a < binMinX[bIdx]) binMinX[bIdx] = a;
        if (b < binMinY[bIdx]) binMinY[bIdx] = b;
        if (c < binMinZ[bIdx]) binMinZ[bIdx] = c;
        if (d > binMaxX[bIdx]) binMaxX[bIdx] = d;
        if (e > binMaxY[bIdx]) binMaxY[bIdx] = e;
        if (f > binMaxZ[bIdx]) binMaxZ[bIdx] = f;
      }

      // Left-to-right prefix areas & counts.
      let lMnX = Infinity, lMnY = Infinity, lMnZ = Infinity;
      let lMxX = -Infinity, lMxY = -Infinity, lMxZ = -Infinity;
      let lCnt = 0;
      for (let b = 0; b < SAH_BINS - 1; b++) {
        if (binCount[b] > 0) {
          lCnt += binCount[b];
          if (binMinX[b] < lMnX) lMnX = binMinX[b];
          if (binMinY[b] < lMnY) lMnY = binMinY[b];
          if (binMinZ[b] < lMnZ) lMnZ = binMinZ[b];
          if (binMaxX[b] > lMxX) lMxX = binMaxX[b];
          if (binMaxY[b] > lMxY) lMxY = binMaxY[b];
          if (binMaxZ[b] > lMxZ) lMxZ = binMaxZ[b];
        }
        leftCount[b] = lCnt;
        if (lCnt > 0) {
          const lx = lMxX - lMnX, ly = lMxY - lMnY, lz = lMxZ - lMnZ;
          leftArea[b] = lx * ly + ly * lz + lz * lx;
        } else {
          leftArea[b] = 0;
        }
      }

      // Right-to-left suffix sweep & SAH evaluation (C_trav = 0.25 * parentArea + C_isect = 1.0).
      let rMnX = Infinity, rMnY = Infinity, rMnZ = Infinity;
      let rMxX = -Infinity, rMxY = -Infinity, rMxZ = -Infinity;
      let rCnt = 0;
      const binWidth = cExtent / SAH_BINS;
      for (let b = SAH_BINS - 1; b >= 1; b--) {
        if (binCount[b] > 0) {
          rCnt += binCount[b];
          if (binMinX[b] < rMnX) rMnX = binMinX[b];
          if (binMinY[b] < rMnY) rMnY = binMinY[b];
          if (binMinZ[b] < rMnZ) rMnZ = binMinZ[b];
          if (binMaxX[b] > rMxX) rMxX = binMaxX[b];
          if (binMaxY[b] > rMxY) rMxY = binMaxY[b];
          if (binMaxZ[b] > rMxZ) rMxZ = binMaxZ[b];
        }
        const lC = leftCount[b - 1];
        if (lC > 0 && rCnt > 0) {
          const rx = rMxX - rMnX, ry = rMxY - rMnY, rz = rMxZ - rMnZ;
          const rArea = rx * ry + ry * rz + rz * rx;
          const cost = 0.25 * parentHalfArea + lC * leftArea[b - 1] + rCnt * rArea;
          if (cost < bestCost) {
            bestCost = cost;
            bestAxis = axis;
            bestSplit = cMin + b * binWidth;
          }
        }
      }
    }

    // Terminate early into a small leaf when SAH says splitting doesn't help (keeping leaves <= 8 tris).
    if (bestAxis < 0 || (count <= 8 && bestCost >= leafCost)) {
      if (count <= 8) {
        bvhLeft[node] = -(start + 1);
        bvhRight[node] = count;
        return node;
      }
      // Large degenerate pile of coincident centroids: split evenly in half.
      const middle = start + (count >> 1);
      bvhLeft[node] = build(start, middle - start);
      bvhRight[node] = build(middle, end - middle);
      return node;
    }

    let i = start;
    let j = end - 1;
    while (i <= j) {
      if (triCent[triOrder[i] * 3 + bestAxis] < bestSplit) i++;
      else {
        const swapped = triOrder[i];
        triOrder[i] = triOrder[j];
        triOrder[j] = swapped;
        j--;
      }
    }
    const middle = i > start && i < end ? i : start + (count >> 1);
    bvhLeft[node] = build(start, middle - start);
    bvhRight[node] = build(middle, end - middle);
    return node;
  }

  build(0, triCount);
  if (!STACK_POOL.length) STACK_POOL.push({ nodes: new Int32Array(64), dists: new Float64Array(64) });
  return {
    positions: points,
    indices: corners,
    triCount,
    nodeCount,
    triOrder,
    bvhMin: bvhMin.subarray(0, nodeCount * 3),
    bvhMax: bvhMax.subarray(0, nodeCount * 3),
    bvhLeft: bvhLeft.subarray(0, nodeCount),
    bvhRight: bvhRight.subarray(0, nodeCount),
  };
}

/**
 * Reentrant traversal visiting leaves whose box passes `test(node) >= 0` (nearer first) until `onLeaf` returns false.
 * Optional `getLimit` allows pop-pruning when caller tightens the max distance during traversal.
 */
export function walkBVH(bvh, test, onLeaf, getLimit = null) {
  if (!bvh?.triCount) return;
  const { bvhLeft: left, bvhRight: right } = bvh;
  const st = rentStacks();
  try {
    let top = 0;
    const rootAt = test(0);
    if (rootAt >= 0) {
      st.nodes[0] = 0;
      st.dists[0] = rootAt;
      top = 1;
    }
    while (top > 0) {
      top--;
      const node = st.nodes[top];
      if (getLimit && st.dists[top] >= getLimit()) continue;
      const near = left[node];
      if (near < 0) {
        if (onLeaf(-near - 1, -near - 1 + right[node]) === false) return;
      } else {
        const far = right[node];
        const nearAt = test(near);
        const farAt = test(far);
        ensureStackCap(st, top + 2);
        if (nearAt >= 0 && farAt >= 0) {
          if (nearAt < farAt) {
            st.nodes[top] = far; st.dists[top++] = farAt;
            st.nodes[top] = near; st.dists[top++] = nearAt;
          } else {
            st.nodes[top] = near; st.dists[top++] = nearAt;
            st.nodes[top] = far; st.dists[top++] = farAt;
          }
        } else if (nearAt >= 0) {
          st.nodes[top] = near; st.dists[top++] = nearAt;
        } else if (farAt >= 0) {
          st.nodes[top] = far; st.dists[top++] = farAt;
        }
      }
    }
  } finally {
    releaseStacks(st);
  }
}

/**
 * Zero-closure, reentrant BVH ray/capsule cast with immediate `farAt >= nearest` pop-pruning
 * and tight local-frame capsule AABB padding (fixes horizontal capsule-length bloat!).
 */
export function castBVH(bvh, atX, atY, atZ, axes, axesAt, ox, oy, oz, dx, dy, dz, length, radius, maxT, onHit, stats = null) {
  if (!bvh?.triCount) return;
  const isRay = radius === 0 && length === 0;
  if (axes) {
    toLocal(axes, axesAt, ox - atX, oy - atY, oz - atZ, VEC_A);
    toLocal(axes, axesAt, dx, dy, dz, VEC_B);
    setRay(VEC_A[0], VEC_A[1], VEC_A[2], VEC_B[0], VEC_B[1], VEC_B[2]);
  } else {
    setRay(ox - atX, oy - atY, oz - atZ, dx, dy, dz);
  }

  // Exact local-frame Minkowski AABB expansion for upright world capsule segment (0, length, 0):
  // world +Y in local space is (axes[at+1], axes[at+4], axes[at+7]), or (0, 1, 0) when unrotated.
  let negX = 0, posX = 0, negY = 0, posY = 0, negZ = 0, posZ = 0;
  if (!isRay) {
    const padR = radius + 0.01;
    const ux = axes ? axes[axesAt + 1] * length : 0;
    const uy = axes ? axes[axesAt + 4] * length : length;
    const uz = axes ? axes[axesAt + 7] * length : 0;
    negX = (ux > 0 ? ux : 0) + padR;
    posX = (ux < 0 ? -ux : 0) + padR;
    negY = (uy > 0 ? uy : 0) + padR;
    posY = (uy < 0 ? -uy : 0) + padR;
    negZ = (uz > 0 ? uz : 0) + padR;
    posZ = (uz < 0 ? -uz : 0) + padR;
  }

  const { positions: points, indices: corners, bvhMin: boxMin, bvhMax: boxMax, bvhLeft: left, bvhRight: right, triOrder: order } = bvh;
  let nearest = maxT;
  let hit = false;
  let triTests = 0;
  let nodeTests = 0;

  const st = rentStacks();
  try {
    let top = 0;
    const rootT = isRay
      ? rayBox(boxMin[0], boxMin[1], boxMin[2], boxMax[0], boxMax[1], boxMax[2], nearest)
      : rayBox(boxMin[0] - negX, boxMin[1] - negY, boxMin[2] - negZ, boxMax[0] + posX, boxMax[1] + posY, boxMax[2] + posZ, nearest);
    nodeTests++;
    if (rootT >= 0 && rootT < nearest) {
      st.nodes[0] = 0;
      st.dists[0] = rootT;
      top = 1;
    }

    while (top > 0) {
      top--;
      // Immediate pop-pruning: skip subtrees farther than the best hit found so far!
      if (st.dists[top] >= nearest) continue;
      const node = st.nodes[top];
      const l = left[node];
      if (l < 0) {
        const start = -l - 1;
        const end = start + right[node];
        if (isRay) {
          for (let k = start; k < end; k++) {
            triTests++;
            loadTriangle(points, corners, order[k] * 3, 0, 0, 0, null, 0);
            if (rayTriangle(nearest) && HIT[0] < nearest) {
              nearest = HIT[0];
              KEPT.set(HIT);
              hit = true;
            }
          }
        } else {
          for (let k = start; k < end; k++) {
            triTests++;
            loadTriangle(points, corners, order[k] * 3, atX, atY, atZ, axes, axesAt);
            if (sweepCapsuleTriangle(ox, oy, oz, dx, dy, dz, radius, length, nearest) && HIT[0] < nearest) {
              nearest = HIT[0];
              onHit();
            }
          }
        }
      } else {
        const r = right[node];
        const lAt = l * 3;
        const rAt = r * 3;
        nodeTests += 2;
        const lT = isRay
          ? rayBox(boxMin[lAt], boxMin[lAt + 1], boxMin[lAt + 2], boxMax[lAt], boxMax[lAt + 1], boxMax[lAt + 2], nearest)
          : rayBox(
              boxMin[lAt] - negX, boxMin[lAt + 1] - negY, boxMin[lAt + 2] - negZ,
              boxMax[lAt] + posX, boxMax[lAt + 1] + posY, boxMax[lAt + 2] + posZ,
              nearest,
            );
        const rT = isRay
          ? rayBox(boxMin[rAt], boxMin[rAt + 1], boxMin[rAt + 2], boxMax[rAt], boxMax[rAt + 1], boxMax[rAt + 2], nearest)
          : rayBox(
              boxMin[rAt] - negX, boxMin[rAt + 1] - negY, boxMin[rAt + 2] - negZ,
              boxMax[rAt] + posX, boxMax[rAt + 1] + posY, boxMax[rAt + 2] + posZ,
              nearest,
            );
        const lOk = lT >= 0 && lT < nearest;
        const rOk = rT >= 0 && rT < nearest;
        if (lOk || rOk) {
          ensureStackCap(st, top + 2);
          if (lOk && rOk) {
            if (lT < rT) {
              st.nodes[top] = r; st.dists[top++] = rT;
              st.nodes[top] = l; st.dists[top++] = lT;
            } else {
              st.nodes[top] = l; st.dists[top++] = lT;
              st.nodes[top] = r; st.dists[top++] = rT;
            }
          } else if (lOk) {
            st.nodes[top] = l; st.dists[top++] = lT;
          } else {
            st.nodes[top] = r; st.dists[top++] = rT;
          }
        }
      }
    }
  } finally {
    releaseStacks(st);
  }

  if (stats) {
    stats.triTests = (stats.triTests ?? 0) + triTests;
    stats.nodeTests = (stats.nodeTests ?? 0) + nodeTests;
  }
  if (isRay && hit) {
    setHit(nearest, ox + dx * nearest, oy + dy * nearest, oz + dz * nearest, KEPT[4], KEPT[5], KEPT[6], axes, axesAt);
    onHit();
  }
}

/**
 * Best-first closest-point query on a `TrimeshBVH` or raw `MeshData` (`{ positions, indices }`).
 * Pass an optional reusable `out` object (e.g. `{ point: new Float32Array(3), normal: new Float32Array(3) }`)
 * to run with zero heap allocations in hot simulation loops.
 * Returns `{ point, normal, distance, triIndex, barycentric }` (or `out` / `null` for an empty mesh).
 */
// Dedicated module-level scratch stack for non-reentrant closestPoint() hot path (0 heap allocs).
const CP_STACK = { nodes: new Int32Array(64), dists: new Float64Array(64) };
let cpInUse = false;

export function closestPoint(meshOrBvh, point, out = null) {
  if (!meshOrBvh || typeof meshOrBvh !== 'object') {
    throw new TypeError('closestPoint(): expected a TrimeshBVH or MeshData object.');
  }
  checkVector(point, 'closestPoint()', 'point');
  let bvh = meshOrBvh;
  if (!bvh.bvhMin) {
    let cached = MESH_BVH_CACHE.get(meshOrBvh);
    if (!cached) {
      cached = buildTrimeshBVH(meshOrBvh.positions, meshOrBvh.indices ?? null);
      MESH_BVH_CACHE.set(meshOrBvh, cached);
      recordBvhSig(cached, meshOrBvh.positions, meshOrBvh.indices ?? null);
    } else if (isBvhStale(cached, meshOrBvh)) {
      cached = refitTrimeshBVH(meshOrBvh);
    }
    bvh = cached;
  }
  if (!bvh.triCount) return null;

  const px = point[0], py = point[1], pz = point[2];
  TRI_Q[0] = px; TRI_Q[1] = py; TRI_Q[2] = pz;
  const { positions: points, indices: corners, bvhMin: boxMin, bvhMax: boxMax, bvhLeft: left, bvhRight: right, triOrder: order } = bvh;

  let bestDistSq = Infinity;
  let bestTri = -1;
  let bestPx = 0, bestPy = 0, bestPz = 0;
  let bestW = 1, bestU = 0, bestV = 0;

  const useFast = !cpInUse;
  const st = useFast ? CP_STACK : rentStacks();
  if (useFast) cpInUse = true;
  try {
    const rdx = px < boxMin[0] ? boxMin[0] - px : px > boxMax[0] ? px - boxMax[0] : 0;
    const rdy = py < boxMin[1] ? boxMin[1] - py : py > boxMax[1] ? py - boxMax[1] : 0;
    const rdz = pz < boxMin[2] ? boxMin[2] - pz : pz > boxMax[2] ? pz - boxMax[2] : 0;
    st.nodes[0] = 0;
    st.dists[0] = rdx * rdx + rdy * rdy + rdz * rdz;
    let top = 1;
    while (top > 0) {
      top--;
      if (st.dists[top] >= bestDistSq) continue;
      const node = st.nodes[top];
      const l = left[node];
      if (l < 0) {
        const start = -l - 1;
        const end = start + right[node];
        for (let k = start; k < end; k++) {
          const triIdx = order[k];
          const ti = triIdx * 3;
          closestOnTriangleIndexed(points, corners[ti] * 3, corners[ti + 1] * 3, corners[ti + 2] * 3);
          const dSq = TRI_Q[3];
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestTri = triIdx;
            bestPx = TRI_POINT[0]; bestPy = TRI_POINT[1]; bestPz = TRI_POINT[2];
            bestW = TRI_BARY[0]; bestU = TRI_BARY[1]; bestV = TRI_BARY[2];
            if (bestDistSq === 0) break;
          }
        }
        if (bestDistSq === 0) break;
      } else {
        const r = right[node];
        const la = l * 3, ra = r * 3;
        const ldx = px < boxMin[la] ? boxMin[la] - px : px > boxMax[la] ? px - boxMax[la] : 0;
        const ldy = py < boxMin[la + 1] ? boxMin[la + 1] - py : py > boxMax[la + 1] ? py - boxMax[la + 1] : 0;
        const ldz = pz < boxMin[la + 2] ? boxMin[la + 2] - pz : pz > boxMax[la + 2] ? pz - boxMax[la + 2] : 0;
        const lD = ldx * ldx + ldy * ldy + ldz * ldz;
        const rdx2 = px < boxMin[ra] ? boxMin[ra] - px : px > boxMax[ra] ? px - boxMax[ra] : 0;
        const rdy2 = py < boxMin[ra + 1] ? boxMin[ra + 1] - py : py > boxMax[ra + 1] ? py - boxMax[ra + 1] : 0;
        const rdz2 = pz < boxMin[ra + 2] ? boxMin[ra + 2] - pz : pz > boxMax[ra + 2] ? pz - boxMax[ra + 2] : 0;
        const rD = rdx2 * rdx2 + rdy2 * rdy2 + rdz2 * rdz2;
        const lOk = lD < bestDistSq;
        const rOk = rD < bestDistSq;
        if (lOk || rOk) {
          ensureStackCap(st, top + 2);
          if (lOk && rOk) {
            if (lD < rD) {
              st.nodes[top] = r; st.dists[top++] = rD;
              st.nodes[top] = l; st.dists[top++] = lD;
            } else {
              st.nodes[top] = l; st.dists[top++] = lD;
              st.nodes[top] = r; st.dists[top++] = rD;
            }
          } else if (lOk) {
            st.nodes[top] = l; st.dists[top++] = lD;
          } else {
            st.nodes[top] = r; st.dists[top++] = rD;
          }
        }
      }
    }
  } finally {
    if (useFast) cpInUse = false;
    else releaseStacks(st);
  }

  if (bestTri < 0) return null;
  const ti = bestTri * 3;
  const i0 = corners[ti] * 3, i1 = corners[ti + 1] * 3, i2 = corners[ti + 2] * 3;
  const e1x = points[i1] - points[i0], e1y = points[i1 + 1] - points[i0 + 1], e1z = points[i1 + 2] - points[i0 + 2];
  const e2x = points[i2] - points[i0], e2y = points[i2 + 1] - points[i0 + 1], e2z = points[i2 + 2] - points[i0 + 2];
  const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
  const nLen = sqrt(nx * nx + ny * ny + nz * nz);
  const ux = nLen > 1e-12 ? nx / nLen : 0;
  const uy = nLen > 1e-12 ? ny / nLen : 1;
  const uz = nLen > 1e-12 ? nz / nLen : 0;
  const dist = sqrt(bestDistSq);

  // Exact Baerentzen-Aanaes (2005) angle-weighted vertex/edge pseudo-normal for unambiguous signed distance sign.
  let pnx = ux, pny = uy, pnz = uz;
  const BARY_EPS = 1e-5;
  const onVert = bestW >= 1 - BARY_EPS ? 0 : bestU >= 1 - BARY_EPS ? 1 : bestV >= 1 - BARY_EPS ? 2 : -1;
  const onEdge = onVert < 0 ? (bestV <= BARY_EPS ? 0 : bestW <= BARY_EPS ? 1 : bestU <= BARY_EPS ? 2 : -1) : -1;
  if (onVert >= 0 || onEdge >= 0) {
    const pn = buildOrRefreshPseudo(bvh);
    if (onVert >= 0) {
      const vo = pn.gv[corners[ti + onVert]] * 3;
      pnx = pn.vertPseudo[vo]; pny = pn.vertPseudo[vo + 1]; pnz = pn.vertPseudo[vo + 2];
    } else {
      const eo = bestTri * 9 + onEdge * 3;
      pnx = pn.edgePseudo[eo]; pny = pn.edgePseudo[eo + 1]; pnz = pn.edgePseudo[eo + 2];
    }
  }

  if (out) {
    const op = out.point || (out.point = new Float32Array(3));
    op[0] = bestPx; op[1] = bestPy; op[2] = bestPz;
    const on = out.normal || (out.normal = new Float32Array(3));
    on[0] = ux; on[1] = uy; on[2] = uz;
    const opn = out.pseudoNormal || (out.pseudoNormal = new Float32Array(3));
    opn[0] = pnx; opn[1] = pny; opn[2] = pnz;
    out.dist = dist;
    out.distance = dist;
    out.triIndex = bestTri;
    out.u = bestU;
    out.v = bestV;
    if (out.barycentric) {
      out.barycentric[0] = bestW;
      out.barycentric[1] = bestU;
      out.barycentric[2] = bestV;
    }
    return out;
  }

  return {
    point: [bestPx, bestPy, bestPz],
    normal: [ux, uy, uz],
    pseudoNormal: [pnx, pny, pnz],
    distance: dist,
    triIndex: bestTri,
    barycentric: [bestW, bestU, bestV],
  };
}

/** `target` is a world, a terrain collider or a tree of triangles. */
function castOn(target, origin, direction, radius, maxDist, options) {
  if (!target) return noHit();
  if (radius > 0 ? target.sphereCast : target.raycast)
    return radius > 0
      ? target.sphereCast(origin, direction, radius, maxDist, options)
      : target.raycast(origin, direction, maxDist, options);
  if (target.bvhMin && target.positions) return castOne((...where) => castBVH(target, ...where), origin, direction, radius, maxDist);
  throw new TypeError('Expected a SpatialWorld, PhysicsWorld, or TrimeshBVH.');
}

export const raycast = (target, origin, dir, maxDist = 1000, opts = {}) => castOn(target, origin, dir, 0, maxDist, opts);

export const sphereCast = (target, origin, dir, radius, maxDist = 1000, opts = {}) =>
  castOn(target, origin, dir, max(1e-4, checkNumber(radius, 'sphereCast()', 'radius', 0)), maxDist, opts);
