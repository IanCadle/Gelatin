// @gelatin/engine/geom/derivatives — Angle-weighted smooth normals, CSR cotangent-weighted
// curvature & cavity AO (Meyer et al. 2003), principal curvature, mesh merging, and baking.

import { clamp, computeBounds, warnOnce } from '../core/index.mjs';
import { validateOpts, weldVertices } from './util.mjs';

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

let wasmSurfaceDerivativesRunner = null;

/** Internal hook registered by `@gelatin/engine/wasm` when `meshlet.wasm` loads (zero base-bundle overhead). */
export function registerSurfaceDerivativesWasm(fn) {
  wasmSurfaceDerivativesRunner = typeof fn === 'function' ? fn : null;
}

function isMeshDataObject(v) {
  return v != null && typeof v === 'object' && !Array.isArray(v) && !ArrayBuffer.isView(v) && v.positions != null;
}

function sequentialIndices(vCount) {
  const out = new Uint32Array(vCount);
  for (let i = 0; i < vCount; i++) out[i] = i;
  return out;
}

const NORMALS_OPTS = new Set(['weighting', 'creaseAngleDeg', 'split']);

function triUnitAndWeights(P, i0, i1, i2, useArea) {
  const ax = P[i0], ay = P[i0 + 1], az = P[i0 + 2];
  const e1x = P[i1] - ax, e1y = P[i1 + 1] - ay, e1z = P[i1 + 2] - az;
  const e2x = P[i2] - ax, e2y = P[i2 + 1] - ay, e2z = P[i2 + 2] - az;
  const nx = e1y * e2z - e1z * e2y;
  const ny = e1z * e2x - e1x * e2z;
  const nz = e1x * e2y - e1y * e2x;
  const fLen = Math.hypot(nx, ny, nz);
  if (!(fLen > 0)) return null;
  const invF = 1 / fLen;
  const ux = nx * invF, uy = ny * invF, uz = nz * invF;
  if (useArea) return [ux, uy, uz, fLen, fLen, fLen];
  const e3x = P[i2] - P[i1], e3y = P[i2 + 1] - P[i1 + 1], e3z = P[i2 + 2] - P[i1 + 2];
  const l1 = Math.hypot(e1x, e1y, e1z), l2 = Math.hypot(e2x, e2y, e2z), l3 = Math.hypot(e3x, e3y, e3z);
  if (!(l1 > 0 && l2 > 0 && l3 > 0)) return null;
  const w0 = Math.acos(clamp((e1x * e2x + e1y * e2y + e1z * e2z) / (l1 * l2), -1, 1));
  const w1 = Math.acos(clamp(-(e1x * e3x + e1y * e3y + e1z * e3z) / (l1 * l3), -1, 1));
  return [ux, uy, uz, w0, w1, Math.max(0, Math.PI - w0 - w1)];
}

/**
 * Compute smooth angle-weighted (Thürmer–Wüthrich 1998) unit vertex normals for an indexed triangle mesh.
 * Assumes CCW front winding. Pass `{ weighting: 'area' }` for area-weighted normals, or
 * `{ creaseAngleDeg }` for crease-aware normals (add `{ split: true }` to split vertices at hard creases).
 * @param {Float32Array | number[]} positions
 * @param {Uint32Array | number[]} indices
 * @param {{ weighting?: 'angle' | 'area', creaseAngleDeg?: number, split?: boolean }} [opts]
 * @returns {Float32Array | { positions: Float32Array, normals: Float32Array, indices: Uint32Array, vertexMap: Uint32Array }}
 */
export function computeNormals(positionsOrMesh, indicesOrOpts, maybeOpts) {
  const isMesh = isMeshDataObject(positionsOrMesh);
  const meshObj = isMesh ? positionsOrMesh : null;
  const positions = isMesh ? meshObj.positions : positionsOrMesh;
  const vCount = (positions.length / 3) | 0;
  const indices = isMesh ? (meshObj.indices ?? sequentialIndices(vCount)) : indicesOrOpts;
  const opts = isMesh ? indicesOrOpts : maybeOpts;
  if (opts !== undefined && opts !== null) {
    validateOpts('computeNormals', opts, NORMALS_OPTS, { weighting: ['angle', 'area'] });
  }
  const useArea = opts?.weighting === 'area';
  const creaseDeg = opts?.creaseAngleDeg;

  if (creaseDeg == null) {
    const accum = new Float64Array(vCount * 3);
    for (let i = 0; i < indices.length; i += 3) {
      const i0 = indices[i] * 3, i1 = indices[i + 1] * 3, i2 = indices[i + 2] * 3;
      const r = triUnitAndWeights(positions, i0, i1, i2, useArea);
      if (!r) continue;
      const [ux, uy, uz, w0, w1, w2] = r;
      accum[i0] += ux * w0; accum[i0 + 1] += uy * w0; accum[i0 + 2] += uz * w0;
      accum[i1] += ux * w1; accum[i1 + 1] += uy * w1; accum[i1 + 2] += uz * w1;
      accum[i2] += ux * w2; accum[i2 + 1] += uy * w2; accum[i2 + 2] += uz * w2;
    }
    const normals = new Float32Array(vCount * 3);
    for (let v = 0; v < vCount; v++) {
      const o = v * 3;
      const nx = accum[o], ny = accum[o + 1], nz = accum[o + 2];
      const len = Math.hypot(nx, ny, nz);
      if (len > 0) {
        const inv = 1 / len;
        normals[o] = nx * inv; normals[o + 1] = ny * inv; normals[o + 2] = nz * inv;
      } else {
        normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0;
      }
    }
    if (meshObj && !Object.isFrozen(meshObj)) meshObj.normals = normals;
    return normals;
  }

  // Crease-aware path: spatially weld to smooth across seams while keeping hard creases crisp
  const cosCrease = Math.cos((clamp(creaseDeg, 0, 180) * Math.PI) / 180) - 1e-6;
  const tCount = (indices.length / 3) | 0;
  const triN = new Float64Array(tCount * 3);
  const cornerW = new Float64Array(tCount * 3);
  const { vToWeld, wCount } = weldVertices(positions);
  const wHead = new Int32Array(wCount).fill(-1);
  const cNext = new Int32Array(tCount * 3);

  for (let t = 0; t < tCount; t++) {
    const c0 = t * 3;
    const r = triUnitAndWeights(positions, indices[c0] * 3, indices[c0 + 1] * 3, indices[c0 + 2] * 3, useArea);
    if (!r) continue;
    triN[c0] = r[0]; triN[c0 + 1] = r[1]; triN[c0 + 2] = r[2];
    cornerW[c0] = r[3]; cornerW[c0 + 1] = r[4]; cornerW[c0 + 2] = r[5];
    for (let k = 0; k < 3; k++) {
      const w = vToWeld[indices[c0 + k]];
      cNext[c0 + k] = wHead[w];
      wHead[w] = c0 + k;
    }
  }

  const smoothAt = (w, ownT) => {
    const onx = triN[ownT * 3], ony = triN[ownT * 3 + 1], onz = triN[ownT * 3 + 2];
    let sx = 0, sy = 0, sz = 0;
    for (let c = wHead[w]; c >= 0; c = cNext[c]) {
      const nt = (c / 3) | 0;
      const d = triN[nt * 3] * onx + triN[nt * 3 + 1] * ony + triN[nt * 3 + 2] * onz;
      if (d >= cosCrease) {
        const wt = cornerW[c];
        sx += triN[nt * 3] * wt;
        sy += triN[nt * 3 + 1] * wt;
        sz += triN[nt * 3 + 2] * wt;
      }
    }
    const l = Math.hypot(sx, sy, sz);
    return l > 0 ? [sx / l, sy / l, sz / l] : [onx || 0, ony || 1, onz || 0];
  };

  if (opts?.split) {
    const outPos = [], outNrm = [], outMap = [];
    const outIdx = new Uint32Array(indices.length);
    const keyMap = new Map();
    for (let c = 0; c < indices.length; c++) {
      const v = indices[c], t = (c / 3) | 0;
      const [nx, ny, nz] = smoothAt(vToWeld[v], t);
      const qx = Math.round(nx * 1e4), qy = Math.round(ny * 1e4), qz = Math.round(nz * 1e4);
      const key = `${v}:${qx},${qy},${qz}`;
      let nv = keyMap.get(key);
      if (nv === undefined) {
        nv = outMap.length;
        keyMap.set(key, nv);
        outPos.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
        outNrm.push(nx, ny, nz);
        outMap.push(v);
      }
      outIdx[c] = nv;
    }
    return {
      positions: new Float32Array(outPos),
      normals: new Float32Array(outNrm),
      indices: outIdx,
      vertexMap: new Uint32Array(outMap),
    };
  }

  // Per-vertex crease normals (returns Float32Array(vCount * 3)): pick dominant incident face per vertex
  const domTri = new Int32Array(vCount).fill(-1);
  const domW = new Float64Array(vCount);
  for (let c = 0; c < indices.length; c++) {
    const v = indices[c];
    if (cornerW[c] > domW[v]) {
      domW[v] = cornerW[c];
      domTri[v] = (c / 3) | 0;
    }
  }
  const normals = new Float32Array(vCount * 3);
  for (let v = 0; v < vCount; v++) {
    const t = domTri[v];
    if (t < 0) {
      normals[v * 3 + 1] = 1;
    } else {
      const [nx, ny, nz] = smoothAt(vToWeld[v], t);
      normals[v * 3] = nx; normals[v * 3 + 1] = ny; normals[v * 3 + 2] = nz;
    }
  }
  if (meshObj && !Object.isFrozen(meshObj)) meshObj.normals = normals;
  return normals;
}

/**
 * Core CSR + Meyer et al. (2003) cotangent Laplace-Beltrami & mixed Voronoi area analyzer.
 */
function analyzeSurface(positions, indices) {
  const { vToWeld, wPos, wCount } = weldVertices(positions);
  const tCount = (indices.length / 3) | 0;
  const maxE = Math.max(1, tCount * 3);

  let eCap = 16;
  while (eCap < maxE * 2) eCap <<= 1;
  const eMask = eCap - 1;
  const eHead = new Int32Array(eCap).fill(-1);
  const eLo = new Int32Array(maxE);
  const eHi = new Int32Array(maxE);
  const eNext = new Int32Array(maxE);
  const eCount = new Uint8Array(maxE);
  const eNx = new Float32Array(maxE);
  const eNy = new Float32Array(maxE);
  const eNz = new Float32Array(maxE);
  const eA = new Int32Array(maxE);
  let numEdges = 0;

  const deg = new Int32Array(wCount);
  const wNorm = new Float64Array(wCount * 3);
  const cotLap = new Float64Array(wCount * 3);
  const aMixed = new Float64Array(wCount);
  const angleSum = new Float64Array(wCount);
  const maxConvexDihedral = new Float32Array(wCount);
  const maxConcaveDihedral = new Float32Array(wCount);

  const addEdge = (a, b, opp, ux, uy, uz) => {
    const lo = a < b ? a : b;
    const hi = a < b ? b : a;
    const eh = (Math.imul(lo, 73856093) ^ Math.imul(hi, 19349663)) & eMask;
    let eid = eHead[eh];
    while (eid >= 0 && (eLo[eid] !== lo || eHi[eid] !== hi)) eid = eNext[eid];
    if (eid < 0) {
      eid = numEdges++;
      eLo[eid] = lo; eHi[eid] = hi;
      eNext[eid] = eHead[eh]; eHead[eh] = eid;
      eCount[eid] = 1;
      eNx[eid] = ux; eNy[eid] = uy; eNz[eid] = uz; eA[eid] = a;
      deg[lo]++; deg[hi]++;
    } else {
      if (eCount[eid] < 255) eCount[eid]++;
      const pnx = eNx[eid], pny = eNy[eid], pnz = eNz[eid];
      const angle = Math.acos(clamp(pnx * ux + pny * uy + pnz * uz, -1, 1));
      if (angle > 1e-4) {
        const pa = eA[eid] * 3, po = opp * 3;
        const side = (wPos[po] - wPos[pa]) * pnx + (wPos[po + 1] - wPos[pa + 1]) * pny + (wPos[po + 2] - wPos[pa + 2]) * pnz;
        if (side <= 0) {
          if (angle > maxConvexDihedral[a]) maxConvexDihedral[a] = angle;
          if (angle > maxConvexDihedral[b]) maxConvexDihedral[b] = angle;
        } else {
          if (angle > maxConcaveDihedral[a]) maxConcaveDihedral[a] = angle;
          if (angle > maxConcaveDihedral[b]) maxConcaveDihedral[b] = angle;
        }
      }
    }
  };

  for (let i = 0; i < indices.length; i += 3) {
    const w0 = vToWeld[indices[i]], w1 = vToWeld[indices[i + 1]], w2 = vToWeld[indices[i + 2]];
    if (w0 === w1 || w1 === w2 || w2 === w0) continue;

    const p0 = w0 * 3, p1 = w1 * 3, p2 = w2 * 3;
    const ax = wPos[p0], ay = wPos[p0 + 1], az = wPos[p0 + 2];
    const bx = wPos[p1], by = wPos[p1 + 1], bz = wPos[p1 + 2];
    const cx = wPos[p2], cy = wPos[p2 + 1], cz = wPos[p2 + 2];

    const e01x = bx - ax, e01y = by - ay, e01z = bz - az;
    const e02x = cx - ax, e02y = cy - ay, e02z = cz - az;
    const fnx = e01y * e02z - e01z * e02y;
    const fny = e01z * e02x - e01x * e02z;
    const fnz = e01x * e02y - e01y * e02x;
    const twoA = Math.hypot(fnx, fny, fnz);
    if (!(twoA > 1e-20)) continue;

    const invTwoA = 1 / twoA;
    const ux = fnx * invTwoA, uy = fny * invTwoA, uz = fnz * invTwoA;
    const e12x = cx - bx, e12y = cy - by, e12z = cz - bz;
    const l01sq = e01x * e01x + e01y * e01y + e01z * e01z;
    const l02sq = e02x * e02x + e02y * e02y + e02z * e02z;
    const l12sq = e12x * e12x + e12y * e12y + e12z * e12z;
    const l01 = Math.sqrt(l01sq), l02 = Math.sqrt(l02sq), l12 = Math.sqrt(l12sq);

    const dot0 = e01x * e02x + e01y * e02y + e01z * e02z;
    const dot1 = -(e01x * e12x + e01y * e12y + e01z * e12z);
    const dot2 = e02x * e12x + e02y * e12y + e02z * e12z;

    const ang0 = Math.acos(clamp(dot0 / (l01 * l02), -1, 1));
    const ang1 = Math.acos(clamp(dot1 / (l01 * l12), -1, 1));
    const ang2 = Math.max(0, Math.PI - ang0 - ang1);

    angleSum[w0] += ang0; angleSum[w1] += ang1; angleSum[w2] += ang2;
    wNorm[p0] += ux * ang0; wNorm[p0 + 1] += uy * ang0; wNorm[p0 + 2] += uz * ang0;
    wNorm[p1] += ux * ang1; wNorm[p1 + 1] += uy * ang1; wNorm[p1 + 2] += uz * ang1;
    wNorm[p2] += ux * ang2; wNorm[p2 + 1] += uy * ang2; wNorm[p2 + 2] += uz * ang2;

    // Meyer et al. (2003) cotangent weights & mixed Voronoi area
    const cot0 = clamp(dot0 * invTwoA, -1e4, 1e4);
    const cot1 = clamp(dot1 * invTwoA, -1e4, 1e4);
    const cot2 = clamp(dot2 * invTwoA, -1e4, 1e4);

    if (dot0 >= 0 && dot1 >= 0 && dot2 >= 0) {
      aMixed[w0] += 0.125 * (l01sq * cot2 + l02sq * cot1);
      aMixed[w1] += 0.125 * (l12sq * cot0 + l01sq * cot2);
      aMixed[w2] += 0.125 * (l02sq * cot1 + l12sq * cot0);
    } else {
      const area = twoA * 0.5;
      if (dot0 < 0) { aMixed[w0] += area * 0.5; aMixed[w1] += area * 0.25; aMixed[w2] += area * 0.25; }
      else if (dot1 < 0) { aMixed[w1] += area * 0.5; aMixed[w0] += area * 0.25; aMixed[w2] += area * 0.25; }
      else { aMixed[w2] += area * 0.5; aMixed[w0] += area * 0.25; aMixed[w1] += area * 0.25; }
    }

    // Cotangent Laplacian: sum cot(opp) * (p_i - p_j)
    cotLap[p1] -= cot0 * e12x; cotLap[p1 + 1] -= cot0 * e12y; cotLap[p1 + 2] -= cot0 * e12z;
    cotLap[p2] += cot0 * e12x; cotLap[p2 + 1] += cot0 * e12y; cotLap[p2 + 2] += cot0 * e12z;
    cotLap[p0] -= cot1 * e02x; cotLap[p0 + 1] -= cot1 * e02y; cotLap[p0 + 2] -= cot1 * e02z;
    cotLap[p2] += cot1 * e02x; cotLap[p2 + 1] += cot1 * e02y; cotLap[p2 + 2] += cot1 * e02z;
    cotLap[p0] -= cot2 * e01x; cotLap[p0 + 1] -= cot2 * e01y; cotLap[p0 + 2] -= cot2 * e01z;
    cotLap[p1] += cot2 * e01x; cotLap[p1 + 1] += cot2 * e01y; cotLap[p1 + 2] += cot2 * e01z;

    addEdge(w0, w1, w2, ux, uy, uz);
    addEdge(w1, w2, w0, ux, uy, uz);
    addEdge(w2, w0, w1, ux, uy, uz);
  }

  // Build deduplicated CSR 1-ring adjacency & boundary flags
  const rowPtr = new Int32Array(wCount + 1);
  for (let w = 0; w < wCount; w++) rowPtr[w + 1] = rowPtr[w] + deg[w];
  const colIdx = new Int32Array(rowPtr[wCount]);
  const cursor = rowPtr.subarray(0, wCount).slice();
  const isBoundary = new Uint8Array(wCount);
  for (let eid = 0; eid < numEdges; eid++) {
    const lo = eLo[eid], hi = eHi[eid];
    colIdx[cursor[lo]++] = hi;
    colIdx[cursor[hi]++] = lo;
    if (eCount[eid] === 1) { isBoundary[lo] = 1; isBoundary[hi] = 1; }
  }

  // Normalize welded normals and evaluate discrete Mean (H) & Gaussian (K) curvature
  const meanCurv = new Float64Array(wCount);
  const gaussCurv = new Float64Array(wCount);
  for (let w = 0; w < wCount; w++) {
    const o = w * 3;
    const len = Math.hypot(wNorm[o], wNorm[o + 1], wNorm[o + 2]);
    if (len > 0) {
      const inv = 1 / len;
      wNorm[o] *= inv; wNorm[o + 1] *= inv; wNorm[o + 2] *= inv;
    } else {
      wNorm[o] = 0; wNorm[o + 1] = 1; wNorm[o + 2] = 0;
    }
    const am = aMixed[w];
    if (am > 1e-24) {
      meanCurv[w] = (cotLap[o] * wNorm[o] + cotLap[o + 1] * wNorm[o + 1] + cotLap[o + 2] * wNorm[o + 2]) / (4 * am);
      gaussCurv[w] = isBoundary[w] ? 0 : (Math.PI * 2 - angleSum[w]) / am;
    }
  }

  return { vToWeld, wPos, wCount, wNorm, rowPtr, colIdx, aMixed, meanCurv, gaussCurv, maxConvexDihedral, maxConcaveDihedral };
}

/**
 * Compute principal curvatures (k1, k2) and orthonormal principal tangent directions (dir1, dir2)
 * using Meyer et al. (2003) cotangent Mean/Gaussian curvature and local 2nd-fundamental-form fit.
 */
export function computePrincipalCurvature(positionsOrMesh, normalsIn, indicesIn, pre = null) {
  const isMesh = isMeshDataObject(positionsOrMesh);
  const positions = isMesh ? positionsOrMesh.positions : positionsOrMesh;
  const vCount = (positions.length / 3) | 0;
  const normals = isMesh ? (positionsOrMesh.normals ?? null) : normalsIn;
  const indices = isMesh ? (positionsOrMesh.indices ?? sequentialIndices(vCount)) : indicesIn;
  const preAnalysis = isMesh ? null : pre;
  const meanCurvature = new Float32Array(vCount);
  const gaussianCurvature = new Float32Array(vCount);
  const k1 = new Float32Array(vCount);
  const k2 = new Float32Array(vCount);
  const dir1 = new Float32Array(vCount * 3);
  const dir2 = new Float32Array(vCount * 3);
  if (vCount === 0) return { meanCurvature, gaussianCurvature, mean: meanCurvature, gaussian: gaussianCurvature, k1, k2, dir1, dir2 };

  const a = preAnalysis ?? analyzeSurface(positions, indices);
  const { vToWeld, wPos, wCount, wNorm, rowPtr, colIdx, meanCurv, gaussCurv } = a;
  const wK1 = new Float32Array(wCount);
  const wK2 = new Float32Array(wCount);
  const wD1 = new Float32Array(wCount * 3);
  const wD2 = new Float32Array(wCount * 3);

  for (let w = 0; w < wCount; w++) {
    const H = meanCurv[w], K = gaussCurv[w];
    const disc = Math.sqrt(Math.max(0, H * H - K));
    wK1[w] = H + disc;
    wK2[w] = H - disc;

    const o = w * 3;
    const nx = wNorm[o], ny = wNorm[o + 1], nz = wNorm[o + 2];
    // Orthonormal tangent basis (e1, e2) perpendicular to n
    let e1x, e1y, e1z;
    if (Math.abs(ny) < 0.9) {
      const l = Math.hypot(nz, nx) || 1;
      e1x = nz / l; e1y = 0; e1z = -nx / l;
    } else {
      const l = Math.hypot(nz, ny) || 1;
      e1x = 0; e1y = -nz / l; e1z = ny / l;
    }
    const e2x = ny * e1z - nz * e1y;
    const e2y = nz * e1x - nx * e1z;
    const e2z = nx * e1y - ny * e1x;

    // Weighted least-squares fit of 2x2 symmetric shape operator [[A, B], [B, C]] in (e1, e2)
    // Normal equation for k(u, v) = A*u^2 + 2*B*u*v + C*v^2
    let m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0;
    let r0 = 0, r1 = 0, r2 = 0;
    const px = wPos[o], py = wPos[o + 1], pz = wPos[o + 2];
    const start = rowPtr[w], end = rowPtr[w + 1];
    for (let idx = start; idx < end; idx++) {
      const nb = colIdx[idx] * 3;
      const dx = wPos[nb] - px, dy = wPos[nb + 1] - py, dz = wPos[nb + 2] - pz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < 1e-20) continue;
      const dn = dx * nx + dy * ny + dz * nz;
      const kn = (-2 * dn) / d2; // directional normal curvature (>0 convex)
      const tx = dx - dn * nx, ty = dy - dn * ny, tz = dz - dn * nz;
      const tl = Math.hypot(tx, ty, tz);
      if (tl < 1e-12) continue;
      const u = (tx * e1x + ty * e1y + tz * e1z) / tl;
      const v = (tx * e2x + ty * e2y + tz * e2z) / tl;
      const c0 = u * u, c1 = 2 * u * v, c2 = v * v;
      m00 += c0 * c0; m01 += c0 * c1; m02 += c0 * c2;
      m11 += c1 * c1; m12 += c1 * c2; m22 += c2 * c2;
      r0 += c0 * kn; r1 += c1 * kn; r2 += c2 * kn;
    }

    // Solve 3x3 symmetric normal equations via Cramer's rule
    const det = m00 * (m11 * m22 - m12 * m12) - m01 * (m01 * m22 - m12 * m02) + m02 * (m01 * m12 - m11 * m02);
    let ang = 0;
    if (Math.abs(det) > 1e-12) {
      const A = (r0 * (m11 * m22 - m12 * m12) - m01 * (r1 * m22 - m12 * r2) + m02 * (r1 * m12 - m11 * r2)) / det;
      const B = (m00 * (r1 * m22 - m12 * r2) - r0 * (m01 * m22 - m12 * m02) + m02 * (m01 * r2 - r1 * m02)) / det;
      const C = (m00 * (m11 * r2 - r1 * m12) - m01 * (m01 * r2 - r1 * m02) + r0 * (m01 * m12 - m11 * m02)) / det;
      ang = 0.5 * Math.atan2(2 * B, A - C);
    }
    const ca = Math.cos(ang), sa = Math.sin(ang);
    wD1[o] = ca * e1x + sa * e2x; wD1[o + 1] = ca * e1y + sa * e2y; wD1[o + 2] = ca * e1z + sa * e2z;
    wD2[o] = -sa * e1x + ca * e2x; wD2[o + 1] = -sa * e1y + ca * e2y; wD2[o + 2] = -sa * e1z + ca * e2z;
  }

  for (let v = 0; v < vCount; v++) {
    const wid = vToWeld[v], wo = wid * 3, vo = v * 3;
    meanCurvature[v] = meanCurv[wid];
    gaussianCurvature[v] = gaussCurv[wid];
    k1[v] = wK1[wid];
    k2[v] = wK2[wid];
    dir1[vo] = wD1[wo]; dir1[vo + 1] = wD1[wo + 1]; dir1[vo + 2] = wD1[wo + 2];
    dir2[vo] = wD2[wo]; dir2[vo + 1] = wD2[wo + 1]; dir2[vo + 2] = wD2[wo + 2];
  }
  return { meanCurvature, gaussianCurvature, mean: meanCurvature, gaussian: gaussianCurvature, k1, k2, dir1, dir2 };
}

/**
 * Compute automatic geometric curvature (attr[0], 0..1: bright on convex edges/bevels/teeth)
 * and geometric cavity AO (attr[1], 0..1: dark in concave crevices/roots) for ANY mesh,
 * using numeric spatial welding, flat CSR typed-array 1-rings, and Meyer et al. (2003)
 * cotangent-weighted mean curvature.
 *
 * Preserves existing windFactor (attr[2]) and thickness (attr[3]) if existingAttrs is supplied.
 * Pass `{ principalCurvature: true }` to attach `.principalCurvature` (`{ k1, k2, dir1, dir2, meanCurvature, gaussianCurvature }`).
 */
export function computeSurfaceDerivatives(positionsOrMesh, normalsOrOpts, indicesIn, existingAttrsIn = null, optsIn = {}) {
  const isMesh = isMeshDataObject(positionsOrMesh);
  const meshObj = isMesh ? positionsOrMesh : null;
  const positions = isMesh ? meshObj.positions : positionsOrMesh;
  const vCount = (positions.length / 3) | 0;
  const normals = isMesh ? (meshObj.normals ?? null) : normalsOrOpts;
  const indices = isMesh ? (meshObj.indices ?? sequentialIndices(vCount)) : indicesIn;
  const existingAttrs = isMesh ? (meshObj.attributes ?? null) : existingAttrsIn;
  const opts = (isMesh ? normalsOrOpts : optsIn) ?? {};
  const out = new Float32Array(vCount * 4);
  if (vCount === 0) {
    if (meshObj && !Object.isFrozen(meshObj)) meshObj.attributes = out;
    return out;
  }

  if (wasmSurfaceDerivativesRunner && !opts.principalCurvature && !opts.forceJs && vCount >= 3 && indices.length >= 3) {
    const fast = wasmSurfaceDerivativesRunner(positions, normals, indices, existingAttrs, opts.overwriteExisting === true);
    if (fast) {
      if (meshObj && !Object.isFrozen(meshObj)) meshObj.attributes = fast;
      return fast;
    }
  }

  const analysis = analyzeSurface(positions, indices);
  const { vToWeld, wPos, wCount, wNorm, rowPtr, colIdx, aMixed, meanCurv, maxConvexDihedral, maxConcaveDihedral } = analysis;

  const wCurvature = new Float32Array(wCount);
  const wCavityAO = new Float32Array(wCount);
  const stamp = new Int32Array(wCount);

  for (let w = 0; w < wCount; w++) {
    const start = rowPtr[w], end = rowPtr[w + 1];
    const deg = end - start;
    if (deg === 0) {
      wCurvature[w] = 0;
      wCavityAO[w] = 1;
      continue;
    }

    const o = w * 3;
    const px = wPos[o], py = wPos[o + 1], pz = wPos[o + 2];
    const nx = wNorm[o], ny = wNorm[o + 1], nz = wNorm[o + 2];
    const tag = w + 1;
    stamp[w] = tag;

    let horizonOcc = 0, horizonSamples = 0, convexDotSum = 0;
    for (let idx = start; idx < end; idx++) {
      const nb = colIdx[idx];
      stamp[nb] = tag;
      const no = nb * 3;
      const dx = wPos[no] - px, dy = wPos[no + 1] - py, dz = wPos[no + 2] - pz;
      const dist = Math.hypot(dx, dy, dz);
      if (dist < 1e-9) continue;
      const proj = (dx * nx + dy * ny + dz * nz) / dist;
      if (proj > 0) horizonOcc += proj;
      else convexDotSum += -proj;
      horizonSamples++;
    }

    // 2-ring horizon probe via flat CSR + stamp array (zero Set allocations)
    let occ2 = 0, samples2 = 0;
    if (deg <= 16) {
      for (let idx = start; idx < end; idx++) {
        const nb = colIdx[idx];
        const s2 = rowPtr[nb], e2 = rowPtr[nb + 1];
        let count = 0;
        for (let j = s2; j < e2; j++) {
          const nb2 = colIdx[j];
          if (stamp[nb2] === tag) continue;
          stamp[nb2] = tag;
          const no = nb2 * 3;
          const dx = wPos[no] - px, dy = wPos[no + 1] - py, dz = wPos[no + 2] - pz;
          const dist = Math.hypot(dx, dy, dz);
          if (dist < 1e-9) continue;
          const proj = (dx * nx + dy * ny + dz * nz) / dist;
          if (proj > 0) occ2 += proj;
          samples2++;
          if (++count >= 6) break;
        }
      }
    }

    const invN = horizonSamples > 0 ? 1 / horizonSamples : 0;
    // Scale-invariant dimensionless cotangent mean curvature
    const cotProj = meanCurv[w] * Math.sqrt(Math.max(aMixed[w], 1e-24));
    const dihedralConvex = maxConvexDihedral[w] / (Math.PI * 0.65);
    const dihedralConcave = maxConcaveDihedral[w] / (Math.PI * 0.65);

    const lapConvex = Math.max(0, cotProj) * 1.45;
    const meanConvex = (convexDotSum * invN) * 1.15;
    const rawCurv = Math.max(dihedralConvex, lapConvex, meanConvex * 0.85);
    wCurvature[w] = clamp01(rawCurv / (0.55 + rawCurv * 0.55));

    const occ1Norm = horizonSamples > 0 ? horizonOcc / horizonSamples : 0;
    const occ2Norm = samples2 > 0 ? occ2 / samples2 : occ1Norm;
    const lapConcave = Math.max(0, -cotProj);
    const totalOcc = Math.max(
      dihedralConcave * 0.72,
      occ1Norm * 1.35 + occ2Norm * 0.55 + lapConcave * 0.45
    );
    wCavityAO[w] = clamp01(1.0 - Math.min(0.92, totalOcc * 0.85));
  }

  const overwrite = opts?.overwriteExisting === true;
  for (let v = 0; v < vCount; v++) {
    const wid = vToWeld[v];
    const o = v * 4;
    let curv = wCurvature[wid];
    let ao = wCavityAO[wid];
    let wind = 0;
    let thickness = 1;

    if (normals && normals.length >= (v + 1) * 3) {
      const wo = wid * 3;
      const dotN = normals[v * 3] * wNorm[wo] + normals[v * 3 + 1] * wNorm[wo + 1] + normals[v * 3 + 2] * wNorm[wo + 2];
      if (dotN < 0.96 && maxConvexDihedral[wid] >= maxConcaveDihedral[wid]) {
        curv = Math.max(curv, clamp01((1 - dotN) * 2.4));
      }
    }

    if (existingAttrs && existingAttrs.length >= o + 4) {
      wind = clamp01(existingAttrs[o + 2]);
      thickness = clamp01(existingAttrs[o + 3]);
      if (!overwrite) {
        const exCurv = existingAttrs[o];
        const exAO = existingAttrs[o + 1];
        if (exCurv > curv) curv = clamp01(exCurv);
        if (exAO < 0.999) ao = clamp01(ao * clamp01(exAO));
      }
    }

    out[o] = clamp01(curv);
    out[o + 1] = clamp01(ao);
    out[o + 2] = wind;
    out[o + 3] = thickness;
  }

  if (opts?.principalCurvature) {
    out.principalCurvature = computePrincipalCurvature(positions, normals, indices, analysis);
  }
  if (meshObj && !Object.isFrozen(meshObj)) meshObj.attributes = out;
  return out;
}

/**
 * UVs for a mesh without any: pictures laid on from the six sides, like the paper of an unfolded box.
 * Pass `metric = true` for world-metre UVs (1 UV unit = 1 metre).
 */
export function computeTriplanarUVs(positions, normals, bounds, metric = false) {
  const vCount = (positions.length / 3) | 0;
  const uvs = new Float32Array(vCount * 2);
  const invScale = metric ? 1 : 1 / (Math.max(...bounds.size) || 1);
  const [sx, sy, sz] = bounds.size;

  for (let v = 0; v < vCount; v++) {
    const p = v * 3;
    const x = positions[p] - bounds.min[0];
    const y = positions[p + 1] - bounds.min[1];
    const z = positions[p + 2] - bounds.min[2];
    const nx = normals[p], ny = normals[p + 1], nz = normals[p + 2];
    const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
    let s, t;
    if (ay >= ax && ay >= az) {
      s = x;
      t = ny < 0 ? sy + sz - z : z - sz;
    } else {
      if (ax >= az) s = nx < 0 ? z - sz : sx + sz - z;
      else s = nz < 0 ? sx + sz + sx - x : x;
      t = sy - y;
    }
    uvs[v * 2] = s * invScale;
    uvs[v * 2 + 1] = t * invScale;
  }
  return uvs;
}

/** Parts of a mesh that only some meshes have, with the type each is kept in. */
const EXTRAS = { uvs1: Float32Array, colors: Float32Array, tangents: Float32Array, joints: Uint16Array, weights: Float32Array };
const CSR_TYPED = {
  skinOffsets: Uint32Array, skinJointIds: Uint32Array, skinJointWeights: Float32Array,
  morphOffsets: Uint32Array, morphTargetIds: Uint32Array, morphPosDeltas: Float32Array, morphNormDeltas: Float32Array,
};
const MESH_PARTS = new Set([
  'positions', 'normals', 'uvs', 'attributes', 'indices', ...Object.keys(EXTRAS), ...Object.keys(CSR_TYPED),
  'morphTargets', 'morphWeights', 'morphTargetNames', 'groups', 'gearMeta', 'sourceTag',
  'computeDerivatives', 'uvMode', 'allowEmpty', 'bounds', 'vertexCount', 'indexCount',
]);

/**
 * Make a complete MeshData from lists of numbers: checks them, and works out normals, UVs, shading
 * channels and bounds that are not given.
 */
export function buildMeshData(parts) {
  validateOpts('buildMeshData', parts, MESH_PARTS, { uvMode: ['unit', 'metric'] });
  const { positions, normals, uvs, attributes, indices, computeDerivatives = true, uvMode = 'unit', allowEmpty = false } = parts ?? {};
  if (!positions || typeof positions.length !== 'number') {
    throw new TypeError('buildMeshData: positions must be a Float32Array or number[]');
  }
  const pos = positions instanceof Float32Array ? positions : new Float32Array(positions);
  if (pos.length % 3 !== 0) {
    throw new RangeError(`buildMeshData: positions length (${pos.length}) must be a multiple of 3`);
  }
  const vertexCount = (pos.length / 3) | 0;
  if (!allowEmpty && vertexCount === 0) {
    throw new RangeError('buildMeshData: mesh has 0 vertices');
  }
  for (let i = 0; i < pos.length; i++) {
    if (!Number.isFinite(pos[i])) {
      throw new RangeError(`buildMeshData: non-finite vertex position (${pos[i]}) at index ${i}`);
    }
  }

  let idx;
  if (indices) {
    idx = indices instanceof Uint32Array ? indices : new Uint32Array(indices);
    if (idx.length % 3 !== 0) throw new RangeError(`buildMeshData: indices length (${idx.length}) must be a multiple of 3`);
    const bad = idx.findIndex((i) => i >= vertexCount);
    if (bad >= 0) throw new RangeError(`buildMeshData: indices[${bad}] is ${indices[bad]}, but the mesh has ${vertexCount} vertices`);
  } else {
    if (vertexCount % 3 !== 0) throw new RangeError(`buildMeshData: without indices every 3 vertices make a triangle, got ${vertexCount} vertices`);
    idx = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) idx[i] = i;
  }

  const checkList = (name, list, ...sizes) => {
    if (!list) return;
    if (!sizes.some((n) => list.length === vertexCount * n)) {
      throw new RangeError(`buildMeshData: ${name} must have ${sizes.join(' or ')} numbers for each of the ${vertexCount} vertices, got ${list.length}`);
    }
    const bad = list.findIndex((v) => !Number.isFinite(v));
    if (bad >= 0) throw new RangeError(`buildMeshData: ${name}[${bad}] is ${list[bad]}, not a finite number`);
  };
  checkList('normals', normals, 3);
  checkList('uvs', uvs, 2);
  checkList('attributes', attributes, 4);

  const nrm = normals
    ? (normals instanceof Float32Array ? normals : new Float32Array(normals))
    : computeNormals(pos, idx);

  for (let v = 0; v < vertexCount; v++) {
    const o = v * 3;
    const l = Math.hypot(nrm[o], nrm[o + 1], nrm[o + 2]);
    if (l > 0 && Math.abs(l - 1) > 1e-4) {
      const inv = 1 / l;
      nrm[o] *= inv; nrm[o + 1] *= inv; nrm[o + 2] *= inv;
    } else if (!(l > 0)) {
      nrm[o] = 0; nrm[o + 1] = 1; nrm[o + 2] = 0;
    }
  }

  const bounds = computeBounds(pos);
  const uv = uvs
    ? (uvs instanceof Float32Array ? uvs : new Float32Array(uvs))
    : computeTriplanarUVs(pos, nrm, bounds, uvMode === 'metric');

  let attr;
  const exAttr = attributes
    ? (attributes instanceof Float32Array ? attributes : new Float32Array(attributes))
    : null;

  if (computeDerivatives) {
    attr = computeSurfaceDerivatives(pos, nrm, idx, exAttr);
  } else if (exAttr) {
    attr = exAttr;
  } else {
    attr = new Float32Array(vertexCount * 4);
    for (let v = 0; v < vertexCount; v++) {
      attr[v * 4] = 0;
      attr[v * 4 + 1] = 1;
      attr[v * 4 + 2] = 0;
      attr[v * 4 + 3] = 1;
    }
  }

  const mesh = {
    positions: pos,
    normals: nrm,
    uvs: uv,
    attributes: attr,
    indices: idx,
    bounds,
    vertexCount,
    indexCount: idx.length,
  };
  for (const [name, List] of Object.entries(EXTRAS)) {
    if (!parts[name]) continue;
    checkList(name, parts[name], ...({ uvs1: [2], colors: [3, 4] }[name] ?? [4]));
    mesh[name] = parts[name] instanceof List ? parts[name] : new List(parts[name]);
  }
  for (const [name, List] of Object.entries(CSR_TYPED)) {
    if (parts[name]) mesh[name] = parts[name] instanceof List ? parts[name] : new List(parts[name]);
  }
  for (const name of ['morphTargets', 'morphWeights', 'morphTargetNames', 'groups', 'gearMeta', 'sourceTag']) if (parts[name]) mesh[name] = parts[name];
  return mesh;
}

const complete = (mesh) => (mesh.normals && mesh.uvs && mesh.attributes && mesh.indices ? mesh : buildMeshData(mesh));

/** Compute 4-wide Lengyel/MikkTSpace-style fallback tangents (`[tx, ty, tz, w]` with `B = cross(N, T) * w`). */
function computeFallbackTangents(m) {
  const P = m.positions, N = m.normals, UV = m.uvs, I = m.indices;
  const vCount = (P.length / 3) | 0;
  const tan1 = new Float64Array(vCount * 3);
  const tan2 = new Float64Array(vCount * 3);

  for (let i = 0; i < I.length; i += 3) {
    const i0 = I[i], i1 = I[i + 1], i2 = I[i + 2];
    const p0 = i0 * 3, p1 = i1 * 3, p2 = i2 * 3;
    const u0 = i0 * 2, u1 = i1 * 2, u2 = i2 * 2;
    const x1 = P[p1] - P[p0], y1 = P[p1 + 1] - P[p0 + 1], z1 = P[p1 + 2] - P[p0 + 2];
    const x2 = P[p2] - P[p0], y2 = P[p2 + 1] - P[p0 + 1], z2 = P[p2 + 2] - P[p0 + 2];
    const s1 = UV[u1] - UV[u0], t1 = UV[u1 + 1] - UV[u0 + 1];
    const s2 = UV[u2] - UV[u0], t2 = UV[u2 + 1] - UV[u0 + 1];
    const det = s1 * t2 - s2 * t1;
    if (Math.abs(det) <= 1e-12) continue;
    const cx = y1 * z2 - z1 * y2, cy = z1 * x2 - x1 * z2, cz = x1 * y2 - y1 * x2;
    const areaW = Math.hypot(cx, cy, cz);
    if (!(areaW > 1e-20)) continue;
    const scale = areaW / det;
    const tx = (t2 * x1 - t1 * x2) * scale, ty = (t2 * y1 - t1 * y2) * scale, tz = (t2 * z1 - t1 * z2) * scale;
    const bx = (s1 * x2 - s2 * x1) * scale, by = (s1 * y2 - s2 * y1) * scale, bz = (s1 * z2 - s2 * z1) * scale;
    tan1[p0] += tx; tan1[p0 + 1] += ty; tan1[p0 + 2] += tz;
    tan1[p1] += tx; tan1[p1 + 1] += ty; tan1[p1 + 2] += tz;
    tan1[p2] += tx; tan1[p2 + 1] += ty; tan1[p2 + 2] += tz;
    tan2[p0] += bx; tan2[p0 + 1] += by; tan2[p0 + 2] += bz;
    tan2[p1] += bx; tan2[p1 + 1] += by; tan2[p1 + 2] += bz;
    tan2[p2] += bx; tan2[p2 + 1] += by; tan2[p2 + 2] += bz;
  }

  const out = new Float32Array(vCount * 4);
  for (let v = 0; v < vCount; v++) {
    const p = v * 3, o = v * 4;
    const nx = N[p], ny = N[p + 1], nz = N[p + 2];
    const t1x = tan1[p], t1y = tan1[p + 1], t1z = tan1[p + 2];
    const ndt = nx * t1x + ny * t1y + nz * t1z;
    let tx = t1x - nx * ndt, ty = t1y - ny * ndt, tz = t1z - nz * ndt;
    const len = Math.hypot(tx, ty, tz);
    if (len > 1e-8) {
      const inv = 1 / len;
      tx *= inv; ty *= inv; tz *= inv;
      const cx = ny * tz - nz * ty, cy = nz * tx - nx * tz, cz = nx * ty - ny * tx;
      out[o] = tx; out[o + 1] = ty; out[o + 2] = tz;
      out[o + 3] = (cx * tan2[p] + cy * tan2[p + 1] + cz * tan2[p + 2]) < 0 ? -1 : 1;
    } else {
      if (Math.abs(ny) < 0.9) {
        const l = Math.hypot(nz, nx) || 1;
        out[o] = nz / l; out[o + 1] = 0; out[o + 2] = -nx / l;
      } else {
        const l = Math.hypot(nz, ny) || 1;
        out[o] = 0; out[o + 1] = -nz / l; out[o + 2] = ny / l;
      }
      out[o + 3] = 1;
    }
  }
  return out;
}

/**
 * Join meshes into one. A second UV set, vertex colours, joints, 4-wide tangents (with fallback
 * UV tangents for tangent-less siblings), and multi-material `groups` (offsetting `start`/`firstIndex`
 * and creating default single groups for ungrouped siblings when mixed) are kept whenever any input
 * mesh has them; morph targets are merged when every input mesh has matching morph target counts and names.
 * @param {Array<object>} meshes
 */
export function mergeMeshes(meshes) {
  const valid = (meshes || []).filter((m) => m && m.positions && m.positions.length > 0).map(complete);
  const lists = { positions: 3, normals: 3, uvs: 2, attributes: 4 };
  if (valid.some((m) => m.uvs1)) lists.uvs1 = 2;
  if (valid.some((m) => m.colors)) lists.colors = valid.some((m) => m.colors?.length === (m.positions.length / 3) * 4) ? 4 : 3;
  if (valid.some((m) => m.tangents)) lists.tangents = 4;
  if (valid.some((m) => m.joints)) lists.joints = lists.weights = 4;
  if (valid.some((m) => (m.topology ?? 'triangle-list') !== 'triangle-list')) {
    throw new TypeError('mergeMeshes: only meshes made of triangles can be merged, not points or lines');
  }

  const anyGroups = valid.some((m) => Array.isArray(m.groups) && m.groups.length > 0);
  const mergedGroups = anyGroups ? [] : null;

  const anyMorph = valid.some((m) => m.morphTargets?.length > 0);
  const targetCount = valid[0]?.morphTargets?.length ?? 0;
  let canMergeMorphs = anyMorph && targetCount > 0 && valid.every((m) => m.morphTargets?.length === targetCount);
  if (canMergeMorphs) {
    for (let ti = 0; ti < targetCount; ti++) {
      const refName = valid[0].morphTargets[ti]?.name;
      if (refName !== undefined && valid.some((m) => m.morphTargets[ti]?.name !== undefined && m.morphTargets[ti].name !== refName)) {
        canMergeMorphs = false;
        break;
      }
    }
  }
  if (anyMorph && !canMergeMorphs) {
    warnOnce('mergeMeshes: meshes have mismatched morph targets, so they are dropped. Give every merged mesh matching morph targets or keep them apart.');
  }

  const vertexCount = valid.reduce((sum, m) => sum + m.positions.length / 3, 0);
  const out = { positions: null, normals: null, uvs: null, attributes: null, indices: new Uint32Array(valid.reduce((sum, m) => sum + m.indices.length, 0)) };
  for (const [name, size] of Object.entries(lists)) out[name] = new (EXTRAS[name] ?? Float32Array)(vertexCount * size);

  let morphTargets = null;
  if (canMergeMorphs) {
    morphTargets = Array.from({ length: targetCount }, (_, ti) => {
      const name = valid.map((m) => m.morphTargets[ti]?.name).find((n) => n !== undefined);
      const t = {};
      if (name !== undefined) t.name = name;
      if (valid.some((m) => m.morphTargets[ti]?.positions?.length)) t.positions = new Float32Array(vertexCount * 3);
      if (valid.some((m) => m.morphTargets[ti]?.normals?.length)) t.normals = new Float32Array(vertexCount * 3);
      if (valid.some((m) => m.morphTargets[ti]?.tangents?.length)) t.tangents = new Float32Array(vertexCount * 3);
      return t;
    });
  }

  let first = 0, end = 0;
  for (const m of valid) {
    const count = m.positions.length / 3;
    for (const [name, size] of Object.entries(lists)) {
      const list = name === 'tangents'
        ? (m.tangents ?? computeFallbackTangents(m))
        : (m[name] ?? (name === 'uvs1' ? m.uvs : null));
      const from = list ? list.length / count : 0;
      if (from === size) out[name].set(list, first * size);
      else for (let v = 0; v < count; v++) for (let k = 0; k < size; k++) {
        out[name][(first + v) * size + k] = k < from ? list[v * from + k] : Number(name === 'colors' || name === 'tangents' || (name === 'weights' && k === 0));
      }
    }
    if (morphTargets) {
      for (let ti = 0; ti < targetCount; ti++) {
        const src = m.morphTargets[ti], dst = morphTargets[ti];
        if (dst.positions && src?.positions) dst.positions.set(src.positions.subarray ? src.positions.subarray(0, count * 3) : src.positions.slice(0, count * 3), first * 3);
        if (dst.normals && src?.normals) dst.normals.set(src.normals.subarray ? src.normals.subarray(0, count * 3) : src.normals.slice(0, count * 3), first * 3);
        if (dst.tangents && src?.tangents) dst.tangents.set(src.tangents.subarray ? src.tangents.subarray(0, count * 3) : src.tangents.slice(0, count * 3), first * 3);
      }
    }
    if (mergedGroups) {
      if (Array.isArray(m.groups) && m.groups.length > 0) {
        for (const g of m.groups) {
          if (!g) continue;
          const baseStart = (g.firstIndex ?? g.start ?? 0) | 0;
          const shifted = baseStart + end;
          const gCount = g.count != null ? g.count : Math.max(0, m.indices.length - baseStart);
          const mg = { ...g, start: shifted, count: gCount };
          if ('firstIndex' in mg) mg.firstIndex = shifted;
          mergedGroups.push(mg);
        }
      } else if (m.indices.length > 0) {
        mergedGroups.push({ start: end, count: m.indices.length });
      }
    }
    for (let i = 0; i < m.indices.length; i++) out.indices[end++] = m.indices[i] + first;
    first += count;
  }
  return {
    ...out,
    ...(morphTargets ? { morphTargets, ...morphLabels(valid, sharedMorphNames(valid)) } : {}),
    ...(mergedGroups ? { groups: mergedGroups } : {}),
    ...(valid.some(hasCsrSkin) ? mergeCsrSkin(valid) : {}),
    ...(valid.some(hasCsrMorph) ? mergeCsrMorph(valid) : {}),
    bounds: computeBounds(out.positions),
    vertexCount,
    indexCount: end,
  };
}

const hasCsrSkin = (m) => Boolean(m.skinOffsets && m.skinJointIds && m.skinJointWeights && m.skinOffsets.length >= m.positions.length / 3 + 1);
const hasCsrMorph = (m) => Boolean(m.morphOffsets && m.morphTargetIds && m.morphPosDeltas && m.morphOffsets.length >= m.positions.length / 3 + 1);

/** Concatenate CSR skin influences; meshes with only 4-wide joints/weights are converted, unskinned ones bind to joint 0. */
function mergeCsrSkin(valid) {
  const offs = [0], ids = [], wts = [];
  for (const m of valid) {
    const n = m.positions.length / 3, csr = hasCsrSkin(m);
    const js = !csr && m.joints && m.weights ? m.joints.length / n : 0;
    for (let v = 0; v < n; v++) {
      const before = ids.length;
      if (csr) {
        for (let k = m.skinOffsets[v]; k < m.skinOffsets[v + 1]; k++) { ids.push(m.skinJointIds[k]); wts.push(m.skinJointWeights[k]); }
      } else {
        for (let k = 0; k < js; k++) if (m.weights[v * js + k] > 0) { ids.push(m.joints[v * js + k]); wts.push(m.weights[v * js + k]); }
      }
      if (ids.length === before) { ids.push(0); wts.push(1); }
      offs.push(ids.length);
    }
  }
  return { skinOffsets: Uint32Array.from(offs), skinJointIds: Uint32Array.from(ids), skinJointWeights: Float32Array.from(wts) };
}

/** The `morphTargetNames` of the meshes: null when none has any, undefined when they differ. */
function sharedMorphNames(valid) {
  const names = valid.find((m) => m.morphTargetNames?.length)?.morphTargetNames ?? null;
  return names && valid.some((m) => m.morphTargetNames?.length && m.morphTargetNames.some((nm, i) => nm !== names[i])) ? undefined : names;
}

/** What a merged mesh says about its morph targets: their names, and the weights of the first mesh that has any. */
function morphLabels(valid, names) {
  const weights = valid.find((m) => m.morphWeights?.length)?.morphWeights;
  return {
    ...(names ? { morphTargetNames: [...names] } : {}),
    ...(weights ? { morphWeights: Float32Array.from(weights) } : {}),
  };
}

/** Concatenate sparse CSR morph deltas; meshes with dense `morphTargets` are converted, others get no deltas. */
function mergeCsrMorph(valid) {
  const names = sharedMorphNames(valid);
  if (names === undefined) {
    warnOnce('mergeMeshes: meshes have different morphTargetNames, so their sparse (CSR) morph deltas are dropped. Give every merged mesh the same morph targets or keep them apart.');
    return {};
  }
  const withNorm = valid.some((m) => (hasCsrMorph(m) ? Boolean(m.morphNormDeltas) : m.morphTargets?.some((t) => t?.normals)));
  const offs = [0], tids = [], pd = [], nd = [];
  for (const m of valid) {
    const n = m.positions.length / 3, csr = hasCsrMorph(m);
    for (let v = 0; v < n; v++) {
      if (csr) {
        for (let k = m.morphOffsets[v]; k < m.morphOffsets[v + 1]; k++) {
          tids.push(m.morphTargetIds[k]);
          for (let c = 0; c < 3; c++) { pd.push(m.morphPosDeltas[k * 3 + c] ?? 0); if (withNorm) nd.push(m.morphNormDeltas?.[k * 3 + c] ?? 0); }
        }
      } else {
        (m.morphTargets ?? []).forEach((t, ti) => {
          const p = t?.positions, q = t?.normals, o = v * 3;
          if (![0, 1, 2].some((c) => (p?.[o + c] ?? 0) !== 0 || (q?.[o + c] ?? 0) !== 0)) return;
          tids.push(ti);
          for (let c = 0; c < 3; c++) { pd.push(p?.[o + c] ?? 0); if (withNorm) nd.push(q?.[o + c] ?? 0); }
        });
      }
      offs.push(tids.length);
    }
  }
  return {
    morphOffsets: Uint32Array.from(offs), morphTargetIds: Uint32Array.from(tids), morphPosDeltas: Float32Array.from(pd),
    ...(withNorm ? { morphNormDeltas: Float32Array.from(nd) } : {}),
    ...morphLabels(valid, names),
  };
}

const lengthAt = (list, o) => Math.hypot(list[o], list[o + 1], list[o + 2]);

/** Add every vector of `list`, turned by the 3x3 matrix `a`, to `out`. */
function addTurned(a, list, out, stride = 3) {
  for (let o = 0; o < list.length; o += stride) {
    const x = list[o], y = list[o + 1], z = list[o + 2];
    for (let k = 0; k < 3; k++) out[o + k] += a[k] * x + a[3 + k] * y + a[6 + k] * z;
  }
  return out;
}

/** A copy of a mesh, moved, turned and scaled by a column-major 4x4 matrix such as `mat4.fromTRS()` makes. */
export function transformMesh(mesh, matrix) {
  if (matrix?.length !== 16 || !matrix.every(Number.isFinite)) {
    throw new TypeError(`transformMesh(mesh, matrix): matrix must be 16 finite numbers, as made by mat4.fromTRS(), got ${matrix?.length === 16 ? Array.from(matrix) : JSON.stringify(matrix)}`);
  }
  const { positions, normals, indices, tangents, ...rest } = complete(mesh);
  const m = matrix, vc = positions.length / 3;
  const linear = [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]];
  const det = m[0] * (m[5] * m[10] - m[6] * m[9]) + m[1] * (m[6] * m[8] - m[4] * m[10]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
  const side = det < 0 ? -1 : 1;
  const cofactor = [
    m[5] * m[10] - m[6] * m[9], m[6] * m[8] - m[4] * m[10], m[4] * m[9] - m[5] * m[8],
    m[9] * m[2] - m[10] * m[1], m[10] * m[0] - m[8] * m[2], m[8] * m[1] - m[9] * m[0],
    m[1] * m[6] - m[2] * m[5], m[2] * m[4] - m[0] * m[6], m[0] * m[5] - m[1] * m[4],
  ].map((v) => v * side);

  const out = { positions: new Float32Array(vc * 3), normals: new Float32Array(vc * 3), indices: new Uint32Array(indices), ...structuredClone(rest) };
  if (side < 0 && (mesh.topology ?? 'triangle-list') === 'triangle-list') {
    for (let i = 1; i < indices.length; i += 3) [out.indices[i], out.indices[i + 1]] = [indices[i + 1], indices[i]];
  }
  for (let o = 0; o < vc * 3; o += 3) for (let k = 0; k < 3; k++) out.positions[o + k] = m[12 + k];
  addTurned(linear, positions, out.positions);
  addTurned(cofactor, normals, out.normals);
  for (const t of out.morphTargets ?? []) {
    if (t.positions) t.positions = addTurned(linear, t.positions, new Float32Array(vc * 3));
    if (t.tangents) t.tangents = addTurned(linear, t.tangents, new Float32Array(vc * 3));
    if (t.normals) t.normals = addTurned(cofactor, t.normals, new Float32Array(vc * 3)).map((d, i) => d / (lengthAt(out.normals, i - (i % 3)) || 1));
  }
  if (hasCsrMorph(mesh)) {
    const { morphOffsets: offs, morphPosDeltas: pd, morphNormDeltas: nd } = out;
    out.morphPosDeltas = addTurned(linear, pd, new Float32Array(pd.length));
    if (nd) {
      const turned = out.morphNormDeltas = addTurned(cofactor, nd, new Float32Array(nd.length));
      for (let v = 0; v < vc; v++) {
        const l = lengthAt(out.normals, v * 3) || 1;
        for (let k = offs[v] * 3; k < offs[v + 1] * 3; k++) turned[k] /= l;
      }
    }
  }
  for (let o = 0; o < vc * 3; o += 3) {
    const l = lengthAt(out.normals, o);
    if (l > 0) for (let k = 0; k < 3; k++) out.normals[o + k] /= l;
    else out.normals[o + 1] = 1;
  }
  if (tangents) {
    out.tangents = addTurned(linear, tangents, new Float32Array(vc * 4), 4);
    for (let o = 0; o < vc * 4; o += 4) {
      const l = lengthAt(out.tangents, o) || 1;
      for (let k = 0; k < 3; k++) out.tangents[o + k] /= l;
      out.tangents[o + 3] = tangents[o + 3] * side;
    }
  }
  out.bounds = computeBounds(out.positions);
  return out;
}
