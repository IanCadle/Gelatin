// @gelatin/engine/meshlet — Nanite-Style GPU-Driven Meshlet & Cluster-LOD Pipeline
// Garland-Heckbert QEM Simplifier + Full PBR/CSM Shadows + Toggleable GPU Hi-Z Occlusion Culling.
// 100% baseline WebGPU 1.0 (zero optional features, zero COOP/COEP, zero external dependencies).
import { COMMON_WGSL, PBR_SHADING_INCLUDE_WGSL } from '../gpu/pbr-include.mjs';

const TEX_GROUPS = ['plaster,matte,neutral', 'basalt,cliff,rock', 'timber,wood,planks', 'masonry,stone,lighthouse', 'sand,beach,pebbles', 'titanium,steel,brushedmetal,metal', 'bark,pinebark', 'brass,gold,bronze', 'foliage,pine,needles,leaves', 'slate,cobbles,wetrock'];
function resolveTextureLayer(ref, cm = null) {
  if (ref == null) return -1;
  if (typeof ref === 'number') return Number.isFinite(ref) ? (ref | 0) : -1;
  const k = String(ref).trim(), lo = k.toLowerCase();
  if (!k || lo === 'none' || lo === 'solid') return -1;
  if (cm?.has(k)) return cm.get(k);
  const gi = TEX_GROUPS.findIndex((g) => g.split(',').includes(lo));
  if (gi >= 0) return gi;
  if (cm) for (const [n, v] of cm) if (n.toLowerCase() === lo) return v;
  return 0;
}

export const MESHLET_VERTEX_STRIDE_FLOATS = 12; // pos(3) + norm(3) + uv(2) + attr(4)
export const MESHLET_VERTEX_STRIDE_BYTES = 48;
export const MESHLET_DESC_FLOATS = 20;          // 5 x vec4 = 80 B
export const MESHLET_DESC_BYTES = 80;
export const MESHLET_INSTANCE_BYTES = 96;       // 6 x vec4 = 96 B
export const MESHLET_VIZ_MODES = Object.freeze({ beauty: 0, clusters: 1, lod: 2 });

const ROOT_PARENT_ERROR = 1e9;
const MAX_VISIBLE_CLUSTERS = 1 << 20; // 1,048,576 visible clusters (8 MB) -> 67M visible tris/frame
const MAX_WORK_QUEUE_TILES = 1 << 20; // 1,048,576 64-cluster tiles (16 MB) -> handles 10B+ source tris
const LOD_RATIOS = [1.0, 0.50, 0.22, 0.09, 0.032, 0.010, 0.0025, 0.001];
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const srgbToLin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const len3 = (x, y, z) => Math.sqrt(x * x + y * y + z * z);
const prevPow2 = (n) => { let p = 1; while ((p << 1) <= n) p <<= 1; return p; };

function expandBits10(v) {
  v &= 0x3ff;
  v = (v | (v << 16)) & 0x030000ff;
  v = (v | (v << 8)) & 0x0300f00f;
  v = (v | (v << 4)) & 0x030c30c3;
  return (v | (v << 2)) & 0x09249249;
}

function morton3D10(x, y, z, minX, minY, minZ, invX, invY, invZ) {
  return (
    (expandBits10(clamp(((x - minX) * invX) | 0, 0, 1023)) << 2) |
    (expandBits10(clamp(((y - minY) * invY) | 0, 0, 1023)) << 1) |
    expandBits10(clamp(((z - minZ) * invZ) | 0, 0, 1023))
  );
}

// O(N) 3-pass 10-bit LSD radix sort for 30-bit Morton keys + Uint32 payload
function radixSortMorton(keysIn, valsIn, count) {
  let kSrc = keysIn, vSrc = valsIn;
  let kDst = new Uint32Array(count), vDst = new Uint32Array(count);
  const hist = new Uint32Array(1024);
  for (let shift = 0; shift < 30; shift += 10) {
    hist.fill(0);
    for (let i = 0; i < count; i++) hist[(kSrc[i] >>> shift) & 1023]++;
    for (let b = 0, sum = 0; b < 1024; b++) { const c = hist[b]; hist[b] = sum; sum += c; }
    for (let i = 0; i < count; i++) {
      const k = kSrc[i], slot = hist[(k >>> shift) & 1023]++;
      kDst[slot] = k; vDst[slot] = vSrc[i];
    }
    const tk = kSrc; kSrc = kDst; kDst = tk;
    const tv = vSrc; vSrc = vDst; vDst = tv;
  }
  return vSrc;
}

function computeSmoothNormals(pos, indices, vCount) {
  const out = new Float32Array(vCount * 3);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    const ax = pos[a], ay = pos[a + 1], az = pos[a + 2];
    const e1x = pos[b] - ax, e1y = pos[b + 1] - ay, e1z = pos[b + 2] - az;
    const e2x = pos[c] - ax, e2y = pos[c + 1] - ay, e2z = pos[c + 2] - az;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    out[a] += nx; out[a + 1] += ny; out[a + 2] += nz;
    out[b] += nx; out[b + 1] += ny; out[b + 2] += nz;
    out[c] += nx; out[c + 1] += ny; out[c + 2] += nz;
  }
  for (let v = 0; v < vCount; v++) {
    const o = v * 3, l = len3(out[o], out[o + 1], out[o + 2]);
    if (l > 1e-10) { const inv = 1 / l; out[o] *= inv; out[o + 1] *= inv; out[o + 2] *= inv; }
    else { out[o] = 0; out[o + 1] = 1; out[o + 2] = 0; }
  }
  return out;
}

function growTyped(arr, usedLen, needLen) {
  let nc = Math.max(64, arr.length);
  while (nc < needLen) nc <<= 1;
  const next = new arr.constructor(nc);
  next.set(arr.subarray(0, usedLen));
  return next;
}

function pairDist2(v, a, b) {
  const dx = v[b] - v[a], dy = v[b + 1] - v[a + 1], dz = v[b + 2] - v[a + 2];
  return dx * dx + dy * dy + dz * dz;
}

// Tight Ritter bounding sphere + exact guaranteed backface normal cone (zero allocations)
function computeClusterBoundsAndCone(vData, idxData, idxStart, triCount, triNormScratch, outF32, outOff) {
  const nIdx = triCount * 3;
  let mnX = Infinity, mnY = Infinity, mnZ = Infinity, mxX = -Infinity, mxY = -Infinity, mxZ = -Infinity;
  let iMnX = 0, iMxX = 0, iMnY = 0, iMxY = 0, iMnZ = 0, iMxZ = 0;
  for (let k = 0; k < nIdx; k++) {
    const vo = idxData[idxStart + k] * 12;
    const x = vData[vo], y = vData[vo + 1], z = vData[vo + 2];
    if (x < mnX) { mnX = x; iMnX = vo; } if (x > mxX) { mxX = x; iMxX = vo; }
    if (y < mnY) { mnY = y; iMnY = vo; } if (y > mxY) { mxY = y; iMxY = vo; }
    if (z < mnZ) { mnZ = z; iMnZ = vo; } if (z > mxZ) { mxZ = z; iMxZ = vo; }
  }
  const d0 = pairDist2(vData, iMnX, iMxX), d1 = pairDist2(vData, iMnY, iMxY), d2 = pairDist2(vData, iMnZ, iMxZ);
  let pA = iMnX, pB = iMxX;
  if (d1 >= d0 && d1 >= d2) { pA = iMnY; pB = iMxY; }
  else if (d2 >= d0 && d2 >= d1) { pA = iMnZ; pB = iMxZ; }
  let cx = (vData[pA] + vData[pB]) * 0.5, cy = (vData[pA + 1] + vData[pB + 1]) * 0.5, cz = (vData[pA + 2] + vData[pB + 2]) * 0.5;
  const rx0 = vData[pB] - cx, ry0 = vData[pB + 1] - cy, rz0 = vData[pB + 2] - cz;
  let r2 = rx0 * rx0 + ry0 * ry0 + rz0 * rz0, r = Math.sqrt(r2);
  for (let k = 0; k < nIdx; k++) {
    const vo = idxData[idxStart + k] * 12;
    const dx = vData[vo] - cx, dy = vData[vo + 1] - cy, dz = vData[vo + 2] - cz;
    const d2v = dx * dx + dy * dy + dz * dz;
    if (d2v > r2) {
      const d = Math.sqrt(d2v), nr = (r + d) * 0.5, s = (nr - r) / d;
      cx += dx * s; cy += dy * s; cz += dz * s; r = nr; r2 = r * r;
    }
  }
  const rad = Math.max(r * 1.0002 + 1e-5, 1e-5);
  outF32[outOff] = outF32[outOff + 4] = cx;
  outF32[outOff + 1] = outF32[outOff + 5] = cy;
  outF32[outOff + 2] = outF32[outOff + 6] = cz;
  outF32[outOff + 3] = outF32[outOff + 7] = rad;

  // Guaranteed backface cone: dot(C - E, axis) > sin(halfAngle) * |C - E| + R => 100% backfacing
  let ax = 0, ay = 0, az = 0, valid = 0;
  for (let t = 0; t < triCount; t++) {
    const o = idxStart + t * 3;
    const v0 = idxData[o] * 12, v1 = idxData[o + 1] * 12, v2 = idxData[o + 2] * 12;
    const x0 = vData[v0], y0 = vData[v0 + 1], z0 = vData[v0 + 2];
    const e1x = vData[v1] - x0, e1y = vData[v1 + 1] - y0, e1z = vData[v1 + 2] - z0;
    const e2x = vData[v2] - x0, e2y = vData[v2 + 1] - y0, e2z = vData[v2 + 2] - z0;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const nl2 = nx * nx + ny * ny + nz * nz;
    if (nl2 > 1e-24) {
      const inv = 1 / Math.sqrt(nl2), ux = nx * inv, uy = ny * inv, uz = nz * inv, to = valid * 3;
      triNormScratch[to] = ux; triNormScratch[to + 1] = uy; triNormScratch[to + 2] = uz;
      ax += ux; ay += uy; az += uz; valid++;
    }
  }
  const al = len3(ax, ay, az);
  if (valid === 0 || al < 1e-6) {
    outF32[outOff + 8] = 0; outF32[outOff + 9] = 1; outF32[outOff + 10] = 0; outF32[outOff + 11] = 2.0;
    return;
  }
  const invA = 1 / al; ax *= invA; ay *= invA; az *= invA;
  let minDot = 1.0;
  for (let t = 0; t < valid; t++) {
    const d = triNormScratch[t * 3] * ax + triNormScratch[t * 3 + 1] * ay + triNormScratch[t * 3 + 2] * az;
    if (d < minDot) minDot = d;
  }
  outF32[outOff + 8] = ax; outF32[outOff + 9] = ay; outF32[outOff + 10] = az;
  outF32[outOff + 11] = minDot > 0.05 ? Math.min(1.0, Math.sqrt(Math.max(0, 1 - minDot * minDot)) + 1e-4) : 2.0;
}

// ============================================================================
// Garland-Heckbert QEM Edge-Collapse Simplifier (Zero-GC Top-Level Typed Arrays)
// ============================================================================

function qemTriFlips(wPos, p1, p2, pm, px, py, pz) {
  const o1 = p1 * 3, o2 = p2 * 3, om = pm * 3;
  const x1 = wPos[o1], y1 = wPos[o1 + 1], z1 = wPos[o1 + 2];
  const bx = wPos[o2] - x1, by = wPos[o2 + 1] - y1, bz = wPos[o2 + 2] - z1;
  const ox = wPos[om] - x1, oy = wPos[om + 1] - y1, oz = wPos[om + 2] - z1;
  const onx = oy * bz - oz * by, ony = oz * bx - ox * bz, onz = ox * by - oy * bx;
  const ol2 = onx * onx + ony * ony + onz * onz;
  const nx0 = px - x1, ny0 = py - y1, nz0 = pz - z1;
  const nnx = ny0 * bz - nz0 * by, nny = nz0 * bx - nx0 * bz, nnz = nx0 * by - ny0 * bx;
  const nl2 = nnx * nnx + nny * nny + nnz * nnz;
  if (nl2 <= 1e-18) return true;
  if (ol2 <= 1e-18) return false;
  const d = onx * nnx + ony * nny + onz * nnz;
  return d <= 0 || d * d < 0.04 * ol2 * nl2; // reject dot(nOld, nNew) < 0.2
}

function qemEvalEdge(vQ, wPos, u, v, lenReg, out) {
  const qu = u * 10, qv = v * 10;
  const q00 = vQ[qu] + vQ[qv], q01 = vQ[qu + 1] + vQ[qv + 1], q02 = vQ[qu + 2] + vQ[qv + 2], q03 = vQ[qu + 3] + vQ[qv + 3];
  const q11 = vQ[qu + 4] + vQ[qv + 4], q12 = vQ[qu + 5] + vQ[qv + 5], q13 = vQ[qu + 6] + vQ[qv + 6];
  const q22 = vQ[qu + 7] + vQ[qv + 7], q23 = vQ[qu + 8] + vQ[qv + 8], q33 = vQ[qu + 9] + vQ[qv + 9];

  const uo = u * 3, vo = v * 3;
  const x0 = wPos[uo], y0 = wPos[uo + 1], z0 = wPos[uo + 2];
  const x1 = wPos[vo], y1 = wPos[vo + 1], z1 = wPos[vo + 2];
  const mx = (x0 + x1) * 0.5, my = (y0 + y1) * 0.5, mz = (z0 + z1) * 0.5;
  const ex = x1 - x0, ey = y1 - y0, ez = z1 - z0, eLen2 = ex * ex + ey * ey + ez * ez;

  const c00 = q11 * q22 - q12 * q12, c01 = q02 * q12 - q01 * q22, c02 = q01 * q12 - q02 * q11;
  const det = q00 * c00 + q01 * c01 + q02 * c02, trace = q00 + q11 + q22;
  if (trace > 1e-14 && Math.abs(det) > 1e-5 * trace * trace * trace) {
    const c11 = q00 * q22 - q02 * q02, c12 = q01 * q02 - q00 * q12, c22 = q00 * q11 - q01 * q01, invD = -1 / det;
    const ox = (c00 * q03 + c01 * q13 + c02 * q23) * invD;
    const oy = (c01 * q03 + c11 * q13 + c12 * q23) * invD;
    const oz = (c02 * q03 + c12 * q13 + c22 * q23) * invD;
    const dx = ox - mx, dy = oy - my, dz = oz - mz;
    if (dx * dx + dy * dy + dz * dz <= Math.max(eLen2 * 2.25, 1e-12)) {
      const eo = q00 * ox * ox + 2 * (q01 * ox * oy + q02 * ox * oz + q03 * ox + q12 * oy * oz + q13 * oy + q23 * oz) + q11 * oy * oy + q22 * oz * oz + q33;
      if (Number.isFinite(eo)) {
        const err = eo > 0 ? eo : 0;
        out[0] = err + eLen2 * lenReg; out[1] = err; out[2] = ox; out[3] = oy; out[4] = oz;
        return;
      }
    }
  }
  let bestE = q00 * mx * mx + 2 * (q01 * mx * my + q02 * mx * mz + q03 * mx + q12 * my * mz + q13 * my + q23 * mz) + q11 * my * my + q22 * mz * mz + q33;
  let bx = mx, by = my, bz = mz;
  const e0 = q00 * x0 * x0 + 2 * (q01 * x0 * y0 + q02 * x0 * z0 + q03 * x0 + q12 * y0 * z0 + q13 * y0 + q23 * z0) + q11 * y0 * y0 + q22 * z0 * z0 + q33;
  if (e0 < bestE - 1e-11) { bestE = e0; bx = x0; by = y0; bz = z0; }
  const e1 = q00 * x1 * x1 + 2 * (q01 * x1 * y1 + q02 * x1 * z1 + q03 * x1 + q12 * y1 * z1 + q13 * y1 + q23 * z1) + q11 * y1 * y1 + q22 * z1 * z1 + q33;
  if (e1 < bestE - 1e-11) { bestE = e1; bx = x1; by = y1; bz = z1; }
  const err = bestE > 0 ? bestE : 0;
  out[0] = err + eLen2 * lenReg; out[1] = err; out[2] = bx; out[3] = by; out[4] = bz;
}

// Unrolled 4-ary min-heap siftDown operating on 2 compact L2-hot arrays (hKey + hId)
function qemSiftDown(hKey, hId, idx, size) {
  const k = hKey[idx], id = hId[idx];
  let i = idx;
  while (true) {
    const c0 = (i << 2) + 1;
    if (c0 + 3 < size) {
      let best = c0, bk = hKey[c0];
      const k1 = hKey[c0 + 1]; if (k1 < bk) { bk = k1; best = c0 + 1; }
      const k2 = hKey[c0 + 2]; if (k2 < bk) { bk = k2; best = c0 + 2; }
      const k3 = hKey[c0 + 3]; if (k3 < bk) { bk = k3; best = c0 + 3; }
      if (k <= bk) break;
      hKey[i] = bk; hId[i] = hId[best];
      i = best;
    } else if (c0 < size) {
      let best = c0, bk = hKey[c0];
      for (let c = c0 + 1; c < size; c++) {
        const ck = hKey[c];
        if (ck < bk) { bk = ck; best = c; }
      }
      if (k <= bk) break;
      hKey[i] = bk; hId[i] = hId[best];
      i = best;
      break;
    } else break;
  }
  hKey[i] = k; hId[i] = id;
}

// Fast link-condition-first + normal-flip validation (caches u's pairs in L1 scratch to avoid 2nd list walk)
function qemCanCollapse(wPos, triV, triDead, vtHead, vtTri, vtNext, vBorder, vMark, markId, uTmp, u, v, px, py, pz) {
  const oppMark = markId + 1;
  let sharedTris = 0, vHasOppEdge = false, uCnt = 0;

  // 1. Cheap integer-only link & connectivity pass over u
  let prev = -1, ni = vtHead[u];
  while (ni !== -1) {
    const next = vtNext[ni], t = vtTri[ni];
    if (triDead[t]) {
      if (prev === -1) vtHead[u] = next; else vtNext[prev] = next;
      ni = next; continue;
    }
    prev = ni; ni = next;
    const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
    if (a === v || b === v || c === v) {
      sharedTris++;
      const opp = a !== u && a !== v ? a : (b !== u && b !== v ? b : c);
      vMark[opp] = oppMark;
    } else {
      const x = a === u ? b : a, y = c === u ? b : c;
      if (vMark[x] !== oppMark) vMark[x] = markId;
      if (vMark[y] !== oppMark) vMark[y] = markId;
      if (uCnt >= 254) return false;
      uTmp[uCnt++] = x; uTmp[uCnt++] = y;
    }
  }
  if (sharedTris === 0 || sharedTris > 2 || (vBorder[u] && vBorder[v] && sharedTris > 1)) return false;

  prev = -1; ni = vtHead[v];
  while (ni !== -1) {
    const next = vtNext[ni], t = vtTri[ni];
    if (triDead[t]) { if (prev === -1) vtHead[v] = next; else vtNext[prev] = next; ni = next; continue; }
    prev = ni; ni = next;
    const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
    if (a === u || b === u || c === u) continue;
    const x = a === v ? b : a, y = c === v ? b : c;
    if (vMark[x] === markId || vMark[y] === markId) return false;
    if (sharedTris === 2 && vMark[x] === oppMark && vMark[y] === oppMark) vHasOppEdge = true;
    if (qemTriFlips(wPos, x, y, v, px, py, pz)) return false;
  }

  for (let k = 0; k < uCnt; k += 2) {
    const x = uTmp[k], y = uTmp[k + 1];
    if (vHasOppEdge && vMark[x] === oppMark && vMark[y] === oppMark) return false;
    if (qemTriFlips(wPos, x, y, u, px, py, pz)) return false;
  }
  return true;
}

// Top-level zero-closure QEM multi-LOD chain generator (normalized unit-sphere Float32 quadrics)
function runQemLodChain(vDataIn, vCount0, lod0IdxArr, lod0Tris, objCx, objCy, objCz, objR, maxLodLevels, hasCustomRed, targetReduction, emitLevel) {
  const invR = 1 / Math.max(objR, 1e-6);
  const wPos = new Float32Array(vCount0 * 3);
  const wAttr = new Float32Array(vCount0 * 9);
  for (let i = 0; i < vCount0; i++) {
    const s = i * 12, p = i * 3, a = i * 9;
    wPos[p] = (vDataIn[s] - objCx) * invR; wPos[p + 1] = (vDataIn[s + 1] - objCy) * invR; wPos[p + 2] = (vDataIn[s + 2] - objCz) * invR;
    for (let k = 0; k < 9; k++) wAttr[a + k] = vDataIn[s + 3 + k];
  }

  const triV = new Int32Array(lod0Tris * 3);
  triV.set(lod0IdxArr);
  const triDead = new Uint8Array(lod0Tris);
  const aliveList = new Int32Array(lod0Tris);
  for (let t = 0; t < lod0Tris; t++) aliveList[t] = t;

  const vQ = new Float32Array(vCount0 * 10);
  const vW = new Float32Array(vCount0);
  const vVer = new Uint32Array(vCount0);
  const vDirty = new Uint8Array(vCount0);
  const vBorder = new Uint8Array(vCount0);
  const vOutId = new Int32Array(vCount0);
  for (let i = 0; i < vCount0; i++) vOutId[i] = i;
  const vMark = new Int32Array(vCount0);
  let markId = 1;

  // Pooled singly-linked vertex -> triangle incidence lists (fixed size = 3 * lod0Tris)
  const vtHead = new Int32Array(vCount0).fill(-1);
  const vtTri = new Int32Array(lod0Tris * 3);
  const vtNext = new Int32Array(lod0Tris * 3);
  let vtPtr = 0;

  // Stamped single-array edge hash table (O(1) clear between waves!) + compact 8-byte edge pairs [u, v]
  let htSz = 1024;
  while (htSz < lod0Tris * 3) htSz <<= 1;
  const htMask = htSz - 1;
  const htEdge = new Int32Array(htSz);
  const htStamp = new Uint16Array(htSz);
  let curStamp = 1;

  let eCap = Math.max(256, Math.ceil(lod0Tris * 1.65));
  let eRec = new Int32Array(eCap * 2); // [u, v] (8 B = 8 edges per cache line!)
  let eT = new Int32Array(eCap), eCnt = new Uint8Array(eCap);
  let edgeCount = 0;

  let totalArea = 0;
  for (let t = 0; t < lod0Tris; t++) {
    const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
    vtTri[vtPtr] = t; vtNext[vtPtr] = vtHead[a]; vtHead[a] = vtPtr++;
    vtTri[vtPtr] = t; vtNext[vtPtr] = vtHead[b]; vtHead[b] = vtPtr++;
    vtTri[vtPtr] = t; vtNext[vtPtr] = vtHead[c]; vtHead[c] = vtPtr++;

    const ao = a * 3, bo = b * 3, co = c * 3;
    const ax = wPos[ao], ay = wPos[ao + 1], az = wPos[ao + 2];
    const e1x = wPos[bo] - ax, e1y = wPos[bo + 1] - ay, e1z = wPos[bo + 2] - az;
    const e2x = wPos[co] - ax, e2y = wPos[co + 1] - ay, e2z = wPos[co + 2] - az;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const l = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 1e-14) {
      const inv = 1 / l, ux = nx * inv, uy = ny * inv, uz = nz * inv, d = -(ux * ax + uy * ay + uz * az), area = l * 0.5, w = area > 1e-12 ? area : 1e-12;
      totalArea += area;
      const wx = w * ux, wy = w * uy, wz = w * uz, wd = w * d;
      const q00 = wx * ux, q01 = wx * uy, q02 = wx * uz, q03 = wx * d, q11 = wy * uy, q12 = wy * uz, q13 = wy * d, q22 = wz * uz, q23 = wz * d, q33 = wd * d;
      let q = a * 10;
      vQ[q] += q00; vQ[q + 1] += q01; vQ[q + 2] += q02; vQ[q + 3] += q03; vQ[q + 4] += q11; vQ[q + 5] += q12; vQ[q + 6] += q13; vQ[q + 7] += q22; vQ[q + 8] += q23; vQ[q + 9] += q33; vW[a] += w;
      q = b * 10;
      vQ[q] += q00; vQ[q + 1] += q01; vQ[q + 2] += q02; vQ[q + 3] += q03; vQ[q + 4] += q11; vQ[q + 5] += q12; vQ[q + 6] += q13; vQ[q + 7] += q22; vQ[q + 8] += q23; vQ[q + 9] += q33; vW[b] += w;
      q = c * 10;
      vQ[q] += q00; vQ[q + 1] += q01; vQ[q + 2] += q02; vQ[q + 3] += q03; vQ[q + 4] += q11; vQ[q + 5] += q12; vQ[q + 6] += q13; vQ[q + 7] += q22; vQ[q + 8] += q23; vQ[q + 9] += q33; vW[c] += w;
    }
    for (let ek = 0; ek < 3; ek++) {
      const u0 = ek === 0 ? a : (ek === 1 ? b : c);
      const v0 = ek === 0 ? b : (ek === 1 ? c : a);
      const lo = u0 < v0 ? u0 : v0, hi = u0 < v0 ? v0 : u0;
      let sl = (Math.imul(lo, 73856093) ^ Math.imul(hi, 19349663)) & htMask;
      while (true) {
        if (htStamp[sl] !== curStamp) {
          if (edgeCount >= eCap) {
            eCap <<= 1;
            eRec = growTyped(eRec, edgeCount * 2, eCap * 2);
            eT = growTyped(eT, edgeCount, eCap); eCnt = growTyped(eCnt, edgeCount, eCap);
          }
          const ei = edgeCount++, ro = ei << 1;
          htStamp[sl] = curStamp; htEdge[sl] = ei;
          eRec[ro] = lo; eRec[ro + 1] = hi; eT[ei] = t; eCnt[ei] = 1;
          break;
        }
        const ei = htEdge[sl], ro = ei << 1;
        if (eRec[ro] === lo && eRec[ro + 1] === hi) {
          if (eCnt[ei] < 255) eCnt[ei]++;
          break;
        }
        sl = (sl + 1) & htMask;
      }
    }
  }
  const avgTriArea = Math.max(totalArea / Math.max(1, lod0Tris), 1e-12);
  const lenReg = avgTriArea * 1e-8;

  // Boundary & UV/material seam perpendicular plane penalties
  for (let e = 0; e < edgeCount; e++) {
    if (eCnt[e] !== 1) continue;
    const ro = e << 1, u = eRec[ro], v = eRec[ro + 1], t = eT[e];
    vBorder[u] = 1; vBorder[v] = 1;
    const to = t * 3, a = triV[to] * 3, b = triV[to + 1] * 3, c = triV[to + 2] * 3;
    const ax = wPos[a], ay = wPos[a + 1], az = wPos[a + 2];
    const e1x = wPos[b] - ax, e1y = wPos[b + 1] - ay, e1z = wPos[b + 2] - az;
    const e2x = wPos[c] - ax, e2y = wPos[c + 1] - ay, e2z = wPos[c + 2] - az;
    const tnx = e1y * e2z - e1z * e2y, tny = e1z * e2x - e1x * e2z, tnz = e1x * e2y - e1y * e2x;
    const tl = Math.sqrt(tnx * tnx + tny * tny + tnz * tnz);
    if (tl <= 1e-14) continue;
    const uo = u * 3, vo = v * 3;
    const ux = wPos[uo], uy = wPos[uo + 1], uz = wPos[uo + 2];
    const ex = wPos[vo] - ux, ey = wPos[vo + 1] - uy, ez = wPos[vo + 2] - uz;
    const bnx = ey * tnz - ez * tny, bny = ez * tnx - ex * tnz, bnz = ex * tny - ey * tnx;
    const bl = Math.sqrt(bnx * bnx + bny * bny + bnz * bnz);
    if (bl <= 1e-14) continue;
    const invB = 1 / bl, pnx = bnx * invB, pny = bny * invB, pnz = bnz * invB;
    const bd = -(pnx * ux + pny * uy + pnz * uz), wb = Math.max(tl * 5.0, (ex * ex + ey * ey + ez * ez) * 2.5);
    const wx = wb * pnx, wy = wb * pny, wz = wb * pnz, wd = wb * bd;
    const q00 = wx * pnx, q01 = wx * pny, q02 = wx * pnz, q03 = wx * bd, q11 = wy * pny, q12 = wy * pnz, q13 = wy * bd, q22 = wz * pnz, q23 = wz * bd, q33 = wd * bd;
    let q = u * 10;
    vQ[q] += q00; vQ[q + 1] += q01; vQ[q + 2] += q02; vQ[q + 3] += q03; vQ[q + 4] += q11; vQ[q + 5] += q12; vQ[q + 6] += q13; vQ[q + 7] += q22; vQ[q + 8] += q23; vQ[q + 9] += q33;
    q = v * 10;
    vQ[q] += q00; vQ[q + 1] += q01; vQ[q + 2] += q02; vQ[q + 3] += q03; vQ[q + 4] += q11; vQ[q + 5] += q12; vQ[q + 6] += q13; vQ[q + 7] += q22; vQ[q + 8] += q23; vQ[q + 9] += q33;
  }

  const maxPool = Math.max(edgeCount, 64);
  const eVal = new Float32Array(maxPool * 4), hKey = new Float32Array(maxPool), hId = new Int32Array(maxPool);
  const evOut = new Float64Array(5), uTmp = new Int32Array(256), tmpLodIdx = new Uint32Array(lod0Tris * 3);

  let aliveCount = lod0Tris, aliveTris = lod0Tris, prevTris = lod0Tris, prevLodErr = 0.0;
  let vData = vDataIn, vCount = vCount0;
  let hasInitialEdges = true, hSize = 0, waveVer = 1;

  for (let lod = 1; lod < maxLodLevels && prevTris > 36; lod++) {
    const ratio = hasCustomRed ? Math.pow(targetReduction, lod) : (LOD_RATIOS[lod] ?? Math.pow(targetReduction, lod));
    const targetTris = Math.max(16, Math.round(lod0Tris * ratio));
    if (targetTris >= aliveTris) continue;

    let levelCostSum = 0, levelWeightSum = 0, levelMaxErr = 0, collapsesInLevel = 0;

    // Independent lowest-error QEM waves: persist remaining heap across LOD milestones (0 wasted rebuilds!)
    while (aliveTris > targetTris) {
      let freshWave = false;
      if (hSize === 0) {
        freshWave = true;
        waveVer++;
        let nEdges = 0;
        if (hasInitialEdges) {
          nEdges = edgeCount;
          hasInitialEdges = false;
        } else {
          // Compact aliveList & collect fresh unique undirected edges from surviving triangles
          if (++curStamp >= 65530) { htStamp.fill(0); curStamp = 1; }
          let writeA = 0;
          for (let ai = 0; ai < aliveCount; ai++) {
            const t = aliveList[ai];
            if (triDead[t]) continue;
            aliveList[writeA++] = t;
            const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
            for (let ek = 0; ek < 3; ek++) {
              const u0 = ek === 0 ? a : (ek === 1 ? b : c);
              const v0 = ek === 0 ? b : (ek === 1 ? c : a);
              const lo = u0 < v0 ? u0 : v0, hi = u0 < v0 ? v0 : u0;
              let sl = (Math.imul(lo, 73856093) ^ Math.imul(hi, 19349663)) & htMask;
              while (true) {
                if (htStamp[sl] !== curStamp) {
                  if (nEdges >= maxPool) break;
                  const ei = nEdges++, ro = ei << 1;
                  htStamp[sl] = curStamp; htEdge[sl] = ei;
                  eRec[ro] = lo; eRec[ro + 1] = hi;
                  break;
                }
                const ei = htEdge[sl], ro = ei << 1;
                if (eRec[ro] === lo && eRec[ro + 1] === hi) break;
                sl = (sl + 1) & htMask;
              }
            }
          }
          aliveCount = writeA;
        }
        if (nEdges === 0) break;

        // Score all fresh wave edges via 3x3 QEM + O(E) Floyd 4-ary heapify
        for (let e = 0; e < nEdges; e++) {
          const r2 = e << 1, r4 = e << 2;
          qemEvalEdge(vQ, wPos, eRec[r2], eRec[r2 + 1], lenReg, evOut);
          hKey[e] = evOut[0]; hId[e] = e;
          eVal[r4] = evOut[1]; eVal[r4 + 1] = evOut[2]; eVal[r4 + 2] = evOut[3]; eVal[r4 + 3] = evOut[4];
        }
        hSize = nEdges;
        for (let i = ((hSize - 2) >> 2); i >= 0; i--) qemSiftDown(hKey, hId, i, hSize);
      }

      let collapsesInWave = 0;
      while (aliveTris > targetTris && hSize > 0) {
        const ei = hId[0];
        const last = --hSize;
        if (last > 0) {
          hKey[0] = hKey[last]; hId[0] = hId[last];
          qemSiftDown(hKey, hId, 0, hSize);
        }
        const r2 = ei << 1, u = eRec[r2], v = eRec[r2 + 1];
        // Lazy staleness versioning: skip edges whose endpoints already mutated in this wave
        if (vVer[u] === waveVer || vVer[v] === waveVer) continue;

        const r4 = ei << 2, err = eVal[r4], px = eVal[r4 + 1], py = eVal[r4 + 2], pz = eVal[r4 + 3];
        markId += 2;
        if (markId >= 0x7ffffff0) { vMark.fill(0); markId = 2; }
        if (!qemCanCollapse(wPos, triV, triDead, vtHead, vtTri, vtNext, vBorder, vMark, markId, uTmp, u, v, px, py, pz)) continue;

        // Interpolate vertex normals, UVs (seam-safe) & attributes cleanly on collapse
        const up = u * 3, vp = v * 3, ua = u * 9, va = v * 9;
        const p0x = wPos[up], p0y = wPos[up + 1], p0z = wPos[up + 2];
        const ex = wPos[vp] - p0x, ey = wPos[vp + 1] - p0y, ez = wPos[vp + 2] - p0z;
        const e2 = ex * ex + ey * ey + ez * ez;
        const tP = e2 > 1e-14 ? clamp(((px - p0x) * ex + (py - p0y) * ey + (pz - p0z) * ez) / e2, 0, 1) : 0.5;
        const sP = 1 - tP;

        wPos[up] = px; wPos[up + 1] = py; wPos[up + 2] = pz;
        const nx = wAttr[ua] * sP + wAttr[va] * tP;
        const ny = wAttr[ua + 1] * sP + wAttr[va + 1] * tP;
        const nz = wAttr[ua + 2] * sP + wAttr[va + 2] * tP;
        const nl = len3(nx, ny, nz);
        if (nl > 1e-8) { const invN = 1 / nl; wAttr[ua] = nx * invN; wAttr[ua + 1] = ny * invN; wAttr[ua + 2] = nz * invN; }
        const du = Math.abs(wAttr[va + 3] - wAttr[ua + 3]), dv = Math.abs(wAttr[va + 4] - wAttr[ua + 4]);
        if (du + dv > 1.0) {
          if (tP >= 0.5) { wAttr[ua + 3] = wAttr[va + 3]; wAttr[ua + 4] = wAttr[va + 4]; }
        } else {
          wAttr[ua + 3] = wAttr[ua + 3] * sP + wAttr[va + 3] * tP;
          wAttr[ua + 4] = wAttr[ua + 4] * sP + wAttr[va + 4] * tP;
        }
        wAttr[ua + 5] = wAttr[ua + 5] * sP + wAttr[va + 5] * tP; wAttr[ua + 6] = wAttr[ua + 6] * sP + wAttr[va + 6] * tP;
        wAttr[ua + 7] = wAttr[ua + 7] * sP + wAttr[va + 7] * tP; wAttr[ua + 8] = wAttr[ua + 8] * sP + wAttr[va + 8] * tP;
        const qu = u * 10, qv = v * 10;
        vQ[qu] += vQ[qv]; vQ[qu + 1] += vQ[qv + 1]; vQ[qu + 2] += vQ[qv + 2]; vQ[qu + 3] += vQ[qv + 3]; vQ[qu + 4] += vQ[qv + 4];
        vQ[qu + 5] += vQ[qv + 5]; vQ[qu + 6] += vQ[qv + 6]; vQ[qu + 7] += vQ[qv + 7]; vQ[qu + 8] += vQ[qv + 8]; vQ[qu + 9] += vQ[qv + 9];
        vW[u] += vW[v];
        vBorder[u] |= vBorder[v];
        vDirty[u] = 1;
        vVer[u] = waveVer; vVer[v] = waveVer;

        const wNorm = Math.max(vW[u], avgTriArea * 0.25);
        levelCostSum += err; levelWeightSum += wNorm;
        const unitErr = err / avgTriArea;
        if (unitErr > levelMaxErr) levelMaxErr = unitErr;
        collapsesInLevel++; collapsesInWave++;

        // Splice v's surviving triangles onto u and mark shared triangles dead
        let ni = vtHead[v];
        while (ni !== -1) {
          const next = vtNext[ni], t = vtTri[ni];
          if (!triDead[t]) {
            const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
            if (a === u || b === u || c === u) {
              triDead[t] = 1; aliveTris--;
            } else {
              if (a === v) triV[o] = u;
              else if (b === v) triV[o + 1] = u;
              else triV[o + 2] = u;
              vtNext[ni] = vtHead[u]; vtHead[u] = ni;
            }
          }
          ni = next;
        }
        vtHead[v] = -1;
      }
      if (collapsesInWave === 0 && freshWave) break;
    }

    if (collapsesInLevel === 0 || aliveTris < 4 || aliveTris >= prevTris * 0.96) break;

    // Exact world-space geometric LOD error from normalized QEM RMS displacement (strictly monotonic)
    const rmsDisp = Math.sqrt(levelCostSum / Math.max(levelWeightSum, 1e-18)) * objR;
    const peakDisp = Math.sqrt(levelMaxErr) * objR;
    const qemErr = Math.max(rmsDisp * 2.5, Math.min(peakDisp * 0.48, rmsDisp * 5.0));
    const lodErr = Math.max(prevLodErr * 1.15 + objR * 1e-5, qemErr);
    prevLodErr = lodErr;

    // Compact aliveList & snapshot surviving triangles with copy-on-write immutable vertex pool (0 cracks)
    let kept = 0, writeA = 0;
    for (let ai = 0; ai < aliveCount; ai++) {
      const t = aliveList[ai];
      if (triDead[t]) continue;
      aliveList[writeA++] = t;
      const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
      if (a === b || b === c || c === a) continue;
      const dst = kept++ * 3;
      for (let k = 0; k < 3; k++) {
        const vi = k === 0 ? a : (k === 1 ? b : c);
        if (vDirty[vi]) {
          const nid = vCount++;
          if (vCount * 12 > vData.length) vData = growTyped(vData, nid * 12, vCount * 12);
          const pOff = vi * 3, aOff = vi * 9, dOff = nid * 12;
          vData[dOff] = wPos[pOff] * objR + objCx; vData[dOff + 1] = wPos[pOff + 1] * objR + objCy; vData[dOff + 2] = wPos[pOff + 2] * objR + objCz;
          for (let k = 0; k < 9; k++) vData[dOff + 3 + k] = wAttr[aOff + k];
          vOutId[vi] = nid;
          vDirty[vi] = 0;
        }
        tmpLodIdx[dst + k] = vOutId[vi];
      }
    }
    aliveCount = writeA;
    if (kept < 4) break;
    emitLevel(vData, tmpLodIdx.subarray(0, kept * 3), kept, lod, lodErr);
    prevTris = kept;
  }
  return { vData, vCount };
}

/**
 * Build a Nanite-style spatial 64-triangle meshlet hierarchy + multi-LOD Cluster DAG
 * using Garland-Heckbert Quadric Error Metric (QEM) edge-collapse simplification.
 * Returns zero-copy flat typed arrays ready for direct WebGPU storage buffer upload.
 */
export function buildMeshletHierarchy(mesh, opts = {}) {
  const t0 = performance.now();
  const maxTris = clamp((opts.maxTrisPerMeshlet ?? 64) | 0, 4, 128);
  const maxLodLevels = clamp((opts.maxLodLevels ?? 7) | 0, 1, 8);
  const hasCustomRed = opts.targetReduction !== undefined;
  const targetReduction = clamp(Number(opts.targetReduction ?? 0.5), 0.25, 0.75);

  const pos = mesh?.positions;
  if (!pos || pos.length < 9) throw new Error('buildMeshletHierarchy requires mesh.positions (>= 3 vertices).');
  const vCount0 = (pos.length / 3) | 0;
  let indices = mesh.indices;
  if (!indices || indices.length === 0) {
    indices = new Uint32Array(vCount0);
    for (let i = 0; i < vCount0; i++) indices[i] = i;
  }
  const norms = mesh.normals?.length >= vCount0 * 3 ? mesh.normals : computeSmoothNormals(pos, indices, vCount0);
  const uvs = mesh.uvs?.length >= vCount0 * 2 ? mesh.uvs : null;
  const attrs = mesh.attrs?.length >= vCount0 * 4 ? mesh.attrs : (mesh.attributes?.length >= vCount0 * 4 ? mesh.attributes : null);

  // 1. Flat 12-float/vertex pool + global AABB (pre-sized for QEM LOD chain -> 0 reallocs)
  let vData = new Float32Array(Math.max(64, Math.ceil(vCount0 * 2.1)) * 12), vCount = vCount0;
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let v = 0; v < vCount0; v++) {
    const p3 = v * 3, o = v * 12, x = pos[p3], y = pos[p3 + 1], z = pos[p3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    vData[o] = x; vData[o + 1] = y; vData[o + 2] = z;
    vData[o + 3] = norms[p3]; vData[o + 4] = norms[p3 + 1]; vData[o + 5] = norms[p3 + 2];
    if (uvs) { vData[o + 6] = uvs[v * 2]; vData[o + 7] = uvs[v * 2 + 1]; }
    if (attrs) { const a4 = v * 4; vData[o + 8] = attrs[a4]; vData[o + 9] = attrs[a4 + 1]; vData[o + 10] = attrs[a4 + 2]; vData[o + 11] = attrs[a4 + 3]; }
    else { vData[o + 9] = 1; vData[o + 11] = 1; }
  }
  const invSpanX = 1023 / Math.max(maxX - minX, 1e-6);
  const invSpanY = 1023 / Math.max(maxY - minY, 1e-6);
  const invSpanZ = 1023 / Math.max(maxZ - minZ, 1e-6);

  // 2. LOD 0 Morton Z-Order sorting (30-bit Morton + 3-pass radix sort)
  const rawTriCount = (indices.length / 3) | 0;
  const mortonKeys = new Uint32Array(rawTriCount), triIds = new Uint32Array(rawTriCount);
  let lod0Tris = 0;
  for (let t = 0; t < rawTriCount; t++) {
    const o = t * 3, i0 = indices[o], i1 = indices[o + 1], i2 = indices[o + 2];
    if (i0 === i1 || i1 === i2 || i2 === i0 || i0 >= vCount0 || i1 >= vCount0 || i2 >= vCount0) continue;
    const a = i0 * 12, b = i1 * 12, c = i2 * 12;
    mortonKeys[lod0Tris] = morton3D10(
      (vData[a] + vData[b] + vData[c]) * (1 / 3),
      (vData[a + 1] + vData[b + 1] + vData[c + 1]) * (1 / 3),
      (vData[a + 2] + vData[b + 2] + vData[c + 2]) * (1 / 3),
      minX, minY, minZ, invSpanX, invSpanY, invSpanZ,
    );
    triIds[lod0Tris++] = t;
  }
  const sortedTris = lod0Tris > 1
    ? radixSortMorton(mortonKeys.subarray(0, lod0Tris), triIds.subarray(0, lod0Tris), lod0Tris)
    : triIds.subarray(0, lod0Tris);

  // 3. Slice LOD 0 into <=maxTris meshlets
  let idxData = new Uint32Array(Math.max(256, Math.ceil(lod0Tris * 3 * 2.1))), idxCount = 0;
  const pushTri = (a, b, c) => {
    if (idxCount + 3 > idxData.length) idxData = growTyped(idxData, idxCount, idxCount + 3);
    idxData[idxCount++] = a; idxData[idxCount++] = b; idxData[idxCount++] = c;
  };
  const triNormScratch = new Float32Array(maxTris * 3);
  let mCap = Math.max(64, Math.ceil((lod0Tris / maxTris) * 2.5)), mCount = 0;
  let mDescBuf = new ArrayBuffer(mCap * MESHLET_DESC_BYTES);
  let mF32 = new Float32Array(mDescBuf), mU32 = new Uint32Array(mDescBuf);

  function pushMeshlet(idxOffset, triCount, lodLevel, lodError) {
    const id = mCount++;
    if (mCount > mCap) {
      while (mCap < mCount) mCap <<= 1;
      const nb = new ArrayBuffer(mCap * MESHLET_DESC_BYTES);
      new Uint8Array(nb).set(new Uint8Array(mDescBuf, 0, id * MESHLET_DESC_BYTES));
      mDescBuf = nb; mF32 = new Float32Array(nb); mU32 = new Uint32Array(nb);
    }
    const o = id * 20;
    computeClusterBoundsAndCone(vData, idxData, idxOffset, triCount, triNormScratch, mF32, o);
    mF32[o + 12] = lodError; mF32[o + 13] = ROOT_PARENT_ERROR; mF32[o + 14] = lodLevel; mF32[o + 15] = 0;
    mU32[o + 16] = idxOffset; mU32[o + 17] = triCount; mU32[o + 18] = 0; mU32[o + 19] = id;
    return id;
  }

  const perLodMeshlets = [], perLodTriangles = [], lodRanges = [];
  const objCx = (minX + maxX) * 0.5, objCy = (minY + maxY) * 0.5, objCz = (minZ + maxZ) * 0.5;
  let objR2 = 0;
  for (let v = 0; v < vCount0; v++) {
    const o = v * 12, dx = vData[o] - objCx, dy = vData[o + 1] - objCy, dz = vData[o + 2] - objCz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > objR2) objR2 = d2;
  }
  const objR = Math.max(Math.sqrt(objR2) * 1.0002 + 1e-5, 1e-4);

  function emitLevelMeshlets(triIdxArr, triCount, lodLevel, lodError, preSorted = false) {
    const startM = mCount;
    let sorted = null;
    if (!preSorted && triCount > 1) {
      const keys = new Uint32Array(triCount), tids = new Uint32Array(triCount);
      for (let t = 0; t < triCount; t++) {
        const o = t * 3, a = triIdxArr[o] * 12, b = triIdxArr[o + 1] * 12, c = triIdxArr[o + 2] * 12;
        keys[t] = morton3D10(
          (vData[a] + vData[b] + vData[c]) * (1 / 3), (vData[a + 1] + vData[b + 1] + vData[c + 1]) * (1 / 3), (vData[a + 2] + vData[b + 2] + vData[c + 2]) * (1 / 3),
          minX, minY, minZ, invSpanX, invSpanY, invSpanZ,
        );
        tids[t] = t;
      }
      sorted = radixSortMorton(keys, tids, triCount);
    }
    for (let start = 0; start < triCount; start += maxTris) {
      const tc = Math.min(maxTris, triCount - start), idxOff = idxCount;
      for (let k = 0; k < tc; k++) {
        const to = (sorted ? sorted[start + k] : start + k) * 3;
        pushTri(triIdxArr[to], triIdxArr[to + 1], triIdxArr[to + 2]);
      }
      const mo = pushMeshlet(idxOff, tc, lodLevel, lodError) * 20;
      mF32[mo + 4] = objCx; mF32[mo + 5] = objCy; mF32[mo + 6] = objCz; mF32[mo + 7] = objR;
    }
    const cnt = mCount - startM;
    perLodMeshlets.push(cnt); perLodTriangles.push(triCount);
    lodRanges.push({ start: startM, count: cnt, minErr: lodError, maxParentErr: ROOT_PARENT_ERROR });
  }

  // Emit LOD 0 (100% original geometry, 0 error)
  const lod0IdxArr = new Uint32Array(lod0Tris * 3);
  for (let t = 0; t < lod0Tris; t++) {
    const to = sortedTris[t] * 3;
    lod0IdxArr[t * 3] = indices[to]; lod0IdxArr[t * 3 + 1] = indices[to + 1]; lod0IdxArr[t * 3 + 2] = indices[to + 2];
  }
  emitLevelMeshlets(lod0IdxArr, lod0Tris, 0, 0.0, true);

  // 4. True Garland-Heckbert QEM Edge-Collapse LOD Chain (LOD 1 .. maxLodLevels - 1)
  if (maxLodLevels > 1 && lod0Tris > 36) {
    const qRes = runQemLodChain(
      vData, vCount0, lod0IdxArr, lod0Tris, objCx, objCy, objCz, objR,
      maxLodLevels, hasCustomRed, targetReduction,
      (curVData, lodIdx, kept, lod, lodErr) => {
        vData = curVData;
        const prevRange = lodRanges[lodRanges.length - 1];
        prevRange.maxParentErr = lodErr;
        for (let k = 0; k < prevRange.count; k++) mF32[(prevRange.start + k) * 20 + 13] = lodErr;
        emitLevelMeshlets(lodIdx, kept, lod, lodErr);
      },
    );
    vData = qRes.vData;
    vCount = qRes.vCount;
  }

  const finalDescBuf = mDescBuf.slice(0, mCount * MESHLET_DESC_BYTES);
  return {
    vertexData: vData.subarray(0, vCount * 12),
    triangleIndices: idxData.subarray(0, idxCount),
    meshletDescriptorBuffer: finalDescBuf,
    meshletDescriptors: new Float32Array(finalDescBuf),
    meshletDescriptorsU32: new Uint32Array(finalDescBuf),
    maxTrisPerMeshlet: maxTris,
    lodRanges,
    bounds: {
      min: [minX, minY, minZ], max: [maxX, maxY, maxZ],
      center: [objCx, objCy, objCz],
      radius: objR,
    },
    stats: {
      totalTriangles: perLodTriangles.reduce((a, b) => a + b, 0),
      lod0Triangles: lod0Tris, lod0Meshlets: perLodMeshlets[0] ?? 0,
      totalMeshlets: mCount, lodLevels: perLodMeshlets.length,
      perLodMeshlets, perLodTriangles, vertexCount: vCount,
      buildMs: Number((performance.now() - t0).toFixed(2)),
    },
  };
}

// ============================================================================
// Standalone Matrix / Frustum / Instance / Material Helpers
// ============================================================================

function mat4FromTRS(pos = [0, 0, 0], rot = [0, 0, 0], scale = [1, 1, 1], quat = null) {
  const s = typeof scale === 'number' ? [scale, scale, scale] : scale;
  let qx, qy, qz, qw;
  if (quat) [qx, qy, qz, qw] = quat;
  else {
    const cx = Math.cos((rot[0] ?? 0) * 0.5), sx = Math.sin((rot[0] ?? 0) * 0.5);
    const cy = Math.cos((rot[1] ?? 0) * 0.5), sy = Math.sin((rot[1] ?? 0) * 0.5);
    const cz = Math.cos((rot[2] ?? 0) * 0.5), sz = Math.sin((rot[2] ?? 0) * 0.5);
    qx = sx * cy * cz + cx * sy * sz; qy = cx * sy * cz - sx * cy * sz;
    qz = cx * cy * sz - sx * sy * cz; qw = cx * cy * cz + sx * sy * sz;
  }
  const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
  const xx = qx * x2, xy = qx * y2, xz = qx * z2, yy = qy * y2, yz = qy * z2, zz = qz * z2;
  const wx = qw * x2, wy = qw * y2, wz = qw * z2;
  const sx = s[0] ?? 1, sy = s[1] ?? 1, sz = s[2] ?? 1;
  return new Float32Array([
    (1 - yy - zz) * sx, (xy + wz) * sx, (xz - wy) * sx, 0,
    (xy - wz) * sy, (1 - xx - zz) * sy, (yz + wx) * sy, 0,
    (xz + wy) * sz, (yz - wx) * sz, (1 - xx - yy) * sz, 0,
    pos[0] ?? 0, pos[1] ?? 0, pos[2] ?? 0, 1,
  ]);
}

function buildReversedZViewProj(camera, width, height) {
  const pos = camera.pos ?? camera.position ?? camera.eye ?? [0, 3, 10];
  const tgt = camera.target ?? camera.lookAt ?? [0, 0, 0], up = camera.up ?? [0, 1, 0];
  const rawFov = camera.fovY ?? camera.fov ?? 48, fovRad = rawFov > 3.2 ? rawFov * (Math.PI / 180) : rawFov;
  const supplied = camera.viewProjReversedZ ?? camera.viewProj;
  if (supplied) return { vp: supplied, camPos: pos, fovRad };
  let zx = pos[0] - tgt[0], zy = pos[1] - tgt[1], zz = pos[2] - tgt[2], l = len3(zx, zy, zz) || 1;
  zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = len3(xx, xy, xz);
  if (l < 1e-8) { xx = 1; xy = 0; xz = 0; } else { xx /= l; xy /= l; xz /= l; }
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const tx = -(xx * pos[0] + xy * pos[1] + xz * pos[2]), ty = -(yx * pos[0] + yy * pos[1] + yz * pos[2]), tz = -(zx * pos[0] + zy * pos[1] + zz * pos[2]);
  const near = camera.near ?? 0.05, far = camera.far ?? 1500, f = 1 / Math.tan(fovRad * 0.5), fa = f / (Math.max(1, width) / Math.max(1, height));
  const p10 = near / (far - near), p14 = (far * near) / (far - near);
  return {
    vp: new Float32Array([fa * xx, f * yx, p10 * zx, -zx, fa * xy, f * yy, p10 * zy, -zy, fa * xz, f * yz, p10 * zz, -zz, fa * tx, f * ty, p10 * tz + p14, -tz]),
    camPos: pos, fovRad,
  };
}

function extractFrustumPlanesRZ(vp, out) {
  const wp = (i, a, b, c, d) => {
    const inv = 1 / (len3(a, b, c) || 1), o = i * 4;
    out[o] = a * inv; out[o + 1] = b * inv; out[o + 2] = c * inv; out[o + 3] = d * inv;
  };
  wp(0, vp[3] + vp[0], vp[7] + vp[4], vp[11] + vp[8], vp[15] + vp[12]);
  wp(1, vp[3] - vp[0], vp[7] - vp[4], vp[11] - vp[8], vp[15] - vp[12]);
  wp(2, vp[3] + vp[1], vp[7] + vp[5], vp[11] + vp[9], vp[15] + vp[13]);
  wp(3, vp[3] - vp[1], vp[7] - vp[5], vp[11] - vp[9], vp[15] - vp[13]);
  wp(4, vp[2], vp[6], vp[10], vp[14]);
  wp(5, vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]);
}

function pack4x8Unorm(a, b, c, d) {
  return (
    (Math.round(clamp(a, 0, 1) * 255) & 255) |
    ((Math.round(clamp(b, 0, 1) * 255) & 255) << 8) |
    ((Math.round(clamp(c, 0, 1) * 255) & 255) << 16) |
    ((Math.round(clamp(d, 0, 1) * 255) & 255) << 24)
  ) >>> 0;
}

function parseColorLin(inp, fb = [0.76, 0.78, 0.82], hdr = false) {
  if (inp == null) return fb;
  if (typeof inp === 'number') return [((inp >> 16) & 255) / 255, ((inp >> 8) & 255) / 255, (inp & 255) / 255].map(srgbToLin);
  if (typeof inp === 'string') {
    let s = inp.trim().replace(/^#/, '');
    if (s.length === 3) s = s[0] + s[0] + s[1] + s[1] + s[2] + s[2];
    if (s.length >= 6) return parseColorLin(parseInt(s.slice(0, 6), 16), fb);
  }
  if (typeof inp === 'object' && inp.length >= 3) {
    const c = [+inp[0], +inp[1], +inp[2]];
    return (!hdr && (c[0] > 1.01 || c[1] > 1.01 || c[2] > 1.01)) ? c.map((v) => srgbToLin(clamp(v, 0, 255) / 255)) : c;
  }
  return fb;
}

function packInstancesBatch(assets, assetStarts, list, hasOwnMats = false) {
  const arr = Array.isArray(list) && list.length > 0 ? list : [{}];
  const buf = new ArrayBuffer(arr.length * MESHLET_INSTANCE_BYTES);
  const f32 = new Float32Array(buf), u32 = new Uint32Array(buf);
  let work = 0, lod0Tris = 0;
  for (let i = 0; i < arr.length; i++) {
    const inst = arr[i], aIdx = clamp((inst?.assetIndex ?? 0) | 0, 0, assets.length - 1);
    const mc = assets[aIdx].stats.totalMeshlets;
    lod0Tris += assets[aIdx].stats.lod0Triangles;
    const m = inst?.matrix ?? mat4FromTRS(inst?.pos ?? inst?.position, inst?.rot ?? inst?.rotation, inst?.scale ?? [1, 1, 1], inst?.quat);
    const o = i * 24;
    const s0 = len3(m[0], m[1], m[2]), s1 = len3(m[4], m[5], m[6]), s2 = len3(m[8], m[9], m[10]);
    const maxS = Math.max(s0, s1, s2, 1e-6), minS = Math.min(s0, s1, s2);
    const det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) + m[8] * (m[1] * m[6] - m[2] * m[5]);
    const hasExplicitMat = inst?.materialId != null || inst?.materialIndex != null;
    const matId = (inst?.materialId ?? inst?.materialIndex ?? 0) >>> 0;
    const hasCol = inst?.color != null || inst?.baseColor != null || inst?.albedo != null;
    const hasRough = inst?.roughness != null;
    const hasMetal = inst?.metallic != null || inst?.metalness != null;
    const col = hasCol ? parseColorLin(inst.color ?? inst.baseColor ?? inst.albedo) : [1, 1, 1];
    const rough = hasRough ? clamp(Number(inst.roughness), 0.03, 0.98) : 0.42;
    const metal = hasMetal ? clamp(Number(inst.metallic ?? inst.metalness), 0, 1) : 0.0;
    const flags =
      ((det < 0 || minS / maxS < 0.985 || inst?.disableConeCull) ? 1 : 0) |
      (hasCol ? 2 : 0) | (hasRough ? 4 : 0) | (hasMetal ? 8 : 0) |
      (!hasOwnMats && !hasExplicitMat && (hasCol || hasRough || hasMetal) ? 16 : 0);
    f32.set([m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14], maxS, inst?.errorScale ?? 1, inst?.lodBias ?? 0, 0], o);
    u32.set([
      assetStarts[aIdx], mc, matId, (inst?.pickId ?? (i + 1)) >>> 0,
      pack4x8Unorm(col[0], col[1], col[2], rough),
      pack4x8Unorm(metal, 0, 0, 0),
      flags, aIdx,
    ], o + 16);
    work += mc;
  }
  return { buf, f32, u32, count: arr.length, totalWork: work, lod0Tris, list: arr };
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

function packMaterialGpu160(desc, out, o = 0, customLayerMap = null) {
  const m = desc || {}, bc = parseColorLin(m.baseColor ?? m.color ?? m.albedo);
  const em = parseColorLin(m.emissive, [0, 0, 0], true);
  const wc = parseColorLin(m.edgeWearColor ?? m.wearColor, bc.map((c) => Math.min(1, c * 1.32 + 0.1)));
  const tri = m.triplanar;
  const triW = typeof tri === 'boolean' ? (tri ? 1 : 0) : (m.triplanarWeight ?? tri ?? 0);
  const flags = (m.flags ?? 0) | (m._extFlags ?? 0), isExt = (flags & 1) !== 0;
  const layer = resolveTextureLayer(m._extLayer ?? m.texture ?? m.textureLayer ?? m.pbrLayer ?? m.layer, customLayerMap);
  out.set([
    bc[0], bc[1], bc[2], clamp(m.roughness ?? 0.42, 0.03, 0.98),
    clamp(m.metallic ?? m.metalness ?? 0.15, 0, 1), clamp(m.clearcoat ?? 0, 0, 1), clamp(m.clearcoatRoughness ?? 0.08, 0.02, 1), Math.max(1, m.ior ?? 1.5),
    em[0], em[1], em[2], m.emissiveIntensity ?? m.emissiveStrength ?? (m.emissive != null ? 1 : 0),
    layer, m.uvScale ?? m.tiling ?? 1, triW, m.normalStrength ?? m.bumpStrength ?? m.normalTexture?.scale ?? 1,
    m.edgeWear ?? m.curvatureWear ?? (isExt ? 0 : 0.32), m.cavityDarken ?? m.cavityAO ?? (isExt ? 0 : 0.62), m.edgeWearRoughDelta ?? -0.16, m.aoStrength ?? 0.85,
    wc[0], wc[1], wc[2], clamp(m.anisotropy ?? 0, -0.95, 0.95),
    typeof m.anisoMode === 'number' ? m.anisoMode : 0, m.anisoAngle ?? 0, m.shorelineWetness ?? m.wetness ?? 0, m.moss ?? m.mossTop ?? 0,
    clamp(m.transmission ?? 0, 0, 1), Math.max(0.001, m.thickness ?? 0.05), clamp(m.dispersion ?? 0, 0, 0.18), clamp(m.alphaCutoff ?? 0, 0, 1),
    0, 0, 0, clamp(m.sss ?? m.sssWrap ?? 0, 0, 1), m.wind ?? 0, m.windFreq ?? 1.25, m.doubleSided ? 1 : 0, flags,
  ], o);
}

// ============================================================================
// CPU Reference Evaluator (1:1 Mirror of MESHLET_CULL_WGSL: Frustum -> LOD -> Cone)
// ============================================================================

export function evaluateMeshletCutCPU(assetOrAssets, instances = [{}], camera = {}, opts = {}) {
  const assets = Array.isArray(assetOrAssets) ? assetOrAssets : [assetOrAssets];
  const width = camera.width ?? opts.width ?? 1280, height = camera.height ?? opts.height ?? 720;
  const { vp, camPos, fovRad } = buildReversedZViewProj(camera, width, height);
  const planes = new Float32Array(24);
  extractFrustumPlanesRZ(vp, planes);

  const projScale = height / (2 * Math.tan(fovRad * 0.5));
  const thresh = Math.max(0, Number(opts.errorThresholdPx ?? 1.5));
  const useFrustum = opts.enableFrustumCull !== false, useCone = opts.enableConeCull !== false, useLod = opts.enableLodCut !== false;
  const forcedLod = opts.forcedLod !== undefined ? (opts.forcedLod | 0) : -1;
  const maxDrawDist = Math.max(0, Number(opts.maxDrawDist ?? 0));

  const assetStarts = new Uint32Array(assets.length);
  let cursorM = 0, maxLods = 1;
  for (let a = 0; a < assets.length; a++) {
    assetStarts[a] = cursorM; cursorM += assets[a].stats.totalMeshlets;
    if (assets[a].stats.lodLevels > maxLods) maxLods = assets[a].stats.lodLevels;
  }
  const batch = packInstancesBatch(assets, assetStarts, instances);
  const iF32 = batch.f32, iU32 = batch.u32;

  const visible = [], perLodVisible = new Array(maxLods).fill(0), perLodTriangles = new Array(maxLods).fill(0);
  let visibleTriangles = 0, culledFrustum = 0, culledCone = 0, culledLod = 0;

  for (let ii = 0; ii < batch.count; ii++) {
    const aIdx = clamp((batch.list[ii]?.assetIndex ?? 0) | 0, 0, assets.length - 1);
    const asset = assets[aIdx], mF = asset.meshletDescriptors, mU = asset.meshletDescriptorsU32;
    const mc = asset.stats.totalMeshlets, maxAssetLod = Math.max(0, asset.stats.lodLevels - 1), io = ii * 24;
    const m00 = iF32[io], m01 = iF32[io + 1], m02 = iF32[io + 2], tx = iF32[io + 3];
    const m10 = iF32[io + 4], m11 = iF32[io + 5], m12 = iF32[io + 6], ty = iF32[io + 7];
    const m20 = iF32[io + 8], m21 = iF32[io + 9], m22 = iF32[io + 10], tz = iF32[io + 11];
    const bScale = iF32[io + 12], errScale = bScale * iF32[io + 13], noConeInst = (iU32[io + 22] & 1) !== 0;

    for (let mi = 0; mi < mc; mi++) {
      const mo = mi * 20;
      const wx = m00 * mF[mo] + m01 * mF[mo + 1] + m02 * mF[mo + 2] + tx;
      const wy = m10 * mF[mo] + m11 * mF[mo + 1] + m12 * mF[mo + 2] + ty;
      const wz = m20 * mF[mo] + m21 * mF[mo + 1] + m22 * mF[mo + 2] + tz;
      const wr = mF[mo + 3] * bScale;

      if (useFrustum) {
        let out = false;
        for (let p = 0; p < 6; p++) if (planes[p * 4] * wx + planes[p * 4 + 1] * wy + planes[p * 4 + 2] * wz + planes[p * 4 + 3] < -wr) { out = true; break; }
        if (out) { culledFrustum++; continue; }
      }
      const dx = wx - camPos[0], dy = wy - camPos[1], dz = wz - camPos[2], dist = len3(dx, dy, dz);
      if (maxDrawDist > 0 && dist - wr > maxDrawDist) { culledFrustum++; continue; }

      const lodLevel = Math.round(mF[mo + 14]);
      if (useLod) {
        if (forcedLod >= 0) { if (lodLevel !== Math.min(forcedLod, maxAssetLod)) { culledLod++; continue; } }
        else {
          const wpx = m00 * mF[mo + 4] + m01 * mF[mo + 5] + m02 * mF[mo + 6] + tx;
          const wpy = m10 * mF[mo + 4] + m11 * mF[mo + 5] + m12 * mF[mo + 6] + ty;
          const wpz = m20 * mF[mo + 4] + m21 * mF[mo + 5] + m22 * mF[mo + 6] + tz;
          const pDist = len3(wpx - camPos[0], wpy - camPos[1], wpz - camPos[2]);
          const errPx = (mF[mo + 12] * errScale / Math.max(dist - wr, 0.05)) * projScale;
          const parentErrPx = (mF[mo + 13] * errScale / Math.max(pDist - mF[mo + 7] * bScale, 0.05)) * projScale;
          if (!(errPx <= thresh && parentErrPx > thresh)) { culledLod++; continue; }
        }
      } else if (lodLevel !== 0) { culledLod++; continue; }

      const cutoff = mF[mo + 11];
      if (useCone && !noConeInst && cutoff < 1.5) {
        const ax0 = mF[mo + 8], ay0 = mF[mo + 9], az0 = mF[mo + 10];
        const wax = m00 * ax0 + m01 * ay0 + m02 * az0, way = m10 * ax0 + m11 * ay0 + m12 * az0, waz = m20 * ax0 + m21 * ay0 + m22 * az0;
        if ((dx * wax + dy * way + dz * waz) / (len3(wax, way, waz) || 1) > cutoff * dist + wr) { culledCone++; continue; }
      }

      const tc = mU[mo + 17];
      visible.push({ instanceIndex: ii, meshletIndex: assetStarts[aIdx] + mi, localMeshletIndex: mi, lodLevel, triCount: tc });
      visibleTriangles += tc; perLodVisible[lodLevel]++; perLodTriangles[lodLevel] += tc;
    }
  }

  return {
    visible, totalClusters: batch.totalWork, visibleClusters: visible.length, visibleTriangles, lod0Triangles: batch.lod0Tris,
    culledFrustum, culledCone, culledLod,
    cullPercent: batch.totalWork > 0 ? Number((((batch.totalWork - visible.length) / batch.totalWork) * 100).toFixed(2)) : 0,
    perLodVisible, perLodTriangles,
  };
}

// ============================================================================
// Baseline WebGPU 1.0 WGSL Shaders (QEM + Full PBR + Shadows + Hi-Z Pyramid)
// ============================================================================

const SHARED_WGSL = `struct MeshletDesc{bounds:vec4f,parentBounds:vec4f,cone:vec4f,errors:vec4f,mdata:vec4u};struct MeshletInstanceGpu{m0:vec4f,m1:vec4f,m2:vec4f,params:vec4f,mdata:vec4u,work:vec4u};struct MeshletVertexPacked{v0:vec4f,v1:vec4f,v2:vec4f};fn mNorm(v:vec3f,fb:vec3f)->vec3f{let d=dot(v,v);return select(fb,v*inverseSqrt(d),d>1e-10);}fn mXPos(i:MeshletInstanceGpu,p:vec3f)->vec3f{let q=vec4f(p,1.0);return vec3f(dot(i.m0,q),dot(i.m1,q),dot(i.m2,q));}fn mXDir(i:MeshletInstanceGpu,v:vec3f)->vec3f{return mNorm(vec3f(dot(i.m0.xyz,v),dot(i.m1.xyz,v),dot(i.m2.xyz,v)),vec3f(0.0,1.0,0.0));}fn mXNorm(i:MeshletInstanceGpu,n:vec3f)->vec3f{let a=i.m0.xyz;let b=i.m1.xyz;let c=i.m2.xyz;let x=cross(b,c);let y=cross(c,a);let z=cross(a,b);return mNorm(vec3f(dot(x,n),dot(y,n),dot(z,n))*select(1.0,-1.0,dot(a,x)<0.0),vec3f(0.0,1.0,0.0));}`;

const CULL_HDR = `${SHARED_WGSL}struct MCU{planes:array<vec4f,6>,cam:vec4f,cp:vec4f,cnt:vec4u,ex:vec4u,pvp:mat4x4f,hz:vec4f};struct MIS{vc:u32,ic:atomic<u32>,fv:u32,fi:u32,st:array<atomic<u32>,12>};@group(0)@binding(0)var<uniform>u_cull:MCU;fn mFrust(c:vec3f,r:f32)->bool{if((u_cull.cnt.w&1u)!=0u){for(var p=0u;p<6u;p++){let pl=u_cull.planes[p];if(dot(pl.xyz,c)+pl.w<-r){return true;}}}return false;}`;

const HIZ_TEST_WGSL = `fn isHiZOccluded(c:vec3f,r:f32)->bool{if(u_cull.hz.w<0.5){return false;}let vp=u_cull.pvp;let cc=vp*vec4f(c,1.0);if(cc.w-r<=max(u_cull.cp.w,0.05)*1.15){return false;}let fw=mNorm(vec3f(vp[0].w,vp[1].w,vp[2].w),vec3f(0.0,0.0,-1.0));let nc=vp*vec4f(c-fw*r,1.0);if(nc.w<=1e-4){return false;}let nz=nc.z/nc.w;if(nz>=1.0){return false;}let rx=mNorm(cross(fw,select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(fw.y)>0.95)),vec3f(1.0,0.0,0.0));let ux=cross(rx,fw);let dR=vp*vec4f(rx*r,0.0);let dU=vp*vec4f(ux*r,0.0);let dF=vp*vec4f(fw*r,0.0);var mn=vec2f(2.0);var mx=vec2f(-1.0);for(var i=0u;i<8u;i++){let p=cc+dR*select(-1.0,1.0,(i&1u)!=0u)+dU*select(-1.0,1.0,(i&2u)!=0u)+dF*select(-1.0,1.0,(i&4u)!=0u);if(p.w<=1e-4){return false;}let nd=p.xy/p.w;let u=vec2f(nd.x*0.5+0.5,0.5-nd.y*0.5);mn=min(mn,u);mx=max(mx,u);}if(mn.x<0.0||mx.x>1.0||mn.y<0.0||mx.y>1.0){return false;}let hw=u_cull.hz.x;let hh=u_cull.hz.y;let mU=u32(clamp(ceil(log2(max(max((mx.x-mn.x)*hw,(mx.y-mn.y)*hh)*1.001,1.0))),0.0,u_cull.hz.z));let mI=i32(mU);let mw=max(1,i32(hw)>>mU);let mh=max(1,i32(hh)>>mU);let md=vec2i(mw,mh)-vec2i(1);let mf=vec2f(f32(mw),f32(mh));let a=clamp(vec2i(floor(mn*mf)),vec2i(0),md);let b=clamp(vec2i(floor(mx*mf)),vec2i(0),md);return nz<min(min(textureLoad(hiZTex,a,mI).x,textureLoad(hiZTex,vec2i(b.x,a.y),mI).x),min(textureLoad(hiZTex,vec2i(a.x,b.y),mI).x,textureLoad(hiZTex,b,mI).x))-1e-4;}`;

const HIZ_HDR = `struct HZ{sw:u32,sh:u32,dw:u32,dh:u32};@group(0)@binding(0)var<uniform>u:HZ;@group(0)@binding(2)var dst:texture_storage_2d<r32float,write>;`;

export const HIZ_COPY_WGSL = `${HIZ_HDR}@group(0)@binding(1)var src:texture_depth_2d;@compute @workgroup_size(8,8,1)fn cs_hiz_copy(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.dw||g.y>=u.dh){return;}let dw=max(u.dw,1u);let dh=max(u.dh,1u);let x0=(g.x*u.sw)/dw;let x1=min(max(x0+1u,((g.x+1u)*u.sw+dw-1u)/dw),u.sw);let y0=(g.y*u.sh)/dh;let y1=min(max(y0+1u,((g.y+1u)*u.sh+dh-1u)/dh),u.sh);var d=1.0;for(var y=y0;y<y1;y++){for(var x=x0;x<x1;x++){d=min(d,textureLoad(src,vec2i(i32(x),i32(y)),0));}}textureStore(dst,vec2i(g.xy),vec4f(d,0.0,0.0,1.0));}`;

export const HIZ_DOWN_WGSL = `${HIZ_HDR}@group(0)@binding(1)var src:texture_2d<f32>;@compute @workgroup_size(8,8,1)fn cs_hiz_down(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.dw||g.y>=u.dh){return;}let b=vec2i(g.xy)*2;let m=vec2i(max(i32(u.sw)-1,0),max(i32(u.sh)-1,0));textureStore(dst,vec2i(g.xy),vec4f(min(min(textureLoad(src,min(b,m),0).x,textureLoad(src,min(b+vec2i(1,0),m),0).x),min(textureLoad(src,min(b+vec2i(0,1),m),0).x,textureLoad(src,min(b+vec2i(1,1),m),0).x)),0.0,0.0,1.0));}`;

export const MESHLET_OBJECT_CULL_WGSL = `${CULL_HDR}struct ALI{bounds:vec4f,info:vec4u,lods:array<vec4f,8>};struct DC{x:u32,y:u32,z:u32,tt:atomic<u32>};@group(0)@binding(1)var<storage,read>insts:array<MeshletInstanceGpu>;@group(0)@binding(2)var<storage,read>ais:array<ALI>;@group(0)@binding(3)var<storage,read_write>wq:array<vec4u>;@group(0)@binding(4)var<storage,read_write>cd:DC;@group(0)@binding(5)var<storage,read_write>da:MIS;@group(0)@binding(6)var hiZTex:texture_2d<f32>;${HIZ_TEST_WGSL}@compute @workgroup_size(1)fn cs_reset_meshlets(){da.vc=max(u_cull.ex.x,3u);atomicStore(&da.ic,0u);da.fv=0u;da.fi=0u;cd.x=0u;cd.y=1u;cd.z=1u;atomicStore(&cd.tt,0u);for(var k=0u;k<12u;k++){atomicStore(&da.st[k],0u);}}@compute @workgroup_size(64)fn cs_cull_objects(@builtin(global_invocation_id)id:vec3u,@builtin(num_workgroups)nwg:vec3u){let ii=id.y*(nwg.x*64u)+id.x;if(ii>=u_cull.cnt.y){return;}let i=insts[ii];let am=ais[i.work.w];let bS=i.params.x;let fl=u_cull.cnt.w;let wC=mXPos(i,am.bounds.xyz);let wR=am.bounds.w*bS;if(mFrust(wC,wR)){atomicAdd(&da.st[1],am.info.y);return;}let ds=length(wC-u_cull.cam.xyz);let ps=u_cull.cam.w;if((u_cull.cp.y>0.0&&ds-wR>u_cull.cp.y)||((fl&1u)!=0u&&(wR/max(ds,0.05))*ps<0.45)){atomicAdd(&da.st[1],am.info.y);return;}if(isHiZOccluded(wC,wR)){atomicAdd(&da.st[8],am.info.y);return;}let lc=min(am.info.x,8u);let qc=u_cull.ex.y;let es=bS*i.params.y;let th=u_cull.cp.x;var sel=0u;if((fl&4u)!=0u){if((fl&8u)!=0u){sel=min((fl>>4u)&15u,lc-1u);}else{let dS=max(ds-wR,0.05);for(var l=lc;l>0u;l--){let ix=l-1u;if((am.lods[ix].z*es/dS)*ps<=th){sel=ix;break;}}}}let lr=am.lods[sel];let cn=u32(lr.y);if(am.info.y>cn){atomicAdd(&da.st[3],am.info.y-cn);}if(cn==0u){return;}let nT=(cn+63u)>>6u;let bs=atomicAdd(&cd.tt,nT);let gs=u32(lr.x);for(var t=0u;t<nT;t++){let sl=bs+t;if(sl<qc){wq[sl]=vec4u(ii,gs+t*64u,min(64u,cn-t*64u),sel);}}}@compute @workgroup_size(1)fn cs_prep_dispatch(){let tot=min(atomicLoad(&cd.tt),u_cull.ex.y);cd.z=1u;if(tot<=65535u){cd.x=tot;cd.y=1u;}else{cd.x=65535u;cd.y=(tot+65534u)/65535u;}}`;

export const MESHLET_CULL_WGSL = `${CULL_HDR}struct DRO{x:u32,y:u32,z:u32,tt:u32};@group(0)@binding(1)var<storage,read>ms:array<MeshletDesc>;@group(0)@binding(2)var<storage,read>insts:array<MeshletInstanceGpu>;@group(0)@binding(3)var<storage,read>wq:array<vec4u>;@group(0)@binding(4)var<storage,read>cd:DRO;@group(0)@binding(5)var<storage,read_write>vl:array<vec2u>;@group(0)@binding(6)var<storage,read_write>da:MIS;@group(0)@binding(7)var hiZTex:texture_2d<f32>;${HIZ_TEST_WGSL}@compute @workgroup_size(64)fn cs_cull_meshlets(@builtin(workgroup_id)wid:vec3u,@builtin(local_invocation_id)lid:vec3u,@builtin(num_workgroups)nwg:vec3u){let ti=wid.y*nwg.x+wid.x;if(ti>=min(cd.tt,u_cull.ex.y)){return;}let tl=wq[ti];if(lid.x>=tl.z){return;}let ii=tl.x;let mi=tl.y+lid.x;let i=insts[ii];let m=ms[mi];let wC=mXPos(i,m.bounds.xyz);let wR=m.bounds.w*i.params.x;let fl=u_cull.cnt.w;if(mFrust(wC,wR)){atomicAdd(&da.st[1],1u);return;}let toC=wC-u_cull.cam.xyz;let ds=length(toC);if(u_cull.cp.y>0.0&&ds-wR>u_cull.cp.y){atomicAdd(&da.st[1],1u);return;}if((fl&2u)!=0u&&(i.work.z&1u)==0u&&m.cone.w<1.5&&dot(toC,mXDir(i,m.cone.xyz))>m.cone.w*ds+wR){atomicAdd(&da.st[2],1u);return;}if(isHiZOccluded(wC,wR)){atomicAdd(&da.st[8],1u);return;}let sl=atomicAdd(&da.ic,1u);if(sl<u_cull.cnt.z){vl[sl]=vec2u(ii,mi);atomicAdd(&da.st[0],m.mdata.y);atomicAdd(&da.st[4u+min(tl.w,3u)],1u);}}@compute @workgroup_size(1)fn cs_clamp_draw(){let c=atomicLoad(&da.ic);if(c>u_cull.cnt.z){atomicStore(&da.ic,u_cull.cnt.z);}}`;

export const MESHLET_SHADOW_WGSL = `${COMMON_WGSL}${SHARED_WGSL}@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;@group(0)@binding(4)var<uniform>u_cascade:vec4u;@group(1)@binding(0)var<storage,read>vc:array<vec2u>;@group(1)@binding(1)var<storage,read>md:array<MeshletDesc>;@group(1)@binding(2)var<storage,read>mv:array<MeshletVertexPacked>;@group(1)@binding(3)var<storage,read>mx:array<u32>;@group(1)@binding(4)var<storage,read>mi:array<MeshletInstanceGpu>;@vertex fn vs_meshlet_shadow(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{let v=vc[ii];let m=md[v.y];if((vi/3u)>=m.mdata.y){return vec4f(0.0,0.0,2.0,1.0);}let wp=mXPos(mi[v.x],mv[m.mdata.z+mx[m.mdata.x+vi]].v0.xyz);var s=u_frame.shadowViewProj0;if(u_cascade.x!=0u){s=u_frame.shadowViewProj1;}return s*vec4f(wp,1.0);}`;

export const MESHLET_RENDER_WGSL = `${PBR_SHADING_INCLUDE_WGSL}${SHARED_WGSL}@group(1)@binding(0)var<uniform>u_ren:vec4f;@group(1)@binding(1)var<storage,read>mv:array<MeshletVertexPacked>;@group(1)@binding(2)var<storage,read>mx:array<u32>;@group(1)@binding(3)var<storage,read>md:array<MeshletDesc>;@group(1)@binding(4)var<storage,read>mi:array<MeshletInstanceGpu>;@group(1)@binding(5)var<storage,read>vc:array<vec2u>;@group(1)@binding(6)var<storage,read>meshletMaterials:array<MaterialGpu>;struct MO{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)mdata:vec4u,@location(6)@interpolate(flat)ip:vec4u};@vertex fn vs_meshlet(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MO{var o:MO;let v=vc[ii];let n=mi[v.x];let m=md[v.y];if((vi/3u)>=m.mdata.y){o.clip=vec4f(0.0,0.0,2.0,1.0);return o;}let vp=mv[m.mdata.z+mx[m.mdata.x+vi]];let lp=vp.v0.xyz;let ln=mNorm(vec3f(vp.v0.w,vp.v1.xy),vec3f(0.0,1.0,0.0));let lr=lp-ln*dot(lp,ln);let wp=mXPos(n,lp);o.clip=u_frame.viewProj*vec4f(wp,1.0);o.worldPos=wp;o.worldNorm=mXNorm(n,ln);o.uv=vp.v1.zw;o.attr=vp.v2;o.worldRad=vec3f(dot(n.m0.xyz,lr),dot(n.m1.xyz,lr),dot(n.m2.xyz,lr));o.mdata=vec4u(n.mdata.z,n.mdata.w,m.mdata.w,u32(round(m.errors.z)));o.ip=vec4u(n.work.x,n.work.y,n.work.z,v.x);return o;}fn mPcg(v:u32)->u32{let s=v*747796405u+2891336453u;let w=((s>>((s>>28u)+4u))^s)*277803737u;return(w>>22u)^w;}fn mClC(id:u32)->vec3f{let h=mPcg(id*2654435761u+1013904223u);let p=abs(fract(vec3f(f32(h&1023u)/1024.0)+vec3f(5.0,3.0,1.0)/6.0)*6.0-3.0);let c=(0.62+0.34*f32((h>>18u)&255u)/255.0)*mix(vec3f(1.0),clamp(p-1.0,vec3f(0.0),vec3f(1.0)),0.58+0.34*f32((h>>10u)&255u)/255.0);return c*c;}@fragment fn fs_meshlet(i:MO,@builtin(front_facing)ff:bool)->@location(0)vec4f{let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let vz=u32(round(u_ren.x));if(vz!=0u){let Nv=select(Ng0,-Ng0,!ff);let Vv=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));var c=mClC(i.mdata.z);if(vz==2u){var pal=array<vec3f,8>(vec3f(0.03,0.74,0.22),vec3f(0.02,0.56,0.92),vec3f(0.95,0.44,0.02),vec3f(0.82,0.05,0.58),vec3f(0.96,0.84,0.05),vec3f(0.55,0.18,0.95),vec3f(0.95,0.22,0.22),vec3f(0.92,0.92,0.92));c=pal[min(i.mdata.w,7u)]*(0.9+0.2*f32(mPcg(i.mdata.z)&255u)/255.0);}return vec4f(c*(0.28+0.72*max(dot(Nv,sd),0.0)+0.22*(Nv.y*0.5+0.5))*(0.46+0.54*clamp(i.attr.y,0.08,1.0))+c*(pow(1.0-max(dot(Nv,Vv),0.0),3.0)*0.16),1.0);}var m:MaterialGpu;if(u_ren.y>0.5){m=meshletMaterials[min(i.mdata.x,max(arrayLength(&meshletMaterials),1u)-1u)];}else{m=materials[min(i.mdata.x,max(arrayLength(&materials),1u)-1u)];}let Ng=select(Ng0,-Ng0,!ff&&m.windFlags.z>0.5);let ifl=i.ip.z;let us=max(m.texMapping.y,0.001);let li=i32(round(m.texMapping.x));let ht=((ifl&16u)==0u)&&li>=0;let lu=u32(max(li,0));let tw=clamp(m.texMapping.z,0.0,1.0);let ns=m.texMapping.w;var ta=vec4f(1.0);var to=vec4f(1.0,1.0,1.0,0.5);var N=Ng;if(ht){if(tw<0.01){let uv=i.uv*us;let gx=ux*us;let gy=uy*us;ta=textureSampleGrad(albedoTex,texSampler,uv,lu,gx,gy);let tn=textureSampleGrad(normalTex,texSampler,uv,lu,gx,gy).xyz*2.0-1.0;to=textureSampleGrad(ormTex,texSampler,uv,lu,gx,gy);N=safeNormalize(cotF(Ng,dx,dy,ux,uy)*vec3f(tn.xy*ns,max(tn.z,0.05)),Ng);}else{let w0=pow(abs(Ng),vec3f(6.0));let bw=w0/max(w0.x+w0.y+w0.z,1e-5);let tp=i.worldPos*us;let px=dx*us;let py=dy*us;var tra=vec4f(0.0);var tro=vec4f(0.0);var tnS=vec3f(0.0);if(bw.x>0.015){tra+=textureSampleGrad(albedoTex,texSampler,tp.zy,lu,px.zy,py.zy)*bw.x;tro+=textureSampleGrad(ormTex,texSampler,tp.zy,lu,px.zy,py.zy)*bw.x;let nX=textureSampleGrad(normalTex,texSampler,tp.zy,lu,px.zy,py.zy).xyz*2.0-1.0;let tX=vec3f(nX.xy*ns+Ng.zy,abs(nX.z)*Ng.x);tnS+=vec3f(tX.z,tX.y,tX.x)*bw.x;}if(bw.y>0.015){tra+=textureSampleGrad(albedoTex,texSampler,tp.xz,lu,px.xz,py.xz)*bw.y;tro+=textureSampleGrad(ormTex,texSampler,tp.xz,lu,px.xz,py.xz)*bw.y;let nY=textureSampleGrad(normalTex,texSampler,tp.xz,lu,px.xz,py.xz).xyz*2.0-1.0;let tY=vec3f(nY.xy*ns+Ng.xz,abs(nY.z)*Ng.y);tnS+=vec3f(tY.x,tY.z,tY.y)*bw.y;}if(bw.z>0.015){tra+=textureSampleGrad(albedoTex,texSampler,tp.xy,lu,px.xy,py.xy)*bw.z;tro+=textureSampleGrad(ormTex,texSampler,tp.xy,lu,px.xy,py.xy)*bw.z;let nZ=textureSampleGrad(normalTex,texSampler,tp.xy,lu,px.xy,py.xy).xyz*2.0-1.0;tnS+=vec3f(nZ.xy*ns+Ng.xy,abs(nZ.z)*Ng.z)*bw.z;}let trN=safeNormalize(tnS,Ng);if(tw>0.99){ta=tra;to=tro;N=trN;}else{let uv=i.uv*us;let gx=ux*us;let gy=uy*us;let ua=textureSampleGrad(albedoTex,texSampler,uv,lu,gx,gy);let uo=textureSampleGrad(ormTex,texSampler,uv,lu,gx,gy);let un=textureSampleGrad(normalTex,texSampler,uv,lu,gx,gy).xyz*2.0-1.0;ta=mix(ua,tra,tw);to=mix(uo,tro,tw);N=safeNormalize(mix(safeNormalize(cotF(Ng,dx,dy,ux,uy)*vec3f(un.xy*ns,max(un.z,0.05)),Ng),trN,tw),Ng);}}}if(m.optics.w>0.001&&ta.a<m.optics.w){discard;}let mf=u32(round(max(m.windFlags.w,0.0)));let ex=(mf&1u)!=0u;let icr=unpack4x8unorm(i.ip.x);let imt=unpack4x8unorm(i.ip.y);var al=select(m.baseColorRough.rgb,icr.rgb,(ifl&2u)!=0u)*ta.rgb;let rB=select(m.baseColorRough.w,icr.a,(ifl&4u)!=0u);let mB=select(m.metalClearcoat.x,imt.x,(ifl&8u)!=0u);var rg=clamp(rB*select(select(1.0,mix(0.65,1.35,to.g),ht),to.g,ex&&ht),0.03,0.98);var mt=clamp(mB*select(select(1.0,mix(0.88,1.06,to.b),ht&&mB>0.5),to.b,ex&&ht),0.0,1.0);let cv=clamp(i.attr.y,0.05,1.0);let ew=clamp(i.attr.x*1.65,0.0,1.0)*m.wearCavity.x;if(ew>0.002){al=mix(al,m.wearColorAniso.rgb,ew*0.72);rg=clamp(rg+m.wearCavity.z*ew,0.04,0.98);}let ao=clamp(mix(1.0,to.r,clamp(m.wearCavity.w,0.0,1.0))*mix(1.0,cv,clamp(m.wearCavity.y,0.0,1.0)),0.1,1.0);al*=mix(1.0,0.45+0.55*cv,clamp(m.wearCavity.y*0.55,0.0,0.85));if(m.anisoParams.w>0.005&&u_frame.modeParams.x!=5u){let mp=fbm2(i.worldPos.xz*0.35+vec2f(4.1,2.7));let mm=clamp(smoothstep(0.56,0.86,N.y)*smoothstep(u_frame.waterWind.x+0.65,u_frame.waterWind.x+2.2,i.worldPos.y)*smoothstep(0.32,0.72,mp)*m.anisoParams.w,0.0,0.85);al=mix(al,mix(vec3f(0.055,0.125,0.042),vec3f(0.135,0.215,0.068),mp),mm);rg=mix(rg,0.86,mm);mt*=(1.0-mm);}var cc=m.metalClearcoat.y;var cr=clamp(m.metalClearcoat.z,0.03,0.95);if(m.anisoParams.z>0.005&&u_frame.modeParams.x!=5u){let wb=(1.0-smoothstep(-0.15,0.52,i.worldPos.y-(u_frame.waterWind.x+0.08*sin(u_frame.camPosTime.w*1.4+i.worldPos.x*0.4+i.worldPos.z*0.3))))*m.anisoParams.z;if(wb>0.005){al*=mix(1.0,0.42,wb*(1.0-mt));rg=mix(rg,0.1,wb*0.88);cc=max(cc,wb*0.75);cr=mix(cr,0.06,wb);}}var em=m.emissiveStrength.rgb*m.emissiveStrength.w;if((mf&2u)!=0u&&ht){em*=textureSampleGrad(albedoTex,texSampler,i.uv*us,lu+1u,ux*us,uy*us).rgb;}return shadePbrSurface(PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.mdata.x,i.mdata.y,0.0),m,Ng,N,dx,dy,ux,uy,al,rg,mt,cc,cr,ao,em);}`;

// ============================================================================
// One-Line WebGPU Cinema Renderer Integration (`attachMeshletRuntime`)
// ============================================================================

function resolveVizMode(m) {
  if (typeof m === 'number') return clamp(m | 0, 0, 2);
  const s = String(m || 'beauty').toLowerCase();
  return s === 'clusters' || s === 'meshlets' || s === 'nanite' ? 1 : (s === 'lod' || s === 'heatmap' ? 2 : 0);
}

export function attachMeshletRuntime(renderer, assetOrOpts = {}, maybeOpts = null) {
  let opts = assetOrOpts || {};
  if (maybeOpts && typeof maybeOpts === 'object') {
    opts = { ...maybeOpts, assets: Array.isArray(assetOrOpts) ? assetOrOpts : [assetOrOpts] };
  } else if (Array.isArray(assetOrOpts)) {
    opts = { assets: assetOrOpts };
  } else if (assetOrOpts && assetOrOpts.meshletDescriptorBuffer && assetOrOpts.vertexData) {
    opts = { assets: [assetOrOpts] };
  }

  const assetList = Array.isArray(opts.assets) ? opts.assets : (opts.assets ? [opts.assets] : (opts.asset ? [opts.asset] : []));
  if (assetList.length === 0) throw new Error('attachMeshletRuntime requires opts.assets.');

  const baseId = opts.id ?? 'meshlet', cullId = `${baseId}-cull`, drawId = `${baseId}-draw`, shadowId = `${baseId}_shadow`;
  let totalVerts = 0, totalIndices = 0, totalMeshlets = 0, maxTrisPerMeshlet = 64;
  const assetStarts = new Uint32Array(assetList.length);
  for (let a = 0; a < assetList.length; a++) {
    const as = assetList[a];
    assetStarts[a] = totalMeshlets;
    totalVerts += as.vertexData.length / 12; totalIndices += as.triangleIndices.length; totalMeshlets += as.stats.totalMeshlets;
    if ((as.maxTrisPerMeshlet ?? 64) > maxTrisPerMeshlet) maxTrisPerMeshlet = as.maxTrisPerMeshlet;
  }
  const megaVerts = new Float32Array(Math.max(1, totalVerts) * 12), megaIndices = new Uint32Array(Math.max(3, totalIndices));
  const megaDescBuf = new ArrayBuffer(Math.max(1, totalMeshlets) * MESHLET_DESC_BYTES);
  const megaDescF32 = new Float32Array(megaDescBuf), megaDescU32 = new Uint32Array(megaDescBuf);
  const assetInfoBuf = new ArrayBuffer(Math.max(1, assetList.length) * 160);
  const amF32 = new Float32Array(assetInfoBuf), amU32 = new Uint32Array(assetInfoBuf);
  for (let a = 0, vOff = 0, iOff = 0, mOff = 0; a < assetList.length; a++) {
    const as = assetList[a], mc = as.stats.totalMeshlets;
    megaVerts.set(as.vertexData, vOff * 12); megaIndices.set(as.triangleIndices, iOff); megaDescF32.set(as.meshletDescriptors, mOff * 20);
    for (let m = 0; m < mc; m++) {
      const o = (mOff + m) * 20;
      megaDescU32[o + 16] = (as.meshletDescriptorsU32[m * 20 + 16] + iOff) >>> 0;
      megaDescU32[o + 18] = (as.meshletDescriptorsU32[m * 20 + 18] + vOff) >>> 0;
      megaDescU32[o + 19] = (mOff + m) >>> 0;
    }
    const ao = a * 40, b = as.bounds;
    amF32.set([b.center[0], b.center[1], b.center[2], b.radius], ao);
    const lrs = as.lodRanges ?? [{ start: 0, count: mc, minErr: 0, maxParentErr: ROOT_PARENT_ERROR }];
    amU32.set([Math.min(lrs.length, 8), mc, mOff, 0], ao + 4);
    for (let l = 0; l < Math.min(lrs.length, 8); l++) {
      amF32.set([mOff + lrs[l].start, lrs[l].count, lrs[l].minErr, lrs[l].maxParentErr], ao + 8 + l * 4);
    }
    vOff += as.vertexData.length / 12; iOff += as.triangleIndices.length; mOff += mc;
  }

  const ownMatList = Array.isArray(opts.materials) && opts.materials.length > 0 ? opts.materials.map((m) => ({ ...m })) : null;
  const useSceneMaterials = opts.useSceneMaterials === true ? true : (opts.useSceneMaterials === false ? false : !ownMatList);

  const state = {
    vizMode: resolveVizMode(opts.vizMode ?? 0),
    errorThresholdPx: Math.max(0, Number(opts.errorThresholdPx ?? 1.5)),
    enableConeCull: opts.enableConeCull !== false, enableFrustumCull: opts.enableFrustumCull !== false,
    enableLodCut: opts.enableLodCut !== false, forcedLod: opts.forcedLod !== undefined ? (opts.forcedLod | 0) : -1,
    maxDrawDist: Math.max(0, Number(opts.maxDrawDist ?? 0)),
    castShadow: opts.castShadow !== false,
    occlusionCulling: Boolean(opts.occlusionCulling),
    useSceneMaterials,
  };

  let batch = packInstancesBatch(assetList, assetStarts, opts.instances, !useSceneMaterials);
  const cullStageBuf = new ArrayBuffer(240), cullF32 = new Float32Array(cullStageBuf), cullU32 = new Uint32Array(cullStageBuf);
  const renderStage = new Float32Array(4), planesTmp = new Float32Array(24);
  let disposed = false, attached = false, readbackInFlight = false, depthResolveRequested = false;
  let gpuDevice = null, gpuQueue = null, realRenderer = null;
  let objBgl = null, cullBgl = null, renderBgl = null, shadowBgl = null;
  let objBg = null, cullBg = null, renderBg = null, shadowBg = null;
  let resetPipe = null, objCullPipe = null, prepPipe = null, clampPipe = null;
  let vertexBuf = null, indexBuf = null, meshletBuf = null, assetInfoGpuBuf = null, instanceBuf = null, workQueueBuf = null, cullDispatchBuf = null, visibleBuf = null;
  let indirectStatsBuf = null, readbackBuf = null, cullUniformBuf = null, renderUniformBuf = null, ownMaterialBuf = null;
  let instanceBufCap = 0, visibleBufCap = 0, workQueueCap = 0;

  // Prev-frame Reversed-Z Hi-Z pyramid resources
  let dummyHiZTex = null, dummyHiZView = null;
  let hiZTex = null, hiZFullView = null, hiZMipViews = [], hiZParamBuf = null;
  let hiZCopyBgl = null, hiZDownBgl = null, hiZCopyPipe = null, hiZDownPipe = null;
  let hiZCopyBg = null, hiZDownBgs = [], boundPrevDepthView = null;
  let hiZW = 0, hiZH = 0, hiZMipCount = 0, hiZSrcW = 0, hiZSrcH = 0, runHiZThisFrame = false;

  let lastStats = {
    totalClusters: batch.totalWork, visibleClusters: 0, visibleTriangles: 0, cullPercent: 0, drawCalls: 0,
    culledFrustum: 0, culledCone: 0, culledLod: 0, culledOcclusion: 0, perLodVisible: [0, 0, 0, 0],
  };

  const getTargetRenderer = () => realRenderer ?? renderer;
  const syncDepthResolve = (on) => {
    const r = getTargetRenderer();
    if (on && !depthResolveRequested) { r?.requestDepthResolve?.(true); depthResolveRequested = true; }
    else if (!on && depthResolveRequested) { r?.requestDepthResolve?.(false); depthResolveRequested = false; }
  };
  const syncShadowBounds = () => {
    if (!state.castShadow) return;
    const wb = computeBatchWorldBounds(assetList, batch);
    if (wb) getTargetRenderer()?.expandShadowBounds?.(wb.center, wb.radius);
  };

  const mkBuf = (size, usage, data) => { const b = gpuDevice.createBuffer({ size: Math.max(16, size), usage }); if (data) gpuQueue.writeBuffer(b, 0, data); return b; };
  const mkCp = (layout, module, entryPoint) => gpuDevice.createComputePipeline({ layout, compute: { module, entryPoint } });
  const mkBg = (layout, bufs, extraView = null) => {
    const entries = bufs.map((buffer, binding) => ({ binding, resource: { buffer } }));
    if (extraView) entries.push({ binding: entries.length, resource: extraView });
    return gpuDevice.createBindGroup({ layout, entries });
  };
  const mkHzBg = (layout, offset, src, dst) => gpuDevice.createBindGroup({
    layout,
    entries: [{ binding: 0, resource: { buffer: hiZParamBuf, offset, size: 16 } }, { binding: 1, resource: src }, { binding: 2, resource: dst }],
  });

  const rebuildComputeBg = () => {
    if (!gpuDevice) return;
    const hv = (state.occlusionCulling && hiZFullView) ? hiZFullView : dummyHiZView;
    if (objBgl && hv) objBg = mkBg(objBgl, [cullUniformBuf, instanceBuf, assetInfoGpuBuf, workQueueBuf, cullDispatchBuf, indirectStatsBuf], hv);
    if (cullBgl && hv) cullBg = mkBg(cullBgl, [cullUniformBuf, meshletBuf, instanceBuf, workQueueBuf, cullDispatchBuf, visibleBuf, indirectStatsBuf], hv);
  };
  const rebuildRenderBg = () => { if (gpuDevice && renderBgl && ownMaterialBuf) renderBg = mkBg(renderBgl, [renderUniformBuf, vertexBuf, indexBuf, meshletBuf, instanceBuf, visibleBuf, ownMaterialBuf]); };
  const rebuildShadowBg = () => { if (gpuDevice && shadowBgl) shadowBg = mkBg(shadowBgl, [visibleBuf, meshletBuf, vertexBuf, indexBuf, instanceBuf]); };

  const ensureHiZResources = (srcW, srcH, prevDepthView) => {
    if (!gpuDevice || !prevDepthView) return false;
    const hw = clamp(prevPow2(Math.max(1, srcW >> 1)), 1, 512), hh = clamp(prevPow2(Math.max(1, srcH >> 1)), 1, 256);
    const mips = Math.floor(Math.log2(Math.max(hw, hh))) + 1;
    if (!hiZCopyPipe) {
      const C = GPUShaderStage.COMPUTE;
      const mkHz = (sampleType, code, ep) => {
        const l = gpuDevice.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: C, buffer: { type: 'uniform' } },
            { binding: 1, visibility: C, texture: { sampleType, viewDimension: '2d' } },
            { binding: 2, visibility: C, storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' } },
          ],
        });
        return [l, mkCp(gpuDevice.createPipelineLayout({ bindGroupLayouts: [l] }), gpuDevice.createShaderModule({ code }), ep)];
      };
      [hiZCopyBgl, hiZCopyPipe] = mkHz('depth', HIZ_COPY_WGSL, 'cs_hiz_copy');
      [hiZDownBgl, hiZDownPipe] = mkHz('unfilterable-float', HIZ_DOWN_WGSL, 'cs_hiz_down');
    }
    if (!hiZTex || hw !== hiZW || hh !== hiZH || srcW !== hiZSrcW || srcH !== hiZSrcH) {
      try { hiZTex?.destroy(); hiZParamBuf?.destroy(); } catch {}
      hiZW = hw; hiZH = hh; hiZMipCount = mips; hiZSrcW = srcW; hiZSrcH = srcH;
      hiZTex = gpuDevice.createTexture({ size: [hw, hh, 1], mipLevelCount: mips, dimension: '2d', format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
      hiZFullView = hiZTex.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: mips });
      hiZMipViews = Array.from({ length: mips }, (_, m) => hiZTex.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1 }));
      const pBuf = new ArrayBuffer(mips * 256);
      new Uint32Array(pBuf, 0, 4).set([srcW >>> 0, srcH >>> 0, hw >>> 0, hh >>> 0]);
      for (let m = 1; m < mips; m++) new Uint32Array(pBuf, m * 256, 4).set([Math.max(1, hw >> (m - 1)), Math.max(1, hh >> (m - 1)), Math.max(1, hw >> m), Math.max(1, hh >> m)]);
      hiZParamBuf = mkBuf(pBuf.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, pBuf);
      hiZDownBgs = Array.from({ length: mips - 1 }, (_, i) => mkHzBg(hiZDownBgl, (i + 1) * 256, hiZMipViews[i], hiZMipViews[i + 1]));
      boundPrevDepthView = null;
      rebuildComputeBg();
    }
    if (prevDepthView !== boundPrevDepthView) {
      boundPrevDepthView = prevDepthView;
      hiZCopyBg = mkHzBg(hiZCopyBgl, 0, prevDepthView, hiZMipViews[0]);
    }
    return true;
  };

  let ownedDestroyed = false;
  const destroyOwned = () => {
    if (ownedDestroyed) return;
    ownedDestroyed = true;
    for (const r of [vertexBuf, indexBuf, meshletBuf, assetInfoGpuBuf, instanceBuf, workQueueBuf, cullDispatchBuf, visibleBuf, indirectStatsBuf, readbackBuf, cullUniformBuf, renderUniformBuf, ownMaterialBuf, hiZParamBuf, hiZTex, dummyHiZTex]) {
      try { r?.destroy(); } catch {}
    }
    hiZMipViews = []; hiZDownBgs = [];
  };

  if (renderer && typeof renderer.addComputePass === 'function' && typeof renderer.addRenderPass === 'function' &&
      (renderer.backend === undefined || renderer.backend === 'webgpu') && typeof GPUShaderStage !== 'undefined' && typeof GPUBufferUsage !== 'undefined') {
    const C = GPUShaderStage.COMPUTE, V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
    const bgl = (vis, spec, texAt = -1) => {
      const e = [...spec].map((ch, binding) => ({ binding, visibility: Array.isArray(vis) ? vis[binding] : vis, buffer: { type: ch === 'u' ? 'uniform' : ch === 's' ? 'storage' : 'read-only-storage' } }));
      if (texAt >= 0) e.push({ binding: texAt, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } });
      return e;
    };

    const cullEntry = renderer.addComputePass({
      id: cullId, wgsl: MESHLET_CULL_WGSL, entryPoint: 'cs_cull_meshlets',
      bindGroupLayoutEntries: bgl(C, 'urrrrss', 7), workgroups: [1, 1, 1],
      createResources({ device, queue, bindGroupLayout, renderer: r }) {
        gpuDevice = device; gpuQueue = queue; realRenderer = r ?? renderer; cullBgl = bindGroupLayout;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
        vertexBuf = mkBuf(megaVerts.byteLength, S, megaVerts); indexBuf = mkBuf(megaIndices.byteLength, S, megaIndices);
        meshletBuf = mkBuf(megaDescBuf.byteLength, S, megaDescBuf); assetInfoGpuBuf = mkBuf(assetInfoBuf.byteLength, S, assetInfoBuf);
        instanceBuf = mkBuf(instanceBufCap = Math.max(batch.buf.byteLength, MESHLET_INSTANCE_BYTES), S, batch.buf);
        workQueueBuf = mkBuf((workQueueCap = Math.min(Math.max(Math.ceil(batch.totalWork / 64), 256), MAX_WORK_QUEUE_TILES)) * 16, GPUBufferUsage.STORAGE);
        cullDispatchBuf = mkBuf(16, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE);
        visibleBuf = mkBuf(visibleBufCap = Math.min(Math.max(batch.totalWork, 256), MAX_VISIBLE_CLUSTERS) * 8, GPUBufferUsage.STORAGE);
        indirectStatsBuf = mkBuf(64, GPUBufferUsage.INDIRECT | S | GPUBufferUsage.COPY_SRC);
        readbackBuf = mkBuf(64, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        cullUniformBuf = mkBuf(240, U); renderUniformBuf = mkBuf(16, U);

        dummyHiZTex = device.createTexture({ size: [1, 1, 1], mipLevelCount: 1, dimension: '2d', format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        queue.writeTexture({ texture: dummyHiZTex }, new Float32Array([0]), { bytesPerRow: 4 }, [1, 1, 1]);
        dummyHiZView = dummyHiZTex.createView();

        const mats = ownMatList ?? [{}], mf = new Float32Array(mats.length * 40), cmap = realRenderer?.pbrBaker?.customLayerMap ?? null;
        for (let i = 0; i < mats.length; i++) packMaterialGpu160(mats[i], mf, i * 40, cmap);
        ownMaterialBuf = mkBuf(mf.byteLength, S, mf);
        objBgl = device.createBindGroupLayout({ entries: bgl(C, 'urrsss', 6) });
        const s0Pl = device.createPipelineLayout({ bindGroupLayouts: [objBgl] }), s0Mod = device.createShaderModule({ code: MESHLET_OBJECT_CULL_WGSL });
        resetPipe = mkCp(s0Pl, s0Mod, 'cs_reset_meshlets'); objCullPipe = mkCp(s0Pl, s0Mod, 'cs_cull_objects'); prepPipe = mkCp(s0Pl, s0Mod, 'cs_prep_dispatch');
        clampPipe = mkCp(device.createPipelineLayout({ bindGroupLayouts: [cullBgl] }), device.createShaderModule({ code: MESHLET_CULL_WGSL }), 'cs_clamp_draw');
        rebuildComputeBg();
        return { get bindGroup() { return cullBg; }, destroy: destroyOwned };
      },
      updateUniforms({ queue, camera, width, height }) {
        if (disposed || !cullUniformBuf) return;
        const tr = getTargetRenderer();
        const w = width || tr?.width || 1280, h = height || tr?.height || 720, cam = camera || tr?._lastCam || tr?._lastCamera || {};
        const { vp, camPos, fovRad } = buildReversedZViewProj(cam, w, h);
        if (tr?._frustumPlanes?.length === 24) cullF32.set(tr._frustumPlanes, 0);
        else { extractFrustumPlanesRZ(vp, planesTmp); cullF32.set(planesTmp, 0); }
        const fl = (state.enableFrustumCull ? 1 : 0) | (state.enableConeCull ? 2 : 0) | (state.enableLodCut ? 4 : 0) | (state.forcedLod >= 0 ? (8 | ((state.forcedLod & 15) << 4)) : 0);
        cullF32.set([camPos[0], camPos[1], camPos[2], h / (2 * Math.tan(fovRad * 0.5)), state.errorThresholdPx, state.maxDrawDist, 0, cam.near ?? 0.05], 24);
        cullU32.set([batch.totalWork, batch.count, visibleBufCap >>> 3, fl, maxTrisPerMeshlet * 3, workQueueCap, 0, 0], 32);

        runHiZThisFrame = false; cullF32[59] = 0;
        if (state.occlusionCulling) {
          syncDepthResolve(true);
          const pv = tr?.getResolvedDepthView?.(), pvp = tr?.getPrevViewProj?.();
          if (pv && pvp?.length >= 16 && tr?.hasValidPrevDepth?.() && ensureHiZResources(w, h, pv)) {
            cullF32.set(pvp, 40); cullF32.set([hiZW, hiZH, Math.max(0, hiZMipCount - 1), 1], 56);
            runHiZThisFrame = true;
          }
        }
        queue.writeBuffer(cullUniformBuf, 0, cullStageBuf);
        renderStage[0] = state.vizMode; renderStage[1] = (!state.useSceneMaterials && ownMaterialBuf) ? 1 : 0;
        queue.writeBuffer(renderUniformBuf, 0, renderStage);
      },
      beforeDispatch(enc) {
        if (disposed || !objBg || !resetPipe) return;
        const runHz = (pipe, bg, w, h) => { const p = enc.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1); p.end(); };
        if (runHiZThisFrame && hiZCopyPipe && hiZDownPipe && hiZCopyBg) {
          runHz(hiZCopyPipe, hiZCopyBg, hiZW, hiZH);
          for (let m = 1; m < hiZMipCount; m++) runHz(hiZDownPipe, hiZDownBgs[m - 1], Math.max(1, hiZW >> m), Math.max(1, hiZH >> m));
        }
        const p0 = enc.beginComputePass(), og = Math.max(1, Math.ceil(batch.count / 64));
        p0.setBindGroup(0, objBg);
        p0.setPipeline(resetPipe); p0.dispatchWorkgroups(1, 1, 1);
        p0.setPipeline(objCullPipe); p0.dispatchWorkgroups(og <= 65535 ? og : 65535, og <= 65535 ? 1 : Math.ceil(og / 65535), 1);
        p0.setPipeline(prepPipe); p0.dispatchWorkgroups(1, 1, 1); p0.end();
      },
      dispatch(pass) {
        if (disposed || !cullBg || !cullDispatchBuf) return;
        pass.dispatchWorkgroupsIndirect(cullDispatchBuf, 0);
        if (clampPipe) { pass.setPipeline(clampPipe); pass.setBindGroup(0, cullBg); pass.dispatchWorkgroups(1, 1, 1); }
      },
    });

    const drawEntry = cullEntry ? renderer.addRenderPass({
      id: drawId, stage: 'postOpaque', includeMainSceneBindGroup: true,
      depthWrite: true, depthCompare: 'greater-equal', cullMode: opts.cullMode ?? 'back',
      wgsl: MESHLET_RENDER_WGSL, vertexEntry: 'vs_meshlet', fragmentEntry: 'fs_meshlet',
      bindGroupLayoutEntries: bgl([V | F, V, V, V, V, V, F], 'urrrrrr'),
      createResources({ bindGroupLayout }) { renderBgl = bindGroupLayout; rebuildRenderBg(); return { get bindGroup() { return renderBg; } }; },
      draw(pass) { if (!disposed && renderBg && indirectStatsBuf && batch.totalWork > 0) { pass.setBindGroup(1, renderBg); pass.drawIndirect(indirectStatsBuf, 0); } },
    }) : null;

    const targetR = getTargetRenderer();
    if (cullEntry && typeof targetR?.addShadowPass === 'function') {
      targetR.addShadowPass({
        id: shadowId, wgsl: MESHLET_SHADOW_WGSL, vertexEntry: 'vs_meshlet_shadow', cullMode: opts.cullMode ?? 'back',
        bindGroupLayoutEntries: bgl(V, 'rrrrr'),
        createResources({ bindGroupLayout }) { shadowBgl = bindGroupLayout; rebuildShadowBg(); return { get bindGroup() { return shadowBg; } }; },
        draw(pass) { if (!disposed && state.castShadow && shadowBg && indirectStatsBuf && batch.totalWork > 0) { pass.setBindGroup(1, shadowBg); pass.drawIndirect(indirectStatsBuf, 0); } },
      });
    }

    if (cullEntry) {
      syncShadowBounds();
      if (state.occlusionCulling) syncDepthResolve(true);
    }

    attached = Boolean(cullEntry && drawEntry);
    if (attached) lastStats.drawCalls = 1;
  }

  return {
    get attached() { return attached; },
    get totalClusters() { return batch.totalWork; },
    setVizMode(mode) { return (state.vizMode = resolveVizMode(mode)); },
    setErrorThreshold(px) { return (state.errorThresholdPx = Math.max(0, Number(px) || 0)); },
    setConeCull(enabled) { return (state.enableConeCull = Boolean(enabled)); },
    setFrustumCull(enabled) { return (state.enableFrustumCull = Boolean(enabled)); },
    setLodCut(enabled) { return (state.enableLodCut = Boolean(enabled)); },
    setForcedLod(lod) { return (state.forcedLod = lod == null ? -1 : (lod | 0)); },
    setCastShadow(enabled) {
      state.castShadow = Boolean(enabled);
      if (state.castShadow) syncShadowBounds();
      return state.castShadow;
    },
    setOcclusionCulling(enabled) {
      const next = Boolean(enabled);
      if (state.occlusionCulling !== next) {
        state.occlusionCulling = next;
        syncDepthResolve(next);
        rebuildComputeBg();
      }
      return state.occlusionCulling;
    },
    updateInstances(nextInstances) {
      if (disposed) return;
      batch = packInstancesBatch(assetList, assetStarts, nextInstances, !state.useSceneMaterials);
      syncShadowBounds();
      if (!gpuDevice || !gpuQueue) return;
      let rebind = false;
      const needV = Math.min(Math.max(batch.totalWork, 256), MAX_VISIBLE_CLUSTERS) * 8;
      const needQ = Math.min(Math.max(Math.ceil(batch.totalWork / 64), 256), MAX_WORK_QUEUE_TILES);
      if (batch.buf.byteLength > instanceBufCap) { try { instanceBuf?.destroy(); } catch {} instanceBuf = mkBuf(instanceBufCap = Math.max(batch.buf.byteLength, MESHLET_INSTANCE_BYTES), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST); rebind = true; }
      gpuQueue.writeBuffer(instanceBuf, 0, batch.buf);
      if (needV > visibleBufCap) { try { visibleBuf?.destroy(); } catch {} visibleBuf = mkBuf(visibleBufCap = needV, GPUBufferUsage.STORAGE); rebind = true; }
      if (needQ > workQueueCap) { try { workQueueBuf?.destroy(); } catch {} workQueueBuf = mkBuf((workQueueCap = needQ) * 16, GPUBufferUsage.STORAGE); rebind = true; }
      if (rebind) { rebuildComputeBg(); rebuildRenderBg(); rebuildShadowBg(); }
    },
    updateMaterial(index, desc) {
      if (disposed || !ownMaterialBuf || !ownMatList || index < 0 || index >= ownMatList.length) return false;
      Object.assign(ownMatList[index], desc);
      const mf = new Float32Array(40);
      packMaterialGpu160(ownMatList[index], mf, 0, realRenderer?.pbrBaker?.customLayerMap ?? null);
      gpuQueue?.writeBuffer(ownMaterialBuf, index * 160, mf);
      return true;
    },
    getState() { return { ...state, attached, instanceCount: batch.count, totalClusters: batch.totalWork }; },
    async readStats() {
      if (disposed || !attached || !gpuDevice || !indirectStatsBuf || !readbackBuf) return { ...lastStats, totalClusters: batch.totalWork };
      if (readbackInFlight) return { ...lastStats };
      readbackInFlight = true;
      try {
        const enc = gpuDevice.createCommandEncoder();
        enc.copyBufferToBuffer(indirectStatsBuf, 0, readbackBuf, 0, 64);
        gpuDevice.queue.submit([enc.finish()]);
        await readbackBuf.mapAsync(GPUMapMode.READ);
        const u = new Uint32Array(readbackBuf.getMappedRange(0, 64));
        const visibleClusters = u[1], visibleTriangles = u[4], culledFrustum = u[5], culledCone = u[6], culledLod = u[7];
        const l0 = u[8], l1 = u[9], l2 = u[10], l3 = u[11], culledOcclusion = u[12];
        readbackBuf.unmap();
        const cullPercent = batch.totalWork > 0 ? Number((((batch.totalWork - visibleClusters) / batch.totalWork) * 100).toFixed(2)) : 0;
        return (lastStats = {
          totalClusters: batch.totalWork, visibleClusters, visibleTriangles, cullPercent, drawCalls: 1,
          culledFrustum, culledCone, culledLod, culledOcclusion, perLodVisible: [l0, l1, l2, l3],
        });
      } finally { readbackInFlight = false; }
    },
    dispose() {
      if (disposed) return;
      disposed = true; attached = false;
      syncDepthResolve(false);
      const rem = realRenderer?.removeCustomPass ? realRenderer : renderer;
      if (typeof rem?.removeShadowPass === 'function') rem.removeShadowPass(shadowId);
      if (typeof rem?.removeCustomPass === 'function') {
        rem.removeCustomPass(shadowId);
        rem.removeCustomPass(drawId);
        rem.removeCustomPass(cullId);
      }
      destroyOwned();
    },
  };
}

// ============================================================================
// Procedural High-Poly Demo Mesh Generator (100K - 500K+ Triangles, Zero Assets)
// ============================================================================

export function createHighPolyMeshletDemoMesh(opts = {}) {
  const targetTris = clamp((opts.targetTriangles ?? 120000) | 0, 512, 1000000);
  const isCanyon = opts.preset === 'canyon';
  const segV = isCanyon ? Math.max(16, Math.round(Math.sqrt(targetTris / 2))) : (opts.segmentsV ? (opts.segmentsV | 0) : Math.max(16, Math.round(Math.sqrt(targetTris / 4))));
  const segU = isCanyon ? segV : (opts.segmentsU ? (opts.segmentsU | 0) : Math.max(32, segV * 2));
  const vCount = isCanyon ? (segU + 1) * (segV + 1) : segU * segV;
  const positions = new Float32Array(vCount * 3), uvs = new Float32Array(vCount * 2);
  const attrs = new Float32Array(vCount * 4), indices = new Uint32Array(segU * segV * 6);
  if (isCanyon) {
    const size = opts.size ?? 24.0, amp = opts.detailAmp ?? 4.2, stride = segU + 1;
    for (let j = 0; j <= segV; j++) for (let i = 0; i <= segU; i++) {
      const u = i / segU, v = j / segV, x = (u - 0.5) * size, z = (v - 0.5) * size, idx = j * stride + i;
      const ridge = 1 - Math.abs(Math.sin(x * 0.42 + Math.cos(z * 0.35) * 1.4));
      const strata = Math.sin(x * 1.15 - z * 0.9) * 0.28 + Math.cos(x * 2.6 + z * 2.1) * 0.11 + Math.sin(x * 5.2 - z * 4.7) * 0.04;
      const gx = x - Math.sin(z * 0.22) * 3.2, gorge = Math.exp(-gx * gx * 0.09);
      positions[idx * 3] = x; positions[idx * 3 + 1] = (ridge * 0.65 + strata + 0.35 * Math.cos(Math.sqrt(x * x + z * z) * 0.4)) * amp * (1 - 0.72 * gorge); positions[idx * 3 + 2] = z;
      uvs[idx * 2] = u * 8; uvs[idx * 2 + 1] = v * 8;
      attrs[idx * 4] = clamp((ridge - 0.45) * 1.5, 0, 1); attrs[idx * 4 + 1] = clamp(0.35 + 0.65 * (1 - gorge * 0.75) * (0.5 + 0.5 * ridge), 0.12, 1); attrs[idx * 4 + 3] = 1;
    }
    for (let j = 0, k = 0; j < segV; j++) for (let i = 0; i < segU; i++) {
      const a = j * stride + i, b = a + 1, c = a + stride;
      indices[k++] = a; indices[k++] = c; indices[k++] = b; indices[k++] = b; indices[k++] = c; indices[k++] = c + 1;
    }
  } else {
    const R = opts.radius ?? 2.4, tube = opts.tube ?? 0.85, detail = opts.detailAmp ?? 0.09;
    for (let i = 0; i < segU; i++) {
      const u = i / segU, phi = u * Math.PI * 2, cP = Math.cos(phi), sP = Math.sin(phi);
      const waveR = R + Math.sin(phi * 3) * (tube * 0.22), waveY = Math.cos(phi * 3) * (tube * 0.28);
      for (let j = 0; j < segV; j++) {
        const v = j / segV, theta = v * Math.PI * 2, flutes = Math.sin((theta + phi * 3) * 6) * 0.65 + Math.cos(phi * 9 - theta * 3) * 0.35;
        const localR = tube * (1 + detail * flutes), ring = waveR + localR * Math.cos(theta), idx = i * segV + j;
        positions[idx * 3] = ring * cP; positions[idx * 3 + 1] = waveY + localR * Math.sin(theta); positions[idx * 3 + 2] = ring * sP;
        uvs[idx * 2] = u * 6; uvs[idx * 2 + 1] = v * 3;
        attrs[idx * 4] = clamp(flutes * 0.75 + 0.15, 0, 1); attrs[idx * 4 + 1] = clamp(0.62 + flutes * 0.38, 0.15, 1); attrs[idx * 4 + 3] = 1;
      }
    }
    for (let i = 0, k = 0; i < segU; i++) {
      const iN = (i + 1) % segU;
      for (let j = 0; j < segV; j++) {
        const jN = (j + 1) % segV, a = i * segV + j, b = iN * segV + j, c = iN * segV + jN, d = i * segV + jN;
        indices[k++] = a; indices[k++] = c; indices[k++] = b; indices[k++] = a; indices[k++] = d; indices[k++] = c;
      }
    }
  }
  return { positions, normals: computeSmoothNormals(positions, indices, vCount), uvs, attrs, attributes: attrs, indices, vertexCount: vCount, indexCount: indices.length };
}
