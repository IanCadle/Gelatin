// @gelatin/engine/meshlet — Nanite-Style GPU-Driven Meshlet & Cluster-LOD Pipeline
// Garland-Heckbert QEM Simplifier + Full PBR/CSM Shadows + Toggleable GPU Hi-Z Occlusion Culling.
// 100% baseline WebGPU 1.0 (zero optional features, zero COOP/COEP, zero external dependencies).
import { COMMON_WGSL, PBR_SHADING_INCLUDE_WGSL } from '../gpu/pbr-include.mjs';
import { resolveExternalTexSource, createExternalMaterialArrays } from '../gpu/pbr-baker.mjs';
import { parseColorLinear, stablePickId, warnUnknownKeys } from '../core/index.mjs';

const TEX_GROUPS = ['plaster,matte,neutral', 'basalt,cliff,rock', 'timber,wood,planks', 'masonry,stone,lighthouse', 'sand,beach,pebbles', 'titanium,steel,brushedmetal,metal', 'bark,pinebark', 'brass,gold,bronze', 'foliage,pine,needles,leaves', 'slate,cobbles,wetrock'];
const _warnedTexNames = new Set();
function resolveTextureLayer(ref, cm = null) {
  if (ref == null) return -1;
  if (typeof ref === 'number') return Number.isFinite(ref) ? (ref | 0) : -1;
  const k = String(ref).trim(), lo = k.toLowerCase();
  if (!k || lo === 'none' || lo === 'solid') return -1;
  if (cm?.has(k)) return cm.get(k);
  const gi = TEX_GROUPS.findIndex((g) => g.split(',').includes(lo));
  if (gi >= 0) return gi;
  if (cm) for (const [n, v] of cm) if (n.toLowerCase() === lo) return v;
  if (!_warnedTexNames.has(lo)) {
    _warnedTexNames.add(lo);
    console?.warn?.(`[Gelatin4] Unknown meshlet texture layer "${k}"; rendering untextured.`);
  }
  return -1;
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

function qemEvalEdge(vQ, wPos, vBorder, vSeam, u, v, lenReg, out) {
  const qu = u * 10, qv = v * 10;
  const q00 = vQ[qu] + vQ[qv], q01 = vQ[qu + 1] + vQ[qv + 1], q02 = vQ[qu + 2] + vQ[qv + 2], q03 = vQ[qu + 3] + vQ[qv + 3];
  const q11 = vQ[qu + 4] + vQ[qv + 4], q12 = vQ[qu + 5] + vQ[qv + 5], q13 = vQ[qu + 6] + vQ[qv + 6];
  const q22 = vQ[qu + 7] + vQ[qv + 7], q23 = vQ[qu + 8] + vQ[qv + 8], q33 = vQ[qu + 9] + vQ[qv + 9];

  const uo = u * 3, vo = v * 3;
  const x0 = wPos[uo], y0 = wPos[uo + 1], z0 = wPos[uo + 2];
  const x1 = wPos[vo], y1 = wPos[vo + 1], z1 = wPos[vo + 2];
  const ex = x1 - x0, ey = y1 - y0, ez = z1 - z0, eLen2 = ex * ex + ey * ey + ez * ez;

  // Pin collapses from interior into open-boundary or UV/crease seam vertices so borders/seams never drift or tear
  const bu = vBorder[u], bv = vBorder[v], su = vSeam[u], sv = vSeam[v];
  if ((bu && !bv) || (!bu && !bv && su && !sv)) {
    const e0 = q00 * x0 * x0 + 2 * (q01 * x0 * y0 + q02 * x0 * z0 + q03 * x0 + q12 * y0 * z0 + q13 * y0 + q23 * z0) + q11 * y0 * y0 + q22 * z0 * z0 + q33;
    const err = e0 > 0 ? e0 : 0;
    out[0] = err + eLen2 * lenReg; out[1] = err; out[2] = x0; out[3] = y0; out[4] = z0;
    return;
  }
  if ((bv && !bu) || (!bu && !bv && sv && !su)) {
    const e1 = q00 * x1 * x1 + 2 * (q01 * x1 * y1 + q02 * x1 * z1 + q03 * x1 + q12 * y1 * z1 + q13 * y1 + q23 * z1) + q11 * y1 * y1 + q22 * z1 * z1 + q33;
    const err = e1 > 0 ? e1 : 0;
    out[0] = err + eLen2 * lenReg; out[1] = err; out[2] = x1; out[3] = y1; out[4] = z1;
    return;
  }

  const mx = (x0 + x1) * 0.5, my = (y0 + y1) * 0.5, mz = (z0 + z1) * 0.5;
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

// Fast link-condition-first + normal-flip + seam/island validation (caches u's pairs in L1 scratch)
function qemCanCollapse(wPos, triV, triC, triDead, vtHead, vtTri, vtNext, vBorder, vSeam, vMark, markId, uTmp, u, v, px, py, pz) {
  const oppMark = markId + 1;
  const maxU = uTmp.length - 2;
  let sharedTris = 0, sharedT0 = -1, sharedT1 = -1, vHasOppEdge = false, uCnt = 0, vCnt = 0;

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
      if (sharedTris === 0) sharedT0 = t;
      else if (sharedTris === 1) sharedT1 = t;
      sharedTris++;
      const opp = a !== u && a !== v ? a : (b !== u && b !== v ? b : c);
      vMark[opp] = oppMark;
    } else {
      const x = a === u ? b : a, y = c === u ? b : c;
      if (vMark[x] !== oppMark) vMark[x] = markId;
      if (vMark[y] !== oppMark) vMark[y] = markId;
      if (uCnt >= maxU) return false;
      uTmp[uCnt++] = x; uTmp[uCnt++] = y;
    }
  }
  if (sharedTris === 0 || sharedTris > 2 || (vBorder[u] && vBorder[v] && sharedTris > 1)) return false;

  // Do not collapse a non-seam interior edge bridging two distinct UV/crease seams
  if (sharedTris === 2 && vSeam[u] && vSeam[v]) {
    const o0 = sharedT0 * 3, o1 = sharedT1 * 3;
    const cu0 = triV[o0] === u ? triC[o0] : (triV[o0 + 1] === u ? triC[o0 + 1] : triC[o0 + 2]);
    const cv0 = triV[o0] === v ? triC[o0] : (triV[o0 + 1] === v ? triC[o0 + 1] : triC[o0 + 2]);
    const cu1 = triV[o1] === u ? triC[o1] : (triV[o1 + 1] === u ? triC[o1 + 1] : triC[o1 + 2]);
    const cv1 = triV[o1] === v ? triC[o1] : (triV[o1 + 1] === v ? triC[o1 + 1] : triC[o1 + 2]);
    if (cu0 === cu1 && cv0 === cv1) return false;
  }

  prev = -1; ni = vtHead[v];
  while (ni !== -1) {
    const next = vtNext[ni], t = vtTri[ni];
    if (triDead[t]) { if (prev === -1) vtHead[v] = next; else vtNext[prev] = next; ni = next; continue; }
    prev = ni; ni = next;
    const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
    if (a === u || b === u || c === u) continue;
    vCnt++;
    const x = a === v ? b : a, y = c === v ? b : c;
    if (vMark[x] === markId || vMark[y] === markId) return false;
    if (sharedTris === 2 && vMark[x] === oppMark && vMark[y] === oppMark) vHasOppEdge = true;
    if (qemTriFlips(wPos, x, y, v, px, py, pz)) return false;
  }

  // Never annihilate an isolated 1- or 2-triangle island into nothing
  if (uCnt === 0 && vCnt === 0) return false;

  for (let k = 0; k < uCnt; k += 2) {
    const x = uTmp[k], y = uTmp[k + 1];
    if (vHasOppEdge && vMark[x] === oppMark && vMark[y] === oppMark) return false;
    if (qemTriFlips(wPos, x, y, u, px, py, pz)) return false;
  }
  return true;
}

function qemAddPlanePenalty(vQ, wPos, triV, u, v, t, weightScale, lenScale) {
  const to = t * 3, a = triV[to] * 3, b = triV[to + 1] * 3, c = triV[to + 2] * 3;
  const ax = wPos[a], ay = wPos[a + 1], az = wPos[a + 2];
  const e1x = wPos[b] - ax, e1y = wPos[b + 1] - ay, e1z = wPos[b + 2] - az;
  const e2x = wPos[c] - ax, e2y = wPos[c + 1] - ay, e2z = wPos[c + 2] - az;
  const tnx = e1y * e2z - e1z * e2y, tny = e1z * e2x - e1x * e2z, tnz = e1x * e2y - e1y * e2x;
  const tl = Math.sqrt(tnx * tnx + tny * tny + tnz * tnz);
  if (tl <= 1e-14) return;
  const uo = u * 3, vo = v * 3;
  const ux = wPos[uo], uy = wPos[uo + 1], uz = wPos[uo + 2];
  const ex = wPos[vo] - ux, ey = wPos[vo + 1] - uy, ez = wPos[vo + 2] - uz;
  const bnx = ey * tnz - ez * tny, bny = ez * tnx - ex * tnz, bnz = ex * tny - ey * tnx;
  const bl = Math.sqrt(bnx * bnx + bny * bny + bnz * bnz);
  if (bl <= 1e-14) return;
  const invB = 1 / bl, pnx = bnx * invB, pny = bny * invB, pnz = bnz * invB;
  const bd = -(pnx * ux + pny * uy + pnz * uz);
  const wb = Math.max(tl * weightScale, (ex * ex + ey * ey + ez * ez) * lenScale);
  const wx = wb * pnx, wy = wb * pny, wz = wb * pnz, wd = wb * bd;
  const q00 = wx * pnx, q01 = wx * pny, q02 = wx * pnz, q03 = wx * bd, q11 = wy * pny, q12 = wy * pnz, q13 = wy * bd, q22 = wz * pnz, q23 = wz * bd, q33 = wd * bd;
  let q = u * 10;
  vQ[q] += q00; vQ[q + 1] += q01; vQ[q + 2] += q02; vQ[q + 3] += q03; vQ[q + 4] += q11; vQ[q + 5] += q12; vQ[q + 6] += q13; vQ[q + 7] += q22; vQ[q + 8] += q23; vQ[q + 9] += q33;
  q = v * 10;
  vQ[q] += q00; vQ[q + 1] += q01; vQ[q + 2] += q02; vQ[q + 3] += q03; vQ[q + 4] += q11; vQ[q + 5] += q12; vQ[q + 6] += q13; vQ[q + 7] += q22; vQ[q + 8] += q23; vQ[q + 9] += q33;
}

// 2D tangent-plane barycentric UV projection of P onto triangle (A, B, C) for tiling-UV preservation
function qemBaryUv(pPos, cAttr, pu, pv, pw, cu, cv, cw, px, py, pz, outUv) {
  const ao = pu * 3, bo = pv * 3, co = pw * 3;
  const ax = pPos[ao], ay = pPos[ao + 1], az = pPos[ao + 2];
  const e1x = pPos[bo] - ax, e1y = pPos[bo + 1] - ay, e1z = pPos[bo + 2] - az;
  const e2x = pPos[co] - ax, e2y = pPos[co + 1] - ay, e2z = pPos[co + 2] - az;
  const dpx = px - ax, dpy = py - ay, dpz = pz - az;
  const d11 = e1x * e1x + e1y * e1y + e1z * e1z;
  const d12 = e1x * e2x + e1y * e2y + e1z * e2z;
  const d22 = e2x * e2x + e2y * e2y + e2z * e2z;
  const det = d11 * d22 - d12 * d12;
  if (det <= 1e-16) return false;
  const d1p = e1x * dpx + e1y * dpy + e1z * dpz;
  const d2p = e2x * dpx + e2y * dpy + e2z * dpz;
  const wB = (d22 * d1p - d12 * d2p) / det;
  const wC = (d11 * d2p - d12 * d1p) / det;
  const wA = 1 - wB - wC;
  if (Math.abs(wA) + Math.abs(wB) + Math.abs(wC) > 3.5) return false;
  const ua = cu * 9, va = cv * 9, wa = cw * 9;
  outUv[0] = wA * cAttr[ua + 3] + wB * cAttr[va + 3] + wC * cAttr[wa + 3];
  outUv[1] = wA * cAttr[ua + 4] + wB * cAttr[va + 4] + wC * cAttr[wa + 4];
  return Number.isFinite(outUv[0]) && Number.isFinite(outUv[1]);
}

// Top-level position-welded, seam-preserving QEM multi-LOD chain generator
function runQemLodChain(vDataIn, vCount0, lod0IdxArr, lod0Tris, objCx, objCy, objCz, objR, maxLodLevels, hasCustomRed, targetReduction, emitLevel) {
  const invR = 1 / Math.max(objR, 1e-6);

  // 1. Spatial position welding (normalised unit-sphere coords) -> watertight across UV seams, poles & flat-shaded soups
  let pHtSz = 1024;
  while (pHtSz < vCount0 * 2) pHtSz <<= 1;
  const pHtMask = pHtSz - 1;
  const pHtHead = new Int32Array(pHtSz).fill(-1);
  const pHtNext = new Int32Array(vCount0);
  const pPosRaw = new Float32Array(vCount0 * 3);
  const vToP = new Int32Array(vCount0);
  const pWeldCnt = new Uint32Array(vCount0);
  let pCount = 0;

  for (let v = 0; v < vCount0; v++) {
    const s = v * 12;
    const rx = vDataIn[s], ry = vDataIn[s + 1], rz = vDataIn[s + 2];
    const x = Number.isFinite(rx) ? (rx - objCx) * invR : 0;
    const y = Number.isFinite(ry) ? (ry - objCy) * invR : 0;
    const z = Number.isFinite(rz) ? (rz - objCz) * invR : 0;
    const qx = Math.round(x * 1e5) | 0, qy = Math.round(y * 1e5) | 0, qz = Math.round(z * 1e5) | 0;
    const h = (Math.imul(qx, 73856093) ^ Math.imul(qy, 19349663) ^ Math.imul(qz, 83492791)) & pHtMask;
    let found = -1;
    for (let p = pHtHead[h]; p !== -1; p = pHtNext[p]) {
      const po = p * 3, dx = pPosRaw[po] - x, dy = pPosRaw[po + 1] - y, dz = pPosRaw[po + 2] - z;
      if (dx * dx + dy * dy + dz * dz <= 1e-9) { found = p; break; }
    }
    if (found !== -1) {
      vToP[v] = found;
      pWeldCnt[found]++;
    } else {
      const p = pCount++;
      const po = p * 3;
      pPosRaw[po] = x; pPosRaw[po + 1] = y; pPosRaw[po + 2] = z;
      pHtNext[p] = pHtHead[h]; pHtHead[h] = p;
      vToP[v] = p;
      pWeldCnt[p] = 1;
    }
  }

  // Initial welded triangle position indices + boundary-straddler cleanup weld (catches rounding boundary splits)
  const triV = new Int32Array(lod0Tris * 3);
  const triDead = new Uint8Array(lod0Tris);
  let aliveTris = 0;
  for (let t = 0; t < lod0Tris; t++) {
    const o = t * 3;
    const a = vToP[lod0IdxArr[o]], b = vToP[lod0IdxArr[o + 1]], c = vToP[lod0IdxArr[o + 2]];
    triV[o] = a; triV[o + 1] = b; triV[o + 2] = c;
    if (a === b || b === c || c === a) triDead[t] = 1;
    else aliveTris++;
  }

  // Edge hash table reused for boundary straddler check & QEM waves
  let htSz = 1024;
  while (htSz < lod0Tris * 3) htSz <<= 1;
  const htMask = htSz - 1;
  const htEdge = new Int32Array(htSz);
  const htStamp = new Uint16Array(htSz);
  let curStamp = 1;

  let eCap = Math.max(256, Math.ceil(lod0Tris * 1.65));
  let eRec = new Int32Array(eCap * 2);
  let eT = new Int32Array(eCap), eT2 = new Int32Array(eCap), eCnt = new Uint8Array(eCap);

  // Quick boundary check for quantization straddlers (vertices within 1e-4 across cell boundaries)
  {
    let bEdgeCount = 0;
    for (let t = 0; t < lod0Tris; t++) {
      if (triDead[t]) continue;
      const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
      for (let ek = 0; ek < 3; ek++) {
        const u0 = ek === 0 ? a : (ek === 1 ? b : c);
        const v0 = ek === 0 ? b : (ek === 1 ? c : a);
        const lo = u0 < v0 ? u0 : v0, hi = u0 < v0 ? v0 : u0;
        let sl = (Math.imul(lo, 73856093) ^ Math.imul(hi, 19349663)) & htMask;
        while (true) {
          if (htStamp[sl] !== curStamp) {
            if (bEdgeCount >= eCap) {
              eCap <<= 1;
              eRec = growTyped(eRec, bEdgeCount * 2, eCap * 2);
              eT = growTyped(eT, bEdgeCount, eCap); eT2 = growTyped(eT2, bEdgeCount, eCap); eCnt = growTyped(eCnt, bEdgeCount, eCap);
            }
            const ei = bEdgeCount++, ro = ei << 1;
            htStamp[sl] = curStamp; htEdge[sl] = ei;
            eRec[ro] = lo; eRec[ro + 1] = hi; eCnt[ei] = 1;
            break;
          }
          const ei = htEdge[sl], ro = ei << 1;
          if (eRec[ro] === lo && eRec[ro + 1] === hi) { if (eCnt[ei] < 255) eCnt[ei]++; break; }
          sl = (sl + 1) & htMask;
        }
      }
    }
    const isBndP = new Uint8Array(pCount);
    let bndCount = 0;
    for (let e = 0; e < bEdgeCount; e++) {
      if (eCnt[e] !== 1) continue;
      const ro = e << 1, u = eRec[ro], v = eRec[ro + 1];
      if (!isBndP[u]) { isBndP[u] = 1; bndCount++; }
      if (!isBndP[v]) { isBndP[v] = 1; bndCount++; }
    }
    if (bndCount > 1) {
      let bHtSz = 256;
      while (bHtSz < bndCount * 2) bHtSz <<= 1;
      const bHtMask = bHtSz - 1;
      const bHead = new Int32Array(bHtSz).fill(-1);
      const bList = new Int32Array(bndCount);
      const bNext = new Int32Array(bndCount);
      const pParent = new Int32Array(pCount);
      for (let i = 0; i < pCount; i++) pParent[i] = i;
      const findR = (x) => { while (pParent[x] !== x) { pParent[x] = pParent[pParent[x]]; x = pParent[x]; } return x; };
      let bi = 0, mergedAny = false;
      for (let p = 0; p < pCount; p++) {
        if (!isBndP[p]) continue;
        const po = p * 3, x = pPosRaw[po], y = pPosRaw[po + 1], z = pPosRaw[po + 2];
        const ix = Math.floor(x * 1e4), iy = Math.floor(y * 1e4), iz = Math.floor(z * 1e4);
        for (let dx = -1; dx <= 1; dx++) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dz = -1; dz <= 1; dz++) {
              const h = (Math.imul(ix + dx, 73856093) ^ Math.imul(iy + dy, 19349663) ^ Math.imul(iz + dz, 83492791)) & bHtMask;
              for (let ni = bHead[h]; ni !== -1; ni = bNext[ni]) {
                const q = bList[ni], qo = q * 3;
                const ddx = pPosRaw[qo] - x, ddy = pPosRaw[qo + 1] - y, ddz = pPosRaw[qo + 2] - z;
                if (ddx * ddx + ddy * ddy + ddz * ddz <= 1e-8) {
                  const rp = findR(p), rq = findR(q);
                  if (rp !== rq) { pParent[rp] = rq; mergedAny = true; }
                }
              }
            }
          }
        }
        const h0 = (Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663) ^ Math.imul(iz, 83492791)) & bHtMask;
        bList[bi] = p; bNext[bi] = bHead[h0]; bHead[h0] = bi++;
      }
      if (mergedAny) {
        const remap = new Int32Array(pCount).fill(-1);
        let newPCount = 0;
        for (let p = 0; p < pCount; p++) {
          const r = findR(p);
          if (remap[r] === -1) {
            const np = newPCount++;
            remap[r] = np;
            pPosRaw[np * 3] = pPosRaw[r * 3]; pPosRaw[np * 3 + 1] = pPosRaw[r * 3 + 1]; pPosRaw[np * 3 + 2] = pPosRaw[r * 3 + 2];
          }
        }
        pWeldCnt.fill(0, 0, newPCount);
        for (let v = 0; v < vCount0; v++) {
          const np = remap[findR(vToP[v])];
          vToP[v] = np;
          pWeldCnt[np]++;
        }
        pCount = newPCount;
        aliveTris = 0;
        for (let t = 0; t < lod0Tris; t++) {
          const o = t * 3;
          const a = vToP[lod0IdxArr[o]], b = vToP[lod0IdxArr[o + 1]], c = vToP[lod0IdxArr[o + 2]];
          triV[o] = a; triV[o + 1] = b; triV[o + 2] = c;
          if (a === b || b === c || c === a) triDead[t] = 1;
          else { triDead[t] = 0; aliveTris++; }
        }
      }
    }
    curStamp++;
  }

  const wPos = pPosRaw.subarray(0, pCount * 3);

  // 2. Per-position attribute wedge deduplication (preserves UV seams & hard >32deg creases; smoothly merges flat soups)
  const pCornerHead = new Int32Array(pCount).fill(-1);
  const cNextInP = new Int32Array(vCount0);
  const cAttrRaw = new Float32Array(vCount0 * 9);
  const cNormAcc = new Float32Array(vCount0 * 3);
  const cMergeCnt = new Uint32Array(vCount0);
  const cOrigVert = new Int32Array(vCount0);
  const vToC = new Int32Array(vCount0);
  let cCount = 0;

  for (let v = 0; v < vCount0; v++) {
    const p = vToP[v], s = v * 12;
    const nx = vDataIn[s + 3], ny = vDataIn[s + 4], nz = vDataIn[s + 5];
    const uvx = vDataIn[s + 6], uvy = vDataIn[s + 7];
    const a0 = vDataIn[s + 8], a1 = vDataIn[s + 9], a2 = vDataIn[s + 10], a3 = vDataIn[s + 11];
    let found = -1;
    for (let c = pCornerHead[p]; c !== -1; c = cNextInP[c]) {
      const ca = c * 9;
      if (Math.abs(cAttrRaw[ca + 3] - uvx) <= 1e-3 && Math.abs(cAttrRaw[ca + 4] - uvy) <= 1e-3 &&
          (cAttrRaw[ca] * nx + cAttrRaw[ca + 1] * ny + cAttrRaw[ca + 2] * nz) >= 0.85 &&
          Math.abs(cAttrRaw[ca + 5] - a0) + Math.abs(cAttrRaw[ca + 6] - a1) <= 0.1) {
        found = c; break;
      }
    }
    if (found !== -1) {
      vToC[v] = found;
      const no = found * 3;
      cNormAcc[no] += nx; cNormAcc[no + 1] += ny; cNormAcc[no + 2] += nz;
      cMergeCnt[found]++;
      cOrigVert[found] = -1;
    } else {
      const c = cCount++, ca = c * 9, no = c * 3;
      cAttrRaw[ca] = nx; cAttrRaw[ca + 1] = ny; cAttrRaw[ca + 2] = nz;
      cAttrRaw[ca + 3] = uvx; cAttrRaw[ca + 4] = uvy;
      cAttrRaw[ca + 5] = a0; cAttrRaw[ca + 6] = a1; cAttrRaw[ca + 7] = a2; cAttrRaw[ca + 8] = a3;
      cNormAcc[no] = nx; cNormAcc[no + 1] = ny; cNormAcc[no + 2] = nz;
      cMergeCnt[c] = 1;
      cOrigVert[c] = pWeldCnt[p] === 1 ? v : -1;
      cNextInP[c] = pCornerHead[p]; pCornerHead[p] = c;
      vToC[v] = c;
    }
  }
  const cAttr = cAttrRaw.subarray(0, cCount * 9);
  for (let c = 0; c < cCount; c++) {
    if (cMergeCnt[c] > 1) {
      const no = c * 3, ca = c * 9;
      const l = len3(cNormAcc[no], cNormAcc[no + 1], cNormAcc[no + 2]);
      if (l > 1e-8) { const inv = 1 / l; cAttr[ca] = cNormAcc[no] * inv; cAttr[ca + 1] = cNormAcc[no + 1] * inv; cAttr[ca + 2] = cNormAcc[no + 2] * inv; }
    }
  }

  const triC = new Int32Array(lod0Tris * 3);
  const aliveList = new Int32Array(lod0Tris);
  let aliveCount = 0;
  for (let t = 0; t < lod0Tris; t++) {
    const o = t * 3;
    triC[o] = vToC[lod0IdxArr[o]]; triC[o + 1] = vToC[lod0IdxArr[o + 1]]; triC[o + 2] = vToC[lod0IdxArr[o + 2]];
    if (!triDead[t]) aliveList[aliveCount++] = t;
  }

  const cOutId = new Int32Array(cCount);
  const cEmittedPosVer = new Int32Array(cCount);
  const cAttrDirty = new Uint8Array(cCount);
  for (let c = 0; c < cCount; c++) {
    if (cOrigVert[c] >= 0) { cOutId[c] = cOrigVert[c]; cAttrDirty[c] = 0; }
    else { cOutId[c] = -1; cAttrDirty[c] = 1; }
  }

  const vQ = new Float32Array(pCount * 10);
  const vW = new Float32Array(pCount);
  const vVer = new Uint32Array(pCount);
  const pDirtyVer = new Int32Array(pCount);
  const vBorder = new Uint8Array(pCount);
  const vSeam = new Uint8Array(pCount);
  const vMark = new Int32Array(pCount);
  let markId = 1;

  // Pooled singly-linked welded-position -> triangle incidence lists
  const vtHead = new Int32Array(pCount).fill(-1);
  const vtTri = new Int32Array(lod0Tris * 3);
  const vtNext = new Int32Array(lod0Tris * 3);
  let vtPtr = 0;

  let edgeCount = 0;
  let totalArea = 0;
  for (let ai = 0; ai < aliveCount; ai++) {
    const t = aliveList[ai];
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
            eT = growTyped(eT, edgeCount, eCap); eT2 = growTyped(eT2, edgeCount, eCap); eCnt = growTyped(eCnt, edgeCount, eCap);
          }
          const ei = edgeCount++, ro = ei << 1;
          htStamp[sl] = curStamp; htEdge[sl] = ei;
          eRec[ro] = lo; eRec[ro + 1] = hi; eT[ei] = t; eT2[ei] = -1; eCnt[ei] = 1;
          break;
        }
        const ei = htEdge[sl], ro = ei << 1;
        if (eRec[ro] === lo && eRec[ro + 1] === hi) {
          if (eCnt[ei] === 1) eT2[ei] = t;
          if (eCnt[ei] < 255) eCnt[ei]++;
          break;
        }
        sl = (sl + 1) & htMask;
      }
    }
  }
  const avgTriArea = Math.max(totalArea / Math.max(1, aliveTris), 1e-12);
  const lenReg = avgTriArea * 1e-8;

  // Open-boundary & UV/hard-crease seam perpendicular plane penalties
  for (let e = 0; e < edgeCount; e++) {
    const cnt = eCnt[e];
    const ro = e << 1, u = eRec[ro], v = eRec[ro + 1];
    if (cnt === 1) {
      vBorder[u] = 1; vBorder[v] = 1;
      qemAddPlanePenalty(vQ, wPos, triV, u, v, eT[e], 5.0, 2.5);
    } else if (cnt === 2) {
      const t0 = eT[e], t1 = eT2[e], o0 = t0 * 3, o1 = t1 * 3;
      const cu0 = triV[o0] === u ? triC[o0] : (triV[o0 + 1] === u ? triC[o0 + 1] : triC[o0 + 2]);
      const cv0 = triV[o0] === v ? triC[o0] : (triV[o0 + 1] === v ? triC[o0 + 1] : triC[o0 + 2]);
      const cu1 = triV[o1] === u ? triC[o1] : (triV[o1 + 1] === u ? triC[o1 + 1] : triC[o1 + 2]);
      const cv1 = triV[o1] === v ? triC[o1] : (triV[o1 + 1] === v ? triC[o1 + 1] : triC[o1 + 2]);
      if (cu0 !== cu1) vSeam[u] = 1;
      if (cv0 !== cv1) vSeam[v] = 1;
      if (cu0 !== cu1 && cv0 !== cv1) {
        qemAddPlanePenalty(vQ, wPos, triV, u, v, t0, 1.0, 0.5);
      }
    }
  }

  const maxPool = Math.max(edgeCount, 64);
  const eVal = new Float32Array(maxPool * 4), hKey = new Float32Array(maxPool), hId = new Int32Array(maxPool);
  const evOut = new Float64Array(5), uvTmp0 = new Float64Array(2), uvTmp1 = new Float64Array(2);
  const attrBuf0 = new Float32Array(9), attrBuf1 = new Float32Array(9);
  const uTmp = new Int32Array(2048), tmpLodIdx = new Uint32Array(lod0Tris * 3);

  let prevTris = aliveTris, prevLodErr = 0.0;
  let vData = vDataIn, vCount = vCount0;
  let hasInitialEdges = true, hSize = 0, waveVer = 1;

  for (let lod = 1; lod < maxLodLevels && prevTris > 36; lod++) {
    const ratio = hasCustomRed ? Math.pow(targetReduction, lod) : (LOD_RATIOS[lod] ?? Math.pow(targetReduction, lod));
    const targetTris = Math.max(16, Math.round(lod0Tris * ratio));
    if (targetTris >= aliveTris) continue;

    let levelCostSum = 0, levelWeightSum = 0, levelMaxErr = 0, collapsesInLevel = 0;

    // Independent lowest-error QEM waves: persist remaining heap across LOD milestones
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

        for (let e = 0; e < nEdges; e++) {
          const r2 = e << 1, r4 = e << 2;
          qemEvalEdge(vQ, wPos, vBorder, vSeam, eRec[r2], eRec[r2 + 1], lenReg, evOut);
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
        if (vVer[u] === waveVer || vVer[v] === waveVer) continue;

        const r4 = ei << 2, err = eVal[r4], px = eVal[r4 + 1], py = eVal[r4 + 2], pz = eVal[r4 + 3];
        markId += 2;
        if (markId >= 0x7ffffff0) { vMark.fill(0); markId = 2; }
        if (!qemCanCollapse(wPos, triV, triC, triDead, vtHead, vtTri, vtNext, vBorder, vSeam, vMark, markId, uTmp, u, v, px, py, pz)) continue;

        // Collect the 1 or 2 shared triangles to pair corner wedges across seams & compute barycentric UVs
        let nSh = 0, cu0 = -1, cv0 = -1, pw0 = -1, cw0 = -1, cu1 = -1, cv1 = -1, pw1 = -1, cw1 = -1;
        for (let ni = vtHead[v]; ni !== -1; ni = vtNext[ni]) {
          const t = vtTri[ni];
          if (triDead[t]) continue;
          const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
          if (a === u || b === u || c === u) {
            const cU = a === u ? triC[o] : (b === u ? triC[o + 1] : triC[o + 2]);
            const cV = a === v ? triC[o] : (b === v ? triC[o + 1] : triC[o + 2]);
            const pW = a !== u && a !== v ? a : (b !== u && b !== v ? b : c);
            const cW = a === pW ? triC[o] : (b === pW ? triC[o + 1] : triC[o + 2]);
            if (nSh === 0) { cu0 = cU; cv0 = cV; pw0 = pW; cw0 = cW; nSh = 1; }
            else if (nSh === 1) { cu1 = cU; cv1 = cV; pw1 = pW; cw1 = cW; nSh = 2; }
          }
        }

        const up = u * 3, vp = v * 3;
        const p0x = wPos[up], p0y = wPos[up + 1], p0z = wPos[up + 2];
        const ex = wPos[vp] - p0x, ey = wPos[vp + 1] - p0y, ez = wPos[vp + 2] - p0z;
        const e2 = ex * ex + ey * ey + ez * ez;
        const tP = e2 > 1e-14 ? clamp(((px - p0x) * ex + (py - p0y) * ey + (pz - p0z) * ez) / e2, 0, 1) : 0.5;
        const sP = 1 - tP;

        const bu = vBorder[u], bv = vBorder[v], su = vSeam[u], sv = vSeam[v];
        const uPinned = (bu && !bv) || (!bu && !bv && su && !sv);
        const vPinned = (bv && !bu) || (!bu && !bv && sv && !su);

        // Compute new wedge attributes BEFORE mutating wPos[u] so barycentric projection uses pre-collapse geometry
        const interpWedge = (cu, cv, pw, cw, pwAlt, cwAlt, outA) => {
          const ua = cu * 9, va = cv * 9;
          if (uPinned) {
            for (let k = 0; k < 9; k++) outA[k] = cAttr[ua + k];
            return;
          }
          if (vPinned) {
            for (let k = 0; k < 9; k++) outA[k] = cAttr[va + k];
            return;
          }
          const nx = cAttr[ua] * sP + cAttr[va] * tP;
          const ny = cAttr[ua + 1] * sP + cAttr[va + 1] * tP;
          const nz = cAttr[ua + 2] * sP + cAttr[va + 2] * tP;
          const nl = len3(nx, ny, nz);
          if (nl > 1e-8) { const invN = 1 / nl; outA[0] = nx * invN; outA[1] = ny * invN; outA[2] = nz * invN; }
          else { outA[0] = cAttr[ua]; outA[1] = cAttr[ua + 1]; outA[2] = cAttr[ua + 2]; }
          // Seamless 2D tangent-plane barycentric UV interpolation (no wrap-snapping -> exact tiling UVs!)
          const ok0 = pw >= 0 && qemBaryUv(wPos, cAttr, u, v, pw, cu, cv, cw, px, py, pz, uvTmp0);
          const ok1 = pwAlt >= 0 && qemBaryUv(wPos, cAttr, u, v, pwAlt, cu, cv, cwAlt, px, py, pz, uvTmp1);
          if (ok0 && ok1) {
            outA[3] = (uvTmp0[0] + uvTmp1[0]) * 0.5;
            outA[4] = (uvTmp0[1] + uvTmp1[1]) * 0.5;
          } else if (ok0) {
            outA[3] = uvTmp0[0]; outA[4] = uvTmp0[1];
          } else if (ok1) {
            outA[3] = uvTmp1[0]; outA[4] = uvTmp1[1];
          } else {
            outA[3] = cAttr[ua + 3] * sP + cAttr[va + 3] * tP;
            outA[4] = cAttr[ua + 4] * sP + cAttr[va + 4] * tP;
          }
          outA[5] = cAttr[ua + 5] * sP + cAttr[va + 5] * tP;
          outA[6] = cAttr[ua + 6] * sP + cAttr[va + 6] * tP;
          outA[7] = cAttr[ua + 7] * sP + cAttr[va + 7] * tP;
          outA[8] = cAttr[ua + 8] * sP + cAttr[va + 8] * tP;
        };

        let remapCv0 = -1, remapCu0 = -1, remapCv1 = -1, remapCu1 = -1;
        if (nSh >= 1) {
          const samePair = nSh === 2 && cu0 === cu1 && cv0 === cv1;
          interpWedge(cu0, cv0, pw0, cw0, samePair ? pw1 : -1, samePair ? cw1 : -1, attrBuf0);
          remapCv0 = cv0; remapCu0 = cu0;
          const doSecond = nSh === 2 && cu1 !== cu0 && cv1 !== cv0;
          if (doSecond) {
            interpWedge(cu1, cv1, pw1, cw1, -1, -1, attrBuf1);
            remapCv1 = cv1; remapCu1 = cu1;
          }
          if (!uPinned) {
            const ua0 = cu0 * 9;
            for (let k = 0; k < 9; k++) cAttr[ua0 + k] = attrBuf0[k];
            cAttrDirty[cu0] = 1;
            if (doSecond) {
              const ua1 = cu1 * 9;
              for (let k = 0; k < 9; k++) cAttr[ua1 + k] = attrBuf1[k];
              cAttrDirty[cu1] = 1;
            }
          }
        }

        wPos[up] = px; wPos[up + 1] = py; wPos[up + 2] = pz;
        pDirtyVer[u]++;
        const qu = u * 10, qv = v * 10;
        vQ[qu] += vQ[qv]; vQ[qu + 1] += vQ[qv + 1]; vQ[qu + 2] += vQ[qv + 2]; vQ[qu + 3] += vQ[qv + 3]; vQ[qu + 4] += vQ[qv + 4];
        vQ[qu + 5] += vQ[qv + 5]; vQ[qu + 6] += vQ[qv + 6]; vQ[qu + 7] += vQ[qv + 7]; vQ[qu + 8] += vQ[qv + 8]; vQ[qu + 9] += vQ[qv + 9];
        vW[u] += vW[v];
        vBorder[u] |= vBorder[v];
        vSeam[u] |= vSeam[v];
        vVer[u] = waveVer; vVer[v] = waveVer;

        const wNorm = Math.max(vW[u], avgTriArea * 0.25);
        levelCostSum += err; levelWeightSum += wNorm;
        const unitErr = err / wNorm;
        if (unitErr > levelMaxErr) levelMaxErr = unitErr;
        collapsesInLevel++; collapsesInWave++;

        // Splice v's surviving triangles onto u, remap paired corner wedges, and mark shared triangles dead
        let ni = vtHead[v];
        while (ni !== -1) {
          const next = vtNext[ni], t = vtTri[ni];
          if (!triDead[t]) {
            const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
            if (a === u || b === u || c === u) {
              triDead[t] = 1; aliveTris--;
            } else {
              let slot = o + 2;
              if (a === v) slot = o;
              else if (b === v) slot = o + 1;
              triV[slot] = u;
              const curC = triC[slot];
              if (curC === remapCv0) triC[slot] = remapCu0;
              else if (curC === remapCv1) triC[slot] = remapCu1;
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
    const qemErr = Math.max(rmsDisp * 4.5, Math.min(peakDisp * 0.9, rmsDisp * 7.0));
    const lodErr = Math.max(prevLodErr * 1.15 + objR * 1e-5, prevLodErr + qemErr);
    prevLodErr = lodErr;

    // Compact aliveList & snapshot surviving triangles with copy-on-write vertex pool (bit-identical seam positions)
    let kept = 0, writeA = 0;
    for (let ai = 0; ai < aliveCount; ai++) {
      const t = aliveList[ai];
      if (triDead[t]) continue;
      aliveList[writeA++] = t;
      const o = t * 3, a = triV[o], b = triV[o + 1], c = triV[o + 2];
      if (a === b || b === c || c === a) continue;
      const dst = kept++ * 3;
      for (let k = 0; k < 3; k++) {
        const pi = triV[o + k], ci = triC[o + k];
        if (cOutId[ci] < 0 || cEmittedPosVer[ci] !== pDirtyVer[pi] || cAttrDirty[ci]) {
          const nid = vCount++;
          if (vCount * 12 > vData.length) vData = growTyped(vData, nid * 12, vCount * 12);
          const pOff = pi * 3, aOff = ci * 9, dOff = nid * 12;
          vData[dOff] = wPos[pOff] * objR + objCx;
          vData[dOff + 1] = wPos[pOff + 1] * objR + objCy;
          vData[dOff + 2] = wPos[pOff + 2] * objR + objCz;
          for (let j = 0; j < 9; j++) vData[dOff + 3 + j] = cAttr[aOff + j];
          cOutId[ci] = nid;
          cEmittedPosVer[ci] = pDirtyVer[pi];
          cAttrDirty[ci] = 0;
        }
        tmpLodIdx[dst + k] = cOutId[ci];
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
const BUILD_MESHLET_KNOWN_KEYS = new Set(['maxTrisPerMeshlet', 'maxLodLevels', 'targetReduction']);

export function buildMeshletHierarchy(mesh, opts = {}) {
  const t0 = performance.now();
  if (opts && typeof opts === 'object') warnUnknownKeys(opts, BUILD_MESHLET_KNOWN_KEYS, 'buildMeshletHierarchy');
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

  // 1. Flat 12-float/vertex pool + global AABB (skipping non-finite vertices)
  let vData = new Float32Array(Math.max(64, Math.ceil(vCount0 * 2.1)) * 12), vCount = vCount0;
  const vValid = new Uint8Array(vCount0);
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let v = 0; v < vCount0; v++) {
    const p3 = v * 3, o = v * 12, x = pos[p3], y = pos[p3 + 1], z = pos[p3 + 2];
    const fin = Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z);
    if (fin) {
      vValid[v] = 1;
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      vData[o] = x; vData[o + 1] = y; vData[o + 2] = z;
    } else {
      vData[o] = 0; vData[o + 1] = 0; vData[o + 2] = 0;
    }
    const nx = norms[p3], ny = norms[p3 + 1], nz = norms[p3 + 2];
    vData[o + 3] = Number.isFinite(nx) ? nx : 0;
    vData[o + 4] = Number.isFinite(ny) ? ny : 1;
    vData[o + 5] = Number.isFinite(nz) ? nz : 0;
    if (uvs) {
      const uu = uvs[v * 2], vv = uvs[v * 2 + 1];
      vData[o + 6] = Number.isFinite(uu) ? uu : 0;
      vData[o + 7] = Number.isFinite(vv) ? vv : 0;
    }
    if (attrs) {
      const a4 = v * 4;
      vData[o + 8] = Number.isFinite(attrs[a4]) ? attrs[a4] : 0;
      vData[o + 9] = Number.isFinite(attrs[a4 + 1]) ? attrs[a4 + 1] : 1;
      vData[o + 10] = Number.isFinite(attrs[a4 + 2]) ? attrs[a4 + 2] : 0;
      vData[o + 11] = Number.isFinite(attrs[a4 + 3]) ? attrs[a4 + 3] : 1;
    } else { vData[o + 9] = 1; vData[o + 11] = 1; }
  }
  if (!Number.isFinite(minX)) { minX = minY = minZ = 0; maxX = maxY = maxZ = 0; }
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
    if (!vValid[i0] || !vValid[i1] || !vValid[i2]) continue;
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
    if (!vValid[v]) continue;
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

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];
  for (let i = 0; i < 4; i++) {
    const b0 = b[i * 4], b1 = b[i * 4 + 1], b2 = b[i * 4 + 2], b3 = b[i * 4 + 3];
    out[i * 4]     = b0 * a00 + b1 * a10 + b2 * a20 + b3 * a30;
    out[i * 4 + 1] = b0 * a01 + b1 * a11 + b2 * a21 + b3 * a31;
    out[i * 4 + 2] = b0 * a02 + b1 * a12 + b2 * a22 + b3 * a32;
    out[i * 4 + 3] = b0 * a03 + b1 * a13 + b2 * a23 + b3 * a33;
  }
  return out;
}

function deriveCameraProjection(vp, height, fallbackFovRad) {
  const wLen = len3(vp[3], vp[7], vp[11]);
  const isOrtho = wLen < 1e-5 && Math.abs(vp[15]) > 1e-5;
  const fy = len3(vp[1], vp[5], vp[9]);
  const projScale = fy > 1e-7 ? (height * 0.5) * fy : height / (2 * Math.tan(fallbackFovRad * 0.5));
  return { isOrtho, projScale };
}

function buildReversedZViewProj(camera, width, height) {
  const cam = camera || {};
  let pos = cam.pos ?? cam.position ?? cam.eye ?? null;
  if (!pos && cam.view && cam.view.length >= 16) {
    const v = cam.view;
    pos = [
      -(v[0] * v[12] + v[1] * v[13] + v[2] * v[14]),
      -(v[4] * v[12] + v[5] * v[13] + v[6] * v[14]),
      -(v[8] * v[12] + v[9] * v[13] + v[10] * v[14]),
    ];
  }
  if (!pos) pos = [0, 3, 10];
  const tgt = cam.target ?? cam.lookAt ?? [0, 0, 0], up = cam.up ?? [0, 1, 0];
  const rawFov = cam.fovY ?? cam.fov ?? cam.fovDeg ?? 48, fovRad = rawFov > 3.2 ? rawFov * (Math.PI / 180) : rawFov;
  const suppliedVp = cam.viewProjReversedZ ?? cam.viewProj;
  if (suppliedVp) {
    const { isOrtho, projScale } = deriveCameraProjection(suppliedVp, height, fovRad);
    return { vp: suppliedVp, camPos: pos, fovRad, isOrtho, projScale };
  }
  let vw = cam.view;
  if (!vw) {
    let zx = pos[0] - tgt[0], zy = pos[1] - tgt[1], zz = pos[2] - tgt[2], l = len3(zx, zy, zz) || 1;
    zx /= l; zy /= l; zz /= l;
    let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    l = len3(xx, xy, xz);
    if (l < 1e-8) { xx = 1; xy = 0; xz = 0; } else { xx /= l; xy /= l; xz /= l; }
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    const tx = -(xx * pos[0] + xy * pos[1] + xz * pos[2]), ty = -(yx * pos[0] + yy * pos[1] + yz * pos[2]), tz = -(zx * pos[0] + zy * pos[1] + zz * pos[2]);
    vw = new Float32Array([xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0, tx, ty, tz, 1]);
  }
  const suppliedP = cam.projReversedZ ?? cam.proj;
  let pm = suppliedP;
  if (!pm) {
    const near = cam.near ?? 0.05, far = cam.far ?? 1500, f = 1 / Math.tan(fovRad * 0.5), fa = f / (Math.max(1, width) / Math.max(1, height));
    pm = new Float32Array([fa, 0, 0, 0, 0, f, 0, 0, 0, 0, near / (far - near), -1, 0, 0, (far * near) / (far - near), 0]);
  }
  const vp = mat4Mul(pm, vw);
  const { isOrtho, projScale } = deriveCameraProjection(vp, height, fovRad);
  return { vp, camPos: pos, fovRad, isOrtho, projScale };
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
  return parseColorLinear(inp, fb, hdr);
}

function packInstancesBatch(assets, assetStarts, list, hasOwnMats = false, runtimeId = 'meshlet') {
  const arr = Array.isArray(list) ? list : (list == null ? [{}] : []);
  const buf = new ArrayBuffer(arr.length * MESHLET_INSTANCE_BYTES);
  const f32 = new Float32Array(buf), u32 = new Uint32Array(buf);
  const assetMaxLodClusters = new Uint32Array(assets.length);
  const assetMaxTiles = new Uint32Array(assets.length);
  for (let a = 0; a < assets.length; a++) {
    const as = assets[a];
    const lrs = as.lodRanges;
    let mx = as.stats.lod0Meshlets ?? 0;
    if (Array.isArray(lrs)) for (let l = 0; l < lrs.length; l++) if (lrs[l].count > mx) mx = lrs[l].count;
    if (mx === 0 && as.stats.totalMeshlets > 0) mx = as.stats.totalMeshlets;
    assetMaxLodClusters[a] = mx;
    assetMaxTiles[a] = mx > 0 ? Math.ceil(mx / 64) : 0;
  }
  const pickMap = new Map();
  let work = 0, maxWorkTiles = 0, maxVisibleClusters = 0, lod0Tris = 0;
  for (let i = 0; i < arr.length; i++) {
    const inst = arr[i];
    const rawIdx = inst?.assetIndex ?? 0;
    if (typeof rawIdx !== 'number' || !Number.isInteger(rawIdx) || rawIdx < 0 || rawIdx >= assets.length) {
      throw new RangeError(`[Gelatin4] Meshlet instance ${i} has invalid assetIndex=${rawIdx} (valid range: 0..${assets.length - 1}).`);
    }
    const aIdx = rawIdx;
    const mc = assets[aIdx].stats.totalMeshlets;
    lod0Tris += assets[aIdx].stats.lod0Triangles;
    const m = inst?.matrix ?? mat4FromTRS(inst?.pos ?? inst?.position, inst?.rot ?? inst?.rotation, inst?.scale ?? [1, 1, 1], inst?.quat ?? inst?.quaternion);
    const o = i * 24;
    const s0 = len3(m[0], m[1], m[2]), s1 = len3(m[4], m[5], m[6]), s2 = len3(m[8], m[9], m[10]);
    const maxS = Math.max(s0, s1, s2, 1e-6), minS = Math.min(s0, s1, s2);
    const orth = Math.abs(m[0] * m[4] + m[1] * m[5] + m[2] * m[6]) + Math.abs(m[0] * m[8] + m[1] * m[9] + m[2] * m[10]) + Math.abs(m[4] * m[8] + m[5] * m[9] + m[6] * m[10]);
    const isSheared = orth > maxS * maxS * 0.02;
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
      ((det < 0 || minS / maxS < 0.985 || isSheared || inst?.disableConeCull) ? 1 : 0) |
      (hasCol ? 2 : 0) | (hasRough ? 4 : 0) | (hasMetal ? 8 : 0) |
      (!hasOwnMats && !hasExplicitMat && (hasCol || hasRough || hasMetal) ? 16 : 0) |
      (det < 0 ? 32 : 0);
    const label = inst?.id != null ? String(inst.id) : `${runtimeId}_${i}`;
    let pid = inst?.pickId != null ? ((inst.pickId >>> 0) || 1) : stablePickId(`${runtimeId}:${i}:${label}`);
    if (inst?.pickId == null && pickMap.has(pid)) {
      let probe = pid;
      do { probe = (probe & 0x00ffffff) + 1; if (probe > 0x00ffffff) probe = 1; } while (pickMap.has(probe));
      pid = probe;
    }
    pickMap.set(pid, { id: label, instanceIndex: i, runtimeId, pickId: pid });
    f32.set([m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14], maxS, inst?.errorScale ?? 1, inst?.lodBias ?? 0, 0], o);
    u32.set([
      assetStarts[aIdx], mc, matId, pid,
      pack4x8Unorm(col[0], col[1], col[2], rough),
      pack4x8Unorm(metal, 0, 0, 0),
      flags, aIdx,
    ], o + 16);
    work += mc;
    maxWorkTiles += assetMaxTiles[aIdx];
    maxVisibleClusters += assetMaxLodClusters[aIdx];
  }
  return { buf, f32, u32, count: arr.length, totalWork: work, maxWorkTiles, maxVisibleClusters, lod0Tris, list: arr, pickMap };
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
  const hasEm = m.emissive != null || m.emissiveTexture != null;
  const em = m.emissive != null ? parseColorLin(m.emissive, [0, 0, 0], true) : (m.emissiveTexture != null ? [1, 1, 1] : [0, 0, 0]);
  const wc = parseColorLin(m.edgeWearColor ?? m.wearColor, bc.map((c) => Math.min(1, c * 1.32 + 0.1)));
  const tri = m.triplanar;
  const triW = typeof tri === 'boolean' ? (tri ? 1 : 0) : (m.triplanarWeight ?? tri ?? 0);
  const flags = (m.flags ?? 0) | (m._extFlags ?? 0), isExt = (flags & 1) !== 0;
  const layer = resolveTextureLayer(m._extLayer ?? m.texture ?? m.textureLayer ?? m.pbrLayer, customLayerMap);
  const hasProc = !isExt && layer >= 0;
  out.set([
    bc[0], bc[1], bc[2], clamp(m.roughness ?? 0.42, 0.03, 0.98),
    clamp(m.metallic ?? m.metalness ?? 0.15, 0, 1), clamp(m.clearcoat ?? 0, 0, 1), clamp(m.clearcoatRoughness ?? 0.08, 0.02, 1), Math.max(1, m.ior ?? 1.5),
    em[0], em[1], em[2], m.emissiveIntensity ?? m.emissiveStrength ?? (hasEm ? 1 : 0),
    layer, m.uvScale ?? m.tiling ?? 1, triW, m.normalStrength ?? m.bumpStrength ?? m.normalTexture?.scale ?? 1,
    m.edgeWear ?? m.curvatureWear ?? (hasProc ? 0.3 : 0), m.cavityDarken ?? m.cavityAO ?? (hasProc ? 0.6 : 0), m.edgeWearRoughDelta ?? -0.16, m.aoStrength ?? m.occlusionTexture?.strength ?? 0.85,
    wc[0], wc[1], wc[2], clamp(m.anisotropy ?? 0, -0.95, 0.95),
    typeof m.anisoMode === 'number' ? m.anisoMode : 0, m.anisoAngle ?? 0, m.shorelineWetness ?? m.wetness ?? 0, m.moss ?? m.mossTop ?? 0,
    clamp(m.transmission ?? 0, 0, 1), Math.max(0.001, m.thickness ?? 0.05), clamp(m.dispersion ?? 0, 0, 0.18), clamp(m.alphaCutoff ?? m.alphaCutout ?? 0, 0, 1),
    0, 0, 0, clamp(m.sss ?? m.sssWrap ?? 0, 0, 1), m.wind ?? 0, m.windFreq ?? 1.25, m.doubleSided ? 1 : 0, flags,
  ], o);
}

// ============================================================================
// CPU Reference Evaluator (Exact 1:1 2-Stage Mirror of GPU Object + Cluster Cull)
// ============================================================================

export function evaluateMeshletCutCPU(assetOrAssets, instances = [{}], camera = {}, opts = {}) {
  const assets = Array.isArray(assetOrAssets) ? assetOrAssets : [assetOrAssets];
  const width = camera.width ?? opts.width ?? 1280, height = camera.height ?? opts.height ?? 720;
  const { vp, camPos, isOrtho, projScale } = buildReversedZViewProj(camera, width, height);
  const planes = new Float32Array(24);
  extractFrustumPlanesRZ(vp, planes);

  const thresh = Math.max(0, Number(opts.errorThresholdPx ?? 1.5));
  const cullMode = opts.cullMode ?? 'back';
  const useFrustum = opts.enableFrustumCull !== false;
  const useCone = opts.enableConeCull !== false && cullMode === 'back' && !isOrtho;
  const useLod = opts.enableLodCut !== false;
  const forcedLod = opts.forcedLod != null ? (opts.forcedLod | 0) : -1;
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
    const io = ii * 24;
    const aIdx = iU32[io + 23];
    const asset = assets[aIdx], mF = asset.meshletDescriptors, mU = asset.meshletDescriptorsU32;
    const mc = asset.stats.totalMeshlets;
    const lrs = asset.lodRanges ?? [{ start: 0, count: mc, minErr: 0, maxParentErr: ROOT_PARENT_ERROR }];
    const lc = Math.min(lrs.length, 8), maxAssetLod = Math.max(0, lc - 1);
    const m00 = iF32[io], m01 = iF32[io + 1], m02 = iF32[io + 2], tx = iF32[io + 3];
    const m10 = iF32[io + 4], m11 = iF32[io + 5], m12 = iF32[io + 6], ty = iF32[io + 7];
    const m20 = iF32[io + 8], m21 = iF32[io + 9], m22 = iF32[io + 10], tz = iF32[io + 11];
    const bScale = iF32[io + 12], errScale = bScale * iF32[io + 13], lodBias = iF32[io + 14];
    const noConeInst = (iU32[io + 22] & 1) !== 0;

    // Stage 1: Exact mirror of cs_cull_objects (per-instance frustum + subpixel + single LOD selection)
    const bc = asset.bounds.center;
    const owx = m00 * bc[0] + m01 * bc[1] + m02 * bc[2] + tx;
    const owy = m10 * bc[0] + m11 * bc[1] + m12 * bc[2] + ty;
    const owz = m20 * bc[0] + m21 * bc[1] + m22 * bc[2] + tz;
    const owr = asset.bounds.radius * bScale;
    if (useFrustum) {
      let out = false;
      for (let p = 0; p < 6; p++) if (planes[p * 4] * owx + planes[p * 4 + 1] * owy + planes[p * 4 + 2] * owz + planes[p * 4 + 3] < -owr) { out = true; break; }
      if (out) { culledFrustum += mc; continue; }
    }
    const ods = len3(owx - camPos[0], owy - camPos[1], owz - camPos[2]);
    const pxR = isOrtho ? (owr * projScale) : ((owr / Math.max(ods, 0.05)) * projScale);
    if ((maxDrawDist > 0 && ods - owr > maxDrawDist) || (useFrustum && pxR < 0.45)) {
      culledFrustum += mc; continue;
    }

    let sel = 0;
    if (useLod) {
      if (forcedLod >= 0) {
        sel = Math.min(forcedLod, maxAssetLod);
      } else {
        const dS = isOrtho ? 1.0 : Math.max(ods - owr, 0.05);
        for (let l = lc; l > 0; l--) {
          const ix = l - 1;
          if (((lrs[ix].minErr * errScale) / dS) * projScale <= thresh) { sel = ix; break; }
        }
        sel = clamp(sel + Math.round(lodBias), 0, maxAssetLod);
      }
    }
    const lr = lrs[sel];
    const cn = lr?.count ?? 0;
    if (mc > cn) culledLod += (mc - cn);
    if (cn === 0) continue;

    // Stage 2: Exact mirror of cs_cull_meshlets (only clusters belonging to selected LOD)
    const startM = lr.start, endM = startM + cn;
    for (let mi = startM; mi < endM; mi++) {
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

      const cutoff = mF[mo + 11];
      if (useCone && !noConeInst && cutoff < 1.5) {
        const ax0 = mF[mo + 8], ay0 = mF[mo + 9], az0 = mF[mo + 10];
        const wax = m00 * ax0 + m01 * ay0 + m02 * az0, way = m10 * ax0 + m11 * ay0 + m12 * az0, waz = m20 * ax0 + m21 * ay0 + m22 * az0;
        if ((dx * wax + dy * way + dz * waz) / (len3(wax, way, waz) || 1) > cutoff * dist + wr) { culledCone++; continue; }
      }

      const tc = mU[mo + 17];
      visible.push({ instanceIndex: ii, meshletIndex: assetStarts[aIdx] + mi, localMeshletIndex: mi, lodLevel: sel, triCount: tc });
      visibleTriangles += tc; perLodVisible[sel]++; perLodTriangles[sel] += tc;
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

const HIZ_TEST_WGSL = `fn isHiZOccluded(c:vec3f,r:f32)->bool{if(u_cull.hz.w<0.5){return false;}let vp=u_cull.pvp;let cc=vp*vec4f(c,1.0);let wR=vec3f(vp[0].w,vp[1].w,vp[2].w);let isO=dot(wR,wR)<1e-8;if(!isO&&cc.w-r<=max(u_cull.cp.w,0.05)*1.15){return false;}let zR=vec3f(vp[0].z,vp[1].z,vp[2].z);let fw=select(mNorm(wR,vec3f(0.0,0.0,-1.0)),-mNorm(zR,vec3f(0.0,0.0,1.0)),isO);let nc=vp*vec4f(c-fw*r,1.0);if(nc.w<=1e-4){return false;}let nz=nc.z/nc.w;if(nz>=1.0){return false;}let rx=mNorm(cross(fw,select(vec3f(0.0,1.0,0.0),vec3f(1.0,0.0,0.0),abs(fw.y)>0.95)),vec3f(1.0,0.0,0.0));let ux=cross(rx,fw);let dR=vp*vec4f(rx*r,0.0);let dU=vp*vec4f(ux*r,0.0);let dF=vp*vec4f(fw*r,0.0);var mn=vec2f(2.0);var mx=vec2f(-1.0);for(var i=0u;i<8u;i++){let p=cc+dR*select(-1.0,1.0,(i&1u)!=0u)+dU*select(-1.0,1.0,(i&2u)!=0u)+dF*select(-1.0,1.0,(i&4u)!=0u);if(p.w<=1e-4){return false;}let nd=p.xy/p.w;let u=vec2f(nd.x*0.5+0.5,0.5-nd.y*0.5);mn=min(mn,u);mx=max(mx,u);}if(mn.x<0.0||mx.x>1.0||mn.y<0.0||mx.y>1.0){return false;}let hw=u_cull.hz.x;let hh=u_cull.hz.y;let mU=u32(clamp(ceil(log2(max(max((mx.x-mn.x)*hw,(mx.y-mn.y)*hh)*1.001,1.0))),0.0,u_cull.hz.z));let mI=i32(mU);let mw=max(1,i32(hw)>>mU);let mh=max(1,i32(hh)>>mU);let md=vec2i(mw,mh)-vec2i(1);let mf=vec2f(f32(mw),f32(mh));let a=clamp(vec2i(floor(mn*mf)),vec2i(0),md);let b=clamp(vec2i(floor(mx*mf)),vec2i(0),md);return nz<min(min(textureLoad(hiZTex,a,mI).x,textureLoad(hiZTex,vec2i(b.x,a.y),mI).x),min(textureLoad(hiZTex,vec2i(a.x,b.y),mI).x,textureLoad(hiZTex,b,mI).x))-1e-4;}`;

const HIZ_HDR = `struct HZ{sw:u32,sh:u32,dw:u32,dh:u32};@group(0)@binding(0)var<uniform>u:HZ;@group(0)@binding(2)var dst:texture_storage_2d<r32float,write>;`;

export const HIZ_COPY_WGSL = `${HIZ_HDR}@group(0)@binding(1)var src:texture_depth_2d;@compute @workgroup_size(8,8,1)fn cs_hiz_copy(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.dw||g.y>=u.dh){return;}let dw=max(u.dw,1u);let dh=max(u.dh,1u);let x0=(g.x*u.sw)/dw;let x1=min(max(x0+1u,((g.x+1u)*u.sw+dw-1u)/dw),u.sw);let y0=(g.y*u.sh)/dh;let y1=min(max(y0+1u,((g.y+1u)*u.sh+dh-1u)/dh),u.sh);var d=1.0;for(var y=y0;y<y1;y++){for(var x=x0;x<x1;x++){d=min(d,textureLoad(src,vec2i(i32(x),i32(y)),0));}}textureStore(dst,vec2i(g.xy),vec4f(d,0.0,0.0,1.0));}`;

export const HIZ_DOWN_WGSL = `${HIZ_HDR}@group(0)@binding(1)var src:texture_2d<f32>;@compute @workgroup_size(8,8,1)fn cs_hiz_down(@builtin(global_invocation_id)g:vec3u){if(g.x>=u.dw||g.y>=u.dh){return;}let b=vec2i(g.xy)*2;let m=vec2i(max(i32(u.sw)-1,0),max(i32(u.sh)-1,0));textureStore(dst,vec2i(g.xy),vec4f(min(min(textureLoad(src,min(b,m),0).x,textureLoad(src,min(b+vec2i(1,0),m),0).x),min(textureLoad(src,min(b+vec2i(0,1),m),0).x,textureLoad(src,min(b+vec2i(1,1),m),0).x)),0.0,0.0,1.0));}`;

export const MESHLET_OBJECT_CULL_WGSL = `${CULL_HDR}struct ALI{bounds:vec4f,info:vec4u,lods:array<vec4f,8>};struct DC{x:u32,y:u32,z:u32,tt:atomic<u32>};@group(0)@binding(1)var<storage,read>insts:array<MeshletInstanceGpu>;@group(0)@binding(2)var<storage,read>ais:array<ALI>;@group(0)@binding(3)var<storage,read_write>wq:array<vec4u>;@group(0)@binding(4)var<storage,read_write>cd:DC;@group(0)@binding(5)var<storage,read_write>da:MIS;@group(0)@binding(6)var hiZTex:texture_2d<f32>;${HIZ_TEST_WGSL}@compute @workgroup_size(1)fn cs_reset_meshlets(){da.vc=max(u_cull.ex.x,3u);atomicStore(&da.ic,0u);da.fv=0u;da.fi=0u;cd.x=0u;cd.y=1u;cd.z=1u;atomicStore(&cd.tt,0u);for(var k=0u;k<12u;k++){atomicStore(&da.st[k],0u);}}@compute @workgroup_size(64)fn cs_cull_objects(@builtin(global_invocation_id)id:vec3u,@builtin(num_workgroups)nwg:vec3u){let ii=id.y*(nwg.x*64u)+id.x;if(ii>=u_cull.cnt.y){return;}let i=insts[ii];let am=ais[i.work.w];let bS=i.params.x;let fl=u_cull.cnt.w;let isO=(fl&256u)!=0u;let isSh=(fl&512u)!=0u;let wC=mXPos(i,am.bounds.xyz);let wR=am.bounds.w*bS;if(mFrust(wC,wR)){atomicAdd(&da.st[1],am.info.y);return;}let ds=length(wC-u_cull.cam.xyz);let ps=u_cull.cam.w;let pxR=select((wR/max(ds,0.05))*ps,wR*ps,isO);if(!isSh&&((u_cull.cp.y>0.0&&ds-wR>u_cull.cp.y)||((fl&1u)!=0u&&pxR<0.45))){atomicAdd(&da.st[1],am.info.y);return;}if(isHiZOccluded(wC,wR)){atomicAdd(&da.st[8],am.info.y);return;}let lc=min(am.info.x,8u);let qc=u_cull.ex.y;let es=bS*i.params.y;let th=u_cull.cp.x;var sel=0u;if((fl&4u)!=0u){if((fl&8u)!=0u){sel=min((fl>>4u)&15u,lc-1u);}else{let dS=select(max(ds-wR,0.05),1.0,isO);for(var l=lc;l>0u;l--){let ix=l-1u;if((am.lods[ix].z*es/dS)*ps<=th){sel=ix;break;}}sel=u32(clamp(i32(sel)+i32(round(i.params.z)),0,max(i32(lc)-1,0)));}}let lr=am.lods[sel];let cn=u32(lr.y);if(am.info.y>cn){atomicAdd(&da.st[3],am.info.y-cn);}if(cn==0u){return;}let nT=(cn+63u)>>6u;let bs=atomicAdd(&cd.tt,nT);let gs=u32(lr.x);for(var t=0u;t<nT;t++){let sl=bs+t;if(sl<qc){wq[sl]=vec4u(ii,gs+t*64u,min(64u,cn-t*64u),sel);}else{atomicAdd(&da.st[9],1u);}}}@compute @workgroup_size(1)fn cs_prep_dispatch(){let tot=min(atomicLoad(&cd.tt),u_cull.ex.y);cd.z=1u;if(tot<=65535u){cd.x=tot;cd.y=1u;}else{cd.x=65535u;cd.y=(tot+65534u)/65535u;}}`;

export const MESHLET_CULL_WGSL = `${CULL_HDR}struct DRO{x:u32,y:u32,z:u32,tt:u32};@group(0)@binding(1)var<storage,read>ms:array<MeshletDesc>;@group(0)@binding(2)var<storage,read>insts:array<MeshletInstanceGpu>;@group(0)@binding(3)var<storage,read>wq:array<vec4u>;@group(0)@binding(4)var<storage,read>cd:DRO;@group(0)@binding(5)var<storage,read_write>vl:array<vec2u>;@group(0)@binding(6)var<storage,read_write>da:MIS;@group(0)@binding(7)var hiZTex:texture_2d<f32>;${HIZ_TEST_WGSL}@compute @workgroup_size(64)fn cs_cull_meshlets(@builtin(workgroup_id)wid:vec3u,@builtin(local_invocation_id)lid:vec3u,@builtin(num_workgroups)nwg:vec3u){let ti=wid.y*nwg.x+wid.x;if(ti>=min(cd.tt,u_cull.ex.y)){return;}let tl=wq[ti];if(lid.x>=tl.z){return;}let ii=tl.x;let mi=tl.y+lid.x;let i=insts[ii];let m=ms[mi];let wC=mXPos(i,m.bounds.xyz);let wR=m.bounds.w*i.params.x;let fl=u_cull.cnt.w;let isSh=(fl&512u)!=0u;if(mFrust(wC,wR)){atomicAdd(&da.st[1],1u);return;}let toC=wC-u_cull.cam.xyz;let ds=length(toC);if(!isSh&&u_cull.cp.y>0.0&&ds-wR>u_cull.cp.y){atomicAdd(&da.st[1],1u);return;}if((fl&2u)!=0u&&(i.work.z&1u)==0u&&m.cone.w<1.5&&dot(toC,mXDir(i,m.cone.xyz))>m.cone.w*ds+wR){atomicAdd(&da.st[2],1u);return;}if(isHiZOccluded(wC,wR)){atomicAdd(&da.st[8],1u);return;}let sl=atomicAdd(&da.ic,1u);if(sl<u_cull.cnt.z){vl[sl]=vec2u(ii,mi);atomicAdd(&da.st[0],m.mdata.y);atomicAdd(&da.st[4u+min(tl.w,3u)],1u);}else{atomicAdd(&da.st[10],1u);}}@compute @workgroup_size(1)fn cs_clamp_draw(){let c=atomicLoad(&da.ic);if(c>u_cull.cnt.z){atomicStore(&da.ic,u_cull.cnt.z);}}`;

export const MESHLET_SHADOW_WGSL = `${COMMON_WGSL}${SHARED_WGSL}@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;@group(0)@binding(4)var<uniform>u_cascade:vec4u;@group(1)@binding(0)var<storage,read>vc:array<vec2u>;@group(1)@binding(1)var<storage,read>md:array<MeshletDesc>;@group(1)@binding(2)var<storage,read>mv:array<MeshletVertexPacked>;@group(1)@binding(3)var<storage,read>mx:array<u32>;@group(1)@binding(4)var<storage,read>mi:array<MeshletInstanceGpu>;@vertex fn vs_meshlet_shadow(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->@builtin(position)vec4f{let v=vc[ii];let n=mi[v.x];let m=md[v.y];let tri=vi/3u;if(tri>=m.mdata.y){return vec4f(0.0,0.0,2.0,1.0);}let lane=vi-tri*3u;let rvi=select(vi,tri*3u+select(lane,3u-lane,lane!=0u),(n.work.z&32u)!=0u);let wp=mXPos(n,mv[m.mdata.z+mx[m.mdata.x+rvi]].v0.xyz);var s=u_frame.shadowViewProj0;if(u_cascade.x!=0u){s=u_frame.shadowViewProj1;}return s*vec4f(wp,1.0);}`;

export const MESHLET_PICK_WGSL = `${COMMON_WGSL}${SHARED_WGSL}@group(0)@binding(0)var<uniform>u_frame:FrameUniforms;@group(1)@binding(0)var<storage,read>vc:array<vec2u>;@group(1)@binding(1)var<storage,read>md:array<MeshletDesc>;@group(1)@binding(2)var<storage,read>mv:array<MeshletVertexPacked>;@group(1)@binding(3)var<storage,read>mx:array<u32>;@group(1)@binding(4)var<storage,read>mi:array<MeshletInstanceGpu>;struct MPO{@builtin(position)clip:vec4f,@location(0)@interpolate(flat)pid:u32};@vertex fn vs_meshlet_pick(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MPO{var o:MPO;let v=vc[ii];let n=mi[v.x];let m=md[v.y];let tri=vi/3u;if(tri>=m.mdata.y){o.clip=vec4f(0.0,0.0,2.0,1.0);o.pid=0u;return o;}let lane=vi-tri*3u;let rvi=select(vi,tri*3u+select(lane,3u-lane,lane!=0u),(n.work.z&32u)!=0u);let wp=mXPos(n,mv[m.mdata.z+mx[m.mdata.x+rvi]].v0.xyz);o.clip=u_frame.viewProj*vec4f(wp,1.0);o.pid=n.mdata.w;return o;}@fragment fn fs_meshlet_pick(i:MPO)->@location(0)vec4u{return vec4u(i.pid,0u,0u,1u);}`;

const MESHLET_RENDER_PRE = `${PBR_SHADING_INCLUDE_WGSL}${SHARED_WGSL}@group(1)@binding(0)var<uniform>u_ren:vec4f;@group(1)@binding(1)var<storage,read>mv:array<MeshletVertexPacked>;@group(1)@binding(2)var<storage,read>mx:array<u32>;@group(1)@binding(3)var<storage,read>md:array<MeshletDesc>;@group(1)@binding(4)var<storage,read>mi:array<MeshletInstanceGpu>;@group(1)@binding(5)var<storage,read>vc:array<vec2u>;@group(1)@binding(6)var<storage,read>meshletMaterials:array<MaterialGpu>;@group(1)@binding(7)var ownAlbedoTex:texture_2d_array<f32>;@group(1)@binding(8)var ownNormalTex:texture_2d_array<f32>;@group(1)@binding(9)var ownOrmTex:texture_2d_array<f32>;struct MO{@builtin(position)clip:vec4f,@location(0)worldPos:vec3f,@location(1)worldNorm:vec3f,@location(2)uv:vec2f,@location(3)attr:vec4f,@location(4)worldRad:vec3f,@location(5)@interpolate(flat)mdata:vec4u,@location(6)@interpolate(flat)ip:vec4u};@vertex fn vs_meshlet(@builtin(vertex_index)vi:u32,@builtin(instance_index)ii:u32)->MO{var o:MO;let v=vc[ii];let n=mi[v.x];let m=md[v.y];let tri=vi/3u;if(tri>=m.mdata.y){o.clip=vec4f(0.0,0.0,2.0,1.0);return o;}let lane=vi-tri*3u;let rvi=select(vi,tri*3u+select(lane,3u-lane,lane!=0u),(n.work.z&32u)!=0u);let vp=mv[m.mdata.z+mx[m.mdata.x+rvi]];let lp=vp.v0.xyz;let ln=mNorm(vec3f(vp.v0.w,vp.v1.xy),vec3f(0.0,1.0,0.0));let lr=lp-ln*dot(lp,ln);let wp=mXPos(n,lp);o.clip=u_frame.viewProj*vec4f(wp,1.0);o.worldPos=wp;o.worldNorm=mXNorm(n,ln);o.uv=vp.v1.zw;o.attr=vp.v2;o.worldRad=vec3f(dot(n.m0.xyz,lr),dot(n.m1.xyz,lr),dot(n.m2.xyz,lr));o.mdata=vec4u(n.mdata.z,n.mdata.w,m.mdata.w,u32(round(m.errors.z)));o.ip=vec4u(n.work.x,n.work.y,n.work.z,v.x);return o;}fn mPcg(v:u32)->u32{let s=v*747796405u+2891336453u;let w=((s>>((s>>28u)+4u))^s)*277803737u;return(w>>22u)^w;}fn mClC(id:u32)->vec3f{let h=mPcg(id*2654435761u+1013904223u);let p=abs(fract(vec3f(f32(h&1023u)/1024.0)+vec3f(5.0,3.0,1.0)/6.0)*6.0-3.0);let c=(0.62+0.34*f32((h>>18u)&255u)/255.0)*mix(vec3f(1.0),clamp(p-1.0,vec3f(0.0),vec3f(1.0)),0.58+0.34*f32((h>>10u)&255u)/255.0);return c*c;}fn mAlb(uv:vec2f,l:u32,gx:vec2f,gy:vec2f,uExt:bool)->vec4f{if(u_ren.z>0.5){return textureSampleGrad(ownAlbedoTex,texSampler,uv,l,gx,gy);}if(uExt){return textureSampleGrad(extAlbedoTex,texSampler,uv,l,gx,gy);}return textureSampleGrad(albedoTex,texSampler,uv,l,gx,gy);}fn mNrm(uv:vec2f,l:u32,gx:vec2f,gy:vec2f,uExt:bool)->vec4f{if(u_ren.z>0.5){return textureSampleGrad(ownNormalTex,texSampler,uv,l,gx,gy);}if(uExt){return textureSampleGrad(extNormalTex,texSampler,uv,l,gx,gy);}return textureSampleGrad(normalTex,texSampler,uv,l,gx,gy);}fn mOrm(uv:vec2f,l:u32,gx:vec2f,gy:vec2f,uExt:bool)->vec4f{if(u_ren.z>0.5){return textureSampleGrad(ownOrmTex,texSampler,uv,l,gx,gy);}if(uExt){return textureSampleGrad(extOrmTex,texSampler,uv,l,gx,gy);}return textureSampleGrad(ormTex,texSampler,uv,l,gx,gy);}`;

export const MESHLET_RENDER_WGSL = `${MESHLET_RENDER_PRE}@fragment fn fs_meshlet(i:MO,@builtin(front_facing)ff:bool)->@location(0)vec4f{let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let vz=u32(round(u_ren.x));if(vz!=0u){let Nv=select(Ng0,-Ng0,!ff);let Vv=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));var c=mClC(i.mdata.z);if(vz==2u){var pal=array<vec3f,8>(vec3f(0.03,0.74,0.22),vec3f(0.02,0.56,0.92),vec3f(0.95,0.44,0.02),vec3f(0.82,0.05,0.58),vec3f(0.96,0.84,0.05),vec3f(0.55,0.18,0.95),vec3f(0.95,0.22,0.22),vec3f(0.92,0.92,0.92));c=pal[min(i.mdata.w,7u)]*(0.9+0.2*f32(mPcg(i.mdata.z)&255u)/255.0);}return vec4f(c*(0.28+0.72*max(dot(Nv,sd),0.0)+0.22*(Nv.y*0.5+0.5))*(0.46+0.54*clamp(i.attr.y,0.08,1.0))+c*(pow(1.0-max(dot(Nv,Vv),0.0),3.0)*0.16),1.0);}var m:MaterialGpu;if(u_ren.y>0.5){m=meshletMaterials[min(i.mdata.x,max(arrayLength(&meshletMaterials),1u)-1u)];}else{m=materials[min(i.mdata.x,max(arrayLength(&materials),1u)-1u)];}let Ng=select(Ng0,-Ng0,!ff&&m.windFlags.z>0.5);let ifl=i.ip.z;let mf=u32(round(max(m.windFlags.w,0.0)));let ex=(mf&1u)!=0u;let uExt=(mf&16u)!=0u;let us=max(m.texMapping.y,0.001);let li=i32(round(m.texMapping.x));let ht=((ifl&16u)==0u)&&li>=0;let lu=u32(max(li,0));let tw=clamp(m.texMapping.z,0.0,1.0);let ns=m.texMapping.w;var ta=vec4f(1.0);var to=vec4f(1.0,1.0,1.0,0.5);var N=Ng;if(ht){if(tw<0.01){let uv=i.uv*us;let gx=ux*us;let gy=uy*us;ta=mAlb(uv,lu,gx,gy,uExt);let tn=mNrm(uv,lu,gx,gy,uExt).xyz*2.0-1.0;to=mOrm(uv,lu,gx,gy,uExt);N=safeNormalize(cotF(Ng,dx,dy,ux,uy)*vec3f(tn.xy*ns,max(tn.z,0.05)),Ng);}else{let w0=pow(abs(Ng),vec3f(6.0));let bw=w0/max(w0.x+w0.y+w0.z,1e-5);let tp=i.worldPos*us;let px=dx*us;let py=dy*us;var tra=vec4f(0.0);var tro=vec4f(0.0);var tnS=vec3f(0.0);if(bw.x>0.015){tra+=mAlb(tp.zy,lu,px.zy,py.zy,uExt)*bw.x;tro+=mOrm(tp.zy,lu,px.zy,py.zy,uExt)*bw.x;let nX=mNrm(tp.zy,lu,px.zy,py.zy,uExt).xyz*2.0-1.0;let tX=vec3f(nX.xy*ns+Ng.zy,abs(nX.z)*Ng.x);tnS+=vec3f(tX.z,tX.y,tX.x)*bw.x;}if(bw.y>0.015){tra+=mAlb(tp.xz,lu,px.xz,py.xz,uExt)*bw.y;tro+=mOrm(tp.xz,lu,px.xz,py.xz,uExt)*bw.y;let nY=mNrm(tp.xz,lu,px.xz,py.xz,uExt).xyz*2.0-1.0;let tY=vec3f(nY.xy*ns+Ng.xz,abs(nY.z)*Ng.y);tnS+=vec3f(tY.x,tY.z,tY.y)*bw.y;}if(bw.z>0.015){tra+=mAlb(tp.xy,lu,px.xy,py.xy,uExt)*bw.z;tro+=mOrm(tp.xy,lu,px.xy,py.xy,uExt)*bw.z;let nZ=mNrm(tp.xy,lu,px.xy,py.xy,uExt).xyz*2.0-1.0;tnS+=vec3f(nZ.xy*ns+Ng.xy,abs(nZ.z)*Ng.z)*bw.z;}let trN=safeNormalize(tnS,Ng);if(tw>0.99){ta=tra;to=tro;N=trN;}else{let uv=i.uv*us;let gx=ux*us;let gy=uy*us;let ua=mAlb(uv,lu,gx,gy,uExt);let uo=mOrm(uv,lu,gx,gy,uExt);let un=mNrm(uv,lu,gx,gy,uExt).xyz*2.0-1.0;ta=mix(ua,tra,tw);to=mix(uo,tro,tw);N=safeNormalize(mix(safeNormalize(cotF(Ng,dx,dy,ux,uy)*vec3f(un.xy*ns,max(un.z,0.05)),Ng),trN,tw),Ng);}}}if(m.optics.w>0.001&&ta.a<m.optics.w){discard;}let icr=unpack4x8unorm(i.ip.x);let imt=unpack4x8unorm(i.ip.y);var al=select(m.baseColorRough.rgb,icr.rgb,(ifl&2u)!=0u)*ta.rgb;let rB=select(m.baseColorRough.w,icr.a,(ifl&4u)!=0u);let mB=select(m.metalClearcoat.x,imt.x,(ifl&8u)!=0u);var rg=clamp(rB*select(select(1.0,mix(0.65,1.35,to.g),ht),to.g,ex&&ht),0.03,0.98);var mt=clamp(mB*select(select(1.0,mix(0.88,1.06,to.b),ht&&mB>0.5),to.b,ex&&ht),0.0,1.0);let cv=clamp(i.attr.y,0.05,1.0);let ew=clamp(i.attr.x*1.65,0.0,1.0)*m.wearCavity.x;if(ew>0.002){al=mix(al,m.wearColorAniso.rgb,ew*0.72);rg=clamp(rg+m.wearCavity.z*ew,0.04,0.98);}let ao=clamp(mix(1.0,to.r,clamp(m.wearCavity.w,0.0,1.0))*mix(1.0,cv,clamp(m.wearCavity.y,0.0,1.0)),0.1,1.0);al*=mix(1.0,0.45+0.55*cv,clamp(m.wearCavity.y*0.55,0.0,0.85));if(m.anisoParams.w>0.005&&u_frame.modeParams.x!=5u){let mp=fbm2(i.worldPos.xz*0.35+vec2f(4.1,2.7));let mm=clamp(smoothstep(0.56,0.86,N.y)*smoothstep(u_frame.waterWind.x+0.65,u_frame.waterWind.x+2.2,i.worldPos.y)*smoothstep(0.32,0.72,mp)*m.anisoParams.w,0.0,0.85);al=mix(al,mix(vec3f(0.055,0.125,0.042),vec3f(0.135,0.215,0.068),mp),mm);rg=mix(rg,0.86,mm);mt*=(1.0-mm);}var cc=m.metalClearcoat.y;var cr=clamp(m.metalClearcoat.z,0.03,0.95);if(m.anisoParams.z>0.005&&u_frame.modeParams.x!=5u){let wb=(1.0-smoothstep(-0.15,0.52,i.worldPos.y-(u_frame.waterWind.x+0.08*sin(u_frame.camPosTime.w*1.4+i.worldPos.x*0.4+i.worldPos.z*0.3))))*m.anisoParams.z;if(wb>0.005){al*=mix(1.0,0.42,wb*(1.0-mt));rg=mix(rg,0.1,wb*0.88);cc=max(cc,wb*0.75);cr=mix(cr,0.06,wb);}}var em=m.emissiveStrength.rgb*m.emissiveStrength.w;if((mf&2u)!=0u&&ht){em*=mAlb(i.uv*us,lu+1u,ux*us,uy*us,uExt).rgb;}return shadePbrSurface(PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.mdata.x,i.mdata.y,0.0),m,Ng,N,dx,dy,ux,uy,al,rg,mt,cc,cr,ao,em);}`;

function buildMeshletFieldRenderWgsl(fieldWgsl) {
  const s = String(fieldWgsl || ''), hIn = /\bstruct\s+G4FieldInput\b/.test(s), hOut = /\bstruct\s+G4MaterialOut\b/.test(s);
  const pre = (!hIn ? 'struct G4FieldInput{pos:vec3f,normal:vec3f,uv:vec2f,time:f32,curvature:f32,cavity:f32,thickness:f32,viewDir:vec3f,cameraPos:vec3f};\n' : '') +
    (!hOut ? 'struct G4MaterialOut{color:vec3f,roughness:f32,metallic:f32,height:f32,emissive:vec3f,clearcoat:f32};\n' : '');
  const hCam = !hIn || /\bcameraPos\s*:/.test(s), hU = /\bstruct\s+G4FieldUniforms\b/.test(s), hAo = /\bao\s*:/.test(s), hNo = /\bnormalOffset\s*:/.test(s);
  const hH = !hOut || /\bheight\s*:/.test(s), hEm = !hOut || /\bemissive\s*:/.test(s), hCo = !hOut || /\bclearcoat\s*:/.test(s);
  return `${MESHLET_RENDER_PRE}\n${pre}${s}\n@fragment fn fs_meshlet(i:MO,@builtin(front_facing)ff:bool)->@location(0)vec4f{let dx=dpdx(i.worldPos);let dy=dpdy(i.worldPos);let ux=dpdx(i.uv);let uy=dpdy(i.uv);let Ng0=safeNormalize(i.worldNorm,vec3f(0.0,1.0,0.0));let vz=u32(round(u_ren.x));if(vz!=0u){let Nv=select(Ng0,-Ng0,!ff);let Vv=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let sd=safeNormalize(u_frame.sunDirPower.xyz,vec3f(0.4,0.5,0.7));var c=mClC(i.mdata.z);if(vz==2u){var pal=array<vec3f,8>(vec3f(0.03,0.74,0.22),vec3f(0.02,0.56,0.92),vec3f(0.95,0.44,0.02),vec3f(0.82,0.05,0.58),vec3f(0.96,0.84,0.05),vec3f(0.55,0.18,0.95),vec3f(0.95,0.22,0.22),vec3f(0.92,0.92,0.92));c=pal[min(i.mdata.w,7u)]*(0.9+0.2*f32(mPcg(i.mdata.z)&255u)/255.0);}return vec4f(c*(0.28+0.72*max(dot(Nv,sd),0.0)+0.22*(Nv.y*0.5+0.5))*(0.46+0.54*clamp(i.attr.y,0.08,1.0))+c*(pow(1.0-max(dot(Nv,Vv),0.0),3.0)*0.16),1.0);}var m:MaterialGpu;if(u_ren.y>0.5){m=meshletMaterials[min(i.mdata.x,max(arrayLength(&meshletMaterials),1u)-1u)];}else{m=materials[min(i.mdata.x,max(arrayLength(&materials),1u)-1u)];}let Ng=select(Ng0,-Ng0,!ff&&m.windFlags.z>0.5);let Vf=safeNormalize(u_frame.camPosTime.xyz-i.worldPos,vec3f(0.0,0.0,1.0));let fi=G4FieldInput(i.worldPos,Ng,i.uv,u_frame.camPosTime.w,i.attr.x,i.attr.y,i.attr.w${hCam ? ',Vf,u_frame.camPosTime.xyz' : ''});${hU ? (/\bfn\s+g4_default_uniforms\b/.test(s) ? 'var g4u=g4_default_uniforms();let fo=g4_eval_material(fi,g4u);' : 'var g4u:G4FieldUniforms;let fo=g4_eval_material(fi,g4u);') : 'let fo=g4_eval_material(fi);'}var N=Ng;${hH ? 'let dhx=dpdx(fo.height);let dhy=dpdy(fo.height);let r1=cross(dy,Ng);let r2=cross(Ng,dx);let dt=dot(dx,r1);N=safeNormalize(N-select(vec3f(0.0),(dhx*r1+dhy*r2)/dt,abs(dt)>1e-10)*(m.texMapping.w*0.35),Ng);' : ''}${hNo ? 'N=safeNormalize(N+fo.normalOffset,Ng);' : ''}let ao=clamp(mix(1.0,clamp(i.attr.y,0.05,1.0),clamp(m.wearCavity.y*0.45,0.0,1.0))${hAo ? '*clamp(fo.ao,0.05,1.0)' : ''},0.08,1.0);return shadePbrSurface(PbrVsOut(i.clip,i.worldPos,i.worldNorm,i.uv,i.attr,i.worldRad,i.mdata.x,i.mdata.y,0.0),m,Ng,N,dx,dy,ux,uy,max(fo.color,vec3f(0.0)),clamp(fo.roughness,0.03,0.98),clamp(fo.metallic,0.0,1.0),${hCo ? 'max(m.metalClearcoat.y,clamp(fo.clearcoat,0.0,1.0))' : 'm.metalClearcoat.y'},clamp(m.metalClearcoat.z,0.03,0.95),ao,${hEm ? 'max(fo.emissive,vec3f(0.0))' : '(m.emissiveStrength.rgb*m.emissiveStrength.w)'});}`;
}

// ============================================================================
// One-Line WebGPU Cinema Renderer Integration (`attachMeshletRuntime`)
// ============================================================================

function resolveVizMode(m) {
  if (typeof m === 'number') return clamp(m | 0, 0, 2);
  const s = String(m || 'beauty').toLowerCase();
  return s === 'clusters' || s === 'meshlets' || s === 'nanite' ? 1 : (s === 'lod' || s === 'heatmap' ? 2 : 0);
}

let _nextMeshletRuntimeId = 1;
const _rendererOwners = new WeakMap();
const _rendererShadowState = new WeakMap();
const _warnedUnsupportedBackends = new WeakSet();

const ATTACH_MESHLET_KNOWN_KEYS = new Set([
  'id', 'assets', 'asset', 'instances', 'materials', 'useSceneMaterials', 'vizMode',
  'errorThresholdPx', 'enableConeCull', 'enableFrustumCull', 'enableLodCut', 'forcedLod',
  'maxDrawDist', 'castShadow', 'occlusionCulling', 'cullMode', 'doubleSided', 'maxVisibleClusters',
]);

function checkGpuBufferLimit(device, label, byteLength) {
  const maxBind = device?.limits?.maxStorageBufferBindingSize ?? 134217728;
  const maxBuf = device?.limits?.maxBufferSize ?? 268435456;
  const lim = Math.min(maxBind, maxBuf);
  if (byteLength > lim) {
    throw new Error(
      `[Gelatin4] Meshlet ${label} buffer (${(byteLength / 1048576).toFixed(1)} MiB) exceeds WebGPU device limit (${(lim / 1048576).toFixed(1)} MiB). Split across multiple attachMeshletRuntime() calls or reduce asset/instance count.`
    );
  }
}

function getShadowRegistry(tr) {
  let st = _rendererShadowState.get(tr);
  if (!st) {
    st = { baseGen: tr?._sGen, baseBnd: tr?._shBnd ? { center: [...tr._shBnd.center], radius: tr._shBnd.radius } : null, baseCustom: Boolean(tr?._shBndCustom), runtimes: new Map() };
    _rendererShadowState.set(tr, st);
  }
  return st;
}

function recomputeRendererShadowBounds(tr) {
  if (!tr) return;
  const st = getShadowRegistry(tr);
  if (tr._sGen !== undefined && tr._sGen !== st.baseGen) {
    st.baseGen = tr._sGen;
    st.baseBnd = tr._shBnd ? { center: [...tr._shBnd.center], radius: tr._shBnd.radius } : null;
    st.baseCustom = Boolean(tr._shBndCustom);
  }
  if (tr._shBnd && st.baseBnd) {
    tr._shBnd = { center: [...st.baseBnd.center], radius: st.baseBnd.radius };
    tr._shBndCustom = st.baseCustom;
  }
  for (const getBounds of st.runtimes.values()) {
    const wb = getBounds();
    if (wb) tr.expandShadowBounds?.(wb.center, wb.radius);
  }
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

  if (opts && typeof opts === 'object') warnUnknownKeys(opts, ATTACH_MESHLET_KNOWN_KEYS, 'attachMeshletRuntime');
  const assetList = Array.isArray(opts.assets) ? opts.assets : (opts.assets ? [opts.assets] : (opts.asset ? [opts.asset] : []));
  if (assetList.length === 0) throw new Error('attachMeshletRuntime requires opts.assets.');

  const hasExplicitId = opts.id != null;
  const baseId = hasExplicitId ? String(opts.id) : `meshlet_${_nextMeshletRuntimeId++}`;
  const cullId = `${baseId}-cull`, drawId = `${baseId}-draw`, shadowId = `${baseId}_shadow`, pickId = `${baseId}_pick`;
  const ownerToken = Symbol(baseId);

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
    enableLodCut: opts.enableLodCut !== false, forcedLod: opts.forcedLod != null ? (opts.forcedLod | 0) : -1,
    maxDrawDist: Math.max(0, Number(opts.maxDrawDist ?? 0)),
    castShadow: opts.castShadow !== false,
    occlusionCulling: Boolean(opts.occlusionCulling),
    useSceneMaterials,
  };

  let batch = packInstancesBatch(assetList, assetStarts, opts.instances, !useSceneMaterials, baseId);
  const cullStageBuf = new ArrayBuffer(240), cullF32 = new Float32Array(cullStageBuf), cullU32 = new Uint32Array(cullStageBuf);
  const shCullStageBuf = new ArrayBuffer(240), shCullF32 = new Float32Array(shCullStageBuf), shCullU32 = new Uint32Array(shCullStageBuf);
  const renderStage = new Float32Array(4), planesTmp = new Float32Array(24), shPlanesTmp = new Float32Array(24);
  let disposed = false, attached = false, readbackInFlight = false, depthResolveRequested = false;
  let warnedVisOverflow = false, warnedQueueOverflow = false;
  let gpuDevice = null, gpuQueue = null, realRenderer = null;
  let objBgl = null, cullBgl = null, renderBgl = null, shadowBgl = null, pickBglFromRenderer = null;
  let objBg = null, cullBg = null, renderBg = null;
  let shCullUniformBuf = null, shVisibleBuf = [null, null], shIndirectBuf = [null, null];
  let shObjBg = [null, null], shCullBg = [null, null], shShadowBg = [null, null];
  let ownPickPipe = null, ownPickFrameBgl = null, ownPickDataBgl = null, ownPickFrameBg = null, ownPickDataBg = null, pickBgRenderer = null;
  let resetPipe = null, objCullPipe = null, prepPipe = null, mainCullPipe = null, clampPipe = null;
  let vertexBuf = null, indexBuf = null, meshletBuf = null, assetInfoGpuBuf = null, instanceBuf = null, workQueueBuf = null, cullDispatchBuf = null, visibleBuf = null;
  let indirectStatsBuf = null, readbackBuf = null, cullUniformBuf = null, renderUniformBuf = null, ownMaterialBuf = null;
  let ownExtMatArrays = null, dummyArrTex = null, dummyArrView = null, ownTexP = Promise.resolve();
  let instanceBufCap = 0, visibleBufCap = 0, workQueueCap = 0;
  let registeredPickIds = [];
  let lastSeenSceneGen = -1;

  // Prev-frame Reversed-Z Hi-Z pyramid resources
  let dummyHiZTex = null, dummyHiZView = null;
  let hiZTex = null, hiZFullView = null, hiZMipViews = [], hiZParamBuf = null;
  let hiZCopyBgl = null, hiZDownBgl = null, hiZCopyPipe = null, hiZDownPipe = null;
  let hiZCopyBg = null, hiZDownBgs = [], boundPrevDepthView = null;
  let hiZW = 0, hiZH = 0, hiZMipCount = 0, hiZSrcW = 0, hiZSrcH = 0, runHiZThisFrame = false;

  let lastStats = {
    totalClusters: batch.totalWork, visibleClusters: 0, visibleTriangles: 0, cullPercent: 0, drawCalls: 0,
    culledFrustum: 0, culledCone: 0, culledLod: 0, culledOcclusion: 0, perLodVisible: [0, 0, 0, 0],
    overflow: 0, droppedTiles: 0,
  };

  const getTargetRenderer = () => realRenderer ?? renderer;
  const computeMaxCaps = () => {
    const maxBind = gpuDevice?.limits?.maxStorageBufferBindingSize ?? 134217728;
    const maxBuf = gpuDevice?.limits?.maxBufferSize ?? 268435456;
    const lim = Math.min(maxBind, maxBuf);
    const maxVis = Math.min(opts.maxVisibleClusters ?? MAX_VISIBLE_CLUSTERS, Math.floor(lim / 8));
    const maxTiles = Math.min(MAX_WORK_QUEUE_TILES, Math.floor(lim / 16));
    return { maxVis: Math.max(256, maxVis), maxTiles: Math.max(256, maxTiles) };
  };

  const syncDepthResolve = (on) => {
    const r = getTargetRenderer();
    if (on && !depthResolveRequested) { r?.requestDepthResolve?.(true); depthResolveRequested = true; }
    else if (!on && depthResolveRequested) { r?.requestDepthResolve?.(false); depthResolveRequested = false; }
  };

  const boundsGetter = () => (state.castShadow && !disposed ? computeBatchWorldBounds(assetList, batch) : null);
  const syncShadowBounds = () => {
    const tr = getTargetRenderer();
    if (!tr) return;
    const st = getShadowRegistry(tr);
    if (disposed) st.runtimes.delete(ownerToken);
    else st.runtimes.set(ownerToken, boundsGetter);
    if (typeof tr.registerShadowBounds === 'function') {
      if (disposed) tr.unregisterShadowBounds?.(baseId);
      else tr.registerShadowBounds(baseId, boundsGetter);
    }
    recomputeRendererShadowBounds(tr);
  };

  const syncPickRegistry = () => {
    const tr = getTargetRenderer();
    if (!tr) return;
    if (tr._idMap instanceof Map) {
      for (const pid of registeredPickIds) {
        if (tr._idMap.get(pid)?.startsWith?.(`${baseId}_`) || batch.pickMap.has(pid)) {
          tr._idMap.delete(pid);
          tr._idxMap?.delete?.(pid);
        }
      }
      registeredPickIds = [];
      if (!disposed) {
        for (const [pid, info] of batch.pickMap) {
          tr._idMap.set(pid, info.id);
          tr._idxMap?.set?.(pid, info.instanceIndex);
          registeredPickIds.push(pid);
        }
      }
    }
  };

  const mkBuf = (size, usage, data) => { const b = gpuDevice.createBuffer({ size: Math.max(16, size), usage }); if (data && data.byteLength > 0) gpuQueue.writeBuffer(b, 0, data); return b; };
  const mkCp = (layout, module, entryPoint) => gpuDevice.createComputePipeline({ layout, compute: { module, entryPoint } });
  const mkBg = (layout, bufs, extraViews = null) => {
    const entries = bufs.map((b, binding) => ({ binding, resource: b && b.buffer ? b : { buffer: b } }));
    if (Array.isArray(extraViews)) {
      for (const v of extraViews) entries.push({ binding: entries.length, resource: v });
    } else if (extraViews) {
      entries.push({ binding: entries.length, resource: extraViews });
    }
    return gpuDevice.createBindGroup({ layout, entries });
  };
  const mkHzBg = (layout, offset, src, dst) => gpuDevice.createBindGroup({
    layout,
    entries: [{ binding: 0, resource: { buffer: hiZParamBuf, offset, size: 16 } }, { binding: 1, resource: src }, { binding: 2, resource: dst }],
  });

  const getOwnTexViews = () => {
    if (ownExtMatArrays) return [ownExtMatArrays.albedoView, ownExtMatArrays.normalView, ownExtMatArrays.ormView];
    const pb = realRenderer?.pbrBaker;
    if (pb?.albedoView && pb?.normalView && pb?.ormView) return [pb.albedoView, pb.normalView, pb.ormView];
    if (!dummyArrTex && gpuDevice) {
      dummyArrTex = gpuDevice.createTexture({ size: [1, 1, 1], mipLevelCount: 1, dimension: '2d', format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      gpuQueue.writeTexture({ texture: dummyArrTex }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
      dummyArrView = dummyArrTex.createView({ dimension: '2d-array', baseArrayLayer: 0, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 });
    }
    return [dummyArrView, dummyArrView, dummyArrView];
  };

  const ensureShadowBuffers = () => {
    if (!gpuDevice || disposed) return;
    if (!shCullUniformBuf) {
      shCullUniformBuf = mkBuf(512, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    }
    const needV = visibleBufCap;
    const S_IND = GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    for (let ci = 0; ci < 2; ci++) {
      if (!shIndirectBuf[ci]) shIndirectBuf[ci] = mkBuf(64, S_IND);
      if (!shVisibleBuf[ci] || (shVisibleBuf[ci]._cap ?? 0) < needV) {
        checkGpuBufferLimit(gpuDevice, `shadow cascade ${ci} visible`, needV);
        try { shVisibleBuf[ci]?.destroy(); } catch {}
        shVisibleBuf[ci] = mkBuf(needV, GPUBufferUsage.STORAGE);
        shVisibleBuf[ci]._cap = needV;
      }
    }
  };

  const rebuildComputeBg = () => {
    if (!gpuDevice) return;
    const hv = (state.occlusionCulling && hiZFullView) ? hiZFullView : dummyHiZView;
    if (objBgl && hv) objBg = mkBg(objBgl, [cullUniformBuf, instanceBuf, assetInfoGpuBuf, workQueueBuf, cullDispatchBuf, indirectStatsBuf], hv);
    if (cullBgl && hv) cullBg = mkBg(cullBgl, [cullUniformBuf, meshletBuf, instanceBuf, workQueueBuf, cullDispatchBuf, visibleBuf, indirectStatsBuf], hv);
    if (shCullUniformBuf && dummyHiZView) {
      for (let ci = 0; ci < 2; ci++) {
        if (!shVisibleBuf[ci] || !shIndirectBuf[ci]) continue;
        const cu = { buffer: shCullUniformBuf, offset: ci * 256, size: 240 };
        if (objBgl) shObjBg[ci] = mkBg(objBgl, [cu, instanceBuf, assetInfoGpuBuf, workQueueBuf, cullDispatchBuf, shIndirectBuf[ci]], dummyHiZView);
        if (cullBgl) shCullBg[ci] = mkBg(cullBgl, [cu, meshletBuf, instanceBuf, workQueueBuf, cullDispatchBuf, shVisibleBuf[ci], shIndirectBuf[ci]], dummyHiZView);
      }
    }
  };
  const rebuildRenderBg = () => {
    if (gpuDevice && renderBgl && ownMaterialBuf) {
      renderBg = mkBg(renderBgl, [renderUniformBuf, vertexBuf, indexBuf, meshletBuf, instanceBuf, visibleBuf, ownMaterialBuf], getOwnTexViews());
    }
  };
  const rebuildShadowBg = () => {
    if (!gpuDevice || !shadowBgl) return;
    for (let ci = 0; ci < 2; ci++) {
      if (shVisibleBuf[ci]) shShadowBg[ci] = mkBg(shadowBgl, [shVisibleBuf[ci], meshletBuf, vertexBuf, indexBuf, instanceBuf]);
    }
  };
  const rebuildPickBg = () => {
    if (!gpuDevice || !visibleBuf) return;
    if (pickBglFromRenderer) pickBgRenderer = mkBg(pickBglFromRenderer, [visibleBuf, meshletBuf, vertexBuf, indexBuf, instanceBuf]);
    if (ownPickDataBgl) ownPickDataBg = mkBg(ownPickDataBgl, [visibleBuf, meshletBuf, vertexBuf, indexBuf, instanceBuf]);
  };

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
    try { ownExtMatArrays?.destroy(); } catch {}
    ownExtMatArrays = null;
    for (const r of [
      vertexBuf, indexBuf, meshletBuf, assetInfoGpuBuf, instanceBuf, workQueueBuf, cullDispatchBuf, visibleBuf,
      indirectStatsBuf, readbackBuf, cullUniformBuf, renderUniformBuf, ownMaterialBuf,
      shCullUniformBuf, shVisibleBuf[0], shVisibleBuf[1], shIndirectBuf[0], shIndirectBuf[1],
      hiZParamBuf, hiZTex, dummyHiZTex, dummyArrTex,
    ]) {
      try { r?.destroy(); } catch {}
    }
    hiZMipViews = []; hiZDownBgs = [];
  };

  // Detect doubleSided, glass/transmission, and defineMaterial fieldGraphs on active materials
  let anyDoubleSided = Boolean(opts.doubleSided) || Boolean(ownMatList?.some((m) => m?.doubleSided));
  let activeFieldWgsl = null;
  const inspectMaterials = (matListToCheck) => {
    if (!Array.isArray(matListToCheck) || matListToCheck.length === 0) return;
    const fieldGraphs = new Set();
    let nonFieldCount = 0;
    for (let i = 0; i < matListToCheck.length; i++) {
      const m = matListToCheck[i];
      if (!m) continue;
      if (m.doubleSided) anyDoubleSided = true;
      if ((m.transmission ?? 0) > 0.05) {
        console?.warn?.(`[Gelatin4] Meshlet runtime "${baseId}": material "${m.id ?? i}" uses glass/transmission (${m.transmission}), which is not supported in the opaque meshlet pass and will render opaque. Use scene.add() for refractive glass.`);
      }
      if (m.fieldGraph?.wgsl) fieldGraphs.add(m.fieldGraph.wgsl);
      else nonFieldCount++;
    }
    if (fieldGraphs.size === 1 && nonFieldCount === 0) {
      activeFieldWgsl = [...fieldGraphs][0];
    } else if (fieldGraphs.size > 0) {
      console?.warn?.(`[Gelatin4] Meshlet runtime "${baseId}" mixes defineMaterial() field graphs with standard materials; falling back to flat PBR shading. Split defineMaterial() assets into their own attachMeshletRuntime() call.`);
    }
  };
  if (!useSceneMaterials && ownMatList) {
    inspectMaterials(ownMatList);
  }

  let effectiveCullMode = opts.cullMode ?? (anyDoubleSided ? 'none' : 'back');
  const isWebGpuReady = Boolean(
    renderer && typeof renderer.addComputePass === 'function' && typeof renderer.addRenderPass === 'function' &&
    (renderer.backend === undefined || renderer.backend === 'webgpu') &&
    typeof GPUShaderStage !== 'undefined' && typeof GPUBufferUsage !== 'undefined'
  );

  if (renderer && !isWebGpuReady && !_warnedUnsupportedBackends.has(renderer)) {
    _warnedUnsupportedBackends.add(renderer);
    const be = renderer.backend ?? 'unknown';
    console?.warn?.(`[Gelatin4] attachMeshletRuntime("${baseId}") requires the WebGPU backend (active backend: "${be}"). Meshlets will not render on this backend; use standard scene.add() meshes as a fallback.`);
  }

  if (isWebGpuReady) {
    const C = GPUShaderStage.COMPUTE, V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
    const bgl = (vis, spec, texAt = -1) => {
      const e = [...spec].map((ch, binding) => ({ binding, visibility: Array.isArray(vis) ? vis[binding] : vis, buffer: { type: ch === 'u' ? 'uniform' : ch === 's' ? 'storage' : 'read-only-storage' } }));
      if (texAt >= 0) e.push({ binding: texAt, visibility: C, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } });
      return e;
    };

    const ownersKey = renderer;
    let owners = _rendererOwners.get(ownersKey);
    if (!owners) { owners = new Map(); _rendererOwners.set(ownersKey, owners); }
    if (hasExplicitId && owners.has(baseId)) {
      console?.warn?.(`[Gelatin4] attachMeshletRuntime: explicit id "${baseId}" is already attached on this renderer; replacing existing passes. Use distinct ids to attach multiple meshlet runtimes.`);
    }
    owners.set(baseId, ownerToken);

    const cullEntry = renderer.addComputePass({
      id: cullId, wgsl: MESHLET_CULL_WGSL, entryPoint: 'cs_cull_meshlets',
      bindGroupLayoutEntries: bgl(C, 'urrrrss', 7), workgroups: [1, 1, 1],
      createResources({ device, queue, pipeline, bindGroupLayout, renderer: r }) {
        gpuDevice = device; gpuQueue = queue; realRenderer = r ?? renderer; cullBgl = bindGroupLayout;
        const { maxVis, maxTiles } = computeMaxCaps();
        const needVisBytes = Math.min(Math.max(batch.maxVisibleClusters, 256), maxVis) * 8;
        const needQueueTiles = Math.min(Math.max(batch.maxWorkTiles, Math.ceil(batch.totalWork / 64) + batch.count, 256), maxTiles);
        const needInstBytes = Math.max(batch.buf.byteLength, MESHLET_INSTANCE_BYTES);

        checkGpuBufferLimit(device, 'vertex', megaVerts.byteLength);
        checkGpuBufferLimit(device, 'index', megaIndices.byteLength);
        checkGpuBufferLimit(device, 'meshlet descriptor', megaDescBuf.byteLength);
        checkGpuBufferLimit(device, 'instance', needInstBytes);
        checkGpuBufferLimit(device, 'visible cluster', needVisBytes);
        checkGpuBufferLimit(device, 'work queue', needQueueTiles * 16);

        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
        vertexBuf = mkBuf(megaVerts.byteLength, S, megaVerts); indexBuf = mkBuf(megaIndices.byteLength, S, megaIndices);
        meshletBuf = mkBuf(megaDescBuf.byteLength, S, megaDescBuf); assetInfoGpuBuf = mkBuf(assetInfoBuf.byteLength, S, assetInfoBuf);
        instanceBuf = mkBuf(instanceBufCap = needInstBytes, S, batch.buf);
        workQueueBuf = mkBuf((workQueueCap = needQueueTiles) * 16, GPUBufferUsage.STORAGE);
        cullDispatchBuf = mkBuf(16, GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE);
        visibleBuf = mkBuf(visibleBufCap = needVisBytes, GPUBufferUsage.STORAGE);
        indirectStatsBuf = mkBuf(64, GPUBufferUsage.INDIRECT | S | GPUBufferUsage.COPY_SRC);
        readbackBuf = mkBuf(64, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        cullUniformBuf = mkBuf(240, U); renderUniformBuf = mkBuf(16, U);

        dummyHiZTex = device.createTexture({ size: [1, 1, 1], mipLevelCount: 1, dimension: '2d', format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        queue.writeTexture({ texture: dummyHiZTex }, new Float32Array([0]), { bytesPerRow: 4 }, [1, 1, 1]);
        dummyHiZView = dummyHiZTex.createView();

        // Inspect scene materials if using scene materials
        if (useSceneMaterials && Array.isArray(realRenderer?._mCache)) {
          const usedIdx = new Set();
          for (let i = 0; i < batch.count; i++) usedIdx.add(batch.u32[i * 24 + 18]);
          const usedSceneMats = [...usedIdx].map((idx) => realRenderer._mCache[idx]).filter(Boolean);
          inspectMaterials(usedSceneMats);
          effectiveCullMode = opts.cullMode ?? (anyDoubleSided ? 'none' : 'back');
        }

        // Upload runtime-owned external textures (MESH-10)
        const mats = ownMatList ?? [{}];
        if (ownMatList && realRenderer?.pbrBaker) {
          const extSpecs = [];
          let nextL = realRenderer.pbrBaker.layerCount;
          for (const m of mats) {
            const bc = resolveExternalTexSource(m.baseColorTexture ?? m.albedoTexture, null);
            const nrm = resolveExternalTexSource(m.normalTexture, null);
            const mr = resolveExternalTexSource(m.metallicRoughnessTexture ?? m.ormTexture, null);
            const isOrm = !m.metallicRoughnessTexture && Boolean(m.ormTexture);
            const occ = resolveExternalTexSource(m.occlusionTexture, null);
            const em = resolveExternalTexSource(m.emissiveTexture, null);
            if (!bc && !nrm && !mr && !occ && !em) continue;
            let sp = extSpecs.find((s) => s.baseColor === bc && s.normal === nrm && s.mr === mr && s.occ === occ && s.emissive === em && s.isOrm === isOrm);
            if (!sp) {
              sp = { baseLayer: nextL, hasEmissive: Boolean(em), baseColor: bc, normal: nrm, mr, isOrm, occ, emissive: em };
              extSpecs.push(sp);
              nextL += em ? 2 : 1;
            }
            m._extLayer = sp.baseLayer;
            m._extFlags = 1 | (em ? 2 : 0);
          }
          if (extSpecs.length > 0) {
            const maxLayers = device.limits?.maxTextureArrayLayers ?? 256;
            if (nextL > maxLayers) {
              throw new Error(`[Gelatin4] Meshlet own textures require ${nextL} texture array layers, exceeding device limit (${maxLayers}).`);
            }
            ownExtMatArrays = createExternalMaterialArrays(device, realRenderer.pbrBaker, extSpecs);
            if (ownExtMatArrays.pendingAsync.length > 0 && typeof createImageBitmap === 'function') {
              const extRef = ownExtMatArrays;
              ownTexP = (async () => {
                const dec = new Map(), bms = [];
                await Promise.all(extRef.pendingAsync.map(async (src) => {
                  try {
                    if (src.bitmap && typeof src.bitmap.decode === 'function') {
                      await src.bitmap.decode();
                      dec.set(src, src.bitmap);
                    } else if (src.bytes) {
                      const blob = new Blob([src.bytes], { type: src.mimeType || 'image/png' });
                      const bm = await createImageBitmap(blob);
                      bms.push(bm); dec.set(src, bm);
                    }
                  } catch (e) { console?.warn?.('[Gelatin4] Meshlet texture decode failed:', e); }
                }));
                if (!disposed && !ownedDestroyed) extRef.applyDecoded(dec);
                for (const bm of bms) try { bm.close?.(); } catch {}
              })();
            }
          }
        }

        const mf = new Float32Array(mats.length * 40), cmap = realRenderer?.pbrBaker?.customLayerMap ?? null;
        for (let i = 0; i < mats.length; i++) packMaterialGpu160(mats[i], mf, i * 40, cmap);
        ownMaterialBuf = mkBuf(mf.byteLength, S, mf);

        objBgl = device.createBindGroupLayout({ entries: bgl(C, 'urrsss', 6) });
        const s0Pl = device.createPipelineLayout({ bindGroupLayouts: [objBgl] }), s0Mod = device.createShaderModule({ code: MESHLET_OBJECT_CULL_WGSL });
        resetPipe = mkCp(s0Pl, s0Mod, 'cs_reset_meshlets'); objCullPipe = mkCp(s0Pl, s0Mod, 'cs_cull_objects'); prepPipe = mkCp(s0Pl, s0Mod, 'cs_prep_dispatch');
        const cullMod = device.createShaderModule({ code: MESHLET_CULL_WGSL });
        const cullPl = device.createPipelineLayout({ bindGroupLayouts: [cullBgl] });
        mainCullPipe = pipeline ?? mkCp(cullPl, cullMod, 'cs_cull_meshlets');
        clampPipe = mkCp(cullPl, cullMod, 'cs_clamp_draw');
        if (state.castShadow) ensureShadowBuffers();
        rebuildComputeBg();
        return { get bindGroup() { return cullBg; }, destroy: destroyOwned };
      },
      updateUniforms(ctx) {
        if (disposed || !cullUniformBuf) return;
        const { queue, camera, width, height } = ctx || {};
        const tr = getTargetRenderer();
        // MESH-7: Detect setScene() after attach and re-apply meshlet shadow bounds
        if (tr && tr._sGen !== undefined && tr._sGen !== lastSeenSceneGen) {
          lastSeenSceneGen = tr._sGen;
          syncShadowBounds();
        }
        const w = width || tr?.width || 1280, h = height || tr?.height || 720, cam = camera || tr?._lastCam || tr?._lastCamera || {};
        const { vp, camPos, isOrtho, projScale } = buildReversedZViewProj(cam, w, h);
        if (tr?._frustumPlanes?.length === 24 && !cam.viewProj && !cam.viewProjReversedZ && !cam.proj && !cam.projReversedZ) {
          cullF32.set(tr._frustumPlanes, 0);
        } else {
          extractFrustumPlanesRZ(vp, planesTmp);
          cullF32.set(planesTmp, 0);
        }
        const coneActive = state.enableConeCull && effectiveCullMode === 'back' && !isOrtho;
        const fl =
          (state.enableFrustumCull ? 1 : 0) |
          (coneActive ? 2 : 0) |
          (state.enableLodCut ? 4 : 0) |
          (state.forcedLod >= 0 ? (8 | ((state.forcedLod & 15) << 4)) : 0) |
          (isOrtho ? 256 : 0);
        cullF32.set([camPos[0], camPos[1], camPos[2], projScale, state.errorThresholdPx, state.maxDrawDist, 0, cam.near ?? 0.05], 24);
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

        // MAIN-2: Per-cascade light-frustum cull uniforms (independent of camera frustum, cone cull, and Hi-Z!)
        if (state.castShadow && shCullUniformBuf) {
          for (let ci = 0; ci < 2; ci++) {
            const suppliedPlanes = ctx?.shadowFrustumPlanes?.[ci];
            const svp = ctx?.shadowViewProjs?.[ci] ?? (ci === 0 ? (ctx?.shadowViewProj0 ?? tr?._s0M) : (ctx?.shadowViewProj1 ?? tr?._s1M));
            let useShFrust = 0;
            if (suppliedPlanes?.length >= 24) {
              shCullF32.set(suppliedPlanes.subarray(0, 24), 0);
              useShFrust = 1;
            } else if (svp?.length >= 16 && len3(svp[0], svp[4], svp[8]) > 1e-8 && len3(svp[1], svp[5], svp[9]) > 1e-8) {
              extractFrustumPlanesRZ(svp, shPlanesTmp);
              shCullF32.set(shPlanesTmp, 0);
              useShFrust = 1;
            } else {
              shCullF32.fill(0, 0, 24);
            }
            const shFl =
              useShFrust |
              (state.enableLodCut ? 4 : 0) |
              (state.forcedLod >= 0 ? (8 | ((state.forcedLod & 15) << 4)) : 0) |
              (isOrtho ? 256 : 0) |
              512; // isShadowPass: bypasses camera maxDrawDist & subpixel cull, disables cone & Hi-Z
            shCullF32.set([camPos[0], camPos[1], camPos[2], projScale, state.errorThresholdPx, 0, 0, cam.near ?? 0.05], 24);
            shCullU32.set([batch.totalWork, batch.count, visibleBufCap >>> 3, shFl, maxTrisPerMeshlet * 3, workQueueCap, 0, 0], 32);
            shCullF32[59] = 0;
            queue.writeBuffer(shCullUniformBuf, ci * 256, shCullStageBuf);
          }
        }

        renderStage[0] = state.vizMode;
        renderStage[1] = (!state.useSceneMaterials && ownMaterialBuf) ? 1 : 0;
        renderStage[2] = ownExtMatArrays ? 1 : 0;
        renderStage[3] = 0;
        queue.writeBuffer(renderUniformBuf, 0, renderStage);
      },
      beforeDispatch(enc) {
        if (disposed || !objBg || !resetPipe) return;
        const runHz = (pipe, bg, w, h) => { const p = enc.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1); p.end(); };
        if (runHiZThisFrame && hiZCopyPipe && hiZDownPipe && hiZCopyBg) {
          runHz(hiZCopyPipe, hiZCopyBg, hiZW, hiZH);
          for (let m = 1; m < hiZMipCount; m++) runHz(hiZDownPipe, hiZDownBgs[m - 1], Math.max(1, hiZW >> m), Math.max(1, hiZH >> m));
        }
        const og = Math.max(1, Math.ceil(batch.count / 64));
        const ogX = og <= 65535 ? og : 65535, ogY = og <= 65535 ? 1 : Math.ceil(og / 65535);

        // MAIN-2: Light-frustum cull for shadow cascades 0 & 1 (separate compute passes for STORAGE->INDIRECT transition)
        if (state.castShadow && shObjBg[0] && shCullBg[0] && mainCullPipe) {
          for (let ci = 0; ci < 2; ci++) {
            const pA = enc.beginComputePass();
            pA.setBindGroup(0, shObjBg[ci]);
            pA.setPipeline(resetPipe); pA.dispatchWorkgroups(1, 1, 1);
            if (batch.count > 0) {
              pA.setPipeline(objCullPipe); pA.dispatchWorkgroups(ogX, ogY, 1);
              pA.setPipeline(prepPipe); pA.dispatchWorkgroups(1, 1, 1);
            }
            pA.end();
            if (batch.count > 0) {
              const pB = enc.beginComputePass();
              pB.setPipeline(mainCullPipe); pB.setBindGroup(0, shCullBg[ci]);
              if (typeof pB.dispatchWorkgroupsIndirect === 'function') pB.dispatchWorkgroupsIndirect(cullDispatchBuf, 0);
              if (clampPipe) { pB.setPipeline(clampPipe); pB.setBindGroup(0, shCullBg[ci]); pB.dispatchWorkgroups(1, 1, 1); }
              pB.end();
            }
          }
        }

        // Main camera object cull & indirect dispatch prep
        const p0 = enc.beginComputePass();
        p0.setBindGroup(0, objBg);
        p0.setPipeline(resetPipe); p0.dispatchWorkgroups(1, 1, 1);
        if (batch.count > 0) {
          p0.setPipeline(objCullPipe); p0.dispatchWorkgroups(ogX, ogY, 1);
          p0.setPipeline(prepPipe); p0.dispatchWorkgroups(1, 1, 1);
        }
        p0.end();
      },
      dispatch(pass) {
        if (disposed || !cullBg || !cullDispatchBuf || batch.count <= 0) return;
        pass.dispatchWorkgroupsIndirect(cullDispatchBuf, 0);
        if (clampPipe) { pass.setPipeline(clampPipe); pass.setBindGroup(0, cullBg); pass.dispatchWorkgroups(1, 1, 1); }
      },
    });

    const renderBglEntries = [
      ...bgl([V | F, V, V, V, V, V, F], 'urrrrrr'),
      { binding: 7, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 8, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      { binding: 9, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    ];
    const renderWgsl = activeFieldWgsl ? buildMeshletFieldRenderWgsl(activeFieldWgsl) : MESHLET_RENDER_WGSL;

    const drawEntry = cullEntry ? renderer.addRenderPass({
      id: drawId, stage: 'postOpaque', includeMainSceneBindGroup: true,
      depthWrite: true, depthCompare: 'greater-equal', cullMode: effectiveCullMode,
      wgsl: renderWgsl, vertexEntry: 'vs_meshlet', fragmentEntry: 'fs_meshlet',
      bindGroupLayoutEntries: renderBglEntries,
      createResources({ bindGroupLayout }) {
        renderBgl = bindGroupLayout;
        rebuildRenderBg();
        return {
          get bindGroup() { return renderBg; },
          get triangles() { return lastStats.visibleTriangles > 0 ? lastStats.visibleTriangles : batch.lod0Tris; },
        };
      },
      draw(pass) {
        if (!disposed && renderBg && indirectStatsBuf && batch.count > 0 && batch.totalWork > 0) {
          pass.setBindGroup(1, renderBg);
          pass.drawIndirect(indirectStatsBuf, 0);
        }
      },
    }) : null;

    const targetR = getTargetRenderer();
    if (cullEntry && typeof targetR?.addShadowPass === 'function') {
      targetR.addShadowPass({
        id: shadowId, wgsl: MESHLET_SHADOW_WGSL, vertexEntry: 'vs_meshlet_shadow', cullMode: effectiveCullMode,
        bindGroupLayoutEntries: bgl(V, 'rrrrr'),
        createResources({ bindGroupLayout }) {
          shadowBgl = bindGroupLayout;
          if (state.castShadow) { ensureShadowBuffers(); rebuildComputeBg(); rebuildShadowBg(); }
          return { get bindGroup() { return shShadowBg[0]; } };
        },
        draw(pass, ctx) {
          if (disposed || !state.castShadow || batch.count <= 0 || batch.totalWork <= 0) return;
          const ci = ctx?.cascadeIndex === 1 ? 1 : 0;
          const sbg = shShadowBg[ci], ind = shIndirectBuf[ci];
          if (sbg && ind) {
            pass.setBindGroup(1, sbg);
            pass.drawIndirect(ind, 0);
          }
        },
      });
    }

    // MESH-11: Register meshlet GPU pick pass (r32uint pickId + depth32float Reversed-Z)
    const pickTarget = typeof renderer?.addPickPass === 'function' ? renderer : (typeof targetR?.addPickPass === 'function' ? targetR : null);
    if (cullEntry && pickTarget) {
      pickTarget.addPickPass(pickId, {
        id: pickId,
        wgsl: MESHLET_PICK_WGSL,
        vertexEntry: 'vs_meshlet_pick',
        fragmentEntry: 'fs_meshlet_pick',
        cullMode: effectiveCullMode,
        includeFrameBindGroup: true,
        includeMainSceneBindGroup: false,
        bindGroupLayoutEntries: bgl(V, 'rrrrr'),
        createResources({ bindGroupLayout }) {
          pickBglFromRenderer = bindGroupLayout;
          rebuildPickBg();
          return { get bindGroup() { return pickBgRenderer; } };
        },
        resolvePick(pid) {
          const hit = batch.pickMap.get(pid);
          return hit ? { id: hit.id, objectId: hit.id, objectIndex: hit.instanceIndex, runtimeId: baseId, instanceIndex: hit.instanceIndex, pickId: pid } : null;
        },
        draw(pass, ctx) {
          if (disposed || !indirectStatsBuf || batch.count <= 0 || batch.totalWork <= 0) return;
          if (ctx?.pipeline && pickBgRenderer) {
            pass.setPipeline(ctx.pipeline);
            if (ctx.frameBindGroup) pass.setBindGroup(0, ctx.frameBindGroup);
            pass.setBindGroup(1, pickBgRenderer);
            pass.drawIndirect(indirectStatsBuf, 0);
            return;
          }
          const dev = ctx?.device ?? gpuDevice;
          if (!dev) return;
          if (!ownPickPipe) {
            ownPickFrameBgl = dev.createBindGroupLayout({ entries: [{ binding: 0, visibility: V, buffer: { type: 'uniform' } }] });
            ownPickDataBgl = dev.createBindGroupLayout({ entries: bgl(V, 'rrrrr') });
            const mod = dev.createShaderModule({ code: MESHLET_PICK_WGSL });
            ownPickPipe = dev.createRenderPipeline({
              layout: dev.createPipelineLayout({ bindGroupLayouts: [ownPickFrameBgl, ownPickDataBgl] }),
              vertex: { module: mod, entryPoint: 'vs_meshlet_pick', buffers: [] },
              fragment: { module: mod, entryPoint: 'fs_meshlet_pick', targets: [{ format: ctx?.pickColorFormat ?? 'r32uint' }] },
              primitive: { topology: 'triangle-list', cullMode: effectiveCullMode, frontFace: 'ccw' },
              depthStencil: { format: ctx?.pickDepthFormat ?? 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' },
            });
            rebuildPickBg();
          }
          const fBuf = ctx?.frameUniformBuffer ?? getTargetRenderer()?.getFrameBuffer?.();
          if (fBuf && (!ownPickFrameBg || ownPickFrameBg._buf !== fBuf)) {
            ownPickFrameBg = dev.createBindGroup({ layout: ownPickFrameBgl, entries: [{ binding: 0, resource: { buffer: fBuf } }] });
            ownPickFrameBg._buf = fBuf;
          }
          if (ownPickPipe && ownPickDataBg && (ownPickFrameBg || ctx?.frameBindGroup)) {
            pass.setPipeline(ownPickPipe);
            pass.setBindGroup(0, ownPickFrameBg ?? ctx.frameBindGroup);
            pass.setBindGroup(1, ownPickDataBg);
            pass.drawIndirect(indirectStatsBuf, 0);
          }
        },
      });
    }

    if (cullEntry) {
      lastSeenSceneGen = getTargetRenderer()?._sGen ?? -1;
      syncShadowBounds();
      syncPickRegistry();
      if (state.occlusionCulling) syncDepthResolve(true);
    }

    attached = Boolean(cullEntry && drawEntry);
    if (attached) lastStats.drawCalls = 1;
  }

  return {
    get id() { return baseId; },
    get attached() { return attached; },
    get supported() { return attached; },
    get totalClusters() { return batch.totalWork; },
    whenTexturesReady() { return ownTexP; },
    setVizMode(mode) { return (state.vizMode = resolveVizMode(mode)); },
    setErrorThreshold(px) { return (state.errorThresholdPx = Math.max(0, Number(px) || 0)); },
    setConeCull(enabled) { return (state.enableConeCull = Boolean(enabled)); },
    setFrustumCull(enabled) { return (state.enableFrustumCull = Boolean(enabled)); },
    setLodCut(enabled) { return (state.enableLodCut = Boolean(enabled)); },
    setForcedLod(lod) { return (state.forcedLod = lod == null ? -1 : (lod | 0)); },
    setCastShadow(enabled) {
      const next = Boolean(enabled);
      state.castShadow = next;
      if (next && gpuDevice && !disposed) {
        ensureShadowBuffers();
        rebuildComputeBg();
        rebuildShadowBg();
      }
      syncShadowBounds();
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
      const nextBatch = packInstancesBatch(assetList, assetStarts, nextInstances, !state.useSceneMaterials, baseId);
      if (gpuDevice && gpuQueue) {
        const { maxVis, maxTiles } = computeMaxCaps();
        const needV = Math.min(Math.max(nextBatch.maxVisibleClusters, 256), maxVis) * 8;
        const needQ = Math.min(Math.max(nextBatch.maxWorkTiles, Math.ceil(nextBatch.totalWork / 64) + nextBatch.count, 256), maxTiles);
        const needInst = Math.max(nextBatch.buf.byteLength, MESHLET_INSTANCE_BYTES);
        checkGpuBufferLimit(gpuDevice, 'instance', needInst);
        checkGpuBufferLimit(gpuDevice, 'visible cluster', needV);
        checkGpuBufferLimit(gpuDevice, 'work queue', needQ * 16);
        let rebind = false;
        if (nextBatch.buf.byteLength > instanceBufCap) {
          try { instanceBuf?.destroy(); } catch {}
          instanceBuf = mkBuf(instanceBufCap = needInst, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
          rebind = true;
        }
        if (nextBatch.buf.byteLength > 0) gpuQueue.writeBuffer(instanceBuf, 0, nextBatch.buf);
        if (needV > visibleBufCap) {
          try { visibleBuf?.destroy(); } catch {}
          visibleBuf = mkBuf(visibleBufCap = needV, GPUBufferUsage.STORAGE);
          if (state.castShadow) ensureShadowBuffers();
          rebind = true;
        }
        if (needQ > workQueueCap) {
          try { workQueueBuf?.destroy(); } catch {}
          workQueueBuf = mkBuf((workQueueCap = needQ) * 16, GPUBufferUsage.STORAGE);
          rebind = true;
        }
        batch = nextBatch;
        if (rebind) { rebuildComputeBg(); rebuildRenderBg(); rebuildShadowBg(); rebuildPickBg(); }
      } else {
        batch = nextBatch;
      }
      syncShadowBounds();
      syncPickRegistry();
    },
    updateMaterial(index, desc) {
      if (disposed || !ownMaterialBuf || !ownMatList || index < 0 || index >= ownMatList.length) return false;
      Object.assign(ownMatList[index], desc);
      if (desc?.doubleSided) { anyDoubleSided = true; if (opts.cullMode == null) effectiveCullMode = 'none'; }
      const mf = new Float32Array(40);
      packMaterialGpu160(ownMatList[index], mf, 0, realRenderer?.pbrBaker?.customLayerMap ?? null);
      gpuQueue?.writeBuffer(ownMaterialBuf, index * 160, mf);
      return true;
    },
    getState() { return { ...state, id: baseId, attached, supported: attached, instanceCount: batch.count, totalClusters: batch.totalWork }; },
    async readStats() {
      if (disposed || !attached || !gpuDevice || !indirectStatsBuf || !readbackBuf) return { ...lastStats, totalClusters: batch.totalWork };
      if (readbackInFlight) return { ...lastStats };
      readbackInFlight = true;
      try {
        const enc = gpuDevice.createCommandEncoder();
        enc.copyBufferToBuffer(indirectStatsBuf, 0, readbackBuf, 0, 64);
        gpuDevice.queue.submit([enc.finish()]);
        await readbackBuf.mapAsync(GPUMapMode.READ);
        if (disposed || ownedDestroyed) {
          try { readbackBuf.unmap(); } catch {}
          return { ...lastStats };
        }
        const u = new Uint32Array(readbackBuf.getMappedRange(0, 64));
        const visibleClusters = u[1], visibleTriangles = u[4], culledFrustum = u[5], culledCone = u[6], culledLod = u[7];
        const l0 = u[8], l1 = u[9], l2 = u[10], l3 = u[11], culledOcclusion = u[12];
        const droppedTiles = u[13], overflow = u[14];
        readbackBuf.unmap();
        if (overflow > 0 && !warnedVisOverflow) {
          warnedVisOverflow = true;
          console?.warn?.(`[Gelatin4] Meshlet runtime "${baseId}": visible cluster buffer overflowed (${overflow} clusters dropped; cap=${visibleBufCap >>> 3}). Increase errorThresholdPx or split across runtimes.`);
        }
        if (droppedTiles > 0 && !warnedQueueOverflow) {
          warnedQueueOverflow = true;
          console?.warn?.(`[Gelatin4] Meshlet runtime "${baseId}": work queue overflowed (${droppedTiles} tiles dropped; cap=${workQueueCap}).`);
        }
        const cullPercent = batch.totalWork > 0 ? Number((((batch.totalWork - visibleClusters) / batch.totalWork) * 100).toFixed(2)) : 0;
        return (lastStats = {
          totalClusters: batch.totalWork, visibleClusters, visibleTriangles, cullPercent, drawCalls: 1,
          culledFrustum, culledCone, culledLod, culledOcclusion, perLodVisible: [l0, l1, l2, l3],
          overflow, droppedTiles,
        });
      } catch (e) {
        if (disposed || ownedDestroyed || e?.name === 'AbortError') return { ...lastStats };
        throw e;
      } finally { readbackInFlight = false; }
    },
    dispose() {
      if (disposed) return;
      disposed = true; attached = false;
      syncDepthResolve(false);
      syncShadowBounds();
      syncPickRegistry();
      const owners = renderer ? _rendererOwners.get(renderer) : null;
      const isOwner = !owners || owners.get(baseId) === ownerToken;
      if (isOwner) {
        owners?.delete(baseId);
        const rem = realRenderer?.removeCustomPass ? realRenderer : renderer;
        if (typeof rem?.removePickPass === 'function') rem.removePickPass(pickId);
        if (typeof renderer?.removePickPass === 'function' && renderer !== rem) renderer.removePickPass(pickId);
        if (typeof rem?.removeShadowPass === 'function') rem.removeShadowPass(shadowId);
        if (typeof rem?.removeCustomPass === 'function') {
          rem.removeCustomPass(pickId);
          rem.removeCustomPass(shadowId);
          rem.removeCustomPass(drawId);
          rem.removeCustomPass(cullId);
        }
      }
      destroyOwned();
    },
  };
}

/**
 * Split a large mesh (e.g. terrain) into an XZ grid of tile meshes for per-tile Cluster-LOD cuts (MESH-18).
 */
export function splitMeshIntoTiles(mesh, opts = {}) {
  const tilesX = Math.max(1, (opts.tilesX ?? opts.tiles ?? 4) | 0);
  const tilesZ = Math.max(1, (opts.tilesZ ?? opts.tiles ?? 4) | 0);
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
    const lp = new Float32Array(nv * 3);
    const ln = nrm ? new Float32Array(nv * 3) : null;
    const lu = uvs ? new Float32Array(nv * 2) : null;
    const la = attrs ? new Float32Array(nv * 4) : null;
    for (const [ov, lv] of remap) {
      lp[lv * 3] = pos[ov * 3]; lp[lv * 3 + 1] = pos[ov * 3 + 1]; lp[lv * 3 + 2] = pos[ov * 3 + 2];
      if (ln) { ln[lv * 3] = nrm[ov * 3]; ln[lv * 3 + 1] = nrm[ov * 3 + 1]; ln[lv * 3 + 2] = nrm[ov * 3 + 2]; }
      if (lu) { lu[lv * 2] = uvs[ov * 2]; lu[lv * 2 + 1] = uvs[ov * 2 + 1]; }
      if (la) { la[lv * 4] = attrs[ov * 4]; la[lv * 4 + 1] = attrs[ov * 4 + 1]; la[lv * 4 + 2] = attrs[ov * 4 + 2]; la[lv * 4 + 3] = attrs[ov * 4 + 3]; }
    }
    out.push({ positions: lp, normals: ln ?? computeSmoothNormals(lp, localIdx, nv), uvs: lu, attrs: la, attributes: la, indices: localIdx, vertexCount: nv, indexCount: localIdx.length });
  }
  return out;
}

export function buildTiledMeshletAssets(mesh, opts = {}) {
  const tiles = splitMeshIntoTiles(mesh, opts);
  const buildOpts = {};
  if (opts.maxTrisPerMeshlet !== undefined) buildOpts.maxTrisPerMeshlet = opts.maxTrisPerMeshlet;
  if (opts.maxLodLevels !== undefined) buildOpts.maxLodLevels = opts.maxLodLevels;
  if (opts.targetReduction !== undefined) buildOpts.targetReduction = opts.targetReduction;
  const assets = tiles.map((tile) => buildMeshletHierarchy(tile, buildOpts));
  const instances = assets.map((_, assetIndex) => ({ assetIndex }));
  return { assets, instances, tileCount: assets.length };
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
