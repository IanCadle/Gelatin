// @gelatin/engine/sim — Zero-dependency, data-oriented SoA deterministic physics,
// flat BVH trimesh, heightfield, swept-capsule character controller, triggers,
// versioned snapshots, and optional @dimforge/rapier3d-compat adapter.
// Conventions: right-handed Y-up metres, [x, y, z, w] quaternions, column-major mat4.

export const SIM_SCHEMA = 'gelatin.sim.v1';
export const BODY_TYPES = Object.freeze({ static: 0, dynamic: 1, kinematic: 2 });
export const SHAPE_TYPES = Object.freeze({ sphere: 0, box: 1, capsule: 2, heightfield: 3, trimesh: 4 });

const B_STAT = 0, B_DYN = 1, B_KIN = 2, S_SPH = 0, S_BOX = 1, S_CAP = 2, S_HF = 3, S_TRI = 4;
const EPS = 1e-8, Z3 = [0, 0, 0], EMPTY_EV = Object.freeze([]), B_NAMES = Object.keys(BODY_TYPES), S_NAMES = Object.keys(SHAPE_TYPES);
const NO_HIT = () => ({ hit: false, bodyId: null, distance: Infinity, point: null, normal: null });
const { min, max, abs, sqrt, hypot, sin, cos, ceil } = Math;
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const invD = (x) => (abs(x) > 1e-12 ? 1 / x : 1e12);
const rN = (a, o, n) => Array.from(a.subarray(o, o + n));
const wN = (a, o, v, n) => { for (let k = 0; k < n; k++) a[o + k] = v[k] || 0; };

// Shared zero-GC scratch buffers (strictly synchronous hot-loop use)
const _stk = new Int32Array(64);
const _R = new Float32Array(9), _H = new Float32Array(7), _SW = new Float32Array(7), _HT = new Float32Array(7);
const _T = new Float32Array(9), _TN = new Float32Array(3), _S = new Float32Array(12), _SO = new Float32Array(6), _TO = new Float32Array(3);
const _HF = new Float32Array(4), _PB = new Float32Array(7), _CD = new Float32Array(7);
const _bc = new Float32Array(24), _satC = new Float32Array(9), _satA = new Float32Array(9), _satT = new Float32Array(3);
const _pl = new Float32Array(12), _rA = new Float32Array(3), _rB = new Float32Array(3);
const _v0 = new Float32Array(3), _v1 = new Float32Array(3), _v2 = new Float32Array(3), _qT = new Float32Array(4);
const _tr = { pos: _v0, quat: _qT };

// ============================================================================
// Math, Quaternions, Scene Sync & Convex Geometry Primitives (Zero-GC)
// ============================================================================

function normQ(q, o) {
  const l = hypot(q[o], q[o + 1], q[o + 2], q[o + 3]);
  if (l > EPS) { for (let i = 0; i < 4; i++) q[o + i] /= l; } else { q[o] = q[o + 1] = q[o + 2] = 0; q[o + 3] = 1; }
}

function parseQ(d, out = _qT) {
  const raw = Array.isArray(d) || ArrayBuffer.isView(d) ? d : null;
  const q = raw?.length >= 4 ? raw : (d?.quat ?? d?.rotation), e = raw?.length === 3 ? raw : d?.rot;
  if (q?.length >= 4) wN(out, 0, q, 4);
  else if (e) {
    const [rx = 0, ry = 0, rz = 0] = e;
    const cx = cos(rx * 0.5), sx = sin(rx * 0.5), cy = cos(ry * 0.5), sy = sin(ry * 0.5), cz = cos(rz * 0.5), sz = sin(rz * 0.5);
    out[0] = sx * cy * cz + cx * sy * sz; out[1] = cx * sy * cz - sx * cy * sz;
    out[2] = cx * cy * sz - sx * sy * cz; out[3] = cx * cy * cz + sx * sy * sz;
  } else { out[0] = out[1] = out[2] = 0; out[3] = 1; }
  normQ(out, 0); return out;
}

function qToM3(q, qo, m, mo) {
  const x = q[qo], y = q[qo + 1], z = q[qo + 2], w = q[qo + 3], x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2, yy = y * y2, yz = y * z2, zz = z * z2, wx = w * x2, wy = w * y2, wz = w * z2;
  m[mo] = 1 - yy - zz; m[mo + 1] = xy + wz; m[mo + 2] = xz - wy;
  m[mo + 3] = xy - wz; m[mo + 4] = 1 - xx - zz; m[mo + 5] = yz + wx;
  m[mo + 6] = xz + wy; m[mo + 7] = yz - wx; m[mo + 8] = 1 - xx - yy;
}

function nlerpQ(a, ao, b, bo, t, out) {
  const s = a[ao] * b[bo] + a[ao + 1] * b[bo + 1] + a[ao + 2] * b[bo + 2] + a[ao + 3] * b[bo + 3] < 0 ? -t : t;
  for (let k = 0; k < 4; k++) out[k] = a[ao + k] * (1 - t) + b[bo + k] * s;
  normQ(out, 0);
}

function syncObj(obj, p, q) {
  const tr = obj.transform ?? obj;
  if (tr.pos) wN(tr.pos, 0, p, 3); else tr.pos = [p[0], p[1], p[2]];
  if (tr.quat) wN(tr.quat, 0, q, 4); else tr.quat = [q[0], q[1], q[2], q[3]];
  const M = obj.matrix;
  if (M?.length >= 16) {
    qToM3(q, 0, _satC, 0); const sc = tr.scale ?? obj.scale ?? [1, 1, 1];
    for (let c = 0; c < 3; c++) { for (let r = 0; r < 3; r++) M[c * 4 + r] = _satC[c * 3 + r] * sc[c]; M[c * 4 + 3] = 0; }
    M[12] = p[0]; M[13] = p[1]; M[14] = p[2]; M[15] = 1;
  }
}

function sceneMap(scene) {
  const objs = Array.isArray(scene) ? scene : scene?.objects; if (!objs) return null;
  const m = new Map(); for (const o of objs) if (o?.id != null) m.set(String(o.id), o); return m;
}

const dotM = (m, o, x, y, z) => m[o] * x + m[o + 1] * y + m[o + 2] * z;
const rotT = (m, o, x, y, z, out) => { out[0] = dotM(m, o, x, y, z); out[1] = dotM(m, o + 3, x, y, z); out[2] = dotM(m, o + 6, x, y, z); };
const rotW = (m, o, x, y, z, out) => { out[0] = m[o] * x + m[o + 3] * y + m[o + 6] * z; out[1] = m[o + 1] * x + m[o + 4] * y + m[o + 7] * z; out[2] = m[o + 2] * x + m[o + 5] * y + m[o + 8] * z; };
const aabbExt = (m, o, hx, hy, hz, out) => { out[0] = abs(m[o]) * hx + abs(m[o + 3]) * hy + abs(m[o + 6]) * hz; out[1] = abs(m[o + 1]) * hx + abs(m[o + 4]) * hy + abs(m[o + 7]) * hz; out[2] = abs(m[o + 2]) * hx + abs(m[o + 5]) * hy + abs(m[o + 8]) * hz; };
const parseHE = (sp) => sp.halfExtents ?? (sp.size ? [sp.size[0] * 0.5, sp.size[1] * 0.5, sp.size[2] * 0.5] : [0.5, 0.5, 0.5]);
const parseCap = (sp) => { const r = max(1e-4, sp.radius ?? 0.35); return [r, max(0, sp.halfHeight ?? (sp.height != null ? max(0, sp.height * 0.5 - r) : 0.5))]; };
const emitTrig = (trId, bId, now, was, tick, evs, cbs) => { const type = now ? (was ? 'stay' : 'enter') : (was ? 'exit' : null); if (type) { const ev = { type, triggerId: trId, bodyId: bId, tick }; evs.push(ev); for (const f of cbs) f(ev); } return !!type; };

function triN() {
  const e1x = _T[3] - _T[0], e1y = _T[4] - _T[1], e1z = _T[5] - _T[2], e2x = _T[6] - _T[0], e2y = _T[7] - _T[1], e2z = _T[8] - _T[2];
  const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x, l = hypot(nx, ny, nz);
  if (l < EPS) return false;
  _TN[0] = nx / l; _TN[1] = ny / l; _TN[2] = nz / l; return true;
}

function boxCorners(px, py, pz, m, o, hx, hy, hz) {
  let k = 0;
  for (let sx = -1; sx <= 1; sx += 2) for (let sy = -1; sy <= 1; sy += 2) for (let sz = -1; sz <= 1; sz += 2) {
    rotW(m, o, sx * hx, sy * hy, sz * hz, _v0); _bc[k++] = px + _v0[0]; _bc[k++] = py + _v0[1]; _bc[k++] = pz + _v0[2];
  }
}

function distPtBox(lx, ly, lz, hx, hy, hz) {
  const cx = clamp(lx, -hx, hx), cy = clamp(ly, -hy, hy), cz = clamp(lz, -hz, hz), rx = lx - cx, ry = ly - cy, rz = lz - cz, d = hypot(rx, ry, rz);
  _PB[0] = cx; _PB[1] = cy; _PB[2] = cz;
  if (d > 1e-6) { _PB[3] = rx / d; _PB[4] = ry / d; _PB[5] = rz / d; return (_PB[6] = d); }
  const px = hx - abs(lx), py = hy - abs(ly), pz = hz - abs(lz), a = px <= py && px <= pz ? 0 : py <= pz ? 1 : 2;
  const s = (a === 0 ? lx : a === 1 ? ly : lz) >= 0 ? 1 : -1;
  _PB[3] = _PB[4] = _PB[5] = 0; _PB[3 + a] = s; _PB[a] = s * (a === 0 ? hx : a === 1 ? hy : hz);
  return (_PB[6] = -(a === 0 ? px : a === 1 ? py : pz));
}

function closestPtTri(px, py, pz) {
  const ax = _T[0], ay = _T[1], az = _T[2], abx = _T[3] - ax, aby = _T[4] - ay, abz = _T[5] - az, acx = _T[6] - ax, acy = _T[7] - ay, acz = _T[8] - az;
  const dp = (ux, uy, uz, o) => ux * (px - _T[o]) + uy * (py - _T[o + 1]) + uz * (pz - _T[o + 2]);
  const d1 = dp(abx, aby, abz, 0), d2 = dp(acx, acy, acz, 0); let u = 0, v = 0;
  if (!(d1 <= 0 && d2 <= 0)) {
    const d3 = dp(abx, aby, abz, 3), d4 = dp(acx, acy, acz, 3), vc = d1 * d4 - d3 * d2;
    if (d3 >= 0 && d4 <= d3) u = 1;
    else if (vc <= 0 && d1 >= 0 && d3 <= 0) u = d1 / (d1 - d3);
    else {
      const d5 = dp(abx, aby, abz, 6), d6 = dp(acx, acy, acz, 6), vb = d5 * d2 - d1 * d6;
      if (d6 >= 0 && d5 <= d6) v = 1;
      else if (vb <= 0 && d2 >= 0 && d6 <= 0) v = d2 / (d2 - d6);
      else {
        const va = d3 * d6 - d5 * d4;
        if (va <= 0 && d4 >= d3 && d5 >= d6) { v = (d4 - d3) / (d4 - d3 + d5 - d6); u = 1 - v; }
        else { const k = 1 / (va + vb + vc); u = vb * k; v = vc * k; }
      }
    }
  }
  _TO[0] = ax + abx * u + acx * v; _TO[1] = ay + aby * u + acy * v; _TO[2] = az + abz * u + acz * v;
}

function closestSegs() {
  const d1x = _S[3] - _S[0], d1y = _S[4] - _S[1], d1z = _S[5] - _S[2], d2x = _S[9] - _S[6], d2y = _S[10] - _S[7], d2z = _S[11] - _S[8];
  const rx = _S[0] - _S[6], ry = _S[1] - _S[7], rz = _S[2] - _S[8], a = d1x * d1x + d1y * d1y + d1z * d1z, e = d2x * d2x + d2y * d2y + d2z * d2z, f = d2x * rx + d2y * ry + d2z * rz;
  let s = 0, t = 0;
  if (a <= EPS && e > EPS) t = clamp(f / e, 0, 1);
  else if (a > EPS) {
    const c = d1x * rx + d1y * ry + d1z * rz;
    if (e <= EPS) s = clamp(-c / a, 0, 1);
    else {
      const b = d1x * d2x + d1y * d2y + d1z * d2z, den = a * e - b * b;
      s = den ? clamp((b * f - c * e) / den, 0, 1) : 0; t = (b * s + f) / e;
      if (t < 0) { t = 0; s = clamp(-c / a, 0, 1); } else if (t > 1) { t = 1; s = clamp((b - c) / a, 0, 1); }
    }
  }
  _SO[0] = _S[0] + d1x * s; _SO[1] = _S[1] + d1y * s; _SO[2] = _S[2] + d1z * s;
  _SO[3] = _S[6] + d2x * t; _SO[4] = _S[7] + d2y * t; _SO[5] = _S[8] + d2z * t;
}

function minSeg(fn, ax, ay, az, ux, uy, uz) {
  if (hypot(ux, uy, uz) <= 1e-6) return fn(ax, ay, az);
  let lo = 0, hi = 1;
  for (let k = 0; k < 14; k++) {
    const m1 = lo + (hi - lo) * 0.382, m2 = lo + (hi - lo) * 0.618;
    if (fn(ax + ux * m1, ay + uy * m1, az + uz * m1) < fn(ax + ux * m2, ay + uy * m2, az + uz * m2)) hi = m2; else lo = m1;
  }
  let bs = (lo + hi) * 0.5, bf = fn(ax + ux * bs, ay + uy * bs, az + uz * bs), f0 = fn(ax, ay, az);
  if (f0 < bf) { bf = f0; bs = 0; }
  if (fn(ax + ux, ay + uy, az + uz) < bf) bs = 1;
  return fn(ax + ux * bs, ay + uy * bs, az + uz * bs);
}

// ============================================================================
// Flat Spatial-Midpoint BVH, Heightfield & Unified Ray / CA Sweep Primitives
// ============================================================================

export function buildTrimeshBVH(positions, indices = null) {
  const pos = positions instanceof Float32Array ? positions : new Float32Array(positions);
  const idx = indices ? (indices instanceof Uint32Array ? indices : new Uint32Array(indices)) : Uint32Array.from({ length: (pos.length / 3) | 0 }, (_, i) => i);
  const triCount = (idx.length / 3) | 0, maxN = max(1, triCount * 2);
  const bvhMin = new Float32Array(maxN * 3), bvhMax = new Float32Array(maxN * 3), bvhLeft = new Int32Array(maxN), bvhRight = new Int32Array(maxN);
  const triOrder = Uint32Array.from({ length: triCount }, (_, i) => i);
  let nodeCount = 0;
  function build(s, n) {
    const ni = nodeCount++, o = ni * 3;
    bvhMin.fill(Infinity, o, o + 3); bvhMax.fill(-Infinity, o, o + 3);
    for (let i = s; i < s + n; i++) for (let t3 = triOrder[i] * 3, v = 0; v < 3; v++) {
      const vi = idx[t3 + v] * 3;
      for (let a = 0; a < 3; a++) { bvhMin[o + a] = min(bvhMin[o + a], pos[vi + a]); bvhMax[o + a] = max(bvhMax[o + a], pos[vi + a]); }
    }
    if (n <= 4) { bvhLeft[ni] = -(s + 1); bvhRight[ni] = n; return ni; }
    const dx = bvhMax[o] - bvhMin[o], dy = bvhMax[o + 1] - bvhMin[o + 1], dz = bvhMax[o + 2] - bvhMin[o + 2];
    const ax = dx >= dy && dx >= dz ? 0 : dy >= dz ? 1 : 2, sp3 = (bvhMin[o + ax] + bvhMax[o + ax]) * 1.5;
    let i = s, j = s + n - 1;
    while (i <= j) {
      const t3 = triOrder[i] * 3;
      if (pos[idx[t3] * 3 + ax] + pos[idx[t3 + 1] * 3 + ax] + pos[idx[t3 + 2] * 3 + ax] < sp3) i++;
      else { const t = triOrder[i]; triOrder[i] = triOrder[j]; triOrder[j] = t; j--; }
    }
    const m = i > s && i < s + n ? i : s + (n >> 1);
    bvhLeft[ni] = build(s, m - s); bvhRight[ni] = build(m, s + n - m); return ni;
  }
  if (triCount) build(0, triCount); else { bvhLeft[0] = -1; nodeCount = 1; }
  return { positions: pos, indices: idx, triCount, nodeCount, triOrder, bvhMin: bvhMin.subarray(0, nodeCount * 3), bvhMax: bvhMax.subarray(0, nodeCount * 3), bvhLeft: bvhLeft.subarray(0, nodeCount), bvhRight: bvhRight.subarray(0, nodeCount) };
}

function parseHF(d) {
  if (typeof d.heightAt === 'function') {
    const b = d.bounds ?? {}, M = 1e4;
    return { isFn: true, fn: d.heightAt, eps: d.normalEps ?? 0.02, minX: b.minX ?? -M, maxX: b.maxX ?? M, minZ: b.minZ ?? -M, maxZ: b.maxZ ?? M, minY: b.minY ?? -M, maxY: b.maxY ?? M };
  }
  const s = d.heightfield ?? d;
  const [heights, c0, r0, sx0, sz0, ox0, oz0] = Array.isArray(s) ? s : [s.heights, s.cols, s.rows, s.sizeX ?? s.size, s.sizeZ ?? s.size, s.originX, s.originZ];
  if (!heights?.length) throw new Error('Invalid heightfield');
  const cols = c0 || Math.round(sqrt(heights.length)), rows = r0 || Math.round(heights.length / cols);
  const sizeX = sx0 ?? (cols - 1), sizeZ = sz0 ?? sizeX, originX = ox0 ?? -sizeX * 0.5, originZ = oz0 ?? -sizeZ * 0.5;
  const data = heights instanceof Float32Array ? heights : new Float32Array(heights);
  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < data.length; i++) { minY = min(minY, data[i]); maxY = max(maxY, data[i]); }
  return { isFn: false, heights: data, cols, rows, sizeX, sizeZ, originX, originZ, cellX: sizeX / max(1, cols - 1), cellZ: sizeZ / max(1, rows - 1), minX: originX, maxX: originX + sizeX, minZ: originZ, maxZ: originZ + sizeZ, minY, maxY };
}

function sampleHF(hf, bx, by, bz, wx, wz) {
  const lx = wx - bx, lz = wz - bz; let h, dx, dz;
  if (hf.isFn) {
    if (lx < hf.minX || lx > hf.maxX || lz < hf.minZ || lz > hf.maxZ) return false;
    const e = hf.eps; h = hf.fn(lx, lz);
    dx = (hf.fn(lx + e, lz) - hf.fn(lx - e, lz)) / (2 * e); dz = (hf.fn(lx, lz + e) - hf.fn(lx, lz - e)) / (2 * e);
  } else {
    const u = (lx - hf.originX) / hf.cellX, v = (lz - hf.originZ) / hf.cellZ;
    if (u < -1e-5 || v < -1e-5 || u > hf.cols - 1 + 1e-5 || v > hf.rows - 1 + 1e-5) return false;
    const uc = clamp(u, 0, hf.cols - 1), vc = clamp(v, 0, hf.rows - 1), ix = min(hf.cols - 2, uc | 0), iz = min(hf.rows - 2, vc | 0), fx = uc - ix, fz = vc - iz;
    const H = hf.heights, i0 = iz * hf.cols + ix, h00 = H[i0], h10 = H[i0 + 1], h01 = H[i0 + hf.cols], h11 = H[i0 + hf.cols + 1];
    if (((ix + iz) & 1) === 0) { if (fx <= fz) { dx = h11 - h01; dz = h01 - h00; } else { dx = h10 - h00; dz = h11 - h10; } h = h00 + fx * dx + fz * dz; }
    else if (fx + fz <= 1) { dx = h10 - h00; dz = h01 - h00; h = h00 + fx * dx + fz * dz; }
    else { dx = h11 - h01; dz = h11 - h10; h = h11 - (1 - fx) * dx - (1 - fz) * dz; }
    dx /= hf.cellX; dz /= hf.cellZ;
  }
  const k = 1 / hypot(-dx, 1, -dz); _HF[0] = h + by; _HF[1] = -dx * k; _HF[2] = k; _HF[3] = -dz * k;
  return true;
}

const setRayInv = () => { _R[6] = invD(_R[3]); _R[7] = invD(_R[4]); _R[8] = invD(_R[5]); };
function rayBox(mnX, mnY, mnZ, mxX, mxY, mxZ, maxT) {
  const ax = (mnX - _R[0]) * _R[6], bx = (mxX - _R[0]) * _R[6], ay = (mnY - _R[1]) * _R[7], by = (mxY - _R[1]) * _R[7], az = (mnZ - _R[2]) * _R[8], bz = (mxZ - _R[2]) * _R[8];
  const t0 = max(0, min(ax, bx), min(ay, by), min(az, bz)), t1 = min(maxT, max(ax, bx), max(ay, by), max(az, bz));
  return t1 >= t0 ? t0 : -1;
}

function rayTri(maxT) {
  const ox = _R[0], oy = _R[1], oz = _R[2], dx = _R[3], dy = _R[4], dz = _R[5];
  const e1x = _T[3] - _T[0], e1y = _T[4] - _T[1], e1z = _T[5] - _T[2], e2x = _T[6] - _T[0], e2y = _T[7] - _T[1], e2z = _T[8] - _T[2];
  const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x, det = e1x * px + e1y * py + e1z * pz;
  if (abs(det) < 1e-10) return false;
  const iv = 1 / det, tx = ox - _T[0], ty = oy - _T[1], tz = oz - _T[2], u = (tx * px + ty * py + tz * pz) * iv;
  if (u < -1e-6 || u > 1 + 1e-6) return false;
  const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x, v = (dx * qx + dy * qy + dz * qz) * iv;
  if (v < -1e-6 || u + v > 1 + 1e-6) return false;
  const t = (e2x * qx + e2y * qy + e2z * qz) * iv;
  if (t < 0 || t > maxT || !triN()) return false;
  const s = _TN[0] * dx + _TN[1] * dy + _TN[2] * dz > 0 ? -1 : 1;
  _H[0] = t; _H[1] = ox + dx * t; _H[2] = oy + dy * t; _H[3] = oz + dz * t; _H[4] = _TN[0] * s; _H[5] = _TN[1] * s; _H[6] = _TN[2] * s;
  return true;
}

function marchHF(hf, bx, by, bz, r, t0, t1) {
  const ox = _R[0], oy = _R[1], oz = _R[2], dx = _R[3], dy = _R[4], dz = _R[5], sp = max(1e-4, t1 - t0);
  const stepB = hf.isFn ? clamp(sp / 128, 0.05, 0.5) : min(hf.cellX, hf.cellZ) * 0.45;
  const stp = clamp(ceil(sp / max(0.04, r > 0 ? min(stepB, r * 0.4) : stepB)), 4, 512), ds = sp / stp;
  const sd = (t) => sampleHF(hf, bx, by, bz, ox + dx * t, oz + dz * t) ? (r > 0 ? (oy + dy * t - _HF[0]) * _HF[2] - r : oy + dy * t - _HF[0]) : Infinity;
  let pT = t0, pD = Infinity;
  for (let s = 0; s <= stp; s++) {
    const tc = t0 + s * ds, d = sd(tc);
    if (d <= (s ? 0 : (r > 0 ? -1e-5 : 0)) && (s ? (pD < 1e30 && pD >= -1e-5) : (r === 0 || dx * _HF[1] + dy * _HF[2] + dz * _HF[3] < 0))) {
      let lo = pT, hi = tc;
      if (s) for (let k = 0; k < 10; k++) { const m = (lo + hi) * 0.5; if (sd(m) > 0) lo = m; else hi = m; }
      const ht = s ? (lo + hi) * 0.5 : t0; sd(ht);
      _H[0] = ht; _H[1] = ox + dx * ht - _HF[1] * r; _H[2] = _HF[0]; _H[3] = oz + dz * ht - _HF[3] * r; _H[4] = _HF[1]; _H[5] = _HF[2]; _H[6] = _HF[3];
      return true;
    }
    pD = d; pT = tc;
  }
  return false;
}

function caSweep(r, maxT, distFn) {
  const ox = _R[0], oy = _R[1], oz = _R[2], dx = _R[3], dy = _R[4], dz = _R[5];
  let t = 0;
  for (let it = 0; it < 48; it++) {
    distFn(ox + dx * t, oy + dy * t, oz + dz * t);
    const d = _CD[0] - r, vn = dx * _CD[4] + dy * _CD[5] + dz * _CD[6];
    if (d <= 1e-5) {
      if (t === 0 && r > 0 && vn >= 0) return false;
      _H[0] = t; for (let k = 1; k < 7; k++) _H[k] = _CD[k]; return true;
    }
    if (vn >= -1e-7) return false;
    t += d / -vn; if (t > maxT) return false;
  }
  return false;
}

function makeFixedLoop(fixedDt, maxSubSteps, hasEv, onTick) {
  const st = { tick: 0, accum: 0, alpha: 1 };
  const step = (dt = fixedDt) => {
    if (dt < 0 || !Number.isFinite(dt)) return { subSteps: 0, tick: st.tick, alpha: st.alpha, events: EMPTY_EV };
    st.accum = min(st.accum + dt, fixedDt * maxSubSteps); const events = hasEv() ? [] : EMPTY_EV; let subSteps = 0;
    while (st.accum + 1e-12 >= fixedDt && subSteps < maxSubSteps) { onTick(fixedDt, events); st.tick++; st.accum = max(0, st.accum - fixedDt); subSteps++; }
    st.alpha = clamp(st.accum / fixedDt, 0, 1); return { subSteps, tick: st.tick, alpha: st.alpha, events };
  };
  return { st, step };
}

// ============================================================================
// 1. SoA Deterministic Fixed-Timestep Physics World
// ============================================================================

export function createPhysicsWorld(opts = {}) {
  const { fixedDt = 1 / 60, maxSubSteps = 4, solverIterations: solverIters = 8, sleepThreshold: slpT = 0.08, sleepTime = 0.5, baumgarte: baum = 0.2, slop = 0.005, restitutionThreshold: restT = 0.8, defaultRestitution: defR = 0.2, defaultFriction: defF = 0.5, defaultLinearDamping: defLD = 0.01, defaultAngularDamping: defAD = 0.05 } = opts;
  const gravity = new Float32Array(opts.gravity ?? [0, -9.81, 0]), slpLin2 = slpT * slpT, slpAng2 = (slpT * 1.5) ** 2;
  let cap = max(16, opts.maxBodies ?? 256), slotLimit = 0, activeCount = 0, nextId = 0, nextTrig = 0;

  // Packed SoA TypedArrays (zero-GC hot loop)
  // fl bits: 0=active, 1=awake, 2=canSleep, 3..4=bType, 5..7=sType, 8..10=lockRot
  let fl = new Uint16Array(cap), lm = new Uint32Array(cap * 2);
  let pos = new Float32Array(cap * 3), prevPos = new Float32Array(cap * 3), quat = new Float32Array(cap * 4), prevQuat = new Float32Array(cap * 4);
  let linVel = new Float32Array(cap * 3), angVel = new Float32Array(cap * 3), ft = new Float32Array(cap * 6);
  let sParam = new Float32Array(cap * 3), invM = new Float32Array(cap), invIL = new Float32Array(cap * 3), invIW = new Float32Array(cap * 9), rotM = new Float32Array(cap * 9);
  let mat = new Float32Array(cap * 5), aabb = new Float32Array(cap * 6);

  const sData = [], bIds = [], oIds = [], idMap = new Map(), free = [], triggers = [], trigMap = new Map(), trigCbs = [], ctrls = [];
  const maxC = max(256, opts.maxContacts ?? 2048); let cCnt = 0;
  const cA = new Int32Array(maxC), cB = new Int32Array(maxC);
  const cP = new Float32Array(maxC * 3), cN = new Float32Array(maxC * 3), cT1 = new Float32Array(maxC * 3), cT2 = new Float32Array(maxC * 3), cS = new Float32Array(maxC * 9);

  const isAct = (i) => fl[i] & 1, isAw = (i) => fl[i] & 2, btOf = (i) => (fl[i] >> 3) & 3, stOf = (i) => (fl[i] >> 5) & 7;
  const rsz = (a, n) => { const b = new a.constructor(n); b.set(a); return b; };
  function grow(nc) {
    fl = rsz(fl, nc); lm = rsz(lm, nc * 2); pos = rsz(pos, nc * 3); prevPos = rsz(prevPos, nc * 3); quat = rsz(quat, nc * 4); prevQuat = rsz(prevQuat, nc * 4);
    linVel = rsz(linVel, nc * 3); angVel = rsz(angVel, nc * 3); ft = rsz(ft, nc * 6); sParam = rsz(sParam, nc * 3); invM = rsz(invM, nc);
    invIL = rsz(invIL, nc * 3); invIW = rsz(invIW, nc * 9); rotM = rsz(rotM, nc * 9); mat = rsz(mat, nc * 5); aabb = rsz(aabb, nc * 6);
    for (const tr of triggers) tr.inside = rsz(tr.inside, nc);
    cap = nc;
  }

  const slotOf = (id) => { const s = id == null ? undefined : idMap.get(typeof id === 'string' ? id : id.id); return s !== undefined && isAct(s) ? s : -1; };
  const wake = (i) => { if (btOf(i) === B_DYN) { fl[i] |= 2; mat[i * 5 + 4] = 0; } };

  function updateDerived(i) {
    const o3 = i * 3, o4 = i * 4, o6 = i * 6, o9 = i * 9, st = stOf(i);
    qToM3(quat, o4, rotM, o9);
    if (btOf(i) === B_DYN) {
      const ix = invIL[o3], iy = invIL[o3 + 1], iz = invIL[o3 + 2];
      for (let r = 0; r < 3; r++) for (let c = r; c < 3; c++) invIW[o9 + r * 3 + c] = invIW[o9 + c * 3 + r] = ix * rotM[o9 + r] * rotM[o9 + c] + iy * rotM[o9 + 3 + r] * rotM[o9 + 3 + c] + iz * rotM[o9 + 6 + r] * rotM[o9 + 6 + c];
    }
    let cx = pos[o3], cy = pos[o3 + 1], cz = pos[o3 + 2], ex = 0, ey = 0, ez = 0;
    if (st === S_SPH) ex = ey = ez = sParam[o3];
    else if (st === S_BOX) { aabbExt(rotM, o9, sParam[o3], sParam[o3 + 1], sParam[o3 + 2], _v0); [ex, ey, ez] = _v0; }
    else if (st === S_CAP) { const r = sParam[o3], hh = sParam[o3 + 1]; ex = abs(rotM[o9 + 3]) * hh + r; ey = abs(rotM[o9 + 4]) * hh + r; ez = abs(rotM[o9 + 5]) * hh + r; }
    else if (st === S_HF) { const hf = sData[i]; aabb[o6] = cx + hf.minX; aabb[o6 + 1] = cy + hf.minY - 10; aabb[o6 + 2] = cz + hf.minZ; aabb[o6 + 3] = cx + hf.maxX; aabb[o6 + 4] = cy + hf.maxY + 10; aabb[o6 + 5] = cz + hf.maxZ; return; }
    else {
      const { bvhMin: mn, bvhMax: mx } = sData[i];
      rotW(rotM, o9, (mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5, _v1);
      cx += _v1[0]; cy += _v1[1]; cz += _v1[2];
      aabbExt(rotM, o9, (mx[0] - mn[0]) * 0.5, (mx[1] - mn[1]) * 0.5, (mx[2] - mn[2]) * 0.5, _v0); [ex, ey, ez] = _v0;
    }
    aabb[o6] = cx - ex; aabb[o6 + 1] = cy - ey; aabb[o6 + 2] = cz - ez; aabb[o6 + 3] = cx + ex; aabb[o6 + 4] = cy + ey; aabb[o6 + 5] = cz + ez;
  }

  function addBody(d = {}) {
    const sp = typeof d.shape === 'object' && d.shape ? d.shape : d, st = SHAPE_TYPES[typeof d.shape === 'string' ? d.shape : (sp.type ?? 'box')];
    if (st === undefined) throw new Error('Unknown shape');
    let bt = BODY_TYPES[d.type ?? (st >= S_HF ? 'static' : 'dynamic')];
    if (bt === B_DYN && (st >= S_HF || d.mass === 0)) bt = B_STAT;
    const id = d.id != null ? String(d.id) : `body_${nextId++}`;
    if (idMap.has(id)) throw new Error(`Duplicate id "${id}"`);

    const i = free.length ? free.pop() : slotLimit++; if (i >= cap) grow(cap * 2);
    const lr = d.lockRotation === true ? 7 : d.lockRotation ? (d.lockRotation[0] ? 1 : 0) | (d.lockRotation[1] ? 2 : 0) | (d.lockRotation[2] ? 4 : 0) : 0;
    fl[i] = 1 | (bt === B_DYN ? 2 : 0) | (d.canSleep === false ? 0 : 4) | (bt << 3) | (st << 5) | (lr << 8);
    activeCount++; lm[i * 2] = (d.layer ?? 1) >>> 0; lm[i * 2 + 1] = (d.mask ?? 0xffffffff) >>> 0;

    const o3 = i * 3, o4 = i * 4, o5 = i * 5, p = d.pos ?? d.position ?? Z3, q = parseQ(d);
    wN(pos, o3, p, 3); wN(prevPos, o3, p, 3); wN(linVel, o3, d.linVel ?? d.velocity ?? Z3, 3); wN(angVel, o3, d.angVel ?? Z3, 3);
    wN(quat, o4, q, 4); wN(prevQuat, o4, q, 4); ft.fill(0, i * 6, i * 6 + 6); sParam.fill(0, o3, o3 + 3);
    mat[o5] = d.restitution ?? defR; mat[o5 + 1] = d.friction ?? defF; mat[o5 + 2] = d.linearDamping ?? defLD; mat[o5 + 3] = d.angularDamping ?? defAD; mat[o5 + 4] = 0;

    let ix = 0, iy = 0, iz = 0; const m = bt === B_DYN ? max(1e-4, d.mass ?? 1) : 0;
    invM[i] = m ? 1 / m : 0; sData[i] = null;
    if (st === S_SPH) { const r = max(1e-4, sp.radius ?? 0.5); sParam[o3] = r; ix = iy = iz = 0.4 * m * r * r; }
    else if (st === S_BOX) { const [hx, hy, hz] = parseHE(sp).map((x) => max(1e-4, x)); sParam[o3] = hx; sParam[o3 + 1] = hy; sParam[o3 + 2] = hz; ix = (m / 3) * (hy * hy + hz * hz); iy = (m / 3) * (hx * hx + hz * hz); iz = (m / 3) * (hx * hx + hy * hy); }
    else if (st === S_CAP) { const [r, hh] = parseCap(sp); sParam[o3] = r; sParam[o3 + 1] = hh; iy = 0.5 * m * r * r; ix = iz = m * (0.25 * r * r + hh * hh / 3 + r * hh * 0.5); }
    else if (st === S_HF) sData[i] = parseHF(sp);
    else { const mesh = sp.mesh ?? sp; sData[i] = mesh.bvhMin ? mesh : buildTrimeshBVH(mesh.positions, mesh.indices); }

    invIL[o3] = ix > EPS && !(lr & 1) ? 1 / ix : 0; invIL[o3 + 1] = iy > EPS && !(lr & 2) ? 1 / iy : 0; invIL[o3 + 2] = iz > EPS && !(lr & 4) ? 1 / iz : 0;
    bIds[i] = id; oIds[i] = d.objectId != null ? String(d.objectId) : id; idMap.set(id, i);
    updateDerived(i); return id;
  }

  // --- Narrowphase ---
  function addC(a, b, px, py, pz, nx, ny, nz, pen) {
    if (pen <= 0 || cCnt >= maxC) return;
    const ci = cCnt++, c3 = ci * 3, c9 = ci * 9;
    cA[ci] = a; cB[ci] = b; cP[c3] = px; cP[c3 + 1] = py; cP[c3 + 2] = pz; cN[c3] = nx; cN[c3 + 1] = ny; cN[c3 + 2] = nz;
    cS[c9] = pen; cS[c9 + 1] = sqrt(mat[a * 5 + 1] * mat[b * 5 + 1]); cS[c9 + 6] = cS[c9 + 7] = cS[c9 + 8] = 0;
    let t1x = 0, t1y, t1z;
    if (abs(nx) < 0.577) { const k = 1 / hypot(ny, nz); t1y = -nz * k; t1z = ny * k; } else { const k = 1 / hypot(nx, ny); t1x = -ny * k; t1y = nx * k; t1z = 0; }
    cT1[c3] = t1x; cT1[c3 + 1] = t1y; cT1[c3 + 2] = t1z;
    cT2[c3] = ny * t1z - nz * t1y; cT2[c3 + 1] = nz * t1x - nx * t1z; cT2[c3 + 2] = nx * t1y - ny * t1x;
  }
  const emitC = (a, b, fg, px, py, pz, nx, ny, nz, pen) => fg ? addC(b, a, px, py, pz, -nx, -ny, -nz, pen) : addC(a, b, px, py, pz, nx, ny, nz, pen);

  function colSphBoxPt(px, py, pz, r, b, a, fg) {
    const b3 = b * 3, bm = b * 9;
    rotT(rotM, bm, px - pos[b3], py - pos[b3 + 1], pz - pos[b3 + 2], _v0);
    const d = distPtBox(_v0[0], _v0[1], _v0[2], sParam[b3], sParam[b3 + 1], sParam[b3 + 2]);
    if (d >= r) return false;
    rotW(rotM, bm, _PB[3], _PB[4], _PB[5], _v1); rotW(rotM, bm, _PB[0], _PB[1], _PB[2], _v2);
    emitC(b, a, !fg, pos[b3] + _v2[0], pos[b3 + 1] + _v2[1], pos[b3 + 2] + _v2[2], _v1[0], _v1[1], _v1[2], r - d);
    return true;
  }

  function loadSeg(i, off) {
    const i3 = i * 3, im = i * 9, hh = stOf(i) === S_CAP ? sParam[i3 + 1] : 0;
    for (let k = 0; k < 3; k++) { const u = rotM[im + 3 + k] * hh; _S[off + k] = pos[i3 + k] - u; _S[off + 3 + k] = pos[i3 + k] + u; }
  }

  // Full 15-axis OBB vs OBB SAT + dual-box corner manifold
  function colBoxBox(a, b) {
    const a3 = a * 3, b3 = b * 3, am = a * 9, bm = b * 9, dx = pos[b3] - pos[a3], dy = pos[b3 + 1] - pos[a3 + 1], dz = pos[b3 + 2] - pos[a3 + 2];
    for (let i = 0; i < 3; i++) {
      const ai = am + i * 3; _satT[i] = dotM(rotM, ai, dx, dy, dz);
      for (let j = 0; j < 3; j++) { const bj = bm + j * 3, c = dotM(rotM, ai, rotM[bj], rotM[bj + 1], rotM[bj + 2]); _satC[i * 3 + j] = c; _satA[i * 3 + j] = abs(c) + 1e-6; }
    }
    let minP = Infinity, nx = 0, ny = 1, nz = 0;
    const chk = (pen, lx, ly, lz, s) => { if (pen < minP) { minP = pen; nx = lx * s; ny = ly * s; nz = lz * s; } };
    for (let i = 0; i < 3; i++) {
      const ao = am + i * 3, bo = bm + i * 3, dB = dotM(rotM, bo, dx, dy, dz);
      const pA = sParam[a3 + i] + dotM(_satA, i * 3, sParam[b3], sParam[b3 + 1], sParam[b3 + 2]) - abs(_satT[i]);
      const pB = sParam[a3] * _satA[i] + sParam[a3 + 1] * _satA[3 + i] + sParam[a3 + 2] * _satA[6 + i] + sParam[b3 + i] - abs(dB);
      if (pA <= 0 || pB <= 0) return;
      chk(pA, rotM[ao], rotM[ao + 1], rotM[ao + 2], _satT[i] < 0 ? -1 : 1);
      chk(pB, rotM[bo], rotM[bo + 1], rotM[bo + 2], dB < 0 ? -1 : 1);
    }
    const faceP = minP;
    for (let i = 0; i < 3; i++) {
      const i1 = (i + 1) % 3, i2 = (i + 2) % 3, ai = am + i * 3, ax = rotM[ai], ay = rotM[ai + 1], az = rotM[ai + 2];
      for (let j = 0; j < 3; j++) {
        if (abs(_satC[i * 3 + j]) > 0.999) continue;
        const j1 = (j + 1) % 3, j2 = (j + 2) % 3, bj = bm + j * 3;
        const lx = ay * rotM[bj + 2] - az * rotM[bj + 1], ly = az * rotM[bj] - ax * rotM[bj + 2], lz = ax * rotM[bj + 1] - ay * rotM[bj], len = hypot(lx, ly, lz);
        if (len < 1e-5) continue;
        const dist = dx * lx + dy * ly + dz * lz, pen = (sParam[a3 + i1] * _satA[i2 * 3 + j] + sParam[a3 + i2] * _satA[i1 * 3 + j] + sParam[b3 + j1] * _satA[i * 3 + j2] + sParam[b3 + j2] * _satA[i * 3 + j1] - abs(dist)) / len;
        if (pen <= 0) return;
        if (pen * 1.05 + 0.002 < faceP) chk(pen, lx, ly, lz, (dist < 0 ? -1 : 1) / len);
      }
    }
    let em = 0;
    const emitPts = (src, dst, sgn) => {
      const s3 = src * 3, d3 = dst * 3, dm = dst * 9, hx = sParam[d3], hy = sParam[d3 + 1], hz = sParam[d3 + 2];
      rotT(rotM, dm, nx * sgn, ny * sgn, nz * sgn, _v1);
      const sup = abs(_v1[0]) * hx + abs(_v1[1]) * hy + abs(_v1[2]) * hz;
      boxCorners(pos[s3], pos[s3 + 1], pos[s3 + 2], rotM, src * 9, sParam[s3], sParam[s3 + 1], sParam[s3 + 2]);
      for (let k = 0; k < 24; k += 3) {
        rotT(rotM, dm, _bc[k] - pos[d3], _bc[k + 1] - pos[d3 + 1], _bc[k + 2] - pos[d3 + 2], _v0);
        if (abs(_v0[0]) <= hx + 1e-3 && abs(_v0[1]) <= hy + 1e-3 && abs(_v0[2]) <= hz + 1e-3) {
          const pen = sup - (_v0[0] * _v1[0] + _v0[1] * _v1[1] + _v0[2] * _v1[2]);
          if (pen > 0) { addC(a, b, _bc[k], _bc[k + 1], _bc[k + 2], nx, ny, nz, min(pen, minP)); em++; }
        }
      }
    };
    emitPts(b, a, 1); emitPts(a, b, -1);
    if (!em) addC(a, b, (pos[a3] + pos[b3]) * 0.5, (pos[a3 + 1] + pos[b3 + 1]) * 0.5, (pos[a3 + 2] + pos[b3 + 2]) * 0.5, nx, ny, nz, minP);
  }

  let _triS = 0, _triD = 0, _triFg = false;
  function colBodyTri() {
    if (!triN()) return;
    const d = _triD, d3 = d * 3, dm = d * 9, st = stOf(d); let tnx = _TN[0], tny = _TN[1], tnz = _TN[2];
    if (st !== S_BOX) {
      loadSeg(d, 0); const r = sParam[d3];
      for (let k = 0; k <= (st === S_CAP ? 3 : 0); k += 3) {
        const sx = _S[k], sy = _S[k + 1], sz = _S[k + 2]; closestPtTri(sx, sy, sz);
        const dx = sx - _TO[0], dy = sy - _TO[1], dz = sz - _TO[2], dist = hypot(dx, dy, dz);
        if (dist < r) emitC(_triS, d, _triFg, _TO[0], _TO[1], _TO[2], dist > EPS ? dx / dist : tnx, dist > EPS ? dy / dist : tny, dist > EPS ? dz / dist : tnz, r - dist);
      }
    } else {
      const bpx = pos[d3], bpy = pos[d3 + 1], bpz = pos[d3 + 2], csd = (bpx - _T[0]) * tnx + (bpy - _T[1]) * tny + (bpz - _T[2]) * tnz;
      if (csd < 0) { tnx = -tnx; tny = -tny; tnz = -tnz; }
      rotT(rotM, dm, tnx, tny, tnz, _v0);
      const rP = abs(_v0[0]) * sParam[d3] + abs(_v0[1]) * sParam[d3 + 1] + abs(_v0[2]) * sParam[d3 + 2];
      if (abs(csd) >= rP) return;
      boxCorners(bpx, bpy, bpz, rotM, dm, sParam[d3], sParam[d3 + 1], sParam[d3 + 2]);
      for (let k = 0; k < 24; k += 3) {
        const sd = (_bc[k] - _T[0]) * tnx + (_bc[k + 1] - _T[1]) * tny + (_bc[k + 2] - _T[2]) * tnz;
        if (sd >= 0 || sd < -rP * 2) continue;
        const px = _bc[k] - tnx * sd, py = _bc[k + 1] - tny * sd, pz = _bc[k + 2] - tnz * sd; closestPtTri(px, py, pz);
        if (hypot(px - _TO[0], py - _TO[1], pz - _TO[2]) <= 0.01) emitC(_triS, d, _triFg, _TO[0], _TO[1], _TO[2], tnx, tny, tnz, -sd);
      }
    }
  }

  function walkBvh(tmSlot, mnX, mnY, mnZ, mxX, mxY, mxZ, cb) {
    const b = sData[tmSlot]; if (!b?.triCount) return;
    const t3 = tmSlot * 3, tm = tmSlot * 9, tx = pos[t3], ty = pos[t3 + 1], tz = pos[t3 + 2];
    rotT(rotM, tm, (mnX + mxX) * 0.5 - tx, (mnY + mxY) * 0.5 - ty, (mnZ + mxZ) * 0.5 - tz, _v0);
    const hx = (mxX - mnX) * 0.5, hy = (mxY - mnY) * 0.5, hz = (mxZ - mnZ) * 0.5;
    const lx = abs(rotM[tm]) * hx + abs(rotM[tm + 1]) * hy + abs(rotM[tm + 2]) * hz, ly = abs(rotM[tm + 3]) * hx + abs(rotM[tm + 4]) * hy + abs(rotM[tm + 5]) * hz, lz = abs(rotM[tm + 6]) * hx + abs(rotM[tm + 7]) * hy + abs(rotM[tm + 8]) * hz;
    const { positions: P, indices: I, bvhMin: mn, bvhMax: mx, bvhLeft: L, bvhRight: R, triOrder: ord } = b;
    let sp = 0; _stk[sp++] = 0;
    while (sp > 0) {
      const ni = _stk[--sp], no = ni * 3;
      if (mx[no] < _v0[0] - lx || mn[no] > _v0[0] + lx || mx[no + 1] < _v0[1] - ly || mn[no + 1] > _v0[1] + ly || mx[no + 2] < _v0[2] - lz || mn[no + 2] > _v0[2] + lz) continue;
      const l = L[ni];
      if (l < 0) for (let k = -l - 1, end = k + R[ni]; k < end; k++) {
        const ti = ord[k] * 3;
        for (let v = 0; v < 3; v++) { const vi = I[ti + v] * 3; rotW(rotM, tm, P[vi], P[vi + 1], P[vi + 2], _v1); _T[v * 3] = tx + _v1[0]; _T[v * 3 + 1] = ty + _v1[1]; _T[v * 3 + 2] = tz + _v1[2]; }
        cb(tmSlot);
      } else { _stk[sp++] = l; _stk[sp++] = R[ni]; }
    }
  }

  function colPair(a, b) {
    const sa = stOf(a), sb = stOf(b);
    if ((sa === S_SPH || sa === S_CAP) && (sb === S_SPH || sb === S_CAP)) {
      loadSeg(a, 0); loadSeg(b, 6); closestSegs();
      const dx = _SO[3] - _SO[0], dy = _SO[4] - _SO[1], dz = _SO[5] - _SO[2], rA = sParam[a * 3], rs = rA + sParam[b * 3], d = hypot(dx, dy, dz);
      if (d < rs) { const nx = d > EPS ? dx / d : 0, ny = d > EPS ? dy / d : 1, nz = d > EPS ? dz / d : 0, pen = rs - d, q = rA - pen * 0.5; addC(a, b, _SO[0] + nx * q, _SO[1] + ny * q, _SO[2] + nz * q, nx, ny, nz, pen); }
    } else if (sa === S_BOX && sb === S_BOX) colBoxBox(a, b);
    else if ((sa === S_SPH || sa === S_CAP) && sb === S_BOX || (sb === S_SPH || sb === S_CAP) && sa === S_BOX) {
      const c = sa === S_BOX ? b : a, bx = sa === S_BOX ? a : b, fg = sa === S_BOX, r = sParam[c * 3];
      loadSeg(c, 0); const h0 = colSphBoxPt(_S[0], _S[1], _S[2], r, bx, c, fg);
      if (stOf(c) === S_CAP && (!colSphBoxPt(_S[3], _S[4], _S[5], r, bx, c, fg) || !h0)) colSphBoxPt((_S[0] + _S[3]) * 0.5, (_S[1] + _S[4]) * 0.5, (_S[2] + _S[5]) * 0.5, r, bx, c, fg);
    } else if ((sa === S_HF && sb < S_HF) || (sb === S_HF && sa < S_HF)) {
      const h = sa === S_HF ? a : b, d = sa === S_HF ? b : a, fg = sb === S_HF, hf = sData[h], h3 = h * 3, d3 = d * 3, st = stOf(d);
      if (st !== S_BOX) {
        loadSeg(d, 0); const r = sParam[d3];
        for (let k = 0; k <= (st === S_CAP ? 3 : 0); k += 3) {
          const sx = _S[k], sy = _S[k + 1], sz = _S[k + 2];
          if (sampleHF(hf, pos[h3], pos[h3 + 1], pos[h3 + 2], sx, sz)) { const sd = (sy - _HF[0]) * _HF[2]; if (sd < r) { const pen = r - sd, q = r - pen * 0.5; emitC(h, d, fg, sx - _HF[1] * q, sy - _HF[2] * q, sz - _HF[3] * q, _HF[1], _HF[2], _HF[3], pen); } }
        }
      } else {
        boxCorners(pos[d3], pos[d3 + 1], pos[d3 + 2], rotM, d * 9, sParam[d3], sParam[d3 + 1], sParam[d3 + 2]);
        for (let k = 0; k < 24; k += 3) if (sampleHF(hf, pos[h3], pos[h3 + 1], pos[h3 + 2], _bc[k], _bc[k + 2]) && _bc[k + 1] < _HF[0]) emitC(h, d, fg, _bc[k], _HF[0], _bc[k + 2], _HF[1], _HF[2], _HF[3], (_HF[0] - _bc[k + 1]) * _HF[2]);
      }
    } else if ((sa === S_TRI && sb < S_HF) || (sb === S_TRI && sa < S_HF)) {
      _triS = sa === S_TRI ? a : b; _triD = sa === S_TRI ? b : a; _triFg = sb === S_TRI; const d6 = _triD * 6;
      walkBvh(_triS, aabb[d6], aabb[d6 + 1], aabb[d6 + 2], aabb[d6 + 3], aabb[d6 + 4], aabb[d6 + 5], colBodyTri);
    }
  }

  // --- Zero-GC Sequential Impulse Solver ---
  const angK = (i, r, ux, uy, uz) => {
    if (btOf(i) !== B_DYN) return 0;
    const cx = r[1] * uz - r[2] * uy, cy = r[2] * ux - r[0] * uz, cz = r[0] * uy - r[1] * ux;
    rotT(invIW, i * 9, cx, cy, cz, _v1); return cx * _v1[0] + cy * _v1[1] + cz * _v1[2];
  };
  const effM = (a, b, ux, uy, uz) => { const k = invM[a] + invM[b] + angK(a, _rA, ux, uy, uz) + angK(b, _rB, ux, uy, uz); return k > EPS ? 1 / k : 0; };
  const imp1 = (i, r, jx, jy, jz) => {
    if (btOf(i) !== B_DYN) return;
    const i3 = i * 3, im = invM[i];
    linVel[i3] += jx * im; linVel[i3 + 1] += jy * im; linVel[i3 + 2] += jz * im;
    rotT(invIW, i * 9, r[1] * jz - r[2] * jy, r[2] * jx - r[0] * jz, r[0] * jy - r[1] * jx, _v1);
    for (let k = 0; k < 3; k++) angVel[i3 + k] += _v1[k];
  };
  const appImp = (a, b, jx, jy, jz) => { imp1(a, _rA, -jx, -jy, -jz); imp1(b, _rB, jx, jy, jz); };
  const relV = (a, b) => {
    const a3 = a * 3, b3 = b * 3;
    _v0[0] = (linVel[b3] + angVel[b3 + 1] * _rB[2] - angVel[b3 + 2] * _rB[1]) - (linVel[a3] + angVel[a3 + 1] * _rA[2] - angVel[a3 + 2] * _rA[1]);
    _v0[1] = (linVel[b3 + 1] + angVel[b3 + 2] * _rB[0] - angVel[b3] * _rB[2]) - (linVel[a3 + 1] + angVel[a3 + 2] * _rA[0] - angVel[a3] * _rA[2]);
    _v0[2] = (linVel[b3 + 2] + angVel[b3] * _rB[1] - angVel[b3 + 1] * _rB[0]) - (linVel[a3 + 2] + angVel[a3] * _rA[1] - angVel[a3 + 1] * _rA[0]);
  };
  const loadR = (c, a, b) => { const c3 = c * 3, a3 = a * 3, b3 = b * 3; for (let k = 0; k < 3; k++) { _rA[k] = cP[c3 + k] - pos[a3 + k]; _rB[k] = cP[c3 + k] - pos[b3 + k]; } };

  function solveContacts(dt) {
    const invDt = 1 / dt;
    for (let c = 0; c < cCnt; c++) {
      const a = cA[c], b = cB[c], c3 = c * 3, c9 = c * 9; loadR(c, a, b);
      cS[c9 + 3] = effM(a, b, cN[c3], cN[c3 + 1], cN[c3 + 2]); cS[c9 + 4] = effM(a, b, cT1[c3], cT1[c3 + 1], cT1[c3 + 2]); cS[c9 + 5] = effM(a, b, cT2[c3], cT2[c3 + 1], cT2[c3 + 2]);
      relV(a, b); const vn = dotM(cN, c3, _v0[0], _v0[1], _v0[2]);
      if ((-vn > 0.1 || cS[c9] > slop * 2) && ((btOf(a) === B_DYN && !isAw(a)) || (btOf(b) === B_DYN && !isAw(b)))) { wake(a); wake(b); }
      cS[c9 + 2] = max(-vn > restT ? -max(mat[a * 5], mat[b * 5]) * vn : 0, baum * invDt * max(0, cS[c9] - slop));
    }
    for (let it = 0; it < solverIters; it++) for (let c = 0; c < cCnt; c++) {
      const a = cA[c], b = cB[c], c3 = c * 3, c9 = c * 9; loadR(c, a, b); relV(a, b);
      const nJn = max(0, cS[c9 + 6] + (-dotM(cN, c3, _v0[0], _v0[1], _v0[2]) + cS[c9 + 2]) * cS[c9 + 3]), dJn = nJn - cS[c9 + 6]; cS[c9 + 6] = nJn;
      if (dJn) appImp(a, b, cN[c3] * dJn, cN[c3 + 1] * dJn, cN[c3 + 2] * dJn);
      const mu = cS[c9 + 1];
      if (mu > 0 && nJn > 0) {
        relV(a, b);
        let j1 = cS[c9 + 7] - dotM(cT1, c3, _v0[0], _v0[1], _v0[2]) * cS[c9 + 4], j2 = cS[c9 + 8] - dotM(cT2, c3, _v0[0], _v0[1], _v0[2]) * cS[c9 + 5];
        const mf = mu * nJn, f2 = j1 * j1 + j2 * j2; if (f2 > mf * mf) { const s = mf / sqrt(f2); j1 *= s; j2 *= s; }
        const d1 = j1 - cS[c9 + 7], d2 = j2 - cS[c9 + 8]; cS[c9 + 7] = j1; cS[c9 + 8] = j2;
        if (d1 || d2) appImp(a, b, cT1[c3] * d1 + cT2[c3] * d2, cT1[c3 + 1] * d1 + cT2[c3 + 1] * d2, cT1[c3 + 2] * d1 + cT2[c3 + 2] * d2);
      }
    }
  }

  const boxHitsBody = (i, cx, cy, cz, rm, hx, hy, hz, ex, ey, ez) => {
    const o3 = i * 3, o6 = i * 6, st = stOf(i);
    if (aabb[o6 + 3] < cx - ex || aabb[o6] > cx + ex || aabb[o6 + 4] < cy - ey || aabb[o6 + 1] > cy + ey || aabb[o6 + 5] < cz - ez || aabb[o6 + 2] > cz + ez) return false;
    if (st === S_SPH) { if (rm) { rotT(rm, 0, pos[o3] - cx, pos[o3 + 1] - cy, pos[o3 + 2] - cz, _v1); return distPtBox(_v1[0], _v1[1], _v1[2], hx, hy, hz) <= sParam[o3]; } return distPtBox(pos[o3] - cx, pos[o3 + 1] - cy, pos[o3 + 2] - cz, hx, hy, hz) <= sParam[o3]; }
    return st === S_HF ? (sampleHF(sData[i], pos[o3], pos[o3 + 1], pos[o3 + 2], cx, cz) && cy - ey <= _HF[0]) : true;
  };

  // --- Fixed Step & Triggers ---
  const loop = makeFixedLoop(fixedDt, maxSubSteps, () => triggers.length > 0, (dt, events) => {
    for (let k = 0, n = slotLimit * 3; k < n; k++) prevPos[k] = pos[k];
    for (let k = 0, n = slotLimit * 4; k < n; k++) prevQuat[k] = quat[k];
    for (let i = 0; i < slotLimit; i++) {
      if (!isAct(i)) continue;
      const o3 = i * 3, o5 = i * 5, o6 = i * 6;
      if (btOf(i) === B_DYN && isAw(i)) {
        const im = invM[i], ld = max(0, 1 - mat[o5 + 2] * dt), ad = max(0, 1 - mat[o5 + 3] * dt);
        for (let k = 0; k < 3; k++) linVel[o3 + k] = (linVel[o3 + k] + (gravity[k] + ft[o6 + k] * im) * dt) * ld;
        if (ft[o6 + 3] || ft[o6 + 4] || ft[o6 + 5]) { rotT(invIW, i * 9, ft[o6 + 3], ft[o6 + 4], ft[o6 + 5], _v1); for (let k = 0; k < 3; k++) angVel[o3 + k] += _v1[k] * dt; }
        for (let k = 0; k < 3; k++) { angVel[o3 + k] *= ad; ft[o6 + k] = ft[o6 + 3 + k] = 0; }
      } else if (btOf(i) === B_KIN) { for (let k = 0; k < 3; k++) pos[o3 + k] += linVel[o3 + k] * dt; updateDerived(i); }
    }
    cCnt = 0;
    for (let i = 0; i < slotLimit; i++) {
      if (!isAct(i)) continue;
      const i6 = i * 6, btI = btOf(i), awI = isAw(i);
      for (let j = i + 1; j < slotLimit; j++) {
        if (!isAct(j)) continue;
        const btJ = btOf(j), j6 = j * 6;
        if ((btI !== B_DYN && btJ !== B_DYN) || (!awI && !isAw(j) && btI !== B_KIN && btJ !== B_KIN)) continue;
        if (((lm[i * 2 + 1] & lm[j * 2]) === 0) || ((lm[j * 2 + 1] & lm[i * 2]) === 0)) continue;
        if (aabb[i6 + 3] < aabb[j6] || aabb[i6] > aabb[j6 + 3] || aabb[i6 + 4] < aabb[j6 + 1] || aabb[i6 + 1] > aabb[j6 + 4] || aabb[i6 + 5] < aabb[j6 + 2] || aabb[i6 + 2] > aabb[j6 + 5]) continue;
        colPair(i, j);
      }
    }
    if (cCnt) solveContacts(dt);
    for (let i = 0; i < slotLimit; i++) {
      if (!isAct(i) || btOf(i) !== B_DYN || !isAw(i)) continue;
      const o3 = i * 3, o4 = i * 4, o5 = i * 5;
      for (let k = 0; k < 3; k++) pos[o3 + k] += linVel[o3 + k] * dt;
      const wx = angVel[o3] * 0.5 * dt, wy = angVel[o3 + 1] * 0.5 * dt, wz = angVel[o3 + 2] * 0.5 * dt;
      if (wx || wy || wz) {
        const qx = quat[o4], qy = quat[o4 + 1], qz = quat[o4 + 2], qw = quat[o4 + 3];
        quat[o4] += wx * qw + wy * qz - wz * qy; quat[o4 + 1] += wy * qw + wz * qx - wx * qz;
        quat[o4 + 2] += wz * qw + wx * qy - wy * qx; quat[o4 + 3] -= wx * qx + wy * qy + wz * qz;
        normQ(quat, o4);
      }
      updateDerived(i);
      if (fl[i] & 4) {
        if (linVel[o3] ** 2 + linVel[o3 + 1] ** 2 + linVel[o3 + 2] ** 2 < slpLin2 && angVel[o3] ** 2 + angVel[o3 + 1] ** 2 + angVel[o3 + 2] ** 2 < slpAng2) {
          if ((mat[o5 + 4] += dt) >= sleepTime) { fl[i] &= ~2; linVel.fill(0, o3, o3 + 3); angVel.fill(0, o3, o3 + 3); }
        } else mat[o5 + 4] = 0;
      }
    }
    for (const tr of triggers) {
      const tx = tr.pos[0], ty = tr.pos[1], tz = tr.pos[2];
      if (tr.shape === S_BOX) aabbExt(tr.rotMat, 0, tr.hx, tr.hy, tr.hz, _v0);
      for (let i = 0; i < slotLimit; i++) {
        if (!isAct(i) || (!tr.includeStatic && btOf(i) === B_STAT) || (tr.mask & lm[i * 2]) === 0) continue;
        const o6 = i * 6;
        const now = tr.shape === S_SPH
          ? (tx - clamp(tx, aabb[o6], aabb[o6 + 3])) ** 2 + (ty - clamp(ty, aabb[o6 + 1], aabb[o6 + 4])) ** 2 + (tz - clamp(tz, aabb[o6 + 2], aabb[o6 + 5])) ** 2 <= tr.radius ** 2
          : boxHitsBody(i, tx, ty, tz, tr.rotMat, tr.hx, tr.hy, tr.hz, _v0[0], _v0[1], _v0[2]);
        if (emitTrig(tr.id, bIds[i], now, tr.inside[i] === 1, loop.st.tick + 1, events, trigCbs)) tr.inside[i] = now ? 1 : 0;
      }
    }
  });

  // --- Unified Spatial Queries: raycast (r=0), sphereCast (L=0), capsule sweep (L>0) ---
  const ignored = (id, ig) => !ig ? false : typeof ig === 'string' ? id === ig : ig instanceof Set ? ig.has(id) : ig.includes(id);
  let _swSlot = -1, _swL = 0, _swR = 0, _swBody = 0, _dpMax = 0, _dpSlot = -1;
  const _dpV = new Float32Array(3), _dpP = new Float32Array(3);

  function distCapBody(px, py, pz) {
    const i = _swBody, o3 = i * 3, o9 = i * 9, st = stOf(i), bx = pos[o3], by = pos[o3 + 1], bz = pos[o3 + 2];
    if (st === S_SPH || st === S_CAP) {
      _S[0] = px; _S[1] = py; _S[2] = pz; _S[3] = px; _S[4] = py + _swL; _S[5] = pz; loadSeg(i, 6); closestSegs();
      const dx = _SO[0] - _SO[3], dy = _SO[1] - _SO[4], dz = _SO[2] - _SO[5], d = hypot(dx, dy, dz), sr = sParam[o3];
      const nx = d > EPS ? dx / d : 0, ny = d > EPS ? dy / d : 1, nz = d > EPS ? dz / d : 0;
      _CD[0] = d - sr; _CD[1] = _SO[3] + nx * sr; _CD[2] = _SO[4] + ny * sr; _CD[3] = _SO[5] + nz * sr; _CD[4] = nx; _CD[5] = ny; _CD[6] = nz;
    } else {
      const hx = sParam[o3], hy = sParam[o3 + 1], hz = sParam[o3 + 2];
      rotT(rotM, o9, px - bx, py - by, pz - bz, _v0);
      _CD[0] = minSeg((x, y, z) => distPtBox(x, y, z, hx, hy, hz), _v0[0], _v0[1], _v0[2], rotM[o9 + 1] * _swL, rotM[o9 + 4] * _swL, rotM[o9 + 7] * _swL);
      rotW(rotM, o9, _PB[0], _PB[1], _PB[2], _v2); rotW(rotM, o9, _PB[3], _PB[4], _PB[5], _v1);
      _CD[1] = bx + _v2[0]; _CD[2] = by + _v2[1]; _CD[3] = bz + _v2[2]; _CD[4] = _v1[0]; _CD[5] = _v1[1]; _CD[6] = _v1[2];
    }
  }

  function distCapTri(px, py, pz) {
    if (!triN()) { _CD[0] = Infinity; return; }
    const ev = (x, y, z) => { closestPtTri(x, y, z); const dx = x - _TO[0], dy = y - _TO[1], dz = z - _TO[2], d = hypot(dx, dy, dz); _CD[0] = d; _CD[1] = _TO[0]; _CD[2] = _TO[1]; _CD[3] = _TO[2]; _CD[4] = d > EPS ? dx / d : _TN[0]; _CD[5] = d > EPS ? dy / d : _TN[1]; _CD[6] = d > EPS ? dz / d : _TN[2]; return d; };
    const best = minSeg(ev, px, py, pz, 0, _swL, 0);
    if (_swL > 1e-6 && abs(_TN[1]) > 1e-7) {
      const ty = ((_T[0] - px) * _TN[0] + (_T[1] - py) * _TN[1] + (_T[2] - pz) * _TN[2]) / _TN[1];
      if (ty > 0 && ty < _swL) { _HT.set(_CD); if (ev(px, py + ty, pz) >= best) _CD.set(_HT); }
    }
  }
  const recSwp = (slot) => { if (_H[0] < _SW[0]) { _SW.set(_H); _swSlot = slot; } };
  const depTri = (slot) => { distCapTri(_dpP[0], _dpP[1], _dpP[2]); const pen = _swR - _CD[0]; if (pen > _dpMax) { _dpMax = pen; _dpSlot = slot; _dpV[0] = _CD[4] * pen; _dpV[1] = _CD[5] * pen; _dpV[2] = _CD[6] * pen; } };

  // Unified front-to-back BVH cast for raycast (local rayTri) AND sphere/capsule sweep (CA)
  function castBvh(i, ox, oy, oz, dx, dy, dz, L, r, maxT) {
    const b = sData[i]; if (!b?.triCount) return;
    const o3 = i * 3, o9 = i * 9, tx = pos[o3], ty = pos[o3 + 1], tz = pos[o3 + 2], isRay = r === 0 && L === 0, pd = r + L + 0.01;
    rotT(rotM, o9, ox - tx, oy - ty, oz - tz, _R); rotT(rotM, o9, dx, dy, dz, _v1);
    _R[3] = _v1[0]; _R[4] = _v1[1]; _R[5] = _v1[2]; setRayInv();
    const { positions: P, indices: I, bvhMin: mn, bvhMax: mx, bvhLeft: Lg, bvhRight: Rg, triOrder: ord } = b;
    const rb = (o, cm) => rayBox(mn[o] - pd, mn[o + 1] - pd, mn[o + 2] - pd, mx[o] + pd, mx[o + 1] + pd, mx[o + 2] + pd, cm);
    let bt = maxT, hit = false, sp = 0; if (rb(0, bt) >= 0) _stk[sp++] = 0;
    while (sp > 0) {
      const ni = _stk[--sp], l = Lg[ni];
      if (l < 0) for (let k = -l - 1, e = k + Rg[ni]; k < e; k++) {
        const ti = ord[k] * 3;
        if (isRay) {
          for (let v = 0; v < 3; v++) { const vi = I[ti + v] * 3; _T[v * 3] = P[vi]; _T[v * 3 + 1] = P[vi + 1]; _T[v * 3 + 2] = P[vi + 2]; }
          if (rayTri(bt) && _H[0] < bt) { bt = _H[0]; _HT.set(_H); hit = true; }
        } else {
          for (let v = 0; v < 3; v++) { const vi = I[ti + v] * 3; rotW(rotM, o9, P[vi], P[vi + 1], P[vi + 2], _v2); _T[v * 3] = tx + _v2[0]; _T[v * 3 + 1] = ty + _v2[1]; _T[v * 3 + 2] = tz + _v2[2]; }
          const r0 = _R[0], r1 = _R[1], r2 = _R[2], r3 = _R[3], r4 = _R[4], r5 = _R[5];
          _R[0] = ox; _R[1] = oy; _R[2] = oz; _R[3] = dx; _R[4] = dy; _R[5] = dz;
          if (caSweep(r, min(bt, _SW[0]), distCapTri)) { recSwp(i); bt = _SW[0]; }
          _R[0] = r0; _R[1] = r1; _R[2] = r2; _R[3] = r3; _R[4] = r4; _R[5] = r5;
        }
      } else {
        const rn = Rg[ni], tL = rb(l * 3, bt), tR = rb(rn * 3, bt);
        if (tL >= 0 && tR >= 0) { _stk[sp++] = tL < tR ? rn : l; _stk[sp++] = tL < tR ? l : rn; }
        else if (tL >= 0) _stk[sp++] = l; else if (tR >= 0) _stk[sp++] = rn;
      }
    }
    if (isRay && hit) {
      rotW(rotM, o9, _HT[4], _HT[5], _HT[6], _v2);
      _H[0] = bt; _H[1] = ox + dx * bt; _H[2] = oy + dy * bt; _H[3] = oz + dz * bt; _H[4] = _v2[0]; _H[5] = _v2[1]; _H[6] = _v2[2];
      recSwp(i);
    }
  }

  function sweepCap(ox, oy, oz, L, r, dx, dy, dz, maxT, qM, ig) {
    _SW[0] = maxT + 1; _swSlot = -1; _swL = L; _swR = r;
    const pad = r + 0.01;
    for (let i = 0; i < slotLimit; i++) {
      if (!isAct(i) || (lm[i * 2] & qM) === 0 || ignored(bIds[i], ig)) continue;
      const o3 = i * 3, o6 = i * 6, st = stOf(i), cm = min(maxT, _SW[0]);
      _R[0] = ox; _R[1] = oy; _R[2] = oz; _R[3] = dx; _R[4] = dy; _R[5] = dz; setRayInv();
      const t0 = rayBox(aabb[o6] - pad, aabb[o6 + 1] - L - pad, aabb[o6 + 2] - pad, aabb[o6 + 3] + pad, aabb[o6 + 4] + pad, aabb[o6 + 5] + pad, cm);
      if (t0 < 0) continue;
      if (st < S_HF) { _swBody = i; if (caSweep(r, cm, distCapBody)) recSwp(i); }
      else if (st === S_HF) { if (marchHF(sData[i], pos[o3], pos[o3 + 1], pos[o3 + 2], r, r === 0 ? t0 : 0, cm)) recSwp(i); }
      else castBvh(i, ox, oy, oz, dx, dy, dz, L, r, cm);
    }
    return _swSlot >= 0;
  }

  function castQuery(origin, dir, r, maxDist = 1000, q = {}) {
    const dl = hypot(dir[0], dir[1], dir[2]);
    if (dl < EPS || !sweepCap(origin[0], origin[1], origin[2], 0, r, dir[0] / dl, dir[1] / dl, dir[2] / dl, maxDist, (q.mask ?? 0xffffffff) >>> 0, q.ignore ?? null)) return NO_HIT();
    return { hit: true, bodyId: bIds[_swSlot], distance: _SW[0], point: [_SW[1], _SW[2], _SW[3]], normal: [_SW[4], _SW[5], _SW[6]] };
  }

  function depenCap(p, r, L, qM, ig, hits) {
    _swL = L; _swR = r;
    for (let pass = 0; pass < 3; pass++) {
      _dpMax = 0; _dpSlot = -1; const ox = p[0], oy = p[1] + r, oz = p[2]; _dpP[0] = ox; _dpP[1] = oy; _dpP[2] = oz;
      for (let i = 0; i < slotLimit; i++) {
        if (!isAct(i) || (lm[i * 2] & qM) === 0 || ignored(bIds[i], ig)) continue;
        const o3 = i * 3, o6 = i * 6, st = stOf(i);
        if (aabb[o6 + 3] < ox - r || aabb[o6] > ox + r || aabb[o6 + 4] < p[1] || aabb[o6 + 1] > p[1] + L + 2 * r || aabb[o6 + 5] < oz - r || aabb[o6 + 2] > oz + r) continue;
        let pen = 0, nx = 0, ny = 1, nz = 0;
        if (st < S_HF) { _swBody = i; distCapBody(ox, oy, oz); pen = r - _CD[0]; nx = _CD[4]; ny = _CD[5]; nz = _CD[6]; }
        else if (st === S_HF && sampleHF(sData[i], pos[o3], pos[o3 + 1], pos[o3 + 2], ox, oz)) { pen = r - (oy - _HF[0]) * _HF[2]; nx = _HF[1]; ny = _HF[2]; nz = _HF[3]; }
        else if (st === S_TRI) walkBvh(i, ox - r, p[1], oz - r, ox + r, p[1] + L + 2 * r, oz + r, depTri);
        if (pen > _dpMax) { _dpMax = pen; _dpSlot = i; _dpV[0] = nx * pen; _dpV[1] = ny * pen; _dpV[2] = nz * pen; }
      }
      if (_dpMax <= 1e-5) break;
      p[0] += _dpV[0]; p[1] += _dpV[1]; p[2] += _dpV[2]; if (_dpSlot >= 0) hits?.add(bIds[_dpSlot]);
    }
  }

  // --- API, Scene Sync & Snapshots ---
  const snapF = () => [['pos', pos, 3], ['prevPos', prevPos, 3], ['quat', quat, 4], ['prevQuat', prevQuat, 4], ['linVel', linVel, 3], ['angVel', angVel, 3], ['ft', ft, 6]];
  const setV = (id, a, v) => { const i = slotOf(id); if (i >= 0) { wN(a, i * 3, v, 3); wake(i); } };
  const addDyn = (id, v, pt, isImp) => {
    const i = slotOf(id); if (i < 0 || btOf(i) !== B_DYN) return;
    const o3 = i * 3, o6 = i * 6, k0 = isImp ? invM[i] : 1, dst = isImp ? linVel : ft, off = isImp ? o3 : o6;
    for (let k = 0; k < 3; k++) dst[off + k] += v[k] * k0;
    if (pt) {
      const rx = pt[0] - pos[o3], ry = pt[1] - pos[o3 + 1], rz = pt[2] - pos[o3 + 2], tx = ry * v[2] - rz * v[1], ty = rz * v[0] - rx * v[2], tz = rx * v[1] - ry * v[0];
      if (isImp) { rotT(invIW, i * 9, tx, ty, tz, _v1); for (let k = 0; k < 3; k++) angVel[o3 + k] += _v1[k]; }
      else { ft[o6 + 3] += tx; ft[o6 + 4] += ty; ft[o6 + 5] += tz; }
    }
    wake(i);
  };

  function getBodyTransform(id, alpha = 1, out = null) {
    const i = slotOf(id); if (i < 0) return null;
    const t = clamp(alpha, 0, 1), o3 = i * 3, o4 = i * 4, p = out?.pos ?? [0, 0, 0], q = out?.quat ?? [0, 0, 0, 1];
    for (let k = 0; k < 3; k++) p[k] = prevPos[o3 + k] + (pos[o3 + k] - prevPos[o3 + k]) * t;
    nlerpQ(prevQuat, o4, quat, o4, t, q);
    return out ? ((out.pos = p), (out.quat = q), out) : { pos: p, quat: q };
  }

  return {
    get tick() { return loop.st.tick; }, get bodyCount() { return activeCount; },
    get soa() { return { flags: fl, pos, prevPos, quat, prevQuat, linVel, angVel, invMass: invM, aabb, props: mat }; },
    fixedDt, gravity, addBody,
    removeBody(id) { const i = slotOf(id); if (i < 0) return false; fl[i] = 0; activeCount--; idMap.delete(bIds[i]); bIds[i] = oIds[i] = sData[i] = null; for (const tr of triggers) tr.inside[i] = 0; free.push(i); return true; },
    hasBody: (id) => slotOf(id) >= 0, getBodyTransform,
    getBodyState(id) {
      const i = slotOf(id); if (i < 0) return null;
      const o3 = i * 3, o4 = i * 4, o5 = i * 5;
      return { id: bIds[i], objectId: oIds[i], type: B_NAMES[btOf(i)], shape: S_NAMES[stOf(i)], pos: rN(pos, o3, 3), quat: rN(quat, o4, 4), linVel: rN(linVel, o3, 3), angVel: rN(angVel, o3, 3), awake: !!isAw(i), mass: invM[i] ? 1 / invM[i] : 0, friction: mat[o5 + 1], restitution: mat[o5] };
    },
    setBodyPosition(id, p, q, o) {
      const i = slotOf(id); if (i < 0) return;
      const o3 = i * 3, o4 = i * 4, tp = o?.teleport ?? (btOf(i) !== B_KIN);
      wN(pos, o3, p, 3); if (tp) wN(prevPos, o3, p, 3);
      if (q) { const nq = parseQ(q); wN(quat, o4, nq, 4); if (tp) wN(prevQuat, o4, nq, 4); }
      wake(i); updateDerived(i);
    },
    setLinearVelocity: (id, v) => setV(id, linVel, v), setAngularVelocity: (id, v) => setV(id, angVel, v),
    applyImpulse: (id, j, pt) => addDyn(id, j, pt, true), applyForce: (id, f, pt) => addDyn(id, f, pt, false),
    wakeBody(id) { const i = slotOf(id); if (i >= 0) wake(i); },
    sleepBody(id) { const i = slotOf(id); if (i >= 0 && btOf(i) === B_DYN) { fl[i] &= ~2; mat[i * 5 + 4] = sleepTime; linVel.fill(0, i * 3, i * 3 + 3); angVel.fill(0, i * 3, i * 3 + 3); } },
    isSleeping: (id) => { const i = slotOf(id); return i >= 0 && !isAw(i); },
    addTrigger(d = {}) {
      const id = d.id != null ? String(d.id) : `trigger_${nextTrig++}`; if (trigMap.has(id)) throw new Error('Duplicate trigger');
      const q = new Float32Array(parseQ(d)), m = new Float32Array(9), he = parseHE(d); qToM3(q, 0, m, 0);
      const tr = { id, shape: d.shape === 'sphere' ? S_SPH : S_BOX, pos: new Float32Array(d.pos ?? d.position ?? Z3), quat: q, rotMat: m, hx: he[0], hy: he[1], hz: he[2], radius: d.radius ?? 0.5, mask: (d.mask ?? 0xffffffff) >>> 0, includeStatic: d.includeStatic === true, inside: new Uint8Array(cap) };
      triggers.push(tr); trigMap.set(id, tr); return id;
    },
    removeTrigger(id) { const tr = trigMap.get(id); if (!tr) return false; trigMap.delete(id); triggers.splice(triggers.indexOf(tr), 1); return true; },
    setTriggerPosition(id, p, q) { const tr = trigMap.get(id); if (!tr) return; wN(tr.pos, 0, p, 3); if (q) { wN(tr.quat, 0, parseQ(q), 4); qToM3(tr.quat, 0, tr.rotMat, 0); } },
    onTrigger(cb) { trigCbs.push(cb); return () => { const k = trigCbs.indexOf(cb); if (k >= 0) trigCbs.splice(k, 1); }; },
    step: loop.step,
    raycast: (o, d, m = 1000, q) => castQuery(o, d, 0, m, q),
    sphereCast: (o, d, r, m = 1000, q) => castQuery(o, d, max(1e-4, r), m, q),
    overlapBox(c, he, q = {}) {
      const qM = (q.mask ?? 0xffffffff) >>> 0, ig = q.ignore ?? null, out = [];
      for (let i = 0; i < slotLimit; i++) if (isAct(i) && (lm[i * 2] & qM) !== 0 && !ignored(bIds[i], ig) && boxHitsBody(i, c[0], c[1], c[2], null, he[0], he[1], he[2], he[0], he[1], he[2])) out.push(bIds[i]);
      return out;
    },
    syncToScene(scene, alpha = 1) {
      const m = sceneMap(scene); if (!m) return 0; let n = 0;
      for (let i = 0; i < slotLimit; i++) if (isAct(i)) { const o = m.get(oIds[i]) ?? m.get(bIds[i]); if (o) { getBodyTransform(bIds[i], alpha, _tr); syncObj(o, _tr.pos, _tr.quat); n++; } }
      return n;
    },
    snapshot() {
      const bodies = [], trigSnap = [], fs = snapF();
      for (let i = 0; i < slotLimit; i++) if (isAct(i)) {
        const b = { id: bIds[i], awake: isAw(i) ? 1 : 0, sleepTimer: mat[i * 5 + 4] };
        for (const [k, a, s] of fs) b[k] = rN(a, i * s, s);
        bodies.push(b);
      }
      for (const tr of triggers) { const inside = []; for (let i = 0; i < slotLimit; i++) if (isAct(i) && tr.inside[i]) inside.push(bIds[i]); trigSnap.push({ id: tr.id, pos: rN(tr.pos, 0, 3), quat: rN(tr.quat, 0, 4), inside }); }
      return { schema: SIM_SCHEMA, tick: loop.st.tick, accumulator: loop.st.accum, gravity: rN(gravity, 0, 3), bodies, triggers: trigSnap, controllers: ctrls.map((c) => c.snapshot()) };
    },
    restore(s) {
      if (s?.schema !== SIM_SCHEMA) throw new Error('Invalid schema');
      loop.st.tick = s.tick | 0; loop.st.accum = Number(s.accumulator) || 0; loop.st.alpha = clamp(loop.st.accum / fixedDt, 0, 1);
      if (s.gravity) wN(gravity, 0, s.gravity, 3);
      const fs = snapF();
      for (const sb of s.bodies) {
        const i = idMap.get(sb.id); if (i === undefined || !isAct(i)) continue;
        for (const [k, a, n] of fs) if (sb[k]) wN(a, i * n, sb[k], n);
        fl[i] = sb.awake ? (fl[i] | 2) : (fl[i] & ~2); mat[i * 5 + 4] = sb.sleepTimer; updateDerived(i);
      }
      if (s.triggers) for (const st of s.triggers) {
        const tr = trigMap.get(st.id); if (!tr) continue;
        wN(tr.pos, 0, st.pos, 3); wN(tr.quat, 0, st.quat, 4); qToM3(tr.quat, 0, tr.rotMat, 0); tr.inside.fill(0);
        for (const bid of st.inside) { const k = idMap.get(bid); if (k !== undefined && isAct(k)) tr.inside[k] = 1; }
      }
      if (s.controllers) s.controllers.forEach((sc, k) => (ctrls.find((c) => c.id === sc.id) ?? ctrls[k])?.restore(sc));
    },
    dispose() { fl.fill(0); idMap.clear(); trigMap.clear(); free.length = triggers.length = trigCbs.length = ctrls.length = 0; slotLimit = activeCount = 0; },
    _sweepCap: sweepCap, _depenCap: depenCap, _swpRes: () => ({ dist: _SW[0], bodyId: bIds[_swSlot], nx: _SW[4], ny: _SW[5], nz: _SW[6] }),
    _regCtrl: (c) => ctrls.push(c) - 1,
  };
}

// ============================================================================
// 2. First-Class Swept Capsule Character Controller
// ============================================================================

export function createCharacterController(world, opts = {}) {
  const { radius: r0 = 0.35, height: h0 = 1.8, maxSlopeDeg = 46, stepHeight: sH0 = 0.42, gravity: gravY = -22, jumpSpeed: jumpSpd = 7.8, coyoteTime: coyote = 0.12, skinWidth: skin = 0.005, mask = 0xffffffff, ignore: ig = null, syncBody: syncId = null } = opts;
  const radius = max(0.05, r0), height = max(radius * 2 + 0.01, h0), segLen = max(0, height - 2 * radius);
  const minNy = cos(maxSlopeDeg * Math.PI / 180), stepH = max(0, sH0), snapD = opts.snapDistance ?? max(stepH, 0.35), qM = mask >>> 0;

  const p = new Float32Array(opts.position ?? opts.pos ?? Z3), v = new Float32Array(3), gn = new Float32Array([0, 1, 0]), rem = new Float32Array(3);
  let grounded = false, onSlope = false, coyoteT = 0;

  const sweep = (fx, fy, fz, mx, my, mz, hits) => {
    const d = hypot(mx, my, mz);
    if (d < 1e-7 || !world._sweepCap(fx, fy + radius, fz, segLen, radius, mx / d, my / d, mz / d, d, qM, ig)) return null;
    const h = world._swpRes(); if (hits && h.bodyId) hits.add(h.bodyId); return h;
  };
  const setG = (nx, ny, nz, g = true) => { grounded = g; onSlope = ny < 0.999; gn[0] = nx; gn[1] = ny; gn[2] = nz; };
  const clip3 = (a, nx, ny, nz) => { const d = a[0] * nx + a[1] * ny + a[2] * nz; if (d < 0) { a[0] -= nx * d; a[1] -= ny * d; a[2] -= nz * d; } };
  const mkRes = (steppedUp = false, hits = []) => ({ position: [...p], velocity: [...v], grounded, onSlope, groundNormal: [...gn], steppedUp, hitBodies: hits });

  function tryStep(fx, fy, fz, dx, dz, hits) {
    if (stepH <= 1e-4) return null;
    const up = sweep(fx, fy, fz, 0, stepH, 0), upD = up ? max(0, up.dist - skin) : stepH; if (upD <= 0.02) return null;
    const liftY = fy + upD, fl = hypot(dx, dz), fwd = sweep(fx, liftY, fz, dx, 0, dz), fwdD = fwd ? max(0, fwd.dist - skin) : fl; if (fwdD < 1e-4) return null;
    const ux = dx / fl, uz = dz / fl, nx = fx + ux * fwdD, nz = fz + uz * fwdD, dn = sweep(nx, liftY, nz, 0, -(upD + 0.02), 0); if (!dn) return null;
    const landY = liftY - max(0, dn.dist - skin), climb = landY - fy; if (climb <= 1e-4 || climb > stepH + 0.01) return null;
    let wnx = dn.nx, wny = dn.ny, wnz = dn.nz, ok = dn.ny >= minNy;
    if (!ok && dn.ny > 0.05) {
      const lip = world.raycast([nx + ux * (radius + 0.02), liftY + 0.02, nz + uz * (radius + 0.02)], [0, -1, 0], upD + 0.04, { mask: qM, ignore: ig });
      if (lip.hit && lip.normal[1] >= minNy && lip.point[1] - fy <= stepH + 0.01) { ok = true; [wnx, wny, wnz] = lip.normal; }
    }
    if (!ok) return null;
    if (dn.bodyId) hits.add(dn.bodyId);
    return { x: nx, y: landY, z: nz, fwdD, nx: wnx, ny: wny, nz: wnz };
  }

  function move(wish, dt, mOpts = {}) {
    if (dt <= 0) return mkRes();
    const hits = new Set(), wasG = grounded; let steppedUp = false, jumped = false;
    coyoteT = grounded ? coyote : max(0, coyoteT - dt);
    if (mOpts.jump && (grounded || coyoteT > 0)) { v[1] = jumpSpd; grounded = onSlope = false; coyoteT = 0; jumped = true; }
    v[0] = wish[0] || 0; v[2] = wish[2] || 0;
    v[1] = gravY === 0 ? (wish[1] || 0) : max(-50, (grounded && !jumped && v[1] < 0 ? 0 : v[1]) + gravY * dt);
    world._depenCap(p, radius, segLen, qM, ig, hits);

    rem[0] = v[0] * dt; rem[1] = 0; rem[2] = v[2] * dt; let pCnt = 0;
    for (let it = 0; it < 4; it++) {
      const sl = hypot(rem[0], rem[1], rem[2]); if (sl <= 1e-6) break;
      const h = sweep(p[0], p[1], p[2], rem[0], rem[1], rem[2], hits);
      if (!h) { for (let k = 0; k < 3; k++) p[k] += rem[k]; break; }
      if (it === 0 && h.ny < minNy && (wasG || coyoteT > 0) && !jumped) {
        const st = tryStep(p[0], p[1], p[2], rem[0], rem[2], hits);
        if (st && st.fwdD > h.dist + 1e-4) { p[0] = st.x; p[1] = st.y; p[2] = st.z; setG(st.nx, st.ny, st.nz); steppedUp = true; break; }
      }
      const f = max(0, h.dist - skin) / sl, left = 1 - f;
      for (let k = 0; k < 3; k++) { p[k] += rem[k] * f; rem[k] *= left; }
      let pnx = h.nx, pny = h.ny, pnz = h.nz;
      if (pnx * pnx + pnz * pnz > 1e-6 && pny < minNy && wasG && !jumped) { const hl = hypot(pnx, pnz); pnx /= hl; pny = 0; pnz /= hl; }
      _pl[pCnt * 3] = pnx; _pl[pCnt * 3 + 1] = pny; _pl[pCnt * 3 + 2] = pnz; pCnt++;
      if (pCnt === 1) clip3(rem, pnx, pny, pnz);
      else if (pCnt === 2) {
        const cx = _pl[1] * _pl[5] - _pl[2] * _pl[4], cy = _pl[2] * _pl[3] - _pl[0] * _pl[5], cz = _pl[0] * _pl[4] - _pl[1] * _pl[3], c2 = cx * cx + cy * cy + cz * cz;
        if (c2 > 1e-6) { const k = (rem[0] * cx + rem[1] * cy + rem[2] * cz) / c2; rem[0] = cx * k; rem[1] = cy * k; rem[2] = cz * k; } else clip3(rem, pnx, pny, pnz);
      } else break;
    }

    const dy = v[1] * dt;
    if (abs(dy) > 1e-7) {
      const vh = sweep(p[0], p[1], p[2], 0, dy, 0, hits);
      if (vh) {
        p[1] += dy >= 0 ? max(0, vh.dist - skin) : -max(0, vh.dist - skin);
        if (dy < 0) { if (vh.ny >= minNy) { setG(vh.nx, vh.ny, vh.nz); v[1] = 0; } else { setG(vh.nx, vh.ny, vh.nz, false); clip3(v, vh.nx, vh.ny, vh.nz); } }
        else v[1] = 0;
      } else { p[1] += dy; if (!steppedUp) grounded = onSlope = false; }
    }
    if (wasG && !grounded && !jumped && v[1] <= 0 && snapD > 0) {
      const sh = sweep(p[0], p[1], p[2], 0, -snapD, 0, hits);
      if (sh && sh.ny >= minNy) { p[1] -= max(0, sh.dist - skin); setG(sh.nx, sh.ny, sh.nz); v[1] = 0; }
    }
    if (!grounded && !onSlope) { gn[0] = 0; gn[1] = 1; gn[2] = 0; }
    if (grounded) coyoteT = coyote;
    if (syncId && world.hasBody(syncId)) world.setBodyPosition(syncId, [p[0], p[1] + height * 0.5, p[2]]);
    return mkRes(steppedUp, [...hits]);
  }

  const ctrl = {
    id: opts.id ?? null, radius, height,
    get position() { return [...p]; }, get velocity() { return [...v]; }, get grounded() { return grounded; },
    get onSlope() { return onSlope; }, get groundNormal() { return [...gn]; }, get coyoteTimer() { return coyoteT; },
    move, teleport(np) { p.set(np); v.fill(0); }, setVelocity(nv) { v.set(nv); },
    snapshot: () => ({ schema: SIM_SCHEMA, id: ctrl.id, position: [...p], velocity: [...v], grounded, onSlope, groundNormal: [...gn], coyoteTimer: coyoteT }),
    restore(s) { if (!s) return; p.set(s.position); v.set(s.velocity); gn.set(s.groundNormal); grounded = !!s.grounded; onSlope = !!s.onSlope; coyoteT = Number(s.coyoteTimer) || 0; },
  };
  const idx = world._regCtrl?.(ctrl) ?? 0; if (!ctrl.id) ctrl.id = `character_${idx}`;
  return ctrl;
}

// ============================================================================
// 3. Optional Drop-In Rapier3D Adapter (@dimforge/rapier3d-compat)
// ============================================================================

export function createRapierAdapter(RAPIER, opts = {}) {
  if (!RAPIER?.World) throw new Error('RAPIER required');
  const { fixedDt = 1 / 60, maxSubSteps = 4 } = opts, IDQ = { x: 0, y: 0, z: 0, w: 1 };
  const v3 = (a) => ({ x: a[0] || 0, y: a[1] || 0, z: a[2] || 0 }), q4 = (q) => ({ x: q[0], y: q[1], z: q[2], w: q[3] }), key = (id) => (typeof id === 'string' ? id : id?.id);
  let rW = new RAPIER.World(v3(opts.gravity ?? [0, -9.81, 0]));
  if ('timestep' in rW) rW.timestep = fixedDt;
  const bodies = new Map(), colId = new Map(), trigs = new Map(), cbs = [], rbOf = (id) => bodies.get(key(id))?.rb;
  let nB = 0, nT = 0;

  function mk(d, sensor) {
    const sp = typeof d.shape === 'object' && d.shape ? d.shape : d, sh = typeof d.shape === 'string' ? d.shape : (sp.type ?? 'box'), C = RAPIER.ColliderDesc, D = RAPIER.RigidBodyDesc;
    const tp = sensor ? 'static' : (d.type ?? (sh === 'heightfield' || sh === 'trimesh' ? 'static' : 'dynamic'));
    const rbd = tp === 'static' || d.mass === 0 ? D.fixed() : tp === 'kinematic' ? D.kinematicPositionBased() : D.dynamic();
    const p = d.pos ?? d.position ?? Z3, q = parseQ(d);
    rbd.setTranslation?.(p[0] || 0, p[1] || 0, p[2] || 0); rbd.setRotation?.(q4(q));
    d.linearDamping != null && rbd.setLinearDamping?.(d.linearDamping); d.angularDamping != null && rbd.setAngularDamping?.(d.angularDamping); d.canSleep === false && rbd.setCanSleep?.(false);
    const cd = sh === 'sphere' ? C.ball(sp.radius ?? 0.5)
      : sh === 'box' ? C.cuboid(...parseHE(sp))
      : sh === 'capsule' ? ((c) => C.capsule(c[1], c[0]))(parseCap(sp))
      : sh === 'trimesh' ? ((m) => C.trimesh(new Float32Array(m.positions), new Uint32Array(m.indices)))(sp.mesh ?? sp)
      : ((hf) => { const cm = new Float32Array(hf.cols * hf.rows); for (let z = 0; z < hf.rows; z++) for (let x = 0; x < hf.cols; x++) cm[x * hf.rows + z] = hf.heights[z * hf.cols + x]; return C.heightfield(hf.rows - 1, hf.cols - 1, cm, { x: hf.sizeX, y: 1, z: hf.sizeZ }); })(parseHF(sp));
    d.restitution != null && cd.setRestitution?.(d.restitution); d.friction != null && cd.setFriction?.(d.friction); d.mass > 0 && cd.setMass?.(d.mass); sensor && cd.setSensor?.(true);
    const rb = rW.createRigidBody(rbd), col = rW.createCollider(cd, rb);
    if (!sensor) { (d.linVel ?? d.velocity) && rb.setLinvel?.(v3(d.linVel ?? d.velocity), true); d.angVel && rb.setAngvel?.(v3(d.angVel), true); }
    return { rb, col, pP: new Float32Array(p), pQ: new Float32Array(q) };
  }

  function getBodyTransform(id, alpha = 1, out = null) {
    const r = bodies.get(key(id)); if (!r) return null;
    const t = clamp(alpha, 0, 1), cp = r.rb.translation(), cq = r.rb.rotation(), po = out?.pos ?? [0, 0, 0], qo = out?.quat ?? [0, 0, 0, 1];
    _qT[0] = cq.x; _qT[1] = cq.y; _qT[2] = cq.z; _qT[3] = cq.w;
    po[0] = r.pP[0] + (cp.x - r.pP[0]) * t; po[1] = r.pP[1] + (cp.y - r.pP[1]) * t; po[2] = r.pP[2] + (cp.z - r.pP[2]) * t;
    nlerpQ(r.pQ, 0, _qT, 0, t, qo); return out ? ((out.pos = po), (out.quat = qo), out) : { pos: po, quat: qo };
  }

  function cast(o, d, maxD, r) {
    const l = hypot(d[0], d[1], d[2]); if (l < EPS) return NO_HIT();
    const dx = d[0] / l, dy = d[1] / l, dz = d[2] / l, dv = { x: dx, y: dy, z: dz };
    const res = r > 0 ? rW.castShape?.(v3(o), IDQ, dv, new RAPIER.Ball(r), 0, maxD, true) : rW.castRayAndGetNormal(new RAPIER.Ray(v3(o), dv), maxD, true);
    if (!res) return NO_HIT();
    const t = res.timeOfImpact ?? res.toi ?? res.time_of_impact, n = res.normal1 ?? res.normal ?? { x: 0, y: 1, z: 0 }, w = res.witness1;
    return { hit: true, bodyId: colId.get(res.collider?.handle) ?? null, distance: t, point: w ? [w.x, w.y, w.z] : [o[0] + dx * t, o[1] + dy * t, o[2] + dz * t], normal: [n.x, n.y, n.z] };
  }

  const at = (id, m, v, pt) => { const rb = rbOf(id); if (rb) pt ? rb[m + 'AtPoint']?.(v3(v), v3(pt), true) : rb[m]?.(v3(v), true); };
  const loop = makeFixedLoop(fixedDt, maxSubSteps, () => trigs.size > 0, (_, events) => {
    for (const r of bodies.values()) { const p = r.rb.translation(), q = r.rb.rotation(); r.pP[0] = p.x; r.pP[1] = p.y; r.pP[2] = p.z; r.pQ[0] = q.x; r.pQ[1] = q.y; r.pQ[2] = q.z; r.pQ[3] = q.w; }
    rW.step();
    if (trigs.size && rW.intersectionPair) for (const tr of trigs.values()) for (const r of bodies.values()) {
      const now = !!rW.intersectionPair(tr.col, r.col);
      if (emitTrig(tr.id, r.id, now, tr.inside.has(r.id), loop.st.tick + 1, events, cbs)) now ? tr.inside.add(r.id) : tr.inside.delete(r.id);
    }
  });

  return {
    get tick() { return loop.st.tick; }, get bodyCount() { return bodies.size; }, get rawWorld() { return rW; }, fixedDt,
    addBody(d = {}) { const id = d.id != null ? String(d.id) : `body_${nB++}`, e = mk(d, false); bodies.set(id, { id, objectId: d.objectId != null ? String(d.objectId) : id, ...e }); if (e.col?.handle != null) colId.set(e.col.handle, id); return id; },
    removeBody(id) { const r = bodies.get(key(id)); if (!r) return false; colId.delete(r.col?.handle); rW.removeRigidBody(r.rb); return bodies.delete(r.id); },
    hasBody: (id) => bodies.has(key(id)), getBodyTransform,
    setBodyPosition(id, p, q) { const rb = rbOf(id); if (!rb) return; rb.setTranslation(v3(p), true); if (q) rb.setRotation(q4(parseQ(q)), true); },
    setLinearVelocity: (id, v) => rbOf(id)?.setLinvel?.(v3(v), true), setAngularVelocity: (id, v) => rbOf(id)?.setAngvel?.(v3(v), true),
    applyImpulse: (id, j, pt) => at(id, 'applyImpulse', j, pt), applyForce: (id, f, pt) => at(id, 'addForce', f, pt),
    wakeBody: (id) => rbOf(id)?.wakeUp?.(), sleepBody: (id) => rbOf(id)?.sleep?.(), isSleeping: (id) => Boolean(rbOf(id)?.isSleeping?.()),
    addTrigger(d = {}) { const id = d.id != null ? String(d.id) : `trigger_${nT++}`; trigs.set(id, { id, ...mk(d, true), inside: new Set() }); return id; },
    removeTrigger(id) { const tr = trigs.get(id); if (!tr) return false; rW.removeRigidBody(tr.rb); return trigs.delete(id); },
    onTrigger(cb) { cbs.push(cb); return () => { const k = cbs.indexOf(cb); if (k >= 0) cbs.splice(k, 1); }; },
    step: loop.step, raycast: (o, d, m = 1000) => cast(o, d, m, 0), sphereCast: (o, d, r, m = 1000) => cast(o, d, m, r),
    overlapBox(c, he) { const out = []; rW.intersectionsWithShape?.(v3(c), IDQ, new RAPIER.Cuboid(he[0], he[1], he[2]), (col) => { const id = colId.get(col.handle); if (id) out.push(id); return true; }); return out; },
    syncToScene(scene, alpha = 1) {
      const m = sceneMap(scene); if (!m) return 0; let n = 0;
      for (const r of bodies.values()) { const o = m.get(r.objectId) ?? m.get(r.id); if (o) { getBodyTransform(r.id, alpha, _tr); syncObj(o, _tr.pos, _tr.quat); n++; } }
      return n;
    },
    snapshot: () => ({ schema: SIM_SCHEMA, backend: 'rapier', tick: loop.st.tick, accumulator: loop.st.accum, raw: rW?.takeSnapshot ? [...rW.takeSnapshot()] : null }),
    restore(s) { if (s?.schema !== SIM_SCHEMA) throw new Error('Invalid schema'); loop.st.tick = s.tick | 0; loop.st.accum = Number(s.accumulator) || 0; if (s.raw && RAPIER.World.restoreSnapshot) { rW?.free?.(); rW = RAPIER.World.restoreSnapshot(new Uint8Array(s.raw)); } },
    dispose() { rW?.free?.(); rW = null; bodies.clear(); colId.clear(); trigs.clear(); cbs.length = 0; },
  };
}
