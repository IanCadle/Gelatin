// @gelatin/engine/sim — Zero-dependency spatial queries (BVH trimesh, 2D-DDA heightfield,
// raycast, sphereCast, overlaps, exact triggers), fixed-timestep loop, input manager,
// deterministic RNG/replay, swept-capsule character controller, and first-class optional
// @dimforge/rapier3d-compat rigid-body physics adapter.
// Conventions: right-handed Y-up metres, [x, y, z, w] quaternions, column-major mat4.

const frz = Object.freeze, isFin = Number.isFinite, isArr = Array.isArray, F32 = Float32Array, U32 = Uint32Array, I32 = Int32Array, f32 = (n) => new F32(n);
const { min, max, abs, sqrt, hypot, sin, cos, ceil, floor } = Math;

export const SIM_SCHEMA = 'gelatin.sim.v1';
export const BODY_TYPES = frz({ static: 0, dynamic: 1, kinematic: 2 });
export const SHAPE_TYPES = frz({ sphere: 0, box: 1, capsule: 2, heightfield: 3, trimesh: 4, cylinder: 5 });

const B_STAT = 0, B_KIN = 2, S_SPH = 0, S_BOX = 1, S_CAP = 2, S_HF = 3, S_TRI = 4, S_CYL = 5;
const EPS = 1e-8, ALL = 0xffffffff, Z3 = [0, 0, 0], IQ = [0, 0, 0, 1], EMPTY_EV = frz([]);
const B_NAMES = frz(['static', 'dynamic', 'kinematic']);
const S_NAMES = frz(['sphere', 'box', 'capsule', 'heightfield', 'trimesh', 'cylinder']);
const SPATIAL_TYPES = frz(['static', 'kinematic']);
const NO_HIT = () => ({ hit: false, bodyId: null, distance: Infinity, point: null, normal: null });
const HIT = (bodyId, distance, point, normal) => ({ hit: true, bodyId, distance, point, normal });
const hitFrom = (a, bid = null) => HIT(bid, a[0], [a[1], a[2], a[3]], [a[4], a[5], a[6]]);
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const cellIdx = (v, o, c, n) => clamp(floor((v - o) / c), 0, n - 2);
const invD = (x) => (abs(x) > 1e-12 ? 1 / x : 1e12);
const rN = (a, o, n) => [...a.subarray(o, o + n)];
const wN = (a, o, v, n) => { for (let k = 0; k < n; k++) a[o + k] = v[k] || 0; };
const posOf = (d) => d?.pos ?? d?.position ?? Z3;
const chkSchema = (s) => { if (s?.schema !== SIM_SCHEMA) throw new Error('Invalid snapshot schema.'); };
const subList = (a, cb) => { a.push(cb); return () => { const k = a.indexOf(cb); if (k >= 0) a.splice(k, 1); }; };
const nextKey = (m, raw, pfx, n) => { const id = raw != null ? String(raw) : `${pfx}_${n}`; if (m.has(id)) throw new Error(`Duplicate id "${id}"`); return id; };
const ignored = (id, ig) => !ig ? false : typeof ig === 'string' ? id === ig : ig instanceof Set ? ig.has(id) : ig.includes(id);
const restoreCtrls = (ctrls, list) => list?.forEach((sc, k) => (ctrls.find((c) => c.id === sc.id) ?? ctrls[k])?.restore(sc));

// Shared zero-GC scratch buffers (synchronous hot-loop use only; never held across user callbacks)
let _stk = new I32(64), _capL = 0;
const [_R, _H, _SW, _HT, _T, _TN, _TO, _HF, _PB, _CD, _satC, _satA, _satT, _pl, _v0, _v1, _v2, _qT, _mT] = [9, 7, 7, 7, 9, 3, 3, 4, 7, 7, 9, 9, 3, 18, 3, 3, 3, 4, 16].map(f32);
const _IDM = new F32([1, 0, 0, 0, 1, 0, 0, 0, 1]), _tr = { pos: _v0, quat: _qT };

const ensureStk = (n) => { if (n > _stk.length) { const b = new I32(max(n, _stk.length * 2)); b.set(_stk); _stk = b; } };

// ============================================================================
// Math, Validation, Triggers, Scene Sync & Exact Geometry Primitives
// ============================================================================

function normQ(q, o) {
  const l = hypot(q[o], q[o + 1], q[o + 2], q[o + 3]);
  if (l > EPS) for (let i = 0; i < 4; i++) q[o + i] /= l;
  else wN(q, o, IQ, 4);
}

function parseQ(d, out = _qT) {
  const raw = isArr(d) || ArrayBuffer.isView(d) ? d : null;
  const q = raw?.length >= 4 ? raw : (d?.quat ?? d?.rotation), e = raw?.length === 3 ? raw : d?.rot;
  if (q?.length >= 4) wN(out, 0, q, 4);
  else if (e) {
    const [rx = 0, ry = 0, rz = 0] = e;
    const cx = cos(rx * 0.5), sx = sin(rx * 0.5), cy = cos(ry * 0.5), sy = sin(ry * 0.5), cz = cos(rz * 0.5), sz = sin(rz * 0.5);
    out[0] = sx * cy * cz + cx * sy * sz; out[1] = cx * sy * cz - sx * cy * sz; out[2] = cx * cy * sz - sx * sy * cz; out[3] = cx * cy * cz + sx * sy * sz;
  } else wN(out, 0, IQ, 4);
  normQ(out, 0); return out;
}

function qToM3(q, qo, m, mo) {
  const x = q[qo], y = q[qo + 1], z = q[qo + 2], w = q[qo + 3], x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2, yy = y * y2, yz = y * z2, zz = z * z2, wx = w * x2, wy = w * y2, wz = w * z2;
  m[mo] = 1 - yy - zz; m[mo + 1] = xy + wz; m[mo + 2] = xz - wy;
  m[mo + 3] = xy - wz; m[mo + 4] = 1 - xx - zz; m[mo + 5] = yz + wx;
  m[mo + 6] = xz + wy; m[mo + 7] = yz - wx; m[mo + 8] = 1 - xx - yy;
}

function lerpTr(p0, o0, p1, o1, q0, qo0, q1, qo1, alpha, out) {
  const t = clamp(alpha, 0, 1), po = out?.pos ?? [0, 0, 0], qo = out?.quat ?? [0, 0, 0, 1];
  for (let k = 0; k < 3; k++) po[k] = p0[o0 + k] + (p1[o1 + k] - p0[o0 + k]) * t;
  const s = q0[qo0] * q1[qo1] + q0[qo0 + 1] * q1[qo1 + 1] + q0[qo0 + 2] * q1[qo1 + 2] + q0[qo0 + 3] * q1[qo1 + 3] < 0 ? -t : t;
  for (let k = 0; k < 4; k++) qo[k] = q0[qo0 + k] * (1 - t) + q1[qo1 + k] * s;
  normQ(qo, 0); return out ? ((out.pos = po), (out.quat = qo), out) : { pos: po, quat: qo };
}

const dotM = (m, o, x, y, z) => m[o] * x + m[o + 1] * y + m[o + 2] * z;
const rotT = (m, o, x, y, z, out) => { out[0] = dotM(m, o, x, y, z); out[1] = dotM(m, o + 3, x, y, z); out[2] = dotM(m, o + 6, x, y, z); };
const rotW = (m, o, x, y, z, out) => { for (let r = 0; r < 3; r++) out[r] = m[o + r] * x + m[o + 3 + r] * y + m[o + 6 + r] * z; };
const aabbExt = (m, o, hx, hy, hz, out) => { for (let r = 0; r < 3; r++) out[r] = abs(m[o + r]) * hx + abs(m[o + 3 + r]) * hy + abs(m[o + 6 + r]) * hz; };
const setRay = (ox, oy, oz, dx, dy, dz) => { _R[0] = ox; _R[1] = oy; _R[2] = oz; _R[3] = dx; _R[4] = dy; _R[5] = dz; _R[6] = invD(dx); _R[7] = invD(dy); _R[8] = invD(dz); };
const setHit = (t, px, py, pz, nx, ny, nz, rm, rmo) => { _H[0] = t; _H[1] = px; _H[2] = py; _H[3] = pz; if (rm) { rotW(rm, rmo, nx, ny, nz, _v2); wN(_H, 4, _v2, 3); } else { _H[4] = nx; _H[5] = ny; _H[6] = nz; } };

function syncSceneList(scene, aOrV, mv, iterBodies) {
  const objs = isArr(scene) ? scene : scene?.objects; if (!objs) return 0;
  const map = new Map(); for (let i = 0; i < objs.length; i++) if (objs[i]?.id != null) map.set(String(objs[i].id), [objs[i], i]);
  const isV = typeof aOrV?.updateTransform === 'function', isObj = aOrV && typeof aOrV === 'object';
  const alpha = isObj ? (isV ? 1 : (aOrV.alpha ?? 1)) : (aOrV ?? 1), viewer = isObj ? (isV ? aOrV : (aOrV.viewer ?? mv)) : mv, ut = viewer?.updateTransform;
  let n = 0;
  iterBodies((id, oid, getT) => {
    const hit = map.get(oid) ?? map.get(id); if (!hit) return;
    getT(id, alpha, _tr);
    const [obj, idx] = hit, tr = obj.transform ?? obj, sc = tr.scale ?? obj.scale ?? [1, 1, 1], p = _tr.pos, q = _tr.quat;
    tr.pos ? wN(tr.pos, 0, p, 3) : (tr.pos = [...p]); tr.quat ? wN(tr.quat, 0, q, 4) : (tr.quat = [...q]);
    const M = obj.matrix?.length >= 16 ? obj.matrix : (ut ? _mT : null);
    if (M) {
      qToM3(q, 0, _satC, 0);
      for (let c = 0; c < 3; c++) { const s = sc?.[c] ?? 1; for (let r = 0; r < 3; r++) M[c * 4 + r] = _satC[c * 3 + r] * s; M[c * 4 + 3] = 0; }
      M[12] = p[0]; M[13] = p[1]; M[14] = p[2]; M[15] = 1;
      ut?.call(viewer, idx, M);
    }
    n++;
  });
  return n;
}

function mkWorldApi(backend, fixedDt, ws, trigCbs, ctrls, setVel, castFn, iterSync, impl) {
  return Object.defineProperties({
    backend, fixedDt, get tick() { return ws.lp.tick; }, step: ws.step,
    setLinearVelocity: (id, v) => setVel(id, v), setAngularVelocity: (id, v) => setVel(id, 0, v), setBodyVelocity: setVel,
    onTrigger: (cb) => subList(trigCbs, cb),
    raycast: (o, d, m = 1000, q) => castFn(o, d, 0, m, q),
    sphereCast: (o, d, r, m = 1000, q) => castFn(o, d, max(1e-4, r), m, q),
    syncToScene: (scene, a, v) => syncSceneList(scene, a, v, iterSync),
    _rc: (c) => ctrls.push(c) - 1,
  }, Object.getOwnPropertyDescriptors(impl));
}

function fireTrig(cbs, type, trId, bId, tick, events) {
  const ev = { type, triggerId: trId, bodyId: bId, tick };
  events?.push(ev);
  if (cbs.length) for (const fn of [...cbs]) fn(ev);
}
function stepTrig(tr, bId, now, cbs, tick, events) {
  const was = tr.in.has(bId), type = now ? (was ? 'stay' : 'enter') : (was ? 'exit' : null);
  if (type) { if (now) tr.in.add(bId); else tr.in.delete(bId); fireTrig(cbs, type, tr.id, bId, tick, events); }
}
const clearTrigBody = (list, bId, cbs, tick, ev) => { for (const tr of [...list]) if (tr.in.delete(bId)) fireTrig(cbs, 'exit', tr.id, bId, tick, ev); };

function mergeSpec(d) {
  const sh = d?.shape, shName = typeof sh === 'string' ? sh : (sh?.type ?? 'box'), st = SHAPE_TYPES[shName];
  if (st === undefined) throw new Error(`Unknown shape "${shName}" (valid: ${S_NAMES.join(', ')}).`);
  return { shName, st, sp: typeof sh === 'object' && sh ? { ...d, ...sh } : (d ?? {}) };
}

function checkType(raw, shName, allowed, def, spatialOnly) {
  const tp = raw === undefined ? def : raw;
  if (typeof tp !== 'string' || !allowed.includes(tp)) {
    if (spatialOnly && tp === 'dynamic') throw new Error('createSpatialWorld() only supports static/kinematic bodies; use createPhysicsWorld({ rapier: RAPIER }) for dynamic bodies.');
    throw new Error(`Unknown body type "${tp}" (valid: ${allowed.join(', ')}).`);
  }
  if (tp === 'dynamic' && (shName === 'trimesh' || shName === 'heightfield')) throw new Error(`Dynamic "${shName}" not supported.`);
  return tp;
}

function parseRad(sp) { const r = +(sp.radius ?? 0.5); if (!isFin(r) || r <= 0) throw new RangeError('Invalid radius.'); return max(1e-4, r); }
function parseHE(sp) {
  const h = sp.halfExtents, s = sp.size;
  const v = h != null ? (typeof h === 'number' ? [h, h, h] : [+h[0], +h[1], +h[2]])
    : s != null ? (typeof s === 'number' ? [s * 0.5, s * 0.5, s * 0.5] : [+s[0] * 0.5, +s[1] * 0.5, +s[2] * 0.5]) : [0.5, 0.5, 0.5];
  if (!v.every((x) => isFin(x) && x > 0)) throw new RangeError('Invalid box extents.');
  return v.map((x) => max(1e-4, x));
}
function parseRadHH(sp, defR, isCyl) {
  const r = +(sp.radius ?? defR), hh = sp.halfHeight != null ? +sp.halfHeight : (sp.height != null ? (isCyl ? +sp.height * 0.5 : max(0, +sp.height * 0.5 - r)) : 0.5);
  if (!isFin(r) || r <= 0 || !isFin(hh) || (isCyl ? hh <= 0 : hh < 0)) throw new RangeError('Invalid radius/height.');
  return [max(1e-4, r), isCyl ? max(1e-4, hh) : max(0, hh)];
}
function parseTri(positions, indices) {
  if (!positions?.length) throw new Error('Trimesh requires non-empty positions.');
  const pos = positions instanceof F32 ? positions : new F32(positions);
  const idx = indices ? (indices instanceof U32 ? indices : new U32(indices)) : U32.from({ length: (pos.length / 3) | 0 }, (_, i) => i);
  return { pos, idx };
}

function triN() {
  const e1x = _T[3] - _T[0], e1y = _T[4] - _T[1], e1z = _T[5] - _T[2], e2x = _T[6] - _T[0], e2y = _T[7] - _T[1], e2z = _T[8] - _T[2];
  const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x, l = hypot(nx, ny, nz);
  if (l < EPS) return false;
  _TN[0] = nx / l; _TN[1] = ny / l; _TN[2] = nz / l; return true;
}

function setPB(cx, cy, cz, lx, ly, lz, fy = 1) {
  const rx = lx - cx, ry = ly - cy, rz = lz - cz, d = hypot(rx, ry, rz);
  _PB[0] = cx; _PB[1] = cy; _PB[2] = cz;
  if (d > 1e-6) { _PB[3] = rx / d; _PB[4] = ry / d; _PB[5] = rz / d; } else { _PB[3] = 0; _PB[4] = fy; _PB[5] = 0; }
  return d;
}

function distPtCap(lx, ly, lz, r, hh) {
  const cy = clamp(ly, -hh, hh), d = setPB(0, cy, 0, lx, ly, lz);
  _PB[0] = _PB[3] * r; _PB[1] = cy + _PB[4] * r; _PB[2] = _PB[5] * r;
  return d - r;
}

function distPtBox(lx, ly, lz, hx, hy, hz) {
  const d = setPB(clamp(lx, -hx, hx), clamp(ly, -hy, hy), clamp(lz, -hz, hz), lx, ly, lz);
  if (d > 1e-6) return d;
  const px = hx - abs(lx), py = hy - abs(ly), pz = hz - abs(lz), a = px <= py && px <= pz ? 0 : py <= pz ? 1 : 2;
  const s = (a === 0 ? lx : a === 1 ? ly : lz) >= 0 ? 1 : -1;
  _PB[3] = _PB[4] = _PB[5] = 0; _PB[3 + a] = s; _PB[a] = s * (a === 0 ? hx : a === 1 ? hy : hz);
  return -(a === 0 ? px : a === 1 ? py : pz);
}

function distPtCyl(lx, ly, lz, r, hh) {
  const rd = hypot(lx, lz), dr = rd - r, dy = abs(ly) - hh;
  if (dr <= 0 && dy <= 0) {
    if (dr > dy) { const nx = rd > EPS ? lx / rd : 1, nz = rd > EPS ? lz / rd : 0; _PB[0] = nx * r; _PB[1] = ly; _PB[2] = nz * r; _PB[3] = nx; _PB[4] = 0; _PB[5] = nz; return dr; }
    const sy = ly >= 0 ? 1 : -1; _PB[0] = lx; _PB[1] = sy * hh; _PB[2] = lz; _PB[3] = 0; _PB[4] = sy; _PB[5] = 0; return dy;
  }
  const k = rd > r ? r / rd : 1;
  return setPB(lx * k, clamp(ly, -hh, hh), lz * k, lx, ly, lz, ly >= 0 ? 1 : -1);
}

function closestPtTri(px, py, pz) {
  const ax = _T[0], ay = _T[1], az = _T[2], abx = _T[3] - ax, aby = _T[4] - ay, abz = _T[5] - az, acx = _T[6] - ax, acy = _T[7] - ay, acz = _T[8] - az;
  const dp = (ux, uy, uz, o) => ux * (px - _T[o]) + uy * (py - _T[o + 1]) + uz * (pz - _T[o + 2]);
  const d1 = dp(abx, aby, abz, 0), d2 = dp(acx, acy, acz, 0); let u = 0, v = 0;
  if (d1 > 0 || d2 > 0) {
    const d3 = dp(abx, aby, abz, 3), d4 = dp(acx, acy, acz, 3), vc = d1 * d4 - d3 * d2;
    if (d3 >= 0 && d4 <= d3) u = 1;
    else if (vc <= 0 && d1 >= 0 && d3 <= 0) u = d1 / (d1 - d3);
    else {
      const d5 = dp(abx, aby, abz, 6), d6 = dp(acx, acy, acz, 6), vb = d5 * d2 - d1 * d6;
      if (d6 >= 0 && d5 <= d6) v = 1;
      else if (vb <= 0 && d2 >= 0 && d6 <= 0) v = d2 / (d2 - d6);
      else { const va = d3 * d6 - d5 * d4; if (va <= 0 && d4 >= d3 && d5 >= d6) { v = (d4 - d3) / (d4 - d3 + d5 - d6); u = 1 - v; } else { const k = 1 / (va + vb + vc); u = vb * k; v = vc * k; } }
    }
  }
  _TO[0] = ax + abx * u + acx * v; _TO[1] = ay + aby * u + acy * v; _TO[2] = az + abz * u + acz * v;
}

function minSeg(fn, ax, ay, az, ux, uy, uz) {
  if (hypot(ux, uy, uz) <= 1e-6) return fn(ax, ay, az);
  let lo = 0, hi = 1;
  for (let k = 0; k < 16; k++) { const m1 = lo + (hi - lo) * 0.382, m2 = lo + (hi - lo) * 0.618; if (fn(ax + ux * m1, ay + uy * m1, az + uz * m1) < fn(ax + ux * m2, ay + uy * m2, az + uz * m2)) hi = m2; else lo = m1; }
  let bs = (lo + hi) * 0.5, bf = fn(ax + ux * bs, ay + uy * bs, az + uz * bs), f0 = fn(ax, ay, az);
  if (f0 < bf) { bf = f0; bs = 0; }
  if (fn(ax + ux, ay + uy, az + uz) < bf) bs = 1;
  return fn(ax + ux * bs, ay + uy * bs, az + uz * bs);
}

function obbOverlapsObb(ax, ay, az, am, aE, bx, by, bz, bm, bmo, bE) {
  const dx = bx - ax, dy = by - ay, dz = bz - az, C = _satC, A = _satA, T = _satT;
  for (let i = 0; i < 3; i++) {
    const ai = i * 3; T[i] = dotM(am, ai, dx, dy, dz);
    for (let j = 0; j < 3; j++) { const bj = bmo + j * 3, c = dotM(am, ai, bm[bj], bm[bj + 1], bm[bj + 2]); C[ai + j] = c; A[ai + j] = abs(c) + 1e-6; }
  }
  for (let i = 0; i < 3; i++) {
    if (abs(T[i]) > aE[i] + bE[0] * A[i * 3] + bE[1] * A[i * 3 + 1] + bE[2] * A[i * 3 + 2]) return false;
    if (abs(T[0] * C[i] + T[1] * C[3 + i] + T[2] * C[6 + i]) > aE[0] * A[i] + aE[1] * A[3 + i] + aE[2] * A[6 + i] + bE[i]) return false;
  }
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    const i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
    if (abs(T[i2] * C[i1 * 3 + j] - T[i1] * C[i2 * 3 + j]) > aE[i1] * A[i2 * 3 + j] + aE[i2] * A[i1 * 3 + j] + bE[j1] * A[i * 3 + j2] + bE[j2] * A[i * 3 + j1]) return false;
  }
  return true;
}

function triOverlapsAabb(hx, hy, hz) {
  const [a0, a1, a2, b0, b1, b2, c0, c1, c2] = _pl;
  const sat = (ux, uy, uz) => { const p0 = ux * a0 + uy * a1 + uz * a2, p1 = ux * b0 + uy * b1 + uz * b2, p2 = ux * c0 + uy * c1 + uz * c2, r = abs(ux) * hx + abs(uy) * hy + abs(uz) * hz; return min(p0, p1, p2) <= r && max(p0, p1, p2) >= -r; };
  if (!sat(1, 0, 0) || !sat(0, 1, 0) || !sat(0, 0, 1)) return false;
  const E = [[b0 - a0, b1 - a1, b2 - a2], [c0 - b0, c1 - b1, c2 - b2], [a0 - c0, a1 - c1, a2 - c2]];
  if (!sat(E[0][1] * (c2 - a2) - E[0][2] * (c1 - a1), E[0][2] * (c0 - a0) - E[0][0] * (c2 - a2), E[0][0] * (c1 - a1) - E[0][1] * (c0 - a0))) return false;
  for (const [ex, ey, ez] of E) if (!sat(0, -ez, ey) || !sat(ez, 0, -ex) || !sat(-ey, ex, 0)) return false;
  return true;
}

// ============================================================================
// 1. Flat Spatial-Midpoint BVH, Heightfield Collider & Exact Ray / Sweep Kernels
// ============================================================================

export function buildTrimeshBVH(positions, indices = null) {
  const { pos, idx } = parseTri(positions, indices), triCount = (idx.length / 3) | 0, maxN = max(1, triCount * 2);
  const bvhMin = f32(maxN * 3), bvhMax = f32(maxN * 3), bvhLeft = new I32(maxN), bvhRight = new I32(maxN);
  const triOrder = U32.from({ length: triCount }, (_, i) => i);
  let nodeCount = 0;
  function build(s, n) {
    const ni = nodeCount++, o = ni * 3;
    bvhMin.fill(Infinity, o, o + 3); bvhMax.fill(-Infinity, o, o + 3);
    for (let i = s; i < s + n; i++) for (let t3 = triOrder[i] * 3, v = 0; v < 3; v++) {
      const vi = idx[t3 + v] * 3; for (let a = 0; a < 3; a++) { bvhMin[o + a] = min(bvhMin[o + a], pos[vi + a]); bvhMax[o + a] = max(bvhMax[o + a], pos[vi + a]); }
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
export const createBVH = buildTrimeshBVH;

function walkBvhNodes(b, test, onLeaf) {
  if (!b?.triCount) return;
  const { bvhLeft: L, bvhRight: R } = b;
  let sp = 0; if (test(0) >= 0) _stk[sp++] = 0;
  while (sp > 0) {
    const ni = _stk[--sp], l = L[ni];
    if (l < 0) { if (onLeaf(-l - 1, -l - 1 + R[ni]) === false) return; }
    else {
      const rn = R[ni], tL = test(l), tR = test(rn); ensureStk(sp + 2);
      if (tL >= 0 && tR >= 0) { _stk[sp++] = tL < tR ? rn : l; _stk[sp++] = tL < tR ? l : rn; }
      else if (tL >= 0) _stk[sp++] = l; else if (tR >= 0) _stk[sp++] = rn;
    }
  }
}

function parseHF(d) {
  const bad = (m = '.') => { throw new Error('Invalid heightfield' + m); };
  if (!d || typeof d !== 'object') bad();
  const dh = d.heightfield;
  if (d._hf || dh?._hf) return d._hf ?? dh._hf;
  const s = dh && typeof dh === 'object' && !isArr(dh) ? { ...d, ...dh } : (dh ?? d);
  const fn = typeof s.heightAt === 'function' ? s.heightAt : null;
  if (fn) { const b = s.bounds ?? {}, M = 1e4; return { fn, eps: s.normalEps ?? 0.02, b: [b.minX ?? -M, b.minY ?? -M, b.minZ ?? -M, b.maxX ?? M, b.maxY ?? M, b.maxZ ?? M] }; }
  const sz = s.size, [heights, c0, r0, sx0, sz0, ox0, oz0] = isArr(s) ? s : [s.heights ?? s.data, s.cols ?? s.side, s.rows ?? s.side, s.sizeX ?? (typeof sz === 'number' ? sz : sz?.[0]), s.sizeZ ?? (typeof sz === 'number' ? sz : sz?.[1]), s.originX, s.originZ];
  if (!heights?.length) bad();
  const c = c0 || Math.round(sqrt(heights.length)), r = r0 || Math.round(heights.length / c);
  if (c < 2 || r < 2 || heights.length < c * r) bad(` ${c}x${r}.`);
  const sx = sx0 ?? (c - 1), sz1 = sz0 ?? sx; if (!(sx > 0) || !(sz1 > 0)) bad(' size.');
  const ox = ox0 ?? -sx * 0.5, oz = oz0 ?? -sz1 * 0.5, h = heights instanceof F32 ? heights : new F32(heights);
  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < c * r; i++) { const v = h[i]; if (!isFin(v)) bad(' value.'); if (v < minY) minY = v; if (v > maxY) maxY = v; }
  return { fn: null, h, c, r, sx, sz: sz1, ox, oz, cx: sx / (c - 1), cz: sz1 / (r - 1), b: [ox, minY, oz, ox + sx, maxY, oz + sz1] };
}

function sampleHFLocal(hf, lx, lz) {
  let h, dx, dz;
  if (hf.fn) {
    const b = hf.b; if (lx < b[0] - 1e-5 || lx > b[3] + 1e-5 || lz < b[2] - 1e-5 || lz > b[5] + 1e-5) return false;
    const e = hf.eps; h = hf.fn(lx, lz); dx = (hf.fn(lx + e, lz) - hf.fn(lx - e, lz)) / (2 * e); dz = (hf.fn(lx, lz + e) - hf.fn(lx, lz - e)) / (2 * e);
  } else {
    const u = (lx - hf.ox) / hf.cx, v = (lz - hf.oz) / hf.cz;
    if (u < -1e-5 || v < -1e-5 || u > hf.c - 1 + 1e-5 || v > hf.r - 1 + 1e-5) return false;
    const uc = clamp(u, 0, hf.c - 1), vc = clamp(v, 0, hf.r - 1), ix = min(hf.c - 2, uc | 0), iz = min(hf.r - 2, vc | 0), fx = uc - ix, fz = vc - iz;
    const H = hf.h, i0 = iz * hf.c + ix, h00 = H[i0], h10 = H[i0 + 1], h01 = H[i0 + hf.c], h11 = H[i0 + hf.c + 1];
    if (((ix + iz) & 1) === 0) { if (fx <= fz) { dx = h11 - h01; dz = h01 - h00; } else { dx = h10 - h00; dz = h11 - h10; } h = h00 + fx * dx + fz * dz; }
    else if (fx + fz <= 1) { dx = h10 - h00; dz = h01 - h00; h = h00 + fx * dx + fz * dz; }
    else { dx = h11 - h01; dz = h11 - h10; h = h11 - (1 - fx) * dx - (1 - fz) * dz; }
    dx /= hf.cx; dz /= hf.cz;
  }
  const k = 1 / hypot(-dx, 1, -dz); _HF[0] = h; _HF[1] = (-dx * k) || 0; _HF[2] = k; _HF[3] = (-dz * k) || 0; return true;
}

function sampleHFClosest(hf, px, py, pz) {
  const b = hf.b; let cx = clamp(px, b[0], b[3]), cz = clamp(pz, b[2], b[5]);
  for (let k = 0; k < 2; k++) { if (!sampleHFLocal(hf, cx, cz)) return Infinity; const dp = (px - cx) * _HF[1] + (py - _HF[0]) * _HF[2] + (pz - cz) * _HF[3]; cx = clamp(px - _HF[1] * dp, b[0], b[3]); cz = clamp(pz - _HF[3] * dp, b[2], b[5]); }
  if (!sampleHFLocal(hf, cx, cz)) return Infinity;
  const ex = px - cx, ey = py - _HF[0], ez = pz - cz, sd = ex * _HF[1] + ey * _HF[2] + ez * _HF[3];
  return sd >= 0 ? hypot(ex, ey, ez) : sd;
}

function rayBox(mnX, mnY, mnZ, mxX, mxY, mxZ, maxT) {
  const ax = (mnX - _R[0]) * _R[6], bx = (mxX - _R[0]) * _R[6], ay = (mnY - _R[1]) * _R[7], by = (mxY - _R[1]) * _R[7], az = (mnZ - _R[2]) * _R[8], bz = (mxZ - _R[2]) * _R[8];
  const t0 = max(0, min(ax, bx), min(ay, by), min(az, bz)), t1 = min(maxT, max(ax, bx), max(ay, by), max(az, bz));
  _v2[0] = t0; _v2[1] = t1; return t1 >= t0 ? t0 : -1;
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
  setHit(t, ox + dx * t, oy + dy * t, oz + dz * t, _TN[0] * s, _TN[1] * s, _TN[2] * s);
  return true;
}

function caSweep(ox, oy, oz, dx, dy, dz, r, maxT, distFn) {
  for (let t = 0, it = 0; it < 48; it++) {
    distFn(ox + dx * t, oy + dy * t, oz + dz * t);
    const d = _CD[0] - r, vn = dx * _CD[4] + dy * _CD[5] + dz * _CD[6];
    if (d <= 1e-5) { if (t === 0 && r > 0 && vn >= 0) return false; _H[0] = t; _H.set(_CD.subarray(1, 7), 1); return true; }
    if (vn >= -1e-7) return false;
    t += d / -vn; if (t > maxT) return false;
  }
  return false;
}

function setTV(v, x, y, z, bx, by, bz, rm, rmo) {
  if (rm) { rotW(rm, rmo, x, y, z, _v2); x = bx + _v2[0]; y = by + _v2[1]; z = bz + _v2[2]; }
  _T[v * 3] = x; _T[v * 3 + 1] = y; _T[v * 3 + 2] = z;
}
function loadTri(P, I, ti, tx, ty, tz, rm, rmo) {
  for (let v = 0; v < 3; v++) { const vi = I[ti + v] * 3; setTV(v, P[vi], P[vi + 1], P[vi + 2], tx, ty, tz, rm, rmo); }
}

function forHFCellTris(hf, bx, by, bz, rm, rmo, ix, iz, cb) {
  const H = hf.h, cols = hf.c, k0 = iz * cols + ix, x0 = hf.ox + ix * hf.cx, z0 = hf.oz + iz * hf.cz, x1 = x0 + hf.cx, z1 = z0 + hf.cz;
  const h00 = H[k0], h10 = H[k0 + 1], h01 = H[k0 + cols], h11 = H[k0 + cols + 1], even = ((ix + iz) & 1) === 0;
  const sv = (v, x, y, z) => setTV(v, x, y, z, bx, by, bz, rm, rmo);
  sv(0, x0, h00, z0); sv(1, x0, h01, z1); sv(2, x1, even ? h11 : h10, even ? z1 : z0); cb();
  if (even) { sv(1, x1, h11, z1); sv(2, x1, h10, z0); } else { sv(0, x1, h10, z0); sv(2, x1, h11, z1); }
  cb();
}

function distCapTri(px, py, pz) {
  if (!triN()) { _CD[0] = Infinity; return; }
  const ev = (x, y, z) => { closestPtTri(x, y, z); const d = setPB(_TO[0], _TO[1], _TO[2], x, y, z); _CD[0] = d; _CD.set(_PB.subarray(0, 6), 1); if (d <= 1e-6) _CD.set(_TN, 4); return d; };
  const best = minSeg(ev, px, py, pz, 0, _capL, 0);
  if (_capL > 1e-6 && abs(_TN[1]) > 1e-7) { const ty = ((_T[0] - px) * _TN[0] + (_T[1] - py) * _TN[1] + (_T[2] - pz) * _TN[2]) / _TN[1]; if (ty > 0 && ty < _capL) { _HT.set(_CD); if (ev(px, py + ty, pz) >= best) _CD.set(_HT); } }
}

function castHF(hf, bx, by, bz, rm, rmo, ox, oy, oz, dx, dy, dz, L, r, maxT, onHit) {
  const isRay = r === 0 && L === 0, pad = isRay ? 1e-4 : r + L + 0.02, b = hf.b;
  let lox = ox - bx, loy = oy - by, loz = oz - bz, ldx = dx, ldy = dy, ldz = dz;
  if (rm) { rotT(rm, rmo, lox, loy, loz, _v0); [lox, loy, loz] = _v0; rotT(rm, rmo, ldx, ldy, ldz, _v1); [ldx, ldy, ldz] = _v1; }
  setRay(lox, loy, loz, ldx, ldy, ldz);
  if (rayBox(b[0] - pad, b[1] - L - pad, b[2] - pad, b[3] + pad, b[4] + pad, b[5] + pad, maxT) < 0) return;
  const t0 = _v2[0], t1 = _v2[1];
  if (!hf.fn) {
    const H = hf.h, cols = hf.c, rows = hf.r, pX = isRay ? 0 : ceil(pad / hf.cx), pZ = isRay ? 0 : ceil(pad / hf.cz), seen = isRay ? null : new Set();
    const gMnY = min(loy + ldy * t0, loy + ldy * t1) - pad, gMxY = max(loy + ldy * t0, loy + ldy * t1) + L + pad;
    let ix = cellIdx(lox + ldx * t0, hf.ox, hf.cx, cols), iz = cellIdx(loz + ldz * t0, hf.oz, hf.cz, rows);
    const sx = ldx > 1e-12 ? 1 : ldx < -1e-12 ? -1 : 0, sz = ldz > 1e-12 ? 1 : ldz < -1e-12 ? -1 : 0;
    const dtx = sx ? abs(hf.cx / ldx) : Infinity, dtz = sz ? abs(hf.cz / ldz) : Infinity;
    let tmx = sx ? (hf.ox + (ix + (sx > 0 ? 1 : 0)) * hf.cx - lox) / ldx : Infinity, tmz = sz ? (hf.oz + (iz + (sz > 0 ? 1 : 0)) * hf.cz - loz) / ldz : Infinity, tc = t0;
    let bestT = maxT + 1, hit = false;
    for (let s = 0, lim = cols + rows + 4; s < lim; s++) {
      const tn = min(t1, tmx, tmz);
      if (isRay ? tc > bestT : tc - pad > _SW[0]) break;
      const yLo = isRay ? min(loy + ldy * tc, loy + ldy * tn) - 1e-4 : gMnY, yHi = isRay ? max(loy + ldy * tc, loy + ldy * tn) + 1e-4 : gMxY;
      for (let jz = max(0, iz - pZ), ez = min(rows - 2, iz + pZ); jz <= ez; jz++) for (let jx = max(0, ix - pX), ex = min(cols - 2, ix + pX); jx <= ex; jx++) {
        const k = jz * cols + jx; if (seen) { if (seen.has(k)) continue; seen.add(k); }
        if (max(H[k], H[k + 1], H[k + cols], H[k + cols + 1]) < yLo || min(H[k], H[k + 1], H[k + cols], H[k + cols + 1]) > yHi) continue;
        forHFCellTris(hf, bx, by, bz, isRay ? null : rm, rmo, jx, jz, () => {
          if (isRay) { if (rayTri(min(maxT, bestT)) && _H[0] < bestT) { bestT = _H[0]; _HT.set(_H); hit = true; } }
          else if (caSweep(ox, oy, oz, dx, dy, dz, r, min(maxT, _SW[0]), distCapTri)) onHit();
        });
      }
      if ((isRay && hit && bestT <= tn + 1e-5) || tn >= t1) break;
      if (tmx <= tmz) { tc = tmx; ix += sx; tmx += dtx; if (ix < 0 || ix > cols - 2) break; }
      else { tc = tmz; iz += sz; tmz += dtz; if (iz < 0 || iz > rows - 2) break; }
    }
    if (isRay && hit) { setHit(bestT, ox + dx * bestT, oy + dy * bestT, oz + dz * bestT, _HT[4], _HT[5], _HT[6], rm, rmo); onHit(); }
    return;
  }
  const sp = max(1e-4, t1 - t0), step = isRay ? clamp(sp / 256, 0.02, 0.25) : clamp(min(sp / 64, r * 0.35), 0.015, 0.25), stp = clamp(ceil(sp / step), 6, 4096), ds = sp / stp;
  const sd = (t) => isRay ? (sampleHFLocal(hf, lox + ldx * t, loz + ldz * t) ? loy + ldy * t - _HF[0] : Infinity) : (sampleHFClosest(hf, lox + ldx * t, loy + ldy * t, loz + ldz * t) - r);
  let pT = t0, pD = Infinity;
  for (let s = 0; s <= stp; s++) {
    const tc = t0 + s * ds, d = sd(tc), vn = ldx * _HF[1] + ldy * _HF[2] + ldz * _HF[3];
    if (d <= (s ? 0 : 1e-5) && (s ? (pD < 1e30 && pD >= -1e-5) : (isRay || vn < -1e-6))) {
      let lo = pT, hi = tc; if (s) for (let k = 0; k < 12; k++) { const m = (lo + hi) * 0.5; if (sd(m) > 0) lo = m; else hi = m; }
      const ht = s ? (lo + hi) * 0.5 : t0; sd(ht);
      setHit(ht, ox + dx * ht, oy + dy * ht, oz + dz * ht, _HF[1], _HF[2], _HF[3], rm, rmo);
      if (r > 0) for (let k = 1; k < 4; k++) _H[k] -= _H[k + 3] * r;
      onHit(); return;
    }
    pD = d; pT = tc;
  }
}

export function createHeightfieldCollider(desc) {
  const hf = parseHF(desc), b = hf.b;
  return {
    _isHeightfieldCollider: true, _hf: hf, isAnalytic: !!hf.fn, cols: hf.fn ? 0 : hf.c, rows: hf.fn ? 0 : hf.r,
    bounds: frz({ minX: b[0], maxX: b[3], minY: b[1], maxY: b[4], minZ: b[2], maxZ: b[5] }),
    sample: (x, z) => (sampleHFLocal(hf, x, z) ? { height: _HF[0], normal: [_HF[1], _HF[2], _HF[3]] } : null),
    raycast(o, d, maxD = 1000) {
      const dl = hypot(d[0], d[1], d[2]); if (dl < EPS) return NO_HIT();
      let hit = false; castHF(hf, 0, 0, 0, null, 0, o[0], o[1], o[2], d[0] / dl, d[1] / dl, d[2] / dl, 0, 0, maxD, () => { hit = true; });
      return hit ? hitFrom(_H) : NO_HIT();
    },
  };
}

function castBvhRaw(b, tx, ty, tz, rm, rmo, ox, oy, oz, dx, dy, dz, L, r, maxT, onHit) {
  const isRay = r === 0 && L === 0, pd = r + L + 0.01; _capL = L;
  if (rm) { rotT(rm, rmo, ox - tx, oy - ty, oz - tz, _v0); rotT(rm, rmo, dx, dy, dz, _v1); setRay(_v0[0], _v0[1], _v0[2], _v1[0], _v1[1], _v1[2]); }
  else setRay(ox - tx, oy - ty, oz - tz, dx, dy, dz);
  const { positions: P, indices: I, bvhMin: mn, bvhMax: mx, triOrder: ord } = b;
  let bt = maxT, hit = false;
  walkBvhNodes(b, (ni) => { const o = ni * 3; return rayBox(mn[o] - pd, mn[o + 1] - pd, mn[o + 2] - pd, mx[o] + pd, mx[o + 1] + pd, mx[o + 2] + pd, bt); }, (s, e) => {
    for (let k = s; k < e; k++) {
      const ti = ord[k] * 3;
      if (isRay) { loadTri(P, I, ti, 0, 0, 0, null, 0); if (rayTri(bt) && _H[0] < bt) { bt = _H[0]; _HT.set(_H); hit = true; } }
      else { loadTri(P, I, ti, tx, ty, tz, rm, rmo); if (caSweep(ox, oy, oz, dx, dy, dz, r, bt, distCapTri) && _H[0] < bt) { bt = _H[0]; onHit(); } }
    }
  });
  if (isRay && hit) { setHit(bt, ox + dx * bt, oy + dy * bt, oz + dz * bt, _HT[4], _HT[5], _HT[6], rm, rmo); onHit(); }
}

function castAny(target, o, d, r, maxD, opts) {
  if (!target) return NO_HIT();
  if (r > 0 ? target.sphereCast : target.raycast) return r > 0 ? target.sphereCast(o, d, r, maxD, opts) : target.raycast(o, d, maxD, opts);
  if (target.bvhMin && target.positions) {
    const dl = hypot(d[0], d[1], d[2]); if (dl < EPS) return NO_HIT();
    let hit = false; _SW[0] = maxD + 1;
    castBvhRaw(target, 0, 0, 0, null, 0, o[0], o[1], o[2], d[0] / dl, d[1] / dl, d[2] / dl, 0, r, maxD, () => { if (_H[0] < _SW[0]) { _SW.set(_H); hit = true; } });
    return hit ? hitFrom(_SW) : NO_HIT();
  }
  throw new TypeError('Expected a SpatialWorld, PhysicsWorld, or TrimeshBVH.');
}
export const raycast = (target, origin, dir, maxDist = 1000, opts = {}) => castAny(target, origin, dir, 0, maxDist, opts);
export const sphereCast = (target, origin, dir, radius, maxDist = 1000, opts = {}) => castAny(target, origin, dir, max(1e-4, radius), maxDist, opts);

// ============================================================================
// 2. Fixed-Timestep Loop, Seeded RNG, Replay Recorder & Input Manager
// ============================================================================

export class FixedTimestepLoop {
  constructor(opts = {}) {
    const o = typeof opts === 'number' ? { fixedDt: opts } : (opts ?? {}), fdt = +(o.fixedDt ?? (1 / 60));
    if (!isFin(fdt) || fdt <= 0) throw new RangeError('Invalid fixedDt.');
    this.fixedDt = fdt; this.maxSubSteps = max(1, floor(+(o.maxSubSteps ?? 4)));
    this._c = typeof o.onTick === 'function' ? o.onTick : null;
    this._t = 0; this._a = 0; this._p = 1;
  }
  get tick() { return this._t; }
  get accumulator() { return this._a; }
  get alpha() { return this._p; }
  step(dt = this.fixedDt, cb = this._c) {
    if (dt < 0 || !isFin(dt)) return { subSteps: 0, tick: this._t, alpha: this._p };
    const f = this.fixedDt, m = this.maxSubSteps; let a = min(this._a + dt, f * m), subSteps = 0;
    while (a + 1e-12 >= f && subSteps < m) { cb?.(f, this._t); this._t++; a = max(0, a - f); subSteps++; }
    this._a = a; this._p = clamp(a / f, 0, 1);
    return { subSteps, tick: this._t, alpha: this._p };
  }
  reset() { this._t = 0; this._a = 0; this._p = 1; }
  snapshot() { return { schema: SIM_SCHEMA, fixedDt: this.fixedDt, tick: this._t, accumulator: this._a, alpha: this._p }; }
  restore(s) { chkSchema(s); this._t = s.tick | 0; this._a = +s.accumulator || 0; this._p = clamp(this._a / this.fixedDt, 0, 1); }
}
export const createFixedLoop = (opts = {}) => new FixedTimestepLoop(opts);
const mkWStep = (fixedDt, maxSubSteps, hasEv, onTick) => { const lp = new FixedTimestepLoop({ fixedDt, maxSubSteps }); return { lp, step: (dt = fixedDt) => { const events = hasEv() ? [] : EMPTY_EV; return { ...lp.step(dt, (f) => onTick(f, events)), events }; } }; };

export function createSeededRng(seed = 1) {
  let state = (seed >>> 0) || 1;
  const next = () => { state = (state + 0x6d2b79f5) >>> 0; let t = Math.imul(state ^ (state >>> 15), 1 | state); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return { get state() { return state; }, next, range: (a, b) => a + (b - a) * next(), int: (a, b) => floor(a + (b - a + 1) * next()), pick: (a) => (a?.length ? a[floor(next() * a.length)] : undefined), snapshot: () => ({ schema: SIM_SCHEMA, state }), restore(s) { chkSchema(s); state = (s.state >>> 0) || 1; } };
}
export const createDeterministicRNG = createSeededRng;

export function createReplayRecorder(opts = {}) {
  let frames = new Map(), meta = opts.meta ? { ...opts.meta } : {};
  const cl = (v) => (v && typeof v === 'object' ? structuredClone(v) : v);
  return {
    get length() { return frames.size; }, record: (t, i) => { frames.set(t | 0, cl(i)); }, getInput: (t) => (frames.has(t | 0) ? cl(frames.get(t | 0)) : null),
    hasTick: (t) => frames.has(t | 0), reset: () => { frames.clear(); },
    export: () => ({ schema: SIM_SCHEMA, meta: cl(meta), frames: [...frames.entries()].sort((a, b) => a[0] - b[0]).map(([tick, input]) => ({ tick, input: cl(input) })) }),
    import(d) { chkSchema(d); if (!isArr(d.frames)) throw new Error('Invalid replay data.'); frames = new Map(); meta = d.meta ? cl(d.meta) : {}; for (const f of d.frames) frames.set(f.tick | 0, cl(f.input)); },
  };
}

const DEF_ACT = { forward: ['KeyW', 'ArrowUp'], backward: ['KeyS', 'ArrowDown'], left: ['KeyA', 'ArrowLeft'], right: ['KeyD', 'ArrowRight'], jump: ['Space'], sprint: ['ShiftLeft', 'ShiftRight'], crouch: ['ControlLeft', 'KeyC'] };
export function createInputManager(target = null, opts = {}) {
  const host = target ?? (typeof window !== 'undefined' ? window : null), act = new Map(), dn = new Set(), pr = new Set(), rl = new Set();
  const bind = (a, k) => { act.set(String(a), new Set(isArr(k) ? k : [k])); };
  for (const [k, v] of Object.entries({ ...DEF_ACT, ...(opts.bindings ?? {}) })) bind(k, v);
  const ptr = { x: 0, y: 0, dx: 0, dy: 0, buttons: 0, wheel: 0 }; let disposed = false;
  const setKey = (code, isD) => { const k = String(code); if (isD) { if (!dn.has(k)) pr.add(k); dn.add(k); } else { if (dn.has(k)) rl.add(k); dn.delete(k); } };
  const setBtn = (e, on) => { const b = 1 << (e.button ?? 0); ptr.buttons = e.buttons ?? (on ? ptr.buttons | b : ptr.buttons & ~b); };
  const evs = [
    ['keydown', (e) => setKey(e.code || e.key, true)], ['keyup', (e) => setKey(e.code || e.key, false)],
    ['blur', () => { for (const k of dn) rl.add(k); dn.clear(); ptr.buttons = 0; }],
    ['pointermove', (e) => { const nx = +e.clientX || 0, ny = +e.clientY || 0; ptr.dx += isFin(e.movementX) ? e.movementX : nx - ptr.x; ptr.dy += isFin(e.movementY) ? e.movementY : ny - ptr.y; ptr.x = nx; ptr.y = ny; ptr.buttons = e.buttons ?? ptr.buttons; }],
    ['pointerdown', (e) => setBtn(e, true)], ['pointerup', (e) => setBtn(e, false)],
    ['wheel', (e) => { ptr.wheel += +e.deltaY || 0; }, { passive: true }],
  ];
  const listen = (m) => { if (host?.[m]) for (const [t, f, o] of evs) host[m](t, f, o); };
  listen('addEventListener');
  const chk = (s, k) => s.has(k) || [...(act.get(k) ?? [])].some((c) => s.has(c));
  const isDown = (k) => chk(dn, k), getAxis = (a, b) => (isDown(b) ? 1 : 0) - (isDown(a) ? 1 : 0);
  return {
    get disposed() { return disposed; }, bind, setKey,
    setPointer(p = {}) { for (const [k, v] of Object.entries(p)) if (k in ptr && v != null) ptr[k] = k === 'buttons' ? v | 0 : (k === 'x' || k === 'y' ? +v || 0 : ptr[k] + (+v || 0)); },
    isDown, wasPressed: (k) => chk(pr, k), wasReleased: (k) => chk(rl, k), getAxis,
    getMoveVector(b = {}) { const x = getAxis(b.left ?? 'left', b.right ?? 'right'), z = getAxis(b.forward ?? 'forward', b.backward ?? 'backward'), l = hypot(x, z); return l > 1 ? [x / l, z / l] : [x, z]; },
    getPointer: () => ({ ...ptr }), endFrame() { pr.clear(); rl.clear(); ptr.dx = ptr.dy = ptr.wheel = 0; },
    snapshot: () => ({ schema: SIM_SCHEMA, down: [...dn], pressed: [...pr], released: [...rl], pointer: { ...ptr } }),
    restore(s) { chkSchema(s); for (const [k, st] of [['down', dn], ['pressed', pr], ['released', rl]]) { st.clear(); for (const v of s[k] ?? []) st.add(v); } if (s.pointer) Object.assign(ptr, s.pointer); },
    dispose() { if (disposed) return; disposed = true; listen('removeEventListener'); dn.clear(); pr.clear(); rl.clear(); },
  };
}

// ============================================================================
// 3. Zero-Dependency Spatial World (Queries, BVH, Heightfields, Kinematics, Triggers)
// ============================================================================

export function createSpatialWorld(opts = {}) {
  const { fixedDt = 1 / 60, maxSubSteps = 4 } = opts, MK = [1, 2, 3, 3, 4, 4, 3, 3, 3, 9, 6];
  let cap = max(16, opts.maxBodies ?? 256), slotLimit = 0, activeCount = 0, nextId = 0, nextTrig = 0;
  let fl, lm, pos, prevPos, quat, prevQuat, linVel, angVel, sParam, rotM, aabb, activeStepEv = null;
  function grow(nc) {
    const prev = [fl, lm, pos, prevPos, quat, prevQuat, linVel, angVel, sParam, rotM, aabb];
    [fl, lm, pos, prevPos, quat, prevQuat, linVel, angVel, sParam, rotM, aabb] = MK.map((m, k) => {
      const b = new (k === 0 ? Uint16Array : k === 1 ? U32 : F32)(nc * m);
      if (prev[k]) b.set(prev[k]); return b;
    });
    cap = nc;
  }
  grow(cap);
  const sData = [], bIds = [], oIds = [], idMap = new Map(), free = [], triggers = [], trigMap = new Map(), trigCbs = [], ctrls = [];

  const isAct = (i) => (fl[i] & 1) !== 0, btOf = (i) => (fl[i] >> 3) & 3, stOf = (i) => (fl[i] >> 5) & 7;
  const slotOf = (id) => { const s = id == null ? undefined : idMap.get(typeof id === 'string' ? id : id.id); return s !== undefined && isAct(s) ? s : -1; };
  const hitAabb = (o6, x0, y0, z0, x1, y1, z1) => !(aabb[o6 + 3] < x0 || aabb[o6] > x1 || aabb[o6 + 4] < y0 || aabb[o6 + 1] > y1 || aabb[o6 + 5] < z0 || aabb[o6 + 2] > z1);
  const setVel = (id, lv, av) => { const i = slotOf(id); if (i >= 0) { lv && wN(linVel, i * 3, lv, 3); av && wN(angVel, i * 3, av, 3); } };
  const toLocal = (i, x, y, z, out) => { const o3 = i * 3; rotT(rotM, i * 9, x - pos[o3], y - pos[o3 + 1], z - pos[o3 + 2], out); };
  const bodyRec = (i) => ({ id: bIds[i], objectId: oIds[i], type: B_NAMES[btOf(i)], shape: S_NAMES[stOf(i)], pos: rN(pos, i * 3, 3), quat: rN(quat, i * 4, 4), linVel: rN(linVel, i * 3, 3), angVel: rN(angVel, i * 3, 3), layer: lm[i * 2], mask: lm[i * 2 + 1] });
  const clearAll = (dropSub) => { fl.fill(0); idMap.clear(); trigMap.clear(); free.length = triggers.length = sData.length = bIds.length = oIds.length = 0; slotLimit = activeCount = 0; if (dropSub) trigCbs.length = ctrls.length = 0; };

  function updateDerived(i) {
    const o3 = i * 3, o6 = i * 6, o9 = i * 9, st = stOf(i);
    qToM3(quat, i * 4, rotM, o9); _v1.set(pos.subarray(o3, o3 + 3));
    if (st === S_SPH) _v0.fill(sParam[o3]);
    else if (st === S_BOX) aabbExt(rotM, o9, sParam[o3], sParam[o3 + 1], sParam[o3 + 2], _v0);
    else if (st === S_CAP || st === S_CYL) {
      const r = sParam[o3], hh = sParam[o3 + 1], isC = st === S_CYL;
      for (let k = 0; k < 3; k++) { const u = rotM[o9 + 3 + k]; _v0[k] = abs(u) * hh + r * (isC ? sqrt(max(0, 1 - u * u)) : 1); }
    } else {
      const b = sData[i], hf = st === S_HF, mn = hf ? b.b : b.bvhMin, mx = hf ? b.b : b.bvhMax, mo = hf ? 3 : 0;
      rotW(rotM, o9, (mn[0] + mx[mo]) * 0.5, (mn[1] + mx[mo + 1]) * 0.5, (mn[2] + mx[mo + 2]) * 0.5, _v2);
      for (let k = 0; k < 3; k++) _v1[k] += _v2[k];
      aabbExt(rotM, o9, (mx[mo] - mn[0]) * 0.5, (mx[mo + 1] - mn[1]) * 0.5 + (hf ? 1e-3 : 0), (mx[mo + 2] - mn[2]) * 0.5, _v0);
    }
    for (let k = 0; k < 3; k++) { aabb[o6 + k] = _v1[k] - _v0[k]; aabb[o6 + 3 + k] = _v1[k] + _v0[k]; }
  }

  function setPose(i, p, q, tp) {
    const o3 = i * 3, o4 = i * 4;
    wN(pos, o3, p, 3); if (tp) wN(prevPos, o3, p, 3);
    if (q) { const nq = parseQ(q); wN(quat, o4, nq, 4); if (tp) wN(prevQuat, o4, nq, 4); }
    updateDerived(i);
  }

  function addBody(d = {}) {
    const { shName, st, sp } = mergeSpec(d), bt = BODY_TYPES[checkType(d.type, shName, SPATIAL_TYPES, 'static', true)];
    const id = nextKey(idMap, d.id, 'body', nextId++);
    const i = free.length ? free.pop() : slotLimit++; if (i >= cap) grow(cap * 2);
    const o3 = i * 3; sParam.fill(0, o3, o3 + 3); let payload = null;
    if (st === S_SPH) sParam[o3] = parseRad(sp);
    else if (st === S_BOX) wN(sParam, o3, parseHE(sp), 3);
    else if (st === S_CAP || st === S_CYL) wN(sParam, o3, parseRadHH(sp, st === S_CAP ? 0.35 : 0.5, st === S_CYL), 2);
    else if (st === S_HF) payload = parseHF(sp);
    else { const m = sp.mesh ?? sp; payload = m.bvhMin ? m : buildTrimeshBVH(m.positions, m.indices); }
    fl[i] = 1 | (bt << 3) | (st << 5); activeCount++; lm[i * 2] = (d.layer ?? 1) >>> 0; lm[i * 2 + 1] = (d.mask ?? ALL) >>> 0;
    wN(linVel, o3, d.linVel ?? d.velocity ?? Z3, 3); wN(angVel, o3, d.angVel ?? Z3, 3);
    sData[i] = payload; bIds[i] = id; oIds[i] = d.objectId != null ? String(d.objectId) : id; idMap.set(id, i);
    setPose(i, posOf(d), parseQ(d), true); return id;
  }

  function walkBvh(tmSlot, mnX, mnY, mnZ, mxX, mxY, mxZ, cb) {
    const b = sData[tmSlot], t3 = tmSlot * 3, tm = tmSlot * 9, tx = pos[t3], ty = pos[t3 + 1], tz = pos[t3 + 2];
    rotT(rotM, tm, (mnX + mxX) * 0.5 - tx, (mnY + mxY) * 0.5 - ty, (mnZ + mxZ) * 0.5 - tz, _v0);
    const hx = (mxX - mnX) * 0.5, hy = (mxY - mnY) * 0.5, hz = (mxZ - mnZ) * 0.5;
    for (let k = 0; k < 3; k++) _v1[k] = abs(rotM[tm + k * 3]) * hx + abs(rotM[tm + k * 3 + 1]) * hy + abs(rotM[tm + k * 3 + 2]) * hz;
    const { positions: P, indices: I, bvhMin: mn, bvhMax: mx, triOrder: ord } = b;
    walkBvhNodes(b, (ni) => { const o = ni * 3; for (let k = 0; k < 3; k++) if (mx[o + k] < _v0[k] - _v1[k] || mn[o + k] > _v0[k] + _v1[k]) return -1; return 0; }, (s, e) => {
      for (let k = s; k < e; k++) { loadTri(P, I, ord[k] * 3, tx, ty, tz, rotM, tm); if (cb(tmSlot) === false) return false; }
    });
  }

  let _swSlot = -1, _swR = 0, _swBody = 0, _dpMax = 0, _dpSlot = -1;
  const _dpV = f32(3), _dpP = f32(3);
  const recSwp = (slot) => { if (_H[0] < _SW[0]) { _SW.set(_H); _swSlot = slot; } };

  function distCapBody(px, py, pz) {
    const i = _swBody, o3 = i * 3, o9 = i * 9, st = stOf(i), bx = pos[o3], by = pos[o3 + 1], bz = pos[o3 + 2], p0 = sParam[o3], p1 = sParam[o3 + 1];
    rotT(rotM, o9, px - bx, py - by, pz - bz, _v0);
    const fn = st === S_BOX ? (x, y, z) => distPtBox(x, y, z, p0, p1, sParam[o3 + 2]) : st === S_CYL ? (x, y, z) => distPtCyl(x, y, z, p0, p1) : (x, y, z) => distPtCap(x, y, z, p0, st === S_CAP ? p1 : 0);
    _CD[0] = minSeg(fn, _v0[0], _v0[1], _v0[2], rotM[o9 + 1] * _capL, rotM[o9 + 4] * _capL, rotM[o9 + 7] * _capL);
    rotW(rotM, o9, _PB[0], _PB[1], _PB[2], _v2); rotW(rotM, o9, _PB[3], _PB[4], _PB[5], _v1);
    _CD[1] = bx + _v2[0]; _CD[2] = by + _v2[1]; _CD[3] = bz + _v2[2]; wN(_CD, 4, _v1, 3);
  }

  function boxHitsBody(i, cx, cy, cz, rm, hx, hy, hz, ex, ey, ez) {
    if (!hitAabb(i * 6, cx - ex, cy - ey, cz - ez, cx + ex, cy + ey, cz + ez)) return false;
    const o3 = i * 3, o9 = i * 9, st = stOf(i), bx = pos[o3], by = pos[o3 + 1], bz = pos[o3 + 2];
    if (st === S_SPH || st === S_CAP) {
      const hh = st === S_CAP ? sParam[o3 + 1] : 0, sx = rotM[o9 + 3] * hh, sy = rotM[o9 + 4] * hh, sz = rotM[o9 + 5] * hh;
      rotT(rm, 0, bx - sx - cx, by - sy - cy, bz - sz - cz, _v1); rotT(rm, 0, sx * 2, sy * 2, sz * 2, _v2);
      return minSeg((x, y, z) => distPtBox(x, y, z, hx, hy, hz), _v1[0], _v1[1], _v1[2], _v2[0], _v2[1], _v2[2]) <= sParam[o3];
    }
    if (st === S_BOX || st === S_CYL) {
      const e = st === S_BOX ? sParam.subarray(o3, o3 + 3) : [sParam[o3], sParam[o3 + 1], sParam[o3]];
      if (!obbOverlapsObb(cx, cy, cz, rm, [hx, hy, hz], bx, by, bz, rotM, o9, e)) return false;
      if (st === S_BOX) return true;
      toLocal(i, cx, cy, cz, _v1); return distPtCyl(_v1[0], _v1[1], _v1[2], sParam[o3], sParam[o3 + 1]) <= hypot(hx, hy, hz);
    }
    if (st === S_HF) { toLocal(i, cx, cy, cz, _v1); return sampleHFLocal(sData[i], _v1[0], _v1[2]) && _v1[1] - ey <= _HF[0]; }
    let hit = false;
    walkBvh(i, cx - ex, cy - ey, cz - ez, cx + ex, cy + ey, cz + ez, () => {
      for (let v = 0; v < 9; v += 3) { rotT(rm, 0, _T[v] - cx, _T[v + 1] - cy, _T[v + 2] - cz, _bv); _pl.set(_bv, v); }
      return triOverlapsAabb(hx, hy, hz) ? (hit = true, false) : true;
    });
    return hit;
  }

  const _bv = new Float64Array(3);
  function sphereHitsBody(i, cx, cy, cz, r) {
    if (!hitAabb(i * 6, cx - r, cy - r, cz - r, cx + r, cy + r, cz + r)) return false;
    const st = stOf(i);
    if (st !== S_HF && st !== S_TRI) { _capL = 0; _swBody = i; distCapBody(cx, cy, cz); return _CD[0] <= r; }
    if (st === S_HF) { toLocal(i, cx, cy, cz, _v1); return sampleHFClosest(sData[i], _v1[0], _v1[1], _v1[2]) <= r; }
    let hit = false;
    walkBvh(i, cx - r, cy - r, cz - r, cx + r, cy + r, cz + r, () => { closestPtTri(cx, cy, cz); return (cx - _TO[0]) ** 2 + (cy - _TO[1]) ** 2 + (cz - _TO[2]) ** 2 <= r * r ? (hit = true, false) : true; });
    return hit;
  }

  const ws = mkWStep(fixedDt, maxSubSteps, () => triggers.length > 0, (dt, events) => {
    prevPos.set(pos.subarray(0, slotLimit * 3)); prevQuat.set(quat.subarray(0, slotLimit * 4));
    for (let i = 0; i < slotLimit; i++) {
      if (!isAct(i) || btOf(i) !== B_KIN) continue;
      const o3 = i * 3, o4 = i * 4; let mv = false;
      if (linVel[o3] || linVel[o3 + 1] || linVel[o3 + 2]) { for (let k = 0; k < 3; k++) pos[o3 + k] += linVel[o3 + k] * dt; mv = true; }
      const wx = angVel[o3] * 0.5 * dt, wy = angVel[o3 + 1] * 0.5 * dt, wz = angVel[o3 + 2] * 0.5 * dt;
      if (wx || wy || wz) {
        const qx = quat[o4], qy = quat[o4 + 1], qz = quat[o4 + 2], qw = quat[o4 + 3];
        quat[o4] += wx * qw + wy * qz - wz * qy; quat[o4 + 1] += wy * qw + wz * qx - wx * qz; quat[o4 + 2] += wz * qw + wx * qy - wy * qx; quat[o4 + 3] -= wx * qx + wy * qy + wz * qz;
        normQ(quat, o4); mv = true;
      }
      if (mv) updateDerived(i);
    }
    activeStepEv = events; const nt = ws.lp.tick + 1;
    if (triggers.length) for (const tr of [...triggers]) {
      if (!trigMap.has(tr.id)) continue;
      const [tx, ty, tz] = tr.p, [hx, hy, hz] = tr.he; let ex = 0, ey = 0, ez = 0;
      if (tr.sh === S_BOX) { aabbExt(tr.rm, 0, hx, hy, hz, _v0); [ex, ey, ez] = _v0; }
      for (let i = 0; i < slotLimit; i++) {
        if (!isAct(i) || (!tr.is && btOf(i) === B_STAT) || (tr.m & lm[i * 2]) === 0) continue;
        stepTrig(tr, bIds[i], tr.sh === S_SPH ? sphereHitsBody(i, tx, ty, tz, tr.r) : boxHitsBody(i, tx, ty, tz, tr.rm, hx, hy, hz, ex, ey, ez), trigCbs, nt, events);
      }
    }
    activeStepEv = null;
  });

  function sweepCap(ox, oy, oz, L, r, dx, dy, dz, maxT, qM, ig) {
    _SW[0] = maxT + 1; _swSlot = -1; _capL = L; _swR = r; const pad = r + 0.01;
    for (let i = 0; i < slotLimit; i++) {
      if (!isAct(i) || (lm[i * 2] & qM) === 0 || ignored(bIds[i], ig)) continue;
      const o3 = i * 3, o6 = i * 6, o9 = i * 9, st = stOf(i), cm = min(maxT, _SW[0]);
      setRay(ox, oy, oz, dx, dy, dz);
      if (rayBox(aabb[o6] - pad, aabb[o6 + 1] - L - pad, aabb[o6 + 2] - pad, aabb[o6 + 3] + pad, aabb[o6 + 4] + pad, aabb[o6 + 5] + pad, cm) < 0) continue;
      if (st === S_HF) castHF(sData[i], pos[o3], pos[o3 + 1], pos[o3 + 2], rotM, o9, ox, oy, oz, dx, dy, dz, L, r, cm, () => recSwp(i));
      else if (st === S_TRI) castBvhRaw(sData[i], pos[o3], pos[o3 + 1], pos[o3 + 2], rotM, o9, ox, oy, oz, dx, dy, dz, L, r, cm, () => recSwp(i));
      else { _swBody = i; if (caSweep(ox, oy, oz, dx, dy, dz, r, cm, distCapBody)) recSwp(i); }
    }
    return _swSlot >= 0;
  }

  const recDep = (slot, pen, nx, ny, nz) => { if (pen > _dpMax) { _dpMax = pen; _dpSlot = slot; _dpV[0] = nx * pen; _dpV[1] = ny * pen; _dpV[2] = nz * pen; } };
  const depTri = (slot) => { distCapTri(_dpP[0], _dpP[1], _dpP[2]); recDep(slot, _swR - _CD[0], _CD[4], _CD[5], _CD[6]); };
  function depenCap(p, r, L, qM, ig, hits, skin = 0) {
    const tR = r + skin; _capL = L; _swR = tR;
    for (let pass = 0; pass < 4; pass++) {
      _dpMax = 0; _dpSlot = -1; const ox = p[0], oy = p[1] + r, oz = p[2], y0 = p[1] - skin, y1 = p[1] + L + 2 * r + skin;
      _dpP[0] = ox; _dpP[1] = oy; _dpP[2] = oz;
      for (let i = 0; i < slotLimit; i++) {
        if (!isAct(i) || (lm[i * 2] & qM) === 0 || ignored(bIds[i], ig) || !hitAabb(i * 6, ox - tR, y0, oz - tR, ox + tR, y1, oz + tR)) continue;
        const o3 = i * 3, o9 = i * 9, st = stOf(i);
        if (st === S_HF) {
          const hf = sData[i]; toLocal(i, ox, oy, oz, _v0);
          if (!hf.fn) {
            const pad = tR + L;
            for (let iz = cellIdx(_v0[2] - pad, hf.oz, hf.cz, hf.r), ez = cellIdx(_v0[2] + pad, hf.oz, hf.cz, hf.r); iz <= ez; iz++)
              for (let ix = cellIdx(_v0[0] - pad, hf.ox, hf.cx, hf.c), ex = cellIdx(_v0[0] + pad, hf.ox, hf.cx, hf.c); ix <= ex; ix++)
                forHFCellTris(hf, pos[o3], pos[o3 + 1], pos[o3 + 2], rotM, o9, ix, iz, () => depTri(i));
          } else {
            const dist = sampleHFClosest(hf, _v0[0], _v0[1], _v0[2]);
            if (dist < Infinity) { rotW(rotM, o9, _HF[1], _HF[2], _HF[3], _v2); recDep(i, tR - dist, _v2[0], _v2[1], _v2[2]); }
          }
        } else if (st === S_TRI) walkBvh(i, ox - tR, y0, oz - tR, ox + tR, y1, oz + tR, depTri);
        else { _swBody = i; distCapBody(ox, oy, oz); recDep(i, tR - _CD[0], _CD[4], _CD[5], _CD[6]); }
      }
      if (_dpMax <= 1e-5) break;
      p[0] += _dpV[0]; p[1] += _dpV[1]; p[2] += _dpV[2]; if (_dpSlot >= 0) hits?.add(bIds[_dpSlot]);
    }
  }

  const getBodyTransform = (id, alpha = 1, out = null) => { const i = slotOf(id); return i < 0 ? null : lerpTr(prevPos, i * 3, pos, i * 3, prevQuat, i * 4, quat, i * 4, alpha, out); };
  const qOv = (q, fn) => { const qM = (q?.mask ?? ALL) >>> 0, ig = q?.ignore ?? null, out = []; for (let i = 0; i < slotLimit; i++) if (isAct(i) && (lm[i * 2] & qM) !== 0 && !ignored(bIds[i], ig) && fn(i)) out.push(bIds[i]); return out; };
  const castQ = (o, d, r, maxD = 1000, q = {}) => { const dl = hypot(d[0], d[1], d[2]); return dl < EPS || !sweepCap(o[0], o[1], o[2], 0, r, d[0] / dl, d[1] / dl, d[2] / dl, maxD, (q.mask ?? ALL) >>> 0, q.ignore ?? null) ? NO_HIT() : hitFrom(_SW, bIds[_swSlot]); };

  function addTrigger(d = {}) {
    const id = nextKey(trigMap, d.id, 'trigger', nextTrig++), sn = d.shape ?? 'box';
    if (sn !== 'box' && sn !== 'sphere') throw new Error(`Unknown trigger shape "${sn}".`);
    const q = new F32(parseQ(d)), rm = f32(9); qToM3(q, 0, rm, 0);
    const tr = { id, sh: sn === 'sphere' ? S_SPH : S_BOX, sn, p: new F32(posOf(d)), q, rm, he: parseHE(d), r: parseRad(d), m: (d.mask ?? ALL) >>> 0, is: !!d.includeStatic, in: new Set() };
    triggers.push(tr); trigMap.set(id, tr); return id;
  }

  return mkWorldApi('spatial', fixedDt, ws, trigCbs, ctrls, setVel, castQ, (fn) => { for (let i = 0; i < slotLimit; i++) if (isAct(i)) fn(bIds[i], oIds[i], getBodyTransform); }, {
    get bodyCount() { return activeCount; },
    get soa() { return { flags: fl, pos, prevPos, quat, prevQuat, linVel, angVel, aabb }; },
    addBody, hasBody: (id) => slotOf(id) >= 0, getBodyTransform,
    removeBody(id) {
      const i = slotOf(id); if (i < 0) return false;
      const bid = bIds[i]; clearTrigBody(triggers, bid, trigCbs, ws.lp.tick, activeStepEv);
      fl[i] = 0; activeCount--; idMap.delete(bid); bIds[i] = oIds[i] = sData[i] = null; free.push(i); return true;
    },
    getBodyState(id) { const i = slotOf(id); return i < 0 ? null : bodyRec(i); },
    setBodyPosition(id, p, q, o) { const i = slotOf(id); if (i >= 0) setPose(i, p, q, o?.teleport ?? (btOf(i) !== B_KIN)); },
    addTrigger,
    removeTrigger(id) { const tr = trigMap.get(id); if (!tr) return false; trigMap.delete(id); const k = triggers.indexOf(tr); if (k >= 0) triggers.splice(k, 1); return true; },
    setTriggerPosition(id, p, q) { const tr = trigMap.get(id); if (!tr) return; wN(tr.p, 0, p, 3); if (q) { wN(tr.q, 0, parseQ(q), 4); qToM3(tr.q, 0, tr.rm, 0); } },
    overlapBox: (c, he, q) => qOv(q, (i) => boxHitsBody(i, c[0], c[1], c[2], _IDM, he[0], he[1], he[2], he[0], he[1], he[2])),
    overlapSphere: (c, r, q) => qOv(q, (i) => sphereHitsBody(i, c[0], c[1], c[2], r)),
    snapshot() {
      const bodies = [];
      for (let i = 0; i < slotLimit; i++) if (isAct(i)) {
        const st = stOf(i), o3 = i * 3, d = sData[i];
        const shape = { type: S_NAMES[st], ...(st === S_SPH ? { radius: sParam[o3] } : st === S_BOX ? { halfExtents: rN(sParam, o3, 3) } : st === S_CAP || st === S_CYL ? { radius: sParam[o3], halfHeight: sParam[o3 + 1] } : st === S_HF ? (d.fn ? { isAnalytic: true } : { heights: [...d.h], cols: d.c, rows: d.r, sizeX: d.sx, sizeZ: d.sz, originX: d.ox, originZ: d.oz }) : { positions: [...d.positions], indices: [...d.indices] }) };
        bodies.push({ ...bodyRec(i), shape, prevPos: rN(prevPos, o3, 3), prevQuat: rN(prevQuat, i * 4, 4) });
      }
      return { schema: SIM_SCHEMA, backend: 'spatial', tick: ws.lp.tick, accumulator: ws.lp.accumulator, bodies, triggers: triggers.map((tr) => ({ id: tr.id, shape: tr.sn, pos: [...tr.p], quat: [...tr.q], halfExtents: [...tr.he], radius: tr.r, mask: tr.m, includeStatic: tr.is, inside: [...tr.in] })), controllers: ctrls.map((c) => c.snapshot()) };
    },
    restore(s) {
      chkSchema(s);
      const savedFn = new Map(); for (let i = 0; i < slotLimit; i++) if (isAct(i) && stOf(i) === S_HF && sData[i]?.fn) savedFn.set(bIds[i], sData[i]);
      clearAll(false); ws.lp.restore(s);
      for (const sb of s.bodies ?? []) {
        let shape = sb.shape;
        if (shape?.type === 'heightfield' && shape.isAnalytic) { const ex = savedFn.get(sb.id); if (!ex) throw new Error(`Missing heightAt for "${sb.id}".`); shape = { type: 'heightfield', _hf: ex }; }
        addBody({ ...sb, shape });
        const idx = idMap.get(sb.id); if (idx !== undefined) { sb.prevPos && wN(prevPos, idx * 3, sb.prevPos, 3); sb.prevQuat && wN(prevQuat, idx * 4, sb.prevQuat, 4); }
      }
      for (const st of s.triggers ?? []) { addTrigger(st); const tr = trigMap.get(st.id); if (tr) for (const bid of st.inside ?? []) if (idMap.has(bid)) tr.in.add(bid); }
      restoreCtrls(ctrls, s.controllers);
    },
    dispose: () => clearAll(true),
    _sw: sweepCap, _dp: depenCap, _sr: () => [_SW[0], bIds[_swSlot], _SW[4], _SW[5], _SW[6]],
  });
}

// ============================================================================
// 4. First-Class Swept Capsule Character Controller (SIM-05, 06, 07, 14 Fixed)
// ============================================================================

export function createCharacterController(world, opts = {}) {
  if (!world?._sw || !world?._dp) throw new Error('createCharacterController() requires a SpatialWorld or Rapier PhysicsWorld with Capsule + castShape.');
  const { radius: r0 = 0.35, height: h0 = 1.8, maxSlopeDeg = 46, stepHeight: sH0 = 0.42, gravity: gravY = -22, jumpSpeed: jumpSpd = 7.8, coyoteTime: coyote = 0.12, skinWidth: skin = 0.005, mask = ALL, ignore: rawIg = null, syncBody: syncId = null } = opts;
  const radius = max(0.05, r0), height = max(radius * 2 + 0.01, h0), segLen = max(0, height - 2 * radius);
  const minNy = cos(maxSlopeDeg * Math.PI / 180), stepH = max(0, sH0), snapD = opts.snapDistance ?? max(stepH, 0.35), qM = mask >>> 0, defDt = world.fixedDt ?? (1 / 60);
  let ig = rawIg; if (syncId != null) { const s = new Set(typeof rawIg === 'string' ? [rawIg] : rawIg ?? []); s.add(String(syncId)); ig = s; }

  const p = new F32(posOf(opts)), v = f32(3), gn = new F32([0, 1, 0]), rem = f32(3), lastGP = f32(3);
  let grounded = false, onSlope = false, coyoteT = 0, extVx = 0, extVz = 0, gId = null, hasGP = false;

  const sweep = (mx, my, mz, hits, fx = p[0], fy = p[1], fz = p[2]) => { const d = hypot(mx, my, mz); if (d < 1e-7 || !world._sw(fx, fy + radius, fz, segLen, radius, mx / d, my / d, mz / d, d, qM, ig)) return null; const h = world._sr(); if (hits && h[1]) hits.add(h[1]); return h; };
  const addP = (x, y, z, s = 1) => { p[0] += x * s; p[1] += y * s; p[2] += z * s; };
  const pushOut = (h) => addP(h[2], h[3], h[4], skin - h[0] + 1e-4);
  const gPos = () => (gId && world.hasBody(gId) ? world.getBodyTransform(gId)?.pos : null);
  const clrG = () => { grounded = onSlope = hasGP = false; gId = null; };
  const setG = (nx, ny, nz, g = true, bid = gId) => { grounded = g; onSlope = ny < 0.999; gn[0] = nx; gn[1] = ny; gn[2] = nz; gId = g ? (bid ?? null) : null; };
  const setGH = (h, g = true) => setG(h[2], h[3], h[4], g, g ? h[1] : null);
  const clip3 = (a, nx, ny, nz) => { const d = a[0] * nx + a[1] * ny + a[2] * nz; if (d < 0) { a[0] -= nx * d; a[1] -= ny * d; a[2] -= nz * d; } };
  const dotP = (j3) => rem[0] * _pl[j3] + rem[1] * _pl[j3 + 1] + rem[2] * _pl[j3 + 2];
  const base = () => ({ position: [...p], velocity: [...v], grounded, onSlope, groundNormal: [...gn] });
  const mkRes = (steppedUp = false, hitBodies = []) => ({ ...base(), steppedUp, hitBodies });

  function tryStep(dx, dz, minFwd, hits) {
    const fl = hypot(dx, dz); if (stepH <= 1e-4 || fl <= 1e-6) return false;
    const fx = p[0], fy = p[1], fz = p[2], up = sweep(0, stepH + skin, 0), upD = up ? max(0, up[0] - skin) : stepH; if (upD <= 0.02) return false;
    const liftY = fy + upD, ux = dx / fl, uz = dz / fl, pLen = max(fl, 0.02);
    const fwd = sweep(ux * (pLen + skin), 0, uz * (pLen + skin), null, fx, liftY, fz), fwdC = fwd ? max(0, fwd[0] - skin) : pLen; if (fwdC <= minFwd + 1e-5 || fwdC < 1e-4) return false;
    const px = fx + ux * min(pLen, fwdC), pz = fz + uz * min(pLen, fwdC), dn = sweep(0, -(upD + skin + 0.02), 0, null, px, liftY, pz); if (!dn) return false;
    const landY = liftY - max(0, dn[0] - skin), climb = landY - fy; if (climb <= 1e-4 || climb > stepH + 0.01) return false;
    let wnx = dn[2], wny = dn[3], wnz = dn[4], ok = wny >= minNy;
    if (!ok && wny > 0.05) { const lip = world.raycast([px + ux * (radius + 0.02), liftY + 0.02, pz + uz * (radius + 0.02)], [0, -1, 0], upD + 0.04, { mask: qM, ignore: ig }); if (lip.hit && lip.normal[1] >= minNy && lip.point[1] - fy <= stepH + 0.01) { ok = true; [wnx, wny, wnz] = lip.normal; } }
    if (!ok) return false;
    if (dn[1]) hits.add(dn[1]);
    const adv = min(fl, fwdC); p[0] = fx + ux * adv; p[1] = landY; p[2] = fz + uz * adv; setG(wnx, wny, wnz, true, dn[1]); return true;
  }

  function move(wish, dt = defDt, mOpts = {}) {
    if (!isFin(dt) || dt <= 0) return mkRes();
    const hits = new Set(), wasG = grounded, gY = mOpts?.gravity !== undefined ? +mOpts.gravity : gravY; let steppedUp = false, jumped = false;

    const gp0 = grounded && hasGP ? gPos() : null;
    if (gp0) {
      const carry = (dx, dy, dz) => { const l = hypot(dx, dy, dz); if (l > 1e-7) { const ch = sweep(dx, dy, dz, hits); addP(dx, dy, dz, ch ? max(0, ch[0] - skin) / l : 1); } };
      const cdx = gp0[0] - lastGP[0], cdy = gp0[1] - lastGP[1], cdz = gp0[2] - lastGP[2];
      if (cdy > 0) carry(0, cdy, 0); carry(cdx, 0, cdz); if (cdy < 0) carry(0, cdy, 0);
      lastGP.set(gp0);
    }

    coyoteT = grounded ? coyote : max(0, coyoteT - dt);
    if (mOpts?.jump && (grounded || coyoteT > 0)) { v[1] = jumpSpd; clrG(); coyoteT = 0; jumped = true; }
    if (hypot(extVx, extVz) > 1e-4) { const dc = Math.exp((grounded && !jumped ? -10 : -1.5) * dt); extVx *= dc; extVz *= dc; if (hypot(extVx, extVz) < 1e-3) extVx = extVz = 0; }
    v[0] = (wish?.[0] || 0) + extVx; v[2] = (wish?.[2] || 0) + extVz;
    v[1] = gY === 0 ? (wish?.[1] || 0) : max(-50, (grounded && !jumped && v[1] < 0 ? 0 : v[1]) + gY * dt);
    world._dp(p, radius, segLen, qM, ig, hits, skin);

    rem[0] = v[0] * dt; rem[1] = 0; rem[2] = v[2] * dt; let pCnt = 0, triedStep = false;
    for (let it = 0; it < 5; it++) {
      const sl = hypot(rem[0], rem[1], rem[2]); if (sl <= 1e-6) break;
      const ps = (sl + skin) / sl, h = sweep(rem[0] * ps, rem[1] * ps, rem[2] * ps, hits);
      if (!h) { addP(rem[0], rem[1], rem[2]); break; }
      const adv = max(0, h[0] - skin);
      if (!triedStep && h[3] < minNy && (wasG || grounded || coyoteT > 0) && !jumped) {
        triedStep = true; if (tryStep(rem[0], rem[2], adv, hits)) { steppedUp = true; break; }
      }
      if (h[0] > skin) { const f = min(1, adv / sl), lf = 1 - f; addP(rem[0], rem[1], rem[2], f); rem[0] *= lf; rem[1] *= lf; rem[2] *= lf; } else pushOut(h);
      if (h[3] >= minNy && !jumped) setGH(h);
      let pnx = h[2], pny = h[3], pnz = h[4];
      if (pnx * pnx + pnz * pnz > 1e-6 && pny < minNy && (wasG || grounded) && !jumped) { const hl = hypot(pnx, pnz); pnx /= hl; pny = 0; pnz /= hl; }
      if (pCnt < 6) { _pl[pCnt * 3] = pnx; _pl[pCnt * 3 + 1] = pny; _pl[pCnt * 3 + 2] = pnz; pCnt++; }
      clip3(rem, pnx, pny, pnz);
      for (let j = 0; j < pCnt - 1; j++) if (dotP(j * 3) < -1e-5) {
        const j3 = j * 3, cx = _pl[j3 + 1] * pnz - _pl[j3 + 2] * pny, cy = _pl[j3 + 2] * pnx - _pl[j3] * pnz, cz = _pl[j3] * pny - _pl[j3 + 1] * pnx, c2 = cx * cx + cy * cy + cz * cz;
        if (c2 > 1e-6) { const k = (rem[0] * cx + rem[1] * cy + rem[2] * cz) / c2; rem[0] = cx * k; rem[1] = cy * k; rem[2] = cz * k; } else rem.fill(0);
        for (let q = 0; q < pCnt; q++) if (q !== j && q !== pCnt - 1 && dotP(q * 3) < -1e-5) { rem.fill(0); break; }
        break;
      }
    }

    const dy = v[1] * dt;
    if (abs(dy) > 1e-7) {
      const vh = sweep(0, dy >= 0 ? dy + skin : dy - skin, 0, hits);
      if (vh) {
        if (vh[0] > skin) p[1] += (dy >= 0 ? 1 : -1) * min(abs(dy), vh[0] - skin); else pushOut(vh);
        if (dy < 0 && vh[3] < minNy) { setGH(vh, false); clip3(v, vh[2], vh[3], vh[4]); } else { if (dy < 0) setGH(vh); v[1] = 0; }
      } else { p[1] += dy; if (!steppedUp) clrG(); }
    }
    if (wasG && !grounded && !jumped && v[1] <= 0 && snapD > 0) {
      const sh = sweep(0, -snapD, 0, hits);
      if (sh && sh[3] >= minNy) { if (sh[0] > skin) p[1] -= sh[0] - skin; setGH(sh); v[1] = 0; }
    }
    if (!grounded && !onSlope) { gn[0] = 0; gn[1] = 1; gn[2] = 0; }
    const gp1 = grounded ? gPos() : null;
    if (grounded) coyoteT = coyote;
    hasGP = !!gp1; if (hasGP) lastGP.set(gp1);
    if (syncId && world.hasBody(syncId)) world.setBodyPosition(syncId, [p[0], p[1] + height * 0.5, p[2]]);
    return mkRes(steppedUp, [...hits]);
  }

  const ctrl = {
    id: opts.id ?? null, radius, height,
    get position() { return [...p]; }, get velocity() { return [...v]; }, get grounded() { return grounded; },
    get onSlope() { return onSlope; }, get groundNormal() { return [...gn]; }, get coyoteTimer() { return coyoteT; },
    move,
    teleport(np) { p.set(np); v.fill(0); extVx = extVz = 0; gId = null; hasGP = false; },
    setVelocity(nv) { v.set(nv); extVx = nv[0] || 0; extVz = nv[2] || 0; if ((nv[1] || 0) > 0) clrG(); },
    snapshot: () => ({ schema: SIM_SCHEMA, id: ctrl.id, ...base(), coyoteTimer: coyoteT, extVel: [extVx, extVz], groundBodyId: gId, lastGroundPos: hasGP ? [...lastGP] : null }),
    restore(s) {
      if (!s) return;
      p.set(s.position); v.set(s.velocity); gn.set(s.groundNormal); grounded = !!s.grounded; onSlope = !!s.onSlope;
      coyoteT = +s.coyoteTimer || 0; [extVx = 0, extVz = 0] = s.extVel ?? []; gId = s.groundBodyId ?? null;
      hasGP = !!s.lastGroundPos; if (hasGP) lastGP.set(s.lastGroundPos);
    },
  };
  const idx = world._rc?.(ctrl) ?? 0; if (!ctrl.id) ctrl.id = `character_${idx}`;
  return ctrl;
}

// ============================================================================
// 5. First-Class Optional Rapier3D Physics World (@dimforge/rapier3d-compat)
// ============================================================================

export function createRapierPhysicsWorld(RAPIER, opts = {}) {
  if (!RAPIER?.World) throw new Error('createRapierPhysicsWorld() requires initialized @dimforge/rapier3d-compat.');
  const { fixedDt = 1 / 60, maxSubSteps = 4 } = opts, IDQ = { x: 0, y: 0, z: 0, w: 1 };
  const v3 = (a) => ({ x: a[0] || 0, y: a[1] || 0, z: a[2] || 0 }), q4 = (q) => ({ x: q[0], y: q[1], z: q[2], w: q[3] });
  const a3 = (o) => (o ? [o.x, o.y, o.z] : [0, 0, 0]), a4 = (o) => [o.x, o.y, o.z, o.w];
  const key = (id) => (typeof id === 'string' ? id : id?.id), hOf = (x, fb) => x?.handle ?? x?.h ?? fb;
  const packG = (l, m) => ((((l & 0xffff) << 16) | (m & 0xffff)) >>> 0);

  const gravity = new F32(opts.gravity ?? [0, -9.81, 0]);
  let rW = new RAPIER.World(v3(gravity)); if ('timestep' in rW) rW.timestep = fixedDt;
  const bodies = new Map(), colId = new Map(), trigs = new Map(), cbs = [], ctrls = [], rbOf = (id) => bodies.get(key(id))?.rb;
  const setVel = (id, lv, av) => { const rb = rbOf(id); if (rb) { lv && rb.setLinvel?.(v3(lv), true); av && rb.setAngvel?.(v3(av), true); } };
  const setTR = (rb, p, q) => { rb.setTranslation?.(v3(p), true); if (q) rb.setRotation?.(q4(q), true); };
  const readTR = (rb, po, qo) => { wN(po, 0, a3(rb.translation()), 3); wN(qo, 0, a4(rb.rotation()), 4); };
  const clrMaps = () => { bodies.clear(); colId.clear(); trigs.clear(); };
  let nB = 0, nT = 0, activeStepEv = null, _rSwp = [Infinity, null, 0, 1, 0];

  function mkEntry(id, d, sensor) {
    const { shName, sp } = mergeSpec(d), defTp = sensor ? 'static' : (shName === 'heightfield' || shName === 'trimesh' ? 'static' : 'dynamic');
    const tp = sensor ? 'static' : checkType(d.type, shName, B_NAMES, defTp, false), C = RAPIER.ColliderDesc, D = RAPIER.RigidBodyDesc;
    const { linearDamping: ld, angularDamping: ad, restitution: re, friction: fr, mass, linVel: lv, velocity: vel, angVel: av, lockRotation: lr, objectId: oid } = d;
    const rbd = tp === 'static' || (!sensor && mass === 0) ? D.fixed() : tp === 'kinematic' ? D.kinematicPositionBased() : D.dynamic();
    const p = posOf(d), q = parseQ(d);
    rbd.setTranslation?.(p[0] || 0, p[1] || 0, p[2] || 0); rbd.setRotation?.(q4(q));
    ld != null && rbd.setLinearDamping?.(ld); ad != null && rbd.setAngularDamping?.(ad);
    d.canSleep === false && rbd.setCanSleep?.(false); (d.ccd || d.enableCcd) && rbd.setCcdEnabled?.(true);
    if (lr === true) rbd.lockRotations?.();
    else if (isArr(lr)) (rbd.enabledRotations ?? rbd.setEnabledRotations)?.call(rbd, !lr[0], !lr[1], !lr[2]);

    let cd;
    if (shName === 'sphere') cd = C.ball(parseRad(sp));
    else if (shName === 'box') cd = C.cuboid(...parseHE(sp));
    else if (shName === 'capsule' || shName === 'cylinder') { const isC = shName === 'cylinder', [r, hh] = parseRadHH(sp, isC ? 0.5 : 0.35, isC); if (!C[shName]) throw new Error('Rapier lacks ' + shName); cd = C[shName](hh, r); }
    else if (shName === 'trimesh') { const m = sp.mesh ?? sp, { pos, idx } = parseTri(m?.positions, m?.indices); cd = C.trimesh(pos, idx); }
    else {
      const hf = parseHF(sp); if (hf.fn) throw new Error('Rapier heightfields require grid heights/data.');
      const cm = f32(hf.c * hf.r); for (let z = 0; z < hf.r; z++) for (let x = 0; x < hf.c; x++) cm[x * hf.r + z] = hf.h[z * hf.c + x];
      cd = C.heightfield(hf.r - 1, hf.c - 1, cm, { x: hf.sx, y: 1, z: hf.sz });
    }
    const isSensor = !!(sensor || d.sensor || d.isSensor), layer = (d.layer ?? 1) >>> 0, mask = (d.mask ?? ALL) >>> 0;
    re != null && cd.setRestitution?.(re); fr != null && cd.setFriction?.(fr);
    mass > 0 && cd.setMass?.(mass); isSensor && cd.setSensor?.(true); cd.setCollisionGroups?.(packG(layer, mask));
    const rb = rW.createRigidBody(rbd), col = rW.createCollider(cd, rb);
    if (!sensor) { (lv ?? vel) && rb.setLinvel?.(v3(lv ?? vel), true); av && rb.setAngvel?.(v3(av), true); }
    const m = { id, objectId: oid != null ? String(oid) : id, type: tp, shape: shName, layer, mask, isSensor, mass: tp === 'dynamic' ? (mass ?? 1) : 0, friction: fr ?? 0.5, restitution: re ?? 0.2 };
    return { m, rb, col, pp: new F32(p), pq: new F32(q), rh: hOf(rb, null), ch: hOf(col, null) };
  }

  function getBodyTransform(id, alpha = 1, out = null) {
    const r = bodies.get(key(id)); if (!r) return null;
    readTR(r.rb, _v1, _qT); return lerpTr(r.pp, 0, _v1, 0, r.pq, 0, _qT, 0, alpha, out);
  }

  function mkFlt(q = {}) {
    const qM = q?.mask !== undefined ? (q.mask >>> 0) : null, ig = q?.ignore ?? null, single = typeof ig === 'string' ? bodies.get(ig) : null;
    const pred = (col) => { const bid = colId.get(col?.handle); if (!bid) return !col?.isSensor?.(); if (ignored(bid, ig)) return false; if (qM !== null) { const e = bodies.get(bid); if (e && (e.m.layer & qM) === 0) return false; } return true; };
    return [undefined, qM !== null ? packG(0xffff, qM) : undefined, single?.col, single?.rb, pred];
  }

  function rCast(o3, d3, maxT, shape, q) {
    const fa = mkFlt(q), res = shape ? rW.castShape?.(o3, IDQ, d3, shape, 0, maxT, true, ...fa) : rW.castRayAndGetNormal(new RAPIER.Ray(o3, d3), maxT, true, ...fa);
    if (!res || (res.collider && !fa[4](res.collider))) return null;
    const n = res.normal1 ?? res.normal ?? { x: 0, y: 1, z: 0 };
    return [res.timeOfImpact ?? res.toi ?? res.time_of_impact, colId.get(res.collider?.handle) ?? null, n.x, n.y, n.z, res.witness1];
  }

  function cast(o, d, r, maxD = 1000, q = {}) {
    const l = hypot(d[0], d[1], d[2]); if (l < EPS) return NO_HIT();
    const dx = d[0] / l, dy = d[1] / l, dz = d[2] / l, h = rCast(v3(o), { x: dx, y: dy, z: dz }, maxD, r > 0 ? new RAPIER.Ball(r) : null, q);
    return h ? HIT(h[1], h[0], h[5] ? a3(h[5]) : [o[0] + dx * h[0], o[1] + dy * h[0], o[2] + dz * h[0]], [h[2], h[3], h[4]]) : NO_HIT();
  }

  const ovShape = (c, sh, q = {}) => { const fa = mkFlt(q), out = []; rW.intersectionsWithShape?.(v3(c), IDQ, sh, (col) => { if (fa[4](col)) { const id = colId.get(col.handle); if (id) out.push(id); } return true; }, ...fa); return out; };
  function rSweepCap(ox, oy, oz, L, r, dx, dy, dz, maxT, qM, ig) {
    const h = rCast({ x: ox, y: oy + L * 0.5, z: oz }, { x: dx, y: dy, z: dz }, maxT, new RAPIER.Capsule(L * 0.5, r), { mask: qM, ignore: ig });
    if (!h) return false;
    _rSwp = h; return true;
  }
  function rDepenCap(p, r, L, qM, ig, hits, skin = 0) {
    const ids = ovShape([p[0], p[1] + r + L * 0.5, p[2]], new RAPIER.Capsule(L * 0.5, r + skin), { mask: qM, ignore: ig });
    if (!ids.length) return;
    for (const id of ids) hits?.add(id);
    if (rSweepCap(p[0], p[1] + r + 0.05, p[2], L, r, 0, -1, 0, 0.1, qM, ig)) { const lift = max(0, 0.05 - _rSwp[0] + skin); if (lift > 1e-5) p[1] += lift; }
  }

  const at = (id, m, v, pt) => { const rb = rbOf(id); rb && (pt ? rb[m + 'AtPoint']?.(v3(v), v3(pt), true) : rb[m]?.(v3(v), true)); };
  const ws = mkWStep(fixedDt, maxSubSteps, () => trigs.size > 0, (_, events) => {
    for (const r of bodies.values()) readTR(r.rb, r.pp, r.pq);
    rW.step(); activeStepEv = events;
    if (trigs.size && rW.intersectionPair) {
      const nt = ws.lp.tick + 1;
      for (const tr of [...trigs.values()]) if (trigs.has(tr.id)) for (const r of [...bodies.values()]) {
        if (!bodies.has(r.m.id) || (!tr.is && r.m.type === 'static') || (tr.mk & r.m.layer) === 0) continue;
        stepTrig(tr, r.m.id, !!rW.intersectionPair(tr.col, r.col), cbs, nt, events);
      }
    }
    activeStepEv = null;
  });

  const api = mkWorldApi('rapier', fixedDt, ws, cbs, ctrls, setVel, cast, (fn) => { for (const r of bodies.values()) fn(r.m.id, r.m.objectId, getBodyTransform); }, {
    gravity, get bodyCount() { return bodies.size; }, get rawWorld() { return rW; },
    setGravity(g) { wN(gravity, 0, g, 3); if (rW && 'gravity' in rW) rW.gravity = v3(gravity); },
    addBody(d = {}) { const id = nextKey(bodies, d.id, 'body', nB++), e = mkEntry(id, d, false); bodies.set(id, e); if (e.col?.handle != null) colId.set(e.col.handle, id); return id; },
    removeBody(id) { const r = bodies.get(key(id)); if (!r) return false; clearTrigBody(trigs.values(), r.m.id, cbs, ws.lp.tick, activeStepEv); colId.delete(r.col?.handle); rW.removeRigidBody?.(r.rb); return bodies.delete(r.m.id); },
    hasBody: (id) => bodies.has(key(id)), getBodyTransform,
    getBodyState(id) {
      const r = bodies.get(key(id)); if (!r) return null;
      return { ...r.m, pos: a3(r.rb.translation()), quat: a4(r.rb.rotation()), linVel: a3(r.rb.linvel?.()), angVel: a3(r.rb.angvel?.()), awake: r.m.type === 'dynamic' ? !r.rb.isSleeping?.() : false, mass: r.rb.mass ? +r.rb.mass() : r.m.mass };
    },
    setBodyPosition(id, p, q, o) {
      const r = bodies.get(key(id)); if (!r) return; const tp = o?.teleport ?? (r.m.type !== 'kinematic'), nq = q ? parseQ(q) : null, rb = r.rb;
      if (r.m.type === 'kinematic' && !tp && rb.setNextKinematicTranslation) { rb.setNextKinematicTranslation(v3(p)); nq && rb.setNextKinematicRotation?.(q4(nq)); } else setTR(rb, p, nq);
      if (tp) { wN(r.pp, 0, p, 3); if (nq) wN(r.pq, 0, nq, 4); }
    },
    applyImpulse: (id, j, pt) => at(id, 'applyImpulse', j, pt), applyForce: (id, f, pt) => at(id, 'addForce', f, pt),
    wakeBody: (id) => rbOf(id)?.wakeUp?.(), sleepBody: (id) => rbOf(id)?.sleep?.(), isSleeping: (id) => !!rbOf(id)?.isSleeping?.(),
    addTrigger(d = {}) { const id = nextKey(trigs, d.id, 'trigger', nT++); trigs.set(id, { id, ...mkEntry(id, d, true), mk: (d.mask ?? ALL) >>> 0, is: !!d.includeStatic, in: new Set() }); return id; },
    removeTrigger(id) { const tr = trigs.get(id); if (!tr) return false; rW.removeRigidBody?.(tr.rb); return trigs.delete(id); },
    setTriggerPosition(id, p, q) { const tr = trigs.get(id); if (!tr) return; const nq = q ? parseQ(q) : null; setTR(tr.rb, p, nq); wN(tr.pp, 0, p, 3); if (nq) wN(tr.pq, 0, nq, 4); },
    overlapBox: (c, he, q) => ovShape(c, new RAPIER.Cuboid(he[0], he[1], he[2]), q), overlapSphere: (c, r, q) => ovShape(c, new RAPIER.Ball(r), q),
    snapshot() {
      let ord = 0; const pk = (x) => ({ rh: hOf(x.rb, x.rh), ch: hOf(x.col, x.ch), o: ord++, pp: [...x.pp], pq: [...x.pq] });
      return {
        schema: SIM_SCHEMA, backend: 'rapier', tick: ws.lp.tick, accumulator: ws.lp.accumulator, gravity: [...gravity],
        bodies: [...bodies.values()].map((r) => ({ ...r.m, ...pk(r) })),
        triggers: [...trigs.values()].map((t) => ({ id: t.id, mask: t.mk, includeStatic: t.is, ...pk(t), inside: [...t.in] })),
        controllers: ctrls.map((c) => c.snapshot()), raw: rW?.takeSnapshot ? [...rW.takeSnapshot()] : null,
      };
    },
    restore(s) {
      chkSchema(s); ws.lp.restore(s); if (s.gravity) wN(gravity, 0, s.gravity, 3);
      if (s.raw && RAPIER.World.restoreSnapshot) {
        rW?.free?.(); rW = RAPIER.World.restoreSnapshot(new Uint8Array(s.raw)); if ('timestep' in rW) rW.timestep = fixedDt;
        let list = isArr(rW.bodies) ? rW.bodies : null; if (!list && rW.forEachRigidBody) { list = []; rW.forEachRigidBody((b) => list.push(b)); }
        const rebind = (x) => {
          const rb = (x.rh != null && rW.getRigidBody?.(x.rh)) || list?.[x.o];
          if (!rb) return null;
          const col = (x.ch != null && rW.getCollider?.(x.ch)) || (rb.numColliders?.() > 0 && rb.collider?.(0)) || { handle: hOf(rb, x.ch) };
          return { rb, col, rh: hOf(rb, x.rh), ch: hOf(col, x.ch), pp: new F32(x.pp ?? Z3), pq: new F32(x.pq ?? IQ) };
        };
        clrMaps();
        for (const sb of s.bodies ?? []) { const b = rebind(sb); if (!b) continue; const { rh, ch, o, pp, pq, ...m } = sb; bodies.set(m.id, { m, ...b }); if (b.col?.handle != null) colId.set(b.col.handle, m.id); }
        for (const st of s.triggers ?? []) { const b = rebind(st); if (!b) continue; trigs.set(st.id, { id: st.id, ...b, mk: st.mask ?? ALL, is: !!st.includeStatic, in: new Set(st.inside ?? []) }); }
      }
      restoreCtrls(ctrls, s.controllers);
    },
    dispose() { rW?.free?.(); rW = null; clrMaps(); cbs.length = ctrls.length = 0; },
  });
  if (typeof RAPIER.Capsule === 'function' && typeof rW.castShape === 'function') { api._sw = rSweepCap; api._dp = rDepenCap; api._sr = () => _rSwp; }
  return api;
}

export const createRapierAdapter = createRapierPhysicsWorld;

export function createPhysicsWorld(optsOrRapier = {}, maybeOpts = {}) {
  if (optsOrRapier?.World) return createRapierPhysicsWorld(optsOrRapier, maybeOpts);
  const rapier = optsOrRapier?.rapier ?? optsOrRapier?.RAPIER;
  if (rapier?.World) return createRapierPhysicsWorld(rapier, optsOrRapier);
  throw new Error('createPhysicsWorld() requires @dimforge/rapier3d-compat: npm i @dimforge/rapier3d-compat, await RAPIER.init(), pass { rapier: RAPIER }. For zero-dep queries use createSpatialWorld().');
}

export function attachRapierPhysics(RAPIER, sceneOrOpts, viewerOrOpts = null, maybeOpts = {}) {
  const isCfg = sceneOrOpts && typeof sceneOrOpts === 'object' && ('scene' in sceneOrOpts || 'viewer' in sceneOrOpts) && !isArr(sceneOrOpts.objects);
  const scene = isCfg ? sceneOrOpts.scene : sceneOrOpts;
  const isV = typeof viewerOrOpts?.updateTransform === 'function';
  const viewer = isCfg ? sceneOrOpts.viewer : (isV ? viewerOrOpts : viewerOrOpts?.viewer);
  const world = createRapierPhysicsWorld(RAPIER, isCfg ? sceneOrOpts : (isV ? maybeOpts : (viewerOrOpts ?? {})));
  world.sync = (alpha = 1) => (scene ? world.syncToScene(scene, alpha, viewer) : 0);
  return world;
}
