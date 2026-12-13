// @gelatin/engine/sim — Zero-dependency spatial queries (BVH trimesh, 2D-DDA heightfield,
// raycast, sphereCast, overlaps, exact triggers), fixed-timestep loop, input manager,
// deterministic RNG/replay, swept-capsule character controller, and first-class optional
// @dimforge/rapier3d-compat rigid-body physics adapter.
// Conventions: right-handed Y-up metres, [x, y, z, w] quaternions, column-major mat4.

import { createPRNG, warnUnknownKeys } from '../core/index.mjs';

const frz = Object.freeze, isFin = Number.isFinite, isArr = Array.isArray, F32 = Float32Array, U32 = Uint32Array, I32 = Int32Array, f32 = (n) => new F32(n);
const { min, max, abs, sqrt, hypot, sin, cos, ceil, floor } = Math;

export const SIM_SCHEMA = 'gelatin.sim.v1';
export const BODY_TYPES = frz({ static: 0, dynamic: 1, kinematic: 2 });
export const SHAPE_TYPES = frz({ sphere: 0, box: 1, capsule: 2, heightfield: 3, trimesh: 4, cylinder: 5 });

const B_STAT = 0, B_KIN = 2, S_SPH = 0, S_BOX = 1, S_CAP = 2, S_HF = 3, S_TRI = 4, S_CYL = 5;
const EPS = 1e-8, ALL = 0xffffffff, Z3 = [0, 0, 0], IQ = [0, 0, 0, 1], EMPTY_EV = frz([]);
const B_NAMES = frz(['static', 'dynamic', 'kinematic']);
const S_NAMES = frz(['sphere', 'box', 'capsule', 'heightfield', 'trimesh', 'cylinder']);
const NO_HIT = () => ({ hit: false, bodyId: null, distance: Infinity, point: null, normal: null });
const HIT = (bodyId, distance, point, normal) => ({ hit: true, bodyId, distance, point, normal });
const hitFrom = (a) => HIT(null, a[0], [a[1], a[2], a[3]], [a[4], a[5], a[6]]);
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const cellIdx = (v, o, c, n) => clamp(floor((v - o) / c), 0, n - 2);
const invD = (x) => (abs(x) > 1e-12 ? 1 / x : 1e12);
const rN = (a, o, n) => [...a.subarray(o, o + n)];
const wN = (a, o, v, n) => { for (let k = 0; k < n; k++) a[o + k] = v[k] || 0; };
const anyN = (a) => a[0] !== 0 || a[1] !== 0 || a[2] !== 0;

// Every saved state says what made it, so one kind can never be loaded as another.
const stamp = (kind, data) => ({ schema: SIM_SCHEMA, kind, ...data });
const chkSnap = (s, kind) => { if (s?.schema !== SIM_SCHEMA || s.kind !== kind) throw new Error(`Expected a "${kind}" snapshot, got ${s?.schema === SIM_SCHEMA ? `"${s.kind}"` : 'something that is not a gelatin snapshot'}.`); };
const subList = (a, cb) => { a.push(cb); return () => { const k = a.indexOf(cb); if (k >= 0) a.splice(k, 1); }; };

// Ids are strings everywhere. Numbers and `{ id }` objects are accepted and mean the same id.
const keyOf = (id) => String(id !== null && typeof id === 'object' ? id.id : id);
const idSet = (ig) => (ig == null ? null : new Set((typeof ig === 'object' && typeof ig[Symbol.iterator] === 'function' ? [...ig] : [ig]).map(keyOf)));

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

// Input checks. Everything that comes from outside the module passes through one of these.
const show = (v) => (v?.length > 8 ? `${v.length} of them` : v !== null && typeof v === 'object' && v.length ? `[${[...v].join(', ')}]` : String(v));
const bad = (who, name, want, v) => { throw new RangeError(`${who}: ${name} must be ${want}, got ${show(v)}.`); };
function vec(v, who, name, n = 3) {
  let ok = isArr(v) || ArrayBuffer.isView(v);
  for (let k = 0; ok && k < n; k++) ok = isFin(v[k]);
  return ok ? v : bad(who, name, `${n} finite numbers`, v);
}
const num = (v, who, name, lo = -Infinity) => (isFin(v) && v >= lo ? v : bad(who, name, lo === 0 ? 'a finite number, 0 or more' : 'a finite number', v));
const pos1 = (v, who, name) => (isFin(v) && v > 0 ? v : bad(who, name, 'a finite number above 0', v));
const count = (v, who, name) => (Number.isInteger(v) && v > 0 ? v : bad(who, name, 'a whole number above 0', v));
const bits = (v, who, name) => (Number.isInteger(v) && v >= -(2 ** 31) && v < 2 ** 32 ? v >>> 0 : bad(who, name, 'a 32-bit whole number', v));
function chkKeys(d, keys, who) {
  if (!d || typeof d !== 'object') bad(who, 'the description', 'an object', d);
  const un = warnUnknownKeys(d, keys, who); // prints the closest valid name
  if (un.length) throw new TypeError(`${who}: unknown key "${un.join('", "')}" (valid: ${[...keys].join(', ')}).`);
}
function chkRay(o, d, maxD, who) {
  vec(o, who, 'origin'); vec(d, who, 'direction');
  if (!(maxD >= 0)) bad(who, 'maxDist', '0 or more', maxD);
  const l = hypot(d[0], d[1], d[2]); return l < EPS ? 0 : l;
}

function parseQ(v, who, out = _qT) {
  if (v == null) wN(out, 0, IQ, 4);
  else if (v.length === 3) {
    const [rx, ry, rz] = vec(v, who, 'rotation');
    const cx = cos(rx * 0.5), sx = sin(rx * 0.5), cy = cos(ry * 0.5), sy = sin(ry * 0.5), cz = cos(rz * 0.5), sz = sin(rz * 0.5);
    out[0] = sx * cy * cz + cx * sy * sz; out[1] = cx * sy * cz - sx * cy * sz; out[2] = cx * cy * sz - sx * sy * cz; out[3] = cx * cy * cz + sx * sy * sz;
  } else {
    vec(v, who, 'rotation', 4); if (hypot(v[0], v[1], v[2], v[3]) < EPS) bad(who, 'rotation', 'a quaternion that is not all zeros', v);
    wN(out, 0, v, 4);
  }
  normQ(out, 0); return out;
}
const poseOf = (d, who) => ({ pos: [...vec(d.pos ?? d.position ?? Z3, who, 'pos')].slice(0, 3), quat: [...parseQ(d.quat ?? d.rotation ?? d.rot, who)] });

function qToM3(q, qo, m, mo) {
  const x = q[qo], y = q[qo + 1], z = q[qo + 2], w = q[qo + 3], x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2, yy = y * y2, yz = y * z2, zz = z * z2, wx = w * x2, wy = w * y2, wz = w * z2;
  m[mo] = 1 - yy - zz; m[mo + 1] = xy + wz; m[mo + 2] = xz - wy;
  m[mo + 3] = xy - wz; m[mo + 4] = 1 - xx - zz; m[mo + 5] = yz + wx;
  m[mo + 6] = xz + wy; m[mo + 7] = yz - wx; m[mo + 8] = 1 - xx - yy;
}

/** Move a pose on by a linear and an angular velocity for `dt` seconds. */
function drift(p, po, q, qo, lv, lo, av, ao, dt) {
  for (let k = 0; k < 3; k++) p[po + k] += lv[lo + k] * dt;
  const w = hypot(av[ao], av[ao + 1], av[ao + 2]); if (!w) return;
  const s = sin(w * dt * 0.5) / w, c = cos(w * dt * 0.5), wx = av[ao] * s, wy = av[ao + 1] * s, wz = av[ao + 2] * s;
  const qx = q[qo], qy = q[qo + 1], qz = q[qo + 2], qw = q[qo + 3];
  q[qo] = c * qx + wx * qw + wy * qz - wz * qy; q[qo + 1] = c * qy + wy * qw + wz * qx - wx * qz;
  q[qo + 2] = c * qz + wz * qw + wx * qy - wy * qx; q[qo + 3] = c * qw - wx * qx - wy * qy - wz * qz;
  normQ(q, qo);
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

function syncSceneList(scene, aOrV, mv, w) {
  const objs = isArr(scene) ? scene : scene?.objects; if (!objs) return 0;
  const map = new Map(); for (let i = 0; i < objs.length; i++) if (objs[i]?.id != null) map.set(String(objs[i].id), [objs[i], i]);
  const isV = typeof aOrV?.updateTransform === 'function', isObj = aOrV && typeof aOrV === 'object';
  const alpha = isObj ? (isV ? 1 : (aOrV.alpha ?? 1)) : (aOrV ?? 1), viewer = isObj ? (isV ? aOrV : (aOrV.viewer ?? mv)) : mv, ut = viewer?.updateTransform;
  let n = 0;
  w.each((id, oid) => {
    const hit = map.get(oid) ?? map.get(id); if (!hit) return;
    w.transform(id, alpha, _tr);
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

// The half of a world that does not depend on the backend: ids, input checks, triggers, queries, stepping, saving.
// `w` supplies the rest: bodies, motion and shape tests.
function mkWorld(backend, opts, w) {
  const lp = new FixedTimestepLoop(opts), fixedDt = lp.fixedDt, trigs = new Map(), cbs = [], ctrls = [], lost = new Set(), made = { body: 0, trigger: 0 };
  let queue = [], events = null; // trigger results of the running tick that still have to be reported

  const newId = (has, raw, kind) => {
    if (raw != null) { const id = keyOf(raw); if (has(id)) throw new Error(`Duplicate ${kind} id "${id}".`); return id; }
    let id; do id = `${kind}_${made[kind]++}`; while (has(id)); return id;
  };
  const once = (msg) => { if (!lost.has(msg)) { lost.add(msg); console?.warn?.(`[Gelatin4] ${msg}`); } };
  // An edit to a body that is not there does nothing, and says so once.
  const known = (id, has, ids, fn) => {
    const k = keyOf(id); if (has(k)) return k;
    if (!lost.has(fn + k)) { lost.add(fn + k); warnUnknownKeys({ [k]: 1 }, ids(), `${fn} ids`); }
    return null;
  };
  const body = (id, fn) => known(id, w.has, w.ids, fn), hasTrig = (id) => trigs.has(id);

  function fire(type, triggerId, bodyId) {
    const ev = { type, triggerId, bodyId, tick: lp.tick + (events ? 1 : 0) };
    events?.push(ev); for (const fn of [...cbs]) fn(ev);
  }
  function tick(dt, evs) {
    w.tick(dt); if (!trigs.size) return;
    // Work out every overlap first. Listeners may then add, move or remove anything.
    queue = [];
    for (const tr of trigs.values()) {
      const now = new Set(w.overlap(tr, (layer, type) => (layer & tr.mask) !== 0 && (tr.includeStatic || type !== 'static')));
      for (const id of now) queue.push({ tr, id, type: tr.inside.has(id) ? 'stay' : 'enter' });
      for (const id of tr.inside) if (!now.has(id)) queue.push({ tr, id, type: 'exit' });
    }
    events = evs;
    try {
      for (const q of queue) {
        if (!q.id || trigs.get(q.tr.id) !== q.tr) continue;
        if (q.type === 'exit') q.tr.inside.delete(q.id); else q.tr.inside.add(q.id);
        fire(q.type, q.tr.id, q.id);
      }
    } finally { events = null; queue = []; }
  }

  const queryOf = (q, who) => {
    if (q) for (const k in q) if (k !== 'mask' && k !== 'ignore') chkKeys(q, ['mask', 'ignore'], who);
    return [bits(q?.mask ?? ALL, who, 'mask'), idSet(q?.ignore)];
  };
  const cast = (o, d, r, maxD, q, who) => {
    const l = chkRay(o, d, maxD, who), [m, ig] = queryOf(q, who), h = l ? w.sweep(o[0], o[1], o[2], 0, r, d[0] / l, d[1] / l, d[2] / l, maxD, m, ig) : null;
    return h ? HIT(h[1], h[0], [h[5], h[6], h[7]], [h[2], h[3], h[4]]) : NO_HIT();
  };
  const overlap = (vol, q, who) => { const [m, ig] = queryOf(q, who); return w.overlap(vol, (layer, _, id, sensor) => !sensor && (layer & m) !== 0 && !ig?.has(id)); };
  const setVel = (id, lv, av, fn) => { const k = body(id, fn); if (k !== null) w.setVel(k, lv && vec(lv, fn, 'linear velocity'), av && vec(av, fn, 'angular velocity')); };

  function addTrigger(d = {}) {
    const id = newId(hasTrig, d?.id, 'trigger'), who = `addTrigger("${id}")`;
    chkKeys(d, TRIGGER_KEYS, who);
    const shape = d.shape ?? 'box'; if (shape !== 'box' && shape !== 'sphere') throw new Error(`${who}: unknown shape "${shape}" (valid: box, sphere).`);
    const tr = { id, shape, ...poseOf(d, who), halfExtents: null, radius: 0, mask: bits(d.mask ?? ALL, who, 'mask'), includeStatic: !!d.includeStatic, inside: new Set(), rm: f32(9) };
    if (shape === 'sphere') tr.radius = pos1(d.radius ?? 0.5, who, 'radius'); else tr.halfExtents = parseHE(d, who);
    qToM3(tr.quat, 0, tr.rm, 0); trigs.set(id, tr); return id;
  }

  return Object.defineProperties({
    backend, fixedDt, get tick() { return lp.tick; },
    addBody(d = {}) { const b = parseBody(d, newId(w.has, d?.id, 'body'), backend === 'rapier'); w.add(b); return b.id; },
    hasBody: (id) => w.has(keyOf(id)),
    removeBody(id) {
      const k = keyOf(id); if (!w.has(k)) return false;
      w.remove(k); // gone before anyone hears about it, so a listener cannot remove it twice
      for (const q of queue) if (q.id === k) q.id = null;
      for (const tr of [...trigs.values()]) if (tr.inside.delete(k)) fire('exit', tr.id, k);
      return true;
    },
    getBodyTransform: (id, alpha = 1, out = null) => w.transform(keyOf(id), alpha, out),
    getBodyState: (id) => w.state(keyOf(id)),
    setBodyPosition(id, p, q, o) {
      const who = 'setBodyPosition()', k = body(id, who); if (k === null) return;
      w.place(k, vec(p, who, 'position'), q ? parseQ(q, who) : null, o?.teleport);
    },
    setLinearVelocity: (id, v) => setVel(id, v, null, 'setLinearVelocity()'), setAngularVelocity: (id, v) => setVel(id, null, v, 'setAngularVelocity()'),
    setBodyVelocity: (id, lv, av) => setVel(id, lv, av, 'setBodyVelocity()'),
    addTrigger, removeTrigger: (id) => trigs.delete(keyOf(id)),
    setTriggerPosition(id, p, q) {
      const who = 'setTriggerPosition()', k = known(id, hasTrig, () => trigs.keys(), who); if (k === null) return;
      const tr = trigs.get(k); wN(tr.pos, 0, vec(p, who, 'position'), 3); if (q) { wN(tr.quat, 0, parseQ(q, who), 4); qToM3(tr.quat, 0, tr.rm, 0); }
    },
    onTrigger: (cb) => subList(cbs, cb),
    step(dt = fixedDt) {
      const evs = trigs.size ? [] : EMPTY_EV;
      w.begin?.(dt, lp); return { ...lp.step(dt, (f) => tick(f, evs)), events: evs };
    },
    raycast: (o, d, maxD = 1000, q = null) => cast(o, d, 0, maxD, q, 'raycast()'),
    sphereCast: (o, d, r, maxD = 1000, q = null) => cast(o, d, max(1e-4, num(r, 'sphereCast()', 'radius', 0)), maxD, q, 'sphereCast()'),
    overlapBox(c, he, q) {
      const who = 'overlapBox()', h = vec(he, who, 'halfExtents'); for (let k = 0; k < 3; k++) num(h[k], who, 'halfExtents', 0);
      return overlap({ pos: vec(c, who, 'center'), quat: IQ, rm: _IDM, halfExtents: h }, q, who);
    },
    overlapSphere: (c, r, q) => overlap({ pos: vec(c, 'overlapSphere()', 'center'), halfExtents: null, radius: num(r, 'overlapSphere()', 'radius', 0) }, q, 'overlapSphere()'),
    syncToScene: (scene, a, v) => syncSceneList(scene, a, v, w),
    snapshot: () => stamp(backend, {
      tick: lp.tick, accumulator: lp.accumulator, made: { ...made }, ...w.save(),
      triggers: [...trigs.values()].map(({ rm, ...tr }) => ({ ...tr, pos: [...tr.pos], quat: [...tr.quat], halfExtents: tr.halfExtents && [...tr.halfExtents], inside: [...tr.inside] })),
      controllers: ctrls.map((c) => c.snapshot()),
    }),
    restore(s) {
      chkSnap(s, backend); w.load(s); lp._set(s.tick, s.accumulator); Object.assign(made, s.made); trigs.clear(); queue.length = 0;
      for (const tr of s.triggers) { const rm = f32(9); qToM3(tr.quat, 0, rm, 0); trigs.set(tr.id, { ...tr, pos: [...tr.pos], quat: [...tr.quat], inside: new Set(tr.inside), rm }); }
      for (const sc of s.controllers) {
        const c = ctrls.find((x) => x.id === sc.id);
        if (c) c.restore(sc); else once(`restore(): no character controller "${sc.id}" in this world, so its saved state was skipped.`);
      }
    },
    dispose() { w.clear(); trigs.clear(); cbs.length = ctrls.length = 0; },
    _body: body, _once: once, _sw: w.sweep, _dp: w.depen, _rc: (c) => ctrls.push(c) - 1,
  }, Object.getOwnPropertyDescriptors(w.api));
}

// Body descriptions. Both worlds read them here and nowhere else.
const BODY_KEYS = ['id', 'objectId', 'type', 'shape', 'pos', 'position', 'quat', 'rotation', 'rot', 'linVel', 'velocity', 'angVel', 'layer', 'mask'];
const RIGID_KEYS = ['mass', 'restitution', 'friction', 'linearDamping', 'angularDamping', 'canSleep', 'ccd', 'enableCcd', 'sensor', 'isSensor', 'lockRotation'];
const HF_KEYS = ['type', 'heightfield', 'heights', 'data', 'cols', 'rows', 'side', 'sizeX', 'sizeZ', 'size', 'originX', 'originZ', 'heightAt', 'bounds', 'normalEps'];
const SHAPE_KEYS = [['radius'], ['halfExtents', 'size'], ['radius', 'halfHeight', 'height'], HF_KEYS, ['mesh', 'positions', 'indices'], ['radius', 'halfHeight', 'height']];
const TRIGGER_KEYS = ['id', 'shape', 'pos', 'position', 'quat', 'rotation', 'rot', 'halfExtents', 'size', 'radius', 'mask', 'includeStatic'];

function parseBody(d, id, rigid) {
  const who = `addBody("${id}")`, sh = d?.shape, nested = sh !== null && typeof sh === 'object', shape = nested ? sh.type : (sh ?? 'box'), st = S_NAMES.indexOf(shape);
  if (st < 0) throw new Error(`${who}: unknown shape "${shape}" (valid: ${S_NAMES.join(', ')}).`);
  chkKeys(d, [...BODY_KEYS, ...(rigid ? RIGID_KEYS : []), ...SHAPE_KEYS[st]], who);
  if (nested) chkKeys(sh, ['type', ...SHAPE_KEYS[st]], `${who}.shape`);

  const solid = st !== S_HF && st !== S_TRI, types = rigid ? B_NAMES : ['static', 'kinematic'];
  let type = d.type ?? (rigid && solid ? 'dynamic' : 'static');
  if (!types.includes(type)) throw new Error(type === 'dynamic' ? `${who}: createSpatialWorld() has no dynamic bodies. Use createPhysicsWorld({ rapier: RAPIER }).` : `${who}: unknown body type "${type}" (valid: ${types.join(', ')}).`);
  if (type === 'dynamic' && !solid) throw new Error(`${who}: a ${shape} cannot be dynamic. Use a static or kinematic body.`);

  // `dim` is the shape's own sizes, `data` its terrain or triangles, `reach` the radius around the body's origin that holds all of it.
  const sp = nested ? { ...d, ...sh } : d; let dim = [0, 0, 0], data = null, reach = 0;
  if (st === S_SPH) reach = dim[0] = pos1(sp.radius ?? 0.5, who, 'radius');
  else if (st === S_BOX) { dim = parseHE(sp, who); reach = hypot(...dim); }
  else if (st === S_HF) { data = parseHF(sp, who); const b = data.b; reach = hypot(max(-b[0], b[3]), max(-b[1], b[4]), max(-b[2], b[5])); }
  else if (st === S_TRI) {
    const m = sp.mesh ?? sp; data = m.bvhMin ? m : parseTri(m.positions, m.indices, who);
    for (let k = 0, P = data.positions; k < P.length; k += 3) reach = max(reach, hypot(P[k], P[k + 1], P[k + 2]));
  } else {
    const cap = st === S_CAP, r = pos1(sp.radius ?? (cap ? 0.35 : 0.5), who, 'radius');
    const hh = sp.halfHeight ?? (sp.height == null ? 0.5 : cap ? max(0, pos1(sp.height, who, 'height') * 0.5 - r) : sp.height * 0.5);
    dim = [r, cap ? num(hh, who, 'halfHeight', 0) : pos1(hh, who, 'halfHeight'), 0]; reach = cap ? r + hh : hypot(r, hh);
  }

  const b = {
    id, objectId: d.objectId != null ? keyOf(d.objectId) : id, st, dim, data, reach, ...poseOf(d, who),
    linVel: [...vec(d.linVel ?? d.velocity ?? Z3, who, 'linVel')], angVel: [...vec(d.angVel ?? Z3, who, 'angVel')],
    layer: bits(d.layer ?? 1, who, 'layer'), mask: bits(d.mask ?? ALL, who, 'mask'),
  };
  if (rigid) {
    for (const k of ['mass', 'restitution', 'friction', 'linearDamping', 'angularDamping']) if (d[k] != null) b[k] = num(d[k], who, k, 0);
    if (b.mass === 0 && type === 'dynamic') type = 'static'; // a body with no mass cannot be pushed, so it is reported as what it is
    const lr = d.lockRotation ?? false; if (typeof lr !== 'boolean' && !(isArr(lr) && lr.length === 3)) bad(who, 'lockRotation', 'true, false or three of them', lr);
    Object.assign(b, { canSleep: d.canSleep !== false, ccd: !!(d.ccd ?? d.enableCcd), sensor: !!(d.sensor ?? d.isSensor), lock: isArr(lr) ? lr : [lr, lr, lr] });
  }
  return Object.assign(b, { type });
}

function parseHE(sp, who) {
  const name = sp.halfExtents != null ? 'halfExtents' : 'size', v = sp[name] ?? 1, k = name === 'size' ? 0.5 : 1;
  return (typeof v === 'number' ? [v, v, v] : [...vec(v, who, name)].slice(0, 3)).map((x) => pos1(x, who, name) * k);
}
function parseTri(positions, indices, who) {
  if (!positions?.length || positions.length % 3) bad(who, 'positions', 'a list of x, y, z numbers', positions);
  const pos = positions instanceof F32 ? positions : new F32(positions), n = pos.length / 3;
  for (let i = 0; i < pos.length; i++) if (!isFin(pos[i])) bad(who, `positions[${i}]`, 'a finite number', pos[i]);
  if (indices) for (let i = 0; i < indices.length; i++) if (!(indices[i] >= 0 && indices[i] < n)) bad(who, `indices[${i}]`, `a vertex number below ${n}`, indices[i]);
  const idx = indices ? (indices instanceof U32 ? indices : new U32(indices)) : U32.from({ length: n }, (_, i) => i);
  if (idx.length % 3) bad(who, 'the number of indices', 'a multiple of 3', idx.length);
  return { positions: pos, indices: idx };
}

function triN() {
  const e1x = _T[3] - _T[0], e1y = _T[4] - _T[1], e1z = _T[5] - _T[2], e2x = _T[6] - _T[0], e2y = _T[7] - _T[1], e2z = _T[8] - _T[2];
  const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x, l = hypot(nx, ny, nz);
  if (l < EPS) return false;
  _TN[0] = nx / l; _TN[1] = ny / l; _TN[2] = nz / l; return true;
}

function setPB(cx, cy, cz, lx, ly, lz) {
  const rx = lx - cx, ry = ly - cy, rz = lz - cz, d = hypot(rx, ry, rz);
  _PB[0] = cx; _PB[1] = cy; _PB[2] = cz;
  if (d > 1e-6) { _PB[3] = rx / d; _PB[4] = ry / d; _PB[5] = rz / d; } else { _PB[3] = 0; _PB[4] = 1; _PB[5] = 0; }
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
  const rd = hypot(lx, lz), dr = rd - r, dy = abs(ly) - hh, nx = rd > EPS ? lx / rd : 1, nz = rd > EPS ? lz / rd : 0, sy = ly >= 0 ? 1 : -1;
  // The normal comes from which face is nearest, not from the gap between the two points: at a hit that gap is only rounding error.
  let a = max(dr, 0), b = max(dy, 0), d = hypot(a, b);
  if (d > 0) { a /= d; b /= d; } else { d = max(dr, dy); a = dr > dy ? 1 : 0; b = 1 - a; }
  const pr = a > 0 ? r : rd;
  _PB[0] = nx * pr; _PB[1] = b > 0 ? sy * hh : ly; _PB[2] = nz * pr; _PB[3] = nx * a; _PB[4] = sy * b; _PB[5] = nz * a;
  return d;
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

/**
 * Box against upright cylinder, exact. `c` is the box centre and `m` its axes (rows), both in cylinder space.
 * Cuts the box to the cylinder's height, then asks whether what is left comes within `r` of the axis.
 */
function boxHitsCyl(c, m, hx, hy, hz, r, hh) {
  const P = [], pts = [];
  for (let i = 0; i < 8; i++) {
    const x = i & 1 ? hx : -hx, y = i & 2 ? hy : -hy, z = i & 4 ? hz : -hz, v = [0, 0, 0];
    for (let k = 0; k < 3; k++) v[k] = c[k] + m[k] * x + m[3 + k] * y + m[6 + k] * z;
    P.push(v); if (abs(v[1]) <= hh) pts.push([v[0], v[2]]);
  }
  for (let i = 0; i < 8; i++) for (const b of [1, 2, 4]) if (!(i & b)) for (const y of [-hh, hh]) {
    const A = P[i], B = P[i | b], da = A[1] - y, db = B[1] - y;
    if (da * db < 0) { const t = da / (da - db); pts.push([A[0] + (B[0] - A[0]) * t, A[2] + (B[2] - A[2]) * t]); }
  }
  // Distance from the axis to the flat outline of those points. Its edges are among the point pairs.
  let outside = pts.length === 0;
  for (const [px, pz] of pts) {
    let edge = true;
    for (const [qx, qz] of pts) {
      const ux = qx - px, uz = qz - pz, l2 = ux * ux + uz * uz, t = l2 > 0 ? clamp(-(px * ux + pz * uz) / l2, 0, 1) : 0;
      if (hypot(px + ux * t, pz + uz * t) <= r) return true;
      if (px * qz - pz * qx < 0) edge = false;
    }
    outside ||= edge; // every point lies on one side of the line through the axis and this one
  }
  return !outside;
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

export function buildTrimeshBVH(positions, indices = null) { return mkBVH(parseTri(positions, indices, 'buildTrimeshBVH()')); }
function mkBVH({ positions: pos, indices: idx }) {
  const triCount = (idx.length / 3) | 0, maxN = max(1, triCount * 2);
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

function parseHF(d, who) {
  const dh = d.heightfield;
  if (dh?._hf) return dh._hf;
  if (dh && !isArr(dh)) chkKeys(dh, HF_KEYS, `${who}.heightfield`);
  const s = dh && !isArr(dh) ? { ...d, ...dh } : (dh ?? d);
  if (typeof s.heightAt === 'function') {
    const b = s.bounds ?? {}, M = 1e4, k = ['minX', 'minY', 'minZ', 'maxX', 'maxY', 'maxZ'];
    chkKeys(b, k, `${who}.bounds`);
    return { fn: s.heightAt, eps: pos1(s.normalEps ?? 0.02, who, 'normalEps'), b: k.map((n, i) => num(b[n] ?? (i < 3 ? -M : M), who, `bounds.${n}`)) };
  }
  const sz = s.size, [heights, c0, r0, sx0, sz0, ox0, oz0] = isArr(s) ? s : [s.heights ?? s.data, s.cols ?? s.side, s.rows ?? s.side, s.sizeX ?? (typeof sz === 'number' ? sz : sz?.[0]), s.sizeZ ?? (typeof sz === 'number' ? sz : sz?.[1]), s.originX, s.originZ];
  if (!heights?.length) bad(who, 'heights', 'a list of numbers', heights);
  const c = c0 ?? Math.round(sqrt(heights.length)), r = r0 ?? heights.length / c;
  if (!(Number.isInteger(c) && Number.isInteger(r) && c > 1 && r > 1 && heights.length === c * r)) throw new RangeError(`${who}: ${heights.length} heights do not fill a grid of ${c} columns by ${r} rows (each must be 2 or more).`);
  const sx = pos1(sx0 ?? (c - 1), who, 'sizeX'), sz1 = pos1(sz0 ?? sx, who, 'sizeZ');
  const ox = num(ox0 ?? -sx * 0.5, who, 'originX'), oz = num(oz0 ?? -sz1 * 0.5, who, 'originZ'), h = heights instanceof F32 ? heights : new F32(heights);
  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < h.length; i++) { const v = h[i]; if (!isFin(v)) bad(who, `heights[${i}]`, 'a finite number', v); if (v < minY) minY = v; if (v > maxY) maxY = v; }
  return { fn: null, h, c, r, sx, sz: sz1, ox, oz, cx: sx / (c - 1), cz: sz1 / (r - 1), b: [ox, minY, oz, ox + sx, maxY, oz + sz1] };
}

// ponytail: a `heightAt` surface is tested as a 24 x 24 patch over the queried area, so bumps narrower than 1/24 of it can be missed.
const HF_PATCH = 24;
function patchOf(hf, x0, z0, x1, z1) {
  const b = hf.b, c = HF_PATCH + 1, ox = max(x0, b[0]), oz = max(z0, b[2]), cx = (min(x1, b[3]) - ox) / HF_PATCH, cz = (min(z1, b[5]) - oz) / HF_PATCH;
  if (!(cx > 0 && cz > 0)) return null;
  const h = f32(c * c); for (let k = 0; k < h.length; k++) h[k] = hf.fn(ox + (k % c) * cx, oz + floor(k / c) * cz);
  return { h, c, r: c, ox, oz, cx, cz };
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
  if (!desc?._hf && !isArr(desc)) chkKeys(desc, HF_KEYS, 'createHeightfieldCollider()');
  const hf = isArr(desc) ? parseHF({ heightfield: desc }, 'createHeightfieldCollider()') : parseHF(desc, 'createHeightfieldCollider()'), b = hf.b;
  return {
    _isHeightfieldCollider: true, _hf: hf, isAnalytic: !!hf.fn, cols: hf.fn ? 0 : hf.c, rows: hf.fn ? 0 : hf.r,
    bounds: frz({ minX: b[0], maxX: b[3], minY: b[1], maxY: b[4], minZ: b[2], maxZ: b[5] }),
    sample: (x, z) => (sampleHFLocal(hf, x, z) ? { height: _HF[0], normal: [_HF[1], _HF[2], _HF[3]] } : null),
    raycast(o, d, maxD = 1000) {
      const dl = chkRay(o, d, maxD, 'raycast()'); if (!dl) return NO_HIT();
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
    const dl = chkRay(o, d, maxD, 'raycast()'); if (!dl) return NO_HIT();
    let hit = false; _SW[0] = maxD + 1;
    castBvhRaw(target, 0, 0, 0, null, 0, o[0], o[1], o[2], d[0] / dl, d[1] / dl, d[2] / dl, 0, r, maxD, () => { if (_H[0] < _SW[0]) { _SW.set(_H); hit = true; } });
    return hit ? hitFrom(_SW) : NO_HIT();
  }
  throw new TypeError('Expected a SpatialWorld, PhysicsWorld, or TrimeshBVH.');
}
export const raycast = (target, origin, dir, maxDist = 1000, opts = {}) => castAny(target, origin, dir, 0, maxDist, opts);
export const sphereCast = (target, origin, dir, radius, maxDist = 1000, opts = {}) => castAny(target, origin, dir, max(1e-4, num(radius, 'sphereCast()', 'radius', 0)), maxDist, opts);

// ============================================================================
// 2. Fixed-Timestep Loop, Seeded RNG, Replay Recorder & Input Manager
// ============================================================================

export class FixedTimestepLoop {
  constructor(opts = {}) {
    const o = typeof opts === 'number' ? { fixedDt: opts } : (opts ?? {}), who = 'fixed loop';
    this.fixedDt = pos1(o.fixedDt ?? (1 / 60), who, 'fixedDt'); this.maxSubSteps = count(o.maxSubSteps ?? 4, who, 'maxSubSteps');
    this._c = typeof o.onTick === 'function' ? o.onTick : null;
    this._t = 0; this._a = 0; this._p = 1;
  }
  get tick() { return this._t; }
  get accumulator() { return this._a; }
  get alpha() { return this._p; }
  step(dt = this.fixedDt, cb = this._c) {
    if (!(num(dt, 'step()', 'dt') > 0)) return { subSteps: 0, tick: this._t, alpha: this._p };
    const f = this.fixedDt, m = this.maxSubSteps; let a = min(this._a + dt, f * m), subSteps = 0;
    while (a + 1e-12 >= f && subSteps < m) { cb?.(f, this._t); this._t++; a = max(0, a - f); subSteps++; }
    this._a = a; this._p = clamp(a / f, 0, 1);
    return { subSteps, tick: this._t, alpha: this._p };
  }
  reset() { this._t = 0; this._a = 0; this._p = 1; }
  snapshot() { return stamp('loop', { fixedDt: this.fixedDt, tick: this._t, accumulator: this._a, alpha: this._p }); }
  restore(s) { chkSnap(s, 'loop'); this._set(s.tick, s.accumulator); }
  _set(tick, acc) { this._t = tick; this._a = acc; this._p = clamp(acc / this.fixedDt, 0, 1); }
}
export const createFixedLoop = (opts = {}) => new FixedTimestepLoop(opts);

// The engine's one random generator (`createPRNG`), plus saving and loading.
// ponytail: restore() replays the draws, about 5 ms per million. Save the state itself if createPRNG ever exposes it.
export function createSeededRng(seed = 1) {
  let from = seed, draws = 0, rng = createPRNG(seed);
  const next = () => { draws++; return rng.next(); };
  return {
    next, range: (a, b) => a + (b - a) * next(), int: (a, b) => floor(a + (b - a + 1) * next()), pick: (a) => (a?.length ? a[floor(next() * a.length)] : undefined),
    snapshot: () => stamp('rng', { seed: from, draws }),
    restore(s) { chkSnap(s, 'rng'); from = s.seed; rng = createPRNG(from); for (draws = 0; draws < s.draws;) next(); },
  };
}

export function createReplayRecorder(opts = {}) {
  let frames = new Map(), meta = opts.meta ? { ...opts.meta } : {};
  const cl = (v) => (v && typeof v === 'object' ? structuredClone(v) : v);
  return {
    get length() { return frames.size; }, record: (t, i) => { frames.set(t | 0, cl(i)); }, getInput: (t) => (frames.has(t | 0) ? cl(frames.get(t | 0)) : null),
    hasTick: (t) => frames.has(t | 0), reset: () => { frames.clear(); },
    export: () => stamp('replay', { meta: cl(meta), frames: [...frames.entries()].sort((a, b) => a[0] - b[0]).map(([tick, input]) => ({ tick, input: cl(input) })) }),
    import(d) { chkSnap(d, 'replay'); if (!isArr(d.frames)) throw new Error('Invalid replay data.'); frames = new Map(); meta = d.meta ? cl(d.meta) : {}; for (const f of d.frames) frames.set(f.tick | 0, cl(f.input)); },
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
    snapshot: () => stamp('input', { down: [...dn], pressed: [...pr], released: [...rl], pointer: { ...ptr } }),
    restore(s) { chkSnap(s, 'input'); for (const [k, st] of [['down', dn], ['pressed', pr], ['released', rl]]) { st.clear(); for (const v of s[k] ?? []) st.add(v); } if (s.pointer) Object.assign(ptr, s.pointer); },
    dispose() { if (disposed) return; disposed = true; listen('removeEventListener'); dn.clear(); pr.clear(); rl.clear(); },
  };
}

// ============================================================================
// 3. Zero-Dependency Spatial World (Queries, BVH, Heightfields, Kinematics, Triggers)
// ============================================================================

export function createSpatialWorld(opts = {}) {
  chkKeys(opts, ['fixedDt', 'maxSubSteps', 'maxBodies'], 'createSpatialWorld()');
  const MK = [1, 2, 3, 3, 4, 4, 3, 3, 3, 9, 6], ACTIVE = 1, PLACED = 2; // PLACED: moved by hand since the last tick, so `prev*` already holds where it came from
  let cap = max(16, count(opts.maxBodies ?? 256, 'createSpatialWorld()', 'maxBodies')), slotLimit = 0;
  let fl, lm, pos, prevPos, quat, prevQuat, linVel, angVel, sParam, rotM, aabb;
  function grow(nc) {
    const prev = [fl, lm, pos, prevPos, quat, prevQuat, linVel, angVel, sParam, rotM, aabb];
    [fl, lm, pos, prevPos, quat, prevQuat, linVel, angVel, sParam, rotM, aabb] = MK.map((m, k) => {
      const b = new (k === 0 ? Uint16Array : k === 1 ? U32 : F32)(nc * m);
      if (prev[k]) b.set(prev[k]); return b;
    });
    cap = nc;
  }
  grow(cap);
  const sData = [], bIds = [], oIds = [], idMap = new Map(), free = [];

  const isAct = (i) => (fl[i] & ACTIVE) !== 0, btOf = (i) => (fl[i] >> 3) & 3, stOf = (i) => (fl[i] >> 5) & 7;
  const hitAabb = (o6, x0, y0, z0, x1, y1, z1) => !(aabb[o6 + 3] < x0 || aabb[o6] > x1 || aabb[o6 + 4] < y0 || aabb[o6 + 1] > y1 || aabb[o6 + 5] < z0 || aabb[o6 + 2] > z1);
  const toLocal = (i, x, y, z, out) => { const o3 = i * 3; rotT(rotM, i * 9, x - pos[o3], y - pos[o3 + 1], z - pos[o3 + 2], out); };
  const bodyRec = (i) => ({ id: bIds[i], objectId: oIds[i], type: B_NAMES[btOf(i)], shape: S_NAMES[stOf(i)], pos: rN(pos, i * 3, 3), quat: rN(quat, i * 4, 4), linVel: rN(linVel, i * 3, 3), angVel: rN(angVel, i * 3, 3), layer: lm[i * 2], mask: lm[i * 2 + 1] });
  const keepPose = (i) => { const o3 = i * 3, o4 = i * 4; for (let k = 0; k < 3; k++) prevPos[o3 + k] = pos[o3 + k]; for (let k = 0; k < 4; k++) prevQuat[o4 + k] = quat[o4 + k]; };
  const clear = () => { fl.fill(0); idMap.clear(); free.length = sData.length = bIds.length = oIds.length = 0; slotLimit = 0; };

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

  function add(b) {
    const i = free.length ? free.pop() : slotLimit++, o3 = i * 3, o4 = i * 4; if (i >= cap) grow(cap * 2);
    fl[i] = ACTIVE | (BODY_TYPES[b.type] << 3) | (b.st << 5); lm[i * 2] = b.layer; lm[i * 2 + 1] = b.mask;
    sData[i] = b.st === S_TRI && !b.data.bvhMin ? mkBVH(b.data) : b.data; bIds[i] = b.id; oIds[i] = b.objectId; idMap.set(b.id, i);
    wN(sParam, o3, b.dim, 3); wN(linVel, o3, b.linVel, 3); wN(angVel, o3, b.angVel, 3);
    wN(pos, o3, b.pos, 3); wN(prevPos, o3, b.prevPos ?? b.pos, 3); wN(quat, o4, b.quat, 4); wN(prevQuat, o4, b.prevQuat ?? b.quat, 4);
    if (b.placed) fl[i] |= PLACED;
    updateDerived(i);
  }

  // Calls `cb` with each triangle (in `_T`, world space) of terrain or mesh `i` that may touch a world box, until it returns false.
  function eachTri(i, cx, cy, cz, ex, ey, ez, cb) {
    const b = sData[i], o3 = i * 3, o9 = i * 9, px = pos[o3], py = pos[o3 + 1], pz = pos[o3 + 2], lo = [0, 0, 0], hi = [0, 0, 0];
    toLocal(i, cx, cy, cz, _v0);
    for (let k = 0; k < 3; k++) { const j = o9 + k * 3, e = abs(rotM[j]) * ex + abs(rotM[j + 1]) * ey + abs(rotM[j + 2]) * ez + 1e-5; lo[k] = _v0[k] - e; hi[k] = _v0[k] + e; }
    if (stOf(i) === S_TRI) {
      const { positions: P, indices: I, bvhMin: mn, bvhMax: mx, triOrder: ord } = b;
      walkBvhNodes(b, (ni) => { const o = ni * 3; for (let k = 0; k < 3; k++) if (mx[o + k] < lo[k] || mn[o + k] > hi[k]) return -1; return 0; }, (s, e) => {
        for (let k = s; k < e; k++) { loadTri(P, I, ord[k] * 3, px, py, pz, rotM, o9); if (cb() === false) return false; }
      });
      return;
    }
    const hf = b.fn ? patchOf(b, lo[0], lo[2], hi[0], hi[2]) : b; if (!hf) return;
    const H = hf.h, c = hf.c; let go = true;
    for (let iz = cellIdx(lo[2], hf.oz, hf.cz, hf.r), z1 = cellIdx(hi[2], hf.oz, hf.cz, hf.r); iz <= z1; iz++)
      for (let ix = cellIdx(lo[0], hf.ox, hf.cx, c), x1 = cellIdx(hi[0], hf.ox, hf.cx, c); ix <= x1; ix++) {
        const k = iz * c + ix;
        if (max(H[k], H[k + 1], H[k + c], H[k + c + 1]) < lo[1] || min(H[k], H[k + 1], H[k + c], H[k + c + 1]) > hi[1]) continue;
        forHFCellTris(hf, px, py, pz, rotM, o9, ix, iz, () => { go &&= cb() !== false; }); if (!go) return;
      }
  }
  // Terrain is solid underneath: a shape whose centre is below the surface counts as touching it.
  const buried = (i, x, y, z) => { if (stOf(i) !== S_HF) return false; toLocal(i, x, y, z, _v1); return sampleHFLocal(sData[i], _v1[0], _v1[2]) && _v1[1] <= _HF[0]; };

  let _swR = 0, _swBody = 0, _dpMax = 0, _dpSlot = -1;
  const _dpV = f32(3), _dpP = f32(3), _bv = new Float64Array(3), _bm = new Float64Array(9);

  function distCapBody(px, py, pz) {
    const i = _swBody, o3 = i * 3, o9 = i * 9, st = stOf(i), bx = pos[o3], by = pos[o3 + 1], bz = pos[o3 + 2], p0 = sParam[o3], p1 = sParam[o3 + 1];
    rotT(rotM, o9, px - bx, py - by, pz - bz, _v0);
    const fn = st === S_BOX ? (x, y, z) => distPtBox(x, y, z, p0, p1, sParam[o3 + 2]) : st === S_CYL ? (x, y, z) => distPtCyl(x, y, z, p0, p1) : (x, y, z) => distPtCap(x, y, z, p0, st === S_CAP ? p1 : 0);
    _CD[0] = minSeg(fn, _v0[0], _v0[1], _v0[2], rotM[o9 + 1] * _capL, rotM[o9 + 4] * _capL, rotM[o9 + 7] * _capL);
    rotW(rotM, o9, _PB[0], _PB[1], _PB[2], _v2); rotW(rotM, o9, _PB[3], _PB[4], _PB[5], _v1);
    _CD[1] = bx + _v2[0]; _CD[2] = by + _v2[1]; _CD[3] = bz + _v2[2]; wN(_CD, 4, _v1, 3);
  }

  function boxHitsBody(i, [cx, cy, cz], rm, [hx, hy, hz]) {
    aabbExt(rm, 0, hx, hy, hz, _v0); const [ex, ey, ez] = _v0;
    if (!hitAabb(i * 6, cx - ex, cy - ey, cz - ez, cx + ex, cy + ey, cz + ez)) return false;
    const o3 = i * 3, o9 = i * 9, st = stOf(i), bx = pos[o3], by = pos[o3 + 1], bz = pos[o3 + 2];
    if (st === S_SPH || st === S_CAP) {
      const hh = st === S_CAP ? sParam[o3 + 1] : 0, sx = rotM[o9 + 3] * hh, sy = rotM[o9 + 4] * hh, sz = rotM[o9 + 5] * hh;
      rotT(rm, 0, bx - sx - cx, by - sy - cy, bz - sz - cz, _v1); rotT(rm, 0, sx * 2, sy * 2, sz * 2, _v2);
      return minSeg((x, y, z) => distPtBox(x, y, z, hx, hy, hz), _v1[0], _v1[1], _v1[2], _v2[0], _v2[1], _v2[2]) <= sParam[o3];
    }
    if (st === S_BOX) return obbOverlapsObb(cx, cy, cz, rm, [hx, hy, hz], bx, by, bz, rotM, o9, sParam.subarray(o3, o3 + 3));
    if (st === S_CYL) {
      toLocal(i, cx, cy, cz, _bv); for (let a = 0; a < 3; a++) for (let k = 0; k < 3; k++) _bm[a * 3 + k] = dotM(rotM, o9 + k * 3, rm[a * 3], rm[a * 3 + 1], rm[a * 3 + 2]);
      return boxHitsCyl(_bv, _bm, hx, hy, hz, sParam[o3], sParam[o3 + 1]);
    }
    let hit = buried(i, cx, cy, cz);
    if (!hit) eachTri(i, cx, cy, cz, ex, ey, ez, () => {
      for (let v = 0; v < 9; v += 3) { rotT(rm, 0, _T[v] - cx, _T[v + 1] - cy, _T[v + 2] - cz, _bv); _pl.set(_bv, v); }
      return !(hit = triOverlapsAabb(hx, hy, hz));
    });
    return hit;
  }

  function sphereHitsBody(i, [cx, cy, cz], r) {
    if (!hitAabb(i * 6, cx - r, cy - r, cz - r, cx + r, cy + r, cz + r)) return false;
    const st = stOf(i);
    if (st !== S_HF && st !== S_TRI) { _capL = 0; _swBody = i; distCapBody(cx, cy, cz); return _CD[0] <= r; }
    let hit = buried(i, cx, cy, cz);
    if (!hit) eachTri(i, cx, cy, cz, r, r, r, () => { closestPtTri(cx, cy, cz); return !(hit = (cx - _TO[0]) ** 2 + (cy - _TO[1]) ** 2 + (cz - _TO[2]) ** 2 <= r * r); });
    return hit;
  }

  function tick(dt) {
    for (let i = 0; i < slotLimit; i++) {
      if (!isAct(i)) continue;
      const o3 = i * 3, o4 = i * 4;
      if (fl[i] & PLACED) fl[i] &= ~PLACED; else keepPose(i);
      if (btOf(i) !== B_KIN || !(linVel[o3] || linVel[o3 + 1] || linVel[o3 + 2] || angVel[o3] || angVel[o3 + 1] || angVel[o3 + 2])) continue;
      drift(pos, o3, quat, o4, linVel, o3, angVel, o3, dt); updateDerived(i);
    }
  }

  function sweep(ox, oy, oz, L, r, dx, dy, dz, maxT, qM, ig) {
    let slot = -1; _SW[0] = maxT + 1; _capL = L; const pad = r + 0.01;
    for (let i = 0; i < slotLimit; i++) {
      if (!isAct(i) || (lm[i * 2] & qM) === 0 || ig?.has(bIds[i])) continue;
      const o3 = i * 3, o6 = i * 6, o9 = i * 9, st = stOf(i), cm = min(maxT, _SW[0]), rec = () => { if (_H[0] < _SW[0]) { _SW.set(_H); slot = i; } };
      setRay(ox, oy, oz, dx, dy, dz);
      if (rayBox(aabb[o6] - pad, aabb[o6 + 1] - L - pad, aabb[o6 + 2] - pad, aabb[o6 + 3] + pad, aabb[o6 + 4] + pad, aabb[o6 + 5] + pad, cm) < 0) continue;
      if (st === S_HF) castHF(sData[i], pos[o3], pos[o3 + 1], pos[o3 + 2], rotM, o9, ox, oy, oz, dx, dy, dz, L, r, cm, rec);
      else if (st === S_TRI) castBvhRaw(sData[i], pos[o3], pos[o3 + 1], pos[o3 + 2], rotM, o9, ox, oy, oz, dx, dy, dz, L, r, cm, rec);
      else { _swBody = i; if (caSweep(ox, oy, oz, dx, dy, dz, r, cm, distCapBody)) rec(); }
    }
    return slot < 0 ? null : [_SW[0], bIds[slot], _SW[4], _SW[5], _SW[6], _SW[1], _SW[2], _SW[3]];
  }

  const recDep = (slot, pen, nx, ny, nz) => { if (pen > _dpMax) { _dpMax = pen; _dpSlot = slot; _dpV[0] = nx * pen; _dpV[1] = ny * pen; _dpV[2] = nz * pen; } };
  function depen(p, r, L, qM, ig, hits, skin) {
    const tR = r + skin; _capL = L; _swR = tR;
    for (let pass = 0; pass < 4; pass++) {
      _dpMax = 0; _dpSlot = -1; const ox = p[0], oy = p[1] + r, oz = p[2], y0 = p[1] - skin, y1 = p[1] + L + 2 * r + skin;
      _dpP[0] = ox; _dpP[1] = oy; _dpP[2] = oz;
      for (let i = 0; i < slotLimit; i++) {
        if (!isAct(i) || (lm[i * 2] & qM) === 0 || ig?.has(bIds[i]) || !hitAabb(i * 6, ox - tR, y0, oz - tR, ox + tR, y1, oz + tR)) continue;
        const o9 = i * 9, st = stOf(i);
        if (st === S_HF && sData[i].fn) {
          toLocal(i, ox, oy, oz, _v0); const dist = sampleHFClosest(sData[i], _v0[0], _v0[1], _v0[2]);
          if (dist < Infinity) { rotW(rotM, o9, _HF[1], _HF[2], _HF[3], _v2); recDep(i, tR - dist, _v2[0], _v2[1], _v2[2]); }
        } else if (st === S_HF || st === S_TRI) eachTri(i, ox, (y0 + y1) * 0.5, oz, tR, (y1 - y0) * 0.5, tR, () => { distCapTri(_dpP[0], _dpP[1], _dpP[2]); recDep(i, _swR - _CD[0], _CD[4], _CD[5], _CD[6]); });
        else { _swBody = i; distCapBody(ox, oy, oz); recDep(i, tR - _CD[0], _CD[4], _CD[5], _CD[6]); }
      }
      if (_dpMax <= 1e-5) break;
      p[0] += _dpV[0]; p[1] += _dpV[1]; p[2] += _dpV[2]; if (_dpSlot >= 0) hits?.add(bIds[_dpSlot]);
    }
  }

  return mkWorld('spatial', opts, {
    has: (id) => idMap.has(id), ids: () => idMap.keys(), add, tick, sweep, depen, clear,
    remove(id) { const i = idMap.get(id); fl[i] = 0; idMap.delete(id); bIds[i] = oIds[i] = sData[i] = null; free.push(i); },
    place(id, p, q, teleport) {
      const i = idMap.get(id), o3 = i * 3, o4 = i * 4, jump = teleport ?? (btOf(i) !== B_KIN);
      if (!jump && !(fl[i] & PLACED)) keepPose(i);
      wN(pos, o3, p, 3); if (q) wN(quat, o4, q, 4);
      if (jump) keepPose(i);
      fl[i] = jump ? fl[i] & ~PLACED : fl[i] | PLACED; updateDerived(i);
    },
    setVel(id, lv, av) { const o3 = idMap.get(id) * 3; lv && wN(linVel, o3, lv, 3); av && wN(angVel, o3, av, 3); },
    transform(id, alpha, out) { const i = idMap.get(id); return i === undefined ? null : lerpTr(prevPos, i * 3, pos, i * 3, prevQuat, i * 4, quat, i * 4, alpha, out); },
    state(id) { const i = idMap.get(id); return i === undefined ? null : bodyRec(i); },
    each(fn) { for (let i = 0; i < slotLimit; i++) if (isAct(i)) fn(bIds[i], oIds[i]); },
    overlap(v, ok) {
      const out = [];
      for (let i = 0; i < slotLimit; i++) if (isAct(i) && ok(lm[i * 2], B_NAMES[btOf(i)], bIds[i]) && (v.halfExtents ? boxHitsBody(i, v.pos, v.rm, v.halfExtents) : sphereHitsBody(i, v.pos, v.radius))) out.push(bIds[i]);
      return out;
    },
    save() {
      const bodies = [];
      for (let i = 0; i < slotLimit; i++) if (isAct(i)) {
        const st = stOf(i), o3 = i * 3, d = sData[i];
        const shape = { type: S_NAMES[st], ...(st === S_SPH ? { radius: sParam[o3] } : st === S_BOX ? { halfExtents: rN(sParam, o3, 3) } : st === S_CAP || st === S_CYL ? { radius: sParam[o3], halfHeight: sParam[o3 + 1] } : st === S_HF ? (d.fn ? { isAnalytic: true } : { heights: [...d.h], cols: d.c, rows: d.r, sizeX: d.sx, sizeZ: d.sz, originX: d.ox, originZ: d.oz }) : { positions: [...d.positions], indices: [...d.indices] }) };
        bodies.push({ ...bodyRec(i), shape, prevPos: rN(prevPos, o3, 3), prevQuat: rN(prevQuat, i * 4, 4), placed: (fl[i] & PLACED) !== 0 });
      }
      return { bodies };
    },
    load(s) {
      // Read it all before touching the world, so a bad snapshot leaves the world as it was.
      const list = s.bodies.map(({ prevPos: pp, prevQuat: pq, placed, ...b }) => {
        if (b.shape.isAnalytic) {
          const i = idMap.get(b.id), hf = i === undefined ? null : sData[i];
          if (!hf?.fn) throw new Error(`restore(): add body "${b.id}" with its heightAt function first. A snapshot cannot hold a function.`);
          b.shape = { type: 'heightfield', heightfield: { _hf: hf } };
        }
        return { ...parseBody(b, b.id, false), quat: b.quat, prevPos: pp, prevQuat: pq, placed };
      });
      clear(); for (const b of list) add(b);
    },
    api: {
      get bodyCount() { return idMap.size; },
      get soa() { return { flags: fl, pos, prevPos, quat, prevQuat, linVel, angVel, aabb }; },
    },
  });
}

// ============================================================================
// 4. First-Class Swept Capsule Character Controller (SIM-05, 06, 07, 14 Fixed)
// ============================================================================

const CTRL_NUMBERS = ['radius', 'height', 'maxSlopeDeg', 'stepHeight', 'gravity', 'jumpSpeed', 'coyoteTime', 'skinWidth', 'snapDistance'];
export function createCharacterController(world, opts = {}) {
  if (!world?._sw) throw new Error('createCharacterController() requires a SpatialWorld or Rapier PhysicsWorld.');
  const who = 'createCharacterController()';
  chkKeys(opts, ['id', 'pos', 'position', 'ignore', 'syncBody', 'mask', ...CTRL_NUMBERS], who);
  for (const k of CTRL_NUMBERS) if (opts[k] != null) num(opts[k], who, k, k === 'gravity' ? -Infinity : 0);
  const { radius: r0 = 0.35, height: h0 = 1.8, maxSlopeDeg = 46, stepHeight: stepH = 0.42, gravity: gravY = -22, jumpSpeed: jumpSpd = 7.8, coyoteTime: coyote = 0.12, skinWidth: skin = 0.005 } = opts;
  const radius = max(0.05, r0), height = max(radius * 2 + 0.01, h0), segLen = max(0, height - 2 * radius);
  const minNy = cos(maxSlopeDeg * Math.PI / 180), snapD = opts.snapDistance ?? max(stepH, 0.35), qM = bits(opts.mask ?? ALL, who, 'mask'), defDt = world.fixedDt;
  const syncId = opts.syncBody == null ? null : keyOf(opts.syncBody), ig = idSet(opts.ignore) ?? new Set(); if (syncId !== null) ig.add(syncId);

  const p = new F32(vec(opts.pos ?? opts.position ?? Z3, who, 'pos')), v = f32(3), gn = new F32([0, 1, 0]), rem = f32(3);
  let grounded = false, onSlope = false, coyoteT = 0, extVx = 0, extVz = 0, gId = null, gAt = null; // gAt: where the ground body was after the last move

  const sweep = (mx, my, mz, hits, fx = p[0], fy = p[1], fz = p[2]) => { const d = hypot(mx, my, mz); const h = d < 1e-7 ? null : world._sw(fx, fy + radius, fz, segLen, radius, mx / d, my / d, mz / d, d, qM, ig); if (h?.[1] != null) hits?.add(h[1]); return h; };
  const addP = (x, y, z, s = 1) => { p[0] += x * s; p[1] += y * s; p[2] += z * s; };
  const pushOut = (h) => addP(h[2], h[3], h[4], skin - h[0] + 1e-4);
  const groundAt = () => (gId === null ? null : world.getBodyTransform(gId));
  const clrG = () => { grounded = onSlope = false; gId = gAt = null; };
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
    if (dn[1] != null) hits.add(dn[1]);
    const adv = min(fl, fwdC); p[0] = fx + ux * adv; p[1] = landY; p[2] = fz + uz * adv; setG(wnx, wny, wnz, true, dn[1]); return true;
  }

  function move(wish, dt = defDt, mOpts = {}) {
    vec(wish ?? Z3, 'move()', 'the wished velocity'); if (!(num(dt, 'move()', 'dt') > 0)) return mkRes();
    const hits = new Set(), wasG = grounded, gY = num(mOpts?.gravity ?? gravY, 'move()', 'gravity'); let steppedUp = false, jumped = false;

    const g0 = grounded ? gAt : null, g1 = g0 && groundAt();
    if (g1 && (g0.pos.some((x, k) => x !== g1.pos[k]) || g0.quat.some((x, k) => x !== g1.quat[k]))) {
      // Keep the same spot on the ground body, which may have moved, turned or both.
      const carry = (dx, dy, dz) => { const l = hypot(dx, dy, dz); if (l > 1e-7) { const ch = sweep(dx, dy, dz, hits); addP(dx, dy, dz, ch ? max(0, ch[0] - skin) / l : 1); } };
      const d = [0, 0, 0]; qToM3(g0.quat, 0, _satC, 0); rotT(_satC, 0, p[0] - g0.pos[0], p[1] - g0.pos[1], p[2] - g0.pos[2], d);
      qToM3(g1.quat, 0, _satC, 0); rotW(_satC, 0, ...d, d); for (let k = 0; k < 3; k++) d[k] += g1.pos[k] - p[k];
      if (d[1] > 0) carry(0, d[1], 0); carry(d[0], 0, d[2]); if (d[1] < 0) carry(0, d[1], 0);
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
    if (grounded) coyoteT = coyote;
    gAt = grounded ? groundAt() : null;
    if (syncId !== null) world.setBodyPosition(syncId, [p[0], p[1] + height * 0.5, p[2]]);
    return mkRes(steppedUp, [...hits]);
  }

  const ctrl = {
    id: opts.id == null ? null : keyOf(opts.id), radius, height,
    get position() { return [...p]; }, get velocity() { return [...v]; }, get grounded() { return grounded; },
    get onSlope() { return onSlope; }, get groundNormal() { return [...gn]; }, get coyoteTimer() { return coyoteT; },
    move,
    teleport(np) { wN(p, 0, vec(np, 'teleport()', 'position'), 3); v.fill(0); extVx = extVz = 0; gId = gAt = null; },
    setVelocity(nv) { wN(v, 0, vec(nv, 'setVelocity()', 'velocity'), 3); extVx = nv[0]; extVz = nv[2]; if (nv[1] > 0) clrG(); },
    snapshot: () => stamp('character', { id: ctrl.id, ...base(), coyoteTimer: coyoteT, extVel: [extVx, extVz], groundBodyId: gId, groundAt: gAt }),
    restore(s) {
      chkSnap(s, 'character');
      p.set(s.position); v.set(s.velocity); gn.set(s.groundNormal); ({ grounded, onSlope, coyoteTimer: coyoteT, extVel: [extVx, extVz], groundBodyId: gId, groundAt: gAt } = s);
    },
  };
  const idx = world._rc(ctrl); if (!ctrl.id) ctrl.id = `character_${idx}`;
  return ctrl;
}

// ============================================================================
// 5. First-Class Optional Rapier3D Physics World (@dimforge/rapier3d-compat)
// ============================================================================

export function createRapierPhysicsWorld(RAPIER, opts = {}) {
  if (!RAPIER?.World) throw new Error('createRapierPhysicsWorld() requires initialized @dimforge/rapier3d-compat.');
  chkKeys(opts, ['gravity', 'fixedDt', 'maxSubSteps', 'rapier', 'RAPIER', 'scene', 'viewer'], 'createRapierPhysicsWorld()');
  if (!RAPIER.World.prototype.propagateModifiedBodyPositionsToColliders || !RAPIER.Collider?.prototype.contactShape) throw new Error('createRapierPhysicsWorld() needs a newer @dimforge/rapier3d-compat (tested with 0.21).');
  const IDQ = { x: 0, y: 0, z: 0, w: 1 }, O3 = { x: 0, y: 0, z: 0 };
  const v3 = (a) => ({ x: a[0], y: a[1], z: a[2] }), q4 = (q) => ({ x: q[0], y: q[1], z: q[2], w: q[3] });
  const a3 = (o) => [o.x, o.y, o.z], a4 = (o) => [o.x, o.y, o.z, o.w];

  const gravity = new F32(vec(opts.gravity ?? [0, -9.81, 0], 'createRapierPhysicsWorld()', 'gravity'));
  let rW; try { rW = new RAPIER.World(v3(gravity)); } catch (cause) { throw new Error('Rapier is not ready: call `await RAPIER.init()` before creating a physics world.', { cause }); }
  const bodies = new Map(), byCol = new Map(), pushed = new Set();
  // Rapier only adds new and teleported bodies to its search tree during a step. Until then they are tested one by one here.
  const stale = new Set(); let nth = 0, unsynced = false, left = 0;
  const touch = (r) => { stale.add(r); unsynced = true; };

  const readTR = (rb, po, qo) => { const p = rb.translation(), q = rb.rotation(); po[0] = p.x; po[1] = p.y; po[2] = p.z; qo[0] = q.x; qo[1] = q.y; qo[2] = q.z; qo[3] = q.w; };
  const track = (b, rb) => { const r = { ...b, rb, col: rb.collider(0), n: nth++ }; bodies.set(r.id, r); byCol.set(r.col.handle, r); return r; };

  function add(b) {
    const { id, objectId, type, st, dim, data, reach, layer, mask, pos, quat } = b, C = RAPIER.ColliderDesc, D = RAPIER.RigidBodyDesc;
    if (layer > 0xffff) throw new RangeError(`addBody("${id}"): layer ${layer} uses a bit above 15. Rapier has 16 layers (bits 0 to 15), createSpatialWorld() has 32.`);
    const rbd = (type === 'static' ? D.fixed() : type === 'kinematic' ? D.kinematicPositionBased() : D.dynamic()).setTranslation(...pos).setRotation(q4(quat)).setCanSleep(b.canSleep).setCcdEnabled(b.ccd).enabledRotations(!b.lock[0], !b.lock[1], !b.lock[2]);
    if (b.linearDamping != null) rbd.setLinearDamping(b.linearDamping);
    if (b.angularDamping != null) rbd.setAngularDamping(b.angularDamping);
    let cd;
    if (st === S_SPH) cd = C.ball(dim[0]);
    else if (st === S_BOX) cd = C.cuboid(...dim);
    else if (st === S_CAP) cd = C.capsule(dim[1], dim[0]);
    else if (st === S_CYL) cd = C.cylinder(dim[1], dim[0]);
    else if (st === S_TRI) cd = C.trimesh(data.positions, data.indices);
    else {
      const { h, c, r } = data; if (data.fn) throw new Error(`addBody("${id}"): Rapier terrain needs a grid of heights, not heightAt.`);
      const cm = f32(c * r); for (let z = 0; z < r; z++) for (let x = 0; x < c; x++) cm[x * r + z] = h[z * c + x];
      cd = C.heightfield(r - 1, c - 1, cm, { x: data.sx, y: 1, z: data.sz }).setTranslation(data.ox + data.sx / 2, 0, data.oz + data.sz / 2); // Rapier centres terrain on its body
    }
    cd.setSensor(b.sensor).setCollisionGroups(((layer << 16) | (mask & 0xffff)) >>> 0);
    if (b.restitution != null) cd.setRestitution(b.restitution);
    if (b.friction != null) cd.setFriction(b.friction);
    if (b.mass > 0) cd.setMass(b.mass);
    const rb = rW.createRigidBody(rbd); rW.createCollider(cd, rb);
    if (type === 'dynamic') { rb.setLinvel(v3(b.linVel), true); rb.setAngvel(v3(b.angVel), true); }
    // `lv` and `av` drive a kinematic body. `force` is what applyForce() asked for since the last step(), `push` the momentum still to hand over.
    touch(track({ id, objectId, type, shape: S_NAMES[st], layer, mask, reach, lv: b.linVel, av: b.angVel, pp: new F32(pos), pq: new F32(quat), force: null, push: null }, rb));
  }

  // One filter for every query: `ok(body)` decides, colliders made through `rawWorld` count unless they are sensors.
  const filter = (ok) => (col) => { const r = byCol.get(col.handle); return r ? !stale.has(r) && ok(r) : !col.isSensor(); };
  const solid = (m, ig) => (r) => (r.layer & m) !== 0 && !ig?.has(r.id) && !r.col.isSensor();
  /** Bodies the search tree does not know yet that pass `ok` and may touch a ball swept from `o` along `d`. */
  function* fresh(ok, o, rad, d = Z3, maxT = 0) {
    if (unsynced) { rW.propagateModifiedBodyPositionsToColliders(); unsynced = false; }
    for (const r of stale) {
      const x = r.pp[0] - o.x, y = r.pp[1] - o.y, z = r.pp[2] - o.z, t = clamp(x * d[0] + y * d[1] + z * d[2], 0, maxT);
      if (hypot(x - d[0] * t, y - d[1] * t, z - d[2] * t) <= r.reach + rad + 1e-3 && ok(r)) yield r;
    }
  }

  function sweep(ox, oy, oz, L, r, dx, dy, dz, maxT, m, ig) {
    const o = { x: ox, y: oy + L * 0.5, z: oz }, d = { x: dx, y: dy, z: dz }, ok = solid(m, ig), all = [undefined, undefined, undefined, undefined, filter(ok)];
    const shape = r > 0 ? (L > 0 ? new RAPIER.Capsule(L * 0.5, r) : new RAPIER.Ball(r)) : null, ray = shape ? null : new RAPIER.Ray(o, d); maxT = min(maxT, 1e30);
    let best = null;
    const take = (t, id, n, p) => { if (!best || t < best[0]) best = [t, id, ...(hypot(...n) > 0.5 ? n : [-dx, -dy, -dz]), ...p]; }; // a ray that starts inside a body has no surface direction
    const at = (t) => [o.x + dx * t, o.y + dy * t, o.z + dz * t];
    const h = shape ? rW.castShape(o, IDQ, d, shape, 0, maxT, false, ...all) : rW.castRayAndGetNormal(ray, maxT, true, ...all);
    if (h) { const id = byCol.get(h.collider.handle)?.id ?? null; if (shape) take(h.time_of_impact, id, a3(h.normal1), a3(h.witness1)); else take(h.timeOfImpact, id, a3(h.normal), at(h.timeOfImpact)); }
    for (const b of fresh(ok, o, r + L * 0.5, [dx, dy, dz], maxT)) {
      if (ray) { const f = b.col.castRayAndGetNormal(ray, maxT, true); if (f) take(f.timeOfImpact, b.id, a3(f.normal), at(f.timeOfImpact)); continue; }
      const f = b.col.castShape(O3, shape, o, IDQ, d, 0, maxT, false); if (!f) continue;
      const c = b.col.translation(), n = [0, 0, 0], p = [0, 0, 0]; qToM3(a4(b.col.rotation()), 0, _mT, 0); // this one answers in the collider's own space
      rotW(_mT, 0, ...a3(f.normal1), n); rotW(_mT, 0, ...a3(f.witness1), p); take(f.time_of_impact, b.id, n, [p[0] + c.x, p[1] + c.y, p[2] + c.z]);
    }
    return best;
  }

  function touching(o, q, shape, rad, ok) {
    const out = [];
    rW.intersectionsWithShape(o, q, shape, (col) => { const r = byCol.get(col.handle); if (r) out.push(r); return true; }, undefined, undefined, undefined, undefined, filter(ok));
    for (const r of fresh(ok, o, rad)) if (r.col.intersectsShape(shape, o, q)) out.push(r);
    return out.sort((a, b) => a.n - b.n);
  }

  function depen(p, r, L, m, ig, hits, skin) {
    const shape = new RAPIER.Capsule(L * 0.5, r + skin), ok = solid(m, ig);
    for (let pass = 0; pass < 4; pass++) {
      const o = { x: p[0], y: p[1] + r + L * 0.5, z: p[2] }; let deep = null, id = null;
      for (const b of touching(o, IDQ, shape, r + skin + L * 0.5, ok)) { const c = b.col.contactShape(shape, o, IDQ, 0); if (c && c.distance < (deep?.distance ?? -1e-5)) { deep = c; id = b.id; } }
      if (!deep) return;
      const n = deep.normal1; p[0] -= n.x * deep.distance; p[1] -= n.y * deep.distance; p[2] -= n.z * deep.distance; hits?.add(id);
    }
  }

  function tick(dt) {
    for (const r of bodies.values()) {
      readTR(r.rb, r.pp, r.pq);
      if (r.type !== 'kinematic' || !(anyN(r.lv) || anyN(r.av))) continue;
      const p = a3(r.rb.nextTranslation()), q = a4(r.rb.nextRotation()); drift(p, 0, q, 0, r.lv, 0, r.av, 0, dt);
      r.rb.setNextKinematicTranslation(v3(p)); r.rb.setNextKinematicRotation(q4(q));
    }
    const share = 1 / max(1, left--);
    for (const r of pushed) if (r.push) {
      const f = r.push.map((x) => x * share / dt); for (let k = 0; k < 6; k++) r.push[k] -= f[k] * dt;
      r.rb.addForce(v3(f), true); r.rb.addTorque({ x: f[3], y: f[4], z: f[5] }, true);
    }
    rW.step(); stale.clear(); unsynced = false;
    for (const r of pushed) { r.rb.resetForces(false); r.rb.resetTorques(false); if (left <= 0) { r.push = null; if (!r.force) pushed.delete(r); } } // Rapier would keep pushing for ever
  }

  const movable = (id, fn) => { const r = bodies.get(world._body(id, fn)); if (r && r.type !== 'dynamic') world._once(`${fn}: body "${r.id}" is ${r.type}, so it cannot be pushed.`); return r?.type === 'dynamic' ? r : null; };
  const world = mkWorld('rapier', { fixedDt: opts.fixedDt, maxSubSteps: opts.maxSubSteps }, {
    has: (id) => bodies.has(id), ids: () => bodies.keys(), add, tick, sweep, depen,
    clear() { rW?.free(); rW = null; for (const c of [bodies, byCol, pushed, stale]) c.clear(); },
    remove(id) { const r = bodies.get(id); bodies.delete(id); byCol.delete(r.col.handle); pushed.delete(r); stale.delete(r); rW.removeRigidBody(r.rb); },
    // A force lasts as long as the time given to the next step(), however that time is cut into ticks.
    begin(dt, lp) {
      const t = clamp(dt, 0, lp.fixedDt * lp.maxSubSteps); left = min(lp.maxSubSteps, floor((lp.accumulator + t + 1e-12) / lp.fixedDt));
      for (const r of pushed) if (r.force) { r.push ??= [0, 0, 0, 0, 0, 0]; for (let k = 0; k < 6; k++) r.push[k] += r.force[k] * t; r.force = null; }
    },
    place(id, p, q, teleport) {
      const r = bodies.get(id), rb = r.rb;
      if (!(teleport ?? (r.type !== 'kinematic'))) { rb.setNextKinematicTranslation(v3(p)); if (q) rb.setNextKinematicRotation(q4(q)); return; }
      rb.setTranslation(v3(p), true); if (q) rb.setRotation(q4(q), true);
      readTR(rb, r.pp, r.pq); touch(r);
    },
    setVel(id, lv, av) {
      const r = bodies.get(id);
      if (r.type === 'dynamic') { lv && r.rb.setLinvel(v3(lv), true); av && r.rb.setAngvel(v3(av), true); } else { if (lv) r.lv = [...lv]; if (av) r.av = [...av]; }
    },
    transform(id, alpha, out) { const r = bodies.get(id); if (!r) return null; readTR(r.rb, _v1, _qT); return lerpTr(r.pp, 0, _v1, 0, r.pq, 0, _qT, 0, alpha, out); },
    state(id) {
      const r = bodies.get(id); if (!r) return null; const { rb, col } = r, dyn = r.type === 'dynamic';
      return {
        id: r.id, objectId: r.objectId, type: r.type, shape: r.shape, pos: a3(rb.translation()), quat: a4(rb.rotation()),
        linVel: dyn || !anyN(r.lv) ? a3(rb.linvel()) : [...r.lv], angVel: dyn || !anyN(r.av) ? a3(rb.angvel()) : [...r.av], layer: r.layer, mask: r.mask,
        awake: dyn && !rb.isSleeping(), mass: dyn ? rb.mass() : 0, friction: col.friction(), restitution: col.restitution(), isSensor: col.isSensor(),
      };
    },
    each(fn) { for (const r of bodies.values()) fn(r.id, r.objectId); },
    overlap: (v, ok) => touching(v3(v.pos), v.halfExtents ? q4(v.quat) : IDQ, v.halfExtents ? new RAPIER.Cuboid(...v.halfExtents) : new RAPIER.Ball(v.radius), v.halfExtents ? hypot(...v.halfExtents) : v.radius, (r) => ok(r.layer, r.type, r.id, r.col.isSensor())).map((r) => r.id),
    save: () => ({
      gravity: [...gravity], raw: [...rW.takeSnapshot()],
      bodies: [...bodies.values()].map((r) => {
        const { rb, col, n, pp, pq, ...b } = r; return { ...b, prevPos: [...pp], prevQuat: [...pq], handle: rb.handle, stale: stale.has(r) };
      }),
    }),
    load(s) {
      const next = RAPIER.World.restoreSnapshot(new Uint8Array(s.raw)); if (!next) throw new Error('restore(): Rapier could not read this snapshot. Was it saved with another version?');
      for (const c of [bodies, byCol, pushed, stale]) c.clear();
      rW.free(); rW = next; rW.timestep = world.fixedDt; wN(gravity, 0, s.gravity, 3);
      for (const { handle, prevPos, prevQuat, stale: st, ...b } of s.bodies) {
        const r = track({ ...b, force: b.force && [...b.force], push: b.push && [...b.push], pp: new F32(prevPos), pq: new F32(prevQuat) }, rW.getRigidBody(handle));
        if (st) touch(r); if (r.force || r.push) pushed.add(r);
      }
    },
    api: {
      gravity, get bodyCount() { return bodies.size; }, get rawWorld() { return rW; },
      setGravity(g) { wN(gravity, 0, vec(g, 'setGravity()', 'gravity'), 3); rW.gravity = v3(gravity); },
      applyImpulse(id, j, pt) {
        const r = movable(id, 'applyImpulse()'); if (!r) return; vec(j, 'applyImpulse()', 'impulse');
        if (pt) r.rb.applyImpulseAtPoint(v3(j), v3(vec(pt, 'applyImpulse()', 'point')), true); else r.rb.applyImpulse(v3(j), true);
      },
      applyForce(id, f, pt) {
        const r = movable(id, 'applyForce()'); if (!r) return; vec(f, 'applyForce()', 'force');
        const a = (r.force ??= [0, 0, 0, 0, 0, 0]); for (let k = 0; k < 3; k++) a[k] += f[k];
        if (pt) { const c = r.rb.worldCom(), [x, y, z] = vec(pt, 'applyForce()', 'point'), ax = x - c.x, ay = y - c.y, az = z - c.z; a[3] += ay * f[2] - az * f[1]; a[4] += az * f[0] - ax * f[2]; a[5] += ax * f[1] - ay * f[0]; }
        pushed.add(r);
      },
      wakeBody: (id) => { bodies.get(world._body(id, 'wakeBody()'))?.rb.wakeUp(); }, sleepBody: (id) => { bodies.get(world._body(id, 'sleepBody()'))?.rb.sleep(); },
      isSleeping: (id) => !!bodies.get(keyOf(id))?.rb.isSleeping(),
    },
  });
  rW.timestep = world.fixedDt;
  return world;
}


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
