// One record per object, held by id. A record is the only place the WebGPU renderer keeps what it knows about an
// object: transform, bounds, flags, pick id, and which shared mesh, material and skin it uses. Draw lists and buffer
// slots are worked out from the records and can be thrown away at any time.
import { mat4, stablePickId } from '../core/index.mjs';

export const LAYER_CODES = Object.freeze({ opaque: 0, cutout: 1, water: 2, glass: 3, wboit: 4, transparent: 4, blend: 4 });

/** Pick ids the scatter shader can produce: 0x100000 + two 16-bit numbers. Objects never get an id in this range. */
export const SCATTER_PICK_BASE = 0x100000, SCATTER_PICK_COUNT = 0x20000;

/** Space inside a growing buffer. First fit; freed neighbours join up again. */
export class RangeAllocator {
  constructor(size = 0) { this.size = 0; this.free = []; this.grow(size); }
  grow(size) { const at = this.size; this.size = size; this.release(at, size - at); }
  alloc(n) {
    if (n <= 0) return 0;
    const i = this.free.findIndex((f) => f.n >= n);
    if (i < 0) return -1;
    const f = this.free[i], at = f.at;
    if (f.n === n) this.free.splice(i, 1); else { f.at += n; f.n -= n; }
    return at;
  }
  release(at, n) {
    if (n <= 0) return;
    const fr = this.free;
    let lo = 0, hi = fr.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (fr[mid].at < at) lo = mid + 1; else hi = mid; }
    const prev = fr[lo - 1], next = fr[lo];
    if (prev && prev.at + prev.n === at) { prev.n += n; if (next && at + n === next.at) { prev.n += next.n; fr.splice(lo, 1); } }
    else if (next && at + n === next.at) { next.at = at; next.n += n; }
    else fr.splice(lo, 0, { at, n });
  }
  get used() { return this.size - this.free.reduce((a, f) => a + f.n, 0); }
}

/** Key -> the entries that use it, oldest first, so a name still works after its first owner is gone. */
export class Index {
  constructor() { this.map = new Map(); }
  has(k) { return this.map.has(k); }
  keys() { return this.map.keys(); }
  get(k) { const v = this.map.get(k); return v instanceof Set ? v.values().next().value : v; }
  add(k, e) {
    const v = this.map.get(k);
    if (v === undefined) this.map.set(k, e);
    else if (v instanceof Set) v.add(e);
    else if (v !== e) this.map.set(k, new Set([v, e]));
  }
  delete(k, e) {
    const v = this.map.get(k);
    if (v === e) this.map.delete(k);
    else if (v instanceof Set) { v.delete(e); if (!v.size) this.map.delete(k); }
  }
}

/** ` Did you mean "x"?` for the closest of `names`, or an empty string. */
export function didYouMean(bad, names) {
  const pairs = (s) => { const t = ` ${String(s).toLowerCase()}`, p = new Set(); for (let i = 0; i < t.length; i++) p.add(t.slice(i, i + 2)); return p; };
  const want = pairs(bad);
  let best = null, top = 0.4;
  for (const name of names) {
    const have = pairs(name);
    let same = 0;
    for (const p of want) if (have.has(p)) same++;
    const score = same / Math.max(want.size, have.size);
    if (score > top) { top = score; best = name; }
  }
  return best === null ? '' : ` Did you mean "${best}"?`;
}

const finite = (v, n) => { if (!v || v.length < n) return false; for (let k = 0; k < n; k++) if (!Number.isFinite(v[k])) return false; return true; };
const triple = (s) => (typeof s === 'number' ? [s, s, s] : s);

/** Position, rotation and scale of a column-major matrix. Skew cannot be expressed and is dropped. */
function decompose(m) {
  let sx = Math.hypot(m[0], m[1], m[2]), sy = Math.hypot(m[4], m[5], m[6]), sz = Math.hypot(m[8], m[9], m[10]);
  if (isMirrored(m)) sx = -sx;
  const ix = sx ? 1 / sx : 0, iy = sy ? 1 / sy : 0, iz = sz ? 1 / sz : 0;
  const a = m[0] * ix, b = m[1] * ix, c = m[2] * ix, d = m[4] * iy, e = m[5] * iy, f = m[6] * iy, g = m[8] * iz, h = m[9] * iz, i = m[10] * iz;
  const t = a + e + i;
  let quat;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; quat = [(f - h) / s, (g - c) / s, (b - d) / s, s / 4]; }
  else if (a > e && a > i) { const s = Math.sqrt(1 + a - e - i) * 2; quat = [s / 4, (d + b) / s, (g + c) / s, (f - h) / s]; }
  else if (e > i) { const s = Math.sqrt(1 + e - a - i) * 2; quat = [(d + b) / s, s / 4, (h + f) / s, (g - c) / s]; }
  else { const s = Math.sqrt(1 + i - a - e) * 2 || 1; quat = [(g + c) / s, (h + f) / s, s / 4, (b - d) / s]; }
  return { pos: [m[12], m[13], m[14]], rot: [0, 0, 0], scale: [sx, sy, sz], quat };
}

const isMirrored = (m) => m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2]) < 0;

/** The object's own transform, unless its matrix says something else. */
export function readTrs(obj, m) {
  const t = obj.transform ?? obj;
  if (t.pos || t.rot || t.scale || t.quat) {
    const trs = { pos: [...(t.pos ?? [0, 0, 0])], rot: [...(t.rot ?? [0, 0, 0])], scale: [...(triple(t.scale) ?? [1, 1, 1])], quat: t.quat ? [...t.quat] : null };
    if (!obj.matrix || mat4.fromTRS(trs.pos, trs.rot, trs.scale, trs.quat).every((v, k) => Math.abs(v - m[k]) <= 1e-4 * Math.max(1, Math.abs(v)))) return trs;
  }
  return decompose(m);
}

/**
 * Move a record. `tm` is a 4x4 matrix, `{ matrix }`, or any of `{ pos, rot, scale, quat }` (the rest keeps its value).
 * Returns null, or what is wrong with `tm`, in which case nothing changed.
 */
export function moveRecord(r, tm) {
  const m = r.matrix, mx = ArrayBuffer.isView(tm) || Array.isArray(tm) ? tm : tm.matrix;
  if (mx) {
    if (!finite(mx, 16)) return 'the matrix needs 16 finite numbers';
    for (let k = 0; k < 16; k++) m[k] = mx[k];
    r.trs = decompose(m);
  } else {
    const { pos, rot, quat } = tm, scale = triple(tm.scale);
    if (pos === undefined && rot === undefined && scale === undefined && quat === undefined) return 'expected a matrix or any of pos, rot, scale, quat';
    if ((pos && !finite(pos, 3)) || (rot && !finite(rot, 3)) || (scale && !finite(scale, 3)) || (quat && !finite(quat, 4))) return 'every number must be finite';
    const t = r.trs ??= readTrs(r.obj, m);
    if (pos) { t.pos[0] = pos[0]; t.pos[1] = pos[1]; t.pos[2] = pos[2]; }
    if (rot || scale || quat !== undefined) {
      if (rot) { t.rot[0] = rot[0]; t.rot[1] = rot[1]; t.rot[2] = rot[2]; t.quat = null; }
      if (scale) { t.scale[0] = scale[0]; t.scale[1] = scale[1]; t.scale[2] = scale[2]; }
      if (quat !== undefined) t.quat = quat ? [quat[0], quat[1], quat[2], quat[3]] : null;
      mat4.fromTRS(t.pos, t.rot, t.scale, t.quat, m);
    } else { m[12] = t.pos[0]; m[13] = t.pos[1]; m[14] = t.pos[2]; }
  }
  // The scene object shows the live values; it shares these arrays, so moving it again allocates nothing.
  r.obj.matrix = m; r.obj.transform = r.trs;
  placeRecord(r);
  return null;
}

/** Work out what follows from the matrix and the mesh: world bounds and mirroring. */
export function placeRecord(r) {
  const m = r.matrix, { center: c, half: h } = r.mesh.bounds, o = r.center;
  o[0] = m[0] * c[0] + m[4] * c[1] + m[8] * c[2] + m[12];
  o[1] = m[1] * c[0] + m[5] * c[1] + m[9] * c[2] + m[13];
  o[2] = m[2] * c[0] + m[6] * c[1] + m[10] * c[2] + m[14];
  const ex = Math.abs(m[0]) * h[0] + Math.abs(m[4]) * h[1] + Math.abs(m[8]) * h[2];
  const ey = Math.abs(m[1]) * h[0] + Math.abs(m[5]) * h[1] + Math.abs(m[9]) * h[2];
  const ez = Math.abs(m[2]) * h[0] + Math.abs(m[6]) * h[1] + Math.abs(m[10]) * h[2];
  r.radius = Math.max(0.05, Math.sqrt(ex * ex + ey * ey + ez * ez));
  r.mirrored = isMirrored(m);
}

/** Every object of the loaded scene. Iterates in scene order. */
export class SceneRecords {
  /** `objects` is the scene's own list; a number passed to `find` is a place in it. */
  constructor(objects = []) {
    this.objects = objects;
    this.byId = new Map(); this.byName = new Index(); this.byPick = new Index(); this.byObject = new Map();
  }
  get size() { return this.byId.size; }
  [Symbol.iterator]() { return this.byId.values(); }
  find(ref) {
    if (typeof ref === 'number') return this.byObject.get(this.objects[ref]);
    const k = String(ref);
    return this.byId.get(k) ?? this.byName.get(k);
  }

  freeId(wanted) { let id = wanted, n = 2; while (this.byId.has(id)) id = `${wanted}#${n++}`; return id; }

  /** Make the record of `obj` under a free `id`. Throws when the transform is not made of finite numbers. */
  insert(obj, id, mesh) {
    const t = obj.transform ?? obj;
    const matrix = obj.matrix ? Float32Array.from(obj.matrix) : mat4.fromTRS(t.pos, t.rot, t.scale, t.quat);
    if (!finite(matrix, 16)) throw new Error('its transform is not made of finite numbers');
    let pickId = ((obj.pickId ?? stablePickId(id)) >>> 0) || 1;
    for (;;) {
      if (pickId >= SCATTER_PICK_BASE && pickId < SCATTER_PICK_BASE + SCATTER_PICK_COUNT) pickId = SCATTER_PICK_BASE + SCATTER_PICK_COUNT;
      if (obj.sharedPickId || !this.byPick.has(pickId)) break;
      pickId = pickId >= 0xffffff ? 1 : pickId + 1;
    }
    const r = {
      id, name: obj.name ?? id, obj, mesh, material: null, skin: null, matrix, trs: null, center: [0, 0, 0], radius: 0, mirrored: false,
      visible: obj.visible !== false, castShadow: obj.castShadow !== false, receiveShadow: obj.receiveShadow !== false,
      layer: LAYER_CODES[obj.layer ?? 'opaque'] ?? 0, topology: obj.topology ?? mesh.source.topology ?? 'triangle-list', pickId,
      slot: -1, morphSlot: -1, skinGroup: null, group: null,
    };
    placeRecord(r);
    this.byId.set(id, r); this.byPick.add(pickId, r); this.byObject.set(obj, r);
    if (r.name !== id) this.byName.add(String(r.name), r);
    return r;
  }

  remove(r) {
    this.byId.delete(r.id); this.byPick.delete(r.pickId, r); this.byObject.delete(r.obj);
    if (r.name !== r.id) this.byName.delete(String(r.name), r);
    const i = this.objects.indexOf(r.obj);
    if (i >= 0) this.objects.splice(i, 1);
  }
}
