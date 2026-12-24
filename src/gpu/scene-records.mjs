// One record per object, held by id. Keeps exact Float64 translation (`pos64`) for RTE camera-relative transforms
// (far_from_origin < 0.01 px) alongside Float32 matrix, world bounds, flags, pick id, and shared mesh/material/skin refs.
import { entryTransform, moveEntry, stablePickId } from '../core/index.mjs';

/** Pick ids the scatter shader can produce: 0x100000 + two 16-bit numbers. Objects never get an id in this range. */
export const SCATTER_PICK_BASE = 0x100000, SCATTER_PICK_COUNT = 0x20000;

/** The device each texture of the graphics card was first seen on. It cannot be read on another one, for example after a loss. */
export const homeOf = /* @__PURE__ */ new WeakMap();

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

const isMirrored = (m) => m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2]) < 0;

/** Extract exact Float64 translation from a transform/object input before Float32 truncation. */
function readPos64(src, fallbackMat, out) {
  if (src) {
    if (Array.isArray(src) && src.length >= 16) { out[0] = src[12]; out[1] = src[13]; out[2] = src[14]; return; }
    if (src instanceof Float64Array && src.length >= 16) { out[0] = src[12]; out[1] = src[13]; out[2] = src[14]; return; }
    const t = src.transform && typeof src.transform === 'object' ? src.transform : src;
    const p = t.pos ?? t.position ?? src.pos ?? src.position;
    if (p && p.length >= 3 && Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2])) {
      out[0] = p[0]; out[1] = p[1]; out[2] = p[2]; return;
    }
    const m = t.matrix ?? src.matrix;
    if (m && m.length >= 16 && (Array.isArray(m) || m instanceof Float64Array)) {
      out[0] = m[12]; out[1] = m[13]; out[2] = m[14]; return;
    }
  }
  out[0] = fallbackMat[12]; out[1] = fallbackMat[13]; out[2] = fallbackMat[14];
}

function syncFastTrs(r) {
  const t = r.obj.transform;
  r._fastTrs = Boolean(t && typeof t === 'object' && t.length === undefined && t.matrix == null && t.quat == null);
}

/** Move a record and the scene's entry. `tm` is what moveEntry() takes. Throws when it is wrong, and then nothing has changed. */
export function moveRecord(r, tm) {
  moveEntry(r.obj, tm, r.matrix);
  r._posOwned = false;
  r._tPos = null;
  r._fastBit = 0;
  syncFastTrs(r);
  readPos64(tm, r.matrix, r.pos64);
  placeRecord(r);
}

/**
 * Zero-allocation translation-only fast path (P-01 / P-23 10k moving objects).
 * Fires when rotation & scale are omitted or identical to the current transform, keeping exact Float64 `pos64` and `center`.
 * Returns false on any rotation/scale/quat/matrix/NaN/alias input so `moveRecord()` handles validation and full TRS rebuild.
 */
export function moveRecordFast(r, tm) {
  if (!r._fastTrs) return false;
  const p = tm.pos;
  if (p == null || p.length !== 3 || tm.quat != null || tm.matrix != null || tm.length !== undefined) return false;
  if (tm.position !== undefined || tm.translation !== undefined || tm.rotation !== undefined || tm.quaternion !== undefined) return false;
  const x = p[0], y = p[1], z = p[2];
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return false;
  const t = r.obj.transform, rot = tm.rot, sc = tm.scale;
  if (rot != null) {
    if (rot.length !== 3) return false;
    const tr = t.rot;
    if (tr) { if (rot[0] !== tr[0] || rot[1] !== tr[1] || rot[2] !== tr[2]) return false; }
    else if (rot[0] !== 0 || rot[1] !== 0 || rot[2] !== 0) return false;
  }
  if (sc != null) {
    const ts = t.scale;
    if (typeof sc === 'number') {
      if (ts) { if (typeof ts === 'number' ? sc !== ts : sc !== ts[0] || sc !== ts[1] || sc !== ts[2]) return false; }
      else if (sc !== 1) return false;
    } else if (sc.length === 3) {
      if (ts) { if (typeof ts === 'number' ? sc[0] !== ts || sc[1] !== ts || sc[2] !== ts : sc[0] !== ts[0] || sc[1] !== ts[1] || sc[2] !== ts[2]) return false; }
      else if (sc[0] !== 1 || sc[1] !== 1 || sc[2] !== 1) return false;
    } else return false;
  }
  if (r._posOwned) {
    const tp = t.pos; tp[0] = x; tp[1] = y; tp[2] = z;
  } else {
    t.pos = [x, y, z];
    r._posOwned = true;
  }
  const p64 = r.pos64, m = r.matrix;
  p64[0] = x; p64[1] = y; p64[2] = z;
  m[12] = x; m[13] = y; m[14] = z;
  if (!r._zeroLc) { const o = r.center; o[0] = r._lc0 + x; o[1] = r._lc1 + y; o[2] = r._lc2 + z; }
  return true;
}

/** Zero-allocation numeric position update (P-01 / P-23 batch API). */
export function moveRecordPosOnly(r, x, y, z) {
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return false;
  const t = r.obj.transform;
  if (r._fastTrs) {
    if (r._posOwned) { const tp = t.pos; tp[0] = x; tp[1] = y; tp[2] = z; }
    else { t.pos = [x, y, z]; r._tPos = t.pos; r._posOwned = true; }
  } else if (t && typeof t === 'object' && t.length === undefined && t.matrix == null) {
    t.pos = [x, y, z];
  } else if (t && t.length >= 16) {
    t[12] = x; t[13] = y; t[14] = z;
  } else {
    r.obj.pos = [x, y, z];
  }
  const p64 = r.pos64, m = r.matrix;
  p64[0] = x; p64[1] = y; p64[2] = z;
  m[12] = x; m[13] = y; m[14] = z;
  if (!r._zeroLc) { const o = r.center; o[0] = r._lc0 + x; o[1] = r._lc1 + y; o[2] = r._lc2 + z; }
  return true;
}

/** Work out what follows from the matrix and the mesh: world bounds, identity R/S flag, and mirroring. */
export function placeRecord(r) {
  const m = r.matrix, p64 = r.pos64, { center: c, half: h } = r.mesh.bounds;
  const lc0 = m[0] * c[0] + m[4] * c[1] + m[8] * c[2];
  const lc1 = m[1] * c[0] + m[5] * c[1] + m[9] * c[2];
  const lc2 = m[2] * c[0] + m[6] * c[1] + m[10] * c[2];
  r._lc0 = lc0; r._lc1 = lc1; r._lc2 = lc2;
  if (lc0 === 0 && lc1 === 0 && lc2 === 0) {
    r.center = p64;
    r._zeroLc = true;
  } else {
    if (r.center === p64) r.center = new Float64Array(3);
    const o = r.center;
    o[0] = lc0 + p64[0];
    o[1] = lc1 + p64[1];
    o[2] = lc2 + p64[2];
    r._zeroLc = false;
  }
  const ex = Math.abs(m[0]) * h[0] + Math.abs(m[4]) * h[1] + Math.abs(m[8]) * h[2];
  const ey = Math.abs(m[1]) * h[0] + Math.abs(m[5]) * h[1] + Math.abs(m[9]) * h[2];
  const ez = Math.abs(m[2]) * h[0] + Math.abs(m[6]) * h[1] + Math.abs(m[10]) * h[2];
  r.radius = Math.max(0.05, Math.sqrt(ex * ex + ey * ey + ez * ez));
  if (r.subRecords) for (const s of r.subRecords) { s.center = r.center; s.radius = r.radius; }
  r.mirrored = isMirrored(m);
  const t = r._fastTrs ? r.obj.transform : null;
  const tr = t?.rot, ts = t?.scale;
  r._idRS = Boolean(
    t && m[0] === 1 && m[1] === 0 && m[2] === 0 && m[4] === 0 && m[5] === 1 && m[6] === 0 && m[8] === 0 && m[9] === 0 && m[10] === 1
    && (!tr || (tr[0] === 0 && tr[1] === 0 && tr[2] === 0))
    && (ts == null || ts === 1 || (ts[0] === 1 && ts[1] === 1 && ts[2] === 1))
  );
  r._fastBit = 0;
}

/** Every object of the loaded scene. Iterates in scene order. */
export class SceneRecords {
  /** `objects` is the scene's own list. */
  constructor(objects = []) {
    this.objects = objects;
    this.byId = new Map(); this.byName = new Index(); this.byPick = new Index(); this.byObject = new Map();
    this.list = []; this._cursor = 0;
  }
  get size() { return this.byId.size; }
  [Symbol.iterator]() { return this.byId.values(); }
  /** Sequential-cursor accelerated string id lookup (zero Map hash on ordered 1k/10k loops). */
  getById(id) {
    const list = this.list, c = this._cursor, r = list[c];
    if (r !== undefined && r.id === id) {
      this._cursor = c + 1 < list.length ? c + 1 : 0;
      return r;
    }
    const found = this.byId.get(id);
    if (found !== undefined) this._cursor = found._listIdx + 1 < list.length ? found._listIdx + 1 : 0;
    return found;
  }
  /** By pick id (a number), or by id and then name. */
  find(ref) { return typeof ref === 'number' ? this.byPick.get(ref) : this.byId.get(String(ref)) ?? this.byName.get(String(ref)); }

  freeId(wanted) { let id = wanted, n = 2; while (this.byId.has(id)) id = `${wanted}#${n++}`; return id; }

  allocPickId(wanted, shared = false) {
    let pickId = (wanted >>> 0) || 1;
    for (;;) {
      if (pickId >= SCATTER_PICK_BASE && pickId < SCATTER_PICK_BASE + SCATTER_PICK_COUNT) pickId = SCATTER_PICK_BASE + SCATTER_PICK_COUNT;
      if (shared || !this.byPick.has(pickId)) return pickId;
      pickId = pickId >= 0xffffff ? 1 : pickId + 1;
    }
  }

  /** Make the record of `obj` under a free `id`. Throws when its transform is wrong. */
  insert(obj, id, mesh) {
    const { matrix } = entryTransform(obj, `object "${id}"`);
    const pos64 = new Float64Array(3);
    readPos64(obj, matrix, pos64);
    const pickId = this.allocPickId(obj.pickId ?? stablePickId(id), obj.sharedPickId);
    const r = {
      id, name: obj.name ?? id, obj, mesh, material: null, skin: null, matrix, pos64, center: pos64, radius: 0, mirrored: false,
      visible: obj.visible !== false, castShadow: obj.castShadow !== false, receiveShadow: obj.receiveShadow !== false,
      layer: null, topology: obj.topology ?? mesh.source.topology ?? 'triangle-list', pickId,
      slot: -1, groupIndex: -1, morphSlot: -1, skinGroup: null, group: null, _lc0: 0, _lc1: 0, _lc2: 0, _zeroLc: true,
      _posOwned: false, _tPos: null, _fastTrs: false, _idRS: false, _fastBit: 0, _listIdx: this.list.length,
    };
    syncFastTrs(r);
    placeRecord(r);
    this.list.push(r);
    this.byId.set(id, r); this.byPick.add(pickId, r); this.byObject.set(obj, r);
    if (r.name !== id) this.byName.add(String(r.name), r);
    return r;
  }

  remove(r) {
    const idx = r._listIdx, last = this.list.pop();
    if (idx >= 0 && idx < this.list.length) { this.list[idx] = last; last._listIdx = idx; }
    r._listIdx = -1;
    if (this._cursor >= this.list.length) this._cursor = 0;
    this.byId.delete(r.id); this.byPick.delete(r.pickId, r); this.byObject.delete(r.obj);
    if (r.subRecords) for (const s of r.subRecords) if (s.pickId !== r.pickId) this.byPick.delete(s.pickId, s);
    if (r.name !== r.id) this.byName.delete(String(r.name), r);
    const i = this.objects.indexOf(r.obj);
    if (i >= 0) this.objects.splice(i, 1);
  }
}
