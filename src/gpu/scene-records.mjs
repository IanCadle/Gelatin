// One record per object, held by id. A record is the only place the WebGPU renderer keeps what it knows about an
// object: transform, bounds, flags, pick id, and which shared mesh, material and skin it uses. Draw lists and buffer
// slots are worked out from the records and can be thrown away at any time.
import { closestName, mat4, normalizeTransform, quatToEuler, stablePickId } from '../core/index.mjs';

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
export const hint = (bad, names) => { const near = closestName(bad, names); return near === null ? '' : ` Did you mean "${near}"?`; };

const finite = (v, n) => { if (v?.length !== n) return false; for (let k = 0; k < n; k++) if (!Number.isFinite(v[k])) return false; return true; };
const isMirrored = (m) => m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2]) < 0;
const parts = ({ pos, rot, scale, quat }) => ({ pos, rot, scale, quat });

/** Position, angles, scale and quaternion of a record: what the object was given, unless its matrix says something else. */
function partsOf(r) {
  if (r.trs) return r.trs;
  const t = r.given && normalizeTransform({ ...r.given, matrix: null });
  return (r.trs = parts(t?.matrix.every((v, k) => Math.abs(v - r.matrix[k]) <= 1e-4 * Math.max(1, Math.abs(v))) ? t : normalizeTransform({ matrix: r.matrix })));
}

/** Let the scene's entry show where the object is now. The parts of a matrix are worked out only when they are read. */
export function showTransform(r) {
  if (r.shown) return;
  r.shown = true; r.obj.matrix = r.matrix;
  Object.defineProperty(r.obj, 'transform', { enumerable: true, configurable: true, get: () => partsOf(r), set: (t) => { r.trs = t; } });
}

/**
 * Move a record. `tm` is 16 numbers, `{ matrix }`, or any of `{ pos, rot, scale, quat }`; what is left out keeps its value.
 * Throws when `tm` is wrong, and then nothing has changed.
 */
export function moveRecord(r, tm) {
  const matrix = tm.length === 16 ? tm : tm.matrix;
  if (finite(matrix, 16)) { r.matrix.set(matrix); r.trs = r.given = null; }
  else {
    const t = partsOf(r), { pos, rot, quat } = tm, scale = typeof tm.scale === 'number' ? [tm.scale, tm.scale, tm.scale] : tm.scale;
    // Thousands of plain moves per frame skip the full check; anything unusual goes to it and gets its error text.
    const plain = matrix == null && (pos == null || finite(pos, 3)) && (rot == null || finite(rot, 3)) && (scale == null || finite(scale, 3)) && (quat == null || finite(quat, 4))
      && (pos ?? rot ?? scale ?? quat) != null && !tm.position && !tm.translation && !tm.rotation && !tm.quaternion;
    if (!plain) {
      const n = normalizeTransform(matrix == null ? tm : { matrix }, t, `transform of "${r.id}"`);
      r.matrix.set(n.matrix); r.trs = parts(n);
    } else {
      if (pos) { t.pos[0] = pos[0]; t.pos[1] = pos[1]; t.pos[2] = pos[2]; }
      if (scale) t.scale = [scale[0], scale[1], scale[2]];
      if (quat) { t.quat = [quat[0], quat[1], quat[2], quat[3]]; t.rot = quatToEuler(t.quat); } else if (rot) { t.rot = [rot[0], rot[1], rot[2]]; t.quat = null; }
      if (rot || scale || quat) mat4.fromTRS(t.pos, t.rot, t.scale, t.quat, r.matrix);
      else { r.matrix[12] = t.pos[0]; r.matrix[13] = t.pos[1]; r.matrix[14] = t.pos[2]; }
    }
  }
  showTransform(r);
  placeRecord(r);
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
  /** `objects` is the scene's own list. */
  constructor(objects = []) {
    this.objects = objects;
    this.byId = new Map(); this.byName = new Index(); this.byPick = new Index(); this.byObject = new Map();
  }
  get size() { return this.byId.size; }
  [Symbol.iterator]() { return this.byId.values(); }
  /** By pick id (a number), or by id and then name. */
  find(ref) { return typeof ref === 'number' ? this.byPick.get(ref) : this.byId.get(String(ref)) ?? this.byName.get(String(ref)); }

  freeId(wanted) { let id = wanted, n = 2; while (this.byId.has(id)) id = `${wanted}#${n++}`; return id; }

  /** Make the record of `obj` under a free `id`. Throws when its transform is wrong. */
  insert(obj, id, mesh) {
    const t = obj.transform ?? obj, { matrix, ...trs } = normalizeTransform({ ...t, matrix: obj.matrix ?? t.matrix }, null, `object "${id}"`);
    let pickId = ((obj.pickId ?? stablePickId(id)) >>> 0) || 1;
    for (;;) {
      if (pickId >= SCATTER_PICK_BASE && pickId < SCATTER_PICK_BASE + SCATTER_PICK_COUNT) pickId = SCATTER_PICK_BASE + SCATTER_PICK_COUNT;
      if (obj.sharedPickId || !this.byPick.has(pickId)) break;
      pickId = pickId >= 0xffffff ? 1 : pickId + 1;
    }
    const r = {
      id, name: obj.name ?? id, obj, mesh, material: null, skin: null, matrix, trs: obj.matrix ? null : trs, given: obj.transform ?? null, shown: false, center: [0, 0, 0], radius: 0, mirrored: false,
      visible: obj.visible !== false, castShadow: obj.castShadow !== false, receiveShadow: obj.receiveShadow !== false,
      layer: null, topology: obj.topology ?? mesh.source.topology ?? 'triangle-list', pickId,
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
