// Declarative signed distance fields: a list of plain objects becomes one distance function.
// sdfMesh, the WASM kernel and its JavaScript fallback all read shapes through this file.

import { closestName, mat4 } from '../core/index.mjs';
import { validateOpts } from './util.mjs';

/** Sizes each shape takes in `params`, with the defaults used when `params` is left out. */
const PRIMS = {
  sphere: { radius: 0.5 },
  box: { halfWidth: 0.5, halfHeight: 0.5, halfDepth: 0.5 },
  cylinder: { radius: 0.4, halfHeight: 0.5 },
  torus: { ringRadius: 0.5, tubeRadius: 0.15 },
  capsule: { radius: 0.2, halfHeight: 0.4 },
};
const PRIM_NAMES = Object.keys(PRIMS);
const COMBINE_NAMES = ['union', 'subtract', 'intersect', 'smoothUnion', 'smoothSubtract', 'smoothIntersect'];
const OP_KEYS = new Set(['prim', 'combine', 'pos', 'rot', 'params', 'smoothK']);

/** prim, combine, pos (3), inverse rotation by rows (9), params (3), smoothK. Matches OP_STRIDE in gelatin-solid. */
export const SDF_OP_STRIDE = 18;

function nameIndex(value, names, what, where) {
  const i = names.indexOf(value);
  if (i >= 0) return i;
  const near = typeof value === 'string' ? closestName(value, names) : null;
  throw new RangeError(`${where}: unknown ${what} ${JSON.stringify(value)}${near ? ` (did you mean "${near}"?)` : ''}. Valid: ${names.join(', ')}`);
}

function vector(value, where) {
  const v = value ?? [0, 0, 0];
  if (v.length !== 3 || !Array.from(v).every(Number.isFinite)) {
    throw new RangeError(`${where} must be [x, y, z] finite numbers, got ${JSON.stringify(value)}`);
  }
  return v;
}

/** Check a list of SDF shapes and pack it as floats, SDF_OP_STRIDE per shape. */
export function packSdfOps(ops) {
  if (!Array.isArray(ops) || ops.length === 0) {
    throw new TypeError('SDF shapes must be a non-empty array such as [{ prim: "sphere", pos: [0, 0, 0], params: [0.5] }]');
  }
  const packed = new Float32Array(ops.length * SDF_OP_STRIDE);
  ops.forEach((op, i) => {
    const where = `SDF shape ${i}`;
    if (!op || typeof op !== 'object') throw new TypeError(`${where} must be an object, got ${op}`);
    validateOpts(where, op, OP_KEYS);
    const prim = nameIndex(op.prim, PRIM_NAMES, 'prim', where);
    const combine = nameIndex(op.combine ?? 'union', COMBINE_NAMES, 'combine', where);
    if (i === 0 && combine !== 0) {
      throw new RangeError(`${where}: combine "${op.combine}" needs an earlier shape to act on; the first shape must be a union`);
    }

    const names = Object.keys(PRIMS[op.prim]);
    const params = Array.from(op.params ?? Object.values(PRIMS[op.prim]));
    const sizes = params.slice(0, names.length);
    if (sizes.length < names.length || !sizes.every((v) => Number.isFinite(v) && v > 0) || params.slice(names.length).some((v) => v !== 0)) {
      throw new RangeError(`${where}: ${op.prim} params must be [${names.join(', ')}], all > 0, got ${JSON.stringify(op.params)}`);
    }

    const smooth = combine >= 3;
    const k = op.smoothK ?? 0;
    if (!Number.isFinite(k) || k < 0 || (smooth ? k < 1e-6 : k !== 0)) {
      throw new RangeError(
        smooth
          ? `${where}: combine "${op.combine}" needs smoothK, the blend width, > 0, got ${op.smoothK}`
          : `${where}: smoothK only works with smoothUnion, smoothSubtract or smoothIntersect, not "${op.combine ?? 'union'}"`
      );
    }

    // The columns of a rotation are the rows of its inverse
    const m = mat4.fromTRS(null, vector(op.rot, `${where}: rot`));
    packed.set([
      prim, combine, ...vector(op.pos, `${where}: pos`),
      m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10],
      ...sizes, ...Array(3 - sizes.length).fill(0), k,
    ], i * SDF_OP_STRIDE);
  });
  return packed;
}

const f = Math.fround;
const length2 = (a, b) => f(Math.sqrt(f(f(a * a) + f(b * b))));
const length3 = (a, b, c) => f(Math.sqrt(f(f(f(a * a) + f(b * b)) + f(c * c))));

function smin(a, b, k) {
  const h = f(Math.max(0, f(k - Math.abs(f(a - b)))) / k);
  return f(Math.min(a, b) - f(f(f(h * h) * k) * 0.25));
}

/** Distance at one point, rounded to 32-bit floats step by step so it equals the Rust kernel exactly. */
function evalPacked(ops, x, y, z) {
  let field = 0;
  for (let o = 0; o < ops.length; o += SDF_OP_STRIDE) {
    const dx = f(x - ops[o + 2]), dy = f(y - ops[o + 3]), dz = f(z - ops[o + 4]);
    const qx = f(f(f(ops[o + 5] * dx) + f(ops[o + 6] * dy)) + f(ops[o + 7] * dz));
    const qy = f(f(f(ops[o + 8] * dx) + f(ops[o + 9] * dy)) + f(ops[o + 10] * dz));
    const qz = f(f(f(ops[o + 11] * dx) + f(ops[o + 12] * dy)) + f(ops[o + 13] * dz));
    const a = ops[o + 14], b = ops[o + 15], c = ops[o + 16];

    let d;
    switch (ops[o]) {
      case 0: // sphere
        d = f(length3(qx, qy, qz) - a);
        break;
      case 1: { // box
        const ex = f(Math.abs(qx) - a), ey = f(Math.abs(qy) - b), ez = f(Math.abs(qz) - c);
        d = f(length3(Math.max(ex, 0), Math.max(ey, 0), Math.max(ez, 0)) + Math.min(Math.max(ex, ey, ez), 0));
        break;
      }
      case 2: { // cylinder along Y
        const er = f(length2(qx, qz) - a), ey = f(Math.abs(qy) - b);
        d = f(length2(Math.max(er, 0), Math.max(ey, 0)) + Math.min(Math.max(er, ey), 0));
        break;
      }
      case 3: // torus around Y
        d = f(length2(f(length2(qx, qz) - a), qy) - b);
        break;
      default: // capsule along Y
        d = f(length3(qx, f(qy - Math.max(-b, Math.min(b, qy))), qz) - a);
    }

    if (o === 0) { field = d; continue; }
    const k = ops[o + 17];
    switch (ops[o + 1]) {
      case 0: field = Math.min(field, d); break;
      case 1: field = Math.max(field, -d); break;
      case 2: field = Math.max(field, d); break;
      case 3: field = smin(field, d, k); break;
      case 4: field = -smin(-field, d, k); break;
      default: field = -smin(-field, -d, k);
    }
  }
  return field;
}

/**
 * One distance function `(x, y, z) => number` for a list of shapes, applied in order:
 * `{ prim, combine, pos, rot, params, smoothK }`. `rot` is in radians, in the same order as node
 * rotation. Throws on an unknown name, key or bad size. Use it as `sdfMesh(sdfFromOps(shapes), opts)`.
 */
export function sdfFromOps(ops) {
  const packed = packSdfOps(ops);
  return (x, y, z) => evalPacked(packed, f(x), f(y), f(z));
}
