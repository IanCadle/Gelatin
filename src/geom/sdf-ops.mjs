// Declarative signed distance fields: a list of plain objects becomes one distance function.
// sdfMesh, the WASM kernel and its JavaScript fallback all read shapes through this file.

import { didYouMean, mat4 } from '../core/index.mjs';
import { validateOpts } from './util.mjs';

/** Sizes each shape takes in `params`, with the defaults used when `params` is left out. */
const PRIMS = {
  sphere: { radius: 0.5 },
  box: { halfWidth: 0.5, halfHeight: 0.5, halfDepth: 0.5 },
  cylinder: { radius: 0.4, halfHeight: 0.5 },
  torus: { ringRadius: 0.5, tubeRadius: 0.15 },
  capsule: { radius: 0.2, halfHeight: 0.4 },
  ellipsoid: { rx: 0.5, ry: 0.35, rz: 0.25 },
  cappedCone: { rBot: 0.5, rTop: 0.25, halfHeight: 0.5 },
  roundBox: { halfWidth: 0.5, halfHeight: 0.5, halfDepth: 0.5 },
};
const PRIM_NAMES = Object.keys(PRIMS);
const COMBINE_NAMES = ['union', 'subtract', 'intersect', 'smoothUnion', 'smoothSubtract', 'smoothIntersect'];
const OP_KEYS = new Set(['prim', 'combine', 'pos', 'rot', 'params', 'smoothK', 'round', 'mirror', 'shell']);
const MIRROR_BITS = { x: 1, y: 2, z: 4 };

/**
 * prim, combine, pos (3), inverse rotation by rows (9), params (3), smoothK, round, mirrorMask, shell.
 * Matches OP_STRIDE in crates/gelatin-solid.
 */
export const SDF_OP_STRIDE = 21;

function nameIndex(value, names, what, where) {
  const i = names.indexOf(value);
  if (i >= 0) return i;
  throw new RangeError(`${where}: unknown ${what} ${JSON.stringify(value)}.${didYouMean(value, names)} Valid: ${names.join(', ')}`);
}

function vector(value, where) {
  const v = value ?? [0, 0, 0];
  if (v.length !== 3 || !Array.from(v).every(Number.isFinite)) {
    throw new RangeError(`${where} must be [x, y, z] finite numbers, got ${JSON.stringify(value)}`);
  }
  return v;
}

function parseMirrorMask(mirror, where) {
  if (mirror === undefined || mirror === null) return 0;
  if (!Array.isArray(mirror)) {
    throw new TypeError(`${where}: mirror must be an array of axes from ['x', 'y', 'z'], got ${JSON.stringify(mirror)}`);
  }
  let mask = 0;
  for (const axis of mirror) {
    const bit = typeof axis === 'string' ? MIRROR_BITS[axis] : 0;
    if (!bit) {
      throw new RangeError(`${where}: unknown mirror axis ${JSON.stringify(axis)}. Valid: x, y, z`);
    }
    mask |= bit;
  }
  return mask;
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

    let round = 0;
    if (op.prim === 'cappedCone') {
      const [rBot, rTop, halfHeight] = sizes;
      if (
        sizes.length < 3 ||
        !Number.isFinite(rBot) || rBot < 0 ||
        !Number.isFinite(rTop) || rTop < 0 ||
        (rBot + rTop) <= 0 ||
        !Number.isFinite(halfHeight) || halfHeight <= 0 ||
        params.slice(3).some((v) => v !== 0)
      ) {
        throw new RangeError(`${where}: cappedCone params must be [rBot >= 0, rTop >= 0 (not both 0), halfHeight > 0], got ${JSON.stringify(op.params)}`);
      }
      if (op.round !== undefined) {
        throw new RangeError(`${where}: round only works with roundBox, not "${op.prim}"`);
      }
    } else if (op.prim === 'roundBox') {
      if (sizes.length < 3 || !sizes.every((v) => Number.isFinite(v) && v > 0) || params.slice(4).some((v) => v !== 0)) {
        throw new RangeError(`${where}: roundBox params must be [halfWidth, halfHeight, halfDepth] (all > 0, optional 4th round >= 0), got ${JSON.stringify(op.params)}`);
      }
      const paramRound = params.length >= 4 ? params[3] : undefined;
      if (paramRound !== undefined && (!Number.isFinite(paramRound) || paramRound < 0)) {
        throw new RangeError(`${where}: roundBox 4th param (round) must be finite and >= 0, got ${paramRound}`);
      }
      if (op.round !== undefined && (!Number.isFinite(op.round) || op.round < 0)) {
        throw new RangeError(`${where}: round must be a finite number >= 0, got ${op.round}`);
      }
      if (op.round !== undefined && paramRound !== undefined && Math.abs(op.round - paramRound) > 1e-9) {
        throw new RangeError(`${where}: conflicting round (${op.round}) and params[3] (${paramRound})`);
      }
      const rawRound = op.round ?? paramRound ?? 0;
      round = Math.min(rawRound, Math.min(sizes[0], sizes[1], sizes[2]));
    } else {
      if (sizes.length < names.length || !sizes.every((v) => Number.isFinite(v) && v > 0) || params.slice(names.length).some((v) => v !== 0)) {
        throw new RangeError(`${where}: ${op.prim} params must be [${names.join(', ')}], all > 0, got ${JSON.stringify(op.params)}`);
      }
      if (op.round !== undefined) {
        throw new RangeError(`${where}: round only works with roundBox, not "${op.prim}"`);
      }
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

    const mirrorMask = parseMirrorMask(op.mirror, where);
    const shell = op.shell ?? 0;
    if (!Number.isFinite(shell) || shell < 0) {
      throw new RangeError(`${where}: shell must be a finite number >= 0, got ${op.shell}`);
    }

    // The columns of a rotation are the rows of its inverse
    const m = mat4.fromTRS(null, vector(op.rot, `${where}: rot`));
    packed.set([
      prim, combine, ...vector(op.pos, `${where}: pos`),
      m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10],
      ...sizes, ...Array(3 - sizes.length).fill(0), k, round, mirrorMask, shell,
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
    const mirrorMask = ops[o + 19] | 0;
    const mx = (mirrorMask & 1) ? Math.abs(x) : x;
    const my = (mirrorMask & 2) ? Math.abs(y) : y;
    const mz = (mirrorMask & 4) ? Math.abs(z) : z;
    const dx = f(mx - ops[o + 2]), dy = f(my - ops[o + 3]), dz = f(mz - ops[o + 4]);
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
      case 4: // capsule along Y
        d = f(length3(qx, f(qy - Math.max(-b, Math.min(b, qy))), qz) - a);
        break;
      case 5: { // ellipsoid [rx, ry, rz] (IQ bound-safe with origin guard)
        const px = f(qx / a), py = f(qy / b), pz = f(qz / c);
        const k0 = length3(px, py, pz);
        const k1 = length3(f(px / a), f(py / b), f(pz / c));
        d = k1 < f(1e-8) ? f(-Math.min(a, Math.min(b, c))) : f(f(k0 * f(k0 - 1)) / k1);
        break;
      }
      case 6: { // cappedCone [rBot, rTop, halfHeight] along +Y (IQ exact)
        const qr = length2(qx, qz);
        const k1x = b, k1y = c;
        const k2x = f(b - a), k2y = f(2 * c);
        const cax = f(qr - Math.min(qr, qy < 0 ? a : b));
        const cay = f(Math.abs(qy) - c);
        const k2Dot = f(f(k2x * k2x) + f(k2y * k2y));
        const t = Math.max(0, Math.min(1, f(f(f(f(k1x - qr) * k2x) + f(f(k1y - qy) * k2y)) / k2Dot)));
        const cbx = f(f(qr - k1x) + f(k2x * t));
        const cby = f(f(qy - k1y) + f(k2y * t));
        const ca2 = f(f(cax * cax) + f(cay * cay));
        const cb2 = f(f(cbx * cbx) + f(cby * cby));
        const dist = f(Math.sqrt(Math.min(ca2, cb2)));
        d = (cbx < 0 && cay < 0) ? f(-dist) : dist;
        break;
      }
      default: { // 7: roundBox [halfWidth, halfHeight, halfDepth] + round
        const rr = Math.min(ops[o + 18], Math.min(a, Math.min(b, c)));
        const bx = Math.max(0, f(a - rr)), by = Math.max(0, f(b - rr)), bz = Math.max(0, f(c - rr));
        const ex = f(Math.abs(qx) - bx), ey = f(Math.abs(qy) - by), ez = f(Math.abs(qz) - bz);
        d = f(f(length3(Math.max(ex, 0), Math.max(ey, 0), Math.max(ez, 0)) + Math.min(Math.max(ex, ey, ez), 0)) - rr);
        break;
      }
    }

    const shell = ops[o + 20];
    if (shell > 0) d = f(Math.abs(d) - shell);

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
 * `{ prim, combine, pos, rot, params, smoothK, round, mirror, shell }`. `rot` is in radians,
 * in the same order as node rotation. Throws on an unknown name, key or bad size.
 * Use it as `sdfMesh(sdfFromOps(shapes), opts)`.
 */
export function sdfFromOps(ops) {
  const packed = packSdfOps(ops);
  return (x, y, z) => evalPacked(packed, f(x), f(y), f(z));
}
