// Distance function for a declarative list of SDF primitives, the form JSON documents use:
// { prim, pos?, rot?, params?, combine?, smoothK? }.
import { mat4 } from '../core/index.mjs';
import { didYouMean } from './util.mjs';

const { hypot, abs, min, max } = Math;

const PRIMS = {
  sphere: (x, y, z, [r = 0.5]) => hypot(x, y, z) - r,
  box: (x, y, z, [hx = 0.5, hy = 0.5, hz = 0.5]) => {
    const a = abs(x) - hx, b = abs(y) - hy, c = abs(z) - hz;
    return hypot(max(a, 0), max(b, 0), max(c, 0)) + min(max(a, b, c), 0);
  },
  cylinder: (x, y, z, [r = 0.4, halfHeight = 0.5]) => {
    const a = hypot(x, z) - r, b = abs(y) - halfHeight;
    return min(max(a, b), 0) + hypot(max(a, 0), max(b, 0));
  },
  torus: (x, y, z, [major = 0.5, minor = 0.15]) => hypot(hypot(x, z) - major, y) - minor,
};

const smin = (a, b, k) => {
  if (!(k > 1e-6)) return min(a, b);
  const h = max(k - abs(a - b), 0) / k;
  return min(a, b) - h * h * k * 0.25;
};
const COMBINE = {
  union: (d, e) => min(d, e),
  subtract: (d, e) => max(d, -e),
  intersect: (d, e) => max(d, e),
  smoothUnion: smin,
  smoothSubtract: (d, e, k) => -smin(-d, e, k),
  smoothIntersect: (d, e, k) => -smin(-d, -e, k),
};
const KEYS = ['prim', 'pos', 'rot', 'params', 'combine', 'smoothK'];

const lookup = (table, name, what, i) => {
  if (Object.hasOwn(table, name)) return table[name];
  throw new RangeError(`primitives[${i}]: unknown ${what} "${name}"${didYouMean(name, Object.keys(table))}. Valid: ${Object.keys(table).join(', ')}`);
};

export function sdfFromPrimitives(primitives) {
  if (!Array.isArray(primitives) || primitives.length === 0) {
    throw new TypeError('"primitives" must be a non-empty array of { prim, pos?, rot?, params?, combine?, smoothK? }');
  }
  const ops = primitives.map((p, i) => {
    for (const k of Object.keys(p ?? {})) {
      if (!KEYS.includes(k)) throw new TypeError(`primitives[${i}]: unknown key "${k}"${didYouMean(k, KEYS)}. Valid: ${KEYS.join(', ')}`);
    }
    const numbers = [p?.params ?? [], p?.pos ?? [0, 0, 0], p?.rot ?? [0, 0, 0]];
    if (numbers.some((n, j) => !Array.isArray(n) || (j > 0 && n.length !== 3) || !n.every(Number.isFinite))) {
      throw new TypeError(`primitives[${i}]: params, pos and rot must be arrays of finite numbers`);
    }
    if (i === 0 && p.combine !== undefined && p.combine !== 'union') {
      throw new RangeError(`primitives[0]: combine "${p.combine}" has nothing to act on; the first primitive is always the starting shape`);
    }
    return {
      dist: lookup(PRIMS, p?.prim, 'prim', i),
      combine: lookup(COMBINE, p.combine ?? 'union', 'combine', i),
      params: numbers[0],
      k: p.smoothK ?? 0,
      inv: mat4.invert(mat4.fromTRS(numbers[1], numbers[2], [1, 1, 1], null, new Float64Array(16)), new Float64Array(16)),
    };
  });
  return (x, y, z) => {
    let d = 0;
    for (let i = 0; i < ops.length; i++) {
      const { dist, combine, params, k, inv: m } = ops[i];
      const e = dist(
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
        params,
      );
      d = i === 0 ? e : combine(d, e, k);
    }
    return d;
  };
}
