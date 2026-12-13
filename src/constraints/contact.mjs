// Where real shapes meet. The solver thinks in boxes; here a node's own triangles say how far it can move before it
// touches, how high its surface is at a point, and how far a turned shape really reaches.

import { computeBounds, mat4, transformBounds, vec3 } from '../core/index.mjs';
import { buildBVH, walkBVH } from '../sim/bvh.mjs';
import { moveToGap, obbTopYAt } from './boxes.mjs';
import { unit } from './frames.mjs';

/** The triangles a node is drawn with. A span is drawn at another size than its mesh, so there only its box is known. */
const meshOf = (n) => (!n.spanFrame && n.mesh?.positions?.length >= 9 && n.mesh.indices?.length >= 3 ? n.mesh : null);

const LINEAR = [0, 1, 2, 4, 5, 6, 8, 9, 10];
const turnKey = (m) => LINEAR.map((k) => m[k]).join();
const isUnturned = (m) => [1, 2, 4, 6, 8, 9].every((k) => Math.abs(m[k]) < 1e-12);

const reaches = new WeakMap(); // node -> its bounds around its own origin, for the turn it had last

/** World bounds of a node: around the shape itself, not around its turned box, which a leaning cylinder does not fill. */
export function boundsOf(n) {
  const mesh = meshOf(n), m = n.matrix;
  if (!mesh || isUnturned(m)) return transformBounds(n.localBounds, m);
  const key = turnKey(m);
  if (reaches.get(n)?.key !== key) {
    const p = mesh.positions, turned = new Float64Array(p.length);
    for (let i = 0; i < p.length; i++) { const at = i - (i % 3), k = i % 3; turned[i] = m[k] * p[at] + m[k + 4] * p[at + 1] + m[k + 8] * p[at + 2]; }
    reaches.set(n, { key, ...computeBounds(turned) });
  }
  const { min, max } = reaches.get(n), at = [m[12], m[13], m[14]];
  return transformBounds({ min: vec3.add(min, at), max: vec3.add(max, at) }, mat4.identity());
}

/**
 * The triangles of a mesh seen along `way`. A corner is [u, v, h]: h along it, u and v across it, from the node's
 * origin. Triangles seen edge-on are left out. The rest are listed highest first, and in a tree.
 */
function project({ positions: p, indices }, m, way) {
  const right = vec3.normalize(vec3.cross(unit(Math.abs(way[1]) > 0.9 ? 0 : 1), way));
  const axes = [right, vec3.cross(way, right), way];
  const corner = (i) => {
    const v = mat4.transformPoint(m, [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]]);
    return axes.map((a) => a[0] * (v[0] - m[12]) + a[1] * (v[1] - m[13]) + a[2] * (v[2] - m[14]));
  };
  const corners = Array.from({ length: p.length / 3 | 0 }, (_, i) => corner(i));
  const span = (list, k) => [list.reduce((a, c) => Math.min(a, c[k]), Infinity), list.reduce((a, c) => Math.max(a, c[k]), -Infinity)];
  const [u0, u1] = span(corners, 0), [v0, v1] = span(corners, 1);
  const width = Math.max(u1 - u0, v1 - v0);
  const tris = [];
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const t = [corners[indices[i]], corners[indices[i + 1]], corners[indices[i + 2]]];
    const area = cross(t[0], t[1], t[2]);
    if (Math.abs(area) > 1e-12 * width * width) tris.push({ t: area > 0 ? t : [t[0], t[2], t[1]], u: span(t, 0), v: span(t, 1), h: span(t, 2) });
  }
  tris.sort((a, b) => b.h[1] - a.h[1]);
  const tree = buildBVH({ positions: tris.flatMap((tri) => tri.t.flat()), indices: Uint32Array.from({ length: tris.length * 3 }, (_, i) => i) });
  const { bvhMin: lo, bvhMax: hi, triOrder } = tree, slack = 1e-6 * Math.max(width, ...hi.subarray(0, 3).map(Math.abs)); // the boxes are rounded
  /** Visit the triangles that may be over a rectangle and reach above `floor()`, the higher ones first. */
  const search = (u, v, floor, visit) => walkBVH(
    tree,
    (node) => {
      const i = node * 3;
      return lo[i] - slack > u[1] || hi[i] + slack < u[0] || lo[i + 1] - slack > v[1] || hi[i + 1] + slack < v[0] || hi[i + 2] + slack <= floor() ? -1 : Math.max(0, hi[2] - hi[i + 2]);
    },
    (start, end) => { for (let k = start; k < end; k++) visit(tris[triOrder[k]]); },
  );
  return { axes, tris, width, search };
}

const cross = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);

/** Height of a triangle over a point. Kept between its corners, because a steep one is sensitive to rounding. */
function heightOver({ t: [a, b, c], h }, p) {
  const area = cross(a, b, c), kb = cross(a, p, c) / area, kc = cross(a, b, p) / area;
  return Math.max(h[0], Math.min(h[1], a[2] + kb * (b[2] - a[2]) + kc * (c[2] - a[2])));
}

/** The part two triangles share when seen along the way, as a polygon; null when that is no more than a seam. */
function shared(a, b, seam) {
  let shape = a;
  for (let i = 0; i < 3 && shape.length > 0; i++) {
    const p = b[i], q = b[(i + 1) % 3];
    shape = shape.flatMap((from, k) => {
      const to = shape[(k + 1) % shape.length], x = cross(p, q, from), y = cross(p, q, to);
      const cut = (x < 0) !== (y < 0) ? [[0, 1].map((e) => from[e] + (x / (x - y)) * (to[e] - from[e]))] : [];
      return x < 0 ? cut : [from, ...cut];
    });
  }
  const area = shape.reduce((sum, p, k) => sum + cross(shape[0], p, shape[(k + 1) % shape.length]), 0);
  const round = shape.reduce((sum, p, k) => sum + Math.hypot(p[0] - shape[(k + 1) % shape.length][0], p[1] - shape[(k + 1) % shape.length][1]), 0);
  return area > seam * round ? shape : null;
}

/** Contact and height queries that share what they have worked out. `node` is anything with { mesh, matrix, obb }. */
export function createSurfaces() {
  const seen = new Map();
  const view = (node, way) => {
    const mesh = meshOf(node);
    if (!mesh) return null;
    if (!seen.has(mesh)) seen.set(mesh, new Map());
    const key = `${turnKey(node.matrix)}/${way.join()}`, known = seen.get(mesh);
    if (!known.has(key)) known.set(key, project(mesh, node.matrix, way));
    return known.get(key);
  };
  const origin = ({ matrix: m }, { axes }) => axes.map((a) => a[0] * m[12] + a[1] * m[13] + a[2] * m[14]);

  /** How far `n` moves along `way` to rest on the far side of `target`. Null when one passes beside the other. */
  const rest = (a, b, target, n) => {
    const from = origin(target, a), [du, dv, dh] = origin(n, b).map((v, k) => v - from[k]);
    const seam = 1e-6 * Math.min(a.width, b.width);
    let best = -Infinity;
    for (let k = b.tris.length - 1; k >= 0; k--) {
      const tri = b.tris[k], u = [tri.u[0] + du, tri.u[1] + du], v = [tri.v[0] + dv, tri.v[1] + dv];
      const low = tri.h[0] + dh;
      if (a.tris.length === 0 || a.tris[0].h[1] - low <= best) continue;
      const moved = tri.t.map((c) => [c[0] + du, c[1] + dv]);
      a.search(u, v, () => best + low, (other) => {
        if (other.h[1] - low <= best || other.u[0] > u[1] || other.u[1] < u[0] || other.v[0] > v[1] || other.v[1] < v[0]) return;
        for (const p of shared(moved, other.t, seam) ?? []) best = Math.max(best, heightOver(other, p) - heightOver(tri, [p[0] - du, p[1] - dv]) - dh);
      });
    }
    return best === -Infinity ? null : best;
  };

  return {
    /** moveToGap() for the shapes themselves, where both have one. `miss` is Infinity when only their boxes would meet. */
    contact(target, n, way, gap) {
      const box = moveToGap(target.obb, n.obb, way, gap);
      const a = view(target, way), b = a && view(n, way);
      if (box.miss !== null || !a?.tris.length || !b?.tris.length) return box;
      const real = rest(a, b, target, n);
      if (real === null) return { ...box, miss: Infinity };
      return { ...box, step: box.step + real - (gap === 0 ? box : moveToGap(target.obb, n.obb, way, 0)).step };
    },
    /** Height of the top of `node` over a point, or null beside it. */
    heightAt(node, x, z) {
      const a = view(node, unit(1));
      if (!a?.tris.length) return obbTopYAt(node.obb, x, z);
      const from = origin(node, a), world = [a.axes[0][0] * x + a.axes[0][2] * z, a.axes[1][0] * x + a.axes[1][2] * z];
      const p = [world[0] - from[0], world[1] - from[1]];
      let best = -Infinity;
      a.search([p[0], p[0]], [p[1], p[1]], () => best, (tri) => {
        const [q, r, s] = tri.t, slack = -1e-9 * a.width * a.width;
        if (cross(q, r, p) >= slack && cross(r, s, p) >= slack && cross(s, q, p) >= slack) best = Math.max(best, heightOver(tri, p));
      });
      return best === -Infinity ? null : best + from[2];
    },
  };
}

/**
 * The ground at (x, z) for something at height `y`: the highest of `grounds` that starts below it, so the floor of a
 * storey and not its ceiling, or else the lowest one above. Null where there is none.
 */
export function groundUnder(grounds, surfaces, x, y, z) {
  const here = grounds.filter((g) => x >= g.worldBounds.min[0] - 1e-6 && x <= g.worldBounds.max[0] + 1e-6 && z >= g.worldBounds.min[2] - 1e-6 && z <= g.worldBounds.max[2] + 1e-6)
    .map((node) => ({ node, y: surfaces.heightAt(node, x, z), low: node.worldBounds.min[1] }))
    .filter((g) => g.y !== null);
  const below = here.filter((g) => g.low <= y + 1e-6);
  return below.length > 0 ? below.reduce((a, b) => (b.y > a.y ? b : a)) : here.sort((a, b) => a.y - b.y)[0] ?? null;
}
