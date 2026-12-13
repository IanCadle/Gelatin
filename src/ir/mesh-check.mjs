// Checks on real triangles: is a mesh sound, and do two placed meshes really cross?
import { problem } from './util.mjs';

/** Can a mesh with these problems still be drawn and tested? */
export const isDrawable = (problems) => problems.every((p) => p.code === 'INSIDE_OUT' || p.code === 'NORMAL');

/** Everything wrong with a mesh, as problems without an owner (`semanticId` null, messages that start with "mesh"). */
export function meshProblems(mesh) {
  const out = [];
  const bad = (code, message, fixHint) => out.push(problem(code, null, message, fixHint));
  const p = mesh?.positions;
  if (!p || p.length < 9) {
    bad('MISSING_MESH', 'mesh has no positions (at least 3 vertices are needed)', 'Assign a MeshData from @gelatin/engine/geom (positions & indices)');
    return out;
  }
  const vertexCount = Math.floor(p.length / 3);
  for (const [name, hint] of [
    ['positions', 'Keep every generator input (radii, divisions, bounds) finite'],
    ['normals', 'Recompute normals with geom.computeNormals(positions, indices)'],
    ['uvs', 'Give finite UVs, or leave them out to get automatic ones'],
    ['attributes', 'Give finite vertex attributes, or leave them out'],
  ]) {
    const k = mesh[name] ? Array.prototype.findIndex.call(mesh[name], (v) => !Number.isFinite(v)) : -1;
    if (k >= 0) bad('NON_FINITE_GEOMETRY', `mesh contains NaN/Infinity in ${name} (float index ${k})`, hint);
  }
  const finite = out.length === 0;

  const n = mesh.normals;
  if (finite && n?.length) {
    const normalCount = Math.floor(n.length / 3);
    let zero = 0;
    for (let i = 0; i < normalCount; i++) {
      if (n[i * 3] ** 2 + n[i * 3 + 1] ** 2 + n[i * 3 + 2] ** 2 < 1e-10) zero++;
    }
    if (zero >= 3 || zero / normalCount > 0.05) {
      bad('NORMAL', `mesh has ${zero}/${normalCount} zero-length vertex normals`, 'Recompute unit normals with geom.computeNormals(positions, indices)');
    }
  }

  const idx = mesh.indices;
  if (idx) {
    if (idx.length < 3) bad('MISSING_MESH', 'mesh has fewer than 3 indices', 'Provide at least one triangle in mesh.indices');
    const k = Array.prototype.findIndex.call(idx, (v) => !Number.isInteger(v) || v < 0 || v >= vertexCount);
    if (k >= 0) {
      bad('INDEX', `mesh has out-of-range index ${idx[k]} at indices[${k}] (vertexCount=${vertexCount})`, `Keep every index an integer in [0, ${vertexCount - 1}]`);
    }
  }
  if (out.length === 0 && idx?.length >= 12) {
    const reason = insideOutReason(mesh);
    if (reason) bad('INSIDE_OUT', `mesh has inverted (inside-out) triangle winding (${reason})`, 'Flip the triangles to outward counter-clockwise order (swap indices[k+1] and indices[k+2])');
  }
  return out;
}

/** Why a sound mesh looks inside out, or null. */
function insideOutReason({ positions: p, normals: n, indices: idx }) {
  let agree = 0;
  let disagree = 0;
  // Closure is only worth testing on meshes of moderate size, because it needs one map entry per edge.
  const edges = idx.length <= 120_000 ? new Map() : null;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < p.length; i += 3) {
    minX = Math.min(minX, p[i]); maxX = Math.max(maxX, p[i]);
    minY = Math.min(minY, p[i + 1]); maxY = Math.max(maxY, p[i + 1]);
    minZ = Math.min(minZ, p[i + 2]); maxZ = Math.max(maxZ, p[i + 2]);
  }
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2;
  const grid = 1e4 / Math.max(1e-12, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ));
  const corner = (v) => `${Math.round(p[v * 3] * grid)},${Math.round(p[v * 3 + 1] * grid)},${Math.round(p[v * 3 + 2] * grid)}`;
  const addEdge = (a, b) => {
    if (a === b) return;
    const opposite = edges.get(`${b}>${a}`) ?? 0;
    if (opposite > 0) edges.set(`${b}>${a}`, opposite - 1);
    else edges.set(`${a}>${b}`, (edges.get(`${a}>${b}`) ?? 0) + 1);
  };
  let volume6 = 0;

  for (let t = 0; t + 2 < idx.length; t += 3) {
    const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
    const ax = p[a] - cx, ay = p[a + 1] - cy, az = p[a + 2] - cz;
    const e1x = p[b] - p[a], e1y = p[b + 1] - p[a + 1], e1z = p[b + 2] - p[a + 2];
    const e2x = p[c] - p[a], e2y = p[c + 1] - p[a + 1], e2z = p[c + 2] - p[a + 2];
    const gx = e1y * e2z - e1z * e2y, gy = e1z * e2x - e1x * e2z, gz = e1x * e2y - e1y * e2x;
    const gl = Math.hypot(gx, gy, gz);
    if (gl > 1e-12 && n?.length) {
      const nx = n[a] + n[b] + n[c], ny = n[a + 1] + n[b + 1] + n[c + 1], nz = n[a + 2] + n[b + 2] + n[c + 2];
      const nl = Math.hypot(nx, ny, nz);
      const dot = nl > 1e-6 ? (gx * nx + gy * ny + gz * nz) / (gl * nl) : 0;
      if (dot > 0.1) agree++;
      else if (dot < -0.1) disagree++;
    }
    volume6 += ax * gx + ay * gy + az * gz;
    if (edges) {
      const ka = corner(idx[t]), kb = corner(idx[t + 1]), kc = corner(idx[t + 2]);
      addEdge(ka, kb);
      addEdge(kb, kc);
      addEdge(kc, ka);
    }
  }

  if (agree + disagree >= 4 && disagree / (agree + disagree) > 0.75) {
    return `${disagree}/${agree + disagree} triangles are wound opposite to their vertex normals`;
  }
  // A closed solid wound outward has a positive signed volume.
  const boxVolume = Math.max(1e-12, (maxX - minX) * (maxY - minY) * (maxZ - minZ));
  if (edges && volume6 < -1e-6 * boxVolume && ![...edges.values()].some((open) => open > 0)) {
    return `closed solid has negative signed volume (${(volume6 / 6).toExponential(2)})`;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Do two placed meshes cross?
// ---------------------------------------------------------------------------
function worldPositions({ mesh, matrix: m }) {
  const p = mesh.positions;
  const out = new Float64Array(p.length);
  for (let i = 0; i + 2 < p.length; i += 3) {
    const x = p[i], y = p[i + 1], z = p[i + 2];
    out[i] = m[0] * x + m[4] * y + m[8] * z + m[12];
    out[i + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
    out[i + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
  }
  return out;
}

const squared = (x, y, z) => x * x + y * y + z * z;

/** Does the segment p0-p1 pass through the inside of triangle abc? Touching an edge does not count. */
function segmentHitsTriangle(s, i, j, t) {
  const px = s[i], py = s[i + 1], pz = s[i + 2];
  const dx = s[j] - px, dy = s[j + 1] - py, dz = s[j + 2] - pz;
  const e1x = t[3] - t[0], e1y = t[4] - t[1], e1z = t[5] - t[2];
  const e2x = t[6] - t[0], e2y = t[7] - t[1], e2z = t[8] - t[2];
  const hx = dy * e2z - dz * e2y, hy = dz * e2x - dx * e2z, hz = dx * e2y - dy * e2x;
  const det = e1x * hx + e1y * hy + e1z * hz;
  if (det * det <= 1e-18 * squared(dx, dy, dz) * squared(e1x, e1y, e1z) * squared(e2x, e2y, e2z)) return false;
  const f = 1 / det;
  const sx = px - t[0], sy = py - t[1], sz = pz - t[2];
  const u = f * (sx * hx + sy * hy + sz * hz);
  if (u < 1e-4 || u > 1 - 1e-4) return false;
  const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
  const v = f * (dx * qx + dy * qy + dz * qz);
  if (v < 1e-4 || u + v > 1 - 1e-4) return false;
  const along = f * (e2x * qx + e2y * qy + e2z * qz);
  return along > 1e-4 && along < 1 - 1e-4;
}

/** Triangles of a mesh that reach into a box, each as 9 coordinates followed by its own bounds. */
function trianglesInBox(wp, idx, lo, hi) {
  const out = [];
  for (let i = 0; i + 2 < idx.length; i += 3) {
    const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
    const t = [wp[a], wp[a + 1], wp[a + 2], wp[b], wp[b + 1], wp[b + 2], wp[c], wp[c + 1], wp[c + 2]];
    let outside = false;
    for (let k = 0; k < 3 && !outside; k++) {
      const min = Math.min(t[k], t[k + 3], t[k + 6]);
      const max = Math.max(t[k], t[k + 3], t[k + 6]);
      outside = max < lo[k] || min > hi[k];
      t.push(min, max);
    }
    if (!outside) out.push(t);
  }
  return out;
}

const trianglesCross = (a, b) =>
  !(a[10] < b[9] || b[10] < a[9] || a[12] < b[11] || b[12] < a[11] || a[14] < b[13] || b[14] < a[13]) && (
    segmentHitsTriangle(a, 0, 3, b) || segmentHitsTriangle(a, 3, 6, b) || segmentHitsTriangle(a, 6, 0, b) ||
    segmentHitsTriangle(b, 0, 3, a) || segmentHitsTriangle(b, 3, 6, a) || segmentHitsTriangle(b, 6, 0, a)
  );

// Three directions and a vote, because one ray can graze an edge and count it twice.
const PROBES = [
  [0.73114, 0.51729, 0.44481],
  [-0.41293, 0.81247, 0.41159],
  [0.29183, -0.47129, 0.83228],
];

function isInside([ox, oy, oz], wp, idx) {
  let votes = 0;
  for (const [dx, dy, dz] of PROBES) {
    let hits = 0;
    for (let i = 0; i + 2 < idx.length; i += 3) {
      const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
      const ax = wp[a], ay = wp[a + 1], az = wp[a + 2];
      const e1x = wp[b] - ax, e1y = wp[b + 1] - ay, e1z = wp[b + 2] - az;
      const e2x = wp[c] - ax, e2y = wp[c + 1] - ay, e2z = wp[c + 2] - az;
      const hx = dy * e2z - dz * e2y, hy = dz * e2x - dx * e2z, hz = dx * e2y - dy * e2x;
      const det = e1x * hx + e1y * hy + e1z * hz;
      if (det * det <= 1e-20 * squared(e1x, e1y, e1z) * squared(e2x, e2y, e2z)) continue;
      const f = 1 / det;
      const sx = ox - ax, sy = oy - ay, sz = oz - az;
      const u = f * (sx * hx + sy * hy + sz * hz);
      if (u < 0 || u > 1) continue;
      const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
      const v = f * (dx * qx + dy * qy + dz * qz);
      if (v < 0 || u + v > 1) continue;
      if (f * (e2x * qx + e2y * qy + e2z * qz) > 0) hits++;
    }
    votes += hits & 1;
  }
  return votes >= 2;
}

const middleOf = (t) => [0, 1, 2].map((k) => (t[k] + t[k + 3] + t[k + 6]) / 3);

// Where in the box two shapes share to look for a point inside both: the middle first, then halfway to each corner.
const SAMPLES = [[0.5, 0.5, 0.5], ...[0, 1, 2, 3, 4, 5, 6, 7].map((b) => [1, 2, 4].map((bit) => (b & bit ? 0.75 : 0.25)))];

/** Same box and at least one shared corner: two copies in the same place, which flicker when drawn. */
function areCoincident(a, b, wpA, wpB) {
  const wa = a.worldBounds, wb = b.worldBounds;
  const tol = 1e-3 * Math.max(Math.hypot(...wa.size), Math.hypot(...wb.size));
  for (let k = 0; k < 3; k++) {
    if (Math.abs(wa.min[k] - wb.min[k]) > tol || Math.abs(wa.max[k] - wb.max[k]) > tol) return false;
  }
  const step = Math.max(1, Math.floor(wpA.length / 3 / 64)) * 3;
  for (let i = 0; i + 2 < wpA.length; i += step) {
    for (let j = 0; j + 2 < wpB.length; j += 3) {
      if ((wpA[i] - wpB[j]) ** 2 + (wpA[i + 1] - wpB[j + 1]) ** 2 + (wpA[i + 2] - wpB[j + 2]) ** 2 <= 4 * tol * tol) return true;
    }
  }
  return false;
}

/**
 * Returns a test for pairs of objects ({ mesh, matrix, worldBounds }) whose boxes overlap. The test says whether the
 * triangles cross or one mesh holds the other: 'none', 'cross', or 'coincident' for two copies in one place. A ring
 * around a post is 'none'. The whole run may look at `budget` triangles; after that the answer is 'unknown'.
 */
export function createOverlapTest(budget = 40_000_000) {
  const placed = new Map();
  const worldOf = (o) => placed.get(o) ?? (placed.set(o, worldPositions(o)), placed.get(o));
  return (a, b) => {
    const idxA = a.mesh.indices, idxB = b.mesh.indices;
    budget -= (idxA.length + idxB.length) / 3;
    if (budget < 0) return 'unknown';
    const wpA = worldOf(a), wpB = worldOf(b);
    if (areCoincident(a, b, wpA, wpB)) return 'coincident';

    const lo = [0, 1, 2].map((k) => Math.max(a.worldBounds.min[k], b.worldBounds.min[k]) - 1e-4);
    const hi = [0, 1, 2].map((k) => Math.min(a.worldBounds.max[k], b.worldBounds.max[k]) + 1e-4);
    const holdBoth = (at) => {
      const p = at.map((f, k) => lo[k] + f * (hi[k] - lo[k]));
      return isInside(p, wpA, idxA) && isInside(p, wpB, idxB);
    };
    if (holdBoth(SAMPLES[0])) return 'cross'; // much cheaper than looking for triangles that cross
    const inA = trianglesInBox(wpA, idxA, lo, hi);
    const inB = trianglesInBox(wpB, idxB, lo, hi);

    // Sort B into a coarse grid over the shared box so that each triangle of A meets only its neighbours.
    const G = inA.length * inB.length > 120_000 ? 8 : 1;
    const cellOf = (v, k) => Math.max(0, Math.min(G - 1, Math.floor(((v - lo[k]) * G) / Math.max(hi[k] - lo[k], 1e-6))));
    const cells = new Map();
    const eachCell = (t, visit) => {
      for (let x = cellOf(t[9], 0); x <= cellOf(t[10], 0); x++) {
        for (let y = cellOf(t[11], 1); y <= cellOf(t[12], 1); y++) {
          for (let z = cellOf(t[13], 2); z <= cellOf(t[14], 2); z++) {
            if (visit((x * G + y) * G + z)) return true;
          }
        }
      }
      return false;
    };
    for (const t of inB) {
      eachCell(t, (key) => {
        if (cells.has(key)) cells.get(key).push(t);
        else cells.set(key, [t]);
      });
    }
    for (const t of inA) {
      const hit = eachCell(t, (key) => {
        const list = cells.get(key) ?? [];
        budget -= list.length;
        return list.some((other) => trianglesCross(t, other));
      });
      if (hit) return 'cross';
      if (budget < 0) return 'unknown';
    }
    if ((inA.length && isInside(middleOf(inA[0]), wpB, idxB)) || (inB.length && isInside(middleOf(inB[0]), wpA, idxA))) return 'cross';
    // Boxes with faces in one plane overlap without any edge passing through the inside of a face.
    return SAMPLES.slice(1).some(holdBoth) ? 'cross' : 'none';
  };
}
