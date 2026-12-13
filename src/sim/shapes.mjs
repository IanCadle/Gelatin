// One shape against a point or another shape, in the space of the shape. Nothing here knows about worlds.

import { clamp } from '../core/index.mjs';
import { EPSILON, TURN_A, VEC_C, abs, dotRow, hypot, max, min, toWorld } from './math.mjs';

// Results and scratch.
export const NEAR = new Float32Array(6); // nearest point on the shape, then the direction away from it
export const TRI = new Float32Array(9); // the triangle at hand: three corners
export const TRI_NORMAL = new Float32Array(3);
export const TRI_POINT = new Float32Array(3); // its point nearest to the one asked about
const TURN_B = new Float32Array(9);
const OFFSET = new Float32Array(3);
export const PLANES = new Float32Array(18); // three corners, or the walls a character touches

/** False for a triangle without a surface. */
export function setTriangleNormal() {
  const e1x = TRI[3] - TRI[0];
  const e1y = TRI[4] - TRI[1];
  const e1z = TRI[5] - TRI[2];
  const e2x = TRI[6] - TRI[0];
  const e2y = TRI[7] - TRI[1];
  const e2z = TRI[8] - TRI[2];
  const nx = e1y * e2z - e1z * e2y;
  const ny = e1z * e2x - e1x * e2z;
  const nz = e1x * e2y - e1y * e2x;
  const length = hypot(nx, ny, nz);
  if (length < EPSILON) return false;
  TRI_NORMAL[0] = nx / length;
  TRI_NORMAL[1] = ny / length;
  TRI_NORMAL[2] = nz / length;
  return true;
}

/** One corner of `TRI`, moved from the space of a body to the world when `axes` is given. */
export function setCorner(corner, x, y, z, atX, atY, atZ, axes, axesAt) {
  if (axes) {
    toWorld(axes, axesAt, x, y, z, VEC_C);
    x = atX + VEC_C[0];
    y = atY + VEC_C[1];
    z = atZ + VEC_C[2];
  }
  TRI[corner * 3] = x;
  TRI[corner * 3 + 1] = y;
  TRI[corner * 3 + 2] = z;
}

export function loadTriangle(points, corners, first, atX, atY, atZ, axes, axesAt) {
  for (let corner = 0; corner < 3; corner++) {
    const at = corners[first + corner] * 3;
    setCorner(corner, points[at], points[at + 1], points[at + 2], atX, atY, atZ, axes, axesAt);
  }
}

/** Write `NEAR` for the surface point `c` nearest to `l`, and return how far apart they are. */
export function setNearest(cx, cy, cz, lx, ly, lz) {
  const rx = lx - cx;
  const ry = ly - cy;
  const rz = lz - cz;
  const distance = hypot(rx, ry, rz);
  NEAR[0] = cx;
  NEAR[1] = cy;
  NEAR[2] = cz;
  if (distance > 1e-6) {
    NEAR[3] = rx / distance;
    NEAR[4] = ry / distance;
    NEAR[5] = rz / distance;
  } else {
    NEAR[3] = 0;
    NEAR[4] = 1;
    NEAR[5] = 0;
  }
  return distance;
}

// Distance from a point to an upright shape at the origin, below 0 inside it. `NEAR` gets the surface point and direction.
export function distanceToCapsule(lx, ly, lz, r, hh) {
  const cy = clamp(ly, -hh, hh);
  const distance = setNearest(0, cy, 0, lx, ly, lz);
  NEAR[0] = NEAR[3] * r;
  NEAR[1] = cy + NEAR[4] * r;
  NEAR[2] = NEAR[5] * r;
  return distance - r;
}

export function distanceToBox(lx, ly, lz, hx, hy, hz) {
  const outside = setNearest(clamp(lx, -hx, hx), clamp(ly, -hy, hy), clamp(lz, -hz, hz), lx, ly, lz);
  if (outside > 1e-6) return outside;
  const point = [lx, ly, lz];
  const half = [hx, hy, hz];
  const gap = point.map((x, k) => half[k] - abs(x));
  const inside = min(...gap);
  const axis = gap.indexOf(inside);
  const side = point[axis] >= 0 ? 1 : -1; // out through the nearest face
  NEAR[3] = NEAR[4] = NEAR[5] = 0;
  NEAR[3 + axis] = side;
  NEAR[axis] = side * half[axis];
  return -inside;
}

export function distanceToCylinder(lx, ly, lz, r, hh) {
  const fromAxis = hypot(lx, lz);
  const pastSide = fromAxis - r;
  const pastCap = abs(ly) - hh;
  const nx = fromAxis > EPSILON ? lx / fromAxis : 1;
  const nz = fromAxis > EPSILON ? lz / fromAxis : 0;
  const up = ly >= 0 ? 1 : -1;
  // The direction comes from which face is nearest, not from the gap between the two points: at a hit that gap is only rounding error.
  let side = max(pastSide, 0);
  let cap = max(pastCap, 0);
  let distance = hypot(side, cap);
  if (distance > 0) {
    side /= distance;
    cap /= distance;
  } else {
    distance = max(pastSide, pastCap);
    side = pastSide > pastCap ? 1 : 0;
    cap = 1 - side;
  }
  const ring = side > 0 ? r : fromAxis;
  NEAR[0] = nx * ring;
  NEAR[1] = cap > 0 ? up * hh : ly;
  NEAR[2] = nz * ring;
  NEAR[3] = nx * side;
  NEAR[4] = up * cap;
  NEAR[5] = nz * side;
  return distance;
}

/** Write the point of `TRI` nearest to `p` into `TRI_POINT`. */
export function closestOnTriangle(px, py, pz) {
  const ax = TRI[0];
  const ay = TRI[1];
  const az = TRI[2];
  const abx = TRI[3] - ax;
  const aby = TRI[4] - ay;
  const abz = TRI[5] - az;
  const acx = TRI[6] - ax;
  const acy = TRI[7] - ay;
  const acz = TRI[8] - az;
  const along = (ux, uy, uz, corner) => ux * (px - TRI[corner]) + uy * (py - TRI[corner + 1]) + uz * (pz - TRI[corner + 2]);
  const d1 = along(abx, aby, abz, 0);
  const d2 = along(acx, acy, acz, 0);
  let u = 0;
  let v = 0;
  if (d1 > 0 || d2 > 0) {
    const d3 = along(abx, aby, abz, 3);
    const d4 = along(acx, acy, acz, 3);
    const vc = d1 * d4 - d3 * d2;
    if (d3 >= 0 && d4 <= d3) u = 1;
    else if (vc <= 0 && d1 >= 0 && d3 <= 0) u = d1 / (d1 - d3);
    else {
      const d5 = along(abx, aby, abz, 6);
      const d6 = along(acx, acy, acz, 6);
      const vb = d5 * d2 - d1 * d6;
      if (d6 >= 0 && d5 <= d6) v = 1;
      else if (vb <= 0 && d2 >= 0 && d6 <= 0) v = d2 / (d2 - d6);
      else {
        const va = d3 * d6 - d5 * d4;
        if (va <= 0 && d4 >= d3 && d5 >= d6) {
          v = (d4 - d3) / (d4 - d3 + d5 - d6);
          u = 1 - v;
        } else {
          const k = 1 / (va + vb + vc);
          u = vb * k;
          v = vc * k;
        }
      }
    }
  }
  TRI_POINT[0] = ax + abx * u + acx * v;
  TRI_POINT[1] = ay + aby * u + acy * v;
  TRI_POINT[2] = az + abz * u + acz * v;
}

/** The least distance from a segment to a convex shape: it has one lowest place, which 16 rounds of golden-section search find. */
export function minAlongSegment(distanceAt, ax, ay, az, ux, uy, uz) {
  if (hypot(ux, uy, uz) <= 1e-6) return distanceAt(ax, ay, az);
  let lo = 0;
  let hi = 1;
  for (let k = 0; k < 16; k++) {
    const m1 = lo + (hi - lo) * 0.382;
    const m2 = lo + (hi - lo) * 0.618;
    if (distanceAt(ax + ux * m1, ay + uy * m1, az + uz * m1) < distanceAt(ax + ux * m2, ay + uy * m2, az + uz * m2)) hi = m2;
    else lo = m1;
  }
  let best = (lo + hi) * 0.5;
  let bestDistance = distanceAt(ax + ux * best, ay + uy * best, az + uz * best);
  let startDistance = distanceAt(ax, ay, az);
  if (startDistance < bestDistance) {
    bestDistance = startDistance;
    best = 0;
  }
  if (distanceAt(ax + ux, ay + uy, az + uz) < bestDistance) best = 1;
  return distanceAt(ax + ux * best, ay + uy * best, az + uz * best);
}

/** Two turned boxes, by the 15 directions in which they could be apart. `turn` is box B as box A sees it. */
export function boxHitsBox(ax, ay, az, axesA, halfA, bx, by, bz, axesB, axesBAt, halfB) {
  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;
  const turn = TURN_A;
  const grown = TURN_B;
  const offset = OFFSET;
  for (let i = 0; i < 3; i++) {
    const rowA = i * 3;
    offset[i] = dotRow(axesA, rowA, dx, dy, dz);
    for (let j = 0; j < 3; j++) {
      const rowB = axesBAt + j * 3;
      const cosine = dotRow(axesA, rowA, axesB[rowB], axesB[rowB + 1], axesB[rowB + 2]);
      turn[rowA + j] = cosine;
      grown[rowA + j] = abs(cosine) + 1e-6;
    }
  }
  for (let i = 0; i < 3; i++) {
    if (abs(offset[i]) > halfA[i] + halfB[0] * grown[i * 3] + halfB[1] * grown[i * 3 + 1] + halfB[2] * grown[i * 3 + 2]) return false;
    if (
      abs(offset[0] * turn[i] + offset[1] * turn[3 + i] + offset[2] * turn[6 + i]) >
      halfA[0] * grown[i] + halfA[1] * grown[3 + i] + halfA[2] * grown[6 + i] + halfB[i]
    )
      return false;
  }
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) {
      const i1 = (i + 1) % 3;
      const i2 = (i + 2) % 3;
      const j1 = (j + 1) % 3;
      const j2 = (j + 2) % 3;
      if (
        abs(offset[i2] * turn[i1 * 3 + j] - offset[i1] * turn[i2 * 3 + j]) >
        halfA[i1] * grown[i2 * 3 + j] + halfA[i2] * grown[i1 * 3 + j] + halfB[j1] * grown[i * 3 + j2] + halfB[j2] * grown[i * 3 + j1]
      )
        return false;
    }
  return true;
}

/**
 * Box against upright cylinder, exact. `center` and `axes` are those of the box, in cylinder space.
 * Cuts the box to the cylinder's height, then asks whether what is left comes within `r` of the axis.
 */
export function boxHitsCylinder(center, axes, hx, hy, hz, r, hh) {
  const corners = [];
  const outline = [];
  for (let i = 0; i < 8; i++) {
    const x = i & 1 ? hx : -hx;
    const y = i & 2 ? hy : -hy;
    const z = i & 4 ? hz : -hz;
    const corner = [0, 0, 0];
    for (let k = 0; k < 3; k++) corner[k] = center[k] + axes[k] * x + axes[3 + k] * y + axes[6 + k] * z;
    corners.push(corner);
    if (abs(corner[1]) <= hh) outline.push([corner[0], corner[2]]);
  }
  for (let i = 0; i < 8; i++)
    for (const bit of [1, 2, 4])
      if (!(i & bit))
        for (const y of [-hh, hh]) {
          const from = corners[i];
          const to = corners[i | bit];
          const fromGap = from[1] - y;
          const toGap = to[1] - y;
          if (fromGap * toGap < 0) {
            const t = fromGap / (fromGap - toGap);
            outline.push([from[0] + (to[0] - from[0]) * t, from[2] + (to[2] - from[2]) * t]);
          }
        }
  // Distance from the axis to the flat outline of those points. Its edges are among the point pairs.
  let outside = outline.length === 0;
  for (const [px, pz] of outline) {
    let edge = true;
    for (const [qx, qz] of outline) {
      const ux = qx - px;
      const uz = qz - pz;
      const lengthSquared = ux * ux + uz * uz;
      const t = lengthSquared > 0 ? clamp(-(px * ux + pz * uz) / lengthSquared, 0, 1) : 0;
      if (hypot(px + ux * t, pz + uz * t) <= r) return true;
      if (px * qz - pz * qx < 0) edge = false;
    }
    outside ||= edge; // every point lies on one side of the line through the axis and this one
  }
  return !outside;
}

/** The triangle in `PLANES` against a box at the origin. */
export function triangleHitsBox(hx, hy, hz) {
  const [a0, a1, a2, b0, b1, b2, c0, c1, c2] = PLANES;
  const meets = (ux, uy, uz) => {
    const p0 = ux * a0 + uy * a1 + uz * a2;
    const p1 = ux * b0 + uy * b1 + uz * b2;
    const p2 = ux * c0 + uy * c1 + uz * c2;
    const reach = abs(ux) * hx + abs(uy) * hy + abs(uz) * hz;
    return min(p0, p1, p2) <= reach && max(p0, p1, p2) >= -reach;
  };
  if (!meets(1, 0, 0) || !meets(0, 1, 0) || !meets(0, 0, 1)) return false;
  const edges = [
    [b0 - a0, b1 - a1, b2 - a2],
    [c0 - b0, c1 - b1, c2 - b2],
    [a0 - c0, a1 - c1, a2 - c2],
  ];
  const [[ux, uy, uz], [vx, vy, vz]] = edges;
  if (!meets(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)) return false;
  for (const [ex, ey, ez] of edges) if (!meets(0, -ez, ey) || !meets(ez, 0, -ex) || !meets(-ey, ex, 0)) return false;
  return true;
}
