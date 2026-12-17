// One shape against a point or another shape, in the space of the shape. Nothing here knows about worlds.

import { clamp } from '../core/index.mjs';
import { EPSILON, TURN_A, VEC_C, abs, dotRow, hypot, max, min, sqrt, toWorld } from './math.mjs';

// Results and scratch.
export const NEAR = new Float32Array(6); // nearest point on the shape, then the direction away from it
export const TRI = new Float32Array(9); // the triangle at hand: three corners
export const TRI_NORMAL = new Float32Array(3);
export const TRI_POINT = new Float32Array(3); // its point nearest to the one asked about
export const TRI_BARY = new Float64Array(3); // [w, u, v] barycentric weights of TRI_POINT
export const TRI_Q = new Float64Array(4); // [px, py, pz, dSq] zero-box scratch for closestOnTriangleIndexed
export const SEG_PAIR = new Float64Array(6); // closest points [c1x, c1y, c1z, c2x, c2y, c2z] for closestSegmentSegment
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
  const gx = hx - abs(lx);
  const gy = hy - abs(ly);
  const gz = hz - abs(lz);
  let inside, axis, side, halfVal;
  if (gx <= gy && gx <= gz) { inside = gx; axis = 0; side = lx >= 0 ? 1 : -1; halfVal = hx; }
  else if (gy <= gz) { inside = gy; axis = 1; side = ly >= 0 ? 1 : -1; halfVal = hy; }
  else { inside = gz; axis = 2; side = lz >= 0 ? 1 : -1; halfVal = hz; }
  NEAR[3] = NEAR[4] = NEAR[5] = 0;
  NEAR[3 + axis] = side;
  NEAR[axis] = side * halfVal;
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

/**
 * Exact closest point on triangle (ax,ay,az)-(bx,by,bz)-(cx,cy,cz) to point (px,py,pz) (Ericson RTCD §5.1.5).
 * Writes closest point to `TRI_POINT` and barycentric `[1-u-v, u, v]` to `TRI_BARY`. Returns squared distance.
 */
export function closestOnTrianglePoints(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  let u = 0;
  let v = 0;
  if (d1 > 0 || d2 > 0) {
    const bpx = px - bx, bpy = py - by, bpz = pz - bz;
    const d3 = abx * bpx + aby * bpy + abz * bpz;
    const d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0 && d4 <= d3) {
      u = 1;
    } else {
      const vc = d1 * d4 - d3 * d2;
      if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        u = d1 / (d1 - d3);
      } else {
        const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
        const d5 = abx * cpx + aby * cpy + abz * cpz;
        const d6 = acx * cpx + acy * cpy + acz * cpz;
        if (d6 >= 0 && d5 <= d6) {
          v = 1;
        } else {
          const vb = d5 * d2 - d1 * d6;
          if (vb <= 0 && d2 >= 0 && d6 <= 0) {
            v = d2 / (d2 - d6);
          } else {
            const va = d3 * d6 - d5 * d4;
            if (va <= 0 && d4 >= d3 && d5 >= d6) {
              const denom = d4 - d3 + (d5 - d6);
              v = denom > 0 ? (d4 - d3) / denom : 0;
              u = 1 - v;
            } else {
              const denom = va + vb + vc;
              if (denom > 0) {
                const k = 1 / denom;
                u = vb * k;
                v = vc * k;
              }
            }
          }
        }
      }
    }
  }
  const qx = ax + abx * u + acx * v;
  const qy = ay + aby * u + acy * v;
  const qz = az + abz * u + acz * v;
  TRI_POINT[0] = qx;
  TRI_POINT[1] = qy;
  TRI_POINT[2] = qz;
  TRI_BARY[0] = 1 - u - v;
  TRI_BARY[1] = u;
  TRI_BARY[2] = v;
  const dx = px - qx, dy = py - qy, dz = pz - qz;
  return dx * dx + dy * dy + dz * dz;
}

/**
 * Zero-boxing indexed triangle closest-point query: reads query point from `TRI_Q[0..2]`,
 * writes closest point to `TRI_POINT`, barycentrics to `TRI_BARY`, and squared distance to `TRI_Q[3]`.
 * Takes only typed-array + integer Smi arguments so V8 allocates zero HeapNumbers across call boundaries.
 */
export function closestOnTriangleIndexed(points, i0, i1, i2) {
  const px = TRI_Q[0], py = TRI_Q[1], pz = TRI_Q[2];
  const ax = points[i0], ay = points[i0 + 1], az = points[i0 + 2];
  const bx = points[i1], by = points[i1 + 1], bz = points[i1 + 2];
  const cx = points[i2], cy = points[i2 + 1], cz = points[i2 + 2];
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  let u = 0;
  let v = 0;
  if (d1 > 0 || d2 > 0) {
    const bpx = px - bx, bpy = py - by, bpz = pz - bz;
    const d3 = abx * bpx + aby * bpy + abz * bpz;
    const d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0 && d4 <= d3) {
      u = 1;
    } else {
      const vc = d1 * d4 - d3 * d2;
      if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        u = d1 / (d1 - d3);
      } else {
        const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
        const d5 = abx * cpx + aby * cpy + abz * cpz;
        const d6 = acx * cpx + acy * cpy + acz * cpz;
        if (d6 >= 0 && d5 <= d6) {
          v = 1;
        } else {
          const vb = d5 * d2 - d1 * d6;
          if (vb <= 0 && d2 >= 0 && d6 <= 0) {
            v = d2 / (d2 - d6);
          } else {
            const va = d3 * d6 - d5 * d4;
            if (va <= 0 && d4 >= d3 && d5 >= d6) {
              const denom = d4 - d3 + (d5 - d6);
              v = denom > 0 ? (d4 - d3) / denom : 0;
              u = 1 - v;
            } else {
              const denom = va + vb + vc;
              if (denom > 0) {
                const k = 1 / denom;
                u = vb * k;
                v = vc * k;
              }
            }
          }
        }
      }
    }
  }
  const qx = ax + abx * u + acx * v;
  const qy = ay + aby * u + acy * v;
  const qz = az + abz * u + acz * v;
  TRI_POINT[0] = qx;
  TRI_POINT[1] = qy;
  TRI_POINT[2] = qz;
  TRI_BARY[0] = 1 - u - v;
  TRI_BARY[1] = u;
  TRI_BARY[2] = v;
  const dx = px - qx, dy = py - qy, dz = pz - qz;
  TRI_Q[3] = dx * dx + dy * dy + dz * dz;
}

/** Write the point of `TRI` nearest to `p` into `TRI_POINT` (and barycentrics into `TRI_BARY`). */
export function closestOnTriangle(px, py, pz) {
  return closestOnTrianglePoints(px, py, pz, TRI[0], TRI[1], TRI[2], TRI[3], TRI[4], TRI[5], TRI[6], TRI[7], TRI[8]);
}

/**
 * Analytic closest points between two 3D line segments P1-Q1 and P2-Q2 (Ericson RTCD §5.1.9).
 * Writes [c1x, c1y, c1z, c2x, c2y, c2z] into `SEG_PAIR` and returns squared distance.
 */
export function closestSegmentSegment(p1x, p1y, p1z, q1x, q1y, q1z, p2x, p2y, p2z, q2x, q2y, q2z) {
  const d1x = q1x - p1x, d1y = q1y - p1y, d1z = q1z - p1z;
  const d2x = q2x - p2x, d2y = q2y - p2y, d2z = q2z - p2z;
  const rx = p1x - p2x, ry = p1y - p2y, rz = p1z - p2z;
  const a = d1x * d1x + d1y * d1y + d1z * d1z;
  const e = d2x * d2x + d2y * d2y + d2z * d2z;
  const f = d2x * rx + d2y * ry + d2z * rz;
  let s, t;
  if (a <= 1e-14 && e <= 1e-14) {
    s = t = 0;
  } else if (a <= 1e-14) {
    s = 0;
    t = clamp(f / e, 0, 1);
  } else {
    const c = d1x * rx + d1y * ry + d1z * rz;
    if (e <= 1e-14) {
      t = 0;
      s = clamp(-c / a, 0, 1);
    } else {
      const b = d1x * d2x + d1y * d2y + d1z * d2z;
      const denom = a * e - b * b;
      s = denom > 1e-14 ? clamp((b * f - c * e) / denom, 0, 1) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp(-c / a, 0, 1);
      } else if (t > 1) {
        t = 1;
        s = clamp((b - c) / a, 0, 1);
      }
    }
  }
  const c1x = p1x + d1x * s, c1y = p1y + d1y * s, c1z = p1z + d1z * s;
  const c2x = p2x + d2x * t, c2y = p2y + d2y * t, c2z = p2z + d2z * t;
  SEG_PAIR[0] = c1x; SEG_PAIR[1] = c1y; SEG_PAIR[2] = c1z;
  SEG_PAIR[3] = c2x; SEG_PAIR[4] = c2y; SEG_PAIR[5] = c2z;
  const dx = c1x - c2x, dy = c1y - c2y, dz = c1z - c2z;
  return dx * dx + dy * dy + dz * dz;
}

/**
 * Exact analytic closest distance between a 3D segment P0=(ax,ay,az) -> P1=(ax+ux,ay+uy,az+uz) and `TRI`.
 * Checks plane pierce, both endpoints vs triangle, and segment vs all 3 triangle edges (Ericson RTCD §5.1.9).
 * Writes closest point on `TRI` and outward unit normal into `NEAR` and returns distance.
 */
export function segmentToTriangle(ax, ay, az, ux, uy, uz) {
  const segLenSq = ux * ux + uy * uy + uz * uz;
  if (segLenSq <= 1e-12) {
    const dSq = closestOnTriangle(ax, ay, az);
    const d = sqrt(dSq);
    setNearest(TRI_POINT[0], TRI_POINT[1], TRI_POINT[2], ax, ay, az);
    if (d <= 1e-6) { NEAR[3] = TRI_NORMAL[0]; NEAR[4] = TRI_NORMAL[1]; NEAR[5] = TRI_NORMAL[2]; }
    return d;
  }

  let bestSq = Infinity;
  let bestCx = 0, bestCy = 0, bestCz = 0;
  let bestLx = ax, bestLy = ay, bestLz = az;

  // 1. Check if segment pierces triangle plane (distance 0 if inside triangle).
  const denom = ux * TRI_NORMAL[0] + uy * TRI_NORMAL[1] + uz * TRI_NORMAL[2];
  if (abs(denom) > 1e-9) {
    const num = (TRI[0] - ax) * TRI_NORMAL[0] + (TRI[1] - ay) * TRI_NORMAL[1] + (TRI[2] - az) * TRI_NORMAL[2];
    const t = num / denom;
    if (t > 0 && t < 1) {
      const ix = ax + ux * t, iy = ay + uy * t, iz = az + uz * t;
      const dSq = closestOnTriangle(ix, iy, iz);
      if (dSq < bestSq) {
        bestSq = dSq;
        bestCx = TRI_POINT[0]; bestCy = TRI_POINT[1]; bestCz = TRI_POINT[2];
        bestLx = ix; bestLy = iy; bestLz = iz;
        if (bestSq <= 1e-12) {
          NEAR[0] = bestCx; NEAR[1] = bestCy; NEAR[2] = bestCz;
          NEAR[3] = TRI_NORMAL[0]; NEAR[4] = TRI_NORMAL[1]; NEAR[5] = TRI_NORMAL[2];
          return 0;
        }
      }
    }
  }

  // 2. Endpoint P0 vs triangle.
  let dSq = closestOnTriangle(ax, ay, az);
  if (dSq < bestSq) {
    bestSq = dSq;
    bestCx = TRI_POINT[0]; bestCy = TRI_POINT[1]; bestCz = TRI_POINT[2];
    bestLx = ax; bestLy = ay; bestLz = az;
  }

  // 3. Endpoint P1 vs triangle.
  const bx = ax + ux, by = ay + uy, bz = az + uz;
  dSq = closestOnTriangle(bx, by, bz);
  if (dSq < bestSq) {
    bestSq = dSq;
    bestCx = TRI_POINT[0]; bestCy = TRI_POINT[1]; bestCz = TRI_POINT[2];
    bestLx = bx; bestLy = by; bestLz = bz;
  }

  // 4. Segment vs each of the 3 triangle edges (Ericson RTCD §5.1.9).
  dSq = closestSegmentSegment(ax, ay, az, bx, by, bz, TRI[0], TRI[1], TRI[2], TRI[3], TRI[4], TRI[5]);
  if (dSq < bestSq) {
    bestSq = dSq;
    bestLx = SEG_PAIR[0]; bestLy = SEG_PAIR[1]; bestLz = SEG_PAIR[2];
    bestCx = SEG_PAIR[3]; bestCy = SEG_PAIR[4]; bestCz = SEG_PAIR[5];
  }
  dSq = closestSegmentSegment(ax, ay, az, bx, by, bz, TRI[3], TRI[4], TRI[5], TRI[6], TRI[7], TRI[8]);
  if (dSq < bestSq) {
    bestSq = dSq;
    bestLx = SEG_PAIR[0]; bestLy = SEG_PAIR[1]; bestLz = SEG_PAIR[2];
    bestCx = SEG_PAIR[3]; bestCy = SEG_PAIR[4]; bestCz = SEG_PAIR[5];
  }
  dSq = closestSegmentSegment(ax, ay, az, bx, by, bz, TRI[6], TRI[7], TRI[8], TRI[0], TRI[1], TRI[2]);
  if (dSq < bestSq) {
    bestSq = dSq;
    bestLx = SEG_PAIR[0]; bestLy = SEG_PAIR[1]; bestLz = SEG_PAIR[2];
    bestCx = SEG_PAIR[3]; bestCy = SEG_PAIR[4]; bestCz = SEG_PAIR[5];
  }

  const dist = setNearest(bestCx, bestCy, bestCz, bestLx, bestLy, bestLz);
  if (dist <= 1e-6) {
    NEAR[3] = TRI_NORMAL[0]; NEAR[4] = TRI_NORMAL[1]; NEAR[5] = TRI_NORMAL[2];
  }
  return dist;
}

/**
 * Unimodal minimum along a segment against a convex primitive (box/cylinder) using Brent/golden refinement
 * with cached function evaluations (1 eval per iteration instead of 2).
 */
export function minAlongSegment(distanceAt, ax, ay, az, ux, uy, uz) {
  if (hypot(ux, uy, uz) <= 1e-6) return distanceAt(ax, ay, az);
  const PHI = 0.6180339887498949;
  const RESPHI = 1 - PHI;
  let lo = 0;
  let hi = 1;
  let x1 = lo + RESPHI * (hi - lo);
  let x2 = hi - RESPHI * (hi - lo);
  let f1 = distanceAt(ax + ux * x1, ay + uy * x1, az + uz * x1);
  let f2 = distanceAt(ax + ux * x2, ay + uy * x2, az + uz * x2);
  for (let k = 0; k < 20; k++) {
    if (f1 < f2) {
      hi = x2;
      x2 = x1;
      f2 = f1;
      x1 = lo + RESPHI * (hi - lo);
      f1 = distanceAt(ax + ux * x1, ay + uy * x1, az + uz * x1);
    } else {
      lo = x1;
      x1 = x2;
      f1 = f2;
      x2 = hi - RESPHI * (hi - lo);
      f2 = distanceAt(ax + ux * x2, ay + uy * x2, az + uz * x2);
    }
  }
  let best = f1 < f2 ? x1 : x2;
  let bestDistance = f1 < f2 ? f1 : f2;
  const startDistance = distanceAt(ax, ay, az);
  if (startDistance < bestDistance) {
    bestDistance = startDistance;
    best = 0;
  }
  const endDistance = distanceAt(ax + ux, ay + uy, az + uz);
  if (endDistance < bestDistance) {
    bestDistance = endDistance;
    best = 1;
  }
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
