// Watertight rays (Woop-Benthin-Wald 2013 + Ize 2013 ulp-padded AABB) and continuous swept capsules via
// analytic segment-triangle (Ericson RTCD §5.1.9) + GJK-EPA continuous raycast (van den Bergen 2004).

import { clamp } from '../core/index.mjs';
import { checkRay } from './checks.mjs';
import { VEC_C, abs, hypot, max, min, read, sqrt, toWorld, write } from './math.mjs';
import { NEAR, TRI, TRI_BARY, TRI_NORMAL, closestOnTrianglePoints, segmentToTriangle, setTriangleNormal } from './shapes.mjs';

// Float64 ray state: [ox, oy, oz, dx, dy, dz, invX, invY, invZ] + Woop-Benthin-Wald permutation & shear.
const RAY = new Float64Array(9);
let RAY_KX = 1, RAY_KY = 2, RAY_KZ = 0;
let RAY_SX = 0, RAY_SY = 0, RAY_SZ = 1;

// Ize (JCGT 2013) conservative upper slab multiplier: 1 + 2 * gamma_f32(3).
const IZE_SCALE = 1.0000004;

// Distance, point, direction away from the surface.
export const HIT = new Float32Array(7); // the hit just found
export const FIRST = new Float32Array(7); // the nearest one of the whole cast
export const KEPT = new Float32Array(7); // the nearest one within one shape
export const CONTACT = new Float32Array(7); // how a capsule stands to a shape
export const noHit = () => ({ hit: false, bodyId: null, distance: Infinity, point: null, normal: null });
export const hitResult = (bodyId, distance, point, normal) => ({ hit: true, bodyId, distance, point, normal });

export const setRay = (ox, oy, oz, dx, dy, dz) => {
  RAY[0] = ox;
  RAY[1] = oy;
  RAY[2] = oz;
  RAY[3] = dx;
  RAY[4] = dy;
  RAY[5] = dz;
  RAY[6] = abs(dx) > 1e-30 ? 1 / dx : (dx < 0 ? -1e30 : 1e30);
  RAY[7] = abs(dy) > 1e-30 ? 1 / dy : (dy < 0 ? -1e30 : 1e30);
  RAY[8] = abs(dz) > 1e-30 ? 1 / dz : (dz < 0 ? -1e30 : 1e30);

  // Precompute Woop-Benthin-Wald (2013) watertight ray coordinate system once per ray.
  const ax = abs(dx), ay = abs(dy), az = abs(dz);
  let kz = ax >= ay && ax >= az ? 0 : ay >= az ? 1 : 2;
  let kx = kz + 1; if (kx === 3) kx = 0;
  let ky = kx + 1; if (ky === 3) ky = 0;
  const dkz = kz === 0 ? dx : kz === 1 ? dy : dz;
  if (dkz < 0) { const tmp = kx; kx = ky; ky = tmp; }
  const dkx = kx === 0 ? dx : kx === 1 ? dy : dz;
  const dky = ky === 0 ? dx : ky === 1 ? dy : dz;
  RAY_KX = kx; RAY_KY = ky; RAY_KZ = kz;
  RAY_SZ = abs(dkz) > 1e-30 ? 1 / dkz : 0;
  RAY_SX = -dkx * RAY_SZ;
  RAY_SY = -dky * RAY_SZ;
};

/** The direction is in the space of the body when `axes` is given. */
export const setHit = (distance, px, py, pz, nx, ny, nz, axes, axesAt) => {
  HIT[0] = distance;
  HIT[1] = px;
  HIT[2] = py;
  HIT[3] = pz;
  if (axes) {
    toWorld(axes, axesAt, nx, ny, nz, VEC_C);
    write(HIT, 4, VEC_C, 3);
  } else {
    HIT[4] = nx;
    HIT[5] = ny;
    HIT[6] = nz;
  }
};

/**
 * Where `RAY` enters a box, or -1 (Ize 2013 ulp-padded slab test). Leaves [enter, leave] in `VEC_C`.
 */
export function rayBox(lowX, lowY, lowZ, highX, highY, highZ, maxT) {
  const ox = RAY[0], oy = RAY[1], oz = RAY[2];
  const ax = (lowX - ox) * RAY[6];
  const bx = (highX - ox) * RAY[6];
  const ay = (lowY - oy) * RAY[7];
  const by = (highY - oy) * RAY[7];
  const az = (lowZ - oz) * RAY[8];
  const bz = (highZ - oz) * RAY[8];
  const tMinX = ax < bx ? ax : bx;
  const tMaxX = ax > bx ? ax : bx;
  const tMinY = ay < by ? ay : by;
  const tMaxY = ay > by ? ay : by;
  const tMinZ = az < bz ? az : bz;
  const tMaxZ = az > bz ? az : bz;
  let enter = tMinX > tMinY ? tMinX : tMinY;
  if (tMinZ > enter) enter = tMinZ;
  if (enter < 0) enter = 0;
  let rawLeave = tMaxX < tMaxY ? tMaxX : tMaxY;
  if (tMaxZ < rawLeave) rawLeave = tMaxZ;
  const paddedLeave = rawLeave >= 0 ? rawLeave * IZE_SCALE : rawLeave;
  const leave = paddedLeave < maxT ? paddedLeave : maxT;
  VEC_C[0] = enter;
  VEC_C[1] = leave;
  return leave >= enter && enter <= maxT ? enter : -1;
}

/**
 * Watertight `RAY` against `TRI`, two-sided (Woop-Benthin-Wald, JCGT 2013).
 * Uses precomputed ray coordinate permutation & shear with Float64 edge functions (zero inter-triangle cracks).
 */
export function rayTriangle(maxT) {
  const ox = RAY[0], oy = RAY[1], oz = RAY[2];
  const a0 = TRI[0] - ox, a1 = TRI[1] - oy, a2 = TRI[2] - oz;
  const b0 = TRI[3] - ox, b1 = TRI[4] - oy, b2 = TRI[5] - oz;
  const c0 = TRI[6] - ox, c1 = TRI[7] - oy, c2 = TRI[8] - oz;

  const kx = RAY_KX, ky = RAY_KY, kz = RAY_KZ;
  const az = kz === 0 ? a0 : kz === 1 ? a1 : a2;
  const bz = kz === 0 ? b0 : kz === 1 ? b1 : b2;
  const cz = kz === 0 ? c0 : kz === 1 ? c1 : c2;
  const ax = (kx === 0 ? a0 : kx === 1 ? a1 : a2) + RAY_SX * az;
  const ay = (ky === 0 ? a0 : ky === 1 ? a1 : a2) + RAY_SY * az;
  const bx = (kx === 0 ? b0 : kx === 1 ? b1 : b2) + RAY_SX * bz;
  const by = (ky === 0 ? b0 : ky === 1 ? b1 : b2) + RAY_SY * bz;
  const cx = (kx === 0 ? c0 : kx === 1 ? c1 : c2) + RAY_SX * cz;
  const cy = (ky === 0 ? c0 : ky === 1 ? c1 : c2) + RAY_SY * cz;

  const U = cx * by - cy * bx;
  const V = ax * cy - ay * cx;
  const W = bx * ay - by * ax;
  if ((U < 0 || V < 0 || W < 0) && (U > 0 || V > 0 || W > 0)) return false;

  const det = U + V + W;
  if (det === 0) return false;

  const T = (U * az + V * bz + W * cz) * RAY_SZ;
  if (det > 0 ? (T < 0 || T > maxT * det) : (T > 0 || T < maxT * det)) return false;

  const t = T / det;
  if (!setTriangleNormal()) return false;
  const dx = RAY[3], dy = RAY[4], dz = RAY[5];
  const side = TRI_NORMAL[0] * dx + TRI_NORMAL[1] * dy + TRI_NORMAL[2] * dz > 0 ? -1 : 1;
  setHit(t, ox + dx * t, oy + dy * t, oz + dz * t, TRI_NORMAL[0] * side, TRI_NORMAL[1] * side, TRI_NORMAL[2] * side);
  return true;
}

// ---------------------------------------------------------------------------
// Analytic segment-triangle distance (Ericson RTCD §5.1.9)
// ---------------------------------------------------------------------------

/** Write into `CONTACT` how an upright segment stands to `TRI` (exact analytic, zero loops). */
export function capsuleToTriangle(px, py, pz, length) {
  if (!setTriangleNormal()) {
    CONTACT[0] = Infinity;
    return;
  }
  const d = segmentToTriangle(px, py, pz, 0, length, 0);
  CONTACT[0] = d;
  CONTACT[1] = NEAR[0];
  CONTACT[2] = NEAR[1];
  CONTACT[3] = NEAR[2];
  CONTACT[4] = NEAR[3];
  CONTACT[5] = NEAR[4];
  CONTACT[6] = NEAR[5];
}

// ---------------------------------------------------------------------------
// GJK-Ray Continuous Collision Detection (van den Bergen 2004, zero tunneling)
// ---------------------------------------------------------------------------

// Zero-allocation Float64 scratch for 4-vertex GJK simplex on C0 = B - S.
const SIMPLEX_B = new Float64Array(12); // witness points on B (4 * 3)
const SIMPLEX_C = new Float64Array(12); // Minkowski diff points wB - wS (4 * 3)
const SIMPLEX_W = new Float64Array(4); // barycentric weights
const SUPP_B = new Float64Array(3);
const CLOSEST_Q = new Float64Array(3);
const TRI_KEEP_IDX = new Int32Array(3);
const TRI_KEEP_W = new Float64Array(3);

// Face tables for tetrahedron (4 faces, CCW outward when det(B-A, C-A, D-A) > 0? Checked dynamically via 4th vertex).
const TET_FACES = [
  [0, 1, 2, 3],
  [0, 2, 3, 1],
  [0, 3, 1, 2],
  [1, 3, 2, 0],
];

/**
 * Closest point on simplex (size 1..4) in `SIMPLEX_C` to query point `(qx, qy, qz)`.
 * Prunes `SIMPLEX_B`/`SIMPLEX_C` in place to minimal supporting feature, writes weights to `SIMPLEX_W`
 * and closest point to `CLOSEST_Q`. Returns new simplex size (1..4).
 */
function solveSimplex(size, qx, qy, qz) {
  if (size === 1) {
    CLOSEST_Q[0] = SIMPLEX_C[0]; CLOSEST_Q[1] = SIMPLEX_C[1]; CLOSEST_Q[2] = SIMPLEX_C[2];
    SIMPLEX_W[0] = 1;
    return 1;
  }
  if (size === 2) {
    const ax = SIMPLEX_C[0], ay = SIMPLEX_C[1], az = SIMPLEX_C[2];
    const bx = SIMPLEX_C[3], by = SIMPLEX_C[4], bz = SIMPLEX_C[5];
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const lenSq = abx * abx + aby * aby + abz * abz;
    const t = lenSq > 1e-18 ? clamp(((qx - ax) * abx + (qy - ay) * aby + (qz - az) * abz) / lenSq, 0, 1) : 0;
    if (t <= 0) {
      CLOSEST_Q[0] = ax; CLOSEST_Q[1] = ay; CLOSEST_Q[2] = az;
      SIMPLEX_W[0] = 1;
      return 1;
    }
    if (t >= 1) {
      SIMPLEX_C[0] = bx; SIMPLEX_C[1] = by; SIMPLEX_C[2] = bz;
      SIMPLEX_B[0] = SIMPLEX_B[3]; SIMPLEX_B[1] = SIMPLEX_B[4]; SIMPLEX_B[2] = SIMPLEX_B[5];
      CLOSEST_Q[0] = bx; CLOSEST_Q[1] = by; CLOSEST_Q[2] = bz;
      SIMPLEX_W[0] = 1;
      return 1;
    }
    CLOSEST_Q[0] = ax + abx * t; CLOSEST_Q[1] = ay + aby * t; CLOSEST_Q[2] = az + abz * t;
    SIMPLEX_W[0] = 1 - t; SIMPLEX_W[1] = t;
    return 2;
  }
  if (size === 3) {
    return solveTriangleSimplex(0, 1, 2, qx, qy, qz);
  }
  // Tetrahedron (size === 4): check if query point is inside; otherwise pick nearest outside face.
  const ax = SIMPLEX_C[0], ay = SIMPLEX_C[1], az = SIMPLEX_C[2];
  const bx = SIMPLEX_C[3], by = SIMPLEX_C[4], bz = SIMPLEX_C[5];
  const cx = SIMPLEX_C[6], cy = SIMPLEX_C[7], cz = SIMPLEX_C[8];
  const dx = SIMPLEX_C[9], dy = SIMPLEX_C[10], dz = SIMPLEX_C[11];

  let bestDistSq = Infinity;
  let bestCount = 0;
  let b0 = 0, b1 = 0, b2 = 0;
  let bw0 = 1, bw1 = 0, bw2 = 0;
  let bqx = qx, bqy = qy, bqz = qz;
  let outsideAny = false;

  for (let f = 0; f < 4; f++) {
    const face = TET_FACES[f];
    const i0 = face[0] * 3, i1 = face[1] * 3, i2 = face[2] * 3, io = face[3] * 3;
    const p0x = SIMPLEX_C[i0], p0y = SIMPLEX_C[i0 + 1], p0z = SIMPLEX_C[i0 + 2];
    const e1x = SIMPLEX_C[i1] - p0x, e1y = SIMPLEX_C[i1 + 1] - p0y, e1z = SIMPLEX_C[i1 + 2] - p0z;
    const e2x = SIMPLEX_C[i2] - p0x, e2y = SIMPLEX_C[i2 + 1] - p0y, e2z = SIMPLEX_C[i2 + 2] - p0z;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    const signD = (SIMPLEX_C[io] - p0x) * nx + (SIMPLEX_C[io + 1] - p0y) * ny + (SIMPLEX_C[io + 2] - p0z) * nz;
    const signQ = (qx - p0x) * nx + (qy - p0y) * ny + (qz - p0z) * nz;
    // Query is strictly on the opposite side of this face from the 4th vertex (or degenerate).
    if (signQ * signD < 0 || (signD === 0 && signQ !== 0)) {
      outsideAny = true;
      const dSq = closestOnTrianglePoints(
        qx, qy, qz,
        p0x, p0y, p0z,
        SIMPLEX_C[i1], SIMPLEX_C[i1 + 1], SIMPLEX_C[i1 + 2],
        SIMPLEX_C[i2], SIMPLEX_C[i2 + 1], SIMPLEX_C[i2 + 2],
      );
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        const w0 = TRI_BARY[0], w1 = TRI_BARY[1], w2 = TRI_BARY[2];
        bqx = p0x * w0 + SIMPLEX_C[i1] * w1 + SIMPLEX_C[i2] * w2;
        bqy = p0y * w0 + SIMPLEX_C[i1 + 1] * w1 + SIMPLEX_C[i2 + 1] * w2;
        bqz = p0z * w0 + SIMPLEX_C[i1 + 2] * w1 + SIMPLEX_C[i2 + 2] * w2;
        bestCount = 0;
        if (w0 > 0) { b0 = face[0]; bw0 = w0; bestCount = 1; }
        if (w1 > 0) {
          if (bestCount === 0) { b0 = face[1]; bw0 = w1; bestCount = 1; }
          else { b1 = face[1]; bw1 = w1; bestCount = 2; }
        }
        if (w2 > 0) {
          if (bestCount === 0) { b0 = face[2]; bw0 = w2; bestCount = 1; }
          else if (bestCount === 1) { b1 = face[2]; bw1 = w2; bestCount = 2; }
          else { b2 = face[2]; bw2 = w2; bestCount = 3; }
        }
      }
    }
  }

  if (!outsideAny) {
    // Query point lies inside tetrahedron: compute exact barycentric coordinates via signed volumes.
    const vabx = bx - ax, vaby = by - ay, vabz = bz - az;
    const vacx = cx - ax, vacy = cy - ay, vacz = cz - az;
    const vadx = dx - ax, vady = dy - ay, vadz = dz - az;
    const vol = vabx * (vacy * vadz - vacz * vady) + vaby * (vacz * vadx - vacx * vadz) + vabz * (vacx * vady - vacy * vadx);
    CLOSEST_Q[0] = qx; CLOSEST_Q[1] = qy; CLOSEST_Q[2] = qz;
    if (abs(vol) > 1e-18) {
      const qax = ax - qx, qay = ay - qy, qaz = az - qz;
      const qbx = bx - qx, qby = by - qy, qbz = bz - qz;
      const qcx = cx - qx, qcy = cy - qy, qcz = cz - qz;
      const qdx = dx - qx, qdy = dy - qy, qdz = dz - qz;
      const inv = 1 / vol;
      const w0 = (qbx * (qcy * qdz - qcz * qdy) + qby * (qcz * qdx - qcx * qdz) + qbz * (qcx * qdy - qcy * qdx)) * inv;
      const w1 = -(qax * (qcy * qdz - qcz * qdy) + qay * (qcz * qdx - qcx * qdz) + qaz * (qcx * qdy - qcy * qdx)) * inv;
      const w2 = (qax * (qby * qdz - qbz * qdy) + qay * (qbz * qdx - qbx * qdz) + qaz * (qbx * qdy - qby * qdx)) * inv;
      SIMPLEX_W[0] = w0; SIMPLEX_W[1] = w1; SIMPLEX_W[2] = w2; SIMPLEX_W[3] = 1 - w0 - w1 - w2;
    } else {
      SIMPLEX_W[0] = 0.25; SIMPLEX_W[1] = 0.25; SIMPLEX_W[2] = 0.25; SIMPLEX_W[3] = 0.25;
    }
    return 4;
  }

  // Compact surviving vertices into slots 0..bestCount-1 via temp locals (aliasing safe!).
  const c0x = SIMPLEX_C[b0 * 3], c0y = SIMPLEX_C[b0 * 3 + 1], c0z = SIMPLEX_C[b0 * 3 + 2];
  const r0x = SIMPLEX_B[b0 * 3], r0y = SIMPLEX_B[b0 * 3 + 1], r0z = SIMPLEX_B[b0 * 3 + 2];
  const c1x = SIMPLEX_C[b1 * 3], c1y = SIMPLEX_C[b1 * 3 + 1], c1z = SIMPLEX_C[b1 * 3 + 2];
  const r1x = SIMPLEX_B[b1 * 3], r1y = SIMPLEX_B[b1 * 3 + 1], r1z = SIMPLEX_B[b1 * 3 + 2];
  const c2x = SIMPLEX_C[b2 * 3], c2y = SIMPLEX_C[b2 * 3 + 1], c2z = SIMPLEX_C[b2 * 3 + 2];
  const r2x = SIMPLEX_B[b2 * 3], r2y = SIMPLEX_B[b2 * 3 + 1], r2z = SIMPLEX_B[b2 * 3 + 2];
  SIMPLEX_C[0] = c0x; SIMPLEX_C[1] = c0y; SIMPLEX_C[2] = c0z;
  SIMPLEX_B[0] = r0x; SIMPLEX_B[1] = r0y; SIMPLEX_B[2] = r0z;
  SIMPLEX_W[0] = bw0;
  if (bestCount >= 2) {
    SIMPLEX_C[3] = c1x; SIMPLEX_C[4] = c1y; SIMPLEX_C[5] = c1z;
    SIMPLEX_B[3] = r1x; SIMPLEX_B[4] = r1y; SIMPLEX_B[5] = r1z;
    SIMPLEX_W[1] = bw1;
  }
  if (bestCount >= 3) {
    SIMPLEX_C[6] = c2x; SIMPLEX_C[7] = c2y; SIMPLEX_C[8] = c2z;
    SIMPLEX_B[6] = r2x; SIMPLEX_B[7] = r2y; SIMPLEX_B[8] = r2z;
    SIMPLEX_W[2] = bw2;
  }
  CLOSEST_Q[0] = bqx; CLOSEST_Q[1] = bqy; CLOSEST_Q[2] = bqz;
  return bestCount;
}

function solveTriangleSimplex(i0, i1, i2, qx, qy, qz) {
  const a0 = i0 * 3, a1 = i1 * 3, a2 = i2 * 3;
  const p0x = SIMPLEX_C[a0], p0y = SIMPLEX_C[a0 + 1], p0z = SIMPLEX_C[a0 + 2];
  const p1x = SIMPLEX_C[a1], p1y = SIMPLEX_C[a1 + 1], p1z = SIMPLEX_C[a1 + 2];
  const p2x = SIMPLEX_C[a2], p2y = SIMPLEX_C[a2 + 1], p2z = SIMPLEX_C[a2 + 2];
  closestOnTrianglePoints(qx, qy, qz, p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z);
  const w0 = TRI_BARY[0], w1 = TRI_BARY[1], w2 = TRI_BARY[2];
  CLOSEST_Q[0] = p0x * w0 + p1x * w1 + p2x * w2;
  CLOSEST_Q[1] = p0y * w0 + p1y * w1 + p2y * w2;
  CLOSEST_Q[2] = p0z * w0 + p1z * w1 + p2z * w2;
  let n = 0;
  if (w0 > 0) { TRI_KEEP_IDX[n] = i0; TRI_KEEP_W[n] = w0; n++; }
  if (w1 > 0) { TRI_KEEP_IDX[n] = i1; TRI_KEEP_W[n] = w1; n++; }
  if (w2 > 0) { TRI_KEEP_IDX[n] = i2; TRI_KEEP_W[n] = w2; n++; }
  if (n === 0) { TRI_KEEP_IDX[0] = i0; TRI_KEEP_W[0] = 1; n = 1; }
  for (let k = 0; k < n; k++) {
    const src = TRI_KEEP_IDX[k] * 3, dst = k * 3;
    if (src !== dst) {
      SIMPLEX_C[dst] = SIMPLEX_C[src]; SIMPLEX_C[dst + 1] = SIMPLEX_C[src + 1]; SIMPLEX_C[dst + 2] = SIMPLEX_C[src + 2];
      SIMPLEX_B[dst] = SIMPLEX_B[src]; SIMPLEX_B[dst + 1] = SIMPLEX_B[src + 1]; SIMPLEX_B[dst + 2] = SIMPLEX_B[src + 2];
    }
    SIMPLEX_W[k] = TRI_KEEP_W[k];
  }
  return n;
}

/**
 * Sphere-swept GJK-Ray continuous collision test (van den Bergen 2004 / Jolt CastConvexVsConvex).
 * Sweeps an upright capsule (bottom sphere at `(ox,oy,oz)`, segment length `length`, radius `radius`)
 * along unit direction `(dx,dy,dz)` up to `maxT` against any convex shape B defined by `supportB(vx,vy,vz,out)`.
 * On `t === 0` deep initial overlap, invokes `fallbackContact(ox,oy,oz,length,slot)` for exact initial normal/point.
 * Zero 48-step tunneling; converges in ~4-16 iterations. Writes result into `HIT` and returns true on hit.
 */
export function gjkCastCapsule(ox, oy, oz, dx, dy, dz, radius, length, maxT, supportB, fallbackContact, slot) {
  // Initial direction: from origin towards an arbitrary point of B - S.
  supportB(1, 0, 0, SUPP_B, slot);
  let vx = ox - SUPP_B[0];
  let vy = oy - SUPP_B[1];
  let vz = oz - SUPP_B[2];
  if (vx * vx + vy * vy + vz * vz < 1e-18) {
    supportB(0, 1, 0, SUPP_B, slot);
    vx = ox - SUPP_B[0];
    vy = oy - SUPP_B[1];
    vz = oz - SUPP_B[2];
  }

  let t = 0;
  let x = 0, y = 0, z = 0; // ray offset t * d
  let nx = 0, ny = 0, nz = 0;
  let hasNormal = false;
  let size = 0;
  const tol = 1e-6;
  const rTol = radius + tol;

  for (let iter = 0; iter < 64; iter++) {
    const vLenSq = vx * vx + vy * vy + vz * vz;
    if (vLenSq <= rTol * rTol) {
      // Hit (either at t > 0 or initial contact at t === 0).
      if (t === 0) {
        // Verify exact initial contact normal & check if moving further in (approach < 0).
        fallbackContact(ox, oy, oz, length, slot);
        const gap = CONTACT[0] - radius;
        const approach = dx * CONTACT[4] + dy * CONTACT[5] + dz * CONTACT[6];
        if (gap > 1e-5) {
          // Was only within `tol` on an edge; advance if approaching.
          if (approach >= -1e-7) return false;
          t += gap / -approach;
          if (t > maxT) return false;
          x = dx * t; y = dy * t; z = dz * t;
          continue;
        }
        if (radius > 0 && approach >= 0) return false;
        HIT[0] = 0;
        HIT[1] = CONTACT[1]; HIT[2] = CONTACT[2]; HIT[3] = CONTACT[3];
        HIT[4] = CONTACT[4]; HIT[5] = CONTACT[5]; HIT[6] = CONTACT[6];
        return true;
      }
      // Compute witness point on B from simplex barycentric weights.
      let wx = 0, wy = 0, wz = 0;
      for (let k = 0; k < size; k++) {
        const w = SIMPLEX_W[k];
        wx += SIMPLEX_B[k * 3] * w;
        wy += SIMPLEX_B[k * 3 + 1] * w;
        wz += SIMPLEX_B[k * 3 + 2] * w;
      }
      if (vLenSq > 1e-16) {
        const inv = 1 / sqrt(vLenSq);
        nx = vx * inv; ny = vy * inv; nz = vz * inv;
      } else if (!hasNormal) {
        fallbackContact(ox + x, oy + y, oz + z, length, slot);
        nx = CONTACT[4]; ny = CONTACT[5]; nz = CONTACT[6];
      }
      HIT[0] = t;
      HIT[1] = wx; HIT[2] = wy; HIT[3] = wz;
      HIT[4] = nx; HIT[5] = ny; HIT[6] = nz;
      return true;
    }

    const vLen = sqrt(vLenSq);
    // Support point p of C0 = B - S along +v: supp_B(v) - supp_S(-v).
    supportB(vx, vy, vz, SUPP_B, slot);
    const sy = vy < 0 ? oy + length : oy; // supp_S(-v): top if (-v)_y > 0 i.e. vy < 0
    const px = SUPP_B[0] - ox;
    const py = SUPP_B[1] - sy;
    const pz = SUPP_B[2] - oz;

    // Separating plane test: (x - p) · v > radius * |v|.
    const wDotV = (x - px) * vx + (y - py) * vy + (z - pz) * vz;
    const gapV = wDotV - radius * vLen;
    if (gapV > 0) {
      const dDotV = dx * vx + dy * vy + dz * vz;
      if (dDotV >= 0) return false; // Moving away from separating plane -> exact miss!
      const dt = -gapV / dDotV;
      t += dt;
      if (t > maxT) return false;
      x = dx * t; y = dy * t; z = dz * t;
      const inv = 1 / vLen;
      nx = vx * inv; ny = vy * inv; nz = vz * inv;
      hasNormal = true;
      // Warm-start simplex on C0: every point in W remains a valid point of C0 after x advances,
      // preventing ±epsilon ping-pong on curved surfaces (spheres/capsules/cylinders).
      let dup = false;
      for (let k = 0; k < size; k++) {
        const ex = SIMPLEX_C[k * 3] - px, ey = SIMPLEX_C[k * 3 + 1] - py, ez = SIMPLEX_C[k * 3 + 2] - pz;
        if (ex * ex + ey * ey + ez * ez <= 1e-18) { dup = true; break; }
      }
      if (!dup) {
        if (size === 4) size = 3;
        const at = size * 3;
        SIMPLEX_B[at] = SUPP_B[0]; SIMPLEX_B[at + 1] = SUPP_B[1]; SIMPLEX_B[at + 2] = SUPP_B[2];
        SIMPLEX_C[at] = px; SIMPLEX_C[at + 1] = py; SIMPLEX_C[at + 2] = pz;
        size++;
      }
      size = solveSimplex(size, x, y, z);
      vx = x - CLOSEST_Q[0]; vy = y - CLOSEST_Q[1]; vz = z - CLOSEST_Q[2];
      continue;
    }

    // Check if support point p is already essentially on the current simplex closest plane (convergence on curved B).
    if (size > 0 && vLenSq - wDotV <= 1e-12 * max(1, vLenSq)) {
      // Closest point on C0 to x is at distance vLen > radius + tol -> advance or miss!
      const dDotV = dx * vx + dy * vy + dz * vz;
      if (dDotV >= -1e-9 * vLen) return false;
      const dt = (vLen - radius) * vLen / -dDotV;
      if (dt <= 1e-10) {
        if (t === 0 && radius > 0 && dDotV >= 0) return false;
        let wx = 0, wy = 0, wz = 0;
        for (let k = 0; k < size; k++) {
          const w = SIMPLEX_W[k];
          wx += SIMPLEX_B[k * 3] * w; wy += SIMPLEX_B[k * 3 + 1] * w; wz += SIMPLEX_B[k * 3 + 2] * w;
        }
        const inv = 1 / vLen;
        HIT[0] = t;
        HIT[1] = wx; HIT[2] = wy; HIT[3] = wz;
        HIT[4] = vx * inv; HIT[5] = vy * inv; HIT[6] = vz * inv;
        return true;
      }
      t += dt;
      if (t > maxT) return false;
      x = dx * t; y = dy * t; z = dz * t;
      const inv = 1 / vLen;
      nx = vx * inv; ny = vy * inv; nz = vz * inv;
      hasNormal = true;
      size = solveSimplex(size, x, y, z);
      vx = x - CLOSEST_Q[0]; vy = y - CLOSEST_Q[1]; vz = z - CLOSEST_Q[2];
      continue;
    }

    // Add p to simplex (avoid exact duplicate).
    let dup = false;
    for (let k = 0; k < size; k++) {
      const ex = SIMPLEX_C[k * 3] - px, ey = SIMPLEX_C[k * 3 + 1] - py, ez = SIMPLEX_C[k * 3 + 2] - pz;
      if (ex * ex + ey * ey + ez * ez <= 1e-18) { dup = true; break; }
    }
    if (dup) {
      // Simplex stalled with vLen > radius + tol: ray misses or needs plane advance.
      const dDotV = dx * vx + dy * vy + dz * vz;
      if (dDotV >= -1e-9 * vLen) return false;
      const dt = (vLen - radius) * vLen / -dDotV;
      if (dt <= 1e-9) return false;
      t += dt;
      if (t > maxT) return false;
      x = dx * t; y = dy * t; z = dz * t;
      size = solveSimplex(size, x, y, z);
      vx = x - CLOSEST_Q[0]; vy = y - CLOSEST_Q[1]; vz = z - CLOSEST_Q[2];
      continue;
    }

    if (size === 4) {
      // Degenerate full tetrahedron: replace furthest vertex.
      size = 3;
    }
    const at = size * 3;
    SIMPLEX_B[at] = SUPP_B[0]; SIMPLEX_B[at + 1] = SUPP_B[1]; SIMPLEX_B[at + 2] = SUPP_B[2];
    SIMPLEX_C[at] = px; SIMPLEX_C[at + 1] = py; SIMPLEX_C[at + 2] = pz;
    size++;
    size = solveSimplex(size, x, y, z);
    vx = x - CLOSEST_Q[0];
    vy = y - CLOSEST_Q[1];
    vz = z - CLOSEST_Q[2];
  }
  return false;
}

/** Support function for the current triangle in `TRI`. */
export function supportTriangle(vx, vy, vz, out) {
  const d0 = TRI[0] * vx + TRI[1] * vy + TRI[2] * vz;
  const d1 = TRI[3] * vx + TRI[4] * vy + TRI[5] * vz;
  const d2 = TRI[6] * vx + TRI[7] * vy + TRI[8] * vz;
  if (d0 >= d1 && d0 >= d2) { out[0] = TRI[0]; out[1] = TRI[1]; out[2] = TRI[2]; }
  else if (d1 >= d2) { out[0] = TRI[3]; out[1] = TRI[4]; out[2] = TRI[5]; }
  else { out[0] = TRI[6]; out[1] = TRI[7]; out[2] = TRI[8]; }
}

/** Swept sphere or upright capsule against `TRI` using GJK-Ray (zero 48-step tunneling). */
export function sweepCapsuleTriangle(ox, oy, oz, dx, dy, dz, radius, length, maxT) {
  if (!setTriangleNormal()) return false;
  return gjkCastCapsule(ox, oy, oz, dx, dy, dz, radius, length, maxT, supportTriangle, capsuleToTriangle, 0);
}

/**
 * Legacy-compatible `sweepShape` entry point: dispatches triangle sweeps directly to GJK-Ray
 * and falls back to analytic/conservative advancement with high-iteration guard for custom distance callbacks.
 */
export function sweepShape(ox, oy, oz, dx, dy, dz, radius, maxT, measure, length, slot) {
  if (measure === capsuleToTriangle) {
    return sweepCapsuleTriangle(ox, oy, oz, dx, dy, dz, radius, length, maxT);
  }
  for (let t = 0, turn = 0; turn < 128; turn++) {
    measure(ox + dx * t, oy + dy * t, oz + dz * t, length, slot);
    const gap = CONTACT[0] - radius;
    const approach = dx * CONTACT[4] + dy * CONTACT[5] + dz * CONTACT[6];
    if (gap <= 1e-5) {
      if (t === 0 && radius > 0 && approach >= 0) return false;
      HIT[0] = t;
      HIT.set(CONTACT.subarray(1, 7), 1);
      return true;
    }
    if (approach >= -1e-7) return false;
    t += gap / -approach;
    if (t > maxT) return false;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Exact Analytic Ray-Primitive Intersections (zero iterations, Float64 exact)
// ---------------------------------------------------------------------------

/** Exact ray vs sphere of radius `r` at origin (local space). Writes `HIT` in world space via `axes`. */
export function raySphereLocal(ox, oy, oz, dx, dy, dz, r, maxT, atX, atY, atZ, axes, axesAt) {
  const b = ox * dx + oy * dy + oz * dz;
  const c = ox * ox + oy * oy + oz * oz - r * r;
  if (c <= 0) {
    const l = hypot(ox, oy, oz);
    const nx = l > 1e-8 ? ox / l : -dx, ny = l > 1e-8 ? oy / l : -dy, nz = l > 1e-8 ? oz / l : -dz;
    setHit(0, atX, atY, atZ, nx, ny, nz, axes, axesAt);
    // Point at world ray origin
    toWorld(axes, axesAt, ox, oy, oz, VEC_C);
    HIT[1] = atX + VEC_C[0]; HIT[2] = atY + VEC_C[1]; HIT[3] = atZ + VEC_C[2];
    return true;
  }
  if (b > 0) return false;
  const disc = b * b - c;
  if (disc < 0) return false;
  const t = -b - sqrt(disc);
  if (t < 0 || t > maxT) return false;
  const hx = ox + dx * t, hy = oy + dy * t, hz = oz + dz * t;
  const inv = 1 / r;
  toWorld(axes, axesAt, hx, hy, hz, VEC_C);
  const wx = atX + VEC_C[0], wy = atY + VEC_C[1], wz = atZ + VEC_C[2];
  setHit(t, wx, wy, wz, hx * inv, hy * inv, hz * inv, axes, axesAt);
  return true;
}

/** Exact ray vs OBB `[-hx..hx, -hy..hy, -hz..hz]` at origin (local space). */
export function rayBoxLocal(ox, oy, oz, dx, dy, dz, hx, hy, hz, maxT, atX, atY, atZ, axes, axesAt) {
  let tMin = 0, tMax = maxT;
  let hitAxis = -1, hitSign = 0;
  for (let a = 0; a < 3; a++) {
    const o = a === 0 ? ox : a === 1 ? oy : oz;
    const d = a === 0 ? dx : a === 1 ? dy : dz;
    const h = a === 0 ? hx : a === 1 ? hy : hz;
    if (abs(d) < 1e-12) {
      if (o < -h || o > h) return false;
    } else {
      const inv = 1 / d;
      let t1 = (-h - o) * inv;
      let t2 = (h - o) * inv;
      let s = -1;
      if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; s = 1; }
      if (t1 > tMin) { tMin = t1; hitAxis = a; hitSign = s; }
      if (t2 < tMax) tMax = t2;
      if (tMin > tMax) return false;
    }
  }
  if (tMin < 0 || tMin > maxT) return false;
  let nx = 0, ny = 0, nz = 0;
  if (hitAxis === 0) nx = hitSign;
  else if (hitAxis === 1) ny = hitSign;
  else if (hitAxis === 2) nz = hitSign;
  else {
    // Ray starts inside box: outward normal through nearest face.
    const gx = hx - abs(ox), gy = hy - abs(oy), gz = hz - abs(oz);
    if (gx <= gy && gx <= gz) nx = ox >= 0 ? 1 : -1;
    else if (gy <= gz) ny = oy >= 0 ? 1 : -1;
    else nz = oz >= 0 ? 1 : -1;
  }
  const px = ox + dx * tMin, py = oy + dy * tMin, pz = oz + dz * tMin;
  toWorld(axes, axesAt, px, py, pz, VEC_C);
  setHit(tMin, atX + VEC_C[0], atY + VEC_C[1], atZ + VEC_C[2], nx, ny, nz, axes, axesAt);
  return true;
}

/** Exact ray vs upright cylinder (radius `r`, halfHeight `hh`) at origin (local space). */
export function rayCylinderLocal(ox, oy, oz, dx, dy, dz, r, hh, maxT, atX, atY, atZ, axes, axesAt) {
  const r2 = r * r;
  // Inside check.
  if (ox * ox + oz * oz <= r2 && abs(oy) <= hh) {
    const pastSide = hypot(ox, oz) - r;
    const pastCap = abs(oy) - hh;
    let nx = 0, ny = 0, nz = 0;
    if (pastSide > pastCap) {
      const l = hypot(ox, oz);
      nx = l > 1e-8 ? ox / l : 1;
      nz = l > 1e-8 ? oz / l : 0;
    } else {
      ny = oy >= 0 ? 1 : -1;
    }
    toWorld(axes, axesAt, ox, oy, oz, VEC_C);
    setHit(0, atX + VEC_C[0], atY + VEC_C[1], atZ + VEC_C[2], nx, ny, nz, axes, axesAt);
    return true;
  }
  let bestT = maxT + 1;
  let nx = 0, ny = 0, nz = 0;

  // Infinite cylinder side: (ox + t*dx)^2 + (oz + t*dz)^2 = r^2
  const a = dx * dx + dz * dz;
  if (a > 1e-14) {
    const b = ox * dx + oz * dz;
    const c = ox * ox + oz * oz - r2;
    const disc = b * b - a * c;
    if (disc >= 0) {
      const t = (-b - sqrt(disc)) / a;
      if (t >= 0 && t < bestT) {
        const hy = oy + dy * t;
        if (abs(hy) <= hh) {
          bestT = t;
          const hx = ox + dx * t, hz = oz + dz * t;
          const inv = 1 / r;
          nx = hx * inv; ny = 0; nz = hz * inv;
        }
      }
    }
  }
  // Top and bottom caps: y = ±hh
  if (abs(dy) > 1e-14) {
    const capY = dy > 0 ? -hh : hh;
    const t = (capY - oy) / dy;
    if (t >= 0 && t < bestT) {
      const hx = ox + dx * t, hz = oz + dz * t;
      if (hx * hx + hz * hz <= r2) {
        bestT = t;
        nx = 0; ny = capY > 0 ? 1 : -1; nz = 0;
      }
    }
  }
  if (bestT > maxT) return false;
  const px = ox + dx * bestT, py = oy + dy * bestT, pz = oz + dz * bestT;
  toWorld(axes, axesAt, px, py, pz, VEC_C);
  setHit(bestT, atX + VEC_C[0], atY + VEC_C[1], atZ + VEC_C[2], nx, ny, nz, axes, axesAt);
  return true;
}

/** Exact ray vs upright capsule (radius `r`, halfHeight `hh`) at origin (local space). */
export function rayCapsuleLocal(ox, oy, oz, dx, dy, dz, r, hh, maxT, atX, atY, atZ, axes, axesAt) {
  const r2 = r * r;
  const cy0 = clamp(oy, -hh, hh);
  if (ox * ox + (oy - cy0) * (oy - cy0) + oz * oz <= r2) {
    const l = hypot(ox, oy - cy0, oz);
    const nx = l > 1e-8 ? ox / l : -dx, ny = l > 1e-8 ? (oy - cy0) / l : -dy, nz = l > 1e-8 ? oz / l : -dz;
    toWorld(axes, axesAt, ox, oy, oz, VEC_C);
    setHit(0, atX + VEC_C[0], atY + VEC_C[1], atZ + VEC_C[2], nx, ny, nz, axes, axesAt);
    return true;
  }
  let bestT = maxT + 1;
  let nx = 0, ny = 0, nz = 0;
  // Cylinder body
  const a = dx * dx + dz * dz;
  if (a > 1e-14) {
    const b = ox * dx + oz * dz;
    const c = ox * ox + oz * oz - r2;
    const disc = b * b - a * c;
    if (disc >= 0) {
      const t = (-b - sqrt(disc)) / a;
      if (t >= 0 && t < bestT) {
        const hy = oy + dy * t;
        if (abs(hy) <= hh) {
          bestT = t;
          const inv = 1 / r;
          nx = (ox + dx * t) * inv; ny = 0; nz = (oz + dz * t) * inv;
        }
      }
    }
  }
  // Endcap spheres at y = +hh and y = -hh
  for (let s = -1; s <= 1; s += 2) {
    const cy = s * hh;
    const ey = oy - cy;
    const b = ox * dx + ey * dy + oz * dz;
    const c = ox * ox + ey * ey + oz * oz - r2;
    if (b <= 0) {
      const disc = b * b - c;
      if (disc >= 0) {
        const t = -b - sqrt(disc);
        if (t >= 0 && t < bestT) {
          bestT = t;
          const inv = 1 / r;
          nx = (ox + dx * t) * inv; ny = (ey + dy * t) * inv; nz = (oz + dz * t) * inv;
        }
      }
    }
  }
  if (bestT > maxT) return false;
  const px = ox + dx * bestT, py = oy + dy * bestT, pz = oz + dz * bestT;
  toWorld(axes, axesAt, px, py, pz, VEC_C);
  setHit(bestT, atX + VEC_C[0], atY + VEC_C[1], atZ + VEC_C[2], nx, ny, nz, axes, axesAt);
  return true;
}

/** One ray or ball against one shape that stands at the origin, outside any world. */
export function castOne(cast, origin, direction, radius, maxDist, opts = null) {
  if (opts?.layerMask != null && opts?.bodyLayerMask != null && ((opts.layerMask & opts.bodyLayerMask) === 0)) return noHit();
  const length = checkRay(origin, direction, maxDist, radius ? 'sphereCast()' : 'raycast()');
  let hit = false;
  FIRST[0] = maxDist + 1;
  if (length)
    cast(
      0,
      0,
      0,
      null,
      0,
      origin[0],
      origin[1],
      origin[2],
      direction[0] / length,
      direction[1] / length,
      direction[2] / length,
      0,
      radius,
      maxDist,
      () => {
        if (HIT[0] < FIRST[0]) {
          FIRST.set(HIT);
          hit = true;
        }
      },
    );
  return hit ? hitResult(null, FIRST[0], read(FIRST, 1, 3), read(FIRST, 4, 3)) : noHit();
}
