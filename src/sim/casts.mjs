// Rays and swept capsules. A ball is a capsule of length 0, a ray a ball of radius 0. Lengths are between the two end balls.

import { checkRay } from './checks.mjs';
import { VEC_C, abs, inverse, max, min, read, toWorld, write } from './math.mjs';
import { NEAR, TRI, TRI_NORMAL, TRI_POINT, closestOnTriangle, minAlongSegment, setNearest, setTriangleNormal } from './shapes.mjs';

const RAY = new Float32Array(9); // origin, direction, 1 / direction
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
  RAY[6] = inverse(dx);
  RAY[7] = inverse(dy);
  RAY[8] = inverse(dz);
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

/** Where `RAY` enters a box, or -1. Leaves the ends of the part inside in `VEC_C`. */
export function rayBox(lowX, lowY, lowZ, highX, highY, highZ, maxT) {
  const ax = (lowX - RAY[0]) * RAY[6];
  const bx = (highX - RAY[0]) * RAY[6];
  const ay = (lowY - RAY[1]) * RAY[7];
  const by = (highY - RAY[1]) * RAY[7];
  const az = (lowZ - RAY[2]) * RAY[8];
  const bz = (highZ - RAY[2]) * RAY[8];
  const enter = max(0, min(ax, bx), min(ay, by), min(az, bz));
  const leave = min(maxT, max(ax, bx), max(ay, by), max(az, bz));
  VEC_C[0] = enter;
  VEC_C[1] = leave;
  return leave >= enter ? enter : -1;
}

/** `RAY` against `TRI`, from either side. */
export function rayTriangle(maxT) {
  const ox = RAY[0];
  const oy = RAY[1];
  const oz = RAY[2];
  const dx = RAY[3];
  const dy = RAY[4];
  const dz = RAY[5];
  const e1x = TRI[3] - TRI[0];
  const e1y = TRI[4] - TRI[1];
  const e1z = TRI[5] - TRI[2];
  const e2x = TRI[6] - TRI[0];
  const e2y = TRI[7] - TRI[1];
  const e2z = TRI[8] - TRI[2];
  const px = dy * e2z - dz * e2y;
  const py = dz * e2x - dx * e2z;
  const pz = dx * e2y - dy * e2x;
  const det = e1x * px + e1y * py + e1z * pz;
  if (abs(det) < 1e-10) return false;
  const invDet = 1 / det;
  const tx = ox - TRI[0];
  const ty = oy - TRI[1];
  const tz = oz - TRI[2];
  const u = (tx * px + ty * py + tz * pz) * invDet;
  if (u < -1e-6 || u > 1 + 1e-6) return false;
  const qx = ty * e1z - tz * e1y;
  const qy = tz * e1x - tx * e1z;
  const qz = tx * e1y - ty * e1x;
  const v = (dx * qx + dy * qy + dz * qz) * invDet;
  if (v < -1e-6 || u + v > 1 + 1e-6) return false;
  const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
  if (t < 0 || t > maxT || !setTriangleNormal()) return false;
  const side = TRI_NORMAL[0] * dx + TRI_NORMAL[1] * dy + TRI_NORMAL[2] * dz > 0 ? -1 : 1;
  setHit(t, ox + dx * t, oy + dy * t, oz + dz * t, TRI_NORMAL[0] * side, TRI_NORMAL[1] * side, TRI_NORMAL[2] * side);
  return true;
}

/**
 * Move a capsule (lower end at `o`) along `d` until it touches. `measure` writes into `CONTACT` how far the bare segment is from the
 * shape, so each turn can safely go that far. A capsule that starts in touch only hits when it moves further in.
 */
export function sweepShape(ox, oy, oz, dx, dy, dz, radius, maxT, measure, length, slot) {
  for (let t = 0, turn = 0; turn < 48; turn++) {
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

/** Write into `CONTACT` how an upright segment stands to `TRI`. */
export function capsuleToTriangle(px, py, pz, length) {
  if (!setTriangleNormal()) {
    CONTACT[0] = Infinity;
    return;
  }
  const measure = (x, y, z) => {
    closestOnTriangle(x, y, z);
    const d = setNearest(TRI_POINT[0], TRI_POINT[1], TRI_POINT[2], x, y, z);
    CONTACT[0] = d;
    CONTACT.set(NEAR, 1);
    if (d <= 1e-6) CONTACT.set(TRI_NORMAL, 4);
    return d;
  };
  const best = minAlongSegment(measure, px, py, pz, 0, length, 0);
  // The search can settle beside the spot where the segment goes through the plane of the triangle, so try that one too.
  if (length > 1e-6 && abs(TRI_NORMAL[1]) > 1e-7) {
    const crossing = ((TRI[0] - px) * TRI_NORMAL[0] + (TRI[1] - py) * TRI_NORMAL[1] + (TRI[2] - pz) * TRI_NORMAL[2]) / TRI_NORMAL[1];
    if (crossing > 0 && crossing < length) {
      KEPT.set(CONTACT);
      if (measure(px, py + crossing, pz) >= best) CONTACT.set(KEPT);
    }
  }
}

/** One ray or ball against one shape that stands at the origin, outside any world. */
export function castOne(cast, origin, direction, radius, maxDist) {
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
