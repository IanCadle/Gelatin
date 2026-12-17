// Terrain: a grid of heights, or a `heightAt(x, z)` function. A grid cell is two triangles, and the diagonal changes side from cell
// to cell. Zero-alloc stamp-based 2D DDA with exact local-frame horizontal capsule padding.

import { clamp } from '../core/index.mjs';
import { HIT, KEPT, castOne, rayBox, rayTriangle, setHit, setRay, sweepCapsuleTriangle } from './casts.mjs';
import { checkKeys, checkNumber, checkPositive, reject } from './checks.mjs';
import { VEC_A, VEC_B, VEC_C, abs, ceil, floor, hypot, max, min, sqrt, toLocal } from './math.mjs';
import { setCorner } from './shapes.mjs';

export const HEIGHTFIELD_KEYS = [
  'type',
  'heightfield',
  'heights',
  'cols',
  'rows',
  'sizeX',
  'sizeZ',
  'originX',
  'originZ',
  'heightAt',
  'bounds',
  'normalEps',
];

export const GROUND = new Float32Array(4); // the surface under a point: height, then the direction away from it

// Reusable stamp array replacing per-call `new Set()` in 2D DDA capsule traversal (zero GC, reentrant via pool).
const STAMP_POOL = [];
function rentStamp(cells) {
  const rec = STAMP_POOL.length ? STAMP_POOL.pop() : { buf: new Int32Array(max(256, cells)), stamp: 0 };
  if (rec.buf.length < cells) {
    rec.buf = new Int32Array(max(cells, rec.buf.length * 2));
    rec.stamp = 0;
  }
  rec.stamp = (rec.stamp + 1) | 0;
  if (rec.stamp <= 0) {
    rec.buf.fill(0);
    rec.stamp = 1;
  }
  return rec;
}
function releaseStamp(rec) {
  if (STAMP_POOL.length < 8) STAMP_POOL.push(rec);
}

// Reusable scratch buffer for `samplePatch` (eliminates per-call Float32Array(625) allocations).
const PATCH_CELLS = 24;
const PATCH_POINTS = PATCH_CELLS + 1;
const PATCH_HEIGHTS = new Float32Array(PATCH_POINTS * PATCH_POINTS);
const PATCH_OBJ = { heights: PATCH_HEIGHTS, cols: PATCH_POINTS, rows: PATCH_POINTS, originX: 0, originZ: 0, cellX: 1, cellZ: 1 };

export const cellIndex = (value, origin, size, count) => clamp(floor((value - origin) / size), 0, count - 2);

export function readHeightfield(desc, who) {
  const given = desc.heightfield;
  if (given?._field) return given._field;
  if (given) checkKeys(given, HEIGHTFIELD_KEYS, `${who}.heightfield`);
  const spec = { ...desc, ...given };
  if (typeof spec.heightAt === 'function') {
    const limits = spec.bounds ?? {};
    const FAR = 1e4;
    const boundKeys = ['minX', 'minY', 'minZ', 'maxX', 'maxY', 'maxZ'];
    checkKeys(limits, boundKeys, `${who}.bounds`);
    return {
      heightAt: spec.heightAt,
      normalEps: checkPositive(spec.normalEps ?? 0.02, who, 'normalEps'),
      bounds: boundKeys.map((name, i) => checkNumber(limits[name] ?? (i < 3 ? -FAR : FAR), who, `bounds.${name}`)),
    };
  }
  const { heights } = spec;
  if (!heights?.length) reject(who, 'heights', 'a list of numbers', heights);
  const cols = spec.cols ?? Math.round(sqrt(heights.length));
  const rows = spec.rows ?? heights.length / cols;
  if (!(Number.isInteger(cols) && Number.isInteger(rows) && cols > 1 && rows > 1 && heights.length === cols * rows))
    throw new RangeError(
      `${who}: ${heights.length} heights do not fill a grid of ${cols} columns by ${rows} rows (each must be 2 or more).`,
    );
  const sizeX = checkPositive(spec.sizeX ?? cols - 1, who, 'sizeX');
  const sizeZ = checkPositive(spec.sizeZ ?? sizeX, who, 'sizeZ');
  const originX = checkNumber(spec.originX ?? -sizeX * 0.5, who, 'originX');
  const originZ = checkNumber(spec.originZ ?? -sizeZ * 0.5, who, 'originZ');
  const grid = heights instanceof Float32Array ? heights : new Float32Array(heights);
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < grid.length; i++) {
    const height = grid[i];
    if (!Number.isFinite(height)) reject(who, `heights[${i}]`, 'a finite number', height);
    if (height < minY) minY = height;
    if (height > maxY) maxY = height;
  }
  return {
    heightAt: null,
    heights: grid,
    cols,
    rows,
    sizeX,
    sizeZ,
    originX,
    originZ,
    cellX: sizeX / (cols - 1),
    cellZ: sizeZ / (rows - 1),
    bounds: [originX, minY, originZ, originX + sizeX, maxY, originZ + sizeZ],
  };
}

/** The part of a `heightAt` surface over a rectangle, as a reusable zero-alloc grid patch. */
export function samplePatch(field, x0, z0, x1, z1) {
  const bounds = field.bounds;
  const originX = max(x0, bounds[0]);
  const originZ = max(z0, bounds[2]);
  const cellX = (min(x1, bounds[3]) - originX) / PATCH_CELLS;
  const cellZ = (min(z1, bounds[5]) - originZ) / PATCH_CELLS;
  if (!(cellX > 0 && cellZ > 0)) return null;
  const fn = field.heightAt;
  let k = 0;
  for (let rz = 0; rz < PATCH_POINTS; rz++) {
    const z = originZ + rz * cellZ;
    for (let cx = 0; cx < PATCH_POINTS; cx++) {
      PATCH_HEIGHTS[k++] = fn(originX + cx * cellX, z);
    }
  }
  PATCH_OBJ.originX = originX;
  PATCH_OBJ.originZ = originZ;
  PATCH_OBJ.cellX = cellX;
  PATCH_OBJ.cellZ = cellZ;
  return PATCH_OBJ;
}

/** Write `GROUND` for the surface at x, z. False outside the terrain. */
export function sampleGround(field, x, z) {
  let height;
  let slopeX;
  let slopeZ;
  if (field.heightAt) {
    const bounds = field.bounds;
    if (x < bounds[0] - 1e-5 || x > bounds[3] + 1e-5 || z < bounds[2] - 1e-5 || z > bounds[5] + 1e-5) return false;
    const step = field.normalEps;
    height = field.heightAt(x, z);
    slopeX = (field.heightAt(x + step, z) - field.heightAt(x - step, z)) / (2 * step);
    slopeZ = (field.heightAt(x, z + step) - field.heightAt(x, z - step)) / (2 * step);
  } else {
    const u = (x - field.originX) / field.cellX;
    const v = (z - field.originZ) / field.cellZ;
    if (u < -1e-5 || v < -1e-5 || u > field.cols - 1 + 1e-5 || v > field.rows - 1 + 1e-5) return false;
    const col = clamp(u, 0, field.cols - 1);
    const row = clamp(v, 0, field.rows - 1);
    const ix = min(field.cols - 2, col | 0);
    const iz = min(field.rows - 2, row | 0);
    const fx = col - ix;
    const fz = row - iz;
    const heights = field.heights;
    const at = iz * field.cols + ix;
    const h00 = heights[at];
    const h10 = heights[at + 1];
    const h01 = heights[at + field.cols];
    const h11 = heights[at + field.cols + 1];
    if (((ix + iz) & 1) === 0) {
      if (fx <= fz) {
        slopeX = h11 - h01;
        slopeZ = h01 - h00;
      } else {
        slopeX = h10 - h00;
        slopeZ = h11 - h10;
      }
      height = h00 + fx * slopeX + fz * slopeZ;
    } else if (fx + fz <= 1) {
      slopeX = h10 - h00;
      slopeZ = h01 - h00;
      height = h00 + fx * slopeX + fz * slopeZ;
    } else {
      slopeX = h11 - h01;
      slopeZ = h11 - h10;
      height = h11 - (1 - fx) * slopeX - (1 - fz) * slopeZ;
    }
    slopeX /= field.cellX;
    slopeZ /= field.cellZ;
  }
  const scale = 1 / hypot(-slopeX, 1, -slopeZ);
  GROUND[0] = height;
  GROUND[1] = -slopeX * scale || 0;
  GROUND[2] = scale;
  GROUND[3] = -slopeZ * scale || 0;
  return true;
}

/** Distance from a point to the surface, below 0 under it. `GROUND` gets the nearest spot, found in two steps along the slope. */
export function distanceToGround(field, px, py, pz) {
  const bounds = field.bounds;
  let x = clamp(px, bounds[0], bounds[3]);
  let z = clamp(pz, bounds[2], bounds[5]);
  for (let k = 0; k < 2; k++) {
    if (!sampleGround(field, x, z)) return Infinity;
    const off = (px - x) * GROUND[1] + (py - GROUND[0]) * GROUND[2] + (pz - z) * GROUND[3];
    x = clamp(px - GROUND[1] * off, bounds[0], bounds[3]);
    z = clamp(pz - GROUND[3] * off, bounds[2], bounds[5]);
  }
  if (!sampleGround(field, x, z)) return Infinity;
  const ex = px - x;
  const ey = py - GROUND[0];
  const ez = pz - z;
  const side = ex * GROUND[1] + ey * GROUND[2] + ez * GROUND[3];
  return side >= 0 ? hypot(ex, ey, ez) : side;
}

/** Does the whole cell lie below `low` or above `high`? */
export function cellMisses(heights, cols, at, low, high) {
  const a = heights[at], b = heights[at + 1], c = heights[at + cols], d = heights[at + cols + 1];
  const mx = (a > b ? a : b) > (c > d ? c : d) ? (a > b ? a : b) : (c > d ? c : d);
  if (mx < low) return true;
  const mn = (a < b ? a : b) < (c < d ? c : d) ? (a < b ? a : b) : (c < d ? c : d);
  return mn > high;
}

/** Call back for each of the two triangles of a cell, with the triangle in `TRI`. */
export function eachCellTriangle(field, atX, atY, atZ, axes, axesAt, ix, iz, callback) {
  const heights = field.heights;
  const cols = field.cols;
  const at = iz * cols + ix;
  const x0 = field.originX + ix * field.cellX;
  const z0 = field.originZ + iz * field.cellZ;
  const x1 = x0 + field.cellX;
  const z1 = z0 + field.cellZ;
  const h00 = heights[at];
  const h10 = heights[at + 1];
  const h01 = heights[at + cols];
  const h11 = heights[at + cols + 1];
  const even = ((ix + iz) & 1) === 0;
  setCorner(0, x0, h00, z0, atX, atY, atZ, axes, axesAt);
  setCorner(1, x0, h01, z1, atX, atY, atZ, axes, axesAt);
  setCorner(2, x1, even ? h11 : h10, even ? z1 : z0, atX, atY, atZ, axes, axesAt);
  callback();
  if (even) {
    setCorner(1, x1, h11, z1, atX, atY, atZ, axes, axesAt);
    setCorner(2, x1, h10, z0, atX, atY, atZ, axes, axesAt);
  } else {
    setCorner(0, x1, h10, z0, atX, atY, atZ, axes, axesAt);
    setCorner(2, x1, h11, z1, atX, atY, atZ, axes, axesAt);
  }
  callback();
}

/**
 * Ray or capsule against terrain that stands at `at`, turned by `axes`. Calls `onHit` with the hit in `HIT`.
 * Uses exact local-frame capsule padding `radius + length * |sin(tilt)| + skin` (fixes horizontal bloat!),
 * zero-alloc stamp 2D DDA (no `new Set()`, no per-cell closures), and GJK-Ray capsule sweeps.
 */
export function castHeightfield(field, atX, atY, atZ, axes, axesAt, ox, oy, oz, dx, dy, dz, length, radius, maxT, onHit) {
  field = field?._field ?? field;
  const isRay = radius === 0 && length === 0;
  const padR = isRay ? 1e-4 : radius + 0.02;
  const bounds = field.bounds;
  let localX = ox - atX;
  let localY = oy - atY;
  let localZ = oz - atZ;
  let dirX = dx;
  let dirY = dy;
  let dirZ = dz;
  if (axes) {
    toLocal(axes, axesAt, localX, localY, localZ, VEC_A);
    localX = VEC_A[0]; localY = VEC_A[1]; localZ = VEC_A[2];
    toLocal(axes, axesAt, dirX, dirY, dirZ, VEC_B);
    dirX = VEC_B[0]; dirY = VEC_B[1]; dirZ = VEC_B[2];
  }

  // Exact local-frame capsule axis vector (world +Y = (0, length, 0) in terrain local coordinates):
  // For unrotated terrain, ux = uz = 0 so horizontal pad is strictly `radius + skin` (zero length bloat!).
  // For tilted terrain, |ux| <= |sin(tilt)| and |uz| <= |sin(tilt)| gives exact per-axis tight bounds!
  const ux = isRay ? 0 : (axes ? axes[axesAt + 1] * length : 0);
  const uy = isRay ? 0 : (axes ? axes[axesAt + 4] * length : length);
  const uz = isRay ? 0 : (axes ? axes[axesAt + 7] * length : 0);
  const negX = (ux > 0 ? ux : 0) + padR;
  const posX = (ux < 0 ? -ux : 0) + padR;
  const negY = (uy > 0 ? uy : 0) + padR;
  const posY = (uy < 0 ? -uy : 0) + padR;
  const negZ = (uz > 0 ? uz : 0) + padR;
  const posZ = (uz < 0 ? -uz : 0) + padR;

  setRay(localX, localY, localZ, dirX, dirY, dirZ);
  if (rayBox(bounds[0] - negX, bounds[1] - negY, bounds[2] - negZ, bounds[3] + posX, bounds[4] + posY, bounds[5] + posZ, maxT) < 0)
    return;
  const enter = VEC_C[0];
  const leave = VEC_C[1];

  if (!field.heightAt) {
    const { heights, cols, rows, originX, originZ, cellX, cellZ } = field;
    const invCellX = 1 / cellX;
    const invCellZ = 1 / cellZ;
    const maxCol = cols - 2;
    const maxRow = rows - 2;
    const horizPadX = max(negX, posX);
    const horizPadZ = max(negZ, posZ);
    const padStop = isRay ? 0 : hypot(horizPadX, horizPadZ);

    // Capsule local horizontal footprint offsets around any point along the swept center line:
    // Segment covers [x + min(0, ux), x + max(0, ux)] expanded by padR.
    const capMinOffX = (ux < 0 ? ux : 0) - padR;
    const capMaxOffX = (ux > 0 ? ux : 0) + padR;
    const capMinOffY = (uy < 0 ? uy : 0) - padR;
    const capMaxOffY = (uy > 0 ? uy : 0) + padR;
    const capMinOffZ = (uz < 0 ? uz : 0) - padR;
    const capMaxOffZ = (uz > 0 ? uz : 0) + padR;

    // For sphere/capsule sweeps, run the DDA on the unclamped footprint-expanded grid so overhanging edge casts never drop out.
    let ix = isRay ? cellIndex(localX + dirX * enter, originX, cellX, cols) : floor((localX + dirX * enter - originX) * invCellX);
    let iz = isRay ? cellIndex(localZ + dirZ * enter, originZ, cellZ, rows) : floor((localZ + dirZ * enter - originZ) * invCellZ);
    const minIx = isRay ? 0 : floor(-capMaxOffX * invCellX) - 1;
    const maxIx = isRay ? maxCol : floor(((cols - 1) * cellX - capMinOffX) * invCellX) + 1;
    const minIz = isRay ? 0 : floor(-capMaxOffZ * invCellZ) - 1;
    const maxIz = isRay ? maxRow : floor(((rows - 1) * cellZ - capMinOffZ) * invCellZ) + 1;
    const stepX = dirX > 1e-12 ? 1 : dirX < -1e-12 ? -1 : 0;
    const stepZ = dirZ > 1e-12 ? 1 : dirZ < -1e-12 ? -1 : 0;
    const perCol = stepX ? abs(cellX / dirX) : Infinity;
    const perRow = stepZ ? abs(cellZ / dirZ) : Infinity;
    let nextX = stepX ? (originX + (ix + (stepX > 0 ? 1 : 0)) * cellX - localX) / dirX : Infinity;
    let nextZ = stepZ ? (originZ + (iz + (stepZ > 0 ? 1 : 0)) * cellZ - localZ) / dirZ : Infinity;
    if (nextX < enter) nextX = enter;
    if (nextZ < enter) nextZ = enter;
    let now = enter;
    let nearest = isRay ? maxT + 1 : maxT;
    let hit = false;

    const stampRec = isRay ? null : rentStamp(cols * rows);
    const stampBuf = stampRec ? stampRec.buf : null;
    const stampVal = stampRec ? stampRec.stamp : 0;

    try {
      const turns = (maxIx - minIx + 1) + (maxIz - minIz + 1) + 4;
      for (let turn = 0; turn < turns; turn++) {
        const next = max(now, min(leave, nextX, nextZ));
        if (isRay ? now > nearest : now - padStop > nearest) break;

        const y0 = localY + dirY * now;
        const y1 = localY + dirY * next;
        const low = (y0 < y1 ? y0 : y1) + (isRay ? -1e-4 : capMinOffY);
        const high = (y0 > y1 ? y0 : y1) + (isRay ? 1e-4 : capMaxOffY);

        let r0, r1, c0, c1;
        let skipCells = false;
        if (isRay) {
          c0 = c1 = ix;
          r0 = r1 = iz;
        } else {
          const xNow = localX + dirX * now, xNxt = localX + dirX * next;
          const zNow = localZ + dirZ * now, zNxt = localZ + dirZ * next;
          const minSX = (xNow < xNxt ? xNow : xNxt) + capMinOffX;
          const maxSX = (xNow > xNxt ? xNow : xNxt) + capMaxOffX;
          const minSZ = (zNow < zNxt ? zNow : zNxt) + capMinOffZ;
          const maxSZ = (zNow > zNxt ? zNow : zNxt) + capMaxOffZ;
          if (maxSX < bounds[0] || minSX > bounds[3] || maxSZ < bounds[2] || minSZ > bounds[5]) {
            skipCells = true;
          } else {
            c0 = floor((minSX - originX) * invCellX); if (c0 < 0) c0 = 0; else if (c0 > maxCol) c0 = maxCol;
            c1 = floor((maxSX - originX) * invCellX); if (c1 < 0) c1 = 0; else if (c1 > maxCol) c1 = maxCol;
            r0 = floor((minSZ - originZ) * invCellZ); if (r0 < 0) r0 = 0; else if (r0 > maxRow) r0 = maxRow;
            r1 = floor((maxSZ - originZ) * invCellZ); if (r1 < 0) r1 = 0; else if (r1 > maxRow) r1 = maxRow;
          }
        }

        const triAxes = isRay ? null : axes;
        if (!skipCells) for (let row = r0; row <= r1; row++) {
          const rowBase = row * cols;
          const gz0 = originZ + row * cellZ;
          const gz1 = gz0 + cellZ;
          for (let col = c0; col <= c1; col++) {
            const at = rowBase + col;
            if (stampBuf && stampBuf[at] === stampVal) continue;
            if (cellMisses(heights, cols, at, low, high)) continue;
            if (stampBuf) stampBuf[at] = stampVal;

            const gx0 = originX + col * cellX;
            const gx1 = gx0 + cellX;
            const h00 = heights[at];
            const h10 = heights[at + 1];
            const h01 = heights[at + cols];
            const h11 = heights[at + cols + 1];
            const even = ((col + row) & 1) === 0;

            // Triangle 1 of cell (inlined: zero closure allocation!)
            setCorner(0, gx0, h00, gz0, atX, atY, atZ, triAxes, axesAt);
            setCorner(1, gx0, h01, gz1, atX, atY, atZ, triAxes, axesAt);
            setCorner(2, gx1, even ? h11 : h10, even ? gz1 : gz0, atX, atY, atZ, triAxes, axesAt);
            if (isRay) {
              const limit = maxT < nearest ? maxT : nearest;
              if (rayTriangle(limit) && HIT[0] < nearest) {
                nearest = HIT[0];
                KEPT.set(HIT);
                hit = true;
              }
            } else if (sweepCapsuleTriangle(ox, oy, oz, dx, dy, dz, radius, length, nearest) && HIT[0] < nearest) {
              nearest = HIT[0];
              onHit();
            }

            // Triangle 2 of cell
            if (even) {
              setCorner(1, gx1, h11, gz1, atX, atY, atZ, triAxes, axesAt);
              setCorner(2, gx1, h10, gz0, atX, atY, atZ, triAxes, axesAt);
            } else {
              setCorner(0, gx1, h10, gz0, atX, atY, atZ, triAxes, axesAt);
              setCorner(2, gx1, h11, gz1, atX, atY, atZ, triAxes, axesAt);
            }
            if (isRay) {
              const limit = maxT < nearest ? maxT : nearest;
              if (rayTriangle(limit) && HIT[0] < nearest) {
                nearest = HIT[0];
                KEPT.set(HIT);
                hit = true;
              }
            } else if (sweepCapsuleTriangle(ox, oy, oz, dx, dy, dz, radius, length, nearest) && HIT[0] < nearest) {
              nearest = HIT[0];
              onHit();
            }
          }
        }

        if ((isRay && hit && nearest <= next + 1e-5) || next >= leave) break;
        if (nextX <= nextZ) {
          now = max(now, nextX);
          ix += stepX;
          nextX += perCol;
          if (ix < minIx || ix > maxIx) break;
        } else {
          now = max(now, nextZ);
          iz += stepZ;
          nextZ += perRow;
          if (iz < minIz || iz > maxIz) break;
        }
      }
    } finally {
      if (stampRec) releaseStamp(stampRec);
    }

    if (isRay && hit) {
      setHit(nearest, ox + dx * nearest, oy + dy * nearest, oz + dz * nearest, KEPT[4], KEPT[5], KEPT[6], axes, axesAt);
      onHit();
    }
    return;
  }

  // Analytic heightAt(x, z): bounded adaptive march (max 256 steps) + 12-step bisection refinement.
  const span = max(1e-4, leave - enter);
  const step = isRay ? clamp(span / 128, 0.04, 0.5) : clamp(min(span / 48, max(radius * 0.4, 0.04)), 0.03, 0.5);
  const steps = clamp(ceil(span / step), 6, 256);
  const stride = span / steps;
  const gapAt = (t) =>
    isRay
      ? sampleGround(field, localX + dirX * t, localZ + dirZ * t)
        ? localY + dirY * t - GROUND[0]
        : Infinity
      : distanceToGround(field, localX + dirX * t, localY + dirY * t, localZ + dirZ * t) - radius;
  let lastT = enter;
  let lastGap = Infinity;
  for (let turn = 0; turn <= steps; turn++) {
    const now = enter + turn * stride;
    const gap = gapAt(now);
    const approach = dirX * GROUND[1] + dirY * GROUND[2] + dirZ * GROUND[3];
    if (gap <= (turn ? 0 : 1e-5) && (turn ? lastGap < 1e30 && lastGap >= -1e-5 : isRay || approach < -1e-6)) {
      let lo = lastT;
      let hi = now;
      if (turn)
        for (let k = 0; k < 12; k++) {
          const middle = (lo + hi) * 0.5;
          if (gapAt(middle) > 0) lo = middle;
          else hi = middle;
        }
      const hitT = turn ? (lo + hi) * 0.5 : enter;
      gapAt(hitT);
      setHit(hitT, ox + dx * hitT, oy + dy * hitT, oz + dz * hitT, GROUND[1], GROUND[2], GROUND[3], axes, axesAt);
      if (radius > 0) for (let k = 1; k < 4; k++) HIT[k] -= HIT[k + 3] * radius;
      onHit();
      return;
    }
    lastGap = gap;
    lastT = now;
  }
}

export function createHeightfieldCollider(desc) {
  if (!desc?._field) checkKeys(desc, HEIGHTFIELD_KEYS, 'createHeightfieldCollider()');
  const field = readHeightfield(desc, 'createHeightfieldCollider()');
  const bounds = field.bounds;
  return {
    _isHeightfieldCollider: true,
    _field: field,
    isAnalytic: !!field.heightAt,
    cols: field.heightAt ? 0 : field.cols,
    rows: field.heightAt ? 0 : field.rows,
    bounds: Object.freeze({ minX: bounds[0], maxX: bounds[3], minY: bounds[1], maxY: bounds[4], minZ: bounds[2], maxZ: bounds[5] }),
    sample: (x, z) => (sampleGround(field, x, z) ? { height: GROUND[0], normal: [GROUND[1], GROUND[2], GROUND[3]] } : null),
    raycast: (origin, direction, maxDist = 1000) => castOne((...where) => castHeightfield(field, ...where), origin, direction, 0, maxDist),
  };
}
