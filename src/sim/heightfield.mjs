// Terrain: a grid of heights, or a `heightAt(x, z)` function. A grid cell is two triangles, and the diagonal changes side from cell
// to cell.

import { clamp } from '../core/index.mjs';
import { FIRST, HIT, KEPT, capsuleToTriangle, castOne, rayBox, rayTriangle, setHit, setRay, sweepShape } from './casts.mjs';
import { checkKeys, checkNumber, checkPositive, reject } from './checks.mjs';
import { VEC_A, VEC_B, VEC_C, abs, ceil, floor, hypot, max, min, sqrt, toLocal } from './math.mjs';
import { setCorner } from './shapes.mjs';

export const HEIGHTFIELD_KEYS = [
  'type',
  'heightfield',
  'heights',
  'data',
  'cols',
  'rows',
  'side',
  'sizeX',
  'sizeZ',
  'size',
  'originX',
  'originZ',
  'heightAt',
  'bounds',
  'normalEps',
];

export const GROUND = new Float32Array(4); // the surface under a point: height, then the direction away from it

export const cellIndex = (value, origin, size, count) => clamp(floor((value - origin) / size), 0, count - 2);

export function readHeightfield(desc, who) {
  const given = desc.heightfield;
  if (given?._field) return given._field;
  if (given && !Array.isArray(given)) checkKeys(given, HEIGHTFIELD_KEYS, `${who}.heightfield`);
  const spec = given && !Array.isArray(given) ? { ...desc, ...given } : (given ?? desc);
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
  const size = typeof spec.size === 'number' ? [spec.size, spec.size] : spec.size;
  const [heights, givenCols, givenRows, givenX, givenZ, givenOriginX, givenOriginZ] = Array.isArray(spec)
    ? spec
    : [
        spec.heights ?? spec.data,
        spec.cols ?? spec.side,
        spec.rows ?? spec.side,
        spec.sizeX ?? size?.[0],
        spec.sizeZ ?? size?.[1],
        spec.originX,
        spec.originZ,
      ];
  if (!heights?.length) reject(who, 'heights', 'a list of numbers', heights);
  const cols = givenCols ?? Math.round(sqrt(heights.length));
  const rows = givenRows ?? heights.length / cols;
  if (!(Number.isInteger(cols) && Number.isInteger(rows) && cols > 1 && rows > 1 && heights.length === cols * rows))
    throw new RangeError(
      `${who}: ${heights.length} heights do not fill a grid of ${cols} columns by ${rows} rows (each must be 2 or more).`,
    );
  const sizeX = checkPositive(givenX ?? cols - 1, who, 'sizeX');
  const sizeZ = checkPositive(givenZ ?? sizeX, who, 'sizeZ');
  const originX = checkNumber(givenOriginX ?? -sizeX * 0.5, who, 'originX');
  const originZ = checkNumber(givenOriginZ ?? -sizeZ * 0.5, who, 'originZ');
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

// ponytail: a `heightAt` surface is tested as a 24 x 24 patch over the queried area, so bumps narrower than 1/24 of it can be missed.
const PATCH_CELLS = 24;

/** The part of a `heightAt` surface over a rectangle, as a grid. */
export function samplePatch(field, x0, z0, x1, z1) {
  const bounds = field.bounds;
  const points = PATCH_CELLS + 1;
  const originX = max(x0, bounds[0]);
  const originZ = max(z0, bounds[2]);
  const cellX = (min(x1, bounds[3]) - originX) / PATCH_CELLS;
  const cellZ = (min(z1, bounds[5]) - originZ) / PATCH_CELLS;
  if (!(cellX > 0 && cellZ > 0)) return null;
  const heights = new Float32Array(points * points);
  for (let k = 0; k < heights.length; k++) heights[k] = field.heightAt(originX + (k % points) * cellX, originZ + floor(k / points) * cellZ);
  return { heights, cols: points, rows: points, originX, originZ, cellX, cellZ };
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
  return (
    max(heights[at], heights[at + 1], heights[at + cols], heights[at + cols + 1]) < low ||
    min(heights[at], heights[at + 1], heights[at + cols], heights[at + cols + 1]) > high
  );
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
  const corner = (v, x, y, z) => setCorner(v, x, y, z, atX, atY, atZ, axes, axesAt);
  corner(0, x0, h00, z0);
  corner(1, x0, h01, z1);
  corner(2, x1, even ? h11 : h10, even ? z1 : z0);
  callback();
  if (even) {
    corner(1, x1, h11, z1);
    corner(2, x1, h10, z0);
  } else {
    corner(0, x1, h10, z0);
    corner(2, x1, h11, z1);
  }
  callback();
}

/** Ray or capsule against terrain that stands at `at`, turned by `axes`. Calls `onHit` with the hit in `HIT`. */
export function castHeightfield(field, atX, atY, atZ, axes, axesAt, ox, oy, oz, dx, dy, dz, length, radius, maxT, onHit) {
  const isRay = radius === 0 && length === 0;
  const pad = isRay ? 1e-4 : radius + length + 0.02;
  const bounds = field.bounds;
  let localX = ox - atX;
  let localY = oy - atY;
  let localZ = oz - atZ;
  let dirX = dx;
  let dirY = dy;
  let dirZ = dz;
  if (axes) {
    toLocal(axes, axesAt, localX, localY, localZ, VEC_A);
    [localX, localY, localZ] = VEC_A;
    toLocal(axes, axesAt, dirX, dirY, dirZ, VEC_B);
    [dirX, dirY, dirZ] = VEC_B;
  }
  setRay(localX, localY, localZ, dirX, dirY, dirZ);
  if (rayBox(bounds[0] - pad, bounds[1] - length - pad, bounds[2] - pad, bounds[3] + pad, bounds[4] + pad, bounds[5] + pad, maxT) < 0)
    return;
  const enter = VEC_C[0];
  const leave = VEC_C[1];

  if (!field.heightAt) {
    // A grid: follow the line from cell to cell. A capsule also looks at the cells around it, each of them once.
    const { heights, cols, rows } = field;
    const padCols = isRay ? 0 : ceil(pad / field.cellX);
    const padRows = isRay ? 0 : ceil(pad / field.cellZ);
    const seen = isRay ? null : new Set();
    const lowest = min(localY + dirY * enter, localY + dirY * leave) - pad;
    const highest = max(localY + dirY * enter, localY + dirY * leave) + length + pad;
    let ix = cellIndex(localX + dirX * enter, field.originX, field.cellX, cols);
    let iz = cellIndex(localZ + dirZ * enter, field.originZ, field.cellZ, rows);
    const stepX = dirX > 1e-12 ? 1 : dirX < -1e-12 ? -1 : 0;
    const stepZ = dirZ > 1e-12 ? 1 : dirZ < -1e-12 ? -1 : 0;
    const perCol = stepX ? abs(field.cellX / dirX) : Infinity;
    const perRow = stepZ ? abs(field.cellZ / dirZ) : Infinity;
    let nextX = stepX ? (field.originX + (ix + (stepX > 0 ? 1 : 0)) * field.cellX - localX) / dirX : Infinity;
    let nextZ = stepZ ? (field.originZ + (iz + (stepZ > 0 ? 1 : 0)) * field.cellZ - localZ) / dirZ : Infinity;
    let now = enter;
    let nearest = maxT + 1;
    let hit = false;
    for (let turn = 0, turns = cols + rows + 4; turn < turns; turn++) {
      const next = min(leave, nextX, nextZ);
      if (isRay ? now > nearest : now - pad > FIRST[0]) break;
      const low = isRay ? min(localY + dirY * now, localY + dirY * next) - 1e-4 : lowest;
      const high = isRay ? max(localY + dirY * now, localY + dirY * next) + 1e-4 : highest;
      for (let row = max(0, iz - padRows), lastRow = min(rows - 2, iz + padRows); row <= lastRow; row++)
        for (let col = max(0, ix - padCols), lastCol = min(cols - 2, ix + padCols); col <= lastCol; col++) {
          const at = row * cols + col;
          if (seen) {
            if (seen.has(at)) continue;
            seen.add(at);
          }
          if (cellMisses(heights, cols, at, low, high)) continue;
          eachCellTriangle(field, atX, atY, atZ, isRay ? null : axes, axesAt, col, row, () => {
            if (isRay) {
              if (rayTriangle(min(maxT, nearest)) && HIT[0] < nearest) {
                nearest = HIT[0];
                KEPT.set(HIT);
                hit = true;
              }
            } else if (sweepShape(ox, oy, oz, dx, dy, dz, radius, min(maxT, FIRST[0]), capsuleToTriangle, length)) onHit();
          });
        }
      if ((isRay && hit && nearest <= next + 1e-5) || next >= leave) break;
      if (nextX <= nextZ) {
        now = nextX;
        ix += stepX;
        nextX += perCol;
        if (ix < 0 || ix > cols - 2) break;
      } else {
        now = nextZ;
        iz += stepZ;
        nextZ += perRow;
        if (iz < 0 || iz > rows - 2) break;
      }
    }
    if (isRay && hit) {
      setHit(nearest, ox + dx * nearest, oy + dy * nearest, oz + dz * nearest, KEPT[4], KEPT[5], KEPT[6], axes, axesAt);
      onHit();
    }
    return;
  }

  // A function: go along in small steps until the surface is passed, then halve the last step 12 times.
  const span = max(1e-4, leave - enter);
  const step = isRay ? clamp(span / 256, 0.02, 0.25) : clamp(min(span / 64, radius * 0.35), 0.015, 0.25);
  const steps = clamp(ceil(span / step), 6, 4096);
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
  if (!desc?._field && !Array.isArray(desc)) checkKeys(desc, HEIGHTFIELD_KEYS, 'createHeightfieldCollider()');
  const field = readHeightfield(Array.isArray(desc) ? { heightfield: desc } : desc, 'createHeightfieldCollider()');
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
