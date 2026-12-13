// A tree of boxes over triangles, so a query looks at a few of them instead of all. Meshes use it, and the static bodies of a world.

import { HIT, KEPT, capsuleToTriangle, castOne, noHit, rayBox, rayTriangle, setHit, setRay, sweepShape } from './casts.mjs';
import { checkNumber, reject } from './checks.mjs';
import { VEC_A, VEC_B, max, min, toLocal } from './math.mjs';
import { loadTriangle } from './shapes.mjs';

let stack = new Int32Array(64); // nodes still to visit

const growStack = (size) => {
  if (size > stack.length) {
    const bigger = new Int32Array(max(size, stack.length * 2));
    bigger.set(stack);
    stack = bigger;
  }
};

export function buildTrimeshBVH(positions, indices = null) {
  return buildBVH(readTriangles(positions, indices, 'buildTrimeshBVH()'));
}

export function readTriangles(positions, indices, who) {
  if (!positions?.length || positions.length % 3) reject(who, 'positions', 'a list of x, y, z numbers', positions);
  const points = positions instanceof Float32Array ? positions : new Float32Array(positions);
  const pointCount = points.length / 3;
  for (let i = 0; i < points.length; i++) if (!Number.isFinite(points[i])) reject(who, `positions[${i}]`, 'a finite number', points[i]);
  if (indices)
    for (let i = 0; i < indices.length; i++)
      if (!(indices[i] >= 0 && indices[i] < pointCount)) reject(who, `indices[${i}]`, `a vertex number below ${pointCount}`, indices[i]);
  const corners = indices
    ? indices instanceof Uint32Array
      ? indices
      : new Uint32Array(indices)
    : Uint32Array.from({ length: pointCount }, (_, i) => i);
  if (corners.length % 3) reject(who, 'the number of indices', 'a multiple of 3', corners.length);
  return { positions: points, indices: corners };
}

/**
 * A node is a box and two numbers: its two child nodes, or for a leaf `-(first + 1)` and how many of `triOrder` it holds.
 * Each split is at the middle of the longest side.
 */
export function buildBVH({ positions: points, indices: corners }) {
  const triCount = (corners.length / 3) | 0;
  const maxNodes = max(1, triCount * 2);
  const bvhMin = new Float32Array(maxNodes * 3);
  const bvhMax = new Float32Array(maxNodes * 3);
  const bvhLeft = new Int32Array(maxNodes);
  const bvhRight = new Int32Array(maxNodes);
  const triOrder = Uint32Array.from({ length: triCount }, (_, i) => i);
  let nodeCount = 0;
  function build(start, count) {
    const node = nodeCount++;
    const at = node * 3;
    bvhMin.fill(Infinity, at, at + 3);
    bvhMax.fill(-Infinity, at, at + 3);
    for (let i = start; i < start + count; i++)
      for (let triAt = triOrder[i] * 3, corner = 0; corner < 3; corner++) {
        const pointAt = corners[triAt + corner] * 3;
        for (let a = 0; a < 3; a++) {
          bvhMin[at + a] = min(bvhMin[at + a], points[pointAt + a]);
          bvhMax[at + a] = max(bvhMax[at + a], points[pointAt + a]);
        }
      }
    if (count <= 4) {
      bvhLeft[node] = -(start + 1);
      bvhRight[node] = count;
      return node;
    }
    const dx = bvhMax[at] - bvhMin[at];
    const dy = bvhMax[at + 1] - bvhMin[at + 1];
    const dz = bvhMax[at + 2] - bvhMin[at + 2];
    const axis = dx >= dy && dx >= dz ? 0 : dy >= dz ? 1 : 2;
    const split = (bvhMin[at + axis] + bvhMax[at + axis]) * 1.5;
    let i = start;
    let j = start + count - 1;
    while (i <= j) {
      const triAt = triOrder[i] * 3;
      if (points[corners[triAt] * 3 + axis] + points[corners[triAt + 1] * 3 + axis] + points[corners[triAt + 2] * 3 + axis] < split) i++;
      else {
        const swapped = triOrder[i];
        triOrder[i] = triOrder[j];
        triOrder[j] = swapped;
        j--;
      }
    }
    const middle = i > start && i < start + count ? i : start + (count >> 1);
    bvhLeft[node] = build(start, middle - start);
    bvhRight[node] = build(middle, start + count - middle);
    return node;
  }
  if (triCount) build(0, triCount);
  else {
    bvhLeft[0] = -1;
    nodeCount = 1;
  }
  return {
    positions: points,
    indices: corners,
    triCount,
    nodeCount,
    triOrder,
    bvhMin: bvhMin.subarray(0, nodeCount * 3),
    bvhMax: bvhMax.subarray(0, nodeCount * 3),
    bvhLeft: bvhLeft.subarray(0, nodeCount),
    bvhRight: bvhRight.subarray(0, nodeCount),
  };
}

/** Visit the leaves whose box passes `test` (0 or more, nearer ones first), until `onLeaf` returns false. */
export function walkBVH(bvh, test, onLeaf) {
  if (!bvh?.triCount) return;
  const { bvhLeft: left, bvhRight: right } = bvh;
  let top = 0;
  if (test(0) >= 0) stack[top++] = 0;
  while (top > 0) {
    const node = stack[--top];
    const near = left[node];
    if (near < 0) {
      if (onLeaf(-near - 1, -near - 1 + right[node]) === false) return;
    } else {
      const far = right[node];
      const nearAt = test(near);
      const farAt = test(far);
      growStack(top + 2);
      if (nearAt >= 0 && farAt >= 0) {
        stack[top++] = nearAt < farAt ? far : near;
        stack[top++] = nearAt < farAt ? near : far;
      } else if (nearAt >= 0) stack[top++] = near;
      else if (farAt >= 0) stack[top++] = far;
    }
  }
}

/** Ray or capsule against a mesh that stands at `at`, turned by `axes`. Calls `onHit` with the hit in `HIT`. */
export function castBVH(bvh, atX, atY, atZ, axes, axesAt, ox, oy, oz, dx, dy, dz, length, radius, maxT, onHit) {
  const isRay = radius === 0 && length === 0;
  const margin = radius + length + 0.01;
  if (axes) {
    toLocal(axes, axesAt, ox - atX, oy - atY, oz - atZ, VEC_A);
    toLocal(axes, axesAt, dx, dy, dz, VEC_B);
    setRay(VEC_A[0], VEC_A[1], VEC_A[2], VEC_B[0], VEC_B[1], VEC_B[2]);
  } else setRay(ox - atX, oy - atY, oz - atZ, dx, dy, dz);
  const { positions: points, indices: corners, bvhMin: boxMin, bvhMax: boxMax, triOrder: order } = bvh;
  let nearest = maxT;
  let hit = false;
  walkBVH(
    bvh,
    (node) => {
      const at = node * 3;
      return rayBox(
        boxMin[at] - margin,
        boxMin[at + 1] - margin,
        boxMin[at + 2] - margin,
        boxMax[at] + margin,
        boxMax[at + 1] + margin,
        boxMax[at + 2] + margin,
        nearest,
      );
    },
    (start, end) => {
      for (let k = start; k < end; k++) {
        const triAt = order[k] * 3;
        if (isRay) {
          loadTriangle(points, corners, triAt, 0, 0, 0, null, 0);
          if (rayTriangle(nearest) && HIT[0] < nearest) {
            nearest = HIT[0];
            KEPT.set(HIT);
            hit = true;
          }
        } else {
          loadTriangle(points, corners, triAt, atX, atY, atZ, axes, axesAt);
          if (sweepShape(ox, oy, oz, dx, dy, dz, radius, nearest, capsuleToTriangle, length) && HIT[0] < nearest) {
            nearest = HIT[0];
            onHit();
          }
        }
      }
    },
  );
  if (isRay && hit) {
    setHit(nearest, ox + dx * nearest, oy + dy * nearest, oz + dz * nearest, KEPT[4], KEPT[5], KEPT[6], axes, axesAt);
    onHit();
  }
}

/** `target` is a world, a terrain collider or a tree of triangles. */
function castOn(target, origin, direction, radius, maxDist, options) {
  if (!target) return noHit();
  if (radius > 0 ? target.sphereCast : target.raycast)
    return radius > 0
      ? target.sphereCast(origin, direction, radius, maxDist, options)
      : target.raycast(origin, direction, maxDist, options);
  if (target.bvhMin && target.positions) return castOne((...where) => castBVH(target, ...where), origin, direction, radius, maxDist);
  throw new TypeError('Expected a SpatialWorld, PhysicsWorld, or TrimeshBVH.');
}

export const raycast = (target, origin, dir, maxDist = 1000, opts = {}) => castOn(target, origin, dir, 0, maxDist, opts);

export const sphereCast = (target, origin, dir, radius, maxDist = 1000, opts = {}) =>
  castOn(target, origin, dir, max(1e-4, checkNumber(radius, 'sphereCast()', 'radius', 0)), maxDist, opts);
