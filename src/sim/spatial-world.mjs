// The world without a physics engine: solid bodies to query and walk on, moved by hand or by a set velocity.
// Bodies are numbered slots in flat arrays. Slot `i` has its x, y, z at `i * 3`, its turn at `i * 4` and its axes at `i * 9`.

import { BODY_TYPES, BOX, CAPSULE, CYLINDER, HEIGHTFIELD, SHAPE_NAMES, SPHERE, TRIMESH, TYPE_NAMES, readBody } from './bodies.mjs';
import { buildBVH, castBVH, walkBVH } from './bvh.mjs';
import { CONTACT, FIRST, HIT, capsuleToTriangle, rayBox, setRay, sweepShape } from './casts.mjs';
import { checkCount, checkKeys } from './checks.mjs';
import {
  GROUND,
  castHeightfield,
  cellIndex,
  cellMisses,
  distanceToGround,
  eachCellTriangle,
  sampleGround,
  samplePatch,
} from './heightfield.mjs';
import {
  VEC_A,
  VEC_B,
  VEC_C,
  abs,
  blendPose,
  boxReach,
  dotRow,
  drift,
  max,
  min,
  quatToAxes,
  read,
  sqrt,
  toLocal,
  toWorld,
  write,
} from './math.mjs';
import {
  NEAR,
  PLANES,
  TRI,
  TRI_POINT,
  boxHitsBox,
  boxHitsCylinder,
  closestOnTriangle,
  distanceToBox,
  distanceToCapsule,
  distanceToCylinder,
  loadTriangle,
  minAlongSegment,
  triangleHitsBox,
} from './shapes.mjs';
import { createWorld } from './world.mjs';

export function createSpatialWorld(opts = {}) {
  checkKeys(opts, ['fixedDt', 'maxSubSteps', 'maxBodies'], 'createSpatialWorld()');
  const WIDTHS = [1, 2, 3, 3, 4, 4, 3, 3, 3, 9, 6]; // numbers per slot, in the order of the arrays in grow()
  // `flags` of a slot: these two bits, the body type from bit 3 on, the shape from bit 5 on.
  const ACTIVE = 1;
  const PLACED = 2; // moved by hand since the last tick, so `prevPos` and `prevQuat` already hold where it came from
  let capacity = max(16, checkCount(opts.maxBodies ?? 256, 'createSpatialWorld()', 'maxBodies'));
  let slotCount = 0;
  let flags;
  let layers; // layer, mask
  let pos;
  let prevPos;
  let quat;
  let prevQuat;
  let linVel;
  let angVel;
  let sizes; // half sizes of a box, else radius and half height
  let axes;
  let aabb; // low corner, high corner, in the world

  function grow(size) {
    const old = [flags, layers, pos, prevPos, quat, prevQuat, linVel, angVel, sizes, axes, aabb];
    [flags, layers, pos, prevPos, quat, prevQuat, linVel, angVel, sizes, axes, aabb] = WIDTHS.map((width, k) => {
      const bigger = new (k === 0 ? Uint16Array : k === 1 ? Uint32Array : Float32Array)(size * width);
      if (old[k]) bigger.set(old[k]);
      return bigger;
    });
    capacity = size;
  }

  grow(capacity);
  const shapeData = [];
  const ids = [];
  const objectIds = [];
  const slotOf = new Map();
  const free = [];
  const isActive = (i) => (flags[i] & ACTIVE) !== 0;
  const typeOf = (i) => (flags[i] >> 3) & 3;
  const kindOf = (i) => (flags[i] >> 5) & 7;

  /** A test for near(): do these bounds touch this box? */
  const inBox = (x0, y0, z0, x1, y1, z1) => (low, lowAt, high, highAt) =>
    high[highAt] < x0 || low[lowAt] > x1 || high[highAt + 1] < y0 || low[lowAt + 1] > y1 || high[highAt + 2] < z0 || low[lowAt + 2] > z1
      ? -1
      : 0;

  const toBodySpace = (i, x, y, z, out) => {
    const at = i * 3;
    toLocal(axes, i * 9, x - pos[at], y - pos[at + 1], z - pos[at + 2], out);
  };

  const describe = (i) => ({
    id: ids[i],
    objectId: objectIds[i],
    type: TYPE_NAMES[typeOf(i)],
    shape: SHAPE_NAMES[kindOf(i)],
    pos: read(pos, i * 3, 3),
    quat: read(quat, i * 4, 4),
    linVel: read(linVel, i * 3, 3),
    angVel: read(angVel, i * 3, 3),
    layer: layers[i * 2],
    mask: layers[i * 2 + 1],
  });

  const describeShape = (i) => {
    const kind = kindOf(i);
    const type = SHAPE_NAMES[kind];
    const [radius, halfHeight] = read(sizes, i * 3, 2);
    if (kind === SPHERE) return { type, radius };
    if (kind === BOX) return { type, halfExtents: read(sizes, i * 3, 3) };
    if (kind === TRIMESH) return { type, positions: [...shapeData[i].positions], indices: [...shapeData[i].indices] };
    if (kind !== HEIGHTFIELD) return { type, radius, halfHeight };
    const { heightAt, heights, cols, rows, sizeX, sizeZ, originX, originZ } = shapeData[i];
    return heightAt ? { type, isAnalytic: true } : { type, heights: [...heights], cols, rows, sizeX, sizeZ, originX, originZ };
  };

  const keepPose = (i) => {
    const at3 = i * 3;
    const at4 = i * 4;
    for (let k = 0; k < 3; k++) prevPos[at3 + k] = pos[at3 + k];
    for (let k = 0; k < 4; k++) prevQuat[at4 + k] = quat[at4 + k];
  };

  const clear = () => {
    flags.fill(0);
    slotOf.clear();
    free.length = shapeData.length = ids.length = objectIds.length = 0;
    slotCount = 0;
    movers.clear();
    tree = null;
    queriesWithoutTree = 0;
  };

  // Static bodies in a tree: each box is a flat triangle between its two corners, which is how `aabb` already lies in memory.
  // It is thrown away when a static body changes, and built again after 20 queries without it,
  // which is about what building costs: a level that changes all the time is never much slower than having no tree.
  let tree = null;
  let queriesWithoutTree = 0;
  const movers = new Set();

  const dropTree = (i) => {
    if (!typeOf(i)) {
      tree = null;
      queriesWithoutTree = 0;
    }
  };

  /** Slots of the bodies whose bounds pass `test` (0 or more), lowest first, so an answer never depends on how it was found. */
  function near(test) {
    const found = [];
    const look = (i) => {
      if (test(aabb, i * 6, aabb, i * 6 + 3) >= 0) found.push(i);
    };
    if (!tree && slotOf.size > 32 && ++queriesWithoutTree > 20) {
      const fixed = [...slotOf.values()].filter((i) => !typeOf(i));
      tree = buildBVH({ positions: aabb, indices: Uint32Array.from(fixed.flatMap((i) => [i * 2, i * 2 + 1, i * 2])) });
      tree.at = fixed;
    }
    if (!tree) {
      for (let i = 0; i < slotCount; i++) if (isActive(i)) look(i);
      return found;
    }
    walkBVH(
      tree,
      (node) => test(tree.bvhMin, node * 3, tree.bvhMax, node * 3),
      (start, end) => {
        for (let k = start; k < end; k++) look(tree.at[tree.triOrder[k]]);
      },
    );
    for (const i of movers) look(i);
    return found.sort((a, b) => a - b);
  }

  /** The axes and bounds that follow from where a body is. */
  function updateDerived(i) {
    const at3 = i * 3;
    const at6 = i * 6;
    const at9 = i * 9;
    const kind = kindOf(i);
    quatToAxes(quat, i * 4, axes, at9);
    VEC_B.set(pos.subarray(at3, at3 + 3));
    if (kind === SPHERE) VEC_A.fill(sizes[at3]);
    else if (kind === BOX) boxReach(axes, at9, sizes[at3], sizes[at3 + 1], sizes[at3 + 2], VEC_A);
    else if (kind === CAPSULE || kind === CYLINDER) {
      const radius = sizes[at3];
      const half = sizes[at3 + 1];
      const flat = kind === CYLINDER;
      for (let k = 0; k < 3; k++) {
        const up = axes[at9 + 3 + k];
        VEC_A[k] = abs(up) * half + radius * (flat ? sqrt(max(0, 1 - up * up)) : 1);
      }
    } else {
      const data = shapeData[i];
      const terrain = kind === HEIGHTFIELD;
      const low = terrain ? data.bounds : data.bvhMin;
      const high = terrain ? data.bounds : data.bvhMax;
      const highAt = terrain ? 3 : 0;
      toWorld(axes, at9, (low[0] + high[highAt]) * 0.5, (low[1] + high[highAt + 1]) * 0.5, (low[2] + high[highAt + 2]) * 0.5, VEC_C);
      for (let k = 0; k < 3; k++) VEC_B[k] += VEC_C[k];
      boxReach(
        axes,
        at9,
        (high[highAt] - low[0]) * 0.5,
        (high[highAt + 1] - low[1]) * 0.5 + (terrain ? 1e-3 : 0),
        (high[highAt + 2] - low[2]) * 0.5,
        VEC_A,
      );
    }
    for (let k = 0; k < 3; k++) {
      aabb[at6 + k] = VEC_B[k] - VEC_A[k];
      aabb[at6 + 3 + k] = VEC_B[k] + VEC_A[k];
    }
  }

  function add(body) {
    const i = free.length ? free.pop() : slotCount++;
    const at3 = i * 3;
    const at4 = i * 4;
    if (i >= capacity) grow(capacity * 2);
    flags[i] = ACTIVE | (BODY_TYPES[body.type] << 3) | (body.kind << 5);
    layers[i * 2] = body.layer;
    layers[i * 2 + 1] = body.mask;
    shapeData[i] = body.kind === TRIMESH && !body.data.bvhMin ? buildBVH(body.data) : body.data;
    ids[i] = body.id;
    objectIds[i] = body.objectId;
    slotOf.set(body.id, i);
    write(sizes, at3, body.dim, 3);
    write(linVel, at3, body.linVel, 3);
    write(angVel, at3, body.angVel, 3);
    write(pos, at3, body.pos, 3);
    write(prevPos, at3, body.prevPos ?? body.pos, 3);
    write(quat, at4, body.quat, 4);
    write(prevQuat, at4, body.prevQuat ?? body.quat, 4);
    if (body.placed) flags[i] |= PLACED;
    if (typeOf(i)) movers.add(i);
    updateDerived(i);
    dropTree(i);
  }

  /** Calls back for each triangle (in `TRI`, world space) of terrain or mesh `i` that may touch a world box, until that returns false. */
  function eachTri(i, cx, cy, cz, halfX, halfY, halfZ, callback) {
    const data = shapeData[i];
    const at3 = i * 3;
    const at9 = i * 9;
    const atX = pos[at3];
    const atY = pos[at3 + 1];
    const atZ = pos[at3 + 2];
    const low = [0, 0, 0];
    const high = [0, 0, 0];
    toBodySpace(i, cx, cy, cz, VEC_A);
    for (let k = 0; k < 3; k++) {
      const row = at9 + k * 3;
      const reach = abs(axes[row]) * halfX + abs(axes[row + 1]) * halfY + abs(axes[row + 2]) * halfZ + 1e-5;
      low[k] = VEC_A[k] - reach;
      high[k] = VEC_A[k] + reach;
    }
    if (kindOf(i) === TRIMESH) {
      const { positions: points, indices: corners, bvhMin: boxMin, bvhMax: boxMax, triOrder: order } = data;
      walkBVH(
        data,
        (node) => {
          const at = node * 3;
          for (let k = 0; k < 3; k++) if (boxMax[at + k] < low[k] || boxMin[at + k] > high[k]) return -1;
          return 0;
        },
        (start, end) => {
          for (let k = start; k < end; k++) {
            loadTriangle(points, corners, order[k] * 3, atX, atY, atZ, axes, at9);
            if (callback() === false) return false;
          }
        },
      );
      return;
    }
    const field = data.heightAt ? samplePatch(data, low[0], low[2], high[0], high[2]) : data;
    if (!field) return;
    const { heights, cols } = field;
    let more = true;
    for (
      let iz = cellIndex(low[2], field.originZ, field.cellZ, field.rows),
        lastZ = cellIndex(high[2], field.originZ, field.cellZ, field.rows);
      iz <= lastZ;
      iz++
    )
      for (
        let ix = cellIndex(low[0], field.originX, field.cellX, cols), lastX = cellIndex(high[0], field.originX, field.cellX, cols);
        ix <= lastX;
        ix++
      ) {
        if (cellMisses(heights, cols, iz * cols + ix, low[1], high[1])) continue;
        eachCellTriangle(field, atX, atY, atZ, axes, at9, ix, iz, () => {
          more &&= callback() !== false;
        });
        if (!more) return;
      }
  }

  // Terrain is solid underneath: a shape whose centre is below the surface counts as touching it.
  const buried = (i, x, y, z) => {
    if (kindOf(i) !== HEIGHTFIELD) return false;
    toBodySpace(i, x, y, z, VEC_B);
    return sampleGround(shapeData[i], VEC_B[0], VEC_B[2]) && VEC_B[1] <= GROUND[0];
  };

  // A box as the body at hand sees it.
  const boxCenter = new Float64Array(3);
  const boxAxes = new Float64Array(9);

  /** Write into `CONTACT` how an upright segment stands to body `i`, which is not terrain or a mesh. */
  function capsuleToBody(px, py, pz, length, i) {
    const at3 = i * 3;
    const at9 = i * 9;
    const kind = kindOf(i);
    const bx = pos[at3];
    const by = pos[at3 + 1];
    const bz = pos[at3 + 2];
    const sizeX = sizes[at3];
    const sizeY = sizes[at3 + 1];
    toLocal(axes, at9, px - bx, py - by, pz - bz, VEC_A);
    const distanceAt =
      kind === BOX
        ? (x, y, z) => distanceToBox(x, y, z, sizeX, sizeY, sizes[at3 + 2])
        : kind === CYLINDER
          ? (x, y, z) => distanceToCylinder(x, y, z, sizeX, sizeY)
          : (x, y, z) => distanceToCapsule(x, y, z, sizeX, kind === CAPSULE ? sizeY : 0);
    CONTACT[0] = minAlongSegment(
      distanceAt,
      VEC_A[0],
      VEC_A[1],
      VEC_A[2],
      axes[at9 + 1] * length,
      axes[at9 + 4] * length,
      axes[at9 + 7] * length,
    );
    toWorld(axes, at9, NEAR[0], NEAR[1], NEAR[2], VEC_C);
    toWorld(axes, at9, NEAR[3], NEAR[4], NEAR[5], VEC_B);
    CONTACT[1] = bx + VEC_C[0];
    CONTACT[2] = by + VEC_C[1];
    CONTACT[3] = bz + VEC_C[2];
    write(CONTACT, 4, VEC_B, 3);
  }

  function boxHitsBody(i, [cx, cy, cz], turn, [hx, hy, hz], [reachX, reachY, reachZ]) {
    const at3 = i * 3;
    const at9 = i * 9;
    const kind = kindOf(i);
    const bx = pos[at3];
    const by = pos[at3 + 1];
    const bz = pos[at3 + 2];
    if (kind === SPHERE || kind === CAPSULE) {
      const half = kind === CAPSULE ? sizes[at3 + 1] : 0;
      const sx = axes[at9 + 3] * half;
      const sy = axes[at9 + 4] * half;
      const sz = axes[at9 + 5] * half;
      toLocal(turn, 0, bx - sx - cx, by - sy - cy, bz - sz - cz, VEC_B);
      toLocal(turn, 0, sx * 2, sy * 2, sz * 2, VEC_C);
      return (
        minAlongSegment((x, y, z) => distanceToBox(x, y, z, hx, hy, hz), VEC_B[0], VEC_B[1], VEC_B[2], VEC_C[0], VEC_C[1], VEC_C[2]) <=
        sizes[at3]
      );
    }
    if (kind === BOX) return boxHitsBox(cx, cy, cz, turn, [hx, hy, hz], bx, by, bz, axes, at9, sizes.subarray(at3, at3 + 3));
    if (kind === CYLINDER) {
      toBodySpace(i, cx, cy, cz, boxCenter);
      for (let axis = 0; axis < 3; axis++)
        for (let k = 0; k < 3; k++)
          boxAxes[axis * 3 + k] = dotRow(axes, at9 + k * 3, turn[axis * 3], turn[axis * 3 + 1], turn[axis * 3 + 2]);
      return boxHitsCylinder(boxCenter, boxAxes, hx, hy, hz, sizes[at3], sizes[at3 + 1]);
    }
    let hit = buried(i, cx, cy, cz);
    if (!hit)
      eachTri(i, cx, cy, cz, reachX, reachY, reachZ, () => {
        for (let v = 0; v < 9; v += 3) {
          toLocal(turn, 0, TRI[v] - cx, TRI[v + 1] - cy, TRI[v + 2] - cz, boxCenter);
          PLANES.set(boxCenter, v);
        }
        return !(hit = triangleHitsBox(hx, hy, hz));
      });
    return hit;
  }

  function sphereHitsBody(i, [cx, cy, cz], r) {
    const kind = kindOf(i);
    if (kind !== HEIGHTFIELD && kind !== TRIMESH) {
      capsuleToBody(cx, cy, cz, 0, i);
      return CONTACT[0] <= r;
    }
    let hit = buried(i, cx, cy, cz);
    if (!hit)
      eachTri(i, cx, cy, cz, r, r, r, () => {
        closestOnTriangle(cx, cy, cz);
        return !(hit = (cx - TRI_POINT[0]) ** 2 + (cy - TRI_POINT[1]) ** 2 + (cz - TRI_POINT[2]) ** 2 <= r * r);
      });
    return hit;
  }

  /** Bodies only move by their own velocity. */
  function tick(dt) {
    for (let i = 0; i < slotCount; i++) {
      if (!isActive(i)) continue;
      const at3 = i * 3;
      const at4 = i * 4;
      if (flags[i] & PLACED) flags[i] &= ~PLACED;
      else keepPose(i);
      if (!typeOf(i) || !(linVel[at3] || linVel[at3 + 1] || linVel[at3 + 2] || angVel[at3] || angVel[at3 + 1] || angVel[at3 + 2])) continue;
      drift(pos, at3, quat, at4, linVel, at3, angVel, at3, dt);
      updateDerived(i);
    }
  }

  /** The first body a capsule meets: distance, id, direction away from it, point. */
  function sweep(ox, oy, oz, length, radius, dx, dy, dz, maxT, mask, ignored) {
    let slot = -1;
    FIRST[0] = maxT + 1;
    const pad = radius + 0.01;
    setRay(ox, oy, oz, dx, dy, dz);
    for (const i of near((low, lowAt, high, highAt) =>
      rayBox(
        low[lowAt] - pad,
        low[lowAt + 1] - length - pad,
        low[lowAt + 2] - pad,
        high[highAt] + pad,
        high[highAt + 1] + pad,
        high[highAt + 2] + pad,
        maxT,
      ),
    )) {
      if ((layers[i * 2] & mask) === 0 || ignored?.has(ids[i])) continue;
      const at3 = i * 3;
      const at6 = i * 6;
      const kind = kindOf(i);
      const within = min(maxT, FIRST[0]);
      const keepFirst = () => {
        if (HIT[0] < FIRST[0]) {
          FIRST.set(HIT);
          slot = i;
        }
      };
      setRay(ox, oy, oz, dx, dy, dz);
      if (
        rayBox(
          aabb[at6] - pad,
          aabb[at6 + 1] - length - pad,
          aabb[at6 + 2] - pad,
          aabb[at6 + 3] + pad,
          aabb[at6 + 4] + pad,
          aabb[at6 + 5] + pad,
          within,
        ) < 0
      )
        continue;
      if (kind === HEIGHTFIELD || kind === TRIMESH)
        (kind === HEIGHTFIELD ? castHeightfield : castBVH)(
          shapeData[i],
          pos[at3],
          pos[at3 + 1],
          pos[at3 + 2],
          axes,
          i * 9,
          ox,
          oy,
          oz,
          dx,
          dy,
          dz,
          length,
          radius,
          within,
          keepFirst,
        );
      else if (sweepShape(ox, oy, oz, dx, dy, dz, radius, within, capsuleToBody, length, i)) keepFirst();
    }
    return slot < 0 ? null : [FIRST[0], ids[slot], FIRST[4], FIRST[5], FIRST[6], FIRST[1], FIRST[2], FIRST[3]];
  }

  /** Move `feet` until the capsule stands `skin` clear of everything, out of the deepest body first. */
  function pushOut(feet, radius, length, mask, ignored, hits, skin) {
    const reach = radius + skin;
    for (let pass = 0; pass < 4; pass++) {
      const [ox, y, oz] = feet;
      const oy = y + radius;
      const y0 = y - skin;
      const y1 = y + length + 2 * radius + skin;
      let deepest = 1e-5;
      let slot = -1;
      let push;
      const keepDeepest = (i, dist, nx, ny, nz) => {
        const d = reach - dist;
        if (d > deepest) {
          deepest = d;
          slot = i;
          push = [nx * d, ny * d, nz * d];
        }
      };
      for (const i of near(inBox(ox - reach, y0, oz - reach, ox + reach, y1, oz + reach))) {
        if ((layers[i * 2] & mask) === 0 || ignored?.has(ids[i])) continue;
        const kind = kindOf(i);
        if (kind === HEIGHTFIELD && shapeData[i].heightAt) {
          toBodySpace(i, ox, oy, oz, VEC_A);
          const dist = distanceToGround(shapeData[i], VEC_A[0], VEC_A[1], VEC_A[2]);
          toWorld(axes, i * 9, GROUND[1], GROUND[2], GROUND[3], VEC_C);
          keepDeepest(i, dist, ...VEC_C);
        } else if (kind === HEIGHTFIELD || kind === TRIMESH)
          eachTri(i, ox, (y0 + y1) * 0.5, oz, reach, (y1 - y0) * 0.5, reach, () => {
            capsuleToTriangle(ox, oy, oz, length);
            keepDeepest(i, CONTACT[0], CONTACT[4], CONTACT[5], CONTACT[6]);
          });
        else {
          capsuleToBody(ox, oy, oz, length, i);
          keepDeepest(i, CONTACT[0], CONTACT[4], CONTACT[5], CONTACT[6]);
        }
      }
      if (slot < 0) break;
      for (let k = 0; k < 3; k++) feet[k] += push[k];
      hits?.add(ids[slot]);
    }
  }

  return createWorld('spatial', opts, {
    has: (id) => slotOf.has(id),
    ids: () => slotOf.keys(),
    add,
    tick,
    sweep,
    pushOut,
    clear,
    remove(id) {
      const i = slotOf.get(id);
      dropTree(i);
      movers.delete(i);
      flags[i] = 0;
      slotOf.delete(id);
      ids[i] = objectIds[i] = shapeData[i] = null;
      free.push(i);
    },
    place(id, position, rotation, teleport) {
      const i = slotOf.get(id);
      const at3 = i * 3;
      const at4 = i * 4;
      const jump = teleport ?? !typeOf(i);
      if (!jump && !(flags[i] & PLACED)) keepPose(i);
      write(pos, at3, position, 3);
      if (rotation) write(quat, at4, rotation, 4);
      if (jump) keepPose(i);
      flags[i] = jump ? flags[i] & ~PLACED : flags[i] | PLACED;
      updateDerived(i);
      dropTree(i);
    },
    setVelocity(id, linear, angular) {
      const at3 = slotOf.get(id) * 3;
      if (linear) write(linVel, at3, linear, 3);
      if (angular) write(angVel, at3, angular, 3);
    },
    transform(id, alpha, out) {
      const i = slotOf.get(id);
      return i === undefined ? null : blendPose(prevPos, i * 3, pos, i * 3, prevQuat, i * 4, quat, i * 4, alpha, out);
    },
    state(id) {
      const i = slotOf.get(id);
      return i === undefined ? null : describe(i);
    },
    each(callback) {
      for (let i = 0; i < slotCount; i++) if (isActive(i)) callback(ids[i], objectIds[i]);
    },
    overlap(volume, accepts) {
      const { pos: center, halfExtents: half } = volume;
      if (half) boxReach(volume.axes, 0, half[0], half[1], half[2], VEC_A);
      else VEC_A.fill(volume.radius);
      const reach = [...VEC_A];
      const close = near(
        inBox(
          center[0] - reach[0],
          center[1] - reach[1],
          center[2] - reach[2],
          center[0] + reach[0],
          center[1] + reach[1],
          center[2] + reach[2],
        ),
      );
      return close
        .filter(
          (i) =>
            accepts(layers[i * 2], TYPE_NAMES[typeOf(i)], ids[i]) &&
            (half ? boxHitsBody(i, center, volume.axes, half, reach) : sphereHitsBody(i, center, volume.radius)),
        )
        .map((i) => ids[i]);
    },
    save() {
      const bodies = [];
      for (let i = 0; i < slotCount; i++)
        if (isActive(i))
          bodies.push({
            ...describe(i),
            shape: describeShape(i),
            prevPos: read(prevPos, i * 3, 3),
            prevQuat: read(prevQuat, i * 4, 4),
            placed: (flags[i] & PLACED) !== 0,
          });
      return { bodies };
    },
    load(snapshot) {
      // Read it all before touching the world, so a bad snapshot leaves the world as it was.
      const list = snapshot.bodies.map(({ prevPos, prevQuat, placed, ...body }) => {
        if (body.shape.isAnalytic) {
          const i = slotOf.get(body.id);
          const field = i === undefined ? null : shapeData[i];
          if (!field?.heightAt)
            throw new Error(`restore(): add body "${body.id}" with its heightAt function first. A snapshot cannot hold a function.`);
          body.shape = { type: 'heightfield', heightfield: { _field: field } };
        }
        return { ...readBody(body, body.id, false), quat: body.quat, prevPos, prevQuat, placed };
      });
      clear();
      for (const body of list) add(body);
    },
    api: {
      get bodyCount() {
        return slotOf.size;
      },
      get soa() {
        return { flags, pos, prevPos, quat, prevQuat, linVel, angVel, aabb };
      },
    },
  });
}
