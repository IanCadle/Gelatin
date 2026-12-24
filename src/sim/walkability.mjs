// Deterministic zero-GPU 3D behavioral walkability playtester:
// steps `createCharacterController` + `createFixedLoop` over full 3D `TrimeshBVH` + `createSpatialWorld` geometry.

import { entryTransform } from '../core/index.mjs';
import { buildTrimeshBVH, closestPoint } from './bvh.mjs';
import { createCharacterController } from './character.mjs';
import { checkNumber, checkVector, idSet } from './checks.mjs';
import { createFixedLoop } from './loop.mjs';
import { abs, cos, hypot, max, min } from './math.mjs';
import { createSpatialWorld } from './spatial-world.mjs';

/** Bake a scene object's full affine world transform (including non-uniform/mirrored scale) into world positions. */
function transformPositionsToWorld(positions, matrix) {
  const n = positions.length;
  const out = new Float32Array(n);
  const m0 = matrix[0], m1 = matrix[1], m2 = matrix[2];
  const m4 = matrix[4], m5 = matrix[5], m6 = matrix[6];
  const m8 = matrix[8], m9 = matrix[9], m10 = matrix[10];
  const m12 = matrix[12], m13 = matrix[13], m14 = matrix[14];
  for (let i = 0; i < n; i += 3) {
    const x = positions[i], y = positions[i + 1], z = positions[i + 2];
    out[i]     = m0 * x + m4 * y + m8  * z + m12;
    out[i + 1] = m1 * x + m5 * y + m9  * z + m13;
    out[i + 2] = m2 * x + m6 * y + m10 * z + m14;
  }
  return out;
}

/** Build a SpatialWorld of full 3D TrimeshBVH colliders from a GelatinScene, returning `{ world, bvhById }`. */
function buildWalkabilityWorldFromScene(scene, fixedDt, ignored) {
  const world = createSpatialWorld({ fixedDt, maxSubSteps: 4 });
  const bvhById = new Map();
  const objects = scene.objects ?? [];
  for (let i = 0; i < objects.length; i++) {
    const entry = objects[i];
    if (!entry || entry.visible === false || entry.collidable === false) continue;
    const id = String(entry.id ?? entry.name ?? `obj_${i}`);
    if (ignored?.has(id)) continue;
    const mesh = entry.mesh;
    if (!mesh?.positions?.length) continue;
    const idxLen = mesh.indices ? mesh.indices.length : mesh.positions.length / 3;
    if (idxLen < 3) continue;
    const tf = entryTransform(entry, `verifyWalkability("${id}")`);
    const worldPos = transformPositionsToWorld(mesh.positions, tf.matrix);
    const bvh = buildTrimeshBVH(worldPos, mesh.indices ?? null);
    if (!bvh.triCount) continue;
    let bodyId = id;
    if (world.hasBody(bodyId)) {
      let k = 2;
      while (world.hasBody(`${id}_${k}`)) k++;
      bodyId = `${id}_${k}`;
    }
    world.addBody({ id: bodyId, objectId: id, type: 'static', shape: 'trimesh', mesh: bvh });
    bvhById.set(bodyId, bvh);
  }
  return { world, bvhById };
}

/**
 * Deterministic zero-GPU 3D walkability check stepping `createCharacterController` + `createFixedLoop`
 * over full 3D `TrimeshBVH` + `SpatialWorld` geometry.
 *
 * Accepts either a `SpatialWorld`/`PhysicsWorld` or a `GelatinScene`.
 * Returns `{ ok, reached, elapsedSeconds, stuckAt, blockingObjectIds, maxPenetration, pathSamples, remediations, distanceRemaining, waypointsReached, totalWaypoints, steppedUpCount }`.
 */
export function verifyWalkability(worldOrScene, opts = {}) {
  if (!worldOrScene || typeof worldOrScene !== 'object') {
    throw new TypeError('verifyWalkability(): expected a SpatialWorld, PhysicsWorld, or GelatinScene.');
  }
  const who = 'verifyWalkability()';
  const fixedDt = opts.fixedDt != null ? checkNumber(opts.fixedDt, who, 'fixedDt', 1e-4) : 1 / 60;
  const maxSeconds = opts.maxSeconds != null ? checkNumber(opts.maxSeconds, who, 'maxSeconds', 0.05) : 30;
  const speed = opts.speed != null ? checkNumber(opts.speed, who, 'speed', 0.05) : 3.0;
  const cap = opts.capsule ?? {};
  const radius = cap.radius != null ? checkNumber(cap.radius, who, 'capsule.radius', 0.05) : 0.35;
  const height = cap.height != null ? checkNumber(cap.height, who, 'capsule.height', radius * 2 + 0.02) : 1.8;
  const stepHeight = cap.stepHeight != null ? checkNumber(cap.stepHeight, who, 'capsule.stepHeight', 0) : 0.42;
  const maxSlopeDeg = cap.maxSlopeDeg != null ? checkNumber(cap.maxSlopeDeg, who, 'capsule.maxSlopeDeg', 1) : 46;
  const goalTolerance = opts.goalTolerance != null ? checkNumber(opts.goalTolerance, who, 'goalTolerance', 0.01) : max(0.35, radius * 1.25);
  const ignored = idSet(opts.ignore);

  // Build normalized waypoint list: [start, ...intermediate, goal].
  const rawPoints = [];
  if (opts.from != null) rawPoints.push(checkVector(opts.from, who, 'from'));
  if (Array.isArray(opts.waypoints)) {
    for (let i = 0; i < opts.waypoints.length; i++) {
      const wp = checkVector(opts.waypoints[i], who, `waypoints[${i}]`);
      if (!rawPoints.length || hypot(wp[0] - rawPoints[rawPoints.length - 1][0], wp[1] - rawPoints[rawPoints.length - 1][1], wp[2] - rawPoints[rawPoints.length - 1][2]) > 1e-4) {
        rawPoints.push(wp);
      }
    }
  }
  if (opts.to != null) {
    const end = checkVector(opts.to, who, 'to');
    if (!rawPoints.length || hypot(end[0] - rawPoints[rawPoints.length - 1][0], end[1] - rawPoints[rawPoints.length - 1][1], end[2] - rawPoints[rawPoints.length - 1][2]) > 1e-4) {
      rawPoints.push(end);
    }
  }
  if (rawPoints.length < 2) {
    throw new RangeError(`${who}: provide at least { from, to } or 2 waypoints.`);
  }

  const isWorld = typeof worldOrScene._sweep === 'function' && typeof worldOrScene.raycast === 'function';
  let world = worldOrScene;
  let bvhById = null;
  let ownedWorld = false;
  if (!isWorld) {
    if (!Array.isArray(worldOrScene.objects)) {
      throw new TypeError(`${who}: expected a SpatialWorld, PhysicsWorld, or GelatinScene with objects[].`);
    }
    const built = buildWalkabilityWorldFromScene(worldOrScene, fixedDt, ignored);
    world = built.world;
    bvhById = built.bvhById;
    ownedWorld = true;
  }

  const start = rawPoints[0];
  const targets = rawPoints.slice(1);
  // Avoid registering throwaway walkability probe controllers on a caller-supplied world.
  const probeWorld = ownedWorld
    ? world
    : Object.create(world, {
        _addController: { value: () => 0, enumerable: false, configurable: true },
      });
  const controller = createCharacterController(probeWorld, {
    pos: [start[0], start[1], start[2]],
    radius,
    height,
    stepHeight,
    maxSlopeDeg,
    ...(cap.crouchHeight != null ? { crouchHeight: cap.crouchHeight } : {}),
    ...(cap.gravity != null ? { gravity: cap.gravity } : {}),
    ...(cap.jumpSpeed != null ? { jumpSpeed: cap.jumpSpeed } : {}),
    ignore: ignored,
  });

  const loop = createFixedLoop({ fixedDt, maxSubSteps: 1 });
  const maxTicks = Math.ceil(maxSeconds / fixedDt);
  const stuckWindowTicks = Math.max(20, Math.round(0.75 / fixedDt));
  // Stuck is less than a tenth of the wished travel in that window: slopes and grazed walls slow a walker, but not that much.
  const stuckDistance = min(0.04, speed * stuckWindowTicks * fixedDt * 0.1);
  const sampleIntervalTicks = Math.max(1, Math.round(0.15 / fixedDt));

  const pathSamples = [[start[0], start[1], start[2]]];
  let recentHits = new Set();
  const trail = []; // where the walker was in the last 0.1 s; single ticks say little, a wedged walker jitters
  const trailTicks = Math.max(1, Math.round(0.1 * max(1, 1 / speed) / fixedDt));
  let targetIdx = 0;
  let reached = false;
  let stuckAt = null;
  let steppedUpCount = 0;
  let maxPenetration = 0;
  let elapsedTicks = 0;

  let anchorPos = [...controller.position];
  let anchorTick = 0;

  // Measure penetration against known trimesh BVHs (if constructed from scene).
  const measurePenetration = (pos, hitIds) => {
    if (!bvhById || !hitIds.length) return;
    const capBottomY = pos[1] + radius;
    const capMidY = pos[1] + height * 0.5;
    const capTopY = pos[1] + height - radius;
    for (let i = 0; i < hitIds.length; i++) {
      const bvh = bvhById.get(hitIds[i]);
      if (!bvh) continue;
      for (const py of [capBottomY, capMidY, capTopY]) {
        const cp = closestPoint(bvh, [pos[0], py, pos[2]]);
        if (cp && cp.distance < radius) {
          const pen = radius - cp.distance;
          if (pen > maxPenetration) maxPenetration = pen;
        }
      }
    }
  };

  // Initial brief ground-settle if character starts slightly above the floor (up to 0.35 s).
  for (let s = 0; s < Math.ceil(0.35 / fixedDt) && !controller.grounded; s++) {
    const res = controller.move([0, 0, 0], fixedDt);
    if (res.hitBodies.length) measurePenetration(res.position, res.hitBodies);
  }
  anchorPos = [...controller.position];

  for (let tick = 0; tick < maxTicks; tick++) {
    const goal = targets[targetIdx];
    const pos = controller.position;
    const dx = goal[0] - pos[0];
    const dy = goal[1] - pos[1];
    const dz = goal[2] - pos[2];
    const horizDist = hypot(dx, dz);

    if (horizDist <= goalTolerance && abs(dy) <= max(height, 1.5)) {
      targetIdx++;
      if (targetIdx >= targets.length) {
        reached = true;
        pathSamples.push([...pos]);
        break;
      }
      anchorPos = [...pos];
      anchorTick = tick;
      recentHits.clear();
      trail.length = 0;
      continue;
    }

    const inv = horizDist > 1e-6 ? 1 / horizDist : 0;
    const stepSpeed = minSpeed(speed, horizDist / fixedDt);
    const wishX = dx * inv * stepSpeed;
    const wishZ = dz * inv * stepSpeed;

    let stepRes = null;
    loop.step(fixedDt, (dt) => {
      if (ownedWorld) world.step(dt);
      stepRes = controller.move([wishX, 0, wishZ], dt);
    });
    elapsedTicks++;
    if (trail.push(horizDist) > trailTicks) trail.shift();

    if (stepRes) {
      if (stepRes.steppedUp) steppedUpCount++;
      for (let h = 0; h < stepRes.hitBodies.length; h++) recentHits.add(stepRes.hitBodies[h]);
      if (stepRes.hitBodies.length) measurePenetration(stepRes.position, stepRes.hitBodies);

      if (elapsedTicks % sampleIntervalTicks === 0) {
        const last = pathSamples[pathSamples.length - 1];
        if (hypot(stepRes.position[0] - last[0], stepRes.position[1] - last[1], stepRes.position[2] - last[2]) > 0.05) {
          pathSamples.push([...stepRes.position]);
        }
      }

      // Check stall window.
      if (tick - anchorTick >= stuckWindowTicks) {
        const moved = hypot(stepRes.position[0] - anchorPos[0], stepRes.position[2] - anchorPos[2]);
        if (moved < stuckDistance) {
          stuckAt = [...stepRes.position];
          pathSamples.push([...stepRes.position]);
          break;
        }
        anchorPos = [...stepRes.position];
        anchorTick = tick;
        recentHits = new Set(stepRes.hitBodies);
      }
    }
  }

  const finalPos = controller.position;
  const finalGoal = targets[Math.min(targetIdx, targets.length - 1)];
  const distanceRemaining = reached ? 0 : hypot(finalGoal[0] - finalPos[0], finalGoal[2] - finalPos[2]);
  const elapsedSeconds = Number((elapsedTicks * fixedDt).toFixed(4));

  const blockingSet = new Set();
  const remediations = [];

  if (!reached) {
    // Out of time while still under way: the floor, a ramp or something further ahead does not block it, only a wall it touches.
    const pressed = trail.length > 0 && trail[0] - distanceRemaining < speed * trail.length * fixedDt * 0.1;
    const timedOut = !stuckAt && !pressed;
    stuckAt ??= [...finalPos];
    const goal = targets[Math.min(targetIdx, targets.length - 1)];
    const hdx = goal[0] - stuckAt[0];
    const hdz = goal[2] - stuckAt[2];
    const hLen = hypot(hdx, hdz);
    const dirX = hLen > 1e-6 ? hdx / hLen : 1;
    const dirZ = hLen > 1e-6 ? hdz / hLen : 0;
    const qOpts = ignored ? { ignore: ignored } : undefined;

    // Probe directly ahead at low (shin/step), mid (waist), and high (head) heights to identify exact blockers.
    const probeHeights = [
      ['low', min(stepHeight * 0.5, radius)],
      ['step', stepHeight + 0.08],
      ['waist', height * 0.5],
      ['head', height - 0.12],
    ];
    let headHit = null;
    let stepHit = null;
    let midHit = null;
    for (const [label, hOff] of probeHeights) {
      const rHit = world.raycast([stuckAt[0], stuckAt[1] + hOff, stuckAt[2]], [dirX, 0, dirZ], radius + 1.0, qOpts);
      if (rHit.hit && rHit.bodyId != null && (!timedOut || (recentHits.has(rHit.bodyId) && rHit.normal[1] < cos((maxSlopeDeg * Math.PI) / 180)))) {
        blockingSet.add(rHit.bodyId);
        if (label === 'head') headHit = rHit;
        if (label === 'step') stepHit = rHit;
        if (label === 'waist') midHit = rHit;
      }
    }
    // Check overhead ceiling clearance.
    const ceilHit = world.raycast([stuckAt[0] + dirX * radius, stuckAt[1] + radius, stuckAt[2] + dirZ * radius], [0, 1, 0], height + 0.2, qOpts);
    if (ceilHit.hit && ceilHit.bodyId != null && ceilHit.distance + radius < height + 0.05) {
      blockingSet.add(ceilHit.bodyId);
      remediations.push(
        `Increase vertical clearance around [${stuckAt.map((n) => n.toFixed(2)).join(', ')}]: "${ceilHit.bodyId}" leaves ${(ceilHit.distance + radius).toFixed(2)}m < capsule height ${height.toFixed(2)}m.`,
      );
    }
    // Check lateral doorway / corridor width perpendicular to heading.
    const perpX = -dirZ, perpZ = dirX;
    const leftRay = world.raycast([stuckAt[0] + dirX * (radius * 0.5), stuckAt[1] + height * 0.5, stuckAt[2] + dirZ * (radius * 0.5)], [perpX, 0, perpZ], radius * 3, qOpts);
    const rightRay = world.raycast([stuckAt[0] + dirX * (radius * 0.5), stuckAt[1] + height * 0.5, stuckAt[2] + dirZ * (radius * 0.5)], [-perpX, 0, -perpZ], radius * 3, qOpts);
    if (leftRay.hit && rightRay.hit && leftRay.distance + rightRay.distance < radius * 2 + 0.12) {
      if (leftRay.bodyId != null) blockingSet.add(leftRay.bodyId);
      if (rightRay.bodyId != null) blockingSet.add(rightRay.bodyId);
      remediations.push(
        `Widen passage between "${leftRay.bodyId}" and "${rightRay.bodyId}" (measured ${(leftRay.distance + rightRay.distance).toFixed(2)}m < required ${(radius * 2 + 0.12).toFixed(2)}m).`,
      );
    }
    // Include bodies struck during the stall if no direct ray hit caught them (e.g. grazed edge / steep floor).
    if (!timedOut && blockingSet.size === 0) {
      for (const id of recentHits) {
        const st = world.getBodyState(id);
        if (!st || st.id !== 'floor') blockingSet.add(id);
      }
      if (blockingSet.size === 0) for (const id of recentHits) blockingSet.add(id);
    }
    if (controller.onSlope && !controller.grounded) {
      remediations.push(`Reduce slope grade near [${stuckAt.map((n) => n.toFixed(2)).join(', ')}] below maxSlopeDeg (${maxSlopeDeg} deg).`);
    }
    if (stepHit && !headHit && !midHit) {
      remediations.push(`Lower obstacle "${stepHit.bodyId}" below stepHeight (${stepHeight.toFixed(2)}m) or add a ramp/intermediate step.`);
    }
    if (remediations.length === 0) {
      const list = [...blockingSet];
      remediations.push(
        list.length
          ? `Clear or reposition blocking obstacle(s) [${list.join(', ')}] near [${stuckAt.map((n) => n.toFixed(2)).join(', ')}].`
          : `Path did not reach destination within ${maxSeconds}s (stopped at [${stuckAt.map((n) => n.toFixed(2)).join(', ')}], ${distanceRemaining.toFixed(2)}m remaining).`,
      );
    }
  }

  if (ownedWorld) world.dispose();

  const blockingObjectIds = [...blockingSet].sort();
  return {
    ok: reached,
    reached,
    elapsedSeconds,
    stuckAt,
    blockingObjectIds,
    maxPenetration: Number(maxPenetration.toFixed(5)),
    pathSamples,
    remediations,
    distanceRemaining: Number(distanceRemaining.toFixed(4)),
    waypointsReached: targetIdx,
    totalWaypoints: targets.length,
    steppedUpCount,
  };
}

const minSpeed = (a, b) => (a < b ? a : b);
