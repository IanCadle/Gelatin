// Jolt CharacterVirtual-style swept-capsule character controller:
// simultaneous multi-plane contact solver (SolveConstraints), iterative WalkStairs (handles 5-15 cm clutter),
// StickToFloor, moving-platform carry + velocity inheritance, dynamic crouch height, and mutable ignore/mask.

import { ALL_LAYERS } from './bodies.mjs';
import { checkBits, checkKeys, checkNumber, checkVector, idOf, idSet } from './checks.mjs';
import { ORIGIN, TURN_A, abs, cos, hypot, max, min, quatToAxes, toLocal, toWorld, write } from './math.mjs';
import { checkSnapshot, stamp } from './snapshot.mjs';

const NUMBER_OPTIONS = [
  'radius',
  'height',
  'crouchHeight',
  'maxSlopeDeg',
  'stepHeight',
  'gravity',
  'jumpSpeed',
  'coyoteTime',
  'skinWidth',
  'snapDistance',
];

const MAX_CONSTRAINT_PLANES = 16;
const NEAR_GROUND = 0.006; // metres; feet this close above where they would rest stand already (about one tick of falling)

/**
 * Simultaneous multi-plane constraint solver (Jolt `CharacterVirtual::SolveConstraints` style).
 * Projects displacement `disp` against all active contact planes simultaneously, resolving 2-plane
 * creases and locking cleanly in 3-plane convex corners without oscillation or wall climbing.
 */
function solveConstraints(disp, planes, planeCount, origX, origY, origZ) {
  if (planeCount <= 0) return;
  let vx = disp[0], vy = disp[1], vz = disp[2];

  // Iterative projection over all active contact planes.
  for (let pass = 0; pass < 8; pass++) {
    let adjusted = false;
    for (let i = 0; i < planeCount; i++) {
      const a = i * 3;
      const nx = planes[a], ny = planes[a + 1], nz = planes[a + 2];
      const into = vx * nx + vy * ny + vz * nz;
      if (into >= -1e-6) continue;
      adjusted = true;
      vx -= nx * into;
      vy -= ny * into;
      vz -= nz * into;

      // Check if projecting onto plane i pushed into any earlier plane j -> resolve exact 2-plane crease.
      for (let j = 0; j < i; j++) {
        const b = j * 3;
        const jx = planes[b], jy = planes[b + 1], jz = planes[b + 2];
        if (vx * jx + vy * jy + vz * jz < -1e-5) {
          const cx = jy * nz - jz * ny;
          const cy = jz * nx - jx * nz;
          const cz = jx * ny - jy * nx;
          const cSq = cx * cx + cy * cy + cz * cz;
          if (cSq > 1e-8) {
            const along = (origX * cx + origY * cy + origZ * cz) / cSq;
            vx = cx * along;
            vy = cy * along;
            vz = cz * along;
          } else {
            vx = vy = vz = 0;
          }
          // Verify no 3rd plane opposes the crease (3-plane corner -> lock cleanly to 0).
          for (let k = 0; k < planeCount; k++) {
            if (k === i || k === j) continue;
            const c = k * 3;
            if (vx * planes[c] + vy * planes[c + 1] + vz * planes[c + 2] < -1e-5) {
              disp[0] = disp[1] = disp[2] = 0;
              return;
            }
          }
          break;
        }
      }
    }
    if (!adjusted) break;
  }

  // Never reverse relative to original desired displacement.
  if (vx * origX + vy * origY + vz * origZ <= 1e-9) {
    disp[0] = disp[1] = disp[2] = 0;
  } else {
    disp[0] = vx;
    disp[1] = vy;
    disp[2] = vz;
  }
}

export function createCharacterController(world, options = {}) {
  if (!world?._sweep) throw new Error('createCharacterController() requires a SpatialWorld or Rapier PhysicsWorld.');
  const who = 'createCharacterController()';
  checkKeys(options, ['id', 'pos', 'ignore', 'syncBody', 'mask', ...NUMBER_OPTIONS], who);
  for (const name of NUMBER_OPTIONS) if (options[name] != null) checkNumber(options[name], who, name, name === 'gravity' ? -Infinity : 0);
  const {
    radius: givenRadius = 0.35,
    height: givenHeight = 1.8,
    maxSlopeDeg = 46,
    stepHeight = 0.42,
    gravity = -22,
    jumpSpeed = 7.8,
    coyoteTime = 0.12,
    skinWidth = 0.005,
  } = options;
  const radius = max(0.05, givenRadius);
  const standingHeight = max(radius * 2 + 0.01, givenHeight);
  const crouchHeight = max(radius * 2 + 0.01, min(standingHeight, options.crouchHeight ?? standingHeight * 0.55));
  let height = standingHeight;
  let length = max(0, height - 2 * radius);
  let crouching = false;
  const minGroundY = cos((maxSlopeDeg * Math.PI) / 180);
  /** How far straight above ground the feet rest: `skinWidth` from its surface, which is more on a slope. */
  const restGap = (normalY) => skinWidth / max(normalY, 0.1);
  const maxRestGap = restGap(minGroundY);
  const snapDistance = options.snapDistance ?? max(stepHeight, 0.35);
  let mask = checkBits(options.mask ?? ALL_LAYERS, who, 'mask');
  const fixedDt = world.fixedDt;
  const syncId = options.syncBody == null ? null : idOf(options.syncBody);
  const ignored = idSet(options.ignore) ?? new Set();
  if (syncId !== null) ignored.add(syncId);
  const feet = new Float64Array(checkVector(options.pos ?? ORIGIN, who, 'pos'));
  const velocity = new Float32Array(3);
  const groundNormal = new Float32Array([0, 1, 0]);
  const left = new Float32Array(3); // the part of this move still to do
  const planeBuf = new Float64Array(MAX_CONSTRAINT_PLANES * 3);
  let grounded = false;
  let onSlope = false;
  let coyoteTimer = 0;
  let pushX = 0; // what is left of setVelocity() / platform launch, on top of wished velocity
  let pushZ = 0;
  let lastPlatVx = 0;
  let lastPlatVy = 0;
  let lastPlatVz = 0;
  let groundId = null;
  let groundWas = null; // where the ground body was after the last move
  const movedTo = new Float64Array(feet); // where the last move ended
  let stood = false; // stood before a small correction: the next move still holds on to the ground

  // A hit, here and in the worlds: [distance, body id, direction away from it (3), point (3)].
  const sweep = (mx, my, mz, hits, fx = feet[0], fy = feet[1], fz = feet[2], useLength = length) => {
    const distance = hypot(mx, my, mz);
    const hit =
      distance < 1e-7
        ? null
        : world._sweep(fx, fy + radius, fz, useLength, radius, mx / distance, my / distance, mz / distance, distance, mask, ignored);
    if (hit?.[1] != null) hits?.add(hit[1]);
    return hit;
  };

  const shift = (x, y, z, share = 1) => {
    feet[0] += x * share;
    feet[1] += y * share;
    feet[2] += z * share;
  };

  const pushOut = (hit) => shift(hit[2], hit[3], hit[4], skinWidth - hit[0] + 1e-4);
  const groundAt = () => (groundId === null ? null : world.getBodyTransform(groundId));

  const leaveGround = () => {
    grounded = onSlope = false;
    groundId = groundWas = null;
  };

  /** `holds` is false on ground too steep to stand on. */
  const standOn = (nx, ny, nz, holds = true, body = groundId) => {
    grounded = holds;
    onSlope = ny < 0.999;
    groundNormal[0] = nx;
    groundNormal[1] = ny;
    groundNormal[2] = nz;
    groundId = holds ? (body ?? null) : null;
  };

  const standOnHit = (hit, holds = true) => standOn(hit[2], hit[3], hit[4], holds, holds ? hit[1] : null);

  const groundRightUnder = (place) => {
    const hit = sweep(0, -(NEAR_GROUND + maxRestGap), 0, null, ...place);
    // At distance 0 the capsule is inside something, and the direction of the hit says nothing.
    return hit?.[0] > 1e-6 && hit[3] >= minGroundY && hit[0] - restGap(hit[3]) <= NEAR_GROUND ? hit : null;
  };

  /**
   * Stand on what is right under the feet of a character that was put here, without moving it. `groundWas` stays null: where that
   * ground was before is unknown, so the next move() is not carried and takes over no speed.
   */
  const findGround = () => {
    const place = [...feet];
    let ground = groundRightUnder(place);
    if (!ground) {
      world._pushOut(place, radius, length, mask, ignored, null, skinWidth + 1e-4); // out of what it is inside, as every move starts
      ground = groundRightUnder(place);
    }
    if (ground) standOnHit(ground);
  };

  /** Take out the part of `vector` that goes into a surface. */
  const removeInto = (vector, nx, ny, nz) => {
    const into = vector[0] * nx + vector[1] * ny + vector[2] * nz;
    if (into < 0) {
      vector[0] -= nx * into;
      vector[1] -= ny * into;
      vector[2] -= nz * into;
    }
  };

  const addPlane = (count, nx, ny, nz) => {
    if (count >= MAX_CONSTRAINT_PLANES) return count;
    // Skip near-duplicate planes to keep solver tight.
    for (let i = 0; i < count; i++) {
      const a = i * 3;
      if (planeBuf[a] * nx + planeBuf[a + 1] * ny + planeBuf[a + 2] * nz > 0.9995) return count;
    }
    const at = count * 3;
    planeBuf[at] = nx;
    planeBuf[at + 1] = ny;
    planeBuf[at + 2] = nz;
    return count + 1;
  };

  /** Change capsule height dynamically with upward ceiling clearance verification when standing up. */
  function setHeight(nextHeight) {
    const target = max(radius * 2 + 0.01, checkNumber(nextHeight, 'setHeight()', 'height', 0));
    const delta = target - height;
    if (delta > 1e-4) {
      // Verify headroom above the current capsule top before expanding.
      const up = sweep(0, delta + skinWidth, 0, null);
      if (up && up[0] - skinWidth < delta - 1e-4) return false;
    }
    height = target;
    length = max(0, height - 2 * radius);
    crouching = height < standingHeight - 1e-3;
    return true;
  }

  function setCrouch(active) {
    return setHeight(active ? crouchHeight : standingHeight);
  }

  function setMask(nextMask) {
    mask = checkBits(nextMask, 'setMask()', 'mask');
  }

  function setIgnore(ids) {
    ignored.clear();
    const next = idSet(ids);
    if (next) for (const id of next) ignored.add(id);
    if (syncId !== null) ignored.add(syncId);
  }

  function addIgnore(id) {
    ignored.add(idOf(id));
  }

  function removeIgnore(id) {
    const key = idOf(id);
    if (key !== syncId) ignored.delete(key);
  }

  const status = () => ({ position: [...feet], velocity: [...velocity], grounded, onSlope, groundNormal: [...groundNormal] });
  const result = (steppedUp = false, hitBodies = []) => ({ ...status(), steppedUp, hitBodies });

  /**
   * Iterative Jolt-style `WalkStairs`:
   * 1. Step Up by `stepHeight` (respecting ceilings).
   * 2. Step Forward with upper-wall horizontal slide (so clutter adjacent to a wall never traps the capsule).
   * 3. Step Down onto the landing surface, validating slope (including multi-point lip probe for narrow 5-15 cm clutter).
   * 4. Advance strictly by physical displacement (no horizontal teleporting).
   */
  function walkStairs(dx, dz, minClear, hits) {
    const forward = hypot(dx, dz);
    if (stepHeight <= 1e-4 || forward <= 1e-6) return false;
    const fromX = feet[0];
    const fromY = feet[1];
    const fromZ = feet[2];

    // Step 1: Lift up within stepHeight + ceiling clearance.
    const up = sweep(0, stepHeight + skinWidth, 0);
    const lift = up ? max(0, up[0] - skinWidth) : stepHeight;
    if (lift <= 0.015) return false;
    const liftY = fromY + lift;

    const dirX = dx / forward;
    const dirZ = dz / forward;
    // Probe far enough ahead to inspect beyond rounded capsule edges / narrow 5-15 cm clutter lips.
    const probeDist = max(forward, min(radius * 0.55, 0.16));

    // Step 2: Sweep forward at elevated height, allowing one horizontal slide if an upper wall sits behind clutter.
    let probeX = fromX;
    let probeZ = fromZ;
    let remX = dirX * probeDist;
    let remZ = dirZ * probeDist;
    for (let s = 0; s < 2; s++) {
      const remLen = hypot(remX, remZ);
      if (remLen <= 1e-5) break;
      const ahead = sweep(remX + (remX / remLen) * skinWidth, 0, remZ + (remZ / remLen) * skinWidth, null, probeX, liftY, probeZ);
      if (!ahead) {
        probeX += remX;
        probeZ += remZ;
        break;
      }
      const clear = max(0, ahead[0] - skinWidth);
      const frac = min(1, clear / remLen);
      probeX += remX * frac;
      probeZ += remZ * frac;
      remX *= 1 - frac;
      remZ *= 1 - frac;
      // Slide remaining elevated step horizontally along upper wall normal.
      const flatLen = hypot(ahead[2], ahead[4]);
      if (flatLen > 1e-4) {
        const wnx = ahead[2] / flatLen;
        const wnz = ahead[4] / flatLen;
        const into = remX * wnx + remZ * wnz;
        if (into < 0) {
          remX -= wnx * into;
          remZ -= wnz * into;
        }
      } else {
        break;
      }
    }

    const totalDispX = probeX - fromX;
    const totalDispZ = probeZ - fromZ;
    const totalDist = hypot(totalDispX, totalDispZ);
    const forwardProg = totalDispX * dirX + totalDispZ * dirZ;
    if (forwardProg <= minClear + 1e-4 || totalDist < 1e-4) return false;

    // Step 3: Sweep down at the probed position to verify this is a valid step/clutter landing (not a steep wall).
    const downProbe = sweep(0, -(lift + skinWidth + 0.04), 0, null, probeX, liftY, probeZ);
    if (!downProbe) return false;
    const probeLandY = liftY - max(0, downProbe[0] - skinWidth);
    const probeClimb = probeLandY - fromY;
    if (probeClimb < -0.03 || probeClimb > stepHeight + 0.015) return false;

    let nx = downProbe[2];
    let ny = downProbe[3];
    let nz = downProbe[4];
    let ok = ny >= minGroundY;
    // Narrow clutter edges and stair nosings can tilt the capsule contact normal; verify flat walkable support at/past the lip.
    if (!ok && ny > 0.05) {
      const stepDirX = totalDispX / totalDist;
      const stepDirZ = totalDispZ / totalDist;
      const probeOffsets = [0, radius * 0.5, radius + 0.02, -radius * 0.25];
      for (let p = 0; p < probeOffsets.length; p++) {
        const off = probeOffsets[p];
        const lip = world.raycast(
          [probeX + stepDirX * off, liftY + 0.02, probeZ + stepDirZ * off],
          [0, -1, 0],
          lift + 0.06,
          { mask, ignore: ignored },
        );
        if (lip.hit && lip.normal[1] >= minGroundY && lip.point[1] - fromY <= stepHeight + 0.015) {
          ok = true;
          [nx, ny, nz] = lip.normal;
          break;
        }
      }
    }
    if (!ok) return false;

    // Step 4: Advance strictly by physical speed distance `min(forward, totalDist)` and settle vertically from liftY.
    const advShare = min(1, forward / totalDist);
    const destX = fromX + totalDispX * advShare;
    const destZ = fromZ + totalDispZ * advShare;
    let landY = probeLandY;
    let landBody = downProbe[1];
    if (advShare < 0.999) {
      const destDown = sweep(0, -(lift + skinWidth + 0.04), 0, null, destX, liftY, destZ);
      if (destDown) {
        const destY = liftY - max(0, destDown[0] - skinWidth);
        if (destY - fromY <= stepHeight + 0.015 && destY - fromY >= -0.03) {
          landY = destY;
          landBody = destDown[1];
          if (destDown[3] >= minGroundY) {
            nx = destDown[2]; ny = destDown[3]; nz = destDown[4];
          }
        }
      }
    }
    if (landBody != null) hits.add(landBody);
    feet[0] = destX;
    feet[1] = landY;
    feet[2] = destZ;
    standOn(nx, ny, nz, true, landBody);
    return true;
  }

  function move(wish, dt = fixedDt, moveOptions = {}) {
    checkVector(wish ?? ORIGIN, 'move()', 'the wished velocity');
    if (!(checkNumber(dt, 'move()', 'dt') > 0)) return result();
    if (moveOptions?.crouch !== undefined) setCrouch(!!moveOptions.crouch);
    const hits = new Set();
    const pull = checkNumber(moveOptions?.gravity ?? gravity, 'move()', 'gravity');
    // Just created or teleported: without a pull down it does not stand, and with one, what is underfoot may have arrived since.
    if (grounded && groundWas === null && pull >= 0) leaveGround();
    if (!grounded && velocity[1] === 0 && pull < 0) findGround();
    const wasGrounded = grounded || (stood && pull < 0);
    stood = false;
    let steppedUp = false;
    let jumped = false;
    let platVx = 0, platVy = 0, platVz = 0;

    // Moving-platform carry + platform velocity tracking for jump/walk-off velocity inheritance.
    const was = grounded ? groundWas : null;
    const now = was && groundAt();
    let platMoved = false;
    if (now && (was.pos.some((x, k) => x !== now.pos[k]) || was.quat.some((x, k) => x !== now.quat[k]))) {
      platMoved = true;
      const carry = (dx, dy, dz) => {
        const distance = hypot(dx, dy, dz);
        if (distance > 1e-7) {
          const hit = sweep(dx, dy, dz, hits);
          shift(dx, dy, dz, hit ? max(0, hit[0] - skinWidth) / distance : 1);
        }
      };
      const offset = [0, 0, 0];
      quatToAxes(was.quat, 0, TURN_A, 0);
      toLocal(TURN_A, 0, feet[0] - was.pos[0], feet[1] - was.pos[1], feet[2] - was.pos[2], offset);
      quatToAxes(now.quat, 0, TURN_A, 0);
      toWorld(TURN_A, 0, ...offset, offset);
      for (let k = 0; k < 3; k++) offset[k] += now.pos[k] - feet[k];
      platVx = offset[0] / dt;
      platVy = offset[1] / dt;
      platVz = offset[2] / dt;
      lastPlatVx = platVx;
      lastPlatVy = platVy;
      lastPlatVz = platVz;
      if (offset[1] > 0) carry(0, offset[1], 0);
      carry(offset[0], 0, offset[2]);
      if (offset[1] < 0) carry(0, offset[1], 0);
    } else if (grounded) {
      // Allow inheriting the previous tick's carried velocity (e.g. jump triggered before platform's next step)
      // or the body's live linear velocity if driven dynamically.
      const st = was ? world.getBodyState(groundId) : null;
      if (st?.linVel && (st.linVel[0] !== 0 || st.linVel[1] !== 0 || st.linVel[2] !== 0)) {
        platVx = st.linVel[0];
        platVy = st.linVel[1];
        platVz = st.linVel[2];
        lastPlatVx = platVx;
        lastPlatVy = platVy;
        lastPlatVz = platVz;
        platMoved = true;
      } else {
        platVx = lastPlatVx;
        platVy = lastPlatVy;
        platVz = lastPlatVz;
      }
    }

    // Velocity: coyote jump (with moving-platform velocity inheritance), wished velocity, external push, gravity.
    coyoteTimer = grounded ? coyoteTime : max(0, coyoteTimer - dt);
    if (moveOptions?.jump && (grounded || coyoteTimer > 0)) {
      velocity[1] = jumpSpeed + max(0, platVy);
      if (hypot(platVx, platVz) > 1e-4) {
        pushX += platVx;
        pushZ += platVz;
      }
      lastPlatVx = lastPlatVy = lastPlatVz = 0;
      leaveGround();
      coyoteTimer = 0;
      jumped = true;
    }
    if (hypot(pushX, pushZ) > 1e-4) {
      const fade = Math.exp((grounded && !jumped ? -10 : -1.5) * dt);
      pushX *= fade;
      pushZ *= fade;
      if (hypot(pushX, pushZ) < 1e-3) pushX = pushZ = 0;
    }
    velocity[0] = (wish?.[0] || 0) + pushX;
    velocity[2] = (wish?.[2] || 0) + pushZ;
    velocity[1] = pull === 0 ? wish?.[1] || 0 : max(-50, (grounded && !jumped && velocity[1] < 0 ? 0 : velocity[1]) + pull * dt);
    world._pushOut(feet, radius, length, mask, ignored, hits, skinWidth);

    // Horizontal movement with simultaneous multi-plane SolveConstraints + iterative WalkStairs.
    left[0] = velocity[0] * dt;
    left[1] = 0;
    left[2] = velocity[2] * dt;
    const origX = left[0], origY = 0, origZ = left[2];
    let planeCount = 0;
    let stepAttempts = 0;
    for (let turn = 0; turn < 6; turn++) {
      const distance = hypot(left[0], left[1], left[2]);
      if (distance <= 1e-6) break;
      const stretch = (distance + skinWidth) / distance;
      const hit = sweep(left[0] * stretch, left[1] * stretch, left[2] * stretch, hits);
      if (!hit) {
        shift(left[0], left[1], left[2]);
        break;
      }
      const advance = max(0, hit[0] - skinWidth);
      const contactRelY = hit[6] - feet[1];
      // Step candidate: non-walkable contact below stepHeight (or low clutter lip) while walking/grounded.
      if (
        stepAttempts < 2 &&
        hit[3] < minGroundY &&
        contactRelY <= stepHeight + radius + 0.05 &&
        (wasGrounded || grounded || coyoteTimer > 0) &&
        !jumped
      ) {
        stepAttempts++;
        if (walkStairs(left[0], left[2], advance, hits)) {
          steppedUp = true;
          break;
        }
      }
      if (hit[0] > skinWidth) {
        const share = min(1, advance / distance);
        const rest = 1 - share;
        shift(left[0], left[1], left[2], share);
        left[0] *= rest;
        left[1] *= rest;
        left[2] *= rest;
      } else {
        pushOut(hit);
      }
      if (hit[3] >= minGroundY && !jumped) standOnHit(hit);

      // Collect plane constraints (steep non-walkable surfaces also add vertical wall plane so solver won't climb them).
      let planeX = hit[2];
      let planeY = hit[3];
      let planeZ = hit[4];
      const horizSq = planeX * planeX + planeZ * planeZ;
      if (horizSq > 1e-6 && planeY < minGroundY && (wasGrounded || grounded) && !jumped) {
        const flat = hypot(planeX, planeZ);
        planeCount = addPlane(planeCount, planeX / flat, 0, planeZ / flat);
      } else {
        planeCount = addPlane(planeCount, planeX, planeY, planeZ);
      }
      solveConstraints(left, planeBuf, planeCount, origX, origY, origZ);
    }

    // Vertical movement (gravity / jump / ceiling / steep slope slide).
    const dy = velocity[1] * dt;
    if (abs(dy) > 1e-7) {
      const hit = sweep(0, dy >= 0 ? dy + skinWidth : dy - maxRestGap, 0);
      const isGround = dy < 0 && hit?.[3] >= minGroundY;
      // Feet come to rest where the next move finds nothing to push out of. A push out of a slope goes downhill, so one in every
      // move would let a standing character creep down.
      const free = hit ? hit[0] - (isGround ? restGap(hit[3]) : skinWidth) : Infinity;
      if (free > abs(dy)) {
        feet[1] += dy;
        if (!steppedUp) leaveGround();
      } else {
        if (hit[1] != null) hits.add(hit[1]);
        if (free > 0) feet[1] += dy < 0 ? -free : free;
        else if (isGround) shift(hit[2], hit[3], hit[4], -free * hit[3]);
        else pushOut(hit);
        if (dy < 0) standOnHit(hit, isGround);
        if (dy < 0 && !isGround) removeInto(velocity, hit[2], hit[3], hit[4]);
        else velocity[1] = 0;
      }
    }

    // StickToFloor: glue smoothly down slopes, stairs, and clutter drop-offs.
    if (wasGrounded && !grounded && !jumped && velocity[1] <= 0 && snapDistance > 0) {
      const ground = sweep(0, -(snapDistance + skinWidth), 0, hits);
      if (ground && ground[3] >= minGroundY) {
        feet[1] -= ground[0] - restGap(ground[3]);
        standOnHit(ground);
        velocity[1] = 0;
      }
    }

    // Inherit moving-platform horizontal velocity if we walked off an edge into air.
    if (wasGrounded && !grounded && !jumped && hypot(platVx, platVz) > 1e-4) {
      pushX += platVx;
      pushZ += platVz;
      lastPlatVx = lastPlatVy = lastPlatVz = 0;
    }
    if (grounded && !platMoved) {
      lastPlatVx = lastPlatVy = lastPlatVz = 0;
    }

    if (!grounded && !onSlope) {
      groundNormal[0] = 0;
      groundNormal[1] = 1;
      groundNormal[2] = 0;
    }
    if (grounded) coyoteTimer = coyoteTime;
    groundWas = grounded ? groundAt() : null;
    movedTo.set(feet);
    if (syncId !== null) world.setBodyPosition(syncId, [feet[0], feet[1] + height * 0.5, feet[2]]);
    return result(steppedUp, [...hits]);
  }

  const controller = {
    id: options.id == null ? null : idOf(options.id),
    radius,
    get height() {
      return height;
    },
    get standingHeight() {
      return standingHeight;
    },
    get crouchHeight() {
      return crouchHeight;
    },
    get crouching() {
      return crouching;
    },
    get mask() {
      return mask;
    },
    get position() {
      return [...feet];
    },
    get velocity() {
      return [...velocity];
    },
    get grounded() {
      return grounded;
    },
    get onSlope() {
      return onSlope;
    },
    get groundNormal() {
      return [...groundNormal];
    },
    get coyoteTimer() {
      return coyoteTimer;
    },
    move,
    setHeight,
    setCrouch,
    setMask,
    setIgnore,
    addIgnore,
    removeIgnore,
    teleport(position) {
      const [x, y, z] = checkVector(position, 'teleport()', 'position');
      // A correction by a few centimetres, as from a server, must not end a step up that is under way: that needs the coyote time.
      const near = hypot(x - movedTo[0], y - movedTo[1], z - movedTo[2]) < 0.05;
      if (!near) coyoteTimer = 0;
      stood = near && (grounded || stood);
      write(feet, 0, [x, y, z], 3);
      velocity.fill(0);
      pushX = pushZ = 0;
      lastPlatVx = lastPlatVy = lastPlatVz = 0;
      leaveGround();
      write(groundNormal, 0, [0, 1, 0], 3);
      if (gravity < 0) findGround();
    },
    setVelocity(value) {
      write(velocity, 0, checkVector(value, 'setVelocity()', 'velocity'), 3);
      pushX = value[0];
      pushZ = value[2];
      if (value[1] > 0) leaveGround();
    },
    snapshot: () =>
      stamp('character', {
        id: controller.id,
        ...status(),
        coyoteTimer,
        extVel: [pushX, pushZ],
        groundBodyId: groundId,
        groundAt: groundWas,
        height,
        crouching,
        mask,
      }),
    restore(saved) {
      checkSnapshot(saved, 'character');
      feet.set(saved.position);
      movedTo.set(feet);
      stood = false;
      velocity.set(saved.velocity);
      groundNormal.set(saved.groundNormal);
      ({
        grounded,
        onSlope,
        coyoteTimer,
        extVel: [pushX, pushZ],
        groundBodyId: groundId,
        groundAt: groundWas,
      } = saved);
      if (typeof saved.height === 'number' && saved.height > radius * 2) {
        height = saved.height;
        length = max(0, height - 2 * radius);
      }
      if (typeof saved.crouching === 'boolean') crouching = saved.crouching;
      if (typeof saved.mask === 'number') mask = saved.mask >>> 0;
    },
  };

  if (gravity < 0) findGround();
  const index = world._addController(controller);
  if (!controller.id) controller.id = `character_${index}`;
  return controller;
}
