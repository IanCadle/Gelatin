// A capsule that walks: slides along walls, steps up ledges, stays on slopes and on ground that moves.

import { ALL_LAYERS } from './bodies.mjs';
import { checkBits, checkKeys, checkNumber, checkVector, idOf, idSet } from './checks.mjs';
import { ORIGIN, TURN_A, abs, cos, hypot, max, min, quatToAxes, toLocal, toWorld, write } from './math.mjs';
import { PLANES } from './shapes.mjs';
import { checkSnapshot, stamp } from './snapshot.mjs';

const NUMBER_OPTIONS = ['radius', 'height', 'maxSlopeDeg', 'stepHeight', 'gravity', 'jumpSpeed', 'coyoteTime', 'skinWidth', 'snapDistance'];

export function createCharacterController(world, options = {}) {
  if (!world?._sweep) throw new Error('createCharacterController() requires a SpatialWorld or Rapier PhysicsWorld.');
  const who = 'createCharacterController()';
  checkKeys(options, ['id', 'pos', 'position', 'ignore', 'syncBody', 'mask', ...NUMBER_OPTIONS], who);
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
  const height = max(radius * 2 + 0.01, givenHeight);
  const length = max(0, height - 2 * radius);
  const minGroundY = cos((maxSlopeDeg * Math.PI) / 180);
  const snapDistance = options.snapDistance ?? max(stepHeight, 0.35);
  const mask = checkBits(options.mask ?? ALL_LAYERS, who, 'mask');
  const fixedDt = world.fixedDt;
  const syncId = options.syncBody == null ? null : idOf(options.syncBody);
  const ignored = idSet(options.ignore) ?? new Set();
  if (syncId !== null) ignored.add(syncId);
  const feet = new Float32Array(checkVector(options.pos ?? options.position ?? ORIGIN, who, 'pos'));
  const velocity = new Float32Array(3);
  const groundNormal = new Float32Array([0, 1, 0]);
  const left = new Float32Array(3); // the part of this move still to do
  let grounded = false;
  let onSlope = false;
  let coyoteTimer = 0;
  let pushX = 0; // what is left of setVelocity(), on top of the wished velocity
  let pushZ = 0;
  let groundId = null;
  let groundWas = null; // where the ground body was after the last move

  // A hit, here and in the worlds: [distance, body id, direction away from it (3), point (3)].
  const sweep = (mx, my, mz, hits, fx = feet[0], fy = feet[1], fz = feet[2]) => {
    const distance = hypot(mx, my, mz);
    const hit =
      distance < 1e-7
        ? null
        : world._sweep(fx, fy + radius, fz, length, radius, mx / distance, my / distance, mz / distance, distance, mask, ignored);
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

  /** Take out the part of `vector` that goes into a surface. */
  const removeInto = (vector, nx, ny, nz) => {
    const into = vector[0] * nx + vector[1] * ny + vector[2] * nz;
    if (into < 0) {
      vector[0] -= nx * into;
      vector[1] -= ny * into;
      vector[2] -= nz * into;
    }
  };

  const intoPlane = (at) => left[0] * PLANES[at] + left[1] * PLANES[at + 1] + left[2] * PLANES[at + 2];
  const status = () => ({ position: [...feet], velocity: [...velocity], grounded, onSlope, groundNormal: [...groundNormal] });
  const result = (steppedUp = false, hitBodies = []) => ({ ...status(), steppedUp, hitBodies });

  /** Up, forward, down: climb a ledge of at most `stepHeight`, if that gets further than `minClear`. */
  function tryStep(dx, dz, minClear, hits) {
    const forward = hypot(dx, dz);
    if (stepHeight <= 1e-4 || forward <= 1e-6) return false;
    const fromX = feet[0];
    const fromY = feet[1];
    const fromZ = feet[2];
    const up = sweep(0, stepHeight + skinWidth, 0);
    const lift = up ? max(0, up[0] - skinWidth) : stepHeight;
    if (lift <= 0.02) return false;
    const liftY = fromY + lift;
    const dirX = dx / forward;
    const dirZ = dz / forward;
    const reach = max(forward, 0.02);
    const ahead = sweep(dirX * (reach + skinWidth), 0, dirZ * (reach + skinWidth), null, fromX, liftY, fromZ);
    const clear = ahead ? max(0, ahead[0] - skinWidth) : reach;
    if (clear <= minClear + 1e-5 || clear < 1e-4) return false;
    const aheadX = fromX + dirX * min(reach, clear);
    const aheadZ = fromZ + dirZ * min(reach, clear);
    const down = sweep(0, -(lift + skinWidth + 0.02), 0, null, aheadX, liftY, aheadZ);
    if (!down) return false;
    const landY = liftY - max(0, down[0] - skinWidth);
    const climb = landY - fromY;
    if (climb <= 1e-4 || climb > stepHeight + 0.01) return false;
    let nx = down[2];
    let ny = down[3];
    let nz = down[4];
    let ok = ny >= minGroundY;
    // The edge of a ledge gives a slanted direction, so ask what the ground just behind it is like.
    if (!ok && ny > 0.05) {
      const lip = world.raycast([aheadX + dirX * (radius + 0.02), liftY + 0.02, aheadZ + dirZ * (radius + 0.02)], [0, -1, 0], lift + 0.04, {
        mask,
        ignore: ignored,
      });
      if (lip.hit && lip.normal[1] >= minGroundY && lip.point[1] - fromY <= stepHeight + 0.01) {
        ok = true;
        [nx, ny, nz] = lip.normal;
      }
    }
    if (!ok) return false;
    if (down[1] != null) hits.add(down[1]);
    const advance = min(forward, clear);
    feet[0] = fromX + dirX * advance;
    feet[1] = landY;
    feet[2] = fromZ + dirZ * advance;
    standOn(nx, ny, nz, true, down[1]);
    return true;
  }

  function move(wish, dt = fixedDt, moveOptions = {}) {
    checkVector(wish ?? ORIGIN, 'move()', 'the wished velocity');
    if (!(checkNumber(dt, 'move()', 'dt') > 0)) return result();
    const hits = new Set();
    const wasGrounded = grounded;
    const pull = checkNumber(moveOptions?.gravity ?? gravity, 'move()', 'gravity');
    let steppedUp = false;
    let jumped = false;

    const was = grounded ? groundWas : null;
    const now = was && groundAt();
    if (now && (was.pos.some((x, k) => x !== now.pos[k]) || was.quat.some((x, k) => x !== now.quat[k]))) {
      // Keep the same spot on the ground body, which may have moved, turned or both.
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
      if (offset[1] > 0) carry(0, offset[1], 0);
      carry(offset[0], 0, offset[2]);
      if (offset[1] < 0) carry(0, offset[1], 0);
    }

    // The velocity: jump, the wished part, what is left of a push, gravity.
    coyoteTimer = grounded ? coyoteTime : max(0, coyoteTimer - dt);
    if (moveOptions?.jump && (grounded || coyoteTimer > 0)) {
      velocity[1] = jumpSpeed;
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

    // Sideways: go until something is hit, then along it. `PLANES` holds the walls met so far; between two of them only the crease
    // is left to go along.
    left[0] = velocity[0] * dt;
    left[1] = 0;
    left[2] = velocity[2] * dt;
    let planeCount = 0;
    let triedStep = false;
    for (let turn = 0; turn < 5; turn++) {
      const distance = hypot(left[0], left[1], left[2]);
      if (distance <= 1e-6) break;
      const stretch = (distance + skinWidth) / distance;
      const hit = sweep(left[0] * stretch, left[1] * stretch, left[2] * stretch, hits);
      if (!hit) {
        shift(left[0], left[1], left[2]);
        break;
      }
      const advance = max(0, hit[0] - skinWidth);
      if (!triedStep && hit[3] < minGroundY && (wasGrounded || grounded || coyoteTimer > 0) && !jumped) {
        triedStep = true;
        if (tryStep(left[0], left[2], advance, hits)) {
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
      } else pushOut(hit);
      if (hit[3] >= minGroundY && !jumped) standOnHit(hit);
      // Ground too steep to stand on is an upright wall to someone walking, or sliding along it would climb it.
      let planeX = hit[2];
      let planeY = hit[3];
      let planeZ = hit[4];
      if (planeX * planeX + planeZ * planeZ > 1e-6 && planeY < minGroundY && (wasGrounded || grounded) && !jumped) {
        const flat = hypot(planeX, planeZ);
        planeX /= flat;
        planeY = 0;
        planeZ /= flat;
      }
      if (planeCount < 6) {
        PLANES[planeCount * 3] = planeX;
        PLANES[planeCount * 3 + 1] = planeY;
        PLANES[planeCount * 3 + 2] = planeZ;
        planeCount++;
      }
      removeInto(left, planeX, planeY, planeZ);
      for (let other = 0; other < planeCount - 1; other++)
        if (intoPlane(other * 3) < -1e-5) {
          const at = other * 3;
          const creaseX = PLANES[at + 1] * planeZ - PLANES[at + 2] * planeY;
          const creaseY = PLANES[at + 2] * planeX - PLANES[at] * planeZ;
          const creaseZ = PLANES[at] * planeY - PLANES[at + 1] * planeX;
          const creaseSquared = creaseX * creaseX + creaseY * creaseY + creaseZ * creaseZ;
          if (creaseSquared > 1e-6) {
            const along = (left[0] * creaseX + left[1] * creaseY + left[2] * creaseZ) / creaseSquared;
            left[0] = creaseX * along;
            left[1] = creaseY * along;
            left[2] = creaseZ * along;
          } else left.fill(0);
          for (let third = 0; third < planeCount; third++)
            if (third !== other && third !== planeCount - 1 && intoPlane(third * 3) < -1e-5) {
              left.fill(0);
              break;
            }
          break;
        }
    }

    // Up or down.
    const dy = velocity[1] * dt;
    if (abs(dy) > 1e-7) {
      const hit = sweep(0, dy >= 0 ? dy + skinWidth : dy - skinWidth, 0, hits);
      if (hit) {
        if (hit[0] > skinWidth) feet[1] += (dy >= 0 ? 1 : -1) * min(abs(dy), hit[0] - skinWidth);
        else pushOut(hit);
        if (dy < 0 && hit[3] < minGroundY) {
          standOnHit(hit, false);
          removeInto(velocity, hit[2], hit[3], hit[4]);
        } else {
          if (dy < 0) standOnHit(hit);
          velocity[1] = 0;
        }
      } else {
        feet[1] += dy;
        if (!steppedUp) leaveGround();
      }
    }

    // Down a slope or a step: stay on the ground.
    if (wasGrounded && !grounded && !jumped && velocity[1] <= 0 && snapDistance > 0) {
      const ground = sweep(0, -snapDistance, 0, hits);
      if (ground && ground[3] >= minGroundY) {
        if (ground[0] > skinWidth) feet[1] -= ground[0] - skinWidth;
        standOnHit(ground);
        velocity[1] = 0;
      }
    }

    if (!grounded && !onSlope) {
      groundNormal[0] = 0;
      groundNormal[1] = 1;
      groundNormal[2] = 0;
    }
    if (grounded) coyoteTimer = coyoteTime;
    groundWas = grounded ? groundAt() : null;
    if (syncId !== null) world.setBodyPosition(syncId, [feet[0], feet[1] + height * 0.5, feet[2]]);
    return result(steppedUp, [...hits]);
  }

  const controller = {
    id: options.id == null ? null : idOf(options.id),
    radius,
    height,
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
    teleport(position) {
      write(feet, 0, checkVector(position, 'teleport()', 'position'), 3);
      velocity.fill(0);
      pushX = pushZ = 0;
      groundId = groundWas = null;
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
      }),
    restore(saved) {
      checkSnapshot(saved, 'character');
      feet.set(saved.position);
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
    },
  };

  const index = world._addController(controller);
  if (!controller.id) controller.id = `character_${index}`;
  return controller;
}
