// The world on top of @dimforge/rapier3d-compat, which the caller passes in.
// Uses native 32-bit interactionGroups + QueryFilterFlags.EXCLUDE_SENSORS + persistent scratch shapes/vectors
// to avoid per-collider WASM<->JS callback thrashing and per-query allocations.

import { clamp, warnOnce } from '../core/index.mjs';
import { BOX, CAPSULE, CYLINDER, SHAPE_NAMES, SPHERE, TRIMESH } from './bodies.mjs';
import { checkKeys, checkVector, idOf } from './checks.mjs';
import { ORIGIN, QUAT, VEC_B, blendPose, drift, floor, hypot, isMoving, max, min, quatToAxes, toWorld, write } from './math.mjs';
import { createWorld } from './world.mjs';

const COLLIDER_AXES = new Float32Array(9); // scratch

export function createPhysicsWorld(options = {}) {
  const RAPIER = options?.rapier;
  if (!RAPIER?.World)
    throw new Error(
      'A physics world requires @dimforge/rapier3d-compat: npm i @dimforge/rapier3d-compat, await RAPIER.init(), createPhysicsWorld({ rapier: RAPIER }). For zero-dep queries use createSpatialWorld().',
    );
  checkKeys(options, ['gravity', 'fixedDt', 'maxSubSteps', 'rapier', 'floatingOrigin', 'physicsSector', 'sectorSize'], 'createPhysicsWorld()');
  if (!RAPIER.World.prototype.propagateModifiedBodyPositionsToColliders || !RAPIER.Collider?.prototype.contactShape)
    throw new Error('createPhysicsWorld() needs a newer @dimforge/rapier3d-compat (tested with 0.21).');
  const EXCLUDE_SENSORS = RAPIER.QueryFilterFlags?.EXCLUDE_SENSORS ?? 8;
  const EXCLUDE_FIXED = RAPIER.QueryFilterFlags?.EXCLUDE_FIXED ?? 1;
  const NO_ROTATION = { x: 0, y: 0, z: 0, w: 1 };
  const NOWHERE = { x: 0, y: 0, z: 0 };
  const toVector = (a) => ({ x: a[0], y: a[1], z: a[2] });
  const toQuaternion = (q) => ({ x: q[0], y: q[1], z: q[2], w: q[3] });
  const fromVector = (value) => [value.x, value.y, value.z];
  const fromQuaternion = (value) => [value.x, value.y, value.z, value.w];
  const gravity = new Float32Array(checkVector(options.gravity ?? [0, -9.81, 0], 'createPhysicsWorld()', 'gravity'));
  let rapierWorld;
  try {
    rapierWorld = new RAPIER.World(toVector(gravity));
  } catch (cause) {
    throw new Error('Rapier is not ready: call `await RAPIER.init()` before creating a physics world.', { cause });
  }

  // Persistent scratch objects reused across every query (zero per-query WASM wrapper allocations).
  const scratchCenter = { x: 0, y: 0, z: 0 };
  const scratchDir = { x: 0, y: 0, z: 0 };
  const scratchRot = { x: 0, y: 0, z: 0, w: 1 };
  const scratchRay = new RAPIER.Ray({ x: 0, y: 0, z: 0 }, { x: 0, y: -1, z: 0 });
  const scratchBall = new RAPIER.Ball(0.5);
  const scratchCapsule = new RAPIER.Capsule(0.5, 0.35);
  const scratchCuboid = new RAPIER.Cuboid(0.5, 0.5, 0.5);

  const bodies = new Map();
  const byCollider = new Map();
  const pushed = new Set(); // bodies with a force or a momentum waiting
  // Rapier only adds new and teleported bodies to its search tree during a step. Until then they are stale, and tested one by one here.
  const stale = new Set();
  let added = 0;
  let zeroMaskBodies = 0; // bodies with (mask & 0xffff) === 0 cannot match native interactionGroups filter
  let unsynced = false; // the collider of a stale body has not followed it yet
  let ticksLeft = 0;

  const touch = (record) => {
    stale.add(record);
    unsynced = true;
  };

  const readPlace = (rigidBody, pos, quat) => {
    const p = rigidBody.translation();
    const q = rigidBody.rotation();
    pos[0] = p.x;
    pos[1] = p.y;
    pos[2] = p.z;
    quat[0] = q.x;
    quat[1] = q.y;
    quat[2] = q.z;
    quat[3] = q.w;
  };

  const track = (body, rigidBody) => {
    const record = { ...body, rigidBody, collider: rigidBody.collider(0), order: added++ };
    bodies.set(record.id, record);
    byCollider.set(record.collider.handle, record);
    if ((record.mask & 0xffff) === 0) zeroMaskBodies++;
    return record;
  };

  function add(body) {
    const { id, objectId, type, kind, dim: size, data, reach, layer, mask, pos, quat } = body;
    const Collider = RAPIER.ColliderDesc;
    const Body = RAPIER.RigidBodyDesc;
    if (layer > 0xffff)
      throw new RangeError(
        `addBody("${id}"): layer ${layer} uses a bit above 15. Rapier has 16 layers (bits 0 to 15), createSpatialWorld() has 32.`,
      );
    const bodyDesc = (type === 'static' ? Body.fixed() : type === 'kinematic' ? Body.kinematicPositionBased() : Body.dynamic())
      .setTranslation(...pos)
      .setRotation(toQuaternion(quat))
      .setCanSleep(body.canSleep)
      .setCcdEnabled(body.ccd)
      .enabledRotations(!body.lock[0], !body.lock[1], !body.lock[2]);
    if (body.linearDamping != null) bodyDesc.setLinearDamping(body.linearDamping);
    if (body.angularDamping != null) bodyDesc.setAngularDamping(body.angularDamping);
    let colliderDesc;
    if (kind === SPHERE) colliderDesc = Collider.ball(size[0]);
    else if (kind === BOX) colliderDesc = Collider.cuboid(...size);
    else if (kind === CAPSULE) colliderDesc = Collider.capsule(size[1], size[0]);
    else if (kind === CYLINDER) colliderDesc = Collider.cylinder(size[1], size[0]);
    else if (kind === TRIMESH) colliderDesc = Collider.trimesh(data.positions, data.indices);
    else {
      const { heightAt, heights, cols, rows, sizeX, sizeZ, originX, originZ } = data;
      if (heightAt) throw new Error(`addBody("${id}"): Rapier terrain needs a grid of heights, not heightAt.`);
      const columnMajor = new Float32Array(cols * rows);
      for (let z = 0; z < rows; z++) for (let x = 0; x < cols; x++) columnMajor[x * rows + z] = heights[z * cols + x];
      colliderDesc = Collider.heightfield(rows - 1, cols - 1, columnMajor, { x: sizeX, y: 1, z: sizeZ });
      colliderDesc.setTranslation(originX + sizeX / 2, 0, originZ + sizeZ / 2); // Rapier centres terrain on its body
    }
    colliderDesc.setSensor(body.sensor).setCollisionGroups(((layer << 16) | (mask & 0xffff)) >>> 0);
    if (body.restitution != null) colliderDesc.setRestitution(body.restitution);
    if (body.friction != null) colliderDesc.setFriction(body.friction);
    if (body.mass > 0) colliderDesc.setMass(body.mass);
    const rigidBody = rapierWorld.createRigidBody(bodyDesc);
    rapierWorld.createCollider(colliderDesc, rigidBody);
    if (type === 'dynamic') {
      rigidBody.setLinvel(toVector(body.linVel), true);
      rigidBody.setAngvel(toVector(body.angVel), true);
    }
    // `lv` and `av` are the velocities that drive a kinematic body (saved states hold them under these names).
    // `force` is what applyForce() asked for since the last step(), `push` the momentum still to hand over.
    touch(
      track(
        {
          id,
          objectId,
          type,
          shape: SHAPE_NAMES[kind],
          layer,
          mask,
          reach,
          lv: body.linVel,
          av: body.angVel,
          prevPos: new Float32Array(pos),
          prevQuat: new Float32Array(quat),
          force: null,
          push: null,
        },
        rigidBody,
      ),
    );
  }

  // One filter for fallback cases (stale bodies, >1 ignored bodies, or zero-mask bodies).
  const filter = (accepts) => (collider) => {
    const record = byCollider.get(collider.handle);
    return record ? !stale.has(record) && accepts(record) : !collider.isSensor();
  };

  const solid = (mask, ignored) => (record) => (record.layer & mask) !== 0 && !ignored?.has(record.id) && !record.collider.isSensor();

  /** Build native Rapier query filter arguments to avoid WASM<->JS callback crossings whenever possible. */
  function buildNativeFilter(mask, ignored, extraFlags = 0) {
    const flags = EXCLUDE_SENSORS | extraFlags;
    const mask16 = mask & 0xffff;
    // Native 32-bit interactionGroups: query membership 0xffff (matches any non-zero collider mask) & filter mask16 (matches collider layer).
    const useGroups = zeroMaskBodies === 0;
    const groups = useGroups ? (((0xffff << 16) | mask16) >>> 0) : undefined;
    let excludeCollider = undefined;
    let needIgnorePred = false;
    if (ignored && ignored.size > 0) {
      if (ignored.size === 1) {
        for (const igId of ignored) {
          const rec = bodies.get(igId);
          if (rec) excludeCollider = rec.collider;
        }
      } else {
        needIgnorePred = true;
      }
    }
    // Zero WASM->JS callbacks when no stale bodies, no zero-mask bodies, and at most 1 ignored body!
    const needPred = stale.size > 0 || !useGroups || needIgnorePred;
    return { flags, groups, excludeCollider, needPred };
  }

  /** Bodies the search tree does not know yet that `accepts` takes and that may touch a ball swept along `direction`. */
  function* fresh(accepts, from, radius, direction = ORIGIN, maxDist = 0) {
    if (stale.size === 0) return;
    if (unsynced) {
      rapierWorld.propagateModifiedBodyPositionsToColliders();
      unsynced = false;
    }
    for (const record of stale) {
      const t = record.rigidBody.translation();
      const x = t.x - from.x;
      const y = t.y - from.y;
      const z = t.z - from.z;
      const along = clamp(x * direction[0] + y * direction[1] + z * direction[2], 0, maxDist);
      if (
        hypot(x - direction[0] * along, y - direction[1] * along, z - direction[2] * along) <= record.reach + radius + 1e-3 &&
        accepts(record)
      )
        yield record;
    }
  }

  /** The first body a capsule meets: distance, id, direction away from it, point. */
  function sweep(ox, oy, oz, length, radius, dx, dy, dz, maxDist, mask, ignored) {
    scratchCenter.x = ox; scratchCenter.y = oy + length * 0.5; scratchCenter.z = oz;
    scratchDir.x = dx; scratchDir.y = dy; scratchDir.z = dz;
    const { flags, groups, excludeCollider, needPred } = buildNativeFilter(mask, ignored);
    const accepts = needPred || stale.size > 0 ? solid(mask, ignored) : null;
    const pred = needPred ? filter(accepts) : undefined;

    let shape = null;
    let ray = null;
    if (radius > 0) {
      if (length > 0) {
        scratchCapsule.halfHeight = length * 0.5;
        scratchCapsule.radius = radius;
        shape = scratchCapsule;
      } else {
        scratchBall.radius = radius;
        shape = scratchBall;
      }
    } else {
      scratchRay.origin.x = ox; scratchRay.origin.y = oy; scratchRay.origin.z = oz;
      scratchRay.dir.x = dx; scratchRay.dir.y = dy; scratchRay.dir.z = dz;
      ray = scratchRay;
    }

    maxDist = min(maxDist, 1e30);
    let best = null;
    // A ray that starts inside a body has no surface direction, so it gets the way back.
    const take = (distance, id, normal, point) => {
      if (!best || distance < best[0]) best = [distance, id, ...(hypot(...normal) > 0.5 ? normal : [-dx, -dy, -dz]), ...point];
    };
    const at = (distance) => [scratchCenter.x + dx * distance, scratchCenter.y + dy * distance, scratchCenter.z + dz * distance];
    const hit = shape
      ? rapierWorld.castShape(scratchCenter, NO_ROTATION, scratchDir, shape, 1e-5, maxDist, false, flags, groups, excludeCollider, undefined, pred)
      : rapierWorld.castRayAndGetNormal(ray, maxDist, true, flags, groups, excludeCollider, undefined, pred);
    if (hit) {
      const id = byCollider.get(hit.collider.handle)?.id ?? null;
      if (shape) take(hit.time_of_impact, id, fromVector(hit.normal1), fromVector(hit.witness1));
      else take(hit.timeOfImpact, id, fromVector(hit.normal), at(hit.timeOfImpact));
    }
    if (stale.size > 0) {
      for (const record of fresh(accepts, scratchCenter, radius + length * 0.5, [dx, dy, dz], maxDist)) {
        if (ray) {
          const found = record.collider.castRayAndGetNormal(ray, maxDist, true);
          if (found) take(found.timeOfImpact, record.id, fromVector(found.normal), at(found.timeOfImpact));
          continue;
        }
        const found = record.collider.castShape(NOWHERE, shape, scratchCenter, NO_ROTATION, scratchDir, 1e-5, maxDist, false);
        if (!found) continue;
        const origin = record.collider.translation();
        const normal = [0, 0, 0];
        const point = [0, 0, 0];
        quatToAxes(fromQuaternion(record.collider.rotation()), 0, COLLIDER_AXES, 0); // this one answers in the collider's own space
        toWorld(COLLIDER_AXES, 0, ...fromVector(found.normal1), normal);
        toWorld(COLLIDER_AXES, 0, ...fromVector(found.witness1), point);
        take(found.time_of_impact, record.id, normal, [point[0] + origin.x, point[1] + origin.y, point[2] + origin.z]);
      }
    }
    return best;
  }

  /** Records of the bodies a shape touches, in the order they were added. */
  function touching(center, rotation, shape, radius, accepts, filterFlags = undefined, filterGroups = undefined, excludeCollider = undefined, pred = undefined) {
    const found = [];
    rapierWorld.intersectionsWithShape(
      center,
      rotation,
      shape,
      (collider) => {
        const record = byCollider.get(collider.handle);
        if (record) found.push(record);
        return true;
      },
      filterFlags,
      filterGroups,
      excludeCollider,
      undefined,
      pred,
    );
    if (stale.size > 0) {
      for (const record of fresh(accepts, center, radius)) if (record.collider.intersectsShape(shape, center, rotation)) found.push(record);
    }
    return found.sort((a, b) => a.order - b.order);
  }

  /** Move `feet` until the capsule stands `margin` clear of everything, out of the deepest body first. */
  function pushOut(feet, radius, length, mask, ignored, hits, margin) {
    scratchCapsule.halfHeight = length * 0.5;
    scratchCapsule.radius = radius + margin;
    const { flags, groups, excludeCollider, needPred } = buildNativeFilter(mask, ignored);
    const accepts = needPred || stale.size > 0 ? solid(mask, ignored) : null;
    const pred = needPred ? filter(accepts) : undefined;
    for (let pass = 0; pass < 4; pass++) {
      scratchCenter.x = feet[0]; scratchCenter.y = feet[1] + radius + length * 0.5; scratchCenter.z = feet[2];
      let deepest = null;
      let id = null;
      for (const record of touching(scratchCenter, NO_ROTATION, scratchCapsule, radius + margin + length * 0.5, accepts, flags, groups, excludeCollider, pred)) {
        const contact = record.collider.contactShape(scratchCapsule, scratchCenter, NO_ROTATION, 0);
        if (contact && contact.distance < (deepest?.distance ?? -1e-5)) {
          // Guard Parry3D grazing-band EPA inversion (returns -(capsuleHeight + boxHeight) for a non-overlapping capsule ~0.1 mm from a large cuboid):
          // a real >5 cm penetration must still penetrate deeply when the capsule radius is shrunk by 1 mm.
          if (contact.distance < -0.05) {
            const fullR = scratchCapsule.radius;
            scratchCapsule.radius = max(1e-3, fullR - 1e-3);
            const verify = record.collider.contactShape(scratchCapsule, scratchCenter, NO_ROTATION, 0);
            scratchCapsule.radius = fullR;
            if (!verify || verify.distance > contact.distance + 0.02) continue;
          }
          deepest = contact;
          id = record.id;
        }
      }
      if (!deepest) return;
      const normal = deepest.normal1;
      feet[0] -= normal.x * deepest.distance;
      feet[1] -= normal.y * deepest.distance;
      feet[2] -= normal.z * deepest.distance;
      hits?.add(id);
    }
  }

  function tick(dt) {
    for (const record of bodies.values()) {
      readPlace(record.rigidBody, record.prevPos, record.prevQuat);
      if (record.type !== 'kinematic' || !(isMoving(record.lv) || isMoving(record.av))) continue;
      const pos = fromVector(record.rigidBody.nextTranslation());
      const quat = fromQuaternion(record.rigidBody.nextRotation());
      drift(pos, 0, quat, 0, record.lv, 0, record.av, 0, dt);
      record.rigidBody.setNextKinematicTranslation(toVector(pos));
      record.rigidBody.setNextKinematicRotation(toQuaternion(quat));
    }
    const share = 1 / max(1, ticksLeft--);
    for (const record of pushed)
      if (record.push) {
        const force = record.push.map((x) => (x * share) / dt);
        for (let k = 0; k < 6; k++) record.push[k] -= force[k] * dt;
        record.rigidBody.addForce(toVector(force), true);
        record.rigidBody.addTorque({ x: force[3], y: force[4], z: force[5] }, true);
      }
    rapierWorld.step();
    stale.clear();
    unsynced = false;
    // Rapier would keep pushing for ever.
    for (const record of pushed) {
      record.rigidBody.resetForces(false);
      record.rigidBody.resetTorques(false);
      if (ticksLeft <= 0) {
        record.push = null;
        if (!record.force) pushed.delete(record);
      }
    }
  }

  const movable = (id, who) => {
    const record = bodies.get(world._knownBody(id, who));
    if (record && record.type !== 'dynamic') warnOnce(`${who}: body "${record.id}" is ${record.type}, so it cannot be pushed.`);
    return record?.type === 'dynamic' ? record : null;
  };

  /** Shift every rigid body & cached prevPos by `delta` during a PhysicsSector64 sector rebase. */
  function shiftOrigin(delta) {
    const dx = delta[0], dy = delta[1], dz = delta[2];
    if (!dx && !dy && !dz) return;
    for (const record of bodies.values()) {
      const t = record.rigidBody.translation();
      scratchCenter.x = t.x + dx; scratchCenter.y = t.y + dy; scratchCenter.z = t.z + dz;
      record.rigidBody.setTranslation(scratchCenter, false);
      record.prevPos[0] += dx; record.prevPos[1] += dy; record.prevPos[2] += dz;
      if (record.type === 'kinematic') {
        const nt = record.rigidBody.nextTranslation();
        scratchDir.x = nt.x + dx; scratchDir.y = nt.y + dy; scratchDir.z = nt.z + dz;
        record.rigidBody.setNextKinematicTranslation(scratchDir);
      }
      stale.add(record);
    }
    rapierWorld.propagateModifiedBodyPositionsToColliders();
    unsynced = false;
  }

  /** Fast batch raycast reusing a single native Rapier filter & persistent scratchRay across all N rays. */
  function sweepBatch(count, origins, dirs, distArr, scalarDist, mask, ignored, secX, secY, secZ, outHit, outDist, outPts, outNorms, outIds) {
    const { flags, groups, excludeCollider, needPred } = buildNativeFilter(mask, ignored);
    const accepts = needPred || stale.size > 0 ? solid(mask, ignored) : null;
    const pred = needPred ? filter(accepts) : undefined;
    let hitCount = 0;
    for (let r = 0; r < count; r++) {
      const k = r * 3;
      const rdx = dirs[k], rdy = dirs[k + 1], rdz = dirs[k + 2];
      const len = hypot(rdx, rdy, rdz);
      const rawMax = scalarDist >= 0 ? scalarDist : (distArr[r] ?? 0);
      if (len <= 1e-12 || !(rawMax > 0)) continue;
      const inv = 1 / len;
      const dx = rdx * inv, dy = rdy * inv, dz = rdz * inv;
      const ox = origins[k] - secX, oy = origins[k + 1] - secY, oz = origins[k + 2] - secZ;
      const maxD = min(rawMax, 1e30);
      scratchRay.origin.x = ox; scratchRay.origin.y = oy; scratchRay.origin.z = oz;
      scratchRay.dir.x = dx; scratchRay.dir.y = dy; scratchRay.dir.z = dz;
      let bestDist = maxD + 1, bestId = null, nx = -dx, ny = -dy, nz = -dz;
      const hit = rapierWorld.castRayAndGetNormal(scratchRay, maxD, true, flags, groups, excludeCollider, undefined, pred);
      if (hit) {
        bestDist = hit.timeOfImpact;
        bestId = byCollider.get(hit.collider.handle)?.id ?? null;
        const n = hit.normal;
        if (hypot(n.x, n.y, n.z) > 0.5) { nx = n.x; ny = n.y; nz = n.z; }
      }
      if (stale.size > 0) {
        scratchCenter.x = ox; scratchCenter.y = oy; scratchCenter.z = oz;
        for (const record of fresh(accepts, scratchCenter, 0, [dx, dy, dz], maxD)) {
          const found = record.collider.castRayAndGetNormal(scratchRay, maxD, true);
          if (found && found.timeOfImpact < bestDist) {
            bestDist = found.timeOfImpact;
            bestId = record.id;
            const n = found.normal;
            if (hypot(n.x, n.y, n.z) > 0.5) { nx = n.x; ny = n.y; nz = n.z; }
            else { nx = -dx; ny = -dy; nz = -dz; }
          }
        }
      }
      if (bestDist <= maxD) {
        outHit[r] = 1;
        hitCount++;
        outDist[r] = bestDist;
        outIds[r] = bestId;
        outPts[k] = ox + dx * bestDist + secX;
        outPts[k + 1] = oy + dy * bestDist + secY;
        outPts[k + 2] = oz + dz * bestDist + secZ;
        outNorms[k] = nx; outNorms[k + 1] = ny; outNorms[k + 2] = nz;
      }
    }
    return hitCount;
  }

  const world = createWorld(
    'rapier',
    {
      fixedDt: options.fixedDt,
      maxSubSteps: options.maxSubSteps,
      floatingOrigin: options.floatingOrigin,
      physicsSector: options.physicsSector,
      sectorSize: options.sectorSize,
    },
    {
      has: (id) => bodies.has(id),
      ids: () => bodies.keys(),
      add,
      tick,
      sweep,
      sweepBatch,
      shiftOrigin,
      pushOut,
      clear() {
        rapierWorld?.free();
        rapierWorld = null;
        zeroMaskBodies = 0;
        for (const list of [bodies, byCollider, pushed, stale]) list.clear();
      },
      remove(id) {
        const record = bodies.get(id);
        if ((record.mask & 0xffff) === 0) zeroMaskBodies = max(0, zeroMaskBodies - 1);
        bodies.delete(id);
        byCollider.delete(record.collider.handle);
        pushed.delete(record);
        stale.delete(record);
        rapierWorld.removeRigidBody(record.rigidBody);
      },
      // A force lasts as long as the time given to the next step(), however that time is cut into ticks.
      begin(dt, loop) {
        const time = clamp(dt, 0, loop.fixedDt * loop.maxSubSteps);
        ticksLeft = min(loop.maxSubSteps, floor((loop.accumulator + time + 1e-12) / loop.fixedDt));
        for (const record of pushed)
          if (record.force) {
            record.push ??= [0, 0, 0, 0, 0, 0];
            for (let k = 0; k < 6; k++) record.push[k] += record.force[k] * time;
            record.force = null;
          }
      },
      place(id, position, rotation, teleport) {
        const record = bodies.get(id);
        const rigidBody = record.rigidBody;
        if (!(teleport ?? record.type !== 'kinematic')) {
          rigidBody.setNextKinematicTranslation(toVector(position));
          if (rotation) rigidBody.setNextKinematicRotation(toQuaternion(rotation));
          return;
        }
        rigidBody.setTranslation(toVector(position), true);
        if (rotation) rigidBody.setRotation(toQuaternion(rotation), true);
        readPlace(rigidBody, record.prevPos, record.prevQuat);
        touch(record);
      },
      setVelocity(id, linVel, angVel) {
        const record = bodies.get(id);
        if (record.type === 'dynamic') {
          if (linVel) record.rigidBody.setLinvel(toVector(linVel), true);
          if (angVel) record.rigidBody.setAngvel(toVector(angVel), true);
        } else {
          if (linVel) record.lv = [...linVel];
          if (angVel) record.av = [...angVel];
        }
      },
      transform(id, alpha, out) {
        const record = bodies.get(id);
        if (!record) return null;
        readPlace(record.rigidBody, VEC_B, QUAT);
        return blendPose(record.prevPos, 0, VEC_B, 0, record.prevQuat, 0, QUAT, 0, alpha, out);
      },
      state(id) {
        const record = bodies.get(id);
        if (!record) return null;
        const { rigidBody, collider } = record;
        const dynamic = record.type === 'dynamic';
        return {
          id: record.id,
          objectId: record.objectId,
          type: record.type,
          shape: record.shape,
          pos: fromVector(rigidBody.translation()),
          quat: fromQuaternion(rigidBody.rotation()),
          linVel: dynamic || !isMoving(record.lv) ? fromVector(rigidBody.linvel()) : [...record.lv],
          angVel: dynamic || !isMoving(record.av) ? fromVector(rigidBody.angvel()) : [...record.av],
          layer: record.layer,
          mask: record.mask,
          awake: dynamic && !rigidBody.isSleeping(),
          mass: dynamic ? rigidBody.mass() : 0,
          friction: collider.friction(),
          restitution: collider.restitution(),
          sensor: collider.isSensor(),
        };
      },
      each(callback) {
        for (const record of bodies.values()) callback(record.id, record.objectId);
      },
      overlap(volume, accepts) {
        scratchCenter.x = volume.pos[0]; scratchCenter.y = volume.pos[1]; scratchCenter.z = volume.pos[2];
        let shape, rot, radius;
        if (volume.halfExtents) {
          scratchCuboid.halfExtents.x = volume.halfExtents[0];
          scratchCuboid.halfExtents.y = volume.halfExtents[1];
          scratchCuboid.halfExtents.z = volume.halfExtents[2];
          shape = scratchCuboid;
          scratchRot.x = volume.quat[0]; scratchRot.y = volume.quat[1]; scratchRot.z = volume.quat[2]; scratchRot.w = volume.quat[3];
          rot = scratchRot;
          radius = hypot(volume.halfExtents[0], volume.halfExtents[1], volume.halfExtents[2]);
        } else {
          scratchBall.radius = volume.radius;
          shape = scratchBall;
          rot = NO_ROTATION;
          radius = volume.radius;
        }
        const acceptsRecord = (record) => accepts(record.layer, record.type, record.id, record.collider.isSensor());
        // Pass native EXCLUDE_FIXED when a trigger explicitly excludes static bodies, and native interactionGroups when mask is on volume.
        const isTrigger = volume.includeStatic !== undefined;
        const flags = isTrigger ? (volume.includeStatic ? undefined : EXCLUDE_FIXED) : EXCLUDE_SENSORS;
        const groups = isTrigger && zeroMaskBodies === 0 ? (((0xffff << 16) | (volume.mask & 0xffff)) >>> 0) : undefined;
        const pred = isTrigger && stale.size === 0 && zeroMaskBodies === 0 ? undefined : filter(acceptsRecord);
        return touching(scratchCenter, rot, shape, radius, acceptsRecord, flags, groups, undefined, pred).map((record) => record.id);
      },
      save: () => ({
        gravity: [...gravity],
        raw: [...rapierWorld.takeSnapshot()],
        bodies: [...bodies.values()].map((record) => {
          const { rigidBody, collider, order, prevPos, prevQuat, ...saved } = record;
          return { ...saved, prevPos: [...prevPos], prevQuat: [...prevQuat], handle: rigidBody.handle, stale: stale.has(record) };
        }),
      }),
      load(snapshot) {
        const next = RAPIER.World.restoreSnapshot(new Uint8Array(snapshot.raw));
        if (!next) throw new Error('restore(): Rapier could not read this snapshot. Was it saved with another version?');
        for (const list of [bodies, byCollider, pushed, stale]) list.clear();
        zeroMaskBodies = 0;
        rapierWorld.free();
        rapierWorld = next;
        rapierWorld.timestep = world.fixedDt;
        write(gravity, 0, snapshot.gravity, 3);
        for (const { handle, prevPos, prevQuat, stale: wasStale, ...saved } of snapshot.bodies) {
          const record = track(
            {
              ...saved,
              force: saved.force && [...saved.force],
              push: saved.push && [...saved.push],
              prevPos: new Float32Array(prevPos),
              prevQuat: new Float32Array(prevQuat),
            },
            rapierWorld.getRigidBody(handle),
          );
          if (wasStale) touch(record);
          if (record.force || record.push) pushed.add(record);
        }
      },
      api: {
        gravity,
        get bodyCount() {
          return bodies.size;
        },
        get rawWorld() {
          return rapierWorld;
        },
        setGravity(value) {
          write(gravity, 0, checkVector(value, 'setGravity()', 'gravity'), 3);
          rapierWorld.gravity = toVector(gravity);
        },
        applyImpulse(id, impulse, point) {
          const record = movable(id, 'applyImpulse()');
          if (!record) return;
          checkVector(impulse, 'applyImpulse()', 'impulse');
          if (point) {
            const p = checkVector(point, 'applyImpulse()', 'point');
            const ox = world.origin64[0], oy = world.origin64[1], oz = world.origin64[2];
            record.rigidBody.applyImpulseAtPoint(toVector(impulse), { x: p[0] - ox, y: p[1] - oy, z: p[2] - oz }, true);
          } else record.rigidBody.applyImpulse(toVector(impulse), true);
        },
        applyForce(id, force, point) {
          const record = movable(id, 'applyForce()');
          if (!record) return;
          checkVector(force, 'applyForce()', 'force');
          const sum = (record.force ??= [0, 0, 0, 0, 0, 0]);
          for (let k = 0; k < 3; k++) sum[k] += force[k];
          if (point) {
            const middle = record.rigidBody.worldCom();
            const [x, y, z] = checkVector(point, 'applyForce()', 'point');
            const ox = world.origin64[0], oy = world.origin64[1], oz = world.origin64[2];
            const ax = (x - ox) - middle.x;
            const ay = (y - oy) - middle.y;
            const az = (z - oz) - middle.z;
            sum[3] += ay * force[2] - az * force[1];
            sum[4] += az * force[0] - ax * force[2];
            sum[5] += ax * force[1] - ay * force[0];
          }
          pushed.add(record);
        },
        wakeBody: (id) => {
          bodies.get(world._knownBody(id, 'wakeBody()'))?.rigidBody.wakeUp();
        },
        sleepBody: (id) => {
          bodies.get(world._knownBody(id, 'sleepBody()'))?.rigidBody.sleep();
        },
        isSleeping: (id) => !!bodies.get(idOf(id))?.rigidBody.isSleeping(),
      },
    },
  );

  rapierWorld.timestep = world.fixedDt;
  return world;
}
