// The world on top of @dimforge/rapier3d-compat, which the caller passes in.

import { clamp, warnOnce } from '../core/index.mjs';
import { BOX, CAPSULE, CYLINDER, SHAPE_NAMES, SPHERE, TRIMESH } from './bodies.mjs';
import { checkKeys, checkVector, idOf } from './checks.mjs';
import { ORIGIN, QUAT, VEC_B, blendPose, drift, floor, hypot, isMoving, max, min, quatToAxes, toWorld, write } from './math.mjs';
import { createWorld } from './world.mjs';

const COLLIDER_AXES = new Float32Array(9); // scratch

export function createRapierPhysicsWorld(RAPIER, options = {}) {
  if (!RAPIER?.World)
    throw new Error(
      'A physics world requires @dimforge/rapier3d-compat: npm i @dimforge/rapier3d-compat, await RAPIER.init(), createPhysicsWorld({ rapier: RAPIER }). For zero-dep queries use createSpatialWorld().',
    );
  checkKeys(options, ['gravity', 'fixedDt', 'maxSubSteps', 'rapier', 'RAPIER'], 'createRapierPhysicsWorld()');
  if (!RAPIER.World.prototype.propagateModifiedBodyPositionsToColliders || !RAPIER.Collider?.prototype.contactShape)
    throw new Error('createRapierPhysicsWorld() needs a newer @dimforge/rapier3d-compat (tested with 0.21).');
  const NO_ROTATION = { x: 0, y: 0, z: 0, w: 1 };
  const NOWHERE = { x: 0, y: 0, z: 0 };
  const toVector = (a) => ({ x: a[0], y: a[1], z: a[2] });
  const toQuaternion = (q) => ({ x: q[0], y: q[1], z: q[2], w: q[3] });
  const fromVector = (value) => [value.x, value.y, value.z];
  const fromQuaternion = (value) => [value.x, value.y, value.z, value.w];
  const gravity = new Float32Array(checkVector(options.gravity ?? [0, -9.81, 0], 'createRapierPhysicsWorld()', 'gravity'));
  let rapierWorld;
  try {
    rapierWorld = new RAPIER.World(toVector(gravity));
  } catch (cause) {
    throw new Error('Rapier is not ready: call `await RAPIER.init()` before creating a physics world.', { cause });
  }

  const bodies = new Map();
  const byCollider = new Map();
  const pushed = new Set(); // bodies with a force or a momentum waiting
  // Rapier only adds new and teleported bodies to its search tree during a step. Until then they are stale, and tested one by one here.
  const stale = new Set();
  let added = 0;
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

  // One filter for every query: `accepts(record)` decides, colliders made through `rawWorld` count unless they are sensors.
  const filter = (accepts) => (collider) => {
    const record = byCollider.get(collider.handle);
    return record ? !stale.has(record) && accepts(record) : !collider.isSensor();
  };

  const solid = (mask, ignored) => (record) => (record.layer & mask) !== 0 && !ignored?.has(record.id) && !record.collider.isSensor();

  /** Bodies the search tree does not know yet that `accepts` takes and that may touch a ball swept along `direction`. */
  function* fresh(accepts, from, radius, direction = ORIGIN, maxDist = 0) {
    if (unsynced) {
      rapierWorld.propagateModifiedBodyPositionsToColliders();
      unsynced = false;
    }
    for (const record of stale) {
      const x = record.prevPos[0] - from.x;
      const y = record.prevPos[1] - from.y;
      const z = record.prevPos[2] - from.z;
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
    const center = { x: ox, y: oy + length * 0.5, z: oz };
    const direction = { x: dx, y: dy, z: dz };
    const accepts = solid(mask, ignored);
    const filters = [undefined, undefined, undefined, undefined, filter(accepts)];
    const shape = radius > 0 ? (length > 0 ? new RAPIER.Capsule(length * 0.5, radius) : new RAPIER.Ball(radius)) : null;
    const ray = shape ? null : new RAPIER.Ray(center, direction);
    maxDist = min(maxDist, 1e30);
    let best = null;
    // A ray that starts inside a body has no surface direction, so it gets the way back.
    const take = (distance, id, normal, point) => {
      if (!best || distance < best[0]) best = [distance, id, ...(hypot(...normal) > 0.5 ? normal : [-dx, -dy, -dz]), ...point];
    };
    const at = (distance) => [center.x + dx * distance, center.y + dy * distance, center.z + dz * distance];
    const hit = shape
      ? rapierWorld.castShape(center, NO_ROTATION, direction, shape, 0, maxDist, false, ...filters)
      : rapierWorld.castRayAndGetNormal(ray, maxDist, true, ...filters);
    if (hit) {
      const id = byCollider.get(hit.collider.handle)?.id ?? null;
      if (shape) take(hit.time_of_impact, id, fromVector(hit.normal1), fromVector(hit.witness1));
      else take(hit.timeOfImpact, id, fromVector(hit.normal), at(hit.timeOfImpact));
    }
    for (const record of fresh(accepts, center, radius + length * 0.5, [dx, dy, dz], maxDist)) {
      if (ray) {
        const found = record.collider.castRayAndGetNormal(ray, maxDist, true);
        if (found) take(found.timeOfImpact, record.id, fromVector(found.normal), at(found.timeOfImpact));
        continue;
      }
      const found = record.collider.castShape(NOWHERE, shape, center, NO_ROTATION, direction, 0, maxDist, false);
      if (!found) continue;
      const origin = record.collider.translation();
      const normal = [0, 0, 0];
      const point = [0, 0, 0];
      quatToAxes(fromQuaternion(record.collider.rotation()), 0, COLLIDER_AXES, 0); // this one answers in the collider's own space
      toWorld(COLLIDER_AXES, 0, ...fromVector(found.normal1), normal);
      toWorld(COLLIDER_AXES, 0, ...fromVector(found.witness1), point);
      take(found.time_of_impact, record.id, normal, [point[0] + origin.x, point[1] + origin.y, point[2] + origin.z]);
    }
    return best;
  }

  /** Records of the bodies a shape touches, in the order they were added. */
  function touching(center, rotation, shape, radius, accepts) {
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
      undefined,
      undefined,
      undefined,
      undefined,
      filter(accepts),
    );
    for (const record of fresh(accepts, center, radius)) if (record.collider.intersectsShape(shape, center, rotation)) found.push(record);
    return found.sort((a, b) => a.order - b.order);
  }

  /** Move `feet` until the capsule stands `margin` clear of everything, out of the deepest body first. */
  function pushOut(feet, radius, length, mask, ignored, hits, margin) {
    const shape = new RAPIER.Capsule(length * 0.5, radius + margin);
    const accepts = solid(mask, ignored);
    for (let pass = 0; pass < 4; pass++) {
      const center = { x: feet[0], y: feet[1] + radius + length * 0.5, z: feet[2] };
      let deepest = null;
      let id = null;
      for (const record of touching(center, NO_ROTATION, shape, radius + margin + length * 0.5, accepts)) {
        const contact = record.collider.contactShape(shape, center, NO_ROTATION, 0);
        if (contact && contact.distance < (deepest?.distance ?? -1e-5)) {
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

  const world = createWorld(
    'rapier',
    { fixedDt: options.fixedDt, maxSubSteps: options.maxSubSteps },
    {
      has: (id) => bodies.has(id),
      ids: () => bodies.keys(),
      add,
      tick,
      sweep,
      pushOut,
      clear() {
        rapierWorld?.free();
        rapierWorld = null;
        for (const list of [bodies, byCollider, pushed, stale]) list.clear();
      },
      remove(id) {
        const record = bodies.get(id);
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
          isSensor: collider.isSensor(),
        };
      },
      each(callback) {
        for (const record of bodies.values()) callback(record.id, record.objectId);
      },
      overlap: (volume, accepts) =>
        touching(
          toVector(volume.pos),
          volume.halfExtents ? toQuaternion(volume.quat) : NO_ROTATION,
          volume.halfExtents ? new RAPIER.Cuboid(...volume.halfExtents) : new RAPIER.Ball(volume.radius),
          volume.halfExtents ? hypot(...volume.halfExtents) : volume.radius,
          (record) => accepts(record.layer, record.type, record.id, record.collider.isSensor()),
        ).map((record) => record.id),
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
          if (point) record.rigidBody.applyImpulseAtPoint(toVector(impulse), toVector(checkVector(point, 'applyImpulse()', 'point')), true);
          else record.rigidBody.applyImpulse(toVector(impulse), true);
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
            const ax = x - middle.x;
            const ay = y - middle.y;
            const az = z - middle.z;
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

export const createPhysicsWorld = (opts = {}, rapierOpts = {}) =>
  opts?.World ? createRapierPhysicsWorld(opts, rapierOpts) : createRapierPhysicsWorld(opts?.rapier ?? opts?.RAPIER, opts ?? {});
