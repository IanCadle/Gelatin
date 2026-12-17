// The half of a world that does not depend on the backend: ids, input checks, triggers, queries, stepping, saving.

import { clamp, closestName, moveEntry, warnOnce } from '../core/index.mjs';
import { DEFAULT_PHYSICS_SECTOR_METERS, PhysicsSector64 } from '../core/floating-origin.mjs';
import { ALL_LAYERS, TRIGGER_KEYS, readBody, readHalfExtents } from './bodies.mjs';
import { hitResult, noHit } from './casts.mjs';
import { checkBits, checkKeys, checkNumber, checkPositive, checkRay, checkVector, idOf, idSet, readPose, readRotation } from './checks.mjs';
import { FixedTimestepLoop } from './loop.mjs';
import { NO_TURN, WORLD_AXES, max, quatToAxes, write } from './math.mjs';
import { checkSnapshot, stamp } from './snapshot.mjs';

const NO_EVENTS = Object.freeze([]);
const SYNC_MAT4 = new Float32Array(16);
const ZERO_ORIGIN64 = new Float64Array(3);

function writeEulerYXZ(q, out) {
  let x = q[0], y = q[1], z = q[2], w = q[3];
  const l = Math.hypot(x, y, z, w);
  if (l > 1e-12) { const inv = 1 / l; x *= inv; y *= inv; z *= inv; w *= inv; }
  else { x = 0; y = 0; z = 0; w = 1; }
  const sinX = clamp(2 * (w * x - y * z), -1, 1);
  out[0] = Math.asin(sinX);
  if (Math.abs(sinX) > 0.999999) {
    out[1] = Math.atan2(2 * (w * y - x * z), 1 - 2 * (y * y + z * z));
    out[2] = 0;
  } else {
    out[1] = Math.atan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y));
    out[2] = Math.atan2(2 * (x * y + w * z), 1 - 2 * (x * x + z * z));
  }
}

const subscribe = (list, callback) => {
  list.push(callback);
  return () => {
    const at = list.indexOf(callback);
    if (at >= 0) list.splice(at, 1);
  };
};

// Cached O(1) id -> object lookup per scene, eliminating per-frame `new Map(scene.objects.map(...))` rebuilds.
const SCENE_OBJ_MAPS = /* @__PURE__ */ new WeakMap();

function getSceneObjectMap(scene) {
  const objects = scene.objects;
  const len = objects.length;
  const first = len ? objects[0] : undefined;
  const last = len ? objects[len - 1] : undefined;
  let cache = SCENE_OBJ_MAPS.get(scene);
  if (cache && cache.arr === objects && cache.len === len && cache.first === first && cache.last === last) {
    return cache.byId;
  }
  const byId = cache ? cache.byId : new Map();
  byId.clear();
  for (let i = 0; i < len; i++) {
    const obj = objects[i];
    if (obj) byId.set(obj.id, obj);
  }
  if (!cache) {
    cache = { arr: objects, len, first, last, byId };
    SCENE_OBJ_MAPS.set(scene, cache);
  } else {
    cache.arr = objects;
    cache.len = len;
    cache.first = first;
    cache.last = last;
  }
  return byId;
}

/** Zero-allocation flat typed-array transform slab sync from physics bodies into scene + viewer. */
function createSceneSyncer() {
  let cap = 64;
  let pos32 = new Float32Array(cap * 3);
  let pos64 = null;
  let quat32 = new Float32Array(cap * 4);
  let use64 = false;
  let pool = [];
  const edits = [];

  const ensure = (needed, need64) => {
    if (needed > cap || (need64 && !pos64)) {
      while (cap < needed) cap *= 2;
      pos32 = new Float32Array(cap * 3);
      quat32 = new Float32Array(cap * 4);
      if (need64 || pos64) pos64 = new Float64Array(cap * 3);
      pool = [];
    }
    if (need64 !== use64) {
      use64 = need64;
      pool = [];
    }
    const pBuf = use64 ? pos64 : pos32;
    while (pool.length < needed) {
      const i = pool.length;
      pool.push({
        id: '',
        pos: pBuf.subarray(i * 3, i * 3 + 3),
        quat: quat32.subarray(i * 4, i * 4 + 4),
      });
    }
  };

  return {
    get slab() { return { pos: use64 ? pos64 : pos32, quat: quat32 }; },
    sync(bodies, scene, alpha, viewer, sector) {
      if (!Array.isArray(scene?.objects))
        throw new TypeError('syncToScene(): the first argument must be the scene, as createScene() or loadGLB() made it.');
      if (viewer && !viewer.updateTransforms)
        throw new TypeError('syncToScene(): the third argument must be the viewer, as mountViewer() made it.');
      checkNumber(alpha, 'syncToScene()', 'alpha');
      const byId = getSceneObjectMap(scene);
      const ox = sector ? sector.origin64[0] : 0;
      const oy = sector ? sector.origin64[1] : 0;
      const oz = sector ? sector.origin64[2] : 0;
      const hasOrigin = ox !== 0 || oy !== 0 || oz !== 0;
      let count = 0;

      bodies.each((id, objectId) => {
        const obj = byId.get(objectId);
        if (!obj) return;
        const slot = count++;
        ensure(count, hasOrigin);
        const edit = pool[slot];
        bodies.transform(id, alpha, edit);
        if (hasOrigin) {
          edit.pos[0] += ox;
          edit.pos[1] += oy;
          edit.pos[2] += oz;
        }
        edit.id = obj.id;
        const t = obj.transform;
        if (
          t && t.matrix == null && t.quat == null &&
          Array.isArray(t.pos) && Array.isArray(t.rot) &&
          t.pos.length === 3 && t.rot.length === 3 &&
          !Object.isFrozen(t.pos) && !Object.isFrozen(t.rot)
        ) {
          t.pos[0] = edit.pos[0];
          t.pos[1] = edit.pos[1];
          t.pos[2] = edit.pos[2];
          writeEulerYXZ(edit.quat, t.rot);
        } else {
          moveEntry(obj, edit, SYNC_MAT4);
        }
        edits[slot] = edit;
      });
      edits.length = count;
      viewer?.updateTransforms(edits);
      return count;
    },
  };
}

/** `backendWorld` supplies the rest: bodies, motion and shape tests. What is in its `api` is added to the result. */
export function createWorld(backend, opts, backendWorld) {
  const loop = new FixedTimestepLoop(opts);
  const fixedDt = loop.fixedDt;
  const triggers = new Map();
  const listeners = [];
  const controllers = [];
  const warned = new Set();
  const made = { body: 0, trigger: 0 };
  const syncer = createSceneSyncer();
  let sector = opts?.physicsSector instanceof PhysicsSector64
    ? opts.physicsSector
    : (opts?.floatingOrigin || opts?.sectorSize
      ? new PhysicsSector64(
          typeof opts.floatingOrigin === 'object' && opts.floatingOrigin !== null
            ? opts.floatingOrigin
            : { sectorSize: opts.sectorSize ?? DEFAULT_PHYSICS_SECTOR_METERS },
        )
      : null);
  const localVec3 = new Float64Array(3);
  const pushLocal = new Float32Array(3);
  let queue = [];
  let events = null; // trigger results of the running tick that still have to be reported

  const toLocalVec = (v) => {
    if (!sector) return v;
    localVec3[0] = v[0] - sector.origin64[0];
    localVec3[1] = v[1] - sector.origin64[1];
    localVec3[2] = v[2] - sector.origin64[2];
    return localVec3;
  };

  const newId = (has, given, kind) => {
    if (given != null) {
      const id = idOf(given);
      if (has(id)) throw new Error(`Duplicate ${kind} id "${id}".`);
      return id;
    }
    let id;
    do id = `${kind}_${made[kind]++}`;
    while (has(id));
    return id;
  };

  // An edit to a body that is not there does nothing, and says so once.
  const knownId = (id, has, ids, who) => {
    const key = idOf(id);
    if (has(key)) return key;
    if (!warned.has(who + key)) {
      warned.add(who + key); // looking for a near name reads every id, too slow for an edit made each frame
      const near = closestName(key, ids());
      warnOnce(`${who}: there is no "${key}" in this world.${near ? ` Did you mean "${near}"?` : ''}`);
    }
    return null;
  };

  const bodyId = (id, who) => knownId(id, backendWorld.has, backendWorld.ids, who);
  const hasTrigger = (id) => triggers.has(id);

  function fire(type, triggerId, bodyId) {
    const event = { type, triggerId, bodyId, tick: loop.tick + (events ? 1 : 0) };
    events?.push(event);
    for (const listener of [...listeners]) listener(event);
  }

  function tick(dt, reported) {
    backendWorld.tick(dt);
    if (!triggers.size) return;
    // Work out every overlap first. Listeners may then add, move or remove anything.
    queue = [];
    for (const trigger of triggers.values()) {
      const now = new Set(
        backendWorld.overlap(trigger, (layer, type) => (layer & trigger.mask) !== 0 && (trigger.includeStatic || type !== 'static')),
      );
      for (const id of now) queue.push({ trigger, id, type: trigger.inside.has(id) ? 'stay' : 'enter' });
      for (const id of trigger.inside) if (!now.has(id)) queue.push({ trigger, id, type: 'exit' });
    }
    events = reported;
    try {
      for (const entry of queue) {
        if (!entry.id || triggers.get(entry.trigger.id) !== entry.trigger) continue;
        if (entry.type === 'exit') entry.trigger.inside.delete(entry.id);
        else entry.trigger.inside.add(entry.id);
        fire(entry.type, entry.trigger.id, entry.id);
      }
    } finally {
      events = null;
      queue = [];
    }
  }

  const queryOf = (options, who) => {
    if (options) checkKeys(options, ['mask', 'layerMask', 'ignore'], who);
    const bits = options?.layerMask !== undefined ? checkBits(options.layerMask, who, 'layerMask') : checkBits(options?.mask ?? ALL_LAYERS, who, 'mask');
    return [bits, idSet(options?.ignore)];
  };

  const cast = (origin, direction, radius, maxDist, options, who) => {
    const length = checkRay(origin, direction, maxDist, who);
    const [mask, ignored] = queryOf(options, who);
    const ox = sector ? sector.origin64[0] : 0;
    const oy = sector ? sector.origin64[1] : 0;
    const oz = sector ? sector.origin64[2] : 0;
    const hit = length
      ? backendWorld.sweep(
          origin[0] - ox,
          origin[1] - oy,
          origin[2] - oz,
          0,
          radius,
          direction[0] / length,
          direction[1] / length,
          direction[2] / length,
          maxDist,
          mask,
          ignored,
        )
      : null;
    return hit ? hitResult(hit[1], hit[0], [hit[5] + ox, hit[6] + oy, hit[7] + oz], [hit[2], hit[3], hit[4]]) : noHit();
  };

  function raycastBatch(origins, dirs, maxDist = 1000, maskOrOpts = ALL_LAYERS) {
    const who = 'raycastBatch()';
    const nestedOrigins = Array.isArray(origins) && origins.length > 0 && (Array.isArray(origins[0]) || ArrayBuffer.isView(origins[0]));
    const nestedDirs = Array.isArray(dirs) && dirs.length > 0 && (Array.isArray(dirs[0]) || ArrayBuffer.isView(dirs[0]));
    const count = nestedOrigins ? origins.length : Math.floor((origins?.length ?? 0) / 3);
    const dirCount = nestedDirs ? dirs.length : Math.floor((dirs?.length ?? 0) / 3);
    if (count !== dirCount) throw new RangeError(`${who}: origins (${count}) and dirs (${dirCount}) counts must match.`);
    let mask = ALL_LAYERS, ignored = null;
    if (typeof maskOrOpts === 'number') mask = checkBits(maskOrOpts, who, 'mask');
    else if (maskOrOpts && typeof maskOrOpts === 'object') [mask, ignored] = queryOf(maskOrOpts, who);
    const scalarDist = typeof maxDist === 'number' ? checkNumber(maxDist, who, 'maxDist', 0) : -1;
    const distArr = scalarDist < 0 ? maxDist : null;
    const ox = sector ? sector.origin64[0] : 0;
    const oy = sector ? sector.origin64[1] : 0;
    const oz = sector ? sector.origin64[2] : 0;
    const hasOrigin = ox !== 0 || oy !== 0 || oz !== 0;

    const hit = new Uint8Array(count);
    const distances = new Float32Array(count);
    const points = hasOrigin ? new Float64Array(count * 3) : new Float32Array(count * 3);
    const normals = new Float32Array(count * 3);
    const bodyIds = new Array(count).fill(null);
    if (count === 0) return { count: 0, hitCount: 0, hit, distances, points, normals, bodyIds };

    let flatOrigins = origins;
    if (nestedOrigins) {
      flatOrigins = hasOrigin ? new Float64Array(count * 3) : new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        const o = origins[i], k = i * 3;
        flatOrigins[k] = o[0]; flatOrigins[k + 1] = o[1]; flatOrigins[k + 2] = o[2];
      }
    }
    let flatDirs = dirs;
    if (nestedDirs) {
      flatDirs = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        const d = dirs[i], k = i * 3;
        flatDirs[k] = d[0]; flatDirs[k + 1] = d[1]; flatDirs[k + 2] = d[2];
      }
    }

    let hitCount = 0;
    if (typeof backendWorld.sweepBatch === 'function') {
      hitCount = backendWorld.sweepBatch(
        count, flatOrigins, flatDirs, distArr, scalarDist, mask, ignored,
        ox, oy, oz, hit, distances, points, normals, bodyIds,
      );
    } else {
      for (let i = 0; i < count; i++) {
        const k = i * 3;
        const dx = flatDirs[k], dy = flatDirs[k + 1], dz = flatDirs[k + 2];
        const len = Math.hypot(dx, dy, dz);
        const md = scalarDist >= 0 ? scalarDist : (distArr[i] ?? 0);
        if (len <= 1e-12 || !(md > 0)) continue;
        const res = backendWorld.sweep(
          flatOrigins[k] - ox, flatOrigins[k + 1] - oy, flatOrigins[k + 2] - oz,
          0, 0, dx / len, dy / len, dz / len, md, mask, ignored,
        );
        if (res) {
          hit[i] = 1;
          hitCount++;
          distances[i] = res[0];
          bodyIds[i] = res[1];
          normals[k] = res[2]; normals[k + 1] = res[3]; normals[k + 2] = res[4];
          points[k] = res[5] + ox; points[k + 1] = res[6] + oy; points[k + 2] = res[7] + oz;
        }
      }
    }
    return { count, hitCount, hit, distances, points, normals, bodyIds };
  }

  function rebaseOrigin(focus64) {
    if (!sector) sector = new PhysicsSector64({ sectorSize: DEFAULT_PHYSICS_SECTOR_METERS });
    const prevOx = sector.origin64[0], prevOy = sector.origin64[1], prevOz = sector.origin64[2];
    let applied = false;
    const applyShift = (delta, origin64) => {
      applied = true;
      backendWorld.shiftOrigin?.(delta, origin64);
      for (const trigger of triggers.values()) {
        trigger.pos[0] += delta[0];
        trigger.pos[1] += delta[1];
        trigger.pos[2] += delta[2];
      }
    };
    const res = sector.updateFocus(focus64, applyShift);
    if (res.rebased && !applied) {
      const dx = prevOx - res.origin64[0], dy = prevOy - res.origin64[1], dz = prevOz - res.origin64[2];
      if (dx || dy || dz) applyShift(new Float32Array([dx, dy, dz]), res.origin64);
    }
    return { ...res, shifted: res.rebased, rebaseCount: sector.rebaseCount };
  }

  const overlap = (volume, options, who) => {
    const [mask, ignored] = queryOf(options, who);
    return backendWorld.overlap(volume, (layer, _, id, sensor) => !sensor && (layer & mask) !== 0 && !ignored?.has(id));
  };

  const setVelocity = (id, linVel, angVel, who) => {
    const key = bodyId(id, who);
    if (key !== null)
      backendWorld.setVelocity(
        key,
        linVel && checkVector(linVel, who, 'linear velocity'),
        angVel && checkVector(angVel, who, 'angular velocity'),
      );
  };

  function addTrigger(desc = {}) {
    const id = newId(hasTrigger, desc?.id, 'trigger');
    const who = `addTrigger("${id}")`;
    const clean = desc && 'layerMask' in desc ? (() => { const { layerMask, ...rest } = desc; return rest.mask === undefined ? { ...rest, mask: layerMask } : rest; })() : desc;
    checkKeys(clean, TRIGGER_KEYS, who);
    const shape = clean.shape ?? 'box';
    if (shape !== 'box' && shape !== 'sphere') throw new Error(`${who}: unknown shape "${shape}" (valid: box, sphere).`);
    const trigger = {
      id,
      shape,
      ...readPose(clean, who),
      halfExtents: null,
      radius: 0,
      mask: checkBits(clean.mask ?? ALL_LAYERS, who, 'mask'),
      includeStatic: !!clean.includeStatic,
      inside: new Set(),
      axes: new Float32Array(9),
    };
    if (sector) {
      trigger.pos[0] -= sector.origin64[0];
      trigger.pos[1] -= sector.origin64[1];
      trigger.pos[2] -= sector.origin64[2];
    }
    if (shape === 'sphere') trigger.radius = checkPositive(clean.radius ?? 0.5, who, 'radius');
    else trigger.halfExtents = readHalfExtents(clean, who);
    quatToAxes(trigger.quat, 0, trigger.axes, 0);
    triggers.set(id, trigger);
    return id;
  }

  return Object.defineProperties(
    {
      backend,
      fixedDt,
      get tick() {
        return loop.tick;
      },
      addBody(desc = {}) {
        const clean = desc && 'layerMask' in desc ? (() => { const { layerMask, ...rest } = desc; return rest.layer === undefined ? { ...rest, layer: layerMask } : rest; })() : desc;
        const body = readBody(clean, newId(backendWorld.has, clean?.id, 'body'), backend === 'rapier');
        if (sector) {
          body.pos[0] -= sector.origin64[0];
          body.pos[1] -= sector.origin64[1];
          body.pos[2] -= sector.origin64[2];
        }
        backendWorld.add(body);
        return body.id;
      },
      hasBody: (id) => backendWorld.has(idOf(id)),
      removeBody(id) {
        const key = idOf(id);
        if (!backendWorld.has(key)) return false;
        backendWorld.remove(key); // gone before anyone hears about it, so a listener cannot remove it twice
        for (const entry of queue) if (entry.id === key) entry.id = null;
        for (const trigger of [...triggers.values()]) if (trigger.inside.delete(key)) fire('exit', trigger.id, key);
        return true;
      },
      getBodyTransform(id, alpha = 1, out = null) {
        const pose = backendWorld.transform(idOf(id), alpha, out);
        if (pose && sector) {
          pose.pos[0] += sector.origin64[0];
          pose.pos[1] += sector.origin64[1];
          pose.pos[2] += sector.origin64[2];
        }
        return pose;
      },
      getBodyState(id) {
        const st = backendWorld.state(idOf(id));
        if (st && sector) {
          st.pos[0] += sector.origin64[0];
          st.pos[1] += sector.origin64[1];
          st.pos[2] += sector.origin64[2];
        }
        return st;
      },
      setBodyPosition(id, position, rotation, options) {
        const who = 'setBodyPosition()';
        const key = bodyId(id, who);
        if (key === null) return;
        const posVec = checkVector(position, who, 'position');
        backendWorld.place(key, toLocalVec(posVec), rotation ? readRotation(rotation, who) : null, options?.teleport);
      },
      setLinearVelocity: (id, velocity) => setVelocity(id, velocity, null, 'setLinearVelocity()'),
      setAngularVelocity: (id, velocity) => setVelocity(id, null, velocity, 'setAngularVelocity()'),
      setBodyVelocity: (id, linVel, angVel) => setVelocity(id, linVel, angVel, 'setBodyVelocity()'),
      addTrigger,
      removeTrigger: (id) => triggers.delete(idOf(id)),
      setTriggerPosition(id, position, rotation) {
        const who = 'setTriggerPosition()';
        const key = knownId(id, hasTrigger, () => triggers.keys(), who);
        if (key === null) return;
        const trigger = triggers.get(key);
        const posVec = checkVector(position, who, 'position');
        write(trigger.pos, 0, toLocalVec(posVec), 3);
        if (rotation) {
          write(trigger.quat, 0, readRotation(rotation, who), 4);
          quatToAxes(trigger.quat, 0, trigger.axes, 0);
        }
      },
      onTrigger: (callback) => subscribe(listeners, callback),
      step(dt = fixedDt) {
        const reported = triggers.size ? [] : NO_EVENTS;
        backendWorld.begin?.(dt, loop);
        return { ...loop.step(dt, (tickDt) => tick(tickDt, reported)), events: reported };
      },
      raycast: (origin, direction, maxDist = 1000, options = null) => cast(origin, direction, 0, maxDist, options, 'raycast()'),
      raycastBatch,
      sphereCast: (origin, direction, radius, maxDist = 1000, options = null) =>
        cast(origin, direction, max(1e-4, checkNumber(radius, 'sphereCast()', 'radius', 0)), maxDist, options, 'sphereCast()'),
      overlapBox(center, halfExtents, options) {
        const who = 'overlapBox()';
        const half = checkVector(halfExtents, who, 'halfExtents');
        for (let k = 0; k < 3; k++) checkNumber(half[k], who, 'halfExtents', 0);
        return overlap({ pos: toLocalVec(checkVector(center, who, 'center')), quat: NO_TURN, axes: WORLD_AXES, halfExtents: half }, options, who);
      },
      overlapSphere: (center, radius, options) =>
        overlap(
          {
            pos: toLocalVec(checkVector(center, 'overlapSphere()', 'center')),
            halfExtents: null,
            radius: checkNumber(radius, 'overlapSphere()', 'radius', 0),
          },
          options,
          'overlapSphere()',
        ),
      syncToScene: (scene, alpha = 1, viewer = null) => syncer.sync(backendWorld, scene, alpha, viewer, sector),
      rebaseOrigin,
      updateOrigin: rebaseOrigin,
      get physicsSector() { return sector; },
      get origin64() { return sector ? sector.origin64 : ZERO_ORIGIN64; },
      get _syncSlab() { return syncer.slab; },
      snapshot: () =>
        stamp(backend, {
          tick: loop.tick,
          accumulator: loop.accumulator,
          made: { ...made },
          origin64: sector ? [sector.origin64[0], sector.origin64[1], sector.origin64[2]] : [0, 0, 0],
          ...backendWorld.save(),
          triggers: [...triggers.values()].map(({ axes, ...trigger }) => ({
            ...trigger,
            pos: [...trigger.pos],
            quat: [...trigger.quat],
            halfExtents: trigger.halfExtents && [...trigger.halfExtents],
            inside: [...trigger.inside],
          })),
          controllers: controllers.map((controller) => controller.snapshot()),
        }),
      restore(snapshot) {
        checkSnapshot(snapshot, backend);
        backendWorld.load(snapshot);
        loop._set(snapshot.tick, snapshot.accumulator);
        Object.assign(made, snapshot.made);
        const snapOrigin = Array.isArray(snapshot.origin64) && snapshot.origin64.length >= 3
          ? snapshot.origin64
          : ZERO_ORIGIN64;
        const sox = Number(snapOrigin[0]) || 0;
        const soy = Number(snapOrigin[1]) || 0;
        const soz = Number(snapOrigin[2]) || 0;
        let shiftX = 0, shiftY = 0, shiftZ = 0;
        if (sector) {
          sector.updateFocus([sox, soy, soz]);
          sector.origin64[0] = sox;
          sector.origin64[1] = soy;
          sector.origin64[2] = soz;
          sector.prevOrigin64.set(sector.origin64);
          sector.delta64.fill(0);
        } else if (sox || soy || soz) {
          shiftX = sox;
          shiftY = soy;
          shiftZ = soz;
          backendWorld.shiftOrigin?.(new Float32Array([shiftX, shiftY, shiftZ]), ZERO_ORIGIN64);
        }
        triggers.clear();
        queue.length = 0;
        for (const trigger of snapshot.triggers) {
          const axes = new Float32Array(9);
          quatToAxes(trigger.quat, 0, axes, 0);
          const pos = [trigger.pos[0] + shiftX, trigger.pos[1] + shiftY, trigger.pos[2] + shiftZ];
          triggers.set(trigger.id, { ...trigger, pos, quat: [...trigger.quat], inside: new Set(trigger.inside), axes });
        }
        for (const saved of snapshot.controllers) {
          const controller = controllers.find((other) => other.id === saved.id);
          if (controller) controller.restore(saved);
          else warnOnce(`restore(): no character controller "${saved.id}" in this world, so its saved state was skipped.`);
        }
      },
      dispose() {
        backendWorld.clear();
        triggers.clear();
        listeners.length = controllers.length = 0;
      },
      // For the character controller and the backend.
      _knownBody: bodyId,
      _sweep(ox, oy, oz, length, radius, dx, dy, dz, maxDist, mask, ignored) {
        if (!sector) return backendWorld.sweep(ox, oy, oz, length, radius, dx, dy, dz, maxDist, mask, ignored);
        const sx = sector.origin64[0], sy = sector.origin64[1], sz = sector.origin64[2];
        const hit = backendWorld.sweep(ox - sx, oy - sy, oz - sz, length, radius, dx, dy, dz, maxDist, mask, ignored);
        if (hit) {
          hit[5] += sx;
          hit[6] += sy;
          hit[7] += sz;
        }
        return hit;
      },
      _pushOut(feet, radius, length, mask, ignored, hits, skin) {
        if (!sector) {
          backendWorld.pushOut(feet, radius, length, mask, ignored, hits, skin);
          return;
        }
        const sx = sector.origin64[0], sy = sector.origin64[1], sz = sector.origin64[2];
        pushLocal[0] = feet[0] - sx;
        pushLocal[1] = feet[1] - sy;
        pushLocal[2] = feet[2] - sz;
        const orig0 = pushLocal[0], orig1 = pushLocal[1], orig2 = pushLocal[2];
        backendWorld.pushOut(pushLocal, radius, length, mask, ignored, hits, skin);
        const dx = pushLocal[0] - orig0, dy = pushLocal[1] - orig1, dz = pushLocal[2] - orig2;
        if (dx || dy || dz) {
          feet[0] += dx;
          feet[1] += dy;
          feet[2] += dz;
        }
      },
      _addController: (controller) => controllers.push(controller) - 1,
    },
    Object.getOwnPropertyDescriptors(backendWorld.api),
  );
}
