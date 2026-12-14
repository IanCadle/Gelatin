// The half of a world that does not depend on the backend: ids, input checks, triggers, queries, stepping, saving.

import { closestName, moveEntry, warnOnce } from '../core/index.mjs';
import { ALL_LAYERS, TRIGGER_KEYS, readBody, readHalfExtents } from './bodies.mjs';
import { hitResult, noHit } from './casts.mjs';
import { checkBits, checkKeys, checkNumber, checkPositive, checkRay, checkVector, idOf, idSet, readPose, readRotation } from './checks.mjs';
import { FixedTimestepLoop } from './loop.mjs';
import { NO_TURN, WORLD_AXES, max, quatToAxes, write } from './math.mjs';
import { checkSnapshot, stamp } from './snapshot.mjs';

const NO_EVENTS = Object.freeze([]);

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

/** Put the scene's objects where the `bodies` of a world are. Each object keeps its scale; the rest of its place is rewritten. */
function syncToScene(bodies, scene, alpha, viewer) {
  if (!Array.isArray(scene?.objects))
    throw new TypeError('syncToScene(): the first argument must be the scene, as createScene() or loadGLB() made it.');
  if (viewer && !viewer.updateTransforms)
    throw new TypeError('syncToScene(): the third argument must be the viewer, as mountViewer() made it.');
  checkNumber(alpha, 'syncToScene()', 'alpha');
  const byId = getSceneObjectMap(scene);
  const edits = [];
  bodies.each((id, objectId) => {
    const obj = byId.get(objectId);
    if (!obj) return;
    const { pos, quat } = bodies.transform(id, alpha);
    moveEntry(obj, { pos, quat });
    edits.push({ id: obj.id, pos, quat });
  });

  viewer?.updateTransforms(edits);
  return edits.length;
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
  let queue = [];
  let events = null; // trigger results of the running tick that still have to be reported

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
    if (options) checkKeys(options, ['mask', 'ignore'], who);
    return [checkBits(options?.mask ?? ALL_LAYERS, who, 'mask'), idSet(options?.ignore)];
  };

  const cast = (origin, direction, radius, maxDist, options, who) => {
    const length = checkRay(origin, direction, maxDist, who);
    const [mask, ignored] = queryOf(options, who);
    const hit = length
      ? backendWorld.sweep(
          origin[0],
          origin[1],
          origin[2],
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
    return hit ? hitResult(hit[1], hit[0], [hit[5], hit[6], hit[7]], [hit[2], hit[3], hit[4]]) : noHit();
  };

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
    checkKeys(desc, TRIGGER_KEYS, who);
    const shape = desc.shape ?? 'box';
    if (shape !== 'box' && shape !== 'sphere') throw new Error(`${who}: unknown shape "${shape}" (valid: box, sphere).`);
    const trigger = {
      id,
      shape,
      ...readPose(desc, who),
      halfExtents: null,
      radius: 0,
      mask: checkBits(desc.mask ?? ALL_LAYERS, who, 'mask'),
      includeStatic: !!desc.includeStatic,
      inside: new Set(),
      axes: new Float32Array(9),
    };
    if (shape === 'sphere') trigger.radius = checkPositive(desc.radius ?? 0.5, who, 'radius');
    else trigger.halfExtents = readHalfExtents(desc, who);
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
        const body = readBody(desc, newId(backendWorld.has, desc?.id, 'body'), backend === 'rapier');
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
      getBodyTransform: (id, alpha = 1, out = null) => backendWorld.transform(idOf(id), alpha, out),
      getBodyState: (id) => backendWorld.state(idOf(id)),
      setBodyPosition(id, position, rotation, options) {
        const who = 'setBodyPosition()';
        const key = bodyId(id, who);
        if (key === null) return;
        backendWorld.place(key, checkVector(position, who, 'position'), rotation ? readRotation(rotation, who) : null, options?.teleport);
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
        write(trigger.pos, 0, checkVector(position, who, 'position'), 3);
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
      sphereCast: (origin, direction, radius, maxDist = 1000, options = null) =>
        cast(origin, direction, max(1e-4, checkNumber(radius, 'sphereCast()', 'radius', 0)), maxDist, options, 'sphereCast()'),
      overlapBox(center, halfExtents, options) {
        const who = 'overlapBox()';
        const half = checkVector(halfExtents, who, 'halfExtents');
        for (let k = 0; k < 3; k++) checkNumber(half[k], who, 'halfExtents', 0);
        return overlap({ pos: checkVector(center, who, 'center'), quat: NO_TURN, axes: WORLD_AXES, halfExtents: half }, options, who);
      },
      overlapSphere: (center, radius, options) =>
        overlap(
          {
            pos: checkVector(center, 'overlapSphere()', 'center'),
            halfExtents: null,
            radius: checkNumber(radius, 'overlapSphere()', 'radius', 0),
          },
          options,
          'overlapSphere()',
        ),
      syncToScene: (scene, alpha = 1, viewer = null) => syncToScene(backendWorld, scene, alpha, viewer),
      snapshot: () =>
        stamp(backend, {
          tick: loop.tick,
          accumulator: loop.accumulator,
          made: { ...made },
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
        triggers.clear();
        queue.length = 0;
        for (const trigger of snapshot.triggers) {
          const axes = new Float32Array(9);
          quatToAxes(trigger.quat, 0, axes, 0);
          triggers.set(trigger.id, { ...trigger, pos: [...trigger.pos], quat: [...trigger.quat], inside: new Set(trigger.inside), axes });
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
      _sweep: backendWorld.sweep,
      _pushOut: backendWorld.pushOut,
      _addController: (controller) => controllers.push(controller) - 1,
    },
    Object.getOwnPropertyDescriptors(backendWorld.api),
  );
}
