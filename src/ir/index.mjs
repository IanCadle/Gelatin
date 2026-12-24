// @gelatin/engine/ir — the gelatin.ir.v1 document and its edits:
//   base     procedural objects by stable id
//   layout   spatial and kinematic constraints
//   patches  the log of applied edits
//   pins     world or socket anchors with a lock and a clearance radius, plus tombstones of deleted objects
//
// planPatch, applyPatch, evaluateIR, the linter and scene building all go through the same steps (document.mjs, then
// scene.mjs), so an edit that is approved here also passes a later check.

import { canonicalJsonHash, didYouMean, stableStringify, vec3 } from '../core/index.mjs';
import { resolveReference, validateConstraint } from '../constraints/index.mjs';
import { IR_SCHEMA, parseIR, SPAN_PARAMS, spanParamKey, writeParam } from './document.mjs';
import { asConflicts, checkContext, solveIR, solveIRIncremental, solveWork } from './scene.mjs';
import { isObject } from './util.mjs';

const DISALLOWED_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function checkSafeId(id, where) {
  if (typeof id === 'string' && DISALLOWED_KEYS.has(id)) {
    throw new TypeError(`${where}: disallowed prototype key ${JSON.stringify(id)}`);
  }
}

function checkSafeObjectKeys(v, where) {
  if (v === null || typeof v !== 'object' || ArrayBuffer.isView(v)) return;
  if (Array.isArray(v)) {
    for (let i = 0; i < v.length; i++) checkSafeObjectKeys(v[i], `${where}[${i}]`);
    return;
  }
  for (const k of Object.keys(v)) {
    if (DISALLOWED_KEYS.has(k)) {
      throw new TypeError(`${where}: disallowed prototype key ${JSON.stringify(k)}`);
    }
    checkSafeObjectKeys(v[k], `${where}.${k}`);
  }
}

/** Deep copy preserving own keys safely via Object.defineProperty (never mutates prototypes on `__proto__`). */
function clone(v) {
  if (v === null || typeof v !== 'object') return v;
  if (ArrayBuffer.isView(v)) return Array.from(v);
  if (Array.isArray(v)) return v.map(clone);
  const out = {};
  for (const k of Object.keys(v)) {
    if (v[k] !== undefined) {
      Object.defineProperty(out, k, { value: clone(v[k]), enumerable: true, writable: true, configurable: true });
    }
  }
  return out;
}

export { IR_SCHEMA };
export { materializeIRToScene } from './scene.mjs';
export { isIRDocument } from './document.mjs';
export { registerGenerator, unregisterGenerator, hasGenerator } from './generators.mjs';

/**
 * Create a canonical document from its layers. `base`, `pins` and `tombstones` may be maps by id or arrays of items
 * with an id. Throws with a list of every problem when the input cannot be read.
 */
export function createIR(layers = {}) {
  return parseIR(layers);
}

/** Content hash of a document. The same content gives the same hash, whatever the key order or spelling of its keys. */
export function hashIR(ir) {
  return canonicalJsonHash(parseIR(ir));
}

/**
 * Build every object, solve the layout, and return the solver result with save anchors. `conflicts` lists layout
 * conflicts first and then objects that cannot be built or drawn.
 */
export function evaluateIR(ir, buildContext = {}) {
  return publicResult(solveIR(parseIR(ir), checkContext(buildContext)));
}

const publicResult = ({ solved, problems }) => ({
  ...solved,
  conflicts: [...solved.conflicts, ...asConflicts(problems)],
  anchors: extractAnchors(solved.resolvedNodes),
});

// ---------------------------------------------------------------------------
// Patch operations
// ---------------------------------------------------------------------------
const ENTRY_OP = ['target', 'params', 'pos', 'rot', 'quat', 'scale', 'size', 'sockets', 'version', 'material', 'layer', 'collidable', 'allowOverlap', 'ignorePinClearance', 'isGround', 'floatingAllowed'];
const CONSTRAINT_REF = ['index', 'constraintId', 'subject', 'kind'];
const OP_KEYS = {
  set_param: ENTRY_OP,
  set_material: ['target', 'material', 'replace'],
  add_base: ['target', 'node'],
  delete_base: ['target', 'reason'],
  restore_tombstone: ['target'],
  add_constraint: ['constraint'],
  update_constraint: [...CONSTRAINT_REF, 'changes'],
  remove_constraint: CONSTRAINT_REF,
  set_pin: ['pinId', 'target', 'space', 'socket', 'worldPos', 'offset', 'lock', 'clearanceRadius'],
  remove_pin: ['pinId'],
};
// What people write for an operation or key that goes by another name, where the spelling alone would not lead there.
const OTHER_NAMES = {
  update_base: 'set_param', tombstone: 'delete_base', rebind_pin: 'set_pin', id: 'target', key: 'params', value: 'params', entry: 'node',
  constraint: 'changes',
};
const suggest = (word, names) => {
  const name = word === 'id' && names.includes('pinId') ? 'pinId' : OTHER_NAMES[word];
  return names.includes(name) ? ` Write it as "${name}".` : didYouMean(word, names);
};
/** Every patch operation, by name. */
export const IR_PATCH_OPS = Object.freeze(Object.keys(OP_KEYS));
const PATCH_KEYS = ['id', 'baseRevision', 'description', 'ops'];

function readOps(patch) {
  if (!isObject(patch) || (patch.ops === undefined && patch.op === undefined)) {
    const keys = isObject(patch) ? Object.keys(patch) : [];
    const hint = keys.includes('operations') ? ' Did you mean "ops"?' : didYouMean(keys[0] ?? '', PATCH_KEYS);
    throw new TypeError(`A patch needs "ops" (an array of operations) or a single "op"${keys.length ? `; received: ${keys.join(', ')}.${hint}` : ''}`);
  }
  let ops;
  if (patch.ops !== undefined) {
    for (const k of Object.keys(patch)) {
      if (!PATCH_KEYS.includes(k)) throw new TypeError(`Unknown patch key "${k}".${didYouMean(k, PATCH_KEYS)} Allowed keys: ${PATCH_KEYS.join(', ')}`);
    }
    if (!Array.isArray(patch.ops) || patch.ops.length === 0) throw new TypeError('Patch "ops" must be a non-empty array of operations');
    ops = patch.ops;
  } else {
    const { id, baseRevision, description, ...op } = patch;
    ops = [op];
  }
  return ops.map((op, i) => {
    const keys = isObject(op) && Object.hasOwn(OP_KEYS, op.op) ? OP_KEYS[op.op] : null;
    if (!keys) {
      throw new TypeError(`Unsupported IR patch op ${JSON.stringify(op?.op)} at ops[${i}].${suggest(op?.op, IR_PATCH_OPS)} Valid ops: ${IR_PATCH_OPS.join(', ')}`);
    }
    for (const k of Object.keys(op)) {
      if (k !== 'op' && !keys.includes(k)) throw new TypeError(`Unknown key "${k}" on IR op "${op.op}".${suggest(k, keys)} Allowed keys: ${keys.join(', ')}`);
    }
    const cloned = clone(op);
    checkSafeId(cloned.target, `IR op "${cloned.op}" target`);
    checkSafeId(cloned.node?.id, `IR op "${cloned.op}" node.id`);
    checkSafeId(cloned.pinId, `IR op "${cloned.op}" pinId`);
    checkSafeObjectKeys(cloned, `IR op "${cloned.op}"`);
    return cloned;
  });
}

function entryOf(ir, op) {
  const id = op.target;
  if (id === undefined) throw new TypeError(`${op.op} needs a "target", the id of the object to change`);
  if (typeof id !== 'string' || !Object.hasOwn(ir.base, id)) {
    throw new Error(`${op.op}: "${id}" does not exist in the IR base layer.${didYouMean(id ?? '', Object.keys(ir.base))}`);
  }
  return ir.base[id];
}

/** The first constraint that agrees with everything the operation says about it. A null says nothing, like a key that is left out. */
function constraintIndex(ir, op) {
  const { index, constraintId, subject, kind } = op;
  if (index != null && !Number.isInteger(index)) throw new RangeError(`Constraint index must be an integer, got ${index}`);
  if (index == null && constraintId == null && subject == null) throw new TypeError(`${op.op} needs an "index", a "constraintId" or a "subject"`);
  const at = ir.layout.constraints.findIndex((c, i) =>
    (index == null || i === index) && (constraintId == null || c.id === constraintId) &&
    (subject == null || c.subject === subject) && (kind == null || c.kind === kind));
  if (at < 0) {
    throw new Error(`${op.op}: no constraint matches ${JSON.stringify({ ...op, op: undefined, changes: undefined })}`);
  }
  return at;
}

/** Copy constraint fields, except span values, which are written to the spanning object that owns them. */
function writeConstraint(ir, constraint, fields) {
  Object.assign(constraint, fields);
  if (constraint.kind !== 'span' || !Object.hasOwn(ir.base, constraint.subject)) return;
  const entry = ir.base[constraint.subject];
  for (const key of SPAN_PARAMS) {
    if (constraint[key] !== undefined) writeParam(entry, spanParamKey(entry, key), constraint[key]);
    delete constraint[key];
  }
}

const mergeMaterial = (old, next) => (isObject(old) && isObject(next) ? { ...old, ...next } : next);

/** Run one operation on `ir` in place. Only lookups are checked here; the result is read again as a whole. */
function runOp(ir, op) {
  switch (op.op) {
    case 'set_param': {
      const entry = entryOf(ir, op);
      const { op: name, target, params, material, ...fields } = op;
      if (params === undefined && material === undefined && Object.keys(fields).length === 0) {
        throw new TypeError(`IR op "${name}" on "${entry.id}" changes nothing (give params, pos, rot, scale, size, material or a flag)`);
      }
      if (params !== undefined && !isObject(params)) throw new TypeError(`IR op "${name}" on "${entry.id}" needs "params" to be an object`);
      for (const [k, v] of Object.entries(params ?? {})) writeParam(entry, k, v);
      if (fields.size !== undefined && entry.size === undefined) {
        writeParam(entry, 'size', fields.size);
        delete fields.size;
      }
      Object.assign(entry, fields);
      if (material !== undefined) entry.material = mergeMaterial(entry.material, material);
      return;
    }
    case 'set_material': {
      const entry = entryOf(ir, op);
      if (op.material === undefined) throw new TypeError(`set_material on "${entry.id}" needs a "material"`);
      entry.material = op.replace === true ? op.material : mergeMaterial(entry.material, op.material);
      return;
    }
    case 'add_base': {
      const entry = op.node;
      if (!isObject(entry)) throw new TypeError('add_base needs a "node" object');
      const id = op.target ?? entry.id;
      if (entry.id !== undefined && entry.id !== id) throw new TypeError(`add_base: "target" is "${id}" and node.id is "${entry.id}"; give one of them`);
      if (typeof id !== 'string' || !id.trim()) throw new TypeError('add_base needs an id (in the node, or as "target")');
      if (Object.hasOwn(ir.base, id)) throw new Error(`add_base: "${id}" already exists; use set_param to change it, or delete_base first`);
      ir.base[id] = { ...entry, id };
      delete ir.tombstones[id];
      return;
    }
    case 'delete_base': {
      const { id } = entryOf(ir, op);
      ir.tombstones[id] = { id, deletedAtRevision: ir.revision + 1, reason: op.reason ?? 'deleted', snapshot: ir.base[id] };
      delete ir.base[id];
      return;
    }
    case 'restore_tombstone': {
      const id = op.target;
      const snapshot = Object.hasOwn(ir.tombstones, id ?? '') ? ir.tombstones[id].snapshot : null;
      if (!isObject(snapshot)) throw new Error(`No tombstone with a snapshot found for "${id}".${didYouMean(id ?? '', Object.keys(ir.tombstones))}`);
      ir.base[id] = snapshot;
      delete ir.tombstones[id];
      return;
    }
    case 'add_constraint': {
      if (!isObject(op.constraint)) throw new TypeError('add_constraint needs a "constraint" object');
      const constraint = {};
      writeConstraint(ir, constraint, op.constraint);
      ir.layout.constraints.push(constraint);
      return;
    }
    case 'update_constraint': {
      const { changes } = op;
      if (!isObject(changes) || Object.keys(changes).length === 0) throw new TypeError('update_constraint needs a non-empty "changes" object');
      writeConstraint(ir, ir.layout.constraints[constraintIndex(ir, op)], changes);
      return;
    }
    case 'remove_constraint':
      ir.layout.constraints.splice(constraintIndex(ir, op), 1);
      return;
    case 'set_pin': {
      const { op: name, pinId, ...fields } = op;
      if (typeof pinId !== 'string' || !pinId.trim()) throw new TypeError('set_pin needs a "pinId", the name of the pin');
      for (const key of ['space', 'socket', 'worldPos']) if (fields[key] === null) delete fields[key]; // says nothing
      const { socket, worldPos, space = worldPos !== undefined ? 'world' : socket !== undefined ? 'socket' : undefined } = fields;
      if ((space === 'world' && socket !== undefined) || (space === 'socket' && worldPos !== undefined)) {
        throw new TypeError(`set_pin "${pinId}": a pin is either in the world ("worldPos") or on a "socket"; give one of them`);
      }
      const pin = ir.pins[pinId] = { ...(Object.hasOwn(ir.pins, pinId) ? ir.pins[pinId] : {}), ...fields, id: pinId };
      if (space !== undefined) {
        pin.space = space;
        delete pin[space === 'socket' ? 'worldPos' : 'socket']; // where it was held before
      }
      return;
    }
    case 'remove_pin': {
      const { pinId } = op;
      if (!Object.hasOwn(ir.pins, pinId ?? '')) throw new Error(`remove_pin: no pin "${pinId}".${didYouMean(pinId ?? '', Object.keys(ir.pins))}`);
      delete ir.pins[pinId];
    }
  }
}

/** The layers of `before` that differ from `after`, which is all that an undo has to put back. */
function restoreRecord(before, after) {
  const changed = (a, b) => stableStringify(a) !== stableStringify(b);
  const layer = (name) => {
    const out = {};
    for (const id of new Set([...Object.keys(before[name]), ...Object.keys(after[name])])) {
      const old = Object.hasOwn(before[name], id) ? before[name][id] : null;
      if (changed(old, after[name][id])) out[id] = clone(old);
    }
    return out;
  };
  return {
    base: layer('base'),
    pins: layer('pins'),
    tombstones: layer('tombstones'),
    ...(changed(before.layout, after.layout) ? { constraints: clone(before.layout.constraints) } : {}),
  };
}

// ---------------------------------------------------------------------------
// Conflicts and remedies
// ---------------------------------------------------------------------------
/** Two conflicts with the same signature are the same problem, before and after an edit. */
function conflictSignature(c) {
  const pair = [c.nodeA ?? c.gearA ?? '', c.nodeB ?? c.gearB ?? ''].sort();
  return stableStringify([c.code, c.severity, c.coincident, c.kind, c.subject, c.target, c.nodeId, c.property, c.pinId, c.offenderId, c.option, c.nodes, ...pair]);
}

/** How bad a conflict is, in metres and degrees. */
const conflictDepth = (c) => [Math.max(c.penetrationDepth ?? 0, c.errorMeters ?? 0), c.errorDegrees ?? 0];
const isBlocking = (c) => (c.severity ?? 'error') === 'error' && (!c.preExisting || Boolean(c.worsened));

function conflictDepths(conflicts) {
  const map = new Map();
  for (const c of conflicts) {
    const key = conflictSignature(c);
    const known = map.get(key) ?? [0, 0];
    map.set(key, conflictDepth(c).map((v, i) => Math.max(v, known[i])));
  }
  return map;
}

/** The socket of `node` closest to `pos`; edge sockets are preferred over the middle of a deck. */
function nearestSocket(node, pos) {
  const names = Object.keys(node.worldSockets);
  const distance = (name) => vec3.dist(pos, node.worldSockets[name].pos);
  return names.filter((name) => name !== 'deck_center').sort((a, b) => distance(a) - distance(b))[0] ?? names[0] ?? null;
}

const round4 = (v) => Number(v.toFixed(4));
const CLEARANCE_MARGIN = 0.025;
const MAX_REMEDIES = 16;

/** Ways to get `offender` out of the clearance zones of the pins in `group` (PIN_CLEARANCE_VIOLATION conflicts). */
function clearanceRemedies(group, offenderId, before, candidate, node) {
  const pinId = group.map((cf) => cf.pinId).join(',');
  const common = { conflictCode: 'PIN_CLEARANCE_VIOLATION', pinId, offenderId };
  const out = [];
  if (node.spanFrame) {
    const shifts = group.map((cf) => {
      const across = vec3.dot(cf.penetrationVector, node.spanFrame.right);
      return (across < 0 ? -1 : 1) * ((Math.abs(across) > 1e-5 ? Math.abs(across) : cf.penetrationDepth) + CLEARANCE_MARGIN);
    });
    if (shifts.every((s) => s > 0) || shifts.every((s) => s < 0)) {
      const params = candidate.base[offenderId].params;
      // After a widening, shift by half of it, so that the edge next to the pin stays where it was.
      const widened = (params.width - before.base[offenderId]?.params.width) / 2 || 0;
      const deltaShift = Math.sign(shifts[0]) * Math.max(widened, ...shifts.map(Math.abs));
      const lateralShift = round4((params.lateralShift ?? 0) + deltaShift);
      out.push({
        ...common,
        strategy: 'asymmetric_expand',
        lateralShift,
        deltaShift,
        description: `Shift "${offenderId}" sideways (lateralShift=${lateralShift}m) so that it clears ${pinId}.`,
        ops: [{ op: 'set_param', target: offenderId, params: { lateralShift } }],
      });
    }
  } else if (group.length === 1) {
    const [cf] = group;
    const length = Math.hypot(...cf.penetrationVector);
    const away = length > 1e-6 ? vec3.scale(cf.penetrationVector, 1 / length) : [1, 0, 0];
    const nextPos = vec3.add(node.pos, vec3.scale(away, cf.penetrationDepth + CLEARANCE_MARGIN)).map(round4);
    out.push({
      ...common,
      strategy: 'asymmetric_expand',
      nextPos,
      description: `Move "${offenderId}" to [${nextPos.join(', ')}] so that it clears ${pinId}.`,
      ops: [{ op: 'set_param', target: offenderId, pos: nextPos }],
    });
  }
  const sockets = group.map((cf) => nearestSocket(node, cf.pinPos));
  if (sockets.every(Boolean)) {
    const ops = group.map((cf, i) => ({ op: 'set_pin', pinId: cf.pinId, space: 'socket', socket: `${offenderId}.${sockets[i]}`, offset: [0, 0, 0] }));
    out.push({
      ...common,
      strategy: 'rebind_pin',
      ...(ops.length === 1 ? { socket: ops[0].socket } : { sockets: ops.map((op) => op.socket) }),
      description: `Fix ${pinId} to ${ops.map((op) => `"${op.socket}"`).join(', ')} so that it moves with "${offenderId}".`,
      ops,
    });
  }
  return out;
}

/** Constraints and pins of `candidate` that point at objects that do not exist, unless they already did before. */
function danglingRemedy(before, candidate) {
  const ids = new Set(Object.keys(candidate.base));
  const dangling = (ir) => {
    const known = new Set(Object.keys(ir.base));
    return ir.layout.constraints.filter((c) => validateConstraint(c, known).some((p) => p.code === 'UNKNOWN_REFERENCE'));
  };
  const old = new Set(dangling(before).map(stableStringify));
  const constraintIndices = dangling(candidate)
    .filter((c) => !old.has(stableStringify(c)))
    .map((c) => candidate.layout.constraints.indexOf(c))
    .reverse(); // from the last to the first, so that each removal leaves the other indices alone
  const pinIds = Object.values(candidate.pins)
    .filter((pin) => (pin.target !== undefined && !ids.has(pin.target)) || (pin.space === 'socket' && !resolveReference(pin.socket, ids).ok))
    .map((pin) => pin.id);
  if (constraintIndices.length + pinIds.length === 0) return [];
  return [{
    strategy: 'remove_constraint',
    conflictCode: 'UNKNOWN_REFERENCE',
    constraintIndices,
    pinIds,
    description: `Remove ${constraintIndices.length} constraint(s) and ${pinIds.length} pin(s) that refer to missing objects.`,
    ops: [...constraintIndices.map((index) => ({ op: 'remove_constraint', index })), ...pinIds.map((pinId) => ({ op: 'remove_pin', pinId }))],
  }];
}

/** [conflict, remedy] pairs for the blocking conflicts of a plan. They are suggestions; the caller tries each one. */
function suggestRemedies(conflicts, before, candidate, nodes) {
  const out = [];
  const blocking = conflicts.filter(isBlocking);
  const byOffender = Map.groupBy(blocking.filter((cf) => cf.code === 'PIN_CLEARANCE_VIOLATION'), (cf) => cf.offenderId);
  for (const [offenderId, group] of byOffender) {
    for (const remedy of clearanceRemedies(group, offenderId, before, candidate, nodes[offenderId])) out.push([group[0], remedy]);
  }
  const lost = blocking.find((cf) => cf.code === 'UNKNOWN_REFERENCE');
  if (lost) for (const remedy of danglingRemedy(before, candidate)) out.push([lost, remedy]);
  return out;
}

// ---------------------------------------------------------------------------
// Plan, apply, undo
// ---------------------------------------------------------------------------
/** What an edit changed, found by comparing the two results rather than by guessing from the operations. */
function compareResults(before, after, beforeIR, afterIR, saves) {
  const ids = Object.keys(afterIR.base).sort();
  const differs = (id, pick) => stableStringify(pick(before, beforeIR, id)) !== stableStringify(pick(after, afterIR, id));
  const placement = ({ solved, meshes }, ir, id) => {
    const node = solved.resolvedNodes[id];
    return node && [node.matrix, node.localBounds, node.worldBounds, ir.base[id].collidable, ir.base[id].allowOverlap, meshes.has(id)];
  };
  const geometryRebuilt = ids.filter((id) => before.shapes.get(id) !== after.shapes.get(id));
  const rebuilt = new Set(geometryRebuilt);
  const collisionRebuilt = [...new Set([...ids, ...Object.keys(beforeIR.base)])]
    .filter((id) => rebuilt.has(id) || !Object.hasOwn(afterIR.base, id) || differs(id, placement))
    .sort();
  return {
    geometryRebuilt,
    geometryUnchanged: ids.filter((id) => !rebuilt.has(id)),
    materialsUpdated: ids.filter((id) => differs(id, (_, ir) => [ir.base[id]?.material, ir.base[id]?.layer])),
    collisionRebuilt,
    savesAffected: (saves ?? []).filter((s) => collisionRebuilt.includes(s.anchorId)).map((s) => s.id ?? s.anchorId),
  };
}

/** Run a patch on a canonical document. `baseline` is the solved document before the patch. */
function plan(ir, beforeHash, patch, context, baseline, withRemedies) {
  const ops = readOps(patch);
  const patchId = patch.id ?? `patch_${ir.revision + 1}_${beforeHash.slice(-6)}`;

  const edited = clone(ir);
  for (const o of ops) runOp(edited, o);
  const candidateIR = parseIR(edited); // every value an operation wrote is checked here, like any other input
  const restore = restoreRecord(ir, candidateIR);
  candidateIR.revision = ir.revision + 1;
  candidateIR.patches.push({
    id: patchId,
    baseRevision: ir.revision,
    appliedRevision: candidateIR.revision,
    description: patch.description ?? null,
    ops,
  });

  const result = solveIRIncremental(ir, candidateIR, baseline, context);
  const resolvedScene = publicResult(result);
  const known = conflictDepths(publicResult(baseline).conflicts);
  const conflicts = resolvedScene.conflicts.map((c) => {
    const depth = known.get(conflictSignature(c));
    const worsened = depth !== undefined && conflictDepth(c).some((v, i) => v > depth[i] + 1e-4);
    return { ...c, preExisting: depth !== undefined, ...(worsened ? { worsened } : {}), remediations: [] };
  });
  const ok = !conflicts.some(isBlocking);

  const remediations = [];
  if (!ok && withRemedies) {
    // Trying a fix solves the whole document again, so a large document gets fewer tries.
    const tries = Math.min(MAX_REMEDIES, Math.floor((context.maxWork ?? Infinity) / solveWork(candidateIR)));
    for (const [conflict, { ops: fix, ...remedy }] of suggestRemedies(conflicts, ir, candidateIR, resolvedScene.resolvedNodes).slice(0, tries)) {
      const suggestedPatch = { baseRevision: ir.revision, description: remedy.description, ops: [...ops, ...fix] };
      let works = false;
      try {
        works = plan(ir, beforeHash, suggestedPatch, context, baseline, false).ok;
      } catch { /* a remedy that cannot even run is not worth suggesting */ }
      if (!works) continue;
      conflict.remediations.push({ ...remedy, suggestedPatch });
      remediations.push({ ...remedy, suggestedPatch });
    }
  }

  const afterHash = canonicalJsonHash(candidateIR);
  return {
    ok,
    baseRevision: ir.revision,
    nextRevision: candidateIR.revision,
    beforeHash,
    afterHash,
    ...compareResults(baseline, result, ir, candidateIR, context.saves),
    conflicts,
    remediations,
    inversePatch: {
      kind: 'inverse',
      patchId,
      fromRevision: candidateIR.revision,
      toRevision: ir.revision,
      expectedBeforeHash: afterHash,
      restoredHash: beforeHash,
      restore,
    },
    resolvedScene,
    candidateIR,
  };
}

/**
 * Try a patch without changing `ir`. The result lists what would be rebuilt, the conflicts with fixes that were tried
 * and work, the edited document and the record that undoes the edit. `ok` is false when the patch adds an error or
 * makes one worse; errors that were there before do not block an edit.
 */
export function planPatch(ir, patch, buildContext = {}) {
  const context = checkContext(buildContext);
  const doc = parseIR(ir);
  const beforeHash = canonicalJsonHash(doc);
  readOps(patch);
  if (patch.baseRevision !== undefined && patch.baseRevision !== doc.revision) {
    return {
      ok: false,
      baseRevision: doc.revision,
      nextRevision: doc.revision,
      beforeHash,
      afterHash: beforeHash,
      geometryRebuilt: [],
      geometryUnchanged: Object.keys(doc.base).sort(),
      materialsUpdated: [],
      collisionRebuilt: [],
      savesAffected: [],
      conflicts: [{
        code: 'REVISION_MISMATCH',
        severity: 'error',
        expectedRevision: doc.revision,
        receivedRevision: patch.baseRevision,
        message: `Patch baseRevision (${patch.baseRevision}) does not match the document revision (${doc.revision})`,
        remediations: [],
      }],
      remediations: [],
      inversePatch: null,
      resolvedScene: null,
      candidateIR: null,
    };
  }
  return plan(doc, beforeHash, patch, context, solveIR(doc, context), true);
}

/** Apply a patch when its plan is ok. `ir` is never changed; a refused patch returns it as it was with `ok: false`. */
export function applyPatch(ir, patch, buildContext = {}) {
  const result = planPatch(ir, patch, buildContext);
  return {
    ok: result.ok,
    ir: result.ok ? result.candidateIR : ir,
    inversePatch: result.ok ? result.inversePatch : null,
    conflicts: result.ok ? [] : result.conflicts,
    remediations: result.remediations,
    plan: result,
  };
}

/** Undo an applied patch with its `inversePatch`. The result has exactly the hash the document had before the patch. */
export function undoPatch(ir, inversePatch) {
  if (inversePatch?.kind !== 'inverse' || !isObject(inversePatch.restore)) {
    throw new TypeError('undoPatch needs the inversePatch that applyPatch or planPatch returned');
  }
  const { patchId, fromRevision, toRevision, expectedBeforeHash, restoredHash, restore } = inversePatch;
  const doc = parseIR(ir);
  const beforeHash = canonicalJsonHash(doc);
  const refuse = (error) => ({ ok: false, ir, beforeHash, afterHash: beforeHash, exactMatch: false, error });
  if (fromRevision !== doc.revision) {
    return refuse(`Cannot undo patch "${patchId}": it led to revision ${fromRevision}, the document is at revision ${doc.revision}`);
  }
  if (beforeHash !== expectedBeforeHash) {
    return refuse(`Cannot undo patch "${patchId}": the document (${beforeHash}) is not the one the patch produced (${expectedBeforeHash})`);
  }
  for (const layer of ['base', 'pins', 'tombstones']) {
    for (const [id, value] of Object.entries(restore[layer] ?? {})) {
      if (value === null) delete doc[layer][id];
      else doc[layer][id] = clone(value);
    }
  }
  if (restore.constraints) doc.layout.constraints = clone(restore.constraints);
  doc.patches.pop();
  doc.revision = toRevision;
  const afterHash = canonicalJsonHash(doc);
  if (afterHash !== restoredHash) return refuse(`Cannot undo patch "${patchId}": its restore record does not lead back to ${restoredHash}`);
  return { ok: true, ir: doc, beforeHash, afterHash, exactMatch: true };
}

// ============================================================================
// ANCHOR-RELATIVE SAVE CONTINUITY (Survives bridge widening, shifting, rotation)
// ============================================================================
/**
 * Extract canonical anchor surface frames from `solveConstraints().resolvedNodes`.
 */
function extractAnchors(resolvedNodes) {
  const anchors = {};
  for (const [id, node] of Object.entries(resolvedNodes || {})) {
    if (node.spanFrame) {
      const sf = node.spanFrame;
      anchors[id] = {
        id,
        center: [...sf.deckTopCenter],
        right: [...sf.right],
        forward: [...sf.forward],
        up: [...sf.up],
        width: sf.width,
        length: sf.length,
        height: sf.thickness,
      };
    } else if (node.obb) {
      const obb = node.obb;
      const topCenter = vec3.add(obb.center, vec3.scale(obb.axes[1], obb.halfExtents[1]));
      anchors[id] = {
        id,
        center: topCenter,
        right: [...obb.axes[0]],
        forward: [...obb.axes[2]],
        up: [...obb.axes[1]],
        width: obb.halfExtents[0] * 2,
        length: obb.halfExtents[2] * 2,
        height: obb.halfExtents[1] * 2,
      };
    }
  }
  return anchors;
}

function normalizeAnchorList(anchors) {
  if (!anchors) return [];
  if (Array.isArray(anchors)) return anchors;
  // Also accept resolvedNodes directly if values have obb/spanFrame instead of width/length
  const vals = Object.values(anchors);
  if (vals.length > 0 && vals[0] && (vals[0].spanFrame || vals[0].obb) && vals[0].width === undefined) {
    return Object.values(extractAnchors(anchors));
  }
  return vals;
}

function normalizeAnchorFrame(a) {
  const up = a.up ?? [0, 1, 0];
  let right = a.right;
  let forward = a.forward;
  if (!right || !forward) {
    const yaw = a.yaw ?? 0;
    right = [Math.cos(yaw), 0, -Math.sin(yaw)];
    forward = [Math.sin(yaw), 0, Math.cos(yaw)];
  }
  const center = a.center ?? a.deckTopCenter ?? a.pos ?? [0, 0, 0];
  const width = a.width ?? (a.halfWidth !== undefined ? a.halfWidth * 2 : 1);
  const length = a.length ?? (a.halfLength !== undefined ? a.halfLength * 2 : 1);
  return { id: a.id, center, right, forward, up, width, length };
}

/**
 * Save an entity's world position relative to the best matching semantic anchor surface
 * as `{ anchorId, localUV: [u, v], heightOffset, edgeOffset }`.
 */
export function saveEntityAnchor(entityWorldPos, anchors) {
  const list = normalizeAnchorList(anchors).map(normalizeAnchorFrame);
  if (list.length === 0) {
    throw new Error('saveEntityAnchor requires at least one anchor');
  }

  let bestContaining = null;
  let bestContainingScore = Infinity;
  let bestNearest = null;
  let bestNearestDist = Infinity;

  for (const a of list) {
    const d = vec3.sub(entityWorldPos, a.center);
    const lx = vec3.dot(d, a.right);
    const lz = vec3.dot(d, a.forward);
    const ly = vec3.dot(d, a.up);

    const halfW = a.width * 0.5;
    const halfL = a.length * 0.5;
    const u = lx / Math.max(a.width, 1e-6) + 0.5;
    const v = lz / Math.max(a.length, 1e-6) + 0.5;
    const inside = u >= -1e-4 && u <= 1 + 1e-4 && v >= -1e-4 && v <= 1 + 1e-4;

    const edgeOffX = lx > halfW ? lx - halfW : (lx < -halfW ? lx + halfW : 0);
    const edgeOffZ = lz > halfL ? lz - halfL : (lz < -halfL ? lz + halfL : 0);
    const rec = {
      anchorId: a.id,
      localUV: [u, v],
      heightOffset: ly,
      edgeOffset: [edgeOffX, edgeOffZ],
      savedWidth: a.width,
      savedLength: a.length,
      worldPos: Array.from(entityWorldPos),
    };

    if (inside) {
      const score = Math.abs(ly);
      if (score < bestContainingScore) {
        bestContainingScore = score;
        bestContaining = rec;
      }
    }

    // Clamped distance to anchor footprint
    const cx = Math.max(-halfW, Math.min(halfW, lx));
    const cz = Math.max(-halfL, Math.min(halfL, lz));
    const dist = Math.hypot(lx - cx, ly, lz - cz);
    if (dist < bestNearestDist) {
      bestNearestDist = dist;
      bestNearest = rec;
    }
  }

  return bestContaining ?? bestNearest;
}

/**
 * Reproject a saved anchor-relative record smoothly onto updated anchors (e.g., after a
 * bridge widens asymmetrically, moves, or changes deck elevation!).
 * Preserves UV proportions inside [0, 1] and exact metric distance from the nearest edge outside [0, 1].
 */
export function restoreEntityAnchor(saveRecord, updatedAnchors, opts = {}) {
  const list = normalizeAnchorList(updatedAnchors).map(normalizeAnchorFrame);
  const anchor = list.find((a) => a.id === saveRecord.anchorId);
  if (!anchor) {
    return {
      ok: false,
      anchorId: saveRecord.anchorId,
      pos: saveRecord.worldPos ? [...saveRecord.worldPos] : [0, 0, 0],
      localUV: [...saveRecord.localUV],
      heightOffset: saveRecord.heightOffset,
      delta: [0, 0, 0],
      reprojected: false,
      reason: `Anchor "${saveRecord.anchorId}" not found in updatedAnchors`,
    };
  }

  let [u, v] = saveRecord.localUV;
  let lx, lz;
  if (opts.clampToDeck) {
    const margin = opts.edgeMarginUV ?? 0.05;
    u = Math.max(margin, Math.min(1 - margin, u));
    v = Math.max(0, Math.min(1, v));
    lx = (u - 0.5) * anchor.width;
    lz = (v - 0.5) * anchor.length;
  } else {
    const halfW = anchor.width * 0.5;
    const halfL = anchor.length * 0.5;
    if (u < 0) {
      const offX = saveRecord.edgeOffset ? saveRecord.edgeOffset[0]
        : (saveRecord.savedWidth != null ? u * saveRecord.savedWidth : u * anchor.width);
      lx = -halfW + offX;
    } else if (u > 1) {
      const offX = saveRecord.edgeOffset ? saveRecord.edgeOffset[0]
        : (saveRecord.savedWidth != null ? (u - 1) * saveRecord.savedWidth : (u - 1) * anchor.width);
      lx = halfW + offX;
    } else {
      lx = (u - 0.5) * anchor.width;
    }

    if (v < 0) {
      const offZ = saveRecord.edgeOffset ? saveRecord.edgeOffset[1]
        : (saveRecord.savedLength != null ? v * saveRecord.savedLength : v * anchor.length);
      lz = -halfL + offZ;
    } else if (v > 1) {
      const offZ = saveRecord.edgeOffset ? saveRecord.edgeOffset[1]
        : (saveRecord.savedLength != null ? (v - 1) * saveRecord.savedLength : (v - 1) * anchor.length);
      lz = halfL + offZ;
    } else {
      lz = (v - 0.5) * anchor.length;
    }
  }
  const ly = saveRecord.heightOffset ?? 0;

  const pos = [
    anchor.center[0] + anchor.right[0] * lx + anchor.forward[0] * lz + anchor.up[0] * ly,
    anchor.center[1] + anchor.right[1] * lx + anchor.forward[1] * lz + anchor.up[1] * ly,
    anchor.center[2] + anchor.right[2] * lx + anchor.forward[2] * lz + anchor.up[2] * ly,
  ];
  const prev = saveRecord.worldPos ?? pos;
  const delta = [pos[0] - prev[0], pos[1] - prev[1], pos[2] - prev[2]];

  const outU = (u < 0 || u > 1) ? lx / Math.max(anchor.width, 1e-6) + 0.5 : u;
  const outV = (v < 0 || v > 1) ? lz / Math.max(anchor.length, 1e-6) + 0.5 : v;

  return {
    ok: true,
    anchorId: anchor.id,
    pos,
    localUV: [outU, outV],
    heightOffset: ly,
    delta,
    reprojected: true,
  };
}
