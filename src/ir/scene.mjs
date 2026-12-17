// The one pipeline behind planning, checking, stills and scene building:
// canonical document -> real meshes -> constraint solver -> problems and, when wanted, a drawable scene.

import { closestName, createScene, didYouMean, mat4, normalizeTransform, sourceTag, stableStringify, warnUnknownKeys } from '../core/index.mjs';
import { overlapSlack } from '../constraints/boxes.mjs';
import {
  CONSTRAINT_RULES, constraintTargets, resolveReference, solveConstraints, testObbOverlap, testObbPinClearance, validateConstraint,
} from '../constraints/index.mjs';
import { parseIR } from './document.mjs';
import { buildEntryMesh, estimateEntryWork, geometryKey, resolveGeneratorName, spanParams } from './generators.mjs';
import { materialProblems } from './material.mjs';
import { createOverlapTest, isDrawable } from './mesh-check.mjs';
import { clone, isObject, problem } from './util.mjs';

const CAMERA_KEYS = ['eye', 'target', 'up', 'fovDeg', 'fovY', 'near', 'far', 'yaw', 'pitch', 'distance', 'principalOffset', 'roll'];
const CAMERA_NAMES = { position: 'eye', pos: 'eye', lookAt: 'target', fov: 'fovDeg' };
const isVec2 = (v) => (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length === 2 && Array.prototype.every.call(v, Number.isFinite);
const isVec3 = (v) => (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length === 3 && Array.prototype.every.call(v, Number.isFinite);

/** What is wrong with a camera written as { eye, target, fovDeg, near, far, principalOffset, roll }. */
export function cameraProblems(camera) {
  if (!isObject(camera) || camera.view || camera.getCameraState) return []; // none, or one the viewer made
  const out = [];
  const bad = (message, fixHint, severity) => out.push(problem('CAMERA', 'camera', message, fixHint, severity));
  warnUnknownKeys(camera, CAMERA_KEYS, (code, text, key) => bad(`camera.${key} ${text}`, `Known settings: ${CAMERA_KEYS.join(', ')}`, 'warn'), CAMERA_NAMES);
  const { eye, target, fovDeg, fovY, near, far, principalOffset } = camera;
  for (const k of ['eye', 'target', 'up']) {
    if (camera[k] !== undefined && !isVec3(camera[k])) bad(`camera.${k} must be three finite numbers, got ${JSON.stringify(camera[k])}`, `Set camera.${k}: [x, y, z]`);
  }
  if (principalOffset !== undefined && !isVec2(principalOffset)) {
    bad(`camera.principalOffset must be two finite numbers, got ${JSON.stringify(principalOffset)}`, 'Set camera.principalOffset: [ox, oy]');
  }
  for (const k of ['yaw', 'pitch', 'distance', 'roll']) {
    if (camera[k] !== undefined && !Number.isFinite(camera[k])) {
      bad(`camera.${k} must be a finite number, got ${JSON.stringify(camera[k])}`, k === 'roll' ? 'Set camera.roll in radians' : 'Use eye and target instead');
    }
  }
  if (isVec3(eye) && Math.hypot(...eye.map((v, k) => v - (isVec3(target) ? target[k] : 0))) < 1e-6) {
    bad(`Camera eye and target are both at [${Array.from(eye).join(', ')}], so it looks nowhere`, 'Move camera.eye away from camera.target');
  }
  if (fovDeg !== undefined && !(fovDeg > 0 && fovDeg < 180)) bad(`Invalid camera.fovDeg ${fovDeg}`, 'Set camera.fovDeg between 10 and 120');
  if (fovY !== undefined && !(fovY > 0 && fovY < Math.PI)) bad(`Invalid camera.fovY ${fovY}`, 'Set camera.fovDeg instead, between 10 and 120');
  if (near !== undefined && !(near > 0 && near < Infinity)) bad(`Invalid camera near ${near}`, 'Set camera.near above 0');
  if (far !== undefined && !(far > (near ?? 0) && far < Infinity)) bad(`Invalid camera far ${far}`, 'Set camera.far above camera.near');
  return out;
}

const isGround = (entry) => entry.isGround ?? (resolveGeneratorName(entry.generator) === 'terrainMesh' || entry.layer === 'water');

const META_SETTINGS = ['environment', 'camera', 'giVolumes'];

const seconds = (work) => `${(work / 1e6).toFixed(1)}s`;

/** Rough cost of placing the objects of a document, in microseconds, when their meshes are already built. */
export const solveWork = (ir) => 700 * Object.keys(ir.base).length + 5 * Object.keys(ir.base).length ** 2 + 150 * ir.layout.constraints.length + 300 * Object.keys(ir.pins).length;

/** Throws when building, solving and checking a document would take more than `maxWork` microseconds, roughly. */
function checkWork(ir, maxWork) {
  if (maxWork === undefined) return;
  const costs = Object.values(ir.base).map((e) => [e.id, estimateEntryWork(e)]).sort((a, b) => b[1] - a[1]);
  const total = costs.reduce((sum, [, cost]) => sum + cost, solveWork(ir));
  if (total <= maxWork) return;
  if (solveWork(ir) > total / 2) {
    throw Object.assign(new RangeError(
      `The document would take about ${seconds(total)}, the limit is ${seconds(maxWork)}. It has ${ir.layout.constraints.length} constraints and ${Object.keys(ir.pins).length} pins; use fewer.`,
    ), { code: 'WORK_LIMIT_EXCEEDED' });
  }
  const top = costs.slice(0, 3).map(([id, cost]) => `"${id}" (${seconds(cost)})`).join(', ');
  throw Object.assign(new RangeError(
    `The document would take about ${seconds(total)}, the limit is ${seconds(maxWork)}. Heaviest: ${top}. Lower their segments, resolution, teeth or text length, or split the document.`,
  ), { code: 'WORK_LIMIT_EXCEEDED' });
}

/** The mesh of a spanning object in the size the solver gave it, or null when its shape cannot take that size. */
function stretchToSpan(entry, mesh, size) {
  const fits = ({ bounds }) => [0, 1, 2].every((k) => Math.abs(bounds.min[k] + size[k] / 2) < 1e-5 && Math.abs(bounds.max[k] - size[k] / 2) < 1e-5);
  if (fits(mesh)) return mesh;
  const params = spanParams(entry, size);
  const stretched = params && buildEntryMesh({ ...entry, params }).mesh;
  return stretched && fits(stretched) ? stretched : null;
}

/**
 * Build, solve and inspect a canonical document.
 * Returns { solved, meshes, shapes, problems }: the solver result with its conflicts, the mesh of each object in its
 * final size, a key per object that changes when its shape does, and the problems of single objects.
 */
export function solveIR(ir, { env = {}, maxWork } = {}) {
  checkWork(ir, maxWork);
  const ids = Object.keys(ir.base).sort();
  const meshes = new Map();
  const shapes = new Map();
  const problems = [];
  for (const key of Object.keys(ir.meta)) {
    const near = META_SETTINGS.includes(key) ? null : closestName(key, META_SETTINGS);
    if (near) problems.push(problem('UNKNOWN', null, `meta.${key} is read by nothing`, `Write it as meta.${near} if that is what you mean`, 'warn'));
  }
  if (ids.length === 0) problems.push(problem('EMPTY_SCENE', null, 'IR document has no objects', 'Add at least one entry to base'));

  const spanning = new Set(ir.layout.constraints.filter((c) => c.kind === 'span').map((c) => c.subject));
  const nodes = ids.map((id) => {
    const entry = ir.base[id];
    shapes.set(id, geometryKey(entry));
    try {
      const built = buildEntryMesh(entry);
      if (isDrawable(built.problems)) meshes.set(id, built.mesh);
      for (const p of built.problems) problems.push({ ...p, semanticId: id, message: `Object "${id}" ${p.message}` });
    } catch (err) {
      problems.push(problem(err.code, id, `Cannot build "${id}": ${err.message}`, err.fixHint));
    }
    problems.push(...materialProblems(entry.material, id));
    const mesh = meshes.get(id);
    return {
      id,
      pos: entry.pos,
      rot: [...(entry.rot ?? [0, 0, 0])],
      scale: [...(entry.scale ?? [1, 1, 1])],
      mesh,
      size: entry.size,
      params: { ...entry.params },
      sockets: { ...entry.sockets },
      gear: mesh?.gearMeta,
      // An object that could not be built and declares no size has no known extent, so it cannot collide.
      collidable: entry.collidable !== false && Boolean(mesh || entry.size || spanning.has(id)),
      allowOverlap: entry.allowOverlap === true || isGround(entry),
      isGround: isGround(entry) && entry.layer !== 'water',
      ignorePinClearance: entry.ignorePinClearance === true,
    };
  });

  const solved = solveConstraints(nodes, ir.layout.constraints, Object.values(ir.pins), env);

  for (const id of ids) {
    const node = solved.resolvedNodes[id];
    if (node.spanFrame && meshes.has(id)) {
      const { size } = node;
      const mesh = stretchToSpan(ir.base[id], meshes.get(id), size);
      if (ir.base[id].scale?.some((v) => v !== 1)) {
        problems.push(problem('SPAN_IGNORES_SCALE', id, `The scale of "${id}" has no effect, because its span sets its size`, 'Set width and height instead, and remove scale', 'warn'));
      }
      if (mesh) {
        meshes.set(id, mesh);
        shapes.set(id, `${shapes.get(id)}${JSON.stringify(size)}`);
      } else {
        solved.conflicts.push({
          code: 'SPAN_CANNOT_STRETCH',
          severity: 'error',
          subject: id,
          message: `"${id}" must span ${size[2].toFixed(3)}m, but a ${ir.base[id].generator} cannot be stretched to ${size.map((v) => (v || 0).toFixed(3)).join(' x ')}m`,
          fixHint: 'Use a bevelBox (or an extrude2D, along its depth) for the span, or model the object at its full length and place it without a span constraint',
        });
      }
    }
    const { scale } = node;
    if (!node.matrix.every(Number.isFinite)) {
      meshes.delete(id);
      problems.push(problem('NON_FINITE_VALUE', id, `Object "${id}" has NaN/Infinity in its transform`, 'Check pos, rot and scale'));
    } else if (scale.some((s) => Math.abs(s) < 1e-9)) {
      problems.push(problem('SCALE', id, `Object "${id}" has degenerate zero scale [${scale.join(', ')}]`, 'Use a non-zero scale on all 3 axes'));
    }
  }

  confirmOverlaps(solved, meshes);
  return { solved, meshes, shapes, problems };
}

// ---------------------------------------------------------------------------
// Connected-component incremental IR solve for planPatch()
// ---------------------------------------------------------------------------
const pairKey = (a, b) => JSON.stringify(a < b ? [a, b] : [b, a]);

function constraintNodeRefs(c, idSet) {
  const out = [];
  if (typeof c?.subject === 'string' && idSet.has(c.subject)) out.push(c.subject);
  for (const id of constraintTargets(c, idSet)) {
    if (idSet.has(id)) out.push(id);
  }
  return out;
}

function pinNodeRefs(pin, idSet) {
  const out = [];
  const subj = pin?.target ?? pin?.nodeId ?? pin?.id;
  if (typeof subj === 'string' && idSet.has(subj)) out.push(subj);
  if (pin?.space === 'socket' && pin.socket) {
    const ref = resolveReference(pin.socket, idSet);
    if (ref.nodeId && idSet.has(ref.nodeId)) out.push(ref.nodeId);
  }
  return out;
}

function bestSweepAxisNodes(nodes) {
  let sx = 0, sy = 0, sz = 0, sx2 = 0, sy2 = 0, sz2 = 0;
  const inv = 1 / nodes.length;
  for (let i = 0; i < nodes.length; i++) {
    const c = nodes[i].worldBounds.center;
    sx += c[0]; sy += c[1]; sz += c[2];
    sx2 += c[0] * c[0]; sy2 += c[1] * c[1]; sz2 += c[2] * c[2];
  }
  const vx = sx2 * inv - (sx * inv) ** 2;
  const vy = sy2 * inv - (sy * inv) ** 2;
  const vz = sz2 * inv - (sz * inv) ** 2;
  return vy > vx && vy >= vz ? 1 : vz > vx && vz > vy ? 2 : 0;
}

function constraintUsesGround(c, idSet) {
  if (!isObject(c)) return false;
  if (c.kind === 'ground') return true;
  const rule = CONSTRAINT_RULES[c.kind];
  if (!rule) return false;
  for (const field of Object.keys(rule.references)) {
    const ref = resolveReference(c[field], idSet);
    if (ref.point?.[1] === null) return true;
  }
  return false;
}

/**
 * Incrementally solve `candidateIR` against a solved `baseline` of `beforeIR` by partitioning the
 * constraint + socket-pin graph into connected components and re-building / re-solving ONLY components
 * affected by the patch, while preserving exact cross-component overlaps, pin clearances, diagnostics,
 * and constraint indices.
 */
export function solveIRIncremental(beforeIR, candidateIR, baseline, { env = {}, maxWork } = {}) {
  checkWork(candidateIR, maxWork);
  const candIds = Object.keys(candidateIR.base).sort();
  if (!baseline?.solved || candIds.length < 2 || baseline.solved.conflicts.some((c) => c.boxesOnly)) {
    return solveIR(candidateIR, { env, maxWork });
  }

  const beforeIds = Object.keys(beforeIR.base);
  const beforeIdSet = new Set(beforeIds);
  const candIdSet = new Set(candIds);
  const idToIdx = new Map(candIds.map((id, i) => [id, i]));

  // 1. Diff base entries, pins, and constraints to collect directly touched seed IDs.
  const dirtySeeds = new Set();
  const deletedIds = new Set();
  for (const id of beforeIds) {
    if (!candIdSet.has(id)) {
      deletedIds.add(id);
      dirtySeeds.add(id);
    } else if (stableStringify(beforeIR.base[id]) !== stableStringify(candidateIR.base[id])) {
      dirtySeeds.add(id);
    }
  }
  for (const id of candIds) {
    if (!beforeIdSet.has(id)) dirtySeeds.add(id);
  }

  const dirtyPins = new Set();
  const allPinIds = new Set([...Object.keys(beforeIR.pins), ...Object.keys(candidateIR.pins)]);
  for (const pinId of allPinIds) {
    const oldPin = Object.hasOwn(beforeIR.pins, pinId) ? beforeIR.pins[pinId] : null;
    const newPin = Object.hasOwn(candidateIR.pins, pinId) ? candidateIR.pins[pinId] : null;
    if (stableStringify(oldPin) !== stableStringify(newPin)) {
      dirtyPins.add(pinId);
      if (oldPin) for (const refId of pinNodeRefs(oldPin, beforeIdSet)) dirtySeeds.add(refId);
      if (newPin) for (const refId of pinNodeRefs(newPin, candIdSet)) dirtySeeds.add(refId);
    } else if (newPin) {
      // Unchanged pin referencing a deleted node
      const oldRefs = pinNodeRefs(oldPin, beforeIdSet);
      if (oldRefs.some((id) => deletedIds.has(id))) {
        dirtyPins.add(pinId);
        for (const refId of pinNodeRefs(newPin, candIdSet)) dirtySeeds.add(refId);
      }
    }
  }

  // Index-aware constraint matching so unchanged constraints preserve exact remapped constraintIndex
  const oldByKey = new Map();
  const oldConstraints = beforeIR.layout.constraints;
  const newConstraints = candidateIR.layout.constraints;
  for (let i = 0; i < oldConstraints.length; i++) {
    const key = stableStringify(oldConstraints[i]);
    if (!oldByKey.has(key)) oldByKey.set(key, [i]);
    else oldByKey.get(key).push(i);
  }
  const matchedOld = new Uint8Array(oldConstraints.length);
  const newToOldIdx = new Int32Array(newConstraints.length).fill(-1);
  const oldToNewIdx = new Map();
  for (let ni = 0; ni < newConstraints.length; ni++) {
    const key = stableStringify(newConstraints[ni]);
    const queue = oldByKey.get(key);
    if (queue && queue.length > 0) {
      const oi = queue.shift();
      matchedOld[oi] = 1;
      newToOldIdx[ni] = oi;
      oldToNewIdx.set(oi, ni);
    }
  }
  for (let ni = 0; ni < newConstraints.length; ni++) {
    const c = newConstraints[ni];
    if (newToOldIdx[ni] === -1) {
      for (const id of constraintNodeRefs(c, candIdSet)) dirtySeeds.add(id);
      for (const id of constraintNodeRefs(c, beforeIdSet)) dirtySeeds.add(id);
    } else if (deletedIds.size > 0) {
      const oldRefs = constraintNodeRefs(oldConstraints[newToOldIdx[ni]], beforeIdSet);
      if (oldRefs.some((id) => deletedIds.has(id))) {
        for (const id of constraintNodeRefs(c, candIdSet)) dirtySeeds.add(id);
      }
    }
  }
  for (let oi = 0; oi < oldConstraints.length; oi++) {
    if (!matchedOld[oi]) {
      const c = oldConstraints[oi];
      for (const id of constraintNodeRefs(c, beforeIdSet)) dirtySeeds.add(id);
      for (const id of constraintNodeRefs(c, candIdSet)) dirtySeeds.add(id);
    }
  }

  // If any ground object changed (and no custom sampleHeight), all ground-constrained nodes are affected.
  if (typeof env.sampleHeight !== 'function') {
    let groundChanged = false;
    for (const id of dirtySeeds) {
      const oldE = Object.hasOwn(beforeIR.base, id) ? beforeIR.base[id] : null;
      const newE = Object.hasOwn(candidateIR.base, id) ? candidateIR.base[id] : null;
      if ((oldE && isGround(oldE) && oldE.layer !== 'water') || (newE && isGround(newE) && newE.layer !== 'water')) {
        groundChanged = true;
        break;
      }
    }
    if (groundChanged) {
      for (const c of newConstraints) {
        if (constraintUsesGround(c, candIdSet) && typeof c.subject === 'string' && candIdSet.has(c.subject)) {
          dirtySeeds.add(c.subject);
        }
      }
    }
  }

  // 2. Partition candidateIR nodes into connected components via Union-Find.
  const nCount = candIds.length;
  const ufParent = new Int32Array(nCount);
  for (let i = 0; i < nCount; i++) ufParent[i] = i;
  const find = (x) => {
    let r = x;
    while (ufParent[r] !== r) r = ufParent[r];
    while (ufParent[x] !== r) { const p = ufParent[x]; ufParent[x] = r; x = p; }
    return r;
  };
  const unite = (a, b) => {
    const ra = find(a), rb = find(b);
    if (ra !== rb) ufParent[rb] = ra;
  };

  for (let i = 0; i < newConstraints.length; i++) {
    const refs = constraintNodeRefs(newConstraints[i], candIdSet);
    if (refs.length > 1) {
      const first = idToIdx.get(refs[0]);
      for (let k = 1; k < refs.length; k++) unite(first, idToIdx.get(refs[k]));
    }
  }
  for (const pin of Object.values(candidateIR.pins)) {
    const refs = pinNodeRefs(pin, candIdSet);
    if (refs.length > 1) {
      const first = idToIdx.get(refs[0]);
      for (let k = 1; k < refs.length; k++) unite(first, idToIdx.get(refs[k]));
    }
  }

  const dirtyRoots = new Set();
  for (const id of dirtySeeds) {
    const idx = idToIdx.get(id);
    if (idx !== undefined) dirtyRoots.add(find(idx));
  }

  // If any `isGround` node ended up in a dirty component (e.g. via a constraint on a dirty node),
  // also mark all ground-constrained components dirty when no custom sampleHeight overrides them.
  if (typeof env.sampleHeight !== 'function') {
    let dirtyGround = false;
    for (let i = 0; i < nCount; i++) {
      if (!dirtyRoots.has(find(i))) continue;
      const entry = candidateIR.base[candIds[i]];
      if (isGround(entry) && entry.layer !== 'water') { dirtyGround = true; break; }
    }
    if (dirtyGround) {
      for (const c of newConstraints) {
        if (constraintUsesGround(c, candIdSet) && typeof c.subject === 'string' && candIdSet.has(c.subject)) {
          dirtyRoots.add(find(idToIdx.get(c.subject)));
        }
      }
    }
  }

  const affectedIds = [];
  const unaffectedIds = [];
  for (let i = 0; i < nCount; i++) {
    if (dirtyRoots.has(find(i))) affectedIds.push(candIds[i]);
    else unaffectedIds.push(candIds[i]);
  }

  // If every component is affected, run standard full solve directly.
  if (unaffectedIds.length === 0) {
    return solveIR(candidateIR, { env, maxWork });
  }

  const affectedSet = new Set(affectedIds);
  const unaffectedSet = new Set(unaffectedIds);

  // 3. Reuse meshes/shapes/problems for unaffected components; build only affected components.
  const meshes = new Map();
  const shapes = new Map();
  const problems = [];
  for (const key of Object.keys(candidateIR.meta)) {
    const near = META_SETTINGS.includes(key) ? null : closestName(key, META_SETTINGS);
    if (near) problems.push(problem('UNKNOWN', null, `meta.${key} is read by nothing`, `Write it as meta.${near} if that is what you mean`, 'warn'));
  }

  for (const id of unaffectedIds) {
    if (baseline.meshes.has(id)) meshes.set(id, baseline.meshes.get(id));
    if (baseline.shapes.has(id)) shapes.set(id, baseline.shapes.get(id));
  }
  for (const p of baseline.problems) {
    if (p.semanticId !== null && unaffectedSet.has(p.semanticId)) problems.push(p);
  }

  const spanning = new Set(newConstraints.filter((c) => c.kind === 'span').map((c) => c.subject));
  const affectedNodes = affectedIds.map((id) => {
    const entry = candidateIR.base[id];
    shapes.set(id, geometryKey(entry));
    try {
      const built = buildEntryMesh(entry);
      if (isDrawable(built.problems)) meshes.set(id, built.mesh);
      for (const p of built.problems) problems.push({ ...p, semanticId: id, message: `Object "${id}" ${p.message}` });
    } catch (err) {
      problems.push(problem(err.code, id, `Cannot build "${id}": ${err.message}`, err.fixHint));
    }
    problems.push(...materialProblems(entry.material, id));
    const mesh = meshes.get(id);
    return {
      id,
      pos: entry.pos,
      rot: [...(entry.rot ?? [0, 0, 0])],
      scale: [...(entry.scale ?? [1, 1, 1])],
      mesh,
      size: entry.size,
      params: { ...entry.params },
      sockets: { ...entry.sockets },
      gear: mesh?.gearMeta,
      collidable: entry.collidable !== false && Boolean(mesh || entry.size || spanning.has(id)),
      allowOverlap: entry.allowOverlap === true || isGround(entry),
      isGround: isGround(entry) && entry.layer !== 'water',
      ignorePinClearance: entry.ignorePinClearance === true,
    };
  });

  // Collect affected constraints (tracking original index in candidateIR.layout.constraints) and affected pins.
  const affectedConstraints = [];
  const affectedConstraintOrigIndices = [];
  const affectedConstraintOrigSet = new Set();
  let needsGroundContext = false;
  for (let ni = 0; ni < newConstraints.length; ni++) {
    const c = newConstraints[ni];
    const subj = c?.subject;
    const isUnaffectedKnown = typeof subj === 'string' && unaffectedSet.has(subj) && newToOldIdx[ni] !== -1 &&
      !constraintNodeRefs(oldConstraints[newToOldIdx[ni]], beforeIdSet).some((id) => deletedIds.has(id));
    if (!isUnaffectedKnown) {
      affectedConstraints.push(c);
      affectedConstraintOrigIndices.push(ni);
      affectedConstraintOrigSet.add(ni);
      if (typeof env.sampleHeight !== 'function' && constraintUsesGround(c, candIdSet)) needsGroundContext = true;
    }
  }

  const affectedPins = [];
  const affectedPinIds = new Set();
  for (const pin of Object.values(candidateIR.pins)) {
    const subj = pin.target ?? pin.nodeId ?? pin.id;
    const isUnaffectedPin = !dirtyPins.has(pin.id) && (typeof subj === 'string' ? unaffectedSet.has(subj) : true);
    if (!isUnaffectedPin) {
      affectedPins.push(pin);
      affectedPinIds.add(pin.id);
    }
  }

  // Pass unchanged resolved nodes referenced by affected constraints/pins (plus read-only ground nodes when needed)
  // as read-only context so missing-subject or target-referencing constraints see existing targets accurately.
  const contextNodes = [];
  const contextIds = new Set();
  const addContextNode = (cid) => {
    if (contextIds.has(cid) || !unaffectedSet.has(cid)) return;
    const entry = candidateIR.base[cid];
    const resolved = baseline.solved.resolvedNodes[cid];
    if (!entry || !resolved) return;
    contextIds.add(cid);
    const mesh = baseline.meshes.get(cid);
    contextNodes.push({
      id: cid,
      pos: [...resolved.pos],
      rot: [...resolved.rot],
      scale: [...resolved.scale],
      mesh,
      size: [...resolved.size],
      params: { ...entry.params },
      sockets: { ...entry.sockets },
      gear: mesh?.gearMeta,
      collidable: false,
      allowOverlap: true,
      isGround: isGround(entry) && entry.layer !== 'water',
      ignorePinClearance: true,
    });
  };
  if (needsGroundContext) {
    for (const gid of unaffectedIds) {
      const entry = candidateIR.base[gid];
      if (!isGround(entry) || entry.layer === 'water') continue;
      addContextNode(gid);
    }
  }
  for (const c of affectedConstraints) {
    for (const cid of constraintNodeRefs(c, candIdSet)) addContextNode(cid);
  }
  for (const pin of affectedPins) {
    if (pin.space === 'socket' && typeof pin.socket === 'string') {
      const refId = resolveReference(pin.socket, candIdSet)?.nodeId;
      if (refId) addContextNode(refId);
    }
  }

  // 4. Solve ONLY affected components (with checkOverlaps disabled; cross-component overlaps run incrementally below).
  const subSolved = affectedNodes.length > 0 || affectedConstraints.length > 0 || affectedPins.length > 0
    ? solveConstraints(
        [...affectedNodes, ...contextNodes],
        affectedConstraints,
        affectedPins,
        { ...env, checkOverlaps: false },
      )
    : { resolvedNodes: {}, nodeList: [], sockets: {}, conflicts: [], diagnostics: [] };

  // Remap local constraint indices back to candidateIR.layout.constraints indices and strip pin-clearance conflicts (computed globally below).
  const subConflicts = [];
  for (const cf of subSolved.conflicts) {
    if (cf.code === 'PIN_CLEARANCE_VIOLATION') continue;
    if (cf.constraintIndex != null && cf.constraintIndex >= 0 && cf.constraintIndex < affectedConstraintOrigIndices.length) {
      subConflicts.push({ ...cf, constraintIndex: affectedConstraintOrigIndices[cf.constraintIndex] });
    } else {
      subConflicts.push(cf);
    }
  }

  // Stretch spans & validate matrices ONLY for affected nodes.
  for (const id of affectedIds) {
    const node = subSolved.resolvedNodes[id];
    if (node.spanFrame && meshes.has(id)) {
      const { size } = node;
      const mesh = stretchToSpan(candidateIR.base[id], meshes.get(id), size);
      if (candidateIR.base[id].scale?.some((v) => v !== 1)) {
        problems.push(problem('SPAN_IGNORES_SCALE', id, `The scale of "${id}" has no effect, because its span sets its size`, 'Set width and height instead, and remove scale', 'warn'));
      }
      if (mesh) {
        meshes.set(id, mesh);
        shapes.set(id, `${shapes.get(id)}${JSON.stringify(size)}`);
      } else {
        subConflicts.push({
          code: 'SPAN_CANNOT_STRETCH',
          severity: 'error',
          subject: id,
          message: `"${id}" must span ${size[2].toFixed(3)}m, but a ${candidateIR.base[id].generator} cannot be stretched to ${size.map((v) => (v || 0).toFixed(3)).join(' x ')}m`,
          fixHint: 'Use a bevelBox (or an extrude2D, along its depth) for the span, or model the object at its full length and place it without a span constraint',
        });
      }
    }
    const { scale } = node;
    if (!node.matrix.every(Number.isFinite)) {
      meshes.delete(id);
      problems.push(problem('NON_FINITE_VALUE', id, `Object "${id}" has NaN/Infinity in its transform`, 'Check pos, rot and scale'));
    } else if (scale.some((s) => Math.abs(s) < 1e-9)) {
      problems.push(problem('SCALE', id, `Object "${id}" has degenerate zero scale [${scale.join(', ')}]`, 'Use a non-zero scale on all 3 axes'));
    }
  }

  // 5. Merge resolvedNodes, nodeList, sockets, diagnostics, and unaffected conflicts.
  const resolvedNodes = {};
  const nodeList = new Array(nCount);
  const sockets = {};
  for (let i = 0; i < nCount; i++) {
    const id = candIds[i];
    const node = affectedSet.has(id) ? subSolved.resolvedNodes[id] : baseline.solved.resolvedNodes[id];
    resolvedNodes[id] = node;
    nodeList[i] = node;
    for (const sock of Object.values(node.worldSockets)) sockets[sock.id] = sock;
  }

  const diagnostics = [];
  for (const d of baseline.solved.diagnostics) {
    const owner = d.nodeId ?? d.subject ?? d.gearA;
    if (typeof owner === 'string' && unaffectedSet.has(owner)) diagnostics.push(d);
  }
  for (const d of subSolved.diagnostics) {
    if (d.nodeId && contextIds.has(d.nodeId)) continue;
    diagnostics.push(d);
  }

  const mergedConflicts = [];
  for (const cf of baseline.solved.conflicts) {
    if (cf.code === 'OBB_OVERLAP' || cf.code === 'PIN_CLEARANCE_VIOLATION') continue;
    if (cf.constraintIndex != null) {
      const mapped = oldToNewIdx.get(cf.constraintIndex);
      if (mapped !== undefined && !affectedConstraintOrigSet.has(mapped)) {
        mergedConflicts.push({ ...cf, constraintIndex: mapped });
      }
    } else if (cf.pinId != null) {
      if (Object.hasOwn(candidateIR.pins, cf.pinId) && !affectedPinIds.has(cf.pinId)) {
        mergedConflicts.push(cf);
      }
    } else {
      const owner = cf.subject ?? cf.nodeId ?? cf.gearA;
      if (typeof owner === 'string' && unaffectedSet.has(owner)) mergedConflicts.push(cf);
    }
  }
  mergedConflicts.push(...subConflicts);

  // 6. Incremental pin clearance checks across all pins & nodes.
  const skip = new Set();
  const sortedPins = Object.values(candidateIR.pins)
    .map((raw) => ({ ...raw, space: raw.space ?? (raw.socket !== undefined ? 'socket' : 'world') }))
    .sort((a, b) => (a.space === 'socket' ? 1 : 0) - (b.space === 'socket' ? 1 : 0) || (stableStringify(a) < stableStringify(b) ? -1 : 1));

  const baselinePinViolationsByPin = new Map();
  for (const cf of baseline.solved.conflicts) {
    if (cf.code !== 'PIN_CLEARANCE_VIOLATION') continue;
    const key = cf.pinId ?? cf.pinNodeId;
    if (!baselinePinViolationsByPin.has(key)) baselinePinViolationsByPin.set(key, [cf]);
    else baselinePinViolationsByPin.get(key).push(cf);
  }

  for (const pin of sortedPins) {
    const clearance = pin.clearanceRadius ?? 0;
    if (!(clearance > 0)) continue;
    const targetId = pin.target ?? pin.nodeId ?? pin.id;
    const hasNode = typeof targetId === 'string' && candIdSet.has(targetId);
    const reserves = pin.target === undefined && pin.nodeId === undefined && pin.worldPos !== undefined;
    if (!hasNode && !reserves) continue;
    const subject = hasNode ? targetId : null;
    const host = pin.space === 'socket' && pin.socket ? resolveReference(pin.socket, candIdSet).nodeId : null;
    if (pin.space === 'socket' && (!host || host === subject)) continue;

    const pinUnaffected = !dirtyPins.has(pin.id) && (subject === null || unaffectedSet.has(subject));
    if (pinUnaffected) {
      for (const cf of baselinePinViolationsByPin.get(pin.id ?? subject) ?? []) {
        if (unaffectedSet.has(cf.offenderId)) {
          skip.add(pairKey(subject, cf.offenderId));
          mergedConflicts.push(cf);
        }
      }
    }

    const node = subject !== null ? resolvedNodes[subject] : null;
    const at = pin.space === 'world' && pin.worldPos ? [...pin.worldPos] : node?.pos;
    if (!at) continue;
    const low = (node?.worldBounds.min[1] ?? at[1] - clearance) - clearance;
    const high = (node?.worldBounds.max[1] ?? at[1] + clearance) + clearance;
    const testTargets = pinUnaffected ? affectedIds : candIds;
    for (let i = 0; i < testTargets.length; i++) {
      const other = resolvedNodes[testTargets[i]];
      if (other.id === subject || other.id === host) continue;
      if (other.ignorePinClearance || other.collidable === false) continue;
      if (other.worldBounds.max[1] < low || other.worldBounds.min[1] > high) continue;
      const hit = testObbPinClearance(other.obb, at, clearance, { horizontalOnly: true });
      if (!hit.violated) continue;
      skip.add(pairKey(subject, other.id));
      const name = subject ?? pin.id;
      mergedConflicts.push({
        severity: 'error',
        code: 'PIN_CLEARANCE_VIOLATION',
        pinId: pin.id ?? subject,
        pinNodeId: name,
        offenderId: other.id,
        pinSpace: pin.space,
        pinPos: [...at],
        distance: hit.distance,
        requiredClearance: clearance,
        penetrationDepth: hit.penetrationDepth,
        penetrationVector: hit.penetrationVector,
        contactPoint: hit.contactPoint,
        message: `Node "${other.id}" violates clearance (${clearance.toFixed(3)}m) of ${pin.space}-pinned "${name}" (distance=${hit.distance.toFixed(3)}m, penetration=${hit.penetrationDepth.toFixed(3)}m)`,
      });
    }
  }

  for (const c of newConstraints) {
    if (CONSTRAINT_RULES[c?.kind]?.touches && typeof c.subject === 'string' && candIdSet.has(c.subject)) {
      for (const tid of constraintTargets(c, candIdSet)) skip.add(pairKey(c.subject, tid));
    }
  }
  for (const pin of sortedPins) {
    if (pin.space === 'socket' && pin.socket) {
      const subj = pin.target ?? pin.nodeId ?? pin.id;
      const host = resolveReference(pin.socket, candIdSet).nodeId;
      if (subj && host && candIdSet.has(subj) && candIdSet.has(host)) skip.add(pairKey(subj, host));
    }
  }

  // 7. Incremental cross-component SAP overlap detection + triangle confirmation ONLY on affected pairs.
  if (env.checkOverlaps !== false) {
    const newOverlapConflicts = [];
    const solid = nodeList.filter((n) => n.collidable !== false && !n.allowOverlap);
    if (solid.length >= 2) {
      const axis = bestSweepAxisNodes(solid);
      const a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
      const tolerance = env.overlapTolerance;
      const pad = tolerance != null && tolerance < 0 ? -tolerance : 0;
      const sortedSolid = [...solid].sort((a, b) => a.worldBounds.min[axis] - b.worldBounds.min[axis]);
      const found = [];
      for (let i = 0; i < sortedSolid.length; i++) {
        const na = sortedSolid[i];
        const { min, max } = na.worldBounds;
        const limit = max[axis] + pad;
        for (let j = i + 1; j < sortedSolid.length && sortedSolid[j].worldBounds.min[axis] < limit; j++) {
          const nb = sortedSolid[j];
          // Skip pairs where both nodes belong to unaffected components (already verified in baseline!)
          if (unaffectedSet.has(na.id) && unaffectedSet.has(nb.id)) continue;
          const other = nb.worldBounds;
          if (other.min[a1] >= max[a1] + pad || other.max[a1] <= min[a1] - pad ||
              other.min[a2] >= max[a2] + pad || other.max[a2] <= min[a2] - pad) continue;
          const [a, b] = idToIdx.get(na.id) < idToIdx.get(nb.id) ? [na, nb] : [nb, na];
          if (skip.has(pairKey(a.id, b.id))) continue;
          const hit = testObbOverlap(a.obb, b.obb, tolerance ?? overlapSlack(a.worldBounds, b.worldBounds));
          if (hit.overlaps) found.push({ a, b, hit });
        }
      }
      found.sort((p, q) => idToIdx.get(p.a.id) - idToIdx.get(q.a.id) || idToIdx.get(p.b.id) - idToIdx.get(q.b.id));
      for (const { a, b, hit } of found) {
        newOverlapConflicts.push({
          severity: 'error',
          code: 'OBB_OVERLAP',
          nodeA: a.id,
          nodeB: b.id,
          penetrationDepth: hit.penetrationDepth,
          penetrationVector: hit.penetrationVector,
          message: `Solid overlap between "${a.id}" and "${b.id}" (depth=${hit.penetrationDepth.toFixed(4)}m)`,
        });
      }
    }

    // Confirm real triangle overlaps only for newly affected pairs, then merge with preserved unaffected overlaps in sorted order.
    const tmpSolved = { resolvedNodes, conflicts: newOverlapConflicts };
    if (newOverlapConflicts.length > 0) confirmOverlaps(tmpSolved, meshes);

    const allOverlaps = [];
    for (const cf of baseline.solved.conflicts) {
      if (cf.code !== 'OBB_OVERLAP') continue;
      if (unaffectedSet.has(cf.nodeA) && unaffectedSet.has(cf.nodeB) && !skip.has(pairKey(cf.nodeA, cf.nodeB))) {
        allOverlaps.push(cf);
      }
    }
    allOverlaps.push(...tmpSolved.conflicts);
    allOverlaps.sort((p, q) => idToIdx.get(p.nodeA) - idToIdx.get(q.nodeA) || idToIdx.get(p.nodeB) - idToIdx.get(q.nodeB));
    mergedConflicts.push(...allOverlaps);
  }

  return {
    solved: { resolvedNodes, nodeList, sockets, conflicts: mergedConflicts, diagnostics },
    meshes,
    shapes,
    problems,
  };
}

/** Boxes may overlap where the shapes do not (a ring on a post). Keep only overlaps of real triangles. */
function confirmOverlaps(solved, meshes) {
  const test = createOverlapTest();
  const placed = new Map();
  const place = (id) => {
    if (!placed.has(id)) placed.set(id, { ...solved.resolvedNodes[id], mesh: meshes.get(id) });
    return placed.get(id);
  };
  solved.conflicts = solved.conflicts.filter((c) => {
    if (c.code !== 'OBB_OVERLAP' || !meshes.has(c.nodeA) || !meshes.has(c.nodeB)) return true;
    const result = test(place(c.nodeA), place(c.nodeB));
    if (result === 'coincident') c.coincident = true;
    if (result === 'unknown') {
      c.boxesOnly = true;
      c.message = `The boxes of "${c.nodeA}" and "${c.nodeB}" overlap (depth=${c.penetrationDepth.toFixed(4)}m). Too many parts are close together to compare the shapes of them all`;
    }
    return result !== 'none';
  });
}

/**
 * What else is wrong with a document that could not be read as a whole, so that everything can be fixed in one go: each
 * object and each constraint is looked at by itself. `skip` holds the ids that already have a problem.
 */
export function partProblems(ir, skip) {
  const ids = new Set(Object.keys(ir.base)), out = [];
  for (const entry of Object.values(ir.base)) {
    if (skip.has(entry.id)) continue;
    out.push(...materialProblems(entry.material, entry.id));
    try {
      buildEntryMesh(entry);
    } catch (err) {
      out.push(problem(err.code, entry.id, `Cannot build "${entry.id}": ${err.message}`, err.fixHint));
    }
  }
  const layout = ir.layout.constraints.filter(isObject).flatMap((c) => validateConstraint(c, ids));
  return { problems: out, conflicts: layout };
}

/** Problems in the form of solver conflicts, so that a plan lists both the same way. */
export const asConflicts = (problems) => problems
  .filter((p) => p.severity === 'error')
  .map(({ semanticId, ...p }) => ({ ...p, nodeId: semanticId }));

const CONTEXT_KEYS = ['env', 'saves', 'maxWork'];
export function checkContext(buildContext) {
  for (const k of Object.keys(buildContext ?? {})) {
    if (!CONTEXT_KEYS.includes(k)) throw new TypeError(`Unknown build context key "${k}".${didYouMean(k, CONTEXT_KEYS)} Allowed keys: ${CONTEXT_KEYS.join(', ')}`);
  }
  return buildContext ?? {};
}

/** The drawable scene of a solved canonical document. Objects that could not be built are left out. */
export function sceneFromSolved(ir, { solved, meshes }) {
  const scene = createScene(ir.meta.environment);
  for (const [id, mesh] of meshes) {
    const entry = ir.base[id];
    const node = solved.resolvedNodes[id];
    const tag = entry.sourceTag;
    const bundle = mesh?.__bundle;
    if (bundle && Array.isArray(bundle.objects)) {
      const objs = bundle.objects;
      for (let k = 0; k < objs.length; k++) {
        const sub = objs[k];
        const suf = sub.idSuffix;
        const subId = suf === '' ? id
          : typeof suf === 'string' && suf.length > 0 ? (/^[._-]/.test(suf) ? `${id}${suf}` : `${id}_${suf}`)
          : (objs.length === 1 ? id : `${id}_${k}`);
        const skel = sub.skeleton ?? sub.skin ?? bundle.skeleton ?? bundle.skin ?? null;
        const skinIndex = skel ? scene.addSkin(skel) : undefined;
        const tm = sub.transform
          ? { matrix: mat4.multiply(node.matrix, normalizeTransform(sub.transform, null, `object "${subId}"`).matrix, new Float32Array(16)) }
          : { pos: node.pos, rot: node.rot, scale: node.scale };
        const addOpts = {
          name: sub.name ?? (suf ? `${entry.name ?? id}${/^[._-]/.test(suf) ? suf : `_${suf}`}` : entry.name),
          ...tm,
          layer: sub.layer ?? entry.layer,
          allowOverlap: sub.allowOverlap ?? entry.allowOverlap,
          isGround: sub.isGround ?? isGround(entry),
          floatingAllowed: sub.floatingAllowed ?? entry.floatingAllowed,
          collidable: sub.collidable ?? entry.collidable,
          ignorePinClearance: sub.ignorePinClearance ?? entry.ignorePinClearance,
          sourceTag: isObject(tag) ? tag : sourceTag(tag ?? subId, { kind: entry.generator }),
        };
        if (skinIndex !== undefined) addOpts.skinIndex = skinIndex;
        if (sub.morphWeights != null) addOpts.morphWeights = sub.morphWeights;
        if (sub.renderOrder != null) addOpts.renderOrder = sub.renderOrder;
        if (sub.layerMask != null) addOpts.layerMask = sub.layerMask;
        if (sub.groups != null) addOpts.groups = sub.groups;
        const object = scene.add(subId, sub.mesh, sub.material ?? entry.material ?? { color: '#9aa4b0' }, addOpts);
        Object.assign(object, {
          generator: entry.generator,
          bounds: sub.mesh.bounds ?? node.localBounds,
          worldBounds: node.worldBounds,
          obb: node.obb,
          bundleParentId: id,
        });
      }
      continue;
    }
    const object = scene.add(id, mesh, entry.material ?? { color: '#9aa4b0' }, {
      name: entry.name,
      pos: node.pos,
      rot: node.rot,
      scale: node.scale,
      layer: entry.layer,
      allowOverlap: entry.allowOverlap,
      isGround: isGround(entry),
      floatingAllowed: entry.floatingAllowed,
      collidable: entry.collidable,
      ignorePinClearance: entry.ignorePinClearance,
      sourceTag: isObject(tag) ? tag : sourceTag(tag ?? id, { kind: entry.generator }),
    });
    Object.assign(object, {
      generator: entry.generator,
      bounds: node.localBounds,
      worldBounds: node.worldBounds,
      obb: node.obb,
    });
  }
  const giVolumes = Array.isArray(ir.giVolumes)
    ? ir.giVolumes
    : Array.isArray(ir.meta?.giVolumes)
      ? ir.meta.giVolumes
      : null;
  if (giVolumes && giVolumes.length > 0) {
    const toVolume = (v) => {
      if (v.min || !v.center || (!v.halfExtents && !v.size)) return v;
      const h = v.halfExtents ?? v.size.map((s) => s * 0.5);
      return { ...v, min: [v.center[0] - h[0], v.center[1] - h[1], v.center[2] - h[2]], max: [v.center[0] + h[0], v.center[1] + h[1], v.center[2] + h[2]] };
    };
    if (typeof scene.addGiVolume === 'function') {
      for (const v of giVolumes) scene.addGiVolume(toVolume(v));
    } else {
      scene.giVolumes = giVolumes.map((v) => clone(toVolume(v)));
    }
  }
  return Object.assign(scene, { camera: ir.meta.camera ?? null, conflicts: solved.conflicts });
}

/**
 * Turn an IR document into a drawable scene, made with createScene(), plus { camera, conflicts }.
 * Throws when the document cannot be read or an object cannot be built. Layout problems do not stop a drawing: they are
 * listed in `conflicts`. Meshes are shared between scenes built from the same parameters, so treat them as read-only.
 */
export function materializeIRToScene(ir, buildContext = {}) {
  const doc = parseIR(ir);
  const result = solveIR(doc, checkContext(buildContext));
  const unbuilt = result.problems.filter((p) => p.severity === 'error' && !result.meshes.has(p.semanticId));
  if (unbuilt.length > 0) throw Object.assign(new Error(unbuilt.map((p) => `${p.code}: ${p.message}`).join('\n')), { code: unbuilt[0].code, fixHint: unbuilt[0].fixHint });
  return sceneFromSolved(doc, result);
}
