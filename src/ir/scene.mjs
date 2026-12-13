// The one pipeline behind planning, checking, stills and scene building:
// canonical document -> real meshes -> constraint solver -> problems and, when wanted, a drawable scene.

import { closestName, createScene, didYouMean, sourceTag, warnUnknownKeys } from '../core/index.mjs';
import { solveConstraints, validateConstraint } from '../constraints/index.mjs';
import { parseIR } from './document.mjs';
import { buildEntryMesh, estimateEntryWork, geometryKey, resolveGeneratorName, spanParams } from './generators.mjs';
import { materialProblems } from './material.mjs';
import { createOverlapTest, isDrawable } from './mesh-check.mjs';
import { isObject, problem } from './util.mjs';

const CAMERA_KEYS = ['eye', 'target', 'up', 'fovDeg', 'fovY', 'near', 'far', 'yaw', 'pitch', 'distance'];
const CAMERA_NAMES = { position: 'eye', pos: 'eye', lookAt: 'target', fov: 'fovDeg' };
const isVec3 = (v) => (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length === 3 && Array.prototype.every.call(v, Number.isFinite);

/** What is wrong with a camera written as { eye, target, fovDeg, near, far }. */
export function cameraProblems(camera) {
  if (!isObject(camera) || camera.view || camera.getCameraState) return []; // none, or one the viewer made
  const out = [];
  const bad = (message, fixHint, severity) => out.push(problem('CAMERA', 'camera', message, fixHint, severity));
  warnUnknownKeys(camera, CAMERA_KEYS, (code, text, key) => bad(`camera.${key} ${text}`, `Known settings: ${CAMERA_KEYS.join(', ')}`, 'warn'), CAMERA_NAMES);
  const { eye, target, fovDeg, fovY, near, far } = camera;
  for (const k of ['eye', 'target', 'up']) {
    if (camera[k] !== undefined && !isVec3(camera[k])) bad(`camera.${k} must be three finite numbers, got ${JSON.stringify(camera[k])}`, `Set camera.${k}: [x, y, z]`);
  }
  for (const k of ['yaw', 'pitch', 'distance']) {
    if (camera[k] !== undefined && !Number.isFinite(camera[k])) bad(`camera.${k} must be a finite number, got ${JSON.stringify(camera[k])}`, 'Use eye and target instead');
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

const META_SETTINGS = ['environment', 'camera'];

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
