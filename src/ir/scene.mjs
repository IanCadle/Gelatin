// The one pipeline behind planning, checking, stills and scene building:
// canonical document -> real meshes -> constraint solver -> problems and, when wanted, a drawable scene.

import { resolveUniquePickId, sourceTag } from '../core/index.mjs';
import { solveConstraints } from '../constraints/index.mjs';
import { anchorNode, constraintNodes, parseIR, SPAN_PARAMS, spanParamKey, socketHost } from './document.mjs';
import { buildEntryMesh, estimateEntryWork, geometryKey, resolveGeneratorName } from './generators.mjs';
import { materialProblems } from './material.mjs';
import { createOverlapTest, isDrawable } from './mesh-check.mjs';
import { didYouMean, isObject, problem } from './util.mjs';

const isGround = (entry) => entry.isGround ?? (resolveGeneratorName(entry.generator) === 'terrainMesh' || entry.layer === 'water');

/** Throws when building and checking this many triangles at once would go over `maxWork`. */
function checkWork(base, maxWork) {
  if (maxWork === undefined) return;
  const costs = Object.values(base).map((e) => [e.id, estimateEntryWork(e)]).sort((a, b) => b[1] - a[1]);
  const total = costs.reduce((sum, [, cost]) => sum + cost, 0);
  if (total <= maxWork) return;
  const top = costs.slice(0, 3).map(([id, cost]) => `"${id}" (~${Math.round(cost / 1000)}k)`).join(', ');
  throw Object.assign(new RangeError(
    `The document needs about ${Math.round(total / 1000)}k triangles of work, the limit is ${Math.round(maxWork / 1000)}k. Heaviest: ${top}. Lower their segments, resolution, teeth or text length, or split the request.`,
  ), { code: 'WORK_LIMIT_EXCEEDED' });
}

/** What the solver needs to know about a constraint, with the span values read from their owner, the base entry. */
function solverConstraint(c, base, meshes) {
  const out = { ...c };
  // Whole ids win over "node.socket", so ids with a dot work: hand anchors over as { node, socket }.
  for (const key of c.kind === 'span' ? ['from', 'to'] : c.kind === 'facing' ? ['target'] : []) {
    if (typeof c[key] !== 'string') continue;
    const node = anchorNode(c[key], base);
    out[key] = node === c[key] ? { node } : { node, socket: c[key].slice(node.length + 1) };
  }
  if (c.kind === 'span' && Object.hasOwn(base, c.subject)) {
    const entry = base[c.subject];
    const size = meshes.get(c.subject)?.bounds.size;
    for (const key of SPAN_PARAMS) out[key] = entry.params[spanParamKey(entry, key)];
    if (size) {
      // The solver resets the scale of a span, so the size it works with already includes it.
      out.width = size[0] * Math.abs(entry.scale?.[0] ?? 1);
      out.deckThickness = size[1] * Math.abs(entry.scale?.[1] ?? 1);
    }
  }
  return out;
}

/** The mesh of a spanning object in the size the solver gave it, or null when its shape cannot take that size. */
function stretchToSpan(entry, mesh, size) {
  if ([0, 1, 2].every((k) => Math.abs(mesh.bounds.min[k] + size[k] / 2) < 1e-6 && Math.abs(mesh.bounds.max[k] - size[k] / 2) < 1e-6)) return mesh;
  if (resolveGeneratorName(entry.generator) !== 'bevelBox') return null;
  const [width, height, length] = size;
  return buildEntryMesh({ ...entry, params: { ...entry.params, width, height, length } }).mesh;
}

/**
 * Build, solve and inspect a canonical document.
 * Returns { solved, meshes, shapes, problems }: the solver result with its conflicts, the mesh of each object in its
 * final size, a key per object that changes when its shape does, and the problems of single objects.
 */
export function solveIR(ir, { env = {}, maxWork } = {}) {
  checkWork(ir.base, maxWork);
  const ids = Object.keys(ir.base).sort();
  const meshes = new Map();
  const shapes = new Map();
  const problems = [];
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
    problems.push(...materialProblems(entry.material, id, entry.layer));
    const mesh = meshes.get(id);
    return {
      id,
      pos: [...(entry.pos ?? [0, 0, 0])],
      rot: [...(entry.rot ?? [0, 0, 0])],
      scale: [...(entry.scale ?? [1, 1, 1])],
      bounds: mesh?.bounds,
      size: entry.size,
      params: { ...entry.params },
      sockets: { ...entry.sockets },
      gear: mesh?.gearMeta,
      // An object that could not be built and declares no size has no known extent, so it cannot collide.
      collidable: entry.collidable !== false && Boolean(mesh || entry.size || spanning.has(id)),
      allowOverlap: entry.allowOverlap === true || isGround(entry),
      ignorePinClearance: entry.ignorePinClearance === true,
    };
  });

  const pins = Object.keys(ir.pins).sort().map((id) => ir.pins[id]);
  const solved = solveConstraints(nodes, ir.layout.constraints.map((c) => solverConstraint(c, ir.base, meshes)), pins, env);

  for (const id of ids) {
    const node = solved.resolvedNodes[id];
    if (node.spanFrame && meshes.has(id)) {
      const size = node.localBounds.size;
      const mesh = stretchToSpan(ir.base[id], meshes.get(id), size);
      if (mesh) {
        meshes.set(id, mesh);
        shapes.set(id, `${shapes.get(id)}${JSON.stringify(size)}`);
      } else {
        solved.conflicts.push({
          code: 'SPAN_CANNOT_STRETCH',
          severity: 'error',
          subject: id,
          message: `"${id}" must span ${size[2].toFixed(3)}m, but a ${ir.base[id].generator} cannot be stretched to that length`,
          fixHint: 'Use a bevelBox for the span, or model the object at its full length and place it without a span constraint',
        });
      }
    }
    const { scale } = node;
    if (!node.matrix.every(Number.isFinite)) {
      problems.push(problem('NON_FINITE_VALUE', id, `Object "${id}" has NaN/Infinity in its transform`, 'Check pos, rot and scale'));
    } else if (scale.some((s) => Math.abs(s) < 1e-9)) {
      problems.push(problem('SCALE', id, `Object "${id}" has degenerate zero scale [${scale.join(', ')}]`, 'Use a non-zero scale on all 3 axes'));
    }
  }

  confirmOverlaps(solved, meshes);
  solved.conflicts.push(...pinConflicts(ir, pins, solved.resolvedNodes));
  for (const c of solved.conflicts) if (c.code === 'UNKNOWN_REFERENCE') c.fixHint ??= referenceHint(c, ir);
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
    return result !== 'none';
  });
}

function pinConflicts(ir, pins, nodes) {
  const out = [];
  const missing = (pin, target, what) => out.push({
    code: 'UNKNOWN_REFERENCE', severity: 'error', pinId: pin.id, target, message: `Pin "${pin.id}" references ${what}`,
  });
  const holder = new Map();
  for (const pin of pins) {
    if (!Object.hasOwn(ir.base, pin.target)) missing(pin, pin.target, `missing node "${pin.target}"`);
    if (pin.space === 'socket') {
      const host = socketHost(pin.socket);
      if (!Object.hasOwn(ir.base, host)) missing(pin, host, `a socket on missing node "${host}"`);
      else if (!Object.hasOwn(nodes[host].worldSockets, pin.socket.slice(host.length + 1))) missing(pin, pin.socket, `unknown socket "${pin.socket}"`);
    }
    if (pin.space === 'world' && pin.lock === false) continue; // only keeps a clearance, does not hold the object
    if (holder.has(pin.target)) {
      const first = holder.get(pin.target);
      out.push({
        code: 'DUPLICATE_PIN',
        severity: 'error',
        pinId: pin.id,
        target: pin.target,
        message: `Pins "${first}" and "${pin.id}" both hold "${pin.target}"`,
        fixHint: `Remove one of the two pins, or rebind "${first}" instead of adding a second pin`,
      });
    } else {
      holder.set(pin.target, pin.id);
    }
  }
  return out;
}

function referenceHint(conflict, ir) {
  const ids = Object.keys(ir.base);
  const c = ir.layout.constraints.find((x) => x.subject === conflict.subject && x.kind === conflict.kind);
  const wanted = conflict.pinId !== undefined ? [conflict.target] : c ? constraintNodes(c, ir.base) : [conflict.subject];
  const lost = wanted.find((id) => typeof id === 'string' && !Object.hasOwn(ir.base, id));
  if (lost === undefined) return 'Name a socket that exists on the target object';
  return `"${lost}" is not in base${didYouMean(lost, ids)}. Objects: ${ids.slice(0, 20).join(', ')}${ids.length > 20 ? ', …' : ''}`;
}

/** Problems in the form of solver conflicts, so that a plan lists both the same way. */
export const asConflicts = (problems) => problems
  .filter((p) => p.severity === 'error')
  .map(({ semanticId, ...p }) => ({ ...p, nodeId: semanticId }));

const CONTEXT_KEYS = ['env', 'saves', 'maxWork'];
export function checkContext(buildContext) {
  for (const k of Object.keys(buildContext ?? {})) {
    if (!CONTEXT_KEYS.includes(k)) throw new TypeError(`Unknown build context key "${k}"${didYouMean(k, CONTEXT_KEYS)}. Allowed keys: ${CONTEXT_KEYS.join(', ')}`);
  }
  return buildContext ?? {};
}

/** Scene objects for a solved canonical document. Objects that could not be built are left out. */
export function sceneFromSolved(ir, { solved, meshes }) {
  const usedPickIds = new Set();
  const objects = [];
  for (const [id, mesh] of meshes) {
    const entry = ir.base[id];
    const node = solved.resolvedNodes[id];
    const material = entry.material ?? { color: '#9aa4b0', roughness: 0.55 };
    const layer = entry.layer ?? material.layer ?? (material.transmission > 0.05 ? 'glass' : 'opaque');
    const tag = entry.sourceTag;
    objects.push({
      id,
      name: entry.name ?? id,
      pickId: resolveUniquePickId(id, usedPickIds),
      mesh,
      matrix: node.matrix,
      transform: { pos: [...node.pos], rot: [...node.rot], scale: [...node.scale] },
      bounds: node.localBounds,
      worldBounds: node.worldBounds,
      obb: node.obb,
      material,
      layer,
      generator: entry.generator,
      collidable: entry.collidable !== false,
      allowOverlap: entry.allowOverlap === true,
      ignorePinClearance: entry.ignorePinClearance === true,
      isGround: isGround(entry),
      floatingAllowed: entry.floatingAllowed === true,
      sourceTag: isObject(tag) ? tag : sourceTag(tag ?? id, { kind: entry.generator }),
    });
  }
  return {
    objects,
    environment: ir.meta.environment ?? 'coastal',
    camera: ir.meta.camera ?? null,
    conflicts: solved.conflicts,
  };
}

/**
 * Turn an IR document into a drawable scene { objects, environment, camera, conflicts }.
 * Throws when the document cannot be read or an object cannot be built. Layout problems do not stop a drawing: they are
 * listed in `conflicts`. Meshes are shared between scenes built from the same parameters, so treat them as read-only.
 */
export function materializeIRToScene(ir, buildContext = {}) {
  const doc = parseIR(ir);
  const result = solveIR(doc, checkContext(buildContext));
  const unbuilt = result.problems.filter((p) => !result.meshes.has(p.semanticId));
  if (unbuilt.length > 0) throw Object.assign(new Error(unbuilt.map((p) => `${p.code}: ${p.message}`).join('\n')), { code: unbuilt[0].code, fixHint: unbuilt[0].fixHint });
  return sceneFromSolved(doc, result);
}
