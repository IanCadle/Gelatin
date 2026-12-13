// @gelatin/engine/agent/linter — checks a scene, or a gelatin.ir.v1 document, for things that would look or act wrong.
//
// Reading, building and solving a document is the job of src/ir; this file reports what that pipeline found and then
// looks at the resulting scene: overlaps, support, pins, materials, lights, scatter layers, camera and framing.

import {
  closestName, COMPACT_SCATTER_BYTES, computeBounds, ENVIRONMENT_KEYS, ENVIRONMENT_PRESETS, findMaterial, MATERIAL_KEYS, MAX_CLUSTER_LIGHTS,
  normalizeEnvironment, normalizeTransform, parseColorLinear, REMOVED_ENVIRONMENT_KEYS, REMOVED_MATERIAL_KEYS,
  sourceTag as makeSourceTag, transformBounds,
} from '../core/index.mjs';
import { computeNodeOBB, CONSTRAINT_RULES, constraintTargets, resolveReference, testObbOverlap, testObbPinClearance } from '../constraints/index.mjs';
import { analyzeFieldGraph } from '../field/index.mjs';
import { IR_SCHEMA, isIRDocument, readIR } from '../ir/document.mjs';
import { layerOf, materialProblems } from '../ir/material.mjs';
import { createOverlapTest, isDrawable, meshProblems } from '../ir/mesh-check.mjs';
import { checkContext, sceneFromSolved, solveIR } from '../ir/scene.mjs';
import { didYouMean, isObject, nonFinitePath, problem } from '../ir/util.mjs';
import { analyzeCoverage, renderSoftware, unpackCompactScatter } from '../viewer/software.mjs';

const DEFAULT_BUDGETS = Object.freeze({ maxParts: 512, maxTriangles: 2_000_000, hoistThreshold: 20 });
const OPTION_KEYS = [
  'budgets', 'overlapTolerance', 'groundTolerance', 'floatThreshold', 'contactTolerance', 'groundY', 'hoistThreshold',
  'checkFraming', 'checkOverlaps', 'checkGrounding', 'renderWidth', 'renderHeight', 'camera', 'buildContext',
];
const DARK_ALBEDO = 0.008;
const BRIGHT_ALBEDO = 0.95;
// What defineMaterial() adds next to the field graph it compiles.
const FIELD_MATERIAL_KEYS = ['kind', 'height', 'hash', 'isDynamic', 'estimatedCost'];

const luminance = (rgb) => 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
const emittedLight = (mat) => {
  const rgb = parseColorLinear(mat?.emissive);
  return rgb ? luminance(rgb) * (mat.emissiveIntensity ?? 1) : 0;
};
const isVec3 = (v) => (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length === 3 && Array.prototype.every.call(v, Number.isFinite);
const fixed = (v) => v.map((x) => Number(x.toFixed(3))).join(', ');
const pairKey = (a, b) => JSON.stringify(a < b ? [a, b] : [b, a]);

function tagOf(tag, id, kind) {
  if (!tag) return makeSourceTag(id, { kind });
  if (typeof tag === 'string') return makeSourceTag(tag, { kind });
  return tag.semanticId ? tag : makeSourceTag(id, { file: tag.file ?? null, line: tag.line ?? null, kind: tag.kind ?? kind });
}

/**
 * Check a scene or an IR document. Returns { status, summary, diagnostics, coverage }; each diagnostic names the object
 * and what to change. Errors cannot be drawn or simulated correctly, warnings look wrong, hints are worth a look.
 */
export function lintScene(scene, opts = {}) {
  for (const k of Object.keys(opts)) {
    if (!OPTION_KEYS.includes(k)) throw new TypeError(`Unknown lintScene option "${k}"${didYouMean(k, OPTION_KEYS)}. Options: ${OPTION_KEYS.join(', ')}`);
  }
  const lint = {
    opts,
    budgets: { ...DEFAULT_BUDGETS, ...opts.budgets },
    diagnostics: [],
    tags: new Map(),
    add(severity, code, semanticId, message, fixHint, sourceTag) {
      this.report(problem(code, semanticId, message, fixHint, severity), sourceTag);
    },
    report({ severity, code, semanticId, message, fixHint }, sourceTag) {
      const tag = sourceTag ?? this.tags.get(semanticId) ?? (semanticId === null ? null : makeSourceTag(semanticId));
      this.diagnostics.push({ severity, code, semanticId, sourceTag: tag, message, fixHint });
    },
  };
  const context = checkContext(opts.buildContext);

  let view = null;
  if (isIRDocument(scene)) {
    view = viewOfDocument(scene, context, lint);
  } else {
    const shape = shapeProblem(scene);
    if (shape) lint.report(shape);
    else view = viewOfScene(scene, context, lint);
  }
  if (!view) return summarize(lint, 0, 0, null);

  const { objects } = view;
  let triangles = 0;
  for (const o of objects) {
    triangles += Math.floor((o.mesh?.indices?.length ?? 0) / 3);
    checkTransform(o, view.solved, lint);
  }
  if (objects.length > lint.budgets.maxParts) {
    lint.add('warn', 'BUDGET_PARTS_EXCEEDED', null, `Scene has ${objects.length} named parts (recommended limit ${lint.budgets.maxParts})`, 'Use scene.addScatter() for repeated foliage and props');
  }
  if (triangles > lint.budgets.maxTriangles) {
    lint.add('warn', 'BUDGET_TRIANGLES_EXCEEDED', null, `Scene has ${triangles} triangles (budget ${lint.budgets.maxTriangles})`, 'Lower SDF resolution or segment counts on background meshes');
  }

  const links = linksBetween(view);
  if (!view.solved) {
    const crowded = checkPins(view, links, lint);
    if (opts.checkOverlaps !== false) checkOverlaps(view, links, crowded, lint);
  }
  const ground = groundUnder(view, opts);
  if (opts.checkGrounding !== false) checkSupport(view, links, ground, lint);
  const layers = checkScatterLayers(view, ground, lint);
  checkMaterials(view, lint);
  checkEnvironment(view, lint);
  checkLights(view, lint);
  const coverage = checkCamera(view, lint) && opts.checkFraming !== false ? checkFraming(view, layers, lint) : null;
  return summarize(lint, objects.length, triangles, coverage);
}

function summarize({ diagnostics }, objectCount, triangleCount, coverage) {
  const count = (severity) => diagnostics.filter((d) => d.severity === severity).length;
  const errors = count('error');
  const warnings = count('warn');
  return {
    status: errors ? 'error' : warnings ? 'warn' : 'ok',
    summary: { errors, warnings, hints: count('hint'), total: diagnostics.length, objectCount, triangleCount, sceneCoveragePercent: coverage?.sceneCoveragePercent ?? null },
    diagnostics,
    coverage,
  };
}

// ---------------------------------------------------------------------------
// Input: both kinds become { scene, objects, constraints, pins, camera, sampleHeight, solved }
// ---------------------------------------------------------------------------
function shapeProblem(scene) {
  const example = `Provide a scene { objects: [...] } or an IR document { schema: "${IR_SCHEMA}", base: { ... } }`;
  if (scene === null || typeof scene !== 'object') {
    return problem('IR_INVALID_ROOT', null, `Expected a scene or IR object, got ${scene === null ? 'null' : typeof scene}`, example);
  }
  const list = Array.isArray(scene) ? scene : scene.objects ?? scene.nodes;
  const keys = Object.keys(scene);
  if (!Array.isArray(list) && keys.length > 0) {
    return problem('INVALID_SCENE_SHAPE', null, `Unrecognized document shape: found ${keys.join(', ')} but no "objects", "nodes" or IR "base".${keys.includes('meshes') ? ' Did you mean "objects"?' : ''}`, example);
  }
  if (scene.materials !== undefined && !Array.isArray(scene.materials)) {
    return problem('INVALID_SCENE_SHAPE', null, 'Scene "materials" must be an array', 'Use materials: [{ id, color, ... }] and refer to them by materialIndex');
  }
  return list?.length || scene.scatterLayers?.length ? null : problem('EMPTY_SCENE', null, 'Scene has no objects', 'Add at least one object with scene.add(id, mesh, material)');
}

function viewOfDocument(raw, context, lint) {
  const { ir, issues } = readIR(raw);
  issues.forEach((p) => lint.report(p));
  if (issues.length > 0) return null;
  const { overlapTolerance, checkOverlaps: wanted } = lint.opts;
  const env = { ...context.env, ...(overlapTolerance !== undefined ? { overlapTolerance } : {}), ...(wanted === false ? { checkOverlaps: false } : {}) };
  const result = solveIR(ir, { ...context, env });
  const scene = sceneFromSolved(ir, result);
  for (const o of scene.objects) lint.tags.set(o.id, o.sourceTag);
  result.problems.forEach((p) => lint.report(p));
  result.solved.conflicts.forEach((c) => lint.report(fromConflict(c)));
  for (const d of result.solved.diagnostics) {
    if (Object.hasOwn(LAYOUT_HINTS, d.kind)) lint.add('hint', d.kind.toUpperCase(), d.subject, d.message, LAYOUT_HINTS[d.kind]);
  }
  return {
    scene,
    solved: true,
    objects: scene.objects.map((o) => ({ ...o, source: o, valid: true, localBounds: o.bounds, pos: o.transform.pos, instances: null })),
    constraints: ir.layout.constraints,
    pins: Object.values(ir.pins),
    camera: lint.opts.camera ?? scene.camera,
    sampleHeight: context.env?.sampleHeight,
  };
}

// Notes of the solver about rules that hold, but may look wrong.
const LAYOUT_HINTS = {
  against_not_flush: 'Set alignYaw: true on the constraint, or turn the object, so that the two faces meet flat',
  span_abutment_delta_y: 'Set slopePitch: true on the span, or bring both ends to the same height',
};

/** A solver conflict as a diagnostic. Parts often touch or sit inside each other by design, so an overlap is a hint. */
function fromConflict(c) {
  const severity = c.severity ?? 'error';
  if (c.code === 'PIN_CLEARANCE_VIOLATION') {
    return problem(c.code, c.offenderId, c.message, `Move "${c.offenderId}" at least ${c.requiredClearance}m away from "${c.pinNodeId}"; planPatch() suggests how`, severity);
  }
  if (c.code === 'OBB_OVERLAP') return overlapProblem(c.nodeA, c.nodeB, c, c.coincident);
  const id = c.subject ?? c.nodeId ?? c.gearA ?? c.nodeA;
  return problem(c.code, typeof id === 'string' ? id : null, c.message, c.fixHint ?? 'Change or remove the constraint, or move one of the objects', severity);
}

function overlapProblem(a, b, { penetrationDepth, penetrationVector }, coincident) {
  return problem(
    'OBB_INTERPENETRATION', a,
    `${coincident ? 'Two copies in the same place' : 'Overlap'}: "${a}" and "${b}" (depth=${penetrationDepth.toFixed(4)}m)`,
    `Move "${b}" by [${fixed(penetrationVector)}], or set allowOverlap: true if this is intended`,
    coincident ? 'error' : 'hint',
  );
}

function viewOfScene(input, context, lint) {
  const scene = Array.isArray(input) ? { objects: input } : input;
  const meshChecks = new Map(); // scenes often draw one mesh many times
  const seen = new Set();
  const objects = [];
  (scene.objects ?? scene.nodes ?? []).forEach((raw, index) => {
    if (!isObject(raw)) {
      lint.add('error', 'INVALID_SCENE_SHAPE', null, `objects[${index}] must be an object, got ${JSON.stringify(raw)}`, 'Give { id, mesh, material }');
      return;
    }
    if (raw.visible === false) return;
    const id = String(raw.id ?? raw.name ?? `obj_${index}`);
    const material = isObject(raw.material) ? raw.material : findMaterial(scene, raw.materialIndex ?? raw.material);
    const sourceTag = tagOf(raw.sourceTag ?? material?.sourceTag, id, raw.generator ?? 'node');
    if (seen.has(id)) {
      lint.add('error', 'DUPLICATE', id, `Two objects have the id "${id}" (objects[${index}] is the second)`, 'Give each object its own id; picking, updates and constraints need it', sourceTag);
    } else {
      seen.add(id);
      lint.tags.set(id, sourceTag);
    }
    const { mesh } = raw;
    if (!meshChecks.has(mesh)) meshChecks.set(mesh, meshProblems(mesh));
    const found = meshChecks.get(mesh);
    for (const p of found) lint.report({ ...p, semanticId: id, message: `Object "${id}" ${p.message}` }, sourceTag);

    const placed = readTransform(raw, `Object "${id}"`, id, sourceTag, lint);
    const { pos, matrix } = placed ?? normalizeTransform();
    const localBounds = raw.bounds ?? mesh?.bounds ?? (isDrawable(found) ? computeBounds(mesh.positions) : boxBounds(raw.size));
    const layer = raw.layer ?? layerOf(material);
    objects.push({
      id, mesh, material, layer, sourceTag, matrix, pos, localBounds, source: raw,
      valid: Boolean(placed) && isDrawable(found),
      worldBounds: raw.worldBounds ?? transformBounds(localBounds, matrix),
      obb: raw.obb ?? computeNodeOBB(localBounds, matrix),
      instances: Array.isArray(raw.instances) && raw.instances.length > 0 ? raw.instances : null,
      fieldGraph: raw.fieldGraph,
      collidable: raw.collidable !== false,
      allowOverlap: raw.allowOverlap === true,
      ignorePinClearance: raw.ignorePinClearance === true,
      isGround: raw.isGround === true || raw.grounded === true || layer === 'water',
      floatingAllowed: raw.floatingAllowed === true,
    });
  });
  const pins = Array.isArray(scene.pins) ? scene.pins : Object.entries(scene.pins ?? {}).map(([id, pin]) => ({ id, ...pin }));
  return {
    scene,
    solved: false,
    objects,
    constraints: (scene.constraints ?? scene.layout?.constraints ?? []).filter(isObject),
    pins: pins.filter(isObject).map((pin) => ({ ...pin, target: pin.target ?? pin.nodeId ?? pin.id })),
    camera: lint.opts.camera ?? scene.camera,
    sampleHeight: context.env?.sampleHeight ?? scene.sampleHeight,
  };
}

/** The transform of an object or instance, read as the engine does, or null after reporting why it cannot be read. */
function readTransform(raw, name, id, sourceTag, lint) {
  try {
    return normalizeTransform(raw.matrix ? { matrix: raw.matrix } : raw.transform ?? raw, null, name);
  } catch (err) {
    const t = raw.transform ?? raw;
    const broken = nonFinitePath([raw.matrix, t.pos, t.rot, t.quat, t.scale], 'transform');
    lint.add('error', broken ? 'NON_FINITE_VALUE' : 'INVALID_TRANSFORM', id, broken ? `${name} has NaN/Infinity in its transform` : err.message.replace('[Gelatin4] ', ''), 'Use pos: [x, y, z], rot: [x, y, z] in radians, scale: a number or [x, y, z]', sourceTag);
    return null;
  }
}

function boxBounds(size = [1, 1, 1]) {
  const half = size.map((s) => s / 2);
  return { min: half.map((h) => -h), max: half, center: [0, 0, 0], size: [...size], radius: Math.hypot(...half) };
}

// ---------------------------------------------------------------------------
// Objects
// ---------------------------------------------------------------------------
function checkTransform(o, solved, lint) {
  const [m0, m1, m2, , m4, m5, m6, , m8, m9, m10] = o.matrix;
  const determinant = m0 * (m5 * m10 - m6 * m9) - m4 * (m1 * m10 - m2 * m9) + m8 * (m1 * m6 - m2 * m5);
  if ([[m0, m1, m2], [m4, m5, m6], [m8, m9, m10]].some((axis) => Math.hypot(...axis) < 1e-9)) {
    // The document pipeline reports a zero scale itself, because a plan has to refuse it too.
    if (!solved) lint.add('error', 'SCALE', o.id, `Object "${o.id}" has degenerate zero scale`, 'Use a non-zero scale on all 3 axes', o.sourceTag);
  } else if (determinant < 0) {
    lint.add('warn', 'SCALE', o.id, `Object "${o.id}" has negative scale, which turns it inside out`, 'Use positive scale and mirror the geometry instead', o.sourceTag);
  }
  const largest = Math.max(...o.worldBounds.size);
  if (!o.isGround && largest > 1000) {
    lint.add('warn', 'SCALE', o.id, `Object "${o.id}" is ${largest.toFixed(1)}m long; are millimetres entered as metres?`, 'One unit is one metre; check the size and scale', o.sourceTag);
  }
}

/** Which objects belong together, from constraints and socket pins. */
function linksBetween({ objects, constraints, pins }) {
  const byId = new Map(objects.map((o) => [o.id, o]));
  const contact = new Set();
  const neighbours = new Map(objects.map((o) => [o, new Set()]));
  const grounded = new Set();
  const link = (a, b) => {
    if (a === b || !byId.has(a) || !byId.has(b)) return;
    contact.add(pairKey(a, b));
    neighbours.get(byId.get(a)).add(byId.get(b));
    neighbours.get(byId.get(b)).add(byId.get(a));
  };
  for (const c of constraints) {
    if (c.kind === 'ground' || c.kind === 'span') grounded.add(c.subject);
    if (CONSTRAINT_RULES[c.kind]?.touches) for (const other of constraintTargets(c, byId)) link(c.subject, other);
  }
  for (const pin of pins) {
    if (pin.space === 'world') grounded.add(pin.target);
    if (pin.space === 'socket') link(pin.target, resolveReference(pin.socket, byId).nodeId);
  }
  return { byId, contact, neighbours, grounded };
}

/** Clearance around pins, for scenes that did not go through the solver. Returns the pairs it reported. */
function checkPins({ objects, pins }, { byId }, lint) {
  const reported = new Set();
  for (const pin of pins) {
    const radius = pin.clearanceRadius ?? 0;
    const held = byId.get(pin.target);
    const pos = pin.space === 'world' && pin.worldPos ? pin.worldPos : held?.pos;
    if (!(radius > 0) || !pos) continue;
    const host = pin.space === 'socket' ? resolveReference(pin.socket, byId).nodeId : null;
    const low = held ? held.worldBounds.min[1] : pos[1];
    const high = held ? held.worldBounds.max[1] : pos[1];
    for (const o of objects) {
      if (o.id === pin.target || o.id === host || !o.collidable || o.ignorePinClearance || o.isGround) continue;
      if (o.worldBounds.max[1] < low - radius || o.worldBounds.min[1] > high + radius) continue;
      const hit = testObbPinClearance(o.obb, pos, radius, { horizontalOnly: true });
      if (!hit.violated) continue;
      reported.add(pairKey(pin.target, o.id));
      lint.add(
        'error', 'PIN_CLEARANCE_VIOLATION', o.id,
        `Object "${o.id}" is inside the ${radius}m clearance of pinned "${pin.target}" (distance=${hit.distance.toFixed(3)}m)`,
        `Move "${o.id}" by [${fixed(hit.penetrationVector)}], or pin "${pin.target}" to a socket`, o.sourceTag,
      );
    }
  }
  return reported;
}

function checkOverlaps({ objects }, { contact }, crowded, lint) {
  const tolerance = lint.opts.overlapTolerance ?? 1e-3;
  const test = createOverlapTest();
  const solid = objects.filter((o) => o.valid && o.collidable && !o.allowOverlap && !o.isGround && !o.instances);
  for (let i = 0; i < solid.length; i++) {
    for (let j = i + 1; j < solid.length; j++) {
      const a = solid[i];
      const b = solid[j];
      if (boxGap(a.worldBounds, b.worldBounds) >= -tolerance) continue;
      const key = pairKey(a.id, b.id);
      if ((a.id !== b.id && contact.has(key)) || crowded.has(key)) continue;
      const boxes = testObbOverlap(a.obb, b.obb, tolerance);
      if (!boxes.overlaps) continue;
      const result = test(a, b);
      if (result !== 'none') lint.report(overlapProblem(a.id, b.id, boxes, result === 'coincident'), a.sourceTag);
    }
  }
}

/** The widest gap between two boxes along any axis; negative when they overlap. */
function boxGap(a, b) {
  return Math.max(
    a.min[0] - b.max[0], b.min[0] - a.max[0], a.min[1] - b.max[1], b.min[1] - a.max[1], a.min[2] - b.max[2], b.min[2] - a.max[2],
  );
}

// ---------------------------------------------------------------------------
// Support
// ---------------------------------------------------------------------------
/** Returns (bounds, self) => { y, flat }: the ground height below a box, and whether it is known to be flat there. */
function groundUnder({ objects, sampleHeight }, opts) {
  const grounds = objects.filter((o) => o.isGround && o.layer !== 'water');
  return ({ center: [x, , z] }, self) => {
    if (typeof sampleHeight === 'function') return { y: sampleHeight(x, z), flat: true };
    let best = null;
    for (const g of grounds) {
      const { min, max } = g.worldBounds;
      if (g === self || x < min[0] - 0.05 || x > max[0] + 0.05 || z < min[2] - 0.05 || z > max[2] + 0.05) continue;
      if (!best || max[1] > best.y) best = { y: max[1], flat: max[1] - min[1] < 0.05 };
    }
    return best ?? { y: opts.groundY ?? 0, flat: false };
  };
}

function checkSupport({ objects }, { neighbours, grounded }, ground, lint) {
  const { groundTolerance = 0.04, floatThreshold = 0.08, contactTolerance = 0.05 } = lint.opts;
  const free = (o) => !o.isGround && !o.floatingAllowed;

  for (let i = 0; i < objects.length; i++) {
    for (let j = i + 1; j < objects.length; j++) {
      if (boxGap(objects[i].worldBounds, objects[j].worldBounds) > contactTolerance) continue;
      neighbours.get(objects[i]).add(objects[j]);
      neighbours.get(objects[j]).add(objects[i]);
    }
  }
  // Everything that stands on the ground, or is connected to something that does.
  const held = new Set(objects.filter((o) => {
    if (!free(o) || o.instances || grounded.has(o.id)) return true;
    const { y } = ground(o.worldBounds, o);
    return o.worldBounds.min[1] <= y + groundTolerance && o.worldBounds.max[1] >= y - groundTolerance;
  }));
  for (const o of held) for (const next of neighbours.get(o)) held.add(next); // the loop also visits what it adds

  for (const o of objects.filter(free)) {
    if (o.instances) {
      checkInstances(o, ground, floatThreshold, lint);
      continue;
    }
    const { y, flat } = ground(o.worldBounds, o);
    const { min, max } = o.worldBounds;
    const gap = min[1] - y;
    const height = max[1] - min[1];
    if (max[1] < y - floatThreshold) {
      lint.add('warn', 'BURIED_OBJECT', o.id, `Object "${o.id}" is entirely below the ground (top at ${max[1].toFixed(3)}m, ground at ${y.toFixed(3)}m)`, `Use constrain.ground("${o.id}") to put it on the surface`, o.sourceTag);
    } else if (flat && !o.allowOverlap && !grounded.has(o.id) && -gap > Math.max(groundTolerance * 2, 0.08, height * 0.15)) {
      lint.add('warn', 'BURIED_OBJECT', o.id, `Object "${o.id}" is sunk ${(-gap).toFixed(3)}m into the floor at ${y.toFixed(3)}m (${Math.round((-gap / height) * 100)}% of its height)`, `Raise it by ${(-gap).toFixed(3)}m, use constrain.ground("${o.id}"), or set allowOverlap: true`, o.sourceTag);
    } else if (!held.has(o) && gap > groundTolerance) {
      if (neighbours.get(o).size === 0 && gap >= floatThreshold) {
        lint.add('warn', 'FLOATING_GEOMETRY', o.id, `Object "${o.id}" floats ${gap.toFixed(3)}m above the ground and touches nothing`, `Use constrain.ground("${o.id}") or constrain.on("${o.id}", "<support>"), or set floatingAllowed: true`, o.sourceTag);
      } else {
        lint.add('warn', 'UNGROUNDED_OBJECT', o.id, `Object "${o.id}" is ${gap.toFixed(3)}m above the ground, and nothing it touches stands on the ground`, 'Ground the lowest part, or set floatingAllowed: true', o.sourceTag);
      }
    }
  }
}

function checkInstances(o, ground, floatThreshold, lint) {
  const boxes = [];
  for (const [i, inst] of o.instances.entries()) {
    const placed = readTransform(inst ?? {}, `Instance ${i} of "${o.id}"`, o.id, o.sourceTag, lint);
    if (!placed) {
      o.valid = false;
      return;
    }
    boxes.push(transformBounds(o.localBounds, placed.matrix));
  }
  reportFloating(boxes, o, ground, floatThreshold, lint);
}

function reportFloating(boxes, owner, ground, floatThreshold, lint) {
  const gaps = boxes.map((b) => b.min[1] - ground(b, owner).y).filter((gap) => gap > floatThreshold);
  if (gaps.length === 0) return;
  const highest = gaps.reduce((a, b) => Math.max(a, b));
  lint.add('warn', 'FLOATING_GEOMETRY', owner.id, `${gaps.length} of ${boxes.length} copies of "${owner.id}" float, up to ${highest.toFixed(3)}m above the ground`, 'Sample the ground height for each copy, or set floatingAllowed: true', owner.sourceTag);
}

// ---------------------------------------------------------------------------
// Scatter layers
// ---------------------------------------------------------------------------
function readScatterRecords(data) {
  if (Array.isArray(data)) return data;
  const [buffer, offset, bytes] = data instanceof ArrayBuffer ? [data, 0, data.byteLength]
    : ArrayBuffer.isView(data) ? [data.buffer, data.byteOffset, data.byteLength] : [];
  return buffer ? unpackCompactScatter(buffer.slice(offset, offset + bytes - (bytes % COMPACT_SCATTER_BYTES))) : null;
}

/** Returns the layers that can be drawn. */
function checkScatterLayers({ scene }, ground, lint) {
  const { floatThreshold = 0.08, checkGrounding } = lint.opts;
  return (scene.scatterLayers ?? []).filter((raw, index) => {
    const id = String(raw?.id ?? `scatter_${index}`);
    const sourceTag = tagOf(raw?.sourceTag, id, 'scatter');
    const bad = (code, message, fixHint) => {
      lint.add('error', code, id, `Scatter layer "${id}" ${message}`, fixHint, sourceTag);
      return false;
    };
    const found = meshProblems(raw?.mesh);
    for (const p of found) lint.report({ ...p, semanticId: id, message: `Scatter layer "${id}" ${p.message}` }, sourceTag);

    const records = readScatterRecords(raw?.records);
    if (!records) return bad('INVALID_SCATTER', 'has no records', 'Build them with packCompactScatter()');
    const { count = records.length } = raw;
    if (!Number.isInteger(count) || count < 0 || count > records.length) {
      return bad('INVALID_SCATTER', `says count = ${count} but holds ${records.length} records`, 'Pass the number of packed records as count');
    }
    const used = records.slice(0, count);
    const broken = used.findIndex((r) => !isVec3(r?.pos) || !Number.isFinite(r.scale ?? 1));
    if (broken >= 0) return bad('NON_FINITE_VALUE', `has NaN/Infinity in record ${broken}`, 'Give every record a finite pos and scale');
    if (!isDrawable(found)) return false;
    if (checkGrounding !== false && raw.floatingAllowed !== true) {
      const bounds = raw.mesh.bounds ?? computeBounds(raw.mesh.positions);
      const boxes = used.map(({ pos, scale = 1, quat = null }) => transformBounds(bounds, normalizeTransform({ pos, scale, quat }).matrix));
      reportFloating(boxes, { id, sourceTag }, ground, floatThreshold, lint);
    }
    return true;
  });
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------
function checkMaterials({ scene, solved, objects }, lint) {
  const seen = new Set(); // by identity: two different materials may carry the same id
  const check = (mat, id, tag, layer = layerOf(mat)) => {
    if (!isObject(mat) || seen.has(mat)) return;
    seen.add(mat);
    const sourceTag = tagOf(mat.sourceTag ?? tag, id, 'material');
    if (!solved) for (const p of materialProblems(mat, id)) lint.report(p, sourceTag);
    checkMaterialLook(mat, id, layer, sourceTag, lint);
    checkField(mat.fieldGraph, id, sourceTag, lint);
  };
  for (const o of objects) {
    check(o.material, o.id, o.sourceTag, o.layer);
    if (o.fieldGraph !== o.material?.fieldGraph) checkField(o.fieldGraph, o.id, o.sourceTag, lint);
  }
  for (const layer of (scene.scatterLayers ?? []).filter(isObject)) {
    const id = String(layer.id ?? 'scatter');
    check(layer.material ?? findMaterial(scene, layer.materialIndex), id, tagOf(layer.sourceTag, id, 'scatter'));
  }
  (scene.materials ?? []).forEach((mat, i) => check(mat, String(mat?.id ?? mat?.name ?? `material_${i}`)));
  (Array.isArray(scene.fields) ? scene.fields : []).forEach((field, i) => checkField(field, `field_${i}`, makeSourceTag(`field_${i}`, { kind: 'field' }), lint));
}

/** Materials that are valid but will probably not look as intended. */
function checkMaterialLook(mat, id, layer, tag, lint) {
  const warn = (code, message, fixHint) => lint.add('warn', code, id, message, fixHint, tag);
  reportUnknownKeys(mat, mat.fieldGraph ? [...MATERIAL_KEYS, ...FIELD_MATERIAL_KEYS] : MATERIAL_KEYS, REMOVED_MATERIAL_KEYS, `material property`, id, tag, lint);

  const rgb = mat.color === undefined ? null : parseColorLinear(mat.color, null, `material on "${id}" color`);
  const glass = layer === 'glass' || mat.transmission > 0.05;
  if (rgb && !glass && layer !== 'water' && emittedLight(mat) < 0.5) {
    const lum = luminance(rgb);
    const metal = mat.metallic >= 0.5;
    if (lum < DARK_ALBEDO) {
      warn('ALBEDO_BLACK_CRUSH', `${metal ? 'Metal' : 'Material'} on "${id}" has linear albedo ${lum.toFixed(4)}, below ${DARK_ALBEDO}; it will look like a hole`, metal ? 'Real metals reflect some light, for example dark titanium "#3a3e44"' : 'Use "#1a1a1a" or lighter, even for black rubber');
    } else if (!metal && lum > BRIGHT_ALBEDO) {
      warn('ALBEDO_HIGHLIGHT_CLIP', `Material on "${id}" has linear albedo ${lum.toFixed(4)}, above ${BRIGHT_ALBEDO}; its highlights will clip`, 'Use "#f5f5f5" or darker, even for snow');
    }
  }
  if (!glass) return;
  if (mat.ior > 3) warn('GLASS_INVALID_IOR', `Glass on "${id}" has ior = ${mat.ior}, which no real material has`, 'Set ior to at most 3 (water 1.333, crown glass 1.5, sapphire 1.77)');
  if (layer === 'opaque') warn('GLASS_WRONG_LAYER', `Material on "${id}" has transmission = ${mat.transmission} but is drawn in the opaque layer`, `Set layer: 'glass' on "${id}"`);
}

/** Names the engine does not read, with the name to use when there is one. */
function reportUnknownKeys(value, known, removed, what, id, tag, lint) {
  const names = [...known];
  for (const k of Object.keys(value)) {
    if (k.startsWith('_') || names.includes(k)) continue;
    const old = Object.hasOwn(removed, k) ? removed[k] : null;
    const near = old ?? closestName(k, names);
    const on = id === null ? '' : ` on "${id}"`;
    lint.add('warn', 'UNKNOWN', id, `Unknown ${what} "${k}"${on}${near && !near.includes(' ') ? ` (did you mean "${near}"?)` : ''}`, !near ? `Remove "${k}"; nothing reads it` : near.includes(' ') ? near : `Rename "${k}" to "${near}"`, tag);
  }
}

/** Static parts of a field that cost enough per pixel to be worth baking into a texture. */
function checkField(field, id, tag, lint) {
  if (!field) return;
  const limit = lint.opts.hoistThreshold ?? lint.budgets.hoistThreshold;
  const candidates = field.hoistCandidates ?? (field.ast ? analyzeFieldGraph(field.ast, { hoistThreshold: limit }).hoistCandidates : []);
  for (const c of candidates) {
    const cost = c.estimatedCost ?? 0;
    if (c.isDynamic || cost < limit) continue;
    lint.add(cost >= 60 ? 'warn' : 'hint', 'UNBAKED_STATIC_FIELD', id, `Static field part "${c.op}" on "${id}" is computed for every pixel (cost=${cost}, channel=${c.channel ?? 'value'})`, 'Bake it once with bakeProceduralMaterialArrays()', c.sourceTag ?? tag);
  }
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------
const ENVIRONMENT_TAG = makeSourceTag('environment', { kind: 'environment' });
const DIRECTIONS = ['sunDir', 'windDir'];

/** What normalizeEnvironment would ignore or replace. */
function checkEnvironment({ scene }, lint) {
  const env = typeof scene.environment === 'string' ? { preset: scene.environment } : scene.environment ?? {};
  const bad = (code, message, fixHint) => lint.add('error', code, null, `Environment ${message}`, fixHint, ENVIRONMENT_TAG);
  reportUnknownKeys(env, ENVIRONMENT_KEYS, REMOVED_ENVIRONMENT_KEYS, 'environment property', null, ENVIRONMENT_TAG, lint);
  const presets = Object.keys(ENVIRONMENT_PRESETS);
  if (env.preset != null && !presets.includes(env.preset)) bad('INVALID_ENVIRONMENT', `preset "${env.preset}" does not exist${didYouMean(env.preset, presets)}`, `Use one of: ${presets.join(', ')}`);
  for (const [key, usual] of Object.entries(normalizeEnvironment())) {
    const value = env[key];
    if (value == null) continue;
    if (DIRECTIONS.includes(key)) {
      const ok = value.length >= usual.length && Array.prototype.every.call(value, Number.isFinite) && Math.hypot(...value) > 0;
      if (!ok) bad('INVALID_ENVIRONMENT', `"${key}" must be a direction of ${usual.length} finite numbers`, `Example: ${key}: [${usual.map((v) => Number(v.toFixed(2))).join(', ')}]`);
    } else if (typeof usual === 'number' && !Number.isFinite(value)) {
      bad('NON_FINITE_VALUE', `"${key}" must be a finite number, got ${String(value)}`, `The usual value is ${usual}`);
    } else if (key === 'softboxes') {
      if (!Array.isArray(value)) bad('INVALID_ENVIRONMENT', '"softboxes" must be an array', 'Example: softboxes: [{ dir: [0, 1, 0], intensity: 2 }]');
      else if (value.length > 3) lint.add('warn', 'INVALID_ENVIRONMENT', null, `Environment has ${value.length} softboxes; only the first 3 are drawn`, 'Remove the others, or use lights', ENVIRONMENT_TAG);
    } else if (Array.isArray(usual) && !parseColorLinear(value)) {
      bad('INVALID_COLOR', `"${key}" is not a color: ${[value].flat().map(String).join(', ')}`, 'Use "#RRGGBB", a CSS color name or linear [r, g, b]');
    }
  }
}

// ---------------------------------------------------------------------------
// Lights
// ---------------------------------------------------------------------------
const LIGHT_TYPES = ['point', 'spot', 'directional'];
const LIGHT_VECTORS = ['pos', 'position', 'dir', 'direction'];
const LIGHT_NUMBERS = ['intensity', 'power', 'range', 'radius', 'innerCone', 'outerCone', 'innerAngle', 'outerAngle', 'angle'];
const LIGHT_KEYS = ['id', 'name', 'type', 'color', 'spot', 'enabled', ...LIGHT_VECTORS, ...LIGHT_NUMBERS];

function checkLights({ scene, objects }, lint) {
  const lights = Array.isArray(scene.lights) ? scene.lights : [];
  if (lights.length > MAX_CLUSTER_LIGHTS) {
    lint.add('warn', 'BUDGET_LIGHTS_EXCEEDED', null, `Scene has ${lights.length} lights; only ${MAX_CLUSTER_LIGHTS} are drawn`, 'Remove lights, or make small ones emissive instead');
  }
  lights.forEach((light, i) => {
    const id = String(light?.id ?? light?.name ?? `light_${i}`);
    const tag = makeSourceTag(id, { kind: 'light' });
    const bad = (code, message, fixHint, severity = 'error') => lint.add(severity, code, id, `Light "${id}" ${message}`, fixHint, tag);
    if (!isObject(light)) {
      bad('INVALID_LIGHT', `must be an object, got ${JSON.stringify(light)}`, 'Example: { type: "point", pos: [0, 3, 0], color: "#ffffff", intensity: 10 }');
      return;
    }
    for (const k of Object.keys(light)) {
      if (!k.startsWith('_') && !LIGHT_KEYS.includes(k)) bad('UNKNOWN', `has an unknown property "${k}"${didYouMean(k, LIGHT_KEYS)}`, `Known properties: ${LIGHT_KEYS.join(', ')}`, 'warn');
    }
    if (light.type !== undefined && !LIGHT_TYPES.includes(light.type)) {
      bad('INVALID_LIGHT', `has the unknown type "${light.type}"${didYouMean(light.type, LIGHT_TYPES)}`, `Use one of: ${LIGHT_TYPES.join(', ')}`);
    }
    for (const k of LIGHT_VECTORS) {
      if (light[k] !== undefined && !isVec3(light[k])) bad('NON_FINITE_VALUE', `needs three finite numbers in "${k}", got [${[light[k]].flat().map(String).join(', ')}]`, `Set ${k}: [x, y, z]`);
    }
    for (const k of LIGHT_NUMBERS) {
      if (light[k] === undefined) continue;
      if (!Number.isFinite(light[k])) bad('NON_FINITE_VALUE', `needs a finite number in "${k}", got ${String(light[k])}`, `Set ${k} to a number >= 0`);
      else if (light[k] < 0) bad('RANGE', `has ${k} = ${light[k]}`, `Set ${k} to a number >= 0`);
    }
    if (light.color !== undefined && !parseColorLinear(light.color)) bad('INVALID_COLOR', `has the invalid color ${[light.color].flat().map(String).join(', ')}`, 'Use "#RRGGBB", a CSS color name or linear [r, g, b]');
  });

  const env = normalizeEnvironment(scene.environment);
  if (env.sunIntensity > 0 || env.ambientIntensity > 0) return;
  const lit = env.hdri || env.softboxes.some((s) => s.intensity > 0) ||
    lights.some((l) => l?.enabled !== false && (l?.intensity ?? l?.power ?? 1) > 0) ||
    objects.some((o) => emittedLight(o.material) > 0.05);
  if (!lit) {
    lint.add('warn', 'LIGHT', null, 'Nothing lights the scene (sunIntensity and ambientIntensity are 0 and there are no lights)', 'Raise sunIntensity or ambientIntensity, or add a light with scene.addLight()', ENVIRONMENT_TAG);
  }
}

// ---------------------------------------------------------------------------
// Camera and framing
// ---------------------------------------------------------------------------
const CAMERA_TAG = makeSourceTag('camera', { kind: 'camera' });

/** Returns false when the camera cannot be used. */
function checkCamera({ camera }, lint) {
  if (!isObject(camera)) return true;
  const { eye, target, near, far } = camera;
  const fov = camera.fovDeg ?? camera.fov;
  const before = lint.diagnostics.length;
  const bad = (message, fixHint) => lint.add('error', 'CAMERA', 'camera', message, fixHint, CAMERA_TAG);
  for (const k of ['eye', 'target']) {
    if (camera[k] !== undefined && !isVec3(camera[k])) bad(`camera.${k} must be three finite numbers, got ${JSON.stringify(camera[k])}`, `Set camera.${k}: [x, y, z]`);
  }
  if (isVec3(eye) && isVec3(target) && Math.hypot(eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]) < 1e-6) {
    bad(`Camera eye and target are both at [${Array.from(eye).join(', ')}], so it looks nowhere`, 'Move camera.eye away from camera.target');
  }
  if (fov !== undefined && !(fov > 0 && fov < 180)) bad(`Invalid camera fov ${fov}`, 'Set camera.fovDeg between 10 and 120');
  if (near !== undefined && !(near > 0 && near < Infinity)) bad(`Invalid camera near ${near}`, 'Set camera.near above 0');
  if (far !== undefined && !(far > (near ?? 0) && far < Infinity)) bad(`Invalid camera far ${far}`, 'Set camera.far above camera.near');
  return lint.diagnostics.length === before;
}

/** Draw a small image on the CPU and look at what is visible. */
function checkFraming({ scene, camera, objects }, scatterLayers, lint) {
  const { opts } = lint;
  const drawable = objects.filter((o) => o.valid);
  if (drawable.length + scatterLayers.length === 0) return null;
  const add = (severity, code, id, message, fixHint) => lint.add(severity, code, id, message, fixHint, id === null ? CAMERA_TAG : undefined);
  const size = (value, fallback) => Math.max(32, Math.min(512, value ?? fallback));
  let coverage;
  try {
    const image = renderSoftware({ ...scene, objects: drawable.map((o) => o.source), scatterLayers }, camera, {
      width: size(opts.renderWidth, 160), height: size(opts.renderHeight, 120), aov: 'pickId',
    });
    coverage = analyzeCoverage(image.pickIds, image.idMap, { width: image.width, height: image.height });
  } catch (err) {
    add('warn', 'FRAMING_CHECK_FAILED', null, `The framing image could not be drawn: ${err.message}`, 'Check the mesh buffers and the camera');
    return null;
  }

  const percent = coverage.sceneCoveragePercent;
  if (percent < 1) {
    add('warn', 'CAMERA_EMPTY_FRAME', null, `The camera sees almost nothing (${percent.toFixed(2)}% of the image)`, 'Use camera.frameBounds(scene, 1.25), or check eye, target, near and far');
  } else if (percent > 96) {
    add(objects.some((o) => o.isGround) ? 'hint' : 'warn', 'CAMERA_OVERFILLED', null, `Geometry fills ${percent.toFixed(1)}% of the image; the camera may be inside an object`, 'Move the camera back or use camera.frameBounds(scene, 1.3)');
  }
  if (coverage.objects.length > 64) return coverage;
  const grounds = new Set(objects.filter((o) => o.isGround).map((o) => o.id));
  for (const o of coverage.objects) {
    if (o.occluded) {
      add('warn', 'OBJECT_OCCLUDED_OR_OFFSCREEN', o.id, `Object "${o.id}" has no visible pixels`, 'Move the camera, or whatever is in front of the object');
    } else if (o.tiny && !grounds.has(o.id)) {
      add('hint', 'OBJECT_TINY_COVERAGE', o.id, `Object "${o.id}" covers only ${o.percent.toFixed(2)}% of the image`, 'Move the camera closer if this object matters');
    } else if (o.clipped && o.clippedEdges.length >= 2 && !grounds.has(o.id)) {
      add('hint', 'OBJECT_EDGE_CLIPPED', o.id, `Object "${o.id}" is cut off at the ${o.clippedEdges.join(', ')} edge`, 'Use more padding, for example camera.frameBounds(scene, 1.35)');
    }
  }
  return coverage;
}
