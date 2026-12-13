// @gelatin/engine/agent/linter — Automatic Physical, Spatial & Optical Linter for Gelatin 4.
// Inspects runtime scenes AND 4-layer gelatin.ir.v1 documents for floating/ungrounded solids,
// OBB interpenetration, pin clearance violations, out-of-range dielectric albedo luminance,
// invalid glass optics (depthWrite / ior), camera framing coverage, and unbaked static fields.

import {
  mat4,
  computeBounds,
  transformBounds,
  stablePickId,
  sourceTag as makeSourceTag,
} from '../core/index.mjs';
import {
  computeNodeOBB,
  testObbOverlap,
  testObbPinClearance,
} from '../constraints/index.mjs';
import { analyzeFieldGraph, srgbToLinear } from '../field/index.mjs';
import {
  bevelBox,
  sphere,
  cylinder,
  torus,
  plane,
  involuteGear,
  tree3D,
  grassClump,
  raw as rawMesh,
  sdfMesh,
} from '../geom/index.mjs';
import { IR_SCHEMA, evaluateIR } from '../ir/index.mjs';
import { renderSoftware, analyzeCoverage } from '../viewer/index.mjs';

const SEMVER_RE = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/;
const VALID_CONSTRAINT_KINDS = new Set([
  'on', 'against', 'span', 'ground', 'facing', 'align',
  'clearance', 'avoid', 'coaxial', 'tangent', 'gearRatio', 'revolute',
]);

const DEFAULT_BUDGETS = Object.freeze({
  maxParts: 512,
  maxTriangles: 2_000_000,
  minDielectricLuminance: 0.03,
  maxDielectricLuminance: 0.90,
  hoistThreshold: 20,
});

// ============================================================================
// Color & Luminance Helpers (Linear Rec.709)
// ============================================================================
function parseLinearRgb(input) {
  if (input === null || input === undefined) return null;
  if (typeof input === 'number' && Number.isFinite(input)) {
    const r = ((input >> 16) & 255) / 255;
    const g = ((input >> 8) & 255) / 255;
    const b = (input & 255) / 255;
    return [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b)];
  }
  if (typeof input === 'string') {
    const hex = input.trim().replace(/^#/, '');
    if (hex.length === 3 && /^[0-9a-fA-F]{3}$/.test(hex)) {
      return [
        srgbToLinear(parseInt(hex[0] + hex[0], 16) / 255),
        srgbToLinear(parseInt(hex[1] + hex[1], 16) / 255),
        srgbToLinear(parseInt(hex[2] + hex[2], 16) / 255),
      ];
    }
    if (hex.length >= 6 && /^[0-9a-fA-F]{6}/.test(hex)) {
      return [
        srgbToLinear(parseInt(hex.slice(0, 2), 16) / 255),
        srgbToLinear(parseInt(hex.slice(2, 4), 16) / 255),
        srgbToLinear(parseInt(hex.slice(4, 6), 16) / 255),
      ];
    }
    return null;
  }
  if (Array.isArray(input) || ArrayBuffer.isView(input)) {
    if (input.length < 3) return null;
    let r = Number(input[0]);
    let g = Number(input[1]);
    let b = Number(input[2]);
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) return null;
    if (r > 1.01 || g > 1.01 || b > 1.01) {
      r = srgbToLinear(Math.min(255, Math.max(0, r)) / 255);
      g = srgbToLinear(Math.min(255, Math.max(0, g)) / 255);
      b = srgbToLinear(Math.min(255, Math.max(0, b)) / 255);
    }
    return [r, g, b];
  }
  if (typeof input === 'object' && 'r' in input) {
    const r = Number(input.r), g = Number(input.g), b = Number(input.b);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) return [r, g, b];
  }
  return null;
}

function rec709Luminance(rgb) {
  return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}

function isIRDocument(input) {
  return Boolean(
    input &&
    typeof input === 'object' &&
    !Array.isArray(input) &&
    (input.schema === IR_SCHEMA || (input.base && typeof input.base === 'object' && !Array.isArray(input.base) && input.layout))
  );
}

function normalizeTag(tagOrObj, semanticId, kind = 'node') {
  if (!tagOrObj) return makeSourceTag(semanticId, { kind });
  if (typeof tagOrObj === 'string') return makeSourceTag(tagOrObj, { kind });
  if (tagOrObj.semanticId) return tagOrObj;
  return makeSourceTag(semanticId, { file: tagOrObj.file ?? null, line: tagOrObj.line ?? null, kind: tagOrObj.kind ?? kind });
}

function isGroundLike(obj) {
  if (!obj) return false;
  if (obj.isGround || obj.grounded === true || obj.floatingAllowed === true) return true;
  if (obj.layer === 'water') return true;
  const id = String(obj.id ?? obj.name ?? '').toLowerCase();
  const gen = String(obj.generator ?? '').toLowerCase();
  if (gen === 'terrain' || gen === 'terrainmesh' || gen === 'water' || gen === 'plane' || gen === 'ground') return true;
  return /^(ground|floor|terrain|water|ocean|sea|sky|baseplate|foundation|platform|stage|deck_base|cliff|land|island|bank)/.test(id);
}

function isNonFiniteVec(arr) {
  if (!arr || !Array.isArray(arr) && !ArrayBuffer.isView(arr)) return false;
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) return true;
  }
  return false;
}

// ============================================================================
// IR Schema & Budget Validator
// ============================================================================
export function validateIRDocument(ir, opts = {}) {
  const diagnostics = [];
  const maxParts = opts.maxParts ?? DEFAULT_BUDGETS.maxParts;
  if (!ir || typeof ir !== 'object' || Array.isArray(ir)) {
    diagnostics.push({
      severity: 'error',
      code: 'IR_INVALID_ROOT',
      semanticId: null,
      sourceTag: null,
      message: 'IR document must be a JSON object',
      fixHint: `Use createIR({ base, layout, pins }) matching schema "${IR_SCHEMA}"`,
    });
    return diagnostics;
  }

  if (ir.schema && ir.schema !== IR_SCHEMA) {
    diagnostics.push({
      severity: 'warn',
      code: 'IR_SCHEMA_MISMATCH',
      semanticId: null,
      sourceTag: null,
      message: `Unexpected IR schema "${ir.schema}" (expected "${IR_SCHEMA}")`,
      fixHint: `Set schema to "${IR_SCHEMA}"`,
    });
  }

  if (ir.revision !== undefined && (!Number.isInteger(ir.revision) || ir.revision < 0)) {
    diagnostics.push({
      severity: 'error',
      code: 'IR_INVALID_REVISION',
      semanticId: null,
      sourceTag: null,
      message: `IR revision must be a non-negative integer, got ${JSON.stringify(ir.revision)}`,
      fixHint: 'Set revision to 0 or a valid integer managed by applyPatch()',
    });
  }

  const baseEntries = ir.base && typeof ir.base === 'object' ? Object.entries(ir.base) : [];
  if (baseEntries.length > maxParts) {
    diagnostics.push({
      severity: 'error',
      code: 'BUDGET_PARTS_EXCEEDED',
      semanticId: null,
      sourceTag: null,
      message: `IR base part count (${baseEntries.length}) exceeds limit (${maxParts})`,
      fixHint: 'Pack repeated foliage/props into CompactScatterRecord arrays or stay <= 512 named base parts',
    });
  }

  for (const [id, entry] of baseEntries) {
    const tag = normalizeTag(entry?.sourceTag, id, entry?.generator ?? 'node');
    if (!entry || typeof entry !== 'object') {
      diagnostics.push({
        severity: 'error',
        code: 'IR_INVALID_BASE_ENTRY',
        semanticId: id,
        sourceTag: tag,
        message: `Base entry "${id}" must be an object`,
        fixHint: 'Provide { id, generator, version, params }',
      });
      continue;
    }
    if (entry.version !== undefined && !SEMVER_RE.test(String(entry.version))) {
      diagnostics.push({
        severity: 'error',
        code: 'IR_INVALID_SEMVER',
        semanticId: id,
        sourceTag: tag,
        message: `Base generator "${id}" has invalid semver "${entry.version}"`,
        fixHint: 'Use strict semver such as "1.0.0"',
      });
    }
    if (isNonFiniteVec(entry.pos) || isNonFiniteVec(entry.rot) || isNonFiniteVec(entry.scale)) {
      diagnostics.push({
        severity: 'error',
        code: 'NON_FINITE_VALUE',
        semanticId: id,
        sourceTag: tag,
        message: `Base entry "${id}" contains NaN or Infinity in pos/rot/scale`,
        fixHint: 'Replace non-finite transform values with finite metres/radians',
      });
    }
  }

  const constraints = Array.isArray(ir.layout) ? ir.layout : (ir.layout?.constraints ?? []);
  for (let i = 0; i < constraints.length; i++) {
    const c = constraints[i];
    if (!c || typeof c !== 'object' || !VALID_CONSTRAINT_KINDS.has(c.kind)) {
      diagnostics.push({
        severity: 'error',
        code: 'IR_INVALID_CONSTRAINT',
        semanticId: c?.subject ?? `constraint_${i}`,
        sourceTag: makeSourceTag(c?.subject ?? `constraint_${i}`, { kind: 'constraint' }),
        message: `Constraint[${i}] has unknown kind "${c?.kind}"`,
        fixHint: `Use one of: ${Array.from(VALID_CONSTRAINT_KINDS).join(', ')}`,
      });
    }
  }

  const pins = ir.pins && typeof ir.pins === 'object' ? Object.values(ir.pins) : [];
  for (const pin of pins) {
    if (!pin || typeof pin !== 'object') continue;
    const pid = pin.id ?? pin.target ?? 'pin';
    if (pin.space && pin.space !== 'world' && pin.space !== 'socket') {
      diagnostics.push({
        severity: 'error',
        code: 'IR_INVALID_PIN_SPACE',
        semanticId: pid,
        sourceTag: makeSourceTag(pid, { kind: 'pin' }),
        message: `Pin "${pid}" has invalid space "${pin.space}"`,
        fixHint: 'Set pin.space to "world" or "socket"',
      });
    }
    if (pin.space === 'world' && pin.worldPos && isNonFiniteVec(pin.worldPos)) {
      diagnostics.push({
        severity: 'error',
        code: 'NON_FINITE_VALUE',
        semanticId: pid,
        sourceTag: makeSourceTag(pid, { kind: 'pin' }),
        message: `Pin "${pid}" worldPos contains non-finite values`,
        fixHint: 'Provide finite [x, y, z] coordinates for worldPos',
      });
    }
  }

  return diagnostics;
}

// ============================================================================
// IR -> Renderable Scene Materializer (for Software Stills & Framing Lint)
// ============================================================================
function buildMeshForIREntry(entry, resolvedNode) {
  if (entry.mesh && entry.mesh.positions && entry.mesh.indices) {
    return [{ mesh: entry.mesh, material: entry.material }];
  }

  const gen = String(entry.generator ?? 'bevelBox').toLowerCase();
  const p = entry.params || {};
  const sz = resolvedNode?.localBounds?.size ?? entry.size ?? [
    p.width ?? p.w ?? 1,
    p.height ?? p.h ?? p.thickness ?? p.deckThickness ?? 1,
    p.length ?? p.depth ?? p.d ?? 1,
  ];

  try {
    if (gen === 'sphere' || gen === 'dome') {
      const r = p.radius ?? Math.max(sz[0], sz[1], sz[2]) * 0.5;
      return [{ mesh: sphere(r, p.widthSegs ?? 20, p.heightSegs ?? 14), material: entry.material }];
    }
    if (gen === 'cylinder' || gen === 'pillar' || gen === 'column' || gen === 'lantern' || gen === 'post' || gen === 'drum') {
      const rTop = p.rTop ?? p.radiusTop ?? p.radius ?? sz[0] * 0.5;
      const rBot = p.rBot ?? p.radiusBottom ?? p.radius ?? sz[0] * 0.5;
      const h = p.height ?? sz[1] ?? 1;
      return [{ mesh: cylinder(rTop, rBot, h, p.segs ?? 20, p.bevel ?? 0), material: entry.material }];
    }
    if (gen === 'torus' || gen === 'ring') {
      return [{ mesh: torus(p.majorR ?? p.radius ?? 0.5, p.minorR ?? p.tube ?? 0.14, p.majorSegs ?? 28, p.minorSegs ?? 14), material: entry.material }];
    }
    if (gen === 'plane' || gen === 'water' || gen === 'ground' || gen === 'floor') {
      const w = p.width ?? sz[0] ?? 10;
      const d = p.depth ?? p.length ?? sz[2] ?? 10;
      return [{ mesh: plane(w, d, p.segX ?? 2, p.segZ ?? 2), material: entry.material }];
    }
    if (gen === 'involutegear' || gen === 'gear') {
      return [{ mesh: involuteGear(p), material: entry.material }];
    }
    if (gen === 'tree3d' || gen === 'tree') {
      const t = tree3D({
        seed: p.seed ?? 42,
        height: p.height ?? sz[1] ?? 5,
        trunkRadius: p.trunkRadius ?? 0.22,
        spread: p.spread ?? 2.2,
        style: p.style ?? 'coastal_pine',
      });
      const barkMat = entry.material?.bark ?? { color: '#5c4330', roughness: 0.88 };
      const leafMat = entry.material?.canopy ?? entry.material ?? { color: '#3b6637', roughness: 0.68 };
      return [
        { mesh: t.trunkMesh, material: barkMat },
        { mesh: t.canopyMesh, material: leafMat },
      ];
    }
    if (gen === 'grassclump' || gen === 'grass') {
      return [{ mesh: grassClump(p), material: entry.material ?? { color: '#4c7538', roughness: 0.65 } }];
    }
    if (gen === 'raw' && p.positions) {
      return [{ mesh: rawMesh(p), material: entry.material }];
    }
    if (gen === 'sdfmesh' || gen === 'sdf') {
      if (typeof p.sdfFn === 'function') {
        return [{ mesh: sdfMesh(p.sdfFn, { bounds: p.bounds, resolution: Math.min(p.resolution ?? 20, 28) }), material: entry.material }];
      }
      return [{ mesh: sphere(p.radius ?? Math.max(sz[0], sz[1], sz[2]) * 0.5, 20, 14), material: entry.material }];
    }
  } catch {
    // Fall back to safe beveled box if custom params are partial
  }

  const w = Math.max(1e-4, sz[0] ?? 1);
  const h = Math.max(1e-4, sz[1] ?? 1);
  const d = Math.max(1e-4, sz[2] ?? 1);
  const bevel = p.bevel ?? Math.min(w, h, d) * 0.04;
  return [{ mesh: bevelBox(w, h, d, bevel, p.bevelSegs ?? 1), material: entry.material }];
}

/**
 * Convert a 4-layer `gelatin.ir.v1` document into a renderable Gelatin 4 scene object
 * by running `evaluateIR` and synthesizing procedural meshes for each active base entry.
 */
export function materializeIRToScene(ir, opts = {}) {
  const solved = evaluateIR(ir, opts.buildContext ?? {});
  const objects = [];

  for (const [id, entry] of Object.entries(ir.base || {})) {
    if (ir.tombstones && ir.tombstones[id]) continue;
    const node = solved.resolvedNodes?.[id];
    if (!node) continue;
    const parts = buildMeshForIREntry(entry, node);
    const pickId = stablePickId(id);
    const baseTag = normalizeTag(entry.sourceTag, id, entry.generator ?? 'node');

    for (let k = 0; k < parts.length; k++) {
      const part = parts[k];
      const mat = part.material ?? entry.material ?? { color: '#9aa4b0', roughness: 0.55 };
      const layer = entry.layer ?? mat?.layer ?? (mat?.transmission > 0.05 ? 'glass' : 'opaque');
      objects.push({
        id,
        name: entry.name ?? id,
        pickId,
        mesh: part.mesh,
        matrix: node.matrix,
        transform: { pos: [...node.pos], rot: [...node.rot], scale: [...node.scale] },
        bounds: node.localBounds,
        worldBounds: node.worldBounds,
        obb: node.obb,
        material: mat,
        layer,
        generator: entry.generator,
        collidable: entry.collidable !== false,
        allowOverlap: entry.allowOverlap === true,
        isGround: entry.isGround ?? isGroundLike({ id, generator: entry.generator, layer }),
        floatingAllowed: entry.floatingAllowed === true,
        sourceTag: baseTag,
        _isSecondaryPart: k > 0,
      });
    }
  }

  return {
    objects,
    environment: ir.meta?.environment ?? opts.environment ?? 'outdoor',
    camera: ir.meta?.camera ?? opts.camera ?? null,
    constraints: ir.layout?.constraints ?? [],
    pins: Object.values(ir.pins || {}),
    _ir: ir,
    _solved: solved,
  };
}

// ============================================================================
// Scene Normalization for Linting
// ============================================================================
function extractLintObjects(sceneInput, opts = {}) {
  let irDoc = null;
  let solved = null;
  let renderScene = null;
  let rawObjects = [];
  let sceneMaterials = null;
  let constraints = [];
  let pins = [];
  let camera = opts.camera ?? null;
  let sampleHeight = opts.sampleHeight ?? null;
  let extraFields = [];

  if (isIRDocument(sceneInput)) {
    irDoc = sceneInput;
    renderScene = materializeIRToScene(sceneInput, opts);
    solved = renderScene._solved;
    rawObjects = renderScene.objects;
    constraints = renderScene.constraints;
    pins = renderScene.pins;
    camera = camera ?? renderScene.camera;
  } else if (Array.isArray(sceneInput)) {
    rawObjects = sceneInput;
    renderScene = { objects: sceneInput };
  } else if (sceneInput && typeof sceneInput === 'object') {
    rawObjects = sceneInput.objects ?? sceneInput.nodes ?? [];
    sceneMaterials = sceneInput.materials ?? null;
    constraints = sceneInput.constraints ?? sceneInput.layout?.constraints ?? [];
    pins = Array.isArray(sceneInput.pins) ? sceneInput.pins : Object.values(sceneInput.pins || {});
    camera = camera ?? sceneInput.camera ?? null;
    sampleHeight = sampleHeight ?? sceneInput.sampleHeight ?? sceneInput.env?.sampleHeight ?? null;
    extraFields = Array.isArray(sceneInput.fields) ? sceneInput.fields : [];
    renderScene = sceneInput;
  }

  const objects = [];
  const seenPrimaryIds = new Set();

  for (let i = 0; i < rawObjects.length; i++) {
    const obj = rawObjects[i];
    if (!obj || obj.visible === false) continue;
    const id = String(obj.id ?? obj.name ?? `obj_${i}`);
    // Skip duplicate secondary sub-parts (e.g. tree canopy mesh) from spatial OBB checks
    const isSecondary = obj._isSecondaryPart === true || seenPrimaryIds.has(id);
    seenPrimaryIds.add(id);

    const mesh = obj.mesh ?? null;
    let localBounds = obj.bounds ?? mesh?.bounds ?? null;
    if (!localBounds && mesh?.positions?.length) {
      localBounds = computeBounds(mesh.positions);
    }
    if (!localBounds && obj.size) {
      const [sx, sy, sz] = obj.size;
      localBounds = {
        min: [-sx * 0.5, -sy * 0.5, -sz * 0.5],
        max: [sx * 0.5, sy * 0.5, sz * 0.5],
        center: [0, 0, 0],
        size: [sx, sy, sz],
        radius: Math.hypot(sx, sy, sz) * 0.5,
      };
    }
    if (!localBounds) {
      localBounds = { min: [-0.5, -0.5, -0.5], max: [0.5, 0.5, 0.5], center: [0, 0, 0], size: [1, 1, 1], radius: 0.866 };
    }

    const pos = obj.transform?.pos ?? obj.pos ?? [0, 0, 0];
    const rot = obj.transform?.rot ?? obj.rot ?? [0, 0, 0];
    const scale = obj.transform?.scale ?? obj.scale ?? [1, 1, 1];
    const quat = obj.transform?.quat ?? obj.quat ?? null;
    const matrix = obj.matrix
      ? new Float32Array(obj.matrix)
      : mat4.fromTRS(pos, rot, scale, quat);

    const worldBounds = obj.worldBounds ?? transformBounds(localBounds, matrix);
    const obb = obj.obb ?? computeNodeOBB(localBounds, matrix);

    // Resolve raw material object (preserve original flags like depthWrite / omitted ior)
    let rawMat = null;
    if (obj.material && typeof obj.material === 'object') {
      rawMat = obj.material;
    } else if (Array.isArray(sceneMaterials)) {
      const idx = obj.materialIndex ?? (typeof obj.material === 'number' ? obj.material : null);
      if (idx !== null && sceneMaterials[idx]) rawMat = sceneMaterials[idx];
      else if (typeof obj.material === 'string' || typeof obj.materialId === 'string') {
        const key = obj.material ?? obj.materialId;
        rawMat = sceneMaterials.find((m) => m && (m.id === key || m.name === key)) ?? null;
      }
    } else if (sceneMaterials && typeof sceneMaterials === 'object') {
      const key = obj.material ?? obj.materialId ?? obj.materialIndex;
      if (key !== undefined && sceneMaterials[key]) rawMat = sceneMaterials[key];
    }

    const layer = obj.layer ?? rawMat?.layer ?? ((rawMat?.transmission ?? 0) > 0.05 ? 'glass' : 'opaque');
    const sourceTag = normalizeTag(obj.sourceTag ?? rawMat?.sourceTag, id, obj.generator ?? 'node');

    objects.push({
      id,
      index: i,
      isSecondary,
      mesh,
      localBounds,
      worldBounds,
      obb,
      matrix,
      pos,
      rot,
      scale,
      material: rawMat,
      layer,
      collidable: obj.collidable !== false,
      allowOverlap: obj.allowOverlap === true,
      ignorePinClearance: obj.ignorePinClearance === true,
      isGround: obj.isGround === true || isGroundLike({ ...obj, id, layer }),
      floatingAllowed: obj.floatingAllowed === true,
      fieldGraph: obj.fieldGraph ?? null,
      sourceTag,
      raw: obj,
    });
  }

  return {
    irDoc,
    solved,
    renderScene,
    objects,
    sceneMaterials,
    constraints,
    pins,
    camera,
    sampleHeight,
    extraFields,
  };
}

// ============================================================================
// Automatic Physical, Spatial & Optical Linter
// ============================================================================

/**
 * Run automatic physical, spatial, optical, framing, and static-field lint checks
 * on a Gelatin 4 scene or 4-layer `gelatin.ir.v1` document.
 */
export function lintScene(scene, opts = {}) {
  const diagnostics = [];
  const pushDiag = (severity, code, semanticId, sourceTag, message, fixHint) => {
    diagnostics.push({
      severity,
      code,
      semanticId: semanticId ?? null,
      sourceTag: sourceTag ?? (semanticId ? makeSourceTag(semanticId) : null),
      message,
      fixHint,
    });
  };

  const budgets = { ...DEFAULT_BUDGETS, ...(opts.budgets || {}) };
  const overlapTolerance = opts.overlapTolerance ?? 1e-3;
  const groundTolerance = opts.groundTolerance ?? 0.04;
  const floatThreshold = opts.floatThreshold ?? 0.08;
  const hoistThreshold = opts.hoistThreshold ?? budgets.hoistThreshold;

  // 0. If IR document, validate schema + semver + constraints first
  if (isIRDocument(scene)) {
    const schemaDiags = validateIRDocument(scene, { maxParts: budgets.maxParts });
    for (const d of schemaDiags) diagnostics.push(d);
  }

  const ctx = extractLintObjects(scene, opts);
  const primaryObjects = ctx.objects.filter((o) => !o.isSecondary);

  // Budget checks: part count & total triangles & finite geometry
  let totalTriangles = 0;
  for (const obj of ctx.objects) {
    if (obj.mesh?.indices) totalTriangles += Math.floor(obj.mesh.indices.length / 3);
    if (isNonFiniteVec(obj.pos) || isNonFiniteVec(obj.rot) || isNonFiniteVec(obj.scale) || isNonFiniteVec(obj.matrix)) {
      pushDiag(
        'error',
        'NON_FINITE_VALUE',
        obj.id,
        obj.sourceTag,
        `Object "${obj.id}" has NaN/Infinity in transform matrix`,
        'Check transform pos/rot/scale math for division by zero or undefined inputs'
      );
    }
    if (obj.mesh?.positions) {
      const p = obj.mesh.positions;
      for (let k = 0; k < p.length; k += Math.max(3, Math.floor(p.length / 300) * 3)) {
        if (!Number.isFinite(p[k]) || !Number.isFinite(p[k + 1]) || !Number.isFinite(p[k + 2])) {
          pushDiag(
            'error',
            'NON_FINITE_GEOMETRY',
            obj.id,
            obj.sourceTag,
            `Object "${obj.id}" mesh contains NaN/Infinity vertex positions`,
            'Ensure procedural generator inputs (radii, divisions, bounds) are positive and finite'
          );
          break;
        }
      }
    }
  }

  if (primaryObjects.length > budgets.maxParts) {
    pushDiag(
      'warn',
      'BUDGET_PARTS_EXCEEDED',
      null,
      null,
      `Scene has ${primaryObjects.length} named parts (recommended limit <= ${budgets.maxParts})`,
      'Use packCompactScatter() for repeated foliage/props to keep draw and scene graph budgets tight'
    );
  }
  if (totalTriangles > budgets.maxTriangles) {
    pushDiag(
      'warn',
      'BUDGET_TRIANGLES_EXCEEDED',
      null,
      null,
      `Scene triangle count (${totalTriangles}) exceeds budget (${budgets.maxTriangles})`,
      'Reduce SDF resolution or primitive tessellation segments on background meshes'
    );
  }

  // Collect intentionally contacting / constrained pairs from layout constraints & socket pins
  const pairKey = (a, b) => (a < b ? `${a}|${b}` : `${b}|${a}`);
  const contactPairs = new Set();
  const constraintAdj = new Map();
  const addAdj = (a, b) => {
    if (!a || !b || a === b) return;
    if (!constraintAdj.has(a)) constraintAdj.set(a, new Set());
    if (!constraintAdj.has(b)) constraintAdj.set(b, new Set());
    constraintAdj.get(a).add(b);
    constraintAdj.get(b).add(a);
  };

  const groundedByConstraint = new Set();
  for (const c of ctx.constraints) {
    if (!c) continue;
    if (c.kind === 'ground' && c.subject) groundedByConstraint.add(c.subject);
    if (c.subject && typeof c.target === 'string' &&
      (c.kind === 'on' || c.kind === 'against' || c.kind === 'coaxial' || c.kind === 'tangent' || c.kind === 'revolute')) {
      contactPairs.add(pairKey(c.subject, c.target));
      addAdj(c.subject, c.target);
    }
    if (c.kind === 'span' && c.subject) {
      groundedByConstraint.add(c.subject);
      if (c.from?.node) { contactPairs.add(pairKey(c.subject, c.from.node)); addAdj(c.subject, c.from.node); }
      if (c.to?.node) { contactPairs.add(pairKey(c.subject, c.to.node)); addAdj(c.subject, c.to.node); }
    }
  }

  const worldPinnedIds = new Set();
  for (const pin of ctx.pins) {
    if (!pin) continue;
    const pid = pin.target ?? pin.nodeId ?? pin.id;
    if (pin.space === 'world') worldPinnedIds.add(pid);
    if (pin.space === 'socket' && typeof pin.socket === 'string' && pin.socket.includes('.')) {
      const hostId = pin.socket.slice(0, pin.socket.lastIndexOf('.'));
      contactPairs.add(pairKey(pid, hostId));
      addAdj(pid, hostId);
    }
  }

  const objById = new Map(primaryObjects.map((o) => [o.id, o]));

  // 1. Report any solver-level kinematic / clearance conflicts directly (if IR evaluated)
  const reportedPinViolations = new Set();
  const reportedOverlapPairs = new Set();

  if (ctx.solved?.conflicts?.length) {
    for (const cf of ctx.solved.conflicts) {
      if (cf.code === 'PIN_CLEARANCE_VIOLATION') {
        const key = `${cf.pinId}|${cf.offenderId}`;
        reportedPinViolations.add(key);
        const offender = objById.get(cf.offenderId);
        pushDiag(
          'error',
          'PIN_CLEARANCE_VIOLATION',
          cf.offenderId,
          offender?.sourceTag ?? makeSourceTag(cf.offenderId),
          cf.message,
          `Run planPatch() to apply asymmetric_expand or rebind_pin away from pinned "${cf.pinNodeId}" (clear >= ${cf.requiredClearance}m)`
        );
      } else if (cf.code === 'OBB_OVERLAP') {
        reportedOverlapPairs.add(pairKey(cf.nodeA, cf.nodeB));
        const aObj = objById.get(cf.nodeA);
        const pv = cf.penetrationVector ?? [0, 0, 0];
        pushDiag(
          'error',
          'OBB_INTERPENETRATION',
          cf.nodeA,
          aObj?.sourceTag ?? makeSourceTag(cf.nodeA),
          cf.message,
          `Separate "${cf.nodeB}" by [${pv.map((v) => Number(v.toFixed(3))).join(', ')}] or use constrain.against()/constrain.clearance()`
        );
      } else {
        const sem = cf.subject ?? cf.gearA ?? cf.nodeA ?? null;
        const targetObj = sem ? objById.get(sem) : null;
        pushDiag(
          cf.severity ?? 'error',
          cf.code ?? 'CONSTRAINT_CONFLICT',
          sem,
          targetObj?.sourceTag ?? (sem ? makeSourceTag(sem) : null),
          cf.message ?? `Constraint conflict: ${cf.code}`,
          'Adjust constraint parameters or gear pitch/phase via constrain.tangent() / constrain.clearance()'
        );
      }
    }
  }

  // 2. Pin clearance checks (for runtime scenes that did not run evaluateIR)
  if (!ctx.solved && ctx.pins.length > 0) {
    for (const pin of ctx.pins) {
      const clearanceRadius = pin?.clearanceRadius ?? 0;
      if (clearanceRadius <= 0) continue;
      const pinId = pin.id ?? pin.target;
      const pinNodeId = pin.target ?? pin.nodeId ?? pin.id;
      const pinNode = objById.get(pinNodeId);
      const pinPos = pin.space === 'world' && pin.worldPos
        ? pin.worldPos
        : (pinNode ? pinNode.pos : null);
      if (!pinPos) continue;
      const attachedHostId = pin.space === 'socket' && typeof pin.socket === 'string' && pin.socket.includes('.')
        ? pin.socket.slice(0, pin.socket.lastIndexOf('.'))
        : null;

      for (const other of primaryObjects) {
        if (other.id === pinNodeId || other.id === attachedHostId) continue;
        if (!other.collidable || other.ignorePinClearance || other.isGround) continue;
        const pinMinY = pinNode ? pinNode.worldBounds.min[1] : pinPos[1] - clearanceRadius;
        const pinMaxY = pinNode ? pinNode.worldBounds.max[1] : pinPos[1] + clearanceRadius;
        if (other.worldBounds.max[1] < pinMinY - clearanceRadius || other.worldBounds.min[1] > pinMaxY + clearanceRadius) continue;

        const check = testObbPinClearance(other.obb, pinPos, clearanceRadius, { horizontalOnly: true });
        if (check.violated) {
          reportedPinViolations.add(`${pinId}|${other.id}`);
          pushDiag(
            'error',
            'PIN_CLEARANCE_VIOLATION',
            other.id,
            other.sourceTag,
            `Object "${other.id}" violates clearance (${clearanceRadius.toFixed(3)}m) of pinned "${pinNodeId}" (distance=${check.distance.toFixed(3)}m, penetration=${check.penetrationDepth.toFixed(3)}m)`,
            `Shift "${other.id}" by [${check.penetrationVector.map((v) => Number(v.toFixed(3))).join(', ')}] or rebind pin "${pinId}" to a socket`
          );
        }
      }
    }
  }

  // 3. Interpenetrating OBBs (exact 15-axis SAT via testObbOverlap)
  if (opts.checkOverlaps !== false) {
    for (let i = 0; i < primaryObjects.length; i++) {
      const a = primaryObjects[i];
      if (!a.collidable || a.allowOverlap || a.isGround || a.layer === 'water') continue;
      for (let j = i + 1; j < primaryObjects.length; j++) {
        const b = primaryObjects[j];
        if (!b.collidable || b.allowOverlap || b.isGround || b.layer === 'water') continue;
        const pk = pairKey(a.id, b.id);
        if (contactPairs.has(pk) || reportedOverlapPairs.has(pk)) continue;
        // Skip pairs already flagged as pin clearance violation
        if (reportedPinViolations.has(`${a.id}|${b.id}`) || reportedPinViolations.has(`${b.id}|${a.id}`)) continue;

        // Fast AABB broadphase reject
        const wa = a.worldBounds, wb = b.worldBounds;
        if (
          wa.max[0] <= wb.min[0] + overlapTolerance || wb.max[0] <= wa.min[0] + overlapTolerance ||
          wa.max[1] <= wb.min[1] + overlapTolerance || wb.max[1] <= wa.min[1] + overlapTolerance ||
          wa.max[2] <= wb.min[2] + overlapTolerance || wb.max[2] <= wa.min[2] + overlapTolerance
        ) {
          continue;
        }

        const sat = testObbOverlap(a.obb, b.obb, overlapTolerance);
        if (sat.overlaps) {
          reportedOverlapPairs.add(pk);
          const pv = sat.penetrationVector.map((v) => Number(v.toFixed(3)));
          pushDiag(
            'error',
            'OBB_INTERPENETRATION',
            a.id,
            a.sourceTag,
            `Solid OBB interpenetration between "${a.id}" and "${b.id}" (depth=${sat.penetrationDepth.toFixed(4)}m)`,
            `Translate "${b.id}" by [${pv.join(', ')}] or replace manual placement with constrain.against("${b.id}", "${a.id}")`
          );
        }
      }
    }
  }

  // 4. Floating / Disconnected Geometry & Ungrounded Objects
  if (opts.checkGrounding !== false && primaryObjects.length > 0) {
    const groundObjects = primaryObjects.filter((o) => o.isGround && o.layer !== 'water');

    const getSupportGroundY = (obj) => {
      if (typeof ctx.sampleHeight === 'function') {
        return ctx.sampleHeight(obj.worldBounds.center[0], obj.worldBounds.center[2]);
      }
      // Check highest ground object covering this object's XZ footprint
      let bestY = null;
      const cx = obj.worldBounds.center[0];
      const cz = obj.worldBounds.center[2];
      for (const g of groundObjects) {
        if (g.id === obj.id) continue;
        if (cx >= g.worldBounds.min[0] - 0.05 && cx <= g.worldBounds.max[0] + 0.05 &&
            cz >= g.worldBounds.min[2] - 0.05 && cz <= g.worldBounds.max[2] + 0.05) {
          if (bestY === null || g.worldBounds.max[1] > bestY) {
            bestY = g.worldBounds.max[1];
          }
        }
      }
      return bestY !== null ? bestY : (opts.groundY ?? 0);
    };

    // Build support graph: edge (a <-> b) if AABB/OBB surfaces touch or overlap within contactTol
    const contactTol = opts.contactTolerance ?? 0.05;
    const supportAdj = new Map();
    for (const o of primaryObjects) supportAdj.set(o.id, new Set(constraintAdj.get(o.id) || []));

    for (let i = 0; i < primaryObjects.length; i++) {
      const a = primaryObjects[i];
      for (let j = i + 1; j < primaryObjects.length; j++) {
        const b = primaryObjects[j];
        const wa = a.worldBounds, wb = b.worldBounds;
        const gapX = Math.max(0, wa.min[0] - wb.max[0], wb.min[0] - wa.max[0]);
        const gapY = Math.max(0, wa.min[1] - wb.max[1], wb.min[1] - wa.max[1]);
        const gapZ = Math.max(0, wa.min[2] - wb.max[2], wb.min[2] - wa.max[2]);
        if (gapX <= contactTol && gapY <= contactTol && gapZ <= contactTol) {
          supportAdj.get(a.id).add(b.id);
          supportAdj.get(b.id).add(a.id);
        }
      }
    }

    // Seed grounded set: ground objects, world pins, objects resting on/straddling groundY, or ground-constrained
    const groundedSet = new Set();
    const queue = [];
    const markGrounded = (id) => {
      if (!groundedSet.has(id)) {
        groundedSet.add(id);
        queue.push(id);
      }
    };

    for (const o of primaryObjects) {
      if (o.isGround || o.floatingAllowed || o.layer === 'water' || worldPinnedIds.has(o.id) || groundedByConstraint.has(o.id)) {
        markGrounded(o.id);
        continue;
      }
      const gy = getSupportGroundY(o);
      const minY = o.worldBounds.min[1];
      const maxY = o.worldBounds.max[1];
      // Resting on ground (within tolerance) or straddling ground plane (e.g. centered studio hero)
      if (minY <= gy + groundTolerance && maxY >= gy - groundTolerance) {
        markGrounded(o.id);
      }
    }

    // Flood-fill structural support connectivity
    while (queue.length > 0) {
      const curr = queue.shift();
      for (const nxt of supportAdj.get(curr) || []) {
        markGrounded(nxt);
      }
    }

    for (const o of primaryObjects) {
      if (o.isGround || o.floatingAllowed || o.layer === 'water') continue;
      const gy = getSupportGroundY(o);
      const gapAboveGround = o.worldBounds.min[1] - gy;

      if (o.worldBounds.max[1] < gy - floatThreshold) {
        pushDiag(
          'warn',
          'BURIED_OBJECT',
          o.id,
          o.sourceTag,
          `Object "${o.id}" lies entirely below ground (top Y=${o.worldBounds.max[1].toFixed(3)}m < ground=${gy.toFixed(3)}m)`,
          `Apply constrain.ground("${o.id}") to place it cleanly on the surface`
        );
        continue;
      }

      if (!groundedSet.has(o.id) && gapAboveGround > groundTolerance) {
        const neighbors = supportAdj.get(o.id);
        const isDisconnected = !neighbors || neighbors.size === 0;
        if (isDisconnected && gapAboveGround >= floatThreshold) {
          pushDiag(
            'warn',
            'FLOATING_GEOMETRY',
            o.id,
            o.sourceTag,
            `Object "${o.id}" is floating and disconnected (${gapAboveGround.toFixed(3)}m above ground Y=${gy.toFixed(3)}m with no physical support)`,
            `Add constrain.ground("${o.id}") or constrain.on("${o.id}", "<supportId>")`
          );
        } else {
          pushDiag(
            'warn',
            'UNGROUNDED_OBJECT',
            o.id,
            o.sourceTag,
            `Object "${o.id}" is ungrounded (${gapAboveGround.toFixed(3)}m above ground Y=${gy.toFixed(3)}m without grounded support chain)`,
            `Ground the supporting base object with constrain.ground() or anchor "${o.id}" with constrain.on()`
          );
        }
      }
    }
  }

  // 5. Material Optical Checks (Dielectric Albedo Luminance & Glass depthWrite/IOR) + Static Field Hoist Analysis
  const checkedMaterials = new Set();
  const inspectMaterial = (mat, semanticId, fallbackTag, layerHint = 'opaque') => {
    if (!mat || typeof mat !== 'object') return;
    const matKey = mat.id ? `mat:${mat.id}` : `obj:${semanticId}`;
    if (checkedMaterials.has(matKey)) return;
    checkedMaterials.add(matKey);

    const tag = normalizeTag(mat.sourceTag ?? fallbackTag, semanticId, 'material');
    const layer = mat.layer ?? layerHint ?? 'opaque';
    const metallic = Number(mat.metallic ?? mat.metalness ?? 0);
    const transmission = Number(mat.transmission ?? 0);
    const opacity = mat.opacity !== undefined ? Number(mat.opacity) : 1;
    const isTransparent = layer === 'glass' || layer === 'wboit' || transmission > 0.05 || opacity < 0.98 || mat.transparent === true;
    const isGlassLike = layer === 'glass' || transmission > 0.05;

    // 5a. Out-of-range dielectric albedo luminance (< 0.03 black crush or > 0.90 AgX highlight clip)
    const rawColor = mat.albedo ?? mat.baseColor ?? mat.color;
    const rgb = parseLinearRgb(rawColor);
    const emissiveRgb = parseLinearRgb(mat.emissive);
    const emissiveLum = emissiveRgb ? rec709Luminance(emissiveRgb) * (mat.emissiveIntensity ?? 1) : 0;

    if (rgb && metallic < 0.5 && !isGlassLike && layer !== 'water' && emissiveLum < 0.5) {
      const lum = rec709Luminance(rgb);
      if (lum < budgets.minDielectricLuminance) {
        pushDiag(
          'warn',
          'ALBEDO_BLACK_CRUSH',
          semanticId,
          tag,
          `Dielectric material on "${semanticId}" has linear albedo luminance ${lum.toFixed(4)} < ${budgets.minDielectricLuminance} (risks black crush under PBR/AgX)`,
          'Raise dielectric albedo luminance into 0.03–0.85 linear (darkest charcoal ~0.04 linear / #3a3a3a sRGB)'
        );
      } else if (lum > budgets.maxDielectricLuminance) {
        pushDiag(
          'warn',
          'ALBEDO_HIGHLIGHT_CLIP',
          semanticId,
          tag,
          `Dielectric material on "${semanticId}" has linear albedo luminance ${lum.toFixed(4)} > ${budgets.maxDielectricLuminance} (risks AgX highlight clipping)`,
          'Lower dielectric albedo luminance <= 0.85 linear (bright plaster/snow ~#eaeaea sRGB)'
        );
      }
    }

    // 5b. Glass / transparent optical validation (depthWrite & IOR)
    if (isTransparent) {
      if (mat.depthWrite === true) {
        pushDiag(
          'error',
          'GLASS_DEPTH_WRITE',
          semanticId,
          tag,
          `Transparent/glass material on "${semanticId}" sets depthWrite: true, breaking refraction and behind-glass sorting`,
          `Set depthWrite: false and layer: 'glass' on "${semanticId}"`
        );
      }
      if (isGlassLike) {
        const hasExplicitIor = mat.ior !== undefined && mat.ior !== null;
        const iorVal = Number(mat.ior);
        if (!hasExplicitIor && mat.kind !== 'MaterialDesc') {
          pushDiag(
            'warn',
            'GLASS_MISSING_IOR',
            semanticId,
            tag,
            `Glass/transmissive material on "${semanticId}" omits physical ior`,
            'Set physical ior (water: 1.333, crown glass: 1.50, sapphire crystal: 1.77)'
          );
        } else if (hasExplicitIor && (!Number.isFinite(iorVal) || iorVal <= 1.0 || iorVal > 3.0)) {
          pushDiag(
            'warn',
            'GLASS_INVALID_IOR',
            semanticId,
            tag,
            `Glass/transmissive material on "${semanticId}" has non-physical ior=${mat.ior}`,
            'Set ior in (1.0, 3.0] (e.g. 1.50 for crown glass, 1.77 for sapphire)'
          );
        }
        if (mat.layer === 'opaque' || (layerHint === 'opaque' && !mat.layer && transmission > 0.1)) {
          pushDiag(
            'warn',
            'GLASS_WRONG_LAYER',
            semanticId,
            tag,
            `Transmissive material (transmission=${transmission}) on "${semanticId}" is assigned to opaque layer`,
            `Set layer: 'glass' on "${semanticId}" to route through the refractive glass pass`
          );
        }
      }
    }

    // 5c. Heavy unbaked static field expressions (hoistCandidates from src/field/)
    const fg = mat.fieldGraph;
    if (fg && !mat.baked && !mat.textureBaked) {
      let candidates = fg.hoistCandidates;
      if (!Array.isArray(candidates) && fg.ast) {
        candidates = analyzeFieldGraph(fg.ast, { hoistThreshold }).hoistCandidates;
      }
      if (Array.isArray(candidates) && candidates.length > 0) {
        for (const hc of candidates) {
          if (hc.isDynamic) continue;
          const cost = hc.estimatedCost ?? 0;
          if (cost < hoistThreshold) continue;
          const sev = cost >= 60 ? 'warn' : 'hint';
          const hcTag = hc.sourceTag ?? tag;
          pushDiag(
            sev,
            'UNBAKED_STATIC_FIELD',
            semanticId,
            hcTag,
            `Heavy unbaked static field subgraph "${hc.op}" on "${semanticId}" (cost=${cost}, channel=${hc.channel ?? 'value'}) can be hoisted to ${hc.bakeTarget ?? 'Texture2DArray'}`,
            `Bake static field subgraph once via bakeProceduralMaterialArrays() (${hc.channelsRequired ?? 1}ch) instead of evaluating per fragment`
          );
        }
      }
    }
  };

  for (const obj of primaryObjects) {
    inspectMaterial(obj.material, obj.id, obj.sourceTag, obj.layer);
    if (obj.fieldGraph && !obj.material?.fieldGraph) {
      inspectMaterial({ fieldGraph: obj.fieldGraph, sourceTag: obj.sourceTag }, obj.id, obj.sourceTag, obj.layer);
    }
  }
  if (Array.isArray(ctx.sceneMaterials)) {
    ctx.sceneMaterials.forEach((m, idx) => inspectMaterial(m, m?.id ?? m?.name ?? `material_${idx}`, m?.sourceTag));
  } else if (ctx.sceneMaterials && typeof ctx.sceneMaterials === 'object') {
    for (const [k, m] of Object.entries(ctx.sceneMaterials)) {
      inspectMaterial(m, m?.id ?? k, m?.sourceTag);
    }
  }
  for (let i = 0; i < ctx.extraFields.length; i++) {
    const f = ctx.extraFields[i];
    if (!f) continue;
    const candidates = f.hoistCandidates ?? (f.ast ? analyzeFieldGraph(f.ast, { hoistThreshold }).hoistCandidates : []);
    for (const hc of candidates || []) {
      if (!hc.isDynamic && (hc.estimatedCost ?? 0) >= hoistThreshold) {
        pushDiag(
          (hc.estimatedCost ?? 0) >= 60 ? 'warn' : 'hint',
          'UNBAKED_STATIC_FIELD',
          hc.sourceTag?.semanticId ?? `field_${i}`,
          hc.sourceTag ?? makeSourceTag(`field_${i}`, { kind: 'field' }),
          `Heavy unbaked static field "${hc.op}" (cost=${hc.estimatedCost}) is hoistable to ${hc.bakeTarget ?? 'Texture2DArray'}`,
          'Bake static field expressions once into a GPU Texture2DArray slice'
        );
      }
    }
  }

  // 6. Camera Framing & Viewport Coverage Analysis (via renderSoftware + analyzeCoverage)
  let coverage = null;
  const hasRenderableMeshes = ctx.objects.some((o) => o.mesh && o.mesh.positions && o.mesh.indices && o.mesh.indices.length >= 3);
  if (opts.checkFraming !== false && hasRenderableMeshes && ctx.renderScene) {
    const rw = Math.max(32, Math.min(512, opts.renderWidth ?? 160));
    const rh = Math.max(32, Math.min(512, opts.renderHeight ?? 120));
    try {
      const res = renderSoftware(ctx.renderScene, ctx.camera, {
        width: rw,
        height: rh,
        aov: 'pickId',
      });
      coverage = analyzeCoverage(res.pickIds, res.idMap, { width: res.width, height: res.height });

      if (coverage.sceneCoveragePercent < 1.0) {
        pushDiag(
          'error',
          'CAMERA_EMPTY_FRAME',
          null,
          makeSourceTag('camera', { kind: 'camera' }),
          `Camera framing captures only ${coverage.sceneCoveragePercent.toFixed(2)}% of viewport pixels (< 1%)`,
          'Call camera.frameBounds(scene, 1.25) or verify camera eye/target/near/far planes'
        );
      } else if (coverage.sceneCoveragePercent > 96.0) {
        const hasLandscape = primaryObjects.some((o) => o.isGround);
        pushDiag(
          hasLandscape ? 'hint' : 'warn',
          'CAMERA_OVERFILLED',
          null,
          makeSourceTag('camera', { kind: 'camera' }),
          `Geometry fills ${coverage.sceneCoveragePercent.toFixed(1)}% of viewport (camera may be clipped inside geometry or zoomed too tight)`,
          'Pull camera back or call camera.frameBounds(scene, 1.3)'
        );
      }

      if (coverage.objects.length <= 64) {
        for (const co of coverage.objects) {
          const obj = objById.get(co.id);
          if (co.occluded) {
            pushDiag(
              'warn',
              'OBJECT_OCCLUDED_OR_OFFSCREEN',
              co.id,
              obj?.sourceTag ?? makeSourceTag(co.id),
              `Object "${co.id}" has 0 visible pixels in camera frame (off-screen or fully occluded)`,
              'Adjust camera viewpoint/padding or check occluding foreground solids'
            );
          } else if (co.tiny && !obj?.isGround) {
            pushDiag(
              'hint',
              'OBJECT_TINY_COVERAGE',
              co.id,
              obj?.sourceTag ?? makeSourceTag(co.id),
              `Object "${co.id}" occupies only ${co.percent.toFixed(2)}% of viewport (< 0.5%)`,
              'Move camera closer or enlarge hero detail if intended as a focal element'
            );
          } else if (co.clipped && co.clippedEdges.length >= 2 && !obj?.isGround && obj?.layer !== 'water') {
            pushDiag(
              'hint',
              'OBJECT_EDGE_CLIPPED',
              co.id,
              obj?.sourceTag ?? makeSourceTag(co.id),
              `Object "${co.id}" is clipped against ${co.clippedEdges.join(', ')} viewport edge(s)`,
              'Increase camera framing padding (e.g. camera.frameBounds(scene, 1.35))'
            );
          }
        }
      }
    } catch (err) {
      pushDiag(
        'warn',
        'FRAMING_CHECK_FAILED',
        null,
        makeSourceTag('camera', { kind: 'camera' }),
        `Software framing pass failed: ${err?.message ?? String(err)}`,
        'Verify mesh index buffers and camera parameters are valid'
      );
    }
  }

  let errors = 0, warnings = 0, hints = 0;
  for (const d of diagnostics) {
    if (d.severity === 'error') errors++;
    else if (d.severity === 'warn') warnings++;
    else hints++;
  }

  const status = errors > 0 ? 'error' : warnings > 0 ? 'warn' : 'ok';

  return {
    status,
    summary: {
      errors,
      warnings,
      hints,
      total: diagnostics.length,
      objectCount: primaryObjects.length,
      triangleCount: totalTriangles,
      sceneCoveragePercent: coverage ? coverage.sceneCoveragePercent : null,
    },
    diagnostics,
    coverage,
  };
}
