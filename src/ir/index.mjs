// @gelatin/engine/ir — 4-Layer Non-Destructive IR (gelatin.ir.v1):
// Layer 1: base (semver-pinned procedural generators keyed by stable semantic ID)
// Layer 2: layout (spatial + kinematic constraints)
// Layer 3: patches (ordered, reversible, baseRevision-checked mutations)
// Layer 4: pins (world / socket anchors with lock & clearanceRadius) + tombstones
// Plus atomic planPatch/applyPatch/undoPatch with actionable conflict remediations
// and anchor-relative save continuity across parametric geometry edits.

import { canonicalJsonHash, vec3 } from '../core/index.mjs';
import { solveConstraints } from '../constraints/index.mjs';

export const IR_SCHEMA = 'gelatin.ir.v1';

const SEMVER_RE = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/;

function deepClone(obj) {
  if (obj === null || typeof obj !== 'object') return obj;
  if (Array.isArray(obj)) return obj.map(deepClone);
  const out = {};
  for (const k of Object.keys(obj)) {
    out[k] = deepClone(obj[k]);
  }
  return out;
}

function normalizeMap(input, idField = 'id') {
  const out = {};
  if (!input) return out;
  if (Array.isArray(input)) {
    for (const item of input) {
      if (!item || !item[idField]) continue;
      out[item[idField]] = deepClone(item);
    }
  } else {
    for (const [k, v] of Object.entries(input)) {
      if (!v) continue;
      out[k] = { [idField]: k, ...deepClone(v) };
    }
  }
  return out;
}

/**
 * Create a canonical 4-Layer Non-Destructive Gelatin IR document (`gelatin.ir.v1`).
 */
export function createIR({
  base = {},
  layout = { constraints: [] },
  patches = [],
  pins = {},
  tombstones = {},
  revision = 0,
  meta = {},
} = {}) {
  const baseMap = normalizeMap(base, 'id');
  for (const [id, entry] of Object.entries(baseMap)) {
    entry.id = id;
    entry.version = entry.version ?? '1.0.0';
    if (!SEMVER_RE.test(entry.version)) {
      throw new Error(`Base generator "${id}" has invalid semver version "${entry.version}"`);
    }
    entry.generator = entry.generator ?? 'primitive';
    entry.params = entry.params ? deepClone(entry.params) : {};
    if (entry.material !== undefined) entry.material = deepClone(entry.material);
  }

  const constraints = Array.isArray(layout)
    ? deepClone(layout)
    : deepClone(layout?.constraints ?? []);

  const pinMap = normalizeMap(pins, 'id');
  for (const [id, pin] of Object.entries(pinMap)) {
    pin.id = id;
    pin.target = pin.target ?? id;
    pin.space = pin.space ?? 'world';
    pin.lock = pin.lock ?? (pin.space === 'world' ? 'position' : 'socket');
    pin.clearanceRadius = pin.clearanceRadius ?? 0;
  }

  return {
    schema: IR_SCHEMA,
    revision: Number.isInteger(revision) ? revision : 0,
    base: baseMap,
    layout: { constraints },
    patches: deepClone(patches),
    pins: pinMap,
    tombstones: normalizeMap(tombstones, 'id'),
    meta: deepClone(meta),
  };
}

/**
 * Deterministic canonical content hash of an IR document.
 */
export function hashIR(ir) {
  return canonicalJsonHash(ir);
}

// ============================================================================
// IR -> CONSTRAINT SOLVER BRIDGE
// ============================================================================
function defaultBuildNode(entry) {
  const p = entry.params || {};
  let size = entry.size ? [...entry.size] : null;
  if (!size) {
    if (p.size && Array.isArray(p.size)) {
      size = [...p.size];
    } else if (p.width !== undefined || p.length !== undefined || p.depth !== undefined) {
      size = [
        p.width ?? p.w ?? 1,
        p.height ?? p.h ?? p.thickness ?? p.deckThickness ?? 1,
        p.length ?? p.depth ?? p.d ?? 1,
      ];
    } else if (p.radius !== undefined) {
      const r = p.radius;
      const h = p.height ?? r * 2;
      size = [r * 2, h, r * 2];
    } else if (p.teeth !== undefined && p.module !== undefined) {
      const outerR = 0.5 * p.module * p.teeth + p.module;
      const thick = p.thickness ?? 0.0012;
      size = [outerR * 2, thick, outerR * 2];
    } else {
      size = [1, 1, 1];
    }
  }

  const node = {
    id: entry.id,
    pos: entry.pos ? [...entry.pos] : [...(p.pos ?? [0, 0, 0])],
    rot: entry.rot ? [...entry.rot] : [...(p.rot ?? [0, 0, 0])],
    scale: entry.scale ? [...entry.scale] : [...(p.scale ?? [1, 1, 1])],
    size,
    params: { ...p },
    sockets: entry.sockets ? deepClone(entry.sockets) : {},
    collidable: entry.collidable !== false,
    allowOverlap: entry.allowOverlap === true,
    ignorePinClearance: entry.ignorePinClearance === true,
  };
  if (entry.bounds) node.bounds = deepClone(entry.bounds);
  if (entry.gear) node.gear = deepClone(entry.gear);
  else if (p.teeth !== undefined && p.module !== undefined) {
    node.gear = {
      teeth: p.teeth,
      module: p.module,
      pitchRadius: 0.5 * p.module * p.teeth,
      outerRadius: 0.5 * p.module * p.teeth + p.module,
      thickness: p.thickness ?? 0.0012,
      axis: p.axis ?? 'y',
    };
  }
  return node;
}

/**
 * Evaluate an IR document through the spatial + kinematic constraint solver,
 * returning resolved transforms, sockets, conflicts, diagnostics, and save anchors.
 */
export function evaluateIR(ir, buildContext = {}) {
  if (typeof buildContext.evaluate === 'function') {
    return buildContext.evaluate(ir);
  }
  const nodes = [];
  for (const [id, entry] of Object.entries(ir.base)) {
    if (ir.tombstones && ir.tombstones[id]) continue;
    const node = typeof buildContext.buildNode === 'function'
      ? buildContext.buildNode(entry, ir)
      : defaultBuildNode(entry);
    if (node) nodes.push(node);
  }

  // Merge live base params (like width, lateralShift) onto matching span constraints if not explicitly hardcoded
  const constraints = (ir.layout?.constraints || []).map((c) => {
    const copy = deepClone(c);
    if (copy.kind === 'span' && copy.subject && ir.base[copy.subject]) {
      const bp = ir.base[copy.subject].params || {};
      if (bp.width !== undefined) copy.width = bp.width;
      if (bp.deckThickness !== undefined) copy.deckThickness = bp.deckThickness;
      else if (bp.thickness !== undefined) copy.deckThickness = bp.thickness;
      if (bp.lateralShift !== undefined) copy.lateralShift = bp.lateralShift;
    }
    return copy;
  });

  const pins = Object.values(ir.pins || {});
  const solved = solveConstraints(nodes, constraints, pins, buildContext.env || {});
  solved.anchors = extractAnchors(solved.resolvedNodes);
  return solved;
}

// ============================================================================
// PATCH NORMALIZATION, APPLICATION & EXACT INVERSE GENERATION
// ============================================================================
function normalizePatchOps(patch) {
  if (Array.isArray(patch.ops)) return deepClone(patch.ops);
  if (patch.op) {
    const { baseRevision, id, description, ...rest } = patch;
    return [deepClone(rest)];
  }
  return [];
}

function executeOp(ir, op, inverseOps, impact) {
  switch (op.op) {
    case 'set_param':
    case 'update_base': {
      const id = op.target ?? op.id;
      const entry = ir.base[id];
      if (!entry) {
        throw new Error(`Patch target "${id}" does not exist in IR base layer`);
      }
      const prevSnapshot = deepClone(entry);
      inverseOps.push({ op: '__restore_base_entry', target: id, snapshot: prevSnapshot });

      let geomChanged = false;
      let matChanged = false;
      let colChanged = false;

      if (op.params && typeof op.params === 'object') {
        for (const [k, v] of Object.entries(op.params)) {
          if (canonicalJsonHash(entry.params[k]) !== canonicalJsonHash(v)) {
            entry.params[k] = deepClone(v);
            geomChanged = true;
            colChanged = true;
          }
        }
      }
      if (op.key !== undefined) {
        if (canonicalJsonHash(entry.params[op.key]) !== canonicalJsonHash(op.value)) {
          entry.params[op.key] = deepClone(op.value);
          geomChanged = true;
          colChanged = true;
        }
      }
      if (op.pos !== undefined) {
        entry.pos = [...op.pos];
        colChanged = true;
      }
      if (op.rot !== undefined) {
        entry.rot = [...op.rot];
        colChanged = true;
      }
      if (op.scale !== undefined) {
        entry.scale = [...op.scale];
        geomChanged = true;
        colChanged = true;
      }
      if (op.version !== undefined) {
        if (!SEMVER_RE.test(op.version)) throw new Error(`Invalid semver "${op.version}"`);
        entry.version = op.version;
        geomChanged = true;
        colChanged = true;
      }
      if (op.material !== undefined) {
        entry.material = typeof op.material === 'object' && entry.material && typeof entry.material === 'object'
          ? { ...entry.material, ...deepClone(op.material) }
          : deepClone(op.material);
        matChanged = true;
      }
      if (geomChanged) impact.geometryRebuilt.add(id);
      if (matChanged) impact.materialsUpdated.add(id);
      if (colChanged) impact.collisionRebuilt.add(id);
      break;
    }

    case 'set_material': {
      const id = op.target ?? op.id;
      const entry = ir.base[id];
      if (!entry) throw new Error(`Material target "${id}" does not exist in IR base layer`);
      const hadMaterial = Object.prototype.hasOwnProperty.call(entry, 'material');
      const prevMat = hadMaterial ? deepClone(entry.material) : undefined;
      inverseOps.push({ op: '__restore_material', target: id, hadMaterial, material: prevMat });
      if (typeof op.material === 'object' && entry.material && typeof entry.material === 'object' && op.replace !== true) {
        entry.material = { ...entry.material, ...deepClone(op.material) };
      } else {
        entry.material = deepClone(op.material);
      }
      impact.materialsUpdated.add(id);
      break;
    }

    case 'add_base': {
      const node = deepClone(op.node ?? op.entry);
      const id = node.id ?? op.target;
      node.id = id;
      node.version = node.version ?? '1.0.0';
      node.generator = node.generator ?? 'primitive';
      node.params = node.params ?? {};
      const existed = Object.prototype.hasOwnProperty.call(ir.base, id);
      const prevEntry = existed ? deepClone(ir.base[id]) : null;
      const prevTomb = ir.tombstones[id] ? deepClone(ir.tombstones[id]) : null;
      inverseOps.push({ op: '__undo_add_base', target: id, existed, prevEntry, prevTomb });
      ir.base[id] = node;
      delete ir.tombstones[id];
      impact.geometryRebuilt.add(id);
      impact.collisionRebuilt.add(id);
      break;
    }

    case 'delete_base':
    case 'tombstone': {
      const id = op.target ?? op.id;
      const entry = ir.base[id];
      if (!entry) throw new Error(`Tombstone target "${id}" does not exist`);
      const prevEntry = deepClone(entry);
      const prevTomb = ir.tombstones[id] ? deepClone(ir.tombstones[id]) : null;
      inverseOps.push({ op: '__undo_tombstone', target: id, prevEntry, prevTomb });
      ir.tombstones[id] = {
        id,
        deletedAtRevision: ir.revision + 1,
        reason: op.reason ?? 'deleted',
        snapshot: prevEntry,
      };
      delete ir.base[id];
      impact.collisionRebuilt.add(id);
      break;
    }

    case 'restore_tombstone': {
      const id = op.target ?? op.id;
      const tomb = ir.tombstones[id];
      if (!tomb) throw new Error(`No tombstone found for "${id}"`);
      inverseOps.push({ op: '__undo_restore_tombstone', target: id, prevTomb: deepClone(tomb) });
      ir.base[id] = deepClone(tomb.snapshot);
      delete ir.tombstones[id];
      impact.geometryRebuilt.add(id);
      impact.collisionRebuilt.add(id);
      break;
    }

    case 'add_constraint': {
      const c = deepClone(op.constraint);
      const idx = ir.layout.constraints.length;
      inverseOps.push({ op: '__remove_constraint_at', index: idx });
      ir.layout.constraints.push(c);
      if (c.subject) {
        if (c.kind === 'span') impact.geometryRebuilt.add(c.subject);
        impact.collisionRebuilt.add(c.subject);
      }
      break;
    }

    case 'update_constraint': {
      const idx = op.index !== undefined
        ? op.index
        : ir.layout.constraints.findIndex((c) =>
          (op.constraintId && c.id === op.constraintId) ||
          (op.subject && c.subject === op.subject && (!op.kind || c.kind === op.kind))
        );
      if (idx < 0 || idx >= ir.layout.constraints.length) {
        throw new Error(`Constraint not found for update_constraint`);
      }
      const prev = deepClone(ir.layout.constraints[idx]);
      inverseOps.push({ op: '__restore_constraint_at', index: idx, constraint: prev });
      ir.layout.constraints[idx] = { ...ir.layout.constraints[idx], ...deepClone(op.changes ?? op.constraint) };
      const subj = ir.layout.constraints[idx].subject;
      if (subj) {
        if (ir.layout.constraints[idx].kind === 'span') impact.geometryRebuilt.add(subj);
        impact.collisionRebuilt.add(subj);
      }
      break;
    }

    case 'remove_constraint': {
      const idx = op.index !== undefined
        ? op.index
        : ir.layout.constraints.findIndex((c) =>
          (op.constraintId && c.id === op.constraintId) ||
          (op.subject && c.subject === op.subject && (!op.kind || c.kind === op.kind))
        );
      if (idx < 0 || idx >= ir.layout.constraints.length) {
        throw new Error(`Constraint not found for remove_constraint`);
      }
      const prev = deepClone(ir.layout.constraints[idx]);
      inverseOps.push({ op: '__insert_constraint_at', index: idx, constraint: prev });
      ir.layout.constraints.splice(idx, 1);
      if (prev.subject) impact.collisionRebuilt.add(prev.subject);
      break;
    }

    case 'set_pin':
    case 'rebind_pin': {
      const pinId = op.pinId ?? op.id ?? op.pin?.id ?? op.target;
      const existed = Object.prototype.hasOwnProperty.call(ir.pins, pinId);
      const prevPin = existed ? deepClone(ir.pins[pinId]) : null;
      inverseOps.push({ op: '__restore_pin', pinId, existed, prevPin });

      const basePin = existed ? deepClone(ir.pins[pinId]) : { id: pinId, target: op.target ?? pinId };
      const updates = op.pin ? deepClone(op.pin) : {
        ...(op.space !== undefined ? { space: op.space } : {}),
        ...(op.socket !== undefined ? { socket: op.socket } : {}),
        ...(op.worldPos !== undefined ? { worldPos: [...op.worldPos] } : {}),
        ...(op.offset !== undefined ? { offset: [...op.offset] } : {}),
        ...(op.lock !== undefined ? { lock: op.lock } : {}),
        ...(op.clearanceRadius !== undefined ? { clearanceRadius: op.clearanceRadius } : {}),
      };
      const merged = { ...basePin, ...updates, id: pinId };
      if (merged.space === 'socket') {
        delete merged.worldPos;
        if (op.lock === undefined && prevPin?.lock === 'position') merged.lock = 'socket';
      } else if (merged.space === 'world') {
        delete merged.socket;
      }
      ir.pins[pinId] = merged;
      if (merged.target) impact.collisionRebuilt.add(merged.target);
      break;
    }

    case 'remove_pin': {
      const pinId = op.pinId ?? op.id ?? op.target;
      if (!Object.prototype.hasOwnProperty.call(ir.pins, pinId)) {
        throw new Error(`Pin "${pinId}" not found`);
      }
      const prevPin = deepClone(ir.pins[pinId]);
      inverseOps.push({ op: '__restore_pin', pinId, existed: true, prevPin });
      delete ir.pins[pinId];
      if (prevPin.target) impact.collisionRebuilt.add(prevPin.target);
      break;
    }

    // Internal exact inverse ops (used exclusively by undoPatch)
    case '__restore_base_entry':
      ir.base[op.target] = deepClone(op.snapshot);
      break;
    case '__restore_material':
      if (op.hadMaterial) ir.base[op.target].material = deepClone(op.material);
      else delete ir.base[op.target].material;
      break;
    case '__undo_add_base':
      if (op.existed) ir.base[op.target] = deepClone(op.prevEntry);
      else delete ir.base[op.target];
      if (op.prevTomb) ir.tombstones[op.target] = deepClone(op.prevTomb);
      break;
    case '__undo_tombstone':
      ir.base[op.target] = deepClone(op.prevEntry);
      if (op.prevTomb) ir.tombstones[op.target] = deepClone(op.prevTomb);
      else delete ir.tombstones[op.target];
      break;
    case '__undo_restore_tombstone':
      delete ir.base[op.target];
      ir.tombstones[op.target] = deepClone(op.prevTomb);
      break;
    case '__remove_constraint_at':
      ir.layout.constraints.splice(op.index, 1);
      break;
    case '__restore_constraint_at':
      ir.layout.constraints[op.index] = deepClone(op.constraint);
      break;
    case '__insert_constraint_at':
      ir.layout.constraints.splice(op.index, 0, deepClone(op.constraint));
      break;
    case '__restore_pin':
      if (op.existed) ir.pins[op.pinId] = deepClone(op.prevPin);
      else delete ir.pins[op.pinId];
      break;
    default:
      throw new Error(`Unsupported IR patch op "${op.op}"`);
  }
}

// ============================================================================
// ACTIONABLE REMEDIATION SYNTHESIS (asymmetric_expand, rebind_pin)
// ============================================================================
function buildRemediationsForConflict(conflict, originalIR, candidateIR, originalOps, resolvedScene) {
  const rems = [];
  if (conflict.code !== 'PIN_CLEARANCE_VIOLATION') return rems;

  const offenderId = conflict.offenderId;
  const pinId = conflict.pinId;
  const offenderNode = resolvedScene.resolvedNodes?.[offenderId];
  const offenderBase = candidateIR.base[offenderId];
  const origBase = originalIR.base[offenderId];
  const penVec = conflict.penetrationVector ?? [0, 0, 0];

  // Remediation 1: asymmetric_expand — expand free side while holding pinned side clear!
  if (offenderNode && offenderBase) {
    const rightAxis = offenderNode.spanFrame?.right ?? offenderNode.obb?.axes?.[0] ?? [1, 0, 0];
    const projRight = vec3.dot(penVec, rightAxis);
    const dirSign = projRight >= 0 ? 1 : -1;
    const minShiftMag = Math.abs(projRight) > 1e-5 ? Math.abs(projRight) : conflict.penetrationDepth;
    const safetyEps = 0.02;

    // If width increased on a spanning structure, check if keeping the pin-facing edge fixed
    // (deltaWidth / 2) is at least as large as the required clearance shift; pick max for clean alignment!
    const oldW = origBase?.params?.width;
    const newW = offenderBase?.params?.width;
    const halfDeltaW = (typeof oldW === 'number' && typeof newW === 'number' && newW > oldW)
      ? (newW - oldW) * 0.5
      : 0;
    const shiftAmount = dirSign * Math.max(minShiftMag + safetyEps, halfDeltaW);
    const prevShift = offenderBase.params?.lateralShift ?? 0;
    const nextShift = Number((prevShift + shiftAmount).toFixed(4));

    const asymOps = deepClone(originalOps);
    if (offenderNode.spanFrame || offenderBase.params?.width !== undefined) {
      asymOps.push({
        op: 'set_param',
        target: offenderId,
        params: { lateralShift: nextShift },
      });
    } else {
      const nextPos = vec3.add(offenderNode.pos, vec3.scale(penVec, 1 + safetyEps / Math.max(conflict.penetrationDepth, 1e-4)));
      asymOps.push({
        op: 'update_base',
        target: offenderId,
        pos: nextPos,
      });
    }

    rems.push({
      strategy: 'asymmetric_expand',
      conflictCode: conflict.code,
      pinId,
      offenderId,
      lateralShift: nextShift,
      deltaShift: shiftAmount,
      description: `Expand "${offenderId}" asymmetrically away from world-pinned "${conflict.pinNodeId}" (lateralShift=${nextShift}m) to preserve ${conflict.requiredClearance}m clearance.`,
      suggestedPatch: {
        baseRevision: originalIR.revision,
        description: `Asymmetric expansion of ${offenderId} clearing ${pinId}`,
        ops: asymOps,
      },
    });
  }

  // Remediation 2: rebind_pin — rebind world pin to nearest compatible socket on offender
  if (offenderNode && offenderNode.worldSockets && Object.keys(offenderNode.worldSockets).length > 0) {
    let bestSocket = null;
    let bestDist = Infinity;
    const pinPos = conflict.pinPos ?? [0, 0, 0];
    for (const [sName, sVal] of Object.entries(offenderNode.worldSockets)) {
      if (sName === 'deck_center') continue; // prefer perimeter/rail sockets
      const d = vec3.dist(pinPos, sVal.pos);
      if (d < bestDist) {
        bestDist = d;
        bestSocket = sName;
      }
    }
    if (!bestSocket) bestSocket = Object.keys(offenderNode.worldSockets)[0];
    const fullSocketId = `${offenderId}.${bestSocket}`;
    const rebindOps = [
      ...deepClone(originalOps),
      {
        op: 'rebind_pin',
        pinId,
        space: 'socket',
        socket: fullSocketId,
        offset: [0, 0, 0],
      },
    ];
    rems.push({
      strategy: 'rebind_pin',
      conflictCode: conflict.code,
      pinId,
      offenderId,
      socket: fullSocketId,
      description: `Rebind "${pinId}" from world space to socket "${fullSocketId}" so it rides cleanly with "${offenderId}".`,
      suggestedPatch: {
        baseRevision: originalIR.revision,
        description: `Rebind ${pinId} to ${fullSocketId} during edit`,
        ops: rebindOps,
      },
    });
  }

  return rems;
}

/**
 * Dry-run a patch against `ir` without mutating `ir`.
 * Computes exact blast radius (geometryRebuilt, geometryUnchanged, materialsUpdated,
 * collisionRebuilt, savesAffected), detects conflicts & actionable remediations,
 * and constructs a lossless `inversePatch`.
 */
export function planPatch(ir, patch, buildContext = {}) {
  const beforeHash = hashIR(ir);
  const ops = normalizePatchOps(patch);
  const patchId = patch.id ?? `patch_${ir.revision + 1}_${beforeHash.slice(-6)}`;

  // 1. Optimistic concurrency check on baseRevision
  if (patch.baseRevision !== undefined && patch.baseRevision !== ir.revision) {
    const revConflict = {
      code: 'REVISION_MISMATCH',
      severity: 'error',
      expectedRevision: ir.revision,
      receivedRevision: patch.baseRevision,
      message: `Patch baseRevision (${patch.baseRevision}) does not match current IR revision (${ir.revision})`,
      remediations: [],
    };
    return {
      ok: false,
      baseRevision: ir.revision,
      nextRevision: ir.revision,
      beforeHash,
      afterHash: beforeHash,
      geometryRebuilt: [],
      geometryUnchanged: Object.keys(ir.base).sort(),
      materialsUpdated: [],
      collisionRebuilt: [],
      savesAffected: [],
      conflicts: [revConflict],
      remediations: [],
      inversePatch: null,
      resolvedScene: null,
      candidateIR: null,
    };
  }

  // 2. Apply ops to an isolated deep clone and record exact inverse ops
  const candidateIR = deepClone(ir);
  const inverseOps = [];
  const impact = {
    geometryRebuilt: new Set(),
    materialsUpdated: new Set(),
    collisionRebuilt: new Set(),
  };

  for (const op of ops) {
    executeOp(candidateIR, op, inverseOps, impact);
  }

  // Propagate downstream layout dependencies (e.g. a node placed `on` or `tangent` to a rebuilt node
  // needs its collision/world placement refreshed, without unnecessarily rebuilding unchanged meshes!)
  const constraints = candidateIR.layout?.constraints || [];
  let changed = true;
  while (changed) {
    changed = false;
    for (const c of constraints) {
      if (!c.subject) continue;
      const depHit =
        (typeof c.target === 'string' && impact.collisionRebuilt.has(c.target)) ||
        (c.from?.node && impact.collisionRebuilt.has(c.from.node)) ||
        (c.to?.node && impact.collisionRebuilt.has(c.to.node));
      if (depHit && !impact.collisionRebuilt.has(c.subject)) {
        impact.collisionRebuilt.add(c.subject);
        if (c.kind === 'span') impact.geometryRebuilt.add(c.subject);
        changed = true;
      }
    }
  }

  // Advance revision and log patch on candidateIR
  candidateIR.revision = ir.revision + 1;
  candidateIR.patches.push({
    id: patchId,
    baseRevision: ir.revision,
    appliedRevision: candidateIR.revision,
    description: patch.description ?? null,
    ops: deepClone(ops),
  });

  // 3. Evaluate spatial + kinematic constraints on candidateIR
  const resolvedScene = evaluateIR(candidateIR, buildContext);
  const conflicts = (resolvedScene.conflicts || []).map((cf) => {
    const rems = buildRemediationsForConflict(cf, ir, candidateIR, ops, resolvedScene);
    return { ...cf, remediations: rems };
  });
  const remediations = conflicts.flatMap((cf) => cf.remediations || []);

  const activeIds = Object.keys(candidateIR.base).sort();
  const geometryRebuilt = activeIds.filter((id) => impact.geometryRebuilt.has(id));
  const geometryUnchanged = activeIds.filter((id) => !impact.geometryRebuilt.has(id));
  const materialsUpdated = activeIds.filter((id) => impact.materialsUpdated.has(id));
  const collisionRebuilt = Array.from(impact.collisionRebuilt).sort();

  // Compute affected save records
  const savesAffected = [];
  if (Array.isArray(buildContext.saves)) {
    for (const save of buildContext.saves) {
      if (save && (impact.geometryRebuilt.has(save.anchorId) || impact.collisionRebuilt.has(save.anchorId))) {
        savesAffected.push(save.id ?? save.anchorId);
      }
    }
  }

  const afterHash = hashIR(candidateIR);
  const inversePatch = {
    kind: 'inverse',
    patchId,
    fromRevision: candidateIR.revision,
    toRevision: ir.revision,
    expectedBeforeHash: afterHash,
    restoredHash: beforeHash,
    popPatchCount: 1,
    ops: inverseOps.reverse(),
  };

  const hasErrorConflict = conflicts.some((c) => (c.severity ?? 'error') === 'error');
  return {
    ok: !hasErrorConflict,
    baseRevision: ir.revision,
    nextRevision: candidateIR.revision,
    beforeHash,
    afterHash,
    geometryRebuilt,
    geometryUnchanged,
    materialsUpdated,
    collisionRebuilt,
    savesAffected,
    conflicts,
    remediations,
    inversePatch,
    resolvedScene,
    candidateIR,
  };
}

/**
 * Atomically apply a patch to `ir`. NEVER mutates `ir`, and returns `ok: false` with the
 * unchanged `ir` if any error conflict or revision mismatch occurs!
 */
export function applyPatch(ir, patch, buildContext = {}) {
  const plan = planPatch(ir, patch, buildContext);
  if (!plan.ok) {
    return {
      ok: false,
      ir,
      inversePatch: null,
      conflicts: plan.conflicts,
      remediations: plan.remediations,
      plan,
    };
  }
  return {
    ok: true,
    ir: plan.candidateIR,
    inversePatch: plan.inversePatch,
    conflicts: [],
    remediations: [],
    plan,
  };
}

/**
 * Losslessly undo a previously applied patch using its generated `inversePatch`.
 * Guarantees exact restoration of prior IR state and identical `hashIR(undone.ir)`.
 */
export function undoPatch(ir, inversePatch, buildContext = {}) {
  if (!inversePatch || inversePatch.kind !== 'inverse') {
    throw new Error('undoPatch requires a valid inversePatch returned by applyPatch/planPatch');
  }
  const beforeHash = hashIR(ir);
  if (!buildContext.force && inversePatch.fromRevision !== ir.revision) {
    return {
      ok: false,
      ir,
      beforeHash,
      afterHash: beforeHash,
      exactMatch: false,
      error: `Cannot undo patch from revision ${inversePatch.fromRevision} when IR is at revision ${ir.revision}`,
    };
  }

  const restored = deepClone(ir);
  const dummyInverse = [];
  const dummyImpact = { geometryRebuilt: new Set(), materialsUpdated: new Set(), collisionRebuilt: new Set() };

  for (const op of inversePatch.ops) {
    executeOp(restored, op, dummyInverse, dummyImpact);
  }
  const pops = inversePatch.popPatchCount ?? 1;
  if (pops > 0 && restored.patches.length >= pops) {
    restored.patches.splice(restored.patches.length - pops, pops);
  }
  restored.revision = inversePatch.toRevision;

  const afterHash = hashIR(restored);
  return {
    ok: true,
    ir: restored,
    beforeHash,
    afterHash,
    exactMatch: afterHash === inversePatch.restoredHash,
  };
}

// ============================================================================
// ANCHOR-RELATIVE SAVE CONTINUITY (Survives bridge widening, shifting, rotation)
// ============================================================================
/**
 * Extract canonical anchor surface frames from `solveConstraints().resolvedNodes`.
 */
export function extractAnchors(resolvedNodes) {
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
 * as `{ anchorId, localUV: [u, v], heightOffset }`.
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

    const u = lx / Math.max(a.width, 1e-6) + 0.5;
    const v = lz / Math.max(a.length, 1e-6) + 0.5;
    const inside = u >= -1e-4 && u <= 1 + 1e-4 && v >= -1e-4 && v <= 1 + 1e-4;

    if (inside) {
      const score = Math.abs(ly);
      if (score < bestContainingScore) {
        bestContainingScore = score;
        bestContaining = { anchorId: a.id, localUV: [u, v], heightOffset: ly, worldPos: [...entityWorldPos] };
      }
    }

    // Clamped distance to anchor footprint
    const cx = Math.max(-a.width * 0.5, Math.min(a.width * 0.5, lx));
    const cz = Math.max(-a.length * 0.5, Math.min(a.length * 0.5, lz));
    const dist = Math.hypot(lx - cx, ly, lz - cz);
    if (dist < bestNearestDist) {
      bestNearestDist = dist;
      bestNearest = { anchorId: a.id, localUV: [u, v], heightOffset: ly, worldPos: [...entityWorldPos] };
    }
  }

  return bestContaining ?? bestNearest;
}

/**
 * Reproject a saved anchor-relative record smoothly onto updated anchors (e.g., after a
 * bridge widens asymmetrically, moves, or changes deck elevation!).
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
  if (opts.clampToDeck) {
    const margin = opts.edgeMarginUV ?? 0.05;
    u = Math.max(margin, Math.min(1 - margin, u));
    v = Math.max(0, Math.min(1, v));
  }

  const lx = (u - 0.5) * anchor.width;
  const lz = (v - 0.5) * anchor.length;
  const ly = saveRecord.heightOffset ?? 0;

  const pos = [
    anchor.center[0] + anchor.right[0] * lx + anchor.forward[0] * lz + anchor.up[0] * ly,
    anchor.center[1] + anchor.right[1] * lx + anchor.forward[1] * lz + anchor.up[1] * ly,
    anchor.center[2] + anchor.right[2] * lx + anchor.forward[2] * lz + anchor.up[2] * ly,
  ];
  const prev = saveRecord.worldPos ?? pos;
  const delta = [pos[0] - prev[0], pos[1] - prev[1], pos[2] - prev[2]];

  return {
    ok: true,
    anchorId: anchor.id,
    pos,
    localUV: [u, v],
    heightOffset: ly,
    delta,
    reprojected: true,
  };
}
