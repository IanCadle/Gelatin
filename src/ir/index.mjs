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

const VALID_PUBLIC_OPS = Object.freeze([
  'set_param',
  'update_base',
  'set_material',
  'add_base',
  'delete_base',
  'tombstone',
  'restore_tombstone',
  'add_constraint',
  'update_constraint',
  'remove_constraint',
  'set_pin',
  'rebind_pin',
  'remove_pin',
]);

const OP_ALLOWED_KEYS = Object.freeze({
  set_param: new Set(['op', 'target', 'id', 'params', 'key', 'value', 'pos', 'rot', 'scale', 'size', 'bounds', 'sockets', 'version', 'material', 'collidable', 'allowOverlap', 'ignorePinClearance', 'gear']),
  update_base: new Set(['op', 'target', 'id', 'params', 'key', 'value', 'pos', 'rot', 'scale', 'size', 'bounds', 'sockets', 'version', 'material', 'collidable', 'allowOverlap', 'ignorePinClearance', 'gear']),
  set_material: new Set(['op', 'target', 'id', 'material', 'replace']),
  add_base: new Set(['op', 'target', 'id', 'node', 'entry']),
  delete_base: new Set(['op', 'target', 'id', 'reason']),
  tombstone: new Set(['op', 'target', 'id', 'reason']),
  restore_tombstone: new Set(['op', 'target', 'id']),
  add_constraint: new Set(['op', 'constraint']),
  update_constraint: new Set(['op', 'index', 'constraintId', 'subject', 'kind', 'changes', 'constraint']),
  remove_constraint: new Set(['op', 'index', 'constraintId', 'subject', 'kind']),
  set_pin: new Set(['op', 'pinId', 'id', 'target', 'pin', 'space', 'socket', 'worldPos', 'offset', 'lock', 'clearanceRadius']),
  rebind_pin: new Set(['op', 'pinId', 'id', 'target', 'pin', 'space', 'socket', 'worldPos', 'offset', 'lock', 'clearanceRadius']),
  remove_pin: new Set(['op', 'pinId', 'id', 'target']),
});

const PATCH_WRAPPER_KEYS = new Set(['id', 'baseRevision', 'description', 'ops']);

function editDistance(a, b) {
  const m = a.length, n = b.length;
  const dp = new Array(n + 1);
  for (let j = 0; j <= n; j++) dp[j] = j;
  for (let i = 1; i <= m; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= n; j++) {
      const tmp = dp[j];
      dp[j] = a[i - 1] === b[j - 1] ? prev : 1 + Math.min(prev, dp[j], dp[j - 1]);
      prev = tmp;
    }
  }
  return dp[n];
}

function suggestKey(bad, validSet) {
  let best = null, bestD = Infinity;
  for (const cand of validSet) {
    const d = editDistance(bad.toLowerCase(), cand.toLowerCase());
    if (d < bestD) { bestD = d; best = cand; }
  }
  return best && bestD <= Math.max(3, Math.floor(bad.length * 0.5)) ? ` Did you mean "${best}"?` : '';
}

function deepClone(obj) {
  if (obj === null || typeof obj !== 'object') return obj;
  if (Array.isArray(obj)) return obj.map(deepClone);
  if (ArrayBuffer.isView(obj)) return Array.from(obj);
  const out = {};
  for (const k of Object.keys(obj)) {
    out[k] = deepClone(obj[k]);
  }
  return out;
}

function valuesEqual(a, b) {
  if (Object.is(a, b)) return true;
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false;
  const aArr = Array.isArray(a);
  const bArr = Array.isArray(b);
  if (aArr !== bArr) return false;
  if (aArr) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!valuesEqual(a[i], b[i])) return false;
    }
    return true;
  }
  const ak = Object.keys(a);
  const bk = Object.keys(b);
  if (ak.length !== bk.length) return false;
  for (const k of ak) {
    if (!Object.prototype.hasOwnProperty.call(b, k) || !valuesEqual(a[k], b[k])) return false;
  }
  return true;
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

function normalizePin(rawPin, fallbackId = null) {
  const pin = deepClone(rawPin || {});
  const id = pin.id ?? fallbackId ?? pin.target;
  if (typeof id !== 'string' || !id.trim()) {
    throw new TypeError('Pin requires a non-empty string id or target');
  }
  pin.id = id;
  pin.target = pin.target ?? id;
  pin.space = pin.space ?? (pin.socket ? 'socket' : 'world');
  pin.lock = pin.lock ?? (pin.space === 'world' ? 'position' : 'socket');
  pin.clearanceRadius = pin.clearanceRadius ?? 0;
  if (pin.space === 'socket') {
    delete pin.worldPos;
  } else if (pin.space === 'world') {
    delete pin.socket;
  }
  return pin;
}

function extractAnchorNodeId(anchor) {
  if (!anchor) return null;
  if (typeof anchor === 'string') {
    const dot = anchor.indexOf('.');
    return dot > 0 ? anchor.slice(0, dot) : anchor;
  }
  if (typeof anchor === 'object' && typeof anchor.node === 'string') return anchor.node;
  return null;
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

  const rawPins = normalizeMap(pins, 'id');
  const pinMap = {};
  for (const [id, pin] of Object.entries(rawPins)) {
    pinMap[id] = normalizePin(pin, id);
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
function inferNodeSize(entry, diagnostics, isSpanSubject) {
  if (entry.size && (Array.isArray(entry.size) || ArrayBuffer.isView(entry.size))) {
    return Array.from(entry.size).slice(0, 3);
  }
  const p = entry.params || {};
  const gen = String(entry.generator ?? '').toLowerCase();

  if (p.size && (Array.isArray(p.size) || ArrayBuffer.isView(p.size)) && p.size.length >= 3) {
    return [p.size[0], p.size[1], p.size[2]];
  }
  if (
    gen === 'torus' ||
    p.majorR !== undefined || p.minorR !== undefined ||
    p.R !== undefined || p.tube !== undefined
  ) {
    const maj = p.majorR ?? p.R ?? p.radius ?? 1;
    const min = p.minorR ?? p.tube ?? p.r ?? 0.25;
    return [(maj + min) * 2, min * 2, (maj + min) * 2];
  }
  if (
    gen === 'cylinder' || gen === 'cone' ||
    p.rTop !== undefined || p.rBot !== undefined || p.rBottom !== undefined ||
    p.radiusTop !== undefined || p.radiusBottom !== undefined
  ) {
    const rTop = p.rTop ?? p.radiusTop ?? p.radius ?? p.r ?? 0.5;
    const rBot = p.rBot ?? p.rBottom ?? p.radiusBottom ?? p.radius ?? p.r ?? 0.5;
    const rMax = Math.max(Math.abs(rTop), Math.abs(rBot));
    const h = p.h ?? p.height ?? 1;
    return [rMax * 2, h, rMax * 2];
  }
  if (p.teeth !== undefined && p.module !== undefined) {
    const outerR = 0.5 * p.module * p.teeth + p.module;
    const thick = p.thickness ?? 0.0012;
    return [outerR * 2, thick, outerR * 2];
  }
  if (gen === 'text3d' || typeof p.text === 'string') {
    const textSize = typeof p.size === 'number' ? p.size : (p.fontSize ?? 1);
    const depth = p.depth ?? textSize * 0.2;
    const lines = String(p.text ?? '').split('\n');
    const maxChars = Math.max(1, ...lines.map((l) => l.length));
    const estW = Math.max(textSize * 0.5, maxChars * textSize * 0.72);
    const estH = Math.max(textSize, lines.length * textSize);
    return [estW, estH, depth];
  }
  if (gen === 'sphere' || gen === 'capsule' || p.radius !== undefined || p.r !== undefined) {
    const r = p.radius ?? p.r ?? 0.5;
    const h = gen === 'capsule'
      ? (p.height ?? p.h ?? r * 4)
      : (p.height ?? p.h ?? r * 2);
    return [r * 2, h, r * 2];
  }
  if (gen === 'plane') {
    const w = p.width ?? p.w ?? 1;
    const d = p.depth ?? p.d ?? p.length ?? p.h ?? p.height ?? 1;
    const t = Math.max(p.thickness ?? 0.02, 1e-4);
    return [w, t, d];
  }
  if (
    p.width !== undefined || p.w !== undefined ||
    p.height !== undefined || p.h !== undefined ||
    p.length !== undefined || p.depth !== undefined || p.d !== undefined ||
    p.thickness !== undefined || p.deckThickness !== undefined
  ) {
    return [
      p.width ?? p.w ?? 1,
      p.height ?? p.h ?? p.thickness ?? p.deckThickness ?? 1,
      p.length ?? p.depth ?? p.d ?? 1,
    ];
  }

  if (!entry.bounds && !isSpanSubject && Array.isArray(diagnostics)) {
    diagnostics.push({
      code: 'DEFAULT_SIZE_GUESSED',
      nodeId: entry.id,
      generator: entry.generator,
      message: `Node "${entry.id}" has no recognized size parameters; defaulting collision bounds to [1, 1, 1]`,
    });
  }
  return [1, 1, 1];
}

function defaultBuildNode(entry, diagnostics = null, isSpanSubject = false) {
  const p = entry.params || {};
  const size = inferNodeSize(entry, diagnostics, isSpanSubject);

  const node = {
    id: entry.id,
    pos: entry.pos ? Array.from(entry.pos) : Array.from(p.pos ?? [0, 0, 0]),
    rot: entry.rot ? Array.from(entry.rot) : Array.from(p.rot ?? [0, 0, 0]),
    scale: entry.scale ? Array.from(entry.scale) : Array.from(p.scale ?? [1, 1, 1]),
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

// Determine whether a base set_param/update_base patch modified `field` more recently
// than an update_constraint/add_constraint modified it on the span constraint itself.
function baseParamUpdatedMoreRecently(patches, subject, cIdx, constraintId, field) {
  if (!Array.isArray(patches) || patches.length === 0) return false;
  const altKey = field === 'deckThickness' ? 'thickness' : null;
  for (let i = patches.length - 1; i >= 0; i--) {
    const ops = patches[i]?.ops;
    if (!Array.isArray(ops)) continue;
    for (let j = ops.length - 1; j >= 0; j--) {
      const op = ops[j];
      if (!op) continue;
      if (op.op === 'update_constraint') {
        const matches =
          (op.index !== undefined && op.index === cIdx) ||
          (op.constraintId && constraintId && op.constraintId === constraintId) ||
          (op.subject === subject && (!op.kind || op.kind === 'span'));
        const ch = op.changes ?? op.constraint;
        if (matches && ch && ch[field] !== undefined) return false;
      } else if (op.op === 'add_constraint') {
        const c = op.constraint;
        if (c && c.kind === 'span' && c.subject === subject && c[field] !== undefined) return false;
      } else if (op.op === 'set_param' || op.op === 'update_base') {
        const tid = op.target ?? op.id;
        if (tid !== subject) continue;
        if (op.params && (op.params[field] !== undefined || (altKey && op.params[altKey] !== undefined))) {
          return true;
        }
        if (op.key === field || (altKey && op.key === altKey)) {
          return true;
        }
      }
    }
  }
  return false;
}

/**
 * Evaluate an IR document through the spatial + kinematic constraint solver,
 * returning resolved transforms, sockets, conflicts, diagnostics, and save anchors.
 */
export function evaluateIR(ir, buildContext = {}) {
  if (typeof buildContext.evaluate === 'function') {
    return buildContext.evaluate(ir);
  }
  const rawConstraints = ir.layout?.constraints || [];
  const spanSubjects = new Set();
  for (const c of rawConstraints) {
    if (c && c.kind === 'span' && c.subject) spanSubjects.add(c.subject);
  }

  const evalDiagnostics = [];
  const nodes = [];
  for (const id of Object.keys(ir.base).sort()) {
    const entry = ir.base[id];
    if (ir.tombstones && ir.tombstones[id]) continue;
    const node = typeof buildContext.buildNode === 'function'
      ? buildContext.buildNode(entry, ir)
      : defaultBuildNode(entry, evalDiagnostics, spanSubjects.has(id));
    if (node) nodes.push(node);
  }

  // Merge live base params onto span constraints ONLY when undefined on the constraint
  // OR when a base set_param patch updated the param more recently than update_constraint.
  const constraints = rawConstraints.map((c, cIdx) => {
    const copy = deepClone(c);
    if (copy.kind === 'span' && copy.subject && ir.base[copy.subject]) {
      const bp = ir.base[copy.subject].params || {};
      if (bp.width !== undefined && (copy.width === undefined || baseParamUpdatedMoreRecently(ir.patches, copy.subject, cIdx, copy.id, 'width'))) {
        copy.width = bp.width;
      }
      const bpThick = bp.deckThickness !== undefined ? bp.deckThickness : bp.thickness;
      if (bpThick !== undefined && (copy.deckThickness === undefined || baseParamUpdatedMoreRecently(ir.patches, copy.subject, cIdx, copy.id, 'deckThickness'))) {
        copy.deckThickness = bpThick;
      }
      if (bp.lateralShift !== undefined && (copy.lateralShift === undefined || baseParamUpdatedMoreRecently(ir.patches, copy.subject, cIdx, copy.id, 'lateralShift'))) {
        copy.lateralShift = bp.lateralShift;
      }
    }
    return copy;
  });

  const pins = Object.values(ir.pins || {});
  const solved = solveConstraints(nodes, constraints, pins, buildContext.env || {});
  if (evalDiagnostics.length > 0) {
    solved.diagnostics = [...(solved.diagnostics || []), ...evalDiagnostics];
  }

  // Surface dangling pin references to missing/tombstoned nodes
  const activeNodeIds = new Set(nodes.map((n) => n.id));
  for (const pin of pins) {
    const pinId = pin.id ?? pin.target;
    if (pin.target && !activeNodeIds.has(pin.target)) {
      solved.conflicts.push({
        code: 'UNKNOWN_REFERENCE',
        severity: 'error',
        pinId,
        target: pin.target,
        message: `Pin "${pinId}" references missing node "${pin.target}"`,
      });
    }
    if (pin.space === 'socket' && typeof pin.socket === 'string' && pin.socket.includes('.')) {
      const hostId = pin.socket.slice(0, pin.socket.lastIndexOf('.'));
      if (!activeNodeIds.has(hostId)) {
        solved.conflicts.push({
          code: 'UNKNOWN_REFERENCE',
          severity: 'error',
          pinId,
          target: hostId,
          message: `Pin "${pinId}" references socket on missing node "${hostId}"`,
        });
      }
    }
  }

  solved.anchors = extractAnchors(solved.resolvedNodes);
  return solved;
}

// ============================================================================
// PATCH NORMALIZATION, APPLICATION & EXACT INVERSE GENERATION
// ============================================================================
function normalizePatchOps(patch) {
  if (!patch || typeof patch !== 'object' || Array.isArray(patch)) {
    throw new TypeError('Patch must be a non-null object with "ops" array or single "op" field');
  }
  if ('ops' in patch) {
    for (const k of Object.keys(patch)) {
      if (!PATCH_WRAPPER_KEYS.has(k)) {
        throw new TypeError(`Unknown patch key "${k}". Allowed patch keys: ${[...PATCH_WRAPPER_KEYS].join(', ')}.${suggestKey(k, PATCH_WRAPPER_KEYS)}`);
      }
    }
    if (!Array.isArray(patch.ops) || patch.ops.length === 0) {
      throw new Error('Patch "ops" must be a non-empty array of operations');
    }
    return deepClone(patch.ops);
  }
  if ('op' in patch) {
    const { baseRevision, description, ...rest } = patch;
    const opName = rest.op;
    const isPinOp = opName === 'set_pin' || opName === 'rebind_pin' || opName === 'remove_pin';
    if (isPinOp ? rest.pinId !== undefined : rest.target !== undefined) {
      delete rest.id;
    }
    return [deepClone(rest)];
  }
  const keys = Object.keys(patch);
  if (keys.length === 0) {
    throw new TypeError('Empty patch "{}": provide an "ops" array or a single "op" field');
  }
  const hint = keys.includes('operations') ? ' Did you mean "ops"?' : suggestKey(keys[0], new Set(['ops', 'op', 'baseRevision', 'description', 'id']));
  throw new TypeError(`Patch must specify "ops" or "op" (received keys: ${keys.join(', ')}).${hint}`);
}

function validatePublicOp(op) {
  if (!op || typeof op !== 'object' || Array.isArray(op)) {
    throw new TypeError('Each IR patch operation must be a non-null object');
  }
  if (typeof op.op !== 'string' || !op.op) {
    throw new TypeError(`IR patch operation requires a string "op" field. Valid ops: ${VALID_PUBLIC_OPS.join(', ')}`);
  }
  if (op.op.startsWith('__')) return; // Internal inverse op
  const allowed = OP_ALLOWED_KEYS[op.op];
  if (!allowed) {
    throw new Error(`Unsupported IR patch op "${op.op}". Valid ops: ${VALID_PUBLIC_OPS.join(', ')}.${suggestKey(op.op, new Set(VALID_PUBLIC_OPS))}`);
  }
  for (const k of Object.keys(op)) {
    if (!allowed.has(k)) {
      throw new TypeError(`Unknown key "${k}" on IR op "${op.op}". Allowed keys: ${[...allowed].join(', ')}.${suggestKey(k, allowed)}`);
    }
  }
}

function validateVec3Field(val, label) {
  if ((!Array.isArray(val) && !ArrayBuffer.isView(val)) || val.length < 3) {
    throw new TypeError(`${label} must be a 3-element numeric vector`);
  }
  const arr = [Number(val[0]), Number(val[1]), Number(val[2])];
  if (!arr.every(Number.isFinite)) {
    throw new RangeError(`${label} must contain finite numbers, got [${arr.join(', ')}]`);
  }
  return arr;
}

function executeOp(ir, op, inverseOps, impact) {
  validatePublicOp(op);

  switch (op.op) {
    case 'set_param':
    case 'update_base': {
      const id = op.target ?? op.id;
      const entry = ir.base[id];
      if (!entry) {
        throw new Error(`Patch target "${id}" does not exist in IR base layer`);
      }
      const hasMutationField =
        op.params !== undefined || op.key !== undefined ||
        op.pos !== undefined || op.rot !== undefined || op.scale !== undefined ||
        op.size !== undefined || op.bounds !== undefined || op.sockets !== undefined ||
        op.version !== undefined || op.material !== undefined ||
        op.collidable !== undefined || op.allowOverlap !== undefined ||
        op.ignorePinClearance !== undefined || op.gear !== undefined;
      if (!hasMutationField) {
        throw new TypeError(`IR op "${op.op}" on "${id}" has no mutation fields (provide params, key/value, pos, rot, scale, size, version, or material)`);
      }
      const prevSnapshot = deepClone(entry);
      inverseOps.push({ op: '__restore_base_entry', target: id, snapshot: prevSnapshot });

      let geomChanged = false;
      let matChanged = false;
      let colChanged = false;

      if (op.params !== undefined) {
        if (!op.params || typeof op.params !== 'object' || Array.isArray(op.params)) {
          throw new TypeError(`IR op "${op.op}" requires "params" to be an object`);
        }
        for (const [k, v] of Object.entries(op.params)) {
          const cloned = deepClone(v);
          if (!valuesEqual(entry.params[k], cloned)) {
            entry.params[k] = cloned;
            geomChanged = true;
            colChanged = true;
          }
        }
      }
      if (op.key !== undefined) {
        const cloned = deepClone(op.value);
        if (!valuesEqual(entry.params[op.key], cloned)) {
          entry.params[op.key] = cloned;
          geomChanged = true;
          colChanged = true;
        }
      }
      if (op.pos !== undefined) {
        entry.pos = validateVec3Field(op.pos, `${op.op}.pos`);
        colChanged = true;
      }
      if (op.rot !== undefined) {
        entry.rot = validateVec3Field(op.rot, `${op.op}.rot`);
        colChanged = true;
      }
      if (op.scale !== undefined) {
        entry.scale = validateVec3Field(op.scale, `${op.op}.scale`);
        geomChanged = true;
        colChanged = true;
      }
      if (op.size !== undefined) {
        const sz = validateVec3Field(op.size, `${op.op}.size`);
        if (sz[0] <= 0 || sz[1] <= 0 || sz[2] <= 0) {
          throw new RangeError(`${op.op}.size components must be > 0, got [${sz.join(', ')}]`);
        }
        entry.size = sz;
        geomChanged = true;
        colChanged = true;
      }
      if (op.bounds !== undefined) {
        entry.bounds = deepClone(op.bounds);
        geomChanged = true;
        colChanged = true;
      }
      if (op.sockets !== undefined) {
        entry.sockets = deepClone(op.sockets);
        colChanged = true;
      }
      if (op.collidable !== undefined) {
        entry.collidable = Boolean(op.collidable);
        colChanged = true;
      }
      if (op.allowOverlap !== undefined) {
        entry.allowOverlap = Boolean(op.allowOverlap);
        colChanged = true;
      }
      if (op.ignorePinClearance !== undefined) {
        entry.ignorePinClearance = Boolean(op.ignorePinClearance);
        colChanged = true;
      }
      if (op.gear !== undefined) {
        entry.gear = deepClone(op.gear);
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
        entry.material = typeof op.material === 'object' && op.material !== null && entry.material && typeof entry.material === 'object'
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
      if (!('material' in op)) {
        throw new TypeError(`set_material on "${id}" requires a "material" field`);
      }
      const hadMaterial = Object.prototype.hasOwnProperty.call(entry, 'material');
      const prevMat = hadMaterial ? deepClone(entry.material) : undefined;
      inverseOps.push({ op: '__restore_material', target: id, hadMaterial, material: prevMat });
      if (typeof op.material === 'object' && op.material !== null && entry.material && typeof entry.material === 'object' && op.replace !== true) {
        entry.material = { ...entry.material, ...deepClone(op.material) };
      } else {
        entry.material = deepClone(op.material);
      }
      impact.materialsUpdated.add(id);
      break;
    }

    case 'add_base': {
      const rawNode = op.node ?? op.entry;
      if (!rawNode || typeof rawNode !== 'object' || Array.isArray(rawNode)) {
        throw new TypeError('add_base requires a "node" (or "entry") object');
      }
      const node = deepClone(rawNode);
      const id = node.id ?? op.target ?? op.id;
      if (typeof id !== 'string' || !id.trim()) {
        throw new TypeError('add_base requires a non-empty string id (via node.id or target)');
      }
      node.id = id;
      node.version = node.version ?? '1.0.0';
      if (typeof node.version !== 'string' || !SEMVER_RE.test(node.version)) {
        throw new Error(`Base generator "${id}" has invalid semver version "${node.version}"`);
      }
      node.generator = node.generator ?? 'primitive';
      node.params = node.params ? deepClone(node.params) : {};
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
      if (!op.constraint || typeof op.constraint !== 'object' || Array.isArray(op.constraint)) {
        throw new TypeError('add_constraint requires a "constraint" object');
      }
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
      if (op.index !== undefined && !Number.isInteger(op.index)) {
        throw new RangeError(`Constraint index must be an integer, got ${op.index}`);
      }
      const changes = op.changes ?? op.constraint;
      if (!changes || typeof changes !== 'object' || Array.isArray(changes) || Object.keys(changes).length === 0) {
        throw new TypeError('update_constraint requires a non-empty "changes" (or "constraint") object');
      }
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
      ir.layout.constraints[idx] = { ...ir.layout.constraints[idx], ...deepClone(changes) };
      const subj = ir.layout.constraints[idx].subject;
      if (subj) {
        if (ir.layout.constraints[idx].kind === 'span') impact.geometryRebuilt.add(subj);
        impact.collisionRebuilt.add(subj);
      }
      break;
    }

    case 'remove_constraint': {
      if (op.index !== undefined && !Number.isInteger(op.index)) {
        throw new RangeError(`Constraint index must be an integer, got ${op.index}`);
      }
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
      if (typeof pinId !== 'string' || !pinId.trim()) {
        throw new TypeError(`${op.op} requires a pinId, id, pin.id, or target`);
      }
      const existed = Object.prototype.hasOwnProperty.call(ir.pins, pinId);
      const prevPin = existed ? deepClone(ir.pins[pinId]) : null;
      inverseOps.push({ op: '__restore_pin', pinId, existed, prevPin });

      const basePin = existed ? deepClone(ir.pins[pinId]) : { id: pinId, target: op.target ?? pinId };
      const updates = op.pin ? deepClone(op.pin) : {
        ...(op.target !== undefined ? { target: op.target } : {}),
        ...(op.space !== undefined ? { space: op.space } : {}),
        ...(op.socket !== undefined ? { socket: op.socket } : {}),
        ...(op.worldPos !== undefined ? { worldPos: validateVec3Field(op.worldPos, `${op.op}.worldPos`) } : {}),
        ...(op.offset !== undefined ? { offset: validateVec3Field(op.offset, `${op.op}.offset`) } : {}),
        ...(op.lock !== undefined ? { lock: op.lock } : {}),
        ...(op.clearanceRadius !== undefined ? { clearanceRadius: op.clearanceRadius } : {}),
      };
      const merged = { ...basePin, ...updates, id: pinId };
      if (updates.space === 'socket' && updates.lock === undefined && prevPin?.lock === 'position') {
        merged.lock = 'socket';
      } else if (updates.space === 'world' && updates.lock === undefined && prevPin?.lock === 'socket') {
        merged.lock = 'position';
      }
      const normalized = normalizePin(merged, pinId);
      ir.pins[pinId] = normalized;
      if (normalized.target) impact.collisionRebuilt.add(normalized.target);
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
      throw new Error(`Unsupported IR patch op "${op.op}". Valid ops: ${VALID_PUBLIC_OPS.join(', ')}`);
  }
}

// ============================================================================
// CONFLICT IDENTITY & PRE-EXISTING COMPARISON (IR-1)
// ============================================================================
function conflictSignature(c) {
  if (!c) return '';
  switch (c.code) {
    case 'OBB_OVERLAP': {
      const pair = [c.nodeA ?? c.a ?? '', c.nodeB ?? c.b ?? ''].sort().join('|');
      return `OBB_OVERLAP:${pair}`;
    }
    case 'PIN_CLEARANCE_VIOLATION':
      return `PIN_CLEARANCE_VIOLATION:${c.pinId ?? c.pinNodeId ?? ''}:${c.offenderId ?? ''}`;
    case 'CLEARANCE_VIOLATION': {
      const pair = [c.subject ?? '', c.target ?? ''].sort().join('|');
      return `CLEARANCE_VIOLATION:${pair}`;
    }
    case 'UNKNOWN_REFERENCE':
      return `UNKNOWN_REFERENCE:${c.subject ?? ''}:${c.target ?? ''}:${c.pinId ?? ''}:${c.constraintIndex ?? ''}:${c.message ?? ''}`;
    case 'UNSATISFIED':
      return `UNSATISFIED:${c.kind ?? ''}:${c.subject ?? ''}:${c.target ?? ''}`;
    default:
      return `${c.code}:${c.subject ?? ''}:${c.target ?? ''}:${c.nodeA ?? ''}:${c.nodeB ?? ''}:${c.pinId ?? ''}:${c.offenderId ?? ''}`;
  }
}

function conflictDepth(c) {
  if (typeof c.penetrationDepth === 'number' && Number.isFinite(c.penetrationDepth)) return c.penetrationDepth;
  if (typeof c.errorMeters === 'number' && Number.isFinite(c.errorMeters)) return c.errorMeters;
  if (typeof c.shortfall === 'number' && Number.isFinite(c.shortfall)) return c.shortfall;
  return 0;
}

function buildConflictMap(conflicts) {
  const map = new Map();
  for (const c of conflicts || []) {
    const sig = conflictSignature(c);
    const d = conflictDepth(c);
    const prev = map.get(sig);
    if (prev === undefined || d > prev) map.set(sig, d);
  }
  return map;
}

// ============================================================================
// ACTIONABLE REMEDIATION SYNTHESIS (asymmetric_expand, rebind_pin, remove_constraint)
// ============================================================================
function pickBestSocketForPin(offenderNode, pinPos) {
  if (!offenderNode?.worldSockets || Object.keys(offenderNode.worldSockets).length === 0) return null;
  let bestSocket = null;
  let bestDist = Infinity;
  for (const [sName, sVal] of Object.entries(offenderNode.worldSockets)) {
    if (sName === 'deck_center') continue; // prefer perimeter/rail sockets
    const d = vec3.dist(pinPos, sVal.pos);
    if (d < bestDist) {
      bestDist = d;
      bestSocket = sName;
    }
  }
  return bestSocket ?? Object.keys(offenderNode.worldSockets)[0];
}

function buildCandidateRemediations(conflicts, originalIR, candidateIR, originalOps, resolvedScene) {
  const perConflict = new Map(); // conflict index -> candidate rem array
  const addFor = (idx, rem) => {
    if (!perConflict.has(idx)) perConflict.set(idx, []);
    perConflict.get(idx).push(rem);
  };

  // Group blocking PIN_CLEARANCE_VIOLATION conflicts by offenderId for combined multi-pin remedies
  const pinConflictsByOffender = new Map();
  const danglingConstraintIndices = new Set();
  const danglingPinIds = new Set();

  for (let i = 0; i < conflicts.length; i++) {
    const cf = conflicts[i];
    if (cf.preExisting && !cf.worsened) continue;

    if (cf.code === 'PIN_CLEARANCE_VIOLATION') {
      if (!pinConflictsByOffender.has(cf.offenderId)) pinConflictsByOffender.set(cf.offenderId, []);
      pinConflictsByOffender.get(cf.offenderId).push({ idx: i, cf });
    } else if (cf.code === 'UNKNOWN_REFERENCE') {
      if (typeof cf.constraintIndex === 'number' && cf.constraintIndex >= 0 && cf.constraintIndex < candidateIR.layout.constraints.length) {
        danglingConstraintIndices.add(cf.constraintIndex);
      } else {
        const list = candidateIR.layout.constraints || [];
        for (let ci = 0; ci < list.length; ci++) {
          const c = list[ci];
          if (!c) continue;
          const refs = [
            c.subject,
            typeof c.target === 'string' ? extractAnchorNodeId(c.target) : null,
            extractAnchorNodeId(c.from),
            extractAnchorNodeId(c.to),
          ].filter(Boolean);
          if (refs.some((nid) => !candidateIR.base[nid] || candidateIR.tombstones?.[nid])) {
            danglingConstraintIndices.add(ci);
          }
        }
      }
      if (cf.pinId && Object.prototype.hasOwnProperty.call(candidateIR.pins, cf.pinId)) {
        danglingPinIds.add(cf.pinId);
      }
    }
  }

  // 1. PIN_CLEARANCE_VIOLATION remediations (single & multi-pin per offender)
  for (const [offenderId, group] of pinConflictsByOffender.entries()) {
    const offenderNode = resolvedScene.resolvedNodes?.[offenderId];
    const offenderBase = candidateIR.base[offenderId];
    const origBase = originalIR.base[offenderId];
    const isSpan = Boolean(offenderNode?.spanFrame);

    // Per-conflict single remedies
    for (const { idx, cf } of group) {
      const pinId = cf.pinId;
      const penVec = cf.penetrationVector ?? [0, 0, 0];

      if (offenderNode && offenderBase) {
        const safetyEps = 0.025;
        if (isSpan) {
          const rightAxis = offenderNode.spanFrame.right;
          const projRight = vec3.dot(penVec, rightAxis);
          const dirSign = projRight >= 0 ? 1 : -1;
          const minShiftMag = Math.abs(projRight) > 1e-5 ? Math.abs(projRight) : cf.penetrationDepth;
          const oldW = origBase?.params?.width;
          const newW = offenderBase?.params?.width;
          const halfDeltaW = (typeof oldW === 'number' && typeof newW === 'number' && newW > oldW)
            ? (newW - oldW) * 0.5
            : 0;
          const shiftAmount = dirSign * Math.max(minShiftMag + safetyEps, halfDeltaW);
          const prevShift = offenderBase.params?.lateralShift ?? 0;
          const nextShift = Number((prevShift + shiftAmount).toFixed(4));
          const asymOps = [
            ...deepClone(originalOps),
            { op: 'set_param', target: offenderId, params: { lateralShift: nextShift } },
          ];
          addFor(idx, {
            strategy: 'asymmetric_expand',
            conflictCode: cf.code,
            pinId,
            offenderId,
            lateralShift: nextShift,
            deltaShift: shiftAmount,
            description: `Expand "${offenderId}" asymmetrically away from world-pinned "${cf.pinNodeId}" (lateralShift=${nextShift}m) to preserve ${cf.requiredClearance}m clearance.`,
            suggestedPatch: {
              baseRevision: originalIR.revision,
              description: `Asymmetric expansion of ${offenderId} clearing ${pinId}`,
              ops: asymOps,
            },
          });
        } else {
          // Non-span object: shift world position directly instead of unused lateralShift!
          const penLen = Math.hypot(penVec[0], penVec[1], penVec[2]);
          const pushDir = penLen > 1e-6
            ? [penVec[0] / penLen, penVec[1] / penLen, penVec[2] / penLen]
            : [1, 0, 0];
          const pushDist = (cf.penetrationDepth ?? penLen) + safetyEps;
          const nextPos = [
            Number((offenderNode.pos[0] + pushDir[0] * pushDist).toFixed(4)),
            Number((offenderNode.pos[1] + pushDir[1] * pushDist).toFixed(4)),
            Number((offenderNode.pos[2] + pushDir[2] * pushDist).toFixed(4)),
          ];
          const moveOps = [
            ...deepClone(originalOps),
            { op: 'update_base', target: offenderId, pos: nextPos },
          ];
          addFor(idx, {
            strategy: 'asymmetric_expand',
            conflictCode: cf.code,
            pinId,
            offenderId,
            nextPos,
            description: `Shift "${offenderId}" to [${nextPos.join(', ')}] away from world-pinned "${cf.pinNodeId}" to preserve ${cf.requiredClearance}m clearance.`,
            suggestedPatch: {
              baseRevision: originalIR.revision,
              description: `Shift ${offenderId} clear of ${pinId}`,
              ops: moveOps,
            },
          });
        }
      }

      // Single rebind_pin
      const bestSocket = pickBestSocketForPin(offenderNode, cf.pinPos ?? [0, 0, 0]);
      if (bestSocket) {
        const fullSocketId = `${offenderId}.${bestSocket}`;
        addFor(idx, {
          strategy: 'rebind_pin',
          conflictCode: cf.code,
          pinId,
          offenderId,
          socket: fullSocketId,
          description: `Rebind "${pinId}" from world space to socket "${fullSocketId}" so it rides cleanly with "${offenderId}".`,
          suggestedPatch: {
            baseRevision: originalIR.revision,
            description: `Rebind ${pinId} to ${fullSocketId} during edit`,
            ops: [
              ...deepClone(originalOps),
              { op: 'rebind_pin', pinId, space: 'socket', socket: fullSocketId, offset: [0, 0, 0] },
            ],
          },
        });
      }
    }

    // Combined multi-pin remedies when >= 2 pins conflict with the same offender
    if (group.length >= 2 && offenderNode && offenderBase) {
      const firstIdx = group[0].idx;
      const safetyEps = 0.025;

      // Combined asymmetric_expand if all shifts point the same direction on a span
      if (isSpan) {
        const rightAxis = offenderNode.spanFrame.right;
        const shifts = group.map(({ cf }) => {
          const pv = cf.penetrationVector ?? [0, 0, 0];
          const proj = vec3.dot(pv, rightAxis);
          const sign = proj >= 0 ? 1 : -1;
          const mag = Math.abs(proj) > 1e-5 ? Math.abs(proj) : cf.penetrationDepth;
          return { sign, mag: mag + safetyEps };
        });
        const allPos = shifts.every((s) => s.sign > 0);
        const allNeg = shifts.every((s) => s.sign < 0);
        if (allPos || allNeg) {
          const sign = allPos ? 1 : -1;
          const maxMag = Math.max(...shifts.map((s) => s.mag));
          const prevShift = offenderBase.params?.lateralShift ?? 0;
          const nextShift = Number((prevShift + sign * maxMag).toFixed(4));
          addFor(firstIdx, {
            strategy: 'asymmetric_expand',
            conflictCode: 'PIN_CLEARANCE_VIOLATION',
            pinId: group.map((g) => g.cf.pinId).join(','),
            offenderId,
            lateralShift: nextShift,
            deltaShift: sign * maxMag,
            description: `Expand "${offenderId}" asymmetrically (lateralShift=${nextShift}m) to clear all ${group.length} pinned nodes.`,
            suggestedPatch: {
              baseRevision: originalIR.revision,
              description: `Asymmetric expansion of ${offenderId} clearing ${group.length} pins`,
              ops: [
                ...deepClone(originalOps),
                { op: 'set_param', target: offenderId, params: { lateralShift: nextShift } },
              ],
            },
          });
        }
      }

      // Combined rebind_pin for all conflicting pins on this offender
      const rebindOps = deepClone(originalOps);
      const boundSockets = [];
      let allHaveSocket = true;
      for (const { cf } of group) {
        const sock = pickBestSocketForPin(offenderNode, cf.pinPos ?? [0, 0, 0]);
        if (!sock) { allHaveSocket = false; break; }
        const fullSocketId = `${offenderId}.${sock}`;
        boundSockets.push(fullSocketId);
        rebindOps.push({ op: 'rebind_pin', pinId: cf.pinId, space: 'socket', socket: fullSocketId, offset: [0, 0, 0] });
      }
      if (allHaveSocket) {
        addFor(firstIdx, {
          strategy: 'rebind_pin',
          conflictCode: 'PIN_CLEARANCE_VIOLATION',
          pinId: group.map((g) => g.cf.pinId).join(','),
          offenderId,
          sockets: boundSockets,
          description: `Rebind ${group.length} conflicting pins (${group.map((g) => g.cf.pinId).join(', ')}) to sockets on "${offenderId}".`,
          suggestedPatch: {
            baseRevision: originalIR.revision,
            description: `Rebind ${group.length} pins to ${offenderId} sockets`,
            ops: rebindOps,
          },
        });
      }
    }
  }

  // 2. Dangling reference remediations (IR-8: remove_constraint / remove_pin)
  if (danglingConstraintIndices.size > 0 || danglingPinIds.size > 0) {
    const firstDanglingIdx = conflicts.findIndex((c) => c.code === 'UNKNOWN_REFERENCE' && (!c.preExisting || c.worsened));
    if (firstDanglingIdx >= 0) {
      const cleanupOps = deepClone(originalOps);
      const sortedConstraintIdxs = Array.from(danglingConstraintIndices).sort((a, b) => b - a);
      for (const ci of sortedConstraintIdxs) {
        cleanupOps.push({ op: 'remove_constraint', index: ci });
      }
      for (const pid of danglingPinIds) {
        cleanupOps.push({ op: 'remove_pin', pinId: pid });
      }
      const parts = [];
      if (sortedConstraintIdxs.length > 0) parts.push(`${sortedConstraintIdxs.length} dangling constraint(s)`);
      if (danglingPinIds.size > 0) parts.push(`${danglingPinIds.size} dangling pin(s)`);
      addFor(firstDanglingIdx, {
        strategy: 'remove_constraint',
        conflictCode: 'UNKNOWN_REFERENCE',
        constraintIndices: sortedConstraintIdxs,
        pinIds: Array.from(danglingPinIds),
        description: `Remove ${parts.join(' and ')} referencing deleted or missing nodes.`,
        suggestedPatch: {
          baseRevision: originalIR.revision,
          description: `Remove ${parts.join(' and ')}`,
          ops: cleanupOps,
        },
      });
    }
  }

  return perConflict;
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
  const patchId = (patch.id && ('ops' in patch || patch.target !== undefined || patch.pinId !== undefined))
    ? patch.id
    : `patch_${ir.revision + 1}_${beforeHash.slice(-6)}`;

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

  // Propagate downstream layout dependencies (including string "node.socket" anchors)
  const constraints = candidateIR.layout?.constraints || [];
  let changed = true;
  while (changed) {
    changed = false;
    for (const c of constraints) {
      if (!c.subject) continue;
      const fromNode = extractAnchorNodeId(c.from);
      const toNode = extractAnchorNodeId(c.to);
      const tgtNode = extractAnchorNodeId(c.target);
      const depHit =
        (tgtNode && impact.collisionRebuilt.has(tgtNode)) ||
        (fromNode && impact.collisionRebuilt.has(fromNode)) ||
        (toNode && impact.collisionRebuilt.has(toNode));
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

  // 3. Evaluate baseline IR (IR-1) and candidate IR
  const origConflictMap = buildContext._origConflictMap
    ?? buildConflictMap(evaluateIR(ir, buildContext).conflicts);
  const resolvedScene = evaluateIR(candidateIR, buildContext);

  const annotatedConflicts = (resolvedScene.conflicts || []).map((cf) => {
    const sig = conflictSignature(cf);
    const prevDepth = origConflictMap.get(sig);
    if (prevDepth !== undefined) {
      const nextDepth = conflictDepth(cf);
      const worsened = nextDepth > prevDepth + 1e-4;
      return { ...cf, preExisting: true, ...(worsened ? { worsened: true } : {}), remediations: [] };
    }
    return { ...cf, preExisting: false, remediations: [] };
  });

  // Synthesize & dry-run remediations (IR-10: only return verified working remediations)
  const verifiedRemediations = [];
  if (!buildContext._skipRemediations) {
    const hasBlocking = annotatedConflicts.some(
      (c) => (c.severity ?? 'error') === 'error' && (!c.preExisting || c.worsened)
    );
    if (hasBlocking) {
      const candMap = buildCandidateRemediations(annotatedConflicts, ir, candidateIR, ops, resolvedScene);
      const seenKeys = new Set();
      const dryCtx = { ...buildContext, _skipRemediations: true, _origConflictMap: origConflictMap };
      for (const [cIdx, cands] of candMap.entries()) {
        for (const rem of cands) {
          const dedupKey = `${rem.strategy}:${canonicalJsonHash(rem.suggestedPatch.ops)}`;
          if (seenKeys.has(dedupKey)) continue;
          let dryOk = false;
          try {
            const dry = planPatch(ir, rem.suggestedPatch, dryCtx);
            dryOk = Boolean(dry.ok);
          } catch {
            dryOk = false;
          }
          if (dryOk) {
            seenKeys.add(dedupKey);
            annotatedConflicts[cIdx].remediations.push(rem);
            verifiedRemediations.push(rem);
          }
        }
      }
    }
  }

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

  // Block ONLY on new or worsened error-severity conflicts (IR-1)
  const hasBlockingError = annotatedConflicts.some(
    (c) => (c.severity ?? 'error') === 'error' && (!c.preExisting || c.worsened)
  );
  return {
    ok: !hasBlockingError,
    baseRevision: ir.revision,
    nextRevision: candidateIR.revision,
    beforeHash,
    afterHash,
    geometryRebuilt,
    geometryUnchanged,
    materialsUpdated,
    collisionRebuilt,
    savesAffected,
    conflicts: annotatedConflicts,
    remediations: verifiedRemediations,
    inversePatch,
    resolvedScene,
    candidateIR,
  };
}

/**
 * Atomically apply a patch to `ir`. NEVER mutates `ir`, and returns `ok: false` with the
 * unchanged `ir` if any new/worsened error conflict or revision mismatch occurs!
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
  if (!buildContext.force) {
    if (inversePatch.fromRevision !== ir.revision) {
      return {
        ok: false,
        ir,
        beforeHash,
        afterHash: beforeHash,
        exactMatch: false,
        error: `Cannot undo patch from revision ${inversePatch.fromRevision} when IR is at revision ${ir.revision}`,
      };
    }
    if (inversePatch.expectedBeforeHash && beforeHash !== inversePatch.expectedBeforeHash) {
      return {
        ok: false,
        ir,
        beforeHash,
        afterHash: beforeHash,
        exactMatch: false,
        error: `Cannot undo patch "${inversePatch.patchId}": document hash (${beforeHash}) does not match expectedBeforeHash (${inversePatch.expectedBeforeHash})`,
      };
    }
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
