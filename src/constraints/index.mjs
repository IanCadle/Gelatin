// @gelatin/engine/constraints — General-purpose Spatial + Kinematic Constraint Solver
// (on, against, span, ground, facing, align, clearance, avoid, coaxial, tangent, gearRatio, revolute)
// with exact 15-axis OBB SAT overlap checks, pin clearance penetration vectors, and A* reachability.

import { mat4, transformBounds, vec3 } from '../core/index.mjs';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function wrapMod1(x) {
  return ((x % 1) + 1) % 1;
}

function norm3(v) {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-10 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 1, 0];
}

// ============================================================================
// 1. ERGONOMIC CONSTRAINT CONSTRUCTORS (JSON-serializable IR-ready objects)
// ============================================================================
export const constrain = {
  on: (subject, target, opts = {}) => ({ kind: 'on', subject, target, ...opts }),
  against: (subject, target, opts = {}) => ({ kind: 'against', subject, target, ...opts }),
  span: (subject, from, to, opts = {}) => ({ kind: 'span', subject, from, to, ...opts }),
  ground: (subject, opts = {}) => ({ kind: 'ground', subject, ...opts }),
  facing: (subject, target, opts = {}) => ({ kind: 'facing', subject, target, ...opts }),
  align: (subject, target, opts = {}) => ({ kind: 'align', subject, target, ...opts }),
  clearance: (subject, target, opts = {}) => ({ kind: 'clearance', subject, target, ...opts }),
  avoid: (subject, target, opts = {}) => ({ kind: 'avoid', subject, target, ...opts }),
  coaxial: (subject, target, opts = {}) => ({ kind: 'coaxial', subject, target, ...opts }),
  tangent: (subject, target, opts = {}) => ({ kind: 'tangent', subject, target, ...opts }),
  gearRatio: (subject, target, opts = {}) => ({ kind: 'gearRatio', subject, target, ...opts }),
  revolute: (subject, target, opts = {}) => ({ kind: 'revolute', subject, target, ...opts }),
};

// ============================================================================
// 2. EXACT KINEMATIC GEAR HELPERS
// ============================================================================
export function getGearMeta(node) {
  if (!node) return null;
  const g = node.gear ?? node.mesh?.gearMeta ?? null;
  if (!g) return null;
  const teeth = g.teeth ?? null;
  const module = g.module ?? null;
  const pitchRadius = g.pitchRadius ?? (teeth && module ? 0.5 * module * teeth : (g.radius ?? null));
  if (pitchRadius === null) return null;
  return {
    teeth: teeth ?? Math.max(6, Math.round((pitchRadius * 2) / (module || 0.0005))),
    module: module ?? (teeth ? (pitchRadius * 2) / teeth : 0.0005),
    pitchRadius,
    outerRadius: g.outerRadius ?? (pitchRadius + (module ?? 0.0005)),
    rootRadius: g.rootRadius ?? Math.max(0, pitchRadius - 1.25 * (module ?? 0.0005)),
    thickness: g.thickness ?? node.bounds?.size?.[1] ?? 0.001,
    axis: g.axis ?? 'y',
  };
}

/**
 * Pure kinematic gear ratio angle:
 *   angleB = phase - angleA * (teethA / teethB)
 */
export function computeGearRatioAngle(angleA, teethA, teethB, phase = 0) {
  return phase - angleA * (teethA / teethB);
}

/**
 * Compute exact world position, rotation angle, phase offset, and contact mesh point
 * for Gear B tangent-meshing with Gear A at polar angle `theta` in the meshing plane.
 *
 * Uses Gelatin 4's right-handed Y-up involuteGear convention (Tooth #0 at +X, angle theta
 * mapped as x = r*cos(theta), z = -r*sin(theta) so positive rotY advances theta).
 */
export function computeTangentGearPose({
  posA = [0, 0, 0],
  rotA = 0,
  teethA = 24,
  radiusA,
  teethB = 12,
  radiusB,
  theta = 0,
  axis = 'y',
  axialOffset = 0,
  backlashGap = 0,
  alignPhase = true,
}) {
  const pitchDistance = radiusA + radiusB + backlashGap;
  const ct = Math.cos(theta);
  const st = Math.sin(theta);

  let posB;
  let meshPoint;
  if (axis === 'z') {
    posB = [posA[0] + pitchDistance * ct, posA[1] + pitchDistance * st, posA[2] + axialOffset];
    meshPoint = [posA[0] + radiusA * ct, posA[1] + radiusA * st, posA[2] + axialOffset * 0.5];
  } else if (axis === 'x') {
    posB = [posA[0] + axialOffset, posA[1] + pitchDistance * ct, posA[2] + pitchDistance * st];
    meshPoint = [posA[0] + axialOffset * 0.5, posA[1] + radiusA * ct, posA[2] + radiusA * st];
  } else {
    // Default 'y': XZ plane, +theta goes +X -> -Z (right-handed CCW around +Y)
    posB = [posA[0] + pitchDistance * ct, posA[1] + axialOffset, posA[2] - pitchDistance * st];
    meshPoint = [posA[0] + radiusA * ct, posA[1] + axialOffset * 0.5, posA[2] - radiusA * st];
  }

  // Proven exact tooth interleaving phase offset for ALL theta, teethA, teethB, rotA:
  // (theta - rotA)/tauA + (theta + PI - rotB)/tauB = 0.5 (mod 1)
  const ratio = teethA / teethB;
  const phaseOffset = alignPhase
    ? theta * (1 + ratio) + Math.PI * (1 - 1 / teethB)
    : 0;
  const rotB = computeGearRatioAngle(rotA, teethA, teethB, phaseOffset);

  return {
    posB,
    rotB,
    pitchDistance,
    meshPoint,
    phaseOffset,
    ratio: -ratio,
    theta,
    axis,
  };
}

// ============================================================================
// 3. EXACT OBB (ORIENTED BOUNDING BOX), 15-AXIS SAT & PIN CLEARANCE GEOMETRY
// ============================================================================
function getLocalBounds(node) {
  if (node.bounds && node.bounds.min && node.bounds.max) {
    const min = node.bounds.min;
    const max = node.bounds.max;
    const size = node.bounds.size ?? [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    const center = node.bounds.center ?? [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
    const radius = node.bounds.radius ?? (Math.hypot(size[0], size[1], size[2]) * 0.5);
    return { min: [...min], max: [...max], size: [...size], center: [...center], radius };
  }
  if (node.mesh?.bounds) return getLocalBounds({ bounds: node.mesh.bounds });
  if (node.size) {
    const [sx, sy, sz] = node.size;
    return {
      min: [-sx * 0.5, -sy * 0.5, -sz * 0.5],
      max: [sx * 0.5, sy * 0.5, sz * 0.5],
      size: [sx, sy, sz],
      center: [0, 0, 0],
      radius: Math.hypot(sx, sy, sz) * 0.5,
    };
  }
  const r = node.radius ?? 0.5;
  return {
    min: [-r, -r, -r],
    max: [r, r, r],
    size: [r * 2, r * 2, r * 2],
    center: [0, 0, 0],
    radius: r * Math.sqrt(3),
  };
}

export function computeNodeOBB(localBounds, matrix) {
  const lc = localBounds.center;
  const center = mat4.transformPoint(matrix, lc);

  const c0 = [matrix[0], matrix[1], matrix[2]];
  const c1 = [matrix[4], matrix[5], matrix[6]];
  const c2 = [matrix[8], matrix[9], matrix[10]];
  const s0 = Math.hypot(c0[0], c0[1], c0[2]) || 1;
  const s1 = Math.hypot(c1[0], c1[1], c1[2]) || 1;
  const s2 = Math.hypot(c2[0], c2[1], c2[2]) || 1;

  const axes = [
    [c0[0] / s0, c0[1] / s0, c0[2] / s0],
    [c1[0] / s1, c1[1] / s1, c1[2] / s1],
    [c2[0] / s2, c2[1] / s2, c2[2] / s2],
  ];
  const halfExtents = [
    localBounds.size[0] * 0.5 * s0,
    localBounds.size[1] * 0.5 * s1,
    localBounds.size[2] * 0.5 * s2,
  ];
  return { center, axes, halfExtents };
}

/**
 * Closest point on/in OBB to world point `p`, and exact pin clearance test.
 * Returns { violated, distance, penetrationDepth, penetrationVector, contactPoint }
 * where `penetrationVector` translates the OBB (offender) away from `pinPos` to clear `clearanceRadius`.
 */
export function testObbPinClearance(obb, pinPos, clearanceRadius, opts = {}) {
  const { horizontalOnly = false } = opts;
  const d = vec3.sub(pinPos, obb.center);
  const local = [
    vec3.dot(d, obb.axes[0]),
    vec3.dot(d, obb.axes[1]),
    vec3.dot(d, obb.axes[2]),
  ];

  const clamped = [
    clamp(local[0], -obb.halfExtents[0], obb.halfExtents[0]),
    clamp(local[1], -obb.halfExtents[1], obb.halfExtents[1]),
    clamp(local[2], -obb.halfExtents[2], obb.halfExtents[2]),
  ];

  // Closest point on OBB in world space
  const closest = [
    obb.center[0] + obb.axes[0][0] * clamped[0] + obb.axes[1][0] * clamped[1] + obb.axes[2][0] * clamped[2],
    obb.center[1] + obb.axes[0][1] * clamped[0] + obb.axes[1][1] * clamped[1] + obb.axes[2][1] * clamped[2],
    obb.center[2] + obb.axes[0][2] * clamped[0] + obb.axes[1][2] * clamped[1] + obb.axes[2][2] * clamped[2],
  ];

  let diff = vec3.sub(pinPos, closest);
  if (horizontalOnly) diff[1] = 0;
  const dist = vec3.len(diff);

  if (dist > 1e-9) {
    if (dist >= clearanceRadius - 1e-6) {
      return {
        violated: false,
        distance: dist,
        penetrationDepth: 0,
        penetrationVector: [0, 0, 0],
        contactPoint: closest,
      };
    }
    const pen = clearanceRadius - dist;
    // Push offender away from pinPos along -(pinPos - closest)
    const dirToOffender = [-diff[0] / dist, -diff[1] / dist, -diff[2] / dist];
    return {
      violated: true,
      distance: dist,
      penetrationDepth: pen,
      penetrationVector: vec3.scale(dirToOffender, pen),
      contactPoint: closest,
    };
  }

  // Pin center lies strictly INSIDE the OBB! Find shallowest face escape axis.
  let bestAxisIdx = 0;
  let bestEscape = Infinity;
  let bestSign = 1;
  const axisCandidates = horizontalOnly ? [0, 2] : [0, 2, 1];
  for (const aIdx of axisCandidates) {
    // Skip vertical axis if horizontal-only or if nearly aligned with Y when checking horizontal clearance
    const h = obb.halfExtents[aIdx];
    const distToPos = h - local[aIdx];
    const distToNeg = h + local[aIdx];
    if (distToPos < bestEscape) {
      bestEscape = distToPos;
      bestAxisIdx = aIdx;
      bestSign = 1; // pin exits via +axis face -> offender moves along -axis!
    }
    if (distToNeg < bestEscape) {
      bestEscape = distToNeg;
      bestAxisIdx = aIdx;
      bestSign = -1; // pin exits via -axis face -> offender moves along +axis!
    }
  }

  const totalPen = bestEscape + clearanceRadius;
  const exitAxis = obb.axes[bestAxisIdx];
  // Move offender opposite to pin's exit direction
  const pushDir = vec3.scale(exitAxis, -bestSign);
  const contactPoint = vec3.add(pinPos, vec3.scale(exitAxis, bestSign * bestEscape));

  return {
    violated: true,
    distance: -bestEscape,
    penetrationDepth: totalPen,
    penetrationVector: vec3.scale(pushDir, totalPen),
    contactPoint,
  };
}

/**
 * Full 15-axis 3D Separating Axis Theorem (SAT) overlap test between two OBBs.
 * Returns penetrationVector moving obbB away from obbA.
 */
export function testObbOverlap(obbA, obbB, tolerance = 1e-4) {
  const T = vec3.sub(obbB.center, obbA.center);
  const axesToTest = [];

  for (let i = 0; i < 3; i++) axesToTest.push(obbA.axes[i]);
  for (let i = 0; i < 3; i++) axesToTest.push(obbB.axes[i]);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const c = vec3.cross(obbA.axes[i], obbB.axes[j]);
      const l = vec3.len(c);
      if (l > 1e-5) axesToTest.push([c[0] / l, c[1] / l, c[2] / l]);
    }
  }

  let minOverlap = Infinity;
  let bestAxis = [0, 1, 0];

  for (const axis of axesToTest) {
    const rA =
      Math.abs(vec3.dot(axis, obbA.axes[0])) * obbA.halfExtents[0] +
      Math.abs(vec3.dot(axis, obbA.axes[1])) * obbA.halfExtents[1] +
      Math.abs(vec3.dot(axis, obbA.axes[2])) * obbA.halfExtents[2];
    const rB =
      Math.abs(vec3.dot(axis, obbB.axes[0])) * obbB.halfExtents[0] +
      Math.abs(vec3.dot(axis, obbB.axes[1])) * obbB.halfExtents[1] +
      Math.abs(vec3.dot(axis, obbB.axes[2])) * obbB.halfExtents[2];
    const dist = Math.abs(vec3.dot(T, axis));
    const overlap = rA + rB - dist;
    if (overlap <= tolerance) {
      return { overlaps: false, penetrationDepth: 0, penetrationVector: [0, 0, 0], axis: [0, 0, 0] };
    }
    if (overlap < minOverlap) {
      minOverlap = overlap;
      bestAxis = vec3.dot(T, axis) >= 0 ? axis : vec3.scale(axis, -1);
    }
  }

  return {
    overlaps: true,
    penetrationDepth: minOverlap,
    penetrationVector: vec3.scale(bestAxis, minOverlap),
    axis: bestAxis,
  };
}

// ============================================================================
// 4. GENERAL-PURPOSE SPATIAL + KINEMATIC CONSTRAINT SOLVER
// ============================================================================
function updateNodeDerived(state) {
  state.matrix = mat4.fromTRS(state.pos, state.rot, state.scale);
  state.worldBounds = transformBounds(state.localBounds, state.matrix);
  state.obb = computeNodeOBB(state.localBounds, state.matrix);

  // Compute world sockets
  state.worldSockets = {};
  const m = state.matrix;
  for (const [sName, sDef] of Object.entries(state.sockets || {})) {
    const lp = sDef.pos ?? [0, 0, 0];
    const ln = sDef.normal ?? [0, 1, 0];
    const wp = mat4.transformPoint(m, lp);
    const wn = norm3([
      m[0] * ln[0] + m[4] * ln[1] + m[8] * ln[2],
      m[1] * ln[0] + m[5] * ln[1] + m[9] * ln[2],
      m[2] * ln[0] + m[6] * ln[1] + m[10] * ln[2],
    ]);
    state.worldSockets[sName] = {
      id: `${state.id}.${sName}`,
      nodeId: state.id,
      name: sName,
      pos: wp,
      normal: wn,
      rot: [...state.rot],
    };
  }
}

function resolveAnchorPoint(ref, nodeMap, env) {
  if (Array.isArray(ref)) {
    if (ref.length >= 3) return [ref[0], ref[1], ref[2]];
    const y = typeof env.sampleHeight === 'function' ? env.sampleHeight(ref[0], ref[1]) : 0;
    return [ref[0], y, ref[1]];
  }
  if (ref && typeof ref === 'object') {
    if (ref.node && nodeMap.has(ref.node)) {
      const target = nodeMap.get(ref.node);
      if (ref.socket && target.worldSockets[ref.socket]) {
        return [...target.worldSockets[ref.socket].pos];
      }
      return [...target.pos];
    }
    if (typeof ref.x === 'number' && typeof ref.z === 'number') {
      const y = typeof ref.y === 'number'
        ? ref.y
        : (typeof env.sampleHeight === 'function' ? env.sampleHeight(ref.x, ref.z) : 0);
      return [ref.x, y, ref.z];
    }
  }
  if (typeof ref === 'string') {
    // Support "nodeId.socketName" or plain "nodeId"
    if (ref.includes('.')) {
      const lastDot = ref.lastIndexOf('.');
      const nid = ref.slice(0, lastDot);
      const sname = ref.slice(lastDot + 1);
      const n = nodeMap.get(nid);
      if (n && n.worldSockets[sname]) return [...n.worldSockets[sname].pos];
    }
    if (nodeMap.has(ref)) return [...nodeMap.get(ref).pos];
  }
  return [0, 0, 0];
}

function topoSortConstraints(constraints) {
  // Stable topological ordering based on target -> subject dependencies
  const n = constraints.length;
  const producedBy = new Map();
  for (let i = 0; i < n; i++) {
    const subj = constraints[i].subject;
    if (subj) {
      if (!producedBy.has(subj)) producedBy.set(subj, []);
      producedBy.get(subj).push(i);
    }
  }

  const adj = Array.from({ length: n }, () => []);
  const indeg = new Int32Array(n);

  const addDep = (depNodeId, consumerIdx) => {
    if (!depNodeId || typeof depNodeId !== 'string') return;
    const producers = producedBy.get(depNodeId);
    if (!producers) return;
    for (const pIdx of producers) {
      if (pIdx !== consumerIdx && constraints[pIdx].subject !== constraints[consumerIdx].subject) {
        adj[pIdx].push(consumerIdx);
        indeg[consumerIdx]++;
      }
    }
  };

  for (let i = 0; i < n; i++) {
    const c = constraints[i];
    if (typeof c.target === 'string') addDep(c.target, i);
    if (c.from && typeof c.from === 'object' && c.from.node) addDep(c.from.node, i);
    if (c.to && typeof c.to === 'object' && c.to.node) addDep(c.to.node, i);
  }

  const queue = [];
  for (let i = 0; i < n; i++) {
    if (indeg[i] === 0) queue.push(i);
  }
  const order = [];
  while (queue.length > 0) {
    const u = queue.shift();
    order.push(constraints[u]);
    for (const v of adj[u]) {
      if (--indeg[v] === 0) queue.push(v);
    }
  }
  // Append any cycle members in original order
  if (order.length < n) {
    const seen = new Set(order);
    for (const c of constraints) {
      if (!seen.has(c)) order.push(c);
    }
  }
  return order;
}

/**
 * Resolve all spatial + kinematic constraints, world/socket pins, world sockets,
 * and detect OBB overlaps, gear collisions, and PIN_CLEARANCE_VIOLATION conflicts
 * with exact penetration vectors.
 */
export function solveConstraints(nodesInput, constraints = [], pins = [], env = {}) {
  const nodeArray = Array.isArray(nodesInput)
    ? nodesInput
    : Object.entries(nodesInput || {}).map(([id, n]) => ({ id, ...n }));

  const nodeMap = new Map();
  const pinList = Array.isArray(pins) ? pins : Object.values(pins || {});
  const worldLockedNodes = new Map(); // nodeId -> pin

  for (const pin of pinList) {
    const nodeId = pin.target ?? pin.nodeId ?? pin.id;
    const isLocked = pin.lock === true ||
      pin.lock === 'position' ||
      pin.lock === 'world' ||
      pin.lock === 'all' ||
      (Array.isArray(pin.lock) && (pin.lock.includes('position') || pin.lock.includes('world')));
    if (pin.space === 'world' && isLocked) {
      worldLockedNodes.set(nodeId, pin);
    }
  }

  for (const rawNode of nodeArray) {
    const id = rawNode.id;
    const localBounds = getLocalBounds(rawNode);
    const pin = worldLockedNodes.get(id);
    const initPos = pin?.worldPos ? [...pin.worldPos] : [...(rawNode.pos ?? [0, 0, 0])];
    const state = {
      ...rawNode,
      id,
      pos: initPos,
      rot: [...(rawNode.rot ?? [0, 0, 0])],
      scale: [...(rawNode.scale ?? [1, 1, 1])],
      localBounds,
      sockets: { ...(rawNode.sockets || {}) },
      gear: getGearMeta(rawNode),
      kinematics: null,
      spanFrame: null,
    };
    updateNodeDerived(state);
    nodeMap.set(id, state);
  }

  const ordered = topoSortConstraints(constraints || []);
  const conflicts = [];
  const diagnostics = [];
  const contactPairs = new Set();
  const gearTangentPairs = [];

  const pairKey = (a, b) => (a < b ? `${a}|${b}` : `${b}|${a}`);

  // Run 2 relaxation passes for coupled constraints (e.g. facing + ground or gear trains)
  const passes = ordered.length > 0 ? 2 : 0;
  for (let pass = 0; pass < passes; pass++) {
    const isFinalPass = pass === passes - 1;

    for (const c of ordered) {
      const subj = nodeMap.get(c.subject);
      if (!subj) continue;
      const locked = worldLockedNodes.has(subj.id);

      switch (c.kind) {
        case 'ground': {
          if (!locked && typeof env.sampleHeight === 'function') {
            const h = env.sampleHeight(subj.pos[0], subj.pos[2]);
            const sink = c.sink ?? 0;
            const bottomOffset = subj.localBounds.min[1] * subj.scale[1];
            subj.pos[1] = h - bottomOffset - sink;
            if (c.alignToNormal && typeof env.sampleNormal === 'function') {
              const n = env.sampleNormal(subj.pos[0], subj.pos[2]);
              subj.rot[0] = Math.atan2(n[2], n[1]);
              subj.rot[2] = -Math.atan2(n[0], n[1]);
            }
            updateNodeDerived(subj);
          }
          break;
        }

        case 'on': {
          const tgt = nodeMap.get(c.target);
          if (!tgt) break;
          contactPairs.add(pairKey(subj.id, tgt.id));
          if (locked) break;

          const off = c.offset ?? [0, 0, 0];
          const bottomOffset = subj.localBounds.min[1] * subj.scale[1];
          if (c.socket && tgt.worldSockets[c.socket]) {
            const sock = tgt.worldSockets[c.socket];
            subj.pos = [sock.pos[0] + off[0], sock.pos[1] - bottomOffset + off[1], sock.pos[2] + off[2]];
            if (c.alignYaw) subj.rot[1] = tgt.rot[1];
          } else if (c.uv) {
            const [u, v] = c.uv;
            const lx = tgt.localBounds.min[0] + u * tgt.localBounds.size[0];
            const lz = tgt.localBounds.min[2] + v * tgt.localBounds.size[2];
            const ly = tgt.localBounds.max[1];
            const wp = mat4.transformPoint(tgt.matrix, [lx, ly, lz]);
            subj.pos = [wp[0] + off[0], wp[1] - bottomOffset + off[1], wp[2] + off[2]];
            if (c.alignYaw) subj.rot[1] = tgt.rot[1];
          } else {
            subj.pos = [
              tgt.worldBounds.center[0] + off[0],
              tgt.worldBounds.max[1] - bottomOffset + off[1],
              tgt.worldBounds.center[2] + off[2],
            ];
            if (c.alignYaw) subj.rot[1] = tgt.rot[1];
          }
          updateNodeDerived(subj);
          break;
        }

        case 'against': {
          const tgt = nodeMap.get(c.target);
          if (!tgt) break;
          contactPairs.add(pairKey(subj.id, tgt.id));
          if (locked) break;

          const side = (c.side ?? '+x').toLowerCase();
          const gap = c.gap ?? 0;
          const off = c.offset ?? [0, 0, 0];
          const tb = tgt.worldBounds;
          const sb = subj.localBounds;
          const sx = subj.scale[0], sy = subj.scale[1], sz = subj.scale[2];

          if (side === '+x') {
            subj.pos[0] = tb.max[0] - sb.min[0] * sx + gap + off[0];
            subj.pos[1] = tb.center[1] + off[1];
            subj.pos[2] = tb.center[2] + off[2];
          } else if (side === '-x') {
            subj.pos[0] = tb.min[0] - sb.max[0] * sx - gap + off[0];
            subj.pos[1] = tb.center[1] + off[1];
            subj.pos[2] = tb.center[2] + off[2];
          } else if (side === '+z') {
            subj.pos[0] = tb.center[0] + off[0];
            subj.pos[1] = tb.center[1] + off[1];
            subj.pos[2] = tb.max[2] - sb.min[2] * sz + gap + off[2];
          } else if (side === '-z') {
            subj.pos[0] = tb.center[0] + off[0];
            subj.pos[1] = tb.center[1] + off[1];
            subj.pos[2] = tb.min[2] - sb.max[2] * sz - gap + off[2];
          } else if (side === '+y') {
            subj.pos[0] = tb.center[0] + off[0];
            subj.pos[1] = tb.max[1] - sb.min[1] * sy + gap + off[1];
            subj.pos[2] = tb.center[2] + off[2];
          } else if (side === '-y') {
            subj.pos[0] = tb.center[0] + off[0];
            subj.pos[1] = tb.min[1] - sb.max[1] * sy - gap + off[1];
            subj.pos[2] = tb.center[2] + off[2];
          }
          updateNodeDerived(subj);
          break;
        }

        case 'span': {
          if (locked) break;
          const pFrom = resolveAnchorPoint(c.from, nodeMap, env);
          const pTo = resolveAnchorPoint(c.to, nodeMap, env);
          if (c.from?.node) contactPairs.add(pairKey(subj.id, c.from.node));
          if (c.to?.node) contactPairs.add(pairKey(subj.id, c.to.node));

          const dx = pTo[0] - pFrom[0];
          const dy = pTo[1] - pFrom[1];
          const dz = pTo[2] - pFrom[2];
          const horizLen = Math.hypot(dx, dz) || 1;
          const spanLen = Math.hypot(dx, dy, dz) || 1;

          // Forward along +Z in local frame -> yaw = atan2(dx, dz)
          // Check mat4.fromTRS([0,0,0], [0, yaw, 0]): local +Z maps to (+sin(yaw), 0, +cos(yaw)) = (dx/h, 0, dz/h)!
          // Local +X maps to (+cos(yaw), 0, -sin(yaw)) = right vector!
          const yaw = Math.atan2(dx, dz);
          const forward = [dx / horizLen, 0, dz / horizLen];
          const right = [Math.cos(yaw), 0, -Math.sin(yaw)];
          const up = [0, 1, 0];

          const width = c.width ?? subj.params?.width ?? subj.localBounds.size[0];
          const thickness = c.deckThickness ?? subj.params?.thickness ?? subj.localBounds.size[1];
          const lateralShift = c.lateralShift ?? subj.params?.lateralShift ?? 0;
          const elevOffset = c.elevationOffset ?? 0;

          // Update local bounds to exact span dimensions (centered at origin, deck top at +thickness/2)
          subj.localBounds = {
            min: [-width * 0.5, -thickness * 0.5, -horizLen * 0.5],
            max: [width * 0.5, thickness * 0.5, horizLen * 0.5],
            size: [width, thickness, horizLen],
            center: [0, 0, 0],
            radius: Math.hypot(width, thickness, horizLen) * 0.5,
          };

          const midY = (pFrom[1] + pTo[1]) * 0.5 - thickness * 0.5 + elevOffset;
          subj.pos = [
            (pFrom[0] + pTo[0]) * 0.5 + right[0] * lateralShift,
            midY,
            (pFrom[2] + pTo[2]) * 0.5 + right[2] * lateralShift,
          ];
          subj.rot = [c.slopePitch ? -Math.atan2(dy, horizLen) : 0, yaw, 0];
          subj.scale = [1, 1, 1];

          // Auto-register semantic deck & railing sockets on the span
          subj.sockets = {
            ...subj.sockets,
            deck_center: { pos: [0, thickness * 0.5, 0], normal: [0, 1, 0] },
            start_abutment: { pos: [0, thickness * 0.5, -horizLen * 0.5], normal: [0, 1, 0] },
            end_abutment: { pos: [0, thickness * 0.5, horizLen * 0.5], normal: [0, 1, 0] },
            rail_left: { pos: [-width * 0.5, thickness * 0.5, 0], normal: [-1, 0, 0] },
            rail_right: { pos: [width * 0.5, thickness * 0.5, 0], normal: [1, 0, 0] },
            rail_west: { pos: [-width * 0.5, thickness * 0.5, 0], normal: [-1, 0, 0] },
            rail_east: { pos: [width * 0.5, thickness * 0.5, 0], normal: [1, 0, 0] },
          };

          const deckTopCenter = [
            subj.pos[0],
            subj.pos[1] + thickness * 0.5,
            subj.pos[2],
          ];
          subj.spanFrame = {
            from: pFrom,
            to: pTo,
            length: horizLen,
            spanLength3D: spanLen,
            width,
            thickness,
            lateralShift,
            yaw,
            forward,
            right,
            up,
            deckTopCenter,
            abutmentDeltaY: Math.abs(pTo[1] - pFrom[1]),
          };
          updateNodeDerived(subj);
          break;
        }

        case 'facing': {
          if (locked) break;
          const targetPos = resolveAnchorPoint(c.target, nodeMap, env);
          const dx = targetPos[0] - subj.pos[0];
          const dy = targetPos[1] - subj.pos[1];
          const dz = targetPos[2] - subj.pos[2];
          if (Math.hypot(dx, dz) > 1e-6) {
            subj.rot[1] = Math.atan2(dx, dz) + (c.yawOffset ?? 0);
          }
          if (c.pitch) {
            subj.rot[0] = -Math.atan2(dy, Math.hypot(dx, dz));
          }
          updateNodeDerived(subj);
          break;
        }

        case 'align': {
          const tgt = nodeMap.get(c.target);
          if (!tgt || locked) break;
          const axes = c.axes ?? ['x', 'z'];
          const mode = c.mode ?? 'center';
          const axisIndex = { x: 0, y: 1, z: 2 };
          for (const a of axes) {
            const idx = axisIndex[a];
            if (idx === undefined) continue;
            if (mode === 'min') {
              subj.pos[idx] += tgt.worldBounds.min[idx] - subj.worldBounds.min[idx];
            } else if (mode === 'max') {
              subj.pos[idx] += tgt.worldBounds.max[idx] - subj.worldBounds.max[idx];
            } else {
              subj.pos[idx] += tgt.worldBounds.center[idx] - subj.worldBounds.center[idx];
            }
          }
          updateNodeDerived(subj);
          break;
        }

        case 'coaxial': {
          const tgt = nodeMap.get(c.target);
          if (!tgt || locked) break;
          const axis = c.axis ?? subj.gear?.axis ?? tgt.gear?.axis ?? 'y';
          const off = c.axialOffset ?? 0;
          if (axis === 'y') {
            subj.pos[0] = tgt.pos[0];
            subj.pos[2] = tgt.pos[2];
            if (c.axialOffset !== undefined) subj.pos[1] = tgt.pos[1] + off;
          } else if (axis === 'z') {
            subj.pos[0] = tgt.pos[0];
            subj.pos[1] = tgt.pos[1];
            if (c.axialOffset !== undefined) subj.pos[2] = tgt.pos[2] + off;
          } else if (axis === 'x') {
            subj.pos[1] = tgt.pos[1];
            subj.pos[2] = tgt.pos[2];
            if (c.axialOffset !== undefined) subj.pos[0] = tgt.pos[0] + off;
          }
          if (c.lockRotation) {
            const aIdx = axis === 'x' ? 0 : axis === 'z' ? 2 : 1;
            subj.rot[aIdx] = tgt.rot[aIdx] + (c.phase ?? 0);
          }
          contactPairs.add(pairKey(subj.id, tgt.id));
          updateNodeDerived(subj);
          break;
        }

        case 'tangent': {
          const tgt = nodeMap.get(c.target);
          if (!tgt) break;
          contactPairs.add(pairKey(subj.id, tgt.id));

          const gA = tgt.gear;
          const gB = subj.gear;
          const axis = c.axis ?? gA?.axis ?? gB?.axis ?? 'y';
          const aIdx = axis === 'x' ? 0 : axis === 'z' ? 2 : 1;
          const rA = c.radiusA ?? gA?.pitchRadius ?? tgt.radius ?? (tgt.localBounds.size[0] * 0.5);
          const rB = c.radiusB ?? gB?.pitchRadius ?? subj.radius ?? (subj.localBounds.size[0] * 0.5);
          const teethA = c.teethA ?? gA?.teeth ?? 24;
          const teethB = c.teethB ?? gB?.teeth ?? 24;
          const theta = c.theta ?? c.angle ?? 0;
          const axialOffset = c.axialOffset ?? 0;
          const backlashGap = c.backlashGap ?? 0;
          const alignPhase = c.alignPhase !== false && Boolean(gA && gB);

          const pose = computeTangentGearPose({
            posA: tgt.pos,
            rotA: tgt.rot[aIdx],
            teethA,
            radiusA: rA,
            teethB,
            radiusB: rB,
            theta,
            axis,
            axialOffset,
            backlashGap,
            alignPhase,
          });

          if (!locked) {
            subj.pos = pose.posB;
            if (alignPhase) {
              subj.rot[aIdx] = pose.rotB;
            }
            subj.kinematics = {
              drivenBy: tgt.id,
              kind: 'tangent',
              ...pose,
              teethA,
              teethB,
              radiusA: rA,
              radiusB: rB,
            };
            updateNodeDerived(subj);
          }
          if (isFinalPass && gA && gB) {
            gearTangentPairs.push({ a: tgt, b: subj, constraint: c, pose, teethA, teethB, rA, rB, axis, aIdx });
          }
          break;
        }

        case 'gearRatio': {
          const tgt = nodeMap.get(c.target);
          if (!tgt) break;
          const gA = tgt.gear;
          const gB = subj.gear;
          const axis = c.axis ?? gA?.axis ?? gB?.axis ?? 'y';
          const aIdx = axis === 'x' ? 0 : axis === 'z' ? 2 : 1;
          const teethA = c.teethA ?? gA?.teeth ?? 1;
          const teethB = c.teethB ?? gB?.teeth ?? 1;

          // Reuse tangent-computed phaseOffset if no explicit phase was provided
          let phase = c.phase;
          if (phase === undefined) {
            if (subj.kinematics?.drivenBy === tgt.id && subj.kinematics.phaseOffset !== undefined) {
              phase = subj.kinematics.phaseOffset;
            } else if (gA && gB) {
              // Infer meshing angle theta from current relative positions!
              const dx = subj.pos[0] - tgt.pos[0];
              const dy = subj.pos[1] - tgt.pos[1];
              const dz = subj.pos[2] - tgt.pos[2];
              const theta = axis === 'z'
                ? Math.atan2(dy, dx)
                : axis === 'x'
                  ? Math.atan2(dz, dy)
                  : Math.atan2(-dz, dx);
              phase = theta * (1 + teethA / teethB) + Math.PI * (1 - 1 / teethB);
            } else {
              phase = 0;
            }
          }

          const drivenAngle = c.ratio !== undefined
            ? phase + tgt.rot[aIdx] * c.ratio
            : computeGearRatioAngle(tgt.rot[aIdx], teethA, teethB, phase);

          if (!locked) {
            subj.rot[aIdx] = drivenAngle;
            subj.kinematics = {
              ...(subj.kinematics || {}),
              drivenBy: tgt.id,
              kind: 'gearRatio',
              teethA,
              teethB,
              phaseOffset: phase,
              ratio: c.ratio ?? -(teethA / teethB),
              drivenAngle,
            };
            updateNodeDerived(subj);
          }
          break;
        }

        case 'revolute': {
          const tgt = c.target ? nodeMap.get(c.target) : null;
          if (locked) break;
          const pivot = c.pivot
            ? [...c.pivot]
            : (tgt && c.socket && tgt.worldSockets[c.socket]
              ? [...tgt.worldSockets[c.socket].pos]
              : (tgt ? [...tgt.pos] : [0, 0, 0]));
          const axis = c.axis ?? 'y';
          const aIdx = axis === 'x' ? 0 : axis === 'z' ? 2 : 1;
          let angle = c.angle ?? subj.rot[aIdx];
          if (c.minAngle !== undefined) angle = Math.max(c.minAngle, angle);
          if (c.maxAngle !== undefined) angle = Math.min(c.maxAngle, angle);
          subj.rot[aIdx] = angle;

          const arm = c.armOffset ?? [0, 0, 0];
          const rotMat = mat4.fromTRS([0, 0, 0], subj.rot, [1, 1, 1]);
          const rArm = mat4.transformPoint(rotMat, arm);
          subj.pos = [pivot[0] + rArm[0], pivot[1] + rArm[1], pivot[2] + rArm[2]];
          if (tgt) contactPairs.add(pairKey(subj.id, tgt.id));
          updateNodeDerived(subj);
          break;
        }

        case 'clearance':
        case 'avoid': {
          if (!isFinalPass) break;
          const tgt = nodeMap.get(c.target);
          if (!tgt) break;
          const req = c.minDistance ?? c.margin ?? c.radius ?? 0.5;
          const res = testObbPinClearance(tgt.obb, subj.pos, req);
          // Or OBB-to-OBB expanded margin check
          const obbRes = testObbOverlap(
            { ...tgt.obb, halfExtents: tgt.obb.halfExtents.map((h) => h + req) },
            subj.obb,
            1e-5
          );
          if (obbRes.overlaps) {
            if (c.mode === 'resolve' && !locked) {
              subj.pos = vec3.add(subj.pos, obbRes.penetrationVector);
              updateNodeDerived(subj);
            } else {
              conflicts.push({
                code: c.kind === 'avoid' ? 'AVOID_VIOLATION' : 'CLEARANCE_VIOLATION',
                severity: 'error',
                subject: subj.id,
                target: tgt.id,
                requiredClearance: req,
                penetrationDepth: obbRes.penetrationDepth,
                penetrationVector: obbRes.penetrationVector,
                message: `Node "${subj.id}" violates ${c.kind} margin (${req.toFixed(3)}m) against "${tgt.id}" by ${obbRes.penetrationDepth.toFixed(3)}m`,
              });
            }
          } else if (res.violated) {
            diagnostics.push({ kind: 'clearance_near', subject: subj.id, target: tgt.id, distance: res.distance });
          }
          break;
        }
      }
    }

    // Apply socket-bound pins after structural constraints
    for (const pin of pinList) {
      if (pin.space !== 'socket' || !pin.socket) continue;
      const nodeId = pin.target ?? pin.nodeId ?? pin.id;
      const node = nodeMap.get(nodeId);
      if (!node) continue;
      const dotIdx = pin.socket.lastIndexOf('.');
      if (dotIdx <= 0) continue;
      const hostId = pin.socket.slice(0, dotIdx);
      const sockName = pin.socket.slice(dotIdx + 1);
      const host = nodeMap.get(hostId);
      if (!host || !host.worldSockets[sockName]) continue;
      const sock = host.worldSockets[sockName];
      const off = pin.offset ?? [0, 0, 0];
      const bottomOffset = node.localBounds.min[1] * node.scale[1];
      node.pos = [sock.pos[0] + off[0], sock.pos[1] - bottomOffset + off[1], sock.pos[2] + off[2]];
      contactPairs.add(pairKey(node.id, host.id));
      updateNodeDerived(node);
    }
  }

  // ============================================================================
  // 5. COLLECT WORLD SOCKETS & VERIFY PINS, GEARS, AND OBB OVERLAPS
  // ============================================================================
  const sockets = {};
  for (const node of nodeMap.values()) {
    for (const [sName, sVal] of Object.entries(node.worldSockets)) {
      sockets[`${node.id}.${sName}`] = sVal;
    }
  }

  // 5a. Check PIN_CLEARANCE_VIOLATION for every pin with clearanceRadius
  for (const pin of pinList) {
    const pinId = pin.id ?? pin.target;
    const pinNodeId = pin.target ?? pin.nodeId ?? pin.id;
    const pinNode = nodeMap.get(pinNodeId);
    const pinPos = pin.space === 'world' && pin.worldPos
      ? pin.worldPos
      : (pinNode ? pinNode.pos : null);
    if (!pinPos) continue;

    const clearanceRadius = pin.clearanceRadius ?? 0;
    if (clearanceRadius <= 0) continue;

    // Socket-bound pins are intentionally attached to their host socket
    let attachedHostId = null;
    if (pin.space === 'socket' && pin.socket && pin.socket.includes('.')) {
      attachedHostId = pin.socket.slice(0, pin.socket.lastIndexOf('.'));
    }

    for (const other of nodeMap.values()) {
      if (other.id === pinNodeId || other.id === attachedHostId) continue;
      if (other.ignorePinClearance || other.collidable === false) continue;

      // Check vertical overlap band (don't flag a high overhead seagull or buried basement unless overlapping Y band)
      const pinMinY = pinNode ? pinNode.worldBounds.min[1] : pinPos[1] - clearanceRadius;
      const pinMaxY = pinNode ? pinNode.worldBounds.max[1] : pinPos[1] + clearanceRadius;
      const yOverlap = other.worldBounds.max[1] >= pinMinY - clearanceRadius &&
                       other.worldBounds.min[1] <= pinMaxY + clearanceRadius;
      if (!yOverlap) continue;

      const check = testObbPinClearance(other.obb, pinPos, clearanceRadius, { horizontalOnly: true });
      if (check.violated) {
        conflicts.push({
          code: 'PIN_CLEARANCE_VIOLATION',
          severity: 'error',
          pinId,
          pinNodeId,
          offenderId: other.id,
          pinSpace: pin.space ?? 'world',
          pinPos: [...pinPos],
          distance: check.distance,
          requiredClearance: clearanceRadius,
          penetrationDepth: check.penetrationDepth,
          penetrationVector: check.penetrationVector,
          contactPoint: check.contactPoint,
          message: `Node "${other.id}" violates clearance (${clearanceRadius.toFixed(3)}m) of ${pin.space ?? 'world'}-pinned "${pinNodeId}" (distance=${check.distance.toFixed(3)}m, penetration=${check.penetrationDepth.toFixed(3)}m)`,
        });
      }
    }
  }

  // 5b. Verify tangent gear meshing pairs (center distance + tooth interleaving!)
  for (const gp of gearTangentPairs) {
    const { a, b, teethA, teethB, rA, rB, axis, aIdx, constraint } = gp;
    const dx = b.pos[0] - a.pos[0];
    const dy = b.pos[1] - a.pos[1];
    const dz = b.pos[2] - a.pos[2];
    const dist = axis === 'z' ? Math.hypot(dx, dy) : axis === 'x' ? Math.hypot(dy, dz) : Math.hypot(dx, dz);
    const expectedDist = rA + rB + (constraint.backlashGap ?? 0);
    const distErr = Math.abs(dist - expectedDist);

    const theta = axis === 'z'
      ? Math.atan2(dy, dx)
      : axis === 'x'
        ? Math.atan2(dz, dy)
        : Math.atan2(-dz, dx);
    const tauA = (2 * Math.PI) / teethA;
    const tauB = (2 * Math.PI) / teethB;
    const phaseSum = wrapMod1((theta - a.rot[aIdx]) / tauA + (theta + Math.PI - b.rot[aIdx]) / tauB);
    const phaseErr = Math.abs(phaseSum - 0.5); // 0 = exact tooth-into-valley center!

    diagnostics.push({
      kind: 'gear_mesh_check',
      gearA: a.id,
      gearB: b.id,
      pitchDistance: expectedDist,
      actualDistance: dist,
      distanceError: distErr,
      phaseError: phaseErr,
      interleaved: phaseErr < 0.08,
    });

    if (dist < expectedDist - Math.max(1e-5, (rA + rB) * 0.005)) {
      const pen = expectedDist - dist;
      const dir = dist > 1e-9
        ? (axis === 'z' ? [dx / dist, dy / dist, 0] : axis === 'x' ? [0, dy / dist, dz / dist] : [dx / dist, 0, dz / dist])
        : [1, 0, 0];
      conflicts.push({
        code: 'GEAR_INTERPENETRATION',
        severity: 'error',
        gearA: a.id,
        gearB: b.id,
        actualDistance: dist,
        expectedDistance: expectedDist,
        penetrationDepth: pen,
        penetrationVector: vec3.scale(dir, pen),
        message: `Gears "${a.id}" and "${b.id}" interpenetrate: center distance ${dist.toFixed(6)} < pitch sum ${expectedDist.toFixed(6)}`,
      });
    } else if (phaseErr > 0.12) {
      conflicts.push({
        code: 'GEAR_TOOTH_COLLISION',
        severity: 'error',
        gearA: a.id,
        gearB: b.id,
        phaseError: phaseErr,
        penetrationDepth: phaseErr * Math.min(a.gear.module, b.gear.module),
        penetrationVector: [0, 0, 0],
        message: `Gears "${a.id}" and "${b.id}" teeth collide (phase error=${(phaseErr * 100).toFixed(1)}% of tooth pitch)`,
      });
    }
  }

  // 5c. General solid OBB overlap check (optional via env.checkOverlaps !== false)
  if (env.checkOverlaps !== false) {
    const list = Array.from(nodeMap.values());
    const overlapTol = env.overlapTolerance ?? 1e-3;
    for (let i = 0; i < list.length; i++) {
      const a = list[i];
      if (a.collidable === false || a.allowOverlap) continue;
      for (let j = i + 1; j < list.length; j++) {
        const b = list[j];
        if (b.collidable === false || b.allowOverlap) continue;
        if (contactPairs.has(pairKey(a.id, b.id))) continue;
        // Skip pairs already reported as a PIN_CLEARANCE_VIOLATION
        if (conflicts.some((cf) =>
          cf.code === 'PIN_CLEARANCE_VIOLATION' &&
          ((cf.pinNodeId === a.id && cf.offenderId === b.id) || (cf.pinNodeId === b.id && cf.offenderId === a.id))
        )) continue;

        const sat = testObbOverlap(a.obb, b.obb, overlapTol);
        if (sat.overlaps) {
          conflicts.push({
            code: 'OBB_OVERLAP',
            severity: 'error',
            nodeA: a.id,
            nodeB: b.id,
            penetrationDepth: sat.penetrationDepth,
            penetrationVector: sat.penetrationVector,
            message: `Solid overlap between "${a.id}" and "${b.id}" (depth=${sat.penetrationDepth.toFixed(4)}m)`,
          });
        }
      }
    }
  }

  const resolvedNodes = {};
  for (const [id, state] of nodeMap.entries()) {
    resolvedNodes[id] = state;
  }

  return {
    resolvedNodes,
    nodeList: Array.from(nodeMap.values()),
    sockets,
    conflicts,
    diagnostics,
  };
}

// ============================================================================
// 5. DETERMINISTIC A* CAPSULE-SWEPT REACHABILITY & BRIDGE ABUTMENT VERIFIER
// ============================================================================
function normalizeWalkableBox(box, idx) {
  const id = box.id ?? `walkable_${idx}`;
  if (box.obb) {
    return { id, obb: box.obb, topY: box.topY ?? (box.obb.center[1] + box.obb.halfExtents[1]) };
  }
  if (box.center && box.axes && box.halfExtents) {
    return {
      id,
      obb: { center: box.center, axes: box.axes, halfExtents: box.halfExtents },
      topY: box.topY ?? (box.center[1] + box.halfExtents[1]),
    };
  }
  if (box.center && box.halfExtents) {
    const yaw = box.yaw ?? 0;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const obb = {
      center: box.center,
      axes: [[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]],
      halfExtents: box.halfExtents,
    };
    return { id, obb, topY: box.topY ?? (box.center[1] + box.halfExtents[1]) };
  }
  // AABB { min, max }
  const min = box.min, max = box.max;
  const center = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
  const halfExtents = [(max[0] - min[0]) * 0.5, (max[1] - min[1]) * 0.5, (max[2] - min[2]) * 0.5];
  return {
    id,
    obb: { center, axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], halfExtents },
    topY: box.topY ?? max[1],
  };
}

function pointInWalkableBoxXZ(x, z, wb, margin = 0) {
  const obb = wb.obb;
  const dx = x - obb.center[0];
  const dz = z - obb.center[2];
  const lx = dx * obb.axes[0][0] + dz * obb.axes[0][2];
  const lz = dx * obb.axes[2][0] + dz * obb.axes[2][2];
  return Math.abs(lx) <= obb.halfExtents[0] - margin && Math.abs(lz) <= obb.halfExtents[2] + 0.05;
}

/**
 * Deterministic A* capsule-swept reachability check between startXZ and goalXZ,
 * supporting terrain heightfields, rotated walkable bridge decks, water clearance,
 * maxStepHeight, maxSlopeDeg, and exact bridge abutment step error diagnostics.
 */
export function checkReachability(startXZ, goalXZ, opts = {}) {
  const {
    sampleHeight = () => 0,
    walkableBoxes = [],
    obstacles = [],
    waterLevel = 0,
    waterClearance = 0.02,
    maxStepHeight = 0.35,
    maxSlopeDeg = 42,
    gridStep = 0.5,
    capsuleRadius = 0.32,
    bounds = null,
    maxNodes = 60000,
  } = opts;

  const boxes = walkableBoxes.map(normalizeWalkableBox);
  const obsBoxes = obstacles.map(normalizeWalkableBox);
  const maxSlopeTan = Math.tan((maxSlopeDeg * Math.PI) / 180);

  // Measure bridge abutment step errors at both longitudinal ends of each walkableBox
  const abutmentErrors = [];
  for (const wb of boxes) {
    const obb = wb.obb;
    const fwd = obb.axes[2];
    const halfL = obb.halfExtents[2];
    for (const endSign of [-1, 1]) {
      const ex = obb.center[0] + fwd[0] * (endSign * (halfL + gridStep * 0.5));
      const ez = obb.center[2] + fwd[2] * (endSign * (halfL + gridStep * 0.5));
      const terrainY = sampleHeight(ex, ez);
      const stepError = Math.abs(wb.topY - terrainY);
      abutmentErrors.push({
        id: wb.id,
        end: endSign < 0 ? 'start' : 'end',
        pos: [ex, wb.topY, ez],
        terrainY,
        deckY: wb.topY,
        stepError,
        ok: stepError <= maxStepHeight && terrainY >= waterLevel + waterClearance,
      });
    }
  }

  // Compute search bounding box
  const pad = Math.max(12, Math.hypot(goalXZ[0] - startXZ[0], goalXZ[1] - startXZ[1]) * 0.5);
  const minX = bounds ? bounds.min[0] : Math.min(startXZ[0], goalXZ[0]) - pad;
  const maxX = bounds ? bounds.max[0] : Math.max(startXZ[0], goalXZ[0]) + pad;
  const minZ = bounds ? bounds.min[2] : Math.min(startXZ[1], goalXZ[1]) - pad;
  const maxZ = bounds ? bounds.max[2] : Math.max(startXZ[1], goalXZ[1]) + pad;

  const toGrid = (x, z) => [Math.round((x - minX) / gridStep), Math.round((z - minZ) / gridStep)];
  const toWorldXZ = (gx, gz) => [minX + gx * gridStep, minZ + gz * gridStep];

  const cols = Math.max(2, Math.ceil((maxX - minX) / gridStep) + 1);
  const rows = Math.max(2, Math.ceil((maxZ - minZ) / gridStep) + 1);
  const layerCount = boxes.length + 1; // layer 0 = terrain, layer 1..N = walkableBoxes[0..N-1]
  const stateKey = (gx, gz, layer) => (gz * cols + gx) * layerCount + layer;

  // Return ALL valid walkable surfaces at (x, z) so A* can step onto bridges/ramps cleanly
  // without getting trapped on terrain slopes underneath a bridge deck.
  const sampleSurfaces = (x, z) => {
    const out = [];
    const ty = sampleHeight(x, z);
    if (ty >= waterLevel + waterClearance) {
      let blocked = false;
      for (const ob of obsBoxes) {
        if (testObbPinClearance(ob.obb, [x, ty, z], capsuleRadius, { horizontalOnly: true }).violated) {
          blocked = true;
          break;
        }
      }
      if (!blocked) out.push({ layer: 0, y: ty });
    }
    for (let bIdx = 0; bIdx < boxes.length; bIdx++) {
      const wb = boxes[bIdx];
      const margin = Math.min(capsuleRadius * 0.45, wb.obb.halfExtents[0] * 0.35);
      if (pointInWalkableBoxXZ(x, z, wb, margin)) {
        let blocked = false;
        for (const ob of obsBoxes) {
          if (testObbPinClearance(ob.obb, [x, wb.topY, z], capsuleRadius, { horizontalOnly: true }).violated) {
            blocked = true;
            break;
          }
        }
        if (!blocked) out.push({ layer: bIdx + 1, y: wb.topY });
      }
    }
    return out;
  };

  const [sx, sz] = toGrid(startXZ[0], startXZ[1]);
  const [gxGoal, gzGoal] = toGrid(goalXZ[0], goalXZ[1]);

  const startSurfs = sampleSurfaces(startXZ[0], startXZ[1]);
  if (startSurfs.length === 0) {
    return {
      reachable: false,
      path: [],
      pathLength: 0,
      maxObservedStep: 0,
      maxObservedSlopeDeg: 0,
      abutmentErrors,
      blockedReason: 'START_NOT_WALKABLE',
      exploredNodes: 0,
    };
  }
  const goalSurfs = sampleSurfaces(goalXZ[0], goalXZ[1]);
  if (goalSurfs.length === 0) {
    return {
      reachable: false,
      path: [],
      pathLength: 0,
      maxObservedStep: 0,
      maxObservedSlopeDeg: 0,
      abutmentErrors,
      blockedReason: 'GOAL_NOT_WALKABLE',
      exploredNodes: 0,
    };
  }

  // Binary min-heap for fast deterministic multi-layer 2.5D A*
  const heap = [];
  const heapPush = (node) => {
    heap.push(node);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heap[p].f <= heap[i].f) break;
      const tmp = heap[p]; heap[p] = heap[i]; heap[i] = tmp;
      i = p;
    }
  };
  const heapPop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      const len = heap.length;
      while (true) {
        const l = i * 2 + 1, r = l + 1;
        let sm = i;
        if (l < len && heap[l].f < heap[sm].f) sm = l;
        if (r < len && heap[r].f < heap[sm].f) sm = r;
        if (sm === i) break;
        const tmp = heap[i]; heap[i] = heap[sm]; heap[sm] = tmp;
        i = sm;
      }
    }
    return top;
  };

  const gScore = new Map();
  const cameFrom = new Map();
  const elevMap = new Map();
  const closed = new Set();

  const heur = (cx, cz) => Math.hypot((gxGoal - cx) * gridStep, (gzGoal - cz) * gridStep);
  for (const s of startSurfs) {
    const k = stateKey(sx, sz, s.layer);
    gScore.set(k, 0);
    elevMap.set(k, s.y);
    heapPush({ gx: sx, gz: sz, layer: s.layer, key: k, f: heur(sx, sz) });
  }

  const dirs = [
    [1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1],
    [1, 1, Math.SQRT2], [1, -1, Math.SQRT2], [-1, 1, Math.SQRT2], [-1, -1, Math.SQRT2],
  ];

  let explored = 0;
  let reachedKey = null;

  while (heap.length > 0 && explored < maxNodes) {
    const curr = heapPop();
    if (closed.has(curr.key)) continue;
    closed.add(curr.key);
    explored++;

    const currY = elevMap.get(curr.key);
    if (Math.abs(curr.gx - gxGoal) <= 1 && Math.abs(curr.gz - gzGoal) <= 1) {
      const distToGoal = Math.hypot((gxGoal - curr.gx) * gridStep, (gzGoal - curr.gz) * gridStep);
      for (const gs of goalSurfs) {
        const dyGoal = Math.abs(gs.y - currY);
        if (dyGoal <= maxStepHeight && (distToGoal < 1e-6 || dyGoal / distToGoal <= maxSlopeTan)) {
          const gk = stateKey(gxGoal, gzGoal, gs.layer);
          if (curr.key !== gk) {
            cameFrom.set(gk, curr.key);
            elevMap.set(gk, gs.y);
          }
          reachedKey = gk;
          break;
        }
      }
      if (reachedKey !== null) break;
    }

    const currG = gScore.get(curr.key);

    for (let d = 0; d < 8; d++) {
      const nx = curr.gx + dirs[d][0];
      const nz = curr.gz + dirs[d][1];
      if (nx < 0 || nx >= cols || nz < 0 || nz >= rows) continue;

      const [wx, wz] = toWorldXZ(nx, nz);
      const nextSurfs = sampleSurfaces(wx, wz);
      if (nextSurfs.length === 0) continue;

      const stepDist = dirs[d][2] * gridStep;
      for (const surf of nextSurfs) {
        const nKey = stateKey(nx, nz, surf.layer);
        if (closed.has(nKey)) continue;

        const dy = Math.abs(surf.y - currY);
        if (dy > maxStepHeight) continue;
        if (dy / stepDist > maxSlopeTan) continue;

        const tentativeG = currG + Math.hypot(stepDist, dy);
        if (tentativeG < (gScore.get(nKey) ?? Infinity)) {
          gScore.set(nKey, tentativeG);
          cameFrom.set(nKey, curr.key);
          elevMap.set(nKey, surf.y);
          heapPush({ gx: nx, gz: nz, layer: surf.layer, key: nKey, f: tentativeG + heur(nx, nz) });
        }
      }
    }
  }

  if (reachedKey === null) {
    return {
      reachable: false,
      path: [],
      pathLength: 0,
      maxObservedStep: 0,
      maxObservedSlopeDeg: 0,
      abutmentErrors,
      blockedReason: explored >= maxNodes ? 'SEARCH_LIMIT_EXCEEDED' : 'NO_WALKABLE_PATH',
      exploredNodes: explored,
    };
  }

  // Reconstruct 3D path & exact telemetry
  const rev = [];
  let k = reachedKey;
  while (k !== undefined) {
    const cellIdx = Math.floor(k / layerCount);
    const gz = Math.floor(cellIdx / cols);
    const gx = cellIdx - gz * cols;
    const [wx, wz] = toWorldXZ(gx, gz);
    rev.push([wx, elevMap.get(k) ?? 0, wz]);
    k = cameFrom.get(k);
  }
  rev.reverse();

  let pathLength = 0;
  let maxObservedStep = 0;
  let maxObservedSlopeDeg = 0;
  for (let i = 1; i < rev.length; i++) {
    const a = rev[i - 1], b = rev[i];
    const horiz = Math.hypot(b[0] - a[0], b[2] - a[2]);
    const dy = Math.abs(b[1] - a[1]);
    pathLength += Math.hypot(horiz, dy);
    if (dy > maxObservedStep) maxObservedStep = dy;
    if (horiz > 1e-6) {
      const deg = (Math.atan2(dy, horiz) * 180) / Math.PI;
      if (deg > maxObservedSlopeDeg) maxObservedSlopeDeg = deg;
    }
  }

  return {
    reachable: true,
    path: rev,
    pathLength,
    maxObservedStep,
    maxObservedSlopeDeg,
    abutmentErrors,
    blockedReason: null,
    exploredNodes: explored,
  };
}
