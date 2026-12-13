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

// Extract YXZ Euler angles matching mat4.fromTRS (R = Ry * Rx * Rz)
function mat4ToEulerYXZ(m) {
  const rx = Math.asin(clamp(-m[9], -1, 1));
  let ry, rz;
  if (Math.abs(m[9]) < 0.999999) {
    ry = Math.atan2(m[8], m[10]);
    rz = Math.atan2(m[1], m[5]);
  } else {
    ry = Math.atan2(-m[2], m[0]);
    rz = 0;
  }
  return [rx, ry, rz];
}

// Build rotation matrix aligning local +Y to unit normal `n`, preserving yaw around local +Y: R = R_align(Y->n) * R_y(yaw)
function alignUpWithYawToEuler(nIn, yaw) {
  const n = norm3(nIn);
  const cosA = clamp(n[1], -1, 1);
  // Minimal rotation matrix R_align sending (0,1,0) -> (nx,ny,nz)
  let r00, r01, r02, r10, r11, r12, r20, r21, r22;
  if (cosA > 0.9999999) {
    r00 = 1; r01 = 0; r02 = 0;
    r10 = 0; r11 = 1; r12 = 0;
    r20 = 0; r21 = 0; r22 = 1;
  } else if (cosA < -0.9999999) {
    // 180 deg flip around X
    r00 = 1; r01 = 0; r02 = 0;
    r10 = 0; r11 = -1; r12 = 0;
    r20 = 0; r21 = 0; r22 = -1;
  } else {
    // Axis = (0,1,0) x n = (nz, 0, -nx), sinA = hypot(nx, nz)
    const sinA = Math.hypot(n[0], n[2]);
    const kx = n[2] / sinA, kz = -n[0] / sinA;
    const omc = 1 - cosA;
    r00 = cosA + kx * kx * omc;
    r01 = -kz * sinA; // = nx
    r02 = kx * kz * omc;
    r10 = kz * sinA;  // = -nx
    r11 = cosA;       // = ny
    r12 = -kx * sinA; // = -nz
    r20 = kz * kx * omc;
    r21 = kx * sinA;  // = nz
    r22 = cosA + kz * kz * omc;
  }
  // Multiply R_align * R_y(yaw) (column-major):
  // Ry cols: [cy, 0, -sy], [0, 1, 0], [sy, 0, cy]
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const m = new Float64Array(16);
  // Col 0 = R_align * [cy, 0, -sy]
  m[0] = r00 * cy - r02 * sy;
  m[1] = r10 * cy - r12 * sy;
  m[2] = r20 * cy - r22 * sy;
  // Col 1 = R_align * [0, 1, 0] = n
  m[4] = r01;
  m[5] = r11;
  m[6] = r21;
  // Col 2 = R_align * [sy, 0, cy]
  m[8] = r00 * sy + r02 * cy;
  m[9] = r10 * sy + r12 * cy;
  m[10] = r20 * sy + r22 * cy;
  m[15] = 1;
  return mat4ToEulerYXZ(m);
}

// Multiply upper-left 3x3 of two column-major mat4s
function mulRot3(a, b) {
  const m = new Float64Array(16);
  for (let col = 0; col < 3; col++) {
    const bo = col * 4;
    const bx = b[bo], by = b[bo + 1], bz = b[bo + 2];
    m[bo]     = a[0] * bx + a[4] * by + a[8]  * bz;
    m[bo + 1] = a[1] * bx + a[5] * by + a[9]  * bz;
    m[bo + 2] = a[2] * bx + a[6] * by + a[10] * bz;
  }
  m[15] = 1;
  return m;
}

// Exact vertical raycast onto top surface of an OBB at world (x, z); returns null if (x, z) misses OBB footprint
function obbTopYAt(obb, x, z, marginAxis0 = 0, marginAxis2 = 0) {
  let yMin = -Infinity;
  let yMax = Infinity;
  const dx = x - obb.center[0];
  const cy = obb.center[1];
  const dz = z - obb.center[2];
  for (let i = 0; i < 3; i++) {
    const ax = obb.axes[i];
    let h = obb.halfExtents[i];
    if (i === 0 && marginAxis0 > 0) h = Math.max(0, h - marginAxis0);
    if (i === 2 && marginAxis2 > 0) h = Math.max(0, h - marginAxis2);
    const b = dx * ax[0] - cy * ax[1] + dz * ax[2];
    const a = ax[1];
    if (Math.abs(a) > 1e-9) {
      let lo = (-h - b) / a;
      let hi = (h - b) / a;
      if (lo > hi) { const t = lo; lo = hi; hi = t; }
      if (lo > yMin) yMin = lo;
      if (hi < yMax) yMax = hi;
      if (yMin > yMax + 1e-9) return null;
    } else if (Math.abs(b) > h + 1e-9) {
      return null;
    }
  }
  return Number.isFinite(yMax) ? yMax : null;
}

// Closest point on OBB to world point p
function closestPointOnObb(obb, p) {
  const dx = p[0] - obb.center[0];
  const dy = p[1] - obb.center[1];
  const dz = p[2] - obb.center[2];
  let qx = obb.center[0], qy = obb.center[1], qz = obb.center[2];
  for (let i = 0; i < 3; i++) {
    const ax = obb.axes[i];
    const h = obb.halfExtents[i];
    const t = clamp(dx * ax[0] + dy * ax[1] + dz * ax[2], -h, h);
    qx += t * ax[0];
    qy += t * ax[1];
    qz += t * ax[2];
  }
  return [qx, qy, qz];
}

// Exact Euclidean distance & separation direction between two OBBs (CONS-10)
function computeObbDistance(obbA, obbB) {
  const sat = testObbOverlap(obbA, obbB, 1e-7);
  if (sat.overlaps) {
    return {
      overlapping: true,
      distance: -sat.penetrationDepth,
      penetrationDepth: sat.penetrationDepth,
      direction: sat.axis, // pushes B away from A
    };
  }
  // Alternating projections between two convex sets (converges rapidly to exact closest points)
  let pA = [...obbA.center];
  let pB = closestPointOnObb(obbB, pA);
  for (let it = 0; it < 64; it++) {
    const nextA = closestPointOnObb(obbA, pB);
    const nextB = closestPointOnObb(obbB, nextA);
    const mv = Math.hypot(nextA[0] - pA[0], nextA[1] - pA[1], nextA[2] - pA[2]) +
               Math.hypot(nextB[0] - pB[0], nextB[1] - pB[1], nextB[2] - pB[2]);
    pA = nextA;
    pB = nextB;
    if (mv < 1e-10) break;
  }
  const dx = pB[0] - pA[0], dy = pB[1] - pA[1], dz = pB[2] - pA[2];
  const dist = Math.hypot(dx, dy, dz);
  const dir = dist > 1e-10 ? [dx / dist, dy / dist, dz / dist] : norm3(vec3.sub(obbB.center, obbA.center));
  return { overlapping: false, distance: dist, penetrationDepth: 0, direction: dir, pA, pB };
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
  if (!obbA?.center || !obbB?.center ||
      !Number.isFinite(obbA.center[0]) || !Number.isFinite(obbA.center[1]) || !Number.isFinite(obbA.center[2]) ||
      !Number.isFinite(obbB.center[0]) || !Number.isFinite(obbB.center[1]) || !Number.isFinite(obbB.center[2])) {
    return { overlaps: false, penetrationDepth: 0, penetrationVector: [0, 0, 0], axis: [0, 0, 0] };
  }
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
    if (!Number.isFinite(overlap) || overlap <= tolerance) {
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
    if (ref.length >= 3) return { ok: true, pos: [ref[0], ref[1], ref[2]], nodeId: null };
    if (ref.length === 2) {
      const y = typeof env.sampleHeight === 'function' ? env.sampleHeight(ref[0], ref[1]) : 0;
      return { ok: true, pos: [ref[0], y, ref[1]], nodeId: null };
    }
    return { ok: false, pos: [0, 0, 0], reason: `Invalid coordinate anchor ${JSON.stringify(ref)}` };
  }
  if (ref && typeof ref === 'object') {
    if (ref.node !== undefined) {
      const target = nodeMap.get(ref.node);
      if (!target) {
        return { ok: false, pos: [0, 0, 0], reason: `Unknown anchor node "${ref.node}"` };
      }
      if (ref.socket !== undefined) {
        if (!target.worldSockets[ref.socket]) {
          return { ok: false, pos: [...target.pos], nodeId: ref.node, reason: `Unknown socket "${ref.socket}" on node "${ref.node}"` };
        }
        return { ok: true, pos: [...target.worldSockets[ref.socket].pos], nodeId: ref.node };
      }
      return { ok: true, pos: [...target.pos], nodeId: ref.node };
    }
    if (typeof ref.x === 'number' && typeof ref.z === 'number') {
      const y = typeof ref.y === 'number'
        ? ref.y
        : (typeof env.sampleHeight === 'function' ? env.sampleHeight(ref.x, ref.z) : 0);
      return { ok: true, pos: [ref.x, y, ref.z], nodeId: null };
    }
    return { ok: false, pos: [0, 0, 0], reason: `Invalid anchor object ${JSON.stringify(ref)}` };
  }
  if (typeof ref === 'string') {
    if (ref.includes('.')) {
      const lastDot = ref.lastIndexOf('.');
      const nid = ref.slice(0, lastDot);
      const sname = ref.slice(lastDot + 1);
      const n = nodeMap.get(nid);
      if (!n) return { ok: false, pos: [0, 0, 0], reason: `Unknown anchor node "${nid}" in "${ref}"` };
      if (!n.worldSockets[sname]) return { ok: false, pos: [...n.pos], nodeId: nid, reason: `Unknown socket "${sname}" on node "${nid}"` };
      return { ok: true, pos: [...n.worldSockets[sname].pos], nodeId: nid };
    }
    if (nodeMap.has(ref)) return { ok: true, pos: [...nodeMap.get(ref).pos], nodeId: ref };
    return { ok: false, pos: [0, 0, 0], reason: `Unknown anchor node "${ref}"` };
  }
  return { ok: false, pos: [0, 0, 0], reason: `Missing or invalid anchor ${JSON.stringify(ref)}` };
}

function extractAnchorNodeId(ref) {
  if (!ref) return null;
  if (typeof ref === 'string') {
    return ref.includes('.') ? ref.slice(0, ref.lastIndexOf('.')) : ref;
  }
  if (typeof ref === 'object' && typeof ref.node === 'string') {
    return ref.node;
  }
  return null;
}

const VALID_CONSTRAINT_KINDS = new Set([
  'on', 'against', 'span', 'ground', 'facing', 'align',
  'clearance', 'avoid', 'coaxial', 'tangent', 'gearRatio', 'revolute',
]);
const VALID_SIDES = new Set(['+x', '-x', '+y', '-y', '+z', '-z']);
const VALID_AXES = new Set(['x', 'y', 'z']);

function topoSortConstraints(constraints) {
  // Stable topological ordering based on target/from/to -> subject dependencies (CONS-9 + CONS-2 cycle detection)
  const n = constraints.length;
  const producedBy = new Map();
  for (let i = 0; i < n; i++) {
    const subj = constraints[i]?.subject;
    if (subj) {
      if (!producedBy.has(subj)) producedBy.set(subj, []);
      producedBy.get(subj).push(i);
    }
  }

  const adj = Array.from({ length: n }, () => []);
  const indeg = new Int32Array(n);
  const selfCyclicIndices = new Set();

  const addDep = (depNodeId, consumerIdx) => {
    if (!depNodeId || typeof depNodeId !== 'string') return;
    if (depNodeId === constraints[consumerIdx]?.subject) {
      selfCyclicIndices.add(consumerIdx);
      return;
    }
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
    if (!c) continue;
    addDep(extractAnchorNodeId(c.target), i);
    addDep(extractAnchorNodeId(c.from), i);
    addDep(extractAnchorNodeId(c.to), i);
  }

  const queue = [];
  for (let i = 0; i < n; i++) {
    if (indeg[i] === 0) queue.push(i);
  }
  const order = [];
  const emitted = new Uint8Array(n);
  while (queue.length > 0) {
    const u = queue.shift();
    emitted[u] = 1;
    order.push(constraints[u]);
    for (const v of adj[u]) {
      if (--indeg[v] === 0) queue.push(v);
    }
  }
  const cyclicConstraints = [];
  for (const idx of selfCyclicIndices) {
    cyclicConstraints.push(constraints[idx]);
  }
  if (order.length < n) {
    for (let i = 0; i < n; i++) {
      if (!emitted[i]) {
        order.push(constraints[i]);
        if (!selfCyclicIndices.has(i)) cyclicConstraints.push(constraints[i]);
      }
    }
  }
  return { order, cyclicConstraints };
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

  const conflicts = [];
  const diagnostics = [];

  for (const rawNode of nodeArray) {
    const id = rawNode.id;
    if (nodeMap.has(id)) {
      conflicts.push({
        code: 'DUPLICATE_NODE_ID',
        severity: 'error',
        nodeId: id,
        message: `Duplicate node id "${id}" passed to solveConstraints`,
      });
    }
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

  const { order: ordered, cyclicConstraints } = topoSortConstraints(constraints || []);
  const contactPairs = new Set();
  const gearTangentPairs = [];
  const validConstraints = [];

  for (const cc of cyclicConstraints) {
    conflicts.push({
      code: 'CONSTRAINT_CYCLE',
      severity: 'error',
      subject: cc.subject,
      target: cc.target ?? cc.from ?? cc.to ?? null,
      kind: cc.kind,
      message: `Circular or self-referential ${cc.kind} constraint on "${cc.subject}"`,
    });
  }

  // Upfront schema & reference validation (CONS-1)
  for (const c of ordered) {
    if (!c || typeof c !== 'object' || !VALID_CONSTRAINT_KINDS.has(c.kind)) {
      conflicts.push({
        code: 'UNKNOWN_KIND',
        severity: 'error',
        subject: c?.subject ?? null,
        kind: c?.kind ?? null,
        message: `Unknown constraint kind "${c?.kind}". Valid kinds: ${[...VALID_CONSTRAINT_KINDS].join(', ')}`,
      });
      continue;
    }
    if (!nodeMap.has(c.subject)) {
      conflicts.push({
        code: 'UNKNOWN_REFERENCE',
        severity: 'error',
        subject: c.subject,
        kind: c.kind,
        message: `Constraint ${c.kind} references unknown subject node "${c.subject}"`,
      });
      continue;
    }
    const needsNodeTarget = c.kind === 'on' || c.kind === 'against' || c.kind === 'align' ||
      c.kind === 'coaxial' || c.kind === 'tangent' || c.kind === 'gearRatio' ||
      c.kind === 'clearance' || c.kind === 'avoid';
    if (needsNodeTarget && !nodeMap.has(c.target)) {
      conflicts.push({
        code: 'UNKNOWN_REFERENCE',
        severity: 'error',
        subject: c.subject,
        target: c.target,
        kind: c.kind,
        message: `Constraint ${c.kind} on "${c.subject}" references unknown target node "${c.target}"`,
      });
      continue;
    }
    if (c.kind === 'revolute' && c.target !== undefined && c.target !== null && !nodeMap.has(c.target)) {
      conflicts.push({
        code: 'UNKNOWN_REFERENCE',
        severity: 'error',
        subject: c.subject,
        target: c.target,
        kind: c.kind,
        message: `Constraint revolute on "${c.subject}" references unknown target node "${c.target}"`,
      });
      continue;
    }
    if (c.kind === 'against') {
      const side = (c.side ?? '+x').toLowerCase();
      if (!VALID_SIDES.has(side)) {
        conflicts.push({
          code: 'INVALID_OPTION',
          severity: 'error',
          subject: c.subject,
          target: c.target,
          kind: 'against',
          side: c.side,
          message: `Invalid against side "${c.side}". Valid sides: +x, -x, +y, -y, +z, -z`,
        });
        continue;
      }
    }
    if (c.kind === 'align' && c.axes !== undefined) {
      const badAxis = (Array.isArray(c.axes) ? c.axes : []).find((a) => !VALID_AXES.has(a));
      if (!Array.isArray(c.axes) || badAxis !== undefined) {
        conflicts.push({
          code: 'INVALID_OPTION',
          severity: 'error',
          subject: c.subject,
          target: c.target,
          kind: 'align',
          axes: c.axes,
          message: `Invalid align axis "${badAxis ?? c.axes}". Valid lowercase axes: x, y, z`,
        });
        continue;
      }
    }
    if ((c.kind === 'coaxial' || c.kind === 'tangent' || c.kind === 'gearRatio' || c.kind === 'revolute') &&
        c.axis !== undefined && !VALID_AXES.has(c.axis)) {
      conflicts.push({
        code: 'INVALID_OPTION',
        severity: 'error',
        subject: c.subject,
        kind: c.kind,
        axis: c.axis,
        message: `Invalid ${c.kind} axis "${c.axis}". Valid axes: x, y, z`,
      });
      continue;
    }
    validConstraints.push(c);
  }

  const pairKey = (a, b) => (a < b ? `${a}|${b}` : `${b}|${a}`);
  const reportedRefErrors = new Set();
  const reportRefErrorOnce = (key, conflict) => {
    if (reportedRefErrors.has(key)) return;
    reportedRefErrors.add(key);
    conflicts.push(conflict);
  };

  // Run 2 relaxation passes for coupled constraints (e.g. facing + ground or gear trains)
  const passes = validConstraints.length > 0 ? 2 : 0;
  for (let pass = 0; pass < passes; pass++) {
    const isFinalPass = pass === passes - 1;

    for (let cIdx = 0; cIdx < validConstraints.length; cIdx++) {
      const c = validConstraints[cIdx];
      const subj = nodeMap.get(c.subject);
      if (!subj) continue;
      const locked = worldLockedNodes.has(subj.id);

      switch (c.kind) {
        case 'ground': {
          if (!locked) {
            const h = typeof env.sampleHeight === 'function' ? env.sampleHeight(subj.pos[0], subj.pos[2]) : 0;
            const sink = c.sink ?? 0;
            if (c.alignToNormal && typeof env.sampleNormal === 'function') {
              const n = env.sampleNormal(subj.pos[0], subj.pos[2]);
              // Preserve the node's initial yaw when aligning +Y to the surface normal (CONS-6)
              const baseYaw = subj._groundBaseYaw ?? (subj._groundBaseYaw = subj.rot[1]);
              subj.rot = alignUpWithYawToEuler(n, baseYaw);
              updateNodeDerived(subj);
            }
            const bottomOffset = subj.worldBounds.min[1] - subj.pos[1];
            subj.pos[1] = h - bottomOffset - sink;
            updateNodeDerived(subj);
          }
          break;
        }

        case 'on': {
          const tgt = nodeMap.get(c.target);
          if (!tgt) break;
          contactPairs.add(pairKey(subj.id, tgt.id));
          if (c.socket && !tgt.worldSockets[c.socket]) {
            if (isFinalPass) {
              reportRefErrorOnce(`on_sock:${cIdx}`, {
                code: 'UNKNOWN_REFERENCE',
                severity: 'error',
                subject: subj.id,
                target: `${tgt.id}.${c.socket}`,
                kind: 'on',
                message: `Constraint on("${subj.id}", "${tgt.id}") references unknown socket "${c.socket}"`,
              });
            }
            break;
          }
          if (locked) break;

          const off = c.offset ?? [0, 0, 0];
          if (c.alignYaw) {
            subj.rot[1] = tgt.rot[1];
            updateNodeDerived(subj);
          }
          const bottomOffset = subj.worldBounds.min[1] - subj.pos[1];
          if (c.socket && tgt.worldSockets[c.socket]) {
            const sock = tgt.worldSockets[c.socket];
            subj.pos = [sock.pos[0] + off[0], sock.pos[1] - bottomOffset + off[1], sock.pos[2] + off[2]];
          } else if (c.uv) {
            const [u, v] = c.uv;
            const lx = tgt.localBounds.min[0] + u * tgt.localBounds.size[0];
            const lz = tgt.localBounds.min[2] + v * tgt.localBounds.size[2];
            const ly = tgt.localBounds.max[1];
            const wp = mat4.transformPoint(tgt.matrix, [lx, ly, lz]);
            subj.pos = [wp[0] + off[0], wp[1] - bottomOffset + off[1], wp[2] + off[2]];
          } else {
            const px = tgt.worldBounds.center[0] + off[0];
            const pz = tgt.worldBounds.center[2] + off[2];
            // Cast onto target's exact OBB top surface so tilted ramps place subjects on the slope (CONS-3)
            const obbTop = obbTopYAt(tgt.obb, px, pz);
            const surfaceY = obbTop !== null ? obbTop : tgt.worldBounds.max[1];
            subj.pos = [px, surfaceY - bottomOffset + off[1], pz];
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
          // Use rotated subject worldBounds offsets instead of unrotated localBounds (CONS-3)
          const minOff = [
            subj.worldBounds.min[0] - subj.pos[0],
            subj.worldBounds.min[1] - subj.pos[1],
            subj.worldBounds.min[2] - subj.pos[2],
          ];
          const maxOff = [
            subj.worldBounds.max[0] - subj.pos[0],
            subj.worldBounds.max[1] - subj.pos[1],
            subj.worldBounds.max[2] - subj.pos[2],
          ];

          if (side === '+x') {
            subj.pos[0] = tb.max[0] - minOff[0] + gap + off[0];
            subj.pos[1] = tb.center[1] + off[1];
            subj.pos[2] = tb.center[2] + off[2];
          } else if (side === '-x') {
            subj.pos[0] = tb.min[0] - maxOff[0] - gap + off[0];
            subj.pos[1] = tb.center[1] + off[1];
            subj.pos[2] = tb.center[2] + off[2];
          } else if (side === '+z') {
            subj.pos[0] = tb.center[0] + off[0];
            subj.pos[1] = tb.center[1] + off[1];
            subj.pos[2] = tb.max[2] - minOff[2] + gap + off[2];
          } else if (side === '-z') {
            subj.pos[0] = tb.center[0] + off[0];
            subj.pos[1] = tb.center[1] + off[1];
            subj.pos[2] = tb.min[2] - maxOff[2] - gap + off[2];
          } else if (side === '+y') {
            subj.pos[0] = tb.center[0] + off[0];
            subj.pos[1] = tb.max[1] - minOff[1] + gap + off[1];
            subj.pos[2] = tb.center[2] + off[2];
          } else if (side === '-y') {
            subj.pos[0] = tb.center[0] + off[0];
            subj.pos[1] = tb.min[1] - maxOff[1] - gap + off[1];
            subj.pos[2] = tb.center[2] + off[2];
          }
          updateNodeDerived(subj);
          break;
        }

        case 'span': {
          const rFrom = resolveAnchorPoint(c.from, nodeMap, env);
          const rTo = resolveAnchorPoint(c.to, nodeMap, env);
          if (!rFrom.ok || !rTo.ok) {
            if (isFinalPass) {
              reportRefErrorOnce(`span_ref:${cIdx}`, {
                code: 'UNKNOWN_REFERENCE',
                severity: 'error',
                subject: subj.id,
                kind: 'span',
                message: `Constraint span on "${subj.id}": ${!rFrom.ok ? rFrom.reason : rTo.reason}`,
              });
            }
            break;
          }
          const pFrom = rFrom.pos;
          const pTo = rTo.pos;
          if (rFrom.nodeId) contactPairs.add(pairKey(subj.id, rFrom.nodeId));
          if (rTo.nodeId) contactPairs.add(pairKey(subj.id, rTo.nodeId));
          if (locked) break;

          const dx = pTo[0] - pFrom[0];
          const dy = pTo[1] - pFrom[1];
          const dz = pTo[2] - pFrom[2];
          const horizLen = Math.hypot(dx, dz) || 1;
          const spanLen = Math.hypot(dx, dy, dz) || 1;
          const deckLen = c.slopePitch ? spanLen : horizLen;

          const yaw = Math.atan2(dx, dz);
          const pitch = c.slopePitch ? -Math.atan2(dy, horizLen) : 0;
          const forward = c.slopePitch
            ? [dx / spanLen, dy / spanLen, dz / spanLen]
            : [dx / horizLen, 0, dz / horizLen];
          const right = [Math.cos(yaw), 0, -Math.sin(yaw)];
          const rotMat = mat4.fromTRS([0, 0, 0], [pitch, yaw, 0], [1, 1, 1]);
          // Deck normal in world space (exact for both horizontal and pitched spans, CONS-5)
          const up = [rotMat[4], rotMat[5], rotMat[6]];

          const width = c.width ?? subj.params?.width ?? subj.localBounds.size[0];
          const thickness = c.deckThickness ?? subj.params?.thickness ?? subj.localBounds.size[1];
          const lateralShift = c.lateralShift ?? subj.params?.lateralShift ?? 0;
          const elevOffset = c.elevationOffset ?? 0;

          // Update local bounds to exact span dimensions (centered at origin, deck top at +thickness/2)
          subj.localBounds = {
            min: [-width * 0.5, -thickness * 0.5, -deckLen * 0.5],
            max: [width * 0.5, thickness * 0.5, deckLen * 0.5],
            size: [width, thickness, deckLen],
            center: [0, 0, 0],
            radius: Math.hypot(width, thickness, deckLen) * 0.5,
          };

          const mid = [
            (pFrom[0] + pTo[0]) * 0.5,
            (pFrom[1] + pTo[1]) * 0.5,
            (pFrom[2] + pTo[2]) * 0.5,
          ];
          // Offset along deck's own surface normal so top abutment sockets hit pFrom & pTo EXACTLY (CONS-5)
          subj.pos = [
            mid[0] - up[0] * (thickness * 0.5) + right[0] * lateralShift,
            mid[1] - up[1] * (thickness * 0.5) + elevOffset,
            mid[2] - up[2] * (thickness * 0.5) + right[2] * lateralShift,
          ];
          subj.rot = [pitch, yaw, 0];
          subj.scale = [1, 1, 1];

          // Auto-register semantic deck & railing sockets on the span
          subj.sockets = {
            ...subj.sockets,
            deck_center: { pos: [0, thickness * 0.5, 0], normal: [0, 1, 0] },
            start_abutment: { pos: [0, thickness * 0.5, -deckLen * 0.5], normal: [0, 1, 0] },
            end_abutment: { pos: [0, thickness * 0.5, deckLen * 0.5], normal: [0, 1, 0] },
            rail_left: { pos: [-width * 0.5, thickness * 0.5, 0], normal: [-1, 0, 0] },
            rail_right: { pos: [width * 0.5, thickness * 0.5, 0], normal: [1, 0, 0] },
            rail_west: { pos: [-width * 0.5, thickness * 0.5, 0], normal: [-1, 0, 0] },
            rail_east: { pos: [width * 0.5, thickness * 0.5, 0], normal: [1, 0, 0] },
          };

          const deckTopCenter = [
            subj.pos[0] + up[0] * (thickness * 0.5),
            subj.pos[1] + up[1] * (thickness * 0.5),
            subj.pos[2] + up[2] * (thickness * 0.5),
          ];
          const abutmentDeltaY = Math.abs(pTo[1] - pFrom[1]);
          subj.spanFrame = {
            from: pFrom,
            to: pTo,
            length: deckLen,
            horizLength: horizLen,
            spanLength3D: spanLen,
            width,
            thickness,
            lateralShift,
            yaw,
            pitch,
            forward,
            right,
            up,
            deckTopCenter,
            abutmentDeltaY,
          };
          updateNodeDerived(subj);
          if (isFinalPass && !c.slopePitch && abutmentDeltaY > 1e-3) {
            diagnostics.push({
              kind: 'span_abutment_delta_y',
              subject: subj.id,
              abutmentDeltaY,
              message: `Horizontal span "${subj.id}" connects anchors differing in height by ${abutmentDeltaY.toFixed(3)}m (set slopePitch: true for a pitched ramp)`,
            });
          }
          break;
        }

        case 'facing': {
          const rTgt = resolveAnchorPoint(c.target, nodeMap, env);
          if (!rTgt.ok) {
            if (isFinalPass) {
              reportRefErrorOnce(`facing_ref:${cIdx}`, {
                code: 'UNKNOWN_REFERENCE',
                severity: 'error',
                subject: subj.id,
                target: c.target,
                kind: 'facing',
                message: `Constraint facing on "${subj.id}": ${rTgt.reason}`,
              });
            }
            break;
          }
          if (locked) break;
          const targetPos = rTgt.pos;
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
          if (!tgt) break;
          contactPairs.add(pairKey(subj.id, tgt.id));
          if (locked) break;
          const axis = c.axis ?? subj.gear?.axis ?? tgt.gear?.axis ?? 'y';
          const aIdx = axis === 'x' ? 0 : axis === 'z' ? 2 : 1;
          // Transform target's local axis into world space so coaxial works on rotated axles (CONS-10)
          const rTgt = mat4.fromTRS([0, 0, 0], tgt.rot, [1, 1, 1]);
          const worldAxis = norm3([rTgt[aIdx * 4], rTgt[aIdx * 4 + 1], rTgt[aIdx * 4 + 2]]);
          const axialCoord = c.axialOffset !== undefined
            ? c.axialOffset
            : vec3.dot(vec3.sub(subj.pos, tgt.pos), worldAxis);
          subj.pos = [
            tgt.pos[0] + worldAxis[0] * axialCoord,
            tgt.pos[1] + worldAxis[1] * axialCoord,
            tgt.pos[2] + worldAxis[2] * axialCoord,
          ];
          const tgtHasRot = Math.abs(tgt.rot[0]) > 1e-7 || Math.abs(tgt.rot[1]) > 1e-7 || Math.abs(tgt.rot[2]) > 1e-7;
          if (c.lockRotation) {
            const spinRot = [0, 0, 0];
            spinRot[aIdx] = c.phase ?? 0;
            const rCombined = mulRot3(rTgt, mat4.fromTRS([0, 0, 0], spinRot, [1, 1, 1]));
            subj.rot = mat4ToEulerYXZ(rCombined);
          } else if (tgtHasRot) {
            // Align subject frame to target axis orientation while preserving subject spin
            const spinRot = [0, 0, 0];
            const prevSpin = subj._coaxialSpin ?? (subj._coaxialSpin = subj.rot[aIdx]);
            spinRot[aIdx] = prevSpin;
            const rCombined = mulRot3(rTgt, mat4.fromTRS([0, 0, 0], spinRot, [1, 1, 1]));
            subj.rot = mat4ToEulerYXZ(rCombined);
          }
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

          let phase = c.phase;
          if (phase === undefined) {
            if (subj.kinematics?.drivenBy === tgt.id && subj.kinematics.phaseOffset !== undefined) {
              phase = subj.kinematics.phaseOffset;
            } else if (gA && gB) {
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
          if (tgt && c.socket && !tgt.worldSockets[c.socket]) {
            if (isFinalPass) {
              reportRefErrorOnce(`rev_sock:${cIdx}`, {
                code: 'UNKNOWN_REFERENCE',
                severity: 'error',
                subject: subj.id,
                target: `${tgt.id}.${c.socket}`,
                kind: 'revolute',
                message: `Constraint revolute on "${subj.id}" references unknown socket "${c.socket}" on "${tgt.id}"`,
              });
            }
            break;
          }
          if (tgt) contactPairs.add(pairKey(subj.id, tgt.id));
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

          // Compose hinge rotation inside target's rotated frame when target is present (CONS-10)
          const hingeRot = [0, 0, 0];
          hingeRot[aIdx] = angle;
          let rotMat;
          if (tgt) {
            const rTgt = mat4.fromTRS([0, 0, 0], tgt.rot, [1, 1, 1]);
            const rLocal = mat4.fromTRS([0, 0, 0], hingeRot, [1, 1, 1]);
            rotMat = mulRot3(rTgt, rLocal);
            subj.rot = mat4ToEulerYXZ(rotMat);
          } else {
            subj.rot[aIdx] = angle;
            rotMat = mat4.fromTRS([0, 0, 0], subj.rot, [1, 1, 1]);
          }

          const arm = c.armOffset ?? [0, 0, 0];
          const rArm = mat4.transformPoint(rotMat, arm);
          subj.pos = [pivot[0] + rArm[0], pivot[1] + rArm[1], pivot[2] + rArm[2]];
          updateNodeDerived(subj);
          break;
        }

        case 'clearance':
        case 'avoid': {
          if (!isFinalPass) break;
          const tgt = nodeMap.get(c.target);
          if (!tgt) break;
          const req = c.minDistance ?? c.margin ?? c.radius ?? 0.5;
          // Use exact Euclidean OBB-to-OBB distance (CONS-10)
          const distRes = computeObbDistance(tgt.obb, subj.obb);
          const gap = distRes.distance;
          if (gap < req - 1e-5) {
            const pen = req - gap;
            const pushVec = vec3.scale(distRes.direction, pen);
            if (c.mode === 'resolve' && !locked) {
              subj.pos = vec3.add(subj.pos, pushVec);
              updateNodeDerived(subj);
            } else {
              conflicts.push({
                code: c.kind === 'avoid' ? 'AVOID_VIOLATION' : 'CLEARANCE_VIOLATION',
                severity: 'error',
                subject: subj.id,
                target: tgt.id,
                requiredClearance: req,
                actualDistance: Math.max(0, gap),
                penetrationDepth: pen,
                penetrationVector: pushVec,
                message: `Node "${subj.id}" violates ${c.kind} margin (${req.toFixed(3)}m) against "${tgt.id}" by ${pen.toFixed(3)}m`,
              });
            }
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
      const bottomOffset = node.worldBounds.min[1] - node.pos[1];
      node.pos = [sock.pos[0] + off[0], sock.pos[1] - bottomOffset + off[1], sock.pos[2] + off[2]];
      contactPairs.add(pairKey(node.id, host.id));
      updateNodeDerived(node);
    }
  }

  // ============================================================================
  // 4b. POST-SOLVE CONSTRAINT VERIFICATION (CONS-2: report UNSATISFIED conflicts)
  // ============================================================================
  const satTol = 2e-3;
  for (const c of validConstraints) {
    const subj = nodeMap.get(c.subject);
    if (!subj) continue;
    switch (c.kind) {
      case 'ground': {
        const h = typeof env.sampleHeight === 'function' ? env.sampleHeight(subj.pos[0], subj.pos[2]) : 0;
        const sink = c.sink ?? 0;
        const err = Math.abs(subj.worldBounds.min[1] - (h - sink));
        if (err > satTol) {
          conflicts.push({
            code: 'UNSATISFIED',
            severity: 'error',
            subject: subj.id,
            kind: 'ground',
            errorMeters: err,
            message: `Constraint ground("${subj.id}") unsatisfied by ${err.toFixed(4)}m`,
          });
        }
        break;
      }
      case 'on': {
        const tgt = nodeMap.get(c.target);
        if (!tgt || (c.socket && !tgt.worldSockets[c.socket])) break;
        const off = c.offset ?? [0, 0, 0];
        let wantX, wantSurfY, wantZ;
        if (c.socket && tgt.worldSockets[c.socket]) {
          const sock = tgt.worldSockets[c.socket];
          wantX = sock.pos[0] + off[0];
          wantSurfY = sock.pos[1] + off[1];
          wantZ = sock.pos[2] + off[2];
        } else if (c.uv) {
          const [u, v] = c.uv;
          const wp = mat4.transformPoint(tgt.matrix, [
            tgt.localBounds.min[0] + u * tgt.localBounds.size[0],
            tgt.localBounds.max[1],
            tgt.localBounds.min[2] + v * tgt.localBounds.size[2],
          ]);
          wantX = wp[0] + off[0];
          wantSurfY = wp[1] + off[1];
          wantZ = wp[2] + off[2];
        } else {
          wantX = tgt.worldBounds.center[0] + off[0];
          wantZ = tgt.worldBounds.center[2] + off[2];
          const obbTop = obbTopYAt(tgt.obb, wantX, wantZ);
          wantSurfY = (obbTop !== null ? obbTop : tgt.worldBounds.max[1]) + off[1];
        }
        const err = Math.hypot(subj.pos[0] - wantX, subj.worldBounds.min[1] - wantSurfY, subj.pos[2] - wantZ);
        if (err > satTol) {
          conflicts.push({
            code: 'UNSATISFIED',
            severity: 'error',
            subject: subj.id,
            target: tgt.id,
            kind: 'on',
            errorMeters: err,
            message: `Constraint on("${subj.id}", "${tgt.id}") unsatisfied by ${err.toFixed(4)}m`,
          });
        }
        break;
      }
      case 'against': {
        const tgt = nodeMap.get(c.target);
        if (!tgt) break;
        const side = (c.side ?? '+x').toLowerCase();
        const gap = c.gap ?? 0;
        const off = c.offset ?? [0, 0, 0];
        const tb = tgt.worldBounds;
        let err = 0;
        if (side === '+x') err = Math.hypot(subj.worldBounds.min[0] - (tb.max[0] + gap + off[0]), subj.pos[1] - (tb.center[1] + off[1]), subj.pos[2] - (tb.center[2] + off[2]));
        else if (side === '-x') err = Math.hypot(subj.worldBounds.max[0] - (tb.min[0] - gap + off[0]), subj.pos[1] - (tb.center[1] + off[1]), subj.pos[2] - (tb.center[2] + off[2]));
        else if (side === '+z') err = Math.hypot(subj.pos[0] - (tb.center[0] + off[0]), subj.pos[1] - (tb.center[1] + off[1]), subj.worldBounds.min[2] - (tb.max[2] + gap + off[2]));
        else if (side === '-z') err = Math.hypot(subj.pos[0] - (tb.center[0] + off[0]), subj.pos[1] - (tb.center[1] + off[1]), subj.worldBounds.max[2] - (tb.min[2] - gap + off[2]));
        else if (side === '+y') err = Math.hypot(subj.pos[0] - (tb.center[0] + off[0]), subj.worldBounds.min[1] - (tb.max[1] + gap + off[1]), subj.pos[2] - (tb.center[2] + off[2]));
        else if (side === '-y') err = Math.hypot(subj.pos[0] - (tb.center[0] + off[0]), subj.worldBounds.max[1] - (tb.min[1] - gap + off[1]), subj.pos[2] - (tb.center[2] + off[2]));
        if (err > satTol) {
          conflicts.push({
            code: 'UNSATISFIED',
            severity: 'error',
            subject: subj.id,
            target: tgt.id,
            kind: 'against',
            errorMeters: err,
            message: `Constraint against("${subj.id}", "${tgt.id}", ${side}) unsatisfied by ${err.toFixed(4)}m`,
          });
        }
        break;
      }
      case 'avoid':
      case 'clearance': {
        if (c.mode !== 'resolve') break; // non-resolve already pushed violation during final pass
        const tgt = nodeMap.get(c.target);
        if (!tgt) break;
        const req = c.minDistance ?? c.margin ?? c.radius ?? 0.5;
        const distRes = computeObbDistance(tgt.obb, subj.obb);
        if (distRes.distance < req - satTol) {
          const err = req - distRes.distance;
          conflicts.push({
            code: 'UNSATISFIED',
            severity: 'error',
            subject: subj.id,
            target: tgt.id,
            kind: c.kind,
            requiredClearance: req,
            actualDistance: Math.max(0, distRes.distance),
            errorMeters: err,
            message: `Constraint ${c.kind}("${subj.id}", "${tgt.id}", minDistance=${req}m) could not be resolved; remaining deficit ${err.toFixed(4)}m`,
          });
        }
        break;
      }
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

    const moduleMismatch = a.gear && b.gear &&
      Math.abs(a.gear.module - b.gear.module) > Math.max(1e-6, Math.min(a.gear.module, b.gear.module) * 1e-3);

    diagnostics.push({
      kind: 'gear_mesh_check',
      gearA: a.id,
      gearB: b.id,
      pitchDistance: expectedDist,
      actualDistance: dist,
      distanceError: distErr,
      phaseError: phaseErr,
      interleaved: !moduleMismatch && phaseErr < 0.08,
    });

    if (moduleMismatch) {
      conflicts.push({
        code: 'GEAR_MODULE_MISMATCH',
        severity: 'error',
        gearA: a.id,
        gearB: b.id,
        moduleA: a.gear.module,
        moduleB: b.gear.module,
        message: `Gears "${a.id}" (module=${a.gear.module}) and "${b.id}" (module=${b.gear.module}) have incompatible modules and cannot mesh`,
      });
    } else if (dist < expectedDist - Math.max(1e-5, (rA + rB) * 0.005)) {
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
function obbVerticalBounds(obb) {
  const halfY =
    Math.abs(obb.axes[0][1]) * obb.halfExtents[0] +
    Math.abs(obb.axes[1][1]) * obb.halfExtents[1] +
    Math.abs(obb.axes[2][1]) * obb.halfExtents[2];
  return [obb.center[1] - halfY, obb.center[1] + halfY];
}

// Segment vs horizontally-expanded OBB with vertical capsule range check (CONS-8)
function segmentHitsObstacle(x0, y0, z0, x1, y1, z1, ob, radius, capsuleHeight) {
  const obb = ob.obb;
  const minFootY = Math.min(y0, y1);
  const maxFootY = Math.max(y0, y1);
  // Skip obstacles entirely above the capsule head or below the capsule feet
  if (ob.minY >= maxFootY + capsuleHeight - 1e-4 || ob.maxY <= minFootY + 1e-4) {
    return false;
  }
  // Transform segment endpoints into OBB local frame and run exact 3D slab test against expanded box
  const p0x = x0 - obb.center[0], p0y = (y0 + capsuleHeight * 0.5) - obb.center[1], p0z = z0 - obb.center[2];
  const p1x = x1 - obb.center[0], p1y = (y1 + capsuleHeight * 0.5) - obb.center[1], p1z = z1 - obb.center[2];
  let tMin = 0, tMax = 1;
  for (let i = 0; i < 3; i++) {
    const ax = obb.axes[i];
    const l0 = p0x * ax[0] + p0y * ax[1] + p0z * ax[2];
    const l1 = p1x * ax[0] + p1y * ax[1] + p1z * ax[2];
    const horizComp = Math.hypot(ax[0], ax[2]);
    const vertComp = Math.abs(ax[1]);
    const h = obb.halfExtents[i] + radius * horizComp + (capsuleHeight * 0.5) * vertComp;
    const d = l1 - l0;
    if (Math.abs(d) < 1e-12) {
      if (Math.abs(l0) > h) return false;
    } else {
      let t0 = (-h - l0) / d;
      let t1 = (h - l0) / d;
      if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
      if (t0 > tMin) tMin = t0;
      if (t1 < tMax) tMax = t1;
      if (tMin > tMax) return false;
    }
  }
  return true;
}

function normalizeWalkableBox(box, idx) {
  const id = box.id ?? `walkable_${idx}`;
  let obb;
  if (box.obb) {
    obb = box.obb;
  } else if (box.center && box.axes && box.halfExtents) {
    obb = { center: box.center, axes: box.axes, halfExtents: box.halfExtents };
  } else if (box.center && box.halfExtents) {
    const yaw = box.yaw ?? 0;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    obb = {
      center: box.center,
      axes: [[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]],
      halfExtents: box.halfExtents,
    };
  } else {
    const min = box.min, max = box.max;
    const center = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
    const halfExtents = [(max[0] - min[0]) * 0.5, (max[1] - min[1]) * 0.5, (max[2] - min[2]) * 0.5];
    obb = { center, axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], halfExtents };
  }
  const [minY, maxY] = obbVerticalBounds(obb);
  const explicitTopY = box.topY ?? null;
  return { id, obb, minY, maxY, topY: explicitTopY ?? maxY, explicitTopY };
}

function sampleWalkableBoxTopY(x, z, wb, margin = 0) {
  // Determine lateral (narrower horizontal) axis vs longitudinal axis so margin shrinks only deck width
  const h0 = wb.obb.halfExtents[0] * Math.hypot(wb.obb.axes[0][0], wb.obb.axes[0][2]);
  const h2 = wb.obb.halfExtents[2] * Math.hypot(wb.obb.axes[2][0], wb.obb.axes[2][2]);
  const m0 = h0 <= h2 ? margin : 0;
  const m2 = h2 < h0 ? margin : 0;
  const y = obbTopYAt(wb.obb, x, z, m0, m2);
  if (y === null) return null;
  // If user explicitly provided constant topY on a flat box, keep it; for tilted ramps use exact obbTopYAt(x, z)!
  const isTilted = Math.abs(wb.obb.axes[1][1]) < 0.9999;
  return (!isTilted && wb.explicitTopY !== null) ? wb.explicitTopY : y;
}

/**
 * Deterministic A* capsule-swept reachability check between startXZ and goalXZ,
 * supporting terrain heightfields, rotated/tilted walkable bridge decks & ramps,
 * water clearance, maxStepHeight, maxSlopeDeg, vertical obstacle filtering,
 * continuous segment obstacle sweeps, and exact bridge abutment step error diagnostics.
 */
export function checkReachability(startXZ, goalXZ, opts = {}) {
  const {
    sampleHeight = () => 0,
    walkableBoxes = [],
    obstacles = [],
    waterLevel = -Infinity,
    waterClearance = 0.02,
    maxStepHeight = 0.35,
    maxSlopeDeg = 42,
    gridStep = 0.5,
    capsuleRadius = 0.32,
    capsuleHeight = 1.8,
    bounds = null,
    maxNodes = 60000,
  } = opts;

  if (typeof gridStep !== 'number' || !Number.isFinite(gridStep) || gridStep <= 0) {
    throw new RangeError(`checkReachability: gridStep must be a positive finite number, got ${gridStep}`);
  }
  const sX0 = startXZ?.[0], sZ0 = startXZ?.length >= 3 ? startXZ[2] : startXZ?.[1];
  const gX0 = goalXZ?.[0], gZ0 = goalXZ?.length >= 3 ? goalXZ[2] : goalXZ?.[1];
  if (![sX0, sZ0, gX0, gZ0].every((v) => typeof v === 'number' && Number.isFinite(v))) {
    return {
      reachable: false,
      path: [],
      pathLength: 0,
      maxObservedStep: 0,
      maxObservedSlopeDeg: 0,
      abutmentErrors: [],
      blockedReason: 'INVALID_COORDINATES',
      exploredNodes: 0,
    };
  }

  const boxes = walkableBoxes.map(normalizeWalkableBox);
  const obsBoxes = obstacles.map(normalizeWalkableBox);
  const maxSlopeTan = Math.tan((maxSlopeDeg * Math.PI) / 180) + 1e-6;
  const waterMinY = Number.isFinite(waterLevel) ? (waterLevel + waterClearance) : -Infinity;

  // Measure bridge abutment step errors along the LONG horizontal axis of each walkableBox (CONS-8)
  const abutmentErrors = [];
  for (const wb of boxes) {
    const obb = wb.obb;
    // Choose the axis with largest horizontal projection as longitudinal deck axis
    const hProj = [0, 1, 2].map((i) => obb.halfExtents[i] * Math.hypot(obb.axes[i][0], obb.axes[i][2]));
    const longIdx = hProj[0] >= hProj[2] ? 0 : 2;
    const rawFwd = obb.axes[longIdx];
    const hLen = Math.hypot(rawFwd[0], rawFwd[2]) || 1;
    const fwdXZ = [rawFwd[0] / hLen, rawFwd[2] / hLen];
    const halfHorizL = obb.halfExtents[longIdx] * hLen;

    for (const endSign of [-1, 1]) {
      const deckEndX = obb.center[0] + fwdXZ[0] * (endSign * Math.max(0, halfHorizL - 0.02));
      const deckEndZ = obb.center[2] + fwdXZ[1] * (endSign * Math.max(0, halfHorizL - 0.02));
      const deckY = obbTopYAt(obb, deckEndX, deckEndZ) ?? wb.topY;

      const ex = obb.center[0] + fwdXZ[0] * (endSign * (halfHorizL + gridStep * 0.5));
      const ez = obb.center[2] + fwdXZ[1] * (endSign * (halfHorizL + gridStep * 0.5));
      const terrainY = sampleHeight(ex, ez);
      const stepError = Math.abs(deckY - terrainY);
      abutmentErrors.push({
        id: wb.id,
        end: endSign < 0 ? 'start' : 'end',
        pos: [ex, deckY, ez],
        terrainY,
        deckY,
        stepError,
        ok: stepError <= maxStepHeight && terrainY >= waterMinY,
      });
    }
  }

  // Compute search bounding box
  const pad = Math.max(12, Math.hypot(gX0 - sX0, gZ0 - sZ0) * 0.5);
  const minX = bounds ? bounds.min[0] : Math.min(sX0, gX0) - pad;
  const maxX = bounds ? bounds.max[0] : Math.max(sX0, gX0) + pad;
  const minZ = bounds ? bounds.min[2] : Math.min(sZ0, gZ0) - pad;
  const maxZ = bounds ? bounds.max[2] : Math.max(sZ0, gZ0) + pad;

  const toGrid = (x, z) => [Math.round((x - minX) / gridStep), Math.round((z - minZ) / gridStep)];
  const toWorldXZ = (gx, gz) => [minX + gx * gridStep, minZ + gz * gridStep];

  const cols = Math.max(2, Math.ceil((maxX - minX) / gridStep) + 1);
  const rows = Math.max(2, Math.ceil((maxZ - minZ) / gridStep) + 1);
  const layerCount = boxes.length + 1; // layer 0 = terrain, layer 1..N = walkableBoxes[0..N-1]
  const stateKey = (gx, gz, layer) => (gz * cols + gx) * layerCount + layer;

  const pointBlockedByObs = (x, y, z) => {
    for (const ob of obsBoxes) {
      if (ob.minY >= y + capsuleHeight - 1e-4 || ob.maxY <= y + 1e-4) continue;
      if (testObbPinClearance(ob.obb, [x, y + capsuleHeight * 0.5, z], capsuleRadius, { horizontalOnly: true }).violated) {
        return true;
      }
    }
    return false;
  };

  // Return ALL valid walkable surfaces at (x, z) (evaluating tilted ramp planes at (x, z), CONS-8)
  const sampleSurfaces = (x, z) => {
    const out = [];
    const ty = sampleHeight(x, z);
    if (Number.isFinite(ty) && ty >= waterMinY && !pointBlockedByObs(x, ty, z)) {
      out.push({ layer: 0, y: ty });
    }
    for (let bIdx = 0; bIdx < boxes.length; bIdx++) {
      const wb = boxes[bIdx];
      const minHalfHoriz = Math.min(
        wb.obb.halfExtents[0] * Math.hypot(wb.obb.axes[0][0], wb.obb.axes[0][2]),
        wb.obb.halfExtents[2] * Math.hypot(wb.obb.axes[2][0], wb.obb.axes[2][2])
      );
      const margin = Math.min(capsuleRadius * 0.45, minHalfHoriz * 0.35);
      const topY = sampleWalkableBoxTopY(x, z, wb, margin);
      if (topY !== null && topY >= waterMinY && !pointBlockedByObs(x, topY, z)) {
        out.push({ layer: bIdx + 1, y: topY });
      }
    }
    return out;
  };

  // Validate continuous transition between (x0, y0, z0, layer0) and (x1, y1, z1, layer1):
  // - Checks segment against all obstacles (prevents tunneling thin walls at large gridStep, CONS-8)
  // - Distinguishes smooth slopes (<= maxSlopeDeg) from sudden steps/cliffs (> maxStepHeight) (CONS-7)
  const canTraverse = (x0, y0, z0, layer0, x1, y1, z1, layer1, stepDist) => {
    for (const ob of obsBoxes) {
      if (segmentHitsObstacle(x0, y0, z0, x1, y1, z1, ob, capsuleRadius, capsuleHeight)) {
        return false;
      }
    }
    const dyTotal = Math.abs(y1 - y0);
    if (stepDist < 1e-6) return dyTotal <= maxStepHeight;

    if (layer0 === layer1) {
      // Same surface: sub-sample along the segment to verify smooth slope vs trench/cliff!
      const subCount = Math.max(2, Math.ceil(stepDist / Math.min(0.2, Math.max(0.05, capsuleRadius * 0.5))));
      let prevY = y0;
      const subDist = stepDist / subCount;
      for (let s = 1; s <= subCount; s++) {
        const t = s / subCount;
        const sx = x0 + (x1 - x0) * t;
        const sz = z0 + (z1 - z0) * t;
        let curY;
        if (s === subCount) {
          curY = y1;
        } else if (layer0 === 0) {
          curY = sampleHeight(sx, sz);
          if (!Number.isFinite(curY) || curY < waterMinY) return false;
        } else {
          curY = sampleWalkableBoxTopY(sx, sz, boxes[layer0 - 1], 0);
          if (curY === null || curY < waterMinY) return false;
        }
        const subDy = Math.abs(curY - prevY);
        // Allowed if within slope limit; if steeper than slope limit, only allowed if small step <= maxStepHeight
        if (subDy / subDist > maxSlopeTan && subDy > maxStepHeight) {
          return false;
        }
        prevY = curY;
      }
      // Overall segment slope check (continuous ramp <= maxSlopeDeg passes regardless of gridStep!)
      if (dyTotal / stepDist > maxSlopeTan && dyTotal > maxStepHeight) {
        return false;
      }
      // Also guard against traversing sideways/diagonally across an unwalkably steep (> maxSlopeDeg) hillside
      if (layer0 === 0) {
        const span = Math.max(0.5, gridStep);
        const half = span * 0.5;
        const mx = (x0 + x1) * 0.5, mz = (z0 + z1) * 0.5;
        const gx = Math.abs(sampleHeight(mx + half, mz) - sampleHeight(mx - half, mz));
        const gz = Math.abs(sampleHeight(mx, mz + half) - sampleHeight(mx, mz - half));
        const gMag = Math.hypot(gx, gz);
        if (gMag > maxStepHeight && gMag / span > maxSlopeTan) {
          return false;
        }
      }
      return true;
    }

    // Layer transition (e.g. terrain <-> bridge/ramp): must respect maxStepHeight AND slope limit
    return dyTotal <= maxStepHeight && (dyTotal / stepDist <= maxSlopeTan || dyTotal <= maxStepHeight);
  };

  const [sx, sz] = toGrid(sX0, sZ0);
  const [gxGoal, gzGoal] = toGrid(gX0, gZ0);

  const startSurfs = sampleSurfaces(sX0, sZ0);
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
  const goalSurfs = sampleSurfaces(gX0, gZ0);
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
    const [currWX, currWZ] = toWorldXZ(curr.gx, curr.gz);
    if (Math.abs(curr.gx - gxGoal) <= 1 && Math.abs(curr.gz - gzGoal) <= 1) {
      const [goalWX, goalWZ] = toWorldXZ(gxGoal, gzGoal);
      const distToGoal = Math.hypot(goalWX - currWX, goalWZ - currWZ);
      for (const gs of goalSurfs) {
        if (canTraverse(currWX, currY, currWZ, curr.layer, goalWX, gs.y, goalWZ, gs.layer, distToGoal)) {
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

        if (!canTraverse(currWX, currY, currWZ, curr.layer, wx, surf.y, wz, surf.layer, stepDist)) {
          continue;
        }

        const dy = Math.abs(surf.y - currY);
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
