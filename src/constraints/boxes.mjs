// Oriented box geometry shared by the solver and the reachability search.

import { clamp, mat4, vec3 } from '../core/index.mjs';

// Exact vertical raycast onto top surface of an OBB at world (x, z); returns null if (x, z) misses OBB footprint
export function obbTopYAt(obb, x, z, marginAxis0 = 0, marginAxis2 = 0) {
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

/** Outward direction of the face that makes up most of the box as seen from above. */
export function topNormal({ axes, halfExtents }) {
  const seen = axes.map((a, i) => Math.abs(a[1]) * halfExtents[(i + 1) % 3] * halfExtents[(i + 2) % 3]);
  const up = axes[seen.indexOf(Math.max(...seen))];
  return up[1] < 0 ? vec3.scale(up, -1) : up;
}

/** How deep two things may sink into each other before it counts: a millimetre, or less for something very small. */
export const overlapSlack = (a, b) => Math.min(1e-3, 0.01 * Math.min(Math.max(...a.size), Math.max(...b.size)));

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

const CORNER_SIGNS = [0, 1, 2, 3, 4, 5, 6, 7].map((b) => [b & 1 ? 1 : -1, b & 2 ? 1 : -1, b & 4 ? 1 : -1]);
const EDGES = CORNER_SIGNS.flatMap((_, b) => [1, 2, 4].filter((bit) => !(b & bit)).map((bit) => [b, b | bit]));

const obbCorners = (obb) => CORNER_SIGNS.map((s) => [0, 1, 2].map((k) => obb.center[k]
  + s[0] * obb.halfExtents[0] * obb.axes[0][k]
  + s[1] * obb.halfExtents[1] * obb.axes[1][k]
  + s[2] * obb.halfExtents[2] * obb.axes[2][k]));

// Closest points of segments p0-p1 and q0-q1
function closestOnSegments(p0, p1, q0, q1) {
  const d1 = vec3.sub(p1, p0), d2 = vec3.sub(q1, q0), r = vec3.sub(p0, q0);
  const a = vec3.dot(d1, d1), e = vec3.dot(d2, d2), b = vec3.dot(d1, d2), c = vec3.dot(d1, r), f = vec3.dot(d2, r);
  const denom = a * e - b * b;
  let s = denom > 1e-12 * a * e ? clamp((b * f - c * e) / denom, 0, 1) : 0;
  let t = e > 0 ? (b * s + f) / e : 0;
  if (t < 0 || t > 1 || !(e > 0)) {
    t = clamp(t, 0, 1);
    s = a > 0 ? clamp((b * t - c) / a, 0, 1) : 0;
  }
  return [vec3.add(p0, vec3.scale(d1, s)), vec3.add(q0, vec3.scale(d2, t))];
}

/**
 * Exact distance between two boxes, negative when they overlap, and the direction that moves B away from A.
 * The closest points of two separate convex boxes are always corner to box or edge to edge, so trying those
 * pairs is exact where an iterative projection stalls on long, nearly parallel boxes.
 */
export function obbDistance(a, b) {
  const sat = testObbOverlap(a, b, 1e-7);
  if (sat.overlaps) return { distance: -sat.penetrationDepth, direction: sat.axis };
  let best = Infinity, from = a.center, to = b.center;
  const consider = (p, q) => {
    const d = vec3.dist(p, q);
    if (d < best) { best = d; from = p; to = q; }
  };
  const ca = obbCorners(a), cb = obbCorners(b);
  for (const p of ca) consider(p, closestPointOnObb(b, p));
  for (const q of cb) consider(closestPointOnObb(a, q), q);
  // Edges cannot do better once the planes through the closest points, at right angles to the line between them, have
  // all of each box on its own side.
  const way = vec3.sub(to, from);
  const proven = best < 1e-9 || Math.min(...cb.map((q) => vec3.dot(q, way))) - Math.max(...ca.map((p) => vec3.dot(p, way))) >= best * (best - 1e-12);
  for (const [i, j] of proven ? [] : EDGES) {
    for (const [k, l] of EDGES) consider(...closestOnSegments(ca[i], ca[j], cb[k], cb[l]));
  }
  const apart = best > 1e-9 ? vec3.sub(to, from) : vec3.sub(b.center, a.center);
  const len = vec3.len(apart);
  return { distance: best, direction: len > 1e-9 ? vec3.scale(apart, 1 / len) : [0, 1, 0] };
}

/**
 * Bring box B towards box A from the far side along the unit direction `way`, until the closest points are `gap`
 * apart. Returns how far B moves (`step`), and the `normal` of the contact, scaled so that normal . way = 1: sliding B
 * at right angles to it keeps the gap. When B passes by without ever getting that close, `miss` is the closest it got
 * and `step` only brings it level with A.
 */
export function moveToGap(a, b, way, gap) {
  const reach = (box) => box.axes.reduce((sum, axis, k) => sum + Math.abs(vec3.dot(axis, way)) * box.halfExtents[k], 0);
  const level = vec3.dot(vec3.sub(a.center, b.center), way) + reach(a) + reach(b) + gap;
  let step = level, normal = way, closest = Infinity;
  // The distance along a straight line is convex, so stepping by its slope from outside never jumps past the contact.
  for (let k = 0; k < 60; k++) {
    const { distance, direction } = obbDistance(a, { ...b, center: vec3.add(b.center, vec3.scale(way, step)) });
    const slope = vec3.dot(direction, way);
    if (distance > 1e-9 && slope > 1e-6) normal = vec3.scale(direction, 1 / slope);
    if (distance <= gap + 1e-9) return { step, normal, miss: null };
    closest = Math.min(closest, distance);
    if (slope <= 1e-6) break;
    step -= (distance - gap) / slope;
  }
  return { step: level, normal: way, miss: closest };
}
