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
  const a0 = obbA.axes[0], a1 = obbA.axes[1], a2 = obbA.axes[2];
  const b0 = obbB.axes[0], b1 = obbB.axes[1], b2 = obbB.axes[2];
  const ha0 = obbA.halfExtents[0], ha1 = obbA.halfExtents[1], ha2 = obbA.halfExtents[2];
  const hb0 = obbB.halfExtents[0], hb1 = obbB.halfExtents[1], hb2 = obbB.halfExtents[2];
  const tx = obbB.center[0] - obbA.center[0];
  const ty = obbB.center[1] - obbA.center[1];
  const tz = obbB.center[2] - obbA.center[2];

  // Relative rotation matrix R[i][j] = dot(A[i], B[j]) and its absolute values
  const r00 = a0[0] * b0[0] + a0[1] * b0[1] + a0[2] * b0[2];
  const r01 = a0[0] * b1[0] + a0[1] * b1[1] + a0[2] * b1[2];
  const r02 = a0[0] * b2[0] + a0[1] * b2[1] + a0[2] * b2[2];
  const r10 = a1[0] * b0[0] + a1[1] * b0[1] + a1[2] * b0[2];
  const r11 = a1[0] * b1[0] + a1[1] * b1[1] + a1[2] * b1[2];
  const r12 = a1[0] * b2[0] + a1[1] * b2[1] + a1[2] * b2[2];
  const r20 = a2[0] * b0[0] + a2[1] * b0[1] + a2[2] * b0[2];
  const r21 = a2[0] * b1[0] + a2[1] * b1[1] + a2[2] * b1[2];
  const r22 = a2[0] * b2[0] + a2[1] * b2[1] + a2[2] * b2[2];

  const ar00 = Math.abs(r00), ar01 = Math.abs(r01), ar02 = Math.abs(r02);
  const ar10 = Math.abs(r10), ar11 = Math.abs(r11), ar12 = Math.abs(r12);
  const ar20 = Math.abs(r20), ar21 = Math.abs(r21), ar22 = Math.abs(r22);

  let minOverlap = Infinity;
  let bestX = 0, bestY = 1, bestZ = 0;

  const testAxis = (ax, ay, az, rA, rB, projT) => {
    const overlap = rA + rB - Math.abs(projT);
    if (!Number.isFinite(overlap) || overlap <= tolerance) return false;
    if (overlap < minOverlap) {
      minOverlap = overlap;
      if (projT >= 0) { bestX = ax; bestY = ay; bestZ = az; }
      else { bestX = -ax; bestY = -ay; bestZ = -az; }
    }
    return true;
  };

  // 3 face axes of A
  const ta0 = tx * a0[0] + ty * a0[1] + tz * a0[2];
  if (!testAxis(a0[0], a0[1], a0[2], ha0, ar00 * hb0 + ar01 * hb1 + ar02 * hb2, ta0)) {
    return { overlaps: false, penetrationDepth: 0, penetrationVector: [0, 0, 0], axis: [0, 0, 0] };
  }
  const ta1 = tx * a1[0] + ty * a1[1] + tz * a1[2];
  if (!testAxis(a1[0], a1[1], a1[2], ha1, ar10 * hb0 + ar11 * hb1 + ar12 * hb2, ta1)) {
    return { overlaps: false, penetrationDepth: 0, penetrationVector: [0, 0, 0], axis: [0, 0, 0] };
  }
  const ta2 = tx * a2[0] + ty * a2[1] + tz * a2[2];
  if (!testAxis(a2[0], a2[1], a2[2], ha2, ar20 * hb0 + ar21 * hb1 + ar22 * hb2, ta2)) {
    return { overlaps: false, penetrationDepth: 0, penetrationVector: [0, 0, 0], axis: [0, 0, 0] };
  }

  // 3 face axes of B
  const tb0 = tx * b0[0] + ty * b0[1] + tz * b0[2];
  if (!testAxis(b0[0], b0[1], b0[2], ar00 * ha0 + ar10 * ha1 + ar20 * ha2, hb0, tb0)) {
    return { overlaps: false, penetrationDepth: 0, penetrationVector: [0, 0, 0], axis: [0, 0, 0] };
  }
  const tb1 = tx * b1[0] + ty * b1[1] + tz * b1[2];
  if (!testAxis(b1[0], b1[1], b1[2], ar01 * ha0 + ar11 * ha1 + ar21 * ha2, hb1, tb1)) {
    return { overlaps: false, penetrationDepth: 0, penetrationVector: [0, 0, 0], axis: [0, 0, 0] };
  }
  const tb2 = tx * b2[0] + ty * b2[1] + tz * b2[2];
  if (!testAxis(b2[0], b2[1], b2[2], ar02 * ha0 + ar12 * ha1 + ar22 * ha2, hb2, tb2)) {
    return { overlaps: false, penetrationDepth: 0, penetrationVector: [0, 0, 0], axis: [0, 0, 0] };
  }

  // 9 edge cross-product axes A[i] x B[j]
  const axesA = obbA.axes, axesB = obbB.axes;
  for (let i = 0; i < 3; i++) {
    const ai = axesA[i];
    for (let j = 0; j < 3; j++) {
      const bj = axesB[j];
      const cx = ai[1] * bj[2] - ai[2] * bj[1];
      const cy = ai[2] * bj[0] - ai[0] * bj[2];
      const cz = ai[0] * bj[1] - ai[1] * bj[0];
      const lenSq = cx * cx + cy * cy + cz * cz;
      if (lenSq <= 1e-10) continue;
      const invL = 1 / Math.sqrt(lenSq);
      const ax = cx * invL, ay = cy * invL, az = cz * invL;
      const rA =
        Math.abs(ax * a0[0] + ay * a0[1] + az * a0[2]) * ha0 +
        Math.abs(ax * a1[0] + ay * a1[1] + az * a1[2]) * ha1 +
        Math.abs(ax * a2[0] + ay * a2[1] + az * a2[2]) * ha2;
      const rB =
        Math.abs(ax * b0[0] + ay * b0[1] + az * b0[2]) * hb0 +
        Math.abs(ax * b1[0] + ay * b1[1] + az * b1[2]) * hb1 +
        Math.abs(ax * b2[0] + ay * b2[1] + az * b2[2]) * hb2;
      const projT = tx * ax + ty * ay + tz * az;
      if (!testAxis(ax, ay, az, rA, rB, projT)) {
        return { overlaps: false, penetrationDepth: 0, penetrationVector: [0, 0, 0], axis: [0, 0, 0] };
      }
    }
  }

  return {
    overlaps: true,
    penetrationDepth: minOverlap,
    penetrationVector: [bestX * minOverlap, bestY * minOverlap, bestZ * minOverlap],
    axis: [bestX, bestY, bestZ],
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

// Exact brute-force fallback for degenerate/near-coplanar edge cases where GJK does not certify in 32 iterations
function obbDistanceExactFallback(a, b) {
  let best = Infinity, from = a.center, to = b.center;
  const consider = (p, q) => {
    const d = vec3.dist(p, q);
    if (d < best) { best = d; from = p; to = q; }
  };
  const ca = obbCorners(a), cb = obbCorners(b);
  for (const p of ca) consider(p, closestPointOnObb(b, p));
  for (const q of cb) consider(closestPointOnObb(a, q), q);
  const way = vec3.sub(to, from);
  const proven = best < 1e-9 || Math.min(...cb.map((q) => vec3.dot(q, way))) - Math.max(...ca.map((p) => vec3.dot(p, way))) >= best * (best - 1e-12);
  for (const [i, j] of proven ? [] : EDGES) {
    for (const [k, l] of EDGES) consider(...closestOnSegments(ca[i], ca[j], cb[k], cb[l]));
  }
  const apart = best > 1e-9 ? vec3.sub(to, from) : vec3.sub(b.center, a.center);
  const len = vec3.len(apart);
  return { distance: best, direction: len > 1e-9 ? vec3.scale(apart, 1 / len) : [0, 1, 0] };
}

// Reused scratch storage for zero-allocation GJK on OBB pairs
const GJK_S = new Float64Array(12); // up to 4 simplex vertices (xyz)
const GJK_V = new Float64Array(3);  // closest point to origin on simplex
const GJK_W = new Float64Array(3);  // latest Minkowski support point (B - A)

/** Support point of Minkowski difference (B - A) along direction (dx, dy, dz), written to GJK_W. */
function supportDiff(a, b, dx, dy, dz) {
  const b0 = b.axes[0], b1 = b.axes[1], b2 = b.axes[2];
  const hb0 = b.halfExtents[0], hb1 = b.halfExtents[1], hb2 = b.halfExtents[2];
  const sb0 = (dx * b0[0] + dy * b0[1] + dz * b0[2]) >= 0 ? hb0 : -hb0;
  const sb1 = (dx * b1[0] + dy * b1[1] + dz * b1[2]) >= 0 ? hb1 : -hb1;
  const sb2 = (dx * b2[0] + dy * b2[1] + dz * b2[2]) >= 0 ? hb2 : -hb2;

  const a0 = a.axes[0], a1 = a.axes[1], a2 = a.axes[2];
  const ha0 = a.halfExtents[0], ha1 = a.halfExtents[1], ha2 = a.halfExtents[2];
  // Support of A along -d
  const sa0 = (dx * a0[0] + dy * a0[1] + dz * a0[2]) >= 0 ? -ha0 : ha0;
  const sa1 = (dx * a1[0] + dy * a1[1] + dz * a1[2]) >= 0 ? -ha1 : ha1;
  const sa2 = (dx * a2[0] + dy * a2[1] + dz * a2[2]) >= 0 ? -ha2 : ha2;

  GJK_W[0] = (b.center[0] + b0[0] * sb0 + b1[0] * sb1 + b2[0] * sb2) - (a.center[0] + a0[0] * sa0 + a1[0] * sa1 + a2[0] * sa2);
  GJK_W[1] = (b.center[1] + b0[1] * sb0 + b1[1] * sb1 + b2[1] * sb2) - (a.center[1] + a0[1] * sa0 + a1[1] * sa1 + a2[1] * sa2);
  GJK_W[2] = (b.center[2] + b0[2] * sb0 + b1[2] * sb1 + b2[2] * sb2) - (a.center[2] + a0[2] * sa0 + a1[2] * sa1 + a2[2] * sa2);
}

/** Closest point to origin on triangle (A, B, C) in GJK_S[ia..], writes into GJK_V, compacts simplex, returns new vertex count. */
function nearestTriangle(ax, ay, az, bx, by, bz, cx, cy, cz) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const d1 = -(abx * ax + aby * ay + abz * az);
  const d2 = -(acx * ax + acy * ay + acz * az);
  if (d1 <= 0 && d2 <= 0) {
    GJK_S[0] = ax; GJK_S[1] = ay; GJK_S[2] = az;
    GJK_V[0] = ax; GJK_V[1] = ay; GJK_V[2] = az;
    return 1;
  }
  const d3 = -(abx * bx + aby * by + abz * bz);
  const d4 = -(acx * bx + acy * by + acz * bz);
  if (d3 >= 0 && d4 <= d3) {
    GJK_S[0] = bx; GJK_S[1] = by; GJK_S[2] = bz;
    GJK_V[0] = bx; GJK_V[1] = by; GJK_V[2] = bz;
    return 1;
  }
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    GJK_S[0] = ax; GJK_S[1] = ay; GJK_S[2] = az;
    GJK_S[3] = bx; GJK_S[4] = by; GJK_S[5] = bz;
    GJK_V[0] = ax + v * abx; GJK_V[1] = ay + v * aby; GJK_V[2] = az + v * abz;
    return 2;
  }
  const d5 = -(abx * cx + aby * cy + abz * cz);
  const d6 = -(acx * cx + acy * cy + acz * cz);
  if (d6 >= 0 && d5 <= d6) {
    GJK_S[0] = cx; GJK_S[1] = cy; GJK_S[2] = cz;
    GJK_V[0] = cx; GJK_V[1] = cy; GJK_V[2] = cz;
    return 1;
  }
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    GJK_S[0] = ax; GJK_S[1] = ay; GJK_S[2] = az;
    GJK_S[3] = cx; GJK_S[4] = cy; GJK_S[5] = cz;
    GJK_V[0] = ax + w * acx; GJK_V[1] = ay + w * acy; GJK_V[2] = az + w * acz;
    return 2;
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
    const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    GJK_S[0] = bx; GJK_S[1] = by; GJK_S[2] = bz;
    GJK_S[3] = cx; GJK_S[4] = cy; GJK_S[5] = cz;
    GJK_V[0] = bx + w * (cx - bx); GJK_V[1] = by + w * (cy - by); GJK_V[2] = bz + w * (cz - bz);
    return 2;
  }
  const denom = 1 / (va + vb + vc);
  const v = vb * denom, w = vc * denom;
  GJK_S[0] = ax; GJK_S[1] = ay; GJK_S[2] = az;
  GJK_S[3] = bx; GJK_S[4] = by; GJK_S[5] = bz;
  GJK_S[6] = cx; GJK_S[7] = cy; GJK_S[8] = cz;
  GJK_V[0] = ax + abx * v + acx * w;
  GJK_V[1] = ay + aby * v + acy * w;
  GJK_V[2] = az + abz * v + acz * w;
  return 3;
}

/** Reduce simplex of n (1..4) points in GJK_S to minimal sub-simplex closest to origin. Returns new n, or -1 if origin is inside tetrahedron. */
function reduceSimplex(n) {
  if (n === 1) {
    GJK_V[0] = GJK_S[0]; GJK_V[1] = GJK_S[1]; GJK_V[2] = GJK_S[2];
    return 1;
  }
  if (n === 2) {
    const ax = GJK_S[0], ay = GJK_S[1], az = GJK_S[2];
    const bx = GJK_S[3], by = GJK_S[4], bz = GJK_S[5];
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const t = -(ax * abx + ay * aby + az * abz);
    if (t <= 0) {
      GJK_V[0] = ax; GJK_V[1] = ay; GJK_V[2] = az;
      return 1;
    }
    const abSq = abx * abx + aby * aby + abz * abz;
    if (t >= abSq) {
      GJK_S[0] = bx; GJK_S[1] = by; GJK_S[2] = bz;
      GJK_V[0] = bx; GJK_V[1] = by; GJK_V[2] = bz;
      return 1;
    }
    const u = t / abSq;
    GJK_V[0] = ax + abx * u; GJK_V[1] = ay + aby * u; GJK_V[2] = az + abz * u;
    return 2;
  }
  if (n === 3) {
    return nearestTriangle(
      GJK_S[0], GJK_S[1], GJK_S[2],
      GJK_S[3], GJK_S[4], GJK_S[5],
      GJK_S[6], GJK_S[7], GJK_S[8],
    );
  }
  // n === 4: tetrahedron (A, B, C, D) where D is newest vertex at index 9..11
  const ax = GJK_S[0], ay = GJK_S[1], az = GJK_S[2];
  const bx = GJK_S[3], by = GJK_S[4], bz = GJK_S[5];
  const cx = GJK_S[6], cy = GJK_S[7], cz = GJK_S[8];
  const dx = GJK_S[9], dy = GJK_S[10], dz = GJK_S[11];

  // Signed orientation of point relative to face (p, q, r) vs opposite vertex o
  const outsideFace = (px, py, pz, qx, qy, qz, rx, ry, rz, ox, oy, oz) => {
    const nx = (qy - py) * (rz - pz) - (qz - pz) * (ry - py);
    const ny = (qz - pz) * (rx - px) - (qx - px) * (rz - pz);
    const nz = (qx - px) * (ry - py) - (qy - py) * (rx - px);
    const sOrigin = -(px * nx + py * ny + pz * nz);
    const sOpp = (ox - px) * nx + (oy - py) * ny + (oz - pz) * nz;
    return sOrigin * sOpp < 0;
  };

  let bestDistSq = Infinity;
  let bestCount = -1;
  let bx0 = 0, by0 = 0, bz0 = 0, bx1 = 0, by1 = 0, bz1 = 0, bx2 = 0, by2 = 0, bz2 = 0;
  let bvx = 0, bvy = 0, bvz = 0;

  const checkFace = (px, py, pz, qx, qy, qz, rx, ry, rz, ox, oy, oz) => {
    if (!outsideFace(px, py, pz, qx, qy, qz, rx, ry, rz, ox, oy, oz)) return;
    const cnt = nearestTriangle(px, py, pz, qx, qy, qz, rx, ry, rz);
    const dSq = GJK_V[0] * GJK_V[0] + GJK_V[1] * GJK_V[1] + GJK_V[2] * GJK_V[2];
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      bestCount = cnt;
      bvx = GJK_V[0]; bvy = GJK_V[1]; bvz = GJK_V[2];
      bx0 = GJK_S[0]; by0 = GJK_S[1]; bz0 = GJK_S[2];
      bx1 = GJK_S[3]; by1 = GJK_S[4]; bz1 = GJK_S[5];
      bx2 = GJK_S[6]; by2 = GJK_S[7]; bz2 = GJK_S[8];
    }
  };

  checkFace(ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz);
  checkFace(ax, ay, az, cx, cy, cz, dx, dy, dz, bx, by, bz);
  checkFace(ax, ay, az, dx, dy, dz, bx, by, bz, cx, cy, cz);
  checkFace(bx, by, bz, dx, dy, dz, cx, cy, cz, ax, ay, az);

  if (bestCount < 0) return -1; // origin is inside tetrahedron
  GJK_V[0] = bvx; GJK_V[1] = bvy; GJK_V[2] = bvz;
  GJK_S[0] = bx0; GJK_S[1] = by0; GJK_S[2] = bz0;
  GJK_S[3] = bx1; GJK_S[4] = by1; GJK_S[5] = bz1;
  GJK_S[6] = bx2; GJK_S[7] = by2; GJK_S[8] = bz2;
  return bestCount;
}

/**
 * Exact distance between two boxes, negative when they overlap, and the direction that moves B away from A.
 * Uses zero-allocation GJK on the Minkowski difference B - A with a duality-gap certificate (exact to 1e-12 even
 * on long, nearly parallel boxes), falling back to SAT on overlap and exact corner/edge distance on degeneracy.
 */
export function obbDistance(a, b, hintDir = null) {
  let dx, dy, dz;
  if (hintDir) {
    dx = -hintDir[0]; dy = -hintDir[1]; dz = -hintDir[2];
  } else {
    dx = a.center[0] - b.center[0];
    dy = a.center[1] - b.center[1];
    dz = a.center[2] - b.center[2];
  }
  if (dx * dx + dy * dy + dz * dz < 1e-24) { dx = 1; dy = 0; dz = 0; }

  supportDiff(a, b, dx, dy, dz);
  GJK_S[0] = GJK_W[0]; GJK_S[1] = GJK_W[1]; GJK_S[2] = GJK_W[2];
  GJK_V[0] = GJK_W[0]; GJK_V[1] = GJK_W[1]; GJK_V[2] = GJK_W[2];
  let n = 1;

  for (let iter = 0; iter < 32; iter++) {
    const vx = GJK_V[0], vy = GJK_V[1], vz = GJK_V[2];
    const vLenSq = vx * vx + vy * vy + vz * vz;
    if (vLenSq <= 1e-18) {
      const sat = testObbOverlap(a, b, 1e-7);
      if (sat.overlaps) return { distance: -sat.penetrationDepth, direction: sat.axis };
      const apart = vec3.sub(b.center, a.center);
      const len = vec3.len(apart);
      return { distance: Math.sqrt(vLenSq), direction: len > 1e-9 ? vec3.scale(apart, 1 / len) : [0, 1, 0] };
    }
    supportDiff(a, b, -vx, -vy, -vz);
    const wx = GJK_W[0], wy = GJK_W[1], wz = GJK_W[2];
    const vw = vx * wx + vy * wy + vz * wz;
    const dist = Math.sqrt(vLenSq);
    // Duality-gap certificate: |v| - dot(w, v)/|v| = (vLenSq - vw)/|v| bounds true distance error
    if (vLenSq - vw <= 1e-12 * dist * Math.max(1, dist)) {
      if (dist <= 1e-9) {
        const sat = testObbOverlap(a, b, 1e-7);
        if (sat.overlaps) return { distance: -sat.penetrationDepth, direction: sat.axis };
        const apart = vec3.sub(b.center, a.center);
        const len = vec3.len(apart);
        return { distance: dist, direction: len > 1e-9 ? vec3.scale(apart, 1 / len) : [0, 1, 0] };
      }
      return { distance: dist, direction: [vx / dist, vy / dist, vz / dist] };
    }
    // Check if support vertex is already in simplex
    let dup = false;
    const dupTol = 1e-22 * Math.max(1, vLenSq);
    for (let k = 0; k < n; k++) {
      const ex = wx - GJK_S[k * 3], ey = wy - GJK_S[k * 3 + 1], ez = wz - GJK_S[k * 3 + 2];
      if (ex * ex + ey * ey + ez * ez <= dupTol) { dup = true; break; }
    }
    if (dup) break;
    GJK_S[n * 3] = wx; GJK_S[n * 3 + 1] = wy; GJK_S[n * 3 + 2] = wz;
    n = reduceSimplex(n + 1);
    if (n < 0) {
      const sat = testObbOverlap(a, b, 1e-7);
      if (sat.overlaps) return { distance: -sat.penetrationDepth, direction: sat.axis };
      return obbDistanceExactFallback(a, b);
    }
  }

  const sat = testObbOverlap(a, b, 1e-7);
  if (sat.overlaps) return { distance: -sat.penetrationDepth, direction: sat.axis };
  return obbDistanceExactFallback(a, b);
}

/**
 * Bring box B towards box A from the far side along the unit direction `way`, until the closest points are `gap`
 * apart. Returns how far B moves (`step`), and the `normal` of the contact, scaled so that normal . way = 1: sliding B
 * at right angles to it keeps the gap. When B passes by without ever getting that close, `miss` is the closest it got
 * and `step` only brings it level with A.
 */
export function moveToGap(a, b, way, gap) {
  const wx = way[0], wy = way[1], wz = way[2];
  const a0 = a.axes[0], a1 = a.axes[1], a2 = a.axes[2];
  const b0 = b.axes[0], b1 = b.axes[1], b2 = b.axes[2];
  const reachA =
    Math.abs(a0[0] * wx + a0[1] * wy + a0[2] * wz) * a.halfExtents[0] +
    Math.abs(a1[0] * wx + a1[1] * wy + a1[2] * wz) * a.halfExtents[1] +
    Math.abs(a2[0] * wx + a2[1] * wy + a2[2] * wz) * a.halfExtents[2];
  const reachB =
    Math.abs(b0[0] * wx + b0[1] * wy + b0[2] * wz) * b.halfExtents[0] +
    Math.abs(b1[0] * wx + b1[1] * wy + b1[2] * wz) * b.halfExtents[1] +
    Math.abs(b2[0] * wx + b2[1] * wy + b2[2] * wz) * b.halfExtents[2];
  const level = (a.center[0] - b.center[0]) * wx + (a.center[1] - b.center[1]) * wy + (a.center[2] - b.center[2]) * wz + reachA + reachB + gap;
  let step = level, normal = way, closest = Infinity;
  let hintDir = way;
  const shiftedCenter = [0, 0, 0];
  const shiftedB = { center: shiftedCenter, axes: b.axes, halfExtents: b.halfExtents };
  // The distance along a straight line is convex, so stepping by its slope from outside never jumps past the contact.
  for (let k = 0; k < 60; k++) {
    shiftedCenter[0] = b.center[0] + wx * step;
    shiftedCenter[1] = b.center[1] + wy * step;
    shiftedCenter[2] = b.center[2] + wz * step;
    const { distance, direction } = obbDistance(a, shiftedB, hintDir);
    hintDir = direction;
    const slope = direction[0] * wx + direction[1] * wy + direction[2] * wz;
    if (distance > 1e-9 && slope > 1e-6) normal = [direction[0] / slope, direction[1] / slope, direction[2] / slope];
    if (distance <= gap + 1e-9) return { step, normal, miss: null };
    if (distance < closest) closest = distance;
    if (slope <= 1e-6) break;
    step -= (distance - gap) / slope;
  }
  return { step: level, normal: way, miss: closest };
}
