// @gelatin/engine/anim — Zero-dependency runtime skeletal animation, multi-clip blend tree,
// analytical 2-bone IK, and deterministic 4-bone CPU linear-blend skinning.
// Conventions: column-major Float32Array(16) matrices, right-handed Y-up metres, [x, y, z, w] quaternions.

import { computeBounds, eulerToQuat } from '../core/index.mjs';

const EPS = 1e-8;
const SLERP_DOT_THRESHOLD = 0.9995;

// Track path enums for zero-GC hot mixer loops
const PATH_TRANSLATION = 0;
const PATH_ROTATION = 1;
const PATH_SCALE = 2;
const PATH_WEIGHTS = 3;

// Interpolation enums
const INTERP_LINEAR = 0;
const INTERP_STEP = 1;
const INTERP_CUBICSPLINE = 2;

// Mixer binding target kinds
const TARGET_JOINT = 0;
const TARGET_OBJECT = 1;
const TARGET_MORPH = 2;

// ============================================================================
// Low-level Zero-Allocation Math Helpers (Offset-based TypedArray Operations)
// ============================================================================

function composeTRSOffset(posArr, posOff, rotArr, rotOff, scaleArr, scaleOff, out, outOff) {
  let qx = rotArr[rotOff];
  let qy = rotArr[rotOff + 1];
  let qz = rotArr[rotOff + 2];
  let qw = rotArr[rotOff + 3];
  const qLen = Math.hypot(qx, qy, qz, qw);
  if (qLen > EPS) {
    const inv = 1 / qLen;
    qx *= inv;
    qy *= inv;
    qz *= inv;
    qw *= inv;
  } else {
    qx = 0;
    qy = 0;
    qz = 0;
    qw = 1;
  }

  const x2 = qx + qx;
  const y2 = qy + qy;
  const z2 = qz + qz;
  const xx = qx * x2;
  const xy = qx * y2;
  const xz = qx * z2;
  const yy = qy * y2;
  const yz = qy * z2;
  const zz = qz * z2;
  const wx = qw * x2;
  const wy = qw * y2;
  const wz = qw * z2;

  const sx = scaleArr[scaleOff];
  const sy = scaleArr[scaleOff + 1];
  const sz = scaleArr[scaleOff + 2];

  out[outOff + 0] = (1 - (yy + zz)) * sx;
  out[outOff + 1] = (xy + wz) * sx;
  out[outOff + 2] = (xz - wy) * sx;
  out[outOff + 3] = 0;

  out[outOff + 4] = (xy - wz) * sy;
  out[outOff + 5] = (1 - (xx + zz)) * sy;
  out[outOff + 6] = (yz + wx) * sy;
  out[outOff + 7] = 0;

  out[outOff + 8] = (xz + wy) * sz;
  out[outOff + 9] = (yz - wx) * sz;
  out[outOff + 10] = (1 - (xx + yy)) * sz;
  out[outOff + 11] = 0;

  out[outOff + 12] = posArr[posOff];
  out[outOff + 13] = posArr[posOff + 1];
  out[outOff + 14] = posArr[posOff + 2];
  out[outOff + 15] = 1;
}

// Column-major 4x4 matrix multiply: out[outOff..] = a[aOff..] * b[bOff..] (aliasing-safe)
function mulMat4Offset(a, aOff, b, bOff, out, outOff) {
  const a00 = a[aOff + 0],  a01 = a[aOff + 1],  a02 = a[aOff + 2],  a03 = a[aOff + 3];
  const a10 = a[aOff + 4],  a11 = a[aOff + 5],  a12 = a[aOff + 6],  a13 = a[aOff + 7];
  const a20 = a[aOff + 8],  a21 = a[aOff + 9],  a22 = a[aOff + 10], a23 = a[aOff + 11];
  const a30 = a[aOff + 12], a31 = a[aOff + 13], a32 = a[aOff + 14], a33 = a[aOff + 15];

  const b00 = b[bOff + 0],  b01 = b[bOff + 1],  b02 = b[bOff + 2],  b03 = b[bOff + 3];
  const b10 = b[bOff + 4],  b11 = b[bOff + 5],  b12 = b[bOff + 6],  b13 = b[bOff + 7];
  const b20 = b[bOff + 8],  b21 = b[bOff + 9],  b22 = b[bOff + 10], b23 = b[bOff + 11];
  const b30 = b[bOff + 12], b31 = b[bOff + 13], b32 = b[bOff + 14], b33 = b[bOff + 15];

  out[outOff + 0]  = b00 * a00 + b01 * a10 + b02 * a20 + b03 * a30;
  out[outOff + 1]  = b00 * a01 + b01 * a11 + b02 * a21 + b03 * a31;
  out[outOff + 2]  = b00 * a02 + b01 * a12 + b02 * a22 + b03 * a32;
  out[outOff + 3]  = b00 * a03 + b01 * a13 + b02 * a23 + b03 * a33;

  out[outOff + 4]  = b10 * a00 + b11 * a10 + b12 * a20 + b13 * a30;
  out[outOff + 5]  = b10 * a01 + b11 * a11 + b12 * a21 + b13 * a31;
  out[outOff + 6]  = b10 * a02 + b11 * a12 + b12 * a22 + b13 * a32;
  out[outOff + 7]  = b10 * a03 + b11 * a13 + b12 * a23 + b13 * a33;

  out[outOff + 8]  = b20 * a00 + b21 * a10 + b22 * a20 + b23 * a30;
  out[outOff + 9]  = b20 * a01 + b21 * a11 + b22 * a21 + b23 * a31;
  out[outOff + 10] = b20 * a02 + b21 * a12 + b22 * a22 + b23 * a32;
  out[outOff + 11] = b20 * a03 + b21 * a13 + b22 * a23 + b23 * a33;

  out[outOff + 12] = b30 * a00 + b31 * a10 + b32 * a20 + b33 * a30;
  out[outOff + 13] = b30 * a01 + b31 * a11 + b32 * a21 + b33 * a31;
  out[outOff + 14] = b30 * a02 + b31 * a12 + b32 * a22 + b33 * a32;
  out[outOff + 15] = b30 * a03 + b31 * a13 + b32 * a23 + b33 * a33;
}

function copyMat4Offset(src, srcOff, dst, dstOff) {
  for (let i = 0; i < 16; i++) dst[dstOff + i] = src[srcOff + i];
}

function identityMat4Offset(out, outOff) {
  for (let i = 0; i < 16; i++) out[outOff + i] = 0;
  out[outOff + 0] = 1;
  out[outOff + 5] = 1;
  out[outOff + 10] = 1;
  out[outOff + 15] = 1;
}

// Exact column-major 4x4 matrix inversion at flat buffer offset (aliasing-safe)
function invertMat4Offset(m, mOff, out, outOff) {
  const a00 = m[mOff + 0],  a01 = m[mOff + 1],  a02 = m[mOff + 2],  a03 = m[mOff + 3];
  const a10 = m[mOff + 4],  a11 = m[mOff + 5],  a12 = m[mOff + 6],  a13 = m[mOff + 7];
  const a20 = m[mOff + 8],  a21 = m[mOff + 9],  a22 = m[mOff + 10], a23 = m[mOff + 11];
  const a30 = m[mOff + 12], a31 = m[mOff + 13], a32 = m[mOff + 14], a33 = m[mOff + 15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) {
    identityMat4Offset(out, outOff);
    return;
  }
  det = 1 / det;

  out[outOff + 0]  = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[outOff + 1]  = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[outOff + 2]  = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[outOff + 3]  = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[outOff + 4]  = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[outOff + 5]  = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[outOff + 6]  = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[outOff + 7]  = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[outOff + 8]  = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[outOff + 9]  = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[outOff + 10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[outOff + 11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[outOff + 12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[outOff + 13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[outOff + 14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[outOff + 15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
}

// Shortest-path normalized quaternion slerp writing directly to out[outOff..outOff+3]
function slerpOffset(a, aOff, b, bOff, t, out, outOff) {
  let ax = a[aOff], ay = a[aOff + 1], az = a[aOff + 2], aw = a[aOff + 3];
  let bx = b[bOff], by = b[bOff + 1], bz = b[bOff + 2], bw = b[bOff + 3];

  const aLen = Math.hypot(ax, ay, az, aw);
  if (aLen > EPS) {
    const invA = 1 / aLen;
    ax *= invA; ay *= invA; az *= invA; aw *= invA;
  } else {
    ax = 0; ay = 0; az = 0; aw = 1;
  }

  const bLen = Math.hypot(bx, by, bz, bw);
  if (bLen > EPS) {
    const invB = 1 / bLen;
    bx *= invB; by *= invB; bz *= invB; bw *= invB;
  } else {
    bx = 0; by = 0; bz = 0; bw = 1;
  }

  let dot = ax * bx + ay * by + az * bz + aw * bw;
  if (dot < 0) {
    dot = -dot;
    bx = -bx;
    by = -by;
    bz = -bz;
    bw = -bw;
  }

  let rx, ry, rz, rw;
  if (dot > SLERP_DOT_THRESHOLD) {
    rx = ax + (bx - ax) * t;
    ry = ay + (by - ay) * t;
    rz = az + (bz - az) * t;
    rw = aw + (bw - aw) * t;
  } else {
    const theta = Math.acos(dot > 1 ? 1 : dot);
    const sinTheta = Math.sin(theta);
    const invSin = sinTheta > EPS ? 1 / sinTheta : 1;
    const s0 = Math.sin((1 - t) * theta) * invSin;
    const s1 = Math.sin(t * theta) * invSin;
    rx = s0 * ax + s1 * bx;
    ry = s0 * ay + s1 * by;
    rz = s0 * az + s1 * bz;
    rw = s0 * aw + s1 * bw;
  }

  const rLen = Math.hypot(rx, ry, rz, rw);
  if (rLen > EPS) {
    const invR = 1 / rLen;
    out[outOff]     = rx * invR;
    out[outOff + 1] = ry * invR;
    out[outOff + 2] = rz * invR;
    out[outOff + 3] = rw * invR;
  } else {
    out[outOff]     = 0;
    out[outOff + 1] = 0;
    out[outOff + 2] = 0;
    out[outOff + 3] = 1;
  }
}

function normalizeQuatOffset(arr, off) {
  const x = arr[off], y = arr[off + 1], z = arr[off + 2], w = arr[off + 3];
  const len = Math.hypot(x, y, z, w);
  if (len > EPS) {
    const inv = 1 / len;
    arr[off]     = x * inv;
    arr[off + 1] = y * inv;
    arr[off + 2] = z * inv;
    arr[off + 3] = w * inv;
  } else {
    arr[off]     = 0;
    arr[off + 1] = 0;
    arr[off + 2] = 0;
    arr[off + 3] = 1;
  }
}

function writeRotInput(rot, out, off) {
  if (!rot) {
    out[off] = 0; out[off + 1] = 0; out[off + 2] = 0; out[off + 3] = 1;
    return;
  }
  if (rot.length === 3) {
    const q = eulerToQuat(rot[0], rot[1], rot[2]);
    out[off] = q[0]; out[off + 1] = q[1]; out[off + 2] = q[2]; out[off + 3] = q[3];
  } else {
    out[off] = rot[0] ?? 0;
    out[off + 1] = rot[1] ?? 0;
    out[off + 2] = rot[2] ?? 0;
    out[off + 3] = rot[3] ?? 1;
  }
  normalizeQuatOffset(out, off);
}

// Public quaternion utilities (convenient for IK/animation callers)
export function quatNormalize(q) {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  return len > EPS ? [q[0] / len, q[1] / len, q[2] / len, q[3] / len] : [0, 0, 0, 1];
}

export function quatMultiply(a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

export function quatSlerp(a, b, t, out = new Float32Array(4)) {
  slerpOffset(a, 0, b, 0, t, out, 0);
  return out;
}

function quatRotateVec3(q, v) {
  const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const vx = v[0], vy = v[1], vz = v[2];
  // t = 2 * cross(q.xyz, v); v' = v + qw * t + cross(q.xyz, t)
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

// Shortest-arc unit quaternion rotating unit vector `from` onto unit vector `to`,
// with optional fallback axis for 180-degree antiparallel flips.
function quatFromToUnit(from, to, fallbackAxis = null) {
  const dot = from[0] * to[0] + from[1] * to[1] + from[2] * to[2];
  if (dot >= 1 - 1e-7) return [0, 0, 0, 1];
  if (dot <= -1 + 1e-7) {
    let ax, ay, az;
    if (fallbackAxis) {
      // Project fallback axis perpendicular to `from`
      const proj = fallbackAxis[0] * from[0] + fallbackAxis[1] * from[1] + fallbackAxis[2] * from[2];
      ax = fallbackAxis[0] - proj * from[0];
      ay = fallbackAxis[1] - proj * from[1];
      az = fallbackAxis[2] - proj * from[2];
    } else {
      ax = 0; ay = 0; az = 0;
    }
    let len = Math.hypot(ax, ay, az);
    if (len < 1e-6) {
      // Choose least-aligned world axis and cross with `from`
      if (Math.abs(from[0]) < 0.9) {
        ax = 0;
        ay = from[2];
        az = -from[1];
      } else {
        ax = -from[2];
        ay = 0;
        az = from[0];
      }
      len = Math.hypot(ax, ay, az) || 1;
    }
    return [ax / len, ay / len, az / len, 0];
  }

  const cx = from[1] * to[2] - from[2] * to[1];
  const cy = from[2] * to[0] - from[0] * to[2];
  const cz = from[0] * to[1] - from[1] * to[0];
  const w = 1 + dot;
  const len = Math.hypot(cx, cy, cz, w);
  return len > EPS ? [cx / len, cy / len, cz / len, w / len] : [0, 0, 0, 1];
}

function quatFromAxisAngle(axis, angle) {
  const half = angle * 0.5;
  const s = Math.sin(half);
  const len = Math.hypot(axis[0], axis[1], axis[2]);
  if (len < EPS) return [0, 0, 0, 1];
  const inv = s / len;
  return [axis[0] * inv, axis[1] * inv, axis[2] * inv, Math.cos(half)];
}

function quatConjugate(q) {
  return [-q[0], -q[1], -q[2], q[3]];
}

// Extract unit rotation quaternion from upper-left 3x3 of a column-major 4x4 matrix (strips uniform/non-uniform scale)
function mat4ToQuatOffset(m, off) {
  let sx = Math.hypot(m[off + 0], m[off + 1], m[off + 2]);
  const sy = Math.hypot(m[off + 4], m[off + 5], m[off + 6]);
  const sz = Math.hypot(m[off + 8], m[off + 9], m[off + 10]);

  const det =
    m[off + 0] * (m[off + 5] * m[off + 10] - m[off + 6] * m[off + 9]) -
    m[off + 4] * (m[off + 1] * m[off + 10] - m[off + 2] * m[off + 9]) +
    m[off + 8] * (m[off + 1] * m[off + 6] - m[off + 2] * m[off + 5]);
  if (det < 0) sx = -sx;

  const invSx = Math.abs(sx) > EPS ? 1 / sx : 0;
  const invSy = Math.abs(sy) > EPS ? 1 / sy : 0;
  const invSz = Math.abs(sz) > EPS ? 1 / sz : 0;

  const r00 = m[off + 0] * invSx, r10 = m[off + 1] * invSx, r20 = m[off + 2] * invSx;
  const r01 = m[off + 4] * invSy, r11 = m[off + 5] * invSy, r21 = m[off + 6] * invSy;
  const r02 = m[off + 8] * invSz, r12 = m[off + 9] * invSz, r22 = m[off + 10] * invSz;

  const trace = r00 + r11 + r22;
  let qx, qy, qz, qw;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    qw = 0.25 / s;
    qx = (r21 - r12) * s;
    qy = (r02 - r20) * s;
    qz = (r10 - r01) * s;
  } else if (r00 > r11 && r00 > r22) {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + r00 - r11 - r22));
    qw = (r21 - r12) / s;
    qx = 0.25 * s;
    qy = (r01 + r10) / s;
    qz = (r02 + r20) / s;
  } else if (r11 > r22) {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + r11 - r00 - r22));
    qw = (r02 - r20) / s;
    qx = (r01 + r10) / s;
    qy = 0.25 * s;
    qz = (r12 + r21) / s;
  } else {
    const s = 2.0 * Math.sqrt(Math.max(1e-12, 1.0 + r22 - r00 - r11));
    qw = (r10 - r01) / s;
    qx = (r02 + r20) / s;
    qy = (r12 + r21) / s;
    qz = 0.25 * s;
  }
  return quatNormalize([qx, qy, qz, qw]);
}

// ============================================================================
// 1. Skeleton (Hierarchical Joint Pose, Auto-IBM, Zero-GC Skinning Matrices)
// ============================================================================

/**
 * Create a hierarchical GPU-ready skeleton.
 *
 * @param {Array<{
 *   name?: string,
 *   parent?: number | string,
 *   pos?: number[] | Float32Array,
 *   translation?: number[] | Float32Array,
 *   rot?: number[] | Float32Array,
 *   rotation?: number[] | Float32Array,
 *   scale?: number[] | Float32Array,
 *   inverseBindMatrix?: Float32Array | number[],
 *   nodeIndex?: number,
 *   parentWorldMatrix?: Float32Array | number[]
 * }>} joints
 * @param {{ rootMatrix?: Float32Array | number[] | null, invMeshMatrix?: Float32Array | number[] | null } | null} [opts=null]
 */
export function createSkeleton(joints = [], opts = null) {
  if (!Array.isArray(joints)) {
    throw new TypeError('createSkeleton(joints): expected an array of JointDescriptor objects');
  }
  const jointCount = joints.length;
  for (let i = 0; i < jointCount; i++) {
    const entry = joints[i];
    if (typeof entry === 'number') {
      throw new TypeError(
        `createSkeleton(joints): joints[${i}] is a number (${entry}), expected a JointDescriptor object { name, parent, pos, rot, scale, inverseBindMatrix }`,
      );
    }
    if (entry != null && typeof entry !== 'object') {
      throw new TypeError(`createSkeleton(joints): joints[${i}] must be a JointDescriptor object`);
    }
  }

  const names = new Array(jointCount);
  const nameToIndex = new Map();
  const nodeIndexToJoint = new Map();
  const parents = new Int32Array(jointCount);

  for (let i = 0; i < jointCount; i++) {
    const j = joints[i];
    const name = j?.name ?? `joint_${i}`;
    names[i] = name;
    if (!nameToIndex.has(name)) nameToIndex.set(name, i);
    if (typeof j?.nodeIndex === 'number' && !nodeIndexToJoint.has(j.nodeIndex)) {
      nodeIndexToJoint.set(j.nodeIndex, i);
    }
  }

  for (let i = 0; i < jointCount; i++) {
    const rawParent = joints[i]?.parent;
    let p = -1;
    if (typeof rawParent === 'number' && Number.isFinite(rawParent)) {
      p = rawParent >= 0 && rawParent < jointCount && rawParent !== i ? (rawParent | 0) : -1;
    } else if (typeof rawParent === 'string' && nameToIndex.has(rawParent)) {
      const idx = nameToIndex.get(rawParent);
      p = idx !== i ? idx : -1;
    }
    parents[i] = p;
  }

  // Compute topological parent-before-child evaluation order once
  const order = new Int32Array(jointCount);
  const state = new Uint8Array(jointCount); // 0 = unvisited, 1 = visiting, 2 = done
  let writeIdx = 0;
  function visit(i) {
    if (state[i] === 2) return;
    if (state[i] === 1) return; // break accidental cycle safely
    state[i] = 1;
    const p = parents[i];
    if (p >= 0) visit(p);
    state[i] = 2;
    order[writeIdx++] = i;
  }
  for (let i = 0; i < jointCount; i++) visit(i);

  const bindPos = new Float32Array(jointCount * 3);
  const bindRot = new Float32Array(jointCount * 4);
  const bindScale = new Float32Array(jointCount * 3);

  const localPos = new Float32Array(jointCount * 3);
  const localRot = new Float32Array(jointCount * 4);
  const localScale = new Float32Array(jointCount * 3);

  const localMatrices = new Float32Array(jointCount * 16);
  const worldMatrices = new Float32Array(jointCount * 16);
  const inverseBindMatrices = new Float32Array(jointCount * 16);
  const jointMatrices = new Float32Array(jointCount * 16);

  const hasCustomIBM = new Uint8Array(jointCount);
  let rootParentMatrices = null;

  for (let i = 0; i < jointCount; i++) {
    const j = joints[i] || {};
    const pos = j.pos ?? j.translation;
    const rot = j.rot ?? j.rotation;
    const scale = j.scale;

    const pOff = i * 3;
    bindPos[pOff]     = pos ? (pos[0] ?? 0) : 0;
    bindPos[pOff + 1] = pos ? (pos[1] ?? 0) : 0;
    bindPos[pOff + 2] = pos ? (pos[2] ?? 0) : 0;

    writeRotInput(rot, bindRot, i * 4);

    bindScale[pOff]     = scale ? (scale[0] ?? 1) : 1;
    bindScale[pOff + 1] = scale ? (scale[1] ?? 1) : 1;
    bindScale[pOff + 2] = scale ? (scale[2] ?? 1) : 1;

    if (j.inverseBindMatrix && j.inverseBindMatrix.length >= 16) {
      hasCustomIBM[i] = 1;
      const mOff = i * 16;
      const ibm = j.inverseBindMatrix;
      for (let k = 0; k < 16; k++) inverseBindMatrices[mOff + k] = ibm[k];
    }

    if (parents[i] < 0 && j.parentWorldMatrix && j.parentWorldMatrix.length >= 16) {
      if (!rootParentMatrices) rootParentMatrices = new Array(jointCount).fill(null);
      const pm = new Float32Array(16);
      for (let k = 0; k < 16; k++) pm[k] = j.parentWorldMatrix[k];
      rootParentMatrices[i] = pm;
    }
  }

  localPos.set(bindPos);
  localRot.set(bindRot);
  localScale.set(bindScale);

  // Persistent root & inverse-mesh matrices (zero-GC storage; auto-populated from glTF skin joints or update())
  const storedRootMatrixBuf = new Float32Array(16);
  const storedInvMeshMatrixBuf = new Float32Array(16);
  let hasRootMatrix = false;
  let hasInvMeshMatrix = false;

  const initRoot = opts?.rootMatrix ?? joints._rootMatrix ?? null;
  if (initRoot && initRoot.length >= 16) {
    for (let k = 0; k < 16; k++) storedRootMatrixBuf[k] = initRoot[k];
    hasRootMatrix = true;
  }
  const initInvMesh = opts?.invMeshMatrix ?? joints._invMeshMatrix ?? null;
  if (initInvMesh && initInvMesh.length >= 16) {
    for (let k = 0; k < 16; k++) storedInvMeshMatrixBuf[k] = initInvMesh[k];
    hasInvMeshMatrix = true;
  }

  // Compute local bind world matrices to derive missing inverseBindMatrices
  for (let k = 0; k < jointCount; k++) {
    const i = order[k];
    const mOff = i * 16;
    composeTRSOffset(bindPos, i * 3, bindRot, i * 4, bindScale, i * 3, localMatrices, mOff);
    const p = parents[i];
    if (p >= 0) {
      mulMat4Offset(worldMatrices, p * 16, localMatrices, mOff, worldMatrices, mOff);
    } else {
      copyMat4Offset(localMatrices, mOff, worldMatrices, mOff);
    }
  }

  for (let i = 0; i < jointCount; i++) {
    const mOff = i * 16;
    if (!hasCustomIBM[i]) {
      invertMat4Offset(worldMatrices, mOff, inverseBindMatrices, mOff);
    }
  }

  let dirty = false;

  function setRootMatrix(m) {
    if (m && m.length >= 16) {
      for (let k = 0; k < 16; k++) storedRootMatrixBuf[k] = m[k];
      hasRootMatrix = true;
    } else {
      hasRootMatrix = false;
    }
    dirty = true;
  }

  function setInvMeshMatrix(m) {
    if (m && m.length >= 16) {
      for (let k = 0; k < 16; k++) storedInvMeshMatrixBuf[k] = m[k];
      hasInvMeshMatrix = true;
    } else {
      hasInvMeshMatrix = false;
    }
    dirty = true;
  }

  function resolveJoint(idxOrName) {
    if (typeof idxOrName === 'number') {
      const idx = idxOrName | 0;
      return idx >= 0 && idx < jointCount ? idx : -1;
    }
    if (typeof idxOrName === 'string') {
      const idx = nameToIndex.get(idxOrName);
      return idx === undefined ? -1 : idx;
    }
    return -1;
  }

  function resolveNodeIndex(nodeIdx) {
    if (typeof nodeIdx !== 'number') return -1;
    const idx = nodeIndexToJoint.get(nodeIdx);
    return idx === undefined ? -1 : idx;
  }

  function setJointPose(idxOrName, pose) {
    const idx = resolveJoint(idxOrName);
    if (idx < 0 || !pose) return false;
    const pos = pose.pos ?? pose.translation;
    const rot = pose.rot ?? pose.rotation;
    const scale = pose.scale;

    if (pos) {
      const o = idx * 3;
      localPos[o]     = pos[0];
      localPos[o + 1] = pos[1];
      localPos[o + 2] = pos[2];
    }
    if (rot) {
      writeRotInput(rot, localRot, idx * 4);
    }
    if (scale) {
      const o = idx * 3;
      localScale[o]     = scale[0];
      localScale[o + 1] = scale[1];
      localScale[o + 2] = scale[2];
    }
    dirty = true;
    return true;
  }

  function resetToBindPose() {
    localPos.set(bindPos);
    localRot.set(bindRot);
    localScale.set(bindScale);
    dirty = true;
  }

  // Zero-allocation hot update computing worldMatrices and GPU-ready jointMatrices.
  // Passing explicit rootMatrix/invMeshMatrix updates the stored matrices so subsequent
  // mixer.update() and getJointWorldPosition() calls preserve them automatically.
  function update(rootMatrix = undefined, invMeshMatrix = undefined) {
    if (rootMatrix !== undefined) {
      if (rootMatrix && rootMatrix.length >= 16) {
        for (let k = 0; k < 16; k++) storedRootMatrixBuf[k] = rootMatrix[k];
        hasRootMatrix = true;
      } else {
        hasRootMatrix = false;
      }
    }
    if (invMeshMatrix !== undefined) {
      if (invMeshMatrix && invMeshMatrix.length >= 16) {
        for (let k = 0; k < 16; k++) storedInvMeshMatrixBuf[k] = invMeshMatrix[k];
        hasInvMeshMatrix = true;
      } else {
        hasInvMeshMatrix = false;
      }
    }

    for (let k = 0; k < jointCount; k++) {
      const i = order[k];
      const mOff = i * 16;
      composeTRSOffset(localPos, i * 3, localRot, i * 4, localScale, i * 3, localMatrices, mOff);
      const p = parents[i];
      if (p >= 0) {
        mulMat4Offset(worldMatrices, p * 16, localMatrices, mOff, worldMatrices, mOff);
      } else if (hasRootMatrix) {
        mulMat4Offset(storedRootMatrixBuf, 0, localMatrices, mOff, worldMatrices, mOff);
      } else if (rootParentMatrices && rootParentMatrices[i]) {
        mulMat4Offset(rootParentMatrices[i], 0, localMatrices, mOff, worldMatrices, mOff);
      } else {
        copyMat4Offset(localMatrices, mOff, worldMatrices, mOff);
      }
      mulMat4Offset(worldMatrices, mOff, inverseBindMatrices, mOff, jointMatrices, mOff);
      if (hasInvMeshMatrix) {
        mulMat4Offset(storedInvMeshMatrixBuf, 0, jointMatrices, mOff, jointMatrices, mOff);
      }
    }
    dirty = false;
    return jointMatrices;
  }

  // Compute initial posed worldMatrices & jointMatrices honoring any stored root/invMesh matrices
  update();

  function getJointWorldPosition(idxOrName, out = null) {
    const idx = resolveJoint(idxOrName);
    if (idx < 0) return null;
    if (dirty) update();
    const o = idx * 16;
    if (out) {
      out[0] = worldMatrices[o + 12];
      out[1] = worldMatrices[o + 13];
      out[2] = worldMatrices[o + 14];
      return out;
    }
    return [worldMatrices[o + 12], worldMatrices[o + 13], worldMatrices[o + 14]];
  }

  function getJointWorldMatrix(idxOrName, out = new Float32Array(16)) {
    const idx = resolveJoint(idxOrName);
    if (idx < 0) return null;
    if (dirty) update();
    copyMat4Offset(worldMatrices, idx * 16, out, 0);
    return out;
  }

  const jointDescriptors = new Array(jointCount);
  for (let i = 0; i < jointCount; i++) {
    jointDescriptors[i] = {
      index: i,
      name: names[i],
      parent: parents[i],
      pos: [bindPos[i * 3], bindPos[i * 3 + 1], bindPos[i * 3 + 2]],
      rot: [bindRot[i * 4], bindRot[i * 4 + 1], bindRot[i * 4 + 2], bindRot[i * 4 + 3]],
      scale: [bindScale[i * 3], bindScale[i * 3 + 1], bindScale[i * 3 + 2]],
    };
  }

  return {
    jointCount,
    joints: jointDescriptors,
    names,
    parents,
    order,
    bindPos,
    bindRot,
    bindScale,
    localPos,
    localRot,
    localScale,
    localMatrices,
    worldMatrices,
    inverseBindMatrices,
    jointMatrices,
    get rootMatrix() { return hasRootMatrix ? storedRootMatrixBuf : null; },
    get invMeshMatrix() { return hasInvMeshMatrix ? storedInvMeshMatrixBuf : null; },
    setRootMatrix,
    setInvMeshMatrix,
    resolveJoint,
    resolveNodeIndex,
    getJointIndex: resolveJoint,
    setJointPose,
    resetToBindPose,
    update,
    getJointWorldPosition,
    getJointWorldMatrix,
  };
}

// ============================================================================
// 2. Animation Clip (O(log N) Keyframe Search, Slerp, Step & Cubic-Hermite)
// ============================================================================

function parsePathCode(path) {
  if (path === 'translation' || path === 'pos' || path === 'position') return PATH_TRANSLATION;
  if (path === 'rotation' || path === 'rot' || path === 'quat') return PATH_ROTATION;
  if (path === 'scale') return PATH_SCALE;
  if (path === 'weights' || path === 'morphWeights') return PATH_WEIGHTS;
  throw new Error(`Unsupported animation track path: "${path}"`);
}

function canonicalPathName(code) {
  if (code === PATH_TRANSLATION) return 'translation';
  if (code === PATH_ROTATION) return 'rotation';
  if (code === PATH_SCALE) return 'scale';
  return 'weights';
}

function parseInterpCode(interp) {
  const s = (interp ?? 'LINEAR').toUpperCase();
  if (s === 'LINEAR') return INTERP_LINEAR;
  if (s === 'STEP') return INTERP_STEP;
  if (s === 'CUBICSPLINE') return INTERP_CUBICSPLINE;
  throw new Error(`Unsupported animation interpolation mode: "${interp}"`);
}

function canonicalInterpName(code) {
  if (code === INTERP_STEP) return 'STEP';
  if (code === INTERP_CUBICSPLINE) return 'CUBICSPLINE';
  return 'LINEAR';
}

// Binary search returning largest lo such that times[lo] <= t < times[lo + 1]
// Precondition: n >= 2 and times[0] <= t < times[n - 1]
function findKeyframeIndex(times, n, t) {
  let lo = 0;
  let hi = n - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] <= t) lo = mid;
    else hi = mid;
  }
  return lo;
}

// Sample a normalized track into out[outOff .. outOff + stride - 1] with ZERO allocations
export function sampleTrack(track, time, out = null, outOff = 0) {
  const times = track.times;
  const values = track.values;
  const stride = track.stride;
  const n = times.length;
  const dst = out ?? new Float32Array(stride);

  if (n === 0 || stride === 0) return dst;

  const isRot = track._pathCode === PATH_ROTATION;
  const interp = track._interpCode;

  // Clamp to boundary keyframes (glTF 2.0 specification)
  if (n === 1 || time <= times[0]) {
    const srcOff = interp === INTERP_CUBICSPLINE ? stride : 0;
    for (let k = 0; k < stride; k++) dst[outOff + k] = values[srcOff + k];
    if (isRot) normalizeQuatOffset(dst, outOff);
    return dst;
  }

  const last = n - 1;
  if (time >= times[last]) {
    const srcOff = interp === INTERP_CUBICSPLINE ? (last * 3 + 1) * stride : last * stride;
    for (let k = 0; k < stride; k++) dst[outOff + k] = values[srcOff + k];
    if (isRot) normalizeQuatOffset(dst, outOff);
    return dst;
  }

  const i0 = findKeyframeIndex(times, n, time);
  const i1 = i0 + 1;
  const t0 = times[i0];
  const t1 = times[i1];
  const dt = t1 - t0;

  if (interp === INTERP_STEP || dt <= 1e-12) {
    const srcOff = interp === INTERP_CUBICSPLINE ? (i0 * 3 + 1) * stride : i0 * stride;
    for (let k = 0; k < stride; k++) dst[outOff + k] = values[srcOff + k];
    if (isRot) normalizeQuatOffset(dst, outOff);
    return dst;
  }

  const alpha = (time - t0) / dt;

  if (interp === INTERP_LINEAR) {
    const o0 = i0 * stride;
    const o1 = i1 * stride;
    if (isRot) {
      slerpOffset(values, o0, values, o1, alpha, dst, outOff);
    } else {
      for (let k = 0; k < stride; k++) {
        const v0 = values[o0 + k];
        dst[outOff + k] = v0 + (values[o1 + k] - v0) * alpha;
      }
    }
    return dst;
  }

  // INTERP_CUBICSPLINE (glTF 2.0 Appendix C cubic Hermite spline)
  // Each keyframe packs [inTangent(stride), value(stride), outTangent(stride)]
  const s = alpha;
  const s2 = s * s;
  const s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1;
  const h10 = (s3 - 2 * s2 + s) * dt;
  const h01 = -2 * s3 + 3 * s2;
  const h11 = (s3 - s2) * dt;

  const v0Off = (i0 * 3 + 1) * stride;
  const b0Off = (i0 * 3 + 2) * stride;
  const a1Off = (i1 * 3 + 0) * stride;
  const v1Off = (i1 * 3 + 1) * stride;

  for (let k = 0; k < stride; k++) {
    dst[outOff + k] =
      h00 * values[v0Off + k] +
      h10 * values[b0Off + k] +
      h01 * values[v1Off + k] +
      h11 * values[a1Off + k];
  }
  if (isRot) normalizeQuatOffset(dst, outOff);
  return dst;
}

/**
 * Create an immutable animation clip with O(log N) binary search keyframe sampling.
 *
 * @param {string} name
 * @param {Array<{
 *   target: number | string,
 *   path: 'translation' | 'rotation' | 'scale' | 'weights',
 *   interpolation?: 'LINEAR' | 'STEP' | 'CUBICSPLINE',
 *   times: Float32Array | number[],
 *   values: Float32Array | number[]
 * }>} tracks
 */
export function createAnimationClip(name, tracks = []) {
  let duration = 0;
  const normalizedTracks = new Array(tracks.length);

  for (let i = 0; i < tracks.length; i++) {
    const raw = tracks[i];
    const pathCode = parsePathCode(raw.path);
    const interpCode = parseInterpCode(raw.interpolation);
    const times = raw.times instanceof Float32Array ? raw.times : new Float32Array(raw.times ?? []);
    const values = raw.values instanceof Float32Array ? raw.values : new Float32Array(raw.values ?? []);
    const n = times.length;
    const mult = interpCode === INTERP_CUBICSPLINE ? 3 : 1;

    let stride;
    if (pathCode === PATH_TRANSLATION || pathCode === PATH_SCALE) {
      stride = 3;
    } else if (pathCode === PATH_ROTATION) {
      stride = 4;
    } else {
      if (raw.stride !== undefined) {
        stride = raw.stride;
      } else if (n > 0) {
        const denom = n * mult;
        if (values.length < denom || values.length % denom !== 0) {
          throw new Error(
            `Animation clip "${name}" track[${i}] (weights) has ${values.length} values for ${n} keyframes (${canonicalInterpName(interpCode)}; must be a positive multiple of ${denom})`,
          );
        }
        stride = values.length / denom;
      } else {
        stride = 0;
      }
    }

    if (n > 0) {
      const expected = n * stride * mult;
      if (values.length < expected) {
        throw new Error(
          `Animation clip "${name}" track[${i}] (${canonicalPathName(pathCode)}, ${canonicalInterpName(interpCode)}) has ${values.length} values for ${n} keyframes (expected at least ${expected})`,
        );
      }
      const endTime = times[n - 1];
      if (endTime > duration) duration = endTime;
    }

    const target = raw.target ?? raw.targetNodeName ?? raw.targetNode;
    const normTrack = {
      target,
      path: canonicalPathName(pathCode),
      interpolation: canonicalInterpName(interpCode),
      times,
      values,
      stride,
      _pathCode: pathCode,
      _interpCode: interpCode,
    };
    if (raw.targetNode !== undefined) normTrack.targetNode = raw.targetNode;
    if (raw.targetNodeName !== undefined) normTrack.targetNodeName = raw.targetNodeName;
    normalizedTracks[i] = normTrack;
  }

  return {
    name: String(name ?? 'clip'),
    duration,
    tracks: normalizedTracks,
    sampleTrack(trackOrIndex, time, out = null, outOff = 0) {
      const tr = typeof trackOrIndex === 'number' ? normalizedTracks[trackOrIndex] : trackOrIndex;
      if (!tr) return out;
      return sampleTrack(tr, time, out, outOff);
    },
    sample(time) {
      const results = new Array(normalizedTracks.length);
      for (let i = 0; i < normalizedTracks.length; i++) {
        const tr = normalizedTracks[i];
        results[i] = {
          target: tr.target,
          path: tr.path,
          value: sampleTrack(tr, time),
        };
      }
      return results;
    },
  };
}

// ============================================================================
// 3. Animation Mixer (Multi-Clip Blend Tree, CrossFade, Zero-GC Hot Update)
// ============================================================================

function normalizeLoopMode(loop) {
  if (loop === undefined || loop === true || loop === 'repeat') return 'repeat';
  if (loop === false || loop === 'once' || loop === 'clamp') return 'once';
  if (loop === 'pingpong') return 'pingpong';
  throw new Error(`Unsupported animation loop mode: "${loop}" (expected 'repeat', 'once', 'pingpong', or boolean)`);
}

function isSkeletonLike(x) {
  return Boolean(
    x &&
    typeof x === 'object' &&
    typeof x.update === 'function' &&
    x.jointMatrices instanceof Float32Array &&
    x.localPos instanceof Float32Array &&
    x.localRot instanceof Float32Array &&
    x.localScale instanceof Float32Array
  );
}

/**
 * Create a zero-GC multi-clip animation mixer driving a skeleton, morph weights,
 * and/or arbitrary transformable scene objects.
 */
export function createAnimationMixer(skeletonOrTargets = null) {
  let skeleton = null;
  let morphWeights = null;
  const objectEntries = [];
  const objectNameToIndex = new Map();
  const nodeIndexToObject = new Map();

  function registerObjectTarget(obj, explicitName = null) {
    if (!obj || typeof obj !== 'object') return;
    const idx = objectEntries.length;
    const name = explicitName ?? obj.id ?? obj.name ?? `target_${idx}`;
    const tr = obj.transform ?? obj;

    // Ensure mutable typed/array slots exist once at registration (zero GC in update)
    const posArr = tr.pos ?? tr.translation ?? (tr.pos = [0, 0, 0]);
    const scaleArr = tr.scale ?? (tr.scale = [1, 1, 1]);
    let rotArr;
    let rotIsQuat = true;
    if (tr.quat && tr.quat.length === 4) {
      rotArr = tr.quat;
    } else if (tr.rot && tr.rot.length === 4) {
      rotArr = tr.rot;
    } else if (tr.rotation && tr.rotation.length === 4) {
      rotArr = tr.rotation;
    } else if (obj.transform) {
      // Gelatin scene entry: store quaternion on transform.quat
      const e = tr.rot ?? [0, 0, 0];
      tr.quat = eulerToQuat(e[0] ?? 0, e[1] ?? 0, e[2] ?? 0);
      rotArr = tr.quat;
    } else {
      const e = tr.rot ?? [0, 0, 0];
      rotArr = tr.quat = eulerToQuat(e[0] ?? 0, e[1] ?? 0, e[2] ?? 0);
    }

    const mwArr = obj.morphWeights instanceof Float32Array ? obj.morphWeights : null;
    const mwLen = mwArr ? mwArr.length : 0;
    const entry = {
      index: idx,
      name,
      obj,
      tr,
      posArr,
      rotArr,
      rotIsQuat,
      scaleArr,
      matrix: obj.matrix instanceof Float32Array && obj.matrix.length >= 16 ? obj.matrix : null,
      morphWeights: mwArr,
      defaultMorphWeights: mwArr ? new Float32Array(mwArr) : null,
      accumMorph: mwLen > 0 ? new Float32Array(mwLen) : null,
      accumMorphW: mwLen > 0 ? new Float32Array(mwLen) : null,
      hasMorphBinding: false,
    };
    objectEntries.push(entry);
    if (!objectNameToIndex.has(name)) objectNameToIndex.set(name, idx);
    const nodeIdx = obj.nodeIndex ?? obj.index;
    if (typeof nodeIdx === 'number' && !nodeIndexToObject.has(nodeIdx)) {
      nodeIndexToObject.set(nodeIdx, idx);
    }
  }

  if (isSkeletonLike(skeletonOrTargets)) {
    skeleton = skeletonOrTargets;
    if (skeletonOrTargets.morphWeights instanceof Float32Array) {
      morphWeights = skeletonOrTargets.morphWeights;
    }
  } else if (Array.isArray(skeletonOrTargets)) {
    for (let i = 0; i < skeletonOrTargets.length; i++) {
      registerObjectTarget(skeletonOrTargets[i]);
    }
  } else if (skeletonOrTargets instanceof Map) {
    for (const [k, v] of skeletonOrTargets.entries()) {
      registerObjectTarget(v, String(k));
    }
  } else if (skeletonOrTargets && typeof skeletonOrTargets === 'object') {
    const cfg = skeletonOrTargets;
    const isConfigEnvelope =
      'skeleton' in cfg ||
      'morphWeights' in cfg ||
      'morphTargetCount' in cfg ||
      'targets' in cfg ||
      'nodes' in cfg ||
      'objects' in cfg;

    if (isConfigEnvelope) {
      if (isSkeletonLike(cfg.skeleton)) skeleton = cfg.skeleton;
      if (cfg.morphWeights instanceof Float32Array) {
        morphWeights = cfg.morphWeights;
      } else if (typeof cfg.morphTargetCount === 'number' && cfg.morphTargetCount > 0) {
        morphWeights = new Float32Array(cfg.morphTargetCount);
      }
      const rawTargets = cfg.targets ?? cfg.nodes ?? cfg.objects;
      if (Array.isArray(rawTargets)) {
        for (let i = 0; i < rawTargets.length; i++) registerObjectTarget(rawTargets[i]);
      } else if (rawTargets instanceof Map) {
        for (const [k, v] of rawTargets.entries()) registerObjectTarget(v, String(k));
      } else if (rawTargets && typeof rawTargets === 'object') {
        const keys = Object.keys(rawTargets);
        for (let i = 0; i < keys.length; i++) registerObjectTarget(rawTargets[keys[i]], keys[i]);
      }
    } else if ('pos' in cfg || 'translation' in cfg || 'rot' in cfg || 'quat' in cfg || 'transform' in cfg) {
      registerObjectTarget(cfg, cfg.id ?? cfg.name ?? 'root');
    } else {
      const keys = Object.keys(cfg);
      for (let i = 0; i < keys.length; i++) registerObjectTarget(cfg[keys[i]], keys[i]);
    }
  }

  // Pre-allocate skeleton blend accumulators (zero GC in update)
  const jCount = skeleton ? skeleton.jointCount : 0;
  const accumPos = new Float32Array(jCount * 3);
  const accumPosW = new Float32Array(jCount);
  const accumRot = new Float32Array(jCount * 4);
  const accumRotW = new Float32Array(jCount);
  const accumScale = new Float32Array(jCount * 3);
  const accumScaleW = new Float32Array(jCount);

  // Pre-allocate object target bind poses and blend accumulators
  const oCount = objectEntries.length;
  const objBindPos = new Float32Array(oCount * 3);
  const objBindRot = new Float32Array(oCount * 4);
  const objBindScale = new Float32Array(oCount * 3);
  const objAccumPos = new Float32Array(oCount * 3);
  const objAccumPosW = new Float32Array(oCount);
  const objAccumRot = new Float32Array(oCount * 4);
  const objAccumRotW = new Float32Array(oCount);
  const objAccumScale = new Float32Array(oCount * 3);
  const objAccumScaleW = new Float32Array(oCount);
  const objFinalPos = new Float32Array(oCount * 3);
  const objFinalRot = new Float32Array(oCount * 4);
  const objFinalScale = new Float32Array(oCount * 3);

  for (let i = 0; i < oCount; i++) {
    const e = objectEntries[i];
    objBindPos[i * 3 + 0] = e.posArr[0] ?? 0;
    objBindPos[i * 3 + 1] = e.posArr[1] ?? 0;
    objBindPos[i * 3 + 2] = e.posArr[2] ?? 0;
    writeRotInput(e.rotArr, objBindRot, i * 4);
    objBindScale[i * 3 + 0] = e.scaleArr[0] ?? 1;
    objBindScale[i * 3 + 1] = e.scaleArr[1] ?? 1;
    objBindScale[i * 3 + 2] = e.scaleArr[2] ?? 1;
  }

  // Morph accumulators (sized at init or grown only during addClip, never in update)
  let morphCount = morphWeights ? morphWeights.length : 0;
  let defaultMorphWeights = morphWeights ? new Float32Array(morphWeights) : new Float32Array(0);
  let accumMorph = new Float32Array(morphCount);
  let accumMorphW = new Float32Array(morphCount);
  let sampleScratch = new Float32Array(Math.max(16, morphCount));

  function ensureSampleScratch(count) {
    if (sampleScratch.length < count) {
      sampleScratch = new Float32Array(count);
    }
  }

  function ensureMorphCapacity(count) {
    ensureSampleScratch(count);
    if (count <= morphCount) return;
    const prev = morphWeights;
    const prevDef = defaultMorphWeights;
    morphCount = count;
    morphWeights = new Float32Array(morphCount);
    if (prev) morphWeights.set(prev);
    defaultMorphWeights = new Float32Array(morphCount);
    if (prevDef) defaultMorphWeights.set(prevDef);
    accumMorph = new Float32Array(morphCount);
    accumMorphW = new Float32Array(morphCount);
    updateResult.morphWeights = morphWeights;
  }

  function ensureObjectMorphCapacity(entry, count) {
    ensureSampleScratch(count);
    entry.hasMorphBinding = true;
    const curLen = entry.accumMorph ? entry.accumMorph.length : 0;
    if (count <= curLen) return;
    const prevAcc = entry.accumMorph;
    const prevDef = entry.defaultMorphWeights;
    entry.accumMorph = new Float32Array(count);
    entry.accumMorphW = new Float32Array(count);
    entry.defaultMorphWeights = new Float32Array(count);
    if (prevDef) entry.defaultMorphWeights.set(prevDef);
    else if (entry.morphWeights) entry.defaultMorphWeights.set(entry.morphWeights.subarray(0, Math.min(entry.morphWeights.length, count)));
    if (prevAcc) entry.accumMorph.set(prevAcc);
  }

  const actionsByName = new Map();
  const actionList = [];
  let timeScale = 1;

  // Pre-allocated return envelope (zero GC per frame)
  const activeClips = [];
  const updateResult = {
    jointMatrices: skeleton ? skeleton.jointMatrices : null,
    morphWeights,
    activeClips,
  };

  function normalizeClipIfNeeded(clip) {
    if (!clip || typeof clip !== 'object') {
      throw new Error('addClip requires a valid clip object');
    }
    const tracks = clip.tracks;
    if (!Array.isArray(tracks)) {
      throw new Error('addClip requires a clip with a tracks array');
    }
    let needsNorm = false;
    for (let i = 0; i < tracks.length; i++) {
      const tr = tracks[i];
      if (!tr || typeof tr._pathCode !== 'number' || typeof tr._interpCode !== 'number' || typeof tr.stride !== 'number' || tr.target === undefined) {
        needsNorm = true;
        break;
      }
    }
    if (!needsNorm) return clip;
    return createAnimationClip(clip.name ?? 'clip', tracks);
  }

  function resolveObjectTargetForTrack(tr) {
    if (tr.targetNode !== undefined && nodeIndexToObject.has(tr.targetNode)) {
      return nodeIndexToObject.get(tr.targetNode);
    }
    if (typeof tr.target === 'number') {
      const idx = tr.target | 0;
      if (idx >= 0 && idx < oCount) return idx;
    } else if (typeof tr.target === 'string' && objectNameToIndex.has(tr.target)) {
      return objectNameToIndex.get(tr.target);
    }
    if (typeof tr.targetNodeName === 'string' && objectNameToIndex.has(tr.targetNodeName)) {
      return objectNameToIndex.get(tr.targetNodeName);
    }
    return -1;
  }

  function compileBindings(clip, actionName) {
    const bindings = [];
    const tracks = clip.tracks;
    let firstUnmatched = null;
    for (let i = 0; i < tracks.length; i++) {
      const tr = tracks[i];
      if (tr._pathCode === PATH_WEIGHTS) {
        const objIdx = resolveObjectTargetForTrack(tr);
        if (objIdx >= 0 && objectEntries[objIdx].morphWeights) {
          ensureObjectMorphCapacity(objectEntries[objIdx], tr.stride);
          bindings.push({
            track: tr,
            targetKind: TARGET_MORPH,
            targetIndex: objIdx,
            pathCode: PATH_WEIGHTS,
          });
        } else {
          ensureMorphCapacity(tr.stride);
          bindings.push({
            track: tr,
            targetKind: TARGET_MORPH,
            targetIndex: -1,
            pathCode: PATH_WEIGHTS,
          });
        }
        continue;
      }

      // Resolve against skeleton first (by glTF nodeIndex if available, else joint name/index), then object targets
      let resolvedJoint = -1;
      if (skeleton) {
        if (tr.targetNode !== undefined && typeof skeleton.resolveNodeIndex === 'function') {
          resolvedJoint = skeleton.resolveNodeIndex(tr.targetNode);
        }
        if (resolvedJoint < 0) resolvedJoint = skeleton.resolveJoint(tr.target);
        if (resolvedJoint < 0 && typeof tr.targetNodeName === 'string') {
          resolvedJoint = skeleton.resolveJoint(tr.targetNodeName);
        }
      }
      if (resolvedJoint >= 0) {
        bindings.push({
          track: tr,
          targetKind: TARGET_JOINT,
          targetIndex: resolvedJoint,
          pathCode: tr._pathCode,
        });
        continue;
      }

      const resolvedObj = resolveObjectTargetForTrack(tr);
      if (resolvedObj >= 0) {
        bindings.push({
          track: tr,
          targetKind: TARGET_OBJECT,
          targetIndex: resolvedObj,
          pathCode: tr._pathCode,
        });
        continue;
      }

      if (firstUnmatched === null) firstUnmatched = tr.target ?? tr.targetNodeName ?? tr.targetNode;
    }

    if (tracks.length > 0 && bindings.length === 0) {
      console.warn(
        `[Gelatin4/anim] Clip "${actionName}" bound 0/${tracks.length} tracks (e.g. unmatched target ${JSON.stringify(firstUnmatched)}). Check joint/node names or skeleton descriptors.`,
      );
    }
    return bindings;
  }

  function addClip(clip, alias = null) {
    const normClip = normalizeClipIfNeeded(clip);
    const actionName = (typeof alias === 'string' && alias.length > 0) ? alias : normClip.name;
    if (!actionName) throw new Error('addClip requires a clip with a name or an explicit alias');

    const bindings = compileBindings(normClip, actionName);
    const existing = actionsByName.get(actionName);
    if (existing) {
      console.warn(
        `[Gelatin4/anim] Animation clip "${actionName}" already exists on this mixer and is being overwritten. Pass a unique alias to addClip(clip, alias) to keep both.`,
      );
      existing.clip = normClip;
      existing.bindings = bindings;
      return existing;
    }
    const action = {
      name: actionName,
      clip: normClip,
      bindings,
      active: false,
      paused: false,
      time: 0,
      _phase: 0,
      _lastFoldedTime: 0,
      weight: 0,
      speed: 1,
      loop: 'repeat',
      direction: 1,
      fading: false,
      fadeStartWeight: 0,
      fadeTargetWeight: 0,
      fadeElapsed: 0,
      fadeDuration: 0,
      stopOnFadeEnd: false,
    };
    actionsByName.set(actionName, action);
    actionList.push(action);
    return action;
  }

  function getAction(nameOrClip) {
    if (typeof nameOrClip === 'string') {
      const a = actionsByName.get(nameOrClip);
      if (!a) throw new Error(`Animation clip "${nameOrClip}" is not registered on this mixer`);
      return a;
    }
    if (nameOrClip && typeof nameOrClip === 'object' && nameOrClip.name) {
      return actionsByName.get(nameOrClip.name) ?? addClip(nameOrClip);
    }
    throw new Error('Expected clip name or clip object');
  }

  function play(name, opts = {}) {
    const action = getAction(name);
    action.active = true;
    action.paused = false;
    action.loop = normalizeLoopMode(opts.loop ?? 'repeat');
    action.weight = Math.max(0, opts.weight ?? 1);
    action.speed = opts.speed ?? 1;
    action.time = opts.time ?? 0;
    action._phase = action.time;
    action._lastFoldedTime = action.time;
    action.direction = 1;
    action.fading = false;
    action.stopOnFadeEnd = false;
    return action;
  }

  function crossFadeTo(name, fadeDuration = 0.25, opts = {}) {
    const target = getAction(name);
    const dur = Math.max(0, fadeDuration);
    const targetWeight = Math.max(0, opts.weight ?? 1);

    if (dur <= 0) {
      const wasActive = target.active;
      for (let i = 0; i < actionList.length; i++) {
        const a = actionList[i];
        if (a !== target) {
          a.active = false;
          a.weight = 0;
          a.fading = false;
          a.stopOnFadeEnd = false;
        }
      }
      target.active = true;
      target.paused = false;
      if (opts.loop !== undefined) target.loop = normalizeLoopMode(opts.loop);
      if (opts.speed !== undefined) target.speed = opts.speed;
      if (opts.time !== undefined) {
        target.time = opts.time;
        target._phase = target.time;
        target._lastFoldedTime = target.time;
      } else if (!wasActive) {
        target.time = 0;
        target._phase = 0;
        target._lastFoldedTime = 0;
        target.direction = 1;
      }
      target.weight = targetWeight;
      target.fading = false;
      target.stopOnFadeEnd = false;
      return target;
    }

    // Fade out all other currently active clips
    for (let i = 0; i < actionList.length; i++) {
      const a = actionList[i];
      if (a !== target && a.active) {
        a.fading = true;
        a.fadeStartWeight = a.weight;
        a.fadeTargetWeight = 0;
        a.fadeElapsed = 0;
        a.fadeDuration = dur;
        a.stopOnFadeEnd = true;
      }
    }

    // Fade in target clip
    if (!target.active) {
      target.time = opts.time ?? 0;
      target._phase = target.time;
      target._lastFoldedTime = target.time;
      target.direction = 1;
      target.weight = 0;
    } else if (opts.time !== undefined) {
      target.time = opts.time;
      target._phase = target.time;
      target._lastFoldedTime = target.time;
    }
    target.active = true;
    target.paused = false;
    if (opts.loop !== undefined) target.loop = normalizeLoopMode(opts.loop);
    if (opts.speed !== undefined) target.speed = opts.speed;
    target.fading = true;
    target.fadeStartWeight = target.weight;
    target.fadeTargetWeight = targetWeight;
    target.fadeElapsed = 0;
    target.fadeDuration = dur;
    target.stopOnFadeEnd = false;
    return target;
  }

  function stop(name = null) {
    if (name == null) {
      for (let i = 0; i < actionList.length; i++) {
        const a = actionList[i];
        a.active = false;
        a.weight = 0;
        a.time = 0;
        a._phase = 0;
        a._lastFoldedTime = 0;
        a.fading = false;
        a.stopOnFadeEnd = false;
      }
      return;
    }
    const action = actionsByName.get(name);
    if (action) {
      action.active = false;
      action.weight = 0;
      action.time = 0;
      action._phase = 0;
      action._lastFoldedTime = 0;
      action.fading = false;
      action.stopOnFadeEnd = false;
    }
  }

  function setWeight(name, w) {
    const action = getAction(name);
    action.weight = Math.max(0, w);
    action.fading = false;
    action.stopOnFadeEnd = false;
  }

  function setTimeScale(s) {
    timeScale = Number.isFinite(s) ? s : 1;
  }

  function advanceActionTime(action, scaledDt) {
    const dur = action.clip.duration;
    if (dur <= 0) {
      action.time = 0;
      action._phase = 0;
      action._lastFoldedTime = 0;
      return;
    }
    const mode = action.loop;
    if (mode === 'pingpong') {
      const period = dur * 2;
      if (action.time !== action._lastFoldedTime) {
        action._phase = action.direction < 0 ? period - action.time : action.time;
      }
      let phase = action._phase + scaledDt * action.speed;
      phase = ((phase % period) + period) % period;
      action._phase = phase;
      if (phase <= dur) {
        action.time = phase;
        action.direction = 1;
      } else {
        action.time = period - phase;
        action.direction = -1;
      }
      action._lastFoldedTime = action.time;
      return;
    }

    let t = action.time + scaledDt * action.speed;
    if (mode === 'repeat') {
      action.time = ((t % dur) + dur) % dur;
    } else {
      // 'once' — clamp cleanly at ends
      action.time = t < 0 ? 0 : t > dur ? dur : t;
    }
    action._phase = action.time;
    action._lastFoldedTime = action.time;
  }

  // Hot per-frame blend update — strictly ZERO heap allocations!
  function update(dt = 0) {
    const safeDt = Number.isFinite(dt) ? dt : 0;
    const scaledDt = safeDt * timeScale;
    const absFadeDt = Math.abs(scaledDt);

    // 1. Reset accumulators in-place
    if (jCount > 0) {
      accumPos.fill(0);
      accumPosW.fill(0);
      accumRotW.fill(0);
      accumScale.fill(0);
      accumScaleW.fill(0);
    }
    if (oCount > 0) {
      objAccumPos.fill(0);
      objAccumPosW.fill(0);
      objAccumRotW.fill(0);
      objAccumScale.fill(0);
      objAccumScaleW.fill(0);
      for (let oi = 0; oi < oCount; oi++) {
        const e = objectEntries[oi];
        if (e.accumMorph) {
          e.accumMorph.fill(0);
          e.accumMorphW.fill(0);
        }
      }
    }
    if (morphCount > 0) {
      accumMorph.fill(0);
      accumMorphW.fill(0);
    }

    activeClips.length = 0;

    // 2. Advance fades & playback times, sample tracks, and accumulate weighted blends
    for (let ai = 0; ai < actionList.length; ai++) {
      const action = actionList[ai];
      if (!action.active) continue;

      if (action.fading) {
        action.fadeElapsed += absFadeDt;
        const f = action.fadeDuration > 0 ? Math.min(1, action.fadeElapsed / action.fadeDuration) : 1;
        action.weight = action.fadeStartWeight + (action.fadeTargetWeight - action.fadeStartWeight) * f;
        if (f >= 1) {
          action.fading = false;
          action.weight = action.fadeTargetWeight;
          if (action.stopOnFadeEnd && action.weight <= 0) {
            action.active = false;
            action.stopOnFadeEnd = false;
            continue;
          }
        }
      }

      if (!action.paused) {
        advanceActionTime(action, scaledDt);
      }

      const w = action.weight;
      if (w <= 0) continue;

      activeClips.push(action.name);

      const bindings = action.bindings;
      const t = action.time;
      for (let bi = 0; bi < bindings.length; bi++) {
        const b = bindings[bi];
        const tr = b.track;
        sampleTrack(tr, t, sampleScratch, 0);

        if (b.targetKind === TARGET_JOINT) {
          const j = b.targetIndex;
          const pCode = b.pathCode;
          if (pCode === PATH_TRANSLATION) {
            const o = j * 3;
            accumPos[o]     += sampleScratch[0] * w;
            accumPos[o + 1] += sampleScratch[1] * w;
            accumPos[o + 2] += sampleScratch[2] * w;
            accumPosW[j]    += w;
          } else if (pCode === PATH_ROTATION) {
            const o = j * 4;
            const prevW = accumRotW[j];
            if (prevW === 0) {
              accumRot[o]     = sampleScratch[0];
              accumRot[o + 1] = sampleScratch[1];
              accumRot[o + 2] = sampleScratch[2];
              accumRot[o + 3] = sampleScratch[3];
              accumRotW[j]    = w;
            } else {
              const newW = prevW + w;
              slerpOffset(accumRot, o, sampleScratch, 0, w / newW, accumRot, o);
              accumRotW[j] = newW;
            }
          } else if (pCode === PATH_SCALE) {
            const o = j * 3;
            accumScale[o]     += sampleScratch[0] * w;
            accumScale[o + 1] += sampleScratch[1] * w;
            accumScale[o + 2] += sampleScratch[2] * w;
            accumScaleW[j]    += w;
          }
        } else if (b.targetKind === TARGET_OBJECT) {
          const oi = b.targetIndex;
          const pCode = b.pathCode;
          if (pCode === PATH_TRANSLATION) {
            const o = oi * 3;
            objAccumPos[o]     += sampleScratch[0] * w;
            objAccumPos[o + 1] += sampleScratch[1] * w;
            objAccumPos[o + 2] += sampleScratch[2] * w;
            objAccumPosW[oi]   += w;
          } else if (pCode === PATH_ROTATION) {
            const o = oi * 4;
            const prevW = objAccumRotW[oi];
            if (prevW === 0) {
              objAccumRot[o]     = sampleScratch[0];
              objAccumRot[o + 1] = sampleScratch[1];
              objAccumRot[o + 2] = sampleScratch[2];
              objAccumRot[o + 3] = sampleScratch[3];
              objAccumRotW[oi]   = w;
            } else {
              const newW = prevW + w;
              slerpOffset(objAccumRot, o, sampleScratch, 0, w / newW, objAccumRot, o);
              objAccumRotW[oi] = newW;
            }
          } else if (pCode === PATH_SCALE) {
            const o = oi * 3;
            objAccumScale[o]     += sampleScratch[0] * w;
            objAccumScale[o + 1] += sampleScratch[1] * w;
            objAccumScale[o + 2] += sampleScratch[2] * w;
            objAccumScaleW[oi]   += w;
          }
        } else if (b.targetKind === TARGET_MORPH) {
          const stride = tr.stride;
          if (b.targetIndex >= 0) {
            const e = objectEntries[b.targetIndex];
            const ea = e.accumMorph;
            const ew = e.accumMorphW;
            const len = Math.min(stride, ea.length);
            for (let m = 0; m < len; m++) {
              ea[m] += sampleScratch[m] * w;
              ew[m] += w;
            }
          } else {
            const len = Math.min(stride, accumMorph.length);
            for (let m = 0; m < len; m++) {
              accumMorph[m]  += sampleScratch[m] * w;
              accumMorphW[m] += w;
            }
          }
        }
      }
    }

    // 3. Finalize skeleton joint poses & recompute skinning matrices
    if (skeleton) {
      const bindPos = skeleton.bindPos;
      const bindRot = skeleton.bindRot;
      const bindScale = skeleton.bindScale;
      const localPos = skeleton.localPos;
      const localRot = skeleton.localRot;
      const localScale = skeleton.localScale;

      for (let j = 0; j < jCount; j++) {
        const o3 = j * 3;
        const o4 = j * 4;

        // Translation
        const pw = accumPosW[j];
        if (pw <= 0) {
          localPos[o3]     = bindPos[o3];
          localPos[o3 + 1] = bindPos[o3 + 1];
          localPos[o3 + 2] = bindPos[o3 + 2];
        } else if (pw < 1) {
          const rem = 1 - pw;
          localPos[o3]     = accumPos[o3]     + bindPos[o3]     * rem;
          localPos[o3 + 1] = accumPos[o3 + 1] + bindPos[o3 + 1] * rem;
          localPos[o3 + 2] = accumPos[o3 + 2] + bindPos[o3 + 2] * rem;
        } else {
          const inv = 1 / pw;
          localPos[o3]     = accumPos[o3]     * inv;
          localPos[o3 + 1] = accumPos[o3 + 1] * inv;
          localPos[o3 + 2] = accumPos[o3 + 2] * inv;
        }

        // Rotation (shortest-path slerp with bind pose when partial weight < 1)
        const rw = accumRotW[j];
        if (rw <= 0) {
          localRot[o4]     = bindRot[o4];
          localRot[o4 + 1] = bindRot[o4 + 1];
          localRot[o4 + 2] = bindRot[o4 + 2];
          localRot[o4 + 3] = bindRot[o4 + 3];
        } else if (rw < 1) {
          slerpOffset(bindRot, o4, accumRot, o4, rw, localRot, o4);
        } else {
          localRot[o4]     = accumRot[o4];
          localRot[o4 + 1] = accumRot[o4 + 1];
          localRot[o4 + 2] = accumRot[o4 + 2];
          localRot[o4 + 3] = accumRot[o4 + 3];
        }

        // Scale
        const sw = accumScaleW[j];
        if (sw <= 0) {
          localScale[o3]     = bindScale[o3];
          localScale[o3 + 1] = bindScale[o3 + 1];
          localScale[o3 + 2] = bindScale[o3 + 2];
        } else if (sw < 1) {
          const rem = 1 - sw;
          localScale[o3]     = accumScale[o3]     + bindScale[o3]     * rem;
          localScale[o3 + 1] = accumScale[o3 + 1] + bindScale[o3 + 1] * rem;
          localScale[o3 + 2] = accumScale[o3 + 2] + bindScale[o3 + 2] * rem;
        } else {
          const inv = 1 / sw;
          localScale[o3]     = accumScale[o3]     * inv;
          localScale[o3 + 1] = accumScale[o3 + 1] * inv;
          localScale[o3 + 2] = accumScale[o3 + 2] * inv;
        }
      }

      skeleton.update();
    }

    // 4. Finalize arbitrary object targets in-place
    for (let oi = 0; oi < oCount; oi++) {
      const e = objectEntries[oi];
      const o3 = oi * 3;
      const o4 = oi * 4;

      const pw = objAccumPosW[oi];
      if (pw <= 0) {
        objFinalPos[o3]     = objBindPos[o3];
        objFinalPos[o3 + 1] = objBindPos[o3 + 1];
        objFinalPos[o3 + 2] = objBindPos[o3 + 2];
      } else if (pw < 1) {
        const rem = 1 - pw;
        objFinalPos[o3]     = objAccumPos[o3]     + objBindPos[o3]     * rem;
        objFinalPos[o3 + 1] = objAccumPos[o3 + 1] + objBindPos[o3 + 1] * rem;
        objFinalPos[o3 + 2] = objAccumPos[o3 + 2] + objBindPos[o3 + 2] * rem;
      } else {
        const inv = 1 / pw;
        objFinalPos[o3]     = objAccumPos[o3]     * inv;
        objFinalPos[o3 + 1] = objAccumPos[o3 + 1] * inv;
        objFinalPos[o3 + 2] = objAccumPos[o3 + 2] * inv;
      }

      const rw = objAccumRotW[oi];
      if (rw <= 0) {
        objFinalRot[o4]     = objBindRot[o4];
        objFinalRot[o4 + 1] = objBindRot[o4 + 1];
        objFinalRot[o4 + 2] = objBindRot[o4 + 2];
        objFinalRot[o4 + 3] = objBindRot[o4 + 3];
      } else if (rw < 1) {
        slerpOffset(objBindRot, o4, objAccumRot, o4, rw, objFinalRot, o4);
      } else {
        objFinalRot[o4]     = objAccumRot[o4];
        objFinalRot[o4 + 1] = objAccumRot[o4 + 1];
        objFinalRot[o4 + 2] = objAccumRot[o4 + 2];
        objFinalRot[o4 + 3] = objAccumRot[o4 + 3];
      }

      const sw = objAccumScaleW[oi];
      if (sw <= 0) {
        objFinalScale[o3]     = objBindScale[o3];
        objFinalScale[o3 + 1] = objBindScale[o3 + 1];
        objFinalScale[o3 + 2] = objBindScale[o3 + 2];
      } else if (sw < 1) {
        const rem = 1 - sw;
        objFinalScale[o3]     = objAccumScale[o3]     + objBindScale[o3]     * rem;
        objFinalScale[o3 + 1] = objAccumScale[o3 + 1] + objBindScale[o3 + 1] * rem;
        objFinalScale[o3 + 2] = objAccumScale[o3 + 2] + objBindScale[o3 + 2] * rem;
      } else {
        const inv = 1 / sw;
        objFinalScale[o3]     = objAccumScale[o3]     * inv;
        objFinalScale[o3 + 1] = objAccumScale[o3 + 1] * inv;
        objFinalScale[o3 + 2] = objAccumScale[o3 + 2] * inv;
      }

      e.posArr[0] = objFinalPos[o3];
      e.posArr[1] = objFinalPos[o3 + 1];
      e.posArr[2] = objFinalPos[o3 + 2];
      e.rotArr[0] = objFinalRot[o4];
      e.rotArr[1] = objFinalRot[o4 + 1];
      e.rotArr[2] = objFinalRot[o4 + 2];
      e.rotArr[3] = objFinalRot[o4 + 3];
      e.scaleArr[0] = objFinalScale[o3];
      e.scaleArr[1] = objFinalScale[o3 + 1];
      e.scaleArr[2] = objFinalScale[o3 + 2];

      if (e.matrix) {
        composeTRSOffset(objFinalPos, o3, objFinalRot, o4, objFinalScale, o3, e.matrix, 0);
      }
    }

    // 5. Finalize morph target weights (per-object independent accumulators + shared fallback preserving defaults)
    let anySharedMorphWritten = false;
    if (morphCount > 0 && morphWeights) {
      for (let m = 0; m < morphCount; m++) {
        const mw = accumMorphW[m];
        if (mw <= 0) {
          morphWeights[m] = defaultMorphWeights[m];
        } else if (mw < 1) {
          morphWeights[m] = accumMorph[m] + defaultMorphWeights[m] * (1 - mw);
          anySharedMorphWritten = true;
        } else {
          morphWeights[m] = accumMorph[m] / mw;
          anySharedMorphWritten = true;
        }
      }
    }
    for (let oi = 0; oi < oCount; oi++) {
      const e = objectEntries[oi];
      const mwTarget = e.morphWeights;
      if (!mwTarget) continue;
      if (e.hasMorphBinding && e.accumMorph) {
        const ea = e.accumMorph;
        const ew = e.accumMorphW;
        const ed = e.defaultMorphWeights;
        const len = Math.min(mwTarget.length, ea.length);
        for (let m = 0; m < len; m++) {
          const mw = ew[m];
          if (mw <= 0) mwTarget[m] = ed ? ed[m] : 0;
          else if (mw < 1) mwTarget[m] = ea[m] + (ed ? ed[m] : 0) * (1 - mw);
          else mwTarget[m] = ea[m] / mw;
        }
      } else if (anySharedMorphWritten && morphWeights) {
        const len = Math.min(mwTarget.length, morphCount);
        for (let m = 0; m < len; m++) mwTarget[m] = morphWeights[m];
      }
    }

    updateResult.morphWeights = morphWeights;
    return updateResult;
  }

  return {
    skeleton,
    get morphWeights() { return morphWeights; },
    get timeScale() { return timeScale; },
    addClip,
    play,
    crossFadeTo,
    stop,
    setWeight,
    setTimeScale,
    getAction(name) { return actionsByName.get(name) ?? null; },
    update,
  };
}

// ============================================================================
// 4. Analytical Law-of-Cosines 2-Bone IK Solver (C1 Smooth Reach Clamping)
// ============================================================================

/**
 * Exact analytical law-of-cosines 2-bone inverse kinematics solver with smooth reach clamping.
 * Never NaNs or hyperextends, and returns local-hierarchy-ready `upperQuat` & `lowerQuat`
 * such that rotating `(midPos - rootPos)` by `upperQuat` produces `solvedMid - rootPos` and
 * rotating `(endPos - midPos)` by `quatMultiply(upperQuat, lowerQuat)` produces `solvedEnd - solvedMid`.
 *
 * @param {number[] | Float32Array} rootPos
 * @param {number[] | Float32Array} midPos
 * @param {number[] | Float32Array} endPos
 * @param {number[] | Float32Array} targetPos
 * @param {number[] | Float32Array | null} [polePos=null]
 */
export function solveTwoBoneIK(rootPos, midPos, endPos, targetPos, polePos = null) {
  const ax = rootPos[0], ay = rootPos[1], az = rootPos[2];
  const bx = midPos[0],  by = midPos[1],  bz = midPos[2];
  const cx = endPos[0],  cy = endPos[1],  cz = endPos[2];
  const tx = targetPos[0], ty = targetPos[1], tz = targetPos[2];

  const v1x = bx - ax, v1y = by - ay, v1z = bz - az;
  const v2x = cx - bx, v2y = cy - by, v2z = cz - bz;
  const L1 = Math.hypot(v1x, v1y, v1z);
  const L2 = Math.hypot(v2x, v2y, v2z);

  if (L1 < EPS || L2 < EPS) {
    return {
      midPos: [bx, by, bz],
      endPos: [cx, cy, cz],
      upperQuat: [0, 0, 0, 1],
      lowerQuat: [0, 0, 0, 1],
      reached: false,
    };
  }

  const d1 = [v1x / L1, v1y / L1, v1z / L1];
  const d2 = [v2x / L2, v2y / L2, v2z / L2];

  // Target vector & raw distance
  let ux = tx - ax, uy = ty - ay, uz = tz - az;
  const dRaw = Math.hypot(ux, uy, uz);

  if (dRaw > EPS) {
    const invD = 1 / dRaw;
    ux *= invD;
    uy *= invD;
    uz *= invD;
  } else {
    // Target coincides with root: fall back smoothly to initial root->end or upper bone direction
    const ex = cx - ax, ey = cy - ay, ez = cz - az;
    const eLen = Math.hypot(ex, ey, ez);
    if (eLen > EPS) {
      ux = ex / eLen; uy = ey / eLen; uz = ez / eLen;
    } else {
      ux = d1[0]; uy = d1[1]; uz = d1[2];
    }
  }

  // C1-smooth reach clamping inside (|L1 - L2|, L1 + L2) so acos never singularities or hyperextends
  const dMin = Math.abs(L1 - L2);
  const dMax = L1 + L2;
  const reachTol = Math.max(1e-4, 1e-4 * dMax);
  const reached = dRaw >= dMin - reachTol && dRaw <= dMax + reachTol;

  const eps = Math.min(1e-5 * dMax, 1e-5);
  const minKnee = dMin + eps;
  const maxKnee = Math.max(minKnee, dMax - eps);
  const halfEps = 0.5 * eps;

  let d;
  if (dRaw > maxKnee) {
    const excess = dRaw - maxKnee;
    d = maxKnee + halfEps * (excess / (excess + halfEps));
  } else if (dRaw < minKnee) {
    const excess = minKnee - dRaw;
    d = minKnee - halfEps * (excess / (excess + halfEps));
  } else {
    d = dRaw;
  }

  // Exact Law of Cosines for angle alpha between target axis u and upper bone
  let cosAlpha = (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d);
  if (cosAlpha > 1) cosAlpha = 1;
  else if (cosAlpha < -1) cosAlpha = -1;
  const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));

  // Build orthonormal bend-plane direction `p` perpendicular to target axis `u`
  let px, py, pz;
  if (polePos) {
    px = polePos[0] - ax;
    py = polePos[1] - ay;
    pz = polePos[2] - az;
  } else {
    px = v1x;
    py = v1y;
    pz = v1z;
  }

  let proj = px * ux + py * uy + pz * uz;
  px -= proj * ux;
  py -= proj * uy;
  pz -= proj * uz;
  let pLen = Math.hypot(px, py, pz);

  // Fallback 1: initial bend direction perpendicular to u
  if (pLen < 1e-6) {
    proj = v1x * ux + v1y * uy + v1z * uz;
    px = v1x - proj * ux;
    py = v1y - proj * uy;
    pz = v1z - proj * uz;
    pLen = Math.hypot(px, py, pz);
  }
  // Fallback 2: guaranteed non-collinear world axis
  if (pLen < 1e-6) {
    const refX = Math.abs(uz) < 0.9 ? 0 : 1;
    const refY = 0;
    const refZ = Math.abs(uz) < 0.9 ? 1 : 0;
    proj = refX * ux + refY * uy + refZ * uz;
    px = refX - proj * ux;
    py = refY - proj * uy;
    pz = refZ - proj * uz;
    pLen = Math.hypot(px, py, pz) || 1;
  }
  px /= pLen;
  py /= pLen;
  pz /= pLen;

  // Solved world-space mid and end positions
  const solvedMid = [
    ax + (L1 * cosAlpha) * ux + (L1 * sinAlpha) * px,
    ay + (L1 * cosAlpha) * uy + (L1 * sinAlpha) * py,
    az + (L1 * cosAlpha) * uz + (L1 * sinAlpha) * pz,
  ];
  const solvedEnd = [
    ax + d * ux,
    ay + d * uy,
    az + d * uz,
  ];

  // Solved unit bone directions
  const nd1 = [
    (solvedMid[0] - ax) / L1,
    (solvedMid[1] - ay) / L1,
    (solvedMid[2] - az) / L1,
  ];
  const nd2 = [
    (solvedEnd[0] - solvedMid[0]) / L2,
    (solvedEnd[1] - solvedMid[1]) / L2,
    (solvedEnd[2] - solvedMid[2]) / L2,
  ];

  // Solved bend-plane normal n' = normalize(u x p)
  const nSolvedX = uy * pz - uz * py;
  const nSolvedY = uz * px - ux * pz;
  const nSolvedZ = ux * py - uy * px;
  const nSolvedLen = Math.hypot(nSolvedX, nSolvedY, nSolvedZ);
  const nSolved = nSolvedLen > EPS
    ? [nSolvedX / nSolvedLen, nSolvedY / nSolvedLen, nSolvedZ / nSolvedLen]
    : null;

  // Upper bone rotation: align rest d1 -> solved nd1 (and preserve bend-plane normal if rest pose was bent)
  let upperQuat = quatFromToUnit(d1, nd1, nSolved);

  const nRestX = d1[1] * d2[2] - d1[2] * d2[1];
  const nRestY = d1[2] * d2[0] - d1[0] * d2[2];
  const nRestZ = d1[0] * d2[1] - d1[1] * d2[0];
  const nRestLen = Math.hypot(nRestX, nRestY, nRestZ);
  if (nRestLen > 1e-5 && nSolved) {
    const nRest = [nRestX / nRestLen, nRestY / nRestLen, nRestZ / nRestLen];
    const nSwung = quatRotateVec3(upperQuat, nRest);
    // Project nSwung orthogonal to nd1 and measure signed twist angle to nSolved
    const dProj = nSwung[0] * nd1[0] + nSwung[1] * nd1[1] + nSwung[2] * nd1[2];
    const sx = nSwung[0] - dProj * nd1[0];
    const sy = nSwung[1] - dProj * nd1[1];
    const sz = nSwung[2] - dProj * nd1[2];
    const sLen = Math.hypot(sx, sy, sz);
    if (sLen > 1e-6) {
      const ux0 = sx / sLen, uy0 = sy / sLen, uz0 = sz / sLen;
      const cosT = Math.max(-1, Math.min(1, ux0 * nSolved[0] + uy0 * nSolved[1] + uz0 * nSolved[2]));
      const cxT = uy0 * nSolved[2] - uz0 * nSolved[1];
      const cyT = uz0 * nSolved[0] - ux0 * nSolved[2];
      const czT = ux0 * nSolved[1] - uy0 * nSolved[0];
      const sinT = cxT * nd1[0] + cyT * nd1[1] + czT * nd1[2];
      const twistAngle = Math.atan2(sinT, cosT);
      if (Math.abs(twistAngle) > 1e-7) {
        upperQuat = quatNormalize(quatMultiply(quatFromAxisAngle(nd1, twistAngle), upperQuat));
      }
    }
  }

  // Lower bone local rotation: satisfies quatRotateVec3(upperQuat * lowerQuat, d2) === nd2
  const invUpper = [-upperQuat[0], -upperQuat[1], -upperQuat[2], upperQuat[3]];
  const localTargetD2 = quatRotateVec3(invUpper, nd2);
  const localHingeAxis = nSolved ? quatRotateVec3(invUpper, nSolved) : null;
  const lowerQuat = quatFromToUnit(d2, localTargetD2, localHingeAxis);

  return {
    midPos: solvedMid,
    endPos: solvedEnd,
    upperQuat,
    lowerQuat,
    reached,
  };
}

/**
 * Solve 2-bone IK directly on a hierarchical `skeleton` and apply the converted
 * local joint rotations to `rootJoint` and `midJoint`, properly honoring arbitrary
 * parent/rest rotations and skeleton root transforms.
 *
 * @param {object} skeleton - Skeleton created by `createSkeleton()`
 * @param {number | string} rootJoint
 * @param {number | string} midJoint
 * @param {number | string} endJoint
 * @param {number[] | Float32Array} targetPos - Target world position
 * @param {number[] | Float32Array | null} [polePos=null] - Optional pole world position
 */
export function applyTwoBoneIK(skeleton, rootJoint, midJoint, endJoint, targetPos, polePos = null) {
  const a = skeleton.resolveJoint(rootJoint);
  const b = skeleton.resolveJoint(midJoint);
  const c = skeleton.resolveJoint(endJoint);
  if (a < 0 || b < 0 || c < 0) {
    throw new Error(`applyTwoBoneIK: unresolved joint(s) (${rootJoint}, ${midJoint}, ${endJoint})`);
  }

  skeleton.update();
  const rootPos = skeleton.getJointWorldPosition(a);
  const midPos = skeleton.getJointWorldPosition(b);
  const endPos = skeleton.getJointWorldPosition(c);

  const ik = solveTwoBoneIK(rootPos, midPos, endPos, targetPos, polePos);

  const worldParentQuat = (jointIdx) => {
    const p = skeleton.parents[jointIdx];
    if (p >= 0) return mat4ToQuatOffset(skeleton.worldMatrices, p * 16);
    // Recover effective root-ancestor rotation (handles both skeleton.rootMatrix and per-root parentWorldMatrix)
    const jWorld = mat4ToQuatOffset(skeleton.worldMatrices, jointIdx * 16);
    const jLocal = [
      skeleton.localRot[jointIdx * 4],
      skeleton.localRot[jointIdx * 4 + 1],
      skeleton.localRot[jointIdx * 4 + 2],
      skeleton.localRot[jointIdx * 4 + 3],
    ];
    return quatNormalize(quatMultiply(jWorld, quatConjugate(jLocal)));
  };

  // Convert upper world-space delta rotation into joint `a`'s local rotation
  const qAParentWorld = worldParentQuat(a);
  const qAWorldOld = mat4ToQuatOffset(skeleton.worldMatrices, a * 16);
  const qBWorldOld = mat4ToQuatOffset(skeleton.worldMatrices, b * 16);
  const upperLocalQuat = quatNormalize(
    quatMultiply(quatConjugate(qAParentWorld), quatMultiply(ik.upperQuat, qAWorldOld)),
  );
  skeleton.setJointPose(a, { rot: upperLocalQuat });
  skeleton.update();

  // Convert lower world-space delta rotation (upperQuat * lowerQuat) into joint `b`'s local rotation
  const qBParentWorldNew = worldParentQuat(b);
  const lowerWorldDelta = quatNormalize(quatMultiply(ik.upperQuat, ik.lowerQuat));
  const lowerLocalQuat = quatNormalize(
    quatMultiply(quatConjugate(qBParentWorldNew), quatMultiply(lowerWorldDelta, qBWorldOld)),
  );
  skeleton.setJointPose(b, { rot: lowerLocalQuat });
  skeleton.update();

  return {
    ...ik,
    upperLocalQuat,
    lowerLocalQuat,
  };
}

// ============================================================================
// 5. Deterministic 4-Bone CPU Linear-Blend Skinning (Matching GPU Vertex LBS)
// ============================================================================

/**
 * Deterministic 4-bone linear-blend skinning of mesh positions and normals.
 * Matches GPU vertex shader LBS for software rendering, hit-testing, and tests.
 *
 * @param {{
 *   positions: Float32Array,
 *   normals?: Float32Array,
 *   joints: Uint16Array | Uint8Array | Uint32Array | number[],
 *   weights: Float32Array | number[],
 *   morphTargets?: Array<{ positions?: Float32Array, normals?: Float32Array }>
 * }} mesh
 * @param {Float32Array | { jointMatrices: Float32Array }} jointMatrices
 * @param {{ positions?: Float32Array, normals?: Float32Array, morphWeights?: Float32Array | number[], computeBounds?: boolean }} [opts]
 */
export function skinMeshCPU(mesh, jointMatrices, opts = {}) {
  const mats = jointMatrices instanceof Float32Array ? jointMatrices : jointMatrices?.jointMatrices;
  if (!mats) throw new Error('skinMeshCPU requires a Float32Array of jointMatrices or a skeleton');

  const srcPos = mesh.positions;
  const srcNrm = mesh.normals ?? null;
  const joints = mesh.joints;
  const weights = mesh.weights;
  const vCount = (srcPos.length / 3) | 0;
  const jointCount = (mats.length / 16) | 0;

  const outPos = opts.positions && opts.positions.length >= vCount * 3
    ? opts.positions
    : new Float32Array(vCount * 3);
  const outNrm = srcNrm
    ? (opts.normals && opts.normals.length >= vCount * 3 ? opts.normals : new Float32Array(vCount * 3))
    : null;

  const morphTargets = mesh.morphTargets ?? mesh.targets;
  const morphWeights = opts.morphWeights ?? null;
  const morphLen = morphTargets && morphWeights ? Math.min(morphTargets.length, morphWeights.length) : 0;

  for (let v = 0; v < vCount; v++) {
    const p3 = v * 3;
    const j4 = v * 4;

    let px = srcPos[p3];
    let py = srcPos[p3 + 1];
    let pz = srcPos[p3 + 2];
    let nx = srcNrm ? srcNrm[p3] : 0;
    let ny = srcNrm ? srcNrm[p3 + 1] : 1;
    let nz = srcNrm ? srcNrm[p3 + 2] : 0;

    // Optional morph target delta accumulation (glTF 2.0: morphs applied before skinning)
    for (let t = 0; t < morphLen; t++) {
      const mw = morphWeights[t];
      if (mw === 0) continue;
      const mt = morphTargets[t];
      const dp = mt?.positions ?? mt?.positionDeltas;
      const dn = mt?.normals ?? mt?.normalDeltas;
      if (dp) {
        px += dp[p3] * mw;
        py += dp[p3 + 1] * mw;
        pz += dp[p3 + 2] * mw;
      }
      if (srcNrm && dn) {
        nx += dn[p3] * mw;
        ny += dn[p3 + 1] * mw;
        nz += dn[p3 + 2] * mw;
      }
    }

    let w0 = weights[j4];
    let w1 = weights[j4 + 1];
    let w2 = weights[j4 + 2];
    let w3 = weights[j4 + 3];

    const j0 = joints[j4];
    const j1 = joints[j4 + 1];
    const j2 = joints[j4 + 2];
    const j3 = joints[j4 + 3];

    // Guard out-of-range joint indices and renormalize active weights
    if (j0 >= jointCount) w0 = 0;
    if (j1 >= jointCount) w1 = 0;
    if (j2 >= jointCount) w2 = 0;
    if (j3 >= jointCount) w3 = 0;

    const wSum = w0 + w1 + w2 + w3;
    if (wSum <= EPS) {
      outPos[p3] = px;
      outPos[p3 + 1] = py;
      outPos[p3 + 2] = pz;
      if (outNrm) {
        const nLen = Math.hypot(nx, ny, nz);
        if (nLen > EPS) {
          const inv = 1 / nLen;
          outNrm[p3] = nx * inv;
          outNrm[p3 + 1] = ny * inv;
          outNrm[p3 + 2] = nz * inv;
        } else {
          outNrm[p3] = 0; outNrm[p3 + 1] = 1; outNrm[p3 + 2] = 0;
        }
      }
      continue;
    }

    if (Math.abs(wSum - 1) > 1e-6) {
      const invW = 1 / wSum;
      w0 *= invW; w1 *= invW; w2 *= invW; w3 *= invW;
    }

    // Linearly blend 3x4 affine skinning matrix M = sum(w_k * J_{j_k})
    let m0 = 0, m1 = 0, m2 = 0;
    let m4 = 0, m5 = 0, m6 = 0;
    let m8 = 0, m9 = 0, m10 = 0;
    let m12 = 0, m13 = 0, m14 = 0;

    if (w0 !== 0) {
      const o = j0 * 16;
      m0 += mats[o] * w0;     m1 += mats[o + 1] * w0;  m2 += mats[o + 2] * w0;
      m4 += mats[o + 4] * w0; m5 += mats[o + 5] * w0;  m6 += mats[o + 6] * w0;
      m8 += mats[o + 8] * w0; m9 += mats[o + 9] * w0;  m10 += mats[o + 10] * w0;
      m12 += mats[o + 12] * w0; m13 += mats[o + 13] * w0; m14 += mats[o + 14] * w0;
    }
    if (w1 !== 0) {
      const o = j1 * 16;
      m0 += mats[o] * w1;     m1 += mats[o + 1] * w1;  m2 += mats[o + 2] * w1;
      m4 += mats[o + 4] * w1; m5 += mats[o + 5] * w1;  m6 += mats[o + 6] * w1;
      m8 += mats[o + 8] * w1; m9 += mats[o + 9] * w1;  m10 += mats[o + 10] * w1;
      m12 += mats[o + 12] * w1; m13 += mats[o + 13] * w1; m14 += mats[o + 14] * w1;
    }
    if (w2 !== 0) {
      const o = j2 * 16;
      m0 += mats[o] * w2;     m1 += mats[o + 1] * w2;  m2 += mats[o + 2] * w2;
      m4 += mats[o + 4] * w2; m5 += mats[o + 5] * w2;  m6 += mats[o + 6] * w2;
      m8 += mats[o + 8] * w2; m9 += mats[o + 9] * w2;  m10 += mats[o + 10] * w2;
      m12 += mats[o + 12] * w2; m13 += mats[o + 13] * w2; m14 += mats[o + 14] * w2;
    }
    if (w3 !== 0) {
      const o = j3 * 16;
      m0 += mats[o] * w3;     m1 += mats[o + 1] * w3;  m2 += mats[o + 2] * w3;
      m4 += mats[o + 4] * w3; m5 += mats[o + 5] * w3;  m6 += mats[o + 6] * w3;
      m8 += mats[o + 8] * w3; m9 += mats[o + 9] * w3;  m10 += mats[o + 10] * w3;
      m12 += mats[o + 12] * w3; m13 += mats[o + 13] * w3; m14 += mats[o + 14] * w3;
    }

    outPos[p3]     = m0 * px + m4 * py + m8  * pz + m12;
    outPos[p3 + 1] = m1 * px + m5 * py + m9  * pz + m13;
    outPos[p3 + 2] = m2 * px + m6 * py + m10 * pz + m14;

    if (outNrm) {
      // Exact cofactor 3x3 normal transform (equals M3x3 up to positive scale for rigid/uniform bones,
      // and remains exact under non-uniform bone scaling!)
      let c00 = m5 * m10 - m6 * m9;
      let c01 = m6 * m8  - m4 * m10;
      let c02 = m4 * m9  - m5 * m8;
      let c10 = m9 * m2  - m10 * m1;
      let c11 = m10 * m0 - m8 * m2;
      let c12 = m8 * m1  - m9 * m0;
      let c20 = m1 * m6  - m2 * m5;
      let c21 = m2 * m4  - m0 * m6;
      let c22 = m0 * m5  - m1 * m4;

      const det = m0 * c00 + m1 * c01 + m2 * c02;
      let tx, ty, tz;
      if (Math.abs(det) > 1e-10) {
        const sgn = det < 0 ? -1 : 1;
        tx = (c00 * nx + c10 * ny + c20 * nz) * sgn;
        ty = (c01 * nx + c11 * ny + c21 * nz) * sgn;
        tz = (c02 * nx + c12 * ny + c22 * nz) * sgn;
      } else {
        tx = m0 * nx + m4 * ny + m8  * nz;
        ty = m1 * nx + m5 * ny + m9  * nz;
        tz = m2 * nx + m6 * ny + m10 * nz;
      }
      const nLen = Math.hypot(tx, ty, tz);
      if (nLen > 1e-10) {
        const inv = 1 / nLen;
        outNrm[p3]     = tx * inv;
        outNrm[p3 + 1] = ty * inv;
        outNrm[p3 + 2] = tz * inv;
      } else {
        outNrm[p3]     = 0;
        outNrm[p3 + 1] = 1;
        outNrm[p3 + 2] = 0;
      }
    }
  }

  const result = { positions: outPos, normals: outNrm };
  if (opts.computeBounds !== false) {
    result.bounds = computeBounds(outPos);
  }
  return result;
}

// ============================================================================
// 6. Procedural 3-Bone Articulated Winged/Armature Rig Fixture
// ============================================================================

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function computeAreaWeightedNormals(positions, indices) {
  const vCount = (positions.length / 3) | 0;
  const normals = new Float32Array(vCount * 3);
  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i] * 3;
    const i1 = indices[i + 1] * 3;
    const i2 = indices[i + 2] * 3;

    const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
    const e1x = positions[i1] - ax, e1y = positions[i1 + 1] - ay, e1z = positions[i1 + 2] - az;
    const e2x = positions[i2] - ax, e2y = positions[i2 + 1] - ay, e2z = positions[i2 + 2] - az;

    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;

    normals[i0] += nx; normals[i0 + 1] += ny; normals[i0 + 2] += nz;
    normals[i1] += nx; normals[i1 + 1] += ny; normals[i1 + 2] += nz;
    normals[i2] += nx; normals[i2 + 1] += ny; normals[i2 + 2] += nz;
  }

  for (let v = 0; v < vCount; v++) {
    const o = v * 3;
    const len = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (len > 1e-10) {
      const inv = 1 / len;
      normals[o] *= inv;
      normals[o + 1] *= inv;
      normals[o + 2] *= inv;
    } else {
      normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0;
    }
  }
  return normals;
}

/**
 * Build a clean procedural 3-bone articulated winged/armature skinned mesh,
 * matching skeleton, and smooth 2-second looping `waveClip` animation.
 * Ideal for verifying GPU/CPU skinning and GLB export/import round-trips.
 */
export function createArticulatedRigFixture(opts = {}) {
  const length = opts.length ?? 1.8;
  const radius = opts.radius ?? 0.14;
  const ringsPerBone = Math.max(2, Math.round(opts.ringsPerBone ?? 6));
  const radialSegments = Math.max(6, Math.round(opts.radialSegments ?? 12));
  const duration = opts.duration ?? 2.0;
  const samples = Math.max(5, Math.round(opts.samples ?? 25));

  const segLen = length / 3;
  const totalRings = ringsPerBone * 3;
  const ringVerts = radialSegments + 1; // +1 for clean UV seam closure
  const bodyVertCount = (totalRings + 1) * ringVerts;
  const bottomCenterIdx = bodyVertCount;
  const topCenterIdx = bodyVertCount + 1;
  const vertexCount = bodyVertCount + 2;

  const positions = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const attributes = new Float32Array(vertexCount * 4);
  const joints = new Uint16Array(vertexCount * 4);
  const weights = new Float32Array(vertexCount * 4);

  function assignSkinWeights(vIdx, y) {
    const u = Math.max(0, Math.min(3, y / segLen));
    const o = vIdx * 4;
    if (u <= 0.65) {
      joints[o] = 0; joints[o + 1] = 0; joints[o + 2] = 0; joints[o + 3] = 0;
      weights[o] = 1; weights[o + 1] = 0; weights[o + 2] = 0; weights[o + 3] = 0;
    } else if (u < 1.35) {
      const w1 = smoothstep(0.65, 1.35, u);
      const w0 = 1 - w1;
      joints[o] = 0; joints[o + 1] = 1; joints[o + 2] = 0; joints[o + 3] = 0;
      weights[o] = w0; weights[o + 1] = w1; weights[o + 2] = 0; weights[o + 3] = 0;
    } else if (u <= 1.65) {
      joints[o] = 1; joints[o + 1] = 0; joints[o + 2] = 0; joints[o + 3] = 0;
      weights[o] = 1; weights[o + 1] = 0; weights[o + 2] = 0; weights[o + 3] = 0;
    } else if (u < 2.35) {
      const w2 = smoothstep(1.65, 2.35, u);
      const w1 = 1 - w2;
      joints[o] = 1; joints[o + 1] = 2; joints[o + 2] = 0; joints[o + 3] = 0;
      weights[o] = w1; weights[o + 1] = w2; weights[o + 2] = 0; weights[o + 3] = 0;
    } else {
      joints[o] = 2; joints[o + 1] = 0; joints[o + 2] = 0; joints[o + 3] = 0;
      weights[o] = 1; weights[o + 1] = 0; weights[o + 2] = 0; weights[o + 3] = 0;
    }
  }

  // Generate sculpted winged armature rings along +Y
  for (let r = 0; r <= totalRings; r++) {
    const v = r / totalRings;
    const y = v * length;
    const taper = 1.0 - 0.58 * v;
    // Sculpted joint collar ribs at bone transitions (v = 1/3, 2/3)
    const rib1 = Math.exp(-Math.pow((v - 1 / 3) * 14, 2)) * 0.16;
    const rib2 = Math.exp(-Math.pow((v - 2 / 3) * 14, 2)) * 0.14;
    const collar = 1.0 + rib1 + rib2;
    // Aerodynamic wing flare peaking across mid & upper segments
    const wingFlare = 1.0 + 1.65 * Math.sin(v * Math.PI) * (0.35 + 0.65 * v);
    const rx = radius * taper * collar * wingFlare;
    const rz = radius * taper * collar * 0.55;

    for (let s = 0; s <= radialSegments; s++) {
      const u = s / radialSegments;
      const theta = u * Math.PI * 2;
      const c = Math.cos(theta);
      const sn = Math.sin(theta);

      const vIdx = r * ringVerts + s;
      const p3 = vIdx * 3;
      const p2 = vIdx * 2;
      const p4 = vIdx * 4;

      positions[p3]     = c * rx;
      positions[p3 + 1] = y;
      positions[p3 + 2] = sn * rz;

      uvs[p2]     = u;
      uvs[p2 + 1] = v;

      // Attributes: [curvature, cavityAO, wind, thickness]
      const wingEdge = Math.abs(c);
      const jointCrease = Math.max(rib1, rib2) * 3.0;
      attributes[p4]     = Math.min(1, 0.25 + 0.55 * wingEdge * wingEdge + jointCrease);
      attributes[p4 + 1] = Math.max(0.25, 1.0 - 0.35 * (1 - v) - 0.25 * jointCrease);
      attributes[p4 + 2] = v;
      attributes[p4 + 3] = Math.max(0.15, taper * 0.85);

      assignSkinWeights(vIdx, y);
    }
  }

  // Watertight bottom cap center (y = 0) & top cap center (y = length)
  positions[bottomCenterIdx * 3 + 0] = 0;
  positions[bottomCenterIdx * 3 + 1] = 0;
  positions[bottomCenterIdx * 3 + 2] = 0;
  uvs[bottomCenterIdx * 2 + 0] = 0.5;
  uvs[bottomCenterIdx * 2 + 1] = 0;
  attributes[bottomCenterIdx * 4 + 0] = 0.1;
  attributes[bottomCenterIdx * 4 + 1] = 0.6;
  attributes[bottomCenterIdx * 4 + 2] = 0;
  attributes[bottomCenterIdx * 4 + 3] = 1.0;
  assignSkinWeights(bottomCenterIdx, 0);

  positions[topCenterIdx * 3 + 0] = 0;
  positions[topCenterIdx * 3 + 1] = length;
  positions[topCenterIdx * 3 + 2] = 0;
  uvs[topCenterIdx * 2 + 0] = 0.5;
  uvs[topCenterIdx * 2 + 1] = 1;
  attributes[topCenterIdx * 4 + 0] = 0.7;
  attributes[topCenterIdx * 4 + 1] = 1.0;
  attributes[topCenterIdx * 4 + 2] = 1.0;
  attributes[topCenterIdx * 4 + 3] = 0.25;
  assignSkinWeights(topCenterIdx, length);

  // Build CCW outward triangle indices
  const bodyTriCount = totalRings * radialSegments * 2;
  const capTriCount = radialSegments * 2;
  const indexCount = (bodyTriCount + capTriCount) * 3;
  const indices = new Uint32Array(indexCount);
  let idxPtr = 0;

  for (let r = 0; r < totalRings; r++) {
    const row0 = r * ringVerts;
    const row1 = (r + 1) * ringVerts;
    for (let s = 0; s < radialSegments; s++) {
      const a = row0 + s;
      const b = row0 + s + 1;
      const c = row1 + s + 1;
      const d = row1 + s;
      indices[idxPtr++] = a;
      indices[idxPtr++] = d;
      indices[idxPtr++] = c;
      indices[idxPtr++] = a;
      indices[idxPtr++] = c;
      indices[idxPtr++] = b;
    }
  }

  // Bottom cap (outward -Y)
  for (let s = 0; s < radialSegments; s++) {
    indices[idxPtr++] = bottomCenterIdx;
    indices[idxPtr++] = s;
    indices[idxPtr++] = s + 1;
  }

  // Top cap (outward +Y)
  const topRow = totalRings * ringVerts;
  for (let s = 0; s < radialSegments; s++) {
    indices[idxPtr++] = topCenterIdx;
    indices[idxPtr++] = topRow + s + 1;
    indices[idxPtr++] = topRow + s;
  }

  const normals = computeAreaWeightedNormals(positions, indices);
  // Weld UV seam normals (s = 0 and s = radialSegments) for seamless cylindrical shading
  for (let r = 0; r <= totalRings; r++) {
    const a = (r * ringVerts) * 3;
    const b = (r * ringVerts + radialSegments) * 3;
    const nx = normals[a] + normals[b];
    const ny = normals[a + 1] + normals[b + 1];
    const nz = normals[a + 2] + normals[b + 2];
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-10) {
      const inv = 1 / len;
      normals[a] = normals[b] = nx * inv;
      normals[a + 1] = normals[b + 1] = ny * inv;
      normals[a + 2] = normals[b + 2] = nz * inv;
    }
  }
  const bounds = computeBounds(positions);

  const mesh = {
    positions,
    normals,
    uvs,
    indices,
    attributes,
    joints,
    weights,
    bounds,
    vertexCount,
    indexCount,
  };

  // Matching 3-bone skeleton
  const skeleton = createSkeleton([
    { name: 'root', parent: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    { name: 'mid',  parent: 0,  pos: [0, segLen, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    { name: 'tip',  parent: 1,  pos: [0, segLen, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
  ]);

  // Smooth 2-second looping wave animation across all 3 bones
  const times = new Float32Array(samples);
  const rootPosVals = new Float32Array(samples * 3);
  const rootRotVals = new Float32Array(samples * 4);
  const midRotVals = new Float32Array(samples * 4);
  const tipRotVals = new Float32Array(samples * 4);

  for (let i = 0; i < samples; i++) {
    const frac = i / (samples - 1);
    const t = frac * duration;
    const phi = frac * Math.PI * 2;
    times[i] = t;

    // Subtle vertical hover & base sway on root
    rootPosVals[i * 3 + 0] = 0;
    rootPosVals[i * 3 + 1] = 0.03 * (1 - Math.cos(phi));
    rootPosVals[i * 3 + 2] = 0;

    const qRoot = eulerToQuat(0.06 * Math.sin(phi), 0.12 * Math.sin(phi), 0.24 * Math.sin(phi));
    const qMid = eulerToQuat(0.10 * Math.sin(phi - 0.6), 0.18 * Math.sin(phi - 0.4), 0.56 * Math.sin(phi - 0.75));
    const qTip = eulerToQuat(0.14 * Math.sin(2 * phi), 0.12 * Math.sin(phi - 1.1), 0.78 * Math.sin(phi - 1.5));

    rootRotVals[i * 4 + 0] = qRoot[0];
    rootRotVals[i * 4 + 1] = qRoot[1];
    rootRotVals[i * 4 + 2] = qRoot[2];
    rootRotVals[i * 4 + 3] = qRoot[3];

    midRotVals[i * 4 + 0] = qMid[0];
    midRotVals[i * 4 + 1] = qMid[1];
    midRotVals[i * 4 + 2] = qMid[2];
    midRotVals[i * 4 + 3] = qMid[3];

    tipRotVals[i * 4 + 0] = qTip[0];
    tipRotVals[i * 4 + 1] = qTip[1];
    tipRotVals[i * 4 + 2] = qTip[2];
    tipRotVals[i * 4 + 3] = qTip[3];
  }

  const waveClip = createAnimationClip('wave', [
    { target: 0, path: 'translation', interpolation: 'LINEAR', times, values: rootPosVals },
    { target: 0, path: 'rotation',    interpolation: 'LINEAR', times, values: rootRotVals },
    { target: 1, path: 'rotation',    interpolation: 'LINEAR', times, values: midRotVals },
    { target: 2, path: 'rotation',    interpolation: 'LINEAR', times, values: tipRotVals },
  ]);

  const clips = { wave: waveClip };
  const mixer = createAnimationMixer(skeleton);
  mixer.addClip(waveClip);

  return {
    mesh,
    skeleton,
    waveClip,
    clips,
    mixer,
  };
}
