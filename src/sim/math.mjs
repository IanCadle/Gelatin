// Vector and turn arithmetic on flat arrays, and the scratch arrays it fills. "Axes" are the three rows of a turn: the directions
// of a body's own x, y and z, nine numbers from `axesAt` on.

import { clamp, quatNormalize, quatSlerp } from '../core/index.mjs';

// Under their own names the minifier can shorten them.
export const { min, max, abs, sqrt, hypot, sin, cos, ceil, floor } = Math;
export const EPSILON = 1e-8;
export const ORIGIN = [0, 0, 0];
export const NO_TURN = [0, 0, 0, 1];
export const WORLD_AXES = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);

// Scratch, here and in the other files: filled and read within one calculation.
export const VEC_A = new Float32Array(3);
export const VEC_B = new Float32Array(3);
export const VEC_C = new Float32Array(3);
export const QUAT = new Float32Array(4);
export const TURN_A = new Float32Array(9);

/** 1 / x, with a large number in place of infinity so that 0 times it is still 0. */
export const inverse = (x) => (abs(x) > 1e-12 ? 1 / x : 1e12);

export const read = (array, offset, count) => [...array.subarray(offset, offset + count)];

export const write = (array, offset, values, count) => {
  for (let k = 0; k < count; k++) array[offset + k] = values[k] || 0;
};

export const isMoving = (velocity) => velocity[0] !== 0 || velocity[1] !== 0 || velocity[2] !== 0;

export function quatToAxes(quat, quatAt, axes, axesAt) {
  const x = quat[quatAt];
  const y = quat[quatAt + 1];
  const z = quat[quatAt + 2];
  const w = quat[quatAt + 3];
  const x2 = x + x;
  const y2 = y + y;
  const z2 = z + z;
  const xx = x * x2;
  const xy = x * y2;
  const xz = x * z2;
  const yy = y * y2;
  const yz = y * z2;
  const zz = z * z2;
  const wx = w * x2;
  const wy = w * y2;
  const wz = w * z2;
  axes[axesAt] = 1 - yy - zz;
  axes[axesAt + 1] = xy + wz;
  axes[axesAt + 2] = xz - wy;
  axes[axesAt + 3] = xy - wz;
  axes[axesAt + 4] = 1 - xx - zz;
  axes[axesAt + 5] = yz + wx;
  axes[axesAt + 6] = xz + wy;
  axes[axesAt + 7] = yz - wx;
  axes[axesAt + 8] = 1 - xx - yy;
}

/** Move a pose on by a linear and an angular velocity for `dt` seconds. */
export function drift(pos, posAt, quat, quatAt, linVel, linAt, angVel, angAt, dt) {
  for (let k = 0; k < 3; k++) pos[posAt + k] += linVel[linAt + k] * dt;
  const speed = hypot(angVel[angAt], angVel[angAt + 1], angVel[angAt + 2]);
  if (!speed) return;
  const s = sin(speed * dt * 0.5) / speed;
  const c = cos(speed * dt * 0.5);
  const wx = angVel[angAt] * s;
  const wy = angVel[angAt + 1] * s;
  const wz = angVel[angAt + 2] * s;
  const qx = quat[quatAt];
  const qy = quat[quatAt + 1];
  const qz = quat[quatAt + 2];
  const qw = quat[quatAt + 3];
  quat[quatAt] = c * qx + wx * qw + wy * qz - wz * qy;
  quat[quatAt + 1] = c * qy + wy * qw + wz * qx - wx * qz;
  quat[quatAt + 2] = c * qz + wz * qw + wx * qy - wy * qx;
  quat[quatAt + 3] = c * qw - wx * qx - wy * qy - wz * qz;
  quatNormalize(quat, quat, quatAt, quatAt);
}

/** The pose at `alpha` between pose A (0) and pose B (1), written into `out` when there is one. */
export function blendPose(posA, posAtA, posB, posAtB, quatA, quatAtA, quatB, quatAtB, alpha, out) {
  const t = clamp(alpha, 0, 1);
  const pose = out ?? {};
  const pos = (pose.pos ??= [0, 0, 0]);
  for (let k = 0; k < 3; k++) pos[k] = posA[posAtA + k] + (posB[posAtB + k] - posA[posAtA + k]) * t;
  quatSlerp(quatA, quatB, t, (pose.quat ??= [0, 0, 0, 1]), quatAtA, quatAtB);
  return pose;
}

export const dotRow = (axes, at, x, y, z) => axes[at] * x + axes[at + 1] * y + axes[at + 2] * z;

/** A direction in the world, as the body sees it. */
export const toLocal = (axes, at, x, y, z, out) => {
  out[0] = dotRow(axes, at, x, y, z);
  out[1] = dotRow(axes, at + 3, x, y, z);
  out[2] = dotRow(axes, at + 6, x, y, z);
};

/** A direction as the body sees it, in the world. */
export const toWorld = (axes, at, x, y, z, out) => {
  for (let k = 0; k < 3; k++) out[k] = axes[at + k] * x + axes[at + 3 + k] * y + axes[at + 6 + k] * z;
};

/** How far a turned box with these half sizes reaches along the world axes. */
export const boxReach = (axes, at, hx, hy, hz, out) => {
  for (let k = 0; k < 3; k++) out[k] = abs(axes[at + k]) * hx + abs(axes[at + 3 + k]) * hy + abs(axes[at + 6 + k]) * hz;
};
