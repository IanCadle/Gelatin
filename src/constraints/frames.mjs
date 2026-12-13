// Orientation helpers for the solver. Angles are YXZ Euler (R = Ry * Rx * Rz), as in mat4.fromTRS.

import { mat4, vec3 } from '../core/index.mjs';
import { clamp } from './boxes.mjs';

const UNIT = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
export const AXIS_INDEX = { x: 0, y: 1, z: 2 };
export const unit = (i) => UNIT[i];
export const wrapPi = (a) => a - 2 * Math.PI * Math.round(a / (2 * Math.PI));

const fromColumns = (x, y, z) => new Float64Array([...x, 0, ...y, 0, ...z, 0, 0, 0, 0, 1]);
export const rotationOf = (rot) => mat4.fromTRS([0, 0, 0], rot, [1, 1, 1], null, new Float64Array(16));
export const axisOf = (m, i) => [m[i * 4], m[i * 4 + 1], m[i * 4 + 2]];
export const compose = (a, b) => mat4.multiply(a, b, new Float64Array(16));
export const intoWorld = (m, v) => mat4.transformPoint(m, v);
export const intoFrame = (m, v) => UNIT.map((_, i) => vec3.dot(axisOf(m, i), v));
export const angleBetween = (a, b) => Math.atan2(vec3.len(vec3.cross(a, b)), vec3.dot(a, b));

export function eulerOf(m) {
  const rx = Math.atan2(-m[9], Math.hypot(m[8], m[10]));
  // Looking straight up or down, yaw and roll turn about the same line: put all of it in yaw.
  return Math.hypot(m[8], m[10]) > 1e-9
    ? [rx, Math.atan2(m[8], m[10]), Math.atan2(m[1], m[5])]
    : [rx, Math.atan2(-m[2], m[0]), 0];
}

/** Angle of the single turn that takes one orientation to another. */
export function turnBetween(a, b) {
  const trace = [0, 1, 2].reduce((sum, i) => sum + vec3.dot(axisOf(a, i), axisOf(b, i)), 0);
  return Math.acos(clamp((trace - 1) / 2, -1, 1));
}

/** Compass direction of the node's front (+Z). Falls back to yaw when the front points straight up or down. */
export function headingOf(rot) {
  const front = axisOf(rotationOf(rot), 2);
  return Math.hypot(front[0], front[2]) > 1e-6 ? Math.atan2(front[0], front[2]) : rot[1];
}

// Smallest rotation that takes local axis `i` to the unit direction `w`
function tiltTo(i, w) {
  const c = w[i];
  if (c < -1 + 1e-12) {
    const flip = UNIT.map((_, k) => vec3.scale(UNIT[k], k === (i + 1) % 3 ? 1 : -1));
    return fromColumns(...flip);
  }
  const v = vec3.cross(UNIT[i], w);
  const column = (e) => vec3.add(vec3.add(vec3.scale(e, c), vec3.cross(v, e)), vec3.scale(v, vec3.dot(v, e) / (1 + c)));
  return fromColumns(...UNIT.map(column));
}

/**
 * Split an orientation into where its local axis `i` points and how far it has turned about that axis.
 * `near` picks the matching whole number of turns, so a driver at 100 radians stays at 100 radians.
 */
export function spinAbout(rot, i, near = rot[i]) {
  const m = rotationOf(rot);
  const axis = axisOf(m, i);
  const tilt = tiltTo(i, axis);
  const side = intoFrame(tilt, axisOf(m, (i + 1) % 3));
  const angle = Math.atan2(side[(i + 2) % 3], side[(i + 1) % 3]);
  return { axis, tilt, angle: angle + 2 * Math.PI * Math.round((near - angle) / (2 * Math.PI)) };
}

/** Orientation standing on a slope: up follows the normal and the front keeps its compass heading exactly. */
export function standOn(normal, heading) {
  const right = [Math.cos(heading), 0, -Math.sin(heading)];
  const front = vec3.cross(right, normal);
  const z = vec3.len(front) > 1e-9 ? vec3.normalize(front) : [0, 1, 0];
  return fromColumns(vec3.cross(normal, z), normal, z);
}
