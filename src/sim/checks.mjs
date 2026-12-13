// Input checks. Everything that comes from outside the module passes through one of these.

import { closestName, eulerToQuat, quatNormalize } from '../core/index.mjs';
import { EPSILON, NO_TURN, ORIGIN, QUAT, hypot, write } from './math.mjs';

const show = (value) => {
  if (value?.length > 8) return `${value.length} of them`;
  return value !== null && typeof value === 'object' && value.length ? `[${[...value].join(', ')}]` : String(value);
};

export const reject = (who, name, want, value) => {
  throw new RangeError(`${who}: ${name} must be ${want}, got ${show(value)}.`);
};

export function checkVector(value, who, name, count = 3) {
  let ok = Array.isArray(value) || ArrayBuffer.isView(value);
  for (let k = 0; ok && k < count; k++) ok = Number.isFinite(value[k]);
  return ok ? value : reject(who, name, `${count} finite numbers`, value);
}

export const checkNumber = (value, who, name, least = -Infinity) =>
  Number.isFinite(value) && value >= least
    ? value
    : reject(who, name, least === 0 ? 'a finite number, 0 or more' : 'a finite number', value);

export const checkPositive = (value, who, name) =>
  Number.isFinite(value) && value > 0 ? value : reject(who, name, 'a finite number above 0', value);

export const checkCount = (value, who, name) =>
  Number.isInteger(value) && value > 0 ? value : reject(who, name, 'a whole number above 0', value);

export const checkBits = (value, who, name) =>
  Number.isInteger(value) && value >= -(2 ** 31) && value < 2 ** 32 ? value >>> 0 : reject(who, name, 'a 32-bit whole number', value);

// Names that are natural to try, and what they are called here, with a note where the number differs too.
const OTHER_NAMES = {
  position: ['pos'],
  rotation: ['rot'],
  velocity: ['linVel'],
  size: ['halfExtents', ', half of it'],
  height: ['halfHeight', ', half of its straight part'],
  data: ['heights'],
  side: ['cols'],
  enableCcd: ['ccd'],
};

export function checkKeys(given, keys, who) {
  if (!given || typeof given !== 'object') reject(who, 'the description', 'an object', given);
  const unknown = Object.keys(given).filter((key) => !keys.includes(key) && key[0] !== '_');
  if (!unknown.length) return;
  const said = unknown.map((key) => {
    const other = Object.hasOwn(OTHER_NAMES, key) ? OTHER_NAMES[key] : [];
    const [near, note = ''] = keys.includes(other[0]) ? other : [closestName(key, keys)];
    return `unknown key "${key}"${near ? ` (did you mean "${near}"${note}?)` : ''}`;
  });
  throw new TypeError(`${who}: ${said.join(', ')}. Valid: ${keys.join(', ')}.`);
}

/** The length of `direction`, or 0 when it points nowhere. */
export function checkRay(origin, direction, maxDist, who) {
  checkVector(origin, who, 'origin');
  checkVector(direction, who, 'direction');
  if (!(maxDist >= 0)) reject(who, 'maxDist', '0 or more', maxDist);
  const length = hypot(direction[0], direction[1], direction[2]);
  return length < EPSILON ? 0 : length;
}

// Ids are strings everywhere. Numbers and `{ id }` objects are accepted and mean the same id.
export const idOf = (id) => String(id !== null && typeof id === 'object' ? id.id : id);

export const idSet = (ids) =>
  ids == null ? null : new Set((typeof ids === 'object' && typeof ids[Symbol.iterator] === 'function' ? [...ids] : [ids]).map(idOf));

/** A quaternion, or three angles, as a quaternion of length 1. */
export function readRotation(value, who, name = 'rotation', out = QUAT) {
  if (value == null) write(out, 0, NO_TURN, 4);
  else if (value.length === 3) write(out, 0, eulerToQuat(...checkVector(value, who, name)), 4);
  else {
    checkVector(value, who, name, 4);
    if (hypot(value[0], value[1], value[2], value[3]) < EPSILON) reject(who, name, 'a quaternion that is not all zeros', value);
    write(out, 0, value, 4);
  }
  return quatNormalize(out, out);
}

/** `pos`, and `quat` or else `rot`, under the same names and rules as a scene object. */
export const readPose = (desc, who) => ({
  pos: [...checkVector(desc.pos ?? ORIGIN, who, 'pos')].slice(0, 3),
  quat: [...(desc.quat != null ? readRotation(checkVector(desc.quat, who, 'quat', 4), who, 'quat') : readRotation(desc.rot, who, 'rot'))],
});
