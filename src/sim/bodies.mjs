// Body descriptions. Both worlds read them here and nowhere else.

import { readTriangles } from './bvh.mjs';
import { checkBits, checkKeys, checkNumber, checkPositive, checkVector, idOf, readPose, reject } from './checks.mjs';
import { HEIGHTFIELD_KEYS, readHeightfield } from './heightfield.mjs';
import { ORIGIN, hypot, max } from './math.mjs';

export const BODY_TYPES = Object.freeze({ static: 0, dynamic: 1, kinematic: 2 });
export const SHAPE_TYPES = Object.freeze({ sphere: 0, box: 1, capsule: 2, heightfield: 3, trimesh: 4, cylinder: 5 });
export const TYPE_NAMES = Object.keys(BODY_TYPES);
export const SHAPE_NAMES = Object.keys(SHAPE_TYPES);

export const SPHERE = 0;
export const BOX = 1;
export const CAPSULE = 2;
export const HEIGHTFIELD = 3;
export const TRIMESH = 4;
export const CYLINDER = 5;
export const ALL_LAYERS = 0xffffffff;

// The keys each description may have.
const BODY_KEYS = ['id', 'objectId', 'type', 'shape', 'pos', 'quat', 'rot', 'linVel', 'angVel', 'layer', 'mask'];

const RIGID_KEYS = ['mass', 'restitution', 'friction', 'linearDamping', 'angularDamping', 'canSleep', 'ccd', 'sensor', 'lockRotation'];

// In the order of SHAPE_TYPES.
const SHAPE_KEYS = [
  ['radius'],
  ['halfExtents'],
  ['radius', 'halfHeight'],
  HEIGHTFIELD_KEYS,
  ['mesh', 'positions', 'indices'],
  ['radius', 'halfHeight'],
];

export const TRIGGER_KEYS = ['id', 'shape', 'pos', 'quat', 'rot', 'halfExtents', 'radius', 'mask', 'includeStatic'];

export function readBody(desc, id, rigid) {
  const who = `addBody("${id}")`;
  const given = desc?.shape;
  const nested = given !== null && typeof given === 'object';
  const shape = nested ? given.type : (given ?? 'box');
  const kind = SHAPE_NAMES.indexOf(shape);
  if (kind < 0) throw new Error(`${who}: unknown shape "${shape}" (valid: ${SHAPE_NAMES.join(', ')}).`);
  checkKeys(desc, [...BODY_KEYS, ...(rigid ? RIGID_KEYS : []), ...SHAPE_KEYS[kind]], who);
  if (nested) checkKeys(given, ['type', ...SHAPE_KEYS[kind]], `${who}.shape`);
  const solid = kind !== HEIGHTFIELD && kind !== TRIMESH;
  const types = rigid ? TYPE_NAMES : ['static', 'kinematic'];
  let type = desc.type ?? (rigid && solid ? 'dynamic' : 'static');
  if (!types.includes(type))
    throw new Error(
      type === 'dynamic'
        ? `${who}: createSpatialWorld() has no dynamic bodies. Use createPhysicsWorld({ rapier: RAPIER }).`
        : `${who}: unknown body type "${type}" (valid: ${types.join(', ')}).`,
    );
  if (type === 'dynamic' && !solid) throw new Error(`${who}: a ${shape} cannot be dynamic. Use a static or kinematic body.`);

  // `dim` is the shape's own sizes, `data` its terrain or triangles, `reach` the radius around the body's origin that holds all of it.
  const spec = nested ? { ...desc, ...given } : desc;
  let dim = [0, 0, 0];
  let data = null;
  let reach = 0;
  if (kind === SPHERE) reach = dim[0] = checkPositive(spec.radius ?? 0.5, who, 'radius');
  else if (kind === BOX) {
    dim = readHalfExtents(spec, who);
    reach = hypot(...dim);
  } else if (kind === HEIGHTFIELD) {
    data = readHeightfield(spec, who);
    const bounds = data.bounds;
    reach = hypot(max(-bounds[0], bounds[3]), max(-bounds[1], bounds[4]), max(-bounds[2], bounds[5]));
  } else if (kind === TRIMESH) {
    const mesh = spec.mesh ?? spec;
    data = mesh.bvhMin ? mesh : readTriangles(mesh.positions, mesh.indices, who);
    for (let k = 0, points = data.positions; k < points.length; k += 3) reach = max(reach, hypot(points[k], points[k + 1], points[k + 2]));
  } else {
    const isCapsule = kind === CAPSULE;
    const radius = checkPositive(spec.radius ?? (isCapsule ? 0.35 : 0.5), who, 'radius');
    const halfHeight = spec.halfHeight ?? 0.5;
    dim = [radius, isCapsule ? checkNumber(halfHeight, who, 'halfHeight', 0) : checkPositive(halfHeight, who, 'halfHeight'), 0];
    reach = isCapsule ? radius + halfHeight : hypot(radius, halfHeight);
  }
  const body = {
    id,
    objectId: desc.objectId != null ? idOf(desc.objectId) : id,
    kind,
    dim,
    data,
    reach,
    ...readPose(desc, who),
    linVel: [...checkVector(desc.linVel ?? ORIGIN, who, 'linVel')],
    angVel: [...checkVector(desc.angVel ?? ORIGIN, who, 'angVel')],
    layer: checkBits(desc.layer ?? 1, who, 'layer'),
    mask: checkBits(desc.mask ?? ALL_LAYERS, who, 'mask'),
  };
  if (rigid) {
    for (const key of ['mass', 'restitution', 'friction', 'linearDamping', 'angularDamping'])
      if (desc[key] != null) body[key] = checkNumber(desc[key], who, key, 0);
    if (body.mass === 0 && type === 'dynamic') type = 'static'; // a body with no mass cannot be pushed, so it is reported as what it is
    const lock = desc.lockRotation ?? false;
    if (typeof lock !== 'boolean' && !(Array.isArray(lock) && lock.length === 3))
      reject(who, 'lockRotation', 'true, false or three of them', lock);
    Object.assign(body, {
      canSleep: desc.canSleep !== false,
      ccd: !!desc.ccd,
      sensor: !!desc.sensor,
      lock: Array.isArray(lock) ? lock : [lock, lock, lock],
    });
  }
  return Object.assign(body, { type });
}

export function readHalfExtents(spec, who) {
  const value = spec.halfExtents ?? 0.5;
  const half = typeof value === 'number' ? [value, value, value] : [...checkVector(value, who, 'halfExtents')].slice(0, 3);
  for (const side of half) checkPositive(side, who, 'halfExtents');
  return half;
}
