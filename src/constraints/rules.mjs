// One row per rule type: what it points at, which options it takes, how it turns and places its subject, and how
// the result is checked. The solver, the IR and the linter all read this table.

import { vec3 } from '../core/index.mjs';
import { obbDistance, obbTopAt } from './boxes.mjs';
import {
  AXIS_INDEX, angleBetween, axisOf, compose, headingOf, intoFrame, intoWorld, rotationOf, spinAbout, standOn,
  turnBetween, unit, wrapPi,
} from './frames.mjs';
import { computeGearRatioAngle, computeTangentGearPose } from './gears.mjs';
import {
  BOOLEAN, NOT_NEGATIVE, NUMBER, POSITIVE, STRING, VEC2, VEC3, checkOptions, didYouMean, isNumber, listOf, oneOf,
  resolveReference,
} from './options.mjs';

const AXIS = oneOf('x', 'y', 'z');
const NODE = { type: 'node' };
const ANCHOR = { type: 'anchor' };
const ALL = [0, 1, 2];

// ---------------------------------------------------------------------------
// Where things are
// ---------------------------------------------------------------------------
// Height of the ground, or null where there is none
function groundAt(env, x, z) {
  const h = typeof env.sampleHeight === 'function' ? env.sampleHeight(x, z) : 0;
  return isNumber(h) ? h : null;
}

function groundNormalAt(env, x, z) {
  if (typeof env.sampleNormal === 'function') return vec3.normalize(env.sampleNormal(x, z));
  const e = 0.05;
  const h = (dx, dz) => groundAt(env, x + dx, z + dz) ?? groundAt(env, x, z) ?? 0;
  return vec3.normalize([h(-e, 0) - h(e, 0), 2 * e, h(0, -e) - h(0, e)]);
}

/** World position a resolved reference points at, or null while its socket does not exist. */
export function anchorPosition(at, s) {
  if (at.point) return [at.point[0], at.point[1] ?? groundAt(s.env, at.point[0], at.point[2]) ?? 0, at.point[2]];
  const node = s.nodes.get(at.nodeId);
  return at.socket === null ? node.pos : node.worldSockets[at.socket]?.pos ?? null;
}

// From the node's lowest point up to its origin
const lift = (n) => n.pos[1] - n.worldBounds.min[1];

// ---------------------------------------------------------------------------
// Turning. `o` collects one node's orientation: its `own` Euler angles, inside a `frame` when something tilts it,
// or standing on a `slope`. The first rule to hold an angle keeps it.
// ---------------------------------------------------------------------------
const isTurned = (o) => o.frame !== null || o.held.some(Boolean);

function holdAngle(o, i, angle, r) {
  if (o.held[i]) return;
  o.own[i] = angle;
  o.held[i] = r;
}

function holdAll(o, frame, own, r) {
  if (isTurned(o)) return;
  o.frame = frame;
  o.own = own;
  o.held = [r, r, r];
}

// Upside down, the front points the other way for the same yaw.
const holdHeading = (o, heading, r) => holdAngle(o, 1, heading + (Math.cos(o.own[0]) < 0 ? Math.PI : 0), r);

const only = (i, angle) => ALL.map((k) => (k === i ? angle : 0));
const axleIndex = (...choices) => AXIS_INDEX[choices.find((a) => a !== undefined) ?? 'y'];

// How far a driver has turned, counting whole turns
const spinOf = (n, i) => spinAbout(n.rot, i, n.kinematics?.drivenAngle ?? n.kinematics?.rotB ?? n.rot[i]);

// A gear's axle is its own axis. Anything else was authored with its axle along that axis of the world, and keeps
// that pose, carried along by the tilt of the thing it shares an axle with.
function shareAxle(o, n, home, i, along) {
  if (isTurned(o)) return;
  if (along.axis[i] < 1 - 1e-12) o.frame = along.tilt;
  o.own = n.gear ? only(i, spinAbout(home.rot, i).angle) : [...home.rot];
}

function axleError(n, home, i, along) {
  const local = n.gear ? unit(i) : intoFrame(rotationOf(home.rot), unit(i));
  return angleBetween(intoWorld(rotationOf(n.rot), local), along.axis);
}

// ---------------------------------------------------------------------------
// Gears
// ---------------------------------------------------------------------------
const angleAround = (i, d) => Math.atan2(i === 2 ? d[1] : i === 0 ? d[2] : -d[2], i === 0 ? d[1] : d[0]);

const tangentAxis = ({ c, target }, n) => axleIndex(c.axis, target.gear?.axis, n.gear?.axis);
const coaxialAxis = ({ c, target }, n) => axleIndex(c.axis, n.gear?.axis, target.gear?.axis);

function gearPair(r, n, theta = r.c.theta) {
  const { c, target } = r;
  const i = tangentAxis(r, n);
  const along = spinOf(target, i);
  const apart = intoFrame(along.tilt, vec3.sub(n.pos, target.pos));
  const radiusA = c.radiusA ?? target.gear?.pitchRadius ?? target.radius ?? target.size[0] * 0.5;
  const radiusB = c.radiusB ?? n.gear?.pitchRadius ?? n.radius ?? n.size[0] * 0.5;
  const teethA = c.teethA ?? target.gear?.teeth ?? 24, teethB = c.teethB ?? n.gear?.teeth ?? 24;
  const pose = computeTangentGearPose({
    rotA: along.angle,
    teethA,
    radiusA,
    teethB,
    radiusB,
    theta: theta ?? angleAround(i, apart),
    axis: AXIS.values[i],
    axialOffset: c.axialOffset ?? 0,
    backlashGap: c.backlashGap ?? 0,
    alignPhase: c.alignPhase !== false && Boolean(target.gear && n.gear),
  });
  return { i, along, apart, radiusA, radiusB, teethA, teethB, pose };
}

function checkGears(r, n, out) {
  const { target } = r;
  const { i, along, apart, radiusA, radiusB, teethA, teethB, pose } = gearPair(r, n);
  const actual = Math.hypot(apart[(i + 1) % 3], apart[(i + 2) % 3]);
  const expected = pose.pitchDistance;
  const slack = Math.max(1e-5, (radiusA + radiusB) * 0.005);
  const toothed = Boolean(target.gear && n.gear);
  if (actual > expected + slack || (!toothed && actual < expected - slack)) {
    out.unsatisfied({
      meters: Math.abs(actual - expected),
      tolerance: slack,
      text: `the centres are ${actual.toFixed(4)}m apart and should be ${expected.toFixed(4)}m`,
    });
  }
  if (!toothed) return;

  const a = target.gear, b = n.gear;
  const theta = angleAround(i, apart);
  const teeth = (theta - along.angle) * teethA + (theta + Math.PI - spinAbout(n.rot, i).angle) * teethB;
  const toGap = teeth / (2 * Math.PI) - 0.5;
  const phaseError = Math.abs(toGap - Math.round(toGap)); // 0 puts a tooth in the middle of a gap
  const mismatch = Math.abs(a.module - b.module) > Math.max(1e-6, Math.min(a.module, b.module) * 1e-3);
  const pair = { gearA: target.id, gearB: n.id };
  out.diagnostic({
    kind: 'gear_mesh_check',
    ...pair,
    pitchDistance: expected,
    actualDistance: actual,
    distanceError: Math.abs(actual - expected),
    phaseError,
    interleaved: !mismatch && phaseError < 0.08,
  });
  if (mismatch) {
    out.conflict('GEAR_MODULE_MISMATCH', {
      ...pair,
      moduleA: a.module,
      moduleB: b.module,
      message: `Gears "${target.id}" (module=${a.module}) and "${n.id}" (module=${b.module}) have incompatible modules and cannot mesh`,
    });
  } else if (actual < expected - slack) {
    const away = actual > 1e-9 ? ALL.map((k) => (k === i ? 0 : apart[k] / actual)) : unit((i + 1) % 3);
    const depth = expected - actual;
    out.conflict('GEAR_INTERPENETRATION', {
      ...pair,
      actualDistance: actual,
      expectedDistance: expected,
      penetrationDepth: depth,
      penetrationVector: vec3.scale(intoWorld(along.tilt, away), depth),
      message: `Gears "${target.id}" and "${n.id}" interpenetrate: center distance ${actual.toFixed(6)} < pitch sum ${expected.toFixed(6)}`,
    });
  } else if (phaseError > 0.12) {
    out.conflict('GEAR_TOOTH_COLLISION', {
      ...pair,
      phaseError,
      penetrationDepth: phaseError * Math.min(a.module, b.module),
      penetrationVector: [0, 0, 0],
      message: `Gears "${target.id}" and "${n.id}" teeth collide (phase error=${(phaseError * 100).toFixed(1)}% of tooth pitch)`,
    });
  }
}

function driven({ c, target }, n) {
  const i = tangentAxis({ c, target }, n);
  const along = spinOf(target, i);
  const teethA = c.teethA ?? target.gear?.teeth ?? 1, teethB = c.teethB ?? n.gear?.teeth ?? 1;
  let phaseOffset = c.phase;
  if (phaseOffset === undefined && n.kinematics?.drivenBy === target.id) {
    phaseOffset = n.kinematics.phaseOffset; // a tangent to the same driver has worked out how the teeth interleave
  } else if (phaseOffset === undefined && target.gear && n.gear) {
    const theta = angleAround(i, intoFrame(along.tilt, vec3.sub(n.pos, target.pos)));
    phaseOffset = theta * (1 + teethA / teethB) + Math.PI * (1 - 1 / teethB);
  }
  phaseOffset ??= 0;
  const drivenAngle = c.ratio !== undefined
    ? phaseOffset + along.angle * c.ratio
    : computeGearRatioAngle(along.angle, teethA, teethB, phaseOffset);
  return { i, teethA, teethB, phaseOffset, ratio: c.ratio ?? -(teethA / teethB), drivenAngle };
}

// ---------------------------------------------------------------------------
// clearance and avoid: they hold nothing. In 'resolve' mode they slide the subject along axes no other rule holds.
// ---------------------------------------------------------------------------
const keepApart = {
  references: { target: NODE },
  options: { minDistance: NOT_NEGATIVE, mode: oneOf('check', 'resolve') },
  follows: (c) => c.mode === 'resolve',
  push({ c, target }, n, free) {
    const need = c.minDistance ?? 0.5;
    const now = obbDistance(target.obb, n.obb);
    if (c.mode !== 'resolve' || now.distance >= need - 1e-9 || !free.some(Boolean)) return null;
    const along = (v) => ALL.map((i) => (free[i] ? v[i] : 0));
    const apart = vec3.sub(n.obb.center, target.obb.center);
    const way = vec3.normalize([along(now.direction), along(apart)].find((v) => vec3.len(v) > 1e-6) ?? unit(free.indexOf(true)));
    // The gap along a straight line is convex, so stepping by its slope lands on the first place that is clear.
    const far = need + vec3.len(apart) + vec3.len(n.obb.halfExtents) + vec3.len(target.obb.halfExtents);
    let step = 0, gap = now;
    for (let k = 0; k < 40 && Math.abs(need - gap.distance) > 1e-9; k++) {
      const slope = vec3.dot(gap.direction, way);
      step = slope > 1e-6 ? step + (need - gap.distance) / slope : far;
      gap = obbDistance(target.obb, { ...n.obb, center: vec3.add(n.obb.center, vec3.scale(way, step)) });
    }
    return vec3.scale(way, step);
  },
  check({ c, target, kind, label }, n, s, out) {
    const need = c.minDistance ?? 0.5;
    const { distance, direction } = obbDistance(target.obb, n.obb);
    const short = need - distance;
    if (short <= 1e-5) return;
    const measured = {
      requiredClearance: need,
      actualDistance: Math.max(0, distance),
      penetrationDepth: short,
      penetrationVector: vec3.scale(direction, short),
    };
    if (c.mode === 'resolve') {
      out.conflict('UNSATISFIED', {
        ...measured,
        errorMeters: short,
        message: `${label} could not be resolved: still ${short.toFixed(4)}m short of ${need}m, and other rules hold it there`,
      });
    } else {
      out.conflict(kind === 'avoid' ? 'AVOID_VIOLATION' : 'CLEARANCE_VIOLATION', {
        ...measured,
        message: `Node "${n.id}" violates ${kind} margin (${need.toFixed(3)}m) against "${target.id}" by ${short.toFixed(3)}m`,
      });
    }
  },
};

// ---------------------------------------------------------------------------
// The table. Order is priority: when two rules want different things the higher row wins, and the other is reported.
//
//   references  what it points at: a node, or any anchor (node, "id.socket" or position)
//   options     accepted options and their values
//   clash       options that contradict each other
//   touches     the pair is meant to touch, so contact is not an overlap
//   aims        its turn depends on where the subject ends up
//   follows     false when it only looks at the target and never moves with it
//   axes        world axes whose position it controls. On any other axis its claim is only a default
//   holds       the same, where it takes the solved target to know
//   sameAxis    each axis depends only on the same axis of the target
//   turn        set the orientation
//   claim       where the subject's origin belongs on axis `i` (x and z are settled before y), or null
//   push        a last move along axes nothing holds
//   turned      radians between the orientation and what the rule wants
//   check       anything else worth reporting. Position and orientation are checked from claim and turned
// ---------------------------------------------------------------------------
export const RULES = {
  span: {
    references: { from: ANCHOR, to: ANCHOR },
    options: {
      width: POSITIVE, deckThickness: POSITIVE, lateralShift: NUMBER, elevationOffset: NUMBER, slopePitch: BOOLEAN,
    },
    touches: true,
    axes: () => ALL,
    turn(r, n, s, o) {
      const { c, refs } = r;
      const from = anchorPosition(refs.from, s), to = anchorPosition(refs.to, s);
      const [dx, dy, dz] = vec3.sub(to, from);
      const horizLength = Math.hypot(dx, dz), spanLength3D = Math.hypot(dx, dy, dz);
      const params = n.params ?? {};
      const firstSize = (...sizes) => sizes.find((v) => isNumber(v) && v > 0);
      const width = firstSize(c.width, params.width, n.size[0]);
      const thickness = firstSize(c.deckThickness, params.deckThickness, params.thickness, n.size[1]);
      const length = firstSize(c.slopePitch ? spanLength3D : horizLength, n.size[2]);
      const lateralShift = c.lateralShift ?? params.lateralShift ?? 0;
      const yaw = Math.atan2(dx, dz), pitch = c.slopePitch ? -Math.atan2(dy, horizLength) : 0;
      const m = rotationOf([pitch, yaw, 0]);
      const [right, up, forward] = ALL.map((i) => axisOf(m, i));
      const deckTopCenter = vec3.add(vec3.scale(vec3.add(from, to), 0.5), vec3.scale(right, lateralShift));
      deckTopCenter[1] += c.elevationOffset ?? 0;

      n.size = [width, thickness, length];
      n.scale = [1, 1, 1];
      n.localBounds = {
        min: vec3.scale(n.size, -0.5),
        max: vec3.scale(n.size, 0.5),
        size: [...n.size],
        center: [0, 0, 0],
        radius: vec3.len(n.size) * 0.5,
      };
      n.bounds = n.localBounds;
      n.spanFrame = {
        from: [...from], to: [...to], length, horizLength, spanLength3D, width, thickness, lateralShift, yaw, pitch,
        forward, right, up, deckTopCenter, abutmentDeltaY: Math.abs(dy),
      };
      const top = thickness * 0.5, side = width * 0.5, end = length * 0.5;
      Object.assign(n.sockets, {
        deck_center: { pos: [0, top, 0], normal: [0, 1, 0] },
        start_abutment: { pos: [0, top, -end], normal: [0, 1, 0] },
        end_abutment: { pos: [0, top, end], normal: [0, 1, 0] },
        rail_left: { pos: [-side, top, 0], normal: [-1, 0, 0] },
        rail_right: { pos: [side, top, 0], normal: [1, 0, 0] },
        rail_west: { pos: [-side, top, 0], normal: [-1, 0, 0] },
        rail_east: { pos: [side, top, 0], normal: [1, 0, 0] },
      });
      holdAll(o, null, [pitch, yaw, 0], r);
    },
    claim: (r, { spanFrame: f }, s, i) => f.deckTopCenter[i] - f.up[i] * f.thickness * 0.5,
    turned: (r, n) => turnBetween(rotationOf(n.rot), rotationOf([n.spanFrame.pitch, n.spanFrame.yaw, 0])),
    check({ c }, { id, spanFrame: f }, s, out) {
      if ((c.slopePitch ? f.spanLength3D : f.horizLength) < 1e-6) {
        out.unsatisfied({
          meters: Infinity,
          text: f.spanLength3D < 1e-6 ? 'both ends are at the same point' : 'one end is straight above the other; set slopePitch: true',
        });
      } else if (!c.slopePitch && f.abutmentDeltaY > 1e-3) {
        out.diagnostic({
          kind: 'span_abutment_delta_y',
          subject: id,
          abutmentDeltaY: f.abutmentDeltaY,
          message: `Horizontal span "${id}" connects anchors differing in height by ${f.abutmentDeltaY.toFixed(3)}m (set slopePitch: true for a pitched ramp)`,
        });
      }
    },
  },

  revolute: {
    references: { target: { ...NODE, optional: true } },
    options: {
      pivot: VEC3, socket: STRING, axis: AXIS, angle: NUMBER, minAngle: NUMBER, maxAngle: NUMBER, armOffset: VEC3,
    },
    clash: (c) => (c.socket && c.pivot ? 'socket and pivot both place the hinge; keep one'
      : c.socket && !c.target ? 'socket needs a target'
        : c.minAngle > c.maxAngle ? 'minAngle is larger than maxAngle' : null),
    touches: true,
    axes: () => ALL,
    // Inside the target's frame, or the subject's own authored frame without one. Returns [frame, own angles].
    hinge({ c, target, home }) {
      const i = axleIndex(c.axis);
      const angle = Math.min(c.maxAngle ?? Infinity, Math.max(c.minAngle ?? -Infinity, c.angle ?? home.rot[i]));
      return target ? [rotationOf(target.rot), only(i, angle)] : [null, home.rot.map((a, k) => (k === i ? angle : a))];
    },
    turn: (r, n, s, o) => holdAll(o, ...RULES.revolute.hinge(r), r),
    claim({ c, refs, target }, n, s, i) {
      const pivot = c.pivot ?? (target ? anchorPosition(refs.target, s) : [0, 0, 0]);
      return pivot[i] + intoWorld(rotationOf(n.rot), c.armOffset ?? [0, 0, 0])[i];
    },
    turned(r, n) {
      const [frame, own] = RULES.revolute.hinge(r);
      return turnBetween(rotationOf(n.rot), frame ? compose(frame, rotationOf(own)) : rotationOf(own));
    },
  },

  tangent: {
    references: { target: NODE },
    options: {
      theta: NUMBER, axis: AXIS, radiusA: POSITIVE, radiusB: POSITIVE, teethA: POSITIVE, teethB: POSITIVE,
      axialOffset: NUMBER, backlashGap: NUMBER, alignPhase: BOOLEAN,
    },
    touches: true,
    aims: (c) => c.theta === undefined,
    axes: () => ALL,
    // Without theta any place around the target will do, so other rules may choose it.
    holds(r, n, i) {
      const { axis } = spinAbout(r.target.rot, tangentAxis(r, n));
      return (Math.abs(axis[i]) > 0.9999 ? r.c.axialOffset : r.c.theta) !== undefined;
    },
    turn(r, n, s, o) {
      const { i, along, pose, radiusA, radiusB, teethA, teethB } = gearPair(r, n);
      shareAxle(o, n, r.home, i, along);
      if (r.c.alignPhase !== false && r.target.gear && n.gear && !o.held[i]) o.own[i] = pose.rotB;
      const world = (p) => vec3.add(r.target.pos, intoWorld(along.tilt, p));
      n.kinematics = {
        ...pose, drivenBy: r.target.id, kind: 'tangent', posB: world(pose.posB), meshPoint: world(pose.meshPoint),
        teethA, teethB, radiusA, radiusB,
      };
    },
    claim(r, n, s, i) {
      const { along, pose } = gearPair(r, n, r.c.theta ?? 0);
      return r.target.pos[i] + intoWorld(along.tilt, pose.posB)[i];
    },
    turned(r, n) {
      const i = tangentAxis(r, n);
      return axleError(n, r.home, i, spinAbout(r.target.rot, i));
    },
    check: (r, n, s, out) => checkGears(r, n, out),
  },

  coaxial: {
    references: { target: NODE },
    options: { axis: AXIS, axialOffset: NUMBER, lockRotation: BOOLEAN, phase: NUMBER },
    clash: (c) => (c.phase !== undefined && !c.lockRotation ? 'phase needs lockRotation: true' : null),
    touches: true,
    axes: () => ALL,
    // Without axialOffset another rule may slide it along an axle that follows a world axis.
    holds: (r, n, i) => r.c.axialOffset !== undefined
      || Math.abs(spinAbout(r.target.rot, coaxialAxis(r, n)).axis[i]) < 0.9999,
    turn(r, n, s, o) {
      const i = coaxialAxis(r, n);
      if (r.c.lockRotation) holdAll(o, rotationOf(r.target.rot), only(i, r.c.phase ?? 0), r);
      else shareAxle(o, n, r.home, i, spinAbout(r.target.rot, i));
    },
    claim(r, n, s, i) {
      const { c, target, home } = r;
      const { axis } = spinAbout(target.rot, coaxialAxis(r, n));
      return target.pos[i] + axis[i] * (c.axialOffset ?? vec3.dot(vec3.sub(home.pos, target.pos), axis));
    },
    turned(r, n) {
      const { c, target, home } = r;
      const i = coaxialAxis(r, n);
      return c.lockRotation
        ? turnBetween(rotationOf(n.rot), compose(rotationOf(target.rot), rotationOf(only(i, c.phase ?? 0))))
        : axleError(n, home, i, spinAbout(target.rot, i));
    },
  },

  against: {
    references: { target: NODE },
    options: { side: oneOf('+x', '-x', '+y', '-y', '+z', '-z'), gap: NUMBER, offset: VEC3 },
    touches: true,
    sameAxis: true,
    axes: (c) => ALL.filter((i) => i === AXIS_INDEX[(c.side ?? '+x')[1]] || c.offset?.[i]),
    claim({ c, target }, n, s, i) {
      const [sign, axis] = c.side ?? '+x', { min, max, center } = target.worldBounds;
      const off = c.offset?.[i] ?? 0, gap = c.gap ?? 0;
      if (i !== AXIS_INDEX[axis]) return center[i] + off;
      return sign === '+'
        ? max[i] + gap + off + n.pos[i] - n.worldBounds.min[i]
        : min[i] - gap + off + n.pos[i] - n.worldBounds.max[i];
    },
  },

  on: {
    references: { target: NODE },
    options: { socket: STRING, uv: VEC2, offset: VEC3, alignYaw: BOOLEAN },
    clash: (c) => (c.socket && c.uv ? 'socket and uv both pick the spot; keep one' : null),
    touches: true,
    axes: (c) => ALL.filter((i) => i === 1 || c.socket || c.uv || c.offset?.[i]),
    turn(r, n, s, o) {
      if (r.c.alignYaw) holdHeading(o, headingOf(r.target.rot), r);
    },
    claim({ c, refs, target }, n, s, i) {
      const off = c.offset?.[i] ?? 0;
      if (c.socket) return anchorPosition(refs.target, s)[i] + off + (i === 1 ? lift(n) : 0);
      if (i === 1) return obbTopAt(target.obb, n.pos[0], n.pos[2]) + off + lift(n);
      if (!c.uv) return target.worldBounds.center[i] + off;
      const { min, max, size } = target.localBounds;
      return intoWorld(target.matrix, [min[0] + c.uv[0] * size[0], max[1], min[2] + c.uv[1] * size[2]])[i] + off;
    },
    turned: ({ c, target }, n) => (c.alignYaw ? Math.abs(wrapPi(headingOf(n.rot) - headingOf(target.rot))) : 0),
    check({ c, target }, n, s, out) {
      if (c.socket) return;
      const t = target.worldBounds, b = n.worldBounds;
      const beside = Math.max(...[0, 2].map((i) => Math.max(t.min[i] - b.max[i], b.min[i] - t.max[i])));
      out.unsatisfied({ meters: beside, text: `it is ${beside.toFixed(4)}m to the side of "${target.id}", over nothing` });
    },
  },

  ground: {
    references: {},
    options: { sink: NUMBER, alignToNormal: BOOLEAN },
    aims: (c) => c.alignToNormal === true,
    axes: () => [1],
    turn(r, n, s, o) {
      if (r.c.alignToNormal) o.slope = groundNormalAt(s.env, n.pos[0], n.pos[2]);
    },
    claim({ c }, n, s, i) {
      const [x, , z] = n.pos;
      const h = i === 1 ? groundAt(s.env, x, z) : null;
      if (h === null) return null;
      // Standing on the slope, the whole base lies in the ground plane. Upright, the lowest point touches it.
      const up = c.alignToNormal ? -n.localBounds.min[1] * n.scale[1] / groundNormalAt(s.env, x, z)[1] : lift(n);
      return h + up - (c.sink ?? 0);
    },
    turned: ({ c }, n, s) => (c.alignToNormal
      ? angleBetween(axisOf(rotationOf(n.rot), 1), groundNormalAt(s.env, n.pos[0], n.pos[2])) : 0),
    check(r, n, s, out) {
      const [x, , z] = n.pos;
      if (groundAt(s.env, x, z) === null) {
        out.unsatisfied({ meters: Infinity, text: `sampleHeight gives no height at x=${x.toFixed(3)}, z=${z.toFixed(3)}` });
      }
    },
  },

  align: {
    references: { target: NODE },
    options: { axes: listOf(...AXIS.values), mode: oneOf('center', 'min', 'max') },
    sameAxis: true,
    axes: (c) => (c.axes ?? ['x', 'z']).map((a) => AXIS_INDEX[a]),
    claim({ c, target }, n, s, i) {
      const edge = c.mode ?? 'center';
      return RULES.align.axes(c).includes(i) ? n.pos[i] + target.worldBounds[edge][i] - n.worldBounds[edge][i] : null;
    },
  },

  gearRatio: {
    references: { target: NODE },
    options: { axis: AXIS, teethA: POSITIVE, teethB: POSITIVE, ratio: NUMBER, phase: NUMBER },
    clash: (c) => (c.ratio !== undefined && (c.teethA ?? c.teethB) !== undefined
      ? 'ratio and teeth both set the speed; keep one' : null),
    aims: (c) => c.phase === undefined,
    turn(r, n, s, o) {
      const { i, ...drive } = driven(r, n);
      if (o.held[i]) return;
      if (!o.frame && o.own.some((a, k) => k !== i && Math.abs(a) > 1e-12)) {
        o.frame = spinAbout(o.own, i).tilt; // spin about its own tilted axle, not the world's
        o.own = [0, 0, 0];
      }
      holdAngle(o, i, drive.drivenAngle, r);
      n.kinematics = { ...n.kinematics, ...drive, drivenBy: r.target.id, kind: 'gearRatio' };
    },
    turned(r, n) {
      const { i, drivenAngle } = driven(r, n);
      return Math.abs(wrapPi(spinAbout(n.rot, i).angle - drivenAngle));
    },
  },

  facing: {
    references: { target: ANCHOR },
    options: { yawOffset: NUMBER, pitch: BOOLEAN },
    aims: () => true,
    turn(r, n, s, o) {
      const { c, refs } = r;
      const [dx, dy, dz] = vec3.sub(anchorPosition(refs.target, s), n.pos);
      const across = Math.hypot(dx, dz);
      if (c.pitch) holdAngle(o, 0, -Math.atan2(dy, across), r);
      if (across < 1e-6) return; // straight above or below, every heading faces it
      const now = headingOf(n.rot);
      holdHeading(o, now + s.ease * wrapPi(Math.atan2(dx, dz) + (c.yawOffset ?? 0) - now), r);
    },
    turned({ c, refs }, n, s) {
      const [dx, dy, dz] = vec3.sub(anchorPosition(refs.target, s), n.pos);
      const across = Math.hypot(dx, dz);
      const front = axisOf(rotationOf(n.rot), 2);
      const yaw = across < 1e-6 ? 0 : wrapPi(headingOf(n.rot) - Math.atan2(dx, dz) - (c.yawOffset ?? 0));
      const pitch = c.pitch ? Math.asin(Math.max(-1, Math.min(1, front[1]))) - Math.atan2(dy, across) : 0;
      return Math.max(Math.abs(yaw), Math.abs(pitch));
    },
  },

  clearance: keepApart,
  avoid: keepApart,
};

// Pins are solved with the rules and outrank them.
export const PIN_RULES = {
  world: {
    axes: (pin) => (pin.lock === false ? [] : ALL),
    claim: ({ c, home }, n, s, i) => (c.lock === false ? null : (c.worldPos ?? home.pos)[i]),
  },
  socket: {
    touches: true,
    axes: () => ALL,
    claim: ({ c, refs }, n, s, i) => anchorPosition(refs.target, s)[i] + (c.offset?.[i] ?? 0) + (i === 1 ? lift(n) : 0),
  },
};

const PIN_OPTIONS = {
  id: STRING, target: STRING, nodeId: STRING, space: oneOf('world', 'socket'), worldPos: VEC3, socket: STRING,
  offset: VEC3, clearanceRadius: NOT_NEGATIVE,
  lock: oneOf(true, false, 'position', 'socket', 'all'),
};

/** A pin locked as a whole also keeps the orientation it was authored with. */
export const locksRotation = (pin) => pin.space !== 'socket' && (pin.lock === true || pin.lock === 'all');

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------
/** What each rule type refers to and which options it takes, as plain data. */
export const CONSTRAINT_RULES = Object.freeze(Object.fromEntries(Object.entries(RULES).map(([kind, row]) => [
  kind, Object.freeze({ references: row.references, options: row.options, touches: row.touches === true }),
])));

const shown = (ref) => (typeof ref === 'string' ? `"${ref}"` : JSON.stringify(ref));

/**
 * Everything that can be known to be wrong with a constraint before solving, its resolved references (null when it
 * cannot be used), and its name in messages, such as `on("cup", "table")`.
 */
export function readConstraint(c, ids, constraintIndex = null) {
  const conflicts = [];
  const report = (code, extra) => conflicts.push({
    code,
    severity: 'error',
    kind: c?.kind ?? null,
    subject: c?.subject ?? null,
    target: c?.target ?? c?.from ?? null,
    constraintIndex,
    ...extra,
  });
  if (!c || typeof c.kind !== 'string' || !Object.hasOwn(RULES, c.kind)) {
    const kinds = Object.keys(RULES);
    report('UNKNOWN_KIND', { message: `Unknown constraint kind "${c?.kind}".${didYouMean(c?.kind, kinds)} Valid kinds: ${kinds.join(', ')}` });
    return { conflicts, refs: null, label: 'constraint' };
  }
  const row = RULES[c.kind];
  const fields = Object.keys(row.references);
  const label = `${c.kind}(${['subject', ...fields].map((f) => c[f]).filter((v) => v != null).map(shown).join(', ')})`;
  let usable = checkOptions(c, row.options, ['id', 'kind', 'subject', ...fields], label, (extra) => report('INVALID_OPTION', extra));
  const clash = usable ? row.clash?.(c) : null;
  if (clash) {
    usable = false;
    report('INVALID_OPTION', { message: `${label}: ${clash}` });
  }
  if (!ids.has(c.subject)) {
    usable = false;
    report('UNKNOWN_REFERENCE', { message: `${label} has an unknown subject: no node "${c.subject}".${didYouMean(c.subject, ids.keys())}` });
  }
  const refs = {};
  for (const field of fields) {
    const spec = row.references[field], ref = c[field];
    if (spec.optional && (ref === undefined || ref === null)) continue;
    const at = resolveReference(ref, ids);
    let problem = at.reason;
    if (at.ok && spec.type === 'node' && (at.nodeId === null || at.socket !== null)) {
      problem = 'it must be a node id';
      if (at.socket !== null) {
        problem += `, and "${at.socket}" is a socket on "${at.nodeId}"`;
        if (row.options.socket) problem += `. Write target "${at.nodeId}" with socket: "${at.socket}"`;
      }
    }
    if (problem) {
      usable = false;
      report('UNKNOWN_REFERENCE', { target: ref ?? null, message: `${label} has an unusable ${field}: ${problem}` });
    } else if (at.nodeId !== null && at.nodeId === c.subject) {
      usable = false;
      report(row.claim ? 'CONSTRAINT_CYCLE' : 'INVALID_OPTION', { message: `${label} refers to itself` });
    }
    refs[field] = spec.type === 'node' && c.socket ? { ...at, socket: c.socket } : at;
  }
  return { conflicts, refs: usable ? refs : null, label };
}

/** The same for a pin. `nodeId` is the node it holds, or null for a pin that only keeps a place clear. */
export function readPin(pin, ids) {
  const conflicts = [];
  const nodeId = pin.target ?? pin.nodeId ?? pin.id;
  const label = `pin("${pin.id ?? nodeId}")`;
  const report = (code, extra) => conflicts.push({
    code, severity: 'error', kind: 'pin', pinId: pin.id ?? nodeId ?? null, subject: nodeId ?? null, ...extra,
  });
  let usable = checkOptions(pin, PIN_OPTIONS, [], label, (extra) => report('INVALID_OPTION', extra));
  const reserves = pin.target === undefined && pin.nodeId === undefined && pin.worldPos !== undefined;
  if (!ids.has(nodeId)) {
    if (!reserves) report('UNKNOWN_REFERENCE', { target: nodeId, message: `${label} holds an unknown node "${nodeId}".${didYouMean(nodeId, ids.keys())}` });
    return { conflicts, refs: usable && reserves ? {} : null, label, nodeId: null };
  }
  const refs = {};
  if (pin.space === 'socket') {
    const at = resolveReference(pin.socket, ids);
    const problem = at.reason ?? (at.socket === null ? `write it as "id.socket", got ${shown(pin.socket)}`
      : at.nodeId === nodeId ? 'it is on the pinned node itself' : null);
    if (problem) {
      usable = false;
      report('UNKNOWN_REFERENCE', { target: pin.socket ?? null, message: `${label} has an unusable socket: ${problem}` });
    }
    refs.target = at;
  }
  return { conflicts, refs: usable ? refs : null, label, nodeId };
}

/** Conflicts a constraint has before solving: unknown kind, options, values or ids. Empty when it is fine. */
export const validateConstraint = (c, ids) => readConstraint(c, ids).conflicts;

/** Ids of the nodes a constraint refers to, apart from its subject. */
export function constraintTargets(c, ids) {
  const fields = Object.keys(CONSTRAINT_RULES[c?.kind]?.references ?? {});
  return [...new Set(fields.map((field) => resolveReference(c[field], ids).nodeId).filter((id) => id !== null))];
}
