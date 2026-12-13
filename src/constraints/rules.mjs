// One row per rule type: what it points at, which options it takes, how it turns and places its subject, and how
// the result is checked. The solver, the IR and the linter all read this table.

import { clamp, didYouMean, vec3 } from '../core/index.mjs';
import { obbDistance, topNormal } from './boxes.mjs';
import { groundUnder } from './contact.mjs';
import {
  AXIS_INDEX, angleBetween, axisOf, compose, headingOf, intoFrame, intoWorld, rotationOf, spinAbout,
  turnBetween, unit, wrapPi,
} from './frames.mjs';
import { computeGearRatioAngle, computeTangentGearPose } from './gears.mjs';
import {
  BOOLEAN, NOT_NEGATIVE, NUMBER, POSITIVE, STRING, VEC2, VEC3, checkOptions, isNumber, listOf, oneOf,
  resolveReference,
} from './options.mjs';

const AXIS = oneOf('x', 'y', 'z');
const NODE = { type: 'node' };
const ANCHOR = { type: 'anchor' };
const ALL = [0, 1, 2];

// ---------------------------------------------------------------------------
// Where things are
// ---------------------------------------------------------------------------
// Height of the ground for the subject of a rule, or null where sampleHeight gives none. Beside all ground it is 0.
function groundAt({ grounds, home }, s, x, z) {
  if (typeof s.env.sampleHeight !== 'function') return groundUnder(grounds, s.surfaces, x, home.pos[1], z)?.y ?? 0;
  const h = s.env.sampleHeight(x, z);
  return isNumber(h) ? h : null;
}

// Upward normal measured from the heights alone, scaled to rise by 1
function slopeAt(r, s, x, z) {
  const e = 0.05;
  const h = (dx, dz) => groundAt(r, s, x + dx, z + dz) ?? groundAt(r, s, x, z) ?? 0;
  return [(h(-e, 0) - h(e, 0)) / (2 * e), 1, (h(0, -e) - h(0, e)) / (2 * e)];
}

const groundNormalAt = (r, s, x, z) => vec3.normalize(typeof s.env.sampleNormal === 'function' ? s.env.sampleNormal(x, z) : slopeAt(r, s, x, z));

/** World position a resolved reference of rule `r` points at, or null while its socket does not exist. */
export function anchorPosition(at, s, r) {
  if (at.point) return [at.point[0], at.point[1] ?? groundAt(r, s, at.point[0], at.point[2]) ?? 0, at.point[2]];
  const node = s.nodes.get(at.nodeId);
  return at.socket === null ? node.pos : node.worldSockets[at.socket]?.pos ?? null;
}

// A place nothing asked for came from the object itself, which is easily forgotten when it misses.
const whereFrom = ({ c, home }) => (home.placed && !c.uv && !c.offset ? `. It keeps its own pos [${home.pos.map((v) => Number(v.toFixed(3))).join(', ')}]; remove that to put it in the middle` : '');

// From the node's lowest point up to its origin
const lift = (n) => n.pos[1] - n.worldBounds.min[1];

// A claim holds its subject on planes. Each says how far the subject still has to go (`step`) in the direction `way`,
// and which way the plane it has to reach faces there (`normal`, scaled so that normal . way = 1).
const planeThrough = (way, point, n) => ({ way, normal: way, step: vec3.dot(way, vec3.sub(point, n.pos)) });

/** The planes a claim holds: its own list, or the world axes its rule controls. */
export const planesOf = (r, claim, n) => claim.hold ?? r.row.axes(r).map((i) => planeThrough(unit(i), claim.at, n));

/** The two directions across an axle, and the axle itself when something says where along it. */
const axlePlanes = (tilt, i, at, n, { across = true, along }) => [
  ...(across ? [(i + 1) % 3, (i + 2) % 3] : []), ...(along ? [i] : []),
].map((k) => planeThrough(axisOf(tilt, k), at, n));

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

const headingError = ({ target }, n) => Math.abs(wrapPi(headingOf(n.rot) - headingOf(target.rot)));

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
// clearance and avoid: they hold nothing. In 'resolve' mode they slide the subject where no other rule holds it.
// ---------------------------------------------------------------------------
const keepApart = {
  references: { target: NODE },
  options: { minDistance: NOT_NEGATIVE, mode: oneOf('check', 'resolve') },
  follows: (c) => c.mode === 'resolve',
  push({ c, target }, n, held) {
    const need = c.minDistance ?? 0.5;
    const now = obbDistance(target.obb, n.obb);
    if (c.mode !== 'resolve' || now.distance >= need - 1e-9 || held.length > 2) return null;
    const along = (v) => held.reduce((left, d) => vec3.sub(left, vec3.scale(d, vec3.dot(d, v))), v);
    const apart = vec3.sub(n.obb.center, target.obb.center);
    const way = vec3.normalize([along(now.direction), along(apart)].find((v) => vec3.len(v) > 1e-6)
      ?? ALL.map((i) => along(unit(i))).find((v) => vec3.len(v) > 0.5));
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
//   axes        world axes whose position it controls, as far as can be told before solving
//   sameAxis    each axis depends only on the same axis of the target
//   targetAxes  its axes are the target's own, so a target that gets turned changes them
//   turn        set the orientation
//   claim       where the subject belongs from where it is now, or null. `at` is the spot it would choose (null on axes
//               it has no opinion on) and `hold` the planes it insists on: its `axes` through `at` when left out.
//               Anything in `at` that is not held is only a default
//   push        a last move in directions nothing holds (`held` lists the others, at right angles to each other)
//   turned      radians between the orientation and what the rule wants
//   check       anything else worth reporting. Position and orientation are checked from claim and turned
// ---------------------------------------------------------------------------
/** From the origin of a node to its middle: text and outlines are often drawn from a corner. A gear turns about its origin. */
const offCentre = (n) => (n.gear ? [0, 0, 0] : vec3.sub(n.obb.center, n.pos));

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
      const from = anchorPosition(refs.from, s, r), to = anchorPosition(refs.to, s, r);
      const [dx, dy, dz] = vec3.sub(to, from);
      const horizLength = Math.hypot(dx, dz), spanLength3D = Math.hypot(dx, dy, dz);
      const params = n.params ?? {};
      const firstSize = (...sizes) => sizes.find((v) => isNumber(v) && v > 0) ?? 0; // a plane has no thickness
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
    claim: (r, { spanFrame: f }) => ({ at: vec3.sub(f.deckTopCenter, vec3.scale(f.up, f.thickness * 0.5)) }),
    turned: (r, n) => turnBetween(rotationOf(n.rot), rotationOf([n.spanFrame.pitch, n.spanFrame.yaw, 0])),
    check(r, { id, spanFrame: f }, s, out) {
      const { c } = r;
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
      // An object's id stands for its origin, which for most shapes is halfway down inside it.
      for (const [end, at] of Object.entries(r.refs)) {
        const depth = at.point || at.socket !== null ? 0 : s.nodes.get(at.nodeId).worldBounds.max[1] - f[end][1] - (c.elevationOffset ?? 0);
        if (depth > f.thickness) {
          out.diagnostic({
            kind: 'span_end_inside', subject: id, target: at.nodeId, depth,
            message: `${r.label}: the deck ends ${depth.toFixed(3)}m below the top of "${at.nodeId}", at its origin`,
          });
        }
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
      const angle = clamp(c.angle ?? home.rot[i], c.minAngle ?? -Infinity, c.maxAngle ?? Infinity);
      return target ? [rotationOf(target.rot), only(i, angle)] : [null, home.rot.map((a, k) => (k === i ? angle : a))];
    },
    turn: (r, n, s, o) => holdAll(o, ...RULES.revolute.hinge(r), r),
    claim({ c, refs, target }, n, s) {
      const pivot = c.pivot ?? (target ? anchorPosition(refs.target, s) : [0, 0, 0]);
      return { at: vec3.add(pivot, intoWorld(rotationOf(n.rot), c.armOffset ?? [0, 0, 0])) };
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
    // Without theta any place around the target will do, so other rules may choose it.
    claim(r, n) {
      const { c, target } = r;
      const { i, along, pose } = gearPair(r, n, c.theta ?? 0);
      const at = vec3.add(target.pos, intoWorld(along.tilt, pose.posB));
      return { at, hold: axlePlanes(along.tilt, i, at, n, { across: c.theta !== undefined, along: c.axialOffset !== undefined }) };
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
    turn(r, n, s, o) {
      const i = coaxialAxis(r, n);
      if (r.c.lockRotation) holdAll(o, rotationOf(r.target.rot), only(i, r.c.phase ?? 0), r);
      else shareAxle(o, n, r.home, i, spinAbout(r.target.rot, i));
    },
    // Without axialOffset another rule may slide it along the axle, whichever way the axle leans.
    claim(r, n) {
      const { c, target, home } = r;
      const i = coaxialAxis(r, n);
      const { axis, tilt } = spinAbout(target.rot, i);
      const at = vec3.add(target.pos, vec3.scale(axis, c.axialOffset ?? vec3.dot(vec3.sub(home.pos, target.pos), axis)));
      return { at, hold: axlePlanes(tilt, i, at, n, { along: c.axialOffset !== undefined }) };
    },
    turned(r, n) {
      const { c, target, home } = r;
      const i = coaxialAxis(r, n);
      return c.lockRotation
        ? turnBetween(rotationOf(n.rot), compose(rotationOf(target.rot), rotationOf(only(i, c.phase ?? 0))))
        : axleError(n, home, i, spinAbout(target.rot, i));
    },
  },

  // Sides and offsets are the target's own: '+z' is its front face, wherever that points once the target is turned.
  against: {
    references: { target: NODE },
    options: { side: oneOf('+x', '-x', '+y', '-y', '+z', '-z'), gap: NUMBER, offset: VEC3, alignYaw: BOOLEAN },
    touches: true,
    sameAxis: true,
    targetAxes: true,
    // None when the target is turned off the world axes: then a circle shows as rules that never settle.
    axes({ c, target }) {
      const own = ALL.filter((i) => i === AXIS_INDEX[(c.side ?? '+x')[1]] || c.offset?.[i]);
      const world = own.map((i) => ALL.find((k) => Math.abs(target.obb.axes[i][k]) > 1 - 1e-9));
      return world.includes(undefined) ? [] : world;
    },
    // Something nobody has turned stands flush, unless another rule turns it. alignYaw insists, or rules it out.
    turn(r, n, s, o) {
      const { c, target, home } = r;
      if (c.alignYaw) holdHeading(o, headingOf(target.rot), r);
      else if (c.alignYaw === undefined && home.rot.every((a) => a === 0)) o.flush ??= headingOf(target.rot);
    },
    // Move out from the face until the real shapes are `gap` apart. A negative gap sinks it in from where they touch.
    reach({ c, target }, n, s) {
      const [sign, name] = c.side ?? '+x', face = AXIS_INDEX[name], out = sign === '+' ? 1 : -1;
      const way = vec3.scale(target.obb.axes[face], out);
      const gap = (c.gap ?? 0) + out * (c.offset?.[face] ?? 0);
      const { step, normal, miss } = s.surfaces.contact(target, n, way, Math.max(gap, 0));
      return { face, way, normal, step: step + Math.min(gap, 0), miss };
    },
    claim(r, n, s) {
      const { center, axes } = r.target.obb, offset = r.c.offset ?? [0, 0, 0];
      const { face, way, normal, step } = RULES.against.reach(r, n, s);
      const along = ALL.filter((i) => i !== face);
      const own = r.home.placed && !along.some((i) => offset[i]);
      const spot = own ? r.home.pos : along.reduce((p, i) => vec3.add(p, vec3.scale(axes[i], offset[i])), vec3.sub(center, offCentre(n)));
      const at = vec3.add(spot, vec3.scale(way, vec3.dot(normal, vec3.sub(n.pos, spot)) + step));
      return { at, hold: [{ way, normal, step }, ...along.filter((i) => offset[i]).map((i) => planeThrough(axes[i], spot, n))] };
    },
    turned: (r, n) => (r.c.alignYaw ? headingError(r, n) : 0),
    check(r, n, s, out) {
      const { way, miss } = RULES.against.reach(r, n, s);
      if (miss !== null) out.unsatisfied({ meters: miss, text: `it is beside that face${miss < Infinity ? `, ${miss.toFixed(4)}m from "${r.target.id}" at the closest` : ''}${whereFrom(r)}` });
      const degrees = Math.min(...n.obb.axes.map((a) => angleBetween(a, way)).map((a) => Math.min(a, Math.PI - a))) * 180 / Math.PI;
      if (degrees > 0.1) {
        out.diagnostic({
          kind: 'against_not_flush',
          subject: n.id,
          target: r.target.id,
          degrees,
          message: `${r.label} touches at a corner or edge: "${n.id}" is turned ${degrees.toFixed(1)} degrees from that face of "${r.target.id}"`,
        });
      }
    },
  },

  on: {
    references: { target: NODE },
    options: { socket: STRING, uv: VEC2, offset: VEC3, alignYaw: BOOLEAN, alignToNormal: BOOLEAN },
    clash: (c) => (c.socket && c.uv ? 'socket and uv both pick the spot; keep one' : null),
    touches: true,
    axes: ({ c }) => ALL.filter((i) => i === 1 || c.socket || c.uv || c.offset?.[i]),
    turn(r, n, s, o) {
      if (r.c.alignYaw) holdHeading(o, headingOf(r.target.rot), r);
      if (r.c.alignToNormal) o.slope ??= topNormal(r.target.obb);
    },
    // Lower it until the real shapes touch, so nothing is sunk into a slope. A socket is a spot, not a shape.
    claim(r, n, s) {
      const { c, refs, target } = r;
      const offset = c.offset ?? [0, 0, 0];
      if (c.socket) return { at: vec3.add(vec3.add(anchorPosition(refs.target, s), offset), [0, lift(n), 0]) };
      const { min, max, size } = target.localBounds;
      const own = r.home.placed && !c.uv && !offset[0] && !offset[2];
      const spot = own ? r.home.pos
        : vec3.sub(c.uv ? intoWorld(target.matrix, [min[0] + c.uv[0] * size[0], max[1], min[2] + c.uv[1] * size[2]]) : target.obb.center, offCentre(n));
      const { step, normal } = s.surfaces.contact(target, n, unit(1), 0);
      const at = [spot[0] + offset[0], n.pos[1] + step + offset[1], spot[2] + offset[2]];
      return { at, hold: RULES.on.axes(r).map((i) => (i === 1 ? { way: unit(1), normal, step: step + offset[1] } : planeThrough(unit(i), at, n))) };
    },
    turned: (r, n) => Math.max(
      r.c.alignYaw ? headingError(r, n) : 0,
      r.c.alignToNormal ? angleBetween(axisOf(rotationOf(n.rot), 1), topNormal(r.target.obb)) : 0,
    ),
    check(r, n, s, out) {
      if (r.c.socket) return;
      const { miss } = s.surfaces.contact(r.target, n, unit(1), 0);
      if (miss !== null) out.unsatisfied({ meters: miss, text: `it is ${miss < Infinity ? `${miss.toFixed(4)}m ` : ''}to the side of "${r.target.id}", over nothing${whereFrom(r)}` });
    },
  },

  ground: {
    references: {},
    options: { sink: NUMBER, alignToNormal: BOOLEAN },
    aims: (c) => c.alignToNormal === true,
    axes: () => [1],
    turn(r, n, s, o) {
      if (r.c.alignToNormal) o.slope ??= groundNormalAt(r, s, n.pos[0], n.pos[2]);
    },
    claim(r, n, s) {
      const { c } = r, [x, y, z] = n.pos;
      const h = groundAt(r, s, x, z);
      if (h === null) return null;
      // Standing on the slope, the whole base lies in the ground plane. Upright, the lowest point touches it.
      const up = c.alignToNormal ? -n.localBounds.min[1] * n.scale[1] / groundNormalAt(r, s, x, z)[1] : lift(n);
      const step = h + up - (c.sink ?? 0) - y;
      return { at: [null, y + step, null], hold: [{ way: unit(1), normal: slopeAt(r, s, x, z), step }] };
    },
    turned: (r, n, s) => (r.c.alignToNormal
      ? angleBetween(axisOf(rotationOf(n.rot), 1), groundNormalAt(r, s, n.pos[0], n.pos[2])) : 0),
    check(r, n, s, out) {
      const [x, , z] = n.pos;
      if (groundAt(r, s, x, z) === null) {
        out.unsatisfied({ meters: Infinity, text: `sampleHeight gives no height at x=${x.toFixed(3)}, z=${z.toFixed(3)}` });
      }
    },
  },

  align: {
    references: { target: NODE },
    options: { axes: listOf(...AXIS.values), mode: oneOf('center', 'min', 'max') },
    sameAxis: true,
    axes: ({ c }) => (c.axes ?? ['x', 'z']).map((a) => AXIS_INDEX[a]),
    claim(r, n) {
      const edge = r.c.mode ?? 'center', axes = RULES.align.axes(r);
      return { at: ALL.map((i) => (axes.includes(i) ? n.pos[i] + r.target.worldBounds[edge][i] - n.worldBounds[edge][i] : null)) };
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
      const [dx, dy, dz] = vec3.sub(anchorPosition(refs.target, s, r), n.pos);
      const across = Math.hypot(dx, dz);
      if (c.pitch) holdAngle(o, 0, -Math.atan2(dy, across), r);
      if (across < 1e-6) return; // straight above or below, every heading faces it
      const now = headingOf(n.rot);
      const left = wrapPi(Math.atan2(dx, dz) + (c.yawOffset ?? 0) - now);
      // Turning can also move it. Close to the target that overshoots, so when the error swings across, turn less.
      const last = s.swings.get(r) ?? { left: 0, share: 1 };
      const swung = left * last.left < 0 && Math.abs(left - last.left) < Math.PI;
      const share = !swung ? Math.min(1, last.share * 1.2) : Math.abs(left) > 0.5 * Math.abs(last.left) ? last.share / 2 : last.share;
      s.swings.set(r, { left, share });
      holdHeading(o, now + share * left, r);
    },
    turned(r, n, s) {
      const { c, refs } = r;
      const [dx, dy, dz] = vec3.sub(anchorPosition(refs.target, s, r), n.pos);
      const across = Math.hypot(dx, dz);
      const front = axisOf(rotationOf(n.rot), 2);
      const yaw = across < 1e-6 ? 0 : wrapPi(headingOf(n.rot) - Math.atan2(dx, dz) - (c.yawOffset ?? 0));
      const pitch = c.pitch ? Math.asin(clamp(front[1], -1, 1)) - Math.atan2(dy, across) : 0;
      return Math.max(Math.abs(yaw), Math.abs(pitch));
    },
  },

  clearance: keepApart,
  avoid: keepApart,
};

// Pins are solved with the rules and outrank them.
export const PIN_RULES = {
  world: {
    axes: ({ c }) => (c.lock === false ? [] : ALL),
    claim: ({ c, home }) => (c.lock === false ? null : { at: [...(c.worldPos ?? home.pos)] }),
  },
  socket: {
    touches: true,
    axes: () => ALL,
    claim: ({ c, refs }, n, s) => ({ at: vec3.add(vec3.add(anchorPosition(refs.target, s), c.offset ?? [0, 0, 0]), [0, lift(n), 0]) }),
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
