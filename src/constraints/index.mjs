// @gelatin/engine/constraints — spatial and kinematic constraint solver.
//
// Pins and rules are sorted together and each object is solved once, after everything it depends on. The order of
// the lists never matters: which rule wins an axis is fixed by the table in rules.mjs.

import { mat4, stableStringify, vec3, warnUnknownKeys } from '../core/index.mjs';
import { computeNodeOBB, overlapSlack, testObbOverlap, testObbPinClearance } from './boxes.mjs';
import { boundsOf, createSurfaces } from './contact.mjs';
import { compose, eulerOf, headingOf, intoWorld, rotationOf, standOn, unit } from './frames.mjs';
import { getGearMeta } from './gears.mjs';
import { isNumbers } from './options.mjs';
import { PIN_RULES, RULES, anchorPosition, locksRotation, planesOf, readConstraint, readPin } from './rules.mjs';

export { computeNodeOBB, testObbOverlap, testObbPinClearance } from './boxes.mjs';
export { computeGearRatioAngle, computeTangentGearPose, getGearMeta } from './gears.mjs';
export { resolveReference } from './options.mjs';
export { CONSTRAINT_RULES, constraintTargets, validateConstraint } from './rules.mjs';
export { checkReachability } from './reachability.mjs';

/** Constructors for plain JSON constraints. */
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

const AXIS_NAMES = ['x', 'y', 'z'];
const listed = (names) => (names.length > 12 ? `${names.slice(0, 10).join(', ')} and ${names.length - 10} more` : names.join(', '));
const ENV_KEYS = ['sampleHeight', 'sampleNormal', 'checkOverlaps', 'overlapTolerance'];
const PRIORITY = Object.keys(RULES);

// ---------------------------------------------------------------------------
// Nodes
// ---------------------------------------------------------------------------
const boundsFrom = (min, max) => {
  const size = vec3.sub(max, min);
  return { min: [...min], max: [...max], size, center: vec3.scale(vec3.add(min, max), 0.5), radius: vec3.len(size) * 0.5 };
};

// Local bounds of a node, or null when nothing says how big it is
function localBoundsOf(node, gear) {
  const b = node.bounds?.min && node.bounds?.max ? node.bounds : node.mesh?.bounds;
  if (b) return { ...boundsFrom(b.min, b.max), ...(b.radius !== undefined ? { radius: b.radius } : {}) };
  const size = node.size ?? (node.radius !== undefined ? [1, 1, 1].map((k) => k * 2 * node.radius) : null)
    ?? (gear ? AXIS_NAMES.map((a) => (a === gear.axis ? gear.thickness : gear.outerRadius * 2)) : null);
  return size ? boundsFrom(vec3.scale(size, -0.5), vec3.scale(size, 0.5)) : null;
}

function derive(n) {
  n.matrix = mat4.fromTRS(n.pos, n.rot, n.scale, null, new Float64Array(16));
  n.worldBounds = boundsOf(n);
  n.obb = computeNodeOBB(n.localBounds, n.matrix);
  const turn = rotationOf(n.rot);
  n.worldSockets = {};
  for (const [name, socket] of Object.entries(n.sockets)) {
    n.worldSockets[name] = {
      id: `${n.id}.${name}`,
      nodeId: n.id,
      name,
      pos: mat4.transformPoint(n.matrix, socket.pos ?? [0, 0, 0]),
      normal: vec3.normalize(intoWorld(turn, socket.normal ?? [0, 1, 0])),
      rot: [...n.rot],
    };
  }
}

function readNode(raw, id, report, diagnostics) {
  const read = (key, fallback) => {
    const value = raw[key];
    if (value === undefined || value === null) return [...fallback];
    if (key === 'scale' && Number.isFinite(value)) return [value, value, value];
    if (isNumbers(value, 3)) return [...value];
    report({ code: 'INVALID_OPTION', nodeId: id, option: key, message: `Node "${id}" has an invalid ${key} ${JSON.stringify(value)}: use an array of 3 finite numbers` });
    return [...fallback];
  };
  const gear = getGearMeta(raw);
  let localBounds = localBoundsOf(raw, gear);
  if (!localBounds || !isNumbers(localBounds.size, 3)) {
    if (localBounds) {
      report({ code: 'INVALID_OPTION', nodeId: id, option: 'size', message: `Node "${id}" has a size or bounds that are not finite numbers` });
    } else {
      diagnostics.push({ kind: 'default_size_guessed', nodeId: id, message: `Node "${id}" has no size, bounds, mesh or radius; using [1, 1, 1]` });
    }
    localBounds = boundsFrom([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
  }
  const n = {
    ...raw,
    id,
    pos: read('pos', [0, 0, 0]),
    rot: read('rot', [0, 0, 0]),
    scale: read('scale', [1, 1, 1]),
    size: [...localBounds.size],
    localBounds,
    sockets: { ...raw.sockets },
    gear,
    kinematics: null,
    spanFrame: null,
  };
  derive(n);
  return n;
}

// ---------------------------------------------------------------------------
// Order
// ---------------------------------------------------------------------------
/**
 * Groups of keys that depend on each other in a circle, dependencies first (Tarjan). A key outside any circle is a
 * group of one. Iterative, because a tall stack of objects is a long chain.
 */
function dependencyGroups(keys, dependsOn) {
  const order = new Map(), low = new Map(), open = new Set(), stack = [], groups = [];
  for (const root of keys) {
    if (order.has(root)) continue;
    const walk = [];
    const enter = (key) => {
      order.set(key, order.size);
      low.set(key, order.get(key));
      stack.push(key);
      open.add(key);
      walk.push({ key, next: dependsOn(key)[Symbol.iterator]() });
    };
    enter(root);
    while (walk.length > 0) {
      const { key, next } = walk[walk.length - 1];
      const step = next.next();
      if (!step.done) {
        if (!order.has(step.value)) enter(step.value);
        else if (open.has(step.value)) low.set(key, Math.min(low.get(key), order.get(step.value)));
        continue;
      }
      walk.pop();
      if (walk.length > 0) {
        const parent = walk[walk.length - 1].key;
        low.set(parent, Math.min(low.get(parent), low.get(key)));
      }
      if (low.get(key) !== order.get(key)) continue;
      const group = stack.splice(stack.lastIndexOf(key)).reverse();
      for (const member of group) open.delete(member);
      groups.push(group);
    }
  }
  return groups;
}

const targetsOf = (r) => Object.values(r.refs).map((at) => at.nodeId).filter((id) => id !== null);

/**
 * Drop rules that place things in a circle, and report them. Positions are followed axis by axis, so lining up A with
 * B in x and B with A in z is fine. Rules that only turn their subject, or only look, place nothing.
 */
function dropCircles(rules, ids, conflict) {
  const fixed = new Set(rules.filter((r) => r.pin && r.row === PIN_RULES.world && r.c.lock !== false).map((r) => r.subject));
  const edges = new Map();
  const key = (id, axis) => `${axis}${id}`;
  const turning = new Set(rules.filter((r) => r.row.turn).map((r) => r.subject));
  const linksOf = (r) => {
    if (!r.row.claim || fixed.has(r.subject) || (r.row.targetAxes && turning.has(r.target.id))) return [];
    return r.row.axes(r).flatMap((i) => targetsOf(r)
      .flatMap((id) => (r.row.sameAxis ? [i] : [0, 1, 2]).map((k) => [key(r.subject, i), key(id, k)])));
  };
  for (const r of rules) {
    for (const [from, to] of linksOf(r)) {
      if (!edges.has(from)) edges.set(from, []);
      edges.get(from).push(to);
    }
  }
  const circleOf = new Map();
  for (const group of dependencyGroups(ids.flatMap((id) => [0, 1, 2].map((i) => key(id, i))), (k) => edges.get(k) ?? [])) {
    if (group.length > 1) for (const k of group) circleOf.set(k, group);
  }
  return rules.filter((r) => {
    const link = linksOf(r).find(([from, to]) => circleOf.has(from) && circleOf.get(from) === circleOf.get(to));
    if (!link) return true;
    const nodes = [...new Set(circleOf.get(link[0]).map((k) => k.slice(1)))].sort();
    conflict(r, 'CONSTRAINT_CYCLE', {
      nodes,
      message: `${r.label} is part of a circle: the positions of ${listed(nodes.map((id) => `"${id}"`))} all wait for each other`,
    });
    return false;
  });
}

/**
 * Without a sampleHeight, what is marked isGround is the ground. Only ground that rests on nothing but other ground
 * counts, so the order is always clear; ground that has a ground rule itself stands on ground without rules.
 */
function findGrounds(rules, s) {
  const all = [...s.nodes.values()].filter((n) => n.isGround);
  if (typeof s.env.sampleHeight === 'function' || all.length === 0) return;
  const rulesOf = Map.groupBy(rules, (r) => r.subject), known = new Map();
  const isBase = (id) => {
    if (!known.has(id)) {
      known.set(id, false);
      known.set(id, s.nodes.get(id).isGround === true && (rulesOf.get(id) ?? []).every((r) => targetsOf(r).every(isBase)));
    }
    return known.get(id);
  };
  const base = all.filter((n) => isBase(n.id)), fixed = base.filter((n) => !rulesOf.has(n.id));
  for (const r of rules) if (r.kind === 'ground' || Object.values(r.refs).some((at) => at.point?.[1] === null)) r.grounds = known.get(r.subject) ? fixed : base;
}

// ---------------------------------------------------------------------------
// Solving
// ---------------------------------------------------------------------------
const isMissingSocket = (r, s) => Object.values(r.refs).some((at) => anchorPosition(at, s, r) === null);

/**
 * The point that lies on every plane asked for, or as many as can be met, first come first served. A plane nearly
 * parallel to those before it is refused: where it would cross them is nowhere near.
 */
function meetingPoint() {
  const held = []; // directions at right angles to each other, and how far along each the point is
  return {
    held,
    add(normal, distance, least) {
      let rest = normal, at = distance;
      for (const h of held) {
        const k = vec3.dot(normal, h.way);
        rest = vec3.sub(rest, vec3.scale(h.way, k));
        at -= k * h.at;
      }
      const length = vec3.len(rest);
      if (length < least) return false;
      held.push({ way: vec3.scale(rest, 1 / length), at: at / length });
      return true;
    },
    point: () => held.reduce((p, h) => vec3.add(p, vec3.scale(h.way, h.at)), [0, 0, 0]),
  };
}

// The next guess is worked out on the tangent plane. Past about 70 degrees that is worse than a blunter one.
function soften({ way, normal }) {
  const lean = vec3.sub(normal, way), steep = vec3.len(lean);
  return steep > 2.8 ? vec3.add(way, vec3.scale(lean, 2.8 / steep)) : normal;
}

/**
 * Move a node to where its rules want it: first every plane a rule holds, by priority, then the defaults for what is
 * left free. Heights and contacts depend on where along a surface the node ends up, so this repeats until it stays.
 */
function settlePosition(n, ready, s) {
  const home = s.home.get(n.id);
  for (let pass = 0; ; pass++) {
    s.effort += ready.length;
    const meeting = meetingPoint();
    const at = [null, null, null], won = [];
    for (const r of ready) {
      const claim = r.row.claim?.(r, n, s);
      if (!claim) continue;
      for (const i of [0, 1, 2]) at[i] ??= claim.at[i];
      for (const plane of planesOf(r, claim, n)) {
        const normal = soften(plane);
        if (meeting.add(normal, vec3.dot(normal, n.pos) + plane.step, 0.01)) won.push({ r, way: plane.way });
      }
    }
    const held = meeting.held.map((h) => h.way);
    for (const i of [0, 2, 1]) meeting.add(unit(i), at[i] ?? home.pos[i], 0.3);
    const before = n.pos;
    n.pos = meeting.point();
    derive(n);
    // A limit only for rules that keep undoing each other. What they miss is reported by the check.
    if (vec3.dist(before, n.pos) < 1e-10 || pass === 50) return { won, held };
  }
}

/** Put one node where its rules want it, given where everything it refers to is now. Returns how far it moved. */
function place(n, rules, s) {
  const before = [...n.matrix, ...n.size];
  const home = s.home.get(n.id);
  const ready = rules.filter((r) => !isMissingSocket(r, s));

  const o = { own: [...home.rot], held: [null, null, null], frame: null, slope: null, flush: null };
  n.kinematics = null;
  for (const r of ready) r.row.turn?.(r, n, s, o);
  if (o.flush !== null && !o.frame && !o.held[1]) o.own[1] = o.flush;
  if (home.keepsRotation) n.rot = [...home.rot];
  else if (o.frame) n.rot = eulerOf(compose(o.frame, rotationOf(o.own)));
  else if (o.slope) n.rot = eulerOf(standOn(o.slope, headingOf(o.own)));
  else n.rot = o.own;
  derive(n);

  const { won, held } = settlePosition(n, ready, s);
  const pushes = ready.filter((r) => r.row.push);
  // Moving clear of one thing can bring it too close to another.
  for (let k = 0, moved = pushes.length > 0; moved && k < 8; k++) {
    moved = false;
    s.effort += pushes.length;
    for (const r of pushes) {
      const step = r.row.push(r, n, held);
      if (!step) continue;
      n.pos = vec3.add(n.pos, step);
      derive(n);
      moved = true;
    }
  }
  s.holders.set(n.id, { position: won, turn: o.held });
  return [...n.matrix, ...n.size].reduce((most, v, k) => Math.max(most, Math.abs(v - before[k])), 0);
}

/**
 * Solve a group of nodes whose rules are all in. Normally that is one node, placed once. Where a turn depends on
 * where its own node ends up (a chair against a wall, facing a table), or two nodes face each other, position and
 * turn define each other, so they are followed until they agree.
 */
function settle(group, rulesOf, s, conflict) {
  const rules = group.flatMap((id) => rulesOf.get(id) ?? []);
  const step = () => group.reduce((most, id) => Math.max(most, place(s.nodes.get(id), rulesOf.get(id) ?? [], s)), 0);
  let moved = step();
  if (group.length === 1 && !rules.some((r) => r.row.aims?.(r.c))) return;
  const limit = 100 + group.length;
  for (let k = 0; moved > 1e-9; k++) {
    if (k === limit || s.effort > s.maxEffort) {
      const names = listed(group.map((id) => `"${id}"`).sort());
      conflict(rules[0], 'CONSTRAINT_CYCLE', {
        nodes: [...group].sort(),
        message: `The rules on ${names} never settle: each move changes what another rule asks for (${listed(rules.map((r) => r.label))})`,
      });
      return;
    }
    moved = step();
  }
}

// ---------------------------------------------------------------------------
// Checking
// ---------------------------------------------------------------------------
const nameOf = (way) => AXIS_NAMES.find((_, i) => Math.abs(way[i]) > 0.9999)
  ?? `the direction [${way.map((v) => Number(v.toFixed(2))).join(', ')}]`;

/** Ask each rule whether the finished layout is what it wanted, looking only at what it controls. */
function checkRule(r, s, conflict, diagnostics) {
  const n = s.nodes.get(r.subject);
  if (isMissingSocket(r, s)) {
    const at = Object.values(r.refs).find((ref) => anchorPosition(ref, s, r) === null);
    const known = Object.keys(s.nodes.get(at.nodeId).worldSockets);
    conflict(r, 'UNKNOWN_REFERENCE', {
      target: `${at.nodeId}.${at.socket}`,
      message: `${r.label}: unknown socket "${at.socket}" on node "${at.nodeId}" (${known.length > 0 ? `it has: ${known.join(', ')}` : 'it has no sockets'})`,
    });
    return;
  }
  // Authored numbers are rounded to about a millimetre, but a millimetre is a lot on a watch hand.
  const tolerance = Math.min(2e-3, Math.max(1e-5, 0.01 * Math.max(...n.worldBounds.size)));
  const holders = s.holders.get(r.subject);
  const unsatisfied = ({ meters = 0, degrees = 0, text, tolerance: slack = tolerance }) => {
    if (meters <= slack && degrees <= 0.1) return;
    const by = [meters > slack && Number.isFinite(meters) ? `${meters.toFixed(4)}m` : null, degrees > 0.1 ? `${degrees.toFixed(2)} degrees` : null]
      .filter(Boolean).join(' and ');
    conflict(r, 'UNSATISFIED', {
      ...(meters > slack ? { errorMeters: meters } : {}),
      ...(degrees > 0.1 ? { errorDegrees: degrees } : {}),
      message: `${r.label} unsatisfied${by ? ` by ${by}` : ''}${text ? `: ${text}` : ''}`,
    });
  };

  const claim = r.row.claim?.(r, n, s);
  const planes = claim ? planesOf(r, claim, n) : [];
  const degrees = (r.row.turned?.(r, n, s) ?? 0) * 180 / Math.PI;
  const winners = planes.filter((p) => Math.abs(p.step) > tolerance).flatMap((p) => {
    const others = holders.position.filter((w) => w.r !== r && Math.abs(vec3.dot(w.way, p.way)) > 1e-3).map((w) => w.r.label);
    return others.length > 0 ? [`${nameOf(p.way)} is set by ${[...new Set(others)].join(' and ')}`] : [];
  });
  if (degrees > 0.1) {
    for (const other of new Set(holders.turn)) if (other && other !== r) winners.push(`the turn is set by ${other.label}`);
  }
  unsatisfied({ meters: Math.hypot(...planes.map((p) => p.step)), degrees, text: winners.join(', ') });
  r.row.check?.(r, n, s, {
    unsatisfied,
    conflict: (code, extra) => conflict(r, code, extra),
    diagnostic: (d) => diagnostics.push(d),
  });
}

function checkPinClearances(pins, s, report) {
  const pairs = new Set();
  for (const { c: pin, subject, refs } of pins) {
    const clearance = pin.clearanceRadius ?? 0;
    if (clearance <= 0) continue;
    const node = s.nodes.get(subject);
    const at = pin.space === 'world' && pin.worldPos ? [...pin.worldPos] : node.pos;
    const low = (node?.worldBounds.min[1] ?? at[1] - clearance) - clearance;
    const high = (node?.worldBounds.max[1] ?? at[1] + clearance) + clearance;
    for (const other of s.nodes.values()) {
      if (other.id === subject || other.id === refs.target?.nodeId) continue;
      if (other.ignorePinClearance || other.collidable === false) continue;
      if (other.worldBounds.max[1] < low || other.worldBounds.min[1] > high) continue;
      const hit = testObbPinClearance(other.obb, at, clearance, { horizontalOnly: true });
      if (!hit.violated) continue;
      pairs.add(pairKey(subject, other.id));
      const name = subject ?? pin.id;
      report({
        code: 'PIN_CLEARANCE_VIOLATION',
        pinId: pin.id ?? subject,
        pinNodeId: name,
        offenderId: other.id,
        pinSpace: pin.space,
        pinPos: [...at],
        distance: hit.distance,
        requiredClearance: clearance,
        penetrationDepth: hit.penetrationDepth,
        penetrationVector: hit.penetrationVector,
        contactPoint: hit.contactPoint,
        message: `Node "${other.id}" violates clearance (${clearance.toFixed(3)}m) of ${pin.space}-pinned "${name}" (distance=${hit.distance.toFixed(3)}m, penetration=${hit.penetrationDepth.toFixed(3)}m)`,
      });
    }
  }
  return pairs;
}

const pairKey = (a, b) => JSON.stringify(a < b ? [a, b] : [b, a]);

function checkOverlaps(nodes, skip, tolerance, report) {
  const rank = new Map(nodes.map((n, i) => [n, i])), found = [];
  // Along x, only things that start before this one ends can touch it.
  const solid = nodes.filter((n) => n.collidable !== false && !n.allowOverlap).sort((a, b) => a.worldBounds.min[0] - b.worldBounds.min[0]);
  for (let i = 0; i < solid.length; i++) {
    const { min, max } = solid[i].worldBounds;
    for (let j = i + 1; j < solid.length && solid[j].worldBounds.min[0] < max[0]; j++) {
      const other = solid[j].worldBounds;
      if (other.min[2] >= max[2] || other.max[2] <= min[2] || other.min[1] >= max[1] || other.max[1] <= min[1]) continue;
      const [a, b] = rank.get(solid[i]) < rank.get(solid[j]) ? [solid[i], solid[j]] : [solid[j], solid[i]];
      if (skip.has(pairKey(a.id, b.id))) continue;
      const hit = testObbOverlap(a.obb, b.obb, tolerance ?? overlapSlack(a.worldBounds, b.worldBounds));
      if (hit.overlaps) found.push({ a, b, hit });
    }
  }
  for (const { a, b, hit } of found.sort((p, q) => rank.get(p.a) - rank.get(q.a) || rank.get(p.b) - rank.get(q.b))) {
    report({
      code: 'OBB_OVERLAP',
      nodeA: a.id,
      nodeB: b.id,
      penetrationDepth: hit.penetrationDepth,
      penetrationVector: hit.penetrationVector,
      message: `Solid overlap between "${a.id}" and "${b.id}" (depth=${hit.penetrationDepth.toFixed(4)}m)`,
    });
  }
}

/**
 * Solve every constraint and pin, then report what could not be met, overlaps and pin clearance violations.
 * A resolved node's `size` is the size it was solved at: draw it at that size when `spanFrame` is set.
 */
export function solveConstraints(nodesInput, constraints = [], pins = [], env = {}) {
  warnUnknownKeys(env, ENV_KEYS, 'solveConstraints env');
  const conflicts = [], diagnostics = [];
  const report = (c) => conflicts.push({ severity: 'error', ...c });
  const conflict = (r, code, extra) => report({
    code,
    kind: r.kind,
    subject: r.subject,
    target: r.c.target ?? r.c.from ?? null,
    ...(r.pin ? { pinId: r.c.id ?? r.subject, target: r.c.socket ?? null } : { constraintIndex: r.index }),
    ...extra,
  });

  const s = { nodes: new Map(), home: new Map(), holders: new Map(), swings: new Map(), surfaces: createSurfaces(), effort: 0, maxEffort: 200_000, env: env ?? {} };
  const list = Array.isArray(nodesInput) ? nodesInput : Object.entries(nodesInput ?? {}).map(([id, n]) => ({ ...n, id }));
  for (const [i, raw] of list.entries()) {
    if (typeof raw?.id !== 'string' || raw.id === '') {
      report({ code: 'INVALID_NODE', message: `Node ${i} needs an "id" string, got ${raw === null || typeof raw !== 'object' ? raw : `id ${raw.id}`}` });
      continue;
    }
    if (s.nodes.has(raw.id)) {
      report({ code: 'DUPLICATE_NODE_ID', nodeId: raw.id, message: `Duplicate node id "${raw.id}" passed to solveConstraints` });
    }
    const n = readNode(raw, raw.id, report, diagnostics);
    s.nodes.set(raw.id, n);
    s.home.set(raw.id, { pos: [...n.pos], rot: [...n.rot], placed: raw.pos != null, keepsRotation: false });
  }

  // Pins first, then rules by priority and content, so the order they were listed in cannot matter.
  const bySortKey = (a, b) => a.rank - b.rank || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
  const pinList = (Array.isArray(pins) ? pins : Object.entries(pins ?? {}).map(([id, pin]) => ({ id, ...pin }))).map((raw) => {
    const c = { ...raw, space: raw.space ?? (raw.socket !== undefined ? 'socket' : 'world') };
    return { c, pin: true, kind: 'pin', rank: c.space === 'socket' ? 1 : 0, key: stableStringify(c) };
  }).sort(bySortKey).filter((r) => {
    const { conflicts: found, refs, label, nodeId } = readPin(r.c, s.nodes);
    conflicts.push(...found);
    return refs && Object.assign(r, { row: PIN_RULES[r.c.space], refs, label, subject: nodeId });
  });
  const ruleList = [...(constraints ?? [])].map((c, index) => ({
    c, index, kind: c?.kind, rank: PRIORITY.indexOf(c?.kind), key: stableStringify(c),
  })).sort(bySortKey).filter((r) => {
    const { conflicts: found, refs, label } = readConstraint(r.c, s.nodes, r.index);
    conflicts.push(...found);
    return refs && Object.assign(r, { row: RULES[r.kind], refs, label, subject: r.c.subject });
  });
  const all = [...pinList.filter((r) => r.subject !== null), ...ruleList];
  for (const r of all) {
    r.target = s.nodes.get(r.refs.target?.nodeId);
    r.home = s.home.get(r.subject);
    r.grounds = [];
    if (r.pin && locksRotation(r.c)) r.home.keepsRotation = true;
  }

  findGrounds(all, s);
  const ids = [...s.nodes.keys()].sort();
  const rules = dropCircles(all, ids, conflict);
  s.maxEffort += 20 * rules.length;
  const rulesOf = new Map();
  const dependencies = new Map();
  for (const r of rules) {
    if (!rulesOf.has(r.subject)) {
      rulesOf.set(r.subject, []);
      dependencies.set(r.subject, []);
    }
    rulesOf.get(r.subject).push(r);
    if (r.row.follows?.(r.c) !== false) dependencies.get(r.subject).push(...targetsOf(r), ...r.grounds.map((g) => g.id));
  }
  for (const group of dependencyGroups(ids, (id) => dependencies.get(id) ?? [])) {
    if (rulesOf.has(group[0])) settle(group, rulesOf, s, conflict);
  }

  for (const r of rules) checkRule(r, s, conflict, diagnostics);

  const skip = checkPinClearances(pinList, s, report);
  for (const r of all) {
    if (r.row.touches) for (const id of targetsOf(r)) skip.add(pairKey(r.subject, id));
  }
  const nodeList = [...s.nodes.values()];
  if (s.env.checkOverlaps !== false) checkOverlaps(nodeList, skip, s.env.overlapTolerance, report);

  const sockets = {};
  for (const n of nodeList) {
    n.matrix = Float32Array.from(n.matrix);
    for (const socket of Object.values(n.worldSockets)) sockets[socket.id] = socket;
  }
  return { resolvedNodes: Object.fromEntries(s.nodes), nodeList, sockets, conflicts, diagnostics };
}
