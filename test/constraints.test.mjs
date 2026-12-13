import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as constraints from '../src/constraints/index.mjs';
import { createPRNG } from '../src/core/index.mjs';

const { constrain: C, solveConstraints } = constraints;
const DEG = Math.PI / 180;
const NO_OVERLAPS = { checkOverlaps: false };
const solve = (nodes, rules, pins = [], env = NO_OVERLAPS) => solveConstraints(nodes, rules, pins, env);
const near = (actual, expected, what, eps = 1e-5) => assert.ok(Math.abs(actual - expected) <= eps, `${what}: ${actual}, expected ${expected}`);
const nearVec = (actual, expected, what, eps = 1e-5) => expected.forEach((v, i) => near(actual[i], v, `${what}[${i}]`, eps));
const clean = (r) => assert.deepEqual(r.conflicts.map((c) => `${c.code}: ${c.message}`), []);
const codes = (r) => r.conflicts.map((c) => c.code).sort();

// Measured from the matrix and bounds alone, with none of the solver's own helpers.
const column = (n, i) => [0, 1, 2].map((k) => n.matrix[i * 4 + k]);
const toWorld = (n, p) => [0, 1, 2].map((k) => n.matrix[k] * p[0] + n.matrix[4 + k] * p[1] + n.matrix[8 + k] * p[2] + n.matrix[12 + k]);
const cornersOf = (n) => [0, 1, 2, 3, 4, 5, 6, 7].map((b) => toWorld(n, [0, 1, 2].map((i) => (b >> i & 1 ? n.localBounds.max : n.localBounds.min)[i])));
const low = (n, i) => Math.min(...cornersOf(n).map((p) => p[i]));
const high = (n, i) => Math.max(...cornersOf(n).map((p) => p[i]));
const mid = (n, i) => (low(n, i) + high(n, i)) / 2;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const minus = (a, b) => a.map((v, i) => v - b[i]);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// The gap between two boxes by brute force on their corners, negative when they overlap. No direction can separate them
// by more than their distance, and one between two features (corner, edge or face) does so exactly, so try them all.
const EDGES = [0, 1, 2, 3, 4, 5, 6, 7].flatMap((b) => [1, 2, 4].filter((bit) => !(b & bit)).map((bit) => [b, b | bit]));
function gapBetween(a, b, move = [0, 0, 0]) {
  const ca = cornersOf(a), cb = cornersOf(b).map((p) => p.map((v, i) => v + move[i]));
  const ways = [0, 1, 2].flatMap((i) => [column(a, i), column(b, i), ...[0, 1, 2].map((j) => cross(column(a, i), column(b, j)))]);
  const toEdge = (p, [q, r]) => {
    const d = minus(r, q), k = Math.max(0, Math.min(1, dot(minus(p, q), d) / dot(d, d)));
    return minus(p, q.map((v, i) => v + d[i] * k));
  };
  for (const [ps, qs] of [[ca, cb], [cb, ca]]) for (const p of ps) for (const [i, j] of EDGES) ways.push(toEdge(p, [qs[i], qs[j]]));
  let most = -Infinity;
  for (const way of ways) {
    const length = Math.hypot(...way);
    if (length < 1e-6) continue;
    const A = ca.map((p) => dot(p, way) / length), B = cb.map((p) => dot(p, way) / length);
    most = Math.max(most, Math.min(...B) - Math.max(...A), Math.min(...A) - Math.max(...B));
  }
  return most;
}
/** `n` rests on `t`: no gap, nothing sunk in, and the contact is underneath. */
function restsUpon(n, t, what) {
  near(gapBetween(t, n), 0, `${what}: gap`, 2e-5);
  assert.ok(gapBetween(t, n, [0, -0.01, 0]) < -1e-4, `${what}: the contact is underneath`);
}
const angleGap = (a, b) => Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b)));
const frontError = (n, p) => angleGap(Math.atan2(column(n, 2)[0], column(n, 2)[2]), Math.atan2(p[0] - n.pos[0], p[2] - n.pos[2]));
function shuffle(rng, list) {
  const out = [...list];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng.range(0, i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}
const layoutOf = (r) => Object.fromEntries(Object.entries(r.resolvedNodes).map(([id, n]) => [id, [...n.pos, ...n.rot, ...n.size]]).sort());
const findingsOf = (r) => r.conflicts.map(({ constraintIndex, ...c }) => c);

// ---------------------------------------------------------------------------
// Random layouts
// ---------------------------------------------------------------------------
const hill = (x, z) => 0.4 * Math.sin(x * 0.21) + 0.3 * Math.cos(z * 0.17);

function randomLayout(seed) {
  const rng = createPRNG(seed);
  const pick = (list) => list[Math.floor(rng.range(0, list.length))];
  const nodes = [], rules = [], pins = [], oracles = [];
  const size = () => [rng.range(0.2, 1), rng.range(0.2, 1), rng.range(0.2, 1)];
  const add = (n) => { nodes.push(n); return n; };
  add({ id: 'floor', size: [200, 0.2, 200], pos: [0, -1, 0] });
  add({ id: 'ramp', size: [30, 0.3, 30], pos: [80, 3, 0], rot: [pick([30, 45]) * DEG, rng.range(-3, 3), 0] });
  // A leaning post, a turned and leaning wall, and two turned walls that meet in a corner.
  const roomYaw = rng.range(-3, 3), c = Math.cos(roomYaw), s = Math.sin(roomYaw);
  add({ id: 'post', size: [0.1, 40, 0.1], pos: [0, 0, 60], rot: [rng.range(-1, 1), rng.range(-3, 3), rng.range(-1, 1)] });
  add({ id: 'wall.1', size: [60, 3, 0.2], pos: [0, 0.5, -60], rot: [rng.range(-0.35, 0.35), rng.range(-3, 3), 0] });
  add({ id: 'wall.x', size: [0.2, 4, 60], pos: [-30 * c, 0.5, 30 * s], rot: [0, roomYaw, 0] });
  add({ id: 'wall.z', size: [60, 4, 0.2], pos: [-30 * s, 0.5, -30 * c], rot: [0, roomYaw, 0] });
  const solid = ['floor', 'ramp'];
  const count = 4 + Math.floor(rng.range(0, 10));
  for (let k = 0; k < count; k++) {
    // Dots, and an id that starts with another id, are both normal.
    const id = pick(['box', 'item.', 'prop.part.']) + k;
    const n = add({ id, size: size(), pos: [rng.range(-20, 20), rng.range(0, 3), rng.range(-20, 20)], rot: rng.range(0, 1) < 0.5 ? undefined : [0, rng.range(-3, 3), 0], sockets: { top: { pos: [0.1, 0.5, 0] } } });
    const want = (fn) => oracles.push([`seed ${seed} ${id}`, (r) => fn(r.resolvedNodes[id], r.resolvedNodes)]);
    const offset = () => [rng.range(1, 9) * pick([-1, 1]), 0, rng.range(1, 9) * pick([-1, 1])];
    const under = (t) => (m, all) => restsUpon(m, all[t], `${id} on ${t}`);
    // On the named side of the target, at the true gap, and flush if nothing has turned it.
    const beside = (t, side, gap, along = {}) => (m, all) => {
      const i = 'xyz'.indexOf(side[1]), out = column(all[t], i).map((v) => (side[0] === '+' ? v : -v));
      near(gapBetween(all[t], m), gap, `${id} against ${t}`, 2e-5);
      assert.ok(dot(minus(m.pos, all[t].pos), out) > 0, `${id} is on side ${side} of ${t}`);
      for (const [k, v] of Object.entries(along)) near(dot(minus(m.pos, all[t].pos), column(all[t], k)), v, 'along the face');
      if (!n.rot && !rules.some((c) => c.subject === id && c.kind === 'facing')) {
        near(angleGap(Math.atan2(column(m, 2)[0], column(m, 2)[2]), Math.atan2(column(all[t], 2)[0], column(all[t], 2)[2])), 0, 'stands flush');
      }
    };
    let turns = true;
    switch (pick(['floor', 'ramp', 'stack', 'flat', 'ground', 'slope', 'wall', 'side', 'corner', 'pole', 'pin', 'socket', 'hinge', 'axle', 'span', 'aligned'])) {
      case 'floor': rules.push(C.on(id, 'floor', { offset: offset() })); want(under('floor')); break;
      case 'ramp': rules.push(C.on(id, 'ramp', { uv: [rng.range(0, 1), rng.range(0, 1)] })); want(under('ramp')); break;
      case 'stack': {
        const t = pick(solid);
        delete n.pos; // without one it goes to the middle
        rules.push(C.on(id, t));
        want(under(t));
        break;
      }
      case 'ground': rules.push(C.ground(id)); want((m) => near(low(m, 1), hill(m.pos[0], m.pos[2]), 'ground')); break;
      case 'slope':
        rules.push(C.ground(id, { alignToNormal: true }));
        want((m) => {
          const e = 1e-3, [x, , z] = m.pos, up = column(m, 1);
          near(up[0] / up[1], -(hill(x + e, z) - hill(x - e, z)) / (2 * e), 'slope x', 1e-3);
          near(up[2] / up[1], -(hill(x, z + e) - hill(x, z - e)) / (2 * e), 'slope z', 1e-3);
        });
        break;
      case 'flat':
        rules.push(C.on(id, 'ramp', { uv: [rng.range(0.1, 0.9), rng.range(0.1, 0.9)], alignToNormal: true }));
        want((m, all) => { under('ramp')(m, all); nearVec(column(m, 1), column(all.ramp, 1), 'lies flat'); });
        break;
      case 'wall': {
        const gap = pick([0, rng.range(0, 0.5)]), side = pick(['+z', '-z']), x = rng.range(1, 20) * pick([-1, 1]);
        rules.push(C.against(id, 'wall.1', { side, gap, offset: [x, 0, 0] }), C.on(id, 'floor'));
        want((m, all) => { beside('wall.1', side, gap, { 0: x })(m, all); under('floor')(m, all); });
        break;
      }
      case 'side': {
        const t = pick(solid.slice(1)), side = pick(['+x', '-x', '+y', '-y', '+z', '-z']), gap = pick([0, rng.range(0, 0.5)]);
        delete n.pos;
        rules.push(C.against(id, t, { side, gap }));
        want(beside(t, side, gap));
        break;
      }
      case 'corner':
        rules.push(C.against(id, 'wall.x', { side: '+x' }), C.against(id, 'wall.z', { side: '+z' }), C.ground(id));
        want((m, all) => {
          beside('wall.x', '+x', 0)(m, all);
          beside('wall.z', '+z', 0)(m, all);
          near(low(m, 1), hill(m.pos[0], m.pos[2]), 'corner ground');
        });
        break;
      case 'pole':
        rules.push(C.coaxial(id, 'post'), C.ground(id));
        want((m, all) => {
          near(Math.hypot(...cross(minus(m.pos, all.post.pos), column(all.post, 1))), 0, 'on the post');
          near(low(m, 1), hill(m.pos[0], m.pos[2]), 'at its foot');
        });
        turns = false;
        break;
      case 'pin': {
        const worldPos = [rng.range(-20, 20), rng.range(0, 3), rng.range(-20, 20)];
        pins.push({ id: `pin_${id}`, target: id, space: 'world', worldPos });
        want((m) => nearVec(m.pos, worldPos, 'world pin'));
        break;
      }
      case 'socket': {
        const host = pick(solid.slice(2).concat(id));
        if (host === id) { rules.push(C.ground(id)); break; }
        pins.push({ id: `pin_${id}`, target: id, space: 'socket', socket: `${host}.top` });
        want((m, all) => nearVec([m.pos[0], low(m, 1), m.pos[2]], toWorld(all[host], [0.1, 0.5, 0]), 'socket pin'));
        break;
      }
      case 'hinge': {
        const t = pick(solid.slice(1)), angle = rng.range(-2, 2), arm = [rng.range(0.3, 1), 0, 0];
        rules.push(C.revolute(id, t, { angle, armOffset: arm, socket: t === 'ramp' ? undefined : 'top' }));
        want((m, all) => {
          const h = all[t], at = t === 'ramp' ? [0, 0, 0] : [0.1, 0.5, 0];
          nearVec(m.pos, toWorld(h, [at[0] + arm[0] * Math.cos(angle), at[1], at[2] - arm[0] * Math.sin(angle)]), 'hinge');
          nearVec(column(m, 1), column(h, 1), 'hinge axis');
        });
        turns = false;
        break;
      }
      case 'axle': {
        const t = pick(solid), along = rng.range(0.5, 2);
        rules.push(C.coaxial(id, t, { axis: 'y', axialOffset: along }));
        want((m, all) => {
          const up = column(all[t], 1);
          nearVec(m.pos, all[t].pos.map((v, i) => v + up[i] * along), 'axle');
          nearVec(column(m, 1), up, 'axle direction');
        });
        turns = false;
        break;
      }
      case 'span': {
        const t = pick(solid), to = [rng.range(5, 12), rng.range(0, 4), rng.range(5, 12)];
        rules.push(C.span(id, t, to, { slopePitch: true, width: 1.5 }));
        want((m, all) => {
          const half = m.size[2] / 2, top = m.size[1] / 2;
          nearVec(toWorld(m, [0, top, -half]), all[t].pos, 'span start');
          nearVec(toWorld(m, [0, top, half]), to, 'span end');
          near(m.size[0], 1.5, 'span width');
        });
        turns = false;
        break;
      }
      default: {
        const t = pick(solid);
        rules.push(C.on(id, 'floor'), C.align(id, t, { axes: ['x'], mode: 'min' }));
        if (t === 'ramp') rules.pop();
        else want((m, all) => { near(low(m, 0), low(all[t], 0), 'aligned'); under('floor')(m, all); });
      }
    }
    n.turns = turns;
    solid.push(id);
  }
  // Anything free to turn may face anything else, including things that face it or stand on it.
  const loose = nodes.filter((n) => n.turns);
  for (const n of loose) {
    if (rng.range(0, 1) < 0.5) continue;
    const other = pick(nodes);
    const spot = [rng.range(-25, 25), 1, rng.range(-25, 25)];
    const useNode = other !== n && !restsOn(other.id, n.id, rules, pins);
    rules.push(C.facing(n.id, useNode ? other.id : spot));
    oracles.push([`seed ${seed} ${n.id} facing`, (r) => {
      const m = r.resolvedNodes[n.id], p = useNode ? r.resolvedNodes[other.id].pos : spot;
      if (Math.hypot(p[0] - m.pos[0], p[2] - m.pos[2]) > 1e-3) near(frontError(m, p), 0, 'facing', 1e-5);
    }]);
  }
  for (const n of nodes) delete n.turns;
  return { rng, nodes, rules, pins, oracles };
}

// True when `id` is carried by `base`, so turning `base` to face it would move it round and round.
function restsOn(id, base, rules, pins) {
  const hosts = [...rules.filter((c) => c.subject === id && c.kind !== 'facing').flatMap((c) => [c.target, c.from]),
    ...pins.filter((p) => p.target === id && p.socket).map((p) => p.socket.slice(0, -4))].filter((t) => typeof t === 'string');
  return hosts.some((t) => t === base || restsOn(t, base, rules, pins));
}

test('random layouts: every rule holds, and the order of nodes, rules and pins changes nothing', () => {
  for (let seed = 1; seed <= 500; seed++) {
    const { rng, nodes, rules, pins, oracles } = randomLayout(seed);
    const env = { ...NO_OVERLAPS, sampleHeight: hill };
    const first = solve(nodes, rules, pins, env);
    assert.deepEqual(first.conflicts.map((c) => c.message), [], `seed ${seed}`);
    for (const [what, check] of oracles) {
      try { check(first); } catch (e) { e.message = `${what}: ${e.message}`; throw e; }
    }
    for (let k = 0; k < 3; k++) {
      const again = solve(shuffle(rng, nodes), shuffle(rng, rules), shuffle(rng, pins), env);
      assert.deepEqual(layoutOf(again), layoutOf(first), `seed ${seed} shuffle ${k}`);
    }
  }
});

test('contradicting rules: the same layout and the same findings in any order, and each loser is reported', () => {
  const rng = createPRNG(5);
  const ids = ['a', 'b', 'c', 'd'];
  const nodes = ids.map((id, i) => ({ id, size: [1, 1, 1], pos: [i * 4, i, 0] }));
  for (let seed = 0; seed < 200; seed++) {
    const pair = () => shuffle(rng, ids).slice(0, 2);
    const random = [() => C.on(...pair()), () => C.against(...pair(), { side: '-z' }), () => C.align(...pair()), () => C.ground(pair()[0]),
      () => C.facing(...pair()), () => C.avoid(...pair(), { mode: 'resolve', minDistance: 1 }), () => C.coaxial(...pair())];
    const rules = Array.from({ length: 6 }, () => random[Math.floor(rng.range(0, random.length))]());
    const pins = [{ id: 'p1', target: 'a', worldPos: [1, 2, 3] }, { id: 'p2', target: 'a', worldPos: [seed % 2 ? 1 : 2, 2, 3] }];
    const first = solve(nodes, rules, pins);
    const again = solve(shuffle(rng, nodes), shuffle(rng, rules), shuffle(rng, pins));
    assert.deepEqual(layoutOf(again), layoutOf(first));
    assert.deepEqual(findingsOf(again), findingsOf(first));
    assert.equal(first.conflicts.some((c) => c.pinId && c.code === 'UNSATISFIED'), seed % 2 === 0, 'two pins that disagree');
  }
});

// ---------------------------------------------------------------------------
// Rooms
// ---------------------------------------------------------------------------
test('a furnished room is accepted, with overlaps checked', () => {
  const r = solveConstraints([
    { id: 'floor', size: [8, 0.2, 8], pos: [0, -0.1, 0] },
    { id: 'wall', size: [8, 3, 0.2], pos: [0, 1.5, -4.1] },
    { id: 'shelf', size: [1, 2, 0.4] },
    { id: 'table', size: [2, 0.8, 1], pos: [1, 0, 1] },
    { id: 'lamp', size: [0.2, 0.4, 0.2] },
    { id: 'cup', size: [0.1, 0.1, 0.1] },
    { id: 'chair1', size: [0.5, 1, 0.5], pos: [-3, 0, 1] },
    { id: 'chair2', size: [0.5, 1, 0.5], pos: [-1.5, 0, 2] },
  ], [
    C.against('shelf', 'wall', { side: '+z' }), C.ground('shelf'),
    C.ground('table'), C.on('lamp', 'table', { offset: [0.7, 0, -0.3] }),
    C.on('cup', 'table'), C.align('cup', 'lamp', { axes: ['x'] }),
    C.ground('chair1'), C.ground('chair2'),
    C.facing('chair1', 'chair2'), C.facing('chair2', 'chair1'),
    C.clearance('chair1', 'chair2', { minDistance: 0.5 }), C.clearance('chair2', 'chair1', { minDistance: 0.5 }),
  ]);
  clean(r);
  const n = r.resolvedNodes;
  nearVec(n.shelf.pos, [0, 1, -3.8], 'shelf');
  nearVec(n.cup.pos, [1.7, 0.85, 1], 'cup');
  near(frontError(n.chair1, n.chair2.pos), 0, 'chair1 faces chair2');
  near(frontError(n.chair2, n.chair1.pos), 0, 'chair2 faces chair1');
});

test('chairs against opposite walls facing each other, each turned by the other', () => {
  const r = solve([
    { id: 'west', size: [0.2, 3, 6], pos: [-3, 1.5, 0] }, { id: 'east', size: [0.2, 3, 6], pos: [3, 1.5, 0] },
    { id: 'a', size: [0.5, 1, 0.9] }, { id: 'b', size: [0.6, 1, 0.4] },
  ], [
    C.against('a', 'west', { side: '+x', offset: [0, 0, 2] }), C.ground('a'), C.facing('a', 'b'),
    C.against('b', 'east', { side: '-x', offset: [0, 0, -2] }), C.ground('b'), C.facing('b', 'a'),
  ]);
  clean(r);
  const { a, b } = r.resolvedNodes;
  near(low(a, 0), -2.9, 'a touches the west wall');
  near(high(b, 0), 2.9, 'b touches the east wall');
  near(frontError(a, b.pos), 0, 'a faces b');
  near(frontError(b, a.pos), 0, 'b faces a');
});

test('a door turns once, on walls at any angle and with or without its own angle', () => {
  for (const yaw of [0, 30, 45, 90, 200]) {
    for (const own of [0, 25]) {
      const r = solve([
        { id: 'wall', size: [4, 3, 0.2], rot: [0, yaw * DEG, 0], sockets: { hinge: { pos: [1, 0, 0] } } },
        { id: 'door', size: [1, 2, 0.05], rot: [0, own * DEG, 0] },
      ], [C.revolute('door', 'wall', { socket: 'hinge', armOffset: [0.5, 0, 0] })]);
      clean(r);
      const turn = (yaw + own) * DEG, wall = yaw * DEG;
      near(angleGap(r.resolvedNodes.door.rot[1], turn), 0, `door at ${yaw}+${own}`);
      nearVec(r.resolvedNodes.door.pos, [Math.cos(wall) + 0.5 * Math.cos(turn), 0, -Math.sin(wall) - 0.5 * Math.sin(turn)], 'door');
    }
  }
});

test('things stand on 30 and 45 degree ramps, out to the rim', () => {
  for (const deg of [30, 45]) {
    for (const rot of [[deg * DEG, 0, 0], [0, 0, deg * DEG], [deg * DEG, 0.7, 0]]) {
      for (const opts of [{}, { uv: [0, 0] }, { uv: [1, 1] }, { uv: [0.2, 0.7] }, { offset: [0.8, 0, -0.5] }, { alignToNormal: true }]) {
        const r = solve([{ id: 'ramp', size: [6, 0.4, 6], pos: [1, 2, 3], rot }, { id: 'box', size: [0.5, 0.5, 0.5], rot: [0.2, 0.4, 0] }], [C.on('box', 'ramp', opts)]);
        clean(r);
        const { ramp, box } = r.resolvedNodes, up = column(ramp, 1);
        restsUpon(box, ramp, `${deg} ${JSON.stringify(opts)}`);
        if (opts.alignToNormal) nearVec(column(box, 1), up, 'lies flat');
        if (opts.uv) {
          const spot = toWorld(ramp, [opts.uv[0] * 6 - 3, 0.2, opts.uv[1] * 6 - 3]);
          nearVec([box.pos[0], box.pos[2]], [spot[0], spot[2]], 'uv spot');
        }
      }
    }
  }
});

// ---------------------------------------------------------------------------
// Each rule
// ---------------------------------------------------------------------------
test('ground with alignToNormal, and facing, agree in either order', () => {
  const n = [0.3, 0.8, 0.5].map((v) => v / Math.hypot(0.3, 0.8, 0.5));
  const env = { sampleHeight: (x, z) => -(n[0] * x + n[2] * z) / n[1], sampleNormal: () => n };
  const rules = [C.ground('rock', { alignToNormal: true }), C.facing('rock', [5, 0, 5])];
  for (const list of [rules, [...rules].reverse()]) {
    const r = solve([{ id: 'rock', size: [2, 1, 2] }], list, [], env);
    clean(r);
    const { rock } = r.resolvedNodes;
    nearVec(column(rock, 1), n, 'up follows the slope');
    near(frontError(rock, [5, 0, 5]), 0, 'and it faces the target');
    near(dot(n, toWorld(rock, [1, -0.5, -1])), 0, 'the whole base lies on the slope');
  }
  const flat = solve([{ id: 'rock', size: [2, 1, 2] }], rules, [], { sampleHeight: env.sampleHeight });
  nearVec(column(flat.resolvedNodes.rock, 1), n, 'the normal comes from sampleHeight when there is no sampleNormal');
});

test('coaxial follows the axle, not how far the target has spun', () => {
  const hub = { id: 'hub', size: [0.5, 0.3, 0.5], rot: [0, 10 * DEG, 0], pos: [3, 0.25, 0] };
  const spun = solve([{ id: 'gear', size: [2, 0.2, 2], rot: [0, 40 * DEG, 0] }, hub], [C.coaxial('hub', 'gear')]);
  clean(spun);
  nearVec(spun.resolvedNodes.hub.pos, [0, 0.25, 0], 'hub');
  near(spun.resolvedNodes.hub.rot[1], 10 * DEG, 'hub keeps its own spin');

  const locked = solve([{ id: 'gear', size: [2, 0.2, 2], rot: [0, 40 * DEG, 0] }, hub], [C.coaxial('hub', 'gear', { lockRotation: true, phase: 5 * DEG })]);
  near(locked.resolvedNodes.hub.rot[1], 45 * DEG, 'lockRotation turns with the target');

  const tilted = solve([{ id: 'axle', size: [0.1, 4, 0.1], rot: [0, 0, 30 * DEG] }, { ...hub, pos: [0, 0, 0] }], [C.coaxial('hub', 'axle', { axialOffset: 1 })]);
  clean(tilted);
  nearVec(column(tilted.resolvedNodes.hub, 1), column(tilted.resolvedNodes.axle, 1), 'hub leans with the axle');
  nearVec(tilted.resolvedNodes.hub.pos, [-0.5, Math.cos(30 * DEG), 0], 'hub along the axle');
});

test('a shelf stands flush against a wall turned any way, on the face that was named', () => {
  for (const yaw of [0, 30, 45, 90, 135, 200]) {
    const wall = { id: 'wall', size: [4, 3, 0.2], pos: [1, 1.5, 2], rot: [0, yaw * DEG, 0] };
    const shelf = { id: 'shelf', size: [1, 2, 0.4] };
    const rules = [C.against('shelf', 'wall', { side: '+z', offset: [0.5, 0, 0] }), C.ground('shelf')];
    const want = toWorld({ matrix: solve([wall], []).resolvedNodes.wall.matrix }, [0.5, -0.5, 0.3]);
    // Left alone, or already turned to match: the same place, not turned twice.
    for (const node of [shelf, { ...shelf, rot: [0, yaw * DEG, 0] }]) {
      const r = solve([wall, node], rules);
      clean(r);
      assert.deepEqual(r.diagnostics, []);
      nearVec(r.resolvedNodes.shelf.pos, want, `wall at ${yaw}`);
      near(angleGap(r.resolvedNodes.shelf.rot[1], yaw * DEG), 0, 'turned with the wall');
    }
  }
});

test('against: who turns the subject, and what is said when it does not stand flush', () => {
  const wall = { id: 'wall', size: [4, 3, 0.2], rot: [0, 30 * DEG, 0] }, box = { id: 'box', size: [1, 1, 1] };
  const run = (opts, rules = [], more = {}) => solve([wall, { ...box, ...more }], [C.against('box', 'wall', { side: '+z', ...opts }), ...rules]);
  const yaw = (r) => r.resolvedNodes.box.rot[1] / DEG;

  for (const r of [run({ alignYaw: false }), run({}, [], { rot: [0, 10 * DEG, 0] }), run({}, [C.facing('box', [9, 0, 2])])]) {
    clean(r);
    near(gapBetween(r.resolvedNodes.wall, r.resolvedNodes.box), 0, 'it still touches');
    assert.deepEqual(r.diagnostics.map((d) => d.kind), ['against_not_flush']);
  }
  near(yaw(run({ alignYaw: false })), 0, 'alignYaw: false leaves it');
  near(yaw(run({}, [], { rot: [0, 10 * DEG, 0] })), 10, 'a turn someone chose is kept');
  near(run({ alignYaw: false }).diagnostics[0].degrees, 30, 'degrees');

  const forced = run({ alignYaw: true }, [C.facing('box', [9, 0, 2])], { rot: [0, 10 * DEG, 0] });
  near(yaw(forced), 30, 'alignYaw: true insists');
  assert.deepEqual(forced.conflicts.map((c) => c.kind), ['facing']);
});

test('against measures the gap between the real shapes', () => {
  // A crate turned 45 degrees against a thin post: its corner would pass the post, so it is its side that touches.
  const post = { id: 'post', size: [0.1, 2, 0.1] }, crate = { id: 'crate', size: [1, 1, 1], rot: [0, 45 * DEG, 0] };
  for (const offset of [[0, 0, 0], [0.3, 0, 0], [0.3, 0.2, 0]]) {
    const r = solve([post, crate], [C.against('crate', 'post', { side: '+z', gap: 0.1, offset })]);
    clean(r);
    near(gapBetween(r.resolvedNodes.post, r.resolvedNodes.crate), 0.1, 'gap');
  }
  const sunk = solve([post, { ...crate, rot: undefined }], [C.against('crate', 'post', { side: '+z', gap: -0.02 })]);
  clean(sunk);
  near(gapBetween(sunk.resolvedNodes.post, sunk.resolvedNodes.crate), -0.02, 'a negative gap sinks it in');

  const missed = solve([post, crate], [C.against('crate', 'post', { side: '+z', offset: [3, 0, 0] })]);
  assert.match(missed.conflicts[0].message, /against\("crate", "post"\) unsatisfied by 2\.\d+m: it is beside that face/);
});

test('coaxial and ground: it slides down a leaning axle, or says why it cannot', () => {
  const hub = { id: 'hub', size: [0.6, 0.2, 0.6] };
  const axle = (rot, pos = [0, 2, 0]) => ({ id: 'axle', size: [0.1, 8, 0.1], pos, rot });
  for (const deg of [5, 30, 70]) {
    for (const env of [{}, { sampleHeight: (x, z) => 0.5 * x - 0.3 * z }, { sampleHeight: hill }]) {
      const r = solve([axle([0.2, 0.5, deg * DEG]), hub], [C.ground('hub'), C.coaxial('hub', 'axle')], [], env);
      clean(r);
      const { hub: h, axle: a } = r.resolvedNodes;
      near(Math.hypot(...cross(minus(h.pos, a.pos), column(a, 1))), 0, `${deg}: on the axle`);
      near(low(h, 1), env.sampleHeight?.(h.pos[0], h.pos[2]) ?? 0, `${deg}: on the ground`);
    }
  }
  const ramp = { id: 'ramp', size: [20, 0.2, 20], rot: [30 * DEG, 0, 0] };
  const onRamp = solve([axle([0, 0, 40 * DEG]), hub, ramp], [C.coaxial('hub', 'axle'), C.on('hub', 'ramp')]);
  clean(onRamp);
  restsUpon(onRamp.resolvedNodes.hub, onRamp.resolvedNodes.ramp, 'hub on the ramp');

  const said = (rules, rot) => solve([axle(rot), hub], rules).conflicts.map((c) => c.message);
  assert.deepEqual(said([C.ground('hub'), C.coaxial('hub', 'axle')], [0, 0, 90 * DEG]),
    ['ground("hub") unsatisfied by 1.7000m: y is set by coaxial("hub", "axle")']);
  assert.match(said([C.ground('hub'), C.coaxial('hub', 'axle', { axialOffset: 1 })], [0, 0, 30 * DEG])[0],
    /^ground\("hub"\) unsatisfied by .*m: y is set by coaxial/);
});

test('coaxial and gearRatio on one gear give the same turn in either order', () => {
  const gear = (id, teeth, yaw = 0) => ({ id, gear: { teeth, module: 0.1 }, size: [teeth * 0.1, 0.1, teeth * 0.1], rot: [0, yaw, 0] });
  const rules = [C.gearRatio('b', 'a', { phase: 0 }), C.coaxial('b', 'a', { axialOffset: 0.5 })];
  for (const list of [rules, [...rules].reverse()]) {
    const r = solve([gear('a', 24, 0.7), gear('b', 12)], list);
    clean(r);
    near(r.resolvedNodes.b.rot[1], -1.4, 'b');
  }
});

test('gears mesh on tilted shafts, and drivers keep whole turns', () => {
  const gear = (id, teeth, rot) => ({ id, gear: { teeth, module: 0.1 }, size: [teeth * 0.1, 0.1, teeth * 0.1], rot });
  const tilted = solve([gear('a', 24, [50 * DEG, 0.3, 0.2]), gear('b', 12)], [C.tangent('b', 'a', { theta: 0.6 }), C.gearRatio('b', 'a')]);
  clean(tilted);
  assert.ok(tilted.diagnostics.find((d) => d.kind === 'gear_mesh_check').phaseError < 1e-6);
  const { a, b } = tilted.resolvedNodes;
  near(dot(column(a, 1), b.pos), 0, 'b lies in the plane of a');
  near(Math.hypot(...b.pos), 1.8, 'centre distance');

  const turned = solve([gear('a', 24, [0, 100, 0]), gear('b', 12)], [C.gearRatio('b', 'a', { phase: 0 })]);
  near(turned.resolvedNodes.b.rot[1], -200, 'sixteen turns in, two to one');
});

test('a tangent without theta goes where other rules put it, and is still checked', () => {
  const gear = (id, teeth) => ({ id, gear: { teeth, module: 0.1 }, size: [teeth * 0.1, 0.1, teeth * 0.1] });
  const plate = { id: 'plate', size: [10, 0.2, 10] };
  const at = (x, z) => solve([plate, gear('a', 24), gear('b', 12)], [C.on('a', 'plate'), C.on('b', 'plate', { offset: [x, 0, z] }), C.tangent('b', 'a')]);
  const d = 1.8 / Math.SQRT2;
  clean(at(d, d));
  assert.ok(at(d, d).diagnostics[0].phaseError < 1e-6);
  assert.deepEqual(codes(at(2, 2)), ['UNSATISFIED']);
  assert.deepEqual(codes(at(1, 1)), ['GEAR_INTERPENETRATION']);
});

test('every rule type is checked after solving', () => {
  const nodes = () => [
    { id: 't', size: [2, 1, 2], gear: { teeth: 20, module: 0.1 }, rot: [0, 0.5, 0] },
    { id: 's', size: [1, 1, 1], gear: { teeth: 10, module: 0.1 } },
  ];
  const pin = [{ id: 'p', target: 's', worldPos: [7, 7, 7], lock: 'all' }];
  for (const rule of [
    C.on('s', 't'), C.on('s', 't', { alignYaw: true }), C.against('s', 't'), C.ground('s'), C.align('s', 't'), C.facing('s', 't'),
    C.coaxial('s', 't'), C.revolute('s', 't'), C.span('s', [0, 0, 0], [1, 0, 0]), C.tangent('s', 't', { theta: 0 }), C.gearRatio('s', 't'),
    C.clearance('s', 't', { minDistance: 50 }), C.avoid('s', 't', { minDistance: 50, mode: 'resolve' }),
  ]) {
    const found = solve(nodes(), [rule], pin).conflicts;
    assert.ok(found.length > 0, `${rule.kind} was held off its place and nobody noticed`);
    assert.ok(found.every((c) => c.constraintIndex === 0 && c.kind === rule.kind && c.message.includes('"s"')), JSON.stringify(found));
  }
});

test('an unmet rule says by how much, and which rule won', () => {
  const r = solve([{ id: 'table', size: [2, 1, 2], pos: [0, 0.5, 0] }, { id: 'cup', size: [0.1, 0.1, 0.1] }], [C.ground('cup'), C.on('cup', 'table')]);
  assert.deepEqual(r.conflicts.map((c) => c.message), ['ground("cup") unsatisfied by 1.0000m: y is set by on("cup", "table")']);
  near(r.conflicts[0].errorMeters, 1, 'errorMeters');
});

test('on is not met by standing beside the target', () => {
  const r = solve([{ id: 'table', size: [2, 1, 2] }, { id: 'lamp', size: [0.2, 1, 0.2], pos: [9, 0, 0] }, { id: 'cup', size: [0.1, 0.1, 0.1] }],
    [C.on('cup', 'table'), C.align('cup', 'lamp', { axes: ['x'] })]);
  assert.match(r.conflicts[0].message, /to the side of "table"/);
});

// ---------------------------------------------------------------------------
// Circles
// ---------------------------------------------------------------------------
test('only rules that place things can form a circle', () => {
  const two = [{ id: 'a', size: [1, 1, 1] }, { id: 'b', size: [1, 1, 1], pos: [4, 0, 1] }];
  clean(solve(two, [C.facing('a', 'b'), C.facing('b', 'a')]));
  clean(solve(two, [C.clearance('a', 'b'), C.clearance('b', 'a')]));
  clean(solve(two, [C.avoid('a', 'b', { minDistance: 6, mode: 'resolve' }), C.avoid('b', 'a', { minDistance: 6, mode: 'resolve' })]));
  clean(solve(two, [C.align('a', 'b', { axes: ['x'] }), C.align('b', 'a', { axes: ['z'] })]));
  clean(solve(two, [C.on('a', 'b'), C.facing('b', 'a')]));

  const circle = solve([...two, { id: 'c', size: [1, 1, 1] }], [C.on('a', 'b'), C.on('b', 'c'), C.on('c', 'a'), C.facing('a', 'b')]);
  assert.deepEqual(codes(circle), ['CONSTRAINT_CYCLE', 'CONSTRAINT_CYCLE', 'CONSTRAINT_CYCLE']);
  assert.deepEqual(circle.conflicts[0].nodes, ['a', 'b', 'c']);
  assert.deepEqual(codes(solve(two, [C.on('a', 'a')])), ['CONSTRAINT_CYCLE']);
  // A pin holds one of them, so nothing waits any more. What cannot be met is reported as that.
  assert.deepEqual(codes(solve([two[0], { ...two[1], pos: undefined }], [C.on('a', 'b'), C.on('b', 'a')], [{ id: 'a', worldPos: [0, 0, 0] }])), ['UNSATISFIED']);
});

test('a table that faces a lamp it carries round with it is reported, not left spinning', () => {
  const r = solve([{ id: 'table', size: [2, 1, 2] }, { id: 'lamp', size: [0.2, 0.4, 0.2] }], [C.on('lamp', 'table', { uv: [0.9, 0.5] }), C.facing('table', 'lamp')]);
  assert.ok(r.conflicts.some((c) => /never settle/.test(c.message)));
});

test('a stack of 5000 boxes solves', () => {
  const nodes = Array.from({ length: 5000 }, (_, i) => ({ id: `box.${i}`, size: [1, 1, 1] }));
  const r = solve(nodes, nodes.slice(1).map((n, i) => C.on(n.id, `box.${i}`)).reverse());
  clean(r);
  near(r.resolvedNodes['box.4999'].pos[1], 4999, 'top', 1e-6);
});

// ---------------------------------------------------------------------------
// Pins
// ---------------------------------------------------------------------------
test('pins work without any rule, and things can stand on what they hold', () => {
  const nodes = [{ id: 'post.1', size: [0.2, 2, 0.2], pos: [3, 1, 0], sockets: { hook: { pos: [0, 1, 0] } } }, { id: 'lamp', size: [0.4, 0.4, 0.4] }, { id: 'bird', size: [0.1, 0.1, 0.1] }];
  const pin = { id: 'p', target: 'lamp', space: 'socket', socket: 'post.1.hook' };
  const alone = solve(nodes, [], [pin]);
  clean(alone);
  nearVec(alone.resolvedNodes.lamp.pos, [3, 2.2, 0], 'lamp');
  const both = solve(nodes, [C.on('bird', 'lamp')], [pin]);
  clean(both);
  nearVec(both.resolvedNodes.bird.pos, [3, 2.45, 0], 'bird on the pinned lamp');
  const chain = solve([...nodes, { id: 'tag', size: [0.1, 0.1, 0.1] }].map((n) => (n.id === 'lamp' ? { ...n, sockets: { under: { pos: [0, -0.2, 0] } } } : n)), [],
    [{ id: 'q', target: 'tag', socket: 'lamp.under' }, pin]);
  nearVec(chain.resolvedNodes.tag.pos, [3, 2.05, 0], 'a pin on a pinned node, listed first');
});

test('a position pin leaves the turn free, and a full lock does not', () => {
  const nodes = [{ id: 'chair', size: [0.5, 1, 0.5] }, { id: 'table', size: [1, 1, 1], pos: [5, 0, 5] }];
  const pin = (lock) => [{ id: 'chair', space: 'world', worldPos: [1, 0, 1], lock }];
  const free = solve(nodes, [C.facing('chair', 'table')], pin('position'));
  clean(free);
  near(free.resolvedNodes.chair.rot[1], 45 * DEG, 'chair faces the table');
  nearVec(free.resolvedNodes.chair.pos, [1, 0, 1], 'and stays put');
  assert.deepEqual(codes(solve(nodes, [C.facing('chair', 'table')], pin('all'))), ['UNSATISFIED']);
});

test('broken pins are reported', () => {
  const nodes = [{ id: 'lamp', size: [1, 1, 1], sockets: { top: {} } }, { id: 'post', size: [1, 1, 1], sockets: { top: {} } }];
  const message = (pin) => solve(nodes, [], [pin]).conflicts.map((c) => c.message).join('\n');
  assert.match(message({ id: 'p', target: 'lmap', worldPos: [0, 0, 0] }), /unknown node "lmap"\. Did you mean "lamp"\?/);
  assert.match(message({ id: 'p', target: 'lamp', socket: 'pots.top' }), /unknown node "pots\.top"/);
  assert.match(message({ id: 'p', target: 'lamp', socket: 'post.tip' }), /unknown socket "tip" on node "post" \(it has: top\)/);
  assert.match(message({ id: 'p', target: 'lamp', worldPos: [NaN, 0, 0] }), /invalid worldPos/);
  assert.match(message({ id: 'p', target: 'lamp', worldpos: [0, 0, 0] }), /Did you mean "worldPos"\?/);
});

// ---------------------------------------------------------------------------
// Options and references
// ---------------------------------------------------------------------------
test('misspelled options and bad values are reported with the id and the nearest name', () => {
  const nodes = [{ id: 'a', size: [1, 1, 1] }, { id: 'b', size: [1, 1, 1], pos: [3, 0, 0] }];
  const said = (rule) => solve(nodes, [rule]).conflicts.map((c) => `${c.code} ${c.message}`).join('\n');
  for (const [rule, text] of [
    [C.against('a', 'b', { gapp: 1 }), /INVALID_OPTION against\("a", "b"\) has an unknown option "gapp"\. Did you mean "gap"\?/],
    [C.against('a', 'b', { side: '+X' }), /invalid side "\+X".*Did you mean "\+x"\?/],
    [C.align('a', 'b', { axes: ['X'] }), /invalid axes/],
    [C.align('a', 'b', { mode: 'centre' }), /Did you mean "center"\?/],
    [C.clearance('a', 'b', { minDistance: NaN }), /invalid minDistance NaN: use a number of 0 or more/],
    [C.on('a', 'b', { offset: [1, 2] }), /invalid offset \[1,2\]: use an array of 3 finite numbers/],
    [C.coaxial('a', 'b', { phase: 1 }), /phase needs lockRotation/],
    [C.revolute('a', 'b', { minAngle: 2, maxAngle: 1 }), /minAngle is larger than maxAngle/],
    [{ kind: 'onn', subject: 'a', target: 'b' }, /UNKNOWN_KIND.*Did you mean "on"\?/],
  ]) assert.match(said(rule), text);
  const typo = solve(nodes, [C.against('a', 'b', { gapp: 1 })]);
  near(typo.resolvedNodes.a.pos[0], 4, 'the rest of the rule still applies');
});

test('bad nodes are reported, not turned into NaN', () => {
  const r = solve([{ id: 'a', size: [1, 1, 1], pos: [NaN, 0, 0] }, { id: 'b', size: [1, 'x', 1] }, { id: 'c' }], []);
  assert.deepEqual(r.conflicts.map((c) => [c.code, c.nodeId]), [['INVALID_OPTION', 'a'], ['INVALID_OPTION', 'b']]);
  assert.deepEqual(r.diagnostics.map((d) => [d.kind, d.nodeId]), [['default_size_guessed', 'c']]);
  assert.ok(Object.values(r.resolvedNodes).every((n) => n.matrix.every(Number.isFinite)));
});

test('ids may contain dots: the whole id first, then id.socket', () => {
  const ids = new Map([['wall', 0], ['wall.1', 0], ['lamp', 0]]);
  const at = (ref) => { const r = constraints.resolveReference(ref, ids); return [r.nodeId, r.socket]; };
  assert.deepEqual(at('wall.1'), ['wall.1', null]);
  assert.deepEqual(at('wall.1.top'), ['wall.1', 'top']);
  assert.deepEqual(at('wall.top'), ['wall', 'top']);
  assert.deepEqual(at({ node: 'wall.1', socket: 'top' }), ['wall.1', 'top']);
  assert.deepEqual(constraints.resolveReference([1, 2], ids).point, [1, null, 2]);
  assert.match(constraints.resolveReference('wal.1', ids).reason, /Did you mean "wall\.1"\?/);

  const r = solve([{ id: 'a', size: [1, 1, 1] }, { id: 'wall.1', size: [1, 1, 1], pos: [5, 0, 0], sockets: { top: { pos: [0, 0, 5] } } }],
    [C.facing('a', 'wall.1')]);
  clean(r);
  near(r.resolvedNodes.a.rot[1], Math.PI / 2, 'faces wall.1');
});

test('the exported table is what the solver validates with', () => {
  const { CONSTRAINT_RULES, validateConstraint, constraintTargets } = constraints;
  assert.deepEqual(Object.keys(CONSTRAINT_RULES).sort(), Object.keys(C).sort());
  assert.deepEqual(Object.keys(CONSTRAINT_RULES.on.options), ['socket', 'uv', 'offset', 'alignYaw', 'alignToNormal']);
  const ids = new Set(['a', 'b.c']);
  assert.deepEqual(validateConstraint(C.on('a', 'b.c'), ids), []);
  assert.deepEqual(validateConstraint(C.on('a', 'b.c.top'), ids).map((c) => c.code), ['UNKNOWN_REFERENCE']);
  assert.match(validateConstraint(C.on('a', 'b.c.top'), ids)[0].message, /Write target "b\.c" with socket: "top"/);
  assert.deepEqual(constraintTargets(C.span('a', 'b.c.top', [0, 0, 0]), ids), ['b.c']);
});

test('conflicts name the rule by its place in the list', () => {
  const r = solve([{ id: 'a', size: [1, 1, 1] }, { id: 'b.1', size: [1, 1, 1] }], [C.on('a', 'b.1'), C.facing('a', 'gone')]);
  assert.deepEqual(r.conflicts.map((c) => [c.code, c.constraintIndex]), [['UNKNOWN_REFERENCE', 1]]);
});

// ---------------------------------------------------------------------------
// Size and distance
// ---------------------------------------------------------------------------
test('a stretched node carries the size it was solved at', () => {
  const r = solve([{ id: 'deck', size: [1, 0.2, 1], scale: [2, 2, 2] }, { id: 'box', bounds: { min: [0, 0, 0], max: [1, 2, 3] } }], [C.span('deck', [0, 0, 0], [6, 0, 8], { width: 3 })]);
  const { deck, box } = r.resolvedNodes;
  nearVec(deck.size, [3, 0.2, 10], 'deck size');
  nearVec(deck.scale, [1, 1, 1], 'deck scale');
  nearVec(deck.bounds.size, deck.size, 'no stale bounds');
  nearVec(box.size, [1, 2, 3], 'size comes from the bounds');
  assert.equal(box.spanFrame, null);
});

test('clearance between long, nearly parallel walls is exact', () => {
  for (const deg of [0, 0.5, 1, 2, 3, 5]) {
    const t = deg * DEG, gap = 1 - 5 * Math.sin(t) - 0.1 * Math.cos(t) - 0.1;
    const nodes = [{ id: 'w1', size: [10, 3, 0.2] }, { id: 'w2', size: [10, 3, 0.2], pos: [0, 0, 1], rot: [0, t, 0] }];
    const [c] = solve(nodes, [C.clearance('w2', 'w1', { minDistance: gap + 0.02 })]).conflicts;
    near(c?.actualDistance, gap, `${deg} degrees`, 1e-9);
    clean(solve(nodes, [C.clearance('w2', 'w1', { minDistance: gap - 1e-4 })]));
  }
});

test('clearance between random boxes is exact', () => {
  const rng = createPRNG(11);
  const box = (id, pos) => ({ id, size: [rng.range(0.1, 6), rng.range(0.1, 3), rng.range(0.1, 6)], rot: [0, 1, 2].map(() => rng.range(-3, 3)), pos });
  for (let k = 0; k < 400; k++) {
    const r = solve([box('a', [0, 0, 0]), box('b', [rng.range(-5, 5), rng.range(-5, 5), rng.range(-5, 5)])], [C.clearance('b', 'a', { minDistance: 99 })]);
    const [c] = r.conflicts;
    if (c.actualDistance < 1e-3) continue;
    const length = Math.hypot(...c.penetrationVector), way = c.penetrationVector.map((v) => v / length);
    const along = (n) => cornersOf(n).map((p) => dot(p, way));
    // No two points can be closer than the gap between these two planes, so equality proves it is the smallest distance.
    near(Math.min(...along(r.resolvedNodes.b)) - Math.max(...along(r.resolvedNodes.a)), c.actualDistance, `pair ${k}`, 1e-4);
  }
});

test('avoid in resolve mode slides along what no other rule holds', () => {
  const r = solve([{ id: 'table', size: [2, 1, 2] }, { id: 'lamp', size: [0.2, 0.5, 0.2] }, { id: 'cup', size: [0.1, 0.1, 0.1] }],
    [C.on('lamp', 'table'), C.on('cup', 'table'), C.avoid('cup', 'lamp', { minDistance: 0.1, mode: 'resolve' })]);
  clean(r);
  near(low(r.resolvedNodes.cup, 1), 0.5, 'still on the table');
  near(Math.hypot(r.resolvedNodes.cup.pos[0], r.resolvedNodes.cup.pos[2]), 0.25, 'just clear of the lamp');
});

test('a flat object can span without NaN', () => {
  const { sheet } = solve([{ id: 'sheet', size: [2, 0, 1] }], [C.span('sheet', [0, 0, 0], [0, 0, 4])]).resolvedNodes;
  assert.deepEqual(sheet.size, [2, 0, 4]);
  assert.ok([...sheet.matrix].every(Number.isFinite));
});
