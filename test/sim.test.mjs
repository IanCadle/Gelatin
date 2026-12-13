// Spatial world and Rapier world, checked against the real Rapier and against plain brute-force geometry.
import { entryTransform } from '../src/core/index.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import RAPIER from '@dimforge/rapier3d-compat';
import { drawnObjects } from './helpers/drawn.mjs';
import { install, log } from './helpers/fake-gpu.mjs';
import { openPage, stage } from './helpers/page.mjs';
import { createPRNG, createScene, geom, mat4, mountViewer } from '../src/index.mjs';
import {
  buildTrimeshBVH, createCharacterController, createFixedLoop, createHeightfieldCollider, createInputManager,
  createPhysicsWorld, createSpatialWorld, raycast,
} from '../src/sim/index.mjs';

await RAPIER.init();

const DT = 1 / 60;
const spatial = (o = {}) => createSpatialWorld(o);
const rapier = (o = {}) => createPhysicsWorld({ rapier: RAPIER, ...o });
const weightless = () => rapier({ gravity: [0, 0, 0] });
const BOTH = [['spatial', spatial], ['rapier', weightless]];
const run = (w, n, each) => { for (let i = 0; i < n; i++) { each?.(i); w.step(DT); } };
const floor = (w) => w.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [40, 0.5, 40], pos: [0, -0.5, 0] });
function near(a, b, eps, msg = '') {
  if (Array.isArray(b)) b.forEach((x, k) => near(a[k], x, eps, `${msg} [${k}]`));
  else assert.ok(Math.abs(a - b) <= eps, `${msg}: expected ${b} within ${eps}, got ${a}`);
}
function warnings(fn) {
  const real = console.warn, out = [];
  console.warn = (m) => out.push(String(m));
  try { fn(); } finally { console.warn = real; }
  return out;
}

// Plain double-precision maths for the references. Nothing here comes from the engine except the seeded numbers.
const sub = (a, b) => a.map((x, i) => x - b[i]), add = (a, b, s = 1) => a.map((x, i) => x + b[i] * s), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], len = (a) => Math.hypot(...a);
const turn = (q, p) => { const u = [q[0], q[1], q[2]], t = cross(u, p).map((x) => 2 * x); return add(add(p, t, q[3]), cross(u, t)); };
const undo = (q) => [-q[0], -q[1], -q[2], q[3]];
function chance(seed) {
  const r = createPRNG(seed), U = (a, b) => r.range(a, b);
  const unit = (n) => { for (;;) { const v = Array.from({ length: n }, () => U(-1, 1)), l = Math.hypot(...v); if (l <= 1 && l > 0.1) return v.map((x) => x / l); } };
  return { U, unit, next: r.next, vec: (s) => [U(-s, s), U(-s, s), U(-s, s)] };
}
/** Does a polygon reach into the box [-he, he]? Cuts it by the six faces. */
function clips(poly, he) {
  for (let a = 0; a < 3; a++) for (const s of [1, -1]) {
    const out = [];
    for (let i = 0; i < poly.length; i++) {
      const A = poly[i], B = poly[(i + 1) % poly.length], da = he[a] - s * A[a], db = he[a] - s * B[a];
      if (da >= 0) out.push(A);
      if (da * db < 0) out.push(add(A, sub(B, A), da / (da - db)));
    }
    poly = out;
    if (!poly.length) return false;
  }
  return true;
}
const segDist = (p, a, b) => { const ab = sub(b, a), t = Math.max(0, Math.min(1, dot(sub(p, a), ab) / dot(ab, ab))); return len(sub(p, add(a, ab, t))); };
function triDist(p, a, b, c) {
  const n = cross(sub(b, a), sub(c, a));
  const inside = [[a, b], [b, c], [c, a]].every(([u, v]) => dot(cross(sub(v, u), sub(p, u)), n) >= 0);
  return inside ? Math.abs(dot(sub(p, a), n)) / len(n) : Math.min(segDist(p, a, b), segDist(p, b, c), segDist(p, c, a));
}
/** Random terrain, with its triangles as the engine documents them: cells split on alternating diagonals. */
function terrain(seed, n, size, bump) {
  const { U } = chance(seed), g = size / (n - 1), heights = Float32Array.from({ length: n * n }, () => U(-bump, bump)), tris = [];
  const V = (x, z) => [-size / 2 + x * g, heights[z * n + x], -size / 2 + z * g];
  for (let z = 0; z < n - 1; z++) for (let x = 0; x < n - 1; x++) {
    const a = V(x, z), b = V(x + 1, z), c = V(x, z + 1), d = V(x + 1, z + 1);
    tris.push(...((x + z) % 2 ? [[a, c, b], [b, c, d]] : [[a, c, d], [a, d, b]]));
  }
  const heightAt = (x, z) => { // null off the edge
    for (const [a, b, c] of tris) {
      const d = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
      const u = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / d, v = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / d;
      if (u >= -1e-9 && v >= -1e-9 && u + v <= 1 + 1e-9) return u * a[1] + v * b[1] + (1 - u - v) * c[1];
    }
    return null;
  };
  return { desc: { id: 'g', type: 'static', shape: 'heightfield', heights, cols: n, rows: n, sizeX: size }, tris, heightAt };
}

// ------------------------------------------------------------------ Rapier: motion

test('sim: applyForce gives F/m x t at any frame rate, and stops when it is no longer called', () => {
  for (const hz of [60, 144, 30, 50]) {
    const w = weightless();
    w.addBody({ id: 'a', shape: 'box', mass: 2 });
    for (let i = 0; i < hz; i++) { w.applyForce('a', [2, 0, 0]); w.step(1 / hz); }
    run(w, 3);
    near(w.getBodyState('a').linVel[0], 1, 1e-3, `${hz} frames a second`);
    run(w, 60);
    near(w.getBodyState('a').linVel[0], 1, 1e-3, 'one second after the last push');
  }
  const w = weightless();
  w.addBody({ id: 'a', shape: 'box', mass: 2 });
  w.applyForce('a', [60, 0, 0]);
  w.applyForce('a', [60, 0, 0]);
  run(w, 30);
  near(w.getBodyState('a').linVel[0], 1, 1e-5, 'two pushes in one frame add up, for one frame');
});

test('sim: a force that cancels gravity holds a body still, and an off-centre force turns it', () => {
  const w = rapier();
  w.addBody({ id: 'a', shape: 'box', mass: 3, pos: [0, 5, 0] });
  run(w, 120, () => w.applyForce('a', [0, 3 * 9.81, 0]));
  near(w.getBodyState('a').pos, [0, 5, 0], 1e-3, 'hover');
  const s = weightless();
  s.addBody({ id: 'a', shape: 'sphere', radius: 0.5, mass: 2, pos: [4, 0, 0] });
  run(s, 60, () => { const p = s.getBodyState('a').pos; s.applyForce('a', [0, 1, 0], [p[0] + 0.1, p[1], p[2]]); });
  near(s.getBodyState('a').linVel, [0, 0.5, 0], 1e-3, 'push');
  near(s.getBodyState('a').angVel[2], 0.1 / (0.4 * 2 * 0.25), 2e-3, 'spin'); // torque / inertia of a ball
});

test('sim: an impulse changes the velocity by J/m at once', () => {
  const w = weightless();
  w.addBody({ id: 'a', shape: 'sphere', radius: 0.5, mass: 2 });
  w.applyImpulse('a', [2, 0, -4]);
  near(w.getBodyState('a').linVel, [1, 0, -2], 1e-6);
  run(w, 60);
  near(w.getBodyState('a').pos, [1, 0, -2], 1e-3);
  w.applyImpulse('a', [0, 0.2, 0], add(w.getBodyState('a').pos, [0.5, 0, 0]));
  near(w.getBodyState('a').angVel[2], 0.1 / 0.2, 1e-3, 'spin');
});

test('sim: pushing something that cannot move says so', () => {
  const w = weightless();
  w.addBody({ id: 'wall', type: 'static' });
  const out = warnings(() => { w.applyForce('wall', [1, 0, 0]); w.applyForce('wall', [1, 0, 0]); w.applyImpulse('wall', [1, 0, 0]); });
  assert.equal(out.length, 2);
  assert.match(out[0], /applyForce\(\): body "wall" is static/);
});

test('sim: bounce, friction and mass are reported as Rapier has them, and mass 0 is a static body', () => {
  const w = rapier();
  floor(w);
  w.addBody({ id: 'a', shape: 'sphere', pos: [0, 2, 0] });
  w.addBody({ id: 'b', shape: 'sphere', pos: [3, 2, 0], restitution: 0.9, friction: 0.1, mass: 4 });
  w.addBody({ id: 'z', type: 'dynamic', shape: 'box', mass: 0, pos: [9, 5, 0] });
  w.addBody({ id: 'k', type: 'kinematic', shape: 'box', mass: 0, pos: [12, 5, 0], linVel: [1, 0, 0] });
  const a = w.getBodyState('a'), b = w.getBodyState('b'), z = w.getBodyState('z');
  assert.equal(a.restitution, 0);
  assert.equal(a.friction, 0.5);
  near(a.mass, 4 / 3 * Math.PI * 0.125, 1e-3); // density 1
  near([b.restitution, b.friction, b.mass], [0.9, 0.1, 4], 1e-6);
  assert.deepEqual([z.type, z.mass, w.getBodyState('floor').mass], ['static', 0, 0]);
  const top = { a: 0, b: 0 };
  run(w, 90, (i) => { if (i > 45) for (const k in top) top[k] = Math.max(top[k], w.getBodyState(k).pos[1]); });
  assert.ok(top.a < 0.52 && top.b > 0.7, `no bounce ${top.a}, bounce ${top.b}`);
  assert.equal(w.getBodyState('z').pos[1], 5);
  near(w.getBodyState('k').pos[0], 13.5, 1e-3, 'a kinematic body with mass 0 still moves');
});

test('sim: Rapier that was never initialised is refused with the fix', () => {
  // A stand-in, because the real one is already running in this process.
  class World { constructor() { throw new TypeError("Cannot read properties of undefined (reading 'x')"); } propagateModifiedBodyPositionsToColliders() {} }
  class Collider { contactShape() {} }
  assert.throws(() => createPhysicsWorld({ rapier: { World, Collider } }), /RAPIER\.init\(\)/);
  assert.throws(() => createPhysicsWorld(), /@dimforge\/rapier3d-compat/);
});

test('sim: syncToScene() moves the scene and what is on screen, on every backend', async () => {
  openPage(); install();
  for (const backend of ['webgpu', 'software']) {
    const scene = createScene('studio'), w = rapier();
    scene.add('ground', geom.bevelBox(8, 1, 8), { id: 'grey' }, { pos: [0, -0.5, 0] });
    scene.add('crate', geom.bevelBox(1, 1, 1), { id: 'wood' }, { pos: [0, 4, 0], scale: [1, 2, 1] });
    scene.add('tree', geom.bevelBox(1, 1, 1), { id: 'leaf' }, { pos: [9, 0, 0] });
    floor(w);
    w.addBody({ id: 'box', objectId: 'crate', shape: 'box', halfExtents: [0.5, 1, 0.5], pos: [0, 4, 0], rot: [0, 0.6, 0], mass: 2 });
    w.addBody({ id: 'ghost', type: 'static', pos: [50, 0, 0] });
    run(w, 180);
    const body = w.getBodyState('box'), want = mat4.compose(body.pos, body.quat, [1, 2, 1]), viewer = await mountViewer(stage(), scene, { preferredBackend: backend, strictBackend: true, continuous: false });
    try {
      let count;
      const said = warnings(() => { count = w.syncToScene(scene, 1, viewer); });
      assert.deepEqual([count, said], [1, []], backend);
      const crate = scene.objects[1];
      near(body.pos[1], 1, 2e-3);
      near(crate.transform.pos, body.pos, 1e-6);
      near(crate.transform.rot, [0, 0.6, 0], 1e-2);
      near([...entryTransform(crate).matrix], [...want], 1e-5);
      if (backend === 'webgpu') {
        log.calls.length = 0;
        await viewer.advance(DT);
        const { looks } = drawnObjects(log.calls)[crate.pickId];
        for (const look of looks) near(look.matrix, [0, 1, 2].flatMap((row) => [0, 4, 8, 12].map((column) => want[column + row])), 1e-4, 'on the graphics card');
        assert.deepEqual(log.errors, []);
      }
    } finally { viewer.dispose(); w.dispose(); }
  }
});

test('sim: syncToScene() says what is wrong with its arguments', () => {
  const w = spatial();
  w.addBody({ id: 'a' });
  assert.throws(() => w.syncToScene(null), /first argument must be the scene/);
  assert.throws(() => w.syncToScene({ objects: [] }, NaN), /alpha/);
  assert.throws(() => w.syncToScene({ objects: [] }, 1, {}), /third argument must be the viewer/);
  const plain = { id: 'a' };
  assert.equal(w.syncToScene({ objects: [plain] }), 1);
  assert.deepEqual(plain.transform.scale, [1, 1, 1], 'plain data gets its place too');
});

// ------------------------------------------------------------------ triggers

test('sim: triggers fire for falling, steered, driven and fixed bodies and for the player, and nothing bumps into them', () => {
  for (const [name, make] of [['spatial', spatial], ['rapier', rapier]]) {
    const w = make(), solid = name === 'rapier';
    floor(w);
    w.addTrigger({ id: 'zone', pos: [0, 1, 0], halfExtents: [1, 1, 1] });
    w.addTrigger({ id: 'all', pos: [0, 1, 0], halfExtents: [1, 1, 1], includeStatic: true });
    w.addBody({ id: 'post', type: 'static', shape: 'sphere', radius: 0.2, pos: [0, 1.6, 0.7] });
    w.addBody({ id: 'steered', type: 'kinematic', shape: 'sphere', radius: 0.2, pos: [-3, 1, 0] });
    w.addBody({ id: 'driven', type: 'kinematic', shape: 'sphere', radius: 0.2, pos: [3, 1, 0], linVel: [-3, 0, 0] });
    if (solid) w.addBody({ id: 'falling', shape: 'sphere', radius: 0.2, pos: [0, 6, 0], mask: 2 }); // collides with nothing, still trips triggers
    w.addBody({ id: 'proxy', type: 'kinematic', shape: 'capsule', radius: 0.35, halfHeight: 0.55, pos: [0, 0.9, -4] });
    const others = ['post', 'steered', 'driven', 'falling'], player = createCharacterController(w, { pos: [0, 0.01, -4], syncBody: 'proxy', ignore: others });
    const log = {};
    w.onTrigger((e) => { if (e.type !== 'stay') (log[`${e.triggerId}:${e.bodyId}`] ??= []).push(e.type); });
    run(w, 150, (i) => { w.setBodyPosition('steered', [-3 + (i + 1) * 0.05, 1, 0]); player.move([0, 0, 4], DT); });
    for (const id of ['steered', 'driven', 'proxy', ...(solid ? ['falling'] : [])]) assert.deepEqual(log[`zone:${id}`], ['enter', 'exit'], `${name}: ${id}`);
    assert.equal(log['zone:post'], undefined);
    assert.equal(log['zone:floor'], undefined);
    assert.deepEqual(log['all:post'], ['enter']);
    assert.deepEqual(log['all:floor'], ['enter']);
    near(player.position[2], 6, 0.2, `${name}: the player walks through`);
    assert.equal(w.raycast([0, 1, -9], [0, 0, 1], 50, { ignore: [...others, 'proxy'] }).hit, false, 'a ray passes through');
  }
});

test('sim: trigger masks use all the layers of each world', () => {
  for (const [name, make] of BOTH) for (let bit = 0; bit < (name === 'rapier' ? 16 : 32); bit++) {
    const w = make();
    w.addTrigger({ id: 'yes', mask: 1 << bit });
    w.addTrigger({ id: 'no', mask: ~(1 << bit) });
    w.addBody({ id: 'a', type: 'kinematic', layer: 1 << bit });
    w.addBody({ id: 'b', type: 'kinematic', layer: 1 << (bit + 1) % 16 });
    const want = bit === (bit + 1) % 16 ? ['yesa', 'yesb'] : ['nob', 'yesa'];
    assert.deepEqual(w.step(DT).events.map((e) => e.triggerId + e.bodyId).sort(), want, `${name} bit ${bit}`);
  }
});

test('sim: a body can be removed inside its own enter and exit events', () => {
  for (const [name, make] of BOTH) for (const on of ['enter', 'exit']) {
    const w = make(), log = [], answers = [];
    w.addTrigger({ id: 't', halfExtents: [1, 1, 1] });
    w.addTrigger({ id: 'u', halfExtents: [1, 1, 1] });
    w.addBody({ id: 'a', type: 'kinematic', shape: 'sphere' });
    w.addBody({ id: 'far', type: 'kinematic', shape: 'sphere', pos: [50, 0, 0] });
    w.onTrigger((e) => {
      if (e.type === 'stay') return;
      log.push(`${e.type}:${e.triggerId}:${e.bodyId}`);
      if (e.type === on) answers.push(w.removeBody(e.bodyId));
    });
    w.step(DT);
    if (on === 'exit') assert.equal(w.removeBody('a'), true);
    assert.equal(w.bodyCount, 1, `${name} ${on}`);
    assert.deepEqual(log, on === 'enter' ? ['enter:t:a', 'exit:t:a'] : ['enter:t:a', 'enter:u:a', 'exit:t:a', 'exit:u:a'], name);
    assert.deepEqual(answers, on === 'enter' ? [true] : [false, false], 'it is already gone when its exit is announced');
    // The world still works: new bodies get their own place.
    for (let i = 0; i < 3; i++) w.addBody({ id: `n${i}`, type: 'static', shape: 'sphere', pos: [i * 4, 20, 0] });
    w.step(DT);
    for (let i = 0; i < 3; i++) assert.equal(w.raycast([i * 4, 30, 0], [0, -1, 0]).bodyId, `n${i}`);
    near(w.getBodyState('far').pos, [50, 0, 0], 1e-6);
  }
});

test('sim: a body that leaves a trigger can be removed there, and one put back under the same id starts afresh', () => {
  for (const [name, make] of BOTH) {
    const w = make(), log = [];
    w.addTrigger({ id: 't', halfExtents: [1, 1, 1] });
    w.addBody({ id: 'a', type: 'kinematic', shape: 'sphere', linVel: [9, 0, 0] });
    w.onTrigger((e) => {
      if (e.type !== 'exit') return;
      log.push(e.tick);
      w.removeBody(e.bodyId);
      w.addBody({ id: 'a', type: 'kinematic', shape: 'sphere', pos: [0, 9, 0] });
    });
    run(w, 30);
    assert.equal(w.bodyCount, 1, name);
    assert.equal(log.length, 1, name);
    assert.equal(w.getBodyState('a').pos[1], 9);
  }
});

// ------------------------------------------------------------------ queries

test('sim: queries see bodies that were just added, teleported or removed, before any step', () => {
  for (const [name, make] of BOTH) for (const type of ['static', 'kinematic']) {
    const w = make(), down = (x) => w.raycast([x, 9, 0], [0, -1, 0]).bodyId;
    w.addBody({ id: 'a', type, shape: 'sphere' });
    assert.equal(down(0), 'a', `${name} ${type} added`);
    run(w, 3);
    w.setBodyPosition('a', [10, 0, 0], null, { teleport: true });
    assert.deepEqual([down(0), down(10)], [null, 'a'], `${name} ${type} teleported`);
    assert.deepEqual([w.overlapSphere([0, 0, 0], 1), w.overlapSphere([10, 0, 0], 1), w.overlapBox([10, 0, 0], [1, 1, 1])], [[], ['a'], ['a']]);
    near(w.sphereCast([10, 9, 0], [0, -1, 0], 0.5).distance, 8, 1e-2);
    w.removeBody('a');
    assert.equal(down(10), null, `${name} ${type} removed`);
    w.addBody({ id: 'b', type, shape: 'sphere' });
    assert.deepEqual([down(0), down(10)], ['b', null]);
  }
});

test('sim: Rapier answers before the first step match its answers after it (2,400 random queries)', () => {
  const { U, unit, next } = chance('fresh');
  for (let k = 0; k < 20; k++) {
    const w = weightless();
    for (let i = 0; i < 25; i++) {
      const d = { id: `b${i}`, type: 'static', pos: [U(-6, 6), U(-6, 6), U(-6, 6)], quat: unit(4), layer: 1 << (i % 3) }, t = next();
      if (t < 0.4) w.addBody({ ...d, shape: 'box', halfExtents: [U(0.2, 2), U(0.2, 2), U(0.2, 2)] });
      else if (t < 0.6) w.addBody({ ...d, shape: 'capsule', radius: U(0.2, 1), halfHeight: U(0.1, 1.5) });
      else if (t < 0.8) w.addBody({ ...d, shape: 'cylinder', radius: U(0.2, 1.4), halfHeight: U(0.2, 1.5) });
      else w.addBody({ ...terrain(k * 100 + i, 5, 4, 0.5).desc, ...d, originX: U(-4, 0), originZ: U(-4, 0) });
    }
    const asks = Array.from({ length: 40 }, () => ({ o: [U(-9, 9), U(-9, 9), U(-9, 9)], d: unit(3), r: U(0.05, 0.8), q: next() < 0.5 ? null : { mask: 1 + Math.floor(next() * 7), ignore: [`b${Math.floor(next() * 25)}`] } }));
    const answer = () => asks.map(({ o, d, r, q }) => [w.raycast(o, d, 30, q), w.sphereCast(o, d, r, 30, q), w.overlapSphere(o, r, q)]);
    const before = answer();
    w.step(DT);
    const after = answer();
    before.forEach((b, i) => {
      assert.deepEqual(b[2], after[i][2]);
      for (const j of [0, 1]) {
        const x = b[j], y = after[i][j];
        assert.equal(x.hit, y.hit);
        if (!x.hit) continue;
        near(x.distance, y.distance, 1e-3);
        if (x.distance === 0) continue; // starts inside two bodies at once: either may answer
        assert.equal(x.bodyId, y.bodyId);
        near(x.point, y.point, 2e-2);
        near(x.normal, y.normal, 2e-2);
      }
    });
  }
});

test('sim: terrain sits at its origin, and both worlds and the bodies on it agree', () => {
  const { U } = chance(4), cols = 5, rows = 9, heights = Array.from({ length: cols * rows }, (_, i) => (i % cols) * 0.5 + Math.floor(i / cols) * 0.1);
  for (const place of [{}, { originX: 0, originZ: 0 }, { originX: -7, originZ: 3, pos: [1, 2, -1], rot: [0.2, 0.7, -0.1] }]) {
    const d = { id: 'g', type: 'static', shape: 'heightfield', heights, cols, rows, sizeX: 4, sizeZ: 8, ...place }, a = spatial(), b = weightless();
    a.addBody(d);
    b.addBody(d);
    let hits = 0;
    for (let i = 0; i < 400; i++) {
      const o = [U(-12, 12), 20, U(-12, 12)], x = a.raycast(o, [0, -1, 0]), y = b.raycast(o, [0, -1, 0]);
      assert.equal(x.hit, y.hit);
      if (!x.hit) continue;
      hits++;
      near(x.distance, y.distance, 1e-3);
      near(x.normal, y.normal, 1e-3);
    }
    assert.ok(hits > 10);
  }
  const w = rapier();
  w.addBody({ id: 'g', shape: 'heightfield', heights: new Array(9).fill(1), cols: 3, rows: 3, sizeX: 10, originX: 20, originZ: 20 });
  w.addBody({ id: 'on', shape: 'box', pos: [25, 3, 25] });
  w.addBody({ id: 'off', shape: 'box', pos: [0, 3, 0] });
  run(w, 120);
  near(w.getBodyState('on').pos[1], 1.5, 5e-3);
  assert.ok(w.getBodyState('off').pos[1] < -5);
});

test('sim: query layers cover all 32 bits, and Rapier refuses the layers it does not have', () => {
  for (const [name, make] of BOTH) for (let bit = 0; bit < 32; bit++) {
    const w = make(), layer = 2 ** bit;
    if (name === 'rapier' && bit > 15) {
      assert.throws(() => w.addBody({ id: 'a', layer }), /"a".*Rapier has 16 layers/);
      assert.equal(w.bodyCount, 0);
      continue;
    }
    w.addBody({ id: 'a', type: 'static', layer, mask: 0 }); // a body's own mask never hides it from a query
    assert.equal(w.getBodyState('a').layer, layer);
    for (const [mask, want] of [[layer, 'a'], [layer | 0, 'a'], [~layer, null], [0xffffffff, 'a'], [0, null]]) assert.equal(w.raycast([0, 5, 0], [0, -1, 0], 50, { mask }).bodyId, want, `${name} bit ${bit} mask ${mask}`);
  }
  const w = rapier();
  floor(w);
  w.addBody({ id: 'pass', pos: [0, 2, 0], mask: 2 });
  w.addBody({ id: 'land', pos: [5, 2, 0], mask: 0xffff0001 });
  run(w, 120);
  assert.ok(w.getBodyState('pass').pos[1] < -2);
  near(w.getBodyState('land').pos[1], 0.5, 5e-3);
});

test('sim: both worlds give answers of the same shape', () => {
  const [a, b] = BOTH.map(([, make]) => { const w = make(); w.addBody({ id: 1, type: 'kinematic', objectId: 9 }); w.addTrigger({ id: 't' }); return w; });
  const asks = [
    (w) => w.raycast([0, 5, 0], [0, -1, 0]), (w) => w.raycast([0, 5, 0], [0, 1, 0]), (w) => w.sphereCast([0, 5, 0], [0, -2, 0], 0.5),
    (w) => w.overlapBox([0, 0, 0], [1, 1, 1]), (w) => w.getBodyTransform(1), (w) => w.getBodyState('none'), (w) => w.step(DT), (w) => w.removeBody(1),
  ];
  for (const ask of asks) {
    const x = ask(a), y = ask(b);
    assert.deepEqual(y && Object.keys(y), x && Object.keys(x));
    if (!x?.hit) { assert.deepEqual(y, x); continue; }
    assert.deepEqual([x.bodyId, y.bodyId], ['1', '1']);
    near(y.point, x.point, 1e-3);
    near(y.normal, x.normal, 1e-3);
  }
  a.addBody({ id: 'k', type: 'static' });
  b.addBody({ id: 'k', type: 'static' });
  const sa = a.getBodyState('k'), sb = b.getBodyState('k');
  for (const k in sa) assert.deepEqual(sb[k], sa[k], k);
});

// ------------------------------------------------------------------ spatial world against brute force

test('sim: box checks use the whole terrain footprint (9,000 random boxes against every triangle)', () => {
  const { U, unit } = chance('footprint');
  for (const [bump, tilted] of [[0.4, false], [1.5, false], [0.8, true]]) {
    const g = terrain(`t${bump}`, 12, 11, bump), q = tilted ? unit(4) : [0, 0, 0, 1], at = tilted ? [1, 2, 3] : [0, 0, 0], w = spatial();
    w.addBody({ ...g.desc, pos: at, quat: q });
    const tris = g.tris.map((t) => t.map((p) => add(turn(q, p), at))), low = Math.min(...g.desc.heights);
    let yes = 0, no = 0;
    for (let i = 0; i < 3000; i++) {
      const l = [U(-7, 7), U(low, bump + 1.5), U(-7, 7)], c = add(turn(q, l), at), he = [U(0.05, 2), U(0.05, 0.8), U(0.05, 2)], h = g.heightAt(l[0], l[2]);
      const close = tris.filter((t) => [0, 1, 2].every((k) => Math.min(t[0][k], t[1][k], t[2][k]) < c[k] + he[k] + 0.01 && Math.max(t[0][k], t[1][k], t[2][k]) > c[k] - he[k] - 0.01)).map((t) => t.map((p) => sub(p, c)));
      const cuts = (e) => close.some((t) => clips(t, he.map((x) => x + e))), under = h !== null && l[1] < h;
      if (cuts(1e-4) !== cuts(-1e-4) || (h !== null && Math.abs(h - l[1]) < 1e-4)) continue; // touching, to within rounding
      const want = under || cuts(0); // the ground is solid below its surface
      assert.equal(w.overlapBox(c, he).length === 1, want, JSON.stringify({ c, he, l, h }));
      if (want) yes++; else no++;
    }
    assert.ok(yes > 300 && no > 300, `${yes} ${no}`);
  }
});

test('sim: box and sphere checks on terrain given as a function find ground away from their centre', () => {
  const heightAt = (x) => (Math.abs(x - 1.5) < 0.4 ? 2 : 0), w = spatial();
  w.addBody({ id: 'g', type: 'static', shape: 'heightfield', heightAt, bounds: { minX: -9, maxX: 9, minZ: -9, maxZ: 9, minY: 0, maxY: 2 } });
  assert.deepEqual(w.overlapBox([0, 1.5, 0], [1, 0.5, 1]), []);
  assert.deepEqual(w.overlapBox([0, 1.5, 0], [1.6, 0.5, 1]), ['g']);
  assert.deepEqual(w.overlapBox([0, 1.5, 12], [2, 1, 2]), []);
  assert.deepEqual(w.overlapSphere([0, 1.5, 0], 0.9), []);
  assert.deepEqual(w.overlapSphere([0, 1.5, 0], 1.4), ['g']);
});

test('sim: sphere checks on very rough terrain (4,000 random spheres against every triangle)', () => {
  const { U } = chance('rough');
  let yes = 0, no = 0;
  for (let k = 0; k < 8; k++) {
    const g = terrain(`rough${k}`, 9, 8, 2.5), w = spatial(), low = Math.min(...g.desc.heights);
    w.addBody(g.desc);
    for (let i = 0; i < 500; i++) {
      const c = [U(-5, 5), U(low, 4), U(-5, 5)], r = U(0.05, 1.5), d = Math.min(...g.tris.map((t) => triDist(c, ...t))), h = g.heightAt(c[0], c[2]), under = h !== null && c[1] < h;
      if (Math.abs(d - r) < 1e-4 || d < 1e-4) continue;
      const want = d < r || under;
      assert.equal(w.overlapSphere(c, r).length === 1, want, JSON.stringify({ c, r, d, h }));
      if (want) yes++; else no++;
    }
  }
  assert.ok(yes > 800 && no > 400, `${yes} ${no}`);
});

test('sim: box checks on cylinders (4,000 random pairs against many-sided prisms)', () => {
  // A prism just inside the cylinder and one just around it. Where both give the same answer, the cylinder has it too.
  const N = 48, around = Array.from({ length: N }, (_, k) => [Math.cos(k * 2 * Math.PI / N), 0, Math.sin(k * 2 * Math.PI / N)]);
  const faces = [0, 1, 2].flatMap((a) => [1, -1].map((s) => [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([u, v]) => { const p = [0, 0, 0]; p[a] = s; p[(a + 1) % 3] = u; p[(a + 2) % 3] = v; return p; })));
  const reaches = (poly, r, hh) => {
    for (const n of [[0, 1, 0], [0, -1, 0], ...around]) {
      const lim = n[1] ? hh : r, out = [];
      for (let i = 0; i < poly.length; i++) {
        const A = poly[i], B = poly[(i + 1) % poly.length], da = lim - dot(n, A), db = lim - dot(n, B);
        if (da >= 0) out.push(A);
        if (da * db < 0) out.push(add(A, sub(B, A), da / (da - db)));
      }
      poly = out;
      if (!poly.length) return false;
    }
    return true;
  };
  const { U, unit, vec } = chance('cyl');
  let yes = 0, no = 0;
  for (let i = 0; i < 4000; i++) {
    const r = U(0.1, 1.2), hh = U(0.05, 1.2), q = unit(4), he = [U(0.05, 1.5), U(0.05, 1.5), U(0.05, 1.5)], c = vec(2);
    const polys = faces.map((f) => f.map((p) => turn(undo(q), p.map((x, k) => c[k] + x * he[k])))), swallowed = c.every((x, k) => Math.abs(x) <= he[k]);
    const hits = (rad) => swallowed || polys.some((p) => reaches(p, rad, hh)), want = hits(r * Math.cos(Math.PI / N));
    if (want !== hits(r)) continue;
    const w = spatial();
    w.addBody({ id: 'c', type: 'static', shape: 'cylinder', radius: r, halfHeight: hh, quat: q });
    assert.equal(w.overlapBox(c, he).length === 1, want, JSON.stringify({ r, hh, q, he, c }));
    if (want) yes++; else no++;
  }
  assert.ok(yes > 1000 && no > 1000, `${yes} ${no}`);
});

test('sim: ray hits on cylinders report the true distance and outward direction (5,000 random rays)', () => {
  const { U, unit, vec } = chance('ray');
  let side = 0, cap = 0;
  for (let i = 0; i < 5000; i++) {
    const r = U(0.1, 1.2), h = U(0.1, 1.5), q = unit(4), p = vec(1), d = unit(3), o = add(add(p, d, -U(4, 9)), vec(1.2)), w = spatial();
    w.addBody({ id: 'c', type: 'static', shape: 'cylinder', radius: r, halfHeight: h, pos: p, quat: q });
    const O = turn(undo(q), sub(o, p)), D = turn(undo(q), d), A = D[0] ** 2 + D[2] ** 2, B = O[0] * D[0] + O[2] * D[2], C = O[0] ** 2 + O[2] ** 2 - r * r, s = (-B - Math.sqrt(B * B - A * C)) / A;
    let t = Infinity, n = null;
    if (s > 0 && Math.abs(O[1] + s * D[1]) <= h) { t = s; n = [(O[0] + s * D[0]) / r, 0, (O[2] + s * D[2]) / r]; }
    for (const e of [h, -h]) { const k = (e - O[1]) / D[1]; if (k > 0 && k < t && Math.hypot(O[0] + k * D[0], O[2] + k * D[2]) <= r) { t = k; n = [0, Math.sign(e), 0]; } }
    const g = w.raycast(o, d, 100);
    assert.equal(g.hit, n !== null, JSON.stringify({ r, h, q, p, d, o, t }));
    if (!n) continue;
    near(g.distance, t, 1e-3);
    const onRim = Math.abs(Math.abs(O[1] + t * D[1]) - h) < 1e-4 && Math.abs(Math.hypot(O[0] + t * D[0], O[2] + t * D[2]) - r) < 1e-4;
    if (onRim) continue; // both faces are right there
    assert.ok(dot(g.normal, turn(q, n)) > 0.9999, JSON.stringify({ got: g.normal, want: turn(q, n) }));
    if (n[1]) cap++; else side++;
  }
  assert.ok(side > 500 && cap > 300, `${side} ${cap}`);
});

test('sim: near misses that Rapier calls hits are misses', () => {
  // From 80,000 random queries against Rapier, every one the two disagreed on. `gap` is the true clearance, worked out in double precision.
  const casts = [
    ['box', 0.0001047, { shape: 'box', halfExtents: [1.254963, 1.271425, 0.314269], pos: [0.362087, -0.99693, -0.149629], quat: [-0.700221, 0.354508, -0.07945, -0.614574] }, [-2.853577, 1.4297, -3.742283], [0.634071, -0.323122, 0.702529], 0.332036],
    ['cylinder', 0.0001681, { shape: 'cylinder', radius: 0.320837, halfHeight: 0.722444, pos: [0.354606, 0.233393, 0.364143], quat: [0.488147, -0.571051, -0.174459, -0.636535] }, [3.239797, 5.05296, 0.899744], [-0.420784, -0.907127, -0.007854], 0],
    ['triangle', 0.0020569, { shape: 'trimesh', positions: [-0.763592, -0.198392, -0.628464, -1.551441, 0.233586, -1.327317, -0.606142, 0.586316, -0.795589], pos: [0.606676, -0.659133, -0.882277], quat: [-0.278918, -0.159983, 0.84917, 0.418952] }, [-1.899494, -4.913925, 2.277271], [0.444629, 0.598583, -0.666335], 0.309553],
    ['triangle', 0.0037406, { shape: 'trimesh', positions: [0.608389, -0.055607, -0.048413, 0.539967, -0.675516, 0.011261, 0.127842, 0.557032, 0.105173], pos: [0.790691, -0.906519, 0.470505], quat: [0.69884, 0.188224, -0.579345, -0.374906] }, [-0.550563, -0.209933, 6.235737], [0.271688, 0.056966, -0.960698], 0.208236],
  ];
  for (const [name, gap, desc, o, d, r] of casts) {
    const w = spatial(); w.addBody({ type: 'static', ...desc });
    assert.equal((r ? w.sphereCast(o, d, r, 100) : w.raycast(o, d, 100)).hit, false, name);
    assert.equal(w.sphereCast(o, d, r + gap * 0.8, 100).hit, false, `${name}, a little thicker`);
    assert.equal(w.sphereCast(o, d, r + gap * 1.2, 100).hit, true, `${name}, thick enough`);
  }
  const capsule = (grow) => {
    const w = spatial();
    w.addBody({ type: 'static', shape: 'capsule', radius: 0.7626827577361838 + grow, halfHeight: 1.458273859648034, pos: [-0.32771261176094413, -0.17614477826282382, -0.539708009455353], quat: [-0.7872059080750372, -0.2500670179607317, -0.4928379218839292, -0.2736496438388204] });
    return w.overlapBox([-0.4488815658260137, 0.24366573966108263, 1.8750607268884778], [0.6273631254909561, 0.9006223559612409, 0.922005188674666]).length;
  };
  assert.deepEqual([0, 0.8, 1.2].map((k) => capsule(k * 0.0000366)), [0, 0, 1]);
});

test('sim: many bodies give the same answers as each body on its own', () => {
  const { U, unit, vec } = chance('many'), w = spatial(), alone = new Map();
  const put = (id, d) => { w.addBody({ ...d, id }); const one = spatial(); one.addBody({ ...d, id }); alone.set(id, one); };
  const shapes = [() => ({ shape: 'sphere', radius: U(0.2, 1.5) }), () => ({ shape: 'box', halfExtents: [U(0.1, 2), U(0.1, 2), U(0.1, 2)] }), () => ({ shape: 'capsule', radius: U(0.1, 0.6), halfHeight: U(0.1, 1) }), () => ({ shape: 'cylinder', radius: U(0.1, 1), halfHeight: U(0.1, 1) })];
  put('ground', terrain('many', 12, 40, 1.5).desc);
  for (let i = 0; i < 200; i++) put(`b${i}`, { ...shapes[i % 4](), type: i % 9 ? 'static' : 'kinematic', pos: vec(18), quat: unit(4) });
  const ask = (c = vec(18)) => {
    const d = unit(3), o = add(c, d, -U(0, 20)), r = U(0.05, 0.8), he = [U(0.1, 3), U(0.1, 3), U(0.1, 3)], ids = (f) => [...alone.values()].flatMap(f);
    for (const cast of [(x) => x.raycast(o, d, 60), (x) => x.sphereCast(o, d, r, 60)]) {
      const g = cast(w); let best = Infinity;
      for (const x of alone.values()) best = Math.min(best, cast(x).distance);
      assert.equal(g.distance, best);
      if (g.hit) assert.deepEqual(cast(alone.get(g.bodyId)), g);
    }
    assert.deepEqual(w.overlapBox(c, he).sort(), ids((x) => x.overlapBox(c, he)).sort());
    assert.deepEqual(w.overlapSphere(c, r * 4).sort(), ids((x) => x.overlapSphere(c, r * 4)).sort());
  };
  const where = (id) => w.getBodyState(id).pos, move = (id, p, how) => { for (const x of [w, alone.get(id)]) x.setBodyPosition(id, p, null, how); return p; };
  const changes = [ // each returns where to look next
    (k) => { const p = where(`b${k}`); w.removeBody(`b${k}`); alone.delete(`b${k}`); return p; },
    (k) => { put(`new${k}`, { ...shapes[k % 4](), type: 'static', pos: vec(18), quat: unit(4) }); return where(`new${k}`); },
    (k) => move(`b${40 + k}`, vec(18)),
    () => move('b9', vec(18), { teleport: true }),
    () => w.restore(JSON.parse(JSON.stringify(w.snapshot()))),
  ];
  const all = () => w.overlapBox([0, 0, 0], [12, 12, 12]);
  for (let k = 1; k <= 15; k++) {
    for (let i = 0; i < 12; i++) ask();
    const p = changes[k % 5](k), order = all();
    for (let i = 0; i < 12; i++) ask(p);
    assert.deepEqual(all(), order, 'the order does not depend on how often you ask');
  }
});

// ------------------------------------------------------------------ the player

test('sim: the player is pushed out along the true surface direction, the same way in both worlds', () => {
  const { U, unit } = chance('out');
  let sideways = 0;
  for (let i = 0; i < 300; i++) {
    const d = { id: 'b', type: 'static', shape: 'box', halfExtents: [U(1, 2), U(1, 2), U(1, 2)], quat: unit(4) }, axis = i % 3, s = i & 1 ? 1 : -1;
    const n = turn(d.quat, [0, 1, 2].map((k) => (k === axis ? s : 0)));
    if (Math.abs(n[1]) < 0.15) continue; // the capsule lies along the face, so which end is deepest is a coin toss
    // The deeper end of a standing capsule sits 0.1 m inside the middle of one face.
    const c = sub(n.map((x) => x * (d.halfExtents[axis] + 0.25)), [0, -Math.sign(n[1]) * 0.55, 0]), foot = [c[0], c[1] - 0.9, c[2]];
    for (const [name, make] of BOTH) {
      const w = make();
      w.addBody(d);
      const p = createCharacterController(w, { pos: foot, gravity: 0 }).move([0, 0, 0], DT).position;
      near(sub(p, foot), n.map((x) => x * 0.105), 2e-3, `${name} case ${i}`); // 0.1 out, plus the 5 mm skin
    }
    if (Math.abs(n[1]) < 0.7) sideways++;
  }
  assert.ok(sideways > 80);
  for (const [name, make] of BOTH) {
    const w = make();
    floor(w);
    w.addBody({ id: 'b', type: 'static', pos: [0.6, 1, 0] });
    const p = createCharacterController(w, { pos: [0, 0.05, 0] });
    for (let i = 0; i < 30; i++) p.move([0, 0, 0], DT);
    near(p.position, [-0.255, 0.005, 0], 2e-3, `${name}: out of a wall, not on top of it`);
  }
});

test('sim: a closing door pushes the player along the floor in both worlds', () => {
  for (const [name, make] of BOTH) {
    const w = make();
    floor(w);
    w.addBody({ id: 'door', type: 'kinematic', halfExtents: [0.1, 1.2, 2], pos: [-1.5, 1.2, 0] });
    const p = createCharacterController(w, { pos: [0, 0.01, 0] });
    let top = 0;
    for (let i = 1; i <= 150; i++) { w.setBodyPosition('door', [-1.5 + i / 60, 1.2, 0]); w.step(DT); p.move([0, 0, 0], DT); top = Math.max(top, p.position[1]); }
    near(p.position, [1.455, 0.005, 0], 0.03, name);
    assert.ok(top < 0.05, `${name} lifted to ${top}`);
  }
});

test('sim: platforms that move, spin or tilt carry the player', () => {
  for (const [name, make] of BOTH) for (const how of ['velocity', 'position']) for (const vx of [0, 1.5]) {
    const w = make();
    w.addBody({ id: 'p', type: 'kinematic', shape: 'cylinder', radius: 6, halfHeight: 0.1, pos: [0, -0.1, 0], ...(how === 'velocity' && { angVel: [0, 1, 0], linVel: [vx, 0, 0] }) });
    const c = createCharacterController(w, { pos: [2, 0.004, 0] });
    c.move([0, 0, 0], DT);
    assert.ok(c.grounded);
    for (let i = 1; i <= 120; i++) {
      if (how === 'position') w.setBodyPosition('p', [vx * i * DT, -0.1, 0], [0, i * DT, 0]);
      w.step(DT);
      c.move([0, 0, 0], DT);
    }
    near(c.position, [2 * Math.cos(2) + 2 * vx, 0.005, -2 * Math.sin(2)], 0.01, `${name} ${how} ${vx}`);
    assert.ok(c.grounded);
  }
  for (const [name, make] of BOTH) { // a ramp that rises to 17 degrees
    const w = make();
    w.addBody({ id: 'p', type: 'kinematic', halfExtents: [5, 0.1, 5], pos: [0, -0.1, 0] });
    const c = createCharacterController(w, { pos: [3, 0.004, 0] });
    c.move([0, 0, 0], DT);
    for (let i = 1; i <= 60; i++) { w.setBodyPosition('p', [0, -0.1, 0], [0, 0, i * 0.005]); w.step(DT); c.move([0, 0, 0], DT); }
    near(c.position[1], 3 * Math.sin(0.3), 0.12, name);
    assert.ok(c.grounded);
  }
});

// ------------------------------------------------------------------ between steps, ids, bad input

test('sim: bodies moved by hand glide between steps, and teleported ones do not', () => {
  for (const [name, make] of BOTH) {
    const w = make(), x = (a) => w.getBodyTransform('k', a).pos[0];
    w.addBody({ id: 'k', type: 'kinematic' });
    for (let i = 1; i <= 3; i++) {
      w.setBodyPosition('k', [i, 0, 0], [0, i * 0.2, 0]);
      w.step(DT);
      near([x(0), x(0.5), x(1)], [i - 1, i - 0.5, i], 1e-6, name);
      near(w.getBodyTransform('k', 0.5).quat[1], Math.sin((i - 0.5) * 0.1), 1e-4, name);
    }
    w.step(DT);
    near([x(0), x(1)], [3, 3], 1e-6, `${name} at rest`);
    w.setBodyPosition('k', [9, 0, 0], null, { teleport: true });
    near(x(0.5), 9, 1e-6, `${name} teleport`);
    w.step(DT);
    near(x(0.5), 9, 1e-6, `${name} after a teleport`);
    w.setLinearVelocity('k', [6, 0, 0]);
    w.setAngularVelocity('k', [0, 3, 0]);
    w.step(DT);
    near([x(0), x(0.5), x(1)], [9, 9.05, 9.1], 1e-5, `${name} driven`);
    near(w.getBodyState('k').angVel, [0, 3, 0], 1e-6);
  }
});

test('sim: a body that spins fast keeps its speed', () => {
  for (const [name, make] of BOTH) {
    const w = make();
    w.addBody({ id: 'k', type: 'kinematic', angVel: [0, 20, 0] });
    run(w, 60);
    const q = w.getBodyState('k').quat;
    near(q[1] * Math.cos(10) - q[3] * Math.sin(10), 0, 1e-3, name);
  }
});

test('sim: number ids work everywhere a text id does', () => {
  for (const [name, make] of BOTH) {
    const w = make();
    assert.equal(w.addBody({ id: 7, type: 'kinematic' }), '7');
    w.addBody({ id: 0, type: 'static', pos: [0, -3, 0] });
    assert.ok(w.hasBody(7) && w.hasBody('7') && w.hasBody({ id: 7 }) && w.hasBody(0), name);
    assert.ok(w.getBodyState(7) && w.getBodyTransform(7));
    assert.throws(() => w.addBody({ id: '7' }), /Duplicate body id "7"/);
    w.setBodyPosition(7, [0, 1, 0], null, { teleport: true });
    near(w.getBodyState(7).pos[1], 1, 0);
    for (const ignore of [7, [7], new Set([7]), '7']) assert.equal(w.raycast([0, 9, 0], [0, -1, 0], 50, { ignore }).bodyId, '0', name);
    assert.deepEqual(w.overlapSphere([0, 0, 0], 9, { ignore: 0 }), ['7']);
    assert.equal(w.addTrigger({ id: 3 }), '3');
    w.setTriggerPosition(3, [0, 1, 0]);
    assert.equal(w.step(DT).events[0].bodyId, '7');
    assert.ok(w.removeTrigger(3));
    const c = createCharacterController(w, { id: 4, syncBody: 7, pos: [5, 0, 5], gravity: 0 });
    c.move([1, 0, 0], DT);
    w.step(DT);
    near(w.getBodyState(7).pos, [5 + DT, 0.9, 5], 1e-5);
    assert.equal(c.id, '4');
    const scene = createScene();
    scene.add('7', geom.bevelBox(1, 1, 1), { id: 'm' });
    assert.equal(w.syncToScene(scene), 1);
    assert.ok(w.removeBody(7));
    assert.equal(w.hasBody(7), false);
  }
});

test('sim: every setting has one name, and another name for it is refused with the right one', () => {
  const other = [
    ['box', 'position', [0, 1, 0], 'pos'], ['box', 'rotation', [0, 1, 0], 'rot'], ['box', 'quaternion', [0, 0, 0, 1], 'quat'],
    ['box', 'velocity', [1, 0, 0], 'linVel'], ['box', 'size', 1, 'halfExtents", half of it'],
    ['capsule', 'height', 2, 'halfHeight", half of its straight part'], ['cylinder', 'height', 2, 'halfHeight", half of its straight part'],
    ['heightfield', 'data', [0, 0, 0, 0], 'heights'], ['heightfield', 'side', 2, 'cols'], ['heightfield', 'size', 2, 'sizeX'],
  ];
  const says = (key, name) => (error) => error instanceof TypeError && error.message.includes(`unknown key "${key}" (did you mean "${name}${name.includes('"') ? '' : '"'}?)`);
  for (const [name, make] of BOTH) {
    const w = make();
    for (const [shape, key, value, right] of other) {
      assert.throws(() => w.addBody({ type: 'static', shape, [key]: value }), says(key, right), `${name} ${shape} ${key}`);
      if (shape === 'box' && key !== 'velocity') assert.throws(() => w.addTrigger({ [key]: value }), says(key, right), `${name} trigger ${key}`);
    }
    assert.equal(w.bodyCount, 0);
    assert.throws(() => createCharacterController(w, { position: [0, 1, 0] }), says('position', 'pos'));
  }
  for (const [key, right] of [['enableCcd', 'ccd'], ['isSensor', 'sensor']]) assert.throws(() => rapier().addBody({ [key]: true }), says(key, right));
  assert.throws(() => createPhysicsWorld({ rapier: RAPIER, RAPIER }), says('RAPIER', 'rapier'));
  assert.throws(() => createPhysicsWorld(RAPIER), /createPhysicsWorld\(\{ rapier: RAPIER \}\)/);
  const w = rapier();
  w.addBody({ id: 'zone', type: 'static', sensor: true });
  assert.equal(w.getBodyState('zone').sensor, true);
});

test('sim: bad body, trigger and player descriptions are refused the same way by both worlds', () => {
  const tri = { shape: 'trimesh', positions: [0, 0, 0, 1, 0, 0, 0, 0, 1], type: 'static' }, hf = { shape: 'heightfield', type: 'static', cols: 2, rows: 2 };
  const cases = [
    [{ pos: [NaN, 0, 0] }, /pos must be 3 finite numbers, got \[NaN, 0, 0\]/], [{ pos: [0, 0] }, /pos/], [{ pos: ['1', 0, 0] }, /pos/], [{ pos: 3 }, /pos/], [{ pos: [Infinity, 0, 0] }, /pos/],
    [{ quat: [NaN, 0, 0, 1] }, /quat must be 4/], [{ quat: [0, 0, 0] }, /quat must be 4/], [{ quat: [0, 0, 0, 0] }, /all zeros/], [{ rot: [1, 2] }, /rot must be/], [{ rot: [0, NaN, 0] }, /rot must be/],
    [{ linVel: [0, NaN, 0] }, /linVel/], [{ angVel: [0, 0] }, /angVel/], [{ layer: 1.5 }, /layer/], [{ layer: NaN }, /layer/], [{ mask: 2 ** 32 }, /mask/],
    [{ shape: 'sphere', radius: NaN }, /radius/], [{ shape: 'sphere', radius: -1 }, /radius/], [{ halfExtents: [1, 1] }, /halfExtents/], [{ halfExtents: 0 }, /halfExtents/],
    [{ shape: 'capsule', halfHeight: NaN }, /halfHeight/], [{ shape: 'cylinder', halfHeight: NaN }, /halfHeight/], [{ shape: 'cylinder', halfHeight: 0 }, /halfHeight/],
    [{ ...tri, positions: [0, 0, 0, 1, NaN, 0, 0, 0, 1] }, /positions\[4\]/], [{ ...tri, indices: [0, 1, 9] }, /indices\[2\].*below 3/], [{ ...tri, positions: [] }, /positions/], [{ ...tri, indices: [0, 1] }, /multiple of 3/],
    [{ ...hf, heights: [0, 0, NaN, 0] }, /heights\[2\]/], [{ ...hf, heights: [0, 0, 0] }, /do not fill a grid/], [{ ...hf, heights: [0, 0, 0, 0], sizeX: -1 }, /sizeX/], [{ ...hf, heights: [0, 0, 0, 0], originX: NaN }, /originX/],
    [{ shape: 'Box' }, /unknown shape "Box" \(valid: sphere/], [{ shape: 'constructor' }, /unknown shape/], [{ type: 'fixed' }, /unknown body type "fixed"/], [{ ...tri, type: 'dynamic' }, /dynamic/],
    [{ raduis: 2, shape: 'sphere' }, /addBody\("crate"\): unknown key "raduis" \(did you mean "radius"\?\)/], [{ shape: 'sphere', halfExtents: 1 }, /unknown key "halfExtents"/], [{ shape: { type: 'box', radius: 1 } }, /unknown key "radius"/], [null, /object/],
  ];
  for (const [name, make] of BOTH) {
    const w = make();
    for (const [d, want] of cases) assert.throws(() => w.addBody(d && { id: 'crate', ...d }), want, `${name} ${JSON.stringify(d)}`);
    assert.equal(w.bodyCount, 0, `${name}: nothing half-added`);
    w.addBody({ id: 'crate', type: 'static' });
    warnings(() => {
      assert.throws(() => w.addTrigger({ id: 'z', halfExtent: 1 }), /addTrigger\("z"\): unknown key "halfExtent"/);
      assert.throws(() => w.addTrigger({ radius: NaN, shape: 'sphere' }), /radius/);
      assert.throws(() => w.addTrigger({ shape: 'capsule' }), /box, sphere/);
      assert.throws(() => createCharacterController(w, { speed: 1 }), /unknown key "speed"/);
      assert.throws(() => createCharacterController(w, { radius: NaN }), /radius/);
      assert.throws(() => w.raycast([0, 0, 0], [0, 1, 0], 9, { layers: 1 }), /unknown key "layers"/);
    });
    const c = createCharacterController(w);
    assert.throws(() => c.move([NaN, 0, 0], DT), /wished velocity/);
    assert.throws(() => c.teleport([0, 0]), /position/);
    assert.throws(() => w.raycast([NaN, 0, 0], [0, 1, 0]), /origin/);
    assert.throws(() => w.raycast([0, 0, 0], [0, 1, 0], NaN), /maxDist/);
    assert.throws(() => w.sphereCast([0, 0, 0], [0, 1, 0], -1), /radius/);
    assert.throws(() => w.overlapSphere([0, 0, 0], NaN), /radius/);
    assert.throws(() => w.overlapBox([0, 0, 0], [1, NaN, 1]), /halfExtents/);
    assert.throws(() => w.setBodyPosition('crate', [0, NaN, 0]), /position/);
    assert.throws(() => w.setLinearVelocity('crate', [NaN, 0, 0]), /velocity/);
    assert.throws(() => w.step(NaN), /dt/);
    near(w.getBodyState('crate').pos, [0, 0, 0], 0);
  }
  for (const d of [{ mass: NaN }, { mass: -1 }, { friction: Infinity }, { restitution: '1' }, { lockRotation: [true] }]) assert.throws(() => weightless().addBody(d), RangeError, JSON.stringify(d));
  warnings(() => {
    assert.throws(() => spatial().addBody({ mass: 2 }), /unknown key "mass"/);
    assert.throws(() => createPhysicsWorld({ rapier: RAPIER, gravty: [0, 0, 0] }), /unknown key "gravty"/);
    assert.throws(() => createSpatialWorld({ fixedDT: 1 }), /unknown key "fixedDT"/);
  });
  assert.throws(() => spatial().addBody({ type: 'dynamic' }), /createPhysicsWorld/);
  assert.throws(() => createFixedLoop({ maxSubSteps: NaN }), /maxSubSteps/);
  assert.throws(() => buildTrimeshBVH([0, 0, NaN]), /positions/);
});

test('sim: editing a body that is not there says so once, with the closest id', () => {
  for (const [name, make] of BOTH) {
    const w = make();
    w.addBody({ id: `${name}Crate`, type: 'static' });
    const out = warnings(() => {
      for (let i = 0; i < 3; i++) w.setBodyPosition(`${name}Crat`, [1, 0, 0]);
      assert.equal(w.getBodyState('zzz'), null);
      assert.equal(w.removeBody('zzz'), false);
    });
    assert.equal(out.length, 1);
    assert.match(out[0], new RegExp(`setBodyPosition.*Did you mean "${name}Crate"`));
  }
});

// ------------------------------------------------------------------ saving

test('sim: a snapshot of one kind never loads as another', () => {
  const s = spatial(), r = weightless();
  const all = { spatial: s, rapier: r, loop: createFixedLoop(), character: createCharacterController(s), input: createInputManager(null) };
  s.addBody({ id: 'keep' });
  r.addBody({ id: 'keep' });
  for (const from in all) for (const to in all) {
    const snap = JSON.parse(JSON.stringify(all[from].snapshot()));
    if (from === to) all[to].restore(snap);
    else assert.throws(() => all[to].restore(snap), new RegExp(`Expected a "${to}" snapshot, got "${from}"`));
  }
  for (const to in all) for (const junk of [null, undefined, {}, { schema: 'gelatin.sim.v1' }]) assert.throws(() => all[to].restore(junk), /Expected a/);
  const snap = r.snapshot();
  snap.raw = [1, 2, 3];
  assert.throws(() => r.restore(snap), /could not read/);
  assert.ok(s.getBodyState('keep') && r.getBodyState('keep'), 'a refused snapshot leaves the world as it was');
  const f = spatial(), g = spatial();
  f.addBody({ id: 'g', shape: 'heightfield', heightAt: () => 0 });
  g.addBody({ id: 'mine' });
  assert.throws(() => g.restore(f.snapshot()), /"g".*heightAt/);
  assert.ok(g.hasBody('mine'));
});

test('sim: both worlds replay bit for bit from a snapshot, also in a new world', () => {
  for (const [name, make] of [['spatial', spatial], ['rapier', rapier]]) {
    const w = make(), solid = name === 'rapier';
    w.addBody({ ...terrain(3, 9, 12, 0.3).desc, pos: [0, -0.4, 0] });
    w.addBody({ id: 'p', type: 'kinematic', halfExtents: [1, 0.1, 1], pos: [0, 1, 0], linVel: [0.5, 0, 0.1], angVel: [0, 0.7, 0] });
    w.addTrigger({ id: 't', shape: 'sphere', radius: 2, pos: [0, 1, 0], includeStatic: true });
    if (solid) for (let i = 0; i < 8; i++) w.addBody({ shape: i % 2 ? 'box' : 'sphere', pos: [i % 3, 3 + i, i % 2] });
    const play = (x, c) => {
      const out = [];
      for (let i = 0; i < 90; i++) {
        c.move([Math.sin(i * 0.1) * 3, 0, 1], DT, { jump: i % 40 === 0 });
        if (solid && i < 5) x.applyForce('body_1', [40, 0, 0]);
        const { events } = x.step(1 / 75);
        out.push(c.position, events, x.getBodyState('p'), solid && x.getBodyState('body_1'));
      }
      return JSON.stringify(out);
    };
    const c = createCharacterController(w, { id: `${name} hero`, pos: [0, 1.2, 0] });
    play(w, c);
    // Caught in the middle of things: forces still to be used, a body not yet stepped, a platform just moved by hand.
    if (solid) { w.applyForce('body_1', [300, 0, 0]); w.step(1 / 999); w.applyForce('body_1', [0, 0, 300]); }
    w.addBody({ id: 'new', type: 'static', pos: [3, 1, 0] });
    w.setBodyPosition('p', [0.3, 1, 0]);
    const snap = JSON.parse(JSON.stringify(w.snapshot())), ask = (x) => [x.raycast([3, 9, 0], [0, -1, 0]), x.getBodyTransform('p', 0.5)];
    const asked = ask(w), played = play(w, c);
    w.removeBody('new');
    w.addBody({ id: 'extra', type: 'static' });
    w.restore(snap);
    assert.deepEqual(ask(w), asked, name);
    assert.equal(play(w, c), played, `${name}: same world`);
    assert.equal(w.hasBody('extra'), false);
    const v = make(), d = createCharacterController(v, { id: `${name} hero` });
    v.restore(snap);
    assert.deepEqual(ask(v), asked);
    assert.equal(play(v, d), played, `${name}: new world`);
    assert.equal(v.addBody({ type: 'static' }), solid ? 'body_8' : 'body_0', 'automatic ids carry on');
    assert.match(warnings(() => make().restore(snap)).join(), /no character controller ".* hero"/);
  }
});

test('sim: automatic ids step around ids already taken', () => {
  for (const [, make] of BOTH) { const w = make(); w.addBody({ id: 'body_0' }); assert.equal(w.addBody(), 'body_1'); }
});

test('sim: standalone terrain answers the same as terrain in a world', () => {
  const t = terrain(8, 9, 8, 1), f = createHeightfieldCollider({ heights: t.desc.heights, cols: 9, rows: 9, sizeX: 8 }), w = spatial(), { U } = chance(1);
  w.addBody({ id: 'g', shape: 'heightfield', heightfield: f });
  for (let i = 0; i < 200; i++) {
    const o = [U(-3.9, 3.9), 5, U(-3.9, 3.9)], a = f.raycast(o, [0, -1, 0]), b = w.raycast(o, [0, -1, 0]);
    near(a.distance, 5 - t.heightAt(o[0], o[2]), 1e-4);
    near(b.distance, a.distance, 1e-4);
  }
  warnings(() => assert.throws(() => createHeightfieldCollider({ heigths: [0] }), /unknown key "heigths"/));
  assert.equal(raycast(f, [0, 5, 0], [0, 0, 0]).hit, false);
});
