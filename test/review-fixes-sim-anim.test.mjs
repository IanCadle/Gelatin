// Regression tests for the review fixes in src/sim and src/anim, one block per defect id.
import test from 'node:test';
import assert from 'node:assert/strict';

import { createScene, mat4 } from '../src/core/index.mjs';
import { bevelBox, cylinder, MeshBuilder, sphere, torus } from '../src/geom/index.mjs';
import { drapeCloth, dropToRest } from '../src/sim/index.mjs';
import { createAnimationClip, createAnimationMixer, createSkeleton } from '../src/anim/index.mjs';
import { createAnimationStateMachine } from '../src/anim/state-machine.mjs';

const DT = 1 / 60;

/** A box whose six faces are n x n grids, so most of its vertices are nowhere near a corner. */
function gridBox(w, h, d, n) {
  const positions = [], indices = [];
  const half = [w / 2, h / 2, d / 2];
  for (let axis = 0; axis < 3; axis++) {
    for (const side of [1, -1]) {
      const base = positions.length / 3;
      const u = (axis + 1) % 3, v = (axis + 2) % 3;
      for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
        const p = [0, 0, 0];
        p[axis] = side * half[axis];
        p[u] = (i / n * 2 - 1) * half[u];
        p[v] = (j / n * 2 - 1) * half[v];
        positions.push(...p);
      }
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const a = base + j * (n + 1) + i, b = a + 1, c = a + n + 1, e = c + 1;
        indices.push(...(side > 0 ? [a, b, e, a, e, c] : [a, e, b, a, c, e]));
      }
    }
  }
  return { positions: new Float32Array(positions), indices: new Uint32Array(indices) };
}

/** The same mesh with its vertices listed backwards. */
function reversedVertices(mesh) {
  const count = mesh.positions.length / 3;
  const positions = new Float32Array(mesh.positions.length);
  for (let i = 0; i < count; i++) positions.set(mesh.positions.subarray(i * 3, i * 3 + 3), (count - 1 - i) * 3);
  return { positions, indices: Uint32Array.from(mesh.indices, (i) => count - 1 - i) };
}

function lowestVertex(mesh, matrix) {
  let low = Infinity;
  for (let i = 0; i < mesh.positions.length; i += 3) {
    low = Math.min(low, mat4.transformPoint(matrix, mesh.positions.subarray(i, i + 3))[1]);
  }
  return low;
}

function clothGrid(n, size, y) {
  const positions = new Float32Array((n + 1) ** 2 * 3);
  const indices = [];
  for (let z = 0; z <= n; z++) for (let x = 0; x <= n; x++) positions.set([(x / n - 0.5) * size, y, (z / n - 0.5) * size], (z * (n + 1) + x) * 3);
  for (let z = 0; z < n; z++) for (let x = 0; x < n; x++) {
    const a = z * (n + 1) + x, c = a + n + 1;
    indices.push(a, c, c + 1, a, c + 1, a + 1);
  }
  return { positions, indices: new Uint32Array(indices) };
}

// ------------------------------------------------------------------ D20

test('D20: dropToRest rests many-vertex meshes on the floor, whatever their vertex order or starting turn', () => {
  const shapes = {
    sphere: sphere(),
    'big sphere': sphere(1, 48, 32),
    'grid box': gridBox(1, 1, 1, 12),
    'flat grid box': gridBox(2, 0.3, 1, 16),
    cylinder: cylinder(0.4, 0.4, 1, 96, 0.05),
    cone: cylinder(0.02, 0.5, 1, 128),
  };
  for (const [name, mesh] of Object.entries(shapes)) {
    for (const [order, m] of [['as built', mesh], ['reversed', reversedVertices(mesh)]]) {
      for (const [how, opts] of [
        ['upright, no rotation', { allowRotation: false }],
        ['turned, no rotation', { allowRotation: false, rot: [0.7, 0.3, 0.5] }],
        ['upright', {}],
        ['turned', { rot: [0.7, 0.3, 0.5], maxSeconds: 12 }],
        ['on its side', { rot: [0, 0, 1.4], maxSeconds: 12 }],
      ]) {
        const res = dropToRest({ mesh: m, pos: [0, 3, 0] }, [], { groundY: 0, ...opts });
        const low = lowestVertex(m, res.matrix);
        const label = `${name}, ${order}, ${how}`;
        assert.ok(low > -0.01, `${label}: lowest vertex must not sink into the floor, got ${low.toFixed(4)}`);
        assert.ok(low < 0.02, `${label}: lowest vertex must reach the floor, got ${low.toFixed(4)}`);
        assert.equal(res.settled, true, `${label}: must settle`);
      }
    }
  }
});

test('D20: dropToRest keeps its samples within budget and stands a many-vertex box flat on a slope', () => {
  const box = gridBox(1, 1, 1, 12);
  const flat = dropToRest(box, [], { groundY: 0, pos: [0, 2, 0] });
  assert.ok(Math.abs(flat.pos[1] - 0.5) < 0.01, `box centre must rest half its height up, got ${flat.pos[1]}`);
  assert.ok(flat.matrix[5] > 0.999, 'a box dropped level must stay level');
  assert.ok(flat.supportPoints.length >= 4 && flat.supportPoints.length <= 64, `got ${flat.supportPoints.length} support points`);

  const tilt = 20 * (Math.PI / 180);
  const n = [0, Math.cos(tilt), Math.sin(tilt)];
  const plate = gridBox(0.6, 0.3, 0.6, 14);
  const ramp = dropToRest(plate, [{ shape: 'plane', normal: n, d: 0 }], { pos: [0, 1.5, 0], friction: 0.95, maxSeconds: 3 });
  const up = ramp.matrix[4] * n[0] + ramp.matrix[5] * n[1] + ramp.matrix[6] * n[2];
  assert.ok(up > 0.96, `the plate must lie flat on the ramp, got ${up.toFixed(4)}`);
  let deepest = Infinity;
  for (let i = 0; i < plate.positions.length; i += 3) {
    const p = mat4.transformPoint(ramp.matrix, plate.positions.subarray(i, i + 3));
    deepest = Math.min(deepest, p[0] * n[0] + p[1] * n[1] + p[2] * n[2]);
  }
  assert.ok(deepest > -0.01, `no vertex may sink into the ramp, got ${deepest.toFixed(4)}`);
});

test('D20: boxes and cylinders of any size dropped level settle at once, where they fell', () => {
  const shapes = [];
  for (const w of [0.1, 0.15, 0.25, 0.5, 1.5]) for (const h of [0.1, 0.3, 0.4, 1]) for (const d of [0.1, 0.15, 0.4]) {
    for (const bevel of [0, 0.01, 0.02]) shapes.push([`box ${w} x ${h} x ${d}, bevel ${bevel}`, bevelBox(w, h, d, bevel)]);
  }
  for (const r of [0.05, 0.1, 0.35, 0.8]) for (const h of [0.2, 0.6]) shapes.push([`cylinder ${r} x ${h}`, cylinder(r, r, h, 32, 0.01)]);
  for (const [name, mesh] of shapes) {
    const res = dropToRest(mesh, [], { groundY: 0, pos: [0, 1, 0] });
    assert.equal(res.settled, true, `${name}: must settle in the default time`);
    assert.ok(res.steps < 200, `${name}: must settle soon after the fall, took ${res.steps} steps`);
    // The thinnest boxes may fall over, and then lie half their height away.
    if (res.matrix[5] < 0.99) continue;
    const moved = Math.hypot(res.pos[0], res.pos[2]);
    assert.ok(moved < 0.02, `${name}: must not creep sideways, moved ${moved.toFixed(4)}`);
  }
});

test('D20: a prop half on a step rests on the step and on the floor, and sinks into neither', () => {
  const step = { shape: 'box', pos: [1, 0, 0], halfExtents: [1, 0.2, 2] };
  const shapes = {
    'crate, bevel 0.03': bevelBox(0.6, 0.6, 0.6, 0.03),
    'crate, bevel 0.03 in 4 parts': bevelBox(0.6, 0.6, 0.6, 0.03, 4),
    'crate, bevel 0.015': bevelBox(1, 1, 1, 0.015),
    'low crate, bevel 0.05': bevelBox(1, 0.4, 0.6, 0.05),
    cylinder: cylinder(0.3, 0.3, 0.6, 32),
  };
  for (const [name, mesh] of Object.entries(shapes)) {
    let onBoth = 0;
    for (let k = 0; k < 12; k++) {
      const res = dropToRest({ mesh, pos: [-0.1, 1.5, 0], rot: [0, k * 0.55, 0] }, step, { groundY: 0 });
      const points = [];
      for (let i = 0; i < mesh.positions.length; i += 3) points.push(mat4.transformPoint(res.matrix, mesh.positions.subarray(i, i + 3)));
      // How deep a vertex is in the step: the way out is over the top or over the edge at x = 0.
      const inStep = Math.max(...points.map(([x, y]) => Math.min(0.2 - y, x)));
      const low = Math.min(...points.map((p) => p[1]));
      assert.ok(inStep < 0.005, `${name}, drop ${k}: a vertex is ${inStep.toFixed(4)} deep in the step`);
      assert.ok(low > -0.005, `${name}, drop ${k}: lowest vertex ${low.toFixed(4)}`);
      if (low < 0.01 && inStep > -0.01) onBoth++;
    }
    assert.ok(onBoth > 0, `${name}: some drops must end on both`);
  }
});

test('D20: a prop on a round base rests on two stairs, and its rim sinks into neither', () => {
  const builder = new MeshBuilder();
  for (const [radius, height, sides, y] of [[0.3, 0.04, 32, 0.02], [0.05, 0.7, 16, 0.39], [0.5, 0.04, 32, 0.74]]) builder.addMesh(cylinder(radius, radius, height, sides), mat4.fromTRS([0, y, 0], [0, 0, 0], [1, 1, 1]));
  const mesh = builder.build();
  const stairs = Array.from({ length: 6 }, (_, i) => ({ shape: 'box', pos: [i * 0.3, 0.1 * (i + 1) - 0.5, 0], halfExtents: [0.15, 0.5, 1.5] }));
  for (let k = 0; k < 12; k++) {
    const res = dropToRest({ mesh, pos: [0.45, 1.5, -0.4], rot: [0, k * (Math.PI / 6), 0] }, stairs);
    assert.equal(res.settled, true, `turn ${k}`);
    let deepest = 0;
    for (let i = 0; i < mesh.positions.length; i += 3) {
      const p = mat4.transformPoint(res.matrix, mesh.positions.subarray(i, i + 3));
      for (const { pos, halfExtents } of stairs) deepest = Math.max(deepest, Math.min(...pos.map((c, a) => halfExtents[a] - Math.abs(p[a] - c))));
    }
    assert.ok(deepest < 0.005, `turn ${k}: a vertex is ${deepest.toFixed(4)} deep in a stair`);
  }
});

test('D20: a body slides as far with one solver iteration as with many', () => {
  const slope = { shape: 'plane', normal: [Math.sin(Math.PI / 18), Math.cos(Math.PI / 18), 0], d: 0 };
  const slid = (iterations) => dropToRest({ halfExtents: [0.3, 0.1, 0.3], pos: [0, 0.102, 0], rot: [0, 0, -Math.PI / 18] }, slope, { iterations, friction: 0.1 }).pos[0];
  assert.ok(slid(1) > slid(8) * 0.6, `${slid(1)} m against ${slid(8)} m`);
});

test('D20: boxes on a slope settle with few solver iterations too, and slide as far as friction lets them', () => {
  const slope = (degrees) => ({ shape: 'plane', normal: [Math.sin(degrees * Math.PI / 180), Math.cos(degrees * Math.PI / 180), 0], d: 0 });
  let seed = 7;
  const random = (lo, hi) => { seed = (seed * 16807) % 2147483647; return lo + (hi - lo) * (seed / 2147483647); };
  for (const iterations of [2, 4, 8]) {
    let settled = 0;
    for (let k = 0; k < 40; k++) {
      const halfExtents = [random(0.05, 0.6), random(0.05, 0.6), random(0.05, 0.6)];
      const rot = [random(0, 6.28), random(0, 6.28), random(0, 6.28)];
      settled += dropToRest({ halfExtents, pos: [0, 2, 0], rot }, slope(30), { iterations }).settled;
    }
    assert.ok(settled >= 38, `${iterations} iterations: ${settled} of 40 settled`);
  }
  // The distances of v1.8.0.
  for (const [degrees, friction, expected] of [[30, 0.05, 2.225], [45, 0.05, 5.935], [45, 0.1, 2.066]]) {
    const angle = degrees * Math.PI / 180;
    const res = dropToRest({ halfExtents: [0.3, 0.1, 0.3], pos: [0, 0.12 / Math.cos(angle), 0], rot: [0, 0, -angle] }, slope(degrees), { friction });
    assert.ok(Math.abs(Math.hypot(...res.pos) - expected) < 0.06, `${degrees} degrees, friction ${friction}: slid ${Math.hypot(...res.pos).toFixed(3)} instead of ${expected}`);
  }
});

test('D20: a falling mesh with many vertices costs little more per step than one step', () => {
  const mesh = sphere(0.5, 400, 250);
  const time = (maxSteps) => {
    let best = Infinity;
    for (let k = 0; k < 4; k++) {
      const start = performance.now();
      dropToRest(mesh, [], { groundY: 0, pos: [0, 100, 0], maxSteps });
      best = Math.min(best, performance.now() - start);
    }
    return best;
  };
  time(1);
  const one = time(1), many = time(200);
  assert.ok(many < one * 4, `200 steps in the air took ${many.toFixed(1)} ms, one step ${one.toFixed(1)} ms`);
});

test('Extra: bodies in a ditch rest on both walls, and sink into neither', () => {
  const s = Math.SQRT1_2;
  const walls = [{ shape: 'plane', normal: [s, s, 0], d: 0 }, { shape: 'plane', normal: [-s, s, 0], d: 0 }];
  const shapes = {
    sphere: sphere(0.5), torus: torus(), cylinder: cylinder(0.4, 0.4, 1, 32, 0.05), 'bevelled box': bevelBox(0.5, 0.3, 0.4, 0.02),
  };
  for (const [name, mesh] of Object.entries(shapes)) {
    for (const rot of [[0, 0, 0], [0.7, 0.3, 0.5], [1.2, 0.2, 2.1], [0.1, 0.4, 0.9]]) {
      const res = dropToRest({ mesh, pos: [0.05, 3, 0], rot }, walls, { maxSeconds: 8 });
      let deepest = Infinity;
      for (let i = 0; i < mesh.positions.length; i += 3) {
        const p = mat4.transformPoint(res.matrix, mesh.positions.subarray(i, i + 3));
        deepest = Math.min(deepest, (p[1] - Math.abs(p[0])) * s);
      }
      assert.ok(deepest > -0.003 && deepest < 0.01, `${name} turned ${rot}: deepest vertex at ${deepest.toFixed(4)}`);
      assert.equal(res.settled, true, `${name} turned ${rot}: must settle`);
    }
  }
});

test('Extra: a sphere settles in the default time from any starting turn, at the right height', () => {
  for (const mesh of [sphere(), sphere(0.1), sphere(1, 48, 32)]) {
    for (let k = 0; k < 40; k++) {
      const rot = [0.7 + k * 1.3, 0.3 + k * 2.1, 0.5 + k * 0.9];
      const res = dropToRest({ mesh, pos: [0, 3, 0], rot }, [], { groundY: 0 });
      const low = lowestVertex(mesh, res.matrix);
      assert.ok(Math.abs(low) < 0.01, `turned ${rot}: must rest on the floor, lowest vertex ${low.toFixed(4)}`);
      assert.equal(res.settled, true, `turned ${rot}: must settle`);
    }
  }
});

test('Extra: cloth and props fall on a scene that has two objects of one id', (t) => {
  t.mock.method(console, 'warn', () => {});
  const scene = createScene();
  scene.add('crate', bevelBox(2, 1, 2, 0), { color: '#888888' }, { pos: [0, 0.5, 0] });
  scene.add('crate', bevelBox(2, 1, 2, 0), { color: '#888888' }, { pos: [5, 0.5, 0] });
  assert.equal(scene.objects.length, 2);
  const prop = dropToRest({ halfExtents: [0.1, 0.1, 0.1], pos: [0, 2, 0] }, scene);
  assert.ok(Math.abs(prop.pos[1] - 1.1) < 0.01, `the prop must rest on the first crate, got ${prop.pos[1]}`);
  const cloth = drapeCloth(clothGrid(4, 1, 1.2), scene, { steps: 60 });
  assert.ok(cloth.positions[1] > 0.99, `the cloth must lie on the first crate, got ${cloth.positions[1]}`);
});

// ------------------------------------------------------------------ D21

function layeredSetup(mask) {
  const skel = createSkeleton([
    { name: 'root', parent: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1] },
    { name: 'arm', parent: 0, pos: [0, 1, 0], rot: [0, 0, 0, 1] },
  ]);
  const mixer = createAnimationMixer(skel);
  const hold = (name, x, armX) => createAnimationClip(name, [
    { target: 'root', path: 'translation', times: [0, 1], values: [x, 0, 0, x, 0, 0] },
    { target: 'arm', path: 'translation', times: [0, 1], values: [armX, 1, 0, armX, 1, 0] },
  ]);
  mixer.addClip(hold('idle', 7, 0.5));
  mixer.addClip(hold('wave', 0, 2));
  const base = { name: 'base', states: { idle: { clip: 'idle' } } };
  const upper = {
    name: 'upper', blendMode: 'additive', boneMask: mask, initial: 'none',
    states: { none: { clip: 'idle' }, wave: { clip: 'wave' } },
    transitions: [{ from: 'none', to: 'wave', when: (p) => p.wave, duration: 0.2, fadeMode: 'crossfade' }],
  };
  return { skel, mixer, base, upper };
}

test('D21: a clip used by two state-machine layers keeps each layer\'s own blend mode, mask and clock', () => {
  const { skel, mixer, base, upper } = layeredSetup(['arm']);
  const sm = createAnimationStateMachine(mixer, { params: { wave: false }, layers: [base, upper] });
  sm.update(DT);
  assert.ok(Math.abs(skel.localPos[0] - 7) < 1e-4, `the base layer's root pose must survive, got ${skel.localPos[0]}`);
  // Base puts the arm at 0.5; the masked additive layer adds the same clip's 0.5 on top.
  assert.ok(Math.abs(skel.localPos[3] - 1) < 1e-4, `the additive layer must add to the arm, got ${skel.localPos[3]}`);

  // The base layer keeps the clip's own action; its clock is not reset when the upper layer changes state.
  const idle = mixer.getAction('idle');
  assert.equal(idle.blendMode, 'override');
  assert.equal(idle.mask, null);
  for (let i = 0; i < 20; i++) sm.update(DT);
  const before = idle.time;
  sm.forceState('none', { layer: 'upper' });
  assert.equal(idle.time, before, 'restarting a state in one layer must not rewind the other layer');

  sm.setParam('wave', true);
  for (let i = 0; i < 30; i++) sm.update(DT);
  assert.equal(sm.getState('upper'), 'wave');
  assert.ok(Math.abs(skel.localPos[0] - 7) < 1e-4, `root must still be 7 after the upper layer moved on, got ${skel.localPos[0]}`);
  assert.ok(Math.abs(skel.localPos[3] - 2.5) < 1e-4, `arm must be base 0.5 plus wave 2, got ${skel.localPos[3]}`);
});

test('D21: states of one layer still share a clip\'s action, and a second machine on the mixer makes no more of them', (t) => {
  const warn = t.mock.method(console, 'warn', () => {});
  const { skel, mixer, base, upper } = layeredSetup(['arm']);
  const layers = [
    { ...base, states: { idle: { clip: 'idle' }, slow: { clip: 'idle', speed: 0.5 } }, transitions: [{ from: 'idle', to: 'slow', when: (p) => p.slow, duration: 0.2, fadeMode: 'crossfade' }] },
    upper,
  ];
  const sm = createAnimationStateMachine(mixer, { params: { slow: false, wave: false }, layers });
  const names = mixer.clipNames.length;
  createAnimationStateMachine(mixer, { params: { slow: false, wave: false }, layers });
  assert.equal(mixer.clipNames.length, names, 'the same layers must reuse the same actions');
  assert.equal(warn.mock.callCount(), 0, 'and say nothing about clips being overwritten');

  sm.update(DT);
  sm.setParam('slow', true);
  for (let i = 0; i < 6; i++) {
    sm.update(DT);
    assert.ok(Math.abs(mixer.getAction('idle').weight - 1) < 1e-5, 'a crossfade between two states of one clip must keep it at full weight');
    assert.ok(Math.abs(skel.localPos[0] - 7) < 1e-4);
  }
  assert.equal(sm.getState('base'), 'slow');
});

/** Machine with idle in the base layer and the same clip added on the arm in the upper layer: root 7, arm 0.5 + 0.5. */
function sharedIdle() {
  const setup = layeredSetup(['arm']);
  const layers = [setup.base, { ...setup.upper, transitions: [] }];
  const near = (root, arm, message) => {
    const { localPos } = setup.skel;
    assert.ok(Math.abs(localPos[0] - root) < 1e-4 && Math.abs(localPos[3] - arm) < 1e-4, `${message}: expected ${root}, ${arm}, got ${localPos[0]}, ${localPos[3]}`);
  };
  return { ...setup, layers, near };
}

test('D21: what the later layers of a machine played does not stay in the pose of what plays next on the mixer', () => {
  const idleOnly = { states: { idle: { clip: 'idle' } } };
  const wave = (mixer) => { mixer.play('wave'); mixer.update(DT); };
  for (const [name, next, root, arm] of [
    ['dispose(), then a machine without layers', ({ mixer }, sm) => { sm.dispose(); createAnimationStateMachine(mixer, idleOnly).update(DT); }, 7, 0.5],
    ['a new machine without dispose()', ({ mixer }) => { createAnimationStateMachine(mixer, idleOnly).update(DT); }, 7, 0.5],
    ['dispose(), stop() and play()', ({ mixer }, sm) => { sm.dispose(); mixer.stop('idle'); wave(mixer); }, 0, 2],
    ['stop() and play() without dispose()', ({ mixer }) => { mixer.stop('idle'); wave(mixer); }, 0, 2],
    ['dispose() and transitionTo()', ({ mixer }, sm) => { sm.dispose(); mixer.transitionTo('wave', 0); mixer.update(DT); }, 0, 2],
  ]) {
    const setup = sharedIdle();
    const sm = createAnimationStateMachine(setup.mixer, { layers: setup.layers });
    sm.update(DT);
    setup.near(7, 1, 'both layers');
    next(setup, sm);
    setup.near(root, arm, name);
  }
});

test('D21: a machine that shares its copies with another one goes on when that one is disposed', () => {
  const { mixer, layers, near } = sharedIdle();
  const first = createAnimationStateMachine(mixer, { layers });
  first.update(DT);
  const second = createAnimationStateMachine(mixer, { layers });
  for (let i = 0; i < 5; i++) second.update(DT);
  const copy = mixer.getAction('idle@1:upper');
  const before = copy.time;
  first.dispose();
  second.update(DT);
  near(7, 1, 'the second machine');
  assert.ok(Math.abs(copy.time - before - DT) < 1e-6, `the copy's clock must go on, ${before} -> ${copy.time}`);
});

test('D21: replacing a clip on the mixer replaces it in every layer, also with another number of tracks', (t) => {
  t.mock.method(console, 'warn', () => {});
  const { mixer, layers, near } = sharedIdle();
  const sm = createAnimationStateMachine(mixer, { layers });
  sm.update(DT);
  const arm = { target: 'arm', path: 'translation', times: [0, 1], values: [0.8, 1, 0, 0.8, 1, 0] };
  const root = { target: 'root', path: 'translation', times: [0, 1], values: [9, 0, 0, 9, 0, 0] };
  mixer.addClip(createAnimationClip('idle', [{ ...arm, path: 'scale', values: [1, 1, 1, 1, 1, 1] }, arm, root]));
  sm.update(DT);
  near(9, 1.6, 'after the replacement');
  mixer.setBlendMode('idle', 'override', 'firstFrame');
  sm.update(DT);
  near(9, 0.8, 'with the first frame as the reference of the additive layer');
});

// ------------------------------------------------------------------ D22

test('D22: cloth and props land on top of a mirrored scene object, not inside it', () => {
  const indexed = bevelBox(2, 2, 2, 0);
  const soup = { positions: new Float32Array(indexed.indices.length * 3) };
  indexed.indices.forEach((v, k) => soup.positions.set(indexed.positions.subarray(v * 3, v * 3 + 3), k * 3));
  const indicesBefore = indexed.indices.slice();

  for (const [name, mesh] of [['indexed', indexed], ['unindexed', soup]]) {
    for (const scale of [[1, 1, 1], [-1, 1, 1], [1, 1, -1], [-1, -1, -1], [-1, 1, -1]]) {
      const label = `${name} ${JSON.stringify(scale)}`;
      const scene = { objects: [{ id: 'cube', mesh, transform: { pos: [0, 0, 0], scale } }] };
      const cloth = drapeCloth(clothGrid(6, 1, 1.2), scene, { steps: 90, thickness: 0.01 });
      for (let i = 1; i < cloth.positions.length; i += 3) {
        assert.ok(Math.abs(cloth.positions[i] - 1.01) < 0.01, `${label}: cloth must lie on the top face at 1.01, got ${cloth.positions[i]}`);
      }
      const prop = dropToRest({ halfExtents: [0.2, 0.2, 0.2], pos: [0, 2, 0] }, scene);
      assert.ok(Math.abs(prop.pos[1] - 1.2) < 0.01, `${label}: prop must rest at 1.2, got ${prop.pos[1]}`);
    }
  }
  assert.deepEqual(indexed.indices, indicesBefore, 'the scene\'s own mesh must not be changed');
});

// ------------------------------------------------------------------ D24

test('D24: drapeCloth reports how far the cloth moved with inPlace too', () => {
  const opts = { groundY: 0, steps: 60 };
  const copy = drapeCloth(clothGrid(4, 1, 1), [], opts);
  const mesh = clothGrid(4, 1, 1);
  const positions = mesh.positions;
  const inPlace = drapeCloth(mesh, [], { ...opts, inPlace: true });
  assert.ok(copy.maxDisplacement > 0.9);
  assert.equal(inPlace.maxDisplacement, copy.maxDisplacement);
  assert.equal(inPlace.positions, positions, 'inPlace must still write into the mesh\'s own array');
});
