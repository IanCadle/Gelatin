// Regression tests for the review fixes in the character controller and the walkability check, one block per defect id.
import test from 'node:test';
import assert from 'node:assert/strict';

import RAPIER from '@dimforge/rapier3d-compat';

import { eulerToQuat, createScene } from '../src/core/index.mjs';
import { createCharacterController, createPhysicsWorld, createSpatialWorld, verifyWalkability } from '../src/sim/index.mjs';
import { bevelBox } from '../src/geom/index.mjs';

await RAPIER.init();

const DT = 1 / 60;
const WORLDS = { spatial: () => createSpatialWorld(), rapier: () => createPhysicsWorld({ rapier: RAPIER }) };
const jumpNow = (ch, wish = [0, 0, 0]) => ch.move(wish, DT, { jump: true }).velocity[1] > 5;

/** A ramp whose surface goes through the origin, a box with its edge at x = 21, and a wall with its face at x = 40. */
function playground(world, angle) {
  world.addBody({ id: 'ramp', type: 'static', shape: 'box', halfExtents: [8, 0.5, 4], pos: [Math.sin(angle) * 0.5, -Math.cos(angle) * 0.5, 0], quat: eulerToQuat(0, 0, angle) });
  world.addBody({ id: 'block', type: 'static', shape: 'box', halfExtents: [1, 0.5, 1], pos: [20, -0.5, 0] });
  world.addBody({ id: 'wall', type: 'static', shape: 'box', halfExtents: [1, 8, 4], pos: [41, 0, 0] });
  return world;
}
/** Places a character can stand on, as [name, feet]: in contact with the ground, at the rest gap from it, or a bit inside it. */
const onGround = (angle) => [0, 0.005, -0.05].flatMap((gap) => [
  [`${gap} m from a ramp of ${angle} rad`, [0, (0.35 + gap) / Math.cos(angle) - 0.35, 0]],
  [`${gap} m from the block`, [20, gap, 0]],
  ...(gap < 0 ? [] : [[`${gap} m from the edge of the block`, [21.08, Math.sqrt((0.35 + gap) ** 2 - 0.08 ** 2) - 0.35, 0]]]),
]);
const IN_THE_AIR = [[0, 0.5, 0], [20, 0.02, 0], [20, 30, 0], [21.5, 0, 0], [40, 0, 0]];

// ------------------------------------------------------------------ D23

test('D23: a character teleported into the air is not on the ground and cannot jump there', () => {
  const world = createSpatialWorld();
  world.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [20, 0.5, 20], pos: [0, -0.5, 0] });
  const ch = createCharacterController(world, { pos: [0, 0.01, 0] });
  for (let i = 0; i < 10; i++) ch.move([0, 0, 0], DT);
  assert.equal(ch.grounded, true);

  ch.teleport([0, 50, 0]);
  assert.equal(ch.grounded, false, 'nothing is under the character at y = 50');
  assert.equal(ch.coyoteTimer, 0, 'and it did not just walk off a ledge');
  const air = ch.move([0, 0, 0], DT, { jump: true });
  assert.ok(air.velocity[1] < 0, `a jump in mid-air must do nothing, got vy ${air.velocity[1]}`);

  // Nor when a script lifts it there in many small steps.
  ch.teleport([0, 0.01, 0]);
  for (let i = 0; i < 3; i++) ch.move([0, 0, 0], DT);
  for (let y = 0.03; y < 3; y += 0.03) ch.teleport([0, y, 0]);
  assert.equal(ch.grounded, false);
  assert.ok(ch.move([0, 0, 0], DT, { jump: true }).velocity[1] < 0, 'no jump at the end of a scripted lift');

  // Also straight after a jump-off, while the coyote time still runs.
  ch.teleport([0, 0.01, 0]);
  for (let i = 0; i < 3; i++) ch.move([0, 0, 0], DT);
  assert.equal(ch.grounded, true, 'a teleport onto the floor stands on it');
  ch.move([0, 0, 0], DT, { jump: true });
  assert.ok(ch.velocity[1] > 5, 'and can jump from there');
});

test('D23: teleport clears the slope it stood on, and stands on a floor', () => {
  const world = createSpatialWorld();
  world.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [20, 0.5, 20], pos: [0, -0.5, 0] });
  world.addBody({ id: 'ramp', type: 'static', shape: 'box', halfExtents: [3, 0.5, 3], pos: [10, 2, 0], quat: eulerToQuat(0.4, 0, 0) });
  const ch = createCharacterController(world, { pos: [10, 3, 0] });
  for (let i = 0; i < 60; i++) ch.move([0, 0, 0], DT);
  assert.equal(ch.onSlope, true);

  ch.teleport([0, 0.005, 0]);
  assert.equal(ch.onSlope, false);
  assert.deepEqual(ch.groundNormal, [0, 1, 0]);
  assert.equal(ch.snapshot().groundBodyId, 'floor');
  assert.equal(ch.move([0, 0, 0], DT).grounded, true, 'and the next move still does');
});

test('D23: a jump in the first move after a teleport works on ground of any slope, and nowhere else', () => {
  for (const [name, create] of Object.entries(WORLDS)) for (const angle of [0, 0.1, 0.3, 0.75]) {
    const world = playground(create(), angle);
    const ch = createCharacterController(world, { pos: [20, 0.005, 0] });
    for (let i = 0; i < 5; i++) ch.move([0, 0, 0], DT);
    for (const [where, feet] of onGround(angle)) {
      ch.teleport(feet);
      assert.deepEqual(ch.position, feet, 'a teleport puts the feet exactly there');
      assert.equal(ch.grounded, true, `${name}: ${where}`);
      assert.ok(jumpNow(ch), `${name}: jump ${where}`);
    }
    for (const feet of IN_THE_AIR) {
      ch.teleport(feet);
      assert.equal(ch.grounded, false, `${name}: nothing is under ${feet}`);
      assert.equal(jumpNow(ch), false, `${name}: no jump in the air at ${feet}`);
    }
  }
});

test('D23: a character that is teleported to its own place in every tick can still jump', () => {
  const ch = createCharacterController(playground(createSpatialWorld(), 0), { pos: [20, 0.005, 0] });
  for (let i = 0; i < 20; i++) {
    ch.teleport(ch.position);
    assert.equal(ch.grounded, true);
    assert.equal(jumpNow(ch), true);
    ch.teleport([20, 0.005, 0]);
  }
});

test('D23: a character that is teleported to its own place every tick, or every few ticks, still climbs steps', () => {
  for (const [name, create] of Object.entries(WORLDS)) for (const every of [1, 6]) for (const [rise, speed] of [[0.3, 1], [0.4, 1], [0.3, 0.5]]) {
    const world = create();
    world.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [20, 0.5, 20], pos: [0, -0.5, 0] });
    world.addBody({ id: 'step', type: 'static', shape: 'box', halfExtents: [2, rise / 2, 2], pos: [2.5, rise / 2, 0] });
    const ch = createCharacterController(world, { pos: [0, 0.005, 0] });
    for (let i = 0; i < (3 / speed) * 60; i++) {
      if (i % every === 0) ch.teleport(ch.position);
      ch.move([speed, 0, 0], DT);
    }
    assert.ok(ch.position[0] > 1.2 && Math.abs(ch.position[1] - rise) < 0.02, `${name}, every ${every}, ${rise} m at ${speed} m/s: ${ch.position}`);
  }
});

test('D23: a character stays on the ground when a correction puts it a little above', () => {
  for (const [name, create] of Object.entries(WORLDS)) for (const above of [0, 0.01, 0.04]) for (const sinking of [false, true]) {
    const world = create();
    world.addBody({ id: 'floor', type: sinking ? 'kinematic' : 'static', shape: 'box', halfExtents: [20, 0.5, 20], pos: [0, -0.5, 0], linVel: [0, sinking ? -1 : 0, 0] });
    const ch = createCharacterController(world, { pos: [0, 0.005, 0] });
    let lost = 0;
    for (let i = 0; i < 120; i++) {
      world.step?.(DT);
      if (i % 6 === 5) ch.teleport([ch.position[0], ch.position[1] + above, ch.position[2]]);
      ch.move([sinking ? 0 : 3, 0, 0], DT);
      if (!ch.grounded) lost++;
    }
    assert.ok(lost <= 1, `${name}, ${above} m above, ${sinking ? 'on a sinking lift' : 'walking'}: ${lost} of 120 moves in the air`);
  }
});

test('D23: a platform that is put back around a teleport does not take the character along', () => {
  const at = [0, 5, 0], spawn = [0, 5.255, 0];
  for (const [name, create] of Object.entries(WORLDS)) for (const byScript of [true, false]) for (const platformFirst of [true, false]) for (const halfWidth of [3, 1]) for (const jump of [false, true]) {
    const world = create();
    world.addBody({ id: 'platform', type: 'kinematic', shape: 'box', halfExtents: [halfWidth, 0.25, halfWidth], pos: at, linVel: byScript ? [0, 0, 0] : [1, 0, 0] });
    const ch = createCharacterController(world, { pos: spawn });
    let x = 0;
    const tick = (options) => {
      if (byScript) world.setBodyPosition('platform', [(x += DT), 5, 0]);
      world.step(DT);
      return ch.move([0, 0, 0], DT, options);
    };
    for (let i = 0; i < 90; i++) tick();
    assert.ok(ch.position[0] > 1.4, 'it rides the platform');

    const label = `${name}, moved by ${byScript ? 'a script' : 'its velocity'}, platform first ${platformFirst}, half width ${halfWidth}, jump ${jump}`;
    if (platformFirst) world.setBodyPosition('platform', at);
    ch.teleport(spawn);
    if (!platformFirst) world.setBodyPosition('platform', at);
    x = 0;
    const { position, velocity } = tick({ jump });
    assert.ok(Math.abs(position[0]) < 1e-6 && Math.abs(velocity[0]) < 1e-6 && velocity[1] > 5 === jump, `${label}: at ${position}, velocity ${velocity}`);
    for (let i = 0; i < 30; i++) tick();
    assert.ok(Math.abs(ch.position[0] - (jump ? 0 : 0.5)) < 1e-3, `${label}: then at ${ch.position}`);
  }
});

// ------------------------------------------------------------------ older defects next to D23

test('Extra: a new character knows the ground under it, so its first move can jump', () => {
  for (const [name, create] of Object.entries(WORLDS)) for (const angle of [0, 0.1, 0.3, 0.75]) {
    const world = playground(create(), angle);
    for (const [where, pos] of onGround(angle)) assert.ok(jumpNow(createCharacterController(world, { pos })), `${name}: jump ${where}`);
    for (const pos of IN_THE_AIR) assert.equal(jumpNow(createCharacterController(world, { pos })), false, `${name}: no jump in the air at ${pos}`);
  }
  for (const skinWidth of [0, 0.03]) assert.ok(jumpNow(createCharacterController(playground(createSpatialWorld(), 0.3), { pos: [20, 0, 0], skinWidth })), `skinWidth ${skinWidth}`);

  const empty = createSpatialWorld();
  const early = createCharacterController(empty, { pos: [0, 0, 0] });
  assert.equal(early.grounded, false);
  empty.addBody({ id: 'late', type: 'static', shape: 'box', halfExtents: [2, 0.5, 2], pos: [0, -0.5, 0] });
  assert.ok(jumpNow(early), 'ground that was added after the character counts too');
});

test('Extra: a new character stands on a platform from the first move, and rides it from the second', () => {
  for (const [name, create] of Object.entries(WORLDS)) {
    const world = create();
    world.addBody({ id: 'lift', type: 'kinematic', shape: 'box', halfExtents: [2, 0.5, 2], pos: [0, -0.5, 0], linVel: [3, -2, 0] });
    const ch = createCharacterController(world, { pos: [0, 0.005, 0] });
    for (let i = 1; i <= 10; i++) {
      world.step(DT);
      const { position, grounded } = ch.move([0, 0, 0], DT);
      assert.ok(grounded && Math.abs(position[0] - 3 * DT * (i - 1)) < 1e-3 && Math.abs(position[1] - 0.005 + 2 * DT * i) < 1e-3, `${name}, tick ${i}: ${position}`);
    }
  }
});

test('Extra: a crate that leaves the spawn before the first move does not take a new character along', () => {
  for (const [name, create] of Object.entries(WORLDS)) {
    const world = create();
    world.addBody({ id: 'floor', type: 'static', shape: 'box', halfExtents: [20, 0.5, 20], pos: [0, -0.5, 0] });
    world.addBody({ id: 'crate', type: 'kinematic', shape: 'box', halfExtents: [1, 0.5, 1], pos: [0, 0.5, 0] });
    const ch = createCharacterController(world, { pos: [0, 1.005, 0] });
    world.setBodyPosition('crate', [6, 0.5, 0]);
    for (let i = 0; i < 60; i++) {
      world.step(DT);
      ch.move([0, 0, 0], DT);
    }
    assert.ok(Math.hypot(ch.position[0], ch.position[1] - 0.005) < 1e-3, `${name}: ${ch.position}`);
  }
});

test('Extra: a character that nothing pulls down does not stand on the floor it was put on', () => {
  const steep = { halfExtents: [4, 0.5, 4], pos: [3 + 4 * Math.cos(1), 4 * Math.sin(1) - 0.5, 0], quat: eulerToQuat(0, 0, 1) };
  const cases = [
    ['past the edge of the floor', { halfExtents: [2, 0.5, 2], pos: [0, -0.5, 0] }, null, [2, 0, 0], (x, y) => Math.abs(x - 6) < 0.01 && y < 0.01],
    ['over a cart', { type: 'kinematic', halfExtents: [2, 0.5, 2], pos: [0, -0.5, 0], linVel: [1, 0, 0] }, null, [0, 0, 0], (x) => x === 0],
    ['up a steep ramp', { halfExtents: [20, 0.5, 20], pos: [0, -0.5, 0] }, steep, [2, 0, 0], (x, y) => x > 3.2 && y > 1],
  ];
  for (const [world, create] of Object.entries(WORLDS)) for (const [name, ground, ramp, wish, isRight] of cases) for (const inMove of [false, true]) for (const teleported of [false, true]) {
    const w = create();
    w.addBody({ id: 'ground', type: 'static', shape: 'box', ...ground });
    if (ramp) w.addBody({ id: 'ramp', type: 'static', shape: 'box', ...ramp });
    const ch = createCharacterController(w, { pos: teleported ? [0, 9, 0] : [0, 0, 0], ...(inMove ? {} : { gravity: 0 }) });
    if (teleported) ch.teleport([0, 0, 0]);
    assert.equal(ch.grounded, inMove, 'only a character with gravity stands from the start');
    for (let i = 0; i < 180; i++) {
      w.step(DT);
      assert.equal(ch.move(wish, DT, inMove ? { gravity: 0 } : {}).grounded, false, `${world}, ${name}, gravity 0 in move() ${inMove}, teleported ${teleported}: tick ${i}`);
    }
    assert.ok(isRight(ch.position[0], ch.position[1]), `${world}, ${name}, gravity 0 in move() ${inMove}, teleported ${teleported}: ${ch.position}`);
  }
});

test('Extra: a standing character does not creep down a walkable slope, at any frame rate', () => {
  const mesh = bevelBox(16, 1, 8, 0);
  for (const shape of ['box', { type: 'trimesh', positions: mesh.positions, indices: mesh.indices }]) for (const angle of [0, 0.3, 0.5, 0.75]) for (const hz of [30, 60, 240]) {
    const world = createSpatialWorld();
    world.addBody({ id: 'ramp', type: 'static', shape, ...(shape === 'box' ? { halfExtents: [8, 0.5, 4] } : {}), pos: [0, 0, 0], quat: eulerToQuat(0, 0, angle) });
    const top = (x) => 0.5 / Math.cos(angle) + x * Math.tan(angle);
    const ch = createCharacterController(world, { pos: [0, top(0) + 0.15, 0] });
    for (let i = 0; i < hz; i++) ch.move([0, 0, 0], 1 / hz);
    const label = `${shape.type ?? shape}, ${angle} rad, ${hz} Hz`;
    const from = ch.position;
    for (let i = 0; i < 5 * hz; i++) assert.equal(ch.move([0, 0, 0], 1 / hz).grounded, true, label);
    assert.ok(Math.abs(ch.position[0] - from[0]) < 1e-4, `${label}: crept ${ch.position[0] - from[0]} m in 5 s`);

    // Uphill the surface turns part of the wish away, at every speed the same part. Downhill it does not.
    for (const speed of [0.05, 1, -0.05, -1]) {
      ch.teleport(from);
      for (let i = 0; i < hz; i++) ch.move([speed, 0, 0], 1 / hz);
      const share = (ch.position[0] - from[0]) / speed;
      assert.ok(Math.abs(share - (speed > 0 ? Math.cos(angle) ** 2 : 1)) < 0.03, `${label}: ${share} of the way at ${speed} m/s`);
    }
  }
});

// ------------------------------------------------------------------ D13

test('D13: verifyWalkability judges being stuck by the walking speed, so slow walkers are not called blocked', () => {
  const scene = createScene('studio');
  scene.add('floor', bevelBox(10, 0.2, 10, 0), { id: 'floor', color: '#888888' }, { pos: [0, -0.1, 0] });
  for (const speed of [0.05, 0.052, 0.1, 1]) {
    const res = verifyWalkability(scene, { from: [0, 0.01, 0], to: [0.6, 0, 0], speed });
    assert.equal(res.ok, true, `speed ${speed}: ${JSON.stringify(res.remediations)}`);
    assert.deepEqual(res.blockingObjectIds, []);
  }

  scene.add('wall', bevelBox(0.2, 3, 10, 0), { id: 'wall', color: '#888888' }, { pos: [0.7, 1.5, 0] });
  for (const speed of [0.05, 0.1, 1, 3]) {
    const res = verifyWalkability(scene, { from: [0, 0.01, 0], to: [3, 0, 0], speed });
    assert.equal(res.ok, false);
    assert.deepEqual(res.blockingObjectIds, ['wall'], `speed ${speed}`);
    // 0.25 m to the wall, then two stall windows of 0.75 s at most.
    assert.ok(res.elapsedSeconds < 0.25 / speed + 2, `speed ${speed}: a real wall must still be noticed early, took ${res.elapsedSeconds} s`);
  }
});

test('D13: a slow walker climbs a steep ramp without being called stuck', () => {
  const world = createSpatialWorld();
  world.addBody({ id: 'ramp', type: 'static', shape: 'box', halfExtents: [3, 0.5, 3], pos: [0, 0, 0], quat: eulerToQuat(0, 0, 0.75) });
  const top = (x) => 0.5 / Math.cos(0.75) + x * Math.tan(0.75);
  const res = verifyWalkability(world, { from: [0, top(0) + 0.15, 0], to: [0.7, top(0.7), 0], speed: 0.1, goalTolerance: 0.1 });
  assert.equal(res.ok, true, JSON.stringify(res));
});

test('D13: a walker that only ran out of time names no obstacle', () => {
  const level = (...more) => {
    const scene = createScene('studio');
    for (const [id, size, place] of [['floor', [60, 0.2, 60], { pos: [0, -0.1, 0] }], ...more]) scene.add(id, bevelBox(...size, 0), { id: `m-${id}`, color: '#888888' }, place);
    return scene;
  };
  const ramp = ['ramp', [8, 0.4, 4], { pos: [4, 1.2, 0], rot: [0, 0, 0.52] }];
  for (const [name, scene, opts] of [
    ['an open floor', level(), { to: [2, 0, 0], speed: 0.05 }],
    ['an open floor at the usual speed', level(), { to: [25, 0, 0], maxSeconds: 3 }],
    ['a walkable ramp', level(ramp), { to: [5, 2, 0], speed: 0.06 }],
    ['a step further on', level(['step', [2, 0.2, 4], { pos: [2.6, 0.1, 0] }]), { to: [2.6, 0.2, 0], speed: 0.05, maxSeconds: 15 }],
    ['a wall behind the goal', level(['wall', [0.2, 3, 8], { pos: [2.2, 1.5, 0] }]), { to: [1.8, 0, 0], speed: 0.05, maxSeconds: 20 }],
  ]) {
    const res = verifyWalkability(scene, { from: [0, 0.01, 0], ...opts });
    assert.deepEqual([res.ok, res.blockingObjectIds], [false, []], `${name}: ${res.remediations}`);
    assert.match(res.remediations.join(), /^Path did not reach destination within \d+s/, name);
  }
  const wall = level(['wall', [0.2, 3, 8], { pos: [0.8, 1.5, 0] }]);
  assert.deepEqual(verifyWalkability(wall, { from: [0, 0.01, 0], to: [4, 0, 0], maxSeconds: 0.5 }).blockingObjectIds, ['wall'], 'a wall it touches is named, also before the walker counts as stuck');
});

test('D13: a walker that is blocked when the time runs out still names what blocks it', () => {
  const box = (scene, id, size, pos) => scene.add(id, bevelBox(...size, 0), { id: `m-${id}`, color: '#888888' }, { pos });
  const level = (...parts) => {
    const scene = createScene('studio');
    for (const part of [['floor', [20, 0.2, 20], [0, -0.1, 0]], ...parts]) box(scene, ...part);
    return scene;
  };
  const posts = (gap) => level(['postA', [1, 3, 4], [2, 1.5, 2 + gap / 2]], ['postB', [1, 3, 4], [2, 1.5, -2 - gap / 2]]);
  const wall = level(['wall', [0.2, 3, 8], [1.5, 1.5, 0]]);
  // Every tick from soon after the walker is held up until it counts as stuck. A new stall window starts in some of them.
  for (const [name, scene, speed, from, to, blockers] of [
    ['wedged between two posts', posts(0.6), 1, 87, 140, ['postA', 'postB']],
    ['jittering between two posts that are almost wide enough', posts(0.69), 0.3, 290, 330, ['postA', 'postB']],
    ['at a wall', wall, 1, 72, 130, ['wall']],
  ]) for (let ticks = from; ticks < to; ticks++) {
    const res = verifyWalkability(scene, { from: [0, 0.01, 0], to: [5, 0, 0], speed, maxSeconds: (ticks - 0.01) / 60 });
    assert.deepEqual([res.ok, res.blockingObjectIds], [false, blockers], `${name}, ${ticks} ticks, at ${res.stuckAt}`);
    assert.doesNotMatch(res.remediations.join(), /did not reach destination within/, `${name}: more time would not help`);
  }
});

test('D13: a walker that sways between two leaning posts names them when the time runs out', () => {
  const scene = createScene('studio');
  const add = (id, size, place) => scene.add(id, bevelBox(...size, 0), { id: `m-${id}`, color: '#888888' }, place);
  add('floor', [20, 0.2, 20], { pos: [0, -0.1, 0] });
  add('postA', [1, 3, 4], { pos: [2, 1.5, 2.199], rot: [0.067, 0, 0] });
  add('postB', [1, 3, 4], { pos: [2.1, 1.5, -2.199], rot: [-0.032, 0, 0] });
  for (const maxSeconds of [1, 1.25]) {
    const res = verifyWalkability(scene, { from: [0, 0.01, 0], to: [5, 0, 0], maxSeconds });
    assert.equal(res.ok, false);
    assert.ok(res.blockingObjectIds.length > 0, `after ${maxSeconds} s: ${res.remediations}`);
  }
});
