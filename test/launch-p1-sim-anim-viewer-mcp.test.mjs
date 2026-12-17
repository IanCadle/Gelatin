// Gelatin v1.7.1 Pre-Launch P0 + P1 Hardening regression tests (#19, #20, #21, #22, #24, #25, #33, #105, #111/#161).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

import { createScene, geom, mat4, mountViewer } from '../src/index.mjs';
import { createCharacterController, createPhysicsWorld, createSpatialWorld } from '../src/sim/index.mjs';
import { createAnimationClip, createAnimationMixer, createSkeleton } from '../src/anim/index.mjs';
import { createRetargetMap, retargetClip, retargetPose } from '../src/anim/retarget.mjs';
import { createAnimationStateMachine } from '../src/anim/state-machine.mjs';
import { quatFromAxisAngle } from '../src/anim/math.mjs';
import { createGelatinReact } from '../src/react/index.mjs';
import { applyPatch, createIR, planPatch } from '../src/ir/index.mjs';
import { handleMcpRequest } from '../src/agent/mcp.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';

function closeTo(a, b, eps = 1e-3, msg = '') {
  assert.ok(Math.abs(a - b) <= eps, `${msg} expected ${a} within ${eps} of ${b} (diff=${Math.abs(a - b)})`);
}

function quatAngleDeg(a, b) {
  const la = Math.hypot(a[0], a[1], a[2], a[3]) || 1;
  const lb = Math.hypot(b[0], b[1], b[2], b[3]) || 1;
  const dot = Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]) / (la * lb));
  return (2 * Math.acos(dot) * 180) / Math.PI;
}

async function loadRapierIfAvailable() {
  try {
    const mod = await import('@dimforge/rapier3d-compat');
    const RAPIER = mod.default ?? mod;
    await RAPIER.init();
    return RAPIER;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// #19 — Character controller floating-origin frame consistency (SpatialWorld + Rapier)
// ---------------------------------------------------------------------------
test('#19: SpatialWorld character controller stays grounded at x=5000 with floatingOrigin and survives rebaseOrigin()', () => {
  // Case A: floatingOrigin initialized around [5000, 0, 0]
  const w1 = createSpatialWorld({ floatingOrigin: { initialFocus64: [5000, 0, 0] } });
  w1.addBody({ id: 'ground', type: 'static', shape: 'box', pos: [5000, -0.5, 0], halfExtents: [50, 0.5, 50] });
  const c1 = createCharacterController(w1, { id: 'hero', pos: [5000, 0.02, 0] });
  for (let i = 0; i < 60; i++) c1.move([1, 0, 0], 1 / 60);
  assert.equal(c1.grounded, true, 'character must remain grounded at x=5000 under floatingOrigin');
  closeTo(c1.position[1], 0, 0.02, 'feetY at x=5000');
  assert.ok(c1.position[0] > 5000.8, `character should walk forward at x=5000, got ${c1.position[0]}`);
  w1.dispose();

  // Case B: grounded at origin 0, then rebaseOrigin([2000, 0, 0])
  const w2 = createSpatialWorld({ floatingOrigin: true });
  w2.addBody({ id: 'ground', type: 'static', shape: 'box', pos: [0, -0.5, 0], halfExtents: [50, 0.5, 50] });
  const c2 = createCharacterController(w2, { id: 'hero', pos: [0, 0.02, 0] });
  for (let i = 0; i < 15; i++) c2.move([0, 0, 0], 1 / 60);
  assert.equal(c2.grounded, true);

  const rebased = w2.rebaseOrigin([2000, 0, 0]);
  assert.equal(rebased.shifted, true);
  assert.equal(w2.origin64[0], 2048);

  for (let i = 0; i < 60; i++) c2.move([0.5, 0, 0], 1 / 60);
  assert.equal(c2.grounded, true, 'character must stay grounded after rebaseOrigin([2000, 0, 0])');
  closeTo(c2.position[1], 0, 0.02, 'feetY after rebaseOrigin');
  assert.ok(c2.position[0] > 0.4, `character should keep moving smoothly after rebase, got ${c2.position[0]}`);
  w2.dispose();
});

test('#19: Rapier PhysicsWorld character controller stays grounded at x=5000 with floatingOrigin and survives rebaseOrigin()', async (t) => {
  const RAPIER = await loadRapierIfAvailable();
  if (!RAPIER) { t.skip('@dimforge/rapier3d-compat not installed'); return; }

  // Case A: floatingOrigin initialized at [5000, 0, 0]
  const w1 = createPhysicsWorld({ rapier: RAPIER, floatingOrigin: { initialFocus64: [5000, 0, 0] } });
  w1.addBody({ id: 'ground', type: 'static', shape: 'box', pos: [5000, -0.5, 0], halfExtents: [50, 0.5, 50] });
  w1.step(1 / 60);
  const c1 = createCharacterController(w1, { id: 'hero', pos: [5000, 0.02, 0] });
  for (let i = 0; i < 60; i++) c1.move([1, 0, 0], 1 / 60);
  assert.equal(c1.grounded, true, 'Rapier character must stay grounded at x=5000 under floatingOrigin');
  closeTo(c1.position[1], 0, 0.03, 'Rapier feetY at x=5000');
  w1.dispose();

  // Case B: grounded at origin 0, then rebaseOrigin([2000, 0, 0]) WITHOUT stepping before move()
  const w2 = createPhysicsWorld({ rapier: RAPIER, floatingOrigin: true });
  w2.addBody({ id: 'ground', type: 'static', shape: 'box', pos: [0, -0.5, 0], halfExtents: [50, 0.5, 50] });
  w2.step(1 / 60);
  const c2 = createCharacterController(w2, { id: 'hero', pos: [0, 0.02, 0] });
  for (let i = 0; i < 15; i++) c2.move([0, 0, 0], 1 / 60);
  assert.equal(c2.grounded, true);

  w2.rebaseOrigin([2000, 0, 0]);
  // Call move() immediately after rebaseOrigin (before next world.step()) and over 60 ticks
  for (let i = 0; i < 60; i++) c2.move([0, 0, 0], 1 / 60);
  assert.equal(c2.grounded, true, 'Rapier character must stay grounded across rebaseOrigin() even before step()');
  closeTo(c2.position[1], 0, 0.03, 'Rapier feetY after rebaseOrigin');
  w2.dispose();
});

// ---------------------------------------------------------------------------
// #20 — snapshot() records origin64 so restore() never teleports bodies or triggers
// ---------------------------------------------------------------------------
test('#20: SpatialWorld snapshot/restore preserves world positions across rebaseOrigin() and fresh worlds', () => {
  const w1 = createSpatialWorld({ floatingOrigin: true });
  w1.addBody({ id: 'crate', type: 'kinematic', shape: 'box', pos: [100, 1, 0], halfExtents: [0.5, 0.5, 0.5] });
  w1.addTrigger({ id: 'zone', shape: 'sphere', pos: [100, 1, 0], radius: 2 });
  w1.step(1 / 60);

  const snap0 = JSON.parse(JSON.stringify(w1.snapshot()));
  assert.deepEqual(snap0.origin64, [0, 0, 0]);

  w1.rebaseOrigin([3000, 0, 0]);
  assert.equal(w1.origin64[0], 3072);
  w1.restore(snap0);

  assert.equal(w1.origin64[0], 0, 'origin64 must be restored back to 0');
  const pose0 = w1.getBodyTransform('crate');
  closeTo(pose0.pos[0], 100, 1e-4, 'crate X after rebase -> restore');
  closeTo(pose0.pos[1], 1, 1e-4, 'crate Y after rebase -> restore');

  // Snapshot taken at origin 3072 with body at world [3100, 1, 0]
  w1.rebaseOrigin([3000, 0, 0]);
  w1.setBodyPosition('crate', [3100, 1, 0], null, { teleport: true });
  w1.setTriggerPosition('zone', [3100, 1, 0]);
  const snap3072 = JSON.parse(JSON.stringify(w1.snapshot()));
  assert.deepEqual(snap3072.origin64, [3072, 0, 0]);

  // Restore into a fresh floatingOrigin world
  const wFresh = createSpatialWorld({ floatingOrigin: true });
  wFresh.restore(snap3072);
  assert.equal(wFresh.origin64[0], 3072);
  const poseFresh = wFresh.getBodyTransform('crate');
  closeTo(poseFresh.pos[0], 3100, 1e-4, 'crate X in fresh floatingOrigin world');
  // Verify trigger is also at world [3100, 1, 0] (crate stays inside it on next tick)
  const stepRes = wFresh.step(1 / 60);
  assert.ok(stepRes.events.some((e) => e.triggerId === 'zone' && e.bodyId === 'crate' && (e.type === 'enter' || e.type === 'stay')));

  // Restore into a fresh NON-floatingOrigin world: must shift bodies & triggers to exact world coords [3100, 1, 0]
  const wPlain = createSpatialWorld();
  wPlain.restore(snap3072);
  const posePlain = wPlain.getBodyTransform('crate');
  closeTo(posePlain.pos[0], 3100, 1e-4, 'crate X in fresh non-floatingOrigin world');
  const plainStep = wPlain.step(1 / 60);
  assert.ok(plainStep.events.some((e) => e.triggerId === 'zone' && e.bodyId === 'crate' && (e.type === 'enter' || e.type === 'stay')));

  w1.dispose();
  wFresh.dispose();
  wPlain.dispose();
});

test('#20: Rapier PhysicsWorld snapshot/restore preserves world positions across rebaseOrigin()', async (t) => {
  const RAPIER = await loadRapierIfAvailable();
  if (!RAPIER) { t.skip('@dimforge/rapier3d-compat not installed'); return; }

  const w = createPhysicsWorld({ rapier: RAPIER, floatingOrigin: true });
  w.addBody({ id: 'crate', type: 'static', shape: 'box', pos: [100, 1, 0], halfExtents: [0.5, 0.5, 0.5] });
  w.step(1 / 60);
  const snap = JSON.parse(JSON.stringify(w.snapshot()));
  w.rebaseOrigin([3000, 0, 0]);
  w.restore(snap);
  closeTo(w.getBodyTransform('crate').pos[0], 100, 1e-4, 'Rapier crate X after rebase -> restore');
  assert.equal(w.origin64[0], 0);
  w.dispose();
});

// ---------------------------------------------------------------------------
// #21 — WebGL 2 setEnvironment accepts preset strings ('outdoor', 'studio', 'sunset')
// ---------------------------------------------------------------------------
test('#21: mountViewer with preferredBackend:"webgl2" and environment:"outdoor" succeeds and setEnvironment("studio") works', async () => {
  const scene = createScene('studio');
  scene.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { id: 'm', color: '#3366cc' });

  const viewer = await mountViewer(webgl2Canvas(), scene, {
    preferredBackend: 'webgl2',
    strictBackend: true,
    environment: 'outdoor',
    continuous: false,
    autoFrame: false,
  });
  try {
    assert.equal(viewer.backend, 'webgl2');
    assert.doesNotThrow(() => viewer.setEnvironment('studio'));
    assert.doesNotThrow(() => viewer.setEnvironment('sunset'));
    assert.doesNotThrow(() => viewer.setEnvironment({ preset: 'dusk', hdri: null }));
  } finally {
    viewer.dispose();
  }
});

// ---------------------------------------------------------------------------
// #22 — GelatinCanvas keeps fallback in React-owned sibling so ready never wipes <canvas>
// ---------------------------------------------------------------------------
test('#22: GelatinCanvas renders fallback in a sibling overlay while keeping containerRef empty so ContentReset never wipes <canvas>', async () => {
  const prevDoc = globalThis.document;
  globalThis.document = {};
  try {
    let cursor = 0;
    const states = [];
    const refs = [];
    const effects = [];
    const pending = [];
    const depsChanged = (a, b) => !a || !b || a.length !== b.length || a.some((v, i) => !Object.is(v, b[i]));
    const miniReact = {
      useState(init) {
        const i = cursor++;
        if (!(i in states)) states[i] = typeof init === 'function' ? init() : init;
        return [states[i], (n) => { states[i] = typeof n === 'function' ? n(states[i]) : n; }];
      },
      useRef(init) {
        const i = cursor++;
        if (!(i in refs)) refs[i] = { current: init };
        return refs[i];
      },
      useEffect(fn, deps) {
        const i = cursor++;
        if (!effects[i] || depsChanged(effects[i].deps, deps)) pending.push({ i, fn, deps });
      },
      createElement(type, props, ...children) {
        return { type, props: props ?? {}, children };
      },
    };

    const { GelatinCanvas } = createGelatinReact(miniReact);

    // Simulate real React DOM host nodes where transitioning a node's string child -> null calls node.textContent = '' (wiping DOM children!)
    const canvasNode = { tagName: 'CANVAS' };
    const canvasHostDom = {
      tagName: 'DIV',
      childNodes: [],
      appendChild(n) { this.childNodes.push(n); return n; },
      set textContent(v) { this.childNodes = v ? [{ nodeType: 3, data: String(v) }] : []; },
    };

    let resolveMount;
    const mountPromise = new Promise((r) => { resolveMount = r; });
    const fakeMount = async (el) => {
      el.appendChild(canvasNode);
      return mountPromise;
    };

    const renderOnce = () => {
      cursor = 0;
      const tree = GelatinCanvas({
        id: 'stage',
        scene: { objects: [] },
        fallback: 'Loading 3D…',
        mount: fakeMount,
      });
      // Attach dedicated canvas host ref on first render
      const hostVNode = tree.children[0];
      assert.equal(hostVNode.type, 'div');
      assert.ok(hostVNode.props.ref, 'dedicated inner host div must carry containerRef');
      assert.equal(hostVNode.children.length, 0, 'containerRef div must NEVER hold React children (prevents React ContentReset)');
      if (!hostVNode.props.ref.current) hostVNode.props.ref.current = canvasHostDom;
      while (pending.length) {
        const { i, fn, deps } = pending.shift();
        effects[i]?.cleanup?.();
        const cleanup = fn();
        effects[i] = { deps, cleanup: typeof cleanup === 'function' ? cleanup : null };
      }
      return tree;
    };

    // Initial render: fallback visible in sibling element, canvas appended to dedicated inner host
    const tree1 = renderOnce();
    assert.equal(tree1.type, 'div');
    assert.equal(tree1.props.id, 'stage');
    const fallbackVNode = tree1.children[1];
    assert.ok(fallbackVNode && fallbackVNode.type === 'div', 'fallback must render in a React-owned sibling element');
    assert.equal(fallbackVNode.props['data-gelatin-fallback'], '');
    assert.deepEqual(fallbackVNode.children, ['Loading 3D…']);
    assert.equal(canvasHostDom.childNodes.length, 1);
    assert.equal(canvasHostDom.childNodes[0], canvasNode);

    // Viewer resolves -> ready becomes true -> re-render clears sibling fallback ONLY
    resolveMount({ backend: 'webgpu', dispose() {}, setScene() {}, setEnvironment() {}, setAOVMode() {} });
    await new Promise((r) => setTimeout(r, 15));

    const tree2 = renderOnce();
    assert.equal(tree2.children[0].children.length, 0, 'canvas host still has zero React children (no ContentReset)');
    assert.equal(tree2.children[1], null, 'fallback sibling clears once ready');
    assert.equal(canvasHostDom.childNodes.length, 1, 'mounted <canvas> must remain attached when fallback clears');
    assert.equal(canvasHostDom.childNodes[0], canvasNode);

    for (const e of effects) e?.cleanup?.();
  } finally {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
  }
});

// ---------------------------------------------------------------------------
// #24 — retargetPose / retargetClip with Mixamo-style parentWorldMatrix = Rx(+90°) * 0.01
// ---------------------------------------------------------------------------
function makeMixamoArmatureMatrix() {
  // Rx(+90°) * scale(0.01): maps local +Y -> +0.01 Z, local +Z -> -0.01 Y (so local [0, 0, -100] -> world [0, 1, 0])
  const m = new Float32Array(16);
  const qRx90 = quatFromAxisAngle([1, 0, 0], Math.PI / 2, [0, 0, 0, 1]);
  mat4.compose([0, 0, 0], qRx90, [0.01, 0.01, 0.01], m);
  return m;
}

function makeHumanoidRig({ mixamoParent = false } = {}) {
  const qRxNeg90 = quatFromAxisAngle([1, 0, 0], -Math.PI / 2, [0, 0, 0, 1]);
  const s = mixamoParent ? 100 : 1; // cm under 0.01 parent, metres otherwise
  // In Mixamo Armature local space, world +Y is local -Z, and Rx(-90°) undoes parent Rx(+90°) so Hips world rotation is identity!
  const hipsJoint = mixamoParent
    ? { name: 'mixamorig:Hips', parent: -1, pos: [0, 0, -1 * s], rot: qRxNeg90, scale: [1, 1, 1], parentWorldMatrix: makeMixamoArmatureMatrix() }
    : { name: 'Hips', parent: -1, pos: [0, 1, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] };

  // Child joints inherit Hips world orientation (which is identity in both rigs!), scaled by 100 under Mixamo parent
  const prefix = mixamoParent ? 'mixamorig:' : '';
  return createSkeleton([
    hipsJoint,
    { name: `${prefix}Spine`, parent: 0, pos: [0, 0.2 * s, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    { name: `${prefix}LeftUpLeg`, parent: 0, pos: [-0.1 * s, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    { name: `${prefix}LeftLeg`, parent: 2, pos: [0, -0.5 * s, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    { name: `${prefix}LeftFoot`, parent: 3, pos: [0, -0.5 * s, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    { name: `${prefix}LeftArm`, parent: 1, pos: [-0.2 * s, 0.3 * s, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    { name: `${prefix}LeftForeArm`, parent: 5, pos: [-0.3 * s, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
    { name: `${prefix}LeftHand`, parent: 6, pos: [-0.25 * s, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] },
  ]);
}

test('#24: retargetPose & retargetClip preserve 0° error and 0 drift for Mixamo parentWorldMatrix = Rx(90)*0.01 on BOTH rigs and on SOURCE ONLY', () => {
  // Case A: Both rigs have Mixamo parentWorldMatrix = Rx(+90°) * 0.01
  const srcBoth = makeHumanoidRig({ mixamoParent: true });
  const dstBoth = makeHumanoidRig({ mixamoParent: true });
  const mapBoth = createRetargetMap(srcBoth, dstBoth);
  closeTo(mapBoth.hipScale, 1.0, 1e-4, 'identical Mixamo rigs hipScale');

  const expectedBindRot = [...dstBoth.bindRot.subarray(0, 4)];
  const expectedBindPos = [...dstBoth.bindPos.subarray(0, 3)];
  retargetPose(srcBoth, dstBoth, mapBoth);
  assert.ok(quatAngleDeg(dstBoth.localRot.subarray(0, 4), expectedBindRot) < 1e-3, 'both-Mixamo bind retarget must have ~0° hips rotation error');
  for (let k = 0; k < 3; k++) {
    closeTo(dstBoth.localPos[k], expectedBindPos[k], 1e-3, `both-Mixamo bind hips localPos[${k}]`);
  }

  // Case B: Source ONLY has Mixamo parentWorldMatrix = Rx(+90°) * 0.01, destination is standard Y-up metres rig
  const srcOnly = makeHumanoidRig({ mixamoParent: true });
  const dstPlain = makeHumanoidRig({ mixamoParent: false });
  const mapSrcOnly = createRetargetMap(srcOnly, dstPlain);
  closeTo(mapSrcOnly.hipScale, 1.0, 1e-3, 'Mixamo->VRM hipScale should be 1.0 (not 0.01!)');

  retargetPose(srcOnly, dstPlain, mapSrcOnly);
  assert.ok(quatAngleDeg(dstPlain.localRot.subarray(0, 4), [0, 0, 0, 1]) < 1e-3, 'Mixamo->VRM bind hips localRot must be identity');
  closeTo(dstPlain.localPos[0], 0, 1e-3, 'Mixamo->VRM bind hips X');
  closeTo(dstPlain.localPos[1], 1.0, 1e-3, 'Mixamo->VRM bind hips Y');
  closeTo(dstPlain.localPos[2], 0, 1e-3, 'Mixamo->VRM bind hips Z');

  // Animate source Hips: +0.25 m jump in world Y (= -25 cm along Mixamo local Z) and +45° world Y yaw
  // Since parent is Rx(+90°) and bind localRot is Rx(-90°), world Ry(+45°) = Rx(+90°) * (Rx(-90°) * Ry(+45°)) -> localRot = Rx(-90°) * Ry(+45°)!
  const qYaw45 = quatFromAxisAngle([0, 1, 0], Math.PI / 4, [0, 0, 0, 1]);
  const qRxNeg90 = quatFromAxisAngle([1, 0, 0], -Math.PI / 2, [0, 0, 0, 1]);
  const qSrcAnim = [
    qRxNeg90[3] * qYaw45[0] + qRxNeg90[0] * qYaw45[3] + qRxNeg90[1] * qYaw45[2] - qRxNeg90[2] * qYaw45[1],
    qRxNeg90[3] * qYaw45[1] - qRxNeg90[0] * qYaw45[2] + qRxNeg90[1] * qYaw45[3] + qRxNeg90[2] * qYaw45[0],
    qRxNeg90[3] * qYaw45[2] + qRxNeg90[0] * qYaw45[1] - qRxNeg90[1] * qYaw45[0] + qRxNeg90[2] * qYaw45[3],
    qRxNeg90[3] * qYaw45[3] - qRxNeg90[0] * qYaw45[0] - qRxNeg90[1] * qYaw45[1] - qRxNeg90[2] * qYaw45[2],
  ];
  const srcClip = createAnimationClip('jumpTurn', [
    {
      target: 'mixamorig:Hips',
      path: 'translation',
      times: [0, 1],
      values: [0, 0, -100, 0, 0, -125], // 1.0 m -> 1.25 m world Y
    },
    {
      target: 'mixamorig:Hips',
      path: 'rotation',
      times: [0, 1],
      values: [...qRxNeg90, ...qSrcAnim],
    },
  ]);

  const baked = retargetClip(srcClip, mapSrcOnly);
  const tTrack = baked.tracks.find((tr) => tr.target === 'Hips' && tr.path === 'translation');
  const rTrack = baked.tracks.find((tr) => tr.target === 'Hips' && tr.path === 'rotation');
  assert.ok(tTrack && rTrack, 'retargetClip must emit Hips translation & rotation tracks');
  // Frame 0: bind
  closeTo(tTrack.values[1], 1.0, 1e-3, 'baked frame 0 Hips Y');
  assert.ok(quatAngleDeg(rTrack.values.subarray(0, 4), [0, 0, 0, 1]) < 1e-2, 'baked frame 0 Hips rot');
  // Frame 1: +0.25 m world Y jump & +45° world Y yaw
  closeTo(tTrack.values[4], 1.25, 1e-3, 'baked frame 1 Hips Y');
  assert.ok(quatAngleDeg(rTrack.values.subarray(4, 8), qYaw45) < 0.05, 'baked frame 1 Hips yaw should be +45°');
});

// ---------------------------------------------------------------------------
// #25 — State machine triggers never alias in pairs and support >31 triggers
// ---------------------------------------------------------------------------
test('#25: state machine triggers do not alias in pairs (0/1, 2/3) and support >31 triggers independently', () => {
  const skel = createSkeleton([{ name: 'root', parent: -1, pos: [0, 0, 0], rot: [0, 0, 0, 1] }]);
  const mixer = createAnimationMixer(skel);
  const mkClip = (name) => createAnimationClip(name, [{ target: 'root', path: 'translation', times: [0, 1], values: [0, 0, 0, 0, 1, 0] }]);
  mixer.addClip(mkClip('idle'));
  mixer.addClip(mkClip('attack'));
  mixer.addClip(mkClip('jump'));

  // Exact repro: paired triggers 0 ('jump') and 1 ('attack') fired in the same frame
  const sm = createAnimationStateMachine(mixer, {
    params: { jump: 'trigger', attack: 'trigger' },
    initial: 'idle',
    states: { idle: { clip: 'idle' }, attack: { clip: 'attack' }, jump: { clip: 'jump' } },
    transitions: [
      { from: 'idle', to: 'attack', duration: 0, when: (p) => p.attack },
      { from: 'attack', to: 'jump', duration: 0, when: (p) => p.jump },
    ],
  });
  sm.trigger('jump');
  sm.trigger('attack');
  sm.update(0.016);
  assert.equal(sm.getState(), 'attack', 'first update transitions idle -> attack');
  assert.equal(sm.getParam('attack'), false, 'attack trigger was consumed');
  assert.equal(sm.getParam('jump'), true, 'unread jump trigger MUST NOT be consumed by paired attack trigger');
  sm.update(0.016);
  assert.equal(sm.getState(), 'jump', 'second update transitions attack -> jump using preserved jump trigger');
  assert.equal(sm.getParam('jump'), false, 'jump trigger is now consumed');

  // 40 triggers (>31): firing t0 and t32 together must NOT alias or wrap
  const manyParams = {};
  for (let i = 0; i < 40; i++) manyParams[`t${i}`] = 'trigger';
  const sm40 = createAnimationStateMachine(mixer, {
    params: manyParams,
    initial: 'idle',
    states: { idle: { clip: 'idle' }, attack: { clip: 'attack' }, jump: { clip: 'jump' } },
    transitions: [
      { from: 'idle', to: 'attack', duration: 0, when: (p) => p.t32 },
      { from: 'attack', to: 'jump', duration: 0, when: (p) => p.t0 && p.t39 },
    ],
  });
  sm40.trigger('t0');
  sm40.trigger('t32');
  sm40.trigger('t39');
  sm40.update(0.016);
  assert.equal(sm40.getState(), 'attack');
  assert.equal(sm40.getParam('t32'), false);
  assert.equal(sm40.getParam('t0'), true, 't0 must not alias with t32');
  assert.equal(sm40.getParam('t39'), true, 't39 must remain set');
  sm40.update(0.016);
  assert.equal(sm40.getState(), 'jump');
  assert.equal(sm40.getParam('t0'), false);
  assert.equal(sm40.getParam('t39'), false);
});

// ---------------------------------------------------------------------------
// #33 — gelatin_step_sim enforces maxItems and refuseWork O(bodies x triggers x ticks)
// ---------------------------------------------------------------------------
test('#33: gelatin_step_sim refuses oversized bodies/triggers via maxItems and quadratic work via refuseWork', async () => {
  const baseScene = createScene('studio');
  baseScene.add('floor', geom.bevelBox(10, 0.2, 10, 0.02, 1), { id: 'f', color: '#888888' });

  const makeBodies = (n) => Array.from({ length: n }, (_, i) => ({
    id: `b${i}`, type: 'kinematic', shape: 'sphere', pos: [0, 1, 0], radius: 0.5,
  }));
  const makeTriggers = (n) => Array.from({ length: n }, (_, i) => ({
    id: `t${i}`, shape: 'sphere', pos: [0, 1, 0], radius: 1.0,
  }));

  // Case A: 2000 bodies x 2000 triggers (exceeds schema maxItems) -> rejected immediately
  const t0 = performance.now();
  const resSchema = await handleMcpRequest({
    jsonrpc: '2.0',
    id: 1,
    method: 'tools/call',
    params: {
      name: 'gelatin_step_sim',
      arguments: { scene: baseScene, steps: 1800, bodies: makeBodies(2000), triggers: makeTriggers(2000) },
    },
  });
  const dtA = performance.now() - t0;
  assert.equal(resSchema.result?.isError, true, `2000 bodies x 2000 triggers must fail schema maxItems: ${JSON.stringify(resSchema)}`);
  assert.equal(resSchema.result?._meta?.sandboxCode, 'INVALID_PARAMS', `2000 bodies x 2000 triggers must fail schema maxItems: ${JSON.stringify(resSchema)}`);
  assert.match(resSchema.result.structuredContent.error, /at most/i);
  assert.ok(dtA < 1000, `schema refusal must be fast, took ${dtA.toFixed(1)} ms`);

  // Case B: 250 bodies x 250 triggers x 1800 ticks (under maxItems: 512, but 112.5M pair-ticks!) -> refused by refuseWork BEFORE building world
  const t1 = performance.now();
  const resWork = await handleMcpRequest({
    jsonrpc: '2.0',
    id: 2,
    method: 'tools/call',
    params: {
      name: 'gelatin_step_sim',
      arguments: { scene: baseScene, steps: 1800, bodies: makeBodies(250), triggers: makeTriggers(250) },
    },
  });
  const dtB = performance.now() - t1;
  assert.equal(resWork.result?.isError, true, `250 x 250 x 1800 quadratic sim must be refused by refuseWork: ${JSON.stringify(resWork)}`);
  assert.equal(resWork.result?._meta?.sandboxCode, 'WORK_LIMIT_EXCEEDED', `250 x 250 x 1800 quadratic sim must be refused by refuseWork: ${JSON.stringify(resWork)}`);
  assert.match(resWork.result.structuredContent.error, /would take about/i);
  assert.ok(dtB < 1000, `refuseWork must reject before building world, took ${dtB.toFixed(1)} ms`);

  // Case C: small valid sim still succeeds
  const resOk = await handleMcpRequest({
    jsonrpc: '2.0',
    id: 3,
    method: 'tools/call',
    params: {
      name: 'gelatin_step_sim',
      arguments: { scene: baseScene, steps: 5, bodies: makeBodies(2), triggers: makeTriggers(1) },
    },
  });
  assert.equal(resOk.error, undefined);
  assert.notEqual(resOk.result?.isError, true);
  assert.equal(resOk.result.structuredContent.status, 'ok');
  assert.equal(resOk.result.structuredContent.ticks, 5);
});

// ---------------------------------------------------------------------------
// #105 — Windows case-sensitive NTFS MCP write sandbox blocks sibling ../root escape
// ---------------------------------------------------------------------------
test('#105: MCP PNG write sandbox blocks ../root escape on case-sensitive NTFS directories', async (t) => {
  const parent = await fs.mkdtemp(path.join(os.tmpdir(), 'gelatin-cs-sandbox-'));
  try {
    if (process.platform === 'win32') {
      try {
        execFileSync('fsutil', ['file', 'setCaseSensitiveInfo', parent, 'enable'], { stdio: 'pipe' });
      } catch {
        t.skip('fsutil setCaseSensitiveInfo unavailable on this host');
        return;
      }
    }
    const upperRoot = path.join(parent, 'Root');
    const lowerSibling = path.join(parent, 'root');
    await fs.mkdir(upperRoot);
    await fs.mkdir(lowerSibling);

    const scene = createScene('studio');
    scene.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { id: 'm', color: '#cc5533' });

    // Relative escape to case-differing sibling `../root/escaped.png` MUST be blocked
    const relEscape = await handleMcpRequest({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: {
        name: 'gelatin_render_still',
        arguments: { scene, width: 32, height: 32, outPath: '../root/escaped.png' },
      },
    }, { root: upperRoot });
    assert.equal(relEscape.result?.isError, true, `../root/escaped.png must be rejected: ${JSON.stringify(relEscape)}`);
    assert.equal(relEscape.result?._meta?.sandboxCode, 'PATH_OUTSIDE_SANDBOX', `../root/escaped.png must be rejected: ${JSON.stringify(relEscape)}`);
    await assert.rejects(() => fs.access(path.join(lowerSibling, 'escaped.png')));

    // Absolute escape to case-differing sibling `<parent>/root/escaped2.png` MUST be blocked
    const absEscape = await handleMcpRequest({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: {
        name: 'gelatin_render_still',
        arguments: { scene, width: 32, height: 32, outPath: path.join(lowerSibling, 'escaped2.png') },
      },
    }, { root: upperRoot });
    assert.equal(absEscape.result?.isError, true, `absolute sibling path must be rejected: ${JSON.stringify(absEscape)}`);
    assert.equal(absEscape.result?._meta?.sandboxCode, 'PATH_OUTSIDE_SANDBOX', `absolute sibling path must be rejected: ${JSON.stringify(absEscape)}`);
    await assert.rejects(() => fs.access(path.join(lowerSibling, 'escaped2.png')));

    // Valid write inside `Root` still succeeds
    const okWrite = await handleMcpRequest({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/call',
      params: {
        name: 'gelatin_render_still',
        arguments: { scene, width: 32, height: 32, outPath: 'inside.png' },
      },
    }, { root: upperRoot });
    assert.equal(okWrite.error, undefined);
    assert.notEqual(okWrite.result?.isError, true);
    await fs.access(path.join(upperRoot, 'inside.png'));
  } finally {
    await fs.rm(parent, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// #111 / #161 — IR patches reject __proto__ / constructor / prototype IDs & keys
// ---------------------------------------------------------------------------
test('#111/#161: IR planPatch/applyPatch reject __proto__, constructor, and prototype in ids, pinIds, params, and materials', async () => {
  const ir = createIR({
    base: {
      a: { generator: 'bevelBox', params: { size: [1, 1, 1] }, pos: [0, 0.5, 0] },
    },
  });

  // Value-based prototype keys in add_base & set_pin
  for (const badId of ['__proto__', 'constructor', 'prototype']) {
    assert.throws(
      () => applyPatch(ir, { op: 'add_base', target: badId, node: { generator: 'bevelBox', params: { size: [1, 1, 1] } } }),
      TypeError,
      `add_base target="${badId}" must throw TypeError`,
    );
    assert.throws(
      () => planPatch(ir, { op: 'add_base', node: { id: badId, generator: 'bevelBox', params: { size: [1, 1, 1] } } }),
      TypeError,
      `add_base node.id="${badId}" must throw TypeError`,
    );
    assert.throws(
      () => applyPatch(ir, { op: 'set_pin', pinId: badId, target: 'a', lock: 'world' }),
      TypeError,
      `set_pin pinId="${badId}" must throw TypeError`,
    );
  }

  // Own __proto__ / constructor / prototype keys inside params & material (as produced by JSON.parse)
  assert.throws(
    () => applyPatch(ir, { op: 'set_param', target: 'a', params: JSON.parse('{"__proto__":{"size":[9,9,9]}}') }),
    TypeError,
    'set_param params.__proto__ must throw TypeError instead of silently succeeding',
  );
  assert.throws(
    () => applyPatch(ir, { op: 'set_param', target: 'a', params: JSON.parse('{"constructor":{"x":1}}') }),
    TypeError,
    'set_param params.constructor must throw TypeError',
  );
  assert.throws(
    () => applyPatch(ir, { op: 'set_material', target: 'a', material: JSON.parse('{"__proto__":{"color":"#ff0000"}}') }),
    TypeError,
    'set_material material.__proto__ must throw TypeError',
  );
  assert.throws(
    () => applyPatch(ir, {
      op: 'add_base',
      target: 'b',
      node: { generator: 'bevelBox', params: JSON.parse('{"__proto__":{"size":[2,2,2]}}') },
    }),
    TypeError,
    'add_base node.params.__proto__ must throw TypeError',
  );

  // Also verify via MCP gelatin_apply_patch (JSON payload where "__proto__" is a string value)
  const mcpAdd = await handleMcpRequest({
    jsonrpc: '2.0',
    id: 1,
    method: 'tools/call',
    params: {
      name: 'gelatin_apply_patch',
      arguments: {
        ir,
        patch: { op: 'add_base', target: '__proto__', node: { generator: 'bevelBox', params: { size: [1, 1, 1] } } },
      },
    },
  });
  assert.equal(mcpAdd.result?.isError, true, 'MCP gelatin_apply_patch with target="__proto__" must return error');

  const mcpPin = await handleMcpRequest({
    jsonrpc: '2.0',
    id: 2,
    method: 'tools/call',
    params: {
      name: 'gelatin_apply_patch',
      arguments: {
        ir,
        patch: { op: 'set_pin', pinId: '__proto__', target: 'a', lock: 'world' },
      },
    },
  });
  assert.equal(mcpPin.result?.isError, true, 'MCP gelatin_apply_patch with pinId="__proto__" must return error');
});
