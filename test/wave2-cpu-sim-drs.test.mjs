// Wave 2 Lane 2B — Real Behavioral Tests for:
//  1. True Idle rAF Halt & Wake Triggers (`src/viewer/index.mjs`)
//  2. Fixed updateDrs() (GPU/draw duration, 30 Hz Low Power Lock, Viewport Sub-Rect setDrsScale) (`src/viewer/index.mjs`)
//  3. Zero-Alloc Cached & Scratch getCameraState() with Snapshot Immutability (`src/viewer/camera.mjs`)
//  4. Zero-Alloc Typed-Array syncToScene() Slabs, 10,000 km PhysicsSector64 Rebasing & raycastBatch (`src/sim/*`)
//  5. Animation Frustum/Distance Update-Rate LOD & Sleeping Skip (`src/anim/index.mjs`)
//  6. Predictive WorldStreamer (Frustum Priority & Velocity Look-Ahead Preload) (`src/world/streamer.mjs`)
//  7. Particle Bounding-Sphere Frustum Culling (`src/fx/index.mjs`)

import test from 'node:test';
import assert from 'node:assert/strict';
import RAPIER from '@dimforge/rapier3d-compat';
import { openPage, stage } from './helpers/page.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { createScene, geom, mountViewer, OrbitCameraController } from '../src/index.mjs';
import { createSpatialWorld, createPhysicsWorld } from '../src/sim/index.mjs';
import { createSkeleton, createAnimationClip, createAnimationMixer } from '../src/anim/index.mjs';
import { WorldStreamer } from '../src/world/streamer.mjs';
import { createParticleSystem } from '../src/fx/index.mjs';
import { extractReversedZFrustumPlanes } from '../src/gpu/frustum.mjs';

await RAPIER.init();

function installMockRaf(t) {
  const origRaf = globalThis.requestAnimationFrame;
  const origCancel = globalThis.cancelAnimationFrame;
  let nextId = 1;
  const pending = new Map();
  let totalScheduled = 0;

  globalThis.requestAnimationFrame = (fn) => {
    const id = nextId++;
    pending.set(id, fn);
    totalScheduled++;
    return id;
  };
  globalThis.cancelAnimationFrame = (id) => {
    pending.delete(id);
  };
  t.after(() => {
    if (origRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = origRaf;
    if (origCancel === undefined) delete globalThis.cancelAnimationFrame;
    else globalThis.cancelAnimationFrame = origCancel;
  });

  return {
    get pendingCount() { return pending.size; },
    get totalScheduled() { return totalScheduled; },
    flushOne(nowMs) {
      const first = pending.entries().next();
      if (first.done) return false;
      const [id, fn] = first.value;
      pending.delete(id);
      fn(nowMs);
      return true;
    },
    flushAll(startMs = 16, stepMs = 16, max = 64) {
      let ran = 0;
      while (pending.size > 0 && ran < max) {
        this.flushOne(startMs + ran * stepMs);
        ran++;
      }
      return ran;
    },
  };
}

// ============================================================================
// 1. True Idle rAF Halt & Wake Triggers (`src/viewer/index.mjs`)
// ============================================================================

test('viewer: continuous:false halts rAF at 0 callbacks/sec when idle and wakes cleanly on mutations', async (t) => {
  openPage();
  const docListeners = new Map();
  document.addEventListener = (type, fn) => {
    if (!docListeners.has(type)) docListeners.set(type, new Set());
    docListeners.get(type).add(fn);
  };
  document.removeEventListener = (type, fn) => { docListeners.get(type)?.delete(fn); };
  document.dispatchEvent = (ev) => { for (const fn of [...(docListeners.get(ev.type) ?? [])]) fn(ev); };
  const raf = installMockRaf(t);
  const scene = createScene();
  scene.add('box', geom.bevelBox(1, 1, 1), { id: 'm', color: '#4488cc' });
  scene.addLight({ pos: [2, 4, 3], intensity: 2 });

  // Use WebGL 2 so `continuous: false` exercises the full non-software rAF loop; also verify `timestampQueries` forwards cleanly.
  const warnings = [];
  t.mock.method(console, 'warn', (...a) => warnings.push(a.join(' ')));
  const viewer = await mountViewer(webgl2Canvas(), scene, {
    preferredBackend: 'webgl2',
    strictBackend: true,
    continuous: false,
    interactive: false,
    reducedMotion: true,
    timestampQueries: true,
  });
  t.after(() => viewer.dispose());
  assert.equal(warnings.some((w) => w.includes('timestampQueries')), false, 'mountViewer must accept timestampQueries without warning');
  assert.equal(viewer.renderer.opts?.timestampQueries, true, 'mountViewer must forward timestampQueries to renderer options');

  // Initial mount draws synchronously and halts with 0 idle rAF scheduled.
  assert.equal(raf.pendingCount, 0, 'idle viewer must have 0 pending rAF callbacks after mount');
  assert.equal(raf.totalScheduled, 0, 'idle viewer must not schedule rAF when clean');

  const expectWakeAndHalt = (label, trigger) => {
    const beforeTotal = raf.totalScheduled;
    trigger();
    assert.equal(raf.pendingCount, 1, `${label} must schedule a wake rAF`);
    assert.equal(raf.totalScheduled, beforeTotal + 1);
    const ran = raf.flushAll(100, 16, 16);
    assert.equal(ran, 1, `${label} must render 1 frame and immediately halt`);
    assert.equal(raf.pendingCount, 0, `${label} must return to 0 idle rAF after rendering`);
  };

  expectWakeAndHalt('setCamera', () => viewer.setCamera({ yaw: 0.7, pitch: 0.25 }, { immediate: true }));
  expectWakeAndHalt('setEnvironment', () => viewer.setEnvironment({ exposure: 1.25 }));
  expectWakeAndHalt('setAOVMode', () => viewer.setAOVMode('normal'));
  expectWakeAndHalt('updateTransform', () => viewer.updateTransform('box', { pos: [0.5, 0, 0] }));
  expectWakeAndHalt('visibilitychange', () => {
    document.hidden = true;
    document.dispatchEvent(new Event('visibilitychange'));
    assert.equal(raf.pendingCount, 0, 'hiding tab must not schedule rAF');
    document.hidden = false;
    document.dispatchEvent(new Event('visibilitychange'));
  });
});

// ============================================================================
// 2. Fixed updateDrs() Signal, 30 Hz Low Power Protection & Viewport Sub-Rect DRS
// ============================================================================

test('viewer DRS: ignores 30 Hz Low Power vsync gaps, uses setDrsScale() with 0 resize() calls, and falls back on WebGL 2', async (t) => {
  openPage();
  t.mock.method(console, 'warn', () => {});
  const scene = createScene();
  scene.add('box', geom.bevelBox(1, 1, 1), { id: 'm' });
  scene.addLight({ pos: [0, 3, 2] });

  const origNow = performance.now.bind(performance);
  let fakeClock = 1000;
  let drawDuration = 2.0;
  let gapDuration = 33.33;
  performance.now = () => fakeClock;
  t.after(() => { performance.now = origNow; });

  const viewer = await mountViewer(webgl2Canvas(), scene, {
    preferredBackend: 'webgl2',
    strictBackend: true,
    continuous: false,
    drs: true,
    targetFrameMs: 16.7,
    interactive: false,
  });
  t.after(() => viewer.dispose());

  // Advance fakeClock by `drawDuration` inside renderer.render() and by `gapDuration` between frames.
  const origRender = viewer.renderer.render.bind(viewer.renderer);
  viewer.renderer.render = (...args) => {
    const out = origRender(...args);
    fakeClock += drawDuration;
    return out;
  };
  const stepFrame = async () => {
    fakeClock += gapDuration;
    await viewer.advance(0, { waitGpu: false });
  };

  // 2a. Simulate 30 Hz Battery Saver / Low Power Mode: 33.33 ms gaps but fast 2.0 ms draw time.
  // Old wall-clock DRS (start - lastFrameEnd) would falsely drop scale to 0.5x!
  drawDuration = 2.0;
  gapDuration = 33.33;
  for (let i = 0; i < 40; i++) await stepFrame();
  assert.equal(viewer.getDrsScale(), 1.0, '30 Hz Low Power vsync lock with fast 2 ms draws must keep DRS at 1.0x');

  // 2b. Simulate GPU-bound frame with viewport sub-rect `setDrsScale` (Lane 2A interface).
  const drsScales = [];
  let resizeCalls = 0;
  const origResize = viewer.renderer.resize.bind(viewer.renderer);
  viewer.renderer.resize = (...args) => { resizeCalls++; return origResize(...args); };
  viewer.renderer.setDrsScale = (scale) => { drsScales.push(scale); };
  const origTel = viewer.renderer.getTelemetry.bind(viewer.renderer);
  let simGpuMs = 26.0;
  viewer.renderer.getTelemetry = () => ({ ...origTel(), gpuFrameMs: simGpuMs });

  drawDuration = 3.0;
  gapDuration = 16.67;
  for (let i = 0; i < 45; i++) await stepFrame();
  assert.ok(viewer.getDrsScale() < 1.0, `expected DRS to scale down under 26 ms GPU load, got ${viewer.getDrsScale()}`);
  assert.ok(drsScales.length >= 2, `expected setDrsScale() to be called, got ${drsScales.length} calls`);
  assert.equal(resizeCalls, 0, 'viewport sub-rect DRS must issue 0 renderer.resize() reallocations');

  // Recovery when GPU load drops back to 4 ms.
  const lowScale = viewer.getDrsScale();
  simGpuMs = 4.0;
  for (let i = 0; i < 60; i++) await stepFrame();
  assert.ok(viewer.getDrsScale() > lowScale, `expected DRS to recover above ${lowScale}, got ${viewer.getDrsScale()}`);
  assert.equal(resizeCalls, 0, 'DRS recovery via setDrsScale() must also issue 0 resize() calls');

  // 2c. Remove setDrsScale (WebGL 2 fallback): heavy CPU drawMs must still scale down via resize().
  delete viewer.renderer.setDrsScale;
  viewer.renderer.getTelemetry = origTel;
  viewer.setDrsEnabled(false);
  assert.equal(viewer.getDrsScale(), 1.0);
  resizeCalls = 0;
  viewer.setDrsEnabled(true);
  drawDuration = 26.0;
  for (let i = 0; i < 40; i++) await stepFrame();
  assert.ok(viewer.getDrsScale() < 1.0, 'WebGL 2 fallback DRS must scale down when drawMs > targetFrameMs');
  assert.ok(resizeCalls >= 1, 'WebGL 2 fallback DRS must resize the canvas backing store');
});

// ============================================================================
// 3. Zero-Alloc Cached & Scratch getCameraState() (`src/viewer/camera.mjs`)
// ============================================================================

test('camera: getCameraState() caches clean state (0 alloc), keeps saved snapshots immutable, and supports zero-alloc reuse while moving', () => {
  const cam = new OrbitCameraController({ eye: [0, 3, 8], target: [0, 0, 0], reducedMotion: true });

  // Clean cache hit: exact same object & typed arrays across 500 calls.
  const saved = cam.getCameraState(16 / 9);
  const savedYaw = saved.yaw;
  const savedView0 = saved.view[0];
  const savedVp0 = saved.viewProjReversedZ[0];
  for (let i = 0; i < 500; i++) {
    const again = cam.getCameraState(16 / 9);
    assert.equal(again, saved);
    assert.equal(again.view, saved.view);
    assert.equal(again.viewProjReversedZ, saved.viewProjReversedZ);
  }

  // Moving camera with reuse=true: exact same scratch object & Float32Arrays across 200 moving frames.
  cam.orbit(0.05, 0.01);
  const reuse0 = cam.getCameraState(16 / 9, true);
  assert.notEqual(reuse0, saved, 'reuse scratch must never alias an immutable saved snapshot');
  for (let i = 0; i < 200; i++) {
    cam.orbit(0.01, 0.002);
    const prevVp0 = reuse0.viewProjReversedZ[0];
    const r = cam.getCameraState(16 / 9, true);
    assert.equal(r, reuse0, 'reuse=true must return identical scratch object while moving');
    assert.equal(r.view, reuse0.view, 'reuse=true must reuse view Float32Array');
    assert.equal(r.viewProjReversedZ, reuse0.viewProjReversedZ, 'reuse=true must reuse viewProjReversedZ Float32Array');
    assert.notEqual(r.viewProjReversedZ[0], prevVp0, 'reused matrices must actually update when camera moves');
  }

  // Original saved snapshot must be 100% untouched!
  assert.equal(saved.yaw, savedYaw);
  assert.equal(saved.view[0], savedView0);
  assert.equal(saved.viewProjReversedZ[0], savedVp0);

  // Calling getCameraState() without reuse returns a fresh immutable snapshot that never aliases reuse0.
  const snapAfter = cam.getCameraState(16 / 9);
  assert.notEqual(snapAfter, reuse0);
  assert.notEqual(snapAfter, saved);
  assert.equal(cam.getCameraState(16 / 9), snapAfter, 'subsequent clean call hits immutable cache');
});

// ============================================================================
// 4. Zero-Alloc syncToScene() Slabs, 10,000 km PhysicsSector64 & raycastBatch
// ============================================================================

for (const [label, makeWorld, isDynamic] of [
  ['SpatialWorld', (opts) => createSpatialWorld(opts), false],
  ['RapierWorld', (opts) => createPhysicsWorld({ gravity: [0, -9.81, 0], ...opts, rapier: RAPIER }), true],
]) {
  test(`sim (${label}): zero-alloc syncToScene slabs, 10,000 km PhysicsSector64 rebasing, and raycastBatch`, () => {
    // 4a. Zero-alloc slab & in-place scene transform sync.
    const wSync = makeWorld({});
    const scene = createScene();
    for (let i = 0; i < 6; i++) {
      scene.add(`b${i}`, geom.bevelBox(1, 1, 1), { id: 'm' }, { pos: [i * 2, 5, 0], rot: [0, 0, 0] });
      wSync.addBody({ id: `b${i}`, type: isDynamic ? 'dynamic' : 'kinematic', pos: [i * 2, 5, 0], shape: 'box', halfExtents: [0.5, 0.5, 0.5] });
    }
    const viewerCalls = [];
    const fakeViewer = {
      updateTransforms(list) {
        viewerCalls.push({ listRef: list, firstEdit: list[0], firstPosBuf: list[0]?.pos?.buffer, len: list.length });
        return list.length;
      },
    };
    const origPosArr = scene.objects[0].transform.pos;
    const origRotArr = scene.objects[0].transform.rot;
    if (!isDynamic) { for (let i = 0; i < 6; i++) wSync.setBodyPosition(`b${i}`, [i * 2, 4.5, 0]); }
    wSync.step(1 / 60);
    wSync.syncToScene(scene, 1, fakeViewer);
    if (!isDynamic) { for (let i = 0; i < 6; i++) wSync.setBodyPosition(`b${i}`, [i * 2, 4.0, 0]); }
    wSync.step(1 / 60);
    wSync.syncToScene(scene, 1, fakeViewer);

    assert.equal(viewerCalls.length, 2);
    assert.equal(viewerCalls[0].len, 6);
    assert.equal(viewerCalls[0].listRef, viewerCalls[1].listRef, 'syncToScene must reuse edit array');
    assert.equal(viewerCalls[0].firstEdit, viewerCalls[1].firstEdit, 'syncToScene must reuse pooled edit objects');
    assert.equal(viewerCalls[0].firstPosBuf, viewerCalls[1].firstPosBuf, 'syncToScene must reuse flat Float32Array slab');
    assert.equal(scene.objects[0].transform.pos, origPosArr, 'scene object transform.pos must update in-place');
    assert.equal(scene.objects[0].transform.rot, origRotArr, 'scene object transform.rot must update in-place');
    assert.ok(scene.objects[0].transform.pos[1] < 5, 'moved body must update scene transform Y');
    wSync.dispose();

    // 4b. 10,000 km PhysicsSector64 rebasing (Float32 ULP at 1e7 m is 1.0 m; 0.125 m would vanish without rebasing!).
    const FAR_X = 10_000_000;
    const wFar = makeWorld({ floatingOrigin: true, sectorSize: 1024 });
    const r0 = wFar.rebaseOrigin([FAR_X, 0, 0]);
    assert.equal(r0.rebased, true);
    assert.equal(r0.shifted, true);
    assert.ok(wFar.physicsSector != null);

    wFar.addBody({ id: 'a', type: 'static', pos: [FAR_X + 5, 1, 0], shape: 'box', halfExtents: [0.05, 0.5, 0.5], layer: 1 });
    wFar.addBody({ id: 'b', type: 'static', pos: [FAR_X + 5.125, 1, 0], shape: 'box', halfExtents: [0.05, 0.5, 0.5], layer: 2 });

    const ta0 = wFar.getBodyTransform('a');
    const tb0 = wFar.getBodyTransform('b');
    assert.ok(Math.abs((tb0.pos[0] - ta0.pos[0]) - 0.125) < 1e-4, `0.125 m gap lost at 10,000 km: ${tb0.pos[0] - ta0.pos[0]}`);

    // Rebase across a 2048 m (2x sectorSize) shift and confirm world coordinates & raycasts remain sub-mm exact.
    const r1 = wFar.rebaseOrigin([FAR_X + 2048, 0, 0]);
    assert.equal(r1.rebased, true);
    assert.ok(wFar.physicsSector.rebaseCount >= 1);
    const ta1 = wFar.getBodyTransform('a');
    const tb1 = wFar.getBodyTransform('b');
    assert.ok(Math.abs(ta1.pos[0] - (FAR_X + 5)) < 1e-3, `body a drifted after rebase: ${ta1.pos[0]}`);
    assert.ok(Math.abs(tb1.pos[0] - (FAR_X + 5.125)) < 1e-3, `body b drifted after rebase: ${tb1.pos[0]}`);

    const hitSingle = wFar.raycast([FAR_X + 5, 5, 0], [0, -1, 0], 10);
    assert.ok(hitSingle && hitSingle.bodyId === 'a', 'single raycast at 10,000 km after rebase must hit body a');
    assert.ok(Math.abs(hitSingle.point[1] - 1.5) < 1e-2);

    // 4c. raycastBatch (4 rays: hit layer 1, hit layer 2, miss, masked-out layer 2) at 10,000 km!
    const origins = new Float64Array([
      FAR_X + 5, 5, 0,
      FAR_X + 5.125, 5, 0,
      FAR_X + 50, 5, 0,
      FAR_X + 5.125, 5, 0,
    ]);
    const dirs = new Float32Array([
      0, -1, 0,
      0, -1, 0,
      0, -1, 0,
      0, -1, 0,
    ]);
    const batchAll = wFar.raycastBatch(origins, dirs, 10);
    assert.equal(batchAll.count, 4);
    assert.equal(batchAll.hitCount, 3);
    assert.equal(batchAll.hit[0], 1);
    assert.equal(batchAll.hit[1], 1);
    assert.equal(batchAll.hit[2], 0);
    assert.equal(batchAll.hit[3], 1);
    assert.equal(batchAll.bodyIds[0], 'a');
    assert.equal(batchAll.bodyIds[1], 'b');
    assert.equal(batchAll.bodyIds[2], null);
    assert.ok(Math.abs(batchAll.distances[0] - 3.5) < 1e-2);
    assert.ok(Math.abs(batchAll.points[0] - (FAR_X + 5)) < 1e-2);
    assert.ok(Math.abs(batchAll.points[1] - 1.5) < 1e-2);
    assert.ok(batchAll.normals[1] > 0.99);

    // Layer mask = 1 (only hits 'a', excludes 'b' on layer 2).
    const batchMask = wFar.raycastBatch(origins, dirs, 10, 1);
    assert.equal(batchMask.hitCount, 1);
    assert.equal(batchMask.hit[0], 1);
    assert.equal(batchMask.hit[1], 0);
    assert.equal(batchMask.bodyIds[0], 'a');
    assert.equal(batchMask.bodyIds[1], null);
    wFar.dispose();
  });
}

// ============================================================================
// 5. Animation Frustum/Distance Update-Rate LOD & Sleeping Skip (`src/anim/index.mjs`)
// ============================================================================

test('anim: frustum culling, distance update-rate LOD, and sleeping skip reduce evals while keeping clocks synced', () => {
  const skel = createSkeleton([
    { name: 'root', parent: -1, pos: [0, 0, 0] },
    { name: 'child', parent: 0, pos: [0, 1, 0] },
  ]);
  let skelUpdates = 0;
  const origUpdate = skel.update.bind(skel);
  skel.update = (...args) => { skelUpdates++; return origUpdate(...args); };

  const clip = createAnimationClip('walk', [{
    target: 'root',
    path: 'translation',
    times: new Float32Array([0, 1]),
    values: new Float32Array([0, 0, 0, 10, 0, 0]),
  }]);
  const mixer = createAnimationMixer(skel);
  mixer.addClip(clip);
  mixer.play('walk', { loop: 'repeat' });

  // Camera at origin looking toward -Z.
  const cam = new OrbitCameraController({ eye: [0, 1, 0], target: [0, 1, -10], fovDeg: 60, near: 0.1, far: 200, reducedMotion: true });
  const camState = cam.getCameraState(16 / 9);

  // 5a. Frustum culling: rig at [0, 1, +25] is BEHIND camera -> 0 skeleton updates over 30 frames, yet clock advances 0.5 s!
  for (let i = 0; i < 30; i++) {
    const res = mixer.update(1 / 60, { frustum: camState, position: [0, 1, 25], radius: 1 });
    assert.equal(res.culled, true);
    assert.equal(res.evaluated, false);
  }
  assert.equal(skelUpdates, 0, 'off-frustum rig must skip skeleton.update() completely');
  assert.ok(Math.abs(mixer.getAction('walk').time - 0.5) < 1e-4, 'playback clock must stay synced while culled');

  // Move rig into frustum [0, 1, -5] -> immediately evaluates at exact synced phase (~0.5167 s -> x ~ 5.167 m)!
  const resIn = mixer.update(1 / 60, { frustum: camState, position: [0, 1, -5], radius: 1 });
  assert.equal(resIn.culled, false);
  assert.equal(resIn.evaluated, true);
  assert.equal(skelUpdates, 1);
  assert.ok(Math.abs(skel.jointMatrices[12] - (31 / 60) * 10) < 0.05, `expected synced pose at x~5.17, got ${skel.jointMatrices[12]}`);

  // 5b. Distance update-rate LOD: compare 60 frames at 60 m (LOD 2, 15 Hz) vs 5 m (LOD 0, 60 Hz).
  skelUpdates = 0;
  for (let i = 0; i < 60; i++) {
    mixer.update(1 / 60, { cameraPos: [0, 1, 0], position: [0, 1, -60], lodDistances: [20, 50, 100] });
  }
  assert.ok(skelUpdates >= 14 && skelUpdates <= 17, `LOD 2 (15 Hz) should evaluate ~15/60 frames, got ${skelUpdates}`);
  assert.equal(mixer.getLodState().lodLevel, 2);

  skelUpdates = 0;
  for (let i = 0; i < 60; i++) {
    mixer.update(1 / 60, { cameraPos: [0, 1, 0], position: [0, 1, -5], lodDistances: [20, 50, 100] });
  }
  assert.equal(skelUpdates, 60, 'LOD 0 (< 20 m) must evaluate every frame');

  // 5c. Sleeping skip: stopping clips evaluates rest pose once, then sleeps with 0 skeleton updates until woken.
  mixer.stop();
  skelUpdates = 0;
  const restFrame = mixer.update(1 / 60);
  assert.equal(restFrame.evaluated, true);
  assert.equal(skelUpdates, 1);
  for (let i = 0; i < 20; i++) {
    const idle = mixer.update(1 / 60);
    assert.equal(idle.sleeping, true);
    assert.equal(idle.evaluated, false);
  }
  assert.equal(skelUpdates, 1, 'idle sleeping rig must perform 0 additional skeleton.update() calls');

  mixer.play('walk');
  const woke = mixer.update(1 / 60);
  assert.equal(woke.sleeping, false);
  assert.equal(woke.evaluated, true);
  assert.equal(skelUpdates, 2);
});

// ============================================================================
// 6. Predictive WorldStreamer (`src/world/streamer.mjs`)
// ============================================================================

test('world streamer: prioritizes in-frustum chunks ahead of behind-camera chunks and preloads along velocity look-ahead', () => {
  // 6a. Frustum prioritization: camera at [32, 20, 32] looking strictly down -Z.
  const dispatched = [];
  const cam = new OrbitCameraController({ eye: [32, 20, 32], target: [32, 20, -100], fovDeg: 60, near: 0.5, far: 1000, reducedMotion: true });
  const camState = cam.getCameraState(16 / 9);

  const sFrustum = new WorldStreamer({
    chunkSize: 64,
    rings: [{ lod: 0, radiusChunks: 2 }],
    maxConcurrentJobs: 4,
    lookAheadSeconds: 0,
    generateChunk: async (req) => {
      dispatched.push({ cx: req.cx, cz: req.cz });
      return new Promise(() => { /* keep in-flight to inspect first batch ordering */ });
    },
  });
  sFrustum.update([32, 20, 32], [0, 0, -1], { frustum: camState });
  assert.equal(dispatched.length, 4);
  // Every one of the top-4 prioritized chunks must be at or ahead of the camera (cz <= 0), NEVER behind (cz > 0)!
  assert.ok(dispatched.every((c) => c.cz <= 0), `expected top-4 chunks in-frustum (cz <= 0), got ${JSON.stringify(dispatched)}`);
  sFrustum.dispose();

  // 6b. Velocity look-ahead preloading: moving +X at 64 m/s with 2.0 s look-ahead (+128 m = +2 chunks).
  const preloaded = new Set();
  const sPred = new WorldStreamer({
    chunkSize: 64,
    rings: [{ lod: 0, radiusChunks: 1 }],
    maxConcurrentJobs: 64,
    lookAheadSeconds: 2.0,
    maxLookAheadChunks: 3,
    generateChunk: async (req) => {
      preloaded.add(`${req.cx},${req.cz}`);
      return { byteLength: 64 };
    },
  });
  sPred.update([32, 0, 32], [1, 0, 0], { velocity: [64, 0, 0] });
  // Base radiusChunks=1 around cx=0 only reaches cx in [-1, 0, 1]; look-ahead around cx=2 MUST preload cx=2 and cx=3!
  assert.ok(preloaded.has('2,0'), 'velocity look-ahead must preload chunk cx=2 ahead of base ring');
  assert.ok(preloaded.has('3,0'), 'velocity look-ahead must preload chunk cx=3 ahead of base ring');
  sPred.dispose();

  // 6c. Derived velocity from sequential update() steps also preloads ahead without explicit velocity option.
  const derivedKeys = new Set();
  const sDerived = new WorldStreamer({
    chunkSize: 64,
    rings: [{ lod: 0, radiusChunks: 1 }],
    maxConcurrentJobs: 64,
    lookAheadSeconds: 2.0,
    generateChunk: async (req) => {
      derivedKeys.add(`${req.cx},${req.cz}`);
      return { byteLength: 64 };
    },
  });
  sDerived.update([0, 0, 32], [1, 0, 0], { dt: 0.5 });
  sDerived.update([50, 0, 32], [1, 0, 0], { dt: 0.5 }); // ~100 m/s -> smoothed ~60 m/s -> look-ahead ~120 m -> cx=2!
  assert.ok(derivedKeys.has('2,0'), `derived camera velocity must preload cx=2, got ${[...derivedKeys].join(' ')}`);
  sDerived.dispose();
});

// ============================================================================
// 7. Particle Bounding-Sphere Frustum Culling (`src/fx/index.mjs`)
// ============================================================================

test('fx particles: frustum culling skips drawIndirect when off-screen and honors frustumCull:false', (t) => {
  // Stub minimal WebGPU globals for isolated render-pass verification.
  const origStage = globalThis.GPUShaderStage;
  const origUsage = globalThis.GPUBufferUsage;
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUBufferUsage = { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4, UNIFORM: 64, INDIRECT: 256 };
  t.after(() => {
    if (origStage === undefined) delete globalThis.GPUShaderStage; else globalThis.GPUShaderStage = origStage;
    if (origUsage === undefined) delete globalThis.GPUBufferUsage; else globalThis.GPUBufferUsage = origUsage;
  });

  let computeDesc = null;
  let renderDesc = null;
  const fakeDevice = {
    createBuffer: (d) => ({ ...d }),
    createTexture: (d) => ({ ...d, createView: () => ({ tex: d.label }) }),
    createBindGroup: (d) => ({ ...d }),
  };
  const fakeQueue = { writeBuffer() {} };
  const fakeViewer = {
    backend: 'webgpu',
    addComputePass(desc) {
      computeDesc = desc;
      desc.createResources({ device: fakeDevice, queue: fakeQueue, bindGroupLayout: {}, renderer: null });
      return desc;
    },
    addRenderPass(desc) {
      renderDesc = desc;
      return desc;
    },
    removeCustomPass() {},
  };

  const ps = createParticleSystem(fakeViewer, { preset: 'sparks', origin: [0, 0, 0], boundsRadius: 2.0, count: 128 });
  t.after(() => ps.dispose());
  assert.ok(computeDesc && renderDesc);
  const resources = renderDesc.createResources({ device: fakeDevice, bindGroupLayout: {}, renderer: null });

  let drawIndirectCalls = 0;
  const mockPass = {
    setBindGroup() {},
    drawIndirect() { drawIndirectCalls++; },
    draw() { drawIndirectCalls++; },
  };

  // Camera at [0, 0, 10] looking AT origin [0, 0, 0] -> emitter visible!
  const camVisible = new OrbitCameraController({ eye: [0, 0, 10], target: [0, 0, 0], fovDeg: 60, near: 0.1, far: 100, reducedMotion: true });
  const planesVisible = new Float32Array(24);
  extractReversedZFrustumPlanes(camVisible.getCameraState(16 / 9).viewProjReversedZ, planesVisible);

  renderDesc.draw(mockPass, { resources, frustumPlanes: planesVisible });
  assert.equal(drawIndirectCalls, 1, 'visible particle emitter must submit drawIndirect');
  assert.equal(ps.getState().culled, false);
  assert.equal(ps.getState().drawnFrames, 1);
  assert.equal(ps.getState().culledFrames, 0);

  // Camera at [0, 0, 10] looking AWAY at [0, 0, 20] -> emitter at [0, 0, 0] (radius 2) is 10 m behind camera -> CULLED!
  const camAway = new OrbitCameraController({ eye: [0, 0, 10], target: [0, 0, 20], fovDeg: 60, near: 0.1, far: 100, reducedMotion: true });
  const planesAway = new Float32Array(24);
  extractReversedZFrustumPlanes(camAway.getCameraState(16 / 9).viewProjReversedZ, planesAway);

  renderDesc.draw(mockPass, { resources, frustumPlanes: planesAway });
  assert.equal(drawIndirectCalls, 1, 'off-frustum particle emitter must skip drawIndirect completely');
  assert.equal(ps.getState().culled, true);
  assert.equal(ps.getState().culledFrames, 1);

  // Disabling frustumCull forces submission even when off-screen.
  ps.updateOptions({ frustumCull: false });
  renderDesc.draw(mockPass, { resources, frustumPlanes: planesAway });
  assert.equal(drawIndirectCalls, 2, 'frustumCull:false must bypass culling and draw');
  assert.equal(ps.getState().culled, false);
  assert.equal(ps.getState().drawnFrames, 2);
});

test('viewer early WebGPU init requests timestamp-query feature when timestampQueries:true and omits it when false/forceBaseline', async (t) => {
  openPage();
  const { canvas: gpuCanvas, install } = await import('./helpers/fake-gpu.mjs');
  install();
  const requestedDescs = [];
  const origRequestAdapter = navigator.gpu.requestAdapter.bind(navigator.gpu);
  navigator.gpu.requestAdapter = async (...args) => {
    const adapter = await origRequestAdapter(...args);
    adapter.features = new Set(['timestamp-query']);
    const origReqDev = adapter.requestDevice.bind(adapter);
    adapter.requestDevice = async (desc = {}) => {
      requestedDescs.push(desc);
      const dev = await origReqDev(desc);
      dev.features = new Set(desc.requiredFeatures ?? []);
      return dev;
    };
    return adapter;
  };
  t.after(() => { navigator.gpu.requestAdapter = origRequestAdapter; });

  const scene = createScene();
  scene.add('box', geom.bevelBox(1, 1, 1), { id: 'm' });

  const v1 = await mountViewer(gpuCanvas(160, 90), scene, { preferredBackend: 'webgpu', strictBackend: true, continuous: false, timestampQueries: true });
  t.after(() => v1.dispose());
  assert.ok(requestedDescs[0]?.requiredFeatures?.includes('timestamp-query'), 'mountViewer({ timestampQueries: true }) must request timestamp-query on early GPUDevice');

  const v2 = await mountViewer(gpuCanvas(160, 90), scene, { preferredBackend: 'webgpu', strictBackend: true, continuous: false, timestampQueries: true, forceBaseline: true });
  t.after(() => v2.dispose());
  assert.equal(Boolean(requestedDescs[1]?.requiredFeatures?.includes('timestamp-query')), false, 'forceBaseline:true must not request timestamp-query');
});
