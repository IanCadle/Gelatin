// Phase 1 Animation & Track upgrades: O(1) track cursor, hemisphere-aligned Nlerp, Bollo inertialization,
// additive layers, bone masks, root motion, DQS, SoA dirty flags, batched updateTransforms, prevJoints,
// analytic local-space 2-bone IK, and multi-joint FABRIK.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createTrackCursor, eulerToQuat, mat4, quatNormalize, sampleTrack } from '../src/core/index.mjs';
import { applyTwoBoneIK, createAnimationClip, createAnimationMixer, createSkeleton } from '../src/anim/index.mjs';
import {
  dualQuatNormalize, dualQuatToMat4, dualQuatTransformPoint, mat4ToDualQuat,
  quatMultiply, quatRotateVec3, quatTransToDualQuat, skinVerticesDualQuat, solveFABRIK,
} from '../src/anim/math.mjs';
import { parseGLB } from '../src/gltf/index.mjs';
import { TRIANGLE, UP, channel, glbBuilder, near } from './helpers/glb.mjs';

const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const qDotAbs = (a, b) => Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);

// ============================================================================
// 1. O(1) Keyframe Track Cursor Hint
// ============================================================================

test('sampleTrack cursor hints match binary search across forward, reverse, wrap, seek, and duplicate keys', () => {
  const N = 200;
  const times = new Float32Array(N);
  const values = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    times[i] = i * 0.05;
    values[i * 3] = Math.sin(i * 0.1);
    values[i * 3 + 1] = i * 0.25;
    values[i * 3 + 2] = Math.cos(i * 0.13);
  }
  const track = { path: 'translation', interpolation: 'LINEAR', times, values, stride: 3 };
  const cObj = { index: 0 };
  const cTyped = new Int32Array(1);
  const cSlice = { indices: new Int32Array(4), offset: 2 };
  const cMulti = createTrackCursor(4);
  const outRef = new Float32Array(3), outA = new Float32Array(3), outB = new Float32Array(3);
  const outC = new Float32Array(3), outD = new Float32Array(3);

  // Forward, overshoot, reverse, wrap-around, and random seeks
  const queries = [];
  for (let i = -2; i <= N * 2 + 2; i++) queries.push(i * 0.025);
  for (let i = N * 2 + 2; i >= -2; i--) queries.push(i * 0.025);
  queries.push(9.95, 0.01, 9.94, 0.02, 5.123, 1.234, 8.765, 0, 9.95);

  for (const t of queries) {
    sampleTrack(track, t, outRef, 0);
    sampleTrack(track, t, outA, 0, cObj);
    sampleTrack(track, t, outB, 0, cTyped);
    sampleTrack(track, t, outC, 0, cSlice);
    sampleTrack(track, t, outD, 0, cMulti, 3);
    near(outA, outRef, 1e-6, `obj cursor @ ${t}`);
    near(outB, outRef, 1e-6, `Int32Array cursor @ ${t}`);
    near(outC, outRef, 1e-6, `indices/offset cursor @ ${t}`);
    near(outD, outRef, 1e-6, `cursorOff cursor @ ${t}`);
  }

  // Duplicate timestamps (including at index 0) must match binary search identically
  const dupTrack = {
    path: 'translation',
    interpolation: 'STEP',
    times: new Float32Array([0, 0, 1, 1, 1, 2]),
    values: new Float32Array([1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0, 5, 0, 0, 6, 0, 0]),
    stride: 3,
  };
  const dupCursor = { index: 0 };
  for (const t of [-0.5, 0, 0.5, 1, 1.5, 2, 3, 1, 0]) {
    near(sampleTrack(dupTrack, t, outA, 0, dupCursor), sampleTrack(dupTrack, t, outRef, 0), 1e-6, `dup @ ${t}`);
  }
});

test('sampleTrack cursor achieves O(1) keyframe reads during sequential forward and reverse playback', () => {
  const N = 4096;
  const rawTimes = new Float32Array(N);
  const values = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    rawTimes[i] = i * 0.01;
    values[i * 3] = i;
  }
  let reads = 0;
  const countedTimes = new Proxy(rawTimes, {
    get(target, prop) {
      if (typeof prop === 'string' && prop !== 'length' && /^\d+$/.test(prop)) reads++;
      return Reflect.get(target, prop, target);
    },
  });
  const track = { path: 'translation', interpolation: 'LINEAR', times: countedTimes, values, stride: 3 };
  const cursor = new Int32Array(1);
  const out = new Float32Array(3);

  // Sequential forward playback (stay in segment + advance to next segment)
  reads = 0;
  const steps = 200;
  for (let s = 0; s < steps; s++) sampleTrack(track, 10 + s * 0.006, out, 0, cursor);
  const avgCursorReads = reads / steps;

  // Unhinted binary search reads >= log2(4096) = 12 elements per sample
  reads = 0;
  for (let s = 0; s < steps; s++) sampleTrack(track, 10 + s * 0.006, out, 0);
  const avgBinReads = reads / steps;

  assert.ok(avgCursorReads < 6.5, `Expected O(1) cursor reads (< 6.5/sample), got ${avgCursorReads.toFixed(2)}`);
  assert.ok(avgBinReads > 12, `Expected O(log N) binary search reads (> 12/sample), got ${avgBinReads.toFixed(2)}`);

  // Reverse playback also stays O(1)
  reads = 0;
  for (let s = steps - 1; s >= 0; s--) sampleTrack(track, 10 + s * 0.006, out, 0, cursor);
  const avgRevReads = reads / steps;
  assert.ok(avgRevReads < 8.5, `Expected O(1) reverse cursor reads (< 8.5/sample), got ${avgRevReads.toFixed(2)}`);

  // AnimationClip.sampleTrack forwards cursor cleanly
  const clip = createAnimationClip('Long', [{ target: 'n', path: 'translation', times: rawTimes, values }]);
  const clipCursor = new Int32Array(1);
  clip.sampleTrack(0, 5.005, out, 0, clipCursor);
  assert.equal(clipCursor[0], 500, 'clip.sampleTrack updates Int32Array cursor in place');
  near(out, [500.5, 0, 0], 1e-4, 'clip.sampleTrack cursor output');
});

// ============================================================================
// 2. Hemisphere-Aligned Nlerp Pose Blending (Order Independence)
// ============================================================================

test('hemisphere-aligned Nlerp pose blending is order-independent across all clip permutations', () => {
  const qA = eulerToQuat(0.6, 0.2, -0.3);
  const qB = eulerToQuat(-0.4, 0.8, 0.5);
  // Negate qC (antipodal representation of the same rotation) to verify hemisphere sign alignment
  const qCRaw = eulerToQuat(0.2, -0.5, 0.9);
  const qC = qCRaw.map((v) => -v);

  const clips = {
    A: createAnimationClip('A', [{ target: 'j', path: 'rotation', times: [0], values: qA }]),
    B: createAnimationClip('B', [{ target: 'j', path: 'rotation', times: [0], values: qB }]),
    C: createAnimationClip('C', [{ target: 'j', path: 'rotation', times: [0], values: qC }]),
  };
  const weights = { A: 0.35, B: 0.40, C: 0.25 };
  const perms = [
    ['A', 'B', 'C'], ['A', 'C', 'B'], ['B', 'A', 'C'],
    ['B', 'C', 'A'], ['C', 'A', 'B'], ['C', 'B', 'A'],
  ];

  let refQuat = null;
  let refMat = null;
  for (const order of perms) {
    const skel = createSkeleton([{ name: 'j' }]);
    const mixer = createAnimationMixer(skel);
    for (const k of order) {
      mixer.addClip(clips[k]);
      mixer.play(k, { weight: weights[k] });
    }
    mixer.update(0);
    const q = [...skel.localRot];
    const m = Float32Array.from(skel.jointMatrices);
    assert.ok(Math.abs(Math.hypot(...q) - 1) < 1e-5, 'blended quaternion must be unit length');
    if (!refQuat) {
      refQuat = q;
      refMat = m;
    } else {
      assert.ok(qDotAbs(q, refQuat) > 1 - 1e-6, `Permutation ${order.join(',')} diverged: ${q} vs ${refQuat}`);
      near(m, refMat, 1e-5, `Permutation ${order.join(',')} joint matrix`);
    }
  }
});

// ============================================================================
// 3. Inertialization (Bollo 2016/2018 Quintic & Critically-Damped Spring)
// ============================================================================

test('inertialization transitions smoothly with zero double-evaluation, C0/C1 continuity, and mid-transition interrupts', () => {
  const skel = createSkeleton([{ name: 'root' }, { name: 'arm', parent: 'root', pos: [0, 1, 0] }]);
  const mixer = createAnimationMixer(skel);

  // Moving clip Walk: root translates +4 m/s along X, arm rotates around Z
  const q0 = [0, 0, 0, 1];
  const q90 = eulerToQuat(0, 0, Math.PI / 2);
  const qNeg90 = eulerToQuat(0, 0, -Math.PI / 2).map((v) => -v); // antipodal sign test
  const walk = createAnimationClip('Walk', [
    { target: 'root', path: 'translation', times: [0, 1], values: [0, 0, 0, 4, 0, 0] },
    { target: 'arm', path: 'rotation', times: [0, 1], values: [...q0, ...q90] },
  ]);
  const idle = createAnimationClip('Idle', [
    { target: 'root', path: 'translation', times: [0, 1], values: [0, 0, 0, 0, 0, 0] },
    { target: 'arm', path: 'rotation', times: [0, 1], values: [...qNeg90, ...qNeg90] },
  ]);
  const jump = createAnimationClip('Jump', [
    { target: 'root', path: 'translation', times: [0, 1], values: [0, 3, 0, 0, 3, 0] },
    { target: 'arm', path: 'rotation', times: [0, 1], values: [...q0, ...q0] },
  ]);
  mixer.addClip(walk);
  mixer.addClip(idle);
  mixer.addClip(jump);

  mixer.play('Walk');
  mixer.update(0.1);
  mixer.update(0.1); // t = 0.2 -> root.x = 0.8, vel = +4 m/s
  const prePos = [...skel.localPos.subarray(0, 3)];
  const preRot = [...skel.localRot.subarray(4, 8)];
  near(prePos, [0.8, 0, 0], 1e-5, 'pre-transition walk pos');

  // Switch via transitionTo (zero double-evaluation: ONLY Idle is active!)
  mixer.transitionTo('Idle', 0.25);
  assert.equal(mixer.isInertializing, true);
  const res0 = mixer.update(0);
  assert.deepEqual(res0.activeClips, ['Idle'], 'inertialization must evaluate only the target clip');
  near(skel.localPos.subarray(0, 3), prePos, 1e-5, 'exact C0 position continuity at t=0');
  assert.ok(qDotAbs(skel.localRot.subarray(4, 8), preRot) > 1 - 1e-6, 'exact C0 rotation continuity at t=0');

  // Small step: momentum carries forward briefly (C1 velocity > 0) before smoothly decaying to 0
  mixer.update(0.01);
  assert.ok(skel.localPos[0] > prePos[0], `expected C1 forward momentum > ${prePos[0]}, got ${skel.localPos[0]}`);
  assert.ok(Math.abs(Math.hypot(...skel.localRot.subarray(4, 8)) - 1) < 1e-5, 'unit quat during inertialization');

  // Interrupt mid-transition with Jump via crossFadeTo({ fadeMode: 'inertial' })
  mixer.update(0.09); // elapsed = 0.10
  const midPos = [...skel.localPos.subarray(0, 3)];
  mixer.crossFadeTo('Jump', 0.2, { fadeMode: 'inertial' });
  const resMid = mixer.update(0);
  assert.deepEqual(resMid.activeClips, ['Jump']);
  near(skel.localPos.subarray(0, 3), midPos, 1e-5, 'chained interrupt preserves exact C0 continuity');

  // Step past duration -> lands cleanly on Jump with zero residual
  for (let i = 0; i < 10; i++) mixer.update(0.025);
  assert.equal(mixer.isInertializing, false);
  near(skel.localPos.subarray(0, 3), [0, 3, 0], 1e-5, 'arrived cleanly at Jump target');
  assert.ok(qDotAbs(skel.localRot.subarray(4, 8), q0) > 1 - 1e-5, 'arrived cleanly at Jump rotation');

  // Test spring mode + standalone mixer.inertialize()
  mixer.inertialize(0.2, { inertialMode: 'spring', halflife: 0.04 });
  mixer.stop('Jump');
  mixer.play('Idle');
  mixer.update(0);
  near(skel.localPos.subarray(0, 3), [0, 3, 0], 1e-5, 'spring inertialize C0 start');
  mixer.update(0.04);
  assert.ok(skel.localPos[1] > 0.5 && skel.localPos[1] < 2.9, `spring midpoint decay: ${skel.localPos[1]}`);
  for (let i = 0; i < 40; i++) mixer.update(0.05);
  near(skel.localPos.subarray(0, 3), [0, 0, 0], 1e-4, 'spring converged to Idle');
});

// ============================================================================
// 4. Additive Animation Layers
// ============================================================================

test('additive layers apply translation, rotation, scale, and morph deltas over base clips', () => {
  const restRot = eulerToQuat(0, 0.3, 0);
  const skel = createSkeleton([{ name: 'spine', pos: [0, 1, 0], rot: restRot, scale: [1, 1, 1] }]);
  const morphWeights = new Float32Array([0.2, 0.1]);
  const mixer = createAnimationMixer({ skeleton: skel, morphWeights });

  const baseRot = eulerToQuat(0, Math.PI / 2, 0);
  const addDelta = eulerToQuat(Math.PI / 4, 0, 0); // +45 deg local pitch delta
  const addPoseRot = quatNormalize(quatMultiply(restRot, addDelta));

  const base = createAnimationClip('Base', [
    { target: 'spine', path: 'translation', times: [0], values: [2, 1, 0] },
    { target: 'spine', path: 'rotation', times: [0], values: baseRot },
    { target: 'spine', path: 'scale', times: [0], values: [2, 2, 2] },
    { target: 'face', path: 'weights', times: [0], values: [0.5, 0.1], stride: 2 },
  ]);
  const add = createAnimationClip('Lean', [
    { target: 'spine', path: 'translation', times: [0], values: [0, 1.5, 0] }, // +0.5 Y over rest [0,1,0]
    { target: 'spine', path: 'rotation', times: [0], values: addPoseRot },
    { target: 'spine', path: 'scale', times: [0], values: [1.5, 1, 1] },       // +50% X scale over rest [1,1,1]
    { target: 'face', path: 'weights', times: [0], values: [0.6, 0.1], stride: 2 }, // +0.4 over rest 0.2
  ]);
  mixer.addClip(base);
  mixer.addClip(add);

  mixer.play('Base');
  mixer.play('Lean', { blendMode: 'additive', weight: 1.0 });
  mixer.update(0);

  near(skel.localPos, [2, 1.5, 0], 1e-5, 'additive translation');
  near(skel.localScale, [3, 2, 2], 1e-5, 'additive multiplicative scale');
  const expectedRot = quatNormalize(quatMultiply(baseRot, addDelta));
  assert.ok(qDotAbs(skel.localRot, expectedRot) > 1 - 1e-5, 'additive local-space rotation');
  near(morphWeights, [0.9, 0.1], 1e-5, 'additive morph weights');

  // Half weight applies exact half delta
  mixer.setWeight('Lean', 0.5);
  mixer.update(0);
  near(skel.localPos, [2, 1.25, 0], 1e-5, 'half-weight additive translation');
  const halfExpectedRot = quatNormalize(quatMultiply(baseRot, eulerToQuat(Math.PI / 8, 0, 0)));
  assert.ok(qDotAbs(skel.localRot, halfExpectedRot) > 1 - 1e-5, 'half-weight additive rotation');
  near(morphWeights, [0.7, 0.1], 1e-5, 'half-weight additive morph weights');

  // Switching base clip with transitionTo keeps active additive layers running
  const base2 = createAnimationClip('Base2', [{ target: 'spine', path: 'translation', times: [0], values: [4, 1, 0] }]);
  mixer.addClip(base2);
  mixer.transitionTo('Base2', 0);
  const res = mixer.update(0);
  assert.ok(res.activeClips.includes('Lean'), 'additive layer persists across base transitions');
  near(skel.localPos, [4, 1.25, 0], 1e-5, 'additive delta applied over new base');

  // additiveRef: 'firstFrame' computes delta relative to frame 0 of the additive clip
  const breath = createAnimationClip('Breath', [
    { target: 'spine', path: 'translation', times: [0, 1], values: [10, 10, 10, 10, 11, 10] },
  ]);
  mixer.addClip(breath);
  mixer.stop('Lean');
  mixer.play('Breath', { blendMode: 'additive', additiveRef: 'firstFrame', loop: 'once', weight: 1 });
  mixer.update(0);
  near(skel.localPos, [4, 1, 0], 1e-5, 'firstFrame additive at t=0 has zero delta');
  mixer.update(1);
  near(skel.localPos, [4, 2, 0], 1e-5, 'firstFrame additive at t=1 adds +1 Y');
});

// ============================================================================
// 5. Bone / Node Masks
// ============================================================================

test('bone masks isolate upper/lower body clips across Array, Set, Map, plain object, and Float32Array', () => {
  const skel = createSkeleton([
    { name: 'hips' },
    { name: 'leg', parent: 'hips', pos: [0, -1, 0] },
    { name: 'spine', parent: 'hips', pos: [0, 1, 0] },
    { name: 'arm', parent: 'spine', pos: [1, 0, 0] },
  ]);
  const mixer = createAnimationMixer(skel);

  const walk = createAnimationClip('Walk', [
    { target: 'hips', path: 'translation', times: [0], values: [0, 0.2, 1] },
    { target: 'leg', path: 'translation', times: [0], values: [0, -1, 0.5] },
    { target: 'spine', path: 'translation', times: [0], values: [0, 1, 9] },
    { target: 'arm', path: 'translation', times: [0], values: [1, 0, 9] },
  ]);
  const wave = createAnimationClip('Wave', [
    { target: 'hips', path: 'translation', times: [0], values: [99, 99, 99] },
    { target: 'leg', path: 'translation', times: [0], values: [99, 99, 99] },
    { target: 'spine', path: 'translation', times: [0], values: [0, 1.1, 0] },
    { target: 'arm', path: 'translation', times: [0], values: [1, 0.8, 0] },
  ]);
  mixer.addClip(walk);
  mixer.addClip(wave);

  // Array mask for lower body, Set mask for upper body
  mixer.play('Walk', { mask: ['hips', 'leg'] });
  mixer.play('Wave', { mask: new Set(['spine', 'arm']) });
  mixer.update(0);

  near(skel.localPos.subarray(0, 3), [0, 0.2, 1], 1e-5, 'hips from Walk');
  near(skel.localPos.subarray(3, 6), [0, -1, 0.5], 1e-5, 'leg from Walk');
  near(skel.localPos.subarray(6, 9), [0, 1.1, 0], 1e-5, 'spine from Wave');
  near(skel.localPos.subarray(9, 12), [1, 0.8, 0], 1e-5, 'arm from Wave');

  // Map with fractional weight (0.5 on arm blends 50% toward bind [1,0,0])
  mixer.setMask('Wave', new Map([['spine', 1], ['arm', 0.5]]));
  mixer.update(0);
  near(skel.localPos.subarray(9, 12), [1, 0.4, 0], 1e-5, 'fractional Map mask on arm');

  // Plain object mask & TypedArray mask
  mixer.setMask('Wave', { arm: 0.25 });
  mixer.update(0);
  near(skel.localPos.subarray(6, 9), [0, 1, 0], 1e-5, 'spine masked out returns to bind pose');
  near(skel.localPos.subarray(9, 12), [1, 0.2, 0], 1e-5, 'plain object mask 0.25 on arm');

  mixer.setMask('Wave', new Float32Array([0, 0, 0, 1]));
  mixer.update(0);
  near(skel.localPos.subarray(9, 12), [1, 0.8, 0], 1e-5, 'Float32Array mask on arm');
});

// ============================================================================
// 6. Root Motion Extraction (Horizontal, Full, Loop Wrap-Around)
// ============================================================================

test('root motion extracts horizontal/full deltas, zeros animated root, and wraps cleanly across loops', () => {
  const skel = createSkeleton([{ name: 'Hips', pos: [0, 1, 0] }, { name: 'Chest', parent: 'Hips', pos: [0, 0.5, 0] }]);
  const mixer = createAnimationMixer(skel, { rootMotion: { root: 'Hips', mode: 'horizontal' } });

  // 1s looping clip: moves +2m Z, bobs +0.3m Y at t=0.5, yaws +90 deg around Y, pitches +20 deg around X
  const pitch = eulerToQuat(0.35, 0, 0);
  const yaw90Pitch = quatNormalize(quatMultiply(eulerToQuat(0, Math.PI / 2, 0), pitch));
  const walk = createAnimationClip('Walk', [
    { target: 'Hips', path: 'translation', times: [0, 0.5, 1], values: [0, 1, 0, 0, 1.3, 1, 0, 1, 2] },
    { target: 'Hips', path: 'rotation', times: [0, 1], values: [...pitch, ...yaw90Pitch] },
  ]);
  mixer.addClip(walk);
  mixer.play('Walk', { loop: 'repeat' });

  // Step across 3.5 loops in irregular steps (including wrap boundaries)
  let totalZ = 0;
  let totalYawQuat = [0, 0, 0, 1];
  const dt = 0.13;
  const steps = 27; // 27 * 0.13 = 3.51s -> expected Z = 7.02m!
  for (let s = 0; s < steps; s++) {
    const res = mixer.update(dt);
    const { deltaPos, deltaQuat } = res.rootMotion;
    // Horizontal mode: Y delta is 0, Z delta is always strictly positive (no wrap spike!)
    assert.equal(deltaPos[1], 0, 'horizontal mode must not extract vertical Y');
    assert.ok(deltaPos[2] > 0.2 && deltaPos[2] < 0.3, `step ${s} Z delta must have no wrap spike, got ${deltaPos[2]}`);
    totalZ += deltaPos[2];
    totalYawQuat = quatNormalize(quatMultiply(deltaQuat, totalYawQuat));

    // Animated root pose X/Z zeroed to rest (0, 0), while Y bob is preserved (>= 1.0)
    assert.ok(Math.abs(skel.localPos[0]) < 1e-5, 'root X zeroed');
    assert.ok(Math.abs(skel.localPos[2]) < 1e-5, 'root Z zeroed');
    assert.ok(skel.localPos[1] >= 1.0 - 1e-5, 'vertical Y bob preserved on pose');
    // Yaw removed from animated root pose, leaving only X pitch
    assert.ok(qDotAbs(skel.localRot, pitch) > 1 - 1e-4, 'pitch swing preserved while yaw zeroed');
  }
  assert.ok(Math.abs(totalZ - steps * dt * 2) < 1e-3, `total Z=${totalZ} should equal ${steps * dt * 2}`);

  // Multi-wrap single step (dt = 2.4s -> +4.8m Z)
  const big = mixer.update(2.4);
  assert.ok(Math.abs(big.rootMotion.deltaPos[2] - 4.8) < 1e-4, `multi-wrap deltaZ=${big.rootMotion.deltaPos[2]}`);

  // Full mode extracts Y translation AND zeros full translation + rotation back to rest
  mixer.setRootMotion({ root: 'Hips', mode: 'full' });
  mixer.play('Walk', { loop: 'once' });
  const rFull = mixer.update(0.5);
  near(rFull.rootMotion.deltaPos, [0, 0.3, 1.0], 1e-5, 'full mode extracts XYZ');
  near(skel.localPos.subarray(0, 3), [0, 1, 0], 1e-5, 'full mode zeros XYZ back to rest');
  assert.ok(qDotAbs(skel.localRot.subarray(0, 4), [0, 0, 0, 1]) > 1 - 1e-5, 'full mode zeros rotation back to rest');

  // Backward looping root motion wraps cleanly with negative Z delta
  mixer.setRootMotion({ root: 'Hips', mode: 'horizontal' });
  mixer.play('Walk', { loop: 'repeat', speed: -1, time: 0.1 });
  const rBack = mixer.update(0.25); // 0.1 -> 0.0 -> wrap -> 0.85: net -0.25s = -0.5m Z
  assert.ok(Math.abs(rBack.rootMotion.deltaPos[2] + 0.5) < 1e-4, `backward wrap deltaZ=${rBack.rootMotion.deltaPos[2]}`);
});

// ============================================================================
// 7. Dual-Quaternion Skinning (DQS) & Candy-Wrapper Volume Preservation
// ============================================================================

test('Dual-Quaternion Skinning preserves volume under 160-deg twist and handles antipodal hemispheres', () => {
  // Math round-trip check
  const q = eulerToQuat(0.4, -0.7, 0.9);
  const t = [1.5, -2.25, 3.75];
  const mRef = mat4.compose(t, q, [1, 1, 1]);
  const dqFromQT = quatTransToDualQuat(q, t);
  const dqFromM = mat4ToDualQuat(mRef);
  const mBack = dualQuatToMat4(dqFromM);
  near(mBack, mRef, 1e-5, 'mat4 -> dualQuat -> mat4 round-trip');
  const pt = [0.7, -1.3, 2.1];
  near(dualQuatTransformPoint(dqFromQT, pt), mat4.transformPoint(mRef, pt), 1e-5, 'DQ transform matches mat4');
  near(dualQuatNormalize(dqFromM.map((v) => v * 3.5)), dqFromM, 1e-5, 'DQ normalization');

  // 2-bone cylinder ring twisted 160 degrees around +Y: LBS pinches radius to ~17%, DQS keeps 100% radius!
  const R = 0.5;
  const ringVerts = 8;
  const positions = new Float32Array(ringVerts * 3);
  const normals = new Float32Array(ringVerts * 3);
  const joints = new Uint16Array(ringVerts * 4);
  const weights = new Float32Array(ringVerts * 4);
  for (let i = 0; i < ringVerts; i++) {
    const a = (i / ringVerts) * Math.PI * 2;
    positions[i * 3] = Math.cos(a) * R;
    positions[i * 3 + 1] = 1.0;
    positions[i * 3 + 2] = Math.sin(a) * R;
    normals[i * 3] = Math.cos(a);
    normals[i * 3 + 1] = 0;
    normals[i * 3 + 2] = Math.sin(a);
    joints[i * 4] = 0; joints[i * 4 + 1] = 1;
    weights[i * 4] = 0.5; weights[i * 4 + 1] = 0.5;
  }
  const mesh = { positions, normals, joints, weights };

  const skel = createSkeleton([
    { name: 'base', pos: [0, 0, 0] },
    { name: 'twist', parent: 'base', pos: [0, 2, 0] },
  ], { skinningMode: 'dqs' });

  const twistRad = (160 * Math.PI) / 180;
  skel.setJointPose('twist', { rot: eulerToQuat(0, twistRad, 0) });
  skel.update();

  const dqsOut = skel.skinVertices(mesh);
  skel.setSkinningMode('lbs');
  const lbsOut = skel.skinVertices(mesh);

  for (let i = 0; i < ringVerts; i++) {
    const dqsRadius = Math.hypot(dqsOut.positions[i * 3], dqsOut.positions[i * 3 + 2]);
    const lbsRadius = Math.hypot(lbsOut.positions[i * 3], lbsOut.positions[i * 3 + 2]);
    const dqsNormLen = Math.hypot(dqsOut.normals[i * 3], dqsOut.normals[i * 3 + 1], dqsOut.normals[i * 3 + 2]);
    assert.ok(Math.abs(dqsRadius - R) < 1e-5, `DQS vertex ${i} radius=${dqsRadius} must stay ${R}`);
    assert.ok(lbsRadius < R * 0.25, `LBS vertex ${i} exhibits candy-wrapper collapse (${lbsRadius})`);
    assert.ok(Math.abs(dqsNormLen - 1) < 1e-5, `DQS normal ${i} remains unit length`);
  }

  // Flip sign of joint 1's dual quaternion -> hemisphere alignment must produce identical output!
  const flippedPalette = Float32Array.from(skel.getDualQuatPalette());
  for (let k = 8; k < 16; k++) flippedPalette[k] = -flippedPalette[k];
  const flippedPos = new Float32Array(positions.length);
  skinVerticesDualQuat(positions, normals, joints, weights, flippedPalette, flippedPos);
  near(flippedPos, dqsOut.positions, 1e-5, 'DQS hemisphere alignment immune to negated dual quaternion');
});

// ============================================================================
// 8. SoA Dirty Flags, Aliasing Fix, Batched updateTransforms, and prevJoints Double-Buffer
// ============================================================================

test('skeleton SoA dirty flags skip untouched subtrees, fix invMeshMatrix aliasing, and double-buffer prevJointMatrices', () => {
  // 2-branch hierarchy: root -> L0..L4, root -> R0..R4 (11 joints total)
  const defs = [{ name: 'root' }];
  for (let i = 0; i < 5; i++) defs.push({ name: `L${i}`, parent: i === 0 ? 'root' : `L${i - 1}`, pos: [-1, 0, 0] });
  for (let i = 0; i < 5; i++) defs.push({ name: `R${i}`, parent: i === 0 ? 'root' : `R${i - 1}`, pos: [1, 0, 0] });

  const invMesh = mat4.fromTRS([3, -2, 1], [0.2, 0.5, -0.3], [1.5, 1.5, 1.5]);
  const skel = createSkeleton(defs, { invMeshMatrix: invMesh, skinningMode: 'dqs' });

  // Initial prevJointMatrices === jointMatrices (zero initial motion vector)
  near(skel.prevJointMatrices, skel.jointMatrices, 0, 'initial prevJointMatrices matches rest');
  const jmRef = skel.jointMatrices;
  const prevRef = skel.prevJointMatrices;

  // Clean update skips all joints
  skel.update();
  assert.equal(skel.lastUpdatedJointCount, 0, 'unchanged skeleton updates 0 joints');

  // Modify leaf L4 only -> updates strictly 1 joint
  const beforeL4 = Float32Array.from(skel.jointMatrices);
  skel.setJointPose('L4', { pos: [-2, 1, 0] });
  skel.update();
  assert.equal(skel.lastUpdatedJointCount, 1, 'leaf edit updates only 1 joint');
  assert.strictEqual(skel.jointMatrices, jmRef, 'jointMatrices buffer reference stable (zero GC)');
  assert.strictEqual(skel.prevJointMatrices, prevRef, 'prevJointMatrices buffer reference stable (zero GC)');
  near(skel.prevJointMatrices, beforeL4, 0, 'prevJointMatrices captured previous frame pose');

  // Verify invMeshMatrix * (world * IBM) has zero mat4.multiply out === b aliasing corruption
  const iL4 = skel.resolveJoint('L4');
  const expectedL4 = mat4.multiply(
    invMesh,
    mat4.multiply(
      skel.worldMatrices.subarray(iL4 * 16, iL4 * 16 + 16),
      skel.inverseBindMatrices.subarray(iL4 * 16, iL4 * 16 + 16),
    ),
  );
  near(skel.jointMatrices.subarray(iL4 * 16, iL4 * 16 + 16), expectedL4, 1e-5, 'invMeshMatrix non-aliased exact match');

  // Modify mid branch R2 -> updates only R2, R3, R4 (3 joints)
  skel.setJointPose('R2', { rot: eulerToQuat(0, 0, 0.5) });
  skel.update();
  assert.equal(skel.lastUpdatedJointCount, 3, 'mid-branch edit updates only its 3-joint subtree');

  // Direct localPos typed-array edit without setJointPose is still detected on public update()
  skel.localPos[iL4 * 3 + 1] = 4.5;
  skel.update();
  assert.equal(skel.lastUpdatedJointCount, 1, 'direct typed-array mutation detected');
  near(skel.getJointWorldPosition('L4'), [-6, 4.5, 0], 1e-5, 'direct typed-array mutation reflected in world');
});

test('mixer batches updateTransforms into a single viewer call and maintains prevJointMatrices across frames', () => {
  const b = glbBuilder();
  const pos = b.floats(TRIANGLE), norm = b.floats(UP);
  const jIdx = b.accessor(new Uint16Array(12), 'VEC4');
  const jWgt = b.floats([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 'VEC4');
  const rigidMesh = { primitives: [{ attributes: { POSITION: pos, NORMAL: norm } }] };
  const skinMesh = { primitives: [{ attributes: { POSITION: pos, NORMAL: norm, JOINTS_0: jIdx, WEIGHTS_0: jWgt } }] };
  const clip = { name: 'Move', channels: [], samplers: [] };
  channel(b, clip, 0, 'translation', [0, 0, 0, 4, 0, 0]);
  channel(b, clip, 3, 'translation', [0, 0, 0, 0, 4, 0]);
  const glb = b.finish({
    scenes: [{ nodes: [0, 2, 3] }],
    nodes: [
      { name: 'p', mesh: 0, children: [1] },
      { name: 'c', mesh: 0, translation: [1, 0, 0] },
      { name: 'body', mesh: 1, skin: 0 },
      { name: 'bone', translation: [0, 0, 0] },
    ],
    meshes: [rigidMesh, skinMesh],
    skins: [{ joints: [3], inverseBindMatrices: b.floats(mat4.identity(), 'MAT4') }],
    animations: [clip],
  });

  const asset = parseGLB(glb);
  const mixer = createAnimationMixer(asset, { skinningMode: 'dqs' });
  mixer.play('Move', { loop: 'once' });

  const batchLog = [];
  const batchViewer = {
    updateTransform() { throw new Error('expected batched updateTransforms, not individual updateTransform'); },
    updateTransforms(list) { batchLog.push(list.map((e) => ({ id: e.id, m: Float32Array.from(e.matrix) }))); },
    updateSkinMatrices() {},
    updateMorphWeights() {},
  };

  const restSkin = Float32Array.from(asset.skins[0].jointMatrices);
  const r1 = mixer.update(0.25, batchViewer);
  assert.equal(batchLog.length, 1, 'both moved rigid objects flushed in 1 updateTransforms call');
  assert.equal(batchLog[0].length, 2, 'batch contains both parent and child');
  near(r1.prevJointMatrices, restSkin, 1e-5, 'frame 1 prevJointMatrices is rest pose');
  assert.ok(Math.abs(r1.jointMatrices[13] - 1.0) < 1e-5, 'frame 1 bone moved to y=1');
  assert.ok(r1.dualQuatPalette instanceof Float32Array && r1.dualQuatPalette.length === 8, 'DQS palette active on model skin');

  const frame1Skin = Float32Array.from(r1.jointMatrices);
  const r2 = mixer.update(0.25, batchViewer);
  assert.equal(batchLog.length, 2);
  near(r2.prevJointMatrices, frame1Skin, 1e-5, 'frame 2 prevJointMatrices matches frame 1 jointMatrices');
  assert.ok(Math.abs(r2.jointMatrices[13] - 2.0) < 1e-5, 'frame 2 bone moved to y=2');

  // Static frame: 0 updateTransforms calls and prev === curr (zero motion vectors)
  const r3 = mixer.update(0, batchViewer);
  assert.equal(batchLog.length, 2, 'static frame emits 0 updateTransforms calls');
  near(r3.prevJointMatrices, r3.jointMatrices, 0, 'static frame has zero skin velocity');
});

// ============================================================================
// 9. Fast Analytic Local-Space 2-Bone IK & Multi-Joint FABRIK Solver
// ============================================================================

test('analytic local-space 2-bone IK uses zero mat4.decompose, 1 skeleton.update, and solves rotated/nested hierarchies', () => {
  // Include rotated rootMatrix, non-identity rest rotations, and an intermediate joint between hip and knee
  const skel = createSkeleton([
    { name: 'hip', pos: [0, 2, 0], rot: eulerToQuat(0.2, -0.3, 0.1) },
    { name: 'thighTwist', parent: 'hip', pos: [0, -0.5, 0], rot: eulerToQuat(0, 0.4, 0) },
    { name: 'knee', parent: 'thighTwist', pos: [0, -0.5, 0], rot: eulerToQuat(-0.3, 0.1, 0.2) },
    { name: 'ankle', parent: 'knee', pos: [0, -1.0, 0] },
  ], { rootMatrix: mat4.fromTRS([1, 0.5, -2], [0.1, 0.8, -0.15], [1, 1, 1]) });

  const origDecompose = mat4.decompose;
  let decomposeCalls = 0;
  mat4.decompose = (...args) => { decomposeCalls++; return origDecompose(...args); };
  let updateCalls = 0;
  const origUpdate = skel.update;
  skel.update = (...args) => { updateCalls++; return origUpdate(...args); };

  try {
    const hipW = skel.getJointWorldPosition('hip');
    const target = [hipW[0] + 0.6, hipW[1] - 1.1, hipW[2] + 0.5];
    const pole = [hipW[0] + 0.3, hipW[1] - 0.5, hipW[2] + 2.0];

    const res = applyTwoBoneIK(skel, 'hip', 'knee', 'ankle', target, pole);
    assert.equal(decomposeCalls, 0, `expected 0 mat4.decompose calls, got ${decomposeCalls}`);
    assert.equal(updateCalls, 1, `expected 1 skeleton.update call, got ${updateCalls}`);
    assert.equal(res.reached, true);

    const actualMid = skel.getJointWorldPosition('knee');
    const actualEnd = skel.getJointWorldPosition('ankle');
    assert.ok(dist3(actualEnd, target) < 1e-4, `end ${actualEnd} missed target ${target}`);
    assert.ok(dist3(actualMid, res.midPos) < 1e-4, `mid ${actualMid} mismatch`);
    assert.ok(Math.abs(dist3(hipW, actualMid) - 1.0) < 1e-4, 'upper bone length preserved');
    assert.ok(Math.abs(dist3(actualMid, actualEnd) - 1.0) < 1e-4, 'lower bone length preserved');

    // Pole check: knee bends toward +Z pole relative to hip->target chord
    assert.ok(actualMid[2] > (hipW[2] + actualEnd[2]) * 0.5, 'knee bends toward +Z pole');

    // Unreachable target smoothly clamps without NaNs
    const farTarget = [hipW[0] + 10, hipW[1], hipW[2]];
    const farRes = applyTwoBoneIK(skel, 'hip', 'knee', 'ankle', farTarget, pole);
    assert.equal(farRes.reached, false);
    assert.ok(skel.getJointWorldPosition('ankle').every(Number.isFinite));
  } finally {
    mat4.decompose = origDecompose;
    skel.update = origUpdate;
  }
});

test('multi-joint FABRIK solves 5-joint chains with pole targets, bone length preservation, angle limits, and skeleton application', () => {
  // Straight vertical 5-joint chain (tests singular collinearity breaking + pole alignment)
  const skel = createSkeleton([
    { name: 'j0', pos: [0, 0, 0] },
    { name: 'j1', pos: [0, 1, 0], parent: 'j0', rot: eulerToQuat(0.1, 0.2, 0) },
    { name: 'j2', pos: [0, 1, 0], parent: 'j1', rot: eulerToQuat(-0.1, 0, 0.15) },
    { name: 'j3', pos: [0, 1, 0], parent: 'j2' },
    { name: 'j4', pos: [0, 1, 0], parent: 'j3' },
  ], { rootMatrix: mat4.fromTRS([2, 0, -1], [0, 0.5, 0], [1, 1, 1]) });

  const origDecompose = mat4.decompose;
  let decomposeCalls = 0;
  mat4.decompose = (...args) => { decomposeCalls++; return origDecompose(...args); };

  try {
    const r0 = skel.getJointWorldPosition('j0');
    const target = [r0[0] + 1.8, r0[1] + 2.1, r0[2] + 0.6];
    const pole = [r0[0] + 0.9, r0[1] + 1.0, r0[2] + 5.0];

    const res = skel.applyFABRIK(['j0', 'j1', 'j2', 'j3', 'j4'], target, { polePos: pole, maxIterations: 24, tolerance: 1e-4 });
    assert.equal(decomposeCalls, 0, 'applyFABRIK uses 0 mat4.decompose calls');
    assert.equal(res.reached, true);
    assert.ok(res.error < 1e-4, `FABRIK error=${res.error}`);

    // Actual skeleton world positions match FABRIK solved positions & exact bone lengths = 1.0
    const worldPts = ['j0', 'j1', 'j2', 'j3', 'j4'].map((n) => skel.getJointWorldPosition(n));
    for (let i = 0; i < 5; i++) near(worldPts[i], res.positions[i], 1e-4, `joint j${i} world pos`);
    for (let i = 0; i < 4; i++) {
      assert.ok(Math.abs(dist3(worldPts[i], worldPts[i + 1]) - 1.0) < 1e-4, `bone ${i} length preserved`);
    }
    assert.ok(dist3(worldPts[4], target) < 1e-4, 'end effector reaches target');
    // Middle joint j2 bends toward +Z pole
    assert.ok(worldPts[2][2] > (worldPts[0][2] + worldPts[4][2]) * 0.5, 'FABRIK chain bends toward +Z pole');

    // Pure geometric solveFABRIK: unreachable target stretches straight & conical maxAngles constrains bend
    const straightPts = [[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0]];
    const far = solveFABRIK(straightPts, [0, 10, 0]);
    assert.equal(far.reached, false);
    near(far.positions[3], [0, 3, 0], 1e-5, 'unreachable target extends to full length');

    const limited = solveFABRIK(straightPts, [1.5, 1.5, 0], { maxAngles: [Math.PI, 0.35, 0.35], maxIterations: 30 });
    for (let i = 1; i < 3; i++) {
      const a = [limited.positions[i][0] - limited.positions[i - 1][0], limited.positions[i][1] - limited.positions[i - 1][1], limited.positions[i][2] - limited.positions[i - 1][2]];
      const b = [limited.positions[i + 1][0] - limited.positions[i][0], limited.positions[i + 1][1] - limited.positions[i][1], limited.positions[i + 1][2] - limited.positions[i][2]];
      const ang = Math.acos(Math.max(-1, Math.min(1, (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (Math.hypot(...a) * Math.hypot(...b)))));
      assert.ok(ang <= 0.35 + 1e-4, `joint ${i} angle ${ang} exceeded maxAngle 0.35`);
    }
  } finally {
    mat4.decompose = origDecompose;
  }
});

test('TargetsRig batches updateTransforms and invalid options fail loudly', () => {
  const objs = [
    { id: 'boxA', transform: { pos: [0, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] } },
    { id: 'boxB', transform: { pos: [0, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] } },
  ];
  const mixer = createAnimationMixer(objs);
  mixer.addClip(createAnimationClip('Shift', [
    { target: 'boxA', path: 'translation', times: [0, 1], values: [0, 0, 0, 2, 0, 0] },
    { target: 'boxB', path: 'translation', times: [0, 1], values: [0, 0, 0, 0, 4, 0] },
  ]));
  mixer.play('Shift', { loop: 'once' });

  let calls = 0;
  let lastLen = 0;
  const viewer = {
    updateTransform() { throw new Error('expected batched updateTransforms'); },
    updateTransforms(list) { calls++; lastLen = list.length; },
  };
  mixer.update(0.5, viewer);
  assert.equal(calls, 1);
  assert.equal(lastLen, 2);
  near(objs[0].transform.pos, [1, 0, 0], 1e-5);
  near(objs[1].transform.pos, [0, 2, 0], 1e-5);
  mixer.update(0, viewer);
  assert.equal(calls, 1, 'static frame emits 0 batched calls');

  // Strict validation of new enum options and rootMotion target
  assert.throws(() => createSkeleton([], { skinningMode: 'invalid' }), /skinningMode/);
  assert.throws(() => mixer.play('Shift', { blendMode: 'multiply' }), /blendMode/);
  assert.throws(() => mixer.crossFadeTo('Shift', 0.2, { fadeMode: 'magic' }), /fadeMode/);
  assert.throws(() => mixer.transitionTo('Shift', 0.2, { inertialMode: 'cubic' }), /inertialMode/);
  assert.throws(() => mixer.setRootMotion({ root: 'nonexistent' }), /nonexistent/);
});
