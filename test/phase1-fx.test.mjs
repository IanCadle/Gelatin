import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createParticleSystem, createSpatialAudio } from '../src/fx/index.mjs';
import { createScene, geom, mountViewer } from '../src/index.mjs';
import { createSpatialWorld } from '../src/sim/index.mjs';
import { canvas, devices, install, log } from './helpers/fake-gpu.mjs';

const warnings = (fn) => {
  const said = [];
  const orig = console.warn;
  console.warn = (m) => said.push(String(m));
  try {
    const value = fn();
    return { value, text: said.join('\n'), list: said };
  } finally {
    console.warn = orig;
  }
};

const approx = (a, b, tol = 1e-5, label = '') => {
  assert.ok(Math.abs(a - b) <= tol, `${label} expected ${a} ≈ ${b} (diff=${Math.abs(a - b)}, tol=${tol})`);
};

// Full-featured mock Web Audio API recording param automation calls, graph links, buffers, and start args.
class MockAudioParam {
  constructor(initial = 0, { supportTarget = true, supportValueAtTime = true } = {}) {
    this.value = initial;
    this.calls = [];
    if (supportValueAtTime) {
      this.setValueAtTime = (v, t) => {
        if (!Number.isFinite(v) || !Number.isFinite(t)) throw new TypeError('non-finite AudioParam');
        this.value = v;
        this.calls.push({ op: 'setValueAtTime', value: v, time: t });
      };
      this.linearRampToValueAtTime = (v, t) => {
        this.value = v;
        this.calls.push({ op: 'linearRampToValueAtTime', value: v, time: t });
      };
      this.exponentialRampToValueAtTime = (v, t) => {
        this.value = v;
        this.calls.push({ op: 'exponentialRampToValueAtTime', value: v, time: t });
      };
    }
    if (supportTarget) {
      this.setTargetAtTime = (v, t, tau) => {
        if (!Number.isFinite(v) || !Number.isFinite(t) || !Number.isFinite(tau)) throw new TypeError('non-finite AudioParam');
        this.value = v;
        this.calls.push({ op: 'setTargetAtTime', value: v, time: t, tau });
      };
    }
  }
}

class MockAudioNode {
  constructor(kind) {
    this.kind = kind;
    this.outputs = [];
    this.disconnected = false;
  }
  connect(dest) {
    this.outputs.push(dest);
    return dest;
  }
  disconnect() {
    this.outputs = [];
    this.disconnected = true;
  }
}

class MockAudioContext {
  constructor(opts = {}) {
    this.state = opts.state ?? 'running';
    this.currentTime = opts.currentTime ?? 10.0;
    this.outputLatency = opts.outputLatency ?? 0.04;
    this.sampleRate = opts.sampleRate ?? 48000;
    this.destination = new MockAudioNode('destination');
    this.paramOpts = {
      supportTarget: opts.supportTarget ?? true,
      supportValueAtTime: opts.supportValueAtTime ?? true,
    };
    this.legacyPanner = Boolean(opts.legacyPanner);
    this.legacyListener = Boolean(opts.legacyListener);
    this.resumeReject = opts.resumeReject ?? null;
    this.createdNodes = [];

    if (this.legacyListener) {
      this.listener = {
        pos: [0, 0, 0],
        orientation: [0, 0, -1, 0, 1, 0],
        setPosition(x, y, z) { this.pos = [x, y, z]; },
        setOrientation(fx, fy, fz, ux, uy, uz) { this.orientation = [fx, fy, fz, ux, uy, uz]; },
      };
    } else {
      this.listener = Object.fromEntries(
        ['positionX', 'positionY', 'positionZ', 'forwardX', 'forwardY', 'forwardZ', 'upX', 'upY', 'upZ']
          .map((k) => [k, new MockAudioParam(0, this.paramOpts)]),
      );
    }

    if (opts.withConvolver !== false) {
      this.createConvolver = () => {
        const n = Object.assign(new MockAudioNode('convolver'), { buffer: null });
        this.createdNodes.push(n);
        return n;
      };
    }
    if (opts.withBuffer !== false) {
      this.createBuffer = (channels, length, sampleRate) => {
        const data = Array.from({ length: channels }, () => new Float32Array(length));
        return {
          numberOfChannels: channels,
          length,
          sampleRate,
          duration: length / sampleRate,
          getChannelData: (ch) => data[ch],
        };
      };
    }
    if (opts.withBiquad !== false) {
      this.createBiquadFilter = () => {
        const n = Object.assign(new MockAudioNode('biquad'), {
          type: 'lowpass',
          frequency: new MockAudioParam(350, this.paramOpts),
          Q: new MockAudioParam(1, this.paramOpts),
        });
        this.createdNodes.push(n);
        return n;
      };
    }
  }

  createGain() {
    const n = Object.assign(new MockAudioNode('gain'), { gain: new MockAudioParam(1, this.paramOpts) });
    this.createdNodes.push(n);
    return n;
  }

  createPanner() {
    const base = new MockAudioNode('panner');
    base.panningModel = 'equalpower';
    base.distanceModel = 'inverse';
    base.refDistance = 1;
    base.maxDistance = 10000;
    base.rolloffFactor = 1;
    base.coneInnerAngle = 360;
    base.coneOuterAngle = 360;
    base.coneOuterGain = 0;
    if (this.legacyPanner) {
      base.pos = [0, 0, 0];
      base.orient = [1, 0, 0];
      base.setPosition = (x, y, z) => { base.pos = [x, y, z]; };
      base.setOrientation = (x, y, z) => { base.orient = [x, y, z]; };
    } else {
      base.positionX = new MockAudioParam(0, this.paramOpts);
      base.positionY = new MockAudioParam(0, this.paramOpts);
      base.positionZ = new MockAudioParam(0, this.paramOpts);
      base.orientationX = new MockAudioParam(1, this.paramOpts);
      base.orientationY = new MockAudioParam(0, this.paramOpts);
      base.orientationZ = new MockAudioParam(0, this.paramOpts);
    }
    this.createdNodes.push(base);
    return base;
  }

  createOscillator() {
    const n = Object.assign(new MockAudioNode('oscillator'), {
      type: 'sine',
      frequency: new MockAudioParam(440, this.paramOpts),
      detune: new MockAudioParam(0, this.paramOpts),
      startArgs: null,
      stopArgs: null,
      start(...args) { this.startArgs = args; },
      stop(...args) { this.stopArgs = args; },
    });
    this.createdNodes.push(n);
    return n;
  }

  createBufferSource() {
    const n = Object.assign(new MockAudioNode('bufferSource'), {
      buffer: null,
      loop: false,
      playbackRate: new MockAudioParam(1, this.paramOpts),
      startArgs: null,
      stopArgs: null,
      start(...args) { this.startArgs = args; },
      stop(...args) { this.stopArgs = args; },
    });
    this.createdNodes.push(n);
    return n;
  }

  resume() {
    if (this.resumeReject) return Promise.reject(this.resumeReject);
    this.state = 'running';
    return Promise.resolve();
  }

  suspend() {
    this.state = 'suspended';
    return Promise.resolve();
  }

  close() {
    this.state = 'closed';
    return Promise.resolve();
  }
}

// ============================================================================
// 1. Spatial Audio Tests
// ============================================================================

test('fx audio: playBuffer honors when with currentTime + outputLatency sync, offset, duration & validation', () => {
  const ctx = new MockAudioContext({ currentTime: 10.0, outputLatency: 0.04 });
  const audio = createSpatialAudio({ audioContext: ctx });
  const buf = { duration: 4.0 };

  approx(audio.getOutputTime(), 10.04, 1e-6, 'getOutputTime');

  // Immediate play (no when) starts at currentTime with 2 args (no trailing undefined duration)
  const h0 = audio.playBuffer('sfx', buf, { offset: 0.25 });
  assert.equal(h0.playing, true);
  assert.deepEqual(h0.source.startArgs, [10.0, 0.25]);
  approx(h0.startTime, 10.0, 1e-6);

  // Scheduled play compensates outputLatency so sound exits speakers at exact target `when`
  const h1 = audio.playBuffer('sfx', buf, { when: 10.5, offset: 0.1, duration: 1.25 });
  assert.equal(h1.source.startArgs.length, 3);
  approx(h1.source.startArgs[0], 10.46, 1e-6, 'compensated startTime');
  approx(h1.source.startArgs[1], 0.1, 1e-6, 'offset');
  approx(h1.source.startArgs[2], 1.25, 1e-6, 'duration');

  // syncOutputLatency: false schedules raw `when`
  const h2 = audio.playBuffer('sfx', buf, { when: 10.5, syncOutputLatency: false });
  approx(h2.source.startArgs[0], 10.5, 1e-6, 'uncompensated startTime');

  // Past or sub-latency `when` clamps to currentTime (never schedules in the past)
  const h3 = audio.playBuffer('sfx', buf, { when: 10.01 });
  approx(h3.source.startArgs[0], 10.0, 1e-6, 'clamped to currentTime');

  // Invalid `when` warns cleanly and plays at currentTime
  const bad = warnings(() => audio.playBuffer('sfx', buf, { when: -2 }));
  assert.match(bad.text, /playBuffer options: when needs a number of at least 0/);
  approx(bad.value.source.startArgs[0], 10.0, 1e-6);

  audio.dispose();
});

test('fx audio: directional cones write panner.orientationX/Y/Z and fall back to legacy setOrientation', () => {
  const ctx = new MockAudioContext({ currentTime: 2.0 });
  const audio = createSpatialAudio({ audioContext: ctx });

  const speaker = audio.createEmitter('horn', {
    pos: [2, 1, -3],
    orientation: [0, 0, -4],
    coneInnerAngle: 45,
    coneOuterAngle: 120,
    coneOuterGain: 0.15,
  });
  const raw = audio.getEmitter('horn');
  assert.equal(raw.panner.coneInnerAngle, 45);
  assert.equal(raw.panner.coneOuterAngle, 120);
  assert.equal(raw.panner.coneOuterGain, 0.15);
  // Snapped immediately on creation via setValueAtTime, normalized to [0, 0, -1]
  approx(raw.panner.orientationX.value, 0, 1e-6);
  approx(raw.panner.orientationY.value, 0, 1e-6);
  approx(raw.panner.orientationZ.value, -1, 1e-6);
  assert.equal(raw.panner.orientationZ.calls.at(-1).op, 'setValueAtTime');

  // Update via emitter handle -> smooth setTargetAtTime(val, now, 0.015)
  assert.equal(speaker.setOrientation([3, 4, 0]), true);
  approx(raw.panner.orientationX.value, 0.6, 1e-6);
  approx(raw.panner.orientationY.value, 0.8, 1e-6);
  assert.equal(raw.panner.orientationX.calls.at(-1).op, 'setTargetAtTime');
  assert.equal(raw.panner.orientationX.calls.at(-1).tau, 0.015);
  assert.deepEqual(speaker.orientation.map((v) => Number(v.toFixed(4))), [0.6, 0.8, 0]);

  // Update via audio handle with immediate: true -> snaps via setValueAtTime
  assert.equal(audio.setEmitterOrientation('horn', [0, 1, 0], { immediate: true }), true);
  assert.equal(raw.panner.orientationY.calls.at(-1).op, 'setValueAtTime');
  approx(raw.panner.orientationY.value, 1, 1e-6);

  // Invalid direction warns, returns false, and leaves orientation intact
  const bad = warnings(() => speaker.setOrientation([0, 0, 0]));
  assert.equal(bad.value, false);
  assert.match(bad.text, /setOrientation: orientation needs three numbers that are not all 0/);
  approx(raw.panner.orientationY.value, 1, 1e-6);

  audio.dispose();

  // Legacy PannerNode fallback (no orientationX/Y/Z, only setOrientation)
  const legacyCtx = new MockAudioContext({ legacyPanner: true });
  const legacyAudio = createSpatialAudio({ audioContext: legacyCtx });
  const legEm = legacyAudio.createEmitter('old', { orientation: [0, 2, 0] });
  assert.deepEqual(legacyAudio.getEmitter('old').panner.orient, [0, 1, 0]);
  legEm.setOrientation([-5, 0, 0]);
  assert.deepEqual(legacyAudio.getEmitter('old').panner.orient, [-1, 0, 0]);
  legacyAudio.dispose();
});

test('fx audio: anti-zipper setTargetAtTime(0.015) smoothing, immediate snap, and mock fallback', () => {
  const ctx = new MockAudioContext({ currentTime: 5.0 });
  const audio = createSpatialAudio({ audioContext: ctx });
  const em = audio.createEmitter('bell', { pos: [1, 2, 3], gain: 0.8 });
  const raw = audio.getEmitter('bell');

  // Creation snaps immediately (never uses setTargetAtTime on initial placement)
  assert.equal(raw.panner.positionX.calls.at(-1).op, 'setValueAtTime');
  assert.equal(raw.gainNode.gain.calls.at(-1).op, 'setValueAtTime');

  // Subsequent updates smooth with tau = 0.015
  em.setPos([4, 5, 6]);
  assert.equal(raw.panner.positionX.calls.at(-1).op, 'setTargetAtTime');
  assert.equal(raw.panner.positionX.calls.at(-1).tau, 0.015);
  assert.equal(raw.panner.positionX.calls.at(-1).time, 5.0);

  em.setGain(0.4);
  assert.equal(raw.gainNode.gain.calls.at(-1).op, 'setTargetAtTime');
  assert.equal(raw.gainNode.gain.calls.at(-1).tau, 0.015);

  audio.setMasterGain(0.5);
  const masterNode = ctx.createdNodes.find((n) => n.kind === 'gain' && n.outputs.includes(ctx.destination));
  assert.equal(masterNode.gain.calls.at(-1).op, 'setTargetAtTime');
  assert.equal(masterNode.gain.calls.at(-1).tau, 0.015);

  // { immediate: true } snaps immediately
  em.setPos([9, 8, 7], { immediate: true });
  assert.equal(raw.panner.positionX.calls.at(-1).op, 'setValueAtTime');
  em.setGain(0.9, { immediate: true });
  assert.equal(raw.gainNode.gain.calls.at(-1).op, 'setValueAtTime');
  audio.setMasterGain(1.0, { immediate: true });
  assert.equal(masterNode.gain.calls.at(-1).op, 'setValueAtTime');
  audio.dispose();

  // Mock AudioParam lacking setTargetAtTime falls back cleanly to setValueAtTime
  const noTargetCtx = new MockAudioContext({ supportTarget: false });
  const a2 = createSpatialAudio({ audioContext: noTargetCtx });
  const em2 = a2.createEmitter('m', { pos: [0, 0, 0] });
  em2.setPos([3, 4, 5]);
  assert.equal(a2.getEmitter('m').panner.positionX.value, 3);
  assert.equal(a2.getEmitter('m').panner.positionX.calls.at(-1).op, 'setValueAtTime');
  a2.dispose();
});

test('fx audio: ac.resume() errors are surfaced explicitly rather than silently swallowed', async () => {
  const err = new Error('NotAllowedError: user gesture required');
  const seen = [];
  const ctx = new MockAudioContext({ state: 'suspended', resumeReject: err });
  const audio = createSpatialAudio({ audioContext: ctx, onError: (e) => seen.push(e) });

  // playTone triggers wakeUp -> ac.resume() rejection is caught and surfaced via onError + getLastError
  audio.playTone('ping', { frequency: 440 });
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(seen.length, 1);
  assert.equal(seen[0].message, err.message);
  assert.equal(audio.getLastError()?.message, err.message);

  // resume() default returns false and surfaces error; resume({ throwOnError: true }) rejects
  assert.equal(await audio.resume(), false);
  await assert.rejects(() => audio.resume({ throwOnError: true }), /user gesture required/);

  // Once browser permits resume, getLastError clears to null
  ctx.resumeReject = null;
  assert.equal(await audio.resume(), true);
  assert.equal(audio.getLastError(), null);
  audio.dispose();
});

test('fx audio: setListener is zero-allocation on the hot path (no structuredClone or readOptions)', () => {
  const ctx = new MockAudioContext({ currentTime: 1.0 });
  const audio = createSpatialAudio({ audioContext: ctx });

  const origClone = globalThis.structuredClone;
  let cloneCalls = 0;
  globalThis.structuredClone = (...args) => { cloneCalls++; return origClone(...args); };
  try {
    const r1 = audio.setListener([1, 2, 3], [0, 0, -2], [0, 3, 0]);
    const r2 = audio.setListener([4, 5, 6], [2, 0, 0], [0, 1, 0]);
    assert.equal(cloneCalls, 0, 'setListener must never invoke structuredClone');
    assert.strictEqual(r1, r2, 'setListener reuses persistent snapshot object (zero alloc)');
    assert.deepEqual(r2.pos, [4, 5, 6]);
    assert.deepEqual(r2.forward, [1, 0, 0]);
    assert.deepEqual(r2.up, [0, 1, 0]);
    assert.equal(ctx.listener.positionX.calls.at(-1).op, 'setTargetAtTime');
    assert.equal(ctx.listener.positionX.calls.at(-1).tau, 0.015);
  } finally {
    globalThis.structuredClone = origClone;
  }
  audio.dispose();
});

test('fx audio: caps simultaneous HRTF panners by distance/gain priority and promotes/demotes dynamically', () => {
  // Default cap is 24
  const ctxDef = new MockAudioContext();
  const audioDef = createSpatialAudio({ audioContext: ctxDef });
  for (let i = 0; i < 30; i++) {
    audioDef.createEmitter(`e${i}`, { pos: [i * 2, 0, 0], gain: 1 });
  }
  const stDef = audioDef.getHrtfStats();
  assert.equal(stDef.maxHrtfPanners, 24);
  assert.equal(stDef.activeHrtf, 24);
  assert.equal(stDef.equalpowerFallback, 6);
  for (let i = 0; i < 30; i++) {
    const expected = i < 24 ? 'HRTF' : 'equalpower';
    assert.equal(audioDef.getEmitter(`e${i}`).panner.panningModel, expected, `e${i}`);
  }
  audioDef.dispose();

  // Dynamic promotion/demotion with small cap = 2
  const ctx = new MockAudioContext();
  const audio = createSpatialAudio({ audioContext: ctx, maxHrtfPanners: 2 });
  const near = audio.createEmitter('near', { pos: [1, 0, 0], gain: 1 });
  const mid = audio.createEmitter('mid', { pos: [5, 0, 0], gain: 1 });
  const far = audio.createEmitter('far', { pos: [30, 0, 0], gain: 1 });
  const manualEq = audio.createEmitter('eq', { pos: [0.5, 0, 0], gain: 2, panningModel: 'equalpower' });

  // Explicit equalpower emitter never steals an HRTF slot
  assert.equal(audio.getEmitter('eq').panner.panningModel, 'equalpower');
  assert.equal(audio.getEmitter('near').panner.panningModel, 'HRTF');
  assert.equal(audio.getEmitter('mid').panner.panningModel, 'HRTF');
  assert.equal(audio.getEmitter('far').panner.panningModel, 'equalpower');

  // Moving listener right next to `far` promotes `far` to HRTF and demotes `near`
  audio.setListener([29.5, 0, 0], [1, 0, 0], [0, 1, 0]);
  assert.equal(audio.getEmitter('far').panner.panningModel, 'HRTF');
  assert.equal(audio.getEmitter('mid').panner.panningModel, 'HRTF');
  assert.equal(audio.getEmitter('near').panner.panningModel, 'equalpower');

  // Muting `mid` yields its HRTF slot back to `near`
  mid.setGain(0);
  assert.equal(audio.getEmitter('near').panner.panningModel, 'HRTF');
  assert.equal(audio.getEmitter('mid').panner.panningModel, 'equalpower');

  // Removing `far` promotes `mid` when unmuted
  mid.setGain(1);
  far.dispose();
  assert.equal(audio.getEmitter('near').panner.panningModel, 'HRTF');
  assert.equal(audio.getEmitter('mid').panner.panningModel, 'HRTF');
  assert.equal(audio.getHrtfStats().activeHrtf, 2);

  near.dispose();
  manualEq.dispose();
  audio.dispose();
});

test('fx audio: procedural Sabine/Eyring room-IR ConvolverNode reverb bus, determinism & headless fallback', () => {
  const ctxA = new MockAudioContext({ sampleRate: 24000 });
  const roomCfg = { dimensions: [10, 4, 12], absorption: 0.25, wetGain: 0.35, earlyReflections: true, seed: 42 };
  const audioA = createSpatialAudio({ audioContext: ctxA, room: roomCfg });
  const infoA = audioA.getRoomAcoustics();

  // Verify exact Eyring RT60 formula: 0.161 * V / (-S * ln(1 - alpha))
  const V = 10 * 4 * 12;
  const S = 2 * (10 * 4 + 10 * 12 + 4 * 12);
  const expectedEyring = (0.161 * V) / (-S * Math.log(1 - 0.25));
  approx(infoA.rt60, expectedEyring, 1e-4, 'Eyring mid RT60');
  assert.equal(infoA.active, true);
  assert.ok(infoA.rt60Bands.low > infoA.rt60Bands.mid && infoA.rt60Bands.mid > infoA.rt60Bands.high, 'multi-band spectral tilt');

  // Verify Sabine vs Eyring at high absorption (Eyring strictly shorter than Sabine)
  const sabine = audioA.setRoomAcoustics({ dimensions: [10, 4, 12], absorption: 0.8, formula: 'sabine' });
  const eyring = audioA.setRoomAcoustics({ dimensions: [10, 4, 12], absorption: 0.8, formula: 'eyring' });
  assert.ok(eyring.rt60 < sabine.rt60 * 0.6, `Expected Eyring (${eyring.rt60}) < Sabine (${sabine.rt60})`);

  // Deterministic bit-exact IR across two contexts with identical config + seed
  audioA.setRoomAcoustics(roomCfg);
  const ctxB = new MockAudioContext({ sampleRate: 24000 });
  const audioB = createSpatialAudio({ audioContext: ctxB, room: roomCfg });
  const convA = ctxA.createdNodes.filter((n) => n.kind === 'convolver').at(-1);
  const convB = ctxB.createdNodes.filter((n) => n.kind === 'convolver').at(-1);
  assert.ok(convA.buffer && convB.buffer);
  assert.equal(convA.buffer.length, convB.buffer.length);
  const ch0A = convA.buffer.getChannelData(0);
  const ch1A = convA.buffer.getChannelData(1);
  const ch0B = convB.buffer.getChannelData(0);
  assert.deepEqual(ch0A, ch0B, 'Room IR must be bit-for-bit deterministic');

  // Stereo decorrelated & finite/bounded
  let diffSum = 0;
  let peak = 0;
  for (let i = 0; i < ch0A.length; i++) {
    assert.ok(Number.isFinite(ch0A[i]) && Number.isFinite(ch1A[i]));
    diffSum += Math.abs(ch0A[i] - ch1A[i]);
    peak = Math.max(peak, Math.abs(ch0A[i]), Math.abs(ch1A[i]));
  }
  assert.ok(diffSum > 1.0, 'L/R channels must be stereo decorrelated');
  assert.ok(peak > 0.01 && peak <= 0.96, `IR peak ${peak} should be audible and bounded`);

  // Early reflections toggle adds measurable early energy vs earlyReflections: false
  const ctxEarly = new MockAudioContext({ sampleRate: 24000 });
  const ctxNoEarly = new MockAudioContext({ sampleRate: 24000 });
  const aEarly = createSpatialAudio({ audioContext: ctxEarly, room: { ...roomCfg, earlyReflections: 0.9 } });
  const aNoEarly = createSpatialAudio({ audioContext: ctxNoEarly, room: { ...roomCfg, earlyReflections: false } });
  const eBuf = ctxEarly.createdNodes.filter((n) => n.kind === 'convolver').at(-1).buffer.getChannelData(0);
  const nBuf = ctxNoEarly.createdNodes.filter((n) => n.kind === 'convolver').at(-1).buffer.getChannelData(0);
  let earlyDiff = 0;
  for (let i = 0; i < Math.min(2000, eBuf.length); i++) earlyDiff += Math.abs(eBuf[i] - nBuf[i]);
  assert.ok(earlyDiff > 0.1, `earlyReflections must inject distinct early taps (diff=${earlyDiff})`);
  aEarly.dispose();
  aNoEarly.dispose();

  // Shared reverb send per emitter
  const em = audioA.createEmitter('voice', { pos: [0, 1, -2], reverbSend: 0.4 });
  const rawEm = audioA.getEmitter('voice');
  assert.ok(rawEm.reverbSendNode, 'emitter connects to shared reverb send bus');
  approx(rawEm.reverbSendNode.gain.value, 0.4, 1e-6);
  em.setReverbSend(0.75);
  approx(rawEm.reverbSendNode.gain.value, 0.75, 1e-6);
  assert.equal(rawEm.reverbSendNode.gain.calls.at(-1).op, 'setTargetAtTime');

  // Disabling room acoustics mutes gracefully
  const off = audioA.setRoomAcoustics(null);
  assert.equal(off.enabled, false);
  assert.equal(off.active, false);

  audioA.dispose();
  audioB.dispose();

  // Headless & missing createConvolver/createBuffer degradation
  const headless = createSpatialAudio({ room: { dimensions: [6, 3, 8], absorption: 0.3 } });
  assert.equal(headless.getRoomAcoustics().enabled, true);
  assert.equal(headless.getRoomAcoustics().active, false);
  assert.ok(headless.getRoomAcoustics().rt60 > 0.05);
  headless.dispose();

  const noConvCtx = new MockAudioContext({ withConvolver: false });
  const noConv = warnings(() => createSpatialAudio({ audioContext: noConvCtx, room: { dimensions: [6, 3, 8], absorption: 0.3 } }));
  assert.equal(noConv.value.getRoomAcoustics().active, false);
  assert.match(noConv.text, /createConvolver/);
  noConv.value.dispose();
});

test('fx audio: per-source BiquadFilterNode occlusion hook and raycast updateOcclusion with real SpatialWorld', () => {
  const ctx = new MockAudioContext({ currentTime: 3.0 });
  const audio = createSpatialAudio({ audioContext: ctx });
  audio.setListener([0, 1, 0], [0, 0, -1], [0, 1, 0]);

  const behind = audio.createEmitter('behind_wall', { pos: [0, 1, -6], occlusion: 0.5 });
  const clear = audio.createEmitter('in_front', { pos: [0, 1, -1] });

  const rawBehind = audio.getEmitter('behind_wall');
  const rawClear = audio.getEmitter('in_front');
  assert.equal(rawBehind.occlusionFilter.type, 'lowpass');
  assert.ok(rawBehind.gainNode.outputs.includes(rawBehind.occlusionFilter));
  assert.ok(rawBehind.occlusionFilter.outputs.includes(rawBehind.panner));
  // Initial cutoff snapped immediately at ~3000 Hz for occlusion=0.5
  const initFreq = rawBehind.occlusionFilter.frequency.value;
  assert.ok(initFreq > 2500 && initFreq < 3500, `expected ~3000 Hz, got ${initFreq}`);
  assert.equal(rawBehind.occlusionFilter.frequency.calls.at(-1).op, 'setValueAtTime');

  // Monotonic low-pass smoothing on setOcclusion
  assert.equal(behind.setOcclusion(1.0), true);
  approx(rawBehind.occlusionFilter.frequency.value, 450, 1e-3);
  assert.equal(rawBehind.occlusionFilter.frequency.calls.at(-1).op, 'setTargetAtTime');
  assert.equal(rawBehind.occlusionFilter.frequency.calls.at(-1).tau, 0.015);

  assert.equal(audio.setEmitterOcclusion('behind_wall', 0.0), true);
  approx(rawBehind.occlusionFilter.frequency.value, 20000, 1e-3);

  // Real SpatialWorld wall between listener (z=0) and behind_wall (z=-6), not blocking in_front (z=-1)
  const world = createSpatialWorld();
  world.addBody({ id: 'wall', shape: 'box', halfExtents: [3, 2, 0.25], pos: [0, 1, -3], type: 'static' });
  const res = audio.updateOcclusion(world);
  approx(res.behind_wall, 0.85, 1e-6);
  approx(res.in_front, 0.0, 1e-6);
  assert.ok(rawBehind.occlusionFilter.frequency.value < 1000, 'occluded emitter muffled below 1 kHz');
  approx(rawClear.occlusionFilter.frequency.value, 20000, 1e-3, 'unoccluded emitter stays open at 20 kHz');

  // Custom function returning continuous occlusion [0..1]
  const customRes = audio.updateOcclusion((_o, _d, maxDist) => (maxDist > 2 ? 0.4 : 0));
  approx(customRes.behind_wall, 0.4, 1e-6);
  approx(customRes.in_front, 0.0, 1e-6);

  world.dispose();
  clear.dispose();
  behind.dispose();
  audio.dispose();
});

test('fx: non-enumerable additions preserve types/fx.d.ts Object.keys() contract', () => {
  const audio = createSpatialAudio();
  const expectedAudioKeys = [
    'supported', 'context', 'disposed', 'setListener', 'createEmitter', 'updateEmitterPos',
    'removeEmitter', 'getEmitter', 'playTone', 'playBuffer', 'setMasterGain', 'resume', 'suspend', 'getState', 'dispose',
  ];
  assert.deepEqual(Object.keys(audio), expectedAudioKeys);
  for (const method of [
    'setEmitterOrientation', 'setEmitterOcclusion', 'setEmitterReverbSend',
    'setRoomAcoustics', 'getRoomAcoustics', 'updateOcclusion', 'getHrtfStats', 'getLastError', 'getOutputTime',
  ]) {
    assert.ok(method in audio, `${method} must exist on audio handle`);
    assert.equal(typeof audio[method], 'function');
  }
  const em = audio.createEmitter('test');
  assert.deepEqual(Object.keys(em), ['id', 'pos', 'setPos', 'setGain', 'playTone', 'playBuffer', 'dispose']);
  for (const prop of ['orientation', 'occlusion', 'reverbSend', 'setOrientation', 'setOcclusion', 'setReverbSend']) {
    assert.ok(prop in em, `${prop} must exist on emitter handle`);
  }
  audio.dispose();
});

// ============================================================================
// 2. GPU Particles Tests
// ============================================================================

test('fx particles: analytical curl noise uses 12 trig ops (vs 72 finite-diff) and has zero divergence', () => {
  const ps = createParticleSystem(null, { preset: 'sparks', count: 128 });
  const wgsl = ps.wgsl.compute;

  assert.ok(!wgsl.includes('fn fxPotential'), 'finite-difference fxPotential should be removed');
  assert.ok(!wgsl.includes('inv2e'), 'finite-difference stencil should be removed');
  assert.match(wgsl, /fn fxCurlOctave\(/);
  assert.match(wgsl, /fn fxCurl\(/);

  // Extract fxCurlOctave + fxCurl bodies and verify exact trig call count (1 sin(vec3) + 1 cos(vec3) in octave, called 2x = 12 scalar trig ops)
  const curlSection = wgsl.slice(wgsl.indexOf('fn fxCurlOctave'), wgsl.indexOf('fn spawnFxParticle'));
  assert.equal((curlSection.match(/\bsin\(/g) ?? []).length, 1, 'fxCurlOctave calls sin(vec3f) once');
  assert.equal((curlSection.match(/\bcos\(/g) ?? []).length, 1, 'fxCurlOctave calls cos(vec3f) once');
  assert.equal((curlSection.match(/\bfxCurlOctave\(/g) ?? []).length, 3, '1 declaration + 2 octave calls = 12 scalar trig ops');

  // Exact JS port of WGSL analytical curl to verify divergence(fxCurl(p, t)) === 0 everywhere
  const fxCurlOctaveJS = (ax, ay, az, wx, wy, wz) => {
    const sx = Math.sin(ax), sy = Math.sin(ay), sz = Math.sin(az);
    const cx = Math.cos(ax), cy = Math.cos(ay), cz = Math.cos(az);
    return [
      -wy * sx * sy - wz * cz * cx,
      -wz * sy * sz - wx * cx * cy,
      -wx * sz * sx - wy * cy * cz,
    ];
  };
  const fxCurlJS = (x, y, z, t) => {
    const c1 = fxCurlOctaveJS(
      (x * 0.42 + t * 0.27) * 1.37,
      (y * 0.42 - t * 0.19) * 1.31,
      (z * 0.42 + t * 0.23) * 1.19,
      1.37, 1.31, 1.19,
    );
    const rx = (x - 8 * y + 4 * z) / 9;
    const ry = (4 * x + 4 * y + 7 * z) / 9;
    const rz = (-8 * x + y + 4 * z) / 9;
    const c2 = fxCurlOctaveJS(
      (rx * 0.88 - t * 0.31) * 1.29,
      (ry * 0.88 + t * 0.21) * 1.39,
      (rz * 0.88 - t * 0.17) * 1.47,
      1.29, 1.39, 1.47,
    );
    const s1 = 0.68 * 0.42;
    const s2 = (0.32 * 0.88) / 9;
    return [
      c1[0] * s1 + (c2[0] + 4 * c2[1] - 8 * c2[2]) * s2,
      c1[1] * s1 + (-8 * c2[0] + 4 * c2[1] + c2[2]) * s2,
      c1[2] * s1 + (4 * c2[0] + 7 * c2[1] + 4 * c2[2]) * s2,
    ];
  };

  const eps = 1e-5;
  let maxDiv = 0;
  let maxMag = 0;
  for (let i = 0; i < 40; i++) {
    const px = Math.sin(i * 1.7) * 5;
    const py = Math.cos(i * 2.3) * 5;
    const pz = Math.sin(i * 3.1 + 0.5) * 5;
    const t = i * 0.37;
    const c = fxCurlJS(px, py, pz, t);
    maxMag = Math.max(maxMag, Math.hypot(c[0], c[1], c[2]));
    const duDx = (fxCurlJS(px + eps, py, pz, t)[0] - fxCurlJS(px - eps, py, pz, t)[0]) / (2 * eps);
    const dvDy = (fxCurlJS(px, py + eps, pz, t)[1] - fxCurlJS(px, py - eps, pz, t)[1]) / (2 * eps);
    const dwDz = (fxCurlJS(px, py, pz + eps, t)[2] - fxCurlJS(px, py, pz - eps, t)[2]) / (2 * eps);
    maxDiv = Math.max(maxDiv, Math.abs(duDx + dvDy + dwDz));
  }
  assert.ok(maxMag > 0.3, `curl field must be non-trivial (maxMag=${maxMag})`);
  assert.ok(maxDiv < 1e-6, `analytical curl must be strictly divergence-free (maxDiv=${maxDiv})`);
  ps.dispose();
});

test('fx particles: compute alive compaction + drawIndirect + soft depth fade on fake-gpu with zero leaks', async () => {
  install();
  log.errors.length = 0;
  log.draws.length = 0;
  log.calls.length = 0;

  const scene = createScene();
  scene.add('box', geom.bevelBox(1, 1, 1), { id: 'm' });
  const viewer = await mountViewer(canvas(320, 180), scene, {
    preferredBackend: 'webgpu',
    strictBackend: true,
    continuous: false,
    autoFrame: false,
    interactive: false,
  });

  // Warm up 1 frame so renderer steady-state allocations are settled before measuring particle allocations
  await viewer.advance(0);
  const device = devices.at(-1);
  const beforeLive = new Set(device.live);
  const ps = createParticleSystem(viewer, { preset: 'smoke', count: 128 });
  const particleResources = [...device.live].filter((r) => !beforeLive.has(r));
  assert.ok(particleResources.filter((r) => r.kind === 'buffer').length >= 6, 'particle buffers allocated');
  assert.ok(particleResources.filter((r) => r.kind === 'texture').length >= 1, 'fallback depth texture allocated');

  // Verify WGSL contracts: <= 8 storage buffers, alive compaction, drawIndirect, depth fade helper
  const compWgsl = ps.wgsl.compute;
  const rendWgsl = ps.wgsl.render;
  assert.ok((compWgsl.match(/var<storage\b/g) ?? []).length <= 8);
  assert.ok((rendWgsl.match(/var<storage\b/g) ?? []).length <= 8);
  assert.match(compWgsl, /struct FxDrawIndirect/);
  assert.match(compWgsl, /var<storage, read_write> aliveIndices : array<u32>/);
  assert.match(compWgsl, /atomicAdd\(&drawIndirect\.instanceCount/);
  assert.match(rendWgsl, /let particleIdx = aliveIndices\[ii\]/);
  assert.match(rendWgsl, /var sceneDepthTex : texture_depth_2d/);
  assert.match(rendWgsl, /fn fxSoftDepthFade\(/);

  // Verify uniform control flow: no `return` statement before the final workgroupBarrier() in cs_fx_particles
  const csBody = compWgsl.slice(compWgsl.indexOf('fn cs_fx_particles'));
  const lastBarrier = csBody.lastIndexOf('workgroupBarrier()');
  assert.ok(lastBarrier > 0);
  assert.equal(csBody.slice(0, lastBarrier).includes('return'), false, 'no early return before workgroupBarrier()');

  // Verify preset depthFade defaults & state
  assert.equal(ps.getState().depthFade, true);
  approx(ps.getState().depthFadeDistance, 0.65, 1e-6);

  log.draws.length = 0;
  log.errors.length = 0;
  await viewer.advance(1 / 60);

  assert.deepEqual(log.errors, [], 'frame 1 should have zero WebGPU validation errors');
  const indirectDraws = log.draws.filter(([k]) => k === 'drawIndirect');
  assert.ok(indirectDraws.length >= 1, 'particles render pass must issue drawIndirect');
  const indirectBuf = indirectDraws[0][1];
  assert.equal(indirectBuf.size, 16);
  const argsAfterReset = new Uint32Array(indirectBuf.mem.slice(0, 16).buffer);
  assert.equal(argsAfterReset[0], 6, 'vertexCount = 6 (quad)');
  assert.equal(argsAfterReset[2], 0, 'firstVertex = 0');
  assert.equal(argsAfterReset[3], 0, 'firstInstance = 0');

  // Verify 80-byte render uniform buffer wrote depthFadeDistance & hasSceneDepth = 1.0
  const renderUniformBufs = [...device.live].filter((b) => b.kind === 'buffer' && b.size === 80);
  assert.ok(renderUniformBufs.length >= 1);
  const rf = new Float32Array(renderUniformBufs[0].mem.slice(0, 80).buffer);
  approx(rf[16], 0.65, 1e-5, 'depthFadeDistance uniform');
  approx(rf[17], 1.0, 1e-5, 'hasSceneDepth uniform when resolved depth is bound');

  // Resize renderer (destroys old rt.od) and advance again -> must rebind cleanly with 0 errors
  viewer.renderer.resize(640, 360);
  await viewer.advance(1 / 60);
  assert.deepEqual(log.errors, [], 'resize + frame 2 must rebind depth view without destroyed-texture errors');

  // Update depthFade options & blend mode
  ps.updateOptions({ depthFade: false });
  await viewer.advance(1 / 60);
  const rfOff = new Float32Array(renderUniformBufs[0].mem.slice(0, 80).buffer);
  approx(rfOff[16], 0.0, 1e-5, 'depthFade disabled');
  approx(rfOff[17], 0.0, 1e-5, 'hasSceneDepth disabled');

  ps.updateOptions({ depthFadeDistance: 1.25 });
  assert.equal(ps.getState().depthFade, true);
  approx(ps.getState().depthFadeDistance, 1.25, 1e-6);

  ps.dispose();
  for (const r of particleResources) {
    assert.equal(r.destroyed, true, `particle ${r.kind} #${r.id} must be destroyed on dispose()`);
  }
  const leaked = [...device.live].filter((r) => particleResources.includes(r));
  assert.equal(leaked.length, 0, 'dispose must free every particle GPU buffer and texture');
  assert.deepEqual(log.errors, []);

  viewer.dispose();
});

test('fx particles: depthFade clean fallback when viewer has no scene depth texture & standardized error messages', () => {
  // Minimal mock WebGPU viewer with no getResolvedDepthView()
  const createdBufs = [];
  const createdTexs = [];
  const passes = {};
  const mockDevice = {
    createBuffer: (d) => { const b = { ...d, mem: new Uint8Array(d.size), destroy() { this.destroyed = true; } }; createdBufs.push(b); return b; },
    createTexture: (d) => { const t = { ...d, createView: () => ({ tex: d.label }), destroy() { this.destroyed = true; } }; createdTexs.push(t); return t; },
    createBindGroup: (d) => ({ ...d }),
  };
  const mockQueue = {
    writeBuffer(b, off, data) {
      b.mem.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), off);
    },
  };
  const mockViewer = {
    backend: 'webgpu',
    addComputePass(desc) {
      const resources = desc.createResources({ device: mockDevice, queue: mockQueue, bindGroupLayout: {}, renderer: null });
      passes[desc.id] = { desc, resources };
      return passes[desc.id];
    },
    addRenderPass(desc) {
      const resources = desc.createResources({ device: mockDevice, queue: mockQueue, bindGroupLayout: {}, renderer: null });
      passes[desc.id] = { desc, resources };
      return passes[desc.id];
    },
    removeCustomPass(id) { delete passes[id]; },
  };

  const ps = createParticleSystem(mockViewer, { preset: 'sparks', count: 64, depthFade: 0.9 });
  assert.equal(ps.getState().depthFade, true);
  approx(ps.getState().depthFadeDistance, 0.9, 1e-6);

  const renderPass = passes[ps.renderPassId];
  renderPass.desc.updateUniforms({ queue: mockQueue, time: 0.5, renderer: null, resources: renderPass.resources });
  const rf = new Float32Array(renderPass.resources.renderUniformBuf.mem.buffer);
  approx(rf[16], 0.9, 1e-5, 'depthFadeDistance preserved');
  approx(rf[17], 0.0, 1e-5, 'hasSceneDepth cleanly falls back to 0.0 when no scene depth texture exists');
  assert.equal(createdTexs.length, 1, '1x1 fallback depth texture created');
  assert.deepEqual(createdTexs[0].size, [1, 1, 1]);
  ps.dispose();

  // Standardized RangeError messages for invalid options
  assert.throws(
    () => createParticleSystem(null, { preset: 'sparkz' }),
    (e) => e instanceof RangeError && /createParticleSystem options: preset needs one of.*Did you mean "sparks"/.test(e.message),
  );
  assert.throws(
    () => createParticleSystem(null, { blend: 'additiv' }),
    (e) => e instanceof RangeError && /createParticleSystem options: blend needs one of.*Did you mean "additive"/.test(e.message),
  );
  assert.throws(
    () => createParticleSystem(null, { floorY: NaN }),
    (e) => e instanceof RangeError && /createParticleSystem options: floorY needs a finite number or null/.test(e.message),
  );
  assert.throws(
    () => createParticleSystem(null, { count: 'many' }),
    (e) => e instanceof RangeError && /createParticleSystem options: count needs a finite number/.test(e.message),
  );
});
