// A setting with a wrong name or a value that cannot be used is named once, and leaves what was there. These check that nothing
// is dropped in silence, and that what was asked for next to it still happens.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { canvas, install } from './helpers/fake-gpu.mjs';
import { geom, mountViewer, packCompactScatter, packCompactScatterFlat, unpackCompactScatter } from '../src/index.mjs';
import { OrbitCameraController } from '../src/viewer/camera.mjs';
import { createSpatialAudio, createParticleSystem } from '../src/fx/index.mjs';
import { createProceduralStudioHDRI } from '../src/gpu/hdri.mjs';
import { packLights } from '../src/gpu/light-pack.mjs';
import { attachMeshletRuntime, buildMeshletHierarchy, evaluateMeshletCutCPU, splitMeshIntoTiles } from '../src/meshlet/index.mjs';

install();
const said = (fn) => {
  const list = [], warn = console.warn;
  console.warn = (m) => list.push(String(m));
  try { return { value: fn(), text: list.join('\n'), count: list.length }; } finally { console.warn = warn; }
};
const near = (a, b, e = 1e-6) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < e, `${[...a]} is not ${b}`));
const box = geom.bevelBox(1, 1, 1, 0.05, 1);
const mount = (opts = {}, scene = { objects: [{ id: 'ball', mesh: box, transform: { pos: [10, 0, 0] } }, { id: 'cube', mesh: box }] }) =>
  mountViewer(canvas(), scene, { preferredBackend: 'webgpu', strictBackend: true, continuous: false, autoFrame: false, interactive: false, camera: { eye: [0, 0, 8], target: [0, 0, 0] }, ...opts });

test('camera: a wrong name or value is named and changes nothing', async () => {
  const v = await mount(), before = v.getCamera();
  for (const [pose, message] of [
    [{ position: [1, 2, 3] }, /"position".*"eye"/], [{ fov: 50 }, /"fov".*"fovDeg"/], [{ fovY: 60 }, /fovY needs radians.*fovDeg.*60/], [{ eye: [0, NaN, 1] }, /eye needs three numbers.*NaN/],
    [{ eye: [1, 2] }, /eye needs three numbers/], [{ target: '0,0,0' }, /target needs/], [{ yaw: NaN }, /yaw needs a number/], [{ up: [0, 0, 0] }, /up needs/], [{ near: 0 }, /near needs/],
    [{ eye: [0, 0, 0] }, /same place/],
  ]) {
    const { text, count } = said(() => v.setCamera(pose));
    assert.match(text, message);
    assert.equal(count, 1, text);
    assert.deepEqual(v.getCamera().viewProjGL, before.viewProjGL, `${JSON.stringify(pose)} left the camera alone`);
  }
  assert.match(v.inspect().warnings.join('\n'), /"position".*"eye"/, 'inspect() has it too');
  v.dispose();
});

test('camera: what is right next to a wrong setting still counts, and a saved camera goes back without a word', async () => {
  const v = await mount(), saved = v.getCamera();
  said(() => v.setCamera({ eye: [3, 4, 5], fovDegr: 20 }));
  near(v.getCamera().eye, [3, 4, 5]);
  assert.equal(said(() => v.setCamera(saved)).text, '');
  near(v.getCamera().viewProjGL, saved.viewProjGL);
  assert.match(said(() => v.setCamera({ near: 5, far: 2 })).text, /far 2 must be beyond near 5/);
  v.dispose();
});

test('camera: a place beyond the limits of the wheel is where the camera goes', () => {
  const c = new OrbitCameraController({ eye: [0, 0, 5000], target: [0, 0, 0] });
  near(c.getCameraState().eye, [0, 0, 5000], 1e-3);
  c.setPose({ eye: [0, 9000, 1], target: [0, 0, 0] });
  assert.ok(Math.abs(c.distance - 9000) < 0.01);
  c.setPose({ distance: 0.01 });
  assert.equal(c.distance, 0.01);
});

test('camera: settings of a new one are read by the same rules', () => {
  const heard = [], c = new OrbitCameraController({ eey: [0, 0, 9], distance: 7, damping: 'slow', onWarning: (m) => heard.push(m) });
  assert.equal(c.distance, 7);
  assert.equal(c.damping, 12);
  assert.match(heard.join('\n'), /"eey"[\s\S]*damping needs a number/);
});

test('frame() takes an object, bounds without a centre, and names what it cannot show', async () => {
  const v = await mount();
  near(v.frame('ball').target, [10, 0, 0], 1e-6);
  near(v.frame({ min: [0, 0, 0], max: [2, 4, 6] }).target, [1, 2, 3]);
  const before = v.getCamera();
  let r = said(() => v.frame('bal'));
  assert.equal(r.value, null);
  assert.match(r.text, /unknown object "bal".*"ball"/);
  assert.match(said(() => v.frame({ centre: [0, 0, 0] })).text, /frame needs a scene, objects, a mesh or bounds/);
  assert.match(said(() => v.frame({ min: [NaN, 0, 0], max: [1, 1, 1] })).text, /not finite/);
  near(v.getCamera().viewProjGL, before.viewProjGL);
  r = said(() => v.frame('cube', NaN));
  assert.match(r.text, /padding needs/);
  near(r.value.target, [0, 0, 0]);
  v.dispose();
});

test('every call of the viewer names a setting it does not know', async () => {
  const v = await mount();
  for (const [call, message] of [
    [() => v.setScene({ objects: [] }, { autoFrames: true }), /setScene: "autoFrames".*"autoFrame"/], [() => v.inspect({ samplePixel: false }), /inspect: "samplePixel".*"samplePixels"/],
    [() => v.pickAt(1, 1, { space: 'screen' }), /pickAt: space needs one of backing, css/], [() => v.pickAt(NaN, 1), /pickAt needs two numbers/], [() => v.project('cube', { spce: 'css' }), /project: "spce".*"space"/],
    [() => v.setHDRI(null, { hdriIntensity: 2 }), /setHDRI: "hdriIntensity".*"intensity"/], [() => v.advance(0, { waitGPU: false }), /advance: "waitGPU".*"waitGpu"/], [() => v.advance(NaN), /advance needs a number/],
    [() => v.capturePNG({ widht: 8 }), /capturePNG: "widht".*"width"/], [() => v.drawLines('l', [0, 0, 0, 1, 1, 1], { colour: '#f00' }), /drawLines: "colour".*"color"/],
    [() => v.renderToTexture({ position: [0, 0, 3] }, { width: 8, height: 8 }), /"position".*"eye"/], [() => v.setViews([{ rect: [0, 0, 1, 1], cam: {} }]), /setViews: "cam"/],
  ]) {
    const { text, value } = said(call);
    assert.match(text, message);
    await Promise.resolve(value).catch(() => { /* capturePNG has no canvas to read here */ });
  }
  v.dispose();
});

test('lights: every setting has one name; another name or a bad value is named', async () => {
  const pack = (light) => { const out = new Float32Array(16); packLights([light], false, out, new Float32Array(16 * 12)); return out; };
  const plain = { type: 'spot', pos: [1, 2, 3], dir: [0, 0, -2], intensity: 7, range: 9, innerCone: 0.2, outerCone: 0.5, color: [1, 0.5, 0.25] };
  near(pack(plain), [1, 2, 3, 9, 1, 0.5, 0.25, 7, 0, 0, -1, Math.cos(0.5), Math.cos(0.2), 0.25, 0, 1]);
  for (const [old, name] of [['position', 'pos'], ['direction', 'dir'], ['power', 'intensity'], ['shadow', 'castShadow'], ['angle', 'outerCone'], ['innerAngle', 'innerCone']]) {
    assert.match(said(() => pack({ id: `with ${old}`, [old]: 1 })).text, new RegExp(`with ${old}.*"${old}".*"${name}"`));
  }
  const bad = said(() => pack({ ...plain, id: 'bad', pos: [NaN, 0, 0], intensity: -1, outerCone: 45, type: 'pont' }));
  for (const m of [/pos needs/, /intensity needs/, /outerCone needs radians/, /type needs.*"point"/]) assert.match(bad.text, m);
  assert.ok(bad.count === 4);
  assert.ok(pack({ ...plain, pos: [NaN, 0, 0] }).every(Number.isFinite), 'nothing that is not a number reaches the shader');
  const v = await mount();
  assert.match(said(() => v.setLights([{ id: 'lamp', intensty: 4 }])).text, /"lamp".*"intensty".*"intensity"/);
  assert.match(said(() => v.updateLights(0, { colour: '#f00' })).text, /"colour".*"color"/);
  assert.match(v.inspect().warnings.join('\n'), /"intensty"/);
  v.dispose();
});

test('scatter records: a wrong name and a number that is not one are named', () => {
  assert.match(said(() => packCompactScatter([{ pos: [0, 0, 0], scal: 2 }])).text, /"scal".*"scale"/);
  assert.match(said(() => packCompactScatter([{ position: [0, 0, 0] }])).text, /"position".*"pos"/);
  const { text, value } = said(() => packCompactScatter([{ pos: [0, 0, 0] }, { pos: [1, 2, 3], scale: [2, 2, 2] }, { pos: [NaN, 0, 0] }]));
  assert.match(text, /scale of record 1[\s\S]*record 2 has a position/);
  assert.equal(unpackCompactScatter(value)[1].scale, 1);
  assert.match(said(() => packCompactScatterFlat({ positions: [0, 0, 0], scale: 2 })).text, /"scale".*"scales"/);
  assert.equal(said(() => packCompactScatter([{ pos: [0, 0, 0], scale: 2, rot: [0, 1, 0], materialId: 1, archetypeId: 2, bend: 0.5, seed: 4 }])).text, '');
});

test('studio light: a wrong name is named, and each lamp has its own brightness', () => {
  assert.match(said(() => createProceduralStudioHDRI(16, 8, { keyIntensty: 3 })).text, /"keyIntensty".*"keyIntensity"/);
  assert.match(said(() => createProceduralStudioHDRI({ width: 16 })).text, /width needs a number/);
  const sum = (s) => createProceduralStudioHDRI(64, 32, s).data.reduce((a, b) => a + b);
  for (const lamp of ['keyIntensity', 'fillIntensity', 'rimIntensity', 'sunIntensity']) assert.ok(sum({ [lamp]: 40 }) > sum({ [lamp]: 0 }) + 10, lamp);
});

test('particles: a bad value leaves the one of the preset, and no number in the buffers is NaN', () => {
  const { text, value: p } = said(() => createParticleSystem(null, { preset: 'smoke', size: 'x', lifeMax: NaN, opacity: 3, origin: [1, NaN, 0], speedMax: 2 }));
  for (const m of [/size needs/, /lifeMax needs/, /opacity needs a number from 0 to 1/, /origin needs/]) assert.match(text, m);
  const s = p.getState();
  assert.deepEqual([s.size, s.lifeMax, s.opacity, s.origin, s.speedMax], [0.26, 5.4, 0.34, [0, 0.1, 0], 2]);
  assert.match(said(() => p.updateOptions({ drag: NaN, size: 0.5 })).text, /drag needs/);
  assert.deepEqual([p.getState().drag, p.getState().size], [0.55, 0.5]);
  assert.match(said(() => p.setOrigin([0, 0, Infinity])).text, /setOrigin/);
  assert.deepEqual(p.setOrigin([4, 5, 6]), [4, 5, 6]);
  assert.match(said(() => p.burst(NaN)).text, /burst.*above 0/);
  assert.equal(p.getState().pendingBurst, 0);
  assert.equal(p.burst(2), 2);
  p.updateOptions({ preset: 'fountain', blend: 'alpha' });
  const f = p.getState();
  assert.deepEqual([f.preset, f.blend, f.origin, f.gravity], ['fountain', 'alpha', [4, 5, 6], [0, -9.81, 0]], 'a new preset keeps the place');
  assert.throws(() => p.updateOptions({ preset: 'smoke', blend: 'ad' }));
  assert.deepEqual(p.getState(), f, 'a call that throws changes nothing');
});

// Web Audio as browsers have it, where it is strict: numbers must be finite, and a source stops only after it started.
class Param { constructor(v = 0) { this.value = v; } setValueAtTime(v) { if (!Number.isFinite(v)) throw new TypeError('non-finite'); this.value = v; } linearRampToValueAtTime(v) { this.setValueAtTime(v); } exponentialRampToValueAtTime(v) { this.setValueAtTime(v); } }
class AudioNode { constructor() { this.to = []; AudioNode.all.push(this); } connect(n) { this.to.push(n); } disconnect() { if (!this.to.length) throw new Error('InvalidAccessError'); this.to = []; } }
AudioNode.all = [];
class Source extends AudioNode { frequency = new Param(440); detune = new Param(); playbackRate = new Param(1); start() { this.on = true; } stop() { if (!this.on) throw new Error('InvalidStateError'); this.stopped = true; } }
class FakeAudio {
  state = 'suspended'; currentTime = 0; destination = new AudioNode();
  listener = Object.fromEntries(['positionX', 'positionY', 'positionZ', 'forwardX', 'forwardY', 'forwardZ', 'upX', 'upY', 'upZ'].map((k) => [k, new Param()]));
  createGain() { return Object.assign(new AudioNode(), { gain: new Param(1) }); }
  createPanner() { return Object.assign(new AudioNode(), { positionX: new Param(), positionY: new Param(), positionZ: new Param() }); }
  createOscillator() { return new Source(); }
  createBufferSource() { return new Source(); }
  resume() { return Promise.reject(new Error('NotAllowedError')); }
  suspend() { return Promise.resolve(); }
  close() { this.closed = true; return Promise.resolve(); }
}

test('sound: wrong settings are named, and the rest is played', async () => {
  const ctx = new FakeAudio(), { text, value: audio } = said(() => createSpatialAudio({ audioContext: ctx, masterGain: -1, pannngModel: 'HRTF' }));
  assert.match(text, /"pannngModel".*"panningModel"[\s\S]*masterGain needs a number of at least 0/);
  assert.equal(audio.getState().masterGain, 0.85);
  const forge = said(() => audio.createEmitter('forge', { pos: [1, 2, 3], gain: 0.5, refDistanse: 2, distanceModel: 'expo' }));
  assert.match(forge.text, /createEmitter\("forge"\): "refDistanse".*"refDistance"[\s\S]*distanceModel needs one of/);
  const em = audio.getEmitter('forge');
  assert.deepEqual([em.panner.positionY.value, em.gainNode.gain.value, em.distanceModel], [2, 0.5, 'inverse']);
  said(() => forge.value.setGain(NaN)); said(() => forge.value.setPos([NaN, 0, 0]));
  assert.deepEqual([em.gainNode.gain.value, forge.value.pos], [0.5, [1, 2, 3]]);
  const tone = said(() => forge.value.playTone({ freq: 200, duration: 1, frequency: 660 }));
  assert.match(tone.text, /"freq".*"frequency"/);
  assert.equal(tone.value.oscillator.frequency.value, 660);
  assert.equal(tone.value.playing, true);
  tone.value.stop();
  assert.ok(tone.value.oscillator.stopped && !tone.value.oscillator.to.length, 'stopped and unplugged');
  const { source } = forge.value.playBuffer({}, { loop: true, playbackRate: 2 });
  assert.deepEqual([source.loop, source.playbackRate.value], [true, 2]);
  assert.match(said(() => audio.setListener([0, NaN, 0], [0, 0, -2])).text, /setListener.*pos needs/);
  assert.deepEqual([ctx.listener.positionY.value, ctx.listener.forwardZ.value], [0, -1]);
  assert.equal(await audio.resume(), false, 'the browser said no');
  audio.dispose();
  assert.ok(source.stopped, 'dispose stops what still plays');
  assert.equal(ctx.closed, undefined, 'a context that was given stays open');
});

test('sound: without an AudioContext nothing plays and nothing throws; a browser that refuses one is named', () => {
  const quiet = createSpatialAudio();
  assert.deepEqual([quiet.supported, quiet.playTone('a', { frequency: 440 }).playing], [false, false]);
  quiet.dispose();
  globalThis.AudioContext = class { constructor() { throw new Error('too many contexts'); } };
  try { assert.match(said(() => createSpatialAudio().playTone('a')).text, /no AudioContext \(too many contexts\)/); } finally { delete globalThis.AudioContext; }
});

test('meshlets: an unknown mode or setting is named, and the mode stays', () => {
  const asset = buildMeshletHierarchy(box), { text, value: r } = said(() => attachMeshletRuntime(null, asset, { vizMode: 'lodz', errorThresholdPx: NaN, castShadows: false }));
  for (const m of [/vizMode needs one of beauty, clusters, lod.*"lod"/, /errorThresholdPx needs/, /"castShadows".*"castShadow"/]) assert.match(text, m);
  assert.deepEqual([r.getState().vizMode, r.getState().errorThresholdPx], [0, 1.5]);
  assert.equal(r.setVizMode('clusters'), 1);
  assert.match(said(() => r.setVizMode('cluster')).text, /"clusters"/);
  assert.equal(r.getState().vizMode, 1);
  assert.match(said(() => attachMeshletRuntime(null, { assets: asset, asset })).text, /"asset".*"assets"/);
  assert.match(said(() => buildMeshletHierarchy(box, { maxLodLevels: 40 })).text, /maxLodLevels needs a number from 1 to 16/);
  assert.match(said(() => evaluateMeshletCutCPU(asset, [{}], {}, { forceLod: 1 })).text, /"forceLod".*"forcedLod"/);
  assert.match(said(() => splitMeshIntoTiles(box, { tile: 2 })).text, /"tile".*"tiles"/);
});
