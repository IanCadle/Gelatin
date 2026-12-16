// What the WebGPU renderer, the viewer and meshlets do at bad moments: a graphics card lost during edits and loads,
// dispose() during loading, textures the caller frees, camera jumps, hidden elements and nonsense values.
import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, devices, install, log, makeDevice, memory } from './helpers/fake-gpu.mjs';
import { drawnObjects } from './helpers/drawn.mjs';
import { createScene, defineMaterial, geom, mountViewer, packCompactScatter } from '../src/index.mjs';
import { stablePickId } from '../src/core/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { attachMeshletRuntime, buildMeshletHierarchy } from '../src/meshlet/index.mjs';

install();
const said = [];
console.warn = console.error = (...a) => { said.push(a.map((x) => x?.message ?? x).join(' ')); };
const warned = (pattern) => assert.ok(said.some((w) => pattern.test(w)), `a message like ${pattern}; got:\n${said.slice(-4).join('\n')}`);
test.beforeEach(() => { log.errors.length = said.length = 0; });

const CAMERA = { eye: [4, 3, 20], target: [4, 0, 0] }, BALL = geom.sphere(0.7, 10, 8), ASSET = buildMeshletHierarchy(geom.sphere(1, 24, 18));
const tick = (ms = 1) => new Promise((r) => setTimeout(r, ms));
const frame = (r, camera = CAMERA) => r.render(camera, 0, { force: true });
const settle = async (r) => { for (let i = 0; i < 3; i++) { frame(r); await r.whenTexturesReady(); await tick(); } };
const open = async (scene, opts = {}) => {
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ...opts });
  await r.init(canvas()); await r.setScene(scene); await settle(r);
  return r;
};
const drawn = (r) => { log.calls.length = 0; frame(r); return drawnObjects(log.calls); };
const lose = async () => { devices.at(-1).lose({ reason: 'unknown', message: 'test' }); await tick(0); };
const one = (material = { color: '#f00' }, more = {}) => ({ objects: [{ id: 'a', mesh: BALL, material, ...more }] });
const picture = (n) => ({ rgba: new Uint8Array(16 * 16 * 4).fill(n), width: 16, height: 16 });
const onCard = (device = devices.at(-1), usage = 1 | 4) => device.createTexture({ size: [16, 16], format: 'rgba8unorm', usage });

test('a line strip is drawn without a mistake', async () => {
  const r = await open(one(undefined, { mesh: { ...geom.sphere(1, 6, 4), topology: 'line-strip' } }));
  frame(r);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('dispose() while the renderer starts leaves nothing on the graphics card, and init() says so', async () => {
  let early = 0;
  for (let wait = 0; wait < 80; wait += 2) {
    // Every second time on a device of the caller, which dispose() leaves running.
    const device = wait % 4 ? makeDevice() : null;
    const r = new WebGpuCinemaRenderer(device ? { gpu: { adapter: {}, device } } : {}), count = devices.length, starting = r.init(canvas()).then(() => '', (e) => e.message);
    for (let i = 0; i < wait; i++) await Promise.resolve();
    r.dispose();
    const why = await starting;
    if (why) { early++; assert.match(why, /disposed while it was starting/); }
    await tick(5);
    for (const d of device ? [device] : devices.slice(count)) assert.equal(memory(d).bytes, 0, `disposed after ${wait} steps`);
  }
  assert.ok(early > 0);
});

test('a card lost while the renderer starts is replaced', async () => {
  for (let wait = 0; wait < 60; wait += 3) {
    const r = new WebGpuCinemaRenderer(), starting = r.init(canvas()), count = devices.length;
    for (let i = 0; i < wait; i++) await Promise.resolve();
    devices[count]?.lose({ reason: 'unknown', message: 'test' });
    await starting; await r.setScene(one()); await settle(r);
    assert.equal(Object.keys(drawn(r)).length, 1);
    assert.deepEqual(log.errors, [], `lost after ${wait} steps`);
    r.dispose();
  }
});

test('a size, a scene and a custom pass given while the card is lost are there on the next one', async () => {
  const r = await open(one());
  let restored = 0; r.opts.onDeviceRestored = () => { restored++; };
  await lose();
  r.resize(200, 100);
  const made = [];
  r.addRenderPass({ id: 'mine', wgsl: '//', createResources: () => { made.push(devices.at(-1)); return {}; }, draw() {} });
  const loading = r.setScene({ objects: [{ id: 'new', mesh: BALL }, { id: 'next', mesh: BALL }] });
  r.resize(120, 80);
  await r.whenTexturesReady();
  assert.equal(restored, 1, 'whenTexturesReady() waits for the next card');
  await loading;
  assert.deepEqual([r.width, r.height], [120, 80]);
  assert.deepEqual(Object.keys(drawn(r)).sort(), ['new', 'next'].map((id) => String(stablePickId(id))).sort());
  assert.deepEqual(made, [devices.at(-1)]);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('a card lost while pictures load, and again while it is replaced, mixes nothing of two cards', async () => {
  const r = await open(one({ id: 'm', baseColorTexture: picture(40) }));
  for (let i = 0; i < 3; i++) {
    r.setTexture('m', 'baseColor', picture(80 + i));
    await lose();
    r.addObject({ id: `o${i}`, mesh: BALL, material: 'm' }); r.setTAA(i % 2 === 0);
    if (i === 1) { await tick(); await lose(); }
    await r.whenTexturesReady();
  }
  assert.equal(r.getTelemetry().deviceLost, false);
  await settle(r);
  assert.equal(Object.keys(drawn(r)).length, 4);
  assert.deepEqual(log.errors, []);
  r.dispose();
  for (const d of devices.slice(-4)) assert.equal(memory(d).bytes, 0);
});

test('whenTexturesReady() waits for a picture that began to load for the scene before', async () => {
  let arrive; const real = globalThis.createImageBitmap, realFetch = globalThis.fetch;
  globalThis.fetch = () => new Promise((r) => { arrive = () => r({ ok: true, status: 200, blob: async () => ({}) }); });
  globalThis.createImageBitmap = async () => ({ width: 16, height: 16, close() {} });
  try {
    const r = new WebGpuCinemaRenderer({ environment: 'studio' });
    await r.init(canvas());
    await r.setScene(one({ baseColorTexture: 'http://x.test/a.png' }));
    await r.setScene(one({ baseColorTexture: 'http://x.test/a.png' }));
    let ready = false; const waiting = r.whenTexturesReady().then(() => { ready = true; });
    await tick(5);
    assert.equal(ready, false);
    arrive(); await waiting;
    r.dispose();
  } finally { globalThis.createImageBitmap = real; globalThis.fetch = realFetch; }
});

test('a picture from a file is not fetched again, and keeps the colour of its see-through texels', async () => {
  const real = globalThis.createImageBitmap, asked = [];
  globalThis.createImageBitmap = async (_, how) => { asked.push(how); return { width: 16, height: 16, close() {} }; };
  try {
    const r = await open(one({ id: 'm', baseColorTexture: { bytes: new Uint8Array(40), url: 'gone.png' } }));
    assert.deepEqual(asked, [{ premultiplyAlpha: 'none', colorSpaceConversion: 'none' }]);
    r.dispose();
  } finally { globalThis.createImageBitmap = real; }
});

test('a texture of a lost graphics card is refused by name, and a new one works', async () => {
  const r = await open(one({ id: 'm' }));
  r.setTexture('m', 'baseColorTexture', onCard()); await settle(r);
  await lose(); await r.whenTexturesReady(); await settle(r);
  assert.deepEqual(log.errors, []);
  warned(/baseColorTexture.*"m".*another graphics device/);
  assert.equal(r.getLoadErrors().length, 1);
  assert.equal(r.setTexture('m', 'baseColorTexture', onCard()), true);
  await settle(r);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('the caller can destroy its texture after giving it to a material', async () => {
  const r = await open(one({ id: 'm' })), given = onCard();
  r.setTexture('m', 'baseColorTexture', given); await settle(r);
  given.destroy();
  for (let i = 0; i < 40; i++) r.addObject({ id: `p${i}`, mesh: BALL, material: { id: `p${i}`, baseColorTexture: picture(i) } });
  await settle(r); // more layers: the arrays are made again
  assert.deepEqual(log.errors, []);
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('depth of another view or of before a camera jump hides nothing', async () => {
  const r = await open(one()), valid = [];
  r.requestDepthResolve(true);
  r.addComputePass({ id: 'look', wgsl: '//', dispatch() { valid.push(r.hasValidPrevDepth()); } });
  const at = (x) => ({ eye: [x, 0, 20], target: [x, 0, 0] });
  frame(r, at(0)); frame(r, at(0)); valid.length = 0;
  frame(r, at(0.5)); frame(r, at(100)); frame(r, at(100));
  assert.deepEqual(valid.splice(0), [true, false, true]);
  r.renderToTexture({ eye: [100, 0, -20], target: [100, 0, 0] }, 0, { width: 32, height: 32 });
  frame(r, at(100)); frame(r, at(100));
  assert.deepEqual(valid, [false, true]);
  r.dispose();
});

test('meshlets ask for a new picture after each change', async () => {
  const r = await open(one()), rt = attachMeshletRuntime(r, ASSET, { instances: [{ pos: [0, 0, 0] }], materials: [{ color: '#fff' }] });
  await settle(r);
  let asked = 0; r.opts.onNeedsFrame = () => { asked++; };
  const edits = {
    updateInstances: [[{ pos: [1, 0, 0] }]], updateMaterial: [0, { color: '#0f0' }], setVizMode: ['lod'], setErrorThreshold: [3], setConeCull: [false], setFrustumCull: [false],
    setLodCut: [false], setForcedLod: [1], setCastShadow: [false], setOcclusionCulling: [true],
  };
  for (const [name, args] of Object.entries(edits)) { asked = 0; rt[name](...args); assert.ok(asked, name); }
  rt.dispose(); r.dispose();
});

test('a meshlet runtime whose passes were removed does not remove those of the next one', async () => {
  const r = await open(one()), first = attachMeshletRuntime(r, ASSET, { id: 'rocks' });
  r.clearCustomPasses();
  const second = attachMeshletRuntime(r, ASSET, { id: 'rocks' }), count = r.getTelemetry().customPasses;
  assert.equal(first.getState().attached, false);
  first.dispose();
  assert.equal(r.getTelemetry().customPasses, count);
  second.dispose(); await settle(r);
  assert.deepEqual(log.errors, []);
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('only a meshlet shader whose materials have holes may discard, also when a material changes later', async () => {
  const r = await open({ materials: [{ id: 'solid' }], objects: [{ id: 'a', mesh: BALL, material: 'solid' }] }), instances = [{ materialIndex: 0 }];
  const scenes = attachMeshletRuntime(r, ASSET, { id: 'of-scene', instances }), own = attachMeshletRuntime(r, ASSET, { id: 'of-own', instances, materials: [{ color: '#fff' }] });
  const discards = () => [scenes, own].map((rt) => r._passes.render.get(`${rt.id}-draw`).desc.wgsl.includes('discard'));
  await settle(r); assert.deepEqual(discards(), [false, false]);
  r.updateMaterial('solid', { alphaCutoff: 0.5 }); own.updateMaterial(0, { alphaCutoff: 0.5 });
  await settle(r); assert.deepEqual(discards(), [true, true]);
  r.updateMaterial('solid', { alphaCutoff: 0 }); own.updateMaterial(0, { alphaCutoff: 0 });
  await settle(r); assert.deepEqual(discards(), [false, false]);
  assert.deepEqual(log.errors, []);
  scenes.dispose(); own.dispose(); r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('meshlets take the shader and the sides of materials that come with later instances, also while the card is lost', async () => {
  const field = defineMaterial(({ vec3 }) => ({ color: vec3(1, 0, 0) }));
  const r = await open({ materials: [{ id: 'plain' }, { ...field, id: 'f', doubleSided: true }], objects: [{ id: 'a', mesh: BALL, material: 'plain' }] });
  const rt = attachMeshletRuntime(r, ASSET), look = () => { const { cullMode, wgsl } = r._passes.render.get(`${rt.id}-draw`).desc; return [cullMode, wgsl !== plain]; };
  const plain = r._passes.render.get(`${rt.id}-draw`).desc.wgsl;
  assert.deepEqual(look(), ['back', false]);
  rt.updateInstances([{ materialIndex: 1 }]); await settle(r);
  assert.deepEqual(look(), ['none', true]);
  rt.updateInstances([{ materialIndex: 0 }]);
  assert.deepEqual(look(), ['back', false]);
  await lose();
  rt.updateInstances([{ materialIndex: 1 }]);
  const late = attachMeshletRuntime(r, ASSET, { id: 'late', instances: [{ materialIndex: 1 }] });
  await r.whenTexturesReady(); await settle(r);
  assert.deepEqual(look(), ['none', true]);
  assert.equal(late.getState().attached, true);
  assert.deepEqual(log.errors, []);
  rt.dispose(); late.dispose(); r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('a meshlet instance that names its material by id is told to use its place', async () => {
  const r = await open(one()), rt = attachMeshletRuntime(r, ASSET, { instances: [{ materialId: 'red' }] });
  warned(/place in the list, not by "red"/);
  rt.dispose(); r.dispose();
});

test('buildMeshletHierarchy() says what it leaves out', () => {
  buildMeshletHierarchy({ ...BALL, colors: new Float32Array(BALL.positions.length).fill(1), morphTargets: [{ positions: BALL.positions }] });
  warned(/meshlets have no vertex colours or morph targets/);
});

test('sun shadows reach the top of scattered plants that stand on their origin, also after their mesh grew', async () => {
  const at = (h) => { const m = geom.bevelBox(0.1, h, 0.1, 0.01, 1); return m.positions.map((v, i) => (i % 3 === 1 ? v + h / 2 : v)); };
  const mesh = { ...geom.bevelBox(0.1, 4, 0.1, 0.01, 1), positions: at(4) };
  const r = await open({ objects: [{ id: 'a', mesh, material: {}, visible: false }], scatterLayers: [{ id: 'reed', mesh, count: 1, records: packCompactScatter([{ pos: [0, 0, 0], scale: 2 }]) }] });
  assert.ok(r._world.shadowBox().hi[1] >= 8);
  mesh.positions = at(20); r.setMesh('a', mesh);
  assert.ok(r._world.shadowBox().hi[1] >= 40);
  r.dispose();
});

test('a mesh that got more morph targets since it was loaded gives back only the room it had', async () => {
  const morphing = (n) => ({ ...geom.sphere(0.7, 10, 8), morphTargets: Array.from({ length: n }, (_, k) => ({ positions: new Float32Array(BALL.positions.length).fill(k + 1) })) });
  const grows = morphing(1), other = morphing(3), r = await open({ objects: [{ id: 'a', mesh: grows, morphWeights: [1] }, { id: 'b', mesh: other, morphWeights: [1, 1, 1] }] });
  const before = JSON.stringify(drawn(r)[stablePickId('b')]);
  grows.morphTargets.push({ positions: new Float32Array(BALL.positions.length).fill(9) });
  assert.equal(r.setMesh('a', grows), true);
  r.addObject({ id: 'c', mesh: morphing(2), morphWeights: [1, 1] });
  assert.equal(JSON.stringify(drawn(r)[stablePickId('b')]), before);
  r.dispose();
});

test('a mesh whose indices point past its vertices is reported', async () => {
  const r = await open(one());
  r.setMesh('a', { positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 9] });
  warned(/3 vertices uses vertex 9/);
  r.dispose();
});

test('a character that was hidden while buffers grew is drawn when it is shown again', async () => {
  const n = BALL.positions.length / 3, mesh = { ...BALL, joints: new Uint16Array(n * 4), weights: Float32Array.from({ length: n * 4 }, (_, i) => Number(i % 4 === 0)) };
  for (const others of [1, 0]) { // with and without another character on screen
    const character = (id) => ({ id, mesh, skin: { jointMatrices: new Float32Array(64 * 16).fill(0.5) } });
    const r = await open({ objects: [character('hero'), ...(others ? [character('friend')] : []), { id: 'a', mesh: BALL }] });
    r.setVisible('hero', false); frame(r);
    for (let i = 0; i < 100; i++) r.addObject(others ? character(`c${i}`) : { id: `b${i}`, mesh: BALL });
    frame(r);
    r.setVisible('hero', true); frame(r);
    assert.deepEqual(log.errors, []);
    r.dispose();
  }
});

test('updateMorphWeights() refuses what is not a list of finite numbers', async () => {
  const mesh = { ...BALL, morphTargets: [{ positions: BALL.positions.map((v) => v * 0.5) }] };
  const r = await open(one({}, { mesh, morphWeights: [0.25] }));
  for (const bad of [[NaN], null, 1, ['x']]) assert.equal(r.updateMorphWeights('a', bad), false);
  warned(/finite numbers/);
  assert.equal(r.updateMorphWeights('a', [1]), true);
  r.dispose();
});

test('a material that cannot be drawn as asked says so', async () => {
  const field = defineMaterial(({ vec3 }) => ({ color: vec3(1, 0, 0) }));
  const r = await open(one({ ...field, transmission: 0.9, id: 'window' }));
  warned(/glass cannot be drawn with a defineMaterial\(\) shader.*"window"/);
  r.addObject({ id: 'wire', mesh: { ...BALL, topology: 'line-list' }, material: { ...field, id: 'f' } }); frame(r);
  warned(/"wire": lines and points cannot be drawn with a defineMaterial/);
  r.addObject({ id: 'faint', mesh: { ...BALL, topology: 'line-list' }, material: { id: 'g', opacity: 0.3 } }); frame(r);
  assert.equal(said.some((w) => /"faint": lines and points are always drawn solid/.test(w)), false, 'translucent lines are now natively supported');
  r.addObject({ id: 'glassLine', mesh: { ...BALL, topology: 'line-list' }, material: { id: 'gl', transmission: 0.9 } }); frame(r);
  warned(/"glassLine": lines and points are always drawn solid/);
  r.dispose();
});

test('a picture larger than the card can draw is made as large as it can', async () => {
  const r = await open(one());
  r.resize(9000, 20); assert.deepEqual([r.width, r.height], [8192, 20]); warned(/9000 x 20/);
  r.resize(0, NaN); assert.deepEqual([r.width, r.height], [1, 1]);
  frame(r);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('an element that is hidden keeps the size of its picture', async () => {
  const c = canvas(); let shown = true, resized;
  c.getBoundingClientRect = () => ({ left: 0, top: 0, width: c.clientWidth, height: c.clientHeight });
  for (const [key, size] of [['clientWidth', 320], ['clientHeight', 180]]) Object.defineProperty(c, key, { get: () => (shown ? size : 0) });
  globalThis.ResizeObserver = class { constructor(f) { resized = f; } observe() {} disconnect() {} };
  const s = createScene('studio'); s.add('a', BALL, { color: '#f00' });
  const v = await mountViewer(c, s, { preferredBackend: 'webgpu', strictBackend: true, continuous: false });
  const size = [v.renderer.width, v.renderer.height];
  shown = false; resized?.(); await tick(300);
  assert.deepEqual([v.renderer.width, v.renderer.height], size);
  v.dispose(); delete globalThis.ResizeObserver;
});
