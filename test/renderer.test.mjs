// The WebGPU renderer on a stand-in for the graphics card: edits, shared materials and textures, settings, loss of the
// card, custom passes and meshlets. test/live-edits.test.mjs covers the same edits through the viewer.
import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { difference, drawnObjects, frameOf } from './helpers/drawn.mjs';
import { createPRNG, createScene, defineMaterial, geom, packCompactScatter } from '../src/index.mjs';
import { normalizeMaterial, stablePickId } from '../src/core/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { packMaterialGpu } from '../src/gpu/material-pack.mjs';
import { attachMeshletRuntime, buildMeshletHierarchy } from '../src/meshlet/index.mjs';
import { assertQuick } from './helpers/quick.mjs';

let texel = 0;
install({ readTexel: () => texel });
const warnings = [];
console.warn = (...a) => { warnings.push(a.join(' ')); };
const warned = (pattern) => assert.ok(warnings.some((w) => pattern.test(w)), `a warning like ${pattern}; got:\n${warnings.slice(-4).join('\n')}`);

const CAMERA = { eye: [4, 3, 20], target: [4, 0, 0] };
const open = async (scene, opts = {}) => {
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ...opts });
  await r.init(canvas()); await r.setScene(scene); await settle(r);
  return r;
};
const frame = (r, time = 0) => r.render(CAMERA, time, { force: true });
/** Draw until pictures and pipelines that were still on their way are there. */
const settle = async (r) => { for (let i = 0; i < 3; i++) { frame(r); await r.whenTexturesReady(); await new Promise((done) => setTimeout(done, 1)); } };
const drawn = async (r) => { await settle(r); log.calls.length = 0; frame(r); await r.pickAt(5, 5, CAMERA); return drawnObjects(log.calls); };

const box = (w = 1) => geom.bevelBox(w, 1, 1, 0.04, 1), BOX = box(), BALL = geom.sphere(0.7, 10, 8);
const skinned = () => { const m = box(), n = m.positions.length / 3; return { ...m, joints: new Uint16Array(n * 4), weights: Float32Array.from({ length: n * 4 }, (_, i) => (i % 4 ? 0 : 1)) }; };
const morphing = () => { const m = box(); return { ...m, morphTargets: [{ positions: m.positions.map((v) => v * 0.5) }, { positions: m.positions.map((v) => -v) }] }; };
const picture = (n, size = 16) => ({ rgba: new Uint8Array(size * size * 4).fill(n), width: size, height: size });
const glow = (n = 1) => defineMaterial(({ uniform, vec3 }) => { let r = uniform('glow', 0.25); for (let i = 1; i < n; i++) r = r.add(uniform(`part${i}`, 0.001)); return { color: vec3(0.5, 0.6, 0.2), roughness: r }; }, { id: 'glow' });
const pose = (x) => Float32Array.from({ length: 16 }, (_, i) => (i % 5 === 0 ? 1 : i === 12 ? x : 0));

// --- one record per object ---

const PICTURES = [40, 80, 120, 160].map((n) => picture(n)), MESHES = [BOX, BALL, box(2), geom.torus(0.6, 0.2, 10, 8)], SKINNED = skinned();
const MATERIALS = () => [
  { id: 'red', color: '#c00' }, { id: 'blue', color: '#00c', baseColorTexture: PICTURES[0] }, { id: 'glass', transmission: 0.9 },
  { id: 'leaf', alphaCutoff: 0.5, doubleSided: true }, { id: 'smoke', opacity: 0.4 }, { ...glow(), id: 'glow' },
];
const copyOf = (o) => ({ ...o, transform: structuredClone(o.transform), ...(typeof o.material === 'object' ? { material: { ...o.material } } : {}) });
const whole = (w) => ({ environment: 'studio', materials: w.materials.map((m) => ({ ...m })), objects: w.objects.map(copyOf), skins: [{ id: 'bones', jointMatrices: w.pose }], lights: w.lights });
const materialOf = (w, o) => (typeof o.material === 'object' ? o.material : w.materials.find((m) => m.id === o.material));

/** Each edit changes the renderer and the plain description `w` in the same way, and returns its name. */
const EDITS = {
  add(r, w, rnd) { const o = newObject(w, rnd); w.objects.push(o); assert.equal(r.addObject(copyOf(o)), true); return `add ${o.id}`; },
  addCharacter(r, w, rnd) { const o = { ...newObject(w, rnd), mesh: SKINNED, material: 'red', skin: 'bones' }; w.objects.push(o); assert.equal(r.addObject(copyOf(o)), true); return `add character ${o.id}`; },
  remove(r, w, rnd) { if (w.objects.length < 3) return ''; const [o] = w.objects.splice(rnd(w.objects.length), 1); w.gone.push(o); assert.equal(r.removeObject(o.id), true); return `remove ${o.id}`; },
  comeBack(r, w) { const o = w.gone.pop(); if (!o) return ''; w.objects.push(o); assert.equal(r.addObject(copyOf(o)), true); return `bring back ${o.id}`; },
  move(r, w, rnd) {
    const moved = w.objects.filter(() => rnd(2)).map((o) => { o.transform = { pos: [rnd(9), rnd(3), 0], rot: [0, rnd(3), 0], scale: [rnd(2) ? 1 : -1, 1, 1] }; return { id: o.id, ...structuredClone(o.transform) }; });
    assert.equal(r.updateTransforms(moved), moved.length); return `move ${moved.map((m) => m.id)}`;
  },
  show(r, w, rnd) { const o = w.objects[rnd(w.objects.length)]; o.visible = rnd(2) === 1; r.setVisible(o.id, o.visible); return `${o.visible ? 'show' : 'hide'} ${o.id}`; },
  mesh(r, w, rnd) { const o = w.objects[rnd(w.objects.length)]; if (o.mesh === SKINNED) return ''; o.mesh = MESHES[rnd(MESHES.length)]; r.setMesh(o.id, o.mesh); return `mesh ${o.id}`; },
  material(r, w, rnd) { const m = w.materials[rnd(2)], patch = { color: [rnd(9) / 9, 0.5, 0.1], roughness: rnd(9) / 9 }; Object.assign(m, patch); r.updateMaterial(m.id, { ...patch }); return `material ${m.id}`; },
  ownMaterial(r, w, rnd) {
    const o = w.objects[rnd(w.objects.length)], patch = { metallic: rnd(9) / 9 };
    const m = materialOf(w, o);
    if (w.objects.filter((x) => materialOf(w, x) === m).length > 1) o.material = { ...m, ...patch, id: `${m.id}/${o.id}` }; else Object.assign(m, patch);
    r.updateMaterial(o.id, patch); return `material of ${o.id}`;
  },
  picture(r, w, rnd) { const m = w.materials[rnd(2)]; m.baseColorTexture = rnd(4) ? PICTURES[rnd(4)] : null; r.setTexture(m.id, 'baseColorTexture', m.baseColorTexture); return `picture ${m.id}`; },
  uniform(r, w, rnd) { const m = w.materials[5], value = rnd(9) / 9; m.uniforms = { glow: value }; assert.equal(r.setUniform('glow', 'glow', value), true); return `glow ${value}`; },
  pose(r, w, rnd) { w.pose = pose(rnd(5)); r.updateSkinMatrices('bones', w.pose); return 'pose'; },
  lights(r, w, rnd) { w.lights = Array.from({ length: rnd(4) }, (_, i) => ({ type: 'point', pos: [i, 2, 0], color: '#fff', intensity: 2 })); r.setLights(w.lights); return `${w.lights.length} lights`; },
};
const newObject = (w, rnd) => { const i = w.next++; return { id: `o${i}`, mesh: MESHES[rnd(MESHES.length)], material: w.materials[rnd(6)].id, transform: { pos: [i, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] }, castShadow: rnd(4) > 0 }; };

test('a scene built by any edits equals the same scene loaded whole', async () => {
  for (let seed = 1; seed <= 10; seed++) {
    const prng = createPRNG(`records ${seed}`), rnd = (n) => Math.floor(prng.next() * n), names = Object.keys(EDITS), done = [];
    const w = { next: 0, objects: [], gone: [], materials: MATERIALS(), pose: pose(0), lights: [] };
    for (let i = 0; i < 5; i++) w.objects.push(newObject(w, rnd));
    w.objects.push({ ...newObject(w, rnd), mesh: SKINNED, material: 'red', skin: 'bones' });
    const live = await open(whole(w));
    log.errors.length = 0;
    for (let i = 0; i < 40; i++) { done.push(EDITS[names[rnd(names.length)]](live, w, rnd)); if (rnd(6) === 0) frame(live); if (rnd(15) === 0) await settle(live); }
    const a = await drawn(live), fresh = await open(whole(w)), b = await drawn(fresh), story = `seed ${seed}: ${done.filter(Boolean).join(', ')}`;
    assert.deepEqual(log.errors, [], story);
    assert.equal(difference(a, b), '', story);
    live.dispose(); fresh.dispose();
  }
});

test('add() refuses an id that is taken and a material that does not exist', async () => {
  const r = await open({ materials: [{ id: 'red' }], objects: [{ id: 'a', mesh: BOX, material: 'red' }] });
  assert.equal(r.addObject({ id: 'a', mesh: BALL }), false);
  warned(/"a".*already/);
  assert.equal(r.addObject({ id: 'b', mesh: BALL, material: 'redd' }), false);
  warned(/unknown material "redd".*"red"/);
  assert.equal(r.addObject({ id: 'b', mesh: BALL, materialIndex: 7 }), false);
  assert.equal(r.addObject({ id: 'b' }), false);
  assert.deepEqual(Object.keys(await drawn(r)), [String(stablePickId('a'))]);
  r.dispose();
});

test('characters added live move with their bones and shapes', async () => {
  const r = await open({ materials: [], objects: [{ id: 'floor', mesh: BOX }], skins: [{ id: 'bones', jointMatrices: pose(0) }] });
  assert.equal(r.addObject({ id: 'hero', mesh: skinned(), skin: 'bones' }), true);
  assert.equal(r.addObject({ id: 'face', mesh: morphing() }), true);
  const look = async (id) => JSON.stringify((await drawn(r))[stablePickId(id)]);
  const hero = await look('hero'), face = await look('face');
  assert.match(hero, /"joints"/);
  assert.equal(r.updateSkinMatrices('hero', pose(3)), true);
  assert.notEqual(await look('hero'), hero, 'by object id');
  const moved = await look('hero');
  r.updateSkinMatrices('bones', pose(4));
  assert.notEqual(await look('hero'), moved, 'by skin id');
  assert.equal(r.updateMorphWeights('face', [0.5, 0]), true);
  assert.notEqual(await look('face'), face);
  assert.equal(r.updateSkinMatrices('nobody', pose(1)), false);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

// --- shared materials and pictures ---

test('a material edit by object id gives that object its own copy', async () => {
  const r = await open({ materials: [{ id: 'red', color: '#f00' }], objects: [{ id: 'a', mesh: BOX, material: 'red' }, { id: 'b', mesh: BOX, material: 'red' }] });
  const color = async (id) => (await drawn(r))[stablePickId(id)].looks[0].material.values.slice(0, 3);
  r.updateMaterial('a', { color: '#00f' });
  assert.deepEqual([await color('a'), await color('b')], [[0, 0, 1], [1, 0, 0]]);
  r.updateMaterial('red', { color: '#0f0' });
  assert.deepEqual([await color('a'), await color('b')], [[0, 0, 1], [0, 1, 0]]);
  r.dispose();
});

test('a material edit changes the scene itself, and loading that scene anew draws the same', async () => {
  const s = createScene('studio'), red = s.addMaterial({ id: 'red', color: '#f00' }), blue = s.addMaterial({ id: 'blue', color: '#00f', name: 'sky' });
  for (const id of ['a', 'b', 'c']) s.add(id, BOX, red);
  s.addScatter('grass', BALL, red, packCompactScatter(Array.from({ length: 3 }, (_, i) => ({ pos: [i, 0, 0], archetypeId: 0, materialId: red })), 3));
  s.add('alone', BALL, blue);
  const r = await open(s), worn = (id) => [...s.objects, ...s.scatterLayers].find((o) => o.id === id);
  const edits = [['a', { roughness: 0.2 }], ['grass', { color: '#0f0' }], ['red', { opacity: 0.5 }], ['alone', { metallic: 1, id: 'new', name: 'sea' }], ['sea', { roughness: 0.7 }], ['a', { transmission: 0.9 }], [0, { color: '#123' }]];
  for (const [ref, patch] of edits) assert.equal(r.updateMaterial(ref, patch), true, String(ref));
  assert.deepEqual([worn('a').material.id, worn('a').layer, worn('a').material.color, worn('grass').material.id], ['red/a', 'glass', '#f00', 'red/grass']);
  assert.deepEqual([worn('b').material, worn('c').material], [s.materials[0], s.materials[0]]);
  assert.deepEqual([worn('alone').material, s.materials[1].roughness], [s.materials[1], 0.7], 'the only wearer needs no copy');
  const whole = await open(s);
  assert.equal(difference(await drawn(r), await drawn(whole)), '');
  assert.deepEqual(log.errors, []);
  r.dispose(); whole.dispose();
});

test('200 chunk swaps and 60 textured swaps leave nothing behind', async () => {
  const r = await open({ materials: [{ id: 'ground' }], objects: [{ id: 'floor', mesh: BOX, material: 'ground' }] });
  const counts = () => { const t = r.getTelemetry(); return { memory: memory(devices.at(-1)), objects: t.objects, batches: t.batches, triangles: t.triangles }; };
  const chunk = (i) => { assert.equal(r.addObject({ id: `chunk${i}`, mesh: geom.sphere(1 + (i % 7) / 10, 12, 10), material: { id: `dirt${i}`, color: '#420' } }), true); };
  const sign = (i) => { assert.equal(r.addObject({ id: `sign${i}`, mesh: BOX, material: { id: `paper${i}`, baseColorTexture: picture(i, 32), emissiveTexture: picture(i + 1, 32) } }), true); };
  const swap = async (from, to) => {
    for (let i = from; i < to; i++) { chunk(i); r.removeObject(`chunk${i - 1}`); frame(r); }
  };
  const swapSigns = async (from, to) => { for (let i = from; i < to; i++) { sign(i); r.removeObject(`sign${i - 1}`); frame(r); if (i % 10 === 0) await settle(r); } };
  chunk(0); sign(0); await swap(1, 9); await swapSigns(1, 5); await settle(r);
  const start = counts();
  await swap(9, 210); await swapSigns(5, 66); await settle(r);
  // Chunk 209 and chunk 8 differ in size, so compare on the same one.
  assert.equal(r.setMesh('chunk209', geom.sphere(1 + (8 % 7) / 10, 12, 10)), true); await settle(r);
  assert.deepEqual(counts(), start);
  assert.deepEqual(log.errors, []);
  assert.deepEqual(r.getLoadErrors(), []);
  r.dispose();
  assert.deepEqual(memory(devices.at(-1)), { buffers: 0, textures: 0, bytes: 0 });
});

test('10,000 objects: moving all, and adding, hiding or removing one, is quick', async (t) => {
  const n = 10000, objects = Array.from({ length: n }, (_, i) => ({ id: `o${i}`, mesh: i % 2 ? BOX : BALL, transform: { pos: [i % 100, 0, Math.floor(i / 100)] } }));
  const r = await open({ materials: [{}], objects });
  const lists = [0, 1].map((y) => objects.map((o, i) => ({ id: o.id, pos: [i % 100, y, Math.floor(i / 100)] })));
  assertQuick(t, {
    frame: () => frame(r),
    move: (i) => { assert.equal(r.updateTransforms(lists[i % 2]), n); },
    add: (i) => { r.addObject({ id: `new${i}`, mesh: BOX }); frame(r); },
    hide: (i) => { r.setVisible('o50', i % 2 === 1); frame(r); },
    remove: (i) => { r.removeObject(`new${i}`); frame(r); },
  }, { move: 9, add: 5, hide: 6, remove: 4 });
  r.dispose();
});

// --- material settings ---

test('setUniform() takes every uniform a material has, and refuses wrong names and values', async () => {
  const r = await open({ materials: [glow(40)], objects: [{ id: 'a', mesh: BOX, material: 'glow' }] });
  const before = JSON.stringify(await drawn(r));
  assert.equal(r.setUniform('glow', 'part39', 0.5), true);
  assert.notEqual(JSON.stringify(await drawn(r)), before, 'the last of 40 arrives');
  assert.equal(r.setUniform('glow', 'glwo', 1), false);
  warned(/glwo.*glow/);
  for (const bad of [NaN, 'bright', [1, 2], null]) assert.equal(r.setUniform('glow', 'glow', bad), false, String(bad));
  assert.equal(r.setUniform('nothing', 'glow', 1), false);
  r.dispose();
});

test('packMaterialGpu writes where the pictures are, and whole settings', () => {
  const out = packMaterialGpu(normalizeMaterial({ color: '#f00', opacity: 0.5, unlit: true }), new Float32Array(40), 0, { images: { layer: 12, flags: 3 } });
  assert.deepEqual([...out.subarray(0, 3)], [1, 0, 0]);
  assert.equal(out[12], 12);
  assert.equal(out[39] & 255, 1 | 2 | 4 | 8);
  assert.equal((out[39] >> 8) / 4095, 2048 / 4095);
});

// --- settings and loss of the card ---

test('everything that was set is still set after the graphics card was lost', async () => {
  const given = { materials: [{ id: 'red', color: '#f00', baseColorTexture: PICTURES[1] }], objects: [{ id: 'a', mesh: BOX, material: 'red' }, { id: 'hero', mesh: skinned(), skin: 'bones' }], skins: [{ id: 'bones', jointMatrices: pose(1) }] };
  let back; const restored = new Promise((done) => { back = done; });
  const r = await open(given, { onDeviceRestored: () => back() });
  r.setEnvironment({ preset: 'sunset', exposure: 2.5, fogDensity: 0.02 });
  r.setLights([{ type: 'point', pos: [0, 3, 0], color: '#f00', intensity: 9 }, { type: 'spot', pos: [2, 3, 0], target: [0, 0, 0], color: '#0f0', intensity: 5 }]);
  r.setAOVMode('normal');
  await r.setTAA(true); await r.setSSR(true, 0.7);
  const passes = [];
  for (const kind of ['Compute', 'Render', 'Shadow', 'Pick']) r[`add${kind}Pass`]({ id: `my${kind}`, wgsl: '@compute fn main(){}', createResources: () => { passes.push(kind); return {}; }, draw() {} });
  const look = async () => { await settle(r); log.calls.length = 0; r._taaIndex = 0; r._prevViewProj = null; frame(r); const f = frameOf(log.calls); await r.pickAt(5, 5, CAMERA); return { objects: drawnObjects(log.calls), settings: f.slice(32, 48).concat(f.slice(64)) }; };
  const before = await look(), old = devices.at(-1);
  old.lose({ reason: 'unknown', message: 'test' });
  await Promise.resolve(); await Promise.resolve();
  assert.equal(r.deviceLost || r.getTelemetry().deviceLost, true);
  // Edits made meanwhile count too.
  r.updateTransform('a', { pos: [2, 0, 0] });
  await restored;
  assert.notEqual(devices.at(-1), old);
  r.updateTransform('a', { pos: [0, 0, 0] });
  const after = await look();
  assert.equal(difference(after.objects, before.objects), '');
  assert.equal(r.lightCount, 2);
  assert.equal(r.environment.exposure, 2.5);
  assert.equal(r.getTelemetry().aovMode, 'normal');
  assert.deepEqual(passes, ['Compute', 'Render', 'Shadow', 'Pick', 'Compute', 'Render', 'Shadow', 'Pick']);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('a scene without an environment does not keep the one before', async () => {
  const r = await open({ environment: { preset: 'night', exposure: 3 }, objects: [{ id: 'a', mesh: BOX }] }, { environment: undefined });
  const night = r.environment;
  await r.setScene({ objects: [{ id: 'a', mesh: BOX }] });
  assert.notDeepEqual(r.environment, night);
  assert.notEqual(r.environment.exposure, 3);
  r.setEnvironment({ fogDensity: 0.5 }); r.setEnvironment({ exposure: 2 });
  assert.deepEqual([r.environment.fogDensity, r.environment.exposure], [0.5, 2], 'setEnvironment() changes only what it names');
  r.dispose();
});

// --- picking and custom passes ---

test('a picked plant names its own layer, however many there are', async () => {
  const layer = (id, n) => ({ id, mesh: BOX, count: n, records: packCompactScatter(Array.from({ length: n }, (_, i) => ({ pos: [i, 0, 0] }))) });
  const r = await open({ objects: [{ id: 'a', mesh: BOX }], scatterLayers: [layer('grass', 5), layer('stones', 3), layer('trees', 7)] });
  log.calls.length = 0; await r.pickAt(5, 5, CAMERA);
  // What the pick shader writes: a fixed start, the low half of the record's third word, and its place in the layer.
  const records = log.calls.filter((c) => c.kind === 'drawIndexedIndirect').map((c) => c.groups[1].entries.map((e) => new Uint32Array(e.resource.buffer.mem.slice().buffer)).find((w) => [5, 3, 7].includes(w.length / 8)));
  assert.equal(records.length, 3);
  for (const words of records) for (const i of [0, words.length / 8 - 1]) {
    texel = 0x100000 + (words[i * 8 + 6] & 0xffff) + i;
    const hit = await r.pickAt(5, 5, CAMERA);
    assert.deepEqual([hit.id, hit.instanceIndex, hit.isScatter], [{ 5: 'grass', 3: 'stones', 7: 'trees' }[words.length / 8], i, true]);
  }
  r.dispose();
});

test('a custom pass can widen the sun shadows and name what it draws', async () => {
  const r = await open({ objects: [{ id: 'a', mesh: BOX }] });
  frame(r);
  assert.equal(r.isInShadowRange([60, 0, 0]), false);
  r.registerShadowBounds('mine', () => ({ center: [60, 0, 0], radius: 5 }));
  r.addPickPass({ id: 'mine', wgsl: '//', draw() {}, resolvePick: (id) => (id === 77 ? { id: 'my thing', objectId: 'my thing' } : null) });
  frame(r);
  assert.equal(r.isInShadowRange([60, 0, 0]), true);
  texel = 77;
  assert.equal((await r.pickAt(5, 5, CAMERA)).id, 'my thing');
  r.unregisterShadowBounds('mine'); r.removeCustomPass('mine'); frame(r);
  assert.equal(r.isInShadowRange([60, 0, 0]), false);
  r.dispose();
});

// --- meshlets ---

const ASSET = buildMeshletHierarchy(geom.sphere(1, 24, 16), { maxLodLevels: 3 });
const indirect = () => log.calls.filter((c) => c.kind === 'drawIndirect');
const bound = (call, at) => call.groups[1].entries.find((e) => e.binding === at).resource;

test('meshlets are drawn, cast shadows, are picked by name, and leave nothing behind', async () => {
  const r = await open({ materials: [{ id: 'red' }], objects: [{ id: 'a', mesh: BOX, material: 'red' }] });
  await r.pickAt(5, 5, CAMERA); // makes the pictures that picking draws into
  log.errors.length = 0;
  const start = memory(devices.at(-1));
  const rt = attachMeshletRuntime(r, ASSET, { id: 'rocks', instances: [{ id: 'rock', pos: [60, 0, 0] }, { pos: [0, 0, 0], color: '#0f0' }], occlusionCulling: true });
  await settle(r); log.calls.length = 0; frame(r);
  assert.equal(indirect().length, 3, 'once on screen and once in each sun shadow map');
  assert.equal(r.isInShadowRange([60, 0, 0]), true);
  const pickIds = new Uint32Array(bound(indirect().at(-1), 4).buffer.mem.slice().buffer);
  texel = pickIds[19];
  const hit = await r.pickAt(5, 5, CAMERA);
  assert.deepEqual([hit.hit, hit.id, hit.runtimeId, hit.instanceIndex], [true, 'rock', 'rocks', 0]);
  rt.updateInstances(Array.from({ length: 900 }, (_, i) => ({ pos: [i, 0, 0] })));
  rt.setCastShadow(false); log.calls.length = 0; frame(r);
  assert.equal(indirect().length, 2, 'Pass-1 main draw (@0) + Pass-2 Hi-Z rescue draw (@16)');
  assert.equal(r.isInShadowRange([60, 0, 0]), false);
  assert.equal((await rt.readStats()).totalClusters, 900 * ASSET.stats.totalMeshlets);
  rt.dispose(); await settle(r);
  assert.deepEqual(memory(devices.at(-1)), start);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('meshlets follow a scene material wherever the renderer keeps it', async () => {
  const r = await open({ objects: [{ id: 'a', mesh: BOX, material: { id: 'own' } }] });
  const rt = attachMeshletRuntime(r, ASSET, { instances: [{ materialIndex: 1 }] });
  const color = async () => {
    await settle(r); log.calls.length = 0; frame(r);
    return { slot: new Uint32Array(bound(indirect().at(-1), 4).buffer.mem.slice().buffer)[18], look: r.sceneMaterial(1)?.look.color };
  };
  await r.setScene({ materials: [{ id: 'red', color: '#f00' }, { id: 'blue', color: '#00f' }], objects: [{ id: 'b', mesh: BOX, material: { id: 'extra' } }, { id: 'a', mesh: BOX, material: 'blue' }] });
  let now = await color();
  assert.equal(now.slot, r.sceneMaterial(1).slot);
  assert.deepEqual([...now.look], [0, 0, 1]);
  await r.setScene({ materials: [{ id: 'x' }], objects: [{ id: 'a', mesh: BOX }] });
  now = await color();
  warned(/no material 1/);
  rt.dispose(); r.dispose();
});

test('meshlets load textures of their own with the loader of the scene, and survive the loss of the card', async () => {
  let back; const restored = new Promise((done) => { back = done; });
  const r = await open({ objects: [{ id: 'a', mesh: BOX }] }, { onDeviceRestored: () => back() });
  const rt = attachMeshletRuntime(r, ASSET, { materials: [{ id: 'paint', color: '#fff', baseColorTexture: PICTURES[2] }, { id: 'stone', texture: 'rock' }] });
  const look = async () => {
    await rt.whenTexturesReady(); await settle(r); log.calls.length = 0; frame(r);
    const call = indirect().at(-1), f = new Float32Array(bound(call, 6).buffer.mem.slice().buffer);
    return { picture: bound(call, 7).tex.content.get(`${f[12]}/0`), flags: f[39], builtIn: f[40 + 12] };
  };
  const first = await look();
  assert.ok(first.picture && first.picture !== 'empty');
  assert.equal(first.flags & (1 | 64 | 128), 1 | 64 | 128, 'it has a colour picture, so the blank others are not read');
  assert.equal(first.builtIn, 1);
  assert.equal(rt.updateMaterial(0, { baseColorTexture: PICTURES[3] }), true);
  const second = await look();
  assert.notEqual(second.picture, first.picture);
  devices.at(-1).lose({ reason: 'unknown', message: 'test' });
  await restored;
  assert.deepEqual(await look(), second);
  assert.deepEqual(rt.getLoadErrors(), []);
  assert.deepEqual(log.errors, []);
  rt.dispose(); r.dispose();
  assert.deepEqual(memory(devices.at(-1)), { buffers: 0, textures: 0, bytes: 0 });
});

// --- shaders that are still being compiled, and what they read ---

test('a new kind of material is compiled once, in the background, and left out until it is there', async () => {
  const r = await open({ objects: [{ id: 'a', mesh: BOX, material: { id: 'red', color: '#c00' } }] }), d = devices.at(-1);
  const made = [], now = [], asked = d.createRenderPipelineAsync, sync = d.createRenderPipeline;
  d.createRenderPipelineAsync = (x) => { made.push(x); return asked(x); };
  d.createRenderPipeline = (x) => { now.push(x); return sync(x); };
  let wanted = 0;
  r.opts.onNeedsFrame = () => { wanted++; };
  assert.equal(r.addObject({ id: 'leaf', mesh: BALL, material: { id: 'leaf', alphaCutoff: 0.5 } }), true);
  assert.equal(r.addObject({ id: 'own', mesh: BALL, material: { ...glow(), id: 'own' } }), true);
  const seen = () => { log.calls.length = 0; frame(r); return Object.keys(drawnObjects(log.calls.filter((c) => c.pass.colorAttachments.length))).map(Number); };
  const ids = ['a', 'leaf', 'own'].map(stablePickId);
  assert.deepEqual(seen(), [ids[0]]);
  assert.deepEqual(seen(), [ids[0]], 'a second frame does not start them again');
  await r.whenTexturesReady();
  assert.deepEqual(seen().sort(), [...ids].sort());
  assert.ok(wanted > 0, 'the owner is told to draw again');
  assert.equal(now.length, 0, 'nothing is compiled in the middle of a frame');
  assert.equal(new Set(made.map((x) => JSON.stringify([x.vertex.module.code, x.vertex.entryPoint, x.fragment?.entryPoint, x.primitive, x.depthStencil, x.fragment?.constants]))).size, made.length);
  const full = made.filter((x) => !x.fragment?.constants);
  assert.ok(full.length <= 5, `${full.length} pipelines for two materials`);
  r.dispose();
});

test('a scene is drawn with the full surface shader until one with only what it uses is there, and that one only ever gains', async () => {
  const r = await open({ environment: { preset: 'coastal', cloudCoverage: 0, fogDensity: 0, shadowStrength: 0 }, materials: [{ id: 'red', color: '#c00' }], objects: [{ id: 'a', mesh: BOX, material: 'red' }] });
  const d = devices.at(-1), asked = d.createRenderPipelineAsync, made = [];
  d.createRenderPipelineAsync = (x) => { made.push(x.fragment?.constants); return asked(x); };
  const uses = () => {
    log.calls.length = 0; frame(r);
    const { constants } = log.calls.find((c) => c.pipeline?.d.fragment?.entryPoint === 'fs_pbr').pipeline.d.fragment;
    return constants ? Object.keys(constants).filter((k) => constants[k]).map((k) => k.slice(3)).join(' ') : 'everything';
  };
  assert.equal(uses(), 'SKY');
  r.setLights([{ type: 'point', pos: [0, 2, 0], color: [1, 1, 1], intensity: 5, range: 9 }]);
  assert.equal(uses(), 'everything', 'the lamp shows at once');
  await r.whenTexturesReady();
  assert.equal(uses(), 'SKY LAMPS');
  r.setLights([]); const before = made.length;
  assert.equal(uses(), 'SKY LAMPS', 'a lamp that goes out builds nothing');
  assert.equal(made.length, before);
  r.updateMaterial('red', { clearcoat: 1, anisotropy: 0.5, baseColorTexture: PICTURES[2] });
  await r.whenTexturesReady(); frame(r); await r.whenTexturesReady();
  assert.equal(uses(), 'SKY LAMPS ANISO COAT PICTURES');
  await r.setScene({ environment: 'studio', objects: [{ id: 'a', mesh: BOX }] }); frame(r); await r.whenTexturesReady();
  assert.match(uses(), /^STUDIO BOXES/, 'a new scene starts again');
  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('a shader that does not compile is reported once, and the rest is drawn', async () => {
  const r = await open({ objects: [{ id: 'a', mesh: BOX, material: { id: 'red', color: '#c00' } }] }), d = devices.at(-1), asked = d.createRenderPipelineAsync;
  const errors = [], error = console.error;
  console.error = (...a) => { errors.push(a.join(' ')); };
  try {
    d.createRenderPipelineAsync = async (x) => { if (x.vertex.entryPoint === 'vs_glass') throw new Error('no room'); return asked(x); };
    r.addObject({ id: 'pane', mesh: BALL, material: { id: 'pane', transmission: 1 } });
    for (let i = 0; i < 4; i++) { frame(r); await r.whenTexturesReady(); }
    assert.equal(errors.filter((e) => /The shader "g[FB]" does not compile, so what it draws is left out: no room/.test(e)).length, 2);
    log.calls.length = 0; frame(r);
    assert.deepEqual(Object.keys(drawnObjects(log.calls)).map(Number), [stablePickId('a')]);
  } finally { console.error = error; }
  r.dispose();
});

test('the reach of the sun shadows changes smoothly with the size of the scene and the distance', async () => {
  const at = (x) => ({ id: 'far', mesh: BOX, transform: { pos: [x, 0, 0] } });
  const r = await open({ objects: [{ id: 'a', mesh: BOX }, at(0)] });
  const look = (x, distance) => {
    r.updateTransform('far', { pos: [x, 0, 0] });
    r.render({ eye: [0, 0, distance], target: [0, 0, 0] }, 0, { force: true });
    assert.equal(r.isInShadowRange([0, 0, 0]), true, `what the camera looks at has a shadow (scene ${x}, distance ${distance})`);
    const { center, radius } = r._shadowArea;
    return [...center, radius];
  };
  const smooth = (name, values, f) => { let last = null; for (const v of values) { const now = f(v); if (last) assert.ok(Math.hypot(...now.map((n, k) => n - last[k])) < 3, `${name} ${v}: ${last.map(Math.round)} -> ${now.map(Math.round)}`); last = now; } };
  const steps = (from, to, by) => Array.from({ length: (to - from) / by + 1 }, (_, i) => from + i * by);
  for (const distance of [4, 30, 100]) smooth(`scene, seen from ${distance},`, steps(0, 500, 1), (x) => look(x, distance));
  for (const x of [0, 100, 220, 400]) smooth(`distance, scene ${x},`, steps(1, 110, 0.2), (distance) => look(x, distance));
  r.setEnvironment({ shadowRange: 20 });
  look(400, 10);
  r.dispose();
});

test('pictures can use the second UV set, and scatter has vertex colours', async () => {
  const n = BOX.positions.length / 3, uvs1 = Float32Array.from({ length: n * 2 }, (_, i) => i + 0.5), mesh = { ...BOX, uvs1, colors: new Float32Array(n * 3).fill(0.2) };
  const r = await open({
    materials: [{ id: 'm', baseColorTexture: picture(9), occlusionTexture: { ...picture(8), texCoord: 1 }, emissiveTexture: { ...picture(7), texCoord: 1 } }],
    objects: [{ id: 'a', mesh, material: 'm' }, { id: 'b', mesh: BALL, material: 'm' }],
    scatterLayers: [{ id: 'grass', mesh, material: 'm', count: 1, records: packCompactScatter([{ pos: [0, 0, 0] }]), maxDistance: 12 }],
  });
  log.calls.length = 0; frame(r);
  const main = log.calls.filter((c) => c.pipeline.d.fragment?.entryPoint === 'fs_pbr');
  assert.equal(main.length, 3);
  const extras = (c, v) => { const { buffer, offset } = c.vertexBuffers[1], st = c.pipeline.d.vertex.buffers[1].arrayStride, at = offset + (v + (c.args[3] ?? 0)) * st; return new DataView(buffer.mem.buffer, at, st); };
  const a = main.find((c) => c.kind === 'drawIndexed' && extras(c, 0).getUint8(0) === 51);
  assert.deepEqual([extras(a, 3).getFloat32(4, true), extras(a, 3).getFloat32(8, true)], [6.5, 7.5]);
  const b = main.find((c) => c.kind === 'drawIndexed' && c !== a);
  assert.deepEqual([extras(b, 5).getFloat32(4, true), extras(b, 5).getUint8(0)], [Math.fround(BALL.uvs[10]), 255], 'a mesh without a second set uses its first');
  const ext = main[0].groups[0].entries.find((e) => e.binding === 17).resource.buffer;
  assert.equal(new Float32Array(ext.mem.buffer)[7], 8 | 16);

  const grass = main.find((c) => c.kind === 'drawIndexedIndirect');
  assert.equal(extras({ ...grass, args: [] }, 0).getUint8(0), 51);
  const shadow = log.calls.find((c) => c.pipeline.d.vertex.entryPoint === 'vs_shadow_scatter'), cull = shadow.groups[1].entries[1].resource.buffer;
  assert.equal(new Float32Array(cull.mem.buffer)[31], 12, 'the shadow pass knows how far away the layer ends');
  assert.match(shadow.pipeline.d.vertex.module.code, /u_cull\.cam\.w>0\.0&&distance\(/);
  r.dispose();
});

test('meshlets say which settings of a material they cannot follow', async () => {
  const r = await open({ materials: [{ id: 'm', baseColorTexture: { ...picture(9), texCoord: 1 } }], objects: [{ id: 'a', mesh: BOX, material: 'm' }] });
  const asset = buildMeshletHierarchy(geom.sphere(1, 24, 16)), instances = [{ id: 'x', asset: 0, pos: [0, 0, 0] }];
  const scenes = attachMeshletRuntime(r, asset, { id: 'of-scene', instances }), own = attachMeshletRuntime(r, asset, { id: 'of-own', instances, materials: [{ id: 'turned', uvRotation: 1 }] });
  warned(/"of-scene": material "m" reads the second UV set/);
  warned(/"of-own": material "turned" moves, turns or clamps/);
  log.calls.length = 0; frame(r);
  const code = log.calls.find((c) => c.pipeline.d.fragment?.entryPoint === 'fs_meshlet').pipeline.d.fragment.module.code;
  assert.match(code, /return matUv\(uv,us,mid/, 'a scene material is turned and wrapped as on other objects');
  scenes.dispose(); own.dispose();
  r.dispose();
});
