// The rule: a scene loaded whole and the same scene built by live edits give the same data on the graphics card.
// Random edits run on a viewer and on a plain list; the list is then loaded into a fresh viewer, and what each
// object draws is compared. Runs on stand-ins for WebGPU and WebGL 2, so it needs no browser.
import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log, devices, memory } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { difference, drawnObjects, drawnObjectsGl, frameOf, frameOfGl } from './helpers/drawn.mjs';
import { mountViewer, geom, mat4, packCompactScatter, defineMaterial, createPRNG } from '../src/index.mjs';

let texel = 0;
install({ readTexel: () => texel });
globalThis.requestAnimationFrame = (f) => setTimeout(() => f(performance.now()), 4);
globalThis.cancelAnimationFrame = clearTimeout;
console.warn = () => {};

const BACKENDS = {
  webgpu: {
    canvas, reset: () => { log.calls.length = log.errors.length = 0; }, drawn: () => drawnObjects(log.calls), frame: () => frameOf(log.calls), errors: () => log.errors, calls: () => log.calls.length,
    point: (_, id) => { texel = id; }, memory: () => memory(devices.at(-1)),
  },
  webgl2: {
    canvas: webgl2Canvas, reset: (c) => { c.gl.calls.length = c.gl.errors.length = 0; }, drawn: (c) => drawnObjectsGl(c.gl.calls), frame: (c) => frameOfGl(c.gl.calls), errors: (c) => c.gl.errors, calls: (c) => c.gl.calls.length,
    point: (c, id) => { c.gl.readTexel = () => id; }, memory: (c) => { const m = {}; for (const r of c.gl.live) m[r.kind] = (m[r.kind] ?? 0) + 1; return m; },
  },
};

const image = (n) => ({ rgba: new Uint8Array(16 * 16 * 4).fill(n * 40 + 15), width: 16, height: 16 });
const IMAGES = [1, 2, 3, 4].map(image);
const skinned = () => { const m = geom.bevelBox(1, 2, 1, 0.04, 1), n = m.positions.length / 3; return { ...m, joints: new Uint16Array(n * 4), weights: Float32Array.from({ length: n * 4 }, (_, i) => (i % 4 ? 0 : 1)) }; };
const MESHES = [geom.bevelBox(1, 1, 1, 0.04, 1), geom.sphere(0.7, 10, 8), geom.cylinder(0.4, 0.4, 1.5, 10), geom.torus(0.6, 0.2, 10, 8), geom.bevelBox(2, 0.5, 0.5, 0.04, 1)];
const SKINS = [skinned(), skinned()];
const field = defineMaterial(({ uniform, vec3 }) => ({ color: vec3(0.5, 0.6, 0.2), roughness: uniform('glow', 0.25) }), { name: 'field' });
const MATERIALS = () => [
  { id: 'plain', color: '#c04020', roughness: 0.4 }, { id: 'metal', color: '#8090a0', metallic: 1, roughness: 0.2 },
  { id: 'glass', color: '#ffffff', transmission: 0.9 }, { id: 'faded', color: '#20c040', opacity: 0.5, transparent: true },
  { id: 'cut', color: '#ffffff', alphaCutoff: 0.5 }, { id: 'photo', color: '#ffffff', baseColorTexture: IMAGES[0] }, { ...field, id: 'field' },
];
const scatter = () => ({ id: 'grass', mesh: geom.bevelBox(0.1, 0.5, 0.1, 0.01, 1), materialIndex: 0, count: 4, records: packCompactScatter([0, 1, 2, 3].map((i) => ({ pos: [i, 0, 2], scale: 1 + i / 4, materialId: i % 2 }))) });
const skins = () => [{ jointMatrices: Float32Array.from({ length: 32 }, (_, i) => (i % 16 % 5 === 0 ? 1 : 0)) }];

const copy = (o) => ({ ...o, transform: structuredClone(o.transform) });
const sceneOf = (w) => ({ environment: { preset: 'studio' }, objects: w.objects.map(copy), materials: w.materials.map((m) => ({ ...m })), scatterLayers: w.scatter ? [w.scatter] : [], skins: skins() });

/** The same edit on the viewer and on the list. Each returns a line for the failure message. */
const EDITS = {
  add: (v, w, r) => { const o = thing(w, r, MESHES); w.objects.push(o); v.add(copy(o)); return `add ${o.id} ${o.material}`; },
  addSkinned: (v, w, r) => { const o = { ...thing(w, r, SKINS), material: 'plain', skinIndex: 0 }; w.objects.push(o); v.add(copy(o)); return `add skinned ${o.id}`; },
  addMaterial: (v, w, r) => { const m = { id: `new${w.next}`, color: [r.next(), 0.5, 0.2], roughness: 0.3 }, o = { ...thing(w, r, MESHES), material: m.id }; w.materials.push(m); w.objects.push(o); v.add({ ...copy(o), material: { ...m } }); return `add ${o.id} with new material`; },
  remove: (v, w, r) => { if (w.objects.length < 2) return ''; const [o] = w.objects.splice(pick(r, w.objects.length), 1); v.remove(o.id); return `remove ${o.id}`; },
  move: (v, w, r) => { const o = w.objects[pick(r, w.objects.length)], t = { pos: [r.next() * 9, r.next(), 0], rot: [0, r.next(), 0], scale: [1 + r.next(), 1, 1] }; o.transform = t; v.updateTransform(o.id, structuredClone(t)); return `move ${o.id}`; },
  mirror: (v, w, r) => { const o = w.objects[pick(r, w.objects.length)], t = { pos: [1, 2, 3], rot: [0, 0, 0], scale: [-1, 1, 1] }; o.transform = t; v.updateTransform(o.id, structuredClone(t)); return `mirror ${o.id}`; },
  hide: (v, w, r) => { const o = w.objects[pick(r, w.objects.length)]; o.visible = r.next() < 0.5; v.setVisible(o.id, o.visible); return `${o.visible ? 'show' : 'hide'} ${o.id}`; },
  setMesh: (v, w, r) => { const o = w.objects[pick(r, w.objects.length)]; o.mesh = o.mesh.joints ? SKINS[pick(r, 2)] : MESHES[pick(r, MESHES.length)]; v.setMesh(o.id, o.mesh); return `setMesh ${o.id} ${MESHES.indexOf(o.mesh)}`; },
  updateMaterial: (v, w, r) => { const m = w.materials[pick(r, 2)], p = { color: [r.next(), r.next(), r.next()], roughness: r.next() }; Object.assign(m, p); v.updateMaterial(m.id, { ...p }); return `updateMaterial ${m.id}`; },
  setTexture: (v, w, r) => { const m = w.materials[[0, 1, 5][pick(r, 3)]]; m.baseColorTexture = IMAGES[pick(r, IMAGES.length)]; v.setTexture(m.id, 'baseColor', m.baseColorTexture); return `setTexture ${m.id} ${IMAGES.indexOf(m.baseColorTexture)}`; },
  setUniform: (v, w, r) => { const m = w.materials[6], glow = r.next(); m.uniforms = { glow }; v.setUniform(m.id, { glow }); return `setUniform ${glow}`; },
};
const pick = (r, n) => Math.floor(r.next() * n);
const thing = (w, r, meshes) => { const i = w.next++; return { id: `o${i}`, mesh: meshes[pick(r, meshes.length)], material: w.materials[pick(r, 7)].id, transform: { pos: [i, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] }, visible: true }; };

async function look(b, scene, edit = async () => {}) {
  const c = b.canvas(), v = await mountViewer(c, scene, { preferredBackend: b === BACKENDS.webgpu ? 'webgpu' : 'webgl2', strictBackend: true, continuous: false, paused: true, autoFrame: false, camera: { eye: [4, 3, 20], target: [4, 0, 0] } });
  b.reset(c);
  try {
    await edit(v, c); const errors = [...b.errors(c)]; b.reset(c);
    await v.whenReady?.(); await v.advance(1 / 60); await new Promise((r) => setTimeout(r, 1)); b.reset(c);
    await v.advance(1 / 60); await v.pickAt(5, 5);
    return { drawn: b.drawn(c), frame: b.frame(c), errors: [...errors, ...b.errors(c)] };
  } finally { v.dispose(); }
}

async function compare(backend, edits, { seeds = 4, steps = 14, withScatter = false } = {}) {
  const b = BACKENDS[backend];
  for (let seed = 1; seed <= seeds; seed++) {
    const r = createPRNG(`${edits}${seed}`), w = { next: 0, objects: [], materials: MATERIALS(), scatter: withScatter && scatter() }, done = [];
    for (let i = 0; i < 4; i++) w.objects.push(thing(w, r, MESHES));
    if (edits.includes('addSkinned')) w.objects.push({ ...thing(w, r, SKINS), material: 'plain', skinIndex: 0 });
    const start = sceneOf(w);
    const live = await look(b, start, async (v) => { for (let i = 0; i < steps; i++) { done.push(EDITS[edits[pick(r, edits.length)]](v, w, r)); if (i % 5 === 4) await v.advance(0); } });
    const whole = await look(b, sceneOf(w)), story = `seed ${seed}: ${done.filter(Boolean).join(', ')}`;
    assert.deepEqual(live.errors, [], story);
    assert.ok(Object.keys(whole.drawn).length >= w.objects.filter((o) => o.visible).length, 'the fresh scene draws every visible object');
    assert.equal(difference(live.drawn, whole.drawn), '', story);
  }
}

const RULES = {
  'move, hide and mirror': [['move', 'hide', 'mirror']],
  'add and remove': [['add', 'remove']],
  'setMesh': [['setMesh', 'move']],
  'add, remove and setMesh': [['add', 'remove', 'setMesh']],
  'updateMaterial and setUniform': [['updateMaterial', 'setUniform']],
  'setTexture': [['setTexture', 'updateMaterial']],
  'add with a new material': [['addMaterial', 'remove']],
  'skinned objects': [['addSkinned', 'remove', 'setMesh', 'move']],
  'edits around scatter': [['add', 'remove', 'move', 'updateMaterial'], { withScatter: true }],
  'everything together': [Object.keys(EDITS), { withScatter: true, steps: 24 }],
};
// Known faults, with the reason. A fixed one must be taken out of this list.
const TODO = {
  'webgpu: skinned objects': 'a skinned object added live is drawn without its joints',
  'webgpu: everything together': 'a skinned object added live is drawn without its joints',
  'webgl2: everything together': 'setUniform is forgotten when no object uses the material yet',
  'webgpu: add keeps the layer name': 'add() does not know the layer name "transparent"',
  'webgpu: add loads every texture of a new material': 'add() loads the base colour texture only',
  'webgpu: a matrix edit followed by a position keeps the scale': 'the parts of a matrix are not read back',
  'webgl2: a matrix edit followed by a position keeps the scale': 'the parts of a matrix are not read back',
  'webgl2: updateMaterial takes the index of a material': 'the number is also taken as an object index',
  'webgpu: sun shadows follow a moved object': 'the shadow range is only grown by add()',
  'webgl2: sun shadows follow a moved object': 'the shadow range is set once, at load',
  'webgpu: sun shadows follow a new mesh': 'the shadow range is only grown by add()',
  'webgl2: sun shadows follow a new mesh': 'the shadow range is set once, at load',
  'webgpu: sun shadows shrink when a far object goes': 'the shadow range never shrinks',
  'webgl2: sun shadows shrink when a far object goes': 'the shadow range is set once, at load',
  'webgpu: light and sky of a second scene replace the first': 'a scene without an environment keeps the old one',
  'webgl2: light and sky of a second scene replace the first': 'a scene without an environment keeps the old one',
  'webgl2: adding and removing over and over keeps no memory': 'the buffers of a removed object are freed at the next setScene only',
};
const eachBackend = (name, run) => {
  for (const [backend, b] of Object.entries(BACKENDS)) test(`${backend}: ${name}`, async (t) => {
    const reason = TODO[`${backend}: ${name}`];
    try { await run(backend, b); } catch (e) { if (reason) t.todo(reason); throw e; }
    assert.equal(reason, undefined, 'this works now: take its line out of TODO');
  });
};
for (const [name, [edits, opts]] of Object.entries(RULES)) eachBackend(name, (backend) => compare(backend, edits, opts));

// --- One edit each, for what the random ones do not reach ---
const ball = MESHES[1];
const one = (more = {}) => ({ id: 'a', mesh: ball, material: 'plain', transform: { pos: [0, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] }, ...more });
const scene = (objects, more = {}) => ({ environment: { preset: 'studio' }, materials: MATERIALS(), skins: skins(), objects, ...more });
/** [scene to start with, edit, the scene it should now equal] */
const ONE = {
  'add keeps the layer name': [() => scene([one()]), (v) => v.add(one({ id: 'b', layer: 'transparent' })), () => scene([one(), one({ id: 'b', layer: 'transparent' })])],
  'add loads every texture of a new material': [() => scene([one()]), (v) => v.add(one({ id: 'b', material: { id: 'new', color: '#fff', baseColorTexture: IMAGES[1], normalTexture: IMAGES[2], emissiveTexture: IMAGES[3] } })),
    () => { const s = scene([one(), one({ id: 'b', material: 'new' })]); s.materials.push({ id: 'new', color: '#fff', baseColorTexture: IMAGES[1], normalTexture: IMAGES[2], emissiveTexture: IMAGES[3] }); return s; }],
  'a matrix edit followed by a position keeps the scale': [() => scene([one()]), (v) => { v.updateTransform('a', mat4.fromTRS([1, 0, 0], [0, 0, 0], [2, 2, 2])); v.updateTransform('a', { pos: [5, 0, 0] }); }, () => scene([one({ transform: { pos: [5, 0, 0], rot: [0, 0, 0], scale: [2, 2, 2] } })])],
  'updateMaterial takes the index of a material': [() => scene([one({ material: 'metal' }), one({ id: 'b' })]), (v) => v.updateMaterial(0, { color: '#00f' }), () => { const s = scene([one({ material: 'metal' }), one({ id: 'b' })]); s.materials[0].color = '#00f'; return s; }],
  'a removed index is not given to another object': [() => scene([one(), one({ id: 'b' }), one({ id: 'c' })]), (v) => { v.remove('a'); v.setVisible(2, false); }, () => scene([one({ id: 'b' }), one({ id: 'c', visible: false })])],
  'joint matrices': [() => scene([one({ mesh: SKINS[0], skinIndex: 0 })]), (v) => v.updateSkinMatrices(0, skins()[0].jointMatrices.map((x) => x * 2)), () => scene([one({ mesh: SKINS[0], skinIndex: 0 })], { skins: [{ jointMatrices: skins()[0].jointMatrices.map((x) => x * 2) }] })],
  'loading a second scene whole keeps nothing of the first': [() => ({ ...scene([one()], { scatterLayers: [scatter()], lights: [{ type: 'point', pos: [0, 3, 0], color: '#f00', intensity: 9 }] }), environment: { preset: 'night', fogDensity: 0.3 } }), (v) => v.setScene(scene([one({ id: 'b', mesh: MESHES[3], material: 'field' })])), () => scene([one({ id: 'b', mesh: MESHES[3], material: 'field' })])],
};
for (const [name, [before, edit, after]] of Object.entries(ONE)) eachBackend(name, async (_, b) => {
  const live = await look(b, before(), edit), whole = await look(b, after());
  assert.deepEqual(live.errors, []);
  assert.ok(Object.keys(whole.drawn).length > 0);
  assert.equal(difference(live.drawn, whole.drawn), '');
});

// The same for what all objects share. A sun shadow that does not reach an object leaves it lit.
const far = { pos: [60, 0, 0], rot: [0, 0, 0], scale: [1, 1, 1] };
const FRAME = {
  'sun shadows follow a moved object': [() => scene([one()]), (v) => v.updateTransform('a', far), () => scene([one({ transform: far })])],
  'sun shadows follow a new mesh': [() => scene([one()]), (v) => v.setMesh('a', geom.sphere(20, 10, 8)), () => scene([one({ mesh: geom.sphere(20, 10, 8) })])],
  'sun shadows shrink when a far object goes': [() => scene([one(), one({ id: 'b', transform: far })]), (v) => v.remove('b'), () => scene([one()])],
  'light and sky of a second scene replace the first': [() => ({ ...scene([one()]), environment: { preset: 'night', fogDensity: 0.3, exposure: 2, windStrength: 9 } }), (v) => v.setScene({ ...scene([one()]), environment: undefined }), () => ({ ...scene([one()]), environment: undefined })],
};
for (const [name, [before, edit, after]] of Object.entries(FRAME)) eachBackend(name, async (_, b) => {
  const live = await look(b, before(), edit), whole = await look(b, after());
  assert.equal(difference(live.frame, whole.frame), '');
});

eachBackend('picking names the object under the pointer after edits', async (_, b) => {
  await look(b, scene([one(), one({ id: 'b' })]), async (v, c) => {
    v.add(one({ id: 'c' })); v.remove('a'); v.add(one({ id: 'd' }));
    const ids = Object.keys((b.reset(c), await v.pickAt(5, 5), b.drawn(c))).map(Number);
    const names = []; for (const id of ids.filter(Boolean)) { b.point(c, id); names.push((await v.pickAt(5, 5)).id); }
    assert.deepEqual(names.sort(), ['b', 'c', 'd']);
  });
});

eachBackend('adding and removing over and over keeps no memory', async (_, b) => {
  await look(b, scene([one()]), async (v, c) => {
    const round = (i) => { for (let k = 0; k < 8; k++) v.add(one({ id: `x${i}_${k}`, mesh: geom.sphere(0.5 + k / 10, 8, 6), material: { id: `m${i}_${k}`, color: '#123' } })); for (let k = 0; k < 8; k++) v.remove(`x${i}_${k}`); };
    round(0); round(1); await v.advance(0); const start = b.memory(c);
    for (let i = 2; i < 12; i++) round(i);
    await v.advance(0); assert.deepEqual(b.memory(c), start);
  });
});

eachBackend('dispose frees everything', async (_, b) => {
  const c = b.canvas(), v = await mountViewer(c, scene([one()]), { preferredBackend: _, strictBackend: true, continuous: false, paused: true });
  await v.advance(0); await v.pickAt(1, 1); v.dispose();
  for (const [k, n] of Object.entries(b.memory(c))) assert.equal(n, 0, `${n} ${k} left`);
});
