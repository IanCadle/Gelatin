// Every call of the viewer behaves alike whichever renderer draws: the same answers, the same warnings, the same scene afterwards.
// One list of calls runs on stand-ins for WebGPU and WebGL 2 and on the software renderer. What may differ is listed in
// BACKEND_SUPPORT, and a renderer says so with a warning of its own.
import test from 'node:test';
import assert from 'node:assert/strict';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';
import { install, canvas, log, devices } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';
import { openPage, stage } from './helpers/page.mjs';
import { createScene, defineMaterial, geom, mountViewer, packCompactScatter } from '../src/index.mjs';

let texel = 0;
install({ readTexel: () => texel });
openPage();

const CANVAS = { webgpu: canvas, webgl2: () => { const c = webgl2Canvas(); c.gl.readTexel = () => texel; return c; }, software: stage };
const BACKENDS = Object.keys(CANVAS), STILL = { continuous: false, autoFrame: false, camera: { eye: [0, 0, 9], target: [0, 0, 0] } };
const BOX = geom.bevelBox(1, 1, 1, 0.04, 1), BALL = geom.sphere(0.5, 8, 6), picture = () => ({ rgba: new Uint8Array(16).fill(200), width: 2, height: 2 });
const glow = (id) => ({ ...defineMaterial(({ uniform, vec3 }) => ({ color: vec3(0.5, 0.6, 0.2), roughness: uniform('gloss', 0.25) }), { name: id }), id });
const bone = (x, joints = 2) => Float32Array.from({ length: joints * 16 }, (_, i) => (i % 16 % 5 === 0 ? 1 : i % 16 === 12 ? x : 0));
const skinned = () => ({ ...BOX, joints: new Uint16Array(BOX.positions.length / 3 * 4), weights: Float32Array.from({ length: BOX.positions.length / 3 * 4 }, (_, i) => Number(i % 4 === 0)) });
const shaped = () => ({ ...BOX, morphTargets: [{ positions: new Float32Array(BOX.positions.length).fill(0.1) }] });

function world(tag) {
  const s = createScene('studio'), id = (name) => `${name}_${tag}`;
  const red = s.addMaterial({ id: id('red'), name: id('paint'), color: '#f00' });
  s.addMaterial(Object.freeze({ id: id('ice'), color: '#eef' }));
  s.addMaterial(glow(id('glow')));
  for (const [name, material] of [['a', red], ['b', red], ['frozen', 1], ['lamp', 2]]) s.add(id(name), BOX, material);
  s.add(id('hero'), skinned(), red, { skinIndex: 0 });
  s.add(id('face'), shaped(), red);
  s.addScatter(id('grass'), BALL, red, packCompactScatter([0, 1, 2].map((x) => ({ pos: [x, 1, 0] }))), 3);
  s.skins = [{ id: id('bones'), jointMatrices: bone(0) }];
  s.addLight({ type: 'point', pos: [0, 2, 0] });
  return s;
}

/** The calls. Each gets the viewer, a function that makes ids, and the scene. */
const CALLS = {
  'add: an entry without a material': (v, id) => v.add({ id: id('plain'), mesh: BOX }),
  'add: by material id': (v, id) => v.add({ id: id('named'), mesh: BALL, material: id('red'), pos: [1, 2, 3] }),
  'add: by material index': (v, id) => v.add({ id: id('indexed'), mesh: BALL, materialIndex: 2 }),
  'add: by material number': (v, id) => v.add({ id: id('numbered'), mesh: BALL, material: 1 }),
  'add: a material of its own': (v, id) => v.add({ id: id('own'), mesh: BALL, material: { id: id('fresh'), color: '#0f0' } }),
  'add: a mesh without indices': (v, id) => v.add({ id: id('soup'), mesh: { positions: new Float32Array(9), normals: new Float32Array(9) } }),
  'add: no id': (v) => v.add({ mesh: BOX }),
  'add: an id that is taken': (v, id) => v.add({ id: id('a'), mesh: BOX }),
  'add: an unknown material': (v, id) => v.add({ id: id('x'), mesh: BOX, material: id('redd') }),
  'add: an index that is not there': (v, id) => v.add({ id: id('x1'), mesh: BOX, materialIndex: 70 }),
  'add: no mesh': (v, id) => v.add({ id: id('x2') }),
  'add: a wrong transform': (v, id) => v.add({ id: id('x3'), mesh: BOX, pos: [1, NaN, 0] }),
  'add: nothing': (v) => v.add(),
  'updateTransform: parts': (v, id) => v.updateTransform(id('a'), { pos: [1, 2, 3] }),
  'updateTransform: what is left out stays': (v, id) => v.updateTransform(id('a'), { scale: 2 }),
  'updateTransform: 16 numbers': (v, id) => v.updateTransform(id('b'), Float32Array.from(bone(4, 1))),
  'updateTransform: by pick id': (v, id, s) => v.updateTransform(s.objects[2].pickId, { rot: [0, 1, 0] }),
  'updateTransform: not a number': (v, id) => v.updateTransform(id('a'), { pos: [NaN, 0, 0] }),
  'updateTransform: an old name': (v, id) => v.updateTransform(id('a'), { position: [0, 0, 0] }),
  'updateTransform: nothing': (v, id) => v.updateTransform(id('a')),
  'updateTransform: unknown': (v, id) => v.updateTransform(id('aa'), { pos: [0, 0, 0] }),
  'updateTransform: a place in the list': (v) => v.updateTransform(3, { pos: [0, 0, 0] }),
  'updateTransforms: two of three': (v, id) => v.updateTransforms([{ id: id('a'), pos: [0, 1, 0] }, { id: id('nobody'), pos: [0, 1, 0] }, { id: id('b'), matrix: bone(1, 1) }]),
  'setVisible: off': (v, id) => v.setVisible(id('b'), false),
  'setVisible: on': (v, id) => v.setVisible(id('b'), true),
  'setVisible: unknown': (v, id) => v.setVisible(id('bb'), true),
  'setMesh: another': (v, id) => v.setMesh(id('a'), BALL),
  'setMesh: the same again': (v, id) => v.setMesh(id('a'), BALL),
  'setMesh: none': (v, id) => v.setMesh(id('a'), null),
  'setMesh: unknown': (v, id) => v.setMesh(id('zz'), BALL),
  'updateMaterial: of one object': (v, id) => v.updateMaterial(id('a'), { color: '#00f', transmission: 0.9 }),
  'updateMaterial: of one object again': (v, id) => v.updateMaterial(id('a'), { roughness: 0.1 }),
  'updateMaterial: of a scatter layer': (v, id) => v.updateMaterial(id('grass'), { color: '#0f0' }),
  'updateMaterial: by id': (v, id) => v.updateMaterial(id('red'), { roughness: 0.2 }),
  'updateMaterial: by name': (v, id) => v.updateMaterial(id('paint'), { metallic: 1 }),
  'updateMaterial: by index': (v) => v.updateMaterial(0, { opacity: 0.5 }),
  'updateMaterial: frozen, by object': (v, id) => v.updateMaterial(id('frozen'), { color: '#123' }),
  'updateMaterial: frozen, by id': (v, id) => v.updateMaterial(id('ice'), { color: '#456' }),
  'updateMaterial: unknown': (v, id) => v.updateMaterial(id('reed'), { color: '#456' }),
  'updateMaterial: an index that is not there': (v) => v.updateMaterial(99, { color: '#456' }),
  'updateMaterial: no patch': (v, id) => v.updateMaterial(id('red')),
  'updateMaterial: an unknown key': (v, id) => v.updateMaterial(id('red'), { roughnes: 1 }),
  'updateMaterial: what the graph decides': (v, id) => v.updateMaterial(id('glow'), { roughness: 1 }),
  'setUniform: one': (v, id) => v.setUniform(id('glow'), 'gloss', 0.7),
  'setUniform: a list': (v, id) => v.setUniform(id('lamp'), { gloss: 0.8 }),
  'setUniform: an unknown name': (v, id) => v.setUniform(id('glow'), 'glos', 0.7),
  'setUniform: a wrong value': (v, id) => v.setUniform(id('glow'), 'gloss', 'high'),
  'setUniform: a material without any': (v, id) => v.setUniform(id('red'), 'gloss', 1),
  'setTexture: colour': (v, id) => v.setTexture(id('b'), picture()),
  'setTexture: another map': (v, id) => v.setTexture(id('b'), 'normalTexture', picture()),
  'setTexture: taken away': (v, id) => v.setTexture(id('b'), 'baseColorTexture', null),
  'setTexture: an unknown slot': (v, id) => v.setTexture(id('b'), 'colour', picture()),
  'setTexture: no picture': (v, id) => v.setTexture(id('b'), 'normalTexture'),
  'updateMorphWeights: one': (v, id) => v.updateMorphWeights(id('face'), [0.5]),
  'updateMorphWeights: no targets': (v, id) => v.updateMorphWeights(id('b'), [0.5]),
  'updateMorphWeights: no list': (v, id) => v.updateMorphWeights(id('face')),
  'updateMorphWeights: unknown': (v, id) => v.updateMorphWeights(id('fase'), [0.5]),
  'updateSkinMatrices: by object': (v, id) => v.updateSkinMatrices(id('hero'), bone(1)),
  'updateSkinMatrices: by skin': (v, id) => v.updateSkinMatrices(id('bones'), bone(2)),
  'updateSkinMatrices: by index': (v) => v.updateSkinMatrices(0, bone(3)),
  'updateSkinMatrices: too many': (v, id) => v.updateSkinMatrices(id('bones'), bone(3, 9)),
  'updateSkinMatrices: unknown': (v, id) => v.updateSkinMatrices(id('bonez'), bone(3)),
  'updateSkinMatrices: no list': (v, id) => v.updateSkinMatrices(id('hero')),
  'setLights: two': (v) => v.setLights([{ type: 'point' }, { type: 'spot' }]),
  'updateLights: one': (v) => v.updateLights(1, { intensity: 3 }),
  'updateLights: one that is not there': (v) => v.updateLights(7, { intensity: 3 }),
  'updateLights: all': (v) => v.updateLights([{ type: 'point' }]),
  'setEnvironment': (v) => v.setEnvironment({ exposure: 1.2 }),
  'setAOVMode': (v) => v.setAOVMode('albedo'),
  'setAOVMode: unknown': (v, id) => v.setAOVMode(id('normals')),
  'setAOVMode: back': (v) => v.setAOVMode('beauty'),
  'resetTAA': (v) => v.resetTAA(),
  'remove: an object with a material of its own': (v, id) => v.remove(id('a')),
  'updateMaterial: of something removed': (v, id) => v.updateMaterial(id('red') + '/' + id('a'), { color: '#fff' }),
  'remove: unknown': (v, id) => v.remove(id('a')),
  'remove: by pick id': (v, id, s) => v.remove(s.objects.at(-1).pickId),
  'drawLines: too few points': (v, id) => v.drawLines(id('line'), [[0, 0, 0]]),
  'drawLines': (v, id) => v.drawLines(id('line'), [[0, 0, 0], [1, 0, 0], [1, 1, 0]], { closed: true }),
  'drawLines: the same id replaces': (v, id) => v.drawLines(id('line'), [[0, 0, 0], [1, 0, 0]], { color: '#f00' }),
  'whenTexturesReady': (v) => v.whenTexturesReady(),
  'whenHdriReady': (v) => v.whenHdriReady(),
  'setTAA': (v) => v.setTAA(true),
  'setSSR': (v) => v.setSSR(false),
};
/** Asked for on purpose, and only WebGPU can do it. */
const LEFT_OUT = /The (WebGL 2|software) backend does not draw/;
/** Pick ids of entries whose ids differ are different numbers. */
const plain = (value, tag) => JSON.parse(JSON.stringify(value ?? null, (k, v) => (k === 'pickId' && v ? 'some' : v === undefined ? 'undefined' : ArrayBuffer.isView(v) ? [...v].map((n) => Math.round(n * 1e4)) : v instanceof ArrayBuffer ? [...new Uint32Array(v)] : v)).replaceAll(`_${tag}`, '').replaceAll(tag, '~'));

async function play(backend, calls) {
  const tag = backend, id = (name) => `${name}_${tag}`, real = console.warn, real2 = console.error, said = [], out = {};
  console.warn = console.error = (...a) => said.push(a.join(' '));
  try {
    const scene = world(tag), v = await mountViewer(CANVAS[backend](), scene, { preferredBackend: backend, strictBackend: true, ...STILL });
    said.length = 0;
    for (const [name, call] of Object.entries(calls)) {
      const result = await call(v, id, scene);
      await v.advance(0);
      const warnings = said.splice(0).filter((s) => !LEFT_OUT.test(s));
      out[name] = plain({ result: result === undefined ? 'undefined' : result, warnings }, tag);
    }
    const look = (o) => ({ ...o, mesh: o.mesh.positions.length, matrix: o.matrix ?? null, sourceTag: null });
    const after = { objects: scene.objects.map(look), layers: scene.scatterLayers.map(look), materials: scene.materials.map(({ fieldGraph: _, ...m }) => m), skins: scene.skins };
    return { v, scene, id, out, after: plain(after, tag), inspect: plain(v.inspect(), tag), telemetry: v.getTelemetry() };
  } finally { console.warn = real; console.error = real2; }
}

/** The console says each text once for as long as the program runs, so every backend plays the calls in a thread of its own. */
const apart = (backend) => new Promise((done, failed) => {
  const w = new Worker(new URL(import.meta.url), { workerData: backend });
  w.on('message', (run) => { done(run); w.terminate(); });
  w.on('error', failed);
});
if (!isMainThread) {
  const { v, out, after } = await play(workerData, CALLS);
  v.dispose();
  parentPort.postMessage({ out, after, errors: [...log.errors, ...(v.canvas.gl?.errors ?? [])] });
}

if (isMainThread) test('the same calls give the same answers and warnings, and leave the same scene', async () => {
  const runs = Object.fromEntries(await Promise.all(BACKENDS.map(async (backend) => [backend, await apart(backend)])));
  for (const backend of ['webgl2', 'software']) {
    for (const name of Object.keys(CALLS)) assert.deepEqual(runs[backend].out[name], runs.webgpu.out[name], `${backend}, ${name}`);
    assert.deepEqual(runs[backend].after, runs.webgpu.after, backend);
  }
  // And the answers are the right ones: a refused edit is false with a reason, an accepted one says nothing.
  for (const [name, { result, warnings }] of Object.entries(runs.webgpu.out)) {
    if (result === false) assert.equal(warnings.length >= 1, true, `${name} says why`);
    if (result === true && !/unknown key|graph decides/.test(name)) assert.deepEqual(warnings, [], name);
  }
  for (const backend of BACKENDS) assert.deepEqual(runs[backend].errors, [], backend);
});

const keys = (o) => (o && typeof o === 'object' && !Array.isArray(o) ? Object.fromEntries(Object.keys(o).sort().map((k) => [k, keys(o[k])])) : Array.isArray(o) ? (o.length ? [keys(o[0])] : []) : o === null ? 'null' : typeof o);

if (isMainThread) test('inspect(), telemetry and load errors have one shape', async () => {
  const seen = {};
  for (const backend of BACKENDS) {
    const { v, inspect, telemetry } = await play(backend, { bad: (w, id) => w.setTexture(id('b'), 'data:,x'), ready: (w) => w.whenTexturesReady() });
    seen[backend] = { inspect: keys(inspect), telemetry, errors: v.inspect().loadErrors };
    v.dispose();
  }
  for (const backend of ['webgl2', 'software']) {
    const { inspect, telemetry, errors } = seen[backend], { vramMB, ...numbers } = inspect.telemetry, gpu = seen.webgpu.inspect;
    assert.equal(vramMB, 'null', 'only WebGPU keeps count of memory');
    assert.deepEqual(numbers, Object.fromEntries(Object.entries(gpu.telemetry).filter(([k]) => k !== 'vramMB')));
    const { unknown: _u, telemetry: _t, objects, ...rest } = inspect, { unknown: _v, telemetry: _w, objects: theirs, ...others } = gpu;
    assert.deepEqual(rest, others);
    assert.deepEqual(Object.keys(objects[0]), Object.keys(theirs[0]));
    for (const k of Object.keys(telemetry)) if (!/^render(Width|Height)$/.test(k)) assert.ok(k in seen.webgpu.telemetry, `${backend} telemetry has a name of its own: ${k}`);
    for (const k of ['fps', 'frameMsP50', 'frameMsP95', 'cpuSubmitMs', 'drawCalls', 'triangles', 'totalInstances', 'aovMode', 'deviceLost']) assert.equal(k in telemetry, true, `${backend} ${k}`);
    assert.deepEqual([telemetry.triangles, telemetry.totalInstances].map((n) => n > 0), [true, true]);
    assert.deepEqual(errors.map((e) => [Object.keys(e).sort(), e.slot]), seen.webgpu.errors.map((e) => [Object.keys(e).sort(), e.slot]));
  }
  assert.equal(seen.webgpu.errors.length, 1);
});

if (isMainThread) test('every form of picture is shown, and what is not one is refused, by every renderer', async () => {
  const names = ['fetch', 'createImageBitmap', 'OffscreenCanvas', 'ImageBitmap', 'HTMLImageElement'], real = names.map((n) => globalThis[n]), decoded = [];
  class Drawable { constructor(width = 2, height = 2) { Object.assign(this, { width, height, data: new Uint8ClampedArray(width * height * 4).fill(9) }); } getContext() { return { drawImage() {}, getImageData: () => new Drawable() }; } }
  class Img extends Drawable { complete = false; naturalWidth = 0; naturalHeight = 0; async decode() { Object.assign(this, { complete: true, naturalWidth: 2, naturalHeight: 2 }); decoded.push(this); } }
  Object.assign(globalThis, {
    OffscreenCanvas: Drawable, HTMLImageElement: Img, ImageBitmap: class extends Drawable { close() { this.width = this.height = 0; } },
    fetch: async (url) => ({ ok: url.startsWith('https://pictures.test/'), status: 404, blob: async () => new Blob(['png']) }),
    createImageBitmap: async (blob) => { assert.equal(await blob.text(), 'png'); decoded.push(blob); return new ImageBitmap(); },
  });
  const png = () => new TextEncoder().encode('png'), blob = () => new Blob(['png'], { type: 'image/png' }), rgba = () => new Uint8Array(16).fill(7), closed = new ImageBitmap(), url = 'https://pictures.test/a.png?';
  closed.close();
  // [what to give, whether it has to be decoded]
  const good = {
    url: [(b) => `${url}${b}1`, 1], URL: [(b) => new URL(`${url}${b}2`), 1], 'url in an object': [(b) => ({ url: `${url}${b}3` }), 1],
    Blob: [blob, 1], File: [() => new File(['png'], 'a.png'), 1], 'Blob as bytes': [() => ({ bytes: blob() }), 1], 'File as image': [() => ({ image: new File(['png'], 'a.png') }), 1],
    Uint8Array: [png, 1], ArrayBuffer: [() => png().buffer, 1], bytes: [() => ({ bytes: png(), mimeType: 'image/png' }), 1], 'an <img> that is loading': [() => new Img(), 1],
    pixels: [() => ({ rgba: rgba(), width: 2, height: 2 })], 'pixels as numbers': [() => ({ rgba: [...rgba()], width: 2, height: 2 })], ImageData: [() => new ImageData(new Uint8ClampedArray(16), 2, 2)],
    'ImageData as image': [() => ({ image: new ImageData(new Uint8ClampedArray(16), 2, 2) })], canvas: [() => new OffscreenCanvas(2, 2)], ImageBitmap: [() => new ImageBitmap()], bitmap: [() => ({ bitmap: new ImageBitmap() })],
    'a number': [() => 0], 'an index': [() => ({ index: 0 })], 'an image index': [() => ({ imageIndex: 0 })],
  };
  const bad = {
    'a video': [{ videoWidth: 4, width: 0 }, /not a picture: give a URL, a File or Blob/], 'an empty URL': [' ', /URL is empty/], 'a closed bitmap': [closed, /was closed/], 'too few pixels': [{ rgba: rgba(), width: 4, height: 4 }, /4 x 4 pixels need 64 bytes, and it has 16/],
    'pixels without a size': [{ rgba: rgba() }, /need a width and a height/], 'pixels that are not bytes': [{ rgba: new Float32Array(16), width: 2, height: 2 }, /not bytes/], 'an index that is not there': [{ index: 9 }, /no texture 9/], 'a KTX2 file': [new File(['x'], 'a.ktx2'), /ktx2Transcoder/],
  };
  try {
    for (const backend of BACKENDS) {
      const scene = world(`pictures_${backend}`), id = `b_pictures_${backend}`, said = [], warn = console.warn, error = console.error;
      scene.textures = [{ rgba: rgba(), width: 2, height: 2 }]; scene.images = scene.textures;
      const v = await mountViewer(CANVAS[backend](), scene, { preferredBackend: backend, strictBackend: true, ...STILL });
      console.warn = console.error = (...a) => said.push(a.join(' '));
      try {
        for (const [name, [make, decodes = 0]] of Object.entries(good)) {
          decoded.length = said.length = 0;
          assert.equal(v.setTexture(id, make(backend)), true, `${backend}: ${name}`);
          await v.whenTexturesReady(); await v.advance(0);
          assert.deepEqual([said, v.inspect().loadErrors, decoded.length], [[], [], decodes], `${backend}: ${name}`);
        }
        for (const [name, [source, why]] of Object.entries(bad)) {
          const before = scene.objects[1].material.baseColorTexture;
          said.length = 0;
          assert.equal(v.setTexture(id, 'normalTexture', source), false, `${backend}: ${name}`);
          assert.match(said.join(), why); assert.match(said.join(), /normalTexture.*Nothing was changed/);
          assert.deepEqual([scene.objects[1].material.baseColorTexture, scene.objects[1].material.normalTexture ?? null], [before, null]);
        }
      } finally { console.warn = warn; console.error = error; v.dispose(); }
    }
  } finally { names.forEach((n, i) => { globalThis[n] = real[i]; }); }
});

if (isMainThread) test('a pick has one shape, and a miss that means nothing says why', async () => {
  const answers = {};
  for (const backend of BACKENDS) {
    const { v, scene, id } = await play(backend, {}), all = answers[backend] = {};
    const at = (pickId) => { texel = pickId; if (backend === 'software') v.renderer.frame.pickIds.fill(pickId); return v.pickAt(5, 5); };
    await v.advance(0);
    all.object = plain(await at(scene.objects[1].pickId), backend);
    all.nothing = plain(await at(0), backend);
    v.remove(id('a'));
    await v.advance(0);
    all.moved = plain(await at(scene.objects[0].pickId), backend);
    // WebGPU numbers the instances of a layer; the others know only the layer.
    const layer = plain(await at(backend === 'webgpu' ? 0x100000 + 1 : scene.scatterLayers[0].pickId), backend);
    assert.equal(layer.instanceIndex, backend === 'webgpu' ? 1 : null);
    all.layer = { ...layer, instanceIndex: null };
    const { renderer } = v;
    v.dispose();
    all.late = plain(await v.pickAt(5, 5), backend);
    all.renderer = plain(await renderer.pickAt(5, 5), backend);
  }
  assert.deepEqual([answers.webgpu.object.id, answers.webgpu.object.objectIndex, answers.webgpu.moved.id, answers.webgpu.moved.objectIndex], ['b', 1, 'b', 0]);
  assert.match(answers.webgpu.late.reason, /disposed/);
  assert.match(answers.webgpu.renderer.reason, /disposed/);
  assert.equal('reason' in answers.webgpu.nothing, false);
  for (const backend of ['webgl2', 'software']) assert.deepEqual(answers[backend], answers.webgpu, backend);
});

if (isMainThread) test('a lost graphics card is told, picks say so, and edits made meanwhile show afterwards', async () => {
  const told = {};
  for (const backend of ['webgpu', 'webgl2']) {
    const c = CANVAS[backend](), events = told[backend] = [], listeners = {}, real = [console.warn, console.error];
    c.addEventListener = (name, fn) => { listeners[name] = fn; };
    console.warn = console.error = () => {};
    const v = await mountViewer(c, world(`lost-${backend}`), { preferredBackend: backend, strictBackend: true, ...STILL, onDeviceLost: (info) => events.push(`lost: ${info.reason}`), onDeviceRestored: () => events.push('restored') });
    if (backend === 'webgpu') {
      const { _recover } = v.renderer;
      v.renderer._recover = async () => {};
      devices.at(-1).lose({ reason: 'unknown', message: 'test' });
      await new Promise((r) => { setTimeout(r, 0); });
      v.renderer._recover = _recover;
    } else listeners.webglcontextlost({ preventDefault() {} });
    events.push((await v.pickAt(5, 5)).reason, v.getTelemetry().deviceLost, v.add({ id: 'late', mesh: BOX }), v.inspect().unknown.pixels, v.inspect().warnings.at(-1));
    if (backend === 'webgpu') await v.renderer._recover(); else listeners.webglcontextrestored();
    await v.advance(0);
    events.push(v.getTelemetry().deviceLost, v.inspect().objects.at(-1).id, v.inspect().drawn);
    v.dispose();
    [console.warn, console.error] = real;
  }
  assert.deepEqual(told.webgl2, told.webgpu);
  assert.deepEqual(told.webgl2, ['lost: unknown', 'the graphics card is lost', true, true, 'the graphics card is lost', 'The graphics card was lost: unknown.', 'restored', false, 'late', true]);
});
