// What the viewer tells its user: a frame counts only when it was drawn, an answer that is not known is null with a
// reason, and a picture says which renderer made it. Runs on the stand-in for WebGPU and on a small fake 2D canvas.
import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, devices, log } from './helpers/fake-gpu.mjs';
import { defineGelatinElement, geom, mountViewer, packCompactScatter, stablePickId } from '../src/index.mjs';

let texel = 0;
install({ readTexel: () => texel });
const warnings = [];
console.warn = (...a) => { warnings.push(a.join(' ')); };

// A 2D canvas that keeps its pixels. `drawImage` fills the picture with `painted`, so a copy of the screen can be told apart.
let painted = [200, 10, 10, 255];
class Canvas2d {
  constructor(width, height) { Object.assign(this, { width, height, tagName: 'CANVAS', clientWidth: width, clientHeight: height, style: {} }); }
  getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: this.clientHeight }; }
  addEventListener() {} removeEventListener() {} setAttribute() {}
  getContext(kind) {
    if (kind !== '2d') return null;
    const self = this;
    return (this.ctx ??= {
      createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
      putImageData(d) { self.pixels = d.data.slice(); },
      drawImage() { self.pixels = new Uint8ClampedArray(self.width * self.height * 4).map((_, i) => (i < 4 ? 0 : painted[i % 4])); },
      getImageData: (x, y, w, h) => { if (Canvas2d.locked) throw new Error('not allowed'); return { data: self.pixels.slice(0, w * h * 4) }; },
    });
  }
  async convertToBlob() { return new Blob([Uint8Array.of(1, 2, 3)]); }
}
globalThis.OffscreenCanvas = Canvas2d;

const box = () => geom.bevelBox(1, 1, 1, 0.04, 1);
const scene = () => ({
  environment: 'studio', materials: [{ id: 'red', color: '#f00' }],
  objects: [{ id: 'a', mesh: box(), material: 'red' }, { id: 'b', mesh: box(), material: 'red', transform: { pos: [2, 0, 0] } }],
});
const still = { continuous: false, autoFrame: false, camera: { eye: [0, 0, 8], target: [0, 0, 0] } };
const mount = (backend, given = scene(), opts = {}) => mountViewer(backend === 'webgpu' ? canvas() : new Canvas2d(64, 48), given, { preferredBackend: backend, strictBackend: true, ...still, ...opts });
const lose = async () => { devices.at(-1).lose({ reason: 'unknown', message: 'test' }); await new Promise((r) => setTimeout(r, 0)); };

test('inspect() reads the pixels of a frame that was drawn', async () => {
  const v = await mount('webgpu'), seen = v.inspect();
  assert.equal(seen.drawn, true);
  assert.equal(seen.canvasBlack, false);
  assert.ok(seen.nonBgPixelPct > 99 && seen.meanLuma > 40);
  assert.equal('pixels' in seen.unknown, false);
  v.dispose();
});

test('inspect() says why it knows nothing about the pixels', async () => {
  const v = await mount('webgpu');
  Canvas2d.locked = true;
  let seen = v.inspect();
  Canvas2d.locked = false;
  assert.deepEqual([seen.canvasBlack, seen.nonBgPixelPct, seen.meanLuma], [null, null, null]);
  assert.match(seen.unknown.pixels, /not allowed/);
  v.renderer.render = () => false;
  seen = v.inspect();
  assert.equal(seen.drawn, false);
  assert.equal(seen.canvasBlack, null);
  assert.match(seen.unknown.pixels, /did not draw/);
  assert.equal(v.inspect({ samplePixels: false }).unknown.pixels, 'samplePixels is false');
  v.dispose();
});

test('a lost graphics card is reported by inspect(), pickAt() and getTelemetry()', async () => {
  const told = [], v = await mount('webgpu', scene(), { onDeviceLost: (i) => told.push(i.reason) });
  const request = navigator.gpu.requestAdapter;
  navigator.gpu.requestAdapter = async () => null;
  texel = stablePickId('a');
  await lose();
  v.setVisible('b', false);
  const hit = await v.pickAt(5, 5), seen = v.inspect();
  assert.equal(v.getTelemetry().deviceLost, true);
  assert.equal(hit.hit, false);
  assert.match(hit.reason, /graphics card is lost/);
  assert.match(seen.unknown.pixels, /graphics card is lost/);
  assert.deepEqual(told, ['unknown']);
  navigator.gpu.requestAdapter = request; v.dispose();
});

test('a range of sun shadows that is not known is null, not true', async () => {
  const sw = await mount('software'), seen = sw.inspect();
  assert.deepEqual(seen.objects.map((o) => o.inShadowRange), [null, null]);
  assert.match(seen.unknown.inShadowRange, /software/);
  sw.dispose();
  const gpu = await mount('webgpu');
  assert.equal(gpu.inspect().objects[0].inShadowRange, true);
  gpu.updateTransform('b', { pos: [5000, 0, 0] });
  assert.equal(typeof gpu.inspect().objects[1].inShadowRange, 'boolean');
  gpu.dispose();
});

for (const backend of ['webgpu', 'software']) {
  test(`${backend}: the frame rate is the time between frames, and null before there are two`, async () => {
    const clock = performance.now.bind(performance);
    let now = 1000;
    const v = await mount(backend);
    performance.now = () => now;
    try {
      const fresh = await mount(backend);
      assert.equal(fresh.getTelemetry().fps, null);
      assert.match(fresh.inspect({ samplePixels: false }).unknown.fps, /two frames/);
      fresh.dispose();
      now += 5000;
      for (let i = 0; i < 6; i++) { now += 50; await v.advance(0.05, { waitGpu: false }); }
      assert.equal(Math.round(v.getTelemetry().fps), 20);
      assert.equal(Math.round(v.getTelemetry().frameMsP50), 50);
    } finally { performance.now = clock; v.dispose(); }
  });
}

test('capturePNG() says which renderer made the picture, and why it was not the one on screen', async () => {
  const v = await mount('webgpu');
  const drawn = await v.capturePNG();
  assert.deepEqual([...drawn], [1, 2, 3]);
  assert.equal(drawn.backend, 'webgpu');
  assert.equal('reason' in drawn, false);
  const asked = await v.capturePNG({ useSoftware: true, width: 32, height: 24 });
  assert.equal(asked.backend, 'software');
  v.renderer.render = () => false;
  const fallback = await v.capturePNG({ width: 32, height: 24 });
  assert.equal(fallback.backend, 'software');
  assert.match(fallback.reason, /did not draw/);
  assert.equal(fallback[1], 0x50, 'still a PNG');
  v.dispose();
  await assert.rejects(v.capturePNG(), /disposed/);
});

test('a frame the renderer skipped is drawn again later', async () => {
  const v = await mount('webgpu'), real = v.renderer.render;
  v.renderer.render = () => false;
  v.updateTransform('a', { pos: [1, 0, 0] });
  assert.equal((await v.advance(0)).rendered, false);
  v.renderer.render = real;
  log.calls.length = 0;
  await v.pickAt(5, 5);
  assert.ok(log.calls.length > 0, 'pickAt draws the frame that is still owed');
  v.dispose();
});

test('scatter is not given the layer of a guess', async () => {
  const layers = [{ id: 'stones', mesh: box(), count: 3, records: packCompactScatter([0, 1, 2].map((i) => ({ pos: [i, 0, 0] }))) }, { id: 'grass', mesh: box(), count: 3, records: packCompactScatter([3, 4, 5].map((i) => ({ pos: [i, 0, 0] }))) }];
  const v = await mount('webgpu', { ...scene(), scatterLayers: layers });
  texel = 0x100000 + 4;
  const hit = await v.pickAt(5, 5);
  assert.deepEqual([hit.hit, hit.id, hit.isScatter, hit.instanceIndex], [true, 'grass', true, 1]);
  v.dispose();
});

test('software: every edit changes the next picture, and refuses what it cannot do', async () => {
  const v = await mount('software');
  texel = 0;
  assert.equal(v.add({ id: 'a', mesh: box() }), false, 'the id is taken');
  assert.equal(v.add({ id: 'c', mesh: box(), material: 'redd' }), false);
  assert.ok(warnings.some((w) => /unknown material "redd".*"red"/.test(w)));
  assert.equal(v.add({ id: 'c', mesh: box(), material: 'red', pos: [0, 0, 2] }), true);
  await v.advance(0);
  assert.equal((await v.pickAt(32, 24)).id, 'c');
  assert.equal(v.setVisible('c', false), true);
  assert.equal((await v.pickAt(32, 24)).id, 'a');
  assert.equal(v.remove('a'), true);
  assert.equal((await v.pickAt(32, 24)).hit, false);
  assert.equal(v.updateTransforms([{ id: 'b', pos: [0, 0, 0] }, { id: 'nope', pos: [0, 0, 0] }]), 1);
  assert.equal((await v.pickAt(32, 24)).id, 'b');
  assert.equal(v.updateMaterial('b', { color: '#0f0' }), true);
  assert.equal(v.renderer.scene.materials[0].color, '#f00', 'an object id changes that object only');
  assert.equal(v.updateMaterial('b', null), false);
  v.dispose();
});

test('project() finds objects by id, name or pick id, also after a removal', async () => {
  const v = await mount('webgpu');
  v.remove('a');
  assert.equal(v.project('b').id, 'b');
  assert.equal(v.project(stablePickId('b')).id, 'b');
  assert.equal(v.project(1).found, false, 'a number is not a position in the list');
  assert.equal(v.project('a').found, false);
  v.dispose();
});

test('unknown options, quality and modes are named once, with the nearest valid one', async () => {
  const v = await mount('webgpu', scene(), { qualty: 'high', quality: 'ultra', aov: 'normls' });
  const told = v.inspect({ samplePixels: false }).warnings.join('\n');
  assert.match(told, /qualty/);
  assert.match(told, /Unknown quality "ultra"/);
  assert.match(told, /Did you mean "normals?"/);
  assert.equal(v.getTelemetry().aovMode, 'beauty');
  v.dispose();
});

test('after dispose() every call is a harmless no', async () => {
  const v = await mount('webgpu');
  v.dispose();
  assert.equal(v.add({ id: 'z', mesh: box() }), false);
  assert.equal(v.updateTransform('a', { pos: [0, 0, 0] }), false);
  assert.equal(await v.setScene(scene()), null);
  assert.equal((await v.pickAt(1, 1)).hit, false);
  v.dispose();
});

test('<gelatin-viewer src="x.json"> shows a scene file, and builds a document of the planner first', async (t) => {
  const files = {
    'scene.json': { environment: 'studio', objects: [{ id: 'tile', mesh: { positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 2] } }] },
    'plan.json': { schema: 'gelatin.ir.v1', base: { crate: { generator: 'bevelBox', params: { width: 1, height: 1, depth: 1 } } } },
  };
  const before = { HTMLElement: globalThis.HTMLElement, customElements: globalThis.customElements, fetch: globalThis.fetch, CustomEvent: globalThis.CustomEvent };
  t.after(() => Object.assign(globalThis, before));
  const tags = new Map(), stage = new Canvas2d(64, 48);
  Object.assign(globalThis, {
    HTMLElement: class {
      isConnected = true; attributes = new Map(); events = [];
      attachShadow() { return { querySelector: (s) => (s === '.stage' ? stage : {}) }; }
      getAttribute(k) { return this.attributes.get(k) ?? null; } hasAttribute(k) { return this.attributes.has(k); } setAttribute(k, v) { this.attributes.set(k, v); }
      dispatchEvent(e) { this.events.push(e); }
    },
    customElements: { get: (k) => tags.get(k), define: (k, c) => tags.set(k, c) },
    CustomEvent: class { constructor(type, { detail }) { Object.assign(this, { type, detail }); } },
    fetch: async (url) => ({ ok: true, json: async () => structuredClone(files[url]) }),
  });
  const Element = defineGelatinElement();
  for (const [src, id] of [['scene.json', 'tile'], ['plan.json', 'crate']]) {
    const el = new Element();
    el.setAttribute('src', src); el.setAttribute('backend', 'software');
    await el.connectedCallback();
    assert.deepEqual(el.events.filter((e) => e.type === 'gelatin-error').map((e) => e.detail.error.message), []);
    assert.ok(el.viewer.project(id).found, `${src} shows "${id}"`);
    el.disconnectedCallback();
  }
});
