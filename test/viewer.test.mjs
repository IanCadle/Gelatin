// What the viewer tells its user: a frame counts only when it was drawn, an answer that is not known is null with a
// reason, and a picture says which renderer made it. Runs on the stand-in for WebGPU and on a small fake 2D canvas.
import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, devices, log } from './helpers/fake-gpu.mjs';
import { drawnObjects } from './helpers/drawn.mjs';
import { defineGelatinElement, geom, mountViewer, packCompactScatter } from '../src/index.mjs';
import { stablePickId } from '../src/core/index.mjs';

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
globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } };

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
  assert.match(seen.unknown.inShadowRange, /no sun shadow/);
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

// --- lines, several views, drawing into a texture ---

/** The frames drawn by `run`: where on the canvas each was put, and its view matrix. */
async function framesOf(v, run) {
  const list = [], r = v.renderer, render = r.render;
  r.render = (cam, time, opts) => { list.push({ view: opts?.viewport ?? null, clear: opts?.clear, into: opts?.targetTexture, eye: [...cam.eye] }); return render.call(r, cam, time, opts); };
  try { await run(); } finally { delete r.render; }
  return list;
}

test('drawLines() draws, replaces and takes away lines', async () => {
  const v = await mount('webgpu');
  const lineDraws = async () => {
    await v.advance(0);
    await new Promise((r) => setTimeout(r, 15));
    log.calls.length = 0;
    await v.advance(0);
    return log.calls.filter((c) => c.pipeline?.d.vertex?.entryPoint === 'vs_ribbon_line' || c.pipeline?.d.primitive?.topology === 'line-list');
  };
  assert.equal(v.drawLines('path', [[0, 0, 0], [1, 0, 0], [1, 1, 0]], { color: '#ff0000', closed: true }), true);
  let draws = await lineDraws();
  assert.deepEqual(draws.map((c) => c.args[0]), [18], 'three ribbon segments (6 vertices each)');
  assert.equal(v.drawLines('path', new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0]), { pairs: true }), true, 'the same id replaces');
  draws = await lineDraws();
  assert.deepEqual(draws.map((c) => c.args[0]), [12], 'two ribbon segments (6 vertices each)');
  assert.equal(draws.length, 1);
  assert.equal(v.remove('path'), true);
  assert.equal((await lineDraws()).length, 0);
  warnings.length = 0;
  for (const bad of [[[0, 0, 0]], [[0, 0, 0], [1, NaN, 0]], [0, 0, 0, 1], null]) assert.equal(v.drawLines('bad', bad), false);
  assert.equal(v.drawLines('bad', [[0, 0, 0], [1, 0, 0], [2, 0, 0]], { pairs: true }), false);
  assert.equal(warnings.filter((w) => /drawLines\("bad"\)/.test(w)).length > 0, true);
  v.dispose();

  const s = await mount('software');
  warnings.length = 0;
  assert.equal(s.drawLines('path', [[0, 0, 0], [1, 0, 0]]), true);
  assert.ok(warnings.some((w) => /software backend does not draw "topology": lines and points are not shown/.test(w)));
  s.dispose();
});

test('setViews() draws every camera in its part of the canvas', async () => {
  const v = await mount('webgpu'), { width: W, height: H } = v.inspect();
  const map = { eye: [0, 30, 0.01], target: [0, 0, 0] };
  assert.equal(v.setViews([{ rect: [0, 0, 1, 1] }, { rect: [0.75, 0, 0.25, 0.25], camera: map }]), true);
  const frames = await framesOf(v, () => v.advance(0));
  assert.deepEqual(frames.map((f) => [f.view, f.clear]), [[[0, 0, W, H], true], [[W * 0.75, 0, W / 4, H / 4], false]]);
  assert.ok(Math.abs(frames[1].eye[1] - 30) < 0.01);
  assert.ok(Math.abs(frames[0].eye[2] - 8) < 0.01);

  const there = v.project([0, 0, 0], { view: 1 });
  assert.ok(Math.abs(there.x - W * 0.875) < 1 && Math.abs(there.y - H / 8) < 1, `the middle of the small view, got ${there.x}, ${there.y}`);
  texel = stablePickId('b');
  const asked = await framesOf(v, async () => {
    const hit = await v.pickAt(there.x, there.y);
    assert.deepEqual([hit.id, hit.view], ['b', 1]);
  });
  assert.equal(asked.at(-1).into, null, 'picking another view shows nothing');
  assert.ok(Math.abs(asked.at(-1).eye[1] - 30) < 0.01);

  warnings.length = 0;
  assert.equal(v.setViews([{ rect: [0, 0, 2, 1] }]), false);
  assert.ok(warnings.some((w) => /setViews: rect is/.test(w)));
  assert.equal((await framesOf(v, () => v.advance(0))).length, 2, 'a wrong list changes nothing');
  assert.equal(v.setViews([]), true);
  assert.deepEqual((await framesOf(v, () => v.advance(0))).map((f) => f.view), [null]);
  v.dispose();

  const s = await mount('software');
  warnings.length = 0;
  assert.equal(s.setViews([{ rect: [0, 0, 1, 1] }]), false);
  assert.ok(warnings.some((w) => /setViews\(\) needs WebGPU/.test(w)));
  assert.equal(s.setViews(null), true);
  s.dispose();
});

test('renderToTexture() draws a camera into a texture and leaves the screen alone', async () => {
  const v = await mount('webgpu'), above = { eye: [0, 30, 0.01], target: [0, 0, 0] };
  await v.advance(0);
  const before = v.project('b'), errors = log.errors.length;
  const tex = v.renderToTexture(above, { width: 128, height: 64 });
  assert.deepEqual([tex.width, tex.height, tex.format], [128, 64, 'rgba8unorm']);
  assert.ok(log.calls.some((c) => c.pass.colorAttachments?.[0]?.view?.tex === tex));
  assert.deepEqual(v.project('b'), before);
  assert.equal(v.setTexture('red', 'baseColorTexture', tex), true);
  await v.whenTexturesReady(); await v.advance(0);
  // A mirror is drawn again every so often: the texture stays, and its picture is copied again.
  assert.equal(v.renderToTexture(above, { width: 128, height: 64, texture: tex }), tex);
  tex.content.set('0/0', 'second picture');
  v.setTexture('red', 'baseColorTexture', tex); await v.advance(0); log.calls.length = 0; await v.advance(0);
  assert.match(JSON.stringify(drawnObjects(log.calls)), /second picture/);
  const larger = v.renderToTexture(above, { width: 256, height: 64, texture: tex });
  assert.notEqual(larger, tex);
  assert.equal(tex.destroyed, true);
  assert.deepEqual(log.errors.slice(errors), []);
  v.dispose();

  const s = await mount('software'), made = s.renderToTexture({ eye: [0, 0, 8], target: [0, 0, 0] }, { width: 32, height: 16 });
  assert.deepEqual([made.width, made.height, made.rgba.length], [32, 16, 2048]);
  const at = (8 * 32 + 16) * 4;
  assert.ok(made.rgba[at] > made.rgba[at + 1] * 1.5, 'the red box is in the middle');
  assert.equal(s.setTexture('red', 'baseColorTexture', made), true);
  s.dispose();
});
