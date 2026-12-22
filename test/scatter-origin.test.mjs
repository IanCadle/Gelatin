import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, install, log } from './helpers/fake-gpu.mjs';
import { createScene, geom, packCompactScatter } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';

install();
const near = [0, 2, 5], far = [289, 270, -301];
const read = (layer, index = 0) => Array.from(new Float32Array(layer.records.mem.buffer, index * 32, 3));
const tail = (layer, index = 0) => Array.from(new Uint32Array(layer.records.mem.buffer, index * 32 + 12, 5));
async function open(t) {
  const scene = createScene('outdoor'), shape = geom.sphere(.4, 8, 6);
  const records = packCompactScatter([
    {pos: [290, 269, -310], scale: .85, tint: [.3, .5, .7]},
    {pos: [3.125, 1, -8], scale: 2, tint: [.75, 1, .25]},
  ]);
  scene.addScatter('near', shape, {}, records, 2, {rangeFromOrigin: true, maxDistance: 30});
  scene.addScatter('far', shape, {}, records, 2, {rangeFromOrigin: true, minDistance: 30});
  const r = new WebGpuCinemaRenderer({msaa: 1, shadows: true, ssao: false});
  await r.init(canvas());
  t.after(() => r.dispose());
  await r.setScene(scene);
  let time = 0;
  function render(eye) {
    r.render({eye, target: [eye[0], eye[1], eye[2] - 1]}, time += .02, {force: true});
  }
  render(near);
  await r.whenReady();
  return {r, w: r._world, render, records};
}

test('scatter visibility, shadows and draw/pick records share the camera origin only on sector changes', async t => {
  const {r, w, render, records} = await open(t);
  const original = records.slice(0);
  const [a, b] = w.scatter, buffer = a.records, metadata = tail(a);
  const q = r.device.queue, write = q.writeBuffer;
  let writes = 0;
  q.writeBuffer = (target, ...args) => { if (target === buffer) writes++; write.call(q, target, ...args); };
  render(far);
  assert.deepEqual([...w.rteOrigin], [256, 256, -512]);
  for (const s of [a, b]) {
    assert.deepEqual(read(s), [34, 13, 202]);
    assert.deepEqual([...s.cullF.slice(28, 31)], [33, 14, 211]);
    assert.equal(s.cullGroup.entries[1].resource.buffer, s.records);
    assert.equal(s.shadowGroup.entries[0].resource.buffer, s.records);
    assert.equal(s.drawGroup.entries[0].resource.buffer, s.records);
    assert.deepEqual(s.low, [3.125, 1, -310]);
    assert.deepEqual(s.high, [290, 269, -8]);
  }
  assert.equal(writes, 1);
  render([301, 271, -302]);
  assert.equal(writes, 1, 'moving within a sector must not re-upload scatter');
  render([10_000_000, 270, -301]);
  render(near);
  assert.equal(writes, 3);
  assert.equal(a.records, buffer);
  assert.deepEqual(read(a, 1), [3.125, 1, -8], 'no accumulated f32 rebasing error');
  assert.deepEqual(tail(a), metadata);
  assert.deepEqual(records, original);
  assert.deepEqual(log.errors, []);
});

test('a subrange update in a nonzero sector survives subsequent shifts and keeps world-space bounds', async t => {
  const {r, w, render} = await open(t);
  const [a, b] = w.scatter;
  render(far);
  const edit = packCompactScatter([{pos: [313.5, 275, -328], scale: 1.5, tint: [1, .2, .4]}]);
  const source = edit.slice(0);
  assert.ok(r.updateScatter('near', new Uint8Array(edit), 1));
  assert.deepEqual(read(a, 1), [57.5, 19, 184]);
  assert.deepEqual(read(a), [34, 13, 202]);
  assert.deepEqual(read(b, 1), [-252.875, -255, 504]);
  assert.deepEqual(a.high, [313.5, 275, -8]);
  assert.equal(a.low[2], -328);
  const metadata = tail(a, 1);
  render(near);
  assert.deepEqual(read(a, 1), [313.5, 275, -328]);
  assert.deepEqual(tail(a, 1), metadata);
  assert.deepEqual(edit, source);
});

test('scatter layers loaded after an origin shift start in the active sector', async t => {
  const {w, render} = await open(t);
  render(far);
  w.reloadScatter();
  assert.deepEqual(read(w.scatter[0]), [34, 13, 202]);
  render(near);
  assert.deepEqual(read(w.scatter[0]), [290, 269, -310]);
});

test('large layers retain metadata and positions across chunk boundaries and temporary exclusions', async t => {
  const {w, render} = await open(t);
  const count = 32771, raw = new Uint32Array(count * 8);
  const sample = new Uint32Array(packCompactScatter([{pos: [290, 269, -310], scale: .85, tint: [1, 1, 1]}]));
  for (let k = 0; k < count; k++) raw.set(sample, k * 8);
  const f = new Float32Array(raw.buffer);
  f[32768 * 8] = 305;
  f[(count - 1) * 8] = 318;
  w.scene.scatterLayers[0].records = raw;
  w.scene.scatterLayers[0].count = count;
  w.reloadScatter();
  const layers = w.scatter, large = layers[0], metadata = tail(large, count - 1);
  // renderToTexture temporarily filters layers using excludeIds.
  w.scatter = layers.slice(1);
  try { render(far); } finally { w.scatter = layers; }
  assert.deepEqual(read(large, 32767), [34, 13, 202]);
  assert.deepEqual(read(large, 32768), [49, 13, 202]);
  assert.deepEqual(read(large, count - 1), [62, 13, 202]);
  assert.deepEqual(tail(large, count - 1), metadata);
  assert.equal(f[32768 * 8], 305);
  assert.deepEqual(log.errors, []);
});
