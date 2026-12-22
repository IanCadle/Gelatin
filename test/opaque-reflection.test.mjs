import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, install, log } from './helpers/fake-gpu.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { readAsyncOption } from '../src/viewer/viewer-io.mjs';
import { createScene, defineMaterial, geom, packCompactScatter } from '../src/index.mjs';

install();
const camera = { eye: [0, 3, 6], target: [0, 0, 0], up: [0, 1, 0], near: .03, far: 100 };
async function open(opts = {}) {
  const scene = createScene('outdoor');
  const shape = geom.sphere(.56, 8, 6);
  const field = defineMaterial(({ uniform, vec3 }) => ({ color: vec3(.2, .6, .1), roughness: uniform('r', .45) }));
  scene.add('solid', shape, field, { layerMask: 2 });
  scene.add('glass', shape, { opacity: .3 }, { layerMask: 2 });
  scene.add('excluded', geom.sphere(.6, 8, 8), { color: '#fa0' }, { layerMask: 2 });
  scene.add('off-layer', shape, { color: '#cc8' }, { layerMask: 1 });
  for (const mask of [1, 2]) scene.addScatter('grass' + mask, shape, { color: '#9cf' },
    packCompactScatter([{pos: [0, 1, 0]}]), 1, {layerMask: mask});
  const r = new WebGpuCinemaRenderer({ msaa: 1, taa: true, ssao: true, shadows: false, ...opts });
  await r.init(canvas()); await r.setScene(scene);
  r.render(camera, 0, {force: true}); await r.whenReady();
  log.calls.length = 0;
  return r;
}

test('opaque HDR reflection captures fields, filtered scatter and sky without post effects', async () => {
  const r = await open();
  try {
    const h = await r.createPlanarReflection({pos: [0, -1, 0], normal: [0, 1, 0],
      excludeIds: ['excluded'], layerMask: 2, resolutionScale: .375, updateInterval: 0, opaqueOnly: true});
    const savedDepth = r._hasDepth;
    assert.equal(h.update(camera, .1), true);
    assert.equal(h.texture.format, 'rgba16float');
    assert.equal(h.texture.width, Math.round(r.width * .375));
    assert.equal(h.texture.height, Math.round(r.height * .375));
    const targetDraws = log.calls.filter(c => c.pass.colorAttachments?.[0]?.view?.tex === h.texture);
    assert.deepEqual(targetDraws.map(c => c.kind), ['drawIndexed', 'drawIndexedIndirect', 'draw']);
    assert.equal(targetDraws[0].args[4], r._world.records.find('solid').slot);
    assert.equal(targetDraws[1].args[0], r._world.scatter[1].draw);
    assert.equal(r._hasDepth, savedDepth);
    assert.equal(r._world.records.find('excluded').visible, true);
    assert.ok(!log.calls.some(c => c.pass.label === 'hdr-transparent'));
    assert.deepEqual(log.errors, []);
    log.calls.length = 0;
    h.setOptions({ opaqueOnly: false });
    assert.equal(h.update(camera, .2), true);
    assert.ok(log.calls.some(c => c.pass.label === 'hdr-transparent'));
  } finally { r.dispose(); }
});

test('opaque-only flag leaves incompatible capture modes on the normal render path', async () => {
  for (const [settings, capture] of [
    [{}, {format: 'rgba8unorm'}],
    [{}, {stencil: true}],
    [{stencil: true}, {}],
    [{msaa: 4, taa: false}, {}],
  ]) {
    const r = await open(settings);
    try {
      const tex = r.renderToTexture(camera, .2, {format: 'rgba16float', layerMask: 2, opaqueOnly: true, ...capture});
      assert.ok(tex);
      assert.ok(!log.calls.some(c => c.pass.label === 'rtt-opaque-hdr'));
      assert.ok(log.calls.some(c => c.pass.label === 'hdr-transparent'));
      tex.destroy();
    } finally { r.dispose(); }
  }
});

test('alternating reflection sizes reuse a bounded pair of depth attachments', async () => {
  const r = await open();
  let fresh;
  const capture = (width, height) => {
    log.calls.length = 0;
    const tex = r.renderToTexture(camera, .2, { width, height, format: 'rgba16float', layerMask: 2, opaqueOnly: true });
    const pass = log.calls.find(c => c.pass.label === 'rtt-opaque-hdr').pass;
    const view = pass.depthStencilAttachment.view;
    assert.equal(view.tex.width, width);
    assert.equal(view.tex.height, height);
    assert.equal(view.tex.destroyed, false);
    assert.equal(pass.depthStencilAttachment.depthLoadOp, 'clear');
    tex.destroy();
    return view;
  };
  try {
    const base = r.getTelemetry().vramBreakdownMB.targets;
    const first = capture(512, 512);
    const second = capture(512, 256);
    assert.equal(capture(512, 512), first);
    assert.equal(capture(512, 256), second);
    assert.equal(r.getTelemetry().vramBreakdownMB.targets, base + 1.5);
    const third = capture(256, 256);
    assert.equal(first.tex.destroyed, true);
    assert.equal(second.tex.destroyed, false);
    assert.equal(r.getTelemetry().vramBreakdownMB.targets, base + .75);
    r.resize(r.width + 1, r.height);
    assert.equal(second.tex.destroyed, true);
    assert.equal(third.tex.destroyed, true);
    fresh = capture(512, 256);
    assert.notEqual(fresh, second);
    assert.deepEqual(log.errors, []);
  } finally { r.dispose(); }
  assert.equal(fresh.tex.destroyed, true);
});

test('viewer.renderToTexture option reader forwards opaqueOnly without warnings', () => {
  const notes = [];
  const parsed = readAsyncOption('renderToTexture', { format: 'rgba16float', opaqueOnly: true }, (msg) => notes.push(msg));
  assert.deepEqual(notes, []);
  assert.equal(parsed.format, 'rgba16float');
  assert.equal(parsed.opaqueOnly, true);
});
