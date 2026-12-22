import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, install, log } from './helpers/fake-gpu.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { createScene, geom } from '../src/index.mjs';

install();
const camera = { eye: [0, 3, 6], target: [0, 0, 0], up: [0, 1, 0], near: .03, far: 100 };

async function open(opts = {}, pane = { opacity: .3 }) {
  const scene = createScene('outdoor');
  const shape = geom.sphere(.56, 8, 6);
  scene.add('solid', shape, { color: '#cc8' });
  scene.add('pane', shape, pane);
  const r = new WebGpuCinemaRenderer({ gpuCull: 'bounds', msaa: 1, taa: true, ssao: true, ssgi: true, shadows: false, ...opts });
  await r.init(canvas());
  await r.setScene(scene);
  r.render(camera, 0, { force: true });
  await r.whenReady();
  return r;
}

function frame(r, direct) {
  const copies = [];
  const makeEncoder = r.device.createCommandEncoder;
  r.device.createCommandEncoder = function (...args) {
    const enc = makeEncoder.apply(this, args);
    const copy = enc.copyTextureToTexture;
    enc.copyTextureToTexture = function (a, b, size) {
      copies.push(b.texture);
      return copy.call(this, a, b, size);
    };
    return enc;
  };
  log.calls.length = 0;
  try { r.render(camera, .1, { force: true }); }
  finally { r.device.createCommandEncoder = makeEncoder; }
  const rt = r._rt;
  const depth = direct ? (rt.dDepthV ?? rt.dv) : rt.odv;
  assert.equal(copies.includes(rt.od), !direct, 'opaque depth copy');
  assert.equal(copies.includes(rt.oc), !direct, 'opaque color copy');
  const input = (label, i) => log.calls.find(c => c.pass.label === label).groups[0].entries[i].resource;
  assert.ok(input('ssao-gen', 1) === depth);
  assert.ok(input('ssao-gen', 2) === (direct ? rt.hv : rt.ocv));
  assert.ok(input('ssao-blur-0', 2) === depth);
  assert.ok(input('ssao-blur-1', 2) === depth);
  const transparency = log.calls.findIndex(c => c.pass.label === 'hdr-transparent' || c.pass.label === 'hdr-wboit');
  assert.ok(transparency > log.calls.findIndex(c => c.pass.label === 'ssao-blur-1'));
  assert.deepEqual(log.errors, []);
}

test('bounds mode reads opaque color and depth in place before transparency, even after rebinding with copies allocated', async () => {
  const r = await open();
  try {
    assert.ok(r._rt.odv && r._rt.ocv);
    frame(r, true);
    r._preLightingHook = () => {};
    frame(r, false);
    r._preLightingHook = null;
    r._bind();
    frame(r, true);
  } finally { r.dispose(); }
});

test('bounds mode also skips depth copies for SSAO without GI before WBOIT', async () => {
  const r = await open({ ssgi: false, wboit: true }, { opacity: .4, layer: 'wboit' });
  try {
    frame(r, true);
    const depth = log.calls.find(c => c.pass.label === 'hdr-wboit').pass.depthStencilAttachment;
    assert.ok(depth.depthReadOnly || depth.depthStoreOp === 'store');
  } finally { r.dispose(); }
});

test('ordinary rendering and refractive glass keep the original opaque snapshots', async () => {
  for (const [opts, pane] of [[{ gpuCull: false }], [{}, { transmission: .9 }]]) {
    const r = await open(opts, pane);
    try { frame(r, false); }
    finally { r.dispose(); }
  }
});
