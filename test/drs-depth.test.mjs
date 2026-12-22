import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, install } from './helpers/fake-gpu.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { createScene, geom } from '../src/index.mjs';

install();
const camera = { eye: [0, 3, 6], target: [0, 0, 0], up: [0, 1, 0], near: .03, far: 100 };

for (const [label, gpuCull, useBundles] of [['direct', false, false], ['bundle', false, true], ['culler', true, false]]) test(`DRS matches depth prepass and opaque raster bounds (${label})`, async () => {
  const scene = createScene('outdoor');
  scene.add('solid', geom.sphere(.56, 8, 6), { color: '#cc8' });
  for (let i = 0; i < 9; i++) scene.addLight({ pos: [0, i + 1, 0], intensity: .1, range: 3 });
  const r = new WebGpuCinemaRenderer({ gpuCull, msaa: 1, taa: true, ssao: true, shadows: false });
  await r.init(canvas(322, 182));
  try {
    await r.setScene(scene);
    r.render(camera, 0, { force: true });
    await r.whenReady();
    if (gpuCull === true) {
      await r._cullerLoading;
      r.render(camera, .01, { force: true });
      r._culler.getDepthPipeline('pO');
      await new Promise(resolve => setImmediate(resolve));
      await r.whenReady();
    }
    if (useBundles) {
      r.device.createRenderBundleEncoder = () => ({
        setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {}, drawIndexed() {},
        finish() { return {}; },
      });
      r._pipes.depthOnlyBundles = true;
    } else if (gpuCull === false) {
      r._pipes.depthOnlyBundles = false;
    }
    r._selectionIds = new Set(['solid']);
    r._selectionPass = {
      execute(enc, args) { args.drawSelected(enc, {}, {}); },
      dispose() {},
    };
    const captures = [];
    const makeEncoder = r.device.createCommandEncoder;
    r.device.createCommandEncoder = function (...args) {
      const enc = makeEncoder.apply(this, args);
      const begin = enc.beginRenderPass;
      enc.beginRenderPass = function (desc) {
        const p = begin.call(this, desc);
        if (desc.depthStencilAttachment?.view === r._rt.dv || desc.label === 'selection-mask') {
          const record = { label: desc.label };
          captures.push(record);
          p.setViewport = (...vp) => { record.vp = vp; };
          p.setScissorRect = (...sc) => { record.sc = sc; };
          p.executeBundles = ([bundle]) => { record.bundle = bundle; };
        }
        return p;
      };
      return enc;
    };
    for (const [scale, w, h] of [[.75, 242, 136], [.5, 160, 90], [1, 322, 182]]) {
      captures.length = 0;
      r.setDrsScale(scale);
      r.render(camera, scale, { force: true });
      const [z, opaque] = captures;
      assert.equal(opaque?.label, 'hdr-opaque');
      if (useBundles) assert.ok(z.bundle);
      if (gpuCull === true) assert.equal(z.label, 'cull-z-prepass');
      assert.deepEqual(opaque.vp, scale === 1 ? undefined : [0, 0, w, h, 0, 1]);
      assert.deepEqual(opaque.sc, scale === 1 ? undefined : [0, 0, w, h]);
      assert.deepEqual(z.vp, opaque.vp);
      assert.deepEqual(z.sc, opaque.sc);
      const mask = captures.find(pass => pass.label === 'selection-mask');
      assert.deepEqual(mask.vp, opaque.vp);
      assert.deepEqual(mask.sc, opaque.sc);
    }
  } finally { r.dispose(); }
});
