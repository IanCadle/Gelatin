import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene, bevelBox } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { canvas, install } from './helpers/fake-gpu.mjs';
import * as ops from '../src/gpu/renderer-ops.mjs';
import { buildLeanDirectPbrWgsl, FIXED_SUN_BIT, traitBits } from '../src/gpu/pbr-include.mjs';

test('shadow draw prefixes follow populated records, including reused slots', () => {
  const data = new Float32Array(160 * 8);
  const s = {words: new Uint32Array(data.buffer), count: 160};
  assert.equal(ops.shadowDrawCount(s), 0);
  data[51 * 8 + 3] = -1;
  assert.equal(ops.shadowDrawCount(s), 52);
  data[159 * 8 + 3] = .8;
  assert.equal(ops.shadowDrawCount(s), 160);
  data[159 * 8 + 3] = 0;
  assert.equal(ops.shadowDrawCount(s), 52);
});

test('a moving fixed sun focus reuses the static landscape depth, including across caster updates', async () => {
  install();
  const landscape = { center: [10, 2, 0], radius: 520, back: 600, near: 1, far: 1200, layerMask: 16 };
  const bounds = x => ({ center: [x, 0, 0], radius: 24, focus: [x, 0, 18], landscape });
  const scene = createScene({ shadowBounds: bounds(0) });
  scene.add('box', bevelBox(2, 2, 2, .1, 1), {color:'#ccaa88'}, {castShadow:true});
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: true, shadowSize: 1024 });
  try {
    await r.init(canvas(320, 180));
    await r.setScene(scene);
    await r.whenReady();
    const passes = [], draw = r._drawShadow.bind(r);
    r._drawShadow = (encoder, slot, ...args) => {
      passes.push(slot);
      return draw(encoder, slot, ...args);
    };
    let t = 0;
    const render = () => r.render({pos:[0,2,10],target:[0,0,0]}, t += .1, {force:true});
    render();
    assert.deepEqual(passes.splice(0), [0,1]);
    assert.notDeepEqual(r._sunMatrices[0], r._sunMatrices[1]);
    const wide = r._sunMatrices[1].slice();
    for (const x of [-130, -13, 1, 30, 200]) {
      r.setEnvironment({ shadowBounds: bounds(x) });
      r.updateTransformXYZ('box', x, 0, 0);
      render();
      assert.deepEqual(passes.splice(0), [0]);
      assert.deepEqual(r._sunMatrices[1], wide);
      assert.deepEqual([...r._fF.slice(288,292)], [-520,x,0,-18]);
    }
    r.invalidateSunShadow();
    render();
    assert.deepEqual(passes.splice(0), [0,1]);
    r.setEnvironment({ sunAzimuth: 79 });
    render();
    assert.deepEqual(passes.splice(0), [0,1]);
    assert.notDeepEqual(r._sunMatrices[1], wide);
    render();
    assert.deepEqual(passes.splice(0), []);
    r.setEnvironment({ shadowBounds: { center: [210,0,0], radius: 12, focus: [210,0,9] } });
    render();
    assert.deepEqual(passes.splice(0), [0]);
    assert.equal(r._fF[288], 1e9);
  } finally { r.dispose(); }
});

test('cold lean direct shader omits fixed-sun landscape code until shadowBounds uses focus or landscape', () => {
  const baseTraits = traitBits({ SKY: 1, SHADOW: 1 });
  const cold = buildLeanDirectPbrWgsl(baseTraits, false, { simpleMat: true, agxOnly: true });
  assert.ok(cold.length < 9000, `expected cold direct shader < 9000 chars, got ${cold.length}`);
  assert.equal(cold.includes('landscapeVis'), false);
  const fixed = buildLeanDirectPbrWgsl(baseTraits | FIXED_SUN_BIT, false, { simpleMat: true, agxOnly: true });
  assert.equal(fixed.includes('landscapeVis'), true);
});
