import test from 'node:test';
import assert from 'node:assert/strict';
import { log, makeDevice, memory } from './helpers/fake-gpu.mjs';
import { TaauUpscaler } from '../src/gpu/taau.mjs';

for (const mode of ['taau', 'sgsr2']) {
  test(mode + ' copies the whole depth subresource at reduced render scale and expires invalid history', () => {
    const d = makeDevice();
    const size = [321, 181, 1];
    const up = new TaauUpscaler(d, { displayWidth: size[0], displayHeight: size[1], preset: .77, mode });
    const read = GPUTextureUsage.TEXTURE_BINDING;
    const color = d.createTexture({ size, format: 'rgba16float', usage: read });
    const depth = d.createTexture({ size, format: 'depth32float', usage: read | GPUTextureUsage.COPY_SRC });
    const step = (depthTex = depth, rw = 246, rh = 138) => {
      const enc = d.createCommandEncoder();
      const copies = [], copy = enc.copyTextureToTexture;
      enc.copyTextureToTexture = (a, b, dimensions) => {
        assert.equal(a.texture, depthTex);
        assert.equal(b.texture, up.prevDepthTex);
        copies.push(dimensions);
        copy.call(enc, a, b, dimensions);
      };
      const result = up.execute(enc, {
        colorView: color.createView(), depthView: depth.createView(), depthTex, renderWidth: rw, renderHeight: rh,
      });
      d.queue.submit([enc.finish()]);
      return { copies, usedHistory: result.hasPrevDepth };
    };
    try {
      assert.deepEqual(step(), { copies: [size], usedHistory: false });
      assert.equal(up.getPrevDepthView(246, 138), up.prevDepthView);
      assert.equal(up.getPrevDepthView(321, 181), null);
      assert.deepEqual(step(), { copies: [size], usedHistory: true });
      assert.deepEqual(step(depth, 220, 124), { copies: [size], usedHistory: false });
      for (const overrides of [
        { size: [246, 138, 1] }, { size: [321, 182, 1] }, { format: 'depth24plus' },
        { sampleCount: 4 }, { usage: read }, { size: [321, 181, 2] },
      ]) {
        const invalid = d.createTexture({ size, format: 'depth32float', usage: read | GPUTextureUsage.COPY_SRC, ...overrides });
        // The fake device stores these GPUTexture properties on its descriptor.
        invalid.sampleCount = invalid.d.sampleCount ?? 1;
        invalid.depthOrArrayLayers = invalid.layers;
        try {
          assert.deepEqual(step(invalid).copies, []);
          assert.equal(up.getPrevDepthView(246, 138), null);
          assert.equal(step().usedHistory, false);
        } finally { invalid.destroy(); }
      }
      assert.deepEqual(step(up.prevDepthTex).copies, []);
      assert.equal(up.hasPrevDepth, false);
      assert.deepEqual(log.errors, []);
    } finally {
      up.destroy();
      color.destroy();
      depth.destroy();
    }
    assert.equal(memory(d).bytes, 0);
  });
}
