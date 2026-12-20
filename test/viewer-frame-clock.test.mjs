import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene, mountViewer } from '../src/index.mjs';

test('tracking a moving subject in onTick preserves elapsed time across refresh rates and resets after pause', async (t) => {
  const frames = new Map();
  let id = 0;
  for (const [name, value] of Object.entries({
    requestAnimationFrame: fn => { frames.set(++id, fn); return id; },
    cancelAnimationFrame: key => frames.delete(key),
    ImageData: class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } },
  })) {
    const old = Object.getOwnPropertyDescriptor(globalThis, name);
    t.after(() => { if (old) Object.defineProperty(globalThis, name, old); else delete globalThis[name]; });
    globalThis[name] = value;
  }
  function step(now) {
    assert.equal(frames.size, 1);
    const [[key, fn]] = frames;
    frames.delete(key);
    fn(now);
  }
  const canvas = {
    tagName: 'CANVAS', style: {}, width: 16, height: 12,
    getContext: () => ({ putImageData() {}, drawImage() {} }),
  };
  const deltas = [];
  let simulationTime = 0;
  const viewer = await mountViewer(canvas, createScene(), {
    preferredBackend: 'software', interactive: false, reducedMotion: false,
    onTick(dt, elapsed, v) {
      deltas.push(dt);
      simulationTime = elapsed;
      v.setCamera({ eye: [elapsed, 2, 5], target: [elapsed, 0, 0] });
    },
  });
  t.after(() => viewer.dispose());
  // A zero rAF timestamp is valid. Only the first tick gets the default delta.
  step(0);
  step(8);
  step(40);
  step(290); // Long frames are still clamped to 100 ms.
  viewer.setAutoRender(false);
  assert.equal(frames.size, 0);
  viewer.setAutoRender(true);
  step(8000);
  step(8012);
  assert.deepEqual(deltas, [1 / 60, 0.008, 0.032, 0.1, 1 / 60, 0.012]);
  assert.ok(Math.abs(simulationTime - (2 / 60 + 0.152)) < 1e-10);
});
