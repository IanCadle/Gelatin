// Small facts that an app relies on and that no picture shows clearly.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene, geom, mountViewer } from '../src/index.mjs';
import { parseGLTF } from '../src/gltf/index.mjs';
import { install, canvas } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';

install();
globalThis.requestAnimationFrame = (f) => setTimeout(() => f(performance.now()), 4);
globalThis.cancelAnimationFrame = clearTimeout;

for (const [preferredBackend, make] of [['webgpu', canvas], ['webgl2', webgl2Canvas]]) {
  test(`${preferredBackend}: project() gives page pixels: right is larger x, up is smaller y`, async () => {
    const scene = createScene(), at = { middle: [0, 0, 0], right: [1, 0, 0], up: [0, 1, 0] };
    for (const [id, pos] of Object.entries(at)) scene.add(id, geom.sphere(0.1), { color: '#fff' }, { pos });
    const viewer = await mountViewer(make(), scene, { preferredBackend, strictBackend: true, continuous: false, paused: true, autoFrame: false });
    viewer.setCamera({ eye: [0, 0, 5], target: [0, 0, 0], fovDeg: 90 }, { immediate: true });
    await viewer.advance(0);
    const [middle, right, up] = Object.keys(at).map((id) => viewer.project(id));
    viewer.dispose();
    // At 90 degrees and distance 5, one unit is a tenth of the height.
    const unit = middle.y * 2 / 10, near = (a, b) => assert.ok(Math.abs(a - b) < 0.01, `${a}, expected ${b}`);
    assert.ok(unit > 0);
    near(right.x - middle.x, unit); near(right.y, middle.y);
    near(up.y - middle.y, -unit); near(up.x, middle.x);
  });
}

test('a glTF material that says nothing gets the defaults of the format', async () => {
  const read = async (...materials) => (await parseGLTF({ asset: { version: '2.0' }, materials }, [])).materials;
  const [empty, pbr, both] = await read({}, { pbrMetallicRoughness: {} }, { doubleSided: true });
  for (const m of [empty, pbr]) assert.deepEqual([m.metallic, m.roughness, Boolean(m.doubleSided)], [1, 1, false]);
  assert.equal(both.doubleSided, true);
});
