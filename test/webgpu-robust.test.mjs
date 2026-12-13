// What the WebGPU renderer, the viewer and meshlets do at bad moments: a graphics card lost during edits and loads,
// dispose() during loading, textures the caller frees, camera jumps, hidden elements and nonsense values.
import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, devices, install, log, makeDevice, memory } from './helpers/fake-gpu.mjs';
import { drawnObjects } from './helpers/drawn.mjs';
import { createScene, defineMaterial, geom, mountViewer, packCompactScatter, stablePickId } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { attachMeshletRuntime, buildMeshletHierarchy } from '../src/meshlet/index.mjs';

install();
const said = [];
console.warn = console.error = (...a) => { said.push(a.map((x) => x?.message ?? x).join(' ')); };
const warned = (pattern) => assert.ok(said.some((w) => pattern.test(w)), `a message like ${pattern}; got:\n${said.slice(-4).join('\n')}`);
test.beforeEach(() => { log.errors.length = said.length = 0; });

const CAMERA = { eye: [4, 3, 20], target: [4, 0, 0] }, BALL = geom.sphere(0.7, 10, 8), ASSET = buildMeshletHierarchy(geom.sphere(1, 24, 18));
const tick = (ms = 1) => new Promise((r) => setTimeout(r, ms));
const frame = (r, camera = CAMERA) => r.render(camera, 0, { force: true });
const settle = async (r) => { for (let i = 0; i < 3; i++) { frame(r); await r.whenTexturesReady(); await tick(); } };
const open = async (scene, opts = {}) => {
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ...opts });
  await r.init(canvas()); await r.setScene(scene); await settle(r);
  return r;
};
const drawn = (r) => { log.calls.length = 0; frame(r); return drawnObjects(log.calls); };
const lose = async () => { devices.at(-1).lose({ reason: 'unknown', message: 'test' }); await tick(0); };
const one = (material = { color: '#f00' }, more = {}) => ({ objects: [{ id: 'a', mesh: BALL, material, ...more }] });
const picture = (n) => ({ rgba: new Uint8Array(16 * 16 * 4).fill(n), width: 16, height: 16 });
const onCard = (device = devices.at(-1), usage = 1 | 4) => device.createTexture({ size: [16, 16], format: 'rgba8unorm', usage });

test('a line strip is drawn without a mistake', async () => {
  const r = await open(one(undefined, { mesh: { ...geom.sphere(1, 6, 4), topology: 'line-strip' } }));
  frame(r);
  assert.deepEqual(log.errors, []);
  r.dispose();
});
