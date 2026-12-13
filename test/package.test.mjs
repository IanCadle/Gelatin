// What an app gets from a bundler. package.json says which modules have "sideEffects", so a bundler leaves out every other one
// that nothing is taken from. That is only right while no other module does its work by being imported. The main entry is on the
// list because esbuild otherwise never fills in the tables of the shapes: lathe, extrude2D, text3D and others then throw.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { drawnObjects } from './helpers/drawn.mjs';

install();
globalThis.requestAnimationFrame = (f) => setTimeout(() => f(performance.now()), 4);
globalThis.cancelAnimationFrame = clearTimeout;
const resolveDir = fileURLToPath(new URL('..', import.meta.url));
async function bundle(contents) {
  const { outputFiles: [{ contents: bytes }] } = await build({ stdin: { contents, resolveDir }, write: false, bundle: true, minify: true, format: 'esm', target: 'es2022', external: ['node:*'] });
  return { size: bytes.length, module: await import(`data:text/javascript;base64,${Buffer.from(bytes).toString('base64')}`) };
}

test('importing the package registers nothing', async () => {
  const seen = [];
  globalThis.HTMLElement = class {};
  globalThis.customElements = { get: () => undefined, define: (name) => seen.push(name) };
  try {
    const { module } = await bundle(`export * from './src/index.mjs';`);
    assert.deepEqual(seen, []);
    module.defineGelatinElement('my-viewer');
    assert.deepEqual(seen, ['my-viewer']);
  } finally { delete globalThis.HTMLElement; delete globalThis.customElements; }
});

test('a bundled page that uses three functions draws its ball', async () => {
  const { module: { createScene, geom, mountViewer } } = await bundle(`export { createScene, geom, mountViewer } from './src/index.mjs';`);
  const scene = createScene();
  scene.add('ball', geom.sphere(1), { color: '#f00' });
  const viewer = await mountViewer(canvas(), scene, { preferredBackend: 'webgpu', strictBackend: true, continuous: false });
  await viewer.advance(0);
  assert.deepEqual(log.errors, []);
  const drawn = drawnObjects(log.calls);
  viewer.dispose(); // before the check: a viewer left open keeps the test running
  assert.equal(Object.keys(drawn).length, 1);
});

test('every shape works in a bundled page, as geom.name and by its name', async () => {
  const { module: { geom, extrude2D, text3D } } = await bundle(`export { geom, extrude2D, text3D, mountViewer } from './src/index.mjs';`);
  const square = [[0, 0], [1, 0], [1, 1], [0, 1]], size = (mesh) => mesh.bounds.size.map((v) => Math.round(v * 1e3) / 1e3);
  for (const extrude of [geom.extrude2D, extrude2D]) assert.deepEqual(size(extrude(square, 2, { axis: 'z' })), [1, 1, 2]);
  for (const text of [geom.text3D, text3D]) assert.ok(text('A').vertexCount > 0);
  assert.equal(geom.involuteGear({ teeth: 12, module: 0.1 }).gearMeta.teeth, 12);
});

test('a page pays only for what it takes', async () => {
  const { size, module } = await bundle(`export { createScene } from './src/index.mjs';`);
  assert.equal(module.createScene().objects.length, 0);
  assert.ok(size < 30_000, `createScene alone is ${size} bytes`);
});

test('the command works through a link, as npm installs it', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'linked-'));
  try {
    fs.symlinkSync(resolveDir, path.join(dir, 'engine'), 'junction');
    const { status, stdout } = spawnSync(process.execPath, [path.join(dir, 'engine', 'gelatin.mjs'), 'help'], { encoding: 'utf8' });
    assert.equal(status, 0);
    assert.match(stdout, /gelatin\.mjs check/);
  } finally { fs.unlinkSync(path.join(dir, 'engine')); fs.rmdirSync(dir); }
});
