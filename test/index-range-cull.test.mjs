import test from 'node:test';
import assert from 'node:assert/strict';
import { visibleBatches } from '../src/gpu/batch-cull.mjs';
import { canvas, install, log } from './helpers/fake-gpu.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { createScene, geom } from '../src/index.mjs';

const planes = [1,0,0,1, -1,0,0,1, 0,1,0,1, 0,-1,0,1, 0,0,1,1, 0,0,-1,1];
const origin = [500, 0, 0];
const chunk = 4096 * 3;

function makeBatch(xs) {
  const positions = new Float32Array(xs.length * 9);
  const indices = new Uint16Array(xs.length * chunk);
  for (const [i,x] of xs.entries()) {
    positions.set([x,-.2,0, x+.1,.3,0, x+.1,.1,.1], i * 9);
    for (let j = 0; j < chunk; j++) indices[chunk * i + j] = 3 * i + j % 3;
  }
  const bounds = { center: [4,0,0], half: [5,1,1] };
  const mesh = { bounds, source: { positions, indices }, count: indices.length, firstIndex: 20, baseVertex: 41, indexFormat: 'uint16' };
  const r = { center: [504,0,0], mesh, matrix: [1,0,0,0,0,1,0,0,0,0,1,0], material: { look: {} } };
  return { n: 1, first: 7, layerMask: 1, pipe: 'pO', r, mesh };
}
const visible = it => visibleBatches({ main: [it] }, planes, origin, 1).main;

test('static opaque batches skip hidden index spans without reordering vertices or changing shadow draws', () => {
  const it = makeBatch([8,0,0,8,0,8]);
  const lists = { main: [it], shadow: [it], glass: [it] };
  const result = visibleBatches(lists, planes, origin, 1);
  assert.deepEqual(result.main.map(s => [s.mesh.firstIndex, s.mesh.count]), [[20 + chunk, 2 * chunk], [20 + 4 * chunk, chunk]]);
  for (const s of result.main) {
    assert.equal(s.mesh.source, it.mesh.source);
    assert.equal(s.mesh.indexFormat, 'uint16');
    assert.equal(s.mesh.baseVertex, 41);
    assert.equal(s.first, 7);
    assert.equal(s.r, it.r);
  }
  assert.equal(it.mesh.count, 6 * chunk);
  assert.equal(result.shadow, lists.shadow);
  assert.equal(result.glass, lists.glass);
});

test('camera-relative transforms and streamed position changes update range culling', () => {
  const it = makeBatch([8,0,8]);
  assert.equal(visible(it)[0].mesh.count, chunk);
  it.r.matrix = [0,0,-2,0, 0,1,0,0, 1,0,0,0];
  it.r.center = [500,0,8];
  assert.deepEqual(visible(it).map(s => s.mesh.firstIndex), [20,20 + 2 * chunk]);
  it.mesh.source.positions.fill(8);
  it.mesh.bounds = { center: [4,4,4], half: [5,5,5] };
  it.r.center = [504,4,8];
  assert.deepEqual(visible(it), []);
  it.mesh.source.positions.fill(0);
  it.r.center = [500,0,0];
  it.mesh.bounds = { center: [0,0,0], half: [5,5,5] };
  assert.deepEqual(visible(it), [it]);
});

test('moving meshes, submeshes, custom shaders and instanced draws stay intact', () => {
  const it = makeBatch([8,0,8]);
  for (const patch of [{ sk: true }, { n: 2 }, { uniforms: {} }, { mesh: { ...it.mesh, firstIndex: 23 } }]) {
    const special = { ...it, ...patch };
    assert.deepEqual(visible(special), [special]);
  }
  for (const look of [{ wind: .1 }, { fieldGraph: {} }, { wireframe: true }, { billboard: true }]) {
    it.r.material.look = look;
    assert.deepEqual(visible(it), [it]);
  }
});

test('many isolated visible spans stay ordered, complete and within ten extra draws', () => {
  const it = makeBatch(Array.from({ length: 64 }, (_, i) => i % 2 ? 8 : 0));
  const draws = visible(it);
  assert.ok(draws.length <= 11);
  for (let i = 0; i < 64; i += 2) {
    const start = i * chunk + 20;
    assert.equal(draws.filter(s => s.mesh.firstIndex <= start && s.mesh.firstIndex + s.mesh.count >= start + chunk).length, 1);
  }
});

test('GPU depth and colour submissions agree, while the light retains the entire caster', async () => {
  install();
  const scene = createScene({ preset: 'outdoor', shadowBounds: { center: [3,0,0], radius: 15 } });
  const source = makeBatch([8,0,8]).mesh.source;
  scene.add('tiles', geom.raw({ ...source, computeDerivatives: false }), { color: '#333333' });
  for (let i = 0; i < 9; i++) scene.addLight({ type: 'point', pos: [i,1,0] });
  const r = new WebGpuCinemaRenderer({ msaa: 1, taa: true, shadows: true, gpuCull: 'bounds' });
  const cam = { eye: [0,0,3], target: [0,0,0], fov: 42 };
  try {
    await r.init(canvas());
    await r.setScene(scene);
    r.render(cam, .1, { force: true });
    await r.whenReady();
    log.calls.length = 0;
    r.invalidateSunShadow();
    r.render(cam, .16, { force: true });
    const draws = log.calls.filter(c => c.kind === 'drawIndexed');
    const [shadow, depth, colour] = draws;
    assert.equal(draws.length, 3);
    assert.equal(shadow.pass.label, 'sun-shadow-c0');
    assert.deepEqual(shadow.args.slice(0,3), [3*chunk,1,0]);
    assert.equal(colour.pass.label, 'hdr-opaque');
    assert.deepEqual(colour.args.slice(0,3), [chunk,1,chunk]);
    assert.deepEqual(depth.args, colour.args);
    assert.deepEqual(log.errors, []);
  } finally { r.dispose(); }
});

test('A detailed mesh can opt out of depth prefill while retaining opaque and shadow coverage', async () => {
  install();
  const scene = createScene({ preset: 'outdoor', shadowBounds: { center: [3,0,0], radius: 15 } });
  const source = makeBatch([8,0,8]).mesh.source;
  const m=geom.raw({ ...source, computeDerivatives: false }); m.depthPrepass=false;
  scene.add('tiles', m, { color: '#333333' });
  for (let i = 0; i < 9; i++) scene.addLight({ type: 'point', pos: [i,1,0] });
  const r = new WebGpuCinemaRenderer({ msaa: 1, taa: true, shadows: true, gpuCull: 'bounds' });
  const cam = { eye: [0,0,3], target: [0,0,0], fov: 42 };
  try {
    await r.init(canvas());
    await r.setScene(scene);
    r.render(cam, .1, { force: true });
    await r.whenReady();
    log.calls.length = 0;
    r.invalidateSunShadow();
    r.render(cam, .16, { force: true });
    const draws = log.calls.filter(c => c.kind === 'drawIndexed');
    const [shadow, colour] = draws;
    assert.equal(draws.length, 2);
    assert.equal(shadow.pass.label, 'sun-shadow-c0');
    assert.deepEqual(shadow.args.slice(0,3), [3*chunk,1,0]);
    assert.equal(colour.pass.label, 'hdr-opaque');
    assert.deepEqual(colour.args.slice(0,3), [chunk,1,chunk]);

    assert.deepEqual(log.errors, []);
  } finally { r.dispose(); }
});
