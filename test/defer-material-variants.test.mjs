import test from 'node:test';
import assert from 'node:assert/strict';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { traitBits } from '../src/gpu/pbr-include.mjs';
import { prepareMountConfig } from '../src/viewer/viewer-io.mjs';

const scene = traitBits({ SKY: true, SHADOW: true, COAT: true, PICTURES: true });
const rough = { localTraits: 0 }, coated = { localTraits: traitBits({ COAT: true }) };

async function fixture(t) {
  const scheduled = [], jobs = [];
  const before = globalThis.requestIdleCallback;
  globalThis.requestIdleCallback = cb => scheduled.push(cb);
  t.after(() => {
    if (before) globalThis.requestIdleCallback = before;
    else delete globalThis.requestIdleCallback;
  });
  const { rendererOptions } = prepareMountConfig({ gpuCull: 'bounds', deferMaterialVariants: true }, assert.fail, x => x);
  const r = new WebGpuCinemaRenderer(rendererOptions);
  r.device = {
    createPipelineLayout: desc => desc,
    createShaderModule: desc => desc,
    createRenderPipelineAsync: async desc => desc,
  };
  const p = r._pipes = r._makePipes({});
  p.traits = scene;
  await p.ensureTrimmed(['pO'], scene);
  const full = p.use('pO');
  r.device.createRenderPipelineAsync = desc => new Promise(resolve => jobs.push(() => resolve(desc)));
  const tick = async () => {
    assert.equal(scheduled.length, 1);
    scheduled.shift()();
    await new Promise(resolve => setImmediate(resolve));
  };
  return { r, p, full, jobs, scheduled, tick };
}

test('deferred material variants keep the scene pipeline through startup and serialize idle jobs', async t => {
  const { r, p, full, jobs, scheduled, tick } = await fixture(t);
  assert.equal(p.useMaterial('pO', rough), full);
  assert.equal(p.building.size, 0);
  assert.equal(scheduled.length, 0);
  await r.whenReady();
  r.resumeMaterialVariants();
  r.resumeMaterialVariants();
  for (let i = 0; i < 20; i++) {
    assert.equal(p.useMaterial('pO', rough), full);
    assert.equal(p.useMaterial('pO', coated), full);
  }
  await tick();
  assert.equal(jobs.length, 1);
  assert.equal(scheduled.length, 0);
  assert.equal(p.useMaterial('pO', rough), full);
  jobs.shift()();
  await p.idle();
  assert.notEqual(p.useMaterial('pO', rough), full);
  assert.equal(p.useMaterial('pO', coated), full);
  await tick();
  assert.equal(jobs.length, 1);
  jobs.shift()();
  await p.idle();
  assert.equal(p.useMaterial('pO', coated).fragment.constants.G4_COAT, 1);
  assert.equal(p.use('pO'), full);
  assert.equal(scheduled.length, 0);
});

test('stale queued work is discarded on trait changes and renderer replacement', async t => {
  const { r, p, jobs, tick } = await fixture(t);
  r.resumeMaterialVariants();
  p.useMaterial('pO', rough);
  p.traits = 0;
  await tick();
  assert.equal(jobs.length, 0);
  p.traits = scene;
  p.useMaterial('pO', rough);
  r._pipes = r._makePipes({});
  await tick();
  assert.equal(jobs.length, 0);
});

test('in-flight specializations cannot repopulate a cleared shader cache', async t => {
  const { r, p, jobs, tick } = await fixture(t);
  r.resumeMaterialVariants();
  p.useMaterial('pO', rough);
  await tick();
  p.setLightmapInjector(code => code);
  jobs.shift()();
  await p.idle();
  assert.equal(p.small.size, 0);
  assert.equal(p.building.size, 0);
});

test('a failed specialization keeps the fallback, warns once and advances the queue', async t => {
  const { r, p, full, scheduled, tick } = await fixture(t);
  const warn = t.mock.method(console, 'warn', () => {});
  let attempts = 0;
  r.device.createRenderPipelineAsync = async desc => {
    if (++attempts === 1) throw new Error('variant rejected');
    return desc;
  };
  r.resumeMaterialVariants();
  p.useMaterial('pO', rough);
  p.useMaterial('pO', coated);
  await tick();
  await tick();
  assert.equal(warn.mock.calls.length, 1);
  assert.match(warn.mock.calls[0].arguments[0], /variant rejected/);
  assert.equal(p.useMaterial('pO', rough), full);
  assert.notEqual(p.useMaterial('pO', coated), full);
  assert.equal(scheduled.length, 0);
});
