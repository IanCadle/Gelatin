import test from 'node:test';
import assert from 'node:assert/strict';
import { GpuScene } from '../src/gpu/gpu-scene.mjs';
import { Pipelines } from '../src/gpu/pipelines.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { traitBits } from '../src/gpu/pbr-include.mjs';
import { normalizeMaterial } from '../src/core/material.mjs';

// Compile descriptors with a CPU-only device. No GPU globals or browser required.
const device = {
  createPipelineLayout: (desc) => desc,
  createShaderModule: (desc) => desc,
  createRenderPipelineAsync: async (desc) => desc,
};
function material(params) {
  const buffer = () => ({ f32: new Float32Array(64), touch() {} });
  const scene = { materials: buffer(), materialExt: buffer(), baker: {}, traits: 0 };
  const m = { slot: 0, look: normalizeMaterial(params), images: null };
  GpuScene.prototype.writeMaterial.call(scene, m);
  return m;
}

test('opaque material variants strip unrelated shader code without affecting other draws', async () => {
  const p = new Pipelines(device, { msaa: 1, layouts: {} });
  const scene = traitBits({ SKY: true, LAMPS: true, SHADOW: true, FOG: true,
    COAT: true, PICTURES: true, SSS: true, KHR_EXT: true });
  p.traits = scene;
  await p.ensureTrimmed(['pO'], scene);
  const full = p.use('pO');
  const rough = material({ roughness: .91 });
  const coated = material({ clearcoat: .7, sheenColor: '#cccccc' });
  assert.equal(p.useMaterial('pO', rough, {}), full);
  assert.equal(p.useMaterial('pO', coated, {}), full);
  await p.idle();
  const lean = p.useMaterial('pO', rough, {});
  assert.notEqual(lean, full);
  for (const k of ['G4_FOG', 'G4_SHADOW', 'G4_LAMPS']) assert.equal(lean.fragment.constants[k], 1);
  for (const k of ['G4_COAT', 'G4_PICTURES', 'G4_SSS', 'G4_KHR_EXT']) assert.equal(lean.fragment.constants[k], 0);
  assert.equal(lean.vertex.constants.G4_KHR_EXT, 0);
  const shiny = p.useMaterial('pO', coated, {});
  assert.equal(shiny.fragment.constants.G4_COAT, 1);
  assert.equal(shiny.fragment.constants.G4_KHR_EXT, 1);
  assert.equal(p.useMaterial('pO', rough, {}), lean);
  assert.equal(p.use('pO'), full);
  assert.equal(p._lastTrimmed.get('pO'), full);
  assert.equal(p.traits, scene);
  assert.equal(p.useMaterial('pO', rough, {source: {tangents: new Float32Array(4)}}), full);
});

test('bounds rendering specializes individual meshes and scatter only', () => {
  const selected = [];
  const mock = { opts: { gpuCull: 'bounds' }, _bg: {}, _world: {}, _settings: { msaa: 1 },
    _getGroup3Bg() {}, _pipes: { use(k) { return k; }, useMaterial(k) { return 'local-' + k; } } };
  const pass = { setPipeline(p) { selected.push(p); }, setVertexBuffer() {}, setIndexBuffer() {}, setBindGroup() {}, drawIndexed() {} };
  const it = { n: 1, mesh: {}, r: { material: material({}) }, pipe: 'pO', sk: false };
  WebGpuCinemaRenderer.prototype._draw.call(mock, pass, [it, { ...it, n: 2 }]);
  mock._world.scatter = [{mesh: {}, material: it.r.material}];
  WebGpuCinemaRenderer.prototype._drawScatter.call(mock, pass, () => 'pScD', () => {});
  mock.opts.gpuCull = false;
  WebGpuCinemaRenderer.prototype._draw.call(mock, pass, [it]);
  WebGpuCinemaRenderer.prototype._drawScatter.call(mock, pass, () => 'pScD', () => {});
  assert.deepEqual(selected, ['local-pO', 'pO', 'local-pScD', 'pO', 'pScD']);
});
