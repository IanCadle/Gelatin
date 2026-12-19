import test from 'node:test';
import assert from 'node:assert/strict';
import { traitBits, traitConstants, filterStageConstants, rememberShaderCode } from '../src/gpu/pbr-include.mjs';
import { SKY_WGSL, PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { GLASS_WGSL, SHADOW_CATCHER_WGSL, WATER_WGSL, WBOIT_ACCUM_WGSL } from '../src/gpu/trans-shaders.mjs';
import { PBR_MRT_WGSL } from '../src/gpu/extra-shaders.mjs';
import { MESHLET_BVH_CULL_WGSL } from '../src/meshlet/index.mjs';
import { Pipelines } from '../src/gpu/pipelines.mjs';
import { tryExecuteBundleOp } from '../src/gpu/renderer-ops.mjs';

test('filterStageConstants strips overrides unused by each entry point (Safari 26 strict WebKit rule)', () => {
  const all = traitConstants(traitBits({ STUDIO: 1, SKY: 1, BOXES: 1, HDRI: 1, CLOUDS: 1, FOG: 1, SHADOW: 1, LAMPS: 1, KHR_EXT: 1, LIGHT_EXT: 1 }));

  const skyF = filterStageConstants(SKY_WGSL, 'fs_sky', all);
  assert.deepEqual(Object.keys(skyF).sort(), ['G4_BOXES', 'G4_CLOUDS', 'G4_SKY', 'G4_STUDIO']);

  const skyV = filterStageConstants(SKY_WGSL, 'vs_sky', { G4_KHR_EXT: 1 });
  assert.equal(skyV, undefined);

  const pbrF = filterStageConstants(PBR_MESH_WGSL, 'fs_pbr', all);
  assert.ok(!('G4_HDRI' in pbrF), 'PBR_MESH_WGSL does not reference G4_HDRI');
  assert.ok(!('G4_LIGHT_EXT' in pbrF), 'base PBR_MESH_WGSL without light-cookies does not reference G4_LIGHT_EXT');
  assert.ok(!('G4_CLIP' in pbrF), 'base PBR_MESH_WGSL without injectClipWgsl does not reference G4_CLIP');
  assert.ok('G4_STUDIO' in pbrF && 'G4_KHR_EXT' in pbrF);

  const pbrDirectF = filterStageConstants(PBR_DIRECT_MESH_WGSL, 'fs_pbr_direct', all);
  assert.ok(!('G4_HDRI' in pbrDirectF) && !('G4_LIGHT_EXT' in pbrDirectF));

  const pbrV = filterStageConstants(PBR_MESH_WGSL, 'vs_pbr_mesh', { G4_KHR_EXT: 1, G4_STUDIO: 1 });
  assert.deepEqual(pbrV, { G4_KHR_EXT: 1 });

  assert.deepEqual(Object.keys(filterStageConstants(GLASS_WGSL, 'fs_glass_back', all)).sort(),
    ['G4_BOXES', 'G4_CLOUDS', 'G4_KHR_EXT', 'G4_SKY', 'G4_STUDIO']);
  assert.deepEqual(Object.keys(filterStageConstants(GLASS_WGSL, 'fs_glass_front', all)).sort(),
    ['G4_BOXES', 'G4_CLOUDS', 'G4_FOG', 'G4_KHR_EXT', 'G4_SKY', 'G4_STUDIO']);
  assert.deepEqual(Object.keys(filterStageConstants(SHADOW_CATCHER_WGSL, 'fs_shadow_catcher', all)).sort(),
    ['G4_LAMPS', 'G4_LAMP_SHADOWS', 'G4_MANY_LAMPS', 'G4_SHADOW', 'G4_VIEWS']);
  assert.deepEqual(Object.keys(filterStageConstants(WATER_WGSL, 'fs_water', all)).sort(),
    ['G4_BOXES', 'G4_CLOUDS', 'G4_FOG', 'G4_SKY', 'G4_STUDIO']);

  const mrtF = filterStageConstants(PBR_MRT_WGSL, 'fs_pbr_mrt', all);
  assert.ok(!('G4_TRIPLANAR' in mrtF) && !('G4_HDRI' in mrtF) && !('G4_LIGHT_EXT' in mrtF));

  const wboitF = filterStageConstants(WBOIT_ACCUM_WGSL, 'fs_wboit_accum', all);
  assert.ok(!('G4_HDRI' in wboitF) && !('G4_LIGHT_EXT' in wboitF) && 'G4_STUDIO' in wboitF);

  // Meshlet BVH cull: cs_clamp_clod does not reference G4_STATS while the other 4 entry points do
  assert.equal(filterStageConstants(MESHLET_BVH_CULL_WGSL, 'cs_clamp_clod', { G4_STATS: 1 }), undefined);
  for (const ep of ['cs_init_bvh_cull', 'cs_cull_nodes', 'cs_cull_leaves', 'cs_cull_leaves_p2']) {
    assert.deepEqual(filterStageConstants(MESHLET_BVH_CULL_WGSL, ep, { G4_STATS: 1 }), { G4_STATS: 1 });
  }

  // Works via WeakMap even when native GPUShaderModule does not expose `.code`
  const opaqueMod = Object.freeze({});
  rememberShaderCode(opaqueMod, SKY_WGSL);
  assert.deepEqual(Object.keys(filterStageConstants(opaqueMod, 'fs_sky_direct', all)).sort(),
    ['G4_BOXES', 'G4_CLOUDS', 'G4_SKY', 'G4_STUDIO']);
});

test('Pipelines never passes unused override constants to WebGPU stages across core and transparent shaders', async () => {
  globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  const checked = [];
  const modSrc = new WeakMap();
  const validateStage = (stage, label) => {
    if (!stage?.constants) return;
    const code = modSrc.get(stage.module);
    assert.ok(typeof code === 'string', `${label}: shader source registered`);
    const kept = filterStageConstants(code, stage.entryPoint, stage.constants);
    assert.deepEqual(
      Object.keys(stage.constants).sort(),
      Object.keys(kept ?? {}).sort(),
      `${label} (${stage.entryPoint}) passed unused override constants`,
    );
    checked.push(`${label}:${stage.entryPoint}`);
  };
  const device = {
    createBindGroupLayout: (d) => ({ ...d }),
    createPipelineLayout: (d) => ({ ...d }),
    createShaderModule: ({ code }) => {
      const m = {}; // Mimic real browser GPUShaderModule (no `.code` property!)
      modSrc.set(m, code);
      return m;
    },
    createRenderPipeline: (desc) => {
      validateStage(desc.vertex, 'sync-vs');
      validateStage(desc.fragment, 'sync-fs');
      return { desc };
    },
    createRenderPipelineAsync: async (desc) => {
      validateStage(desc.vertex, 'async-vs');
      validateStage(desc.fragment, 'async-fs');
      return { desc };
    },
    createComputePipeline: (desc) => {
      validateStage(desc.compute, 'sync-cs');
      return { desc };
    },
    createComputePipelineAsync: async (desc) => {
      validateStage(desc.compute, 'async-cs');
      return { desc };
    },
  };

  const pipes = new Pipelines(device, 4, 'bgra8unorm', () => {}, () => '');
  pipes.traits = traitBits({ STUDIO: 1, SKY: 1, BOXES: 1, HDRI: 1, FOG: 1, SHADOW: 1, LAMPS: 1, KHR_EXT: 1 });

  await pipes.ensureTrimmed(['sky', 'skyDirect', 'pO', 'pODirect', 'pC', 'gB', 'gF', 'wboit', 'shCatch', 'w'], pipes.traits);
  pipes.rtt('sky', 'rgba16float');
  pipes.rtt('sky', 'rgba8unorm');
  pipes.rtt('pO', 'rgba16float');
  pipes.stateVariant('pO', { blending: 'additive', depthWrite: false });

  assert.ok(checked.includes('async-fs:fs_sky'));
  assert.ok(checked.includes('async-fs:fs_sky_direct'));
  assert.ok(checked.includes('async-fs:fs_pbr'));
  assert.ok(checked.includes('async-fs:fs_glass_back'));
  assert.ok(checked.includes('async-fs:fs_glass_front'));
  assert.ok(checked.includes('async-fs:fs_shadow_catcher'));
  assert.ok(checked.includes('async-fs:fs_wboit_accum'));
  assert.ok(checked.includes('sync-fs:fs_sky'));
  assert.ok(checked.includes('sync-fs:fs_pbr_blend'));
});

test('Pipelines probes depth-only GPURenderBundle support once and disables shadow bundles on Safari 26 WebKit', async () => {
  globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  let scopeErr = null;
  let probeCount = 0;
  const makeDevice = (rejectDepthOnlyBundle) => ({
    createBindGroupLayout: (d) => ({ ...d }),
    createPipelineLayout: (d) => ({ ...d }),
    createShaderModule: ({ code }) => ({ code }),
    createRenderPipeline: (desc) => ({ desc }),
    createRenderPipelineAsync: async (desc) => ({ desc }),
    createComputePipeline: (desc) => ({ desc }),
    createComputePipelineAsync: async (desc) => ({ desc }),
    pushErrorScope() { scopeErr = null; },
    async popErrorScope() { return scopeErr; },
    createRenderBundleEncoder(desc) {
      probeCount++;
      return {
        setPipeline(pipe) {
          if (rejectDepthOnlyBundle && !pipe.desc.fragment && desc.depthStencilFormat) {
            scopeErr = { message: 'setPipeline: validation failed' };
          }
        },
        finish() { return { label: desc.label }; },
      };
    },
  });

  // Safari 26 WebKit: depth-only bundle fails validation -> depthOnlyBundles === false, tryExecuteBundleOp returns -1
  const dev26 = makeDevice(true);
  const pipes26 = new Pipelines(dev26, { msaa: 4, swapFormat: 'bgra8unorm' });
  await pipes26.ensure(['shO', 'shOCW']);
  assert.equal(pipes26.depthOnlyBundles, false);
  assert.equal(probeCount, 1, 'probe runs once per device even across concurrent depth-only pipelines');
  const shFallback = tryExecuteBundleOp(
    { device: dev26, _pipes: pipes26, _bundles: { shadow: [null, null] } },
    {}, 0, [{ pipe: 'shO' }], [], 1, {}, false, 1, /^p/,
  );
  assert.equal(shFallback, -1, 'shadow pass skips GPURenderBundle when depthOnlyBundles === false');

  // Chrome / Firefox / Safari 27: depth-only bundle passes -> depthOnlyBundles === true
  probeCount = 0;
  const devOk = makeDevice(false);
  const pipesOk = new Pipelines(devOk, { msaa: 4, swapFormat: 'bgra8unorm' });
  await pipesOk.ensure(['shO']);
  assert.equal(pipesOk.depthOnlyBundles, true);
  assert.equal(probeCount, 1);

  // Shadows disabled + glass/transparent under MSAA still probes once via vertex-only probe pipeline
  probeCount = 0;
  const devNoSh = makeDevice(true);
  const pipesNoSh = new Pipelines(devNoSh, { msaa: 4, swapFormat: 'bgra8unorm' });
  await pipesNoSh.ensureTrimmed(['gB', 'gF'], traitBits({ SKY: 1 }));
  assert.equal(pipesNoSh.depthOnlyBundles, false);
  assert.equal(probeCount, 1, 'transparent MSAA pipeline triggers one-shot depth-bundle probe when shadows are off');
});
