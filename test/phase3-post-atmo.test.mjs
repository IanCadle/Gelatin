// Phase 3 Post-Processing, Atmosphere, Ocean iFFT, Sky LUTs & HDRI PMREM/SH Verification
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { install, makeDevice, memory, log } from './helpers/fake-gpu.mjs';

import {
  TAAU_WGSL,
  RCAS_WGSL,
  SGSR2_WGSL,
  SGSR2_UPSCALE_WGSL,
  TaauUpscaler,
  computeTaauScale,
  haltonJitter,
} from '../src/gpu/taau.mjs';
import {
  XEGTAO_PREFILTER_WGSL,
  XEGTAO_MAIN_WGSL,
  XEGTAO_AO_ONLY_FRAG_WGSL,
  XEGTAO_DENOISE_WGSL,
  XEGTAO_DENOISE_AO_FRAG_WGSL,
  XeGtaoPass,
  gtsoSpecularOcclusion,
  hilbertIndex,
} from '../src/gpu/xegtao.mjs';
import {
  HDR_PYRAMID_WGSL,
  SSR_VNDF_WGSL,
  SSR_DENOISE_WGSL,
  LOCAL_PROBE_WGSL,
  LocalProbePool,
  parallaxCorrectRay,
  SsrHybridPass,
} from '../src/gpu/ssr-probes.mjs';
import {
  buildLtcLutData,
  createLtcLutTextures,
  LTC_AREA_LIGHT_WGSL,
  computePhysicalExposure,
  BOKEH_DOF_WGSL,
  BokehDofPass,
  packDecals,
  DecalManager,
  DECAL_APPLY_WGSL,
  JIMENEZ_BLOOM_WGSL,
  JimenezBloomPass,
  AUTO_EXPOSURE_WGSL,
  AutoExposurePass,
} from '../src/gpu/ltc-decals.mjs';
import {
  FROXEL_GRID,
  froxelSliceToLinearZ,
  froxelLinearZToSlice,
  FROXEL_INJECT_WGSL,
  FROXEL_INTEGRATE_WGSL,
  FROXEL_SAMPLE_WGSL,
  FroxelFogPass,
} from '../src/gpu/froxel-fog.mjs';
import { sampleOceanState } from '../src/gpu/ocean.mjs';
import {
  jonswapSpectrum,
  sampleSyncedOceanState,
  OCEAN_SPECTRUM_WGSL,
  OCEAN_FFT_WGSL,
  OCEAN_DISPLACE_WGSL,
  OceanIfftSimulation,
} from '../src/gpu/ocean-ifft.mjs';
import {
  ATMO_CONSTANTS,
  SKY_TRANSMITTANCE_WGSL,
  SKY_MULTISCAT_WGSL,
  SKY_VIEW_LUT_WGSL,
  SKY_AERIAL_PERSP_WGSL,
  SKY_CUBE_WGSL,
  SKY_SH_WGSL,
  SKY_IRR_WGSL,
  SKY_PREFILTER_WGSL,
  DynamicSkyBaker,
} from '../src/gpu/sky-baker.mjs';
import {
  HDRI_BLIT_WGSL,
  HDRI_GGX_PREFILTER_WGSL,
  HDRI_IRRADIANCE_WGSL,
  HDRI_EQUIRECT_TO_CUBE_WGSL,
  HDRI_CUBE_FIS_PMREM_WGSL,
  HDRI_CUBE_L2_SH_WGSL,
  HDRI_SH_TO_IRR_WGSL,
  projectEquirectToL2SH,
  createProceduralStudioHDRI,
  createHdriEnvironment,
  createCubemapPmremEnvironment,
} from '../src/gpu/hdri.mjs';

install();

const WGSL_RESERVED = new Set([
  'meta', 'active', 'filter', 'sample', 'target', 'ref', 'in', 'out', 'mod', 'layout', 'set',
  'abstract', 'alignas', 'alignof', 'as', 'asm', 'async', 'attribute', 'auto', 'await',
  'cast', 'catch', 'class', 'coherent', 'common', 'compile', 'concept', 'crate', 'debugger',
  'delete', 'do', 'enum', 'explicit', 'export', 'extends', 'extern', 'external', 'final',
  'finally', 'friend', 'from', 'get', 'goto', 'groupshared', 'highp', 'impl', 'implements',
  'import', 'inline', 'instanceof', 'interface', 'lowp', 'macro', 'match', 'mediump',
  'module', 'move', 'mut', 'mutable', 'namespace', 'new', 'nil', 'null', 'nullptr', 'of',
  'operator', 'package', 'partition', 'pass', 'patch', 'precise', 'precision', 'priv',
  'protected', 'pub', 'public', 'readonly', 'register', 'require', 'resource', 'restrict',
  'self', 'shared', 'sizeof', 'smooth', 'static', 'std', 'subroutine', 'super', 'template',
  'this', 'throw', 'trait', 'try', 'type', 'typedef', 'typeof', 'union', 'unless', 'unsafe',
  'use', 'using', 'varying', 'virtual', 'volatile', 'wgsl', 'where', 'with', 'writeonly', 'yield',
]);

const ILLEGAL_STORAGE_FORMATS = new Set(['r8unorm', 'rg8unorm', 'rg16float', 'rg16uint']);
const stripComments = (wgsl) => wgsl.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');

function trackTextures(dev) {
  const created = [];
  const orig = dev.createTexture.bind(dev);
  dev.createTexture = (desc) => { created.push(desc); return orig(desc); };
  return created;
}

function assertNoIllegalStorage(createdTex, label) {
  for (const td of createdTex) {
    if (ILLEGAL_STORAGE_FORMATS.has(td.format)) {
      assert.equal(
        Boolean(td.usage & GPUTextureUsage.STORAGE_BINDING),
        false,
        `${label}: illegal STORAGE_BINDING on ${td.format}`,
      );
    }
  }
}

function findNagaFuzzer() {
  const exe = process.platform === 'win32' ? 'naga-fuzzer.exe' : 'naga-fuzzer';
  for (const p of [process.env.NAGA_FUZZER_BIN, fileURLToPath(new URL(`../crates/naga-fuzzer/target/release/${exe}`, import.meta.url))].filter(Boolean)) {
    if (existsSync(p)) return p;
  }
  return null;
}

// --- 1. Global WebGPU 1.0 WGSL Legality & Live Naga 31.0.1 Audit ---

test('phase3-post-atmo: all Phase 3 WGSL shaders compile cleanly (Fake-GPU + live Rust Naga 31.0.1) within WebGPU 1.0 limits', () => {
  const allShaders = [
    ['TAAU_WGSL', TAAU_WGSL, true],
    ['RCAS_WGSL', RCAS_WGSL, true],
    ['SGSR2_WGSL', SGSR2_WGSL, true],
    ['SGSR2_UPSCALE_WGSL', SGSR2_UPSCALE_WGSL, true],
    ['XEGTAO_PREFILTER_WGSL', XEGTAO_PREFILTER_WGSL, true],
    ['XEGTAO_MAIN_WGSL', XEGTAO_MAIN_WGSL, true],
    ['XEGTAO_AO_ONLY_FRAG_WGSL', XEGTAO_AO_ONLY_FRAG_WGSL, true],
    ['XEGTAO_DENOISE_WGSL', XEGTAO_DENOISE_WGSL, true],
    ['XEGTAO_DENOISE_AO_FRAG_WGSL', XEGTAO_DENOISE_AO_FRAG_WGSL, true],
    ['HDR_PYRAMID_WGSL', HDR_PYRAMID_WGSL, true],
    ['SSR_VNDF_WGSL', SSR_VNDF_WGSL, true],
    ['SSR_DENOISE_WGSL', SSR_DENOISE_WGSL, true],
    ['LOCAL_PROBE_WGSL', LOCAL_PROBE_WGSL, false],
    ['LTC_AREA_LIGHT_WGSL', LTC_AREA_LIGHT_WGSL, false],
    ['BOKEH_DOF_WGSL', BOKEH_DOF_WGSL, true],
    ['DECAL_APPLY_WGSL', DECAL_APPLY_WGSL, false],
    ['JIMENEZ_BLOOM_WGSL', JIMENEZ_BLOOM_WGSL, true],
    ['AUTO_EXPOSURE_WGSL', AUTO_EXPOSURE_WGSL, true],
    ['FROXEL_INJECT_WGSL', FROXEL_INJECT_WGSL, true],
    ['FROXEL_INTEGRATE_WGSL', FROXEL_INTEGRATE_WGSL, true],
    ['FROXEL_SAMPLE_WGSL', FROXEL_SAMPLE_WGSL, false],
    ['OCEAN_SPECTRUM_WGSL', OCEAN_SPECTRUM_WGSL, true],
    ['OCEAN_FFT_WGSL', OCEAN_FFT_WGSL, true],
    ['OCEAN_DISPLACE_WGSL', OCEAN_DISPLACE_WGSL, true],
    ['SKY_TRANSMITTANCE_WGSL', SKY_TRANSMITTANCE_WGSL, true],
    ['SKY_MULTISCAT_WGSL', SKY_MULTISCAT_WGSL, true],
    ['SKY_VIEW_LUT_WGSL', SKY_VIEW_LUT_WGSL, true],
    ['SKY_AERIAL_PERSP_WGSL', SKY_AERIAL_PERSP_WGSL, true],
    ['SKY_CUBE_WGSL', SKY_CUBE_WGSL, true],
    ['SKY_SH_WGSL', SKY_SH_WGSL, true],
    ['SKY_IRR_WGSL', SKY_IRR_WGSL, true],
    ['SKY_PREFILTER_WGSL', SKY_PREFILTER_WGSL, true],
    ['HDRI_BLIT_WGSL', HDRI_BLIT_WGSL, true],
    ['HDRI_GGX_PREFILTER_WGSL', HDRI_GGX_PREFILTER_WGSL, true],
    ['HDRI_IRRADIANCE_WGSL', HDRI_IRRADIANCE_WGSL, true],
    ['HDRI_EQUIRECT_TO_CUBE_WGSL', HDRI_EQUIRECT_TO_CUBE_WGSL, true],
    ['HDRI_CUBE_FIS_PMREM_WGSL', HDRI_CUBE_FIS_PMREM_WGSL, true],
    ['HDRI_CUBE_L2_SH_WGSL', HDRI_CUBE_L2_SH_WGSL, true],
    ['HDRI_SH_TO_IRR_WGSL', HDRI_SH_TO_IRR_WGSL, true],
  ];

  const illegalStorageRe = /texture_storage_\w+<\s*(r8unorm|rg8unorm|rg16float|rg16uint)\b/;
  const wgArrayRe = /var<workgroup>\s+\w+\s*:\s*array<\s*(?:atomic<(\w+)>|(\w+))\s*,\s*(\d+)\s*>/g;
  const elemBytes = { f32: 4, u32: 4, i32: 4, vec2f: 8, vec4f: 16, vec4u: 16 };
  const dev = makeDevice();
  log.errors.length = 0;

  for (const [name, code] of allShaders) {
    assert.equal(typeof code, 'string', `${name} must be a WGSL string`);
    assert.equal(illegalStorageRe.test(code), false, `${name} declares an illegal WebGPU 1.0 storage format`);

    const clean = stripComments(code);
    const tokens = clean.match(/\b[A-Za-z_][A-Za-z0-9_]*\b/g) || [];
    for (const tok of tokens) {
      assert.ok(!WGSL_RESERVED.has(tok), `${name} contains WGSL reserved keyword "${tok}"`);
    }

    let wgBytes = 0;
    for (const m of clean.matchAll(wgArrayRe)) {
      const ty = m[1] || m[2];
      const count = Number(m[3]);
      wgBytes += (elemBytes[ty] ?? 16) * count;
    }
    assert.ok(wgBytes <= 16384, `${name} workgroup memory ${wgBytes} B exceeds 16 KB baseline limit`);

    const storageBufCount = (clean.match(/var<storage\b/g) || []).length;
    const storageTexCount = (clean.match(/texture_storage_/g) || []).length;
    const sampledTexCount = (clean.match(/texture_(?:2d|3d|cube|depth)/g) || []).length;
    assert.ok(storageBufCount <= 8, `${name} exceeds 8 storage buffers (${storageBufCount})`);
    assert.ok(storageTexCount <= 4, `${name} exceeds 4 storage textures (${storageTexCount})`);
    assert.ok(sampledTexCount <= 16, `${name} exceeds 16 sampled textures (${sampledTexCount})`);
    assert.ok(dev.createShaderModule({ label: name, code }), `${name} createShaderModule failed`);
  }
  assert.deepEqual(log.errors, [], 'zero WebGPU shader module creation errors');

  const nagaBin = findNagaFuzzer();
  if (nagaBin) {
    const standalone = allShaders.filter(([, , isStandalone]) => isStandalone).map(([id, code]) => ({ id, shader_name: id, lang: 'wgsl', code }));
    const res = spawnSync(nagaBin, ['-'], { input: JSON.stringify({ shaders: standalone }), encoding: 'utf8' });
    assert.equal(res.status, 0, `Naga 31.0.1 exited ${res.status}: ${res.stderr || res.stdout}`);
    const parsed = JSON.parse(res.stdout);
    const failed = parsed.failed ?? parsed.summary?.failed ?? 0;
    assert.equal(failed, 0, `Phase 3 post/atmo WGSL failed Naga 31.0.1: ${JSON.stringify((parsed.results ?? []).filter((r) => !r.ok))}`);
  }
});

// --- 2. TAAU + RCAS + Mobile SGSR2 ---

test('phase3-post-atmo: TaauUpscaler scales presets, Halton jitter, desktop TAAU+RCAS and mobile SGSR2 with zero leaks', () => {
  assert.equal(computeTaauScale('native'), 1.0);
  assert.ok(computeTaauScale('quality') >= 0.5 && computeTaauScale('quality') <= 0.77);
  assert.ok(computeTaauScale('balanced') >= 0.5 && computeTaauScale('balanced') <= 0.77);
  assert.equal(computeTaauScale('performance'), 0.5);
  assert.ok(computeTaauScale('mobile') >= 0.5 && computeTaauScale('mobile') <= 0.77);

  const j0 = haltonJitter(0, 640, 360, 1280, 720);
  const j1 = haltonJitter(1, 640, 360, 1280, 720);
  assert.ok(j0.phaseCount >= 16, 'upscaled jitter phase count scales with ratio');
  assert.notEqual(j0.x, j1.x);
  assert.ok(Math.abs(j0.x) <= 0.5 && Math.abs(j0.y) <= 0.5);

  // Desktop TAAU + RCAS
  const dev = makeDevice();
  const created = trackTextures(dev);
  log.errors.length = 0;

  const taau = new TaauUpscaler(dev, { displayWidth: 320, displayHeight: 180, preset: 'quality', isMobileTbdr: false });
  assert.equal(taau.mode, 'taau');
  const rs = taau.getRenderSize();
  const colTex = dev.createTexture({ size: [rs.width, rs.height, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const depTex = dev.createTexture({ size: [rs.width, rs.height, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING });

  for (let f = 0; f < 2; f++) {
    const enc = dev.createCommandEncoder();
    const out = taau.execute(enc, {
      colorView: colTex.createView({ dimension: '2d' }),
      depthView: depTex.createView({ dimension: '2d' }),
      frameIndex: f,
    });
    dev.queue.submit([enc.finish()]);
    assert.equal(out.mode, 'taau');
    assert.ok(out.outputView);
  }

  // Mobile TBDR auto-selects SGSR2 lean 2-pass mode
  const sgsr = new TaauUpscaler(dev, { displayWidth: 320, displayHeight: 180, isMobileTbdr: true });
  assert.equal(sgsr.mode, 'sgsr2');
  const encM = dev.createCommandEncoder();
  const outM = sgsr.execute(encM, {
    colorView: colTex.createView({ dimension: '2d' }),
    depthView: depTex.createView({ dimension: '2d' }),
    frameIndex: 0,
  });
  dev.queue.submit([encM.finish()]);
  assert.equal(outM.mode, 'sgsr2');

  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  assertNoIllegalStorage(created, 'TaauUpscaler');
  taau.destroy();
  sgsr.destroy();
  colTex.destroy();
  depTex.destroy();
  assert.equal(memory(dev).bytes, 0);
});

// --- 3. Intel XeGTAO + 32-bit Visibility Bitmask SSILVB ---

test('phase3-post-atmo: XeGtaoPass runs 5-mip pyramid, SSILVB rgba16float, and legal fragment r8unorm AO-only mode', () => {
  assert.ok(gtsoSpecularOcclusion(1.0, 1.0, 0.5) >= 0.99);
  assert.ok(gtsoSpecularOcclusion(0.2, 0.2, 0.1) < gtsoSpecularOcclusion(0.2, 0.9, 0.1));
  assert.notEqual(hilbertIndex(1, 0), hilbertIndex(0, 1));

  const dev = makeDevice();
  const created = trackTextures(dev);
  log.errors.length = 0;

  const colTex = dev.createTexture({ size: [160, 90, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const depTex = dev.createTexture({ size: [160, 90, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING });

  // Mode 1: AO-only (MUST allocate r8unorm with RENDER_ATTACHMENT only, ZERO STORAGE_BINDING!)
  const aoOnlyPass = new XeGtaoPass(dev, { width: 160, height: 90, aoOnly: true });
  const enc1 = dev.createCommandEncoder();
  const r1 = aoOnlyPass.execute(enc1, {
    colorView: colTex.createView({ dimension: '2d' }),
    depthView: depTex.createView({ dimension: '2d' }),
  });
  dev.queue.submit([enc1.finish()]);
  assert.equal(r1.format, 'r8unorm');
  assert.equal(r1.mipCount, 5);
  const r8Descs = created.filter((d) => d.format === 'r8unorm');
  assert.ok(r8Descs.length >= 2, 'aoOnly allocates r8unorm targets');
  for (const td of r8Descs) {
    assert.equal(Boolean(td.usage & GPUTextureUsage.RENDER_ATTACHMENT), true);
    assert.equal(Boolean(td.usage & GPUTextureUsage.STORAGE_BINDING), false, 'r8unorm MUST NOT have STORAGE_BINDING');
  }

  // Mode 2: Full SSILVB + XeGTAO (rgba16float compute)
  const ssilvbPass = new XeGtaoPass(dev, { width: 160, height: 90, aoOnly: false });
  const enc2 = dev.createCommandEncoder();
  const r2 = ssilvbPass.execute(enc2, {
    colorView: colTex.createView({ dimension: '2d' }),
    depthView: depTex.createView({ dimension: '2d' }),
  });
  dev.queue.submit([enc2.finish()]);
  assert.equal(r2.format, 'rgba16float');

  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  assertNoIllegalStorage(created, 'XeGtaoPass');
  aoOnlyPass.destroy();
  ssilvbPass.destroy();
  colTex.destroy();
  depTex.destroy();
  assert.equal(memory(dev).bytes, 0);
});

// --- 4. Hybrid Reflections: Dupuy-Benyoub 2023 VNDF SSR + Box-Projected Local Reflection Probes ---

test('phase3-post-atmo: VNDF SSR energy-conserving replacement + LocalProbePool parallax correction', () => {
  const probe = { id: 'room', center: [0, 2, 0], boxMin: [-5, 0, -5], boxMax: [5, 4, 5], priority: 10, blendDistance: 1.0 };
  const pc = parallaxCorrectRay([2, 1, 0], [1, 0, 0], probe);
  assert.equal(pc.inside, true);
  assert.ok(Math.abs(pc.distance - 3.0) < 1e-5, `ray from x=2 toward +X hits x=5 at t=3, got ${pc.distance}`);
  assert.ok(pc.weight > 0.99);
  // Hit point is (5, 1, 0), center is (0, 2, 0) -> vector (5, -1, 0) normalized
  const expLen = Math.hypot(5, -1, 0);
  assert.ok(Math.abs(pc.direction[0] - 5 / expLen) < 1e-5);
  assert.ok(Math.abs(pc.direction[1] - (-1 / expLen)) < 1e-5);

  const dev = makeDevice();
  const created = trackTextures(dev);
  log.errors.length = 0;

  const pool = new LocalProbePool();
  pool.addProbe({ id: 'low', center: [0, 0, 0], boxMin: [-10, -10, -10], boxMax: [10, 10, 10], priority: 1, blendDistance: 2 });
  pool.addProbe(probe);
  const uploaded = pool.upload(dev);
  assert.equal(uploaded.count, 2);
  assert.equal(pool.listProbes()[0].id, 'room', 'higher priority probe sorted first');

  const ssr = new SsrHybridPass(dev, { width: 160, height: 90 });
  const colTex = dev.createTexture({ size: [160, 90, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const depTex = dev.createTexture({ size: [160, 90, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const nrTex = dev.createTexture({ size: [160, 90, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const enc = dev.createCommandEncoder();
  const res = ssr.execute(enc, {
    colorView: colTex.createView({ dimension: '2d' }),
    depthView: depTex.createView({ dimension: '2d' }),
    normalRoughView: nrTex.createView({ dimension: '2d' }),
    viewProj: new Float32Array(16),
    invViewProj: new Float32Array(16),
  });
  dev.queue.submit([enc.finish()]);
  assert.ok(res.outputView && res.mipCount >= 5);
  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  assertNoIllegalStorage(created, 'SsrHybridPass');

  ssr.destroy();
  pool.destroy();
  colTex.destroy();
  depTex.destroy();
  nrTex.destroy();
  assert.equal(memory(dev).bytes, 0);
});

// --- 5. Heitz LTC Area Lights, Physical Camera/DoF, Decals, Jimenez Karis Bloom & Auto-Exposure ---

test('phase3-post-atmo: LTC LUTs, physical camera exposure, DoF, clustered OBB decals, Jimenez bloom & histogram auto-exposure', () => {
  // LTC 64x64 LUTs
  const lut = buildLtcLutData(64);
  assert.equal(lut.size, 64);
  assert.equal(lut.ltc1Half.length, 64 * 64 * 4);
  assert.equal(lut.ltc2Half.length, 64 * 64 * 4);
  // No Inf/NaN float16 values
  for (let i = 0; i < lut.ltc1Half.length; i++) {
    assert.notEqual(lut.ltc1Half[i] & 0x7c00, 0x7c00);
    assert.notEqual(lut.ltc2Half[i] & 0x7c00, 0x7c00);
  }

  // Physical camera exposure (Sunny-16: f/16, 1/100s, ISO 100 -> EV100 ≈ 14.64)
  const sunny16 = computePhysicalExposure({ aperture: 16, shutterSpeed: 1 / 100, iso: 100, focalLengthMm: 50, focusDistance: 5 });
  assert.ok(Math.abs(sunny16.ev100 - Math.log2(25600)) < 1e-6);
  assert.ok(sunny16.exposure > 0 && sunny16.cocScale > 0);
  const directEv = computePhysicalExposure({ ev100: 10 });
  assert.ok(Math.abs(directEv.exposure - 1 / (1.2 * 1024)) < 1e-9);

  // Clustered OBB Decals
  const dm = new DecalManager();
  dm.addDecal({ id: 'scorch', position: [3, 0, -2], halfExtents: [1, 0.5, 1], color: [0.1, 0.1, 0.1], opacity: 0.85, priority: 2 });
  const packed = dm.pack();
  assert.equal(packed.count, 1);
  // Test inverse OBB transform on decal center (3, 0, -2) -> localPos = (0, 0, 0)
  const f = packed.f32;
  const lx = f[0] * 3 + f[1] * 0 + f[2] * -2 + f[3];
  const ly = f[4] * 3 + f[5] * 0 + f[6] * -2 + f[7];
  const lz = f[8] * 3 + f[9] * 0 + f[10] * -2 + f[11];
  assert.ok(Math.hypot(lx, ly, lz) < 1e-5, 'decal center maps to local OBB origin');

  // GPU execution for LTC textures, DoF, Decals, Jimenez 5-mip Karis Bloom, and Auto-Exposure (default OFF!)
  const dev = makeDevice();
  const created = trackTextures(dev);
  log.errors.length = 0;

  const ltcTex = createLtcLutTextures(dev, 64);
  dm.upload(dev);

  const hdrTex = dev.createTexture({ size: [160, 90, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const depTex = dev.createTexture({ size: [160, 90, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING });

  const dof = new BokehDofPass(dev, { width: 160, height: 90 });
  assert.equal(dof.enabled, false, 'BokehDofPass is opt-in (default false)');
  dof.enabled = true;
  const bloom = new JimenezBloomPass(dev, { width: 160, height: 90 });
  assert.equal(bloom.mipCount, 5);
  const autoExp = new AutoExposurePass(dev);
  assert.equal(autoExp.isEnabled(), false, 'AutoExposurePass defaults to disabled for deterministic harnesses');

  const enc = dev.createCommandEncoder();
  const dofRes = dof.execute(enc, { colorView: hdrTex.createView({ dimension: '2d' }), depthView: depTex.createView({ dimension: '2d' }) });
  const bloomRes = bloom.execute(enc, hdrTex.createView({ dimension: '2d' }));
  const aeOff = autoExp.execute(enc, hdrTex.createView({ dimension: '2d' }), 160, 90, 0.016);
  assert.equal(aeOff.enabled, false);
  autoExp.setEnabled(true);
  const aeOn = autoExp.execute(enc, hdrTex.createView({ dimension: '2d' }), 160, 90, 0.016);
  assert.equal(aeOn.enabled, true);
  dev.queue.submit([enc.finish()]);

  assert.equal(dofRes.enabled, true);
  assert.equal(bloomRes.mipCount, 5);
  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  assertNoIllegalStorage(created, 'ltc-decals');

  ltcTex.destroy();
  dm.destroy();
  dof.destroy();
  bloom.destroy();
  autoExp.destroy();
  hdrTex.destroy();
  depTex.destroy();
  assert.equal(memory(dev).bytes, 0);
});

// --- 6. Froxel Volumetric Fog (160x90x64 3D rgba16float) ---

test('phase3-post-atmo: FroxelFogPass runs 160x90x64 3D rgba16float injection + integration with zero leaks', () => {
  assert.deepEqual(FROXEL_GRID, { width: 160, height: 90, depth: 64 });
  const zMid = froxelSliceToLinearZ(32, 64, 0.1, 120);
  const backSlice = froxelLinearZToSlice(zMid, 64, 0.1, 120);
  assert.ok(Math.abs(backSlice - 32) < 1e-6);

  const dev = makeDevice();
  const created = trackTextures(dev);
  log.errors.length = 0;

  const fog = new FroxelFogPass(dev);
  assert.equal(fog.width, 160);
  assert.equal(fog.height, 90);
  assert.equal(fog.depth, 64);

  const enc = dev.createCommandEncoder();
  const res = fog.execute(enc, { invViewProj: new Float32Array(16), prevViewProj: new Float32Array(16), camPos: [0, 3, 10] });
  dev.queue.submit([enc.finish()]);

  assert.ok(res.volumeView && res.sampler);
  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  assertNoIllegalStorage(created, 'FroxelFogPass');
  fog.destroy();
  assert.equal(memory(dev).bytes, 0);
});

// --- 7. CPU-Synced JONSWAP/TMA iFFT Ocean ---

test('phase3-post-atmo: JONSWAP/TMA spectrum physics, exact sampleOceanState parity, and OceanIfftSimulation execution', () => {
  // JONSWAP spectrum peak and TMA shallow-water attenuation
  assert.equal(jonswapSpectrum(0, 100000, 10, 200), 0);
  const deepE = jonswapSpectrum(1.0, 100000, 12, 500);
  const shallowE = jonswapSpectrum(1.0, 100000, 12, 2.0);
  assert.ok(deepE > 0 && Number.isFinite(deepE));
  assert.ok(shallowE < deepE, 'TMA finite-depth factor attenuates shallow water wave energy');

  // Bit-exact base swell parity with sampleOceanState in src/gpu/ocean.mjs!
  for (const [x, z, t, ws, wl] of [[0, 0, 0, 8, 0], [12.5, -7.3, 4.2, 11, 1.5], [-40, 25, 19.7, 5, -0.5]]) {
    const ref = sampleOceanState(x, z, t, ws, wl);
    const synced = sampleSyncedOceanState(x, z, t, ws, wl);
    assert.equal(synced.height, ref.height, 'exact height parity with sampleOceanState');
    assert.deepEqual(synced.displacement, ref.displacement, 'exact displacement parity');
    assert.deepEqual(synced.normal, ref.normal, 'exact normal parity');
    assert.ok(synced.foam >= 0 && synced.foam <= 1);
    assert.ok(Number.isFinite(synced.jacobian));
  }

  const dev = makeDevice();
  const created = trackTextures(dev);
  log.errors.length = 0;

  const sim = new OceanIfftSimulation(dev, { size: 64, patchSize: 80, windSpeed: 12 });
  const enc = dev.createCommandEncoder();
  const res = sim.update(enc, 1.5);
  dev.queue.submit([enc.finish()]);
  assert.ok(res.displacementView && res.normalFoamView);
  assert.equal(res.size, 64);
  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  assertNoIllegalStorage(created, 'OceanIfftSimulation');

  sim.destroy();
  assert.equal(memory(dev).bytes, 0);
});

// --- 8. Hillaire (2020) Physical Atmosphere LUTs on DynamicSkyBaker ---

test('phase3-post-atmo: DynamicSkyBaker computes Hillaire 2020 LUTs (256x64, 32x32, 192x108, 32^3) with zero leaks', () => {
  assert.deepEqual(ATMO_CONSTANTS.transmittanceSize, [256, 64]);
  assert.deepEqual(ATMO_CONSTANTS.multiScatSize, [32, 32]);
  assert.deepEqual(ATMO_CONSTANTS.skyViewSize, [192, 108]);
  assert.deepEqual(ATMO_CONSTANTS.aerialPerspSize, [32, 32, 32]);

  const dev = makeDevice();
  const created = trackTextures(dev);
  log.errors.length = 0;

  const frameBuf = dev.createBuffer({ size: 1280, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const baker = new DynamicSkyBaker(dev, frameBuf);
  assert.equal(baker.transmittanceTex.width, 256);
  assert.equal(baker.transmittanceTex.height, 64);
  assert.equal(baker.multiScatTex.width, 32);
  assert.equal(baker.multiScatTex.height, 32);
  assert.equal(baker.skyViewTex.width, 192);
  assert.equal(baker.skyViewTex.height, 108);
  assert.equal(baker.aerialPerspTex.width, 32);
  assert.equal(baker.aerialPerspTex.height, 32);
  assert.equal(baker.aerialPerspTex.layers, 32);

  const env = {
    preset: 'day',
    sunDir: [0.4, 0.6, 0.7],
    sunIntensity: 3.0,
    cloudCoverage: 0.35,
    skyZenith: [0.15, 0.35, 0.78],
    skyHorizon: [0.65, 0.78, 0.92],
  };
  const enc = dev.createCommandEncoder();
  assert.equal(baker.bakeIfNeeded(enc, env, 0), true);
  assert.equal(baker.bakeIfNeeded(enc, env, 0), false);
  dev.queue.submit([enc.finish()]);
  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  assertNoIllegalStorage(created, 'DynamicSkyBaker');

  baker.destroy();
  frameBuf.destroy();
  assert.equal(memory(dev).bytes, 0);
});

// --- 9. HDRI Cubemap PMREM via FIS + GPU-Reduced L2 SH ---

test('phase3-post-atmo: HDRI Cubemap PMREM via FIS + GPU-reduced L2 SH projection and exact L0 analytical check', async () => {
  // Constant radiance C = (2, 1, 0.5) over sphere -> L0 coefficient = C * 2 * sqrt(pi), higher bands ~ 0.
  const w = 32, h = 16;
  const flat = new Float32Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    flat[i * 4 + 0] = 2.0;
    flat[i * 4 + 1] = 1.0;
    flat[i * 4 + 2] = 0.5;
    flat[i * 4 + 3] = 1.0;
  }
  const sh = projectEquirectToL2SH(w, h, flat);
  assert.equal(sh.length, 27);
  const k0 = 2 * Math.sqrt(Math.PI); // 1 / Y00 = 4*pi * 0.282095 = 2*sqrt(pi)
  assert.ok(Math.abs(sh[0] - 2.0 * k0) < 0.05, `expected L0.r ≈ ${2 * k0}, got ${sh[0]}`);
  assert.ok(Math.abs(sh[1] - 1.0 * k0) < 0.05, `expected L0.g ≈ ${k0}, got ${sh[1]}`);
  assert.ok(Math.abs(sh[2] - 0.5 * k0) < 0.05, `expected L0.b ≈ ${0.5 * k0}, got ${sh[2]}`);
  for (let k = 3; k < 27; k++) {
    assert.ok(Math.abs(sh[k]) < 0.1, `expected near-zero higher SH band [${k}], got ${sh[k]}`);
  }

  const dev = makeDevice({ workDone: () => Promise.resolve() });
  const created = trackTextures(dev);
  log.errors.length = 0;

  const studio = createProceduralStudioHDRI(64, 32);
  const env = await createHdriEnvironment(dev, studio, { cubemap: true, cubeSize: 64, mipCount: 5 });
  assert.equal(env.pmremMode, 'cubemap-fis');
  assert.equal(env.cubeSize, 64);
  assert.equal(env.cubeTex.layers, 6);
  assert.ok(env.cubeView && env.shBuffer && env.shCoeffs instanceof Float32Array);
  assert.equal(env.mipCount, 5);

  // Direct helper entry point
  const env2 = await createCubemapPmremEnvironment(dev, studio, { cubeSize: 32, mipCount: 4 });
  assert.equal(env2.cubeSize, 32);
  assert.equal(log.errors.length, 0, `unexpected GPU errors: ${log.errors.join('; ')}`);
  assertNoIllegalStorage(created, 'createCubemapPmremEnvironment');

  await Promise.resolve();
  env.destroy();
  env2.destroy();
  assert.equal(memory(dev).bytes, 0);
});
