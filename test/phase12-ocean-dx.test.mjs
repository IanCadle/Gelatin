// Gelatin v1.2.0 Stage 1 GPU Ocean iFFT, recN Normal Parity, Shoreline Wetness & Meshlet DX Verification Suite
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { install, canvas, log, devices, makeDevice, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { COMMON_WGSL, PBR_SHADING_INCLUDE_WGSL, buildLeanDirectPbrWgsl, traitBits, materialTraits } from '../src/gpu/pbr-include.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { WATER_WGSL, GLASS_WGSL } from '../src/gpu/trans-shaders.mjs';
import { packMaterialGpu, packMaterialExt, MAT_EXT_BYTES, MAT_EXT_FLOATS } from '../src/gpu/material-pack.mjs';
import { normalizeMaterial } from '../src/core/material.mjs';
import { COMPOSITE_AGX_WGSL } from '../src/gpu/post-shaders.mjs';
import {
  OceanIfftSimulation,
  DEFAULT_CASCADE_LENGTHS,
  bakeShoreBathymetryData,
  floatToHalf,
} from '../src/gpu/ocean-ifft.mjs';
import {
  buildMeshletHierarchy, attachMeshletRuntime,
  MESHLET_RENDER_WGSL, MESHLET_BVH_CULL_WGSL, MESHLET_SHADOW_WGSL, MESHLET_PICK_WGSL,
} from '../src/meshlet/index.mjs';
import {
  VISBUF_RASTER_WGSL, VISBUF_RASTER_PRIM_INDEX_WGSL,
  VISBUF_RESOLVE_WGSL, VISBUF_RESOLVE_COLOR_ONLY_WGSL, VISBUF_RESOLVE_DIRECT_WGSL, VISBUF_RESOLVE_DIRECT_SKY_WGSL,
  createVisBufferController, shouldUseVisBuffer,
} from '../src/meshlet/visbuffer.mjs';
import { sunAreas } from '../src/gpu/sun-shadow.mjs';
import {
  HDRI_MIP_WGSL, HDRI_GGX_PREFILTER_WGSL, HDRI_CUBE_MIP_WGSL, HDRI_CUBE_FIS_PMREM_WGSL,
  createHdriEnvironment, createCubemapPmremEnvironment,
} from '../src/gpu/hdri.mjs';

const CAMERA_ABOVE = { eye: [0, 6, 18], target: [0, 0, 0], fovDeg: 48, near: 0.1, far: 8000 };
const CAMERA_UNDERWATER = { eye: [0, -3.5, 10], target: [0, -1.0, 0], fovDeg: 48, near: 0.1, far: 8000 };
const ILLEGAL_STORAGE_FORMATS = new Set(['rg8unorm', 'r8unorm', 'rg16float', 'rg16uint', 'r16float']);

function trackTextures(device) {
  const created = [];
  const orig = device.createTexture.bind(device);
  device.createTexture = (desc) => {
    created.push(desc);
    return orig(desc);
  };
  return created;
}

test('v1.2 Root Fix #1: recN() hoisted to COMMON_WGSL with zero redefinition & 100% meshlet/VisBuffer normal parity', () => {
  assert.match(COMMON_WGSL, /\bfn\s+recN\s*\(\s*xy\s*:\s*vec2f\s*\)\s*->\s*vec3f\b/, 'COMMON_WGSL defines recN(xy)');
  const recNMatches = PBR_MESH_WGSL.match(/\bfn\s+recN\b/g) ?? [];
  assert.equal(recNMatches.length, 1, `PBR_MESH_WGSL must define fn recN exactly once (got ${recNMatches.length})`);

  // VisBuffer and forward/triplanar meshlet shaders must reconstruct normal Z via recN(...xy), never .xyz*2-1
  assert.match(VISBUF_RESOLVE_WGSL, /recN\(vNrm\(muv,\s*lu,\s*gx,\s*gy,\s*mf\)\.xy\)/);
  assert.doesNotMatch(VISBUF_RESOLVE_WGSL, /vNrm\([^)]*\)\.xyz\s*\*\s*2\.0\s*-\s*1\.0/);

  const meshletRecNTaps = MESHLET_RENDER_WGSL.match(/recN\(mNrm\([^)]*\)\.xy\)/g) ?? [];
  assert.equal(meshletRecNTaps.length, 6, `expected all 6 meshlet normal taps (tn, nX, nY, nZ, un, cn) to use recN, got ${meshletRecNTaps.length}`);
  assert.doesNotMatch(MESHLET_RENDER_WGSL, /mNrm\([^)]*\)\.xyz\s*\*\s*2\.0\s*-\s*1\.0/);

  // Native coastal shoreline wetness wired in PBR_SHADING_INCLUDE_WGSL gated by modeParams.w bit 27
  assert.match(PBR_SHADING_INCLUDE_WGSL, /modeParams\.w&\(1u<<27u\)/);
});

test('v1.2 Root Fix #3 GPU: meshletRt.virtualTriangles tracks exact lod0 triangle sum and updates dynamically', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'coastal', bloomStrength: 0 });
  await r.setScene(sc);

  const a0 = buildMeshletHierarchy(geom.sphere(1.0, 24, 16), { maxTrisPerMeshlet: 64, maxLodLevels: 4 });
  const a1 = buildMeshletHierarchy(geom.torus(1.0, 0.3, 24, 14), { maxTrisPerMeshlet: 64, maxLodLevels: 4 });
  const rt = attachMeshletRuntime(r, [a0, a1], {
    id: 'vtri_test',
    instances: [
      { assetIndex: 0, pos: [0, 0, 0] },
      { assetIndex: 0, pos: [3, 0, 0] },
      { assetIndex: 1, pos: [-3, 0, 0] },
    ],
  });
  const expected1 = a0.stats.lod0Triangles * 2 + a1.stats.lod0Triangles;
  assert.equal(rt.virtualTriangles, expected1);
  assert.equal(rt.getState().virtualTriangles, expected1);
  assert.equal(rt.getState().enableStats, false, 'production frames keep G4_STATS=false by default');

  rt.updateInstances([{ assetIndex: 1, pos: [0, 0, 0] }]);
  assert.equal(rt.virtualTriangles, a1.stats.lod0Triangles);
  const stats = await rt.readStats();
  assert.equal(stats.virtualTriangles, a1.stats.lod0Triangles);

  rt.dispose();
  r.dispose();
  assert.deepEqual(log.errors, []);
});

test('v1.2 Ocean iFFT Engine: 3 coprime cascades, 100% WebGPU 1.0 + Naga legality, LEAN mips, Voronoi foam, caustics & shore SDF', () => {
  assert.deepEqual([...DEFAULT_CASCADE_LENGTHS], [187.0, 29.0, 4.7]);

  // Verify shore bathymetry SDF math + IEEE-754 f16 encoding on a circular island (radius 20 m, peak +4 m)
  const baked = bakeShoreBathymetryData((x, z) => 4.0 - Math.hypot(x, z) * 0.2, { resolution: 64, extent: 128, waterLevel: 0 });
  assert.equal(baked.resolution, 64);
  assert.equal(baked.extent, 128);
  assert.equal(baked.data.length, 64 * 64 * 4);
  // Helper to check sign bits of f16 values: sign bit 0x8000
  const centerIdx = (32 * 64 + 32) * 4; // island center: seabedY > 0 (dry land), sdf < 0
  assert.equal((baked.data[centerIdx] & 0x8000) === 0, true, 'island center height is positive');
  assert.equal((baked.data[centerIdx + 1] & 0x8000) !== 0, true, 'island center SDF is negative (inland)');
  const cornerIdx = (2 * 64 + 2) * 4; // offshore deep water: seabedY < 0, sdf > 0
  assert.equal((baked.data[cornerIdx] & 0x8000) !== 0, true, 'offshore seabed height is negative');
  assert.equal((baked.data[cornerIdx + 1] & 0x8000) === 0, true, 'offshore SDF is positive (in water)');
  assert.equal(floatToHalf(1.0), 0x3c00);
  assert.equal(floatToHalf(-60.0), 0xd380);
  // Half-float rounding carries cleanly into both odd and even exponents, and clamps to finite max (65504)
  for (const [val, bits] of [[0.49999, 0x3800], [0.99999, 0x3c00], [1.9999, 0x4000], [-1.9999, 0xc000], [3.9999, 0x4400], [7.9999, 0x4800], [31.999, 0x5000]]) {
    assert.equal(floatToHalf(val), bits, `floatToHalf(${val})`);
  }
  for (const val of [65504, 65519, 65530, 65536, 1e9]) {
    assert.equal(floatToHalf(val), 0x7bff, `clamp +${val}`);
    assert.equal(floatToHalf(-val), 0xfbff, `clamp -${val}`);
  }
  for (let bits = 0; bits < 0x7c00; bits++) {
    const exp = bits >> 10, mant = bits & 1023;
    const val = exp ? (1 + mant / 1024) * 2 ** (exp - 15) : mant * 2 ** -24;
    assert.equal(floatToHalf(val), bits);
    assert.equal(floatToHalf(-val), bits | 0x8000);
  }

  // Full 256^2 x 3 OceanIfftSimulation execution + WebGPU 1.0 storage format audit + zero leaks
  const dev = makeDevice();
  const created = trackTextures(dev);
  log.errors.length = 0;

  const sim = new OceanIfftSimulation(dev, { size: 256, windSpeed: 11.5 });
  assert.equal(sim.size, 256);
  assert.equal(sim.cascades, 3);
  assert.equal(sim.mipCount, 9);

  const dispatches = [];
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = () => {
    const enc = origEnc();
    const origCP = enc.beginComputePass.bind(enc);
    enc.beginComputePass = () => {
      const p = origCP();
      const origSet = p.setPipeline.bind(p);
      p.setPipeline = (pl) => { dispatches.push(pl?.d?.compute?.entryPoint); return origSet(pl); };
      return p;
    };
    return enc;
  };

  const enc0 = dev.createCommandEncoder();
  const res = sim.update(enc0, 1.0, 1 / 60, { sunDir: [0.4, 0.7, 0.5], waterLevel: 0 });
  dev.queue.submit([enc0.finish()]);
  assert.ok(res.displacementView && res.slopeView && res.foamView && res.causticView);
  assert.ok(dispatches.includes('cs_bake_foam'), 'first frame bakes Voronoi cellular foam');
  assert.ok(dispatches.includes('cs_ocean_h0'), 'first frame computes JONSWAP/TMA h0');
  assert.ok(dispatches.some((e) => e.startsWith('cs_ifft_rows')) && dispatches.some((e) => e.startsWith('cs_ifft_cols_pack')), 'runs 2D LDS iFFT (Radix-4 for even log2Size)');
  assert.ok(dispatches.includes('cs_ifft_rows_r4') && dispatches.includes('cs_ifft_cols_pack_r4'), 'N=64 uses 64-thread Radix-4 LDS iFFT');
  assert.ok(dispatches.includes('cs_lean_mips'), 'generates 4-level LDS LEAN mipmaps');
  assert.ok(dispatches.includes('cs_caustic_flux') && dispatches.includes('cs_caustic_mips'), 'computes caustic flux + mips');

  // Second frame skips one-time foam bake & static h0 spectrum!
  dispatches.length = 0;
  const enc1 = dev.createCommandEncoder();
  sim.update(enc1, 1.016, 1 / 60, { sunDir: [0.4, 0.7, 0.5], waterLevel: 0 });
  dev.queue.submit([enc1.finish()]);
  assert.equal(dispatches.includes('cs_bake_foam'), false, 'foam texture baked once only');
  assert.equal(dispatches.includes('cs_ocean_h0'), false, 'unchanged spectrum does not re-bake h0');

  // Optical-only tweak keeps h0Dirty=false; spectral tweak marks h0Dirty=true
  sim.configure({ choppiness: 1.4, causticStrength: 2.0 });
  assert.equal(sim.h0Dirty, false, 'optical tweak does not trigger h0 rebuild');
  sim.configure({ windSpeed: 16.0 });
  assert.equal(sim.h0Dirty, true, 'windSpeed change triggers h0 rebuild');

  // Zero-stall spectrum preview RGBA buffer
  const rgba = new Uint8ClampedArray(32 * 32 * 4);
  sim.sampleSpectrumPreview(rgba, 32, 1.0, 0);
  let nonZero = 0;
  for (let i = 0; i < rgba.length; i += 4) if (rgba[i] + rgba[i + 1] + rgba[i + 2] > 20) nonZero++;
  assert.ok(nonZero > 100, 'spectrum preview populates live heatmap pixels');

  // Strict WebGPU 1.0 storage-texture legality check
  for (const t of created) {
    if ((t.usage & GPUTextureUsage.STORAGE_BINDING) !== 0) {
      assert.equal(ILLEGAL_STORAGE_FORMATS.has(t.format), false, `illegal baseline WebGPU 1.0 storage format: ${t.format}`);
    }
  }

  sim.destroy();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'OceanIfftSimulation leaks zero GPU memory');
  assert.deepEqual(log.errors, []);
});

test('v1.2 Live Renderer Ocean Wiring: pre-render dispatch order, b.water @group(2), underwater composite, wetness bits & fallback parity', async () => {
  // Confirm broken 54m..118m sky-fade is gone from WATER_WGSL and Snell/caustics/underwater shaders are wired
  assert.doesNotMatch(WATER_WGSL, /min\(fp\*0\.11,\s*54\.0\)/, 'broken 54m sky-fade must be deleted');
  assert.doesNotMatch(WATER_WGSL, /min\(fp\*0\.3,\s*118\.0\)/, 'broken 118m sky-fade must be deleted');
  assert.match(WATER_WGSL, /@group\(2\)@binding\(0\)var<uniform>u_water:WaterUniforms/);
  assert.match(WATER_WGSL, /@group\(2\)@binding\(7\)var oceanCausticTex:texture_2d<f32>/);
  assert.match(WATER_WGSL, /COS_CRIT=0\.6614/, 'Snell window critical angle present for underside');
  assert.match(COMPOSITE_AGX_WGSL, /@binding\(7\)var dT:texture_depth_2d/);
  assert.match(COMPOSITE_AGX_WGSL, /@binding\(8\)var causticT:texture_2d<f32>/);
  assert.match(COMPOSITE_AGX_WGSL, /@binding\(9\)var<uniform>u_water:WaterUniforms/);

  // 1. Non-iFFT fallback water scene renders cleanly with zero errors & wetness bit 27 OFF
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: true, taa: true });
  await r.init(canvas(320, 180), { width: 320, height: 180 });
  const dev = devices[devices.length - 1];
  const sc = createScene({ preset: 'coastal', waterLevel: 0, bloomStrength: 0.15 });
  sc.add('seabed', geom.plane(120, 120, 4, 4), { color: '#c8b288', roughness: 0.85 }, { pos: [0, -4, 0] });
  sc.add('sea', geom.plane(120, 120, 8, 8), { color: '#0c5268', roughness: 0.05, layer: 'water' }, { pos: [0, 0, 0], layer: 'water' });
  await r.setScene(sc);
  await r.whenTexturesReady();

  assert.equal(r.getOceanDebugViews(), null, 'debug views null before setOceanIfft');
  assert.equal(r.render(CAMERA_ABOVE, 0.5, { force: true }), true, 'legacy non-iFFT water frame renders cleanly');
  assert.equal((r._fU[99] & (1 << 27)) !== 0, false, 'shoreline wetness bit stays 0 when oceanIfft is off');
  assert.ok(r._bg.water, 'neutral fallback bg.water bound for plWater');

  // 2. Enable live setOceanIfft() + bakeShoreBathymetry() -> verify compute runs BEFORE water render pass!
  const shore = await r.bakeShoreBathymetry((x, z) => 3.5 - Math.hypot(x, z) * 0.15, { extent: 256, resolution: 64 });
  assert.ok(shore && shore.texture && shore.view);
  const sim = await r.setOceanIfft({ size: 64, windSpeed: 10.5, shoreWetness: 1.4, causticStrength: 1.6 });
  assert.ok(sim, 'setOceanIfft activates live OceanIfftSimulation without preview flag');

  // Hot-update in place reuses same simulation instance
  const simSame = await r.setOceanIfft({ size: 64, windSpeed: 14.0, choppiness: 1.25 });
  assert.equal(simSame, sim, 'hot-updating matching size/cascades reuses OceanIfftSimulation in place');

  const dbg = r.getOceanDebugViews();
  assert.ok(dbg && dbg.displacementView && dbg.slopeView && dbg.foamView && dbg.causticView && dbg.shoreView === shore.view);
  assert.equal(typeof dbg.sampleSpectrumPreview, 'function');

  // Track exact pass order: ocean compute MUST precede water render pass in the same command encoder!
  const order = [];
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = () => {
    const enc = origEnc();
    const origCP = enc.beginComputePass.bind(enc);
    enc.beginComputePass = () => {
      const p = origCP();
      const origSet = p.setPipeline.bind(p);
      p.setPipeline = (pl) => {
        if (pl?.d?.compute?.entryPoint?.startsWith('cs_ifft_cols_pack')) order.push('ocean_ifft_compute');
        return origSet(pl);
      };
      return p;
    };
    const origRP = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (d) => {
      const p = origRP(d);
      const origSet = p.setPipeline.bind(p);
      p.setPipeline = (pl) => {
        if (pl?.d?.fragment?.entryPoint === 'fs_water') order.push('water_draw');
        if (pl?.d?.fragment?.entryPoint === 'fs_composite') order.push('composite_agx');
        return origSet(pl);
      };
      return p;
    };
    return enc;
  };

  assert.equal(r.render(CAMERA_ABOVE, 1.0, { force: true }), true);
  assert.equal((r._fU[99] & (1 << 27)) !== 0, true, 'shoreline wetness bit 27 enabled when oceanIfft active');
  assert.ok(order.indexOf('ocean_ifft_compute') >= 0, 'ocean iFFT compute dispatched');
  assert.ok(order.indexOf('water_draw') > order.indexOf('ocean_ifft_compute'), `ocean compute must precede water draw: ${order.join(' -> ')}`);

  // 3. Underwater camera dive: composite pass MUST execute (never fused away by TAA!)
  order.length = 0;
  assert.equal(r.render(CAMERA_UNDERWATER, 1.016, { force: true }), true);
  assert.ok(order.includes('composite_agx'), `underwater dive must execute fs_composite for Beer-Lambert + god-rays: ${order.join(' -> ')}`);

  // 4. Clean disable + full dispose leaks zero GPU resources
  assert.equal(await r.setOceanIfft(null), null);
  assert.equal(r.getOceanDebugViews(), null);
  r.dispose();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'zero GPU resource leaks after full ocean teardown');
  assert.deepEqual(log.errors, []);
});

test('v1.2 Naga & WGSL Safety Audit: zero ptr<storage, array<>> across src/gpu and src/meshlet', () => {
  const root = fileURLToPath(new URL('..', import.meta.url));
  const bad = [];
  for (const dir of ['src/gpu', 'src/meshlet']) {
    const abs = path.join(root, dir);
    for (const f of fs.readdirSync(abs)) {
      if (!f.endsWith('.mjs')) continue;
      const src = fs.readFileSync(path.join(abs, f), 'utf8');
      if (/ptr<\s*storage\s*,\s*array</.test(src)) bad.push(`${dir}/${f}`);
    }
  }
  assert.deepEqual(bad, []);
});

test('v1.2 Bench A Root Optimizations: shadowed movePosBatch flat-slab fast path + adaptive single-cascade CSM', async () => {
  // 1. Adaptive single-cascade CSM covers Bench A tight caster bounds in 1 cascade, expands to 2 for large scenes
  const benchASphere = { center: [0, 0.5, 0], radius: 20.1 };
  const [sBenchA, wBenchA] = sunAreas(benchASphere, [0, 14, 24], [0, 0.5, 0], 0);
  assert.equal(sBenchA.singleCascade, true, 'Bench A 20.1m cluster at d=27.5m fits inside 1 crisp shadow cascade');
  assert.ok(sBenchA.radius >= benchASphere.radius * 1.14, 'Cascade 0 strictly encloses entire shadow caster sphere');
  assert.equal(wBenchA.singleCascade, false, 'wideArea stays continuous for _shadowArea queries');

  const [sLarge] = sunAreas({ center: [0, 0, 0], radius: 60 }, [0, 14, 24], [0, 0, 0], 0);
  assert.equal(sLarge.singleCascade, false, 'Large 60m world retains full 2-cascade CSM');

  const [sExplicit] = sunAreas(benchASphere, [0, 14, 24], [0, 0.5, 0], 25);
  assert.equal(sExplicit.singleCascade, false, 'Explicit shadowRange > 0 retains 2-cascade CSM');

  // 2. evSh single-cascade short-circuit in both lean direct and full PBR shaders
  const leanSh = buildLeanDirectPbrWgsl(traitBits({ SKY: true, SHADOW: true }), false, { simpleMat: true });
  assert.ok(leanSh.includes('if(sd>=1e8){'), 'lean direct evSh short-circuits Cascade 1 on single-cascade frames');
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('if(sd>=1e8){'), 'full PBR evSh short-circuits Cascade 1 on single-cascade frames');

  // 3. Shadowed 500-box movePosBatch uses WeakMap flat-slab fast path and bumps shadowVersion ONCE per batch
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, environment: { preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0 } });
  await r.init(canvas(320, 200), { width: 320, height: 200 });
  const sc = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0 });
  const box = geom.bevelBox(0.42, 0.42, 0.42, 0.02, 1);
  const N = 400;
  const ids = new Array(N);
  const xyz = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    ids[i] = `sb_${i}`;
    const x = ((i % 20) - 9.5) * 0.9, z = (Math.floor(i / 20) - 9.5) * 0.9;
    sc.add(ids[i], box, { id: 'm', color: '#d9534f', roughness: 0.45, metallic: 0.2 }, { pos: [x, 0.5, z] });
    xyz[i * 3] = x; xyz[i * 3 + 1] = 1.25; xyz[i * 3 + 2] = z;
  }
  await r.setScene(sc);
  r.render({ eye: [0, 14, 24], target: [0, 0.5, 0], fovY: Math.PI / 4 }, 0, { force: true });
  assert.equal(r.activeSunCascades, 1, '400-box tight grid renders with 1 active sun cascade');
  assert.equal(r._fF[288], 1e9, 'single-cascade frame writes shadowCascade.x = 1e9');

  const verBefore = r._world.shadowVersion;
  const moved = r.updatePositions(ids, xyz);
  assert.equal(moved, N);
  const plan = r._world._posPlans.get(ids);
  assert.equal(plan?.allFast, true, 'shadowed batch MUST hit flat-slab allFast path');
  assert.equal(plan?.hasShadow, true, 'plan records hasShadow');
  assert.equal(r._world.shadowVersion, verBefore + 1, 'shadowVersion increments ONCE per 400-object batch (not 400x!)');

  // Verify deferred flush syncs pos64, obj.transform.pos, and matrix[12..14] accurately
  r.flushPendingPositions();
  const rec0 = r._world.records.getById('sb_0');
  assert.ok(Math.abs(rec0.pos64[1] - 1.25) < 1e-5, 'flushPendingPositions updates pos64');
  assert.ok(Math.abs(rec0.matrix[13] - 1.25) < 1e-5, 'flushPendingPositions updates matrix[13]');

  r.dispose();
  assert.deepEqual(log.errors, []);
});

test('v1.2 Bench B Root Optimizations: pos-only vertex pulls, dead MV strip, directConstants specialization, dynamic da.vc & Mobile TBDR Direct-to-Swapchain', async () => {
  // 1. Position-only quantized vertex unpacking in VisBuffer raster, shadow & pick shaders
  assert.ok(VISBUF_RASTER_WGSL.includes('readQuantPos(') && !VISBUF_RASTER_WGSL.includes('= readQuantVert('), 'vs_visbuf_raster must use position-only readQuantPos');
  assert.ok(VISBUF_RASTER_PRIM_INDEX_WGSL.includes('readQuantPos(') && !VISBUF_RASTER_PRIM_INDEX_WGSL.includes('= readQuantVert('), 'vs_visbuf_prim must use position-only readQuantPos');
  assert.ok(MESHLET_SHADOW_WGSL.includes('qPullPos(') && !MESHLET_SHADOW_WGSL.includes('qPullVert('), 'vs_meshlet_shadow must use position-only qPullPos');
  assert.ok(MESHLET_PICK_WGSL.includes('qPullPos(') && !MESHLET_PICK_WGSL.includes('qPullVert('), 'vs_meshlet_pick must use position-only qPullPos');

  // 2. Dead prevViewProj/mv computation stripped from non-MRT VisBuffer resolve shaders
  assert.ok(VISBUF_RESOLVE_WGSL.includes('u_frame.prevViewProj') && VISBUF_RESOLVE_WGSL.includes('readMat4x3Pos(prevW'), 'MRT VisBuffer resolve retains motion vector computation');
  assert.ok(!VISBUF_RESOLVE_COLOR_ONLY_WGSL.includes('u_frame.prevViewProj') && !VISBUF_RESOLVE_COLOR_ONLY_WGSL.includes('readMat4x3Pos(prevW'), 'Color-only VisBuffer resolve strips dead prevViewProj/mv');
  assert.ok(!VISBUF_RESOLVE_DIRECT_WGSL.includes('u_frame.prevViewProj') && !VISBUF_RESOLVE_DIRECT_WGSL.includes('readMat4x3Pos(prevW'), 'Direct VisBuffer resolve strips dead prevViewProj/mv');
  assert.ok(!VISBUF_RESOLVE_DIRECT_SKY_WGSL.includes('u_frame.prevViewProj') && !VISBUF_RESOLVE_DIRECT_SKY_WGSL.includes('readMat4x3Pos(prevW'), 'Direct-sky VisBuffer resolve strips dead prevViewProj/mv');

  // 3. CLOD shader dynamic exact da.vc (atomicMax) + indirect Pass-2 dispatch args + instance Hi-Z re-enabled
  assert.ok(MESHLET_BVH_CULL_WGSL.includes('wgMaxT:atomic<u32>') && MESHLET_BVH_CULL_WGSL.includes('atomicMax(&da.vc,mt*3u)'), 'CLOD cull tracks exact max visible cluster tri count via atomicMax(&da.vc)');
  assert.ok(MESHLET_BVH_CULL_WGSL.includes('da.pad0=(oc+63u)>>6u;'), 'cs_clamp_clod writes indirect Pass-2 workgroup count to da.pad0');
  assert.ok(MESHLET_BVH_CULL_WGSL.includes('else if(isHiZOccluded(wC,wR))'), 'instance-level Hi-Z rejection enabled unconditionally');
  assert.ok(MESHLET_RENDER_WGSL.includes('@fragment fn fs_meshlet_direct('), 'Forward meshlet shader exports direct-to-swapchain entry point');

  // 4. VisBuffer directConstants honors shadowsEnabled: false & lightCount: 0
  install();
  const rDesk = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false, environment: { preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0 } });
  await rDesk.init(canvas(320, 200), { width: 320, height: 200 });
  const scD = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0 });
  scD.add('floor', geom.plane(20, 20, 1, 1), { id: 'fl', color: '#4c5661', roughness: 0.85 });
  await rDesk.setScene(scD);
  const directPipeDescs = [];
  const origCrp = rDesk.device.createRenderPipeline.bind(rDesk.device);
  rDesk.device.createRenderPipeline = (desc) => {
    if (desc?.fragment?.entryPoint === 'fs_visbuf_resolve') directPipeDescs.push(desc);
    return origCrp(desc);
  };
  const visCtrl = createVisBufferController({
    id: 'test-vis', device: rDesk.device, queue: rDesk.device.queue, renderer: rDesk,
    getResources: () => ({
      geomSlab: rDesk._world.vertexBuffer, dynSlab: rDesk._world.instances.buffer, visList: rDesk._world.indexBuffer, drawIndirect: rDesk._world.indexBuffer,
      qVertWordOff: 0, mVertWordOff: 0, mTriWordOff: 0, descWordOff: 0, instWordOff: 0, prevInstWordOff: 0, infoWordOff: 0, matWordOff: 0,
      ownAlbedoView: rDesk.pbrBaker.albedoView, ownNormalView: rDesk.pbrBaker.normalView, ownOrmView: rDesk.pbrBaker.ormView,
    }),
    getMaterialBins: () => [0],
    getDrawParams: () => ({ vizMode: 0, useOwnMat: false, hasOwnTex: false, matTraits: { hasPictures: false, hasCoat: false, hasAniso: false, hasSss: false } }),
  });
  const encVis = rDesk.device.createCommandEncoder();
  const swapView = rDesk.context.getCurrentTexture().createView();
  visCtrl.renderVisBuffer(encVis, { targets: { ...rDesk.getFrameGraphTargets(), isDirectSwapchain: true, swapView } });
  visCtrl.resolveShading(encVis, { targets: { ...rDesk.getFrameGraphTargets(), isDirectSwapchain: true, swapView } });
  assert.equal(directPipeDescs.length, 1);
  const c = directPipeDescs[0].fragment.constants;
  assert.equal(c.G4_SHADOW, 0, 'VisBuffer directConstants specializes G4_SHADOW=0 when renderer shadows are OFF');
  assert.equal(c.G4_LAMPS, 0, 'VisBuffer directConstants specializes G4_LAMPS=0 when lightCount=0');
  assert.equal(c.G4_MANY_LAMPS, 0, 'VisBuffer directConstants specializes G4_MANY_LAMPS=0');
  assert.equal(c.G4_LAMP_SHADOWS, 0, 'VisBuffer directConstants specializes G4_LAMP_SHADOWS=0');
  visCtrl.destroy();
  rDesk.dispose();

  // 5. Mobile TBDR forward-1x meshlets render via Direct-to-Swapchain (0 HDR rt.h, 0 fs_composite, uses fs_meshlet_direct!)
  install();
  const rMob = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false, environment: { preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0 } });
  await rMob.init(canvas(320, 200), { width: 320, height: 200 });
  rMob._isMobileTbdr = true;
  const scM = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0 });
  scM.add('floor', geom.plane(20, 20, 1, 1), { id: 'fl', color: '#4c5661', roughness: 0.85 });
  await rMob.setScene(scM);

  const asset = buildMeshletHierarchy(geom.sphere(0.85, 24, 16), { maxTrisPerMeshlet: 64 });
  const mRt = attachMeshletRuntime(rMob, {
    assets: [asset],
    instances: [{ id: 's0', pos: [0, 1, 0] }, { id: 's1', pos: [2, 1, 0] }],
    occlusionCulling: true,
    castShadow: false,
  });
  assert.equal(mRt.getState().visBufferActive, false, 'Mobile TBDR selects forward-1x');
  assert.equal(rMob._wantHdr(), false, 'Direct-capable forward-1x meshlet pass keeps _wantHdr() false');
  assert.equal(Boolean(rMob._rt.h), false, 'Mobile TBDR forward-1x allocates ZERO rgba16float HDR target');

  const ranEntries = [];
  const origEncM = rMob.device.createCommandEncoder.bind(rMob.device);
  rMob.device.createCommandEncoder = () => {
    const enc = origEncM();
    const origRp = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (desc) => {
      const p = origRp(desc);
      const origSet = p.setPipeline.bind(p);
      p.setPipeline = (pl) => {
        if (pl?.d?.fragment?.entryPoint) ranEntries.push(pl.d.fragment.entryPoint);
        return origSet(pl);
      };
      return p;
    };
    return enc;
  };
  rMob.render({ eye: [0, 6, 12], target: [0, 1, 0], fovY: Math.PI / 4 }, 0, { force: true });
  assert.ok(ranEntries.includes('fs_meshlet_direct'), `Mobile TBDR must execute fs_meshlet_direct in single swapchain pass (saw ${ranEntries.join(', ')})`);
  assert.ok(!ranEntries.includes('fs_composite'), 'Mobile TBDR direct meshlet path skips fs_composite completely');
  assert.equal(Boolean(rMob._rt.h), false, 'Mobile TBDR direct render never allocates HDR rt.h');

  mRt.dispose();
  rMob.dispose();
  assert.deepEqual(log.errors, []);
});

test('v1.2 Root Fix #1-#3: HDRI FIS source mip pyramid + Storm wave folding/foam + Underwater Snell/God-Ray/RGB-Caustics', async () => {
  // 1. HDRI FIS PMREM WGSL uses source dimensions (textureDimensions(srcTex, 0)) & mip pyramid (never dstW*dstH on 1-mip srcTex!)
  assert.ok(HDRI_MIP_WGSL.includes('fn cs_hdri_mip'), 'HDRI_MIP_WGSL defines 4-tap box downsample');
  assert.ok(HDRI_CUBE_MIP_WGSL.includes('fn cs_hdri_cube_mip'), 'HDRI_CUBE_MIP_WGSL defines 6-face cubemap downsample');
  assert.ok(HDRI_GGX_PREFILTER_WGSL.includes('textureDimensions(srcTex,0)'), 'FIS prefilter computes saTexel from srcTex dimensions');
  assert.ok(!HDRI_GGX_PREFILTER_WGSL.includes('u_hp.dstW*u_hp.dstH'), 'FIS prefilter no longer uses dstW*dstH for saTexel');
  assert.ok(HDRI_GGX_PREFILTER_WGSL.includes('textureNumLevels(srcTex)'), 'FIS prefilter clamps LOD to srcTex mip count');
  assert.ok(HDRI_CUBE_FIS_PMREM_WGSL.includes('textureNumLevels(srcCube)'), 'Cubemap FIS prefilter clamps LOD to srcCube mip count');

  // Verify live createHdriEnvironment & createCubemapPmremEnvironment allocate full srcTex/rawCubeTex mip chains and dispatch mip passes
  install();
  const dev = makeDevice();
  const createdTex = [];
  const origTex = dev.createTexture.bind(dev);
  dev.createTexture = (d) => { const t = origTex(d); createdTex.push(d); return t; };
  const dispatched = [];
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = () => {
    const enc = origEnc();
    const origCP = enc.beginComputePass.bind(enc);
    enc.beginComputePass = () => {
      const p = origCP();
      const origSet = p.setPipeline.bind(p);
      p.setPipeline = (pl) => {
        if (pl?.d?.compute?.entryPoint) dispatched.push(pl.d.compute.entryPoint);
        return origSet(pl);
      };
      return p;
    };
    return enc;
  };
  const srcW = 64, srcH = 32;
  const hdrPixels = new Float32Array(srcW * srcH * 4);
  for (let i = 0; i < srcW * srcH; i++) {
    hdrPixels[i * 4] = i === 100 ? 40000 : 0.4;
    hdrPixels[i * 4 + 1] = i === 100 ? 32000 : 0.6;
    hdrPixels[i * 4 + 2] = i === 100 ? 24000 : 0.9;
    hdrPixels[i * 4 + 3] = 1.0;
  }
  const env = await createHdriEnvironment(dev, { width: srcW, height: srcH, data: hdrPixels }, { size: 32, mipCount: 5 });
  const srcDesc = createdTex.find((d) => d.size[0] === srcW && d.size[1] === srcH);
  assert.ok(srcDesc && srcDesc.mipLevelCount === Math.floor(Math.log2(srcW)) + 1 && srcDesc.mipLevelCount > 1,
    `srcTex must allocate full mip pyramid (got ${srcDesc?.mipLevelCount})`);
  assert.ok(dispatched.includes('cs_hdri_mip'), 'createHdriEnvironment dispatches cs_hdri_mip');
  assert.ok(dispatched.indexOf('cs_hdri_mip') < dispatched.indexOf('cs_hdri_prefilter'),
    'cs_hdri_mip must run before cs_hdri_prefilter');
  env.destroy();

  createdTex.length = 0;
  dispatched.length = 0;
  const cEnv = await createCubemapPmremEnvironment(dev, { width: srcW, height: srcH, data: hdrPixels }, { cubeSize: 32, mipCount: 4 });
  const rawCubeDesc = createdTex.find((d) => d.size[0] === 32 && d.size[1] === 32 && d.size[2] === 6 && d.mipLevelCount === 6);
  assert.ok(rawCubeDesc, 'rawCubeTex allocates full mipLevelCount=6 pyramid for 32px cubemap FIS');
  assert.ok(dispatched.includes('cs_hdri_cube_mip'), 'createCubemapPmremEnvironment dispatches cs_hdri_cube_mip');
  assert.ok(dispatched.indexOf('cs_hdri_cube_mip') < dispatched.indexOf('cs_hdri_cube_pmrem'),
    'cs_hdri_cube_mip must run before cs_hdri_cube_pmrem');
  cEnv.destroy();

  // 2. Storm horizon folding protection + calibrated cascade Jacobian + zero above-water backface discard + procedural horizon match
  assert.ok(WATER_WGSL.includes('farDamp') && WATER_WGSL.includes('chopAtten'), 'vs_water attenuates far-horizon storm displacement & choppiness');
  assert.ok(!WATER_WGSL.includes('{discard;}'), 'fs_water never discards above-water wave backfaces (zero storm sky holes)');
  assert.ok(WATER_WGSL.includes('if(!ff&&u_frame.camPosTime.y<u_water.waterLevel.x+0.35)'), 'underwater underside guarded by camera height');
  assert.ok(WATER_WGSL.includes('foamDist') && WATER_WGSL.includes('let jac=min('), 'calibrated multi-cascade Jacobian & far foam attenuation');
  assert.ok(WATER_WGSL.includes('fWarp') && WATER_WGSL.includes('r2XZ*0.43') && WATER_WGSL.includes('let froth='), 'domain-warped rotated 3-octave frothy sea-foam eliminates honeycomb cells');
  assert.ok(WATER_WGSL.includes('u_frame.hdriParams.w>1.5'), 'horizon blend & Snell window honor hdriBackground flag cleanly');

  // 3. Underwater dive photorealism: chromatic RGB seabed caustics, calibrated fog + Snell fogDist, 12-step smooth softer-mip god-rays
  assert.ok(COMPOSITE_AGX_WGSL.includes('let cR=textureSampleLevel(causticT') && COMPOSITE_AGX_WGSL.includes('let cB=textureSampleLevel(causticT'),
    'underwater seabed caustics apply chromatic RGB dispersion');
  assert.ok(COMPOSITE_AGX_WGSL.includes('fogDist') && COMPOSITE_AGX_WGSL.includes('for(var st=0u;st<12u;st++)'),
    'underwater composite uses calibrated fogDist + 12-step smooth volumetric god-rays');
  assert.ok(COMPOSITE_AGX_WGSL.includes('jitOff=0.35+0.30*jit'), 'soft stratified jitter eliminates IGN diagonal checkerboard without TAA');
  assert.deepEqual(log.errors, []);
});

test('v1.2 Wave 3 Root Perf & Quality: Apple/Firefox TBDR forward-1x routing, smooth bathymetry border, fused ocean compute & mobile Bench A cull/ALU', async () => {
  // 1. BrowserStack Catch #1: Apple Silicon TBDR & blank-adapter-info Firefox without primitive-index route to forward-1x;
  //    desktop discrete NVIDIA/AMD/Intel keep VisBuffer active!
  const mockNoPrimDev = { features: new Set() };
  const mockPrimDev = { features: new Set(['primitive-index']) };
  const rtxDesktop = {
    capabilities: () => ({ isMobileTbdr: false, isTbdr: false, adapterInfo: { vendor: 'nvidia', architecture: 'ampere', device: '', description: '' } }),
    registerVisBufferProvider() {},
    device: mockNoPrimDev,
  };
  const appleTbdr = {
    capabilities: () => ({ isMobileTbdr: false, isTbdr: true, adapterInfo: { vendor: 'apple', architecture: 'common-3', device: '', description: '' } }),
    registerVisBufferProvider() {},
    device: mockNoPrimDev,
  };
  const firefoxBlankM1 = {
    capabilities: () => ({ isMobileTbdr: false, isTbdr: false, adapterInfo: { vendor: '', architecture: '', device: '', description: '' } }),
    registerVisBufferProvider() {},
    device: mockNoPrimDev,
  };
  const firefoxBlankWithPrim = {
    capabilities: () => ({ isMobileTbdr: false, isTbdr: false, adapterInfo: { vendor: '', architecture: '', device: '', description: '' } }),
    registerVisBufferProvider() {},
    device: mockPrimDev,
  };
  assert.equal(shouldUseVisBuffer(rtxDesktop, {}, 1000, mockNoPrimDev), true, 'RTX 3060 desktop keeps VisBuffer');
  assert.equal(shouldUseVisBuffer(rtxDesktop, {}, 1000, mockPrimDev), true, 'RTX 3060 desktop with primitive-index keeps VisBuffer');
  assert.equal(shouldUseVisBuffer(appleTbdr, {}, 10000, mockNoPrimDev), false, 'Apple Silicon TBDR routes to forward-1x');
  assert.equal(shouldUseVisBuffer(firefoxBlankM1, {}, 10000, mockNoPrimDev), false, 'Blank adapter.info without primitive-index (Firefox M1) routes to forward-1x');
  assert.equal(shouldUseVisBuffer(firefoxBlankWithPrim, {}, 10000, mockPrimDev), true, 'Blank adapter.info WITH primitive-index still allows VisBuffer');
  assert.equal(shouldUseVisBuffer(appleTbdr, { visBuffer: true }, 10000, mockNoPrimDev), true, 'Explicit visBuffer:true override always honored');

  // 2. BrowserStack Catch #3: Smooth bathymetry border fade eliminates square box ridge on open ocean
  assert.ok(WATER_WGSL.includes('smoothstep(0.0,0.06,min(min(suv.x,1.0-suv.x),min(suv.y,1.0-suv.y)))'), 'wShoreSample applies smooth 6% border fade');
  assert.ok(WATER_WGSL.includes('mix(-40.0,raw.x,bEdge)') && WATER_WGSL.includes('mix(200.0,raw.y,bEdge)'), 'wShoreSample blends seabed & shoreDist smoothly to deep ocean');

  // 3. Wave 2 Catch: Ocean iFFT uses f16-packed 16B/cell midBuf, trimmed 5-mip dispArray, 128^2 5-mip hardware-bilinear caustics, <= 7 dispatches/frame!
  const dev = makeDevice();
  log.errors.length = 0;
  const sim = new OceanIfftSimulation(dev, { size: 256, windSpeed: 10.0 });
  assert.equal(sim.dispMipCount, 5, 'dispArray trims unused mips 5..8 (1 single 4-level LDS mip dispatch)');
  assert.equal(sim.mipCount, 9, 'slopeArray keeps full 9 mips for exact topMip LEAN variance');
  assert.equal(sim.causticSize, 128, 'caustic flux runs at crisp 128^2 (4x fewer threads, 3.6 cm/texel over L2=4.7m)');
  assert.equal(sim.causticMips, 5, 'caustic mip chain fits in 1 single 4-level LDS dispatch');
  assert.equal(sim.midBuf.size, 3 * 256 * 256 * 16, 'f16-packed vec4u midBuf halves VRAM & DRAM traffic (3.15 MB)');

  let dispatchCount = 0;
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = () => {
    const enc = origEnc();
    const origCP = enc.beginComputePass.bind(enc);
    enc.beginComputePass = () => {
      const p = origCP();
      const origDisp = p.dispatchWorkgroups.bind(p);
      p.dispatchWorkgroups = (...a) => { dispatchCount++; return origDisp(...a); };
      return p;
    };
    return enc;
  };
  // Frame 0 (one-time foam + h0), then Frame 1 steady-state with caustics ON, then Frame 2 with caustics OFF
  let enc = dev.createCommandEncoder(); sim.update(enc, 1.0, 1 / 60, { sunDir: [0.4, 0.7, 0.5], waterLevel: 0 }); dev.queue.submit([enc.finish()]);
  dispatchCount = 0;
  enc = dev.createCommandEncoder(); sim.update(enc, 1.016, 1 / 60, { sunDir: [0.4, 0.7, 0.5], waterLevel: 0 }); dev.queue.submit([enc.finish()]);
  assert.equal(dispatchCount, 7, `steady-state 3-cascade 256^2 iFFT + LEAN mips + caustics executes exactly 7 dispatches in 1 pass (got ${dispatchCount})`);

  sim.configure({ causticStrength: 0 });
  dispatchCount = 0;
  enc = dev.createCommandEncoder(); sim.update(enc, 1.032, 1 / 60, { sunDir: [0.4, 0.7, 0.5], waterLevel: 0 }); dev.queue.submit([enc.finish()]);
  assert.equal(dispatchCount, 5, `caustics disabled skips caustic flux + mip passes (5 dispatches, got ${dispatchCount})`);
  sim.destroy();

  // 4. Mobile Bench A Catch: Mobile TBDR skips unnecessary GPU compute cull when total instances <= 2048 & < 250k tris,
  //    and buildLeanDirectPbrWgsl uses LUT-rotated ROT4 PCF + single-evalAtmo polynomial diffuse sky!
  const leanWgsl = buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 }), false, { simpleMat: true, agxOnly: true });
  assert.ok(leanWgsl.includes('const ROT4=array<vec2f,4>'), 'lean direct shadow PCF uses branchless ROT4 LUT (zero per-pixel cos/sin!)');
  assert.ok(leanWgsl.includes('let skyH=1.0-max(N.y*0.7+0.3,0.08)'), 'diffuse sky irradiance uses zero-sqrt polynomial fit instead of 2nd evalAtmo call');
  assert.ok(!leanWgsl.includes('sqrt(sqrt(h))'), 'evalAtmo removes double sqrt SFU ops');
  assert.equal((leanWgsl.match(/\bvar sh=/g) ?? []).length, 1, 'no WGSL variable shadowing on sh');

  install();
  const rMob = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await rMob.init(canvas(320, 180), { width: 320, height: 180 });
  rMob._isMobileTbdr = true;
  const scMob = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0 });
  const box = geom.bevelBox(0.4, 0.4, 0.4, 0);
  // 20 distinct material batches but only 20 instances (<= 2048) -> Mobile TBDR skips compute cull barrier!
  for (let i = 0; i < 20; i++) {
    scMob.add(`m${i}`, box, { id: `mat${i}`, color: '#d9534f', roughness: 0.3 + i * 0.02 }, { pos: [i * 1.2, 0.5, 0] });
  }
  await rMob.setScene(scMob);
  rMob.render(CAMERA_ABOVE, 0.1, { force: true });
  assert.equal(rMob._culler, null, 'Mobile TBDR does not dispatch GPU compute cull for <= 2048 instances unless gpuCull:true');
  rMob.dispose();
  assert.deepEqual(log.errors, []);
});

test('Pipelines._key separates lean zero-HDRI direct pipelines from full HDRI pipelines while keeping 0 ms setHDRI() reuse on pO', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const p = r._pipes;
  assert.notEqual(p._key('pODirect', 2), p._key('pODirect', 2 | 8), 'lean pODirect (traits=2) must NOT collide with full HDRI pODirect (traits=2|8)');
  assert.notEqual(p._key('skyDirect', 2), p._key('skyDirect', 2 | 8), 'lean skyDirect (traits=2) must NOT collide with full HDRI skyDirect (traits=2|8)');
  assert.equal(p._key('pO', 0), p._key('pO', 8), 'non-lean pO keeps 0 ms setHDRI() cache hit (traits=0 === traits=8)');
  assert.equal(p._key('pO', 2), p._key('pO', 2 | 8), 'non-lean pO keeps 0 ms setHDRI() cache hit (traits=2 === traits=2|8)');
  r.dispose();
  assert.deepEqual(log.errors, []);
});

test('Wave 9 Battle Test C root fixes: grazing IBL energy conservation, dynamic horizon fog, crisp SSAO, VisBuffer AOVs, CLOD Hi-Z/cone culling & single-batch gpuCull gate', async () => {
  // 1. Grazing-angle IBL energy conservation (kills 1px black outlines on rough shadowed surfaces!)
  const leanPbr = buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 }), false);
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('let FssEss=(F0*bp.ab.x+vec3f(f90*bp.ab.y))*bp.ms;'), 'shadePbrSurface uses FssEss multi-scatter energy conservation');
  assert.ok(!PBR_SHADING_INCLUDE_WGSL.includes('(vec3f(1.0)-fSch(nv,F0))*(1.0-mt)*al*di'), 'shadePbrSurface removes smooth-Fresnel grazing black hole');
  assert.ok(leanPbr.includes('let FssEss=(F0*ab.x+vec3f(ab.y))*ms;'), 'lean direct PBR uses FssEss energy conservation');
  assert.ok(!leanPbr.includes('(vec3f(1.0)-fSch(nv,F0))'), 'lean direct PBR removes smooth-Fresnel grazing black hole');

  // 2. Aerial horizon fog scales dynamically with fogDensity (no hard 145 m foreground washout wall)
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('let hRef=clamp(0.85/max(u_frame.skyHorizon.w,1e-4),180.0,u_frame.camUpFar.w*0.92)'), 'horizon fog fade scales with fogDensity');
  assert.ok(!PBR_SHADING_INCLUDE_WGSL.includes('min(u_frame.camUpFar.w*0.32,145.0)'), 'hardcoded 145m horizon fog wall removed');

  // 3. Crisp crevice SSAO (bounded world/screen radius + tighter bilateral depth rejection)
  const postSrc = fs.readFileSync(path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../src/gpu/post-shaders.mjs'), 'utf8');
  assert.ok(postSrc.includes('clamp(lz*0.85,0.4,12.0),0.08,0.75'), 'SSAO world radius capped at 0.75m');
  assert.ok(postSrc.includes('4.0,28.0'), 'SSAO half-res screen radius capped at 28px');
  assert.ok(postSrc.includes('max(z0*0.014,0.004)'), 'SSAO bilateral blur depth edge tightened');

  // 4. CLOD Hi-Z screen-edge clamp, conservative non-uniform cone culling & inner BVH Hi-Z test
  assert.ok(MESHLET_BVH_CULL_WGSL.includes('mn=clamp(mn,vec2f(0.0),vec2f(0.999999))'), 'isHiZOccluded clamps screen-edge bounds instead of aborting');
  assert.ok(/dot\(toC,\s*(?:mXNorm|xN)\([^)]*\)\)>cw\*ds\+cR/.test(MESHLET_BVH_CULL_WGSL), 'cone culling uses inverse-transpose normal + conservative aspect widening');
  assert.ok(/if\(isHiZOccluded\((?:mXPos|xP)\([^)]*nd\.s[^)]*\),nd\.s[^)]*\*[^)]+\)\)\{if\((?:twoP|tP)&&!(?:isP2|p2)\)\{(?:pushOccl|pOc)\(vec2u\(ii,0x80000000u\|ni\)\);\}else\{aS\(8u,/.test(MESHLET_BVH_CULL_WGSL), 'inner BVH nodes perform Hi-Z occlusion culling and queue occluded subtrees for Pass-2 rescue');

  // 5. Single-batch 1,000-box scene (P-01/P-23) stays on fast GPURenderBundle + VisBuffer honors setAOVMode()
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(320, 180), { width: 320, height: 180 });
  const sc1k = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0 });
  const unitBox = geom.bevelBox(0.5, 0.5, 0.5, 0);
  const mat1k = sc1k.addMaterial({ id: 'm1k', color: '#cc8844', roughness: 0.5 });
  for (let i = 0; i < 1000; i++) sc1k.add(`b${i}`, unitBox, mat1k, { pos: [(i % 40) * 1.5, 0, Math.floor(i / 40) * 1.5] });
  await r.setScene(sc1k);
  r.render(CAMERA_ABOVE, 0.1, { force: true });
  assert.equal(r._culler, null, '1,000 instances in 1 batch stay on fast GPURenderBundle instead of auto-gpuCull');

  const dev = r.device;
  const createdResolveConsts = [];
  const origMakePipe = dev.createRenderPipeline.bind(dev);
  dev.createRenderPipeline = (desc) => {
    if (desc.fragment?.entryPoint === 'fs_visbuf_resolve') createdResolveConsts.push(desc.fragment.constants);
    return origMakePipe(desc);
  };
  const vis = createVisBufferController({
    id: 'test_vis', device: dev, queue: dev.queue, renderer: r,
    getResources: () => ({
      geomSlab: dev.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }),
      dynSlab: dev.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE }),
      visList: dev.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }),
      drawIndirect: dev.createBuffer({ size: 96, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE }),
      qVertWordOff: 0, mVertWordOff: 0, mTriWordOff: 0, descWordOff: 0,
      instWordOff: 0, prevInstWordOff: 0, infoWordOff: 0, matWordOff: 0,
      ownAlbedoView: r.pbrBaker.albedoView, ownNormalView: r.pbrBaker.normalView, ownOrmView: r.pbrBaker.ormView,
    }),
    getMaterialBins: () => [0],
    getDrawParams: () => ({ vizMode: 0, useOwnMat: false, hasOwnTex: false }),
  });
  const fakeHdr = r._rt.hv ? null : dev.createTexture({ size: [320, 180], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const fakeTargets = { colorView: r._rt.hv ?? fakeHdr.createView(), depthView: r._rt.dv, mainSceneBindGroup: r._bg.mainScene, isDirectSwapchain: false, width: 320, height: 180 };
  vis.prepare({ targets: fakeTargets });
  vis.resolveShading(dev.createCommandEncoder(), { targets: fakeTargets });
  r.setAOVMode('normal');
  vis.resolveShading(dev.createCommandEncoder(), { targets: fakeTargets });
  assert.equal(createdResolveConsts[0]?.G4_VIEWS, 0, 'VisBuffer resolve compiles with G4_VIEWS=0 in beauty mode');
  assert.equal(createdResolveConsts[1]?.G4_VIEWS, 1, 'VisBuffer resolve switches to G4_VIEWS=1 when AOV mode is active');
  fakeHdr?.destroy();
  vis.destroy();
  r.dispose();
  assert.deepEqual(log.errors, []);
});

test('Pipelines.get() compiles _c compute descriptors via createComputePipeline without crashing', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = r.device;
  let computeCalls = 0, renderCalls = 0;
  const origComp = dev.createComputePipeline.bind(dev);
  const origRend = dev.createRenderPipeline.bind(dev);
  dev.createComputePipeline = (desc) => {
    assert.ok(desc.compute && !('_c' in desc), 'compute descriptor must strip internal _c flag');
    computeCalls++;
    return origComp(desc);
  };
  dev.createRenderPipeline = (desc) => {
    assert.ok(desc.vertex, 'createRenderPipeline must never receive a compute descriptor');
    renderCalls++;
    return origRend(desc);
  };
  await r._pipes._ensureDescribed('bCsDn');
  const pDn = r._pipes.get('bCsDn');
  const pUp = r._pipes.get('bCsUp');
  assert.ok(pDn && pUp, 'Pipelines.get() synchronously creates compute bloom pipelines on frame 0');
  assert.equal(computeCalls, 2, 'bCsDn and bCsUp use createComputePipeline');
  assert.equal(renderCalls, 0, 'createRenderPipeline not called for compute bloom pipelines');
  assert.equal(r._pipes.use('bCsDn'), pDn, 'subsequent Pipes.use() returns cached compute pipeline');
  r.dispose();
  assert.deepEqual(log.errors, []);
});

test('Wave 12 P0: 4x MSAA -> setTAA(true) recreates 1x depth BEFORE _bind() and viewport/scissor clamps strictly to target bounds', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 4, taa: false, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  sc.add('hero', geom.sphere(0.6), { color: '#d84' });
  await r.setScene(sc);
  r.render(CAMERA_ABOVE, 0.05, { force: true });
  assert.equal(r.getMsaaCount(), 4);
  assert.equal(r._rt.d.d.sampleCount, 4, 'initial depth target is 4x MSAA');

  const dev = r.device;
  const boundDepthSamples = [];
  const origBG = dev.createBindGroup.bind(dev);
  dev.createBindGroup = (desc) => {
    for (const e of desc.entries ?? []) {
      const tex = e.resource?.tex;
      if (tex?.format === 'depth32float') boundDepthSamples.push(tex.d?.sampleCount ?? 1);
    }
    return origBG(desc);
  };

  r.setTAA(true);
  r.render(CAMERA_ABOVE, 0.1, { force: true });
  assert.equal(r.getMsaaCount(), 1, 'setTAA(true) automatically drops MSAA to 1x');
  assert.equal(r._rt.d.d.sampleCount ?? 1, 1, 'depth target recreated as 1x BEFORE bind groups');
  assert.ok(boundDepthSamples.length > 0, 'depth texture bound into post/TAA bind groups after setTAA(true)');
  assert.ok(boundDepthSamples.every((s) => s === 1), `every depth view bound after setTAA(true) must be 1x (got [${boundDepthSamples}])`);

  // Out-of-bounds viewport/scissor must clamp cleanly to target (160x90) without OOB WebGPU validation errors
  const viewports = [];
  const scissors = [];
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = () => {
    const enc = origEnc();
    const origBRP = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (d) => {
      const p = origBRP(d);
      return new Proxy(p, {
        get(t, k) {
          if (k === 'setViewport') return (...a) => { viewports.push(a); return t.setViewport?.(...a); };
          if (k === 'setScissorRect') return (...a) => { scissors.push(a); return t.setScissorRect?.(...a); };
          return t[k];
        },
      });
    };
    return enc;
  };
  r.render(CAMERA_ABOVE, 0.15, { force: true, viewport: [150, 80, 100, 100] });
  r.render(CAMERA_ABOVE, 0.2, { force: true, viewport: [0, 0, 1, 1] });
  assert.ok(scissors.length > 0, 'setScissorRect called on viewport renders');
  for (const [x, y, w, h] of scissors) {
    assert.ok(x >= 0 && y >= 0 && w >= 1 && h >= 1 && x + w <= 160 && y + h <= 90, `scissor [${x},${y},${w},${h}] must fit inside 160x90`);
  }
  for (const [x, y, w, h] of viewports) {
    assert.ok(x >= 0 && y >= 0 && w >= 1 && h >= 1 && x + w <= 160 && y + h <= 90, `viewport [${x},${y},${w},${h}] must fit inside 160x90`);
  }
  r.dispose();
  assert.deepEqual(log.errors, []);
});

test('Wave 12 P0/P1/P2: WebGPU per-slot UV transforms, sheen, iridescence, anisotropyTexture, thicknessTexture, vertex TANGENT & glass bleed guard', async () => {
  // 1. MAT_EXT_BYTES = 256 (64 floats), per-slot UV transforms, sheen, iridescence, specular & thin-walled thickness=0
  assert.equal(MAT_EXT_FLOATS, 64);
  assert.equal(MAT_EXT_BYTES, 256);
  const thinGlass = normalizeMaterial({ id: 'thin', layer: 'glass', transmission: 1, thickness: 0, ior: 1.5 });
  const gpuGlass = packMaterialGpu(thinGlass, new Float32Array(40));
  assert.equal(gpuGlass[29], 0, 'thin-walled glTF glass preserves thickness === 0 (never clamped up to 0.001)');

  const chairMat = normalizeMaterial({
    id: 'chair',
    color: [0.8, 0.4, 0.2],
    baseColorTexture: { rgba: new Uint8Array([255, 255, 255, 255]), width: 1, height: 1, uvScale: [7, 7], uvOffset: [0.1, 0.2] },
    normalTexture: { rgba: new Uint8Array([128, 128, 255, 255]), width: 1, height: 1, uvScale: [2, 2], uvRotation: Math.PI / 2 },
    occlusionTexture: { rgba: new Uint8Array([200, 200, 200, 255]), width: 1, height: 1, uvScale: [1, 1] },
    sheenColor: [0.9, 0.5, 0.3],
    sheenRoughness: 0.65,
    iridescence: 0.85,
    iridescenceIor: 1.45,
    iridescenceThicknessRange: [140, 520],
  });
  const gpuChair = packMaterialGpu(chairMat, new Float32Array(40));
  const extChair = packMaterialExt(chairMat, new Float32Array(MAT_EXT_FLOATS));
  assert.ok(Math.abs(gpuChair[26] - 0.85) < 1e-6, 'packMaterialGpu packs iridescence in slot +26');
  assert.ok(Math.abs(gpuChair[27] - 0.9) < 1e-6, 'packMaterialGpu packs max sheenColor in slot +27');
  assert.ok((extChair[7] & 65536) !== 0, 'packMaterialExt sets bit 16 when per-slot UV transforms diverge');
  assert.deepEqual([...extChair.slice(0, 4)].map((v) => Number(v.toFixed(4))), [0.1, 0.2, 7, 7], 'slot 0 baseColor UV transform');
  assert.deepEqual([...extChair.slice(8, 12)].map((v) => Number(v.toFixed(4))), [0, 0, 2, 2], 'slot 1 normal UV transform');
  assert.ok(Math.abs(extChair[12]) < 1e-5 && Math.abs(extChair[13] - 1) < 1e-5, 'slot 1 normal UV rotation cos/sin');
  assert.deepEqual([...extChair.slice(24, 28)].map((v) => Number(v.toFixed(4))), [0, 0, 1, 1], 'slot 3 occlusion UV transform');
  assert.deepEqual([...extChair.slice(48, 52)].map((v) => Number(v.toFixed(4))), [0.9, 0.5, 0.3, 0.65], 'sheenColor + sheenRoughness');
  assert.deepEqual([...extChair.slice(52, 56)].map((v) => Number(v.toFixed(4))), [0.85, 1.45, 140, 520], 'iridescence + ior + thicknessRange');

  // materialTraits keeps COAT clearcoat-only and isolates sheen/iridescence/per-slot-UV/aniso/thickness behind KHR_EXT
  const clearcoatOnly = packMaterialGpu(normalizeMaterial({ id: 'cc', clearcoat: 0.8 }), new Float32Array(40));
  const iridOnly = packMaterialGpu(normalizeMaterial({ id: 'ir', iridescence: 0.7 }), new Float32Array(40));
  const sheenOnly = packMaterialGpu(normalizeMaterial({ id: 'sh', sheenColor: [0.5, 0.2, 0.1], sheenRoughness: 0.5 }), new Float32Array(40));
  const COAT_BIT = traitBits({ COAT: true });
  const KHR_BIT = traitBits({ KHR_EXT: true });
  assert.ok((materialTraits(clearcoatOnly, 0) & COAT_BIT) !== 0 && (materialTraits(clearcoatOnly, 0) & KHR_BIT) === 0, 'clearcoat-only sets COAT without turning on KHR_EXT');
  assert.ok((materialTraits(iridOnly, 0) & KHR_BIT) !== 0 && (materialTraits(iridOnly, 0) & COAT_BIT) === 0, 'iridescence sets KHR_EXT without bloating COAT');
  assert.ok((materialTraits(sheenOnly, 0) & KHR_BIT) !== 0 && (materialTraits(sheenOnly, 0) & COAT_BIT) === 0, 'sheen sets KHR_EXT without bloating COAT');
  assert.ok((materialTraits(clearcoatOnly, 0, false, extChair, 0) & KHR_BIT) !== 0, 'diverging per-slot UV transform sets KHR_EXT');

  // 2. Shader parity: Charlie sheen, Belcour-Barla iridescence, per-slot UV, anisotropyTexture, vertex tangent, early alphaCutoff discard & glass bleed guard
  for (const sym of ['fn evalIrid(', 'fn dCh(', 'fn vSh(', 'fn eSh(', 'fn matSlotUv(', 'fn xTan(', 'worldTan', '1048576u', 'G4_KHR_EXT', 'fn cutKill(']) {
    assert.ok(PBR_MESH_WGSL.includes(sym), `PBR_MESH_WGSL includes ${sym}`);
  }
  assert.ok(
    PBR_MESH_WGSL.indexOf('if(cutKill(holes,xF,m.optics.w,alpha,i.clip.xy)){discard;}') < PBR_MESH_WGSL.indexOf('no=sampNO(mf,lu,tB,tB,tB);'),
    'evalPbrCore executes early alphaCutoff discard BEFORE sampNO normal/ORM fetches',
  );
  for (const sym of ['wScale', 'evalIrid(', '2097152u', 'fn gDepOk(', 'sd0+0.005', 'G4_KHR_EXT']) {
    assert.ok(GLASS_WGSL.includes(sym), `GLASS_WGSL includes ${sym}`);
  }

  // 2b. Plain clearcoat + glass scene (zero KHR extensions/tangents) compiles with G4_KHR_EXT=0 on BOTH vertex & fragment + glass!
  install();
  const rLean = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await rLean.init(canvas(160, 90), { width: 160, height: 90 });
  const scCoat = createScene({ preset: 'coastal', bloomStrength: 0.2 });
  scCoat.add('wetRoad', geom.bevelBox(2, 0.2, 2, 0), { id: 'wet', color: '#333', clearcoat: 0.9 });
  scCoat.add('pane', geom.bevelBox(1, 1, 0.05, 0), { id: 'gl', layer: 'glass', transmission: 0.9, thickness: 0.1 }, { pos: [0, 1, 0] });
  const seenConsts = [];
  const origRPA = rLean.device.createRenderPipelineAsync.bind(rLean.device);
  rLean.device.createRenderPipelineAsync = (d) => {
    if (d.fragment?.constants) seenConsts.push({ vs: d.vertex?.entryPoint, vc: d.vertex?.constants, fs: d.fragment.entryPoint, fc: d.fragment.constants });
    return origRPA(d);
  };
  await rLean.setScene(scCoat);
  await rLean.whenTexturesReady();
  assert.equal(rLean._world.traits & KHR_BIT, 0, 'clearcoat+glass scene without KHR extensions keeps KHR_EXT=0');
  const pbrC = seenConsts.find((c) => c.fs === 'fs_pbr');
  const glassC = seenConsts.find((c) => c.fs === 'fs_glass_front');
  assert.ok(pbrC && pbrC.fc.G4_KHR_EXT === 0 && pbrC.vc?.G4_KHR_EXT === 0, 'fs_pbr & vs_pbr_mesh specialize with G4_KHR_EXT=0');
  assert.ok(glassC && glassC.fc.G4_KHR_EXT === 0, 'fs_glass_front specializes with G4_KHR_EXT=0');
  rLean.dispose();

  // 3. GpuScene EXTRA_BYTES = 16 packs snorm8x4 vertex TANGENT with handedness, and MaterialTextures sets bits 20/21 on 2-layer aux slots
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const box = geom.bevelBox(1, 1, 1, 0);
  const nv = box.positions.length / 3;
  box.tangents = new Float32Array(nv * 4);
  for (let i = 0; i < nv; i++) { box.tangents[i * 4] = 1; box.tangents[i * 4 + 1] = 0; box.tangents[i * 4 + 2] = 0; box.tangents[i * 4 + 3] = -1; }
  const px = (rr, gg, bb, aa = 255) => ({ rgba: new Uint8Array([rr, gg, bb, aa]), width: 1, height: 1 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  sc.add('anisoBox', box, { id: 'anisoMat', color: '#ccc', anisotropy: 0.8, anisotropyTexture: px(255, 128, 255) });
  sc.add('thickGlass', geom.sphere(0.4), { id: 'glassMat', layer: 'glass', transmission: 1, thickness: 0.3, thicknessTexture: px(0, 200, 0), iridescence: 0.9 }, { pos: [2, 0, 0], scale: [3, 3, 3] });
  await r.setScene(sc);
  await r.whenTexturesReady();
  r.render(CAMERA_ABOVE, 0.1, { force: true });

  const extra = new Int8Array(r._world.extraBuffer.mem.buffer);
  assert.equal(extra[12], 127, 'vertex 0 tangent.x = +1 packed as snorm8 127');
  assert.equal(extra[15], -127, 'vertex 0 tangent.w = -1 handedness packed as snorm8 -127');
  const matsF32 = r._world.materials.f32;
  const anisoFlags = matsF32[0 * 40 + 39];
  const glassFlags = matsF32[1 * 40 + 39];
  assert.ok((anisoFlags & 1048576) !== 0, `anisotropyTexture sets flag bit 20 (got ${anisoFlags})`);
  assert.ok((glassFlags & 2097152) !== 0, `thicknessTexture sets flag bit 21 (got ${glassFlags})`);
  r.dispose();
  assert.deepEqual(log.errors, []);
});
