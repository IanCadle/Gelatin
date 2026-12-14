// Comprehensive Phase 1 verification for GPU Renderer, WebGPU 1.0 Material Baker, Field-to-GPU Codegen, Viewer Ergonomics & TDR Recovery.
import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, defineMaterial, geom, mountViewer, packCompactScatter } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { PBR_MAX_TEX_SIZE, TILING_NOISE_WGSL, bakeProceduralMaterialArrays, bakeHoistedMaterial, createExternalMaterialArrays } from '../src/gpu/pbr-baker.mjs';
import { TAA_WGSL, COMPOSITE_AGX_WGSL, DEPTH_RESOLVE_WGSL, buildCustomFieldPbrWgsl } from '../src/gpu/shaders.mjs';
import { PBR_HDR, COMMON_WGSL } from '../src/gpu/pbr-include.mjs';
import { DynamicSkyBaker } from '../src/gpu/sky-baker.mjs';
import { resolveExternalTexSource } from '../src/gpu/texture-source.mjs';
import { mat4 } from '../src/core/index.mjs';

install();
const warnings = [];
console.warn = (...a) => { warnings.push(a.join(' ')); };

const BOX = geom.bevelBox(1, 1, 1, 0.04, 1);
const BALL = geom.sphere(0.7, 10, 8);
const CAMERA = { eye: [0, 2, 10], target: [0, 0, 0] };
const settle = async (r) => { for (let i = 0; i < 3; i++) { r.render(CAMERA, i * 0.016, { force: true }); await r.whenTexturesReady(); await new Promise((d) => setTimeout(d, 10)); } };

// --- 1. First-Frame Boot & Small-Scene Speed ---

test('pbrLayers defaults to [] (lazy stub baker, zero eager bake VRAM) and upgrades on ensureLayers()', async () => {
  const r = new WebGpuCinemaRenderer({ environment: 'studio' });
  const info = await r.init(canvas());
  assert.equal(r.pbrBaker.isStub, true);
  assert.equal(r.pbrBaker.layerCount, 0);
  assert.equal(info.materialLayers, 0);
  assert.equal(info.bakeTimeMs, 0);
  // Zero throwaway empty GpuScene allocated during init().
  assert.equal(r._world, null);

  await r.pbrBaker.ensureLayers(['rock']);
  assert.equal(r.pbrBaker.isStub, false);
  assert.ok(r.pbrBaker.layerCount >= 1);
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('direct-to-swapchain fast path renders with fs_pbr_direct/fs_sky_direct and skips rgba16float HDR + composite', async () => {
  const r = new WebGpuCinemaRenderer({
    environment: { preset: 'studio', bloomStrength: 0, vignette: 0 },
    ssao: false, ssgi: false, ssr: false, taa: false, shadows: false, msaa: 1,
  });
  await r.init(canvas());
  await r.setScene({ objects: [{ id: 'ball', mesh: BALL, material: { color: '#e04040' } }] });
  log.calls.length = 0;
  assert.equal(r.render(CAMERA, 0, { force: true }), true);
  assert.equal(r._rt.h, undefined, 'no rgba16float HDR target allocated on direct path');
  const fsEntries = log.calls.filter((c) => c.pipeline?.d?.fragment?.entryPoint).map((c) => c.pipeline.d.fragment.entryPoint);
  assert.ok(fsEntries.includes('fs_pbr_direct'), `expected fs_pbr_direct, got ${fsEntries}`);
  assert.ok(fsEntries.includes('fs_sky_direct'), `expected fs_sky_direct, got ${fsEntries}`);
  assert.ok(!fsEntries.includes('fs_composite'), 'direct path must skip fs_composite');
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('no automatic 30-frame mapAsync scatter stall on render(); getTelemetry({ exact: true }) runs explicit async readback', async () => {
  const r = new WebGpuCinemaRenderer({ environment: 'studio' });
  await r.init(canvas());
  const records = packCompactScatter(Array.from({ length: 12 }, (_, i) => ({ pos: [i, 0, 0] })));
  await r.setScene({ objects: [{ id: 'a', mesh: BOX }], scatterLayers: [{ id: 'grass', mesh: BOX, count: 12, records }] });
  await settle(r);

  let mapCalls = 0;
  for (const s of r._world.scatter) {
    const orig = s.readback.mapAsync.bind(s.readback);
    s.readback.mapAsync = (...a) => { mapCalls++; return orig(...a); };
  }
  for (let f = 0; f < 65; f++) r.render(CAMERA, f * 0.016, { force: true });
  assert.equal(mapCalls, 0, 'render() must never trigger automatic 30-frame mapAsync scatter readback');

  const tel = await r.getTelemetry({ exact: true });
  assert.equal(mapCalls, 1, 'getTelemetry({ exact: true }) performs explicit scatter readback');
  assert.equal(typeof tel.culledInstances, 'number');
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('O(1) live edits: GPU visibility bitflag toggle, swap-with-last removal, slack append, and in-place setMesh', async () => {
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false });
  await r.init(canvas());
  const s = createScene({});
  for (let i = 0; i < 6; i++) s.add(`b${i}`, BOX, { color: '#4488cc' }, { pos: [i * 2, 0, 0] });
  await r.setScene(s);
  r.render(CAMERA, 0, { force: true });

  const w = r._world;
  let buildCount = 0;
  const origBuild = w.buildLists.bind(w);
  w.buildLists = () => { buildCount++; return origBuild(); };

  // P-20: setVisible toggles GPU visibility bitflag in O(1) without buildLists!
  assert.equal(r.setVisible('b2', false), true);
  r.render(CAMERA, 0.016, { force: true });
  assert.equal(buildCount, 0, 'setVisible(false) must not rebuild draw lists');
  const rec2 = w.records.find('b2');
  assert.equal(w.instances.u32[rec2.slot * 16 + 14] & 1, 0, 'visibility bit 0 cleared');
  assert.equal(r.setVisible('b2', true), true);
  r.render(CAMERA, 0.032, { force: true });
  assert.equal(buildCount, 0, 'setVisible(true) must not rebuild draw lists');
  assert.equal(w.instances.u32[rec2.slot * 16 + 14] & 1, 1, 'visibility bit 0 restored');

  // P-18: slack append adds into spare slot in O(1) without buildLists!
  assert.equal(r.addObject({ id: 'b6', mesh: BOX, material: s.objects[0].material, transform: { pos: [12, 0, 0] } }), true);
  r.render(CAMERA, 0.048, { force: true });
  assert.equal(buildCount, 0, 'addObject within slack must not rebuild draw lists');

  // P-19: swap-with-last removal in O(1) without buildLists!
  assert.equal(r.removeObject('b1'), true);
  r.render(CAMERA, 0.064, { force: true });
  assert.equal(buildCount, 0, 'removeObject swap-with-last must not rebuild draw lists');

  // P-22: in-place queue.writeBuffer setMesh when uniquely-owned mesh vertex/index/morph counts match!
  const uniqueMesh = { ...BOX, positions: Float32Array.from(BOX.positions) };
  assert.equal(r.addObject({ id: 'u0', mesh: uniqueMesh, material: s.objects[0].material, transform: { pos: [14, 0, 0] } }), true);
  r.render(CAMERA, 0.08, { force: true });
  const beforeVertBuf = w.vertexBuffer;
  const recU = w.records.find('u0');
  const beforeBaseVert = recU.mesh.baseVertex;
  const shiftedBox = { ...uniqueMesh, positions: uniqueMesh.positions.map((v, i) => (i % 3 === 1 ? v + 1 : v)) };
  assert.equal(r.setMesh('u0', shiftedBox), true);
  assert.equal(w.vertexBuffer, beforeVertBuf);
  assert.equal(recU.mesh.baseVertex, beforeBaseVert, 'in-place setMesh keeps baseVertex slot');

  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('automatic GPU frustum + Hi-Z culling gates on >= 16 batches or gpuCull:true and keeps firstInstance===0 with dynamic u_batch offsets', async () => {
  // Single-batch small scene stays on fast GPURenderBundle unless gpuCull:true
  const rSmall = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false });
  await rSmall.init(canvas());
  const sSmall = createScene({});
  for (let i = 0; i < 72; i++) sSmall.add(`o${i}`, BOX, { color: '#66aaee' }, { pos: [(i % 12) * 2, Math.floor(i / 12) * 2, 0] });
  await rSmall.setScene(sSmall);
  await settle(rSmall);
  assert.equal(rSmall._culler, null, '1-batch small-mesh scene avoids compute cull barrier overhead');
  rSmall.dispose();

  // Multi-batch scene (>= 16 distinct meshes) automatically activates InstanceCuller with firstInstance===0 + dynamic u_batch offsets (Bug F)
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false });
  await r.init(canvas());
  const s = createScene({});
  for (let i = 0; i < 18; i++) s.add(`b${i}`, geom.bevelBox(0.5 + i * 0.02, 0.5, 0.5, 0.02, 1), { color: '#66aaee' }, { pos: [i * 2, 0, 0] });
  await r.setScene(s);
  await settle(r);
  assert.ok(r._culler, 'InstanceCuller automatically loaded for >= 16 batches');
  assert.equal(r._culler.batches.length, 18);

  // Verify indirect reset buffer ALWAYS writes firstInstance === 0 (baseline WebGPU 1.0 legal without indirect-first-instance!)
  const resetWords = new Uint32Array(r._culler.indirectResetBuf.mem.buffer);
  for (let bi = 0; bi < 18; bi++) assert.equal(resetWords[bi * 5 + 4], 0, `batch ${bi} firstInstance must be 0`);
  const batchOffWords = new Uint32Array(r._culler.batchOffsetBuf.mem.buffer);
  for (let bi = 0; bi < 18; bi++) assert.equal(batchOffWords[bi * 64], bi, `batch ${bi} dynamic u_batch.x === ${bi}`);

  let dispatches = 0;
  const dynOffsets = [];
  const origEnc = r.device.createCommandEncoder.bind(r.device);
  r.device.createCommandEncoder = () => {
    const enc = origEnc();
    const origComp = enc.beginComputePass.bind(enc);
    enc.beginComputePass = (desc) => {
      const p = origComp(desc);
      const origDisp = p.dispatchWorkgroups.bind(p);
      p.dispatchWorkgroups = (...a) => { dispatches++; return origDisp(...a); };
      return p;
    };
    const origRend = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (desc) => {
      const p = origRend(desc);
      const origBg = p.setBindGroup.bind(p);
      p.setBindGroup = (idx, bg, offs) => { if (idx === 1 && offs) dynOffsets.push(offs[0]); return origBg(idx, bg, offs); };
      return p;
    };
    return enc;
  };
  log.calls.length = 0;
  r.render(CAMERA, 0.1, { force: true });
  const indirect = log.calls.filter((c) => c.kind === 'drawIndexedIndirect');
  assert.ok(dispatches >= 1, 'GPU cull compute pass dispatched');
  assert.equal(indirect.length, 18, 'all 18 batches drawn via drawIndexedIndirect');
  assert.deepEqual(dynOffsets.slice(0, 3), [0, 256, 512], 'each batch binds 256-byte-aligned dynamic u_batch offset');
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

// --- 2. Live Shading / TAA / MSAA / Sky / Shadow / Lines / RTE / TBDR Fixes ---

test('TAA fixes: no double-jitter, single ssrT fetch per pixel, and automatic MSAA 4x -> 1x drop', async () => {
  assert.ok(!TAA_WGSL.includes('ndcBest + u_frame.postParams.zw'), 'TAA must not double-jitter ndcBest');
  assert.ok(TAA_WGSL.includes('uBestUnj'), 'TAA computes velocity in unjittered UV space');
  const ssrFetches = (TAA_WGSL.match(/textureSampleLevel\(ssrT/g) ?? []).length;
  assert.equal(ssrFetches, 1, `expected 1 ssrT fetch in TAA_WGSL, got ${ssrFetches}`);

  const r = new WebGpuCinemaRenderer({ environment: 'studio', msaa: 4, taa: false });
  await r.init(canvas());
  assert.equal(r.getMsaaCount(), 4);
  await r.setScene({ objects: [{ id: 'a', mesh: BALL }] });
  await r.setTAA(true);
  assert.equal(r.getMsaaCount(), 1, 'enabling TAA must auto-drop MSAA to 1x');
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('AO applies strictly to indirect/IBL light, MSAA depth resolve uses all samples, and PCF uses VOGEL8 + dot(N,L)>0 guard', () => {
  // AO indirect-only
  assert.ok(PBR_HDR.includes('indShare'), 'shadePbrSurface computes indirect radiance share');
  assert.ok(COMPOSITE_AGX_WGSL.includes('indShare') && COMPOSITE_AGX_WGSL.includes('mix(1.0,aoF,indShare)'), 'composite applies AO strictly to indirect share');
  // MSAA depth resolve all samples min/max
  assert.ok(DEPTH_RESOLVE_WGSL.includes('textureNumSamples(dM)'), 'depth resolve iterates across all MSAA samples');
  assert.ok(DEPTH_RESOLVE_WGSL.includes('fs_resolve_depth_minmax'), 'exports conservative min/max depth resolve');
  // Precomputed VOGEL8 + dot(N,L)>0 early-out before evLocSh inside evPt
  assert.ok(PBR_HDR.includes('const VOGEL8='), 'shadow PCF uses precomputed VOGEL8 disk');
  const evPtBody = PBR_HDR.slice(PBR_HDR.indexOf('fn evPt('));
  const dotGuard = evPtBody.indexOf('dot(N,L)<=0.0');
  const locShCall = evPtBody.indexOf('evLocSh(');
  assert.ok(dotGuard > 0 && locShCall > dotGuard, 'dot(N,L)<=0 early-out precedes evLocSh');
  // No 15-oct fbm2 clouds inside skyMirror
  const skyMirrorStart = COMMON_WGSL.indexOf('fn skyMirror(');
  const skyMirrorEnd = COMMON_WGSL.indexOf('fn applyAerialFog(');
  assert.ok(!COMMON_WGSL.slice(skyMirrorStart, skyMirrorEnd).includes('fbm2'), 'skyMirror must not run cloud fbm2 per glossy pixel');
});

test('DynamicSkyBaker bakes 128^2x6 cubemap + 9-coeff L2 SH + irradiance + 6-mip GGX env', async () => {
  const r = new WebGpuCinemaRenderer({ environment: { preset: 'day', cloudCoverage: 0.6 } });
  await r.init(canvas());
  const baker = new DynamicSkyBaker(r.device, r.getFrameBuffer());
  assert.equal(baker.mipCount, 6);
  assert.equal(baker.cubeTex.width, 128);
  assert.equal(baker.cubeTex.height, 128);
  assert.equal(baker.cubeTex.layers, 6);
  const enc = r.device.createCommandEncoder();
  assert.equal(baker.bakeIfNeeded(enc, r.environment, 0), true);
  assert.equal(baker.bakeIfNeeded(enc, r.environment, 0), false, 'unchanged sky skips redundant rebake');
  r.device.queue.submit([enc.finish()]);
  baker.destroy();
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('RTE Float64 camera-relative transforms keep far_from_origin (100,000 m) precision < 0.01 px', async () => {
  const FAR = 100000;
  const r = new WebGpuCinemaRenderer({ environment: 'studio', ssao: false, ssgi: false, shadows: false });
  await r.init(canvas());
  await r.setScene({ objects: [{ id: 'farBox', mesh: BOX, transform: { pos: [FAR, 0, 0] } }] });
  const rec = r._world.records.find('farBox');
  assert.equal(rec.pos64[0], FAR, 'exact Float64 translation retained on record');
  r.render({ eye: [FAR, 0, 5], target: [FAR, 0, 0] }, 0, { force: true });
  // RTE origin shifted to camera eye [FAR, 0, 0] so uploaded GPU instance translation is 0 in Float32!
  assert.equal(r._world.rteOrigin[0], FAR);
  const gpuTx = r._world.instances.f32[rec.slot * 16 + 3];
  assert.equal(gpuTx, 0, 'instance translation uploaded relative to Float64 RTE origin');

  // Verify projected NDC error of farBox (relative pos [0, 0, -5] from RTE origin [FAR, 0, 5]) is < 0.01 px on 1920x1080!
  const vp = r._steadyViewProj;
  const rx = 0, ry = 0, rz = -5;
  const cx = vp[0] * rx + vp[4] * ry + vp[8] * rz + vp[12];
  const cw = vp[3] * rx + vp[7] * ry + vp[11] * rz + vp[15];
  const pxX = ((cx / cw) * 0.5 + 0.5) * 1920;
  assert.ok(Math.abs(pxX - 960) < 0.01, `expected center 960 +/- 0.01 px, got ${pxX}`);
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('TBDR storeOp: discard is preserved on transient 4x MSAA color even with transparent glass objects', async () => {
  const r = new WebGpuCinemaRenderer({ environment: 'studio', msaa: 4 });
  await r.init(canvas());
  await r.setScene({
    objects: [
      { id: 'solid', mesh: BOX, material: { color: '#ccc' } },
      { id: 'window', mesh: BOX, material: { color: '#eef', transmission: 0.9 }, transform: { pos: [0, 0, 2] } },
    ],
  });
  await settle(r);

  const passes = [];
  const origBegin = r.device.createCommandEncoder.bind(r.device);
  r.device.createCommandEncoder = () => {
    const enc = origBegin();
    const origPass = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (desc) => { passes.push(desc); return origPass(desc); };
    return enc;
  };
  r.render(CAMERA, 0.1, { force: true });
  const msaaColorPasses = passes.filter((p) => p.colorAttachments?.some((a) => a.resolveTarget));
  assert.ok(msaaColorPasses.length >= 1);
  for (const p of msaaColorPasses) {
    for (const a of p.colorAttachments) {
      if (a.resolveTarget) assert.equal(a.storeOp, 'discard', 'transient MSAA color must always use storeOp: discard');
    }
  }
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

// --- 3. WebGPU 1.0-Legal PBR Baker & Policy R1 Compression ---

test('PBR baker supports 2048px, obeys strict WebGPU 1.0 storage-format legality (0 STORAGE_BINDING on rg8unorm), sRGB viewFormats, vMF roughness & hoisted material bake', async () => {
  assert.equal(PBR_MAX_TEX_SIZE, 2048);
  assert.ok(TILING_NOISE_WGSL.includes('fn voronoiP(') && TILING_NOISE_WGSL.includes('edgeD'), 'exports tiling WGSL noise with exact two-pass periodic Quilez Voronoi F2-F1');

  const r = new WebGpuCinemaRenderer({ environment: 'studio' });
  await r.init(canvas());
  const d = r.device;
  const createdTex = [], createdViews = [];
  const origTex = d.createTexture.bind(d);
  d.createTexture = (desc) => {
    const t = origTex(desc);
    createdTex.push(desc);
    const origView = t.createView.bind(t);
    t.createView = (vd) => { createdViews.push({ texFmt: desc.format, desc: vd }); return origView(vd); };
    return t;
  };

  const baker = await bakeProceduralMaterialArrays(d, [], { size: 2048, layers: ['rock', 'wood'] });
  assert.equal(baker.size, 2048);
  // Strict WebGPU 1.0 legality: NEVER create rg8unorm/r8unorm/rg16float/rg16uint with STORAGE_BINDING!
  const illegalFormats = new Set(['rg8unorm', 'r8unorm', 'rg16float', 'rg16uint']);
  for (const td of createdTex) {
    if (illegalFormats.has(td.format)) {
      assert.equal(Boolean(td.usage & GPUTextureUsage.STORAGE_BINDING), false, `illegal STORAGE_BINDING on ${td.format}`);
    }
  }
  const albedoDesc = createdTex.find((td) => td.viewFormats?.includes('rgba8unorm-srgb'));
  assert.ok(albedoDesc, 'albedoArray declares viewFormats: [rgba8unorm-srgb]');
  const srgbView = createdViews.find((v) => v.desc?.format === 'rgba8unorm-srgb');
  assert.ok(srgbView && (srgbView.desc.usage === GPUTextureUsage.TEXTURE_BINDING), 'sRGB sampling view specifies explicit usage: TEXTURE_BINDING');
  const normalDesc = createdTex.find((td) => td.format === 'rg8unorm');
  assert.ok(normalDesc && Boolean(normalDesc.usage & GPUTextureUsage.RENDER_ATTACHMENT), 'normalArray uses rg8unorm RENDER_ATTACHMENT');

  // Hoisted defineMaterial baking with ao/sheen/transmission channels.
  const hoistedMat = defineMaterial(({ pos, vec3, float }) => ({
    color: vec3(0.4, 0.5, 0.6),
    roughness: float(0.45),
    metallic: float(0.1),
    height: pos.x.sin().mul(0.05),
    ao: float(0.9),
    sheen: float(0.3),
    transmission: float(0.0),
  }), { id: 'hoisted_test' });
  const hoisted = await bakeHoistedMaterial(d, hoistedMat, { size: 256 });
  assert.ok(hoisted.customLayerMap.has('hoisted_test'), 'bakeHoistedMaterial registers hoisted custom layer');
  assert.equal(hoisted.size, 256);

  hoisted.destroy();
  baker.destroy();
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

test('Policy R1 feature detection & compressed KTX2 upload falls back cleanly to baseline rgba8 when forceBaseline: true', async () => {
  // Baseline forced: optionalFeatures must be empty even if adapter exposes bc/subgroups/f16.
  const r = new WebGpuCinemaRenderer({ environment: 'studio', forceBaseline: true });
  await r.init(canvas());
  assert.deepEqual(r.capabilities().optionalFeatures, []);

  // Compressed descriptor with baseline RGBA fallback parses cleanly via resolveExternalTexSource.
  const ktxDesc = {
    compressed: true, gpuFormat: 'bc7-rgba-unorm-srgb', width: 4, height: 4,
    mipLevels: [{ width: 4, height: 4, data: new Uint8Array(16) }],
    rgba: new Uint8Array(4 * 4 * 4).fill(180),
  };
  const resolved = resolveExternalTexSource(ktxDesc, {});
  assert.equal(resolved.compressed, true);
  assert.equal(resolved.gpuFormat, 'bc7-rgba-unorm-srgb');
  assert.equal(resolved.rgba.length, 64);

  // External array upload falls back to RGBA8 when device lacks texture-compression-bc.
  const baker = await bakeProceduralMaterialArrays(r.device, [], { size: 128, layers: [] });
  const ext = createExternalMaterialArrays(r.device, baker, [{ baseColor: resolved, baseLayer: 0, size: 1 }], { size: 128, includeBase: false });
  assert.equal(ext.size, 128);
  ext.destroy(); baker.destroy(); r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

// --- 4. Field-to-GPU Analytical AD Height Gradient & LRU Eviction ---

test('buildCustomFieldPbrWgsl uses analytical forward-mode AD height gradient when present and Pipelines evicts LRU custom fields', async () => {
  const mat = defineMaterial(({ pos, vec3, float }) => ({
    color: vec3(0.7, 0.3, 0.2),
    roughness: float(0.35),
    height: pos.x.mul(4).sin().add(pos.z.mul(3).cos()).mul(0.05),
  }), { id: 'ad_bump' });
  assert.equal(mat.fieldGraph.hasAnalyticalHeightGrad, true);
  const wgsl = buildCustomFieldPbrWgsl(mat.fieldGraph.wgsl, 'mesh', {
    hasAnalyticalHeightGrad: mat.fieldGraph.hasAnalyticalHeightGrad,
    heightGradFn: mat.fieldGraph.heightGradFn,
  });
  assert.ok(wgsl.includes(mat.fieldGraph.heightGradFn), 'custom field shader invokes analytical heightGradFn');
  assert.ok(!wgsl.includes('dpdx(fo.height)'), 'analytical AD eliminates 2x2 quad dpdx(fo.height) derivatives');

  // Verify LRU pipeline eviction caps cache size at maxFieldPipelines (min 8).
  const r = new WebGpuCinemaRenderer({ environment: 'studio', maxFieldPipelines: 8 });
  await r.init(canvas());
  await r.setScene({ objects: [{ id: 'a', mesh: BALL }] });
  for (let i = 0; i < 12; i++) {
    const g = defineMaterial(({ vec3, float }) => ({ color: vec3(i * 0.07, 0.5, 0.5), roughness: float(0.4) }), { id: `m${i}` }).fieldGraph;
    r._pipes.field(g, 'mesh', `m${i}`, () => {});
  }
  assert.equal(r._pipes.fields.size, 8, 'custom field pipeline cache evicted LRU entries down to maxFieldPipelines');
  r.dispose();
  assert.equal(memory(devices.at(-1)).bytes, 0);
});

// --- 5. Viewer Ergonomics: AbortSignal, quality:'auto', DRS, Grid, Inside-Solid Warning, Exponential Backoff TDR ---

test('mountViewer AbortSignal: pre-aborted throws AbortError and post-mount abort disposes cleanly', async () => {
  const ac1 = new AbortController();
  ac1.abort('cancelled');
  await assert.rejects(
    () => mountViewer(canvas(), { objects: [{ id: 'a', mesh: BALL }] }, { preferredBackend: 'webgpu', strictBackend: true, continuous: false, signal: ac1.signal }),
    (e) => e.name === 'AbortError',
  );

  const ac2 = new AbortController();
  const v = await mountViewer(canvas(), { objects: [{ id: 'a', mesh: BALL }] }, { preferredBackend: 'webgpu', strictBackend: true, continuous: false, signal: ac2.signal });
  const dev = devices.at(-1);
  ac2.abort();
  assert.equal(v.renderer.disposed, true);
  assert.equal(memory(dev).bytes, 0);
});

test('quality: auto detects mobile TBDR adapters (no 4x MSAA + SSGI), DRS controls work, grid adds reference grid, and inspect() warns when camera is inside solid geometry', async () => {
  // Simulate mobile Mali TBDR adapter via adapter.info
  const origReq = navigator.gpu.requestAdapter;
  navigator.gpu.requestAdapter = async (...a) => {
    const ad = await origReq.apply(navigator.gpu, a);
    return Object.assign(ad, { info: { vendor: 'arm', architecture: 'valhall', device: 'Mali-G715', description: 'ARM Mali-G715' } });
  };
  let v;
  try {
    v = await mountViewer(
      canvas(),
      { objects: [{ id: 'bigBox', mesh: geom.bevelBox(10, 10, 10, 0.04, 1), material: { color: '#888' } }] },
      { preferredBackend: 'webgpu', strictBackend: true, continuous: false, autoFrame: false, grid: { size: 10, step: 2 }, camera: { eye: [0, 0, 0.2], target: [0, 0, -5] } },
    );
  } finally {
    navigator.gpu.requestAdapter = origReq;
  }
  const tel = v.getTelemetry();
  assert.equal(tel.quality, 'mobile', 'Mali TBDR auto-detected as mobile quality');
  assert.equal(tel.msaa, 1, 'mobile TBDR must not force 4x MSAA');
  assert.equal(tel.ssgi, false, 'mobile TBDR must disable SSGI');
  assert.equal(tel.ssao, true, 'mobile TBDR preserves SSAO');
  assert.equal(typeof v.getDrsScale, 'function');
  assert.equal(v.getDrsScale(), 1);
  v.setDrsEnabled(false);

  // Reference grid was added automatically
  const report = v.inspect({ samplePixels: false });
  assert.ok(report.objects.some((o) => o.id === '__gelatin_grid__'), 'opts.grid injects __gelatin_grid__');
  // Camera at [0, 0, 0.2] is inside 10x10x10 opaque solid bigBox -> inspect() emits actionable warning
  assert.ok(report.warnings.some((w) => /inside solid object "bigBox"/.test(w)), `expected inside-solid warning, got: ${report.warnings.join('; ')}`);
  v.dispose();
});

test('exponential backoff TDR recovery invokes onDeviceRestored({ invalidateTextures: true }) and fires onDeviceLostPermanent when retries exhaust', async () => {
  let restoredInfo = null;
  const t0 = performance.now();
  const r = new WebGpuCinemaRenderer({
    environment: 'studio',
    recoveryBackoffMs: [25, 50, 100],
    onDeviceRestored: (info) => { restoredInfo = info; },
  });
  await r.init(canvas());
  await r.setScene({ objects: [{ id: 'a', mesh: BALL }] });
  const dev1 = devices.at(-1);
  dev1.lose({ reason: 'unknown', message: 'tdr test' });
  await Promise.resolve(); await Promise.resolve();
  await r.whenTexturesReady();
  const elapsed = performance.now() - t0;
  assert.ok(elapsed >= 15, `expected backoff delay, got ${elapsed} ms`);
  assert.ok(restoredInfo && restoredInfo.invalidateTextures === true && restoredInfo.lostCount >= 1);
  r.dispose();

  // Permanent loss exhausts retries and triggers onDeviceLostPermanent hook!
  let permanent = false;
  const r2 = new WebGpuCinemaRenderer({
    environment: 'studio',
    recoveryBackoffMs: [5, 5],
    onDeviceLostPermanent: () => { permanent = true; },
  });
  await r2.init(canvas());
  await r2.setScene({ objects: [{ id: 'a', mesh: BALL }] });
  const origReq = navigator.gpu.requestAdapter;
  navigator.gpu.requestAdapter = async () => null;
  try {
    devices.at(-1).lose({ reason: 'unknown', message: 'permanent loss' });
    await new Promise((res) => setTimeout(res, 80));
  } finally {
    navigator.gpu.requestAdapter = origReq;
  }
  assert.equal(permanent, true, 'onDeviceLostPermanent fires after backoff retries exhaust');
  r2.dispose();
});
