// Wave 1 Lane 1A behavioral test suite (real Fake-GPU, CPU-oracle & live Rust Naga 31.0.1 — ZERO WGSL string-grep tests).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { install, canvas, devices, log, makeDevice } from './helpers/fake-gpu.mjs';
import { geom, createScene, defineMaterial, mat4 } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { Pipelines, createRetryableLoader, shaderProblem } from '../src/gpu/pipelines.mjs';
import { InstanceCuller, computeHzbDims, buildHzbPyramidCpu, testSphereHzbCpu } from '../src/gpu/cull-instances.mjs';
import { BoundedPathTracer, PT_UNIFORM_STRIDE, PT_PROBE_UNIFORM_STRIDE } from '../src/gpu/pathtrace.mjs';
import { RibbonLineDrawer } from '../src/gpu/ribbon-lines.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { DdgiProbeGrid } from '../src/gpu/gi-probes.mjs';
import { buildSphericalFibRotation3x3 } from '../src/gpu/ddgi-cascade.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';
import { G4DG_MAGIC, G4PK_HEADER_BYTES, packG4PackToc, parseG4PackToc } from '../src/meshlet/dag-streamer.mjs';

const CAMERA = { eye: [0, 2, 10], target: [0, 0, 0], fovY: Math.PI / 4, near: 0.1, far: 200 };
const SPHERE_MESH = geom.sphere(0.8, 24, 16);
const BOX_MESH = geom.bevelBox(1, 1, 1);

function findNagaFuzzer() {
  const exe = process.platform === 'win32' ? 'naga-fuzzer.exe' : 'naga-fuzzer';
  const candidates = [
    process.env.NAGA_FUZZER_BIN,
    fileURLToPath(new URL(`../crates/naga-fuzzer/target/release/${exe}`, import.meta.url)),
  ].filter(Boolean);
  for (const p of candidates) if (fs.existsSync(p)) return p;
  return null;
}

// ----------------------------------------------------------------------------
// 1. Live-state TDR recovery (Astra #1, P0-4, 44.02)
// ----------------------------------------------------------------------------
test('TDR recovery replays exact live runtime state (never re-enabling disabled startup features) and preserves VisBuffer 16 texture slots', async () => {
  install();
  log.errors.length = 0;

  const asset = buildMeshletHierarchy(SPHERE_MESH, { maxLodLevels: 3 });
  const r = new WebGpuCinemaRenderer({
    msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false,
    shadows: 'vsm', gi: 'ddgi', contactShadows: false,
    recoveryBackoffMs: [0, 10],
  });
  try {
    await r.init(canvas(160, 90));
    await r.setScene(createScene({ preset: 'coastal', bloomStrength: 0 }));
    await r.whenTexturesReady();

    // Runtime mutations: disable VSM (even though startup enabled it!), enable RVT, PlanetAtmo, OceanIfft, custom tone/exposure/AOV/shadowBounds.
    await r.setVsm(false);
    await r.setRvt(true);
    await r.setPlanetAtmosphere(true);
    await r.setOceanIfft(true);
    r.setToneMapping('pbr-neutral');
    r.setEnvironment({ exposure: 2.25, shadowAutoUpdate: false, shadowBounds: { center: [0, 0, 0], radius: 40 } });
    r.setAOVMode('normal');
    r.registerShadowBounds('custom_bounds', () => ({ center: [0, 0, 0], radius: 25 }));

    const rt = attachMeshletRuntime(r, asset, { id: 'hero', instances: [{ pos: [0, 0, 0] }], visBuffer: true });
    try {
      await rt.whenTexturesReady();
      const snapshot = () => ({
        render: r.render(CAMERA, 0.1, { force: true }),
        world: Boolean(r._worldPasses),
        ddgi: Boolean(r._worldPasses?.ddgiActive),
        vsm: Boolean(r._worldPasses?.vsmActive),
        rvt: Boolean(r._worldPasses?.rvtActive),
        planetAtmo: Boolean(r._worldPasses?.planetAtmoActive),
        oceanIfft: Boolean(r._oceanIfft),
        tone: r._toneName,
        exposure: r._settings.environment.exposure,
        aov: r._settings.aov,
        shadowAutoUpdate: r._settings.environment.shadowAutoUpdate,
        hasCustomShadowBounds: r._shadowBounds.has('custom_bounds'),
        providers: r._visProviders.size,
        sampledTextureSlots: rt.visBufferProvider?.maxSampledTexturesPerStage,
      });

      const before = snapshot();
      assert.equal(before.render, true);
      assert.equal(before.ddgi, true);
      assert.equal(before.vsm, false);
      assert.equal(before.rvt, true);
      assert.equal(before.planetAtmo, true);
      assert.equal(before.oceanIfft, true);
      assert.equal(before.tone, 'pbr-neutral');
      assert.equal(before.exposure, 2.25);
      assert.equal(before.providers, 1);
      assert.equal(before.sampledTextureSlots, 16);

      const oldDev = r.device;
      const oldProvider = rt.visBufferProvider;
      oldDev.lose({ reason: 'unknown', message: 'simulated TDR loss' });
      await new Promise((res) => setTimeout(res, 5));
      await r._recovery;
      await rt.whenTexturesReady();

      assert.notEqual(r.device, oldDev, 'recovery must acquire a fresh GPUDevice');
      assert.equal(r.initialized, true);
      assert.notEqual(rt.visBufferProvider, oldProvider, 'VisBuffer provider must be recreated on new device');

      const after = snapshot();
      assert.deepEqual(after, before, 'post-recovery live runtime state must match pre-loss live state 1:1');
      assert.equal(after.vsm, false, 'startup VSM turned off before loss must NEVER be re-enabled');
      assert.equal(after.sampledTextureSlots, 16, 'VisBuffer sampled texture budget must remain 16 with DDGI');

      // Reverse case: turn DDGI OFF at runtime, trigger a second device loss -> DDGI must stay OFF (14 slots)!
      await r.setGI('off');
      assert.equal(r._worldPasses?.ddgiActive, false);
      assert.equal(rt.visBufferProvider?.maxSampledTexturesPerStage, 14);
      const dev2 = r.device;
      dev2.lose({ reason: 'unknown', message: 'simulated 2nd TDR loss' });
      await new Promise((res) => setTimeout(res, 5));
      await r._recovery;
      await rt.whenTexturesReady();
      assert.equal(Boolean(r._worldPasses?.ddgiActive), false, 'DDGI turned off at runtime must stay off after TDR');
      assert.equal(rt.visBufferProvider?.maxSampledTexturesPerStage, 14);
    } finally {
      rt.dispose();
    }
  } finally {
    r.dispose();
  }
  assert.deepEqual(log.errors, []);
});

// ----------------------------------------------------------------------------
// 2. forceBaseline limits (42.01), uncapturederror (51.04), warnings (51.05), retryable loaders (32.09)
// ----------------------------------------------------------------------------
test('forceBaseline passes empty requestDevice desc; uncapturederror & shaderProblem report structured warnings; retryable loaders recover', async () => {
  const requestedDescs = [];
  const listenersByDev = new WeakMap();
  const makeEventedDevice = () => {
    const dev = makeDevice();
    const map = new Map();
    listenersByDev.set(dev, map);
    dev.addEventListener = (type, fn) => {
      if (!map.has(type)) map.set(type, new Set());
      map.get(type).add(fn);
    };
    dev.removeEventListener = (type, fn) => {
      map.get(type)?.delete(fn);
    };
    dev.dispatchEvent = (ev) => {
      for (const fn of [...(map.get(ev.type) ?? [])]) fn(ev);
    };
    return dev;
  };
  const mockAdapter = {
    limits: {
      maxTextureArrayLayers: 2048,
      maxStorageBufferBindingSize: 1073741824,
      maxBufferSize: 2147483648,
    },
    features: new Set(['primitive-index', 'subgroups', 'shader-f16', 'texture-compression-bc']),
    info: { vendor: 'nvidia', architecture: 'ampere' },
    async requestDevice(desc = {}) {
      requestedDescs.push(desc);
      const dev = makeEventedDevice();
      if (desc.requiredFeatures) for (const f of desc.requiredFeatures) dev.features.add(f);
      devices.push(dev);
      return dev;
    },
  };
  Object.defineProperty(globalThis, 'navigator', {
    value: { gpu: { getPreferredCanvasFormat: () => 'bgra8unorm', requestAdapter: async () => mockAdapter }, userAgent: 'node' },
    configurable: true,
  });

  // (a) forceBaseline: true must NOT request elevated limits or optional features
  const warnings = [];
  const rBase = new WebGpuCinemaRenderer({ forceBaseline: true, onWarning: (w) => warnings.push(w) });
  await rBase.init(canvas(128, 128));
  assert.deepEqual(requestedDescs[0], {}, 'forceBaseline:true must call requestDevice({}) with zero raised limits/features');
  assert.equal(rBase.capabilities().forceBaseline, true);
  assert.deepEqual(rBase.capabilities().optionalFeatures, []);

  // (b) uncapturederror forwards to onWarning + telemetry counter, and detaches on dispose
  const devBase = rBase.device;
  devBase.dispatchEvent({ type: 'uncapturederror', error: { message: 'Validation failure: mock binding' } });
  assert.equal(rBase.getTelemetry().uncapturedErrors, 1);
  assert.equal(warnings.length, 1);
  assert.equal(warnings[0].code, 'webgpu-uncaptured-error');
  assert.match(warnings[0].message, /Validation failure: mock binding/);
  rBase.dispose();
  devBase.dispatchEvent({ type: 'uncapturederror', error: { message: 'after dispose' } });
  assert.equal(warnings.length, 1, 'uncapturederror listener must detach on dispose');

  // (c) forceBaseline: false requests clamped limits & Policy R1 features
  const rFull = new WebGpuCinemaRenderer({ forceBaseline: false });
  await rFull.init(canvas(128, 128));
  assert.equal(requestedDescs[1].requiredLimits?.maxBufferSize, 2147483648);
  assert.equal(requestedDescs[1].requiredLimits?.maxTextureArrayLayers, 2048);
  assert.ok(requestedDescs[1].requiredFeatures?.includes('primitive-index'));
  assert.equal(rFull.capabilities().forceBaseline, false);
  rFull.dispose();

  // (d) shaderProblem reports getCompilationInfo() failure via onWarning instead of silent swallow (51.05)
  const spWarnings = [];
  const prob = await shaderProblem(
    { popErrorScope: async () => null },
    { getCompilationInfo: () => Promise.reject(new Error('driver lost during info')) },
    (w) => spWarnings.push(w),
  );
  assert.equal(prob, null);
  assert.equal(spWarnings.length, 1);
  assert.equal(spWarnings[0].code, 'shader-compilation-info-failed');

  // (e) createRetryableLoader clears rejected promise and caches on subsequent success (32.09)
  let calls = 0;
  const loader = createRetryableLoader(async () => {
    calls++;
    if (calls === 1) throw new Error('transient network failure');
    return { ok: true, calls };
  });
  await assert.rejects(() => loader(), /transient network failure/);
  const res1 = await loader();
  const res2 = await loader();
  assert.equal(res1.ok, true);
  assert.equal(res1, res2, 'resolved module must be cached after recovery');
  assert.equal(calls, 2, 'loader must invoke loadFn exactly once more after retry');
});

// ----------------------------------------------------------------------------
// 3. Conservative Reversed-Z HZB Mip Pyramid Oracle + InstanceCuller Two-Pass Order
// ----------------------------------------------------------------------------
test('InstanceCuller HZB pyramid conservatively detects 1px sky gaps, selects exact AABB mip, and executes two-pass Pass-2 rescue', () => {
  const srcW = 64, srcH = 64;
  const dims = computeHzbDims(srcW, srcH);
  assert.deepEqual(dims, { w: 32, h: 32, mips: 6 });

  const view = mat4.lookAt([0, 0, 10], [0, 0, 0], [0, 1, 0], new Float32Array(16));
  const proj = mat4.perspectiveReversedZ(Math.PI / 4, 1.0, 0.1, 200, new Float32Array(16));
  const vp = mat4.multiply(proj, view, new Float32Array(16));

  // Sphere centered at (0, 0, 0), radius 1.5 -> spans roughly ~20x20 pixels at center of 64x64 viewport.
  // Fill depth with solid near occluder (0.85) EXCEPT one single 1x1 pixel sky gap (0.0) off-center inside the sphere AABB!
  const depthWithGap = new Float32Array(srcW * srcH).fill(0.85);
  depthWithGap[29 * srcW + 35] = 0.0; // off-center/off-corner 1px sky gap (5 mip-0 taps miss this!)
  const hzbGap = buildHzbPyramidCpu(depthWithGap, srcW, srcH);
  const resGap = testSphereHzbCpu(hzbGap, vp, 0.1, [0, 0, 0], 1.5);
  assert.equal(resGap.occluded, false, 'conservative min-depth HZB must NOT falsely cull when a 1px sky gap lies inside sphere AABB');
  assert.equal(resGap.occMin, 0.0, 'min-depth reduction must propagate the 1px sky gap up to the selected mip');
  assert.ok(resGap.mip >= 2, `projected sphere AABB must sample a coarse HZB mip (got mip=${resGap.mip})`);

  // Seal the 1px gap -> sphere is now strictly behind solid occluder (nearZ < 0.85) -> Pass-1 occludes!
  const depthSolid = new Float32Array(srcW * srcH).fill(0.85);
  const hzbSolid = buildHzbPyramidCpu(depthSolid, srcW, srcH);
  const resPass1 = testSphereHzbCpu(hzbSolid, vp, 0.1, [0, 0, 0], 1.5);
  assert.equal(resPass1.occluded, true, 'solid near occluder must occlude sphere behind it in Pass 1');
  assert.ok(resPass1.nearZ < resPass1.occMin);

  // Frame 2 disocclusion: occluder moved away so Pass-1 rasterized depth is open sky (0.0) -> Pass 2 rescues!
  const depthPass1Moved = new Float32Array(srcW * srcH).fill(0.0);
  const hzbPass2 = buildHzbPyramidCpu(depthPass1Moved, srcW, srcH);
  const resPass2 = testSphereHzbCpu(hzbPass2, vp, 0.1, [0, 0, 0], 1.5);
  assert.equal(resPass2.occluded, false, 'Pass-2 rebuilt HZB must rescue disoccluded sphere');

  // Fake-GPU command-order trace on InstanceCuller: HZB pyramid -> Pass-1 cull -> Pass-2 HZB rebuild -> Pass-2 rescue
  install();
  const dev = makeDevice();
  const culler = new InstanceCuller(dev, {
    mainScene: dev.createBindGroupLayout({ entries: [] }),
  }, 'bgra8unorm', 1);

  const instBuf = dev.createBuffer({ size: 256 * 128, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  culler.syncBatches([
    { pipe: 'pO', mesh: { count: 36, firstIndex: 0, baseVertex: 0, bounds: { center: [0, 0, 0], radius: 1.5 } }, first: 0, n: 4, sk: false, uniforms: null, back: null },
  ], instBuf);

  const events = [];
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = () => {
    const enc = origEnc();
    const origCp = enc.beginComputePass.bind(enc);
    enc.beginComputePass = (d) => {
      const p = origCp(d);
      let cur = null;
      const origSet = p.setPipeline.bind(p);
      p.setPipeline = (pl) => { cur = pl?.d?.compute?.entryPoint ?? 'unknown'; return origSet(pl); };
      const origDisp = p.dispatchWorkgroups.bind(p);
      p.dispatchWorkgroups = (...a) => { events.push(`cp:${cur}`); return origDisp(...a); };
      const origDispInd = p.dispatchWorkgroupsIndirect.bind(p);
      p.dispatchWorkgroupsIndirect = (...a) => { events.push(`cpInd:${cur}`); return origDispInd(...a); };
      return p;
    };
    return enc;
  };

  const depthTex1 = dev.createTexture({ size: [64, 64, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  const depthTex2 = dev.createTexture({ size: [64, 64, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  const prevVp = Float32Array.from(vp);
  prevVp[12] = 1.25; // distinct sentinel for prevViewProj
  const curVp = Float32Array.from(vp);
  curVp[12] = -3.5; // distinct sentinel for curViewProj
  const frustum = new Float32Array(24);

  const enc = dev.createCommandEncoder();
  culler.dispatch(enc, frustum, prevVp, depthTex1.createView(), true, 64, 64, Math.PI / 4, 0.1);
  assert.equal(culler.hasPass2Pending, true, 'Pass 1 with Hi-Z enabled must arm Pass-2 rescue');
  events.push('rp:pass1_draw');
  culler.dispatchPass2(enc, curVp, depthTex2.createView(), 64, 64, 0.1);
  dev.queue.submit([enc.finish()]);

  const idxHz1 = events.indexOf('cp:cs_cull_hiz_depth');
  const idxCh1 = events.indexOf('cp:cs_cull_hiz_chain');
  const idxP1 = events.indexOf('cp:cs_cull_instances');
  const idxPrep2 = events.indexOf('cp:cs_prep_inst_pass2');
  const idxDraw1 = events.indexOf('rp:pass1_draw');
  const idxHz2 = events.indexOf('cp:cs_cull_hiz_depth', idxDraw1);
  const idxCh2 = events.indexOf('cp:cs_cull_hiz_chain', idxDraw1);
  const idxP2 = events.indexOf('cpInd:cs_cull_instances_pass2', idxDraw1);

  assert.ok(idxHz1 >= 0 && idxCh1 > idxHz1 && idxP1 > idxCh1 && idxPrep2 > idxP1,
    `Pass-1 HZB pyramid -> Pass-1 cull -> Pass-2 indirect prep must precede Pass-1 draw (${events.join(' -> ')})`);
  assert.ok(idxDraw1 > idxPrep2 && idxHz2 > idxDraw1 && idxCh2 > idxHz2 && idxP2 > idxCh2,
    `Pass-2 HZB pyramid rebuild & rescue must run strictly AFTER Pass-1 draw (${events.join(' -> ')})`);

  // Verify uniformBuf (Pass 1 prevVp) was NOT clobbered by dispatchPass2 (curVp in uniformBufPass2)
  const u1 = new Float32Array(culler.uniformBuf.mem.buffer);
  const u2 = new Float32Array(culler.uniformBufPass2.mem.buffer);
  assert.equal(u1[24 + 12], 1.25, 'Pass-1 uniformBuf must keep prevViewProj intact');
  assert.equal(u2[24 + 12], -3.5, 'Pass-2 uniformBufPass2 must hold curViewProj in its own buffer');

  culler.destroy();
  instBuf.destroy();
  depthTex1.destroy();
  depthTex2.destroy();
});

// ----------------------------------------------------------------------------
// 4. Meshlet True Two-Pass Hi-Z Ordering (VisBuffer & Forward-1x) + Overflow Stat (11.09)
// ----------------------------------------------------------------------------
test('attachMeshletRuntime executes true two-pass Hi-Z AFTER Pass-1 depth rasterization on both VisBuffer and Forward-1x, and reports traversalOverflowCount', async () => {
  const asset = buildMeshletHierarchy(geom.sphere(1.2, 32, 24), { maxTrisPerMeshlet: 64, maxLodLevels: 3 });

  for (const visBuffer of [true, false]) {
    install();
    log.errors.length = 0;
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: false });
    await r.init(canvas(320, 180));
    await r.setScene(createScene({ preset: 'coastal', bloomStrength: 0, cloudCoverage: 0, fogDensity: 0 }));
    await r.whenTexturesReady();

    const rt = attachMeshletRuntime(r, asset, {
      id: visBuffer ? 'vis_two_pass' : 'fwd_two_pass',
      instances: Array.from({ length: 12 }, (_, i) => ({ pos: [i * 2.5 - 12, 0, 0] })),
      occlusionCulling: true,
      castShadow: false,
      visBuffer,
      enableStats: true,
    });
    await rt.whenTexturesReady();
    assert.equal(rt.getState().visBufferActive, visBuffer);

    const trace = [];
    const indBufs = [];
    const origEnc = r.device.createCommandEncoder.bind(r.device);
    r.device.createCommandEncoder = () => {
      const enc = origEnc();
      const origCp = enc.beginComputePass.bind(enc);
      enc.beginComputePass = (d) => {
        const p = origCp(d);
        let cur = null;
        const origSet = p.setPipeline.bind(p);
        p.setPipeline = (pl) => { cur = pl?.d?.compute?.entryPoint ?? 'cp'; return origSet(pl); };
        const origDisp = p.dispatchWorkgroups.bind(p);
        p.dispatchWorkgroups = (...a) => { trace.push(`cp:${cur}`); return origDisp(...a); };
        const origDispInd = p.dispatchWorkgroupsIndirect.bind(p);
        p.dispatchWorkgroupsIndirect = (buf, off) => {
          trace.push(`cpInd:${cur}`);
          indBufs.push({ entry: cur, usage: buf.usage, off });
          return origDispInd(buf, off);
        };
        return p;
      };
      const origRp = enc.beginRenderPass.bind(enc);
      enc.beginRenderPass = (d) => {
        const p = origRp(d);
        let cur = null;
        const origSet = p.setPipeline.bind(p);
        p.setPipeline = (pl) => { cur = pl?.d?.vertex?.entryPoint ?? 'rp'; return origSet(pl); };
        const origDrawInd = p.drawIndirect.bind(p);
        p.drawIndirect = (buf, off) => { trace.push(`drawInd:${cur}@${off}`); return origDrawInd(buf, off); };
        return p;
      };
      return enc;
    };

    // Frame 1 establishes valid depth; Frame 2 executes full two-pass Hi-Z!
    r.render(CAMERA, 0.0, { force: true });
    trace.length = 0;
    indBufs.length = 0;
    r.render({ eye: [0.1, 2, 10], target: [0, 0, 0], fovY: Math.PI / 4, near: 0.1, far: 200 }, 0.016, { force: true });

    const p1Hz = trace.indexOf('cp:cs_hiz_wg_depth');
    const p1Cull = trace.indexOf('cp:cs_bvh_traverse_pass1');
    const rasterEntry = visBuffer ? 'vs_visbuf_raster' : 'vs_meshlet';
    const p1Draw = trace.indexOf(`drawInd:${rasterEntry}@0`);
    const p2Hz = trace.indexOf('cp:cs_hiz_wg_depth', p1Draw + 1);
    const p2Cull = trace.indexOf('cpInd:cs_hiz_retest_pass2', p2Hz + 1);
    const p2Draw = trace.indexOf(`drawInd:${rasterEntry}@16`, p2Cull + 1);

    assert.ok(p1Hz >= 0 && p1Cull > p1Hz, `[vis=${visBuffer}] Pass-1 HZB must precede Pass-1 BVH cull (${trace.join(' -> ')})`);
    assert.ok(p1Draw > p1Cull, `[vis=${visBuffer}] Pass-1 rasterization (@0) must follow Pass-1 cull (${trace.join(' -> ')})`);
    assert.ok(p2Hz > p1Draw, `[vis=${visBuffer}] Pass-2 HZB rebuild must run AFTER Pass-1 rasterization (${trace.join(' -> ')})`);
    assert.ok(p2Cull > p2Hz, `[vis=${visBuffer}] Pass-2 Hi-Z retest must run AFTER Pass-2 HZB rebuild (${trace.join(' -> ')})`);
    assert.ok(p2Draw > p2Cull, `[vis=${visBuffer}] Pass-2 rescue draw (@16) must run AFTER Pass-2 retest (${trace.join(' -> ')})`);

    const retestInd = indBufs.find((x) => x.entry === 'cs_hiz_retest_pass2');
    assert.ok(retestInd && (retestInd.usage & GPUBufferUsage.STORAGE) === 0,
      'Pass-2 indirect dispatch buffer must be dedicated non-STORAGE buffer');

    // Verify traversalOverflowCount (11.09) reads word 23 (da.st[11]) cleanly through readStats()
    const origCopy = r.device.createCommandEncoder.bind(r.device);
    r.device.createCommandEncoder = () => {
      const enc = origCopy();
      const origC2B = enc.copyBufferToBuffer.bind(enc);
      enc.copyBufferToBuffer = (src, so, dst, dOff, len) => {
        if (len === 96 && (dst.usage & GPUBufferUsage.MAP_READ)) {
          new Uint32Array(src.mem.buffer)[23] = 7; // da.st[11] = traversalOverflowCount
        }
        return origC2B(src, so, dst, dOff, len);
      };
      return enc;
    };
    const stats = await rt.readStats();
    assert.equal(stats.traversalOverflowCount, 7, 'readStats() must expose atomic traversalOverflowCount from da.st[11]');

    rt.dispose();
    r.dispose();
    assert.deepEqual(log.errors, []);
  }
});

// ----------------------------------------------------------------------------
// 5. BoundedPathTracer multi-slice & multi-probe dynamic uniform offset isolation (28.09)
// ----------------------------------------------------------------------------
test('BoundedPathTracer isolates multiple renderSlice() and bakeProbes() calls in a single shared encoder via dynamic uniform offsets', () => {
  install();
  log.errors.length = 0;
  const dev = makeDevice();
  const pt = new BoundedPathTracer(dev, { width: 128, height: 64, tileSize: 32, tilesPerFrame: 1 });
  const mkBuf = () => dev.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE });
  pt.packedScene = {
    instanceCount: 1,
    gpu: {
      vertexBuffer: mkBuf(), indexBuffer: mkBuf(), materialBuffer: mkBuf(),
      blasNodesBuffer: mkBuf(), blasTriIndicesBuffer: mkBuf(),
      tlasNodesBuffer: mkBuf(), instancesBuffer: mkBuf(),
    },
  };

  const boundOffsets = [];
  const enc = dev.createCommandEncoder();
  const origCp = enc.beginComputePass.bind(enc);
  enc.beginComputePass = (d) => {
    const p = origCp(d);
    const origSetBg = p.setBindGroup.bind(p);
    p.setBindGroup = (idx, bg, dynOff) => {
      if (dynOff?.length) boundOffsets.push({ idx, off: dynOff[0] });
      return origSetBg(idx, bg, dynOff);
    };
    return p;
  };

  // Encode 3 progressive slices into ONE shared encoder
  const s0 = pt.renderSlice(enc, CAMERA);
  const s1 = pt.renderSlice(enc, CAMERA);
  const s2 = pt.renderSlice(enc, CAMERA);

  assert.deepEqual([s0.uniformOffset, s1.uniformOffset, s2.uniformOffset], [0, PT_UNIFORM_STRIDE, PT_UNIFORM_STRIDE * 2]);
  const u32 = new Uint32Array(pt.uniformBuf.mem.buffer);
  assert.equal(u32[(0 >> 2) + 18], s0.rect.x, 'slice 0 tile.x must survive after slice 2 writes');
  assert.equal(u32[(PT_UNIFORM_STRIDE >> 2) + 18], s1.rect.x, 'slice 1 tile.x must survive after slice 2 writes');
  assert.equal(u32[((PT_UNIFORM_STRIDE * 2) >> 2) + 18], s2.rect.x, 'slice 2 tile.x written to slot 2');
  assert.notEqual(s0.rect.x, s1.rect.x);
  assert.notEqual(s1.rect.x, s2.rect.x);

  // Encode 2 bakeProbes dispatches into the SAME shared encoder
  const grid = new DdgiProbeGrid(null, { counts: [4, 2, 4], min: [0, 0, 0], max: [6, 2, 6] });
  const outRayBuf = dev.createBuffer({ size: 64 * 32 * 16, usage: GPUBufferUsage.STORAGE });
  const p0 = pt.bakeProbes(enc, grid, outRayBuf, { probeIndices: [2, 5], rayRotation: buildSphericalFibRotation3x3(1), raysPerProbe: 16 });
  const p1 = pt.bakeProbes(enc, grid, outRayBuf, { probeIndices: [9, 14], rayRotation: buildSphericalFibRotation3x3(2), raysPerProbe: 16 });
  dev.queue.submit([enc.finish()]);

  assert.deepEqual([p0.probeUniformOffset, p1.probeUniformOffset], [0, PT_PROBE_UNIFORM_STRIDE]);
  assert.deepEqual([p0.uniformOffset, p1.uniformOffset], [PT_UNIFORM_STRIDE * 3, PT_UNIFORM_STRIDE * 4]);
  const pu32 = new Uint32Array(pt.probeUniformBuf.mem.buffer);
  assert.equal(pu32[(0 >> 2) + 32], 2, 'probe batch 0 scheduled index 0 must not be overwritten by batch 1');
  assert.equal(pu32[(0 >> 2) + 33], 5, 'probe batch 0 scheduled index 1 must not be overwritten by batch 1');
  assert.equal(pu32[(PT_PROBE_UNIFORM_STRIDE >> 2) + 32], 9, 'probe batch 1 scheduled index 0 at slot 1');
  assert.equal(pu32[(PT_PROBE_UNIFORM_STRIDE >> 2) + 33], 14, 'probe batch 1 scheduled index 1 at slot 1');

  assert.deepEqual(
    boundOffsets.map((b) => b.off),
    [0, PT_UNIFORM_STRIDE, PT_UNIFORM_STRIDE * 2, PT_UNIFORM_STRIDE * 3, 0, PT_UNIFORM_STRIDE * 4, PT_PROBE_UNIFORM_STRIDE],
    'setBindGroup dynamic offsets must match each slice & probe slot in order',
  );

  outRayBuf.destroy();
  pt.destroy();
  assert.deepEqual(log.errors, []);
});

// ----------------------------------------------------------------------------
// 6. renderToTexture (runRtt / _aside) state isolation (46.02)
// ----------------------------------------------------------------------------
test('renderToTexture isolates _frame (Halton TAA jitter), _time, sun shadows, main compute passes, and main depth buffer', async () => {
  install();
  log.errors.length = 0;

  // (a) Direct-path RTT (drawToRtt using dedicated _rttDepth): preserves main _hasDepth, _frame, _time, sun shadows!
  const rDirect = new WebGpuCinemaRenderer({ msaa: 1, taa: false, shadows: true, ssao: false, ssgi: false });
  await rDirect.init(canvas(160, 90));
  const scD = createScene({ preset: 'coastal', bloomStrength: 0 });
  scD.add('box', BOX_MESH, { id: 'm', color: '#8899aa' });
  await rDirect.setScene(scD);
  await rDirect.whenTexturesReady();
  rDirect.requestDepthResolve(true);

  let mainComputeCalls = 0, rttOptInCalls = 0;
  const rttDepthChecks = [];
  rDirect.addComputePass({
    id: 'main-only', stage: 'preOpaque', wgsl: '@compute @workgroup_size(1) fn cs_main() {}', entryPoint: 'cs_main',
    dispatch() { mainComputeCalls++; },
  });
  rDirect.addComputePass({
    id: 'rtt-opt-in', stage: 'preOpaque', runInRtt: true, wgsl: '@compute @workgroup_size(1) fn cs_main() {}', entryPoint: 'cs_main',
    dispatch() { rttOptInCalls++; rttDepthChecks.push(rDirect.hasValidPrevDepth()); },
  });

  rDirect.render(CAMERA, 1.25, { force: true });
  assert.equal(rDirect._frame, 1);
  assert.equal(rDirect._hasDepth, true);
  assert.equal(rDirect._sunShadowInvalid, false);
  assert.ok(rDirect._staticSunCount >= 1);
  const sunCountBefore = rDirect._staticSunCount;
  mainComputeCalls = 0;
  rttOptInCalls = 0;
  rttDepthChecks.length = 0;

  const rttTex = rDirect.renderToTexture({ eye: [40, 15, -30], target: [0, 0, 0] }, 99.5, { width: 64, height: 64 });
  assert.ok(rttTex, 'renderToTexture must return a valid texture');
  assert.equal(rDirect._frame, 1, 'renderToTexture must NEVER increment main _frame');
  assert.equal(rDirect._time, 1.25, 'renderToTexture must restore main _time');
  assert.equal(rDirect._sunShadowInvalid, false, 'renderToTexture must NEVER invalidate main sun shadows');
  assert.equal(rDirect._staticSunCount, sunCountBefore, 'renderToTexture must preserve _staticSunCount');
  assert.equal(rDirect._hasDepth, true, 'drawToRtt uses dedicated _rttDepth and must preserve main _hasDepth');
  assert.equal(mainComputeCalls, 0, 'main-frame compute passes must be skipped during _aside RTT');
  assert.equal(rttOptInCalls, 1, 'runInRtt:true compute passes must still execute during RTT');
  assert.deepEqual(rttDepthChecks, [false], 'hasValidPrevDepth() must return false inside RTT so main depth never occludes RTT view');
  rttTex.destroy();
  rDirect.dispose();

  // (b) HDR RTT path (TAA enabled forces renderHdrPath -> overwrites shared rt.d -> clears _hasDepth, while preserving _frame / Halton TAA jitter & sun shadows!)
  const rHdr = new WebGpuCinemaRenderer({ msaa: 1, taa: true, shadows: true, ssao: false, ssgi: false });
  await rHdr.init(canvas(160, 90));
  const scH = createScene({ preset: 'coastal', bloomStrength: 0 });
  scH.add('box', BOX_MESH, { id: 'm', color: '#8899aa' });
  await rHdr.setScene(scH);
  await rHdr.whenTexturesReady();
  rHdr.render(CAMERA, 2.0, { force: true });
  assert.equal(rHdr._frame, 1);
  assert.equal(rHdr._hasDepth, true);
  const sunBeforeH = rHdr._staticSunCount;
  const rttHdr = rHdr.renderToTexture({ eye: [40, 15, -30], target: [0, 0, 0] }, 55.0, { width: 64, height: 64 });
  assert.equal(rHdr._frame, 1, 'HDR renderToTexture must preserve _frame (Halton TAA jitter)');
  assert.equal(rHdr._time, 2.0, 'HDR renderToTexture must restore main _time');
  assert.equal(rHdr._sunShadowInvalid, false, 'HDR renderToTexture must preserve main sun shadow validity');
  assert.equal(rHdr._staticSunCount, sunBeforeH);
  assert.equal(rHdr._hasDepth, false, 'HDR renderToTexture writing shared rt.d must clear _hasDepth so next main frame is never falsely occluded');
  rttHdr.destroy();
  rHdr.dispose();
  assert.deepEqual(log.errors, []);
});

// ----------------------------------------------------------------------------
// 7. RibbonLineDrawer WeakMap buffer-ID cache invalidation (09.02)
// ----------------------------------------------------------------------------
test('RibbonLineDrawer invalidates cached bind groups when world buffers are reallocated', () => {
  install();
  log.errors.length = 0;
  const dev = makeDevice();
  const mainBgl = dev.createBindGroupLayout({ entries: [] });
  const drawer = new RibbonLineDrawer(dev, mainBgl, 'bgra8unorm', 1);

  const mkBuf = () => dev.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX });
  const bufA = mkBuf(), bufB = mkBuf(), vBuf = mkBuf(), iBuf = mkBuf();
  assert.equal(String(bufA), String(bufB), 'distinct GPU buffers stringify identically (the old 09.02 collision bug)');

  const item = { pipe: 'pLine', mesh: { count: 4, firstIndex: 0, baseVertex: 0 }, first: 0, n: 1 };
  const boundBgs = [];
  const fakePass = {
    setPipeline() {},
    setBindGroup(slot, bg) { if (slot === 1) boundBgs.push(bg); },
    draw() {},
  };

  const world = { instances: { buffer: bufA }, vertexBuffer: vBuf, indexBuffer: iBuf };
  drawer.drawItem(fakePass, item, 0, world, true);
  drawer.drawItem(fakePass, item, 0, world, true); // steady state -> cache hit
  world.instances.buffer = bufB; // reallocate instance buffer
  drawer.drawItem(fakePass, item, 0, world, true);

  assert.equal(boundBgs.length, 3);
  assert.equal(boundBgs[0], boundBgs[1], 'identical buffers must reuse cached bind group');
  assert.notEqual(boundBgs[2], boundBgs[0], 'reallocated buffer must invalidate cache and build a fresh bind group');
  assert.equal(boundBgs[0].entries.find((e) => e.binding === 0).resource.buffer, bufA);
  assert.equal(boundBgs[2].entries.find((e) => e.binding === 0).resource.buffer, bufB);

  drawer.destroy();
  bufA.destroy(); bufB.destroy(); vBuf.destroy(); iBuf.destroy();
  assert.deepEqual(log.errors, []);
});

// ----------------------------------------------------------------------------
// 8. Custom vertex displacement across mesh/skinned/scatter + real prevTime uniform (13.09)
// ----------------------------------------------------------------------------
test('buildCustomFieldPbrWgsl compiles vertex displacement across mesh/skinned/scatter in Naga 31.0.1 and renderer uploads distinct prevTime', async () => {
  const mat = defineMaterial(({ pos, time, vec3, float }) => ({
    color: vec3(0.4, 0.7, 0.3),
    roughness: float(0.45),
    positionOffset: vec3(float(0), pos.x.add(time).sin().mul(0.15), float(0)),
    vertexNormal: vec3(float(0), float(1), float(0)),
  }), { id: 'vtx_disp' });

  const nagaBin = findNagaFuzzer();
  if (nagaBin) {
    const shaders = [];
    for (const mode of ['mesh', 'skinned', 'scatter']) {
      for (const displacementSpace of ['local', 'world']) {
        const code = buildCustomFieldPbrWgsl(mat.fieldGraph.wgsl, mode, {
          hasVertexDisplacement: true,
          displacementSpace,
        });
        shaders.push({ id: `vtx_${mode}_${displacementSpace}`, shader_name: `vtx_${mode}_${displacementSpace}`, lang: 'wgsl', code });
      }
    }
    const res = spawnSync(nagaBin, ['-'], { input: JSON.stringify({ shaders }), encoding: 'utf8' });
    assert.equal(res.status, 0, `Naga 31.0.1 failed: ${res.stderr || res.stdout}`);
    const parsed = JSON.parse(res.stdout);
    const failed = parsed.failed ?? parsed.summary?.failed ?? 0;
    assert.equal(failed, 0, `All 6 vertex displacement WGSL variants must pass Naga 31.0.1: ${JSON.stringify((parsed.results ?? []).filter((r) => !r.ok))}`);
  }

  // Verify WebGpuCinemaRenderer uploads real prevTime (f[320]) & dt (f[321]) distinct from time (f[51])
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90));
  const sc = createScene({ preset: 'studio', bloomStrength: 0 });
  sc.add('box', BOX_MESH, { id: 'm', color: '#8899aa' });
  await r.setScene(sc);
  await r.whenTexturesReady();

  r.render(CAMERA, 0.25, { force: true });
  r.render(CAMERA, 1.75, { force: true });
  const frameF32 = new Float32Array(r._frameBuffer.mem.buffer);
  assert.ok(Math.abs(frameF32[51] - 1.75) < 1e-6, `camPosTime.w must hold current time 1.75 (got ${frameF32[51]})`);
  assert.ok(Math.abs(frameF32[320] - 0.25) < 1e-6, `timeInfo.x must hold real prevTime 0.25 (got ${frameF32[320]})`);
  assert.ok(Math.abs(frameF32[321] - 1.5) < 1e-6, `timeInfo.y must hold frame dt 1.5 (got ${frameF32[321]})`);

  r.dispose();
  assert.deepEqual(log.errors, []);
});

// ----------------------------------------------------------------------------
// 9. Pipelines._evictLruField current-frame protection (17.11) + G4DG magic & bounds (53.03 / 54.01)
// ----------------------------------------------------------------------------
test('Pipelines._evictLruField protects current-frame pipelines while evicting stale frames, and dag-streamer enforces G4DG magic & header bounds', () => {
  // (a) Pipelines._evictLruField current-frame protection
  install();
  const dev = makeDevice();
  const pipes = new Pipelines(dev, { msaa: 1, swapFormat: 'bgra8unorm', maxFieldPipelines: 8 });
  const graphs = Array.from({ length: 12 }, (_, i) =>
    defineMaterial(({ vec3, float }) => ({ color: vec3(i * 0.07, 0.4, 0.6), roughness: float(0.4) }), { id: `f_${i}` }).fieldGraph,
  );

  // During frame 1, compile 10 distinct field graphs (> maxFieldPipelines=8): ZERO current-frame eviction!
  pipes.currentFrame = 1;
  for (let i = 0; i < 10; i++) pipes.field(graphs[i], 'mesh', `f_${i}`, () => {});
  assert.equal(pipes.fields.size, 10, 'pipelines used in the active frame must never be evicted mid-frame');

  // Advance to frame 2, touch f_0 so it becomes current-frame, then add f_10 -> stale frame-1 entries evict down to cap while f_0 stays!
  pipes.currentFrame = 2;
  pipes.field(graphs[0], 'mesh', 'f_0', () => {});
  pipes.field(graphs[10], 'mesh', 'f_10', () => {});
  assert.equal(pipes.fields.size, 8, 'stale pipelines from previous frames must evict down to maxFieldPipelines');
  const remaining = [...pipes.fields.keys()];
  assert.ok(remaining.some((k) => k.includes(graphs[0].hash)), 'touched f_0 from current frame must survive eviction');
  assert.ok(remaining.some((k) => k.includes(graphs[10].hash)), 'newly compiled f_10 must survive eviction');
  assert.ok(!remaining.some((k) => k.includes(graphs[1].hash)), 'oldest untouched frame-1 entry f_1 must be evicted');

  // (b) dag-streamer G4DG magic (53.03) & malformed header / pageCount OOM bounds (54.01)
  const packed = packG4PackToc([
    { byteOffset: 128, byteLen: 512, parentPageId: 0xffffffff, codec: 0, uncompressedLen: 512 },
    { byteOffset: 640, byteLen: 256, parentPageId: 0, codec: 1, uncompressedLen: 1024 },
  ], 0x11223344, 0x55667788);
  const dv = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
  assert.equal(dv.getUint32(0, true), G4DG_MAGIC);
  assert.equal(String.fromCharCode(packed[0], packed[1], packed[2], packed[3]), 'G4DG');
  assert.notEqual(dv.getUint32(0, true), 0x4b503447, 'must NOT collide with bake/format.mjs G4PK magic');

  const parsed = parseG4PackToc(packed);
  assert.equal(parsed.pageCount, 2);
  assert.equal(parsed.entries[1].byteOffset, 640);
  assert.equal(parsed.entries[1].uncompressedLen, 1024);

  // Reject colliding G4PK magic
  const badMagic = packed.slice();
  new DataView(badMagic.buffer).setUint32(0, 0x4b503447, true);
  assert.throws(() => parseG4PackToc(badMagic), /Invalid G4DG magic/);

  // Reject unsupported version
  const badVer = packed.slice();
  new DataView(badVer.buffer).setUint32(4, 2, true);
  assert.throws(() => parseG4PackToc(badVer), /Unsupported G4DG version/);

  // Reject truncated header (< 64 B)
  assert.throws(() => parseG4PackToc(new Uint8Array(G4PK_HEADER_BYTES - 1)), RangeError);

  // Reject out-of-bounds tocOffset
  const badToc = packed.slice();
  new DataView(badToc.buffer).setUint32(12, 99999, true);
  assert.throws(() => parseG4PackToc(badToc), RangeError);

  // Reject adversarial 0xffffffff pageCount WITHOUT OOM allocation
  const oomBuf = new Uint8Array(G4PK_HEADER_BYTES);
  const oomDv = new DataView(oomBuf.buffer);
  oomDv.setUint32(0, G4DG_MAGIC, true);
  oomDv.setUint32(4, 1, true);
  oomDv.setUint32(8, 0xffffffff, true);
  oomDv.setUint32(12, G4PK_HEADER_BYTES, true);
  assert.throws(() => parseG4PackToc(oomBuf), RangeError);

  // Reject truncated TOC (pageCount=10 in 100-byte buffer)
  const truncToc = new Uint8Array(100);
  const truncDv = new DataView(truncToc.buffer);
  truncDv.setUint32(0, G4DG_MAGIC, true);
  truncDv.setUint32(4, 1, true);
  truncDv.setUint32(8, 10, true);
  truncDv.setUint32(12, G4PK_HEADER_BYTES, true);
  assert.throws(() => parseG4PackToc(truncToc), RangeError);
});

// ----------------------------------------------------------------------------
// 10. Forward-1x Pass-2 Hi-Z attachment format compatibility across Direct <-> HDR transitions (MSAA 4x)
// ----------------------------------------------------------------------------
test('Forward Pass-2 Hi-Z matches exact RenderPass attachment format & sampleCount across Direct <-> HDR switches', async () => {
  install();
  log.errors.length = 0;

  const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, ssr: false, taa: false, shadows: false });
  let rt = null;
  try {
    await r.init(canvas(320, 180));
    const hdrScene = createScene({ preset: 'studio', bloomStrength: 0.4 });
    hdrScene.add('wall', BOX_MESH, { color: '#cc3333' }, { pos: [0, 0, 2] });
    await r.setScene(hdrScene);
    await r.whenTexturesReady();
    // Render 1 HDR frame first so rt.h (rgba16float) is allocated!
    r.render(CAMERA, 0);
    await r.device.queue.onSubmittedWorkDone();

    // Switch to a flat direct-eligible scene while rt.h (rgba16float) STILL exists from the earlier HDR scene!
    const flatScene = createScene({ preset: 'coastal', bloomStrength: 0, cloudCoverage: 0, fogDensity: 0, vignette: 0 });
    flatScene.add('wall', BOX_MESH, { color: '#cc3333' }, { pos: [0, 0, 2] });
    await r.setScene(flatScene);
    await r.whenTexturesReady();

    const asset = buildMeshletHierarchy(geom.sphere(1.2, 32, 24), { maxTrisPerMeshlet: 64, maxLodLevels: 3 });
    rt = attachMeshletRuntime(r, asset, {
      id: 'fwd_dir_hdr_switch',
      instances: Array.from({ length: 12 }, (_, i) => ({ pos: [i * 2.5 - 12, 0, 0] })),
      occlusionCulling: true,
      visBuffer: false,
      castShadow: false,
    });
    await rt.whenTexturesReady();

    log.calls.length = 0;
    // Direct-to-swapchain frames (swapView bgra8unorm, while stale rt.h rgba16float still exists!)
    for (let i = 0; i < 3; i++) {
      assert.equal(r.render({ ...CAMERA, eye: [i * 0.05, 2, 10] }, 0.05 + i * 0.016), true);
      await r.device.queue.onSubmittedWorkDone();
    }
    // Switch live to HDR mode (rgba16float) — Pass-2 must NOT reuse the cached Direct bgra8unorm pipeline!
    r.setEnvironment({ bloomStrength: 0.4 });
    for (let i = 0; i < 3; i++) {
      assert.equal(r.render({ ...CAMERA, eye: [0.2 + i * 0.05, 2, 10] }, 0.1 + i * 0.016), true);
      await r.device.queue.onSubmittedWorkDone();
    }

    const pass2Draws = log.calls.filter(
      (c) => c.pipeline?.d?.vertex?.entryPoint === 'vs_meshlet' && c.pass?.colorAttachments?.[0]?.loadOp === 'load',
    );
    const seen = pass2Draws.map((c) => {
      const ca = c.pass.colorAttachments[0];
      return {
        viewFmt: ca.view?.tex?.format ?? r.swapFormat,
        viewSamples: ca.view?.tex?.d?.sampleCount ?? 1,
        pipeFmt: c.pipeline.d.fragment.targets[0].format,
        pipeSamples: c.pipeline.d.multisample?.count ?? 1,
      };
    });

    assert.ok(seen.length >= 2, `Expected Pass-2 rescue draws across Direct and HDR modes, saw ${seen.length}`);
    assert.ok(seen.some((x) => x.viewFmt === r.swapFormat), 'Expected Direct-mode Pass-2 draw into swapFormat');
    assert.ok(seen.some((x) => x.viewFmt === 'rgba16float'), 'Expected HDR-mode Pass-2 draw into rgba16float');
    for (const s of seen) {
      assert.equal(s.pipeFmt, s.viewFmt, `Pass-2 pipeline format (${s.pipeFmt}) must match RenderPass color target (${s.viewFmt})`);
      assert.equal(s.pipeSamples, s.viewSamples, `Pass-2 pipeline sampleCount (${s.pipeSamples}) must match RenderPass target (${s.viewSamples})`);
    }
    assert.deepEqual(log.errors, []);
  } finally {
    rt?.dispose();
    r.dispose();
  }
});
