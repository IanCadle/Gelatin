// Wave 3 Lane 3A verification: real Fake-GPU execution, zero-cost-when-off toggle proof,
// resetTAA history reset, TDR replay, honest capabilities(), and live Rust Naga 31.0.1 validation (ZERO string-grep tests).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { install, canvas, devices, log, makeDevice } from './helpers/fake-gpu.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { bevelBox, plane } from '../src/geom/index.mjs';
import { COMPOSITE_AGX_WGSL } from '../src/gpu/post-shaders.mjs';
import { FROXEL_INJECT_WGSL, FROXEL_INTEGRATE_WGSL, FROXEL_APPLY_WGSL } from '../src/gpu/froxel-fog.mjs';
import { BOKEH_DOF_WGSL, DOF_COMPOSITE_WGSL, DECAL_OVERLAY_WGSL, LTC_AREA_OVERLAY_WGSL, AUTO_EXPOSURE_WGSL } from '../src/gpu/ltc-decals.mjs';
import { JFA_SEED_WGSL, JFA_STEP_WGSL, JFA_OUTLINE_WGSL } from '../src/gpu/style-toon.mjs';
import { TAAU_WGSL, RCAS_WGSL, SGSR2_WGSL, SGSR2_UPSCALE_WGSL } from '../src/gpu/taau.mjs';
import { XEGTAO_PREFILTER_WGSL, XEGTAO_MAIN_WGSL, XEGTAO_AO_ONLY_FRAG_WGSL, XEGTAO_DENOISE_WGSL, XEGTAO_DENOISE_AO_FRAG_WGSL } from '../src/gpu/xegtao.mjs';
import { VSM_SAMPLE_INCLUDE_WGSL } from '../src/gpu/vsm.mjs';
import { RVT_SAMPLE_INCLUDE_WGSL } from '../src/gpu/rvt.mjs';
import { buildVsmResolveWgsl, buildRvtShadeWgsl } from '../src/gpu/world-passes.mjs';

const CAM = { eye: [0, 3, 10], target: [0, 0, 0], fovY: Math.PI / 4, near: 0.1, far: 200 };

function findNagaFuzzer() {
  const exe = process.platform === 'win32' ? 'naga-fuzzer.exe' : 'naga-fuzzer';
  const candidates = [
    process.env.NAGA_FUZZER_BIN,
    fileURLToPath(new URL(`../crates/naga-fuzzer/target/release/${exe}`, import.meta.url)),
  ].filter(Boolean);
  for (const p of candidates) if (fs.existsSync(p)) return p;
  return null;
}

function instrumentDevice(base = makeDevice()) {
  const rec = { renderPasses: [], computePasses: [], copies: [], texCopies: [] };
  const origBuf = base.createBuffer.bind(base);
  base.createBuffer = (d) => {
    const b = origBuf(d);
    b.label = d?.label ?? '';
    return b;
  };
  const origEnc = base.createCommandEncoder.bind(base);
  base.createCommandEncoder = (ed) => {
    const e = origEnc(ed);
    const origRp = e.beginRenderPass.bind(e);
    e.beginRenderPass = (d) => {
      rec.renderPasses.push({ label: d?.label ?? '', colorAttachments: d?.colorAttachments?.length ?? 0 });
      return origRp(d);
    };
    const origCp = e.beginComputePass.bind(e);
    e.beginComputePass = (d) => {
      rec.computePasses.push({ label: d?.label ?? '' });
      return origCp(d);
    };
    const origCopyBuf = e.copyBufferToBuffer.bind(e);
    e.copyBufferToBuffer = (src, so, dst, dOff, sz) => {
      rec.copies.push({ src: src?.label ?? '', dst: dst?.label ?? '', dstBuf: dst, size: sz });
      return origCopyBuf(src, so, dst, dOff, sz);
    };
    const origCopyTex = e.copyTextureToTexture.bind(e);
    e.copyTextureToTexture = (a, b, sz) => {
      rec.texCopies.push({ src: a?.texture?.label ?? '', dst: b?.texture?.label ?? '', size: sz });
      return origCopyTex(a, b, sz);
    };
    return e;
  };
  const adapter = {
    info: { vendor: 'test', architecture: 'desktop', device: 'fake', description: 'fake-gpu' },
    features: base.features,
    limits: base.limits,
    requestDevice: async () => base,
  };
  return { device: base, adapter, rec };
}

function makeTestScene() {
  return {
    environment: { preset: 'outdoor', bloomStrength: 0, fogDensity: 0.02, skyHorizon: [0.7, 0.8, 0.9] },
    objects: [
      { id: 'floor', mesh: plane(20, 20), pos: [0, 0, 0], material: { color: '#778877', roughness: 0.8 } },
      { id: 'box', mesh: bevelBox(1.5, 1.5, 1.5), pos: [0, 0.75, 0], material: { color: '#cc5533', roughness: 0.4 } },
    ],
  };
}

// ============================================================================
// TEST 1: All 8 Phase 3/4A Effects Wire Live & Execute Real Passes
// ============================================================================
test('1. All 8 Phase 3/4A effects (AutoExposure, FroxelFog, XeGTAO, TAAU, DoF, Style, Decals, AreaLights) execute live passes', async () => {
  install();
  log.errors.length = 0;
  const { device, adapter, rec } = instrumentDevice();
  const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(320, 180));
  await r.setScene(makeTestScene());
  await r.whenTexturesReady();

  // 1a. Enable all 8 effects with ZERO deferred warnings and valid non-null returns
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  let ae, ff, xe, tu, dof, st, dc, al;
  try {
    [ae, ff, xe, tu, dof, st, dc, al] = await Promise.all([
      r.setAutoExposure({ keyValue: 0.2 }),
      r.setFroxelFog({ density: 0.025, maxDistance: 90 }),
      r.setXeGTAO({ aoOnly: true }),
      r.setTAAU({ preset: 'quality' }),
      r.setDoF({ focusDistance: 8, aperture: 2.8 }),
      r.setStyle({ mode: 'toon', bands: 3, outlineWidth: 2 }),
      r.setDecals([{ id: 'd0', pos: [0, 0.05, 0], halfExtents: [1, 0.2, 1], color: [0.2, 0.2, 0.2] }]),
      r.setAreaLights([{ type: 'rect', pos: [0, 4, 0], width: 2, height: 1, intensity: 15, color: [1, 0.9, 0.8] }]),
    ]);
  } finally {
    console.warn = origWarn;
  }
  assert.ok(ae && ff && xe && tu && dof && st && dc && al, 'all 8 wired setters must return live handles');
  assert.equal(warns.some((w) => w.includes('v1.2+')), false, `wired setters must NOT emit v1.2+ stub warning: ${warns.join(' | ')}`);
  assert.equal(ae.isEnabled(), true, 'setAutoExposure enables AutoExposurePass by default');
  assert.equal(dof.enabled, true, 'setDoF enables BokehDofPass by default');
  assert.ok(al.lut && al.manager && al.lights.length === 1, 'setAreaLights returns { lut, lights, manager }');
  assert.ok(r._rt.mv, 'setTAAU allocates rg16float motion-vector target rt.mv');

  // Verify composite bind group binds AutoExposure GPU buffer at binding 10 & XeGTAO outputView at binding 4
  const compBg = r._bg.comp?.[0];
  assert.ok(compBg, 'HDR composite bind group must be built');
  const b10 = compBg.entries.find((e) => e.binding === 10);
  const b4 = compBg.entries.find((e) => e.binding === 4);
  assert.equal(b10?.resource?.buffer, ae.getExposureBuffer(), 'COMPOSITE_AGX binding 10 must bind live AutoExposure exposureBuf');
  assert.equal(b4?.resource, xe.outputView, 'COMPOSITE_AGX binding 4 must bind live XeGTAO outputView');
  assert.equal(r._rt.sA.width, 1, 'XeGTAO must NOT allocate duplicate half-res standard SSAO rt.sA');

  // Render a frame and verify EVERY single pass executed cleanly!
  rec.renderPasses.length = 0;
  rec.computePasses.length = 0;
  r.render(CAM, 0.5, { force: true });

  // FroxelFog joins ordinary distance haze cleanly at maxDistance via hazeParams0.x instead of zeroing fogDensity (6.5)
  assert.ok(r._fF[83] > 0.001, 'u_frame.skyHorizon.w (fogDensity) stays active for beyond-maxDistance haze join');
  assert.equal(r._fF[396], 90, 'u_frame.hazeParams0.x must carry FroxelFog maxDistance (90) to prevent double-fogging inside froxel volume');
  // XeGTAO sets ssaoParams.x = 1 and ssaoParams.z = 0 in aoOnly mode
  assert.equal(r._fF[292], 1, 'u_frame.ssaoParams.x must be 1 while XeGTAO is active');
  assert.equal(r._fF[294], 0, 'u_frame.ssaoParams.z must be 0 in XeGTAO aoOnly mode');

  const rpLabels = rec.renderPasses.map((p) => p.label);
  const cpLabels = rec.computePasses.map((p) => p.label);
  assert.ok(cpLabels.includes('cluster-decals'), `expected cluster-decals compute pass, got: ${cpLabels.join(', ')}`);
  assert.equal(rpLabels.includes('post-decals'), false, 'surface decals must not emit legacy post-decals overlay');
  assert.equal(rpLabels.includes('post-area-lights'), false, `surface area lights must not run legacy post-area-lights overlay, got: ${rpLabels.join(', ')}`);
  assert.ok(r._areaLightsActive && r._ext?.state?.areaLights?.count === 1, 'area lights must be active in surface shader');
  assert.ok(rpLabels.includes('post-froxel-apply'), `expected post-froxel-apply render pass, got: ${rpLabels.join(', ')}`);
  assert.ok(rpLabels.includes('post-dof-composite'), `expected post-dof-composite render pass, got: ${rpLabels.join(', ')}`);
  assert.ok(cpLabels.includes('post-taau'), `expected post-taau compute pass, got: ${cpLabels.join(', ')}`);
  assert.ok(cpLabels.includes('post-style-jfa'), `expected post-style-jfa compute pass, got: ${cpLabels.join(', ')}`);
  assert.equal(r._ext.stats.decals, 1);
  assert.equal(r._ext.stats.areaLights, 1);
  assert.equal(r._ext.stats.xegtao, 1);
  assert.equal(r._ext.stats.froxelFog, 1);
  assert.equal(r._ext.stats.taau, 1);
  assert.equal(r._ext.stats.dof, 1);
  assert.equal(r._ext.stats.style, 1);
  assert.equal(r._ext.stats.autoExposure, 1);
  assert.equal(r._ext.stats.motion, 1);

  // Switch XeGTAO to full SSILVB (rgba16float, aoOnly: false) and confirm ssaoParams.z > 0
  const xeGi = await r.setXeGTAO({ aoOnly: false, giGain: 0.9 });
  assert.equal(xeGi.aoOnly, false);
  r.render(CAM, 0.55, { force: true });
  assert.ok(r._fF[294] > 0.5, 'XeGTAO SSILVB mode must enable ssaoParams.z GI gain');
  assert.deepEqual(log.errors, [], 'zero WebGPU validation errors across all 8 live effects');
  r.dispose();
});

// ============================================================================
// TEST 2: Strict Zero-Cost-When-Off Toggle ON -> OFF Proof (26.09)
// ============================================================================
test('2. Toggling all effects ON then OFF restores 0 extra passes, 0 rt.mv allocs, 0 rt.cs allocs, and direct-to-swapchain fast path', async () => {
  install();
  log.errors.length = 0;
  const { device, adapter, rec } = instrumentDevice();
  const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(320, 180));
  await r.setScene(makeTestScene());
  await r.whenTexturesReady();

  // Baseline direct path: zero HDR / post passes
  rec.renderPasses.length = 0;
  rec.computePasses.length = 0;
  r.render(CAM, 0.0, { force: true });
  assert.equal(r._wantHdr(), false, 'minimal scene starts in direct-to-swapchain mode');
  assert.equal(r._rt.mv ?? null, null);
  assert.equal(r._rt.cs ?? null, null);

  // Enable every Wave 3 subsystem (including TAAU, VSM, RVT)
  await Promise.all([
    r.setTAAU({ preset: 'quality' }),
    r.setXeGTAO({ aoOnly: true }),
    r.setFroxelFog({ density: 0.02 }),
    r.setAutoExposure(true),
    r.setDoF({ focusDistance: 6 }),
    r.setStyle({ mode: 'toon', outlineWidth: 2 }),
    r.setDecals([{ id: 'scuff', pos: [0, 0.05, 0], halfExtents: [0.5, 0.1, 0.5] }]),
    r.setAreaLights([{ type: 'disk', pos: [0, 3, 0], radius: 1, intensity: 10 }]),
    r.setVsm(true),
    r.setRvt(true),
  ]);
  r.render(CAM, 0.05, { force: true });
  assert.equal(r._motionRequests, 1);
  assert.ok(r._rt.mv, 'rt.mv must exist while TAAU is active');
  assert.ok(r._rt.cs, 'rt.cs must exist while VSM is active');

  // Toggle ALL OFF
  await Promise.all([
    r.setTAAU(false),
    r.setXeGTAO(false),
    r.setFroxelFog(false),
    r.setAutoExposure(false),
    r.setDoF(false),
    r.setStyle('pbr'),
    r.setDecals([]),
    r.setAreaLights([]),
    r.setVsm(false),
    r.setRvt(false),
  ]);
  assert.equal(r._motionRequests, 0, 'disabling TAAU must decrement _motionRequests back to 0 (26.09)');
  assert.equal(r._rt.mv, null, 'disabling TAAU must destroy & release rt.mv (0 bytes)');
  assert.equal(r._ext.motionPass, null, 'disabling TAAU must destroy MotionVectorPass');
  assert.equal(r._rt.cs, null, 'disabling VSM must release rt.cs when contactShadows is off');
  assert.equal(r._ext.needsHdr, false);
  assert.equal(r._wantHdr(), false, 'disabling all effects must restore direct-to-swapchain fast path');

  rec.renderPasses.length = 0;
  rec.computePasses.length = 0;
  rec.copies.length = 0;
  r.render(CAM, 0.1, { force: true });
  assert.equal(rec.renderPasses.length, 1, 'direct-to-swapchain frame must emit exactly 1 render pass');
  assert.equal(rec.renderPasses[0].label, 'direct-opaque');
  assert.equal(rec.computePasses.length, 0, '0 compute passes when all effects are off');
  assert.equal(rec.copies.length, 0, '0 GPU readback copies when VSM/RVT are off');
  assert.ok(r._fF[83] > 0.01, 'flat fogDensity must remain active after FroxelFog is disabled');
  assert.equal(r._fF[396], 0, 'u_frame.hazeParams0.x must reset to 0 after FroxelFog is disabled');
  assert.deepEqual(log.errors, [], 'zero WebGPU validation errors across ON->OFF lifecycle');
  r.dispose();
});

// ============================================================================
// TEST 3: VSM 2-Slot Readback Ring, Live VSM Shadow Resolve (0 Duplicate CSM), & Live RVT Shading
// ============================================================================
test('3. VSM uses 2-slot async readback ring, skips duplicate CSM sun-shadow rasterization, and VSM + RVT render live with 12 mainScene textures', async () => {
  install();
  log.errors.length = 0;
  const { device, adapter, rec } = instrumentDevice();
  const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(320, 180));
  await r.setScene(makeTestScene());
  await r.whenTexturesReady();

  // Verify mainScene Group 0 stays strictly at 12 sampled textures (preserving 12+4=16 for VisBuffer!)
  const mainSceneTexSlots = r._pipes.layouts.mainScene.entries.filter((e) => e.texture).length;
  assert.equal(mainSceneTexSlots, 12, 'mainScene Group 0 must stay <= 12 sampled textures (12 + 4 VisBuffer = 16)');

  // Enable VSM + RVT
  const [vsm, rvt] = await Promise.all([r.setVsm(true), r.setRvt(true)]);
  assert.ok(vsm && rvt);

  // Frame 1 & Frame 2: verify 2-slot VSM readback ring alternates slot 0 & slot 1, CSM sun-shadow skipped, VSM & RVT live!
  rec.renderPasses.length = 0;
  rec.copies.length = 0;
  r.render(CAM, 0.0, { force: true });
  assert.equal(r._worldPasses._vsmReadbacks.length, 2, 'VSM must allocate 2-slot async readback ring (10.04, P0-3)');
  assert.equal(rec.renderPasses.some((p) => p.label.startsWith('sun-shadow-')), false, 'VSM must skip duplicate CSM sun-shadow rasterization');
  assert.equal(r._fF[127], 0, 'CSM shadow strength must be 0 when VSM owns sun shadows');
  assert.notEqual((r._fU[99] & (1 << 26)), 0, 'VSM must enable screen-space shadow modulation bit 26 in composite');
  assert.ok(rec.renderPasses.some((p) => p.label === 'vsm-shadow-resolve'), 'vsm-shadow-resolve pass must execute');
  assert.ok(rec.renderPasses.some((p) => p.label === 'rvt-world-shade'), 'rvt-world-shade pass must execute');
  assert.ok(rec.copies.some((c) => c.dst === 'vsm-req-readback-0' && c.dstBuf === r._worldPasses._vsmReadbacks[0]), 'frame 1 copies VSM bitmask to readback ring slot 0');

  rec.copies.length = 0;
  r.render(CAM, 0.016, { force: true });
  assert.ok(rec.copies.some((c) => c.dst === 'vsm-req-readback-1' && c.dstBuf === r._worldPasses._vsmReadbacks[1]), 'frame 2 alternates to VSM readback ring slot 1 (0 dropped frames)');
  assert.equal(r.getWorldSubsystems().vsmResolveDraws, 2);
  assert.equal(r.getWorldSubsystems().rvtShadeDraws, 2);

  // Disable VSM -> CSM sun-shadow cleanly resumes on next frame!
  await r.setVsm(false);
  await r.setRvt(false);
  rec.renderPasses.length = 0;
  r.render(CAM, 0.032, { force: true });
  assert.ok(rec.renderPasses.some((p) => p.label === 'sun-shadow-c0'), 'disabling VSM must resume CSM sun-shadow cleanly');
  assert.equal(rec.renderPasses.some((p) => p.label === 'vsm-shadow-resolve'), false);
  assert.equal(rec.renderPasses.some((p) => p.label === 'rvt-world-shade'), false);
  assert.deepEqual(log.errors, [], 'zero WebGPU validation errors across VSM/RVT lifecycle');
  r.dispose();
});

// ============================================================================
// TEST 4: resetTAA() History Reset (04.06), TDR runRecover() Replay & Honest capabilities() (42.08)
// ============================================================================
test('4. resetTAA() resets TAAU/FroxelFog/AutoExposure history, TDR recovery replays all active effects, and capabilities() is 100% honest', async () => {
  install();
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false, recoveryBackoffMs: [0, 5] });
  await r.init(canvas(160, 90));
  await r.setScene(makeTestScene());
  await r.whenTexturesReady();

  // Honest capabilities audit (42.08)
  const caps = r.capabilities();
  assert.equal(caps.externalTextures, true, 'Wave 6 externalTextures must report true');
  assert.equal(caps.zBinning, false, 'deferred zBinning must honestly report false');
  assert.equal(caps.preSkinning, false, 'preSkinning reports false until enabled');
  for (const k of ['taau', 'xegtao', 'froxelFog', 'autoExposure', 'dof', 'decals', 'areaLights', 'reflectionProbes', 'style', 'vsm', 'rvt']) {
    assert.equal(caps[k], true, `live-wired capability "${k}" must report true`);
  }

  // Enable temporal effects and verify resetTAA() resets ALL three histories (04.06)
  const [tu, ff, ae] = await Promise.all([
    r.setTAAU({ preset: 'quality' }),
    r.setFroxelFog({ density: 0.02 }),
    r.setAutoExposure(true),
    r.setDoF({ focusDistance: 7 }),
    r.setStyle({ mode: 'toon', outlineWidth: 2 }),
    r.setDecals([{ id: 'd1', pos: [0, 0.05, 0], halfExtents: [0.5, 0.1, 0.5] }]),
    r.setAreaLights([{ type: 'tube', pos: [0, 3, 0], width: 2, radius: 0.15, intensity: 12 }]),
  ]);
  r.render(CAM, 0.1, { force: true });
  r.render(CAM, 0.12, { force: true });
  assert.equal(tu.hasHistory, true);
  assert.equal(ff.hasHistory, true);

  // Mark exposureBuf w=1 to confirm resetHistory() clears it back to 0
  const expF32 = new Float32Array(ae.getExposureBuffer().mem.buffer, ae.getExposureBuffer().mem.byteOffset, 4);
  expF32[3] = 1.0;
  r.resetTAA();
  assert.equal(tu.hasHistory, false, 'resetTAA() must reset TaauUpscaler history');
  assert.equal(ff.hasHistory, false, 'resetTAA() must reset FroxelFogPass history');
  assert.equal(new Float32Array(ae.getExposureBuffer().mem.buffer, ae.getExposureBuffer().mem.byteOffset, 4)[3], 0, 'resetTAA() must reset AutoExposurePass history');

  // Simulate TDR device loss and verify runRecover() replays ALL active effects cleanly!
  const devBefore = devices.at(-1);
  let restored = false;
  r.opts.onDeviceRestored = () => { restored = true; };
  devBefore.lose('unknown', 'wave3-tdr-test');
  for (let i = 0; i < 60 && !restored; i++) await new Promise((res) => setTimeout(res, 10));
  assert.equal(restored, true, 'TDR recovery must complete cleanly');
  assert.notEqual(r.device, devBefore, 'renderer must bind a fresh GPUDevice');
  assert.ok(r._ext?.state?.taau && !r._ext.state.taau.disposed, 'TDR recovery must replay active TAAU');
  assert.ok(r._ext?.state?.froxelFog && !r._ext.state.froxelFog.disposed, 'TDR recovery must replay active FroxelFog');
  assert.ok(r._ext?.state?.autoExposure && !r._ext.state.autoExposure.disposed, 'TDR recovery must replay active AutoExposure');
  assert.ok(r._ext?.state?.dof && !r._ext.state.dof.disposed, 'TDR recovery must replay active DoF');
  assert.ok(r._ext?.state?.style && !r._ext.state.style.disposed, 'TDR recovery must replay active Style');
  assert.ok(r._ext?.state?.decals && r._ext.state.decals.count === 1, 'TDR recovery must replay active Decals');
  assert.ok(r._ext?.state?.areaLights && r._ext.state.areaLights.count === 1, 'TDR recovery must replay active AreaLights');
  r.render(CAM, 0.2, { force: true });
  assert.deepEqual(log.errors, [], 'zero WebGPU validation errors after TDR recovery replay');
  r.dispose();
});

// ============================================================================
// TEST 5: Live Rust Naga 31.0.1 Validation Across ALL 23 Wave 3 WGSL Shaders
// ============================================================================
test('5. All 23 new & modified Wave 3 WGSL shaders validate cleanly in live Rust Naga 31.0.1 (0 errors)', () => {
  const shaders = [
    ['composite_agx_autoexp', COMPOSITE_AGX_WGSL],
    ['froxel_inject', FROXEL_INJECT_WGSL],
    ['froxel_integrate', FROXEL_INTEGRATE_WGSL],
    ['froxel_apply', FROXEL_APPLY_WGSL],
    ['bokeh_dof', BOKEH_DOF_WGSL],
    ['dof_composite', DOF_COMPOSITE_WGSL],
    ['decal_overlay', DECAL_OVERLAY_WGSL],
    ['ltc_area_overlay', LTC_AREA_OVERLAY_WGSL],
    ['auto_exposure', AUTO_EXPOSURE_WGSL],
    ['jfa_seed', JFA_SEED_WGSL],
    ['jfa_step', JFA_STEP_WGSL],
    ['jfa_outline', JFA_OUTLINE_WGSL],
    ['vsm_resolve', buildVsmResolveWgsl(VSM_SAMPLE_INCLUDE_WGSL)],
    ['rvt_shade', buildRvtShadeWgsl(RVT_SAMPLE_INCLUDE_WGSL)],
    ['taau', TAAU_WGSL],
    ['rcas', RCAS_WGSL],
    ['sgsr2_convert', SGSR2_WGSL],
    ['sgsr2_upscale', SGSR2_UPSCALE_WGSL],
    ['xegtao_prefilter', XEGTAO_PREFILTER_WGSL],
    ['xegtao_main', XEGTAO_MAIN_WGSL],
    ['xegtao_ao_frag', XEGTAO_AO_ONLY_FRAG_WGSL],
    ['xegtao_denoise', XEGTAO_DENOISE_WGSL],
    ['xegtao_denoise_ao_frag', XEGTAO_DENOISE_AO_FRAG_WGSL],
  ];
  assert.equal(shaders.length, 23);

  const nagaBin = findNagaFuzzer();
  if (!nagaBin) return; // Portable in CI without prebuilt naga-fuzzer binary; always runs when NAGA_FUZZER_BIN is set!

  const payload = { shaders: shaders.map(([id, code]) => ({ id, shader_name: id, lang: 'wgsl', code })) };
  const res = spawnSync(nagaBin, ['-'], { input: JSON.stringify(payload), encoding: 'utf8' });
  assert.equal(res.status, 0, `Naga 31.0.1 exited ${res.status}: ${res.stderr || res.stdout}`);
  const parsed = JSON.parse(res.stdout);
  const failed = parsed.summary?.failed ?? parsed.failed;
  const passed = parsed.summary?.passed ?? parsed.passed;
  const bad = (parsed.results ?? []).filter((x) => !x.ok);
  assert.equal(failed, 0, `Wave 3 WGSL shaders failed Naga 31.0.1:\n${JSON.stringify(bad, null, 2)}`);
  assert.equal(passed, shaders.length, `all ${shaders.length} Wave 3 WGSL shaders must validate in Naga 31.0.1`);
});
