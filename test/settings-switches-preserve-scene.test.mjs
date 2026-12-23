// Stage 1 Item 1.2 (Fixes F2, F52, rest of F7):
// Settings switches (`setMsaaCount`, `setTAA`, first runtime `stencil` or `ssss` material,
// and `setToneMapping('extended')` <-> SDR) must preserve every live effect (froxel fog,
// area lights, decals, DoF, DDGI bounced light, planar mirrors, lamp patterns) as observed
// in the ACTUAL drawn render passes and bind groups (not merely `r._live`), with zero
// fake-GPU validation errors and zero VRAM leaks on dispose().
import test from 'node:test';
import assert from 'node:assert/strict';
import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';

install();

const CAMERA = { eye: [0, 1.8, 6], target: [0, 0.5, 0] };
const COOKIE_IMG = { rgba: new Uint8Array(16 * 16 * 4).fill(220), width: 16, height: 16 };

function snapshotFrame(r, mirrorHandle, time) {
  log.calls.length = 0;
  log.errors.length = 0;
  assert.equal(r.render(CAMERA, time, { force: true }), true, 'render() should execute');
  const calls = [...log.calls];
  const passLabels = new Set(calls.map((c) => c.pass?.label).filter(Boolean));
  const entryPoints = new Set(calls.map((c) => c.pipeline?.d?.fragment?.entryPoint).filter(Boolean));

  const opaqueDraws = calls.filter((c) => c.pass?.label === 'hdr-opaque' && c.kind === 'drawIndexed');
  const mainMeshDraws = opaqueDraws.filter((c) => c.groups[0]?.entries?.some((e) => e.binding === 23));
  const ddgiBound = mainMeshDraws.some((c) => {
    const b23 = c.groups[0]?.entries?.find((e) => e.binding === 23)?.resource;
    const fc = c.pipeline?.d?.fragment?.constants;
    return Boolean(b23?.tex && b23.tex.width > 1 && !b23.tex.destroyed && fc?.G4_DDGI === 1);
  });
  const lightExtBound = mainMeshDraws.some((c) => {
    const g3 = c.groups[3];
    const fc = c.pipeline?.d?.fragment?.constants;
    const hasLxBindings = Boolean(g3?.entries?.some((e) => e.binding === 0) && g3.entries.some((e) => e.binding === 2));
    return Boolean(g3 && hasLxBindings && fc?.G4_LIGHT_EXT === 1);
  });
  const areaLightsBound = mainMeshDraws.some((c) => {
    const g3 = c.groups[3];
    return Boolean(g3 && g3.entries?.some((e) => e.binding === 9));
  });
  const decalsBound = mainMeshDraws.some((c) => {
    const b11 = c.groups[3]?.entries?.find((e) => e.binding === 11);
    const code = c.pipeline?.d?.fragment?.module?.code || '';
    return Boolean(b11?.resource?.buffer && !b11.resource.buffer.destroyed && code.includes('fn g4ApplyDecals('));
  });
  const mirrorTex = mirrorHandle?.texture ?? null;
  const mirrorRendered = Boolean(
    mirrorTex && !mirrorTex.destroyed && calls.some((c) => c.pass?.colorAttachments?.some((a) => a?.view?.tex === mirrorTex)),
  );
  const mirrorSampled = Boolean(
    mirrorTex && !mirrorTex.destroyed && opaqueDraws.some((c) => c.groups[2]?.entries?.some((e) => e.resource?.tex === mirrorTex)),
  );
  const compositeCall = calls.filter((c) => (c.pass?.label === 'post-composite' || c.pass?.label === 'post-taa-composite') && c.pass?.colorAttachments?.some((a) => a?.view?.tex?._canvasCtx)).at(-1);
  const compositeTargetFmt = compositeCall?.pipeline?.d?.fragment?.targets?.at(-1)?.format ?? null;
  const compositePassFmt = compositeCall?.pass?.colorAttachments?.at(-1)?.view?.tex?.format ?? null;

  return {
    errors: [...log.errors],
    hasFroxelFog: passLabels.has('post-froxel-apply') && entryPoints.has('fs_froxel_apply'),
    hasAreaLights: areaLightsBound && !passLabels.has('post-area-lights'),
    hasDecals: decalsBound && !passLabels.has('post-decals'),
    hasDoF: passLabels.has('post-dof-composite') && entryPoints.has('fs_dof_comp'),
    hasDdgi: ddgiBound,
    hasMirrorPass: mirrorRendered,
    hasMirrorBind: mirrorSampled,
    hasLightExt: lightExtBound,
    hasSsss: passLabels.has('ssss-diffuse-prepass') && passLabels.has('ssss-blur-h') && passLabels.has('ssss-blur-v-comp'),
    compositeTargetFmt,
    compositePassFmt,
    passLabels: [...passLabels].sort(),
  };
}

function assertEffectsMatch(snap, baseline, label, { expectSwapFormat = null, expectSsss = false } = {}) {
  assert.deepEqual(snap.errors, [], `${label}: zero WebGPU validation errors (got: ${snap.errors.join('; ')})`);
  assert.equal(snap.hasFroxelFog, baseline.hasFroxelFog, `${label}: froxel fog pass preserved`);
  assert.equal(snap.hasAreaLights, baseline.hasAreaLights, `${label}: area lights pass preserved`);
  assert.equal(snap.hasDecals, baseline.hasDecals, `${label}: decals pass preserved`);
  assert.equal(snap.hasDoF, baseline.hasDoF, `${label}: DoF composite pass preserved`);
  assert.equal(snap.hasDdgi, baseline.hasDdgi, `${label}: DDGI bounced light bind group & shader trait preserved`);
  assert.equal(snap.hasMirrorPass, baseline.hasMirrorPass, `${label}: planar mirror reflection pass preserved`);
  assert.equal(snap.hasMirrorBind, baseline.hasMirrorBind, `${label}: planar mirror live reflTex bind group preserved`);
  assert.equal(snap.hasLightExt, baseline.hasLightExt, `${label}: lamp pattern (@group(3) lightExt) bind group & trait preserved`);
  if (expectSsss) assert.equal(snap.hasSsss, true, `${label}: SSSS skin passes active`);
  if (expectSwapFormat) {
    assert.equal(snap.compositePassFmt, expectSwapFormat, `${label}: canvas pass uses ${expectSwapFormat}`);
    assert.equal(snap.compositeTargetFmt, expectSwapFormat, `${label}: composite pipeline targets ${expectSwapFormat}`);
  }
}

async function openLoadedScene({ msaa = 4 } = {}) {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa, ssao: false, ssgi: false, ssr: false, taa: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];

  const scene = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  scene.add('floor', geom.plane(10, 10), { color: '#777777', roughness: 0.7 });
  scene.add('hero', geom.bevelBox(1, 1, 1), { color: '#cc8844', roughness: 0.4 }, { pos: [0, 0.5, 0] });
  scene.addLight({
    type: 'spot', pos: [0, 4, 2], dir: [0, -1, -0.3], color: '#ffffff', intensity: 8, outerCone: 0.6,
    cookie: COOKIE_IMG,
  });

  await r.setScene(scene);
  await r.setFroxelFog({ enabled: true, density: 0.04 });
  await r.setAreaLights([{ type: 'rect', pos: [0, 3, 0], dir: [0, -1, 0], width: 2, height: 1, intensity: 4 }]);
  await r.setDecals([{ pos: [0, 0.5, 0.5], size: [1, 1, 1], color: '#ee3322' }]);
  await r.setDoF({ enabled: true, focusDistance: 5, aperture: 2.8 });
  await r.setGI('ddgi');
  const mirrorHandle = await r.addPlanarMirror('m1', { pos: [0, 0.5, -2], normal: [0, 0, 1], size: [3, 2], updateInterval: 1 });
  await r.whenReady();

  // Warm one frame so all async passes/mirror textures settle, then capture baseline.
  r.render(CAMERA, 0.01, { force: true });
  await r.whenReady();
  const baseline = snapshotFrame(r, mirrorHandle, 0.02);
  assert.deepEqual(baseline.errors, [], `baseline has zero errors, got: ${baseline.errors.join('; ')}`);
  assert.equal(baseline.hasFroxelFog, true, 'baseline draws froxel fog');
  assert.equal(baseline.hasAreaLights, true, 'baseline draws area lights');
  assert.equal(baseline.hasDecals, true, 'baseline draws decals');
  assert.equal(baseline.hasDoF, true, 'baseline draws DoF');
  assert.equal(baseline.hasDdgi, true, 'baseline binds DDGI');
  assert.equal(baseline.hasMirrorPass, true, 'baseline renders planar mirror');
  assert.equal(baseline.hasMirrorBind, true, 'baseline samples planar mirror');
  assert.equal(baseline.hasLightExt, true, 'baseline binds lightExt lamp pattern');
  return { r, dev, mirrorHandle, baseline };
}

test('Item 1.2: setMsaaCount, setTAA, runtime stencil/SSSS, and setToneMapping(extended <-> agx) preserve every drawn pass & bind group with 0 errors and 0 leaks', async () => {
  const { r, dev, mirrorHandle, baseline } = await openLoadedScene({ msaa: 4 });

  // 1. setMsaaCount(1) and back to setMsaaCount(4)
  r.setMsaaCount(1);
  await r.whenReady();
  const afterMsaa1 = snapshotFrame(r, mirrorHandle, 0.04);
  assertEffectsMatch(afterMsaa1, baseline, 'after setMsaaCount(1)', { expectSwapFormat: 'bgra8unorm' });

  r.setMsaaCount(4);
  await r.whenReady();
  const afterMsaa4 = snapshotFrame(r, mirrorHandle, 0.06);
  assertEffectsMatch(afterMsaa4, baseline, 'after setMsaaCount(4)', { expectSwapFormat: 'bgra8unorm' });

  // 2. setTAA(true) (forces 4x -> 1x rebuild) and setTAA(false)
  await r.setTAA(true);
  await r.whenReady();
  const afterTaaOn = snapshotFrame(r, mirrorHandle, 0.08);
  assertEffectsMatch(afterTaaOn, baseline, 'after setTAA(true)', { expectSwapFormat: 'bgra8unorm' });

  await r.setTAA(false);
  await r.whenReady();
  const afterTaaOff = snapshotFrame(r, mirrorHandle, 0.10);
  assertEffectsMatch(afterTaaOff, baseline, 'after setTAA(false)', { expectSwapFormat: 'bgra8unorm' });

  // 3. First runtime stencil material triggers rebuildForStencil (depth32float -> depth24plus-stencil8)
  r.addObject({
    id: 'stencil_card',
    mesh: geom.plane(1, 1),
    material: { color: '#5599ff', stencil: { compare: 'always', passOp: 'replace', reference: 2, writeMask: 0xff } },
    pos: [1.2, 0.6, 0],
  });
  await r.whenReady();
  const afterStencil = snapshotFrame(r, mirrorHandle, 0.12);
  assertEffectsMatch(afterStencil, baseline, 'after first runtime stencil material', { expectSwapFormat: 'bgra8unorm' });

  // 4. setToneMapping('extended') (bgra8unorm -> rgba16float) and back to 'agx' (rgba16float -> bgra8unorm)
  assert.equal(r.setToneMapping('extended'), true);
  await r.whenReady();
  const afterExtended = snapshotFrame(r, mirrorHandle, 0.14);
  assertEffectsMatch(afterExtended, baseline, 'after setToneMapping("extended")', { expectSwapFormat: 'rgba16float' });

  assert.equal(r.setToneMapping('agx'), true);
  await r.whenReady();
  const afterAgx = snapshotFrame(r, mirrorHandle, 0.16);
  assertEffectsMatch(afterAgx, baseline, 'after setToneMapping("agx")', { expectSwapFormat: 'bgra8unorm' });

  r.dispose();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'zero GPU memory leaked after all switches');
});

test('Item 1.2: first runtime skin (ssss: true) material triggers stencil rebuild while preserving all live effects & activating SSSS passes', async () => {
  const { r, dev, mirrorHandle, baseline } = await openLoadedScene({ msaa: 4 });

  // Add first skin material on a running scene with no prior stencil/ssss
  r.addObject({
    id: 'portrait',
    mesh: geom.sphere(0.6, 12, 8),
    material: { color: '#d8a68a', roughness: 0.4, ssss: true, ssssRadius: 0.02, ssssStrength: 1.0 },
    pos: [-1.2, 0.8, 0],
  });
  // Trigger via render() + whenReady() (the runtime path when caller does not call whenReady before first frame)
  r.render(CAMERA, 0.04, { force: true });
  await r.whenReady();
  const afterSkin = snapshotFrame(r, mirrorHandle, 0.06);
  assertEffectsMatch(afterSkin, baseline, 'after first runtime SSSS skin material', { expectSwapFormat: 'bgra8unorm', expectSsss: true });

  // Switch MSAA & extended tone mapping AFTER SSSS is active — SSSS must survive too!
  r.setMsaaCount(1);
  await r.whenReady();
  const afterSkinMsaa1 = snapshotFrame(r, mirrorHandle, 0.08);
  assertEffectsMatch(afterSkinMsaa1, baseline, 'after SSSS + setMsaaCount(1)', { expectSwapFormat: 'bgra8unorm', expectSsss: true });

  assert.equal(r.setToneMapping('extended'), true);
  await r.whenReady();
  const afterSkinExt = snapshotFrame(r, mirrorHandle, 0.10);
  assertEffectsMatch(afterSkinExt, baseline, 'after SSSS + setToneMapping("extended")', { expectSwapFormat: 'rgba16float', expectSsss: true });

  r.dispose();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'zero GPU memory leaked after SSSS switches');
});

test('Item 1.2: direct-path 4x MSAA extended <-> agx tone mapping and rapid back-to-back switches stay valid with 0 errors and 0 leaks', async () => {
  // Part A: Direct-to-swapchain 4x MSAA (rt.smv resolving into swapView) across bgra8unorm <-> rgba16float
  const beforeDirect = devices.length;
  const rd = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, ssr: false, taa: false });
  await rd.init(canvas(160, 90), { width: 160, height: 90 });
  const devDirect = devices[beforeDirect];
  const sc = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  sc.add('box', geom.bevelBox(1, 1, 1), { color: '#cc8844' });
  await rd.setScene(sc);
  await rd.whenReady();

  log.errors.length = 0; log.calls.length = 0;
  rd.render(CAMERA, 0.01, { force: true });
  assert.deepEqual(log.errors, [], 'direct 4x MSAA baseline zero errors');

  assert.equal(rd.setToneMapping('extended'), true);
  await rd.whenReady();
  log.errors.length = 0; log.calls.length = 0;
  rd.render(CAMERA, 0.02, { force: true });
  assert.deepEqual(log.errors, [], 'direct 4x MSAA after extended zero errors');
  const extDirectCall = log.calls.find((c) => c.pass?.label === 'direct-opaque');
  assert.equal(extDirectCall?.pass?.colorAttachments?.[0]?.resolveTarget?.tex?.format, 'rgba16float');
  assert.equal(extDirectCall?.pipeline?.d?.fragment?.targets?.[0]?.format, 'rgba16float');

  assert.equal(rd.setToneMapping('agx'), true);
  await rd.whenReady();
  log.errors.length = 0; log.calls.length = 0;
  rd.render(CAMERA, 0.03, { force: true });
  assert.deepEqual(log.errors, [], 'direct 4x MSAA back to agx zero errors');
  const agxDirectCall = log.calls.find((c) => c.pass?.label === 'direct-opaque');
  assert.equal(agxDirectCall?.pass?.colorAttachments?.[0]?.resolveTarget?.tex?.format, 'bgra8unorm');
  assert.equal(agxDirectCall?.pipeline?.d?.fragment?.targets?.[0]?.format, 'bgra8unorm');

  rd.dispose();
  assert.deepEqual(memory(devDirect), { buffers: 0, textures: 0, bytes: 0 }, 'direct 4x MSAA zero leaks');

  // Part B: Rapid back-to-back switches without awaiting whenReady() in between
  const { r, dev, mirrorHandle, baseline } = await openLoadedScene({ msaa: 4 });
  r.setMsaaCount(1);
  r.setToneMapping('extended');
  await r.whenReady();
  const afterRapid = snapshotFrame(r, mirrorHandle, 0.05);
  assertEffectsMatch(afterRapid, baseline, 'after rapid setMsaaCount(1) + setToneMapping("extended")', { expectSwapFormat: 'rgba16float' });
  r.dispose();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'rapid switches zero leaks');
});
