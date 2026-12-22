import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log, devices, makeDevice } from './helpers/fake-gpu.mjs';
import { createScene, geom, packCompactScatter } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { bindPipelineGroups23, Pipelines } from '../src/gpu/pipelines.mjs';
import { traitBits } from '../src/gpu/pbr-include.mjs';

const CAM = { pos: [0, 3, 10], target: [0, 0, 0], fovY: 48 };

function makeCheckerCookie(size = 8) {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const v = ((x + y) & 1) ? 255 : 40;
      const o = (y * size + x) * 4;
      data[o] = v; data[o + 1] = v; data[o + 2] = v; data[o + 3] = 255;
    }
  }
  return { width: size, height: size, data };
}

function makePatternedLight(cookie = makeCheckerCookie()) {
  return {
    type: 'spot',
    pos: [0, 6, 4],
    dir: [0, -1, -0.5],
    outerCone: Math.PI / 4,
    intensity: 20,
    cookie,
  };
}

function makeWaterScene(lights = []) {
  const sc = createScene();
  sc.add('ground', geom.bevelBox(4, 0.5, 4, 0), { color: '#7a8a9a', roughness: 0.6 }, { pos: [0, 0.5, 0] });
  sc.add('sea', geom.plane(30, 30, 4, 4), { color: '#0c5268', roughness: 0.05, layer: 'water' }, { pos: [0, 0, 0], layer: 'water' });
  sc.lights = lights;
  return sc;
}

function makeSkinnedBox(size = 0.8) {
  const m = geom.bevelBox(size, size, size, 0);
  const vc = m.positions.length / 3;
  m.joints = new Uint16Array(vc * 4);
  m.weights = new Float32Array(vc * 4);
  for (let i = 0; i < vc; i++) m.weights[i * 4] = 1;
  return m;
}

function makeSlowCompileGate(device) {
  const orig = device.createRenderPipelineAsync.bind(device);
  let paused = false;
  const pending = [];
  device.createRenderPipelineAsync = (desc) => {
    if (!paused) return orig(desc);
    return new Promise((resolve, reject) => {
      pending.push({ desc, resolve: () => orig(desc).then(resolve, reject) });
    });
  };
  return {
    pause() { paused = true; },
    count() { return pending.length; },
    async flush() {
      paused = false;
      while (pending.length) {
        const batch = pending.splice(0, pending.length);
        await Promise.all(batch.map((p) => p.resolve()));
      }
    },
  };
}

test('1.1a: water with a patterned (cookie) lamp preserves @group(2) water bind group with zero rejected frames', async () => {
  install();
  log.errors.length = 0; log.calls.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  await r.setScene(makeWaterScene([makePatternedLight()]));
  r.render(CAM, 0.1, { force: true });
  await r._pipes.idle();
  r.render(CAM, 0.15, { force: true });
  await r._pipes.idle();
  log.errors.length = 0; log.calls.length = 0;

  r.render(CAM, 0.2, { force: true });
  assert.deepEqual(log.errors, [], 'water + patterned lamp must have zero WebGPU validation errors');

  const waterDraw = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_water');
  assert.ok(waterDraw, 'water draw call was recorded');
  assert.equal(waterDraw.groups[2], r._bg.water, 'water keeps bg.water at @group(2) (never overwritten by bg.empty)');

  const opaqueDraw = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_pbr');
  assert.ok(opaqueDraw, 'opaque draw call was recorded');
  assert.equal(opaqueDraw.groups[2], r._bg.empty, 'opaque mesh with @group(3) binds bg.empty at @group(2)');
  assert.equal(opaqueDraw.groups[3], r._bg.lightExt, 'opaque mesh binds lightExt at @group(3)');

  r.dispose();
});

test('1.1b: removing a patterned lamp while shaders compile slowly keeps cached @group(3) until new pipelines finish (zero errors)', async () => {
  install();
  log.errors.length = 0; log.calls.length = 0;
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];
  const sc = createScene();
  sc.add('ground', geom.bevelBox(4, 0.5, 4, 0), { color: '#7a8a9a', roughness: 0.6 }, { pos: [0, 0.5, 0] });
  sc.lights = [makePatternedLight()];
  await r.setScene(sc);
  await r._pipes.idle();
  r.render(CAM, 0.1, { force: true });
  await r._pipes.idle();
  r.render(CAM, 0.2, { force: true });
  assert.deepEqual(log.errors, [], 'initial patterned-lamp frame is clean');

  // Gate async shader compiles, then remove the patterned lamp
  const gate = makeSlowCompileGate(dev);
  gate.pause();
  log.errors.length = 0; log.calls.length = 0;
  r.setLights([]);

  // Render while the no-LIGHT_EXT pipeline is still compiling asynchronously
  r.render(CAM, 0.3, { force: true });
  await Promise.resolve();
  assert.deepEqual(log.errors, [], 'zero rejected frames while removing patterned lamp during slow compile');
  assert.ok(gate.count() > 0, 'removing patterned lamp queued an async pipeline compile');

  const midOpaque = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint?.startsWith('fs_pbr'));
  assert.ok(midOpaque, 'fallback opaque pipeline still draws during slow compile');
  assert.equal(midOpaque.groups[3]?.layout, midOpaque.pipeline.d.layout.bindGroupLayouts[3], 'fallback pipeline receives matching @group(3) bind group');

  // Finish slow compiles and render again
  await gate.flush();
  await r._pipes.idle();
  log.errors.length = 0; log.calls.length = 0;
  r.render(CAM, 0.4, { force: true });
  assert.deepEqual(log.errors, [], 'zero rejected frames after no-LIGHT_EXT pipeline finishes compiling');

  const afterOpaque = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint?.startsWith('fs_pbr'));
  assert.ok(afterOpaque, 'new no-LIGHT_EXT opaque pipeline draws');
  assert.equal(afterOpaque.pipeline.d.layout.bindGroupLayouts.length, 2, 'opaque pipeline returned to 2-group layout');

  r.dispose();
});

test('1.1c: adding a patterned lamp while shaders compile slowly preserves water @group(2) and produces zero rejected frames', async () => {
  install();
  log.errors.length = 0; log.calls.length = 0;
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];
  await r.setScene(makeWaterScene([]));
  await r._pipes.idle();
  r.render(CAM, 0.1, { force: true });
  await r._pipes.idle();
  r.render(CAM, 0.2, { force: true });
  assert.deepEqual(log.errors, [], 'initial non-patterned water frame is clean');

  // Pause async shader compiles, then add a patterned lamp
  const gate = makeSlowCompileGate(dev);
  gate.pause();
  log.errors.length = 0; log.calls.length = 0;
  r.setLights([makePatternedLight()]);

  // First render triggers lazy LightCookieSystem load; wait until light-cookies module & traits update (before async pipeline resolves)
  r.render(CAM, 0.3, { force: true });
  assert.deepEqual(log.errors, [], 'zero errors while light-cookies module loads');

  // Let microtasks run so loadLightCookiesOp installs injector, syncs bg.lightExt, and queues the paused pipeline compile
  for (let i = 0; i < 20 && gate.count() === 0; i++) await new Promise((res) => setTimeout(res, 5));
  assert.ok(r._lightCookies && r._bg.lightExt, 'LightCookieSystem loaded and built bg.lightExt');
  assert.ok(gate.count() > 0, 'adding patterned lamp queued an async pipeline compile');

  // Render WHILE the new LIGHT_EXT pipeline is still compiling
  log.errors.length = 0; log.calls.length = 0;
  r.render(CAM, 0.4, { force: true });
  assert.deepEqual(log.errors, [], 'zero rejected frames while adding patterned lamp during slow compile');
  const midWater = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_water');
  assert.ok(midWater, 'water draws during slow patterned-lamp compile');
  assert.equal(midWater.groups[2], r._bg.water, 'water keeps bg.water at @group(2) during slow compile');

  // Release slow compiles and render again
  await gate.flush();
  await r._lightCookiesLoading;
  await r._pipes.idle();
  log.errors.length = 0; log.calls.length = 0;
  r.render(CAM, 0.5, { force: true });
  assert.deepEqual(log.errors, [], 'zero rejected frames after patterned-lamp pipeline finishes compiling');

  const finalOpaque = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_pbr');
  const finalWater = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_water');
  assert.ok(finalOpaque && finalWater, 'both opaque and water draw after compile completes');
  assert.equal(finalOpaque.groups[3], r._bg.lightExt, 'opaque pipeline uses lightExt at @group(3)');
  assert.equal(finalWater.groups[2], r._bg.water, 'water still uses bg.water at @group(2)');

  r.dispose();
});

test('1.1d: pipeline skips draw cleanly when its required @group(3) layout has no valid bind group, and distinguishes lightExt / domVis / lxDomVis layouts', async () => {
  install();
  log.errors.length = 0; log.calls.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  await r.setScene(makeWaterScene([makePatternedLight()]));
  r.render(CAM, 0.1, { force: true });
  await r._pipes.idle();
  r.render(CAM, 0.15, { force: true });
  await r._pipes.idle();

  // Destroy LightCookieSystem while keeping LIGHT_EXT pipeline active -> must skip opaque draw cleanly instead of binding missing/destroyed group 3
  const gate = makeSlowCompileGate(r.device);
  gate.pause();
  r._lightCookies.destroy();
  r._bg.lightExt = null;
  log.errors.length = 0; log.calls.length = 0;

  r.render(CAM, 0.2, { force: true });
  assert.deepEqual(log.errors, [], 'missing/destroyed @group(3) skips draw cleanly with zero WebGPU errors');
  const badOpaque = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_pbr');
  assert.equal(badOpaque, undefined, 'opaque draw needing missing lightExt layout was skipped');
  const waterDraw = log.calls.find((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_water');
  assert.ok(waterDraw, 'water (no @group(3) needed) still drew cleanly');

  await gate.flush();
  r.dispose();
});

test('1.1e: scatter (HDR + direct), SSSS, and PreSkin bind exact @group(2)/@group(3) with zero errors across patterned-lamp add/remove', async () => {
  install();
  log.errors.length = 0; log.calls.length = 0;
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const dev = devices[beforeDev];

  // Build scene with scatter layer + SSSS head + skinned mesh (PreSkin) + water + patterned lamp
  const sc = makeWaterScene([makePatternedLight()]);
  sc.skins.push({ id: 'sk0', jointCount: 2, jointMatrices: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]) });
  sc.add('head', geom.sphere(0.5, 10, 8), { color: '#d8a890', roughness: 0.45, ssss: true }, { pos: [-2, 1, 0] });
  sc.objects.push({ id: 'rigged', mesh: makeSkinnedBox(0.6), skinIndex: 0, pos: [0, 1, -2], material: { color: '#99aacc', roughness: 0.5 } });
  const scatterRecs = packCompactScatter([{ pos: [2, 0.2, 0], scale: 1 }, { pos: [2.5, 0.2, 0.5], scale: 1 }]);
  sc.addScatter('tufts', geom.bevelBox(0.2, 0.4, 0.2, 0), { color: '#4d7c3f', roughness: 0.8 }, scatterRecs, 2);
  await r.setScene(sc);
  await r.setPreSkin(true);
  await r._pipes.idle();
  r.render(CAM, 0.1, { force: true });
  await r._pipes.idle();
  log.errors.length = 0;
  r.render(CAM, 0.2, { force: true });
  assert.deepEqual(log.errors, [], 'HDR scatter + SSSS + PreSkin + water + patterned lamp render cleanly');

  // Remove patterned lamp while shader compiles are paused
  const gate = makeSlowCompileGate(dev);
  gate.pause();
  r.setLights([]);
  log.errors.length = 0;
  r.render(CAM, 0.3, { force: true });
  assert.deepEqual(log.errors, [], 'HDR scatter + SSSS + PreSkin + water stay error-free while removing patterned lamp during slow compile');

  await gate.flush();
  await r._pipes.idle();
  log.errors.length = 0;
  r.render(CAM, 0.4, { force: true });
  assert.deepEqual(log.errors, [], 'HDR scatter + SSSS + PreSkin + water stay error-free after compile completes');

  r.dispose();

  // Direct-to-swapchain scatter path with patterned lamp + slow removal
  log.errors.length = 0;
  const beforeDev2 = devices.length;
  const r2 = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false, ssr: false, taa: false });
  await r2.init(canvas(160, 90), { width: 160, height: 90 });
  const dev2 = devices[beforeDev2];
  const sc2 = createScene();
  sc2.add('cube', geom.bevelBox(1, 1, 1, 0), { color: '#cccccc', roughness: 0.5 }, { pos: [0, 0.5, 0] });
  const directRecs = packCompactScatter([{ pos: [1.5, 0.2, 0], scale: 1 }]);
  sc2.addScatter('direct-tufts', geom.bevelBox(0.2, 0.4, 0.2, 0), { color: '#4d7c3f', roughness: 0.8 }, directRecs, 1);
  sc2.lights = [makePatternedLight()];
  await r2.setScene(sc2);
  await r2._pipes.idle();
  r2.render(CAM, 0.1, { force: true });
  await r2._pipes.idle();
  log.errors.length = 0;
  r2.render(CAM, 0.2, { force: true });
  assert.deepEqual(log.errors, [], 'direct scatter + patterned lamp render cleanly');

  const gate2 = makeSlowCompileGate(dev2);
  gate2.pause();
  r2.setLights([]);
  log.errors.length = 0;
  r2.render(CAM, 0.3, { force: true });
  assert.deepEqual(log.errors, [], 'direct scatter stays error-free while removing patterned lamp during slow compile');

  await gate2.flush();
  r2.dispose();
});

test('1.1f: Pipelines records exact @group(3) layout on each pipeline (lightExt vs domVis vs lxDomVis)', () => {
  const dev = makeDevice();
  const pipes = new Pipelines(dev, { msaa: 1, swapFormat: 'bgra8unorm' });
  const F = GPUShaderStage.FRAGMENT;
  pipes.layouts.domVis = dev.createBindGroupLayout({ label: 'dom-vis', entries: [{ binding: 4, visibility: F, buffer: { type: 'uniform' } }] });
  pipes.layouts.lxDomVis = dev.createBindGroupLayout({
    label: 'lx-dom-vis',
    entries: [
      { binding: 0, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: F, buffer: { type: 'uniform' } },
    ],
  });
  pipes.setLightExtInjector((c) => `${c}\n// lx`);
  pipes.setSunVisInjector((c) => `${c}\n// sv`);

  const lxBit = traitBits({ LIGHT_EXT: true });
  pipes.traits = 0;
  pipes.setSunVisActive(false);
  const pPlain = pipes.get('pO');
  assert.equal(pipes.group3LayoutOf(pPlain), null, 'plain pO records null @group(3) layout');

  pipes.traits = lxBit;
  pipes.setSunVisActive(false);
  const pLx = pipes.get('pO');
  assert.equal(pipes.group3LayoutOf(pLx), pipes.layouts.lightExt, 'LIGHT_EXT pO records layouts.lightExt');

  pipes.traits = 0;
  pipes.setSunVisActive(true);
  const pDom = pipes.get('pO');
  assert.equal(pipes.group3LayoutOf(pDom), pipes.layouts.domVis, 'sunVis-only pO records layouts.domVis');

  pipes.traits = lxBit;
  pipes.setSunVisActive(true);
  const pBoth = pipes.get('pO');
  assert.equal(pipes.group3LayoutOf(pBoth), pipes.layouts.lxDomVis, 'LIGHT_EXT + sunVis pO records layouts.lxDomVis');

  // Exact per-layout matching: lxDomVis pipeline skips draw when only lightExt or domVis exists, binds only lxDomVis
  const emptyBg = dev.createBindGroup({ layout: pipes.layouts.empty, entries: [] });
  const fakeBuf = dev.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM });
  const fakeTex = dev.createTexture({ size: [4, 4, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const fakeSmp = dev.createSampler();
  const lxBg = dev.createBindGroup({
    layout: pipes.layouts.lightExt,
    entries: [
      { binding: 0, resource: { buffer: fakeBuf } },
      { binding: 1, resource: { buffer: fakeBuf } },
      { binding: 2, resource: fakeTex.createView({ dimension: '2d-array' }) },
      { binding: 3, resource: fakeSmp },
    ],
  });
  const domBg = dev.createBindGroup({ layout: pipes.layouts.domVis, entries: [{ binding: 4, resource: { buffer: fakeBuf } }] });
  const bothBg = dev.createBindGroup({
    layout: pipes.layouts.lxDomVis,
    entries: [
      { binding: 0, resource: { buffer: fakeBuf } },
      { binding: 4, resource: { buffer: fakeBuf } },
    ],
  });
  pipes.rememberGroup3(pipes.layouts.lightExt, lxBg);
  pipes.rememberGroup3(pipes.layouts.domVis, domBg);

  const bound = [];
  const recPass = { setBindGroup(i, bg) { bound.push([i, bg]); } };
  assert.equal(bindPipelineGroups23(recPass, pipes, pBoth, null, emptyBg, (l) => pipes.getCachedGroup3(l)), false, 'lxDomVis pipeline skips when only lightExt/domVis are cached');
  assert.equal(bound.length, 0, 'skipped draw binds nothing');

  pipes.rememberGroup3(pipes.layouts.lxDomVis, bothBg);
  assert.equal(bindPipelineGroups23(recPass, pipes, pBoth, null, emptyBg, (l) => pipes.getCachedGroup3(l)), true, 'lxDomVis pipeline binds once exact lxDomVis group exists');
  assert.deepEqual(bound, [[2, emptyBg], [3, bothBg]], 'binds empty @group(2) + exact lxDomVis @group(3)');
});
