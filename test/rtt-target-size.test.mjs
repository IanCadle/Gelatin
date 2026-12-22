import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, packCompactScatter } from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { COMPOSITE_AGX_WGSL, SSAO_GEN_WGSL, SSAO_BLUR_WGSL, SSR_WGSL, SSR_BLUR_WGSL } from '../src/gpu/post-shaders.mjs';
import { GLASS_WGSL, WATER_WGSL } from '../src/gpu/trans-shaders.mjs';

const CAM = { pos: [0, 3, 9], target: [0, 1, 0], up: [0, 1, 0], fovY: 48 };

function instrumentPasses(r) {
  const dev = r.device;
  const recorded = [];
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = (ed) => {
    const enc = origEnc(ed);
    const encPasses = [];
    const origBrp = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (desc) => {
      const p = origBrp(desc);
      const ca0 = desc?.colorAttachments?.[0];
      const attTex = ca0?.resolveTarget?.tex ?? ca0?.view?.tex ?? desc?.depthStencilAttachment?.view?.tex ?? null;
      const attW = attTex?.width ?? r.width;
      const attH = attTex?.height ?? r.height;
      const isDepthOnly = !(desc?.colorAttachments?.length);
      const entry = {
        label: desc?.label ?? (isDepthOnly ? 'depth-only' : 'unnamed'),
        attTex,
        attW,
        attH,
        viewport: null,
        scissor: null,
        draws: [],
        bundles: 0,
        frameViewport: null,
        frameTimeInfo: null,
      };
      // Snapshot frame buffer bytes at pass begin (before runRtt restores main camera uniforms after r.render).
      if (r._frameBuffer?.mem) {
        const f32 = new Float32Array(r._frameBuffer.mem.slice(0, r._frameBuffer.size).buffer);
        entry.frameViewport = [f32[64], f32[65], f32[66], f32[67]];
        entry.frameTimeInfo = [f32[320], f32[321], f32[322], f32[323]];
      }
      encPasses.push(entry);
      return new Proxy(p, {
        get(t, k) {
          if (k === 'setViewport') return (x, y, w, h, mn, mx) => { entry.viewport = [x, y, w, h, mn, mx]; return t.setViewport?.(x, y, w, h, mn, mx); };
          if (k === 'setScissorRect') return (x, y, w, h) => { entry.scissor = [x, y, w, h]; return t.setScissorRect?.(x, y, w, h); };
          if (k === 'executeBundles') return (bs) => { entry.bundles += bs?.length ?? 0; return t.executeBundles?.(bs); };
          if (k === 'draw' || k === 'drawIndexed' || k === 'drawIndirect' || k === 'drawIndexedIndirect') {
            return (...a) => {
              entry.draws.push({ kind: k, args: a });
              return t[k](...a);
            };
          }
          return t[k];
        },
      });
    };
    const origFinish = enc.finish.bind(enc);
    enc.finish = () => {
      recorded.push(...encPasses);
      return origFinish();
    };
    return enc;
  };
  return {
    recorded,
    clear() { recorded.length = 0; },
    effectiveVp(e) { return e.viewport ? e.viewport.slice(0, 4) : [0, 0, e.attW, e.attH]; },
  };
}

test('1.7a: half-size mirror with 9 lamps, glass, SSAO, and contact shadows draws every HDR pass at mirror size matching u_frame.viewport', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: true, ssgi: false, contactShadows: true, shadows: false });
  await r.init(canvas(640, 360), { width: 640, height: 360 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0.25 });
  sc.add('floor', geom.plane(16, 16), { color: '#777777', roughness: 0.7 }, { pos: [0, 0, 0] });
  sc.add('pillar', geom.bevelBox(1.2, 3.0, 1.2), { color: '#cc5533', roughness: 0.4 }, { pos: [-2, 1.5, -1] });
  sc.add('pane', geom.bevelBox(2.0, 2.0, 0.15), { color: '#ddeeff', layer: 'glass', transmission: 0.9, ior: 1.5, roughness: 0.05 }, { pos: [1.5, 1.2, 1.0] });
  for (let i = 0; i < 9; i++) {
    sc.addLight({ type: 'point', pos: [-4 + i, 3.2, (i % 3) - 1], color: [1, 0.9, 0.8], intensity: 6, range: 12 });
  }
  await r.setScene(sc);
  const mirror = await r.addPlanarMirror('floorMirror', { pos: [0, 0.01, 0], normal: [0, 1, 0], size: [10, 10], resolutionScale: 0.5, format: 'rgba16float' });
  await r.whenReady();
  // Warm frame so Z-prepass / post pipelines are compiled and mirror texture is created.
  r.render(CAM, 0.016, { force: true });
  await r._cullerLoading;
  await r.whenReady();
  r.render(CAM, 0.032, { force: true });
  await new Promise((res) => setTimeout(res, 10));
  r.render(CAM, 0.040, { force: true });
  await new Promise((res) => setTimeout(res, 10));

  const spy = instrumentPasses(r);
  log.errors.length = 0;
  const memBefore = memory(r.device);
  r.render(CAM, 0.048, { force: true });
  const memAfter = memory(r.device);

  assert.equal(mirror.texture.width, 320, 'half-size mirror width is 320');
  assert.equal(mirror.texture.height, 180, 'half-size mirror height is 180');

  // Split passes into mirror capture (up to post-composite targeting mirror.texture) and main frame (after).
  const compIdx = spy.recorded.findIndex((p) => p.label === 'post-composite' && p.attTex === mirror.texture);
  assert.ok(compIdx > 0, 'mirror capture ran full HDR graph and composited into mirror.texture');
  const mirrorPasses = spy.recorded.slice(0, compIdx + 1);
  const mainPasses = spy.recorded.slice(compIdx + 1);

  const zPre = mirrorPasses.find((p) => p.attTex === r._rt.d && p.label !== 'hdr-opaque' && (p.draws.length > 0 || p.bundles > 0));
  const opaque = mirrorPasses.find((p) => p.label === 'hdr-opaque');
  const depthRes = mirrorPasses.find((p) => p.label === 'depth-resolve');
  const contact = mirrorPasses.find((p) => p.label === 'contact-shadow');
  const ssaoGen = mirrorPasses.find((p) => p.label === 'ssao-gen');
  const ssaoB0 = mirrorPasses.find((p) => p.label === 'ssao-blur-0');
  const ssaoB1 = mirrorPasses.find((p) => p.label === 'ssao-blur-1');
  const trans = mirrorPasses.find((p) => p.label === 'hdr-transparent');
  const comp = mirrorPasses[compIdx];

  assert.ok(zPre, '9-lamp mirror capture runs Z-prepass');
  assert.equal(contact, undefined, '6.3: obsolete fullscreen contact-shadow pass must not run in mirror captures');
  assert.ok(opaque && depthRes && ssaoGen && ssaoB0 && ssaoB1 && trans && comp, 'all HDR passes ran during mirror capture');

  for (const [name, p] of [
    ['z-prepass', zPre],
    ['hdr-opaque', opaque],
    ['depth-resolve', depthRes],
    ['hdr-transparent', trans],
    ['post-composite', comp],
  ]) {
    const vp = spy.effectiveVp(p);
    assert.deepEqual(vp, [0, 0, 320, 180], `${name} must draw into [0, 0, 320, 180] (got ${JSON.stringify(vp)})`);
    assert.deepEqual(p.frameViewport.slice(0, 2), [320, 180], `${name} u_frame.viewport must match drawn area [320, 180]`);
    assert.ok(Math.abs(p.frameViewport[2] - 1 / 320) < 1e-6 && Math.abs(p.frameViewport[3] - 1 / 180) < 1e-6, `${name} invViewport matches 1/320, 1/180`);
    assert.ok(Math.abs(p.frameTimeInfo[2] - 0.5) < 1e-5 && Math.abs(p.frameTimeInfo[3] - 0.5) < 1e-5, `${name} u_frame.timeInfo.zw must be [0.5, 0.5]`);
  }

  for (const [name, p] of [['ssao-gen', ssaoGen], ['ssao-blur-0', ssaoB0], ['ssao-blur-1', ssaoB1]]) {
    const vp = spy.effectiveVp(p);
    assert.deepEqual(vp, [0, 0, 160, 90], `${name} must draw at half mirror size [0, 0, 160, 90] (got ${JSON.stringify(vp)})`);
    assert.deepEqual(p.frameViewport.slice(0, 2), [320, 180], `${name} u_frame.viewport matches full mirror size [320, 180]`);
  }

  // Main frame immediately after mirror capture must draw at full 640x360 with timeInfo.zw = [1, 1].
  const mainOpaque = mainPasses.find((p) => p.label === 'hdr-opaque');
  const mainTrans = mainPasses.find((p) => p.label === 'hdr-transparent');
  assert.ok(mainOpaque && mainTrans, 'main frame ran opaque and transparent passes');
  assert.deepEqual(spy.effectiveVp(mainOpaque), [0, 0, 640, 360], 'main hdr-opaque draws at full 640x360');
  assert.deepEqual(mainOpaque.frameViewport.slice(0, 2), [640, 360], 'main u_frame.viewport is [640, 360]');
  assert.deepEqual(mainOpaque.frameTimeInfo.slice(2, 4), [1, 1], 'main u_frame.timeInfo.zw is [1, 1]');

  // Glass and water shaders must scale opqTex UVs by active sub-rect scale (u_frame.timeInfo.zw).
  assert.ok(GLASS_WGSL.includes('trOpqUv(') && !GLASS_WGSL.includes('textureSampleLevel(opqTex,linS,ruG,'), 'GLASS_WGSL scales opqTex UVs into rendered sub-rect');
  assert.ok(WATER_WGSL.includes('trOpqUv(') && !WATER_WGSL.includes('textureSampleLevel(opqTex,linS,finalUv,'), 'WATER_WGSL scales opqTex UVs into rendered sub-rect');

  assert.deepEqual(log.errors, [], 'strict fake-gpu reports zero errors');
  assert.equal(memAfter.bytes, memBefore.bytes, 'steady-state mirror frame leaks zero GPU bytes');
  mirror.dispose();
  r.dispose();
});

test('1.7b: small probes (< 0.5x canvas) and oversized HDR renderToTexture keep drawn viewport strictly equal to u_frame.viewport and legal in WebGPU', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: true, ssgi: false, shadows: false });
  await r.init(canvas(640, 360), { width: 640, height: 360 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0.25 });
  sc.add('box', geom.bevelBox(1, 1, 1), { color: '#4488cc', roughness: 0.4 }, { pos: [0, 1, 0] });
  sc.add('glass', geom.bevelBox(1, 1, 0.2), { color: '#eef', layer: 'glass', transmission: 0.85, ior: 1.45 }, { pos: [0, 1, 2] });
  await r.setScene(sc);
  await r.whenReady();
  r.render(CAM, 0.016, { force: true });
  await r.whenReady();

  // Post shaders must NOT floor dSc at 0.5, so 128x128 probes on 640x360 (0.2x) sample the exact rendered region.
  for (const [label, wgsl] of [
    ['COMPOSITE_AGX_WGSL', COMPOSITE_AGX_WGSL],
    ['SSAO_GEN_WGSL', SSAO_GEN_WGSL],
    ['SSAO_BLUR_WGSL', SSAO_BLUR_WGSL],
    ['SSR_WGSL', SSR_WGSL],
    ['SSR_BLUR_WGSL', SSR_BLUR_WGSL],
  ]) {
    assert.ok(!wgsl.includes('max(u_frame.timeInfo.zw,vec2f(0.5))'), `${label} must not clamp dSc up to 0.5 for small captures/probes`);
  }

  const spy = instrumentPasses(r);
  log.errors.length = 0;

  // 1) 128x128 cubemap probe on 640x360 canvas -> scale [0.2, 0.3556].
  const cube = r.renderToCubemap([0, 2, 0], 0.032, { size: 128, format: 'rgba16float', mipmaps: false, pmrem: false });
  assert.ok(cube && cube.size === 128);
  const cubeOpaques = spy.recorded.filter((p) => p.label === 'hdr-opaque');
  const cubeTrans = spy.recorded.filter((p) => p.label === 'hdr-transparent');
  const cubeSsao = spy.recorded.filter((p) => p.label === 'ssao-gen');
  assert.equal(cubeOpaques.length, 6, 'all 6 cubemap faces ran hdr-opaque');
  assert.equal(cubeTrans.length, 6, 'all 6 cubemap faces ran hdr-transparent');
  for (const p of [...cubeOpaques, ...cubeTrans]) {
    assert.deepEqual(spy.effectiveVp(p), [0, 0, 128, 128], `${p.label} draws at probe size [0, 0, 128, 128]`);
    assert.deepEqual(p.frameViewport.slice(0, 2), [128, 128], `${p.label} u_frame.viewport is [128, 128]`);
    assert.ok(Math.abs(p.frameTimeInfo[2] - 128 / 640) < 1e-5 && Math.abs(p.frameTimeInfo[3] - 128 / 360) < 1e-5, `${p.label} timeInfo.zw is [128/640, 128/360]`);
  }
  for (const p of cubeSsao) {
    assert.deepEqual(spy.effectiveVp(p), [0, 0, 64, 64], 'probe ssao-gen draws at [0, 0, 64, 64]');
  }
  cube.destroy();

  // 2) Oversized HDR renderToTexture (512x512 on 640x360 canvas -> clamped to 512x360 inside rt.* so viewport never exceeds attachment height 360!).
  spy.clear();
  const big = r.renderToTexture(CAM, 0.048, { width: 512, height: 512, format: 'rgba16float' });
  assert.ok(big && big.width === 512 && big.height === 512);
  const bigOpaque = spy.recorded.find((p) => p.label === 'hdr-opaque');
  const bigTrans = spy.recorded.find((p) => p.label === 'hdr-transparent');
  const bigComp = spy.recorded.find((p) => p.label === 'post-composite');
  assert.ok(bigOpaque && bigTrans && bigComp);
  for (const p of [bigOpaque, bigTrans]) {
    const vp = spy.effectiveVp(p);
    assert.deepEqual(vp, [0, 0, 512, 360], `${p.label} clamps HDR viewport inside 640x360 attachment`);
    assert.ok(vp[0] + vp[2] <= p.attW && vp[1] + vp[3] <= p.attH, `${p.label} viewport fits within attachment`);
    assert.deepEqual(p.frameViewport.slice(0, 2), [512, 360], `${p.label} u_frame.viewport matches exact drawn area [512, 360]`);
    assert.ok(Math.abs(p.frameTimeInfo[2] - 512 / 640) < 1e-5 && Math.abs(p.frameTimeInfo[3] - 1.0) < 1e-5, `${p.label} timeInfo.zw is [512/640, 1]`);
  }
  assert.deepEqual(spy.effectiveVp(bigComp), [0, 0, 512, 512], 'post-composite fills full 512x512 target texture');
  big.destroy();

  assert.deepEqual(log.errors, [], 'zero WebGPU validation errors');
  r.dispose();
});

test('1.7c: simple direct renderToTexture (drawToRtt) draws scattered objects in both rgba8unorm and rgba16float at target size', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(640, 360), { width: 640, height: 360 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0 });
  sc.add('ground', geom.plane(12, 12), { color: '#667755', roughness: 0.8 }, { pos: [0, 0, 0] });
  sc.addScatter('trees', geom.bevelBox(0.4, 1.6, 0.4), { color: '#337744', roughness: 0.7 }, packCompactScatter([
    { pos: [-2, 0.8, -1], scale: 1 },
    { pos: [0, 0.8, -2], scale: 1.2 },
    { pos: [2, 0.8, -1], scale: 0.9 },
  ]), 3);
  await r.setScene(sc);
  await r.whenReady();
  r.render(CAM, 0.016, { force: true });
  assert.equal(r._rt.h, undefined, 'simple scatter scene stays on direct fast path (no rt.h allocated)');

  const spy = instrumentPasses(r);
  log.errors.length = 0;

  // 1) Direct SDR rgba8unorm capture (256x128)
  const sdr = r.renderToTexture(CAM, 0.032, { width: 256, height: 128, format: 'rgba8unorm' });
  assert.ok(sdr && sdr.width === 256 && sdr.height === 128);
  const sdrPass = spy.recorded.find((p) => p.attTex === sdr);
  assert.ok(sdrPass, 'drawToRtt rendered directly into 256x128 rgba8unorm target');
  assert.deepEqual(spy.effectiveVp(sdrPass), [0, 0, 256, 128], 'direct RTT viewport is [0, 0, 256, 128]');
  assert.deepEqual(sdrPass.frameViewport.slice(0, 2), [256, 128], 'direct RTT u_frame.viewport is [256, 128]');
  assert.deepEqual(sdrPass.frameTimeInfo.slice(2, 4), [1, 1], 'direct RTT u_frame.timeInfo.zw is [1, 1]');
  assert.ok(sdrPass.draws.some((d) => d.kind === 'drawIndexedIndirect'), 'direct rgba8unorm RTT draws scattered objects via drawIndexedIndirect');

  // 2) Direct HDR rgba16float capture larger than canvas height (512x512 on 640x360) -> draws full 512x512 directly!
  spy.clear();
  const hdr = r.renderToTexture(CAM, 0.048, { width: 512, height: 512, format: 'rgba16float' });
  assert.ok(hdr && hdr.width === 512 && hdr.height === 512);
  const hdrPass = spy.recorded.find((p) => p.attTex === hdr);
  assert.ok(hdrPass, 'drawToRtt rendered directly into 512x512 rgba16float target');
  assert.deepEqual(spy.effectiveVp(hdrPass), [0, 0, 512, 512], 'direct RTT draws full target size [0, 0, 512, 512]');
  assert.deepEqual(hdrPass.frameViewport.slice(0, 2), [512, 512], 'direct RTT u_frame.viewport matches full 512x512 target');
  assert.ok(hdrPass.draws.some((d) => d.kind === 'drawIndexedIndirect'), 'direct rgba16float RTT draws scattered objects via drawIndexedIndirect');

  // 3) excludeIds skips scatter in direct RTT and restores it afterwards.
  spy.clear();
  const ex = r.renderToTexture(CAM, 0.064, { width: 128, height: 128, format: 'rgba8unorm', excludeIds: ['trees'] });
  const exPass = spy.recorded.find((p) => p.attTex === ex);
  assert.ok(exPass, 'excluded direct RTT ran');
  assert.equal(exPass.draws.some((d) => d.kind === 'drawIndexedIndirect'), false, 'excluded scatter layer is skipped in direct RTT');
  assert.equal(r._world.scatter.length, 1, 'scatter layer restored after direct RTT');

  // 4) layerMask filters scatter in direct RTT.
  spy.clear();
  const lm = r.renderToTexture(CAM, 0.080, { width: 128, height: 128, format: 'rgba8unorm', layerMask: 2 });
  const lmPass = spy.recorded.find((p) => p.attTex === lm);
  assert.ok(lmPass, 'layerMask direct RTT ran');
  assert.equal(lmPass.draws.some((d) => d.kind === 'drawIndexedIndirect'), false, 'scatter layer on layer 1 is skipped when layerMask=2');

  assert.deepEqual(log.errors, [], 'strict fake-gpu reports zero errors for direct RTT scatter');
  sdr.destroy();
  hdr.destroy();
  ex.destroy();
  lm.destroy();
  r.dispose();
});

test('1.7d: GPU-culled 9-lamp half-size mirror draws cull-z-prepass, hdr-opaque, and half-res SSR at mirror size matching u_frame.viewport', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: true, shadows: false, gpuCull: true });
  await r.init(canvas(640, 360), { width: 640, height: 360 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0.2 });
  for (let i = 0; i < 6; i++) {
    sc.add(`box_${i}`, geom.bevelBox(0.8, 0.8, 0.8), { color: '#88aacc', roughness: 0.2, metallic: 0.8 }, { pos: [(i - 2.5) * 1.5, 0.5, -2] });
  }
  for (let i = 0; i < 9; i++) {
    sc.addLight({ type: 'point', pos: [-4 + i, 3.0, -1], color: [1, 0.95, 0.9], intensity: 5, range: 12 });
  }
  await r.setScene(sc);
  const mirror = await r.addPlanarMirror('culledMirror', { pos: [0, 0.01, 0], normal: [0, 1, 0], size: [12, 12], resolutionScale: 0.5, format: 'rgba16float' });
  await r.whenReady();
  r.render(CAM, 0.016, { force: true });
  await r._cullerLoading;
  await r.whenReady();
  r.render(CAM, 0.032, { force: true });
  await new Promise((res) => setTimeout(res, 10));
  r.render(CAM, 0.040, { force: true });
  await new Promise((res) => setTimeout(res, 10));

  const spy = instrumentPasses(r);
  log.errors.length = 0;
  r.render(CAM, 0.048, { force: true });

  const compIdx = spy.recorded.findIndex((p) => p.label === 'post-composite' && p.attTex === mirror.texture);
  assert.ok(compIdx > 0, 'culled mirror composited into mirror.texture');
  const mirrorPasses = spy.recorded.slice(0, compIdx + 1);
  const cullZ = mirrorPasses.find((p) => p.label === 'cull-z-prepass');
  const opaque = mirrorPasses.find((p) => p.label === 'hdr-opaque');
  const ssrPasses = mirrorPasses.filter((p) => p.attTex === r._rt.ssr || p.attTex === r._rt.ssrB);

  assert.ok(cullZ, 'GPU-culled 9-lamp mirror ran cull-z-prepass');
  assert.ok(opaque, 'GPU-culled 9-lamp mirror ran hdr-opaque');
  assert.ok(ssrPasses.length >= 1, 'SSR ran during mirror capture');
  for (const [name, p] of [['cull-z-prepass', cullZ], ['hdr-opaque', opaque]]) {
    assert.deepEqual(spy.effectiveVp(p), [0, 0, 320, 180], `${name} draws at mirror size [0, 0, 320, 180]`);
    assert.deepEqual(p.frameViewport.slice(0, 2), [320, 180], `${name} u_frame.viewport is [320, 180]`);
  }
  for (const p of ssrPasses) {
    assert.deepEqual(spy.effectiveVp(p), [0, 0, 160, 90], 'mirror SSR/ssrBlr draws at half mirror size [0, 0, 160, 90]');
  }
  assert.deepEqual(log.errors, [], 'strict fake-gpu reports zero errors for culled mirror');
  mirror.dispose();
  r.dispose();
});
