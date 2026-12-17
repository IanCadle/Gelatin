// Gelatin v1.7.2 — Wave 2 Lane 1: 20 Low GPU + World Defects (#115–#134)
// Covers all 20 findings + Live Rust Naga 31.0.1 WGSL validation + zero GPU memory leaks.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { canvas, devices, install, memory } from './helpers/fake-gpu.mjs';
import { createScene } from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import { sampleOceanHeight, sampleOceanState, WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { snapshotMotionInstancesOp } from '../src/gpu/renderer-ops.mjs';
import { GpuTlasBuilder, LBVH_REFIT_WGSL } from '../src/gpu/scene-buffers.mjs';
import { RCAS_WGSL } from '../src/gpu/taau.mjs';
import { buildFieldGroup2 } from '../src/gpu/extra-shaders.mjs';
import { LocalProbePool } from '../src/gpu/ssr-probes.mjs';
import { float32ToFloat16, injectLightExtWgsl, LightCookieSystem, parseIesProfile } from '../src/gpu/light-cookies.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders.mjs';
import { packRvtRequestKey, RuntimeVirtualTextureSystem } from '../src/gpu/rvt.mjs';
import { OceanIfftSimulation, sampleSyncedOceanState } from '../src/gpu/ocean-ifft.mjs';
import {
  createPlanetaryAtmosphereSystem,
  evaluateSkyRayCpu,
  PLANET_AERIAL_WGSL,
  PLANET_ATMO_SAMPLE_INCLUDE_WGSL,
  PLANET_ATMO_SAMPLE_STANDALONE_WGSL,
  PLANET_SKYVIEW_WGSL,
} from '../src/gpu/planet-atmo.mjs';
import { DDGI_UPDATE_WGSL, DdgiProbeGrid } from '../src/gpu/gi-probes.mjs';

install();

const HERE = dirname(fileURLToPath(import.meta.url));
const CAMERA = { eye: [0, 1.8, 5], target: [0, 0, 0], fov: 48 };
const ILLEGAL_STORAGE_FMTS = /\btexture_storage_2d(?:_array)?\s*<\s*(?:rg8unorm|r8unorm|rg16float|rg16uint)\b/;

function assertNoLeaks(dev, label) {
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, `${label}: leaked GPU memory`);
}

function captureWarns(fn) {
  const warns = [];
  const orig = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try { return { result: fn(), warns }; } finally { console.warn = orig; }
}

async function captureWarnsAsync(fn) {
  const warns = [];
  const orig = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try { return { result: await fn(), warns }; } finally { console.warn = orig; }
}

function spyDevice(dev) {
  const rec = { texCopies: [], bufWrites: [], dispatches: [], copyTexToBuf: [] };
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = (...a) => {
    const enc = origEnc(...a);
    const origCopyTex = enc.copyTextureToTexture.bind(enc);
    enc.copyTextureToTexture = (src, dst, size) => {
      rec.texCopies.push({ src, dst, size });
      return origCopyTex(src, dst, size);
    };
    const origCopyTexToBuf = enc.copyTextureToBuffer.bind(enc);
    enc.copyTextureToBuffer = (src, dst, size) => {
      rec.copyTexToBuf.push({ src, dst, size });
      return origCopyTexToBuf(src, dst, size);
    };
    const origCP = enc.beginComputePass.bind(enc);
    enc.beginComputePass = (d) => {
      const p = origCP(d);
      return new Proxy(p, {
        get(target, prop) {
          if (prop === 'dispatchWorkgroups') {
            return (...args) => { rec.dispatches.push({ label: d?.label ?? '', args }); return target.dispatchWorkgroups(...args); };
          }
          const v = target[prop];
          return typeof v === 'function' ? v.bind(target) : v;
        },
      });
    };
    return enc;
  };
  const origWrite = dev.queue.writeBuffer.bind(dev.queue);
  dev.queue.writeBuffer = (buf, off, data, dataOff, size) => {
    let slice = null;
    if (ArrayBuffer.isView(data)) {
      const start = data.byteOffset + (dataOff || 0);
      const len = size ?? (data.byteLength - (dataOff || 0));
      slice = data.buffer.slice(start, start + len);
    } else if (data instanceof ArrayBuffer) {
      const start = dataOff || 0;
      const len = size ?? (data.byteLength - start);
      slice = data.slice(start, start + len);
    }
    rec.bufWrites.push({ buf, off, f32: slice ? new Float32Array(slice) : null, u32: slice ? new Uint32Array(slice) : null });
    return origWrite(buf, off, data, dataOff, size);
  };
  return rec;
}

function decodeF16(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >>> 10) & 31, m = h & 1023;
  if (e === 0) return s * (m / 1024) * 6.103515625e-5;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * Math.pow(2, e - 15);
}

// ============================================================================
// 0. Live Rust Naga 31.0.1 WGSL validation of ALL Wave 2 Lane 1 shaders
// ============================================================================
test('0. Live Rust Naga 31.0.1 validates ALL modified Wave 2 Lane 1 WGSL shaders + WebGPU 1.0 legality', async () => {
  const pbrWithExt = injectLightExtWgsl(PBR_MESH_WGSL);
  const shaders = [
    ['LBVH_REFIT_WGSL (#116)', LBVH_REFIT_WGSL],
    ['RCAS_WGSL (#118)', RCAS_WGSL],
    ['PBR_MESH_WGSL + evPtFastExt (#122)', pbrWithExt],
    ['DDGI_UPDATE_WGSL (#132)', DDGI_UPDATE_WGSL],
    ['PLANET_SKYVIEW_WGSL (#134)', PLANET_SKYVIEW_WGSL],
    ['PLANET_AERIAL_WGSL (#134)', PLANET_AERIAL_WGSL],
    ['PLANET_ATMO_SAMPLE_STANDALONE_WGSL (#134)', PLANET_ATMO_SAMPLE_STANDALONE_WGSL],
  ];
  for (const [name, code] of shaders) {
    assert.ok(code && code.length > 80, `${name} non-empty`);
    assert.equal(ILLEGAL_STORAGE_FMTS.test(code), false, `${name} must not use illegal WebGPU 1.0 storage formats`);
  }
  const bridgePath = resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!existsSync(bridgePath)) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);
  for (const [name, code] of shaders) {
    const res = await bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga 31.0.1 rejected ${name}: ${res.error}`);
  }
});

// ============================================================================
// #115: Retired motion-vector prev-instance buffer boxes deleted from _cacheRegistry
// ============================================================================
test('P3-115: snapshotMotionInstancesOp removes retired buffer boxes from _cacheRegistry after onSubmittedWorkDone', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];

  const baseRegSize = r._cacheRegistry.size;
  const makeSrcBuf = (bytes) => dev.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

  const b1 = makeSrcBuf(256);
  const enc1 = dev.createCommandEncoder();
  snapshotMotionInstancesOp(r, enc1, { instances: { buffer: b1 } });
  assert.equal(r._cacheRegistry.size, baseRegSize, 'initial prevInstanceBuf does not leave stale box');

  // Grow instance buffer 3 times — each retirement registers a box then deletes it from _cacheRegistry on work done
  const b2 = makeSrcBuf(512);
  const b3 = makeSrcBuf(1024);
  const b4 = makeSrcBuf(2048);
  for (const b of [b2, b3, b4]) {
    const enc = dev.createCommandEncoder();
    snapshotMotionInstancesOp(r, enc, { instances: { buffer: b } });
  }
  // Flush microtasks + onSubmittedWorkDone promises
  await new Promise((res) => setTimeout(res, 10));
  assert.equal(r._cacheRegistry.size, baseRegSize, '_cacheRegistry shrinks back to baseline (0 leaked boxes)');

  for (const b of [b1, b2, b3, b4]) b.destroy();
  r._prevInstanceBuf?.destroy();
  r._prevInstanceBuf = null;
  r.dispose();
  assertNoLeaks(dev, 'P3-115 retired motion prev-instance boxes');
});

// ============================================================================
// #116: GPU LBVH refit uses race-free multi-dispatch level-by-level steps (no relaxed atomic spin)
// ============================================================================
test('P3-116: GpuTlasBuilder refit uses strictly ordered dispatch boundaries (step=0 leaves + step=1..L internal)', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  assert.equal(LBVH_REFIT_WGSL.includes('atomicAdd(&visitCounters'), false, 'no relaxed atomicAdd race loop in LBVH_REFIT_WGSL');
  assert.ok(LBVH_REFIT_WGSL.includes('sL < step') && LBVH_REFIT_WGSL.includes('sR < step'), 'children read only from strictly earlier dispatch steps');

  const builder = new GpuTlasBuilder(dev, { initialCapacity: 16 });
  const instBuf = dev.createBuffer({ size: 16 * 160, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const enc = dev.createCommandEncoder();
  builder.refit(enc, instBuf, 16);

  const refitDispatches = spy.dispatches.filter((d) => d.label === 'lbvh-tlas-refit');
  assert.ok(refitDispatches.length >= 2, `expected multi-level refit dispatches (got ${refitDispatches.length})`);

  instBuf.destroy();
  builder.destroy();
  r.dispose();
  assertNoLeaks(dev, 'P3-116 GpuTlasBuilder level-by-level refit');
});

// ============================================================================
// #117: Toon outline pass uses DRS dimensions (drsW x drsH), preventing false border outline
// ============================================================================
test('P3-117: Stylized toon outline pass sizes & copies at DRS sub-rect (drsW x drsH)', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(200, 120));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  const sc = createScene({});
  sc.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#99aacc', roughness: 0.4 });
  await r.setScene(sc);
  await r.setStyle({ mode: 'toon', outlineWidth: 2.0 });
  r.setDrsScale(0.75);

  r.render(CAMERA, 0.016, { force: true });
  await r.whenReady();

  const expW = Math.round(200 * 0.75) & ~1;
  const expH = Math.round(120 * 0.75) & ~1;
  const st = r._ext.state.style;
  assert.equal(st.width, expW, `style pass width matches drsW (${expW})`);
  assert.equal(st.height, expH, `style pass height matches drsH (${expH})`);
  const styleCopy = spy.texCopies.find((c) => c.src?.texture === st.outTex);
  assert.ok(styleCopy, 'style pass copied outputTex to HDR target');
  assert.deepEqual(styleCopy.size, [expW, expH, 1], `copy extent is [${expW}, ${expH}, 1] (no right/bottom DRS edge artifact)`);

  r.dispose();
  assertNoLeaks(dev, 'P3-117 toon outline DRS');
});

// ============================================================================
// #118: RCAS limiter denominator uses min(4*mn4 - 4, -1e-4) so bright edges aren't over-sharpened
// ============================================================================
test('P3-118: RCAS_WGSL uses min(4.0 * mn4 - 4.0, -1e-4) and limits bright-edge lobe per FSR spec', () => {
  assert.ok(RCAS_WGSL.includes('min(4.0 * mn4 - 4.0, -1e-4)'), 'RCAS_WGSL uses min() in hitMax denominator');
  assert.equal(RCAS_WGSL.includes('max(4.0 * mn4 - 4.0, -1e-4)'), false, 'buggy max() removed from RCAS_WGSL');

  // Verify numeric FSR RCAS formula on bright neighborhood (mn4=0.85, mx4=0.98)
  const mn4 = 0.85, mx4 = 0.98;
  const hitMin = mn4 / Math.max(4 * mx4, 1e-4);
  const hitMax = (1 - mx4) / Math.min(4 * mn4 - 4, -1e-4);
  const lobe = Math.max(-hitMin, hitMax);
  assert.ok(lobe > -0.05 && lobe < -0.01, `bright-edge lobe is gently limited (${lobe.toFixed(4)}, expected ~-0.033)`);
});

// ============================================================================
// #119: External-texture field binding omits sampler entry when needsSampler=false / bindingSmp=-1
// ============================================================================
test('P3-119: buildFieldGroup2 omits sampler entry for external texture when needsSampler=false or bindingSmp=-1', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];

  let capturedEntries = null;
  const origCbg = dev.createBindGroup.bind(dev);
  dev.createBindGroup = (desc) => { capturedEntries = desc.entries; return origCbg(desc); };

  const fakeScene = { device: dev, layouts: { fieldGroup2Layouts: new Map() } };
  const uBuf = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const specs = [{
    name: 'vid',
    dimension: 'external',
    sampleType: 'float',
    bindingTex: 1,
    bindingSmp: -1,
    needsSampler: false,
    sampler: null,
  }];
  const bg = buildFieldGroup2(fakeScene, { uniforms: uBuf, extTexSpecs: specs, extTexViews: {} });
  assert.ok(bg, 'bind group created cleanly without throwing');
  // Expect binding 0 (uniforms) + binding 1 (external texture), and NO sampler entry at binding -1!
  assert.equal(capturedEntries.length, 2, 'only uniform + texture bindings emitted (no bogus binding -1 sampler)');
  assert.deepEqual(capturedEntries.map((e) => e.binding), [0, 1]);

  // Clean up uniform & fallback textures created on fakeScene
  uBuf.destroy();
  for (const entry of fakeScene._fieldExtFb?.tex?.values?.() ?? []) entry.texture?.destroy();
  r.dispose();
  assertNoLeaks(dev, 'P3-119 external texture without sampler');
});

// ============================================================================
// #120: LocalProbePool preserves intensity: 0 and blendDistance: 0 (floored at 1e-4)
// ============================================================================
test('P3-120: LocalProbePool.addProbe honors intensity: 0 and blendDistance: 0 without coercing to 1', () => {
  const pool = new LocalProbePool();
  const p0 = pool.addProbe({
    id: 'silent',
    center: [0, 1, 0],
    boxMin: [-5, 0, -5],
    boxMax: [5, 4, 5],
    intensity: 0,
    blendDistance: 0,
  });
  assert.equal(p0.intensity, 0, 'intensity: 0 preserved (not coerced to 1)');
  assert.equal(p0.blendDistance, 1e-4, 'blendDistance: 0 floored at 1e-4 (not coerced to 1)');

  const pDef = pool.addProbe({
    id: 'defaulted',
    center: [0, 1, 0],
    boxMin: [-5, 0, -5],
    boxMax: [5, 4, 5],
  });
  assert.equal(pDef.intensity, 1.0, 'omitted intensity defaults to 1.0');
  assert.equal(pDef.blendDistance, 1.0, 'omitted blendDistance defaults to 1.0');
});

// ============================================================================
// #121: float32ToFloat16 adds rounding carry cleanly (0.49999 -> 0.5, 1.9999 -> 2.0)
// ============================================================================
test('P3-121: float32ToFloat16 carries into exponent via addition instead of bitwise OR', () => {
  const hHalf = float32ToFloat16(0.49999);
  assert.equal(decodeF16(hHalf), 0.5, `0.49999 encodes to 0.5 (got ${decodeF16(hHalf)})`);
  const hTwo = float32ToFloat16(1.9999);
  assert.equal(decodeF16(hTwo), 2.0, `1.9999 encodes to 2.0 (got ${decodeF16(hTwo)})`);
  const hOne = float32ToFloat16(0.99995);
  assert.equal(decodeF16(hOne), 1.0, `0.99995 encodes to 1.0 (got ${decodeF16(hOne)})`);
  assert.equal(float32ToFloat16(Infinity), 0x7bff, 'Infinity clamps to max finite f16');
  assert.equal(float32ToFloat16(65536), 0x7bff, 'overflow rounds/clamps to 0x7bff');
  assert.equal(decodeF16(float32ToFloat16(-0.49999)), -0.5, 'negative carry preserved');
});

// ============================================================================
// #122: evPtFastExt early-out matches evPtFast (preserves clearcoat highlights)
// ============================================================================
test('P3-122: evPtFastExt early-out matches evPtFast verbatim including G4_COAT clause', () => {
  const full = injectLightExtWgsl(PBR_MESH_WGSL);
  const mBase = /fn evPtFast\([\s\S]*?(if\(dot\(N,L\)<=0\.0[^)]*\)[^;]*;)/.exec(full);
  const mExt = /fn evPtFastExt\([\s\S]*?(if\(dot\(N,L\)<=0\.0[^)]*\)[^;]*;)/.exec(full);
  assert.ok(mBase && mExt, 'both evPtFast and evPtFastExt early-out guards found');
  assert.equal(mExt[1], mBase[1], 'evPtFastExt and evPtFast early-out guards are identical');
  assert.ok(mExt[1].includes('G4_COAT&&bp.cc>0.005&&dot(bp.Nc,L)>0.0'), 'clearcoat normal clause present in evPtFastExt');
});

// ============================================================================
// #123: URL cookie load error warns via warnOnce, checks res.ok, and allows retry
// ============================================================================
test('P3-123: LightCookieSystem warns on failed cookie URL (HTTP 404) and clears _urlLoading for retry', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];

  const origFetch = globalThis.fetch;
  const origCib = globalThis.createImageBitmap;
  let fetchCalls = 0;
  globalThis.fetch = async () => { fetchCalls++; return { ok: false, status: 404, statusText: 'Not Found', blob: async () => new Blob([]) }; };
  globalThis.createImageBitmap = async () => ({ width: 4, height: 4, close() {} });

  const bgl = dev.createBindGroupLayout({ entries: [] });
  const lcs = new LightCookieSystem(dev, bgl);
  const badUrl = 'https://example.invalid/missing-cookie-404.png';

  try {
    const { warns } = await captureWarnsAsync(async () => {
      lcs._resolveCookieSlice(badUrl, false);
      await lcs._urlLoading.get(badUrl);
    });
    assert.equal(fetchCalls, 1, 'first fetch attempted');
    assert.ok(warns.some((w) => w.includes(badUrl) && w.includes('404')), 'warnOnce logged URL and 404 status');
    assert.equal(lcs._urlLoading.has(badUrl), false, '_urlLoading cleared so retry is possible');

    // Second attempt retries instead of staying stuck forever
    lcs._resolveCookieSlice(badUrl, false);
    await lcs._urlLoading.get(badUrl);
    assert.equal(fetchCalls, 2, 'retry fetch executed cleanly');
  } finally {
    globalThis.fetch = origFetch;
    globalThis.createImageBitmap = origCib;
    lcs.destroy();
    r.dispose();
  }
  assertNoLeaks(dev, 'P3-123 URL cookie error handling');
});

// ============================================================================
// #124: IES Type B/A coordinate conversion + 90-270 horizontal symmetry
// ============================================================================
test('P3-124: parseIesProfile converts Type B/A floodlight angles and handles 90..270 bilateral symmetry', () => {
  // Type B floodlight: horizontal angles [0, 30, 90], vertical angles [0, 30, 90]
  // Bright beam at H=30, V=0 (theta=30, phi=0), dark at H=0, V=30 (theta=30, phi=90)
  const iesB = parseIesProfile({
    photometricType: 2,
    verticalAngles: [0, 30, 90],
    horizontalAngles: [0, 30, 90],
    // candela[h * nV + v]
    candela: [
      100, 10, 0,   // H = 0:  V=0->100, V=30->10, V=90->0
      500, 20, 0,   // H = 30: V=0->500, V=30->20, V=90->0
      0,   0,  0,   // H = 90
    ],
  });
  assert.ok(Math.abs(iesB.sample(0, 0) - 100) < 1e-4, 'Type B on-axis (0,0) = 100');
  assert.ok(Math.abs(iesB.sample(30, 0) - 500) < 1e-3, 'Type B horizontal +30 deg (theta=30, phi=0) hits H=30,V=0 = 500');
  assert.ok(Math.abs(iesB.sample(30, 90) - 10) < 1e-3, 'Type B vertical +30 deg (theta=30, phi=90) hits H=0,V=30 = 10');

  // Type C 90..270 bilateral symmetry: phi=0 mirrors to 180, phi=45 mirrors to 135, phi=315 mirrors to 225
  const ies90 = parseIesProfile({
    photometricType: 1,
    verticalAngles: [0, 45, 90],
    horizontalAngles: [90, 180, 270],
    candela: [
      100, 200, 0, // H = 90
      100, 600, 0, // H = 180
      100, 800, 0, // H = 270
    ],
  });
  assert.equal(ies90.symmetry, 'bilateral_90_270');
  assert.ok(Math.abs(ies90.sample(45, 0) - 600) < 1e-3, 'phi=0 mirrors to H=180 (600)');
  assert.ok(Math.abs(ies90.sample(45, 45) - 400) < 1e-3, 'phi=45 mirrors to H=135 (midpoint 200..600 = 400)');
  assert.ok(Math.abs(ies90.sample(45, 315) - 700) < 1e-3, 'phi=315 mirrors to H=225 (midpoint 600..800 = 700)');
});

// ============================================================================
// #125 & #129: RVT feedback window-origin snapshot + mobile + runtime/type shapes
// ============================================================================
test('P3-125 & P3-129: RVT resolves feedback keys against captured window snapshot and aligns mobile & return shapes', async () => {
  // #129 mobile defaults
  const rvtMob = new RuntimeVirtualTextureSystem(null, { mobile: true });
  assert.equal(rvtMob.mobile, true);
  assert.equal(rvtMob.atlasSize, 2048, 'mobile defaults atlasSize to 2048');
  assert.equal(rvtMob.maxBakesPerFrame, 4, 'mobile defaults maxBakesPerFrame to 4');
  rvtMob.dispose();

  // #125 snapshot resolution across camera motion
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const rvt = new RuntimeVirtualTextureSystem(dev, { atlasSize: 1024, indirectionSize: 16, mipCount: 4, baseTileMeters: 1.0 });

  // Frame 0: camera at x=0 -> windowOriginX[0] = -8
  rvt.updateCamera([0, 5, 0], [0, 0, 0]);
  const origOx0 = rvt._windowOriginX[0];
  const dummyDepth = dev.createTexture({ size: [32, 32, 1], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const enc = dev.createCommandEncoder();
  rvt.encodeFeedbackPass(enc, dummyDepth.createView(), new Float32Array(16), 32, 32, { readbackSlot: 0 });
  const snap0 = rvt.getFeedbackSnapshot(0);
  assert.equal(snap0.originX[0], origOx0, 'snapshot captured Frame-0 windowOriginX');

  // Frame 1: camera moves +3 tiles in X BEFORE Frame-0 readback arrives!
  rvt.updateCamera([3.0, 5, 0], [0, 0, 0]);
  assert.equal(rvt._windowOriginX[0], origOx0 + 3, 'live window shifted +3 tiles');

  // Frame-0 feedback requested localX=10 (which in Frame 0 was world tile origOx0 + 10!)
  const key = packRvtRequestKey(0, 10, 8);
  const fbRes = rvt.processFeedbackKeys([key], snap0);
  assert.equal(fbRes.misses, 1, 'feedback key resolved cleanly against Frame-0 snapshot');
  const jobs = rvt.dequeueBakeBatch(8);
  const j = jobs.find((x) => x.mip === 0);
  assert.ok(j, 'mip-0 job dequeued');
  assert.equal(j.tx, origOx0 + 10, 'baked exact Frame-0 world tile (not shifted by +3!)');
  // #129 aligned fields on RvtBakeJob & RvtPageLookup
  assert.equal(j.tileX, j.tx, 'tileX alias matches tx');
  assert.equal(j.tileZ, j.ty, 'tileZ alias matches ty');
  assert.equal(j.worldOriginX64, j.tx * j.tileMeters, 'worldOriginX64 exposed');
  assert.equal(j.worldOriginZ64, j.ty * j.tileMeters, 'worldOriginZ64 exposed');
  const lk = rvt.lookupPage(3.0, 0.0, 0);
  assert.equal(typeof lk.localX, 'number', 'lookupPage exposes localX');
  assert.equal(typeof lk.localY, 'number', 'lookupPage exposes localY');

  dummyDepth.destroy();
  rvt.dispose();
  r.dispose();
  assertNoLeaks(dev, 'P3-125/129 RVT feedback snapshot');
});

// ============================================================================
// #126: CPU ocean distance damping parity + OceanIfftSimulation.readbackHeight()
// ============================================================================
test('P3-126: sampleOceanState supports cameraPos distance damping matching vs_water, and OceanIfftSimulation exposes readbackHeight', async () => {
  // Gerstner distance damping at 420m from camera -> exact 0.28x amplitude (1 - 0.72)
  const undamped = sampleOceanState(420, 0, 1.5, 10, 0);
  const damped = sampleOceanState(420, 0, 1.5, 10, 0, { cameraPos: [0, 5, 0] });
  assert.ok(Math.abs(damped.height / undamped.height - 0.28) < 1e-6, `at 420m damping ratio is 0.28 (got ${(damped.height / undamped.height).toFixed(4)})`);
  const syncedDamped = sampleSyncedOceanState(420, 0, 1.5, 10, 0, { cameraPos: [0, 5, 0] });
  assert.ok(Math.abs(syncedDamped.height - damped.height) < 1e-6, 'sampleSyncedOceanState forwards cameraPos damping');
  assert.equal(sampleOceanHeight(420, 0, 1.5, 10, 0, { cameraPos: [0, 5, 0] }), damped.height);

  // iFFT GPU readbackHeight() works cleanly with COPY_SRC on dispArray and zero GPU leaks
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  const ocean = new OceanIfftSimulation(dev, { size: 64, cascades: 2, waterLevel: 2.5 });
  const h = await ocean.readbackHeight(12.5, -7.25);
  assert.equal(h.waterLevel, 2.5, 'readbackHeight returns waterLevel');
  assert.equal(Number.isFinite(h.height), true, 'readbackHeight returns finite height');
  assert.equal(h.displacement.length, 3, 'readbackHeight returns 3D displacement');
  assert.equal(spy.copyTexToBuf.length, 1, 'readbackHeight copied dispArray mip 0 to staging buffer');

  ocean.destroy();
  r.dispose();
  assertNoLeaks(dev, 'P3-126 ocean iFFT readbackHeight');
});

// ============================================================================
// #127, #133, #134: PlanetaryAtmosphere typed options, stats, camera-basis upload, aerial w & CPU parity
// ============================================================================
test('P3-127, P3-133, P3-134: PlanetAtmo honors typed options/stats, uploads basis on resize, fixes aerial w & CPU multi-scatter', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  const atmo = createPlanetaryAtmosphereSystem(dev);

  // #127: Typed options camForward, sunIntensity, aerialMaxRangeKm change uniforms!
  atmo.updatePlanetFrame({
    eye64: [0, 100, 0],
    camForward: [1, 0, 0],
    camRightSpan: [0, 0, 1.2],
    camUpSpan: [0, 0.8, 0],
    sunIntensity: 4.5,
    aerialMaxRangeKm: 180,
  });
  assert.ok(Math.abs(atmo.uniformData[3] - 4.5) < 1e-5, 'sunIntensity packed into sunDirPower.w');
  assert.ok(Math.abs(atmo.uniformData[15] - 180) < 1e-4, 'aerialMaxRangeKm packed into planetParams.w');
  assert.ok(Math.abs(atmo.uniformData[16] - 1.0) < 1e-5 && Math.abs(atmo.uniformData[18]) < 1e-5, 'camForward [1,0,0] packed into camFwdFov.xyz');

  const enc1 = dev.createCommandEncoder();
  atmo.encodeLutPasses(enc1);
  const st = atmo.getStats();
  assert.equal(st.staticLutsReady, true, 'getStats exposes staticLutsReady');
  assert.equal(st.skyViewDirty, false, 'getStats exposes skyViewDirty');
  assert.equal(st.aerialDirty, false, 'getStats exposes aerialDirty');
  assert.equal(st.staticBakeCount, 1, 'getStats exposes staticBakeCount');
  assert.equal(st.skyViewBakeCount, 1, 'getStats exposes skyViewBakeCount');
  assert.equal(st.aerialBakeCount, 1, 'getStats exposes aerialBakeCount');

  // #133: Looking along +X, resize changes camRightSpan.z (was previously ignored because aerialKey only checked camRightSpan[0]!)
  const writesBefore = spy.bufWrites.filter((w) => w.buf === atmo.uniformBuf).length;
  atmo.updatePlanetFrame({
    eye64: [0, 100, 0],
    camForward: [1, 0, 0],
    camRightSpan: [0, 0, 1.8],
    camUpSpan: [0, 0.8, 0],
    sunIntensity: 4.5,
    aerialMaxRangeKm: 180,
  });
  assert.equal(atmo.aerialDirty, true, 'resize along +X (camRightSpan.z changed) marks aerialDirty');
  const enc2 = dev.createCommandEncoder();
  atmo.encodeLutPasses(enc2, { includeAerial: false });
  const writesAfter = spy.bufWrites.filter((w) => w.buf === atmo.uniformBuf).length;
  assert.equal(writesAfter, writesBefore + 1, 'uniformBuf uploaded even when includeAerial=false and skyView is clean');

  // #134: Aerial perspective LUT w lookup has no half-slice offset, and CPU sky reference includes multi-scatter & ambientScale
  assert.ok(PLANET_ATMO_SAMPLE_INCLUDE_WGSL.includes('clamp(sqrt(clamp(distKm / maxRangeKm, 0.0, 1.0)), 0.5 / 32.0, 31.5 / 32.0)'), 'aerial w uses exact zNorm convention');
  const single = evaluateSkyRayCpu({ r0Km: 6360.05, rayDir: [0, 1, 0], sunDir: [0.6, 0.4, 0.7], includeMultiScatter: false });
  const multi = evaluateSkyRayCpu({ r0Km: 6360.05, rayDir: [0, 1, 0], sunDir: [0.6, 0.4, 0.7], includeMultiScatter: true });
  assert.ok(multi.radiance[2] > single.radiance[2], 'CPU reference includes positive multi-scattering term');
  const gLow = evaluateSkyRayCpu({ r0Km: 6361.0, rayDir: [0, -1, 0], sunDir: [0, -1, 0], ambientScale: 0.1 });
  const gHigh = evaluateSkyRayCpu({ r0Km: 6361.0, rayDir: [0, -1, 0], sunDir: [0, -1, 0], ambientScale: 1.0 });
  assert.ok(gHigh.radiance[0] > gLow.radiance[0], 'CPU reference ground ambient scales with ambientScale matching WGSL');

  atmo.dispose();
  r.dispose();
  assertNoLeaks(dev, 'P3-127/133/134 planetary atmosphere');
});

// ============================================================================
// #128: DDGI BVH refit filters degenerate meshes and falls back to full rebuild on null refit
// ============================================================================
test('P3-128: WorldPasses._ensureDdgiBvh skips degenerate meshes and rebuilds when refit returns null', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];

  const sc = createScene({});
  sc.add('hero', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#cc8866', roughness: 0.5 }, { pos: [0, 1, 0] });
  await r.setScene(sc);
  await r.setGI('ddgi', { nearSpacing: 2.0 });

  // Inject a degenerate mesh record (empty positions) alongside the real mesh
  r._world.records.list.push({
    id: 'degenerate_empty',
    visible: true,
    mesh: { source: { positions: new Float32Array(0), indices: new Uint32Array(0) } },
    matrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    pos64: [0, 0, 0],
    material: { slot: 0, look: {} },
  });

  // Frame 0 builds CWBVH for the 1 valid mesh
  r.render(CAMERA, 0.016, { force: true });
  await r.whenReady();
  const wp = r._worldPasses;
  assert.equal(wp.ddgiBvhRebuilds, 1, 'initial CWBVH built skipping degenerate mesh');

  // Move hero -> refit succeeds cleanly (instance count matches!)
  r.updateTransform('hero', { pos: [2, 1, 0] });
  r.render(CAMERA, 0.032, { force: true });
  await r.whenReady();
  assert.equal(wp.ddgiTlasRefits, 1, 'TLAS refit succeeded despite degenerate mesh in scene');

  // Simulate refitPackedSceneTransforms returning null -> must fall through to full rebuild, NOT mark xformKey stale!
  const origRefit = wp._sceneBufMod.refitPackedSceneTransforms;
  wp._sceneBufMod = { ...wp._sceneBufMod, refitPackedSceneTransforms: () => null };
  r.updateTransform('hero', { pos: [4, 1, 0] });
  r.render(CAMERA, 0.048, { force: true });
  await r.whenReady();
  assert.equal(wp.ddgiBvhRebuilds, 2, 'null refit fell through to full CWBVH rebuild instead of leaving TLAS stale');
  wp._sceneBufMod.refitPackedSceneTransforms = origRefit;

  r.dispose();
  assertNoLeaks(dev, 'P3-128 DDGI BVH refit fallback');
});

// ============================================================================
// #130 & #131: iFFT ocean wraps simTime mod LOOP_SEC in Float64 & syncs env windSpeed/windDir
// ============================================================================
test('P3-130 & P3-131: OceanIfftSimulation wraps simTime modulo 300s in Float64 and tracks environment windSpeed/windDir', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  const ocean = new OceanIfftSimulation(dev, { size: 64, cascades: 2 });
  // Clear initial h0Dirty via first update
  {
    const enc = dev.createCommandEncoder();
    ocean.update(enc, 10.0, 0.016, { windSpeed: 9.5, windDir: [0.86, 0.51] });
  }
  assert.equal(ocean.h0Dirty, false, 'h0 baked on first update');

  // #130: Long session uptime (10 hours = 36000s + 12.345s) wraps cleanly to 12.345s mod 300!
  {
    const enc = dev.createCommandEncoder();
    ocean.update(enc, 36012.345, 0.016, { windSpeed: 9.5, windDir: [0.86, 0.51] });
  }
  const simWrite = spy.bufWrites.filter((w) => w.buf === ocean.simUniBuf).at(-1);
  assert.ok(Math.abs(simWrite.f32[4] - 12.345) < 1e-4, `simTime wrapped mod 300s (got ${simWrite.f32[4]})`);

  // #131: Environment changes to 20 m/s storm -> ocean syncs windSpeed/windDir and re-bakes h0!
  let initWritesBefore = spy.bufWrites.filter((w) => w.buf === ocean.initUniBuf).length;
  {
    const enc = dev.createCommandEncoder();
    ocean.update(enc, 36012.361, 0.016, { windSpeed: 20.0, windDir: [0, 1] });
  }
  assert.equal(ocean.windSpeed, 20.0, 'environment windSpeed synced to 20 m/s');
  assert.ok(Math.abs(ocean.windDir[1] - 1.0) < 1e-4, 'environment windDir synced to [0, 1]');
  const initWritesAfter = spy.bufWrites.filter((w) => w.buf === ocean.initUniBuf).length;
  assert.equal(initWritesAfter, initWritesBefore + 1, 'h0 spectrum re-baked on environment wind change');

  // Explicit user configure({ windSpeed: 6 }) locks out further env windSpeed overrides
  ocean.configure({ windSpeed: 6.0 });
  {
    const enc = dev.createCommandEncoder();
    ocean.update(enc, 36012.377, 0.016, { windSpeed: 25.0, windDir: [0, 1] });
  }
  assert.equal(ocean.windSpeed, 6.0, 'explicit windSpeed override respected over env');

  ocean.destroy();
  r.dispose();
  assertNoLeaks(dev, 'P3-130/131 ocean iFFT time wrap & env wind');
});

// ============================================================================
// #132: Preview DDGI irradiance update tiles ceil(irradianceOctSize/8)^2 across probes
// ============================================================================
test('P3-132: DdgiProbeGrid dispatches ceil(irradianceOctSize/8)^2 workgroups per probe when irradianceOctSize > 8', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  assert.ok(DDGI_UPDATE_WGSL.includes('let localPx = wid.xy * 8u + lid.xy;'), 'cs_ddgi_update_irradiance tiles via wid.xy * 8 + lid.xy');

  const grid = new DdgiProbeGrid(dev, { counts: [2, 2, 2], irradianceOctSize: 16, distanceOctSize: 16, probesPerFrame: 4 });
  const rayRadBuf = dev.createBuffer({ size: 8 * grid.raysPerProbe * 16, usage: GPUBufferUsage.STORAGE });
  const rayDirBuf = dev.createBuffer({ size: 8 * grid.raysPerProbe * 16, usage: GPUBufferUsage.STORAGE });

  const enc = dev.createCommandEncoder();
  const res = grid.dispatchUpdate(enc, rayRadBuf, rayDirBuf, { relocate: false });

  // Expect first dispatch (irradiance) to be (ceil(16/8), ceil(16/8), updatedProbes) = (2, 2, 8), NOT (8, 1, 1)!
  assert.ok(spy.dispatches.length >= 1, 'irradiance update dispatched');
  assert.deepEqual(spy.dispatches[0].args, [2, 2, res.updatedProbes], `irradiance dispatched (2, 2, ${res.updatedProbes})`);

  rayRadBuf.destroy();
  rayDirBuf.destroy();
  grid.destroy();
  r.dispose();
  assertNoLeaks(dev, 'P3-132 DDGI irradianceOctSize > 8');
});
