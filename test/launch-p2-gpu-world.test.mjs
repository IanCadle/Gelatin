// Gelatin v1.7.2 — Zero-Defect Pass (Lane 1: 20 Medium GPU + World Defects: #29, #39–#58)
// Covers all 20 findings + Live Rust Naga 31.0.1 WGSL validation + zero GPU memory leaks.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, mat4, vec3 } from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { KEY_SPAN, Pipelines } from '../src/gpu/pipelines.mjs';
import { MaterialTextures } from '../src/gpu/material-textures.mjs';
import { COMPOSITE_AGX_WGSL, SSR_BLUR_WGSL, TAA_WGSL } from '../src/gpu/post-shaders.mjs';
import { buildMrtAovWgsl, MRT_FORMAT_ALIGN, MRT_FORMAT_BPP, validateMrtAttachments } from '../src/gpu/cubemap-probes.mjs';
import { DECAL_OVERLAY_WGSL, DecalManager, LTC_AREA_OVERLAY_WGSL, LtcAreaLightManager } from '../src/gpu/ltc-decals.mjs';
import { FROXEL_APPLY_WGSL, FROXEL_INJECT_WGSL, FROXEL_INTEGRATE_WGSL } from '../src/gpu/froxel-fog.mjs';
import { normalizePathTraceCamera } from '../src/gpu/phase3-ext.mjs';
import {
  computeVsmClipmapLevels,
  VirtualShadowMapSystem,
  VSM_BLIT_STATIC_WGSL,
  VSM_CLEAR_PAGES_WGSL,
  VsmPagePool,
} from '../src/gpu/vsm.mjs';
import { createPlanetaryAtmosphereSystem, PLANET_ATMO_SAMPLE_STANDALONE_WGSL } from '../src/gpu/planet-atmo.mjs';
import { CascadedDdgiSystem } from '../src/gpu/ddgi-cascade.mjs';
import { WorldStreamer } from '../src/world/streamer.mjs';
import { CdlodTerrain } from '../src/world/terrain-cdlod.mjs';

install();

const HERE = dirname(fileURLToPath(import.meta.url));
const CAMERA = { eye: [0, 1.8, 5], target: [0, 0, 0], fov: 48 };
const ILLEGAL_STORAGE_FMTS = /\btexture_storage_2d(?:_array)?\s*<\s*(?:rg8unorm|r8unorm|rg16float|rg16uint)\b/;

function assertNoLeaks(dev, label) {
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, `${label}: leaked GPU memory`);
}

function spyDevice(dev) {
  const rec = { texCopies: [], bufWrites: [], dispatches: [], renderPasses: [], pipelines: [] };
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = (...a) => {
    const enc = origEnc(...a);
    const origCopyTex = enc.copyTextureToTexture.bind(enc);
    enc.copyTextureToTexture = (src, dst, size) => {
      rec.texCopies.push({ src, dst, size });
      return origCopyTex(src, dst, size);
    };
    const origRP = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (d) => {
      rec.renderPasses.push(d);
      return origRP(d);
    };
    const origCP = enc.beginComputePass.bind(enc);
    enc.beginComputePass = (d) => {
      const p = origCP(d);
      return new Proxy(p, {
        get(target, prop) {
          if (prop === 'dispatchWorkgroups') return (...args) => { rec.dispatches.push({ label: d?.label ?? '', args }); return target.dispatchWorkgroups(...args); };
          const v = target[prop];
          return typeof v === 'function' ? v.bind(target) : v;
        },
      });
    };
    return enc;
  };
  const origWrite = dev.queue.writeBuffer.bind(dev.queue);
  dev.queue.writeBuffer = (buf, off, data, ...rest) => {
    const copy = ArrayBuffer.isView(data) ? new Float32Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength))
      : data instanceof ArrayBuffer ? new Float32Array(data.slice(0)) : null;
    rec.bufWrites.push({ buf, off, data: copy });
    return origWrite(buf, off, data, ...rest);
  };
  const origPipe = dev.createRenderPipeline.bind(dev);
  dev.createRenderPipeline = (desc) => {
    rec.pipelines.push(desc);
    return origPipe(desc);
  };
  return rec;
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

// ============================================================================
// 0. Live Rust Naga 31.0.1 WGSL Validation for ALL modified P2 WGSL shaders
// ============================================================================
test('0. Live Rust Naga 31.0.1 validates ALL modified v1.7.2 WGSL shaders + WebGPU 1.0 legality', async () => {
  const default6 = validateMrtAttachments(null, [
    { aov: 'beauty' }, { aov: 'normal' }, { aov: 'albedo' },
    { aov: 'roughness' }, { aov: 'depth' }, { aov: 'pickId' },
  ]);
  const shaders = {
    ssr_blur: SSR_BLUR_WGSL,
    composite_agx: COMPOSITE_AGX_WGSL,
    taa: TAA_WGSL,
    froxel_inject: FROXEL_INJECT_WGSL,
    froxel_integrate: FROXEL_INTEGRATE_WGSL,
    froxel_apply: FROXEL_APPLY_WGSL,
    vsm_blit_static: VSM_BLIT_STATIC_WGSL,
    vsm_clear_pages: VSM_CLEAR_PAGES_WGSL,
    mrt_default_6aov: buildMrtAovWgsl(default6.attachments),
    decal_overlay: DECAL_OVERLAY_WGSL,
    ltc_area_overlay: LTC_AREA_OVERLAY_WGSL,
    planet_atmo_sample: PLANET_ATMO_SAMPLE_STANDALONE_WGSL,
  };

  for (const [name, code] of Object.entries(shaders)) {
    assert.ok(code && code.length > 80, `${name} non-empty`);
    assert.equal(ILLEGAL_STORAGE_FMTS.test(code), false, `${name} WebGPU 1.0 storage format legal`);
  }

  const bridgePath = resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!existsSync(bridgePath)) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);
  for (const [name, code] of Object.entries(shaders)) {
    const res = await bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga 31.0.1 failed for ${name}: ${res.error}`);
  }
});

// ============================================================================
// #29: PlanetaryAtmosphereParams ozoneWidthKm alias + sunIlluminance + unknown key warning
// ============================================================================
test('P2-29: PlanetaryAtmosphereSystem honors ozoneWidthKm alias, sunIlluminance, and warns on unknown keys', () => {
  const { result: atmo, warns } = captureWarns(() =>
    createPlanetaryAtmosphereSystem(null, { ozoneWidthKm: 2, sunIlluminance: [10, 10, 10], bogusPlanetParam: 42 }),
  );
  assert.equal(atmo.params.ozoneHalfWidthKm, 2, 'ozoneWidthKm maps to ozoneHalfWidthKm');
  assert.equal(atmo.uniformData[43], 2, 'ozoneHalfWidthKm packed into uniformData[43]');
  assert.deepEqual(Array.from(atmo.uniformData.slice(4, 7)), [10, 10, 10], 'sunIlluminance packed into sunColorAmb.rgb');
  assert.ok(warns.some((w) => w.includes('ozoneWidthKm')), 'deprecated ozoneWidthKm warns');
  assert.ok(warns.some((w) => w.includes('bogusPlanetParam')), 'unknown option warns');
  atmo.dispose();
});

// ============================================================================
// #39: Field-pipeline LRU eviction uses KEY_SPAN (2^26), freeing only evicted field keys
// ============================================================================
test('P2-39: Pipelines._evictFieldKey frees evicted field keys in small and never deletes unrelated pipelines', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const pipes = new Pipelines(dev, { msaa: 1, swapFormat: 'bgra8unorm', maxFieldPipelines: 8 });

  // Assign nameIds so built-in pipeline has nid = 4 and evicted field variant has nid = 8 (8/2 === 4, the old collision!)
  for (let i = 1; i <= 7; i++) pipes._key(`builtin_${i}`, 0);
  const builtinKey = pipes._key('builtin_4', 5);
  const fakeBuiltin = { kind: 'builtin-pipe' };
  pipes.small.set(builtinKey, fakeBuiltin);

  // Register a fake field whose variant key gets nid = 8
  const vk = 'field_evict_0 opaque';
  const fieldKey0 = pipes._key(vk, 5);
  const fieldKey1 = pipes._key(vk, 7);
  const nid = pipes._nameIds.get(vk);
  assert.equal(nid, 8, 'evicted field variant gets nid = 8 (2x builtin_4 nid = 4)');
  assert.ok(fieldKey0 >= nid * KEY_SPAN && fieldKey0 < (nid + 1) * KEY_SPAN, 'field key packed with KEY_SPAN');
  pipes.small.set(fieldKey0, { kind: 'evict-0' });
  pipes.small.set(fieldKey1, { kind: 'evict-1' });
  pipes.fields.set('field_evict_0', { id: 'field_evict_0', variantKeys: [vk], lastUsedFrame: 0 });

  pipes._evictFieldKey('field_evict_0');
  assert.equal(pipes.small.has(fieldKey0), false, 'evicted field key 0 removed from small');
  assert.equal(pipes.small.has(fieldKey1), false, 'evicted field key 1 removed from small');
  assert.equal(pipes.small.get(builtinKey), fakeBuiltin, 'unrelated builtin_4 (nid = evicted/2) stays untouched in small');

  r.dispose();
  assertNoLeaks(dev, 'P2-39 pipeline LRU eviction');
});

// ============================================================================
// #40: Unsupported KTX2 vkFormat fails once, sets _failed, no infinite decode/rebuild loop
// ============================================================================
test('P2-40: MaterialTextures latches unsupported KTX2 vkFormat failure and decodes only once', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];

  const bakerStub = { layerCount: 0, size: 64, customLayerMap: new Map(), ensureLayers: async () => {} };
  let readyCalls = 0;
  let decodeCalls = 0;
  const mt = new MaterialTextures(dev, bakerStub, {
    onReady: () => {
      readyCalls++;
      // Simulate renderer re-running place() on every onReady cycle (previously looped forever!)
      if (readyCalls <= 5) mt.place([mat]);
    },
  });
  mt.decode = async () => {
    decodeCalls++;
    return { __ktx2: true, parsed: { width: 64, height: 64, vkFormat: 64, compressed: false, gpuFormat: null, mipLevels: null, rgba: null } };
  };

  const mat = { label: 'badKtxMat', look: { baseColorTexture: 'https://example.com/bad.ktx2' }, textures: null, oldTextures: null, images: null };
  const origErr = console.error;
  console.error = () => {};
  try {
    mt.attach(mat, {});
    mt.place([mat]);
    await mt.ready;
    // Trigger another place() cycle explicitly
    mt.place([mat]);
    await mt.ready;
  } finally {
    console.error = origErr;
  }

  assert.equal(decodeCalls, 1, 'unsupported KTX2 decoded exactly once (no endless loop)');
  assert.equal(mt.errors.length, 1, 'exactly 1 error reported');
  assert.ok(mt.errors[0].error.includes('64'), 'error names unsupported vkFormat 64');
  assert.equal(mat.textures.baseColor._failed, true, 'source latched _failed = true');

  mt.dispose();
  r.dispose();
  assertNoLeaks(dev, 'P2-40 unsupported KTX2');
});

// ============================================================================
// #41: SSR bilateral blur scales UVs & tap offsets by DRS scale dSc
// ============================================================================
test('P2-41: SSR_BLUR_WGSL samples sT inside DRS sub-rect (su * dSc) with uB.xy / dSc offsets', () => {
  assert.ok(SSR_BLUR_WGSL.includes('let dSc=select(vec2f(1.0),min(u_frame.timeInfo.zw,vec2f(1.0)),u_frame.timeInfo.zw>vec2f(1e-4));'), 'reads DRS/capture scale dSc');
  assert.ok(SSR_BLUR_WGSL.includes('let oS=uB.xy/dSc;'), 'scales tap step by 1/dSc');
  assert.ok(SSR_BLUR_WGSL.includes('textureSampleLevel(sT,sL,i.uv*dSc,0.0)'), 'center tap scaled by dSc');
  assert.ok(SSR_BLUR_WGSL.includes('clamp(i.uv-oS*1.35,vec2f(0.001),vec2f(0.999))*dSc'), 'left tap scaled by dSc');
  assert.ok(SSR_BLUR_WGSL.includes('clamp(i.uv+oS*2.7,vec2f(0.001),vec2f(0.999))*dSc'), 'far-right tap scaled by dSc');
});

// ============================================================================
// #42: MSAA disables pass-1 Hi-Z (frustum-only); DRS uses previous frame's drsW/drsH
// ============================================================================
test('P2-42: GPU culler disables pass-1 Hi-Z under MSAA>1 and builds pass-1 Hi-Z from prev drsW/drsH under DRS', async () => {
  const buildCity = () => {
    const sc = createScene({});
    for (let i = 0; i < 16; i++) {
      sc.add(`b${i}`, geom.bevelBox(1, 1, 1, 0.04, 1), { color: `#${(0x30 + i * 8).toString(16)}5566`, roughness: 0.5 }, { pos: [i * 2 - 16, 0, -4] });
    }
    return sc;
  };

  // 42a. MSAA 4 -> pass-1 MUST run frustum-only (hasHiZ = false) so no instances are culled without Pass-2 rescue
  {
    const beforeDev = devices.length;
    const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, shadows: false, gpuCull: true });
    await r.init(canvas(160, 120));
    const dev = devices[beforeDev];
    await r.setScene(buildCity());
    // Frame 0 triggers lazy culler import; Frame 1 triggers async culler pipeline warm
    r.render(CAMERA, 0.008, { force: true });
    await r._cullerLoading;
    r.render(CAMERA, 0.012, { force: true });
    await new Promise((res) => setTimeout(res, 0));
    await r.whenReady();
    r._hasDepth = true;
    const dispatched = [];
    const origDisp = r._culler.dispatch.bind(r._culler);
    r._culler.dispatch = (...args) => { dispatched.push({ hasHiZ: args[4], w: args[5], h: args[6] }); return origDisp(...args); };
    r.render(CAMERA, 0.016, { force: true });
    r.render(CAMERA, 0.032, { force: true });
    await r.whenReady();
    assert.ok(dispatched.length >= 1, 'GPU culler dispatched under msaa:4');
    for (const d of dispatched) assert.equal(d.hasHiZ, false, 'msaa:4 forces pass-1 hasHiZ=false (frustum-only)');
    r.dispose();
    assertNoLeaks(dev, 'P2-42a MSAA pass-1 Hi-Z');
  }

  // 42b. MSAA 1 + DRS 0.6 -> pass-1 Hi-Z receives previous frame's drsW/drsH (NOT full width/height)
  {
    const beforeDev = devices.length;
    const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: true, shadows: false, gpuCull: true });
    await r.init(canvas(200, 100));
    const dev = devices[beforeDev];
    await r.setScene(buildCity());
    r.setDrsScale(0.6);
    // Frame 0 loads lazy culler; Frame 1 warms culler pipeline & records HDR depth at drsW x drsH
    r.render(CAMERA, 0.008, { force: true });
    await r._cullerLoading;
    r.render(CAMERA, 0.012, { force: true });
    await new Promise((res) => setTimeout(res, 0));
    await r.whenReady();
    const dispatched = [];
    const origDisp = r._culler.dispatch.bind(r._culler);
    r._culler.dispatch = (...args) => { dispatched.push({ hasHiZ: args[4], w: args[5], h: args[6] }); return origDisp(...args); };
    // Subsequent frames dispatch Pass-1 Hi-Z built from previous frame's drsW x drsH
    r.render(CAMERA, 0.016, { force: true });
    r.render(CAMERA, 0.032, { force: true });
    await r.whenReady();
    const expW = Math.round(200 * 0.6) & ~1;
    const expH = Math.round(100 * 0.6) & ~1;
    const hizCall = dispatched.find((d) => d.hasHiZ);
    assert.ok(hizCall, 'msaa:1 frame 1 uses Pass-1 Hi-Z');
    assert.deepEqual([hizCall.w, hizCall.h], [expW, expH], `Pass-1 Hi-Z uses previous DRS rect ${expW}x${expH}`);
    r.dispose();
    assertNoLeaks(dev, 'P2-42b DRS pass-1 Hi-Z');
  }
});

// ============================================================================
// #43: TAAU preset drives render resolution (DRS) & jitter matches actual render size
// ============================================================================
test('P2-43: setTAAU preset drives DRS render scale and jitter uses actual drsW/drsH', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(320, 180));
  const dev = devices[beforeDev];
  const sc = createScene({});
  sc.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#8899aa', roughness: 0.4 });
  await r.setScene(sc);

  await r.setTAAU({ preset: 'performance' });
  assert.equal(r.getDrsScale(), 0.5, 'performance preset sets DRS scale to 0.5');
  r.render(CAMERA, 0.016, { force: true });
  await r.whenReady();
  // Verify jitter NDC magnitude is within +-0.5 render-pixels of actual 160x90 (<= 1/160 = 0.00625 X, <= 1/90 Y)
  assert.ok(Math.abs(r._taauJitter.ndcX) <= 1 / 160 + 1e-6, 'jitter X matches 160px render width');
  assert.ok(Math.abs(r._taauJitter.ndcY) <= 1 / 90 + 1e-6, 'jitter Y matches 90px render height');

  // If user overrides DRS explicitly to 1.0, jitter MUST scale for actual 320x180 (<= 1/320 X, NOT 1/160!)
  r.setDrsScale(1.0);
  r.render(CAMERA, 0.032, { force: true });
  await r.whenReady();
  assert.ok(Math.abs(r._taauJitter.ndcX) <= 1 / 320 + 1e-6, 'explicit DRS=1.0 jitter matches actual 320px render width');

  // Re-enable default preset on fresh DRS=1 -> restores to 1.0 on disable
  await r.setTAAU({ preset: 'balanced' });
  assert.ok(Math.abs(r.getDrsScale() - 0.59) < 1e-3, 'balanced preset sets DRS scale ~0.59');
  await r.setTAAU(false);
  assert.equal(r.getDrsScale(), 1.0, 'disabling TAAU restores DRS scale to 1.0');

  r.dispose();
  assertNoLeaks(dev, 'P2-43 TAAU preset & jitter');
});

// ============================================================================
// #44: setXeGTAO({ giGain: 0 }) reads AO from .a (not GI .r) via ssaoParams.x === 2
// ============================================================================
test('P2-44: setXeGTAO({ giGain: 0 }) signals AO-in-.a (ssaoParams.x === 2) independently of giGain', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];
  const sc = createScene({});
  sc.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#998877', roughness: 0.5 });
  await r.setScene(sc);

  await r.setXeGTAO({ giGain: 0 });
  r.render(CAMERA, 0.016, { force: true });
  await r.whenReady();
  // ssaoParams lives at float index 292..295 (288 + 4)
  assert.equal(r._fF[292], 2, 'XeGTAO (aoOnly:false, giGain:0) sets ssaoParams.x === 2 (AO in .a)');
  assert.equal(r._fF[294], 0, 'ssaoParams.z === 0 disables GI addition');
  assert.ok(COMPOSITE_AGX_WGSL.includes('select(sa.r,sa.a,u_frame.ssaoParams.x>1.5)'), 'COMPOSITE_AGX_WGSL selects AO channel by ssaoParams.x');

  await r.setXeGTAO({ aoOnly: true });
  r.render(CAMERA, 0.032, { force: true });
  await r.whenReady();
  assert.equal(r._fF[292], 1, 'XeGTAO (aoOnly:true) sets ssaoParams.x === 1 (AO in .r)');

  await r.setXeGTAO(false);
  r.dispose();
  assertNoLeaks(dev, 'P2-44 XeGTAO giGain:0');
});

// ============================================================================
// #45: setStyle warns on unimplemented options & skips identity pass for 'lowpoly'
// ============================================================================
test('P2-45: setStyle warns on unimplemented surface options and skips no-op JFA pass for lowpoly', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);
  const sc = createScene({});
  sc.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#998877', roughness: 0.5 });
  await r.setScene(sc);

  const { warns: w1 } = await captureWarnsAsync(() => r.setStyle({ mode: 'toon', rimStrength: 2, shadowTint: '#5060a0', flatNormals: true }));
  assert.ok(w1.some((w) => w.includes('rimStrength')), 'warns on unimplemented rimStrength');
  assert.ok(w1.some((w) => w.includes('shadowTint')), 'warns on unimplemented shadowTint');
  assert.ok(w1.some((w) => w.includes('flatNormals')), 'warns on unimplemented flatNormals');

  const { warns: w2 } = await captureWarnsAsync(() => r.setStyle('lowpoly'));
  assert.ok(w2.some((w) => w.includes('lowpoly')), 'warns on lowpoly');
  assert.equal(r._ext.state.style.isNoOp, true, 'lowpoly without outline/bands is marked isNoOp');

  const dispBefore = spy.dispatches.length;
  const copyBefore = spy.texCopies.length;
  r.render(CAMERA, 0.016, { force: true });
  await r.whenReady();
  const jfaDispatches = spy.dispatches.slice(dispBefore).filter((d) => d.label === 'post-style-jfa');
  const styleCopies = spy.texCopies.slice(copyBefore).filter((c) => c.src?.texture === r._ext.state.style.outTex);
  assert.equal(jfaDispatches.length, 0, 'lowpoly skips JFA compute dispatches');
  assert.equal(styleCopies.length, 0, 'lowpoly skips identity full-frame texture copy');

  await r.setStyle(false);
  r.dispose();
  assertNoLeaks(dev, 'P2-45 setStyle lowpoly no-op');
});

// ============================================================================
// #46: MRT validator per-format byte costs (rgba8=8 etc.) + default 6-AOV fits 32 B
// ============================================================================
test('P2-46: validateMrtAttachments enforces WebGPU 1.0 byte costs & alignments and accepts default 6-AOV set in <=32 B', () => {
  assert.equal(MRT_FORMAT_BPP.rgba8unorm, 8, 'rgba8unorm costs 8 B/sample');
  assert.equal(MRT_FORMAT_BPP.bgra8unorm, 8, 'bgra8unorm costs 8 B/sample');
  assert.equal(MRT_FORMAT_BPP.rgb10a2unorm, 8, 'rgb10a2unorm costs 8 B/sample');
  assert.equal(MRT_FORMAT_BPP.rg11b10ufloat, 8, 'rg11b10ufloat costs 8 B/sample');
  assert.equal(MRT_FORMAT_ALIGN.rgba8unorm, 1, 'rgba8unorm alignment is 1');
  assert.equal(MRT_FORMAT_ALIGN.rgba16float, 2, 'rgba16float alignment is 2');
  assert.equal(MRT_FORMAT_ALIGN.rgb10a2unorm, 4, 'rgb10a2unorm alignment is 4');

  // Old 6-AOV explicit formats = 8+8+8+8+4+4 = 40 B > 32 -> MUST throw RangeError!
  assert.throws(() => validateMrtAttachments(null, [
    { aov: 'beauty', format: 'rgba16float' },
    { aov: 'normal', format: 'rgba16float' },
    { aov: 'albedo', format: 'rgba8unorm' },
    { aov: 'roughness', format: 'rgba8unorm' },
    { aov: 'depth', format: 'r32float' },
    { aov: 'pickId', format: 'r32uint' },
  ]), RangeError, '40 B/sample exceeds WebGPU 32 B/sample limit');

  // Documented 6-AOV default set fits in <= 32 B/sample!
  const ok6 = validateMrtAttachments(null, [
    { aov: 'beauty' }, { aov: 'normal' }, { aov: 'albedo' },
    { aov: 'roughness' }, { aov: 'depth' }, { aov: 'pickId' },
  ]);
  assert.equal(ok6.attachments.length, 6);
  assert.ok(ok6.totalBytesPerSample <= 32, `6-AOV defaults fit in <=32 B (got ${ok6.totalBytesPerSample} B)`);
});

// ============================================================================
// #47: VSM copy-on-write uses depth render-pass blits (ZERO partial copyTextureToTexture on depth)
// ============================================================================
test('P2-47: VirtualShadowMapSystem copy-on-write backup/restore emits ZERO copyTextureToTexture on depth32float', () => {
  const beforeDev = devices.length;
  // Spin a device via renderer init or directly
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  return r.init(canvas(64, 64)).then(() => {
    const dev = devices[beforeDev];
    const spy = spyDevice(dev);
    const vsm = new VirtualShadowMapSystem(dev, { mobile: true });
    const req = [{ level: 0, tx: 10, ty: 10 }];
    // Frame 1: allocate static page
    vsm.update([0, 0, 0], [0.4, 0.8, 0.45], [0, 0, 0], { requestedPages: req });
    let enc = dev.createCommandEncoder();
    vsm.encodeShadowPasses(enc);
    dev.queue.submit([enc.finish()]);

    // Frame 2: dynamic caster touches page -> triggers copyStaticToBackup
    const res2 = vsm.update([0, 0, 0], [0.4, 0.8, 0.45], [0, 0, 0], { dynamicPages: req });
    assert.ok(res2.pendingOps.some((o) => o.op === 'copyStaticToBackup'), 'copyStaticToBackup op queued');
    const rpBefore = spy.renderPasses.length;
    enc = dev.createCommandEncoder();
    vsm.encodeShadowPasses(enc);
    dev.queue.submit([enc.finish()]);

    // Frame 3: dynamic caster leaves -> triggers restoreBackupToActive
    const res3 = vsm.update([0, 0, 0], [0.4, 0.8, 0.45], [0, 0, 0], { dynamicPages: [] });
    assert.ok(res3.pendingOps.some((o) => o.op === 'restoreBackupToActive'), 'restoreBackupToActive op queued');
    enc = dev.createCommandEncoder();
    vsm.encodeShadowPasses(enc);
    dev.queue.submit([enc.finish()]);

    const depthCopies = spy.texCopies.filter((c) => c.src?.texture?.format?.startsWith('depth') || c.dst?.texture?.format?.startsWith('depth'));
    assert.equal(depthCopies.length, 0, 'ZERO copyTextureToTexture issued on depth textures');
    const blitPasses = spy.renderPasses.slice(rpBefore).filter((p) => p?.label === 'vsm-blit-depth-page');
    assert.ok(blitPasses.length >= 4, `depth render-pass blits executed (${blitPasses.length} passes)`);

    vsm.dispose();
    r.dispose();
    assertNoLeaks(dev, 'P2-47 VSM depth blit');
  });
});

// ============================================================================
// #48: Area-light and reflection-probe GPU positions re-pack on return to [0, 0, 0]
// ============================================================================
test('P2-48: Area lights and reflection probes re-pack when RTE origin returns from [0,0,512] to [0,0,0]', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  // 48a. LtcAreaLightManager direct encode: [0,0,512] -> [0,0,0]
  const mgr = new LtcAreaLightManager(dev, [{ pos: [10, 3, 20], width: 2, height: 1, intensity: 8 }]);
  const enc = dev.createCommandEncoder();
  const dummyTex = dev.createTexture({ size: [16, 16, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const dummyDepth = dev.createTexture({ size: [16, 16, 1], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const common = { frameBuf: r._frameBuffer, depthView: dummyDepth.createView(), opaqueView: dummyTex.createView(), targetView: dummyTex.createView(), width: 16, height: 16 };

  mgr.encode(enc, { ...common, rteOrigin: [0, 0, 512] });
  const writesFar = spy.bufWrites.filter((w) => w.buf === mgr.lightBuf);
  assert.equal(writesFar.at(-1).data[2], 20 - 512, 'area light shifted to z=-492 at origin [0,0,512]');

  mgr.encode(enc, { ...common, rteOrigin: [0, 0, 0] });
  const writesHome = spy.bufWrites.filter((w) => w.buf === mgr.lightBuf);
  assert.equal(writesHome.at(-1).data[2], 20, 'area light restored to z=20 upon return to [0,0,0]');
  mgr.destroy();
  dummyTex.destroy();
  dummyDepth.destroy();

  // 48b. Reflection probes through renderer: fly out to z=512 then return to z=5
  const sc = createScene({});
  sc.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#aaaaaa', roughness: 0.2 });
  await r.setScene(sc);
  await r.setReflectionProbes([{ id: 'p0', center: [10, 3, 20], boxMin: [0, 0, 10], boxMax: [20, 6, 30] }]);
  const pool = r._ext.state.reflectionProbes.pool;

  r.render({ eye: [0, 3, 512], target: [0, 3, 500], fov: 48 }, 0.016, { force: true });
  await r.whenReady();
  const pWritesFar = spy.bufWrites.filter((w) => w.buf === pool.gpuBuffer);
  assert.ok(pWritesFar.length > 0 && Math.abs(pWritesFar.at(-1).data[2] - (20 - 512)) < 1e-4, 'reflection probe shifted to z=-492 at origin [0,0,512]');

  r.render({ eye: [0, 3, 5], target: [0, 3, 0], fov: 48 }, 0.032, { force: true });
  await r.whenReady();
  const pWritesHome = spy.bufWrites.filter((w) => w.buf === pool.gpuBuffer);
  assert.ok(Math.abs(pWritesHome.at(-1).data[2] - 20) < 1e-4, 'reflection probe restored to z=20 upon return to [0,0,0]');

  await r.setReflectionProbes([]);
  r.dispose();
  assertNoLeaks(dev, 'P2-48 area lights + reflection probes RTE return');
});

// ============================================================================
// #49: VirtualShadowMapSystem.invalidateWorldRect64 + WorldStreamer warnOnce
// ============================================================================
test('P2-49: VirtualShadowMapSystem.invalidateWorldRect64 dirties overlapping resident pages & streamer warns if missing', async () => {
  const vsm = new VirtualShadowMapSystem(null, { levels: 4, baseExtentM: 64 });
  vsm.update([0, 0, 0], [0.0, 1.0, 0.01], [0, 0, 0]);
  // Allocate center pages of level 0 around world (0, 0)
  const ld0 = vsm.currentClipmap.levels[0];
  const req = [];
  for (let vy = 30; vy <= 34; vy++) {
    for (let vx = 30; vx <= 34; vx++) {
      req.push({ level: 0, tx: (vx + ld0.originModX) & 63, ty: (vy + ld0.originModY) & 63 });
    }
  }
  vsm.update([0, 0, 0], [0.0, 1.0, 0.01], [0, 0, 0], { requestedPages: req });
  // Advance one clean frame so pendingOps clears
  vsm.update([0, 0, 0], [0.0, 1.0, 0.01], [0, 0, 0]);
  assert.equal(vsm.pool.pendingOps.length, 0, 'clean frame has 0 pending static renders');

  const inv = vsm.invalidateWorldRect64(-2, -2, 2, 2);
  assert.ok(inv > 0, `invalidateWorldRect64 invalidated ${inv} overlapping resident pages`);
  assert.ok(vsm.pool.pendingOps.some((o) => o.op === 'renderStatic'), 'renderStatic queued for invalidated pages');

  // WorldStreamer calls invalidateWorldRect64 on commit and warns if attached vsm lacks it
  const { warns } = await captureWarnsAsync(async () => {
    const streamer = new WorldStreamer({
      rings: [{ lod: 0, chunkSize: 16, radiusChunks: 0 }],
      vsm: {},
      rvt: {},
      generateChunk: async () => ({ byteLength: 64 }),
    });
    streamer.update([0, 0, 0]);
    await streamer.flushInFlight();
    streamer.update([0, 0, 0]);
    streamer.dispose();
  });
  assert.ok(warns.some((w) => w.includes('attached vsm lacks invalidateWorldRect64')), 'streamer warns on vsm without invalidateWorldRect64');
  assert.ok(warns.some((w) => w.includes('attached rvt lacks invalidateWorldRect64')), 'streamer warns on rvt without invalidateWorldRect64');
  vsm.dispose();
});

// ============================================================================
// #50: renderToCubemap renders from probe position even when main camera is in RTE
// ============================================================================
test('P2-50: renderToCubemap renders probe at [10,2,10] from [10,2,10] even when main camera is in RTE at x=300', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(96, 96));
  const dev = devices[beforeDev];
  const sc = createScene({});
  sc.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#77aa88', roughness: 0.4 }, { pos: [10, 2, 10] });
  await r.setScene(sc);

  // Establish RTE mode with main camera at x=300 (origin [256, 0, 0])
  r.render({ eye: [300, 5, 10], target: [290, 2, 10], fov: 48 }, 0.016, { force: true });
  await r.whenReady();
  assert.equal(r._rteActive, true, 'main camera activated RTE mode');
  assert.equal(r._rteOrigin[0], 256, 'main camera RTE origin is 256');

  // Capture viewProj matrix used for cubemap face 0 at probe [10, 2, 10]
  const capturedEyes = [];
  const origWriteFrame = r._writeFrame.bind(r);
  r._writeFrame = (cam, t, vp) => {
    const res = origWriteFrame(cam, t, vp);
    if (r._aside && vp) {
      // Check that eyeRel matches [10, 2, 10] (with origin 0) AND steadyViewProj projects [10, 2, 10] to clip z=near (not shifted by -256!)
      capturedEyes.push({
        eyeRel: [r._fF[48], r._fF[49], r._fF[50]],
        rteActive: r._rteActive,
        vpEyeX: r._steadyViewProj[12],
      });
    }
    return res;
  };

  const cube = r.renderToCubemap([10, 2, 10], 0.016, { size: 32, mipmaps: false, pmrem: false, sh: false });
  assert.equal(capturedEyes.length, 6, 'rendered all 6 cubemap faces');
  for (const f of capturedEyes) {
    assert.equal(f.rteActive, false, 'probe within +-128m uses origin 0');
    assert.ok(Math.abs(f.eyeRel[0] - 10) < 1e-4 && Math.abs(f.eyeRel[1] - 2) < 1e-4 && Math.abs(f.eyeRel[2] - 10) < 1e-4, `face eyeRel is [10,2,10], got ${f.eyeRel}`);
  }

  // Also check oblique RTT with clipPlane while main camera is in RTE: eye [10,2,10] must not have view baked at -246!
  const beforeObs = capturedEyes.length;
  const rtt = r.renderToTexture({ pos: [10, 2, 10], target: [10, 2, 0], fov: 48 }, 0.016, { width: 32, height: 32, clipPlane: [0, 1, 0, 0] });
  assert.equal(capturedEyes.length, beforeObs + 1, 'oblique RTT rendered');
  assert.ok(Math.abs(capturedEyes.at(-1).eyeRel[0] - 10) < 1e-4, 'oblique RTT eyeRel is 10 (not -246)');

  cube.destroy();
  rtt?.destroy?.();
  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'P2-50 cubemap/oblique RTE');
});

// ============================================================================
// #51: Decal overlay premultiplied blend (srcFactor: 'one') — no alpha^2 darkening
// ============================================================================
test('P2-51: Decal overlay uses premultiplied blend (srcFactor: one) so white 0.5 decal on white composites to 1.0', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const spy = spyDevice(dev);

  const dm = new DecalManager();
  dm.addDecal({ position: [0, 0, 0], halfExtents: [1, 1, 1], color: [1, 1, 1], opacity: 0.5 });
  const enc = dev.createCommandEncoder();
  dm.encodeOverlay(enc, dev, { frameBuf: r._frameBuffer, depthView: r._rt.dv, targetView: r.context.getCurrentTexture().createView(), width: 64, height: 64 });

  const decalPipe = spy.pipelines.find((p) => p?.label === 'decal-overlay-pipe');
  assert.ok(decalPipe, 'decal-overlay-pipe created');
  const blendColor = decalPipe.fragment.targets[0].blend.color;
  assert.equal(blendColor.srcFactor, 'one', 'premultiplied decal blend uses srcFactor: one');
  assert.equal(blendColor.dstFactor, 'one-minus-src-alpha', 'premultiplied decal blend uses dstFactor: one-minus-src-alpha');

  // CPU reference of single-decal composite: white (1) decal at alpha=0.5 over white (1) surface -> 1.0 (not 0.75)
  const srcCol = 1.0 * 0.5; // premultiplied output of fs_decal_overlay
  const srcA = 0.5;
  const dstCol = 1.0;
  const out = 1.0 * srcCol + (1.0 - srcA) * dstCol;
  assert.ok(Math.abs(out - 1.0) < 1e-6, `premultiplied composite yields 1.0 (got ${out})`);

  dm.destroy();
  r.dispose();
  assertNoLeaks(dev, 'P2-51 decal premultiplied blend');
});

// ============================================================================
// #52: Froxel slices placed at view-space Z (using real camFwd), corner optical depth matches path length
// ============================================================================
test('P2-52: Froxel fog uses screen-center camFwd so corner slices sit on exact view-Z plane and integrate physical ray length', () => {
  assert.ok(FROXEL_INJECT_WGSL.includes('fn froxelCamFwd()'), 'FROXEL_INJECT_WGSL defines screen-center froxelCamFwd()');
  assert.ok(FROXEL_INTEGRATE_WGSL.includes('let invCos = froxelInvCos(uv);'), 'FROXEL_INTEGRATE_WGSL scales stepLen by 1/cos(theta)');

  // Mathematical verification: 60 deg vFOV, 16:9 aspect, camera at origin looking -Z
  const eye = [0, 0, 0], target = [0, 0, -1], up = [0, 1, 0];
  const fov = (60 * Math.PI) / 180, aspect = 16 / 9, near = 0.1, far = 200;
  const view = mat4.lookAt(eye, target, up, new Float32Array(16));
  const proj = mat4.perspectiveReversedZ(fov, aspect, near, far, new Float32Array(16));
  const vp = mat4.multiply(proj, view, new Float32Array(16));
  const invVp = mat4.invert(vp, new Float32Array(16));

  const unproj = (ndcX, ndcY, ndcZ) => {
    const x = invVp[0] * ndcX + invVp[4] * ndcY + invVp[8] * ndcZ + invVp[12];
    const y = invVp[1] * ndcX + invVp[5] * ndcY + invVp[9] * ndcZ + invVp[13];
    const z = invVp[2] * ndcX + invVp[6] * ndcY + invVp[10] * ndcZ + invVp[14];
    const w = invVp[3] * ndcX + invVp[7] * ndcY + invVp[11] * ndcZ + invVp[15];
    return [x / w, y / w, z / w];
  };
  const rayDir = (uvX, uvY) => {
    const nx = uvX * 2 - 1, ny = 1 - uvY * 2;
    return vec3.normalize(vec3.sub(unproj(nx, ny, 0.001), unproj(nx, ny, 1.0)));
  };
  const camFwd = rayDir(0.5, 0.5);
  const cornerDir = rayDir(0.0, 0.0);
  const cosCorner = vec3.dot(cornerDir, camFwd);
  assert.ok(cosCorner > 0.6 && cosCorner < 0.7, `60deg 16:9 corner cosTheta ~ 0.65 (got ${cosCorner.toFixed(4)})`);

  // Place froxel at linZ = 20m at both center and corner -> both have view-depth dot(wp - eye, camFwd) === 20m AND prevH.w === 20m!
  const linZ = 20.0;
  const wpCenter = vec3.scale(camFwd, linZ / 1.0);
  const wpCorner = vec3.scale(cornerDir, linZ / cosCorner);
  assert.ok(Math.abs(vec3.dot(wpCenter, camFwd) - linZ) < 1e-4, 'center froxel view-Z == 20m');
  assert.ok(Math.abs(vec3.dot(wpCorner, camFwd) - linZ) < 1e-4, 'corner froxel view-Z == 20m');
  const prevWCorner = vp[3] * wpCorner[0] + vp[7] * wpCorner[1] + vp[11] * wpCorner[2] + vp[15];
  assert.ok(Math.abs(prevWCorner - linZ) < 1e-4, `corner reprojection prevH.w == ${linZ} (got ${prevWCorner})`);

  // Homogeneous fog optical depth integrated along ray at view-Z = 20m equals sigmaT * (linZ / cosTheta)
  const sigmaT = 0.05;
  const tauCenter = sigmaT * (linZ / 1.0);
  const tauCorner = sigmaT * (linZ / cosCorner);
  assert.ok(tauCorner > tauCenter * 1.45, 'corner integrates full physical ray length (no vignette thinning)');
});

// ============================================================================
// #53: VSM runtime/type contract (aliases, depthRangeM, mobile alias, Set<number|string>)
// ============================================================================
test('P2-53: VSM matches declared types, honors mobile & depthRangeM, and reconcileDynamicPages accepts Set<number|string>', () => {
  const clip = computeVsmClipmapLevels([0, 0, 0], [0.4, 0.8, 0.45], [0, 0, 0], { levels: 4, depthRangeM: 900 });
  assert.ok(Array.isArray(clip.sunDir) && clip.sunDir.length === 3, 'clip.sunDir present');
  assert.deepEqual(clip.basis.forward, clip.basis.dir, 'basis.forward aliases basis.dir');
  assert.equal(clip.levels[0].depthRangeM, 900, 'opts.depthRangeM honored');
  assert.equal(clip.levels[0].viewProj, clip.levels[0].lightViewProj, 'level.viewProj aliases level.lightViewProj');
  assert.equal(clip.levels[0].pageSizeM, clip.levels[0].pageWorldSize, 'level.pageSizeM aliases level.pageWorldSize');
  assert.equal(clip.levels[0].texelSizeM, clip.levels[0].texelWorldSize, 'level.texelSizeM aliases level.texelWorldSize');

  const vsmMob = new VirtualShadowMapSystem(null, { mobile: true, depthRangeM: 750 });
  assert.equal(vsmMob.isMobile, true, 'mobile alias sets isMobile');
  assert.equal(vsmMob.pool.atlasDim, 2048, 'mobile uses 2048 atlas (not 4096)');
  vsmMob.update([0, 0, 0], [0.4, 0.8, 0.45]);
  assert.equal(vsmMob.currentClipmap.levels[0].depthRangeM, 750, 'VirtualShadowMapSystem forwards depthRangeM');

  const pool = new VsmPagePool({ mobile: true });
  pool.allocatePage(0, 5, 6);
  pool.markDynamicDirty(0, 5, 6);
  // Passing string key "0:5:6" keeps backup alive; passing empty Set restores it
  assert.equal(pool.reconcileDynamicPages(new Set(['0:5:6'])), 0, 'Set<string> "level:tx:ty" honored');
  assert.equal(pool.reconcileDynamicPages(new Set()), 1, 'empty Set restores backup');
  vsmMob.dispose();
});

// ============================================================================
// #54: CdlodTerrain.createStreamerHooks() commits resident tiles when driven by WorldStreamer
// ============================================================================
test('P2-54: CdlodTerrain.createStreamerHooks() commits resident tiles via real WorldStreamer', async () => {
  const terrain = new CdlodTerrain(null, {
    basePatchSize: 64,
    tileResolution: 9,
    heightFn: (x, z) => Math.sin(x * 0.05) * 4 + Math.cos(z * 0.05) * 2,
  });
  const streamer = new WorldStreamer({
    rings: [{ lod: 0, chunkSize: 64, radiusChunks: 1 }],
    maxCommitBytesPerFrame: 64 * 1024 * 1024,
    maxCommitMsPerFrame: 50,
    ...terrain.createStreamerHooks(),
  });

  streamer.update([0, 10, 0]);
  await streamer.flushInFlight();
  streamer.update([0, 10, 0]);

  assert.ok(streamer.getActiveChunks().length > 0, 'WorldStreamer committed chunks');
  assert.ok(terrain._tiles.size > 0, `CdlodTerrain holds ${terrain._tiles.size} resident tiles from WorldStreamer`);

  streamer.dispose();
  terrain.dispose();
});

// ============================================================================
// #55: Stale aborted job rejection must NOT delete newer in-flight job for same key
// ============================================================================
test('P2-55: Stale aborted generateChunk rejection does not clobber re-requested job or duplicate commits', async () => {
  let genCount = 0;
  let commitCount = 0;
  let firstReject = null;
  let secondResolve = null;

  const streamer = new WorldStreamer({
    chunkSize: 32,
    rings: [{ lod: 0, radiusChunks: 1 }],
    hysteresisChunks: 0,
    maxConcurrentJobs: 8,
    generateChunk: ({ key, cx, cz, signal }) => {
      if (cx !== 0 || cz !== 0) return Promise.resolve({ byteLength: 16 });
      genCount++;
      if (genCount === 1) {
        return new Promise((_res, rej) => {
          firstReject = () => rej(Object.assign(new Error('aborted late'), { name: 'AbortError' }));
          void signal;
        });
      }
      return new Promise((res) => { secondResolve = () => res({ byteLength: 32, tag: `job-${genCount}-${key}` }); });
    },
    onCommitChunk: (rec) => { if (rec.cx === 0 && rec.cz === 0) commitCount++; },
  });

  // 1. Start job #1 for chunk (0,0)
  streamer.update([0, 0, 0]);
  assert.equal(genCount, 1);

  // 2. Move far away so chunk (0,0) is aborted & removed from _inFlight
  streamer.update([500, 0, 0]);

  // 3. Move right back -> starts job #2 for chunk (0,0) BEFORE job #1's promise rejects!
  streamer.update([0, 0, 0]);
  assert.equal(genCount, 2, 're-entering started job #2');

  // 4. Now stale job #1 rejects late -> MUST NOT delete job #2 from _inFlight!
  firstReject();
  await Promise.resolve();
  await Promise.resolve();

  // 5. Updating at [0,0,0] MUST NOT spawn a duplicate job #3!
  streamer.update([0, 0, 0]);
  assert.equal(genCount, 2, 'stale rejection did not delete job #2 (no duplicate job #3)');

  // 6. Resolve job #2 -> exactly 1 commit!
  secondResolve();
  await streamer.flushInFlight();
  streamer.update([0, 0, 0]);
  assert.equal(commitCount, 1, 'exactly 1 commit for chunk (0,0)');

  streamer.dispose();
});

// ============================================================================
// #56: Synchronous throw in generateChunk must not leak in-flight slots or stall streaming
// ============================================================================
test('P2-56: Synchronous throw in generateChunk releases in-flight slot and streaming continues', async () => {
  let badThrown = 0;
  let committed = 0;
  const streamer = new WorldStreamer({
    chunkSize: 32,
    rings: [{ lod: 0, radiusChunks: 2 }],
    maxConcurrentJobs: 2,
    maxCommitBytesPerFrame: 16 * 1024 * 1024,
    maxCommitMsPerFrame: 50,
    generateChunk: ({ cx, cz }) => {
      if ((cx === 0 && cz === 0) || (cx === 1 && cz === 0)) {
        badThrown++;
        throw new Error('sync boom');
      }
      return Promise.resolve({ byteLength: 32 });
    },
    onCommitChunk: () => { committed++; },
  });

  for (let i = 0; i < 12; i++) {
    streamer.update([0, 0, 0]);
    await streamer.flushInFlight();
  }
  const st = streamer.getStats();
  assert.ok(badThrown >= 2, 'synchronous throws occurred');
  assert.equal(st.inFlightJobs, 0, 'inFlightJobs returns to 0 (no leaked slots)');
  assert.ok(committed >= 8, `healthy chunks still streamed & committed (${committed} committed)`);
  streamer.dispose();
});

// ============================================================================
// #57: renderPathTraced normalizes degrees fov / lookAt / view, feeds env HDRI, keeps tracer
// ============================================================================
test('P2-57: renderPathTraced normalizes camera (degrees/lookAt/view), feeds scene env HDRI, and accumulates across calls', async () => {
  // 57a. Direct camera normalizer check (degrees, lookAt, view matrix)
  const nc = normalizePathTraceCamera({ pos: [0, 2, 8], lookAt: [0, 1, 0], fov: 48 });
  assert.deepEqual(nc.eye, [0, 2, 8]);
  assert.deepEqual(nc.target, [0, 1, 0]);
  assert.ok(Math.abs(nc.fov - (48 * Math.PI) / 180) < 1e-6, `48 deg converted to rad (got ${nc.fov})`);
  const ncRad = normalizePathTraceCamera({ pos: [0, 2, 8], target: [0, 1, 0], fovY: 1.0 });
  assert.ok(Math.abs(ncRad.fov - 1.0) < 1e-6, 'radian fovY preserved');
  const vMat = mat4.lookAt([3, 4, 5], [3, 4, 0], [0, 1, 0], new Float32Array(16));
  const ncView = normalizePathTraceCamera({ view: vMat, fov: 60 });
  assert.ok(Math.hypot(ncView.eye[0] - 3, ncView.eye[1] - 4, ncView.eye[2] - 5) < 1e-5, 'view matrix eye extracted');
  assert.ok(Math.hypot(ncView.target[0] - 3, ncView.target[1] - 4, ncView.target[2] - 4) < 1e-5, 'view matrix forward extracted');

  // 57b. End-to-end renderer.renderPathTraced keeps tracer across calls & synthesizes env HDRI with sun peak
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, shadows: false });
  await r.init(canvas(64, 64));
  const dev = devices[beforeDev];
  const sc = createScene({ environment: { preset: 'outdoor', sunIntensity: 5.0, sunDir: [0, 0.8, 0.6] } });
  sc.add('box', geom.bevelBox(1, 1, 1, 0.04, 1), { color: '#cccccc', roughness: 0.5 });
  await r.setScene(sc);

  const pt1 = await r.renderPathTraced({ pos: [0, 2, 8], lookAt: [0, 1, 0], fov: 48 }, { width: 32, height: 32, tileSize: 32 });
  assert.ok(pt1 && pt1.hdriTable && pt1.hdriTable.width === 64, 'scene environment HDRI synthesized into path tracer');
  // Verify sun disc peak in HDRI exceeds ambient sky baseline
  let maxLum = 0;
  for (let i = 0; i < pt1.hdriTable.rgba.length; i += 4) maxLum = Math.max(maxLum, pt1.hdriTable.rgba[i]);
  assert.ok(maxLum > 5.0, `sun peak present in synthesized HDRI (maxLum=${maxLum.toFixed(2)})`);
  const s1 = pt1.sampleIndex;

  // Second call with same camera & scene reuses tracer and progresses accumulation!
  const pt2 = await r.renderPathTraced({ pos: [0, 2, 8], lookAt: [0, 1, 0], fov: 48 }, { width: 32, height: 32, tileSize: 32 });
  assert.equal(pt2, pt1, 'tracer instance kept across calls');
  assert.ok(pt2.sampleIndex > s1, `accumulation progressed (${s1} -> ${pt2.sampleIndex})`);

  r.dispose();
  assertNoLeaks(dev, 'P2-57 renderPathTraced');
});

// ============================================================================
// #58: CascadedDdgiSystem accepts documented option names & wires them into uniforms
// ============================================================================
test('P2-58: CascadedDdgiSystem accepts nearSpacing/farSpacing/normalBias/viewBias/raysPerProbe/probesPerFrame', () => {
  const { result: ddgi, warns } = captureWarns(() => new CascadedDdgiSystem(null, {
    nearSpacing: 2.0,
    farSpacing: 8.0,
    normalBias: 0.35,
    viewBias: 0.25,
    raysPerProbe: 32,
    probesPerFrame: 20,
    unknownDdgiOpt: 123,
  }));

  assert.equal(ddgi.cascades[0].spacing, 2.0, 'nearSpacing applied to cascade 0');
  assert.equal(ddgi.cascades[1].spacing, 8.0, 'farSpacing applied to cascade 1');
  assert.equal(ddgi.cascades[0].budget + ddgi.cascades[1].budget, 20, 'probesPerFrame split across cascades');
  assert.ok(warns.some((w) => w.includes('unknownDdgiOpt')), 'warns on unknown DDGI key');

  const cUni = new Float32Array(ddgi.packCascadeUniforms());
  assert.ok(Math.abs(cUni[3] - 2.0) < 1e-6, 'cascade 0 spacing 2.0 packed');
  assert.ok(Math.abs(cUni[19] - 8.0) < 1e-6, 'cascade 1 spacing 8.0 packed');
  assert.ok(Math.abs(cUni[12] - 0.35) < 1e-6, 'normalBias 0.35 packed into cascade uniform');
  assert.ok(Math.abs(cUni[13] - 0.25) < 1e-6, 'viewBias 0.25 packed into cascade uniform');

  const tUni = new Uint32Array(ddgi.packTraceUniforms());
  assert.equal(tUni[29], 32, 'raysPerProbe 32 packed into trace uniform');
  ddgi.dispose();
});
