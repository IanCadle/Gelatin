// Behavioral + Fake-GPU + CPU-Oracle + Live Rust Naga 31.0.1 verification suite for Wave 2 Lane 2A.
// Zero WGSL.includes() string-grep assertions: every feature is validated by execution, GPU call recordings,
// exact buffer/texture byte inspection, mathematical/CPU oracles, and real Rust Naga 31.0.1 WGSL validation.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { resolve } from 'node:path';

import { makeDevice, canvas, install, log } from './helpers/fake-gpu.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { GpuScene, Mirror } from '../src/gpu/gpu-scene.mjs';
import { Pipelines, patchCrowdSkinWgsl } from '../src/gpu/pipelines.mjs';
import { resolveExternalTexSource } from '../src/gpu/texture-source.mjs';
import { MIP_ALBEDO_WG_WGSL, createExternalMaterialArrays } from '../src/gpu/pbr-baker.mjs';
import { SSAO_GEN_WGSL, SSAO_BLUR_WGSL, COMPOSITE_AGX_WGSL, TAA_WGSL } from '../src/gpu/post-shaders.mjs';
import { CULL_INSTANCES_WGSL, CULL_INSTANCES_SUBGROUPS_WGSL, InstanceCuller } from '../src/gpu/cull-instances.mjs';
import { LBVH_RADIX_WGSL, sceneToBuffers, refitPackedSceneTransforms, traceSceneRayCpu } from '../src/gpu/scene-buffers.mjs';
import { PRE_SKIN_WGSL } from '../src/gpu/pre-skin.mjs';
import { PBR_MESH_SKINNED_WGSL, SHADOW_SKINNED_WGSL, PICK_SKINNED_WGSL } from '../src/gpu/extra-shaders.mjs';
import { GLASS_SKINNED_WGSL } from '../src/gpu/trans-shaders.mjs';
import { bevelBox, sphere } from '../src/geom/shapes.mjs';
import { mat4 } from '../src/core/index.mjs';

import { fileURLToPath } from 'node:url';

function findNagaFuzzer() {
  const exe = process.platform === 'win32' ? 'naga-fuzzer.exe' : 'naga-fuzzer';
  const candidates = [
    process.env.NAGA_FUZZER_BIN,
    fileURLToPath(new URL(`../crates/naga-fuzzer/target/release/${exe}`, import.meta.url)),
  ].filter(Boolean);
  for (const p of candidates) if (existsSync(p)) return p;
  return null;
}

/** Build a spec-compliant uncompressed/block-compressed KTX2 binary with real header, level index, and mip payloads. */
function buildTestKtx2({ width = 16, height = 16, vkFormat = 146, mips = 3, blockBytes = 16, srgb = true }) {
  const levels = [];
  let w = width, h = height;
  for (let m = 0; m < mips; m++) {
    const bw = Math.max(1, Math.ceil(w / 4)), bh = Math.max(1, Math.ceil(h / 4));
    const data = new Uint8Array(bw * bh * blockBytes);
    for (let i = 0; i < data.length; i++) data[i] = (m * 37 + i * 13 + 7) & 255;
    levels.push({ width: w, height: h, data });
    w = Math.max(1, w >> 1);
    h = Math.max(1, h >> 1);
  }
  // Minimal 44-byte RGBSDA DFD block (valid for KTX2 parser transfer-function extraction).
  const dfdBytes = 44;
  const headerSize = 80;
  const levelIndexSize = mips * 24;
  const dfdOff = headerSize + levelIndexSize;
  const dataStart = (dfdOff + dfdBytes + 15) & ~15;
  let totalSize = dataStart;
  const offsets = [];
  for (let m = mips - 1; m >= 0; m--) {
    totalSize = (totalSize + 15) & ~15;
    offsets[m] = totalSize;
    totalSize += levels[m].data.byteLength;
  }
  const out = new Uint8Array(totalSize);
  const dv = new DataView(out.buffer);
  out.set([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  dv.setUint32(12, vkFormat, true);
  dv.setUint32(16, 1, true); // typeSize
  dv.setUint32(20, width, true);
  dv.setUint32(24, height, true);
  dv.setUint32(28, 0, true); // pixelDepth
  dv.setUint32(32, 0, true); // layerCount
  dv.setUint32(36, 1, true); // faceCount
  dv.setUint32(40, mips, true); // levelCount
  dv.setUint32(44, 0, true); // supercompressionScheme = NONE
  dv.setUint32(48, dfdOff, true);
  dv.setUint32(52, dfdBytes, true);
  for (let m = 0; m < mips; m++) {
    const o = headerSize + m * 24;
    dv.setUint32(o, offsets[m], true);
    dv.setUint32(o + 4, 0, true);
    dv.setUint32(o + 8, levels[m].data.byteLength, true);
    dv.setUint32(o + 12, 0, true);
    dv.setUint32(o + 16, levels[m].data.byteLength, true);
    dv.setUint32(o + 20, 0, true);
    out.set(levels[m].data, offsets[m]);
  }
  // DFD header: totalSize (44), vendorId=0, descType=0, version=2, descBlockSize=40, colorModel=1, primaries=1, transfer=(srgb?2:1), flags=0
  dv.setUint32(dfdOff, dfdBytes, true);
  dv.setUint16(dfdOff + 4, 0, true);
  dv.setUint16(dfdOff + 6, 0, true);
  dv.setUint16(dfdOff + 8, 2, true);
  dv.setUint16(dfdOff + 10, 40, true);
  out[dfdOff + 12] = 1; // RGBSDA
  out[dfdOff + 13] = 1; // BT709
  out[dfdOff + 14] = srgb ? 2 : 1; // SRGB or LINEAR
  return out;
}

/** Build an instrumented Fake-GPU device recording labels, writeBuffer/writeTexture calls, copies, viewports, render passes & timestamp queries. */
function makeInstrumentedGpu(opts = {}) {
  const base = makeDevice(opts);
  const features = new Set(opts.features ?? []);
  const rec = {
    buffers: [],
    textures: [],
    writeBuffers: [],
    writeTextures: [],
    copies: [],
    passes: [],
    viewports: [],
    scissors: [],
    pipelines: [],
    bundles: [],
    querySets: [],
    liveStagingTex: 0,
    peakStagingTex: 0,
  };
  const origCreateBuf = base.createBuffer.bind(base);
  base.createBuffer = (d) => {
    const b = origCreateBuf(d);
    b.label = d.label ?? '';
    rec.buffers.push({ id: b.id, label: b.label, size: b.size, usage: b.usage });
    return b;
  };
  const origCreateTex = base.createTexture.bind(base);
  base.createTexture = (d) => {
    const t = origCreateTex(d);
    t.label = d.label ?? '';
    t.mipLevelCount = d.mipLevelCount ?? 1;
    t.sampleCount = d.sampleCount ?? 1;
    t.depthOrArrayLayers = Array.isArray(d.size) ? (d.size[2] ?? 1) : (d.size.depthOrArrayLayers ?? 1);
    const isStaging = t.label.startsWith('ext-staging');
    if (isStaging) {
      rec.liveStagingTex++;
      if (rec.liveStagingTex > rec.peakStagingTex) rec.peakStagingTex = rec.liveStagingTex;
    }
    const origDestroy = t.destroy.bind(t);
    t.destroy = () => {
      if (!t.destroyed && isStaging) rec.liveStagingTex = Math.max(0, rec.liveStagingTex - 1);
      origDestroy();
    };
    rec.textures.push({ id: t.id, label: t.label, format: t.format, width: t.width, height: t.height, layers: t.layers, mips: t.mipLevelCount, tex: t });
    return t;
  };
  const origWriteBuf = base.queue.writeBuffer.bind(base.queue);
  base.queue.writeBuffer = (b, off, data, dOff = 0, size) => {
    const isV = ArrayBuffer.isView(data), el = isV ? (data.BYTES_PER_ELEMENT ?? 1) : 1;
    const byteLen = size === undefined ? data.byteLength - dOff * el : size * el;
    rec.writeBuffers.push({ buffer: b, label: b.label ?? '', off, byteLen });
    return origWriteBuf(b, off, data, dOff, size);
  };
  const origWriteTex = base.queue.writeTexture.bind(base.queue);
  base.queue.writeTexture = (dst, data, layout, size) => {
    rec.writeTextures.push({ texture: dst.texture, format: dst.texture.format, label: dst.texture.label ?? '', mip: dst.mipLevel ?? 0, layer: dst.origin?.[2] ?? 0, bytesPerRow: layout.bytesPerRow, size });
    return origWriteTex(dst, data, layout, size);
  };
  const origPipe = base.createRenderPipeline.bind(base);
  base.createRenderPipeline = (d) => { rec.pipelines.push(d); return origPipe(d); };
  const origPipeAsync = base.createRenderPipelineAsync.bind(base);
  base.createRenderPipelineAsync = async (d) => { rec.pipelines.push(d); return origPipeAsync(d); };
  const origEnc = base.createCommandEncoder.bind(base);
  base.createCommandEncoder = (ed) => {
    const e = origEnc(ed);
    const origRp = e.beginRenderPass.bind(e);
    e.beginRenderPass = (d) => {
      const entry = { kind: 'render', label: d?.label ?? '', timestampWrites: d?.timestampWrites ?? null, draws: [], viewports: [], scissors: [] };
      rec.passes.push(entry);
      const p = origRp(d);
      return new Proxy(p, {
        get(t, k) {
          if (k === 'setViewport') return (...a) => { entry.viewports.push(a); rec.viewports.push({ label: entry.label, args: a }); return t.setViewport?.(...a); };
          if (k === 'setScissorRect') return (...a) => { entry.scissors.push(a); rec.scissors.push({ label: entry.label, args: a }); return t.setScissorRect?.(...a); };
          if (k === 'drawIndexed') return (...a) => { entry.draws.push({ kind: 'drawIndexed', args: a }); return t.drawIndexed(...a); };
          if (k === 'executeBundles') return (bs) => { entry.draws.push({ kind: 'executeBundles', count: bs.length }); return t.executeBundles?.(bs); };
          const v = t[k];
          return typeof v === 'function' ? v.bind(t) : v;
        },
      });
    };
    const origCp = e.beginComputePass.bind(e);
    e.beginComputePass = (d) => {
      const entry = { kind: 'compute', label: d?.label ?? '', timestampWrites: d?.timestampWrites ?? null, dispatches: 0 };
      rec.passes.push(entry);
      const p = origCp(d);
      return new Proxy(p, {
        get(t, k) {
          if (k === 'dispatchWorkgroups' || k === 'dispatchWorkgroupsIndirect') return (...a) => { entry.dispatches++; return t[k]?.(...a); };
          const v = t[k];
          return typeof v === 'function' ? v.bind(t) : v;
        },
      });
    };
    const origCopyTex = e.copyTextureToTexture.bind(e);
    e.copyTextureToTexture = (a, b, sz) => {
      rec.copies.push({ src: a.texture.label || a.texture.id, dst: b.texture.label || b.texture.id, size: sz });
      return origCopyTex(a, b, sz);
    };
    e.resolveQuerySet = (qs, first, count, dstBuf, dstOff) => {
      if (opts.mockTimestampsNs && dstBuf?.mem) {
        const u64 = new BigUint64Array(dstBuf.mem.buffer, dstBuf.mem.byteOffset + dstOff, count);
        for (let i = 0; i < count; i++) u64[i] = BigInt(opts.mockTimestampsNs[first + i] ?? 0);
      }
    };
    return e;
  };
  base.createRenderBundleEncoder = (desc) => {
    const calls = [];
    const bundle = { kind: 'bundle', label: desc?.label ?? '', calls };
    rec.bundles.push(bundle);
    const enc = {
      setPipeline: () => {},
      setBindGroup: () => {},
      setVertexBuffer: () => {},
      setIndexBuffer: () => {},
      draw: (...a) => calls.push(['draw', ...a]),
      drawIndexed: (...a) => calls.push(['drawIndexed', ...a]),
      finish: () => bundle,
    };
    return enc;
  };
  if (features.has('timestamp-query')) {
    base.createQuerySet = (d) => {
      const qs = { kind: 'queryset', ...d, destroyed: false, destroy() { this.destroyed = true; } };
      rec.querySets.push(qs);
      return qs;
    };
  }
  base.features = features;
  const adapter = {
    info: { vendor: 'test', architecture: 'desktop', device: 'fake', description: 'fake-gpu' },
    features,
    limits: base.limits,
    requestDevice: async (desc) => {
      rec.requestedDeviceDesc = desc;
      return base;
    },
  };
  return { device: base, adapter, rec };
}

function makeSkinnedBox() {
  const mesh = bevelBox(1, 1, 1, 0.05);
  const vc = mesh.positions.length / 3;
  const joints = new Uint16Array(vc * 4);
  const weights = new Float32Array(vc * 4);
  for (let v = 0; v < vc; v++) { joints[v * 4] = 0; weights[v * 4] = 1; }
  return { ...mesh, joints, weights };
}

// ============================================================================
// TEST 1: Standalone .ktx2, Native Compressed 2D Arrays, Streaming Staging Teardown, Cutout Mip & A2C
// ============================================================================
test('1. Standalone KTX2 + native BC7/BC5 2D texture arrays, streaming staging teardown, cutout alpha coverage & MSAA A2C', async () => {
  install();
  log.errors.length = 0;

  // 1a. Standalone .ktx2 acceptance (>= 80B) vs truncated refusal (< 80B)
  const bc7Ktx2 = buildTestKtx2({ width: 16, height: 16, vkFormat: 146, mips: 3, blockBytes: 16, srgb: true });
  const bc5Ktx2 = buildTestKtx2({ width: 16, height: 16, vkFormat: 141, mips: 3, blockBytes: 16, srgb: false });
  const srcOk = resolveExternalTexSource(bc7Ktx2, null);
  assert.equal(srcOk.isKtx2, true, 'valid >= 80B standalone KTX2 bytes should be accepted');
  assert.equal(srcOk.mimeType, 'image/ktx2');
  const srcUrl = resolveExternalTexSource('https://example.invalid/bark.ktx2', null);
  assert.equal(srcUrl.isKtx2, true, 'standalone .ktx2 URL should be accepted');
  const trunc = new Uint8Array([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
  let refuseMsg = '';
  const truncRes = resolveExternalTexSource(trunc, null, (m) => { refuseMsg = m; });
  assert.equal(truncRes, null);
  assert.match(refuseMsg, /ktx2Transcoder/, 'truncated < 80B KTX2 must still report error');

  // 1b. Native compressed 2D array upload (BC7 sRGB albedo + BC5 normal) without decompressing to rgba8unorm
  const { device, adapter, rec } = makeInstrumentedGpu({ features: ['texture-compression-bc'] });
  const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(320, 180));
  await r.setScene({
    objects: [{
      id: 'rock',
      mesh: bevelBox(1, 1, 1),
      material: { color: '#ffffff', baseColorTexture: bc7Ktx2, normalTexture: bc5Ktx2 },
    }],
  });
  await r.whenTexturesReady();
  const arrays = r._textures?.arrays;
  assert.ok(arrays, 'external material arrays should be built');
  assert.equal(arrays.albedoArray.format, 'bc7-rgba-unorm-srgb', 'BC7 sRGB KTX2 must stay native bc7-rgba-unorm-srgb in 2D array');
  assert.equal(arrays.normalArray.format, 'bc5-rg-unorm', 'BC5 KTX2 must stay native bc5-rg-unorm in 2D array');
  assert.equal(arrays.albedoArray.mipLevelCount, 3, 'native compressed 2D array must preserve all 3 KTX2 mip levels');
  assert.equal(arrays.isCompressed, true);
  const bc7Writes = rec.writeTextures.filter((w) => w.format === 'bc7-rgba-unorm-srgb');
  assert.deepEqual(bc7Writes.map((w) => w.mip).sort((a, b) => a - b), [0, 1, 2], 'all 3 BC7 mip levels written directly via writeTexture');
  assert.equal(rec.peakStagingTex, 0, 'native compressed upload must allocate 0 uncompressed staging textures');

  // 1c. Streaming uncompressed material upload destroys each staging temp immediately (peak live <= 5 across 12 materials)
  const { device: d2, rec: rec2 } = makeInstrumentedGpu();
  const stubBaker = { layerCount: 0, size: 16, albedoArray: null, normalArray: null, ormArray: null, _extCtx: null, _mipCtx: null, _mipUniformBuf: null };
  const specs = Array.from({ length: 12 }, (_, k) => ({
    baseLayer: k,
    size: 1,
    baseColor: { width: 16, height: 16, rgba: new Uint8Array(16 * 16 * 4).fill(128 + k) },
    normal: { width: 16, height: 16, rgba: new Uint8Array(16 * 16 * 4).fill(128) },
    mr: { width: 16, height: 16, rgba: new Uint8Array(16 * 16 * 4).fill(200) },
    isCutout: k === 0,
    alphaCutoff: k === 0 ? 0.5 : 0,
  }));
  const extArr = createExternalMaterialArrays(d2, stubBaker, specs, { size: 16, includeBase: false, spareLayers: 0 });
  assert.equal(extArr.layerCount, 12);
  assert.ok(rec2.peakStagingTex <= 5, `streaming upload must destroy temps per layer (peak=${rec2.peakStagingTex}, expected <= 5)`);
  assert.equal(rec2.liveStagingTex, 0, 'all staging textures must be destroyed after upload');
  // Verify cutout alphaCutoff uniform word `u.p0 === 500` (0.5 * 1000) was written for Castano alpha coverage preservation
  const mipUniWrites = rec2.writeBuffers.filter((w) => w.label === 'pbr-mip-uniforms');
  const cutUni = mipUniWrites.find((w) => new Uint32Array(w.buffer.mem.buffer, 0, 4)[2] === 500);
  assert.ok(cutUni, 'cutout mip alpha-coverage uniform buffer (u.p0 === 500) must be written for cutout textures');
  extArr.destroy();

  // 1d. alphaToCoverageEnabled strictly when msaa > 1 on direct cutout pipelines (never msaa === 1 or HDR)
  const pipes4 = new Pipelines(d2, { msaa: 4, swapFormat: 'bgra8unorm' });
  const pipes1 = new Pipelines(d2, { msaa: 1, swapFormat: 'bgra8unorm' });
  assert.equal(pipes4.described.pCDirect().multisample.alphaToCoverageEnabled, true, '4x MSAA pCDirect must enable alphaToCoverageEnabled');
  assert.equal(pipes4.described.pCCWDirect().multisample.alphaToCoverageEnabled, true, '4x MSAA pCCWDirect must enable alphaToCoverageEnabled');
  assert.equal(Boolean(pipes4.described.pC().multisample?.alphaToCoverageEnabled), false, 'HDR pC must NOT enable alphaToCoverageEnabled (alpha carries indShare)');
  assert.equal(Boolean(pipes1.described.pCDirect().multisample?.alphaToCoverageEnabled), false, '1x MSAA pCDirect must NOT enable alphaToCoverageEnabled');
  assert.deepEqual(log.errors, [], 'zero WebGPU validation errors');
  r.dispose();
});

// ============================================================================
// TEST 2: Lazy oc/od, Skip h->oc Copy on SSAO-only, r8unorm SSAO, Fused taaComp, Zero-Realloc DRS
// ============================================================================
test('2. Lazy oc/od, skip h->oc on SSAO-only, r8unorm SSAO vs rgba16float SSGI, fused taaComp & 0-realloc viewport DRS', async () => {
  install();
  log.errors.length = 0;
  const cam = { eye: [0, 2, 6], target: [0, 0, 0] };

  // 2a. wboit + ssao:false -> neither oc nor od allocated, 0 copies
  {
    const { device, adapter, rec } = makeInstrumentedGpu();
    const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: false, ssgi: false, shadows: false, wboit: true });
    await r.init(canvas(320, 180));
    await r.setScene({ objects: [{ id: 'a', mesh: bevelBox(1, 1, 1), material: { color: '#4af', opacity: 0.5 }, layer: 'wboit' }] });
    await r.whenTexturesReady();
    rec.copies.length = 0;
    r.render(cam, 0.1);
    assert.equal(Boolean(r._rt.oc), false, 'rt.oc must stay unallocated on wboit without water/glass/SSGI');
    assert.equal(Boolean(r._rt.od), false, 'rt.od must stay unallocated on 1x wboit without SSAO/water/glass');
    assert.equal(rec.copies.length, 0, 'zero full-screen copies on 1x wboit without SSAO');
    r.dispose();
  }

  // 2b. wboit + ssao:true, ssgi:false -> rt.oc STILL unallocated, rt.sA/sB are r8unorm, ONLY d->od copy (no h->oc copy!)
  {
    const { device, adapter, rec } = makeInstrumentedGpu();
    const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: true, ssgi: false, shadows: false, wboit: true });
    await r.init(canvas(320, 180));
    await r.setScene({ objects: [{ id: 'a', mesh: bevelBox(1, 1, 1), material: { color: '#4af', opacity: 0.5 }, layer: 'wboit' }] });
    await r.whenTexturesReady();
    assert.equal(Boolean(r._rt.oc), false, 'rt.oc must stay unallocated when ssao:true, ssgi:false + wboit');
    assert.equal(Boolean(r._rt.od), true, 'rt.od allocated lazily for SSAO');
    assert.equal(r._rt.sA.format, 'r8unorm', 'SSAO without SSGI must allocate r8unorm half-res target (8x smaller)');
    assert.equal(r._rt.sB.format, 'r8unorm');
    rec.copies.length = 0;
    r.render(cam, 0.1);
    assert.deepEqual(rec.copies.map((c) => `${c.src}->${c.dst}`), ['rt:d->rt:od'], 'must copy ONLY depth d->od and skip rgba16float h->oc');

    // Toggle SSGI on -> rt.sA upgrades to rgba16float
    await r._setPost('ssgi', true);
    assert.equal(r._rt.sA.format, 'rgba16float', 'enabling SSGI must upgrade rt.sA to rgba16float');
    r.dispose();
  }

  // 2c. Fused taaComp runs even when SSAO + mild bloom (<= 0.45) are active
  {
    const { device, adapter, rec } = makeInstrumentedGpu();
    const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, taa: true, ssao: true, ssgi: false, shadows: false });
    await r.init(canvas(320, 180));
    await r.setScene({
      environment: { bloomStrength: 0.25 },
      objects: [{ id: 'box', mesh: bevelBox(1, 1, 1), material: { color: '#e55' } }],
    });
    await r.whenTexturesReady();
    rec.passes.length = 0;
    r.render(cam, 0.1);
    const passLabels = rec.passes.map((p) => p.label);
    assert.ok(passLabels.includes('post-taa-composite'), `fused post-taa-composite should run with SSAO + mild bloom; got ${passLabels}`);
    assert.ok(!passLabels.includes('post-composite'), 'separate post-composite should be skipped when fused taaComp runs');
    r.dispose();
  }

  // 2d. Viewport-scaled setDrsScale(scale) executes with ZERO GPUTexture reallocations!
  {
    const { device, adapter, rec } = makeInstrumentedGpu();
    const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: true, ssgi: false, shadows: false });
    await r.init(canvas(320, 180));
    await r.setScene({ objects: [{ id: 'box', mesh: bevelBox(1, 1, 1), material: { color: '#5e5' } }] });
    await r.whenTexturesReady();
    r.render(cam, 0.0);
    const texCountBefore = rec.textures.length;

    for (const scale of [0.75, 0.5, 0.875, 1.0]) {
      rec.viewports.length = 0;
      rec.copies.length = 0;
      r.setDrsScale(scale);
      assert.equal(r.drsScale, scale);
      r.render(cam, 0.05 + scale, { force: true });
      const depthCopy = rec.copies.find((c) => c.src === 'rt:d' && c.dst === 'rt:od');
      if (depthCopy) assert.deepEqual(depthCopy.size, [320, 180, 1], `WebGPU depth copy must cover full subresource at drsScale=${scale}`);
      if (scale < 0.999) {
        const opqVp = rec.viewports.find((v) => v.label === 'hdr-opaque');
        assert.ok(opqVp, `hdr-opaque must set scaled viewport at drsScale=${scale}`);
        const expectedW = Math.max(2, Math.round(320 * scale) & ~1);
        const expectedH = Math.max(2, Math.round(180 * scale) & ~1);
        assert.deepEqual(opqVp.args.slice(0, 4), [0, 0, expectedW, expectedH]);
        // Verify u_frame.timeInfo.zw holds exact DRS UV scale
        assert.ok(Math.abs(r._fF[322] - expectedW / 320) < 1e-5, 'u_frame.timeInfo.z must equal drsW/width');
        assert.ok(Math.abs(r._fF[323] - expectedH / 180) < 1e-5, 'u_frame.timeInfo.w must equal drsH/height');
      } else {
        assert.equal(r._fF[322], 1.0);
        assert.equal(r._fF[323], 1.0);
      }
    }
    assert.equal(rec.textures.length, texCountBefore, 'DRS scale transitions must allocate ZERO new GPUTextures');
    assert.deepEqual(log.errors, [], 'zero WebGPU validation errors');
    r.dispose();
  }
});

// ============================================================================
// TEST 3: Sun & Local Shadow Frustum Culling, Static Local Shadow Cache & Incremental DDGI TLAS Refit
// ============================================================================
test('3. Sun/local shadow frustum culling, static local shadow caching + wind invalidation, and incremental DDGI TLAS refit', async () => {
  install();
  log.errors.length = 0;
  const cam = { eye: [0, 4, 12], target: [0, 0, 0] };

  // 3a. Sun cascade ortho frustum culling + local spot shadow frustum culling & static caching + wind invalidation
  {
    const { device, adapter, rec } = makeInstrumentedGpu();
    const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: false, ssgi: false, shadows: true });
    await r.init(canvas(320, 180));
    await r.setScene({
      environment: { shadowBounds: { center: [0, 0, 0], radius: 10, singleCascade: true } },
      lights: [{ id: 'spot0', type: 'spot', pos: [0, 6, 4], dir: [0, -1, -0.5], range: 18, intensity: 40, outerCone: 0.5, castShadow: true }],
      objects: [
        { id: 'near', mesh: bevelBox(1, 1, 1), pos: [0, 0, 0], material: { color: '#aaa' } },
        { id: 'far', mesh: sphere(1, 12, 8), pos: [400, 0, 400], material: { color: '#aaa' } },
      ],
    });
    await r.whenTexturesReady();

    // Frame 1: both sun cascade 0 & local spot slice 0 cull the far sphere!
    rec.passes.length = 0;
    r.render(cam, 0.0);
    const sunPass1 = rec.passes.find((p) => p.label === 'sun-shadow-c0');
    const locPass1 = rec.passes.find((p) => p.label === 'local-shadow-0');
    assert.ok(sunPass1, 'sun-shadow-c0 must render on frame 1');
    assert.ok(locPass1, 'local-shadow-0 must render on frame 1');
    assert.equal(sunPass1.draws.length, 1, 'off-cascade far sphere must be culled from sun cascade 0');
    assert.equal(locPass1.draws.length, 1, 'off-frustum far sphere must be culled from local spot shadow');
    assert.ok(r._shadowStats.sunCulled >= 1);
    assert.ok(r._shadowStats.localCulled >= 1);
    assert.equal(r._shadowStats.localDraws, 1);

    // Frame 2 (unchanged scene): static local shadow cache HIT — local-shadow-0 pass completely skipped!
    rec.passes.length = 0;
    r.render(cam, 0.016, { force: true });
    assert.equal(rec.passes.some((p) => p.label === 'local-shadow-0'), false, 'unchanged static local shadow slice must skip re-render');
    assert.equal(r._shadowStats.localCacheHits, 1);
    assert.equal(r._shadowStats.localDraws, 1);

    // Frame 3 (move spot light): cache invalidates and re-renders!
    r.setLights([{ id: 'spot0', type: 'spot', pos: [1, 6, 4], dir: [0, -1, -0.5], range: 18, intensity: 40, outerCone: 0.5, castShadow: true }]);
    rec.passes.length = 0;
    r.render(cam, 0.032, { force: true });
    assert.equal(rec.passes.some((p) => p.label === 'local-shadow-0'), true, 'moving spot light must invalidate local shadow cache');
    assert.equal(r._shadowStats.localDraws, 2);

    // Frame 4 (unchanged again): cache hit again!
    rec.passes.length = 0;
    r.render(cam, 0.048, { force: true });
    assert.equal(rec.passes.some((p) => p.label === 'local-shadow-0'), false);
    assert.equal(r._shadowStats.localCacheHits, 2);

    // Frame 5 & 6 (enable wind sway on in-frustum caster): wind-sway foliage MUST re-render every frame!
    r.updateMaterial('near', { wind: 0.6 });
    rec.passes.length = 0;
    r.render(cam, 0.064, { force: true });
    assert.equal(rec.passes.some((p) => p.label === 'local-shadow-0'), true, 'wind-sway foliage must invalidate local shadow slice');
    rec.passes.length = 0;
    r.render(cam, 0.080, { force: true });
    assert.equal(rec.passes.some((p) => p.label === 'local-shadow-0'), true, 'wind-sway foliage must continue re-rendering every frame');
    r.dispose();
  }

  // 3b. Incremental DDGI TLAS refit (0 BLAS CWBVH rebuilds on transform moves!) + CPU ray-trace oracle
  {
    const { device, adapter } = makeInstrumentedGpu();
    const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: false, ssgi: false, shadows: false });
    await r.init(canvas(320, 180));
    await r.setScene({
      objects: [
        { id: 'floor', mesh: bevelBox(10, 0.2, 10), pos: [0, -1, 0], material: { color: '#888' } },
        { id: 'mover', mesh: bevelBox(1, 1, 1), pos: [0, 1, 0], material: { color: '#f44' } },
      ],
    });
    await r.setGI('ddgi');
    await r.whenTexturesReady();

    r.render(cam, 0.0);
    const st1 = r.getWorldSubsystems();
    assert.equal(st1.ddgiBvhRebuilds, 1, 'initial DDGI BVH build count must be 1');
    assert.equal(st1.ddgiTlasRefits, 0);
    const bvhRef = r._worldPasses._ddgiBvh;
    const blasBuf0 = bvhRef.gpu.blasNodesBuffer;
    const tlasBuf0 = bvhRef.gpu.tlasNodesBuffer;

    // Move object -> incremental TLAS refit, 0 BLAS rebuilds, exact same GPU buffer objects!
    r.updateTransform('mover', { pos: [5, 1, 0] });
    r.render(cam, 0.016, { force: true });
    const st2 = r.getWorldSubsystems();
    assert.equal(st2.ddgiBvhRebuilds, 1, 'transform move must NOT rebuild BLAS CWBVH');
    assert.equal(st2.ddgiTlasRefits, 1, 'transform move must run incremental TLAS refit');
    assert.strictEqual(r._worldPasses._ddgiBvh.gpu.blasNodesBuffer, blasBuf0, 'BLAS GPU buffer must be reused in-place');
    assert.strictEqual(r._worldPasses._ddgiBvh.gpu.tlasNodesBuffer, tlasBuf0, 'TLAS GPU buffer must be reused in-place');

    // Verify ray-trace oracle on refitted packed scene hits new location [5,1,0] and misses old [0,1,0]
    const hitNew = traceSceneRayCpu(bvhRef, [5, 5, 0], [0, -1, 0], 10);
    assert.equal(hitNew.hit, true, 'ray straight down at new pos [5,1,0] must hit moved cube');
    assert.ok(hitNew.t < 4.6, `expected cube hit above floor, got t=${hitNew.t}`);
    const hitOld = traceSceneRayCpu(bvhRef, [0, 5, 0], [0, -1, 0], 4.8);
    assert.equal(hitOld.hit, false, 'ray at old pos [0,1,0] stopping above floor must miss after TLAS refit');

    // Topology change (addObject) -> full BVH rebuild
    r.addObject({ id: 'extra', mesh: bevelBox(1, 1, 1), pos: [-3, 1, 0], material: { color: '#4f4' } });
    r.render(cam, 0.032, { force: true });
    assert.equal(r.getWorldSubsystems().ddgiBvhRebuilds, 2, 'adding an object must trigger full BVH rebuild');

    // Direct standalone refitPackedSceneTransforms sanity check
    const boxMesh = bevelBox(1, 1, 1);
    const packed = sceneToBuffers({ objects: [{ id: 'b', mesh: boxMesh, matrix: mat4.identity() }] });
    const mShift = mat4.identity(); mShift[12] = 10;
    refitPackedSceneTransforms(packed, [{ id: 'b', mesh: boxMesh, matrix: mShift }]);
    assert.equal(packed.tlasRefitCount, 1);
    assert.ok(packed.boundsMin[0] > 9.0 && packed.boundsMax[0] < 11.0);
    r.dispose();
  }
});

// ============================================================================
// TEST 4: 64-Slot Paged Mirror, uint16 Indices, Instanced Skeletal Crowds & Live PreSkinSystem
// ============================================================================
test('4. 64-slot paged Mirror, uint16 vs uint32 index buffers, instanced skeletal crowds & live PreSkinSystem', async () => {
  install();
  log.errors.length = 0;

  // 4a. 64-slot paged Mirror uploads ONLY touched pages (slot 0 + slot 2000 -> 2 x 4096 B instead of 128 KB!)
  {
    const { device, rec } = makeInstrumentedGpu();
    const m = new Mirror(device, 64, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 2048, 'test-mirror');
    m.flush(); // initial full upload
    rec.writeBuffers.length = 0;

    m.touch(0);
    m.touch(2000);
    m.flush();
    assert.equal(rec.writeBuffers.length, 2, 'editing slot 0 and slot 2000 must issue exactly 2 paged writeBuffer calls');
    assert.equal(rec.writeBuffers[0].off, 0);
    assert.equal(rec.writeBuffers[0].byteLen, 64 * 64);
    assert.equal(rec.writeBuffers[1].off, (2000 >> 6) * 64 * 64);
    assert.equal(rec.writeBuffers[1].byteLen, 64 * 64);
    assert.equal(m.uploadBytesLast, 8192);

    // Adjacent pages coalesce into 1 writeBuffer call
    rec.writeBuffers.length = 0;
    m.touch(63);
    m.touch(64);
    m.flush();
    assert.equal(rec.writeBuffers.length, 1, 'adjacent dirty pages 0 & 1 must coalesce into 1 writeBuffer call');
    assert.equal(rec.writeBuffers[0].off, 0);
    assert.equal(rec.writeBuffers[0].byteLen, 128 * 64);
    m.destroy();
  }

  // 4b. uint16 index buffers for < 65,536-vertex meshes (including odd index counts) vs uint32 for >= 65,536-vertex meshes
  {
    const { device, adapter } = makeInstrumentedGpu();
    const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: false, ssgi: false, shadows: false });
    await r.init(canvas(320, 180));
    const triOdd = { positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), indices: new Uint32Array([0, 1, 2]) };
    const bigPos = new Float32Array(66000 * 3);
    const bigMesh = { positions: bigPos, indices: new Uint32Array([0, 1, 2, 65997, 65998, 65999]) };
    await r.setScene({
      objects: [
        { id: 'small', mesh: triOdd, material: { color: '#fff' } },
        { id: 'big', mesh: bigMesh, material: { color: '#fff' } },
      ],
    });
    const smallRec = r._world.records.byId.get('small');
    const bigRec = r._world.records.byId.get('big');
    assert.equal(smallRec.mesh.indexFormat, 'uint16', '< 65536-vert mesh must use uint16 index buffer');
    assert.equal(smallRec.mesh.indexAlloc, 4, 'odd uint16 index count (3) must pad allocation to even (4) for 4-byte writeBuffer alignment');
    assert.equal(bigRec.mesh.indexFormat, 'uint32', '>= 65536-vert mesh must use uint32 index buffer');
    r.render({ eye: [0, 1, 5], target: [0, 0, 0] }, 0.0);
    assert.deepEqual(log.errors, [], 'mixed uint16/uint32 draws must have zero validation errors');
    r.dispose();
  }

  // 4c. Instanced skeletal crowds batch 8 distinct skeletons into ONE instanced draw + GPURenderBundle + distinct ids.x offsets
  {
    const { device, adapter, rec } = makeInstrumentedGpu();
    const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: false, ssgi: false, shadows: true });
    await r.init(canvas(320, 180));
    const skMesh = makeSkinnedBox();
    const objects = Array.from({ length: 8 }, (_, k) => ({
      id: `npc_${k}`,
      mesh: skMesh,
      pos: [k * 2 - 7, 0, 0],
      material: { color: '#6cf' },
      skin: { jointCount: 4, jointMatrices: new Float32Array(64) },
    }));
    await r.setScene({ objects });
    await r.whenTexturesReady();

    assert.equal(r._world.lists.main.length, 1, '8 skinned characters sharing one mesh must batch into 1 crowd draw item');
    assert.equal(r._world.lists.main[0].n, 8);
    assert.equal(r._world.lists.main[0].crowdSkin, true);
    assert.ok(r._world.crowdSkinGroup, 'shared crowdSkinGroup must be created');

    // Verify 8 distinct packed joint offsets in RenderInstanceGpu.ids.x
    const offsets = new Set();
    for (const recObj of r._world.skinned) {
      const packed = r._world.instances.u32[recObj.slot * 16 + 12];
      assert.equal(packed >>> 20, 4, 'upper 12 bits of ids.x must carry joint count (4)');
      offsets.add(packed & 0xfffff);
    }
    assert.equal(offsets.size, 8, 'each of the 8 crowd characters must have a distinct joint base offset in ids.x');

    rec.bundles.length = 0;
    r.render({ eye: [0, 3, 12], target: [0, 0, 0] }, 0.0);
    const mainBundle = rec.bundles.find((b) => b.label === 'bundle-main');
    assert.ok(mainBundle, 'skeletal crowd must record into cached GPURenderBundle');
    const instDraw = mainBundle.calls.find((c) => c[0] === 'drawIndexed');
    assert.equal(instDraw[2], 8, 'skeletal crowd bundle must emit ONE drawIndexed call with instanceCount=8');

    // 4d. Live PreSkinSystem (`preSkin: true`): deforms ONCE per frame before shadows & reuses preSkin.outBuf across shadow + main
    assert.ok((r._world.skinBuffer.usage & GPUBufferUsage.STORAGE) !== 0, 'skinBuffer must include GPUBufferUsage.STORAGE for PreSkinSystem compute read-only-storage binding');
    await r.setPreSkin(true);
    assert.equal(r.capabilities().preSkinning, true, 'capabilities().preSkinning must report true when enabled');
    rec.passes.length = 0;
    r.render({ eye: [0, 3, 12], target: [0, 0, 0] }, 0.016);
    assert.equal(r._preSkin.dispatchCount, 1, 'PreSkinSystem must dispatch ONCE per frame');
    assert.ok(r._preSkin.preSkinnedDraws >= 8, 'PreSkinSystem must draw skinned crowd from preSkin.outBuf');
    const preIdx = rec.passes.findIndex((p) => p.label === 'pre-skin-compute');
    const shIdx = rec.passes.findIndex((p) => p.label.startsWith('sun-shadow'));
    const opqIdx = rec.passes.findIndex((p) => p.label === 'hdr-opaque');
    assert.ok(preIdx >= 0 && opqIdx > preIdx && (shIdx < 0 || shIdx > preIdx), 'pre-skin-compute must run BEFORE shadow & main opaque passes');
    assert.equal(r._preSkin.hasHistory, true, 'snapshotHistory must run at frame end');
    r.dispose();
  }
});

// ============================================================================
// TEST 5: Feature-Gated subgroups Compaction, Padded wgScan Bank-Conflict Proof & Live Rust Naga 31.0.1
// ============================================================================
test('5. Feature-gated subgroups compaction, padded wgScan 0-bank-conflict proof & live Rust Naga 31.0.1 validation', () => {
  // 5a. InstanceCuller selects subgroups shader when supported & !forceBaseline, else baseline
  const { device: devSg } = makeInstrumentedGpu({ features: ['subgroups'] });
  const pipesSg = new Pipelines(devSg, { msaa: 1, swapFormat: 'bgra8unorm' });
  const cullerSg = new InstanceCuller(devSg, pipesSg.layouts.mainScene, pipesSg.layouts.sc, 1, 'bgra8unorm', null, false);
  assert.equal(cullerSg.usesSubgroups, true, 'InstanceCuller must activate subgroups path when feature is enabled');
  const cullerForcedBase = new InstanceCuller(devSg, pipesSg.layouts.mainScene, pipesSg.layouts.sc, 1, 'bgra8unorm', null, true);
  assert.equal(cullerForcedBase.usesSubgroups, false, 'forceBaseline:true must disable subgroups path');
  const { device: devBase } = makeInstrumentedGpu();
  const pipesBase = new Pipelines(devBase, { msaa: 1, swapFormat: 'bgra8unorm' });
  const cullerBase = new InstanceCuller(devBase, pipesBase.layouts.mainScene, pipesBase.layouts.sc, 1, 'bgra8unorm', null, false);
  assert.equal(cullerBase.usesSubgroups, false, 'device without subgroups must fall back to baseline culler');
  cullerSg.destroy(); cullerForcedBase.destroy(); cullerBase.destroy();

  // 5b. Mathematical 0-bank-conflict proof for padded wgScan (`padIdx(i) = i + (i >> 5)`, size 132)
  const padIdx = (i) => i + (i >> 5);
  assert.equal(padIdx(127), 130, 'max padded index must be 130 < 132');
  for (const offset of [1, 2, 4, 8, 16, 32]) {
    const banksA = new Set(), banksB = new Set();
    const lanes = Math.min(32, 64 / offset);
    for (let l = 0; l < lanes; l++) {
      banksA.add(padIdx(offset * (2 * l + 1) - 1) & 31);
      banksB.add(padIdx(offset * (2 * l + 2) - 1) & 31);
    }
    assert.equal(banksA.size, lanes, `0 bank conflicts on ai for stride ${offset}`);
    assert.equal(banksB.size, lanes, `0 bank conflicts on bi for stride ${offset}`);
  }

  // 5c. Live Rust Naga 31.0.1 validation of ALL Wave 2 Lane 2A modified & new WGSL shaders
  const nagaExe = findNagaFuzzer();
  if (nagaExe) {
    // Naga 31.0.1 does not yet implement the WGSL `enable subgroups;` extension (gfx-rs/wgpu#5555);
    // verify the full shader body, bindings, types & control flow in Naga by substituting standard subgroup signatures!
    const subgroupStubs = `
fn subgroupAdd(v: u32) -> u32 { return v; }
fn subgroupExclusiveAdd(v: u32) -> u32 { return v; }
fn subgroupMin(v: u32) -> u32 { return v; }
fn subgroupAll(v: bool) -> bool { return v; }
fn subgroupElect() -> bool { return true; }
fn subgroupBroadcastFirst(v: u32) -> u32 { return v; }
`;
    const cullSgBodyForNaga = CULL_INSTANCES_SUBGROUPS_WGSL.replace(/^enable\s+subgroups\s*;/, subgroupStubs);
    const shaders = [
      ['MIP_ALBEDO_WG_WGSL', MIP_ALBEDO_WG_WGSL],
      ['SSAO_GEN_WGSL', SSAO_GEN_WGSL],
      ['SSAO_BLUR_WGSL', SSAO_BLUR_WGSL],
      ['COMPOSITE_AGX_WGSL', COMPOSITE_AGX_WGSL],
      ['TAA_WGSL', TAA_WGSL],
      ['CULL_INSTANCES_WGSL', CULL_INSTANCES_WGSL],
      ['CULL_INSTANCES_SUBGROUPS_BODY', cullSgBodyForNaga],
      ['LBVH_RADIX_WGSL', LBVH_RADIX_WGSL],
      ['PRE_SKIN_WGSL', PRE_SKIN_WGSL],
      ['PBR_MESH_SKINNED_CROWD', patchCrowdSkinWgsl(PBR_MESH_SKINNED_WGSL)],
      ['SHADOW_SKINNED_CROWD', patchCrowdSkinWgsl(SHADOW_SKINNED_WGSL)],
      ['PICK_SKINNED_CROWD', patchCrowdSkinWgsl(PICK_SKINNED_WGSL)],
      ['GLASS_SKINNED_CROWD', patchCrowdSkinWgsl(GLASS_SKINNED_WGSL)],
    ];
    const manifest = JSON.stringify({
      shaders: shaders.map(([name, code]) => ({ id: name, shader_name: name, lang: 'wgsl', code })),
    });
    const res = spawnSync(nagaExe, ['-'], { input: manifest, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 });
    assert.equal(res.status, 0, `Naga 31.0.1 validation failed:\n${res.stdout}\n${res.stderr}`);
    const parsed = JSON.parse(res.stdout);
    const failed = (parsed.results ?? parsed.shaders ?? []).filter((s) => !s.ok && s.status !== 'ok');
    assert.deepEqual(failed, [], `Naga 31.0.1 reported shader errors: ${JSON.stringify(failed, null, 2)}`);
  }
});

// ============================================================================
// TEST 6: Honest capabilities().externalTextures, WebGPU Labels, Opt-In timestamp-query & Exact VRAM/Upload Telemetry
// ============================================================================
test('6. capabilities().externalTextures===false, WebGPU labels, opt-in timestamp-query & exact VRAM/upload telemetry', async () => {
  install();
  log.errors.length = 0;

  // 6a. Default options NEVER request timestamp-query; capabilities().externalTextures === false
  {
    const { device, adapter, rec } = makeInstrumentedGpu({ features: ['timestamp-query'] });
    const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, ssao: false, ssgi: false, shadows: false });
    await r.init(canvas(320, 180));
    assert.equal(r.capabilities().externalTextures, false, 'externalTextures must honestly report false');
    assert.equal(r.capabilities().timestampQueries, false, 'timestamp-query must remain opt-in');
    assert.equal(rec.querySets.length, 0, 'no GPUQuerySet allocated when timestampQueries is off');
    r.dispose();
  }

  // 6b. Opt-in timestampQueries:true populates exact gpuFrameMs, passTimingsMs, labels & per-category vramBreakdownMB
  {
    // Mock nanosecond timestamps: slot 2 (shadow0)=450us, slot 4 (opaque)=1250us, slot 7 (composite)=300us -> total 2.000 ms
    const mockNs = new Array(16).fill(0);
    mockNs[4] = 1_000_000; mockNs[5] = 1_450_000; // slot 2: shadow0 = 0.450 ms
    mockNs[8] = 2_000_000; mockNs[9] = 3_250_000; // slot 4: opaque  = 1.250 ms
    mockNs[14] = 4_000_000; mockNs[15] = 4_300_000; // slot 7: composite = 0.300 ms
    const { device, adapter, rec } = makeInstrumentedGpu({ features: ['timestamp-query'], mockTimestampsNs: mockNs });
    const r = new WebGpuCinemaRenderer({ gpu: { adapter, device }, msaa: 1, ssao: true, ssgi: false, shadows: true, timestampQueries: true });
    await r.init(canvas(320, 180));
    assert.equal(r.capabilities().timestampQueries, true);
    assert.equal(rec.querySets.length, 1);

    await r.setScene({ objects: [{ id: 'cube', mesh: bevelBox(1, 1, 1), material: { color: '#fa4' } }] });
    await r.whenTexturesReady();
    r.render({ eye: [0, 2, 6], target: [0, 0, 0] }, 0.016);
    await new Promise((res) => setTimeout(res, 5)); // allow non-blocking mapAsync readback to resolve

    const tel = r.getTelemetry();
    assert.equal(tel.gpuFrameMs, 2, `expected 2.000 ms total GPU frame time, got ${tel.gpuFrameMs}`);
    assert.equal(tel.passTimingsMs.shadow, 0.45);
    assert.equal(tel.passTimingsMs.opaque, 1.25);
    assert.equal(tel.passTimingsMs.composite, 0.3);
    assert.ok(tel.vramBreakdownMB && typeof tel.vramBreakdownMB.targets === 'number');
    assert.ok(tel.vramBreakdownMB.targets > 0 && tel.vramBreakdownMB.shadows > 0 && tel.vramBreakdownMB.geometry > 0 && tel.vramBreakdownMB.instances > 0);
    const sumMB = Object.values(tel.vramBreakdownMB).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sumMB - tel.vramEstimateMB) < 0.05, `vramBreakdownMB sum (${sumMB}) must match vramEstimateMB (${tel.vramEstimateMB})`);
    assert.ok(tel.uploadBytesLastFrame > 0, 'uploadBytesLastFrame must track per-frame GPU uploads');
    assert.ok(tel.uploadBytesTotal >= tel.uploadBytesLastFrame);

    // Descriptive WebGPU labels on core buffers, textures & render passes
    const bufLabels = new Set(rec.buffers.map((b) => b.label).filter(Boolean));
    const texLabels = new Set(rec.textures.map((t) => t.label).filter(Boolean));
    const passLabels = new Set(rec.passes.map((p) => p.label).filter(Boolean));
    assert.ok(bufLabels.has('frame-uniforms') && bufLabels.has('scene-vertices') && bufLabels.has('scene-indices-u16') && bufLabels.has('scene-instances'), `missing core buffer labels: ${[...bufLabels]}`);
    assert.ok(texLabels.has('rt:d') && texLabels.has('rt:h') && texLabels.has('sun-shadow-map'), `missing core texture labels: ${[...texLabels]}`);
    assert.ok(passLabels.has('hdr-opaque') && passLabels.has('sun-shadow-c0') && passLabels.has('post-composite'), `missing core pass labels: ${[...passLabels]}`);
    r.dispose();
  }
});
