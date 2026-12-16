// Wave M1-B verification:
//   G3: Full frame-graph pass stages (preShadow/preOpaque/postOpaque/transparent/postProcess), rich PassContext & lazy view capture
//   G4: Zero-copy GPU renderToTexture (rgba8unorm/rgba16float, mipmaps, Lengyel Reversed-Z oblique clipPlane, excludeIds, texture reuse)
//   G5-Mat: Full-mip BC compressed upload (upTex2D) + @group(2) external 2D/3D/cube textures in defineMaterial() & setMaterialTextures()
//   G6: In-place updateScatter() sub-range writeBuffer (0 reallocs) + zero-extra-byte bit-31 RGB555 per-instance tint
//   G7: shadowCatcher: true premultiplied shadow-only material layer & SHADOW_CATCHER_WGSL
//   Naga 31.0.1: Live Rust WGSL validation + strict WebGPU 1.0 binding limits (100% CPU-only, zero GPU launches)

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { install, canvas, log, makeDevice, memory } from './helpers/fake-gpu.mjs';
import {
  createScene,
  geom,
  mat4,
  defineMaterial,
  packCompactScatter,
  packCompactScatterFlat,
  unpackCompactScatter,
} from '../src/index.mjs';
import {
  normalizeMaterial,
  materialLayer,
  RENDER_LAYERS,
  COMPACT_SCATTER_BYTES,
} from '../src/core/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { BLEND } from '../src/gpu/pipelines.mjs';
import {
  applyObliqueClipPlaneReversedZ,
  RTT_MIP_WGSL,
} from '../src/gpu/renderer-ops.mjs';
import { bakeProceduralMaterialArrays, createExternalMaterialArrays } from '../src/gpu/pbr-baker.mjs';
import {
  PBR_SCATTER_WGSL,
  PBR_SCATTER_DIRECT_WGSL,
  normalizeExtTextureSpecs,
  buildCustomFieldPbrWgsl,
} from '../src/gpu/extra-shaders.mjs';
import { SHADOW_CATCHER_WGSL } from '../src/gpu/trans-shaders.mjs';
import { buildLeanDirectPbrWgsl } from '../src/gpu/pbr-include.mjs';

const CAMERA = { eye: [0, 3, 8], target: [0, 0, 0], fovDeg: 48, near: 0.1, far: 300 };

// Load live Rust `naga 31.0.1` WGSL validator from sibling checkout (100% CPU, zero GPU!)
const NAGA_LOADER_PATH = path.resolve(import.meta.dirname, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
let validateWgslSync = null;
if (fs.existsSync(NAGA_LOADER_PATH)) {
  const mod = await import(pathToFileURL(NAGA_LOADER_PATH).href);
  await mod.loadGlslBridge();
  validateWgslSync = mod.validateWgslSync;
}

function assertWebGpu10Limits(name, wgsl) {
  assert.equal(/\batomic\s*<\s*[ui]64\s*>/.test(wgsl), false, `${name}: forbidden 64-bit atomic`);
  const storageBufs = (wgsl.match(/\bvar\s*<\s*storage\b/g) || []).length;
  const sampledTex = (wgsl.match(/\bvar\s+\w+\s*:\s*texture_(?!storage)/g) || []).length;
  const storageTex = (wgsl.match(/\bvar\s+\w+\s*:\s*texture_storage_/g) || []).length;
  assert.ok(storageBufs <= 8, `${name}: storage buffers ${storageBufs} > 8`);
  assert.ok(sampledTex <= 16, `${name}: sampled textures ${sampledTex} > 16`);
  assert.ok(storageTex <= 4, `${name}: storage textures ${storageTex} > 4`);
  return { storageBufs, sampledTex, storageTex };
}

function assertNagaValid(name, wgsl) {
  const counts = assertWebGpu10Limits(name, wgsl);
  if (validateWgslSync) {
    const res = validateWgslSync(wgsl);
    assert.equal(
      res.ok,
      true,
      `${name} failed naga 31.0.1 validation: ${JSON.stringify(res.errors ?? res)}`,
    );
  }
  return counts;
}

// ---------------------------------------------------------------------------
// G3: Full Frame-Graph Pass Stages, Rich PassContext & Lazy View Capture
// ---------------------------------------------------------------------------

test('G3: all 4 compute stages & 3 render stages run in exact frame-graph order with rich PassContext', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: true, ssgi: false, shadows: true });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0 });
  sc.add('box', geom.bevelBox(1, 1, 1), { color: '#999' });
  await r.setScene(sc);
  await r.whenTexturesReady();

  const order = [];
  const contexts = new Map();
  const dummyComputeWgsl = `@compute @workgroup_size(1) fn main() {}`;
  const dummyRenderWgsl = `
@vertex fn vs_main(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f { return vec4f(0.0, 0.0, 0.5, 1.0); }
@fragment fn fs_main() -> @location(0) vec4f { return vec4f(1.0); }`;

  const recCtx = (tag, ctx) => {
    order.push(tag);
    contexts.set(tag, {
      hasDevice: Boolean(ctx.device),
      hasQueue: Boolean(ctx.queue),
      hasEncoder: Boolean(ctx.encoder),
      hasHdrColorView: Boolean(ctx.hdrColorView),
      hasOpaqueColorView: Boolean(ctx.opaqueColorView),
      hasResolvedDepthView: Boolean(ctx.resolvedDepthView),
      hasVelocityView: Boolean(ctx.velocityView),
      hasFrameBuffer: Boolean(ctx.frameBuffer),
      width: ctx.width,
      height: ctx.height,
      time: ctx.time,
      dt: ctx.dt,
      frame: ctx.frame,
      hasCamera: Boolean(ctx.camera),
    });
  };

  r.addComputePass({ id: 'c_preShadow', stage: 'preShadow', wgsl: dummyComputeWgsl, beforeDispatch: (ctx) => recCtx('compute:preShadow', ctx) });
  r.addComputePass({ id: 'c_preOpaque', stage: 'preOpaque', execute: (_enc, ctx) => recCtx('compute:preOpaque', ctx) });
  r.addComputePass({
    id: 'c_postOpaque',
    stage: 'postOpaque',
    needsOpaqueColor: true,
    needsDepth: true,
    needsVelocity: true,
    execute: (_enc, ctx) => recCtx('compute:postOpaque', ctx),
  });
  r.addComputePass({ id: 'c_postProcess', stage: 'postProcess', execute: (_enc, ctx) => recCtx('compute:postProcess', ctx) });

  r.addRenderPass({
    id: 'r_postOpaque',
    stage: 'postOpaque',
    depthWrite: true,
    wgsl: dummyRenderWgsl,
    draw: (pass, ctx) => { recCtx('render:postOpaque', ctx); pass.draw(3); },
  });
  r.addRenderPass({
    id: 'r_transparent',
    stage: 'transparent',
    depthWrite: false,
    wgsl: dummyRenderWgsl,
    draw: (pass, ctx) => { recCtx('render:transparent', ctx); pass.draw(3); },
  });
  r.addRenderPass({
    id: 'r_postProcess_wgsl',
    stage: 'postProcess',
    wgsl: dummyRenderWgsl,
    draw: (pass, ctx) => { recCtx('render:postProcess:wgsl', ctx); pass.draw(3); },
  });
  r.addRenderPass({
    id: 'r_postProcess_exec',
    stage: 'postProcess',
    execute: (_enc, ctx) => recCtx('render:postProcess:exec', ctx),
  });

  log.errors.length = 0;
  assert.equal(r.render(CAMERA, 1.25, { force: true }), true);

  assert.deepEqual(order, [
    'compute:preShadow',
    'compute:preOpaque',
    'render:postOpaque',
    'compute:postOpaque',
    'render:transparent',
    'compute:postProcess',
    'render:postProcess:wgsl',
    'render:postProcess:exec',
  ]);

  const postOpqCtx = contexts.get('compute:postOpaque');
  assert.equal(postOpqCtx.hasDevice, true);
  assert.equal(postOpqCtx.hasQueue, true);
  assert.equal(postOpqCtx.hasEncoder, true);
  assert.equal(postOpqCtx.hasHdrColorView, true);
  assert.equal(postOpqCtx.hasOpaqueColorView, true);
  assert.equal(postOpqCtx.hasResolvedDepthView, true);
  assert.equal(postOpqCtx.hasVelocityView, true);
  assert.equal(postOpqCtx.hasFrameBuffer, true);
  assert.equal(postOpqCtx.width, 160);
  assert.equal(postOpqCtx.height, 90);
  assert.equal(postOpqCtx.time, 1.25);
  assert.ok(postOpqCtx.dt > 0);
  assert.equal(postOpqCtx.frame, 0);
  assert.equal(postOpqCtx.hasCamera, true);

  assert.deepEqual(log.errors, []);
  r.dispose();
});

test('G3: lazy view capture skips motion/opaque-copy when unrequested and refcounts down on removeCustomPass', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: true, ssgi: false, shadows: false });
  await r.init(canvas(128, 128), { width: 128, height: 128 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0 });
  sc.add('box', geom.bevelBox(1, 1, 1), { color: '#ccc' });
  await r.setScene(sc);
  await r.whenTexturesReady();

  // Spy on copyTextureToTexture to verify opaque-color copy is skipped when unrequested.
  let texCopies = 0;
  const origEnc = r.device.createCommandEncoder.bind(r.device);
  r.device.createCommandEncoder = () => {
    const enc = origEnc();
    const origCopy = enc.copyTextureToTexture.bind(enc);
    enc.copyTextureToTexture = (a, b, sz) => {
      if (b?.texture === r._rt.oc || a?.texture === r._rt.oc) texCopies++;
      return origCopy(a, b, sz);
    };
    return enc;
  };

  r.addComputePass({ id: 'plain_pre', stage: 'preShadow', execute: () => {} });
  assert.equal(r._depthRequests, 0);
  assert.equal(r._motionRequests, 0);
  r.render(CAMERA, 0, { force: true });
  assert.equal(Boolean(r._rt.mv), false, 'velocity target must not be allocated when unrequested');
  assert.equal(texCopies, 0, 'opaqueColor copy must be skipped when neither transparents nor custom passes request it');

  // Now request opaqueColor + depth + velocity.
  r.addComputePass({ id: 'needs_all', stage: 'postOpaque', needsOpaqueColor: true, needsDepth: true, needsVelocity: true, execute: () => {} });
  assert.equal(r._depthRequests, 1);
  assert.equal(r._motionRequests, 1);
  r.render(CAMERA, 0.016, { force: true });
  assert.ok(r._rt.mv && r._rt.mvv, 'velocity target lazily allocated when needsVelocity: true');
  assert.equal(texCopies, 1, 'opaqueColor copied once when needsOpaqueColor: true');

  r.removeCustomPass('needs_all');
  assert.equal(r._depthRequests, 0, 'removing pass decrements depth request refcount');
  assert.equal(r._motionRequests, 0, 'removing pass decrements velocity request refcount');
  assert.deepEqual(log.errors, []);
  r.dispose();
});

// ---------------------------------------------------------------------------
// G4: Zero-Copy GPU renderToTexture & Lengyel Reversed-Z Oblique Clip Plane
// ---------------------------------------------------------------------------

test('G4: applyObliqueClipPlaneReversedZ handles reflection camera (cw<=0, oblique near) AND above-plane camera (cw>0, oblique far) with strict Reversed-Z', () => {
  const proj = mat4.perspectiveReversedZ((50 * Math.PI) / 180, 16 / 9, 0.1, 200, new Float32Array(16));
  const projectZ = (vp, p) => {
    const z = vp[2] * p[0] + vp[6] * p[1] + vp[10] * p[2] + vp[14];
    const w = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
    return z / w;
  };

  // Case A (cw < 0): planar reflection camera below water (y = -4) looking up through y >= 1.5 -> oblique NEAR plane (z_ndc = 1 on plane)
  const reflView = mat4.lookAt([0, -4, 10], [0, 3, 0], [0, 1, 0], new Float32Array(16));
  const plane = [0, 1, 0, -1.5]; // y >= 1.5
  const vpNear = mat4.multiply(applyObliqueClipPlaneReversedZ(proj, reflView, plane), reflView, new Float32Array(16));
  for (const pt of [[0, 1.5, 0], [-2.5, 1.5, -3], [3.2, 1.5, 2.0]]) {
    assert.ok(Math.abs(projectZ(vpNear, pt) - 1.0) < 1e-5, `Case A plane point ${pt} should map to z_ndc=1, got ${projectZ(vpNear, pt)}`);
  }
  const zNearFront1 = projectZ(vpNear, [0, 2.5, 0]);
  const zNearFront2 = projectZ(vpNear, [0, 5.0, -4]);
  assert.ok(zNearFront1 >= 0 && zNearFront1 < 1.0, `Case A kept point should be in [0, 1), got ${zNearFront1}`);
  assert.ok(zNearFront2 >= 0 && zNearFront2 < 1.0, `Case A kept point should be in [0, 1), got ${zNearFront2}`);
  assert.ok(zNearFront1 > zNearFront2, 'Case A preserves strict Reversed-Z depth ordering (closer > farther)');
  for (const pt of [[0, 0.5, 0], [1, -1.0, -2]]) {
    assert.ok(projectZ(vpNear, pt) > 1.0, `Case A clipped point ${pt} should have z_ndc > 1, got ${projectZ(vpNear, pt)}`);
  }

  // Case B (cw > 0): camera above plane (y = 4) clipping below y = 1.5 -> oblique FAR plane (z_ndc = 0 on plane)
  const aboveView = mat4.lookAt([0, 4, 10], [0, 0, 0], [0, 1, 0], new Float32Array(16));
  const vpFar = mat4.multiply(applyObliqueClipPlaneReversedZ(proj, aboveView, plane), aboveView, new Float32Array(16));
  for (const pt of [[0, 1.5, 0], [-2.5, 1.5, -3], [3.2, 1.5, 2.0]]) {
    assert.ok(Math.abs(projectZ(vpFar, pt)) < 1e-5, `Case B plane point ${pt} should map to z_ndc=0, got ${projectZ(vpFar, pt)}`);
  }
  const zFarClose = projectZ(vpFar, [0, 3.0, 5.0]);
  const zFarMid = projectZ(vpFar, [0, 2.5, 0.0]);
  assert.ok(zFarClose > 0 && zFarClose <= 1.0, `Case B kept point should be in (0, 1], got ${zFarClose}`);
  assert.ok(zFarMid > 0 && zFarMid <= 1.0, `Case B kept point should be in (0, 1], got ${zFarMid}`);
  assert.ok(zFarClose > zFarMid, 'Case B preserves strict Reversed-Z depth ordering (closer > farther)');
  for (const pt of [[0, 0.5, 0], [1, -1.0, -2]]) {
    assert.ok(projectZ(vpFar, pt) < 0.0, `Case B clipped point ${pt} should have z_ndc < 0, got ${projectZ(vpFar, pt)}`);
  }

  // RTE origin shift test: world origin at [10000, 200, -5000]
  const rteOrigin = [10000, 200, -5000];
  const worldPlane = [0, 1, 0, -201.5]; // y_world >= 201.5 => y_rte >= 1.5
  const vpRte = mat4.multiply(applyObliqueClipPlaneReversedZ(proj, reflView, worldPlane, rteOrigin), reflView, new Float32Array(16));
  assert.ok(Math.abs(projectZ(vpRte, [1, 1.5, -2]) - 1.0) < 1e-5, 'RTE oblique plane maps y_rte=1.5 to z_ndc=1');
});

test('G4: renderToTexture supports rgba16float, mipmaps, excludeIds, zero MAP_READ stalls, and persistent texture reuse', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0 });
  sc.add('hero', geom.sphere(1, 16, 12), { color: '#d84' });
  sc.add('water_plane', geom.plane(10, 10), { color: '#26a' });
  sc.scatterLayers.push({
    id: 'grass',
    mesh: geom.bevelBox(0.2, 0.5, 0.2),
    material: { color: '#4a4' },
    records: packCompactScatter([{ pos: [0, 0, 0], scale: 1 }]),
    count: 1,
  });
  await r.setScene(sc);
  await r.whenTexturesReady();

  // Spy on MAP_READ buffer creation & mipgen render passes
  let mapReadCreated = 0;
  const origBuf = r.device.createBuffer.bind(r.device);
  r.device.createBuffer = (d) => {
    if ((d.usage & GPUBufferUsage.MAP_READ) !== 0) mapReadCreated++;
    return origBuf(d);
  };
  const mipTargets = [];
  const origEnc = r.device.createCommandEncoder.bind(r.device);
  r.device.createCommandEncoder = () => {
    const enc = origEnc();
    const origRp = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (desc) => {
      const ca = desc.colorAttachments?.[0]?.view;
      if (ca?.v?.baseMipLevel >= 1) mipTargets.push(ca.v.baseMipLevel);
      return origRp(desc);
    };
    return enc;
  };

  log.errors.length = 0;
  const res1 = r.renderToTexture(CAMERA, 0, {
    width: 128,
    height: 128,
    format: 'rgba16float',
    mipmaps: true,
    clipPlane: [0, 1, 0, 0],
    excludeIds: ['water_plane', 'grass'],
    gpuTexture: true,
  });

  assert.ok(res1 && res1.texture && res1.view, 'gpuTexture: true returns handle with texture & view');
  assert.equal(res1.width, 128);
  assert.equal(res1.height, 128);
  assert.equal(res1.format, 'rgba16float');
  assert.equal(res1.mipLevelCount, 8, '128x128 full mip chain has 8 levels (0..7)');
  assert.equal(mapReadCreated, 0, 'zero-copy gpuTexture RTT must allocate 0 MAP_READ buffers');
  assert.deepEqual(mipTargets, [1, 2, 3, 4, 5, 6, 7], 'fragment mipgen populates levels 1..7');

  // Verify excludeIds restored visibility cleanly without mutating scene
  assert.equal(r._world.records.find('water_plane').visible, true, 'excluded mesh visibility restored');
  assert.equal(r._world.scatter.length, 1, 'excluded scatter layer restored');
  assert.equal(r._world.scatter[0].id, 'grass');

  // Persistent texture reuse when size/format/mipmaps match
  const firstTexId = res1.texture.id;
  mipTargets.length = 0;
  const res2 = r.renderToTexture(CAMERA, 0.1, {
    width: 128,
    height: 128,
    format: 'rgba16float',
    mipmaps: true,
    texture: res1,
    gpuTexture: true,
  });
  assert.equal(res2.texture.id, firstTexId, 'matching size/format/mipmaps reuses existing GPUTexture');
  assert.equal(res1.texture.destroyed, false);
  assert.deepEqual(mipTargets, [1, 2, 3, 4, 5, 6, 7]);

  // Resize reallocates cleanly and destroys old texture
  const res3 = r.renderToTexture(CAMERA, 0.2, {
    width: 64,
    height: 64,
    format: 'rgba16float',
    mipmaps: true,
    texture: res2,
    gpuTexture: true,
  });
  assert.notEqual(res3.texture.id, firstTexId);
  assert.equal(res2.texture.destroyed, true);
  assert.equal(res3.mipLevelCount, 7);

  res3.dispose();
  assert.equal(res3.texture.destroyed, true);
  assert.deepEqual(log.errors, []);
  r.dispose();
});

// ---------------------------------------------------------------------------
// G5-Mat: Full-Mip BC Upload (upTex2D) + @group(2) External Textures in defineMaterial()
// ---------------------------------------------------------------------------

test('G5-Mat: upTex2D uploads ALL compressed mip levels (0..N-1) for bc7-rgba-unorm and bc6h-rgb-ufloat with 4x4 block alignment', async () => {
  install();
  const dev = makeDevice();
  dev.features.add('texture-compression-bc');

  const writeCalls = [];
  const origWrite = dev.queue.writeTexture.bind(dev.queue);
  dev.queue.writeTexture = (dst, data, layout, size) => {
    writeCalls.push({
      texFormat: dst.texture.format,
      mipLevelCount: dst.texture.d.mipLevelCount,
      mipLevel: dst.mipLevel ?? 0,
      bytesPerRow: layout.bytesPerRow,
      rowsPerImage: layout.rowsPerImage,
      size,
      byteLength: data.byteLength,
    });
    return origWrite(dst, data, layout, size);
  };

  // 16x16 -> 8x8 -> 4x4 (3 mip levels) for bc7-rgba-unorm (baseColor) and bc6h-rgb-ufloat (mr)
  const makeBcMips = (gpuFormat) => ({
    compressed: true,
    gpuFormat,
    width: 16,
    height: 16,
    mipLevels: [
      { width: 16, height: 16, data: new Uint8Array(4 * 4 * 16) }, // 4x4 blocks * 16B = 256B, bytesPerRow=64
      { width: 8, height: 8, data: new Uint8Array(2 * 2 * 16) },   // 2x2 blocks * 16B = 64B, bytesPerRow=32
      { width: 4, height: 4, data: new Uint8Array(1 * 1 * 16) },   // 1x1 block  * 16B = 16B, bytesPerRow=16
    ],
  });

  const baker = await bakeProceduralMaterialArrays(dev, [], { size: 64, layers: [] });
  const arrays = createExternalMaterialArrays(dev, baker, [{
    baseLayer: 0,
    baseColor: makeBcMips('bc7-rgba-unorm'),
    mr: makeBcMips('bc6h-rgb-ufloat'),
  }], { size: 64, includeBase: false });

  const bc7Writes = writeCalls.filter((c) => c.texFormat === 'bc7-rgba-unorm');
  assert.equal(bc7Writes.length, 3, 'all 3 mip levels uploaded for bc7-rgba-unorm');
  assert.deepEqual(bc7Writes.map((c) => c.mipLevel), [0, 1, 2]);
  assert.deepEqual(bc7Writes.map((c) => c.mipLevelCount), [3, 3, 3]);
  assert.deepEqual(bc7Writes.map((c) => c.bytesPerRow), [64, 32, 16]);
  assert.deepEqual(bc7Writes.map((c) => c.rowsPerImage), [4, 2, 1]);

  const bc6Writes = writeCalls.filter((c) => c.texFormat === 'bc6h-rgb-ufloat');
  assert.equal(bc6Writes.length, 3, 'all 3 mip levels uploaded for bc6h-rgb-ufloat');
  assert.deepEqual(bc6Writes.map((c) => c.mipLevel), [0, 1, 2]);
  assert.deepEqual(bc6Writes.map((c) => c.bytesPerRow), [64, 32, 16]);

  await dev.queue.onSubmittedWorkDone();
  await new Promise((r) => setTimeout(r, 5));
  arrays.destroy();
  baker.destroy();
  assert.equal(memory(dev).bytes, 0);

  // Policy R1 baseline fallback: device without texture-compression-bc must skip BC upload and use rgba8 fallback cleanly
  const baseDev = makeDevice();
  const baseBaker = await bakeProceduralMaterialArrays(baseDev, [], { size: 64, layers: [] });
  const baseArrays = createExternalMaterialArrays(baseDev, baseBaker, [{
    baseLayer: 0,
    baseColor: { ...makeBcMips('bc7-rgba-unorm'), rgba: new Uint8Array(16 * 16 * 4) },
  }], { size: 64, includeBase: false });
  await baseDev.queue.onSubmittedWorkDone();
  await new Promise((r) => setTimeout(r, 5));
  baseArrays.destroy();
  baseBaker.destroy();
  assert.equal(memory(baseDev).bytes, 0);
  assert.deepEqual(log.errors, []);
});

test('G5-Mat: defineMaterial({ textures }) binds @group(2) 2D/3D/cube textures, caps at <=16 total, and hot-swaps via setMaterialTextures()', async () => {
  install();
  // Verify WebGPU 1.0 16-sampled-texture cap enforcement (12 engine + max 4 external)
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  let clamped;
  try {
    clamped = normalizeExtTextureSpecs({
      t0: { dimension: '2d' },
      t1: { dimension: '3d' },
      t2: { dimension: 'cube' },
      t3: { dimension: '2d', sampleType: 'unfilterable-float' },
      t4: { dimension: '2d' }, // 5th exceeds 16 - 12 = 4!
    }, null, 16);
  } finally {
    console.warn = origWarn;
  }
  assert.equal(clamped.length, 4, 'external textures clamped to 4 under baseline 16 sampled textures/stage');
  assert.deepEqual(clamped.map((t) => [t.bindingTex, t.bindingSmp]), [[1, 2], [3, 4], [5, 6], [7, 8]]);
  assert.ok(warns.some((w) => w.includes('exceed WebGPU 1.0')), 'emits clear cap warning');

  const matA = defineMaterial(({ float, vec3, uniform }) => {
    const gain = uniform('gain', 'f32', 1.0);
    return { color: vec3(0.4, 0.7, 0.9).mul(gain), roughness: float(0.35), metallic: float(0.0) };
  }, {
    id: 'ext_tex_mat',
    textures: {
      heightMap: { dimension: '2d' },
      cloudVol: { dimension: '3d', sampleType: 'float' },
      envCube: { dimension: 'cube' },
      lutData: { dimension: '2d', sampleType: 'unfilterable-float' },
    },
  });
  const matB = defineMaterial(({ float, vec3, uniform }) => {
    const gain = uniform('gain', 'f32', 1.0);
    return { color: vec3(0.4, 0.7, 0.9).mul(gain), roughness: float(0.35), metallic: float(0.0) };
  }, { id: 'no_tex_mat' });
  assert.ok(matA.fieldGraph.textures, 'fieldGraph.textures attached by defineMaterial');
  assert.notEqual(matA.hash, matB.hash, 'external texture schema participates in fieldGraph hash');

  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0 });
  sc.add('panel', geom.bevelBox(1, 1, 1), matA);
  await r.setScene(sc);
  await r.whenTexturesReady();
  // Wait for custom field pipeline & group2 async load
  await Promise.all([...r._world.waits]);

  log.errors.length = 0;
  log.calls.length = 0;
  assert.equal(r.render(CAMERA, 0, { force: true }), true);
  assert.deepEqual(log.errors, [], 'initial render with fallback 2D/3D/cube views has 0 validation errors');

  const mRec = r._world.findMaterial('ext_tex_mat');
  assert.equal(mRec.extTexSpecs.length, 4);
  assert.equal(mRec.uniformGroup.entries.length, 1 + 4 * 2, '@group(2) binds 1 uniform buffer + 4 textures + 4 samplers');

  // Hot-swap views via setMaterialTextures()
  const custom2d = r.device.createTexture({ size: [8, 8, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING });
  const custom2dView = custom2d.createView({ dimension: '2d' });
  const custom3d = r.device.createTexture({ size: [4, 4, 4], dimension: '3d', format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING });
  const customCube = r.device.createTexture({ size: [4, 4, 6], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING });
  const customCubeView = customCube.createView({ dimension: 'cube' });
  const customSmp = r.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  assert.equal(r.setMaterialTextures('ext_tex_mat', {
    heightMap: custom2dView,
    cloudVol: custom3d,
    envCube: { view: customCubeView, sampler: customSmp },
  }), true);

  assert.equal(mRec.uniformGroup.entries.find((e) => e.binding === 1).resource, custom2dView);
  assert.equal(mRec.uniformGroup.entries.find((e) => e.binding === 3).resource.tex, custom3d);
  assert.equal(mRec.uniformGroup.entries.find((e) => e.binding === 5).resource, customCubeView);
  assert.equal(mRec.uniformGroup.entries.find((e) => e.binding === 6).resource, customSmp);

  assert.equal(r.render(CAMERA, 0.05, { force: true }), true);
  assert.deepEqual(log.errors, [], 'render after setMaterialTextures() hot-swap has 0 validation errors');

  custom2d.destroy(); custom3d.destroy(); customCube.destroy();
  r.dispose();
});

// ---------------------------------------------------------------------------
// G6: updateScatter In-Place Update & Zero-Extra-Byte RGB555 Per-Instance Tint
// ---------------------------------------------------------------------------

test('G6: packCompactScatter / packCompactScatterFlat preserve bit-31=0 bend and encode bit-31=1 RGB555 tint in 32 B', () => {
  assert.equal(COMPACT_SCATTER_BYTES, 32);

  const buf = packCompactScatter([
    { pos: [1, 2, 3], scale: 1.5 },                              // default bend (~0.5), bit 31 = 0
    { pos: [4, 5, 6], scale: 2.0, bend: 0.25, seed: 42 },        // explicit bend, bit 31 = 0
    { pos: [7, 8, 9], scale: 1.0, tint: [1.0, 0.5, 0.0], seed: 7 }, // float RGB tint, bit 31 = 1
    { pos: [0, 0, 0], scale: 1.0, tint: '#00ff80' },             // hex string tint, bit 31 = 1
    { pos: [0, 0, 0], scale: 1.0, tint: 0x3366ff },              // 24-bit int tint, bit 31 = 1
  ]);
  assert.equal(buf.byteLength, 5 * 32);
  const u32 = new Uint32Array(buf);
  assert.equal((u32[0 * 8 + 7] >>> 31), 0, 'default bend must keep bit 31 === 0');
  assert.equal((u32[1 * 8 + 7] >>> 31), 0, 'explicit bend must keep bit 31 === 0');
  assert.equal((u32[2 * 8 + 7] >>> 31), 1, 'float tint sets bit 31 === 1');
  assert.equal((u32[3 * 8 + 7] >>> 31), 1, 'hex tint sets bit 31 === 1');
  assert.equal((u32[4 * 8 + 7] >>> 31), 1, 'number tint sets bit 31 === 1');

  const out = unpackCompactScatter(buf);
  assert.ok(Math.abs(out[0].bend - 0.5) < 1e-4 && out[0].tint === undefined);
  assert.ok(Math.abs(out[1].bend - 0.25) < 1e-4 && out[1].seed === 42 && out[1].tint === undefined);
  assert.equal(out[2].bend, 0, 'tinted instance decodes bend=0 so it does not sway');
  assert.equal(out[2].seed, 7);
  assert.ok(Math.abs(out[2].tint[0] - 1.0) <= 1 / 31 && Math.abs(out[2].tint[1] - 0.5) <= 1 / 31 && Math.abs(out[2].tint[2] - 0.0) <= 1 / 31);
  assert.ok(Math.abs(out[3].tint[0] - 0.0) <= 1 / 31 && Math.abs(out[3].tint[1] - 1.0) <= 1 / 31 && Math.abs(out[3].tint[2] - 128 / 255) <= 1 / 31);

  // Flat typed-array path: Float32Array & Uint8Array tints
  const flatF = packCompactScatterFlat({
    count: 2,
    positions: new Float32Array([0, 0, 0, 1, 2, 3]),
    tints: new Float32Array([1, 0, 0, 0, 0, 1]),
  });
  const unF = unpackCompactScatter(flatF);
  assert.deepEqual(unF[0].tint, [1, 0, 0]);
  assert.deepEqual(unF[1].tint, [0, 0, 1]);

  const flatU8 = packCompactScatterFlat({
    count: 1,
    positions: new Float32Array([2, 3, 4]),
    tints: new Uint8Array([255, 128, 0]),
  });
  const unU8 = unpackCompactScatter(flatU8);
  assert.ok(Math.abs(unU8[0].tint[0] - 1) <= 1 / 31 && Math.abs(unU8[0].tint[1] - 0.5) <= 1 / 31 && unU8[0].tint[2] === 0);
});

test('G6: updateScatter writes sub-range in-place with 0 buffer reallocs and preserves static GPURenderBundle', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0 });
  sc.add('floor', geom.bevelBox(4, 0.2, 4), { color: '#777' });
  const initRecs = packCompactScatter(Array.from({ length: 10 }, (_, i) => ({ pos: [i, 0, 0], scale: 1 })));
  sc.scatterLayers.push({
    id: 'trees',
    mesh: geom.bevelBox(0.4, 1.0, 0.4),
    material: { color: '#585' },
    records: initRecs,
    count: 10,
  });
  await r.setScene(sc);
  await r.whenTexturesReady();
  r.render(CAMERA, 0, { force: true });

  const layer = r._world.scatter[0];
  const origBuf = layer.records;
  const origVer = r._world.scatterVersion;
  // Seed a mock cached bundle to confirm updateScatter does NOT invalidate static opaque GPURenderBundles
  const sentinelBundle = { bundle: { id: 'keep_me' }, calls: 1 };
  r._bundles.mainDirect = sentinelBundle;

  const writes = [];
  const origWriteBuf = r.device.queue.writeBuffer.bind(r.device.queue);
  r.device.queue.writeBuffer = (buf, off, data, dOff, size) => {
    writes.push({ bufId: buf.id, off, bytes: data.byteLength });
    return origWriteBuf(buf, off, data, dOff, size);
  };

  const patch = packCompactScatter([
    { pos: [11, 22, 33], scale: 2.5, tint: [1, 0, 0] },
    { pos: [44, 55, 66], scale: 3.0, tint: [0, 1, 0] },
  ]);
  assert.equal(r.updateScatter('trees', patch, 3), true);

  assert.equal(layer.records, origBuf, 'updateScatter must NOT reallocate scatter GPU buffer');
  assert.equal(r._world.scatterVersion, origVer + 1, 'scatterVersion incremented to trigger cull refresh');
  assert.equal(r._bundles.mainDirect, sentinelBundle, 'static GPURenderBundle stays valid');
  assert.equal(writes.length, 1);
  assert.deepEqual(writes[0], { bufId: origBuf.id, off: 3 * 32, bytes: 2 * 32 });

  // Inspect written GPU buffer memory at record 3 and 4
  const f32 = new Float32Array(origBuf.mem.buffer, 3 * 32, 16);
  const u32 = new Uint32Array(origBuf.mem.buffer, 3 * 32, 16);
  assert.deepEqual([f32[0], f32[1], f32[2], f32[3]], [11, 22, 33, 2.5]);
  assert.equal((u32[7] >>> 31), 1, 'tint bit-31 written to GPU buffer');
  assert.deepEqual([f32[8], f32[9], f32[10], f32[11]], [44, 55, 66, 3.0]);
  assert.equal((u32[15] >>> 31), 1);

  // Bounds & unknown layer safety
  assert.equal(r.updateScatter('missing_layer', patch, 0), false);
  assert.equal(r.updateScatter('trees', patch, 9), false, 'offset 9 + count 2 > 10 rejected cleanly');

  assert.deepEqual(log.errors, []);
  r.dispose();
});

// ---------------------------------------------------------------------------
// G7: shadowCatcher: true Material Mode
// ---------------------------------------------------------------------------

test('G7: shadowCatcher material resolves to shadow-catcher layer, skips shadow casting, and draws with premultiplied alpha', async () => {
  assert.ok(RENDER_LAYERS.includes('shadow-catcher'));
  assert.equal(materialLayer({ shadowCatcher: true }), 'shadow-catcher');
  const norm = normalizeMaterial({ shadowCatcher: true, opacity: 0.35 });
  assert.equal(norm.layer, 'shadow-catcher');
  assert.equal(norm.shadowCatcher, true);
  assert.ok(Math.abs(norm.opacity - 0.35) < 1e-6);

  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0 });
  sc.add('caster', geom.sphere(0.8, 16, 12), { color: '#e66' }, { pos: [0, 1.2, 0] });
  sc.add('catcher_ground', geom.plane(8, 8), { shadowCatcher: true, opacity: 0.45 });
  sc.add('catcher_wall', geom.plane(4, 4), { shadowCatcher: true, opacity: 0.3, doubleSided: true }, { pos: [0, 2, -3] });
  await r.setScene(sc);
  await r.whenTexturesReady();

  assert.equal(r._world.hasSimpleMaterials(), false, 'shadowCatcher forces HDR transparent path');
  const blendPipes = r._world.lists.blend.map((it) => it.pipe).sort();
  assert.deepEqual(blendPipes, ['shCatch', 'shCatchDS'], 'shadow-catcher meshes routed to shCatch / shCatchDS in blend list');
  assert.equal(r._world.lists.shadow.length, 1, 'only the opaque caster is in lists.shadow; shadow catchers never self-cast');

  // Verify pipeline descriptor uses premultiplied blend & depthWriteEnabled: false
  const shCatchPipe = r._pipes.use('shCatch') ?? r._pipes.get('shCatch');
  assert.ok(shCatchPipe, 'shCatch pipeline compiled');
  assert.deepEqual(shCatchPipe.d.fragment.targets[0].blend, BLEND.premultiplied);
  assert.equal(shCatchPipe.d.depthStencil.depthWriteEnabled, false);

  log.errors.length = 0;
  log.calls.length = 0;
  assert.equal(r.render(CAMERA, 0, { force: true }), true);
  assert.ok(log.calls.some((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_shadow_catcher'), 'fs_shadow_catcher actually drawn');
  assert.deepEqual(log.errors, []);
  r.dispose();
});

// ---------------------------------------------------------------------------
// Live Rust `naga 31.0.1` WGSL Validation (100% CPU, Zero GPU!)
// ---------------------------------------------------------------------------

test('Naga 31.0.1: all Wave M1-B WGSL modules validate cleanly with 0 errors and obey WebGPU 1.0 limits', () => {
  if (fs.existsSync(NAGA_LOADER_PATH)) {
    assert.equal(typeof validateWgslSync, 'function', 'Rust naga 31.0.1 validator must load when sibling gelatin-three-bridge checkout is present');
  }

  // 1. G7 SHADOW_CATCHER_WGSL
  assertNagaValid('SHADOW_CATCHER_WGSL', SHADOW_CATCHER_WGSL);

  // 2. G6 PBR_SCATTER_WGSL & PBR_SCATTER_DIRECT_WGSL & lean direct scatter
  assertNagaValid('PBR_SCATTER_WGSL', PBR_SCATTER_WGSL);
  assertNagaValid('PBR_SCATTER_DIRECT_WGSL', PBR_SCATTER_DIRECT_WGSL);
  assertNagaValid('buildLeanDirectPbrWgsl(scatter)', buildLeanDirectPbrWgsl(0xffffffff, true));

  // 3. G4 RTT_MIP_WGSL
  assertNagaValid('RTT_MIP_WGSL', RTT_MIP_WGSL);

  // 4. G5-Mat custom field PBR WGSL with @group(2) 2D + 3D + Cube + unfilterable-float textures AND live uniforms
  const extSpecs4 = normalizeExtTextureSpecs({
    tex2d: { dimension: '2d' },
    tex3d: { dimension: '3d', sampleType: 'float' },
    texCube: { dimension: 'cube' },
    texLut: { dimension: '2d', sampleType: 'unfilterable-float' },
  }, null, 16);
  const matWithU = defineMaterial(({ float, vec3, uniform }) => {
    const tint = uniform('tint', 'vec3', [1, 0.9, 0.8]);
    return { color: tint.mul(float(0.8)), roughness: float(0.4), metallic: float(0.0) };
  }, { textures: { tex2d: { dimension: '2d' }, tex3d: { dimension: '3d' }, texCube: { dimension: 'cube' }, texLut: { dimension: '2d', sampleType: 'unfilterable-float' } } });
  const liveFieldWgsl = `${matWithU.fieldGraph.wgsl.replace(/\bfn\s+g4_default_uniforms\b/, 'fn g4_declared_uniforms')}
@group(2)@binding(0)var<uniform>u_g4f:array<vec4f,1>;
fn g4_default_uniforms()->G4FieldUniforms{return G4FieldUniforms(u_g4f[0].xyz);}`;
  const cfWithUniforms = buildCustomFieldPbrWgsl(liveFieldWgsl, 'mesh', { extTextures: extSpecs4 });
  const counts4 = assertNagaValid('buildCustomFieldPbrWgsl(4 ext textures + uniforms)', cfWithUniforms);
  assert.equal(counts4.sampledTex, 16, '12 engine + 4 external sampled textures hits exact WebGPU 1.0 cap of 16');

  // 5. G5-Mat custom field PBR WGSL with @group(2) external textures WITHOUT user uniforms (dummy u_g4f binding 0)
  const matNoU = defineMaterial(({ float, vec3 }) => ({ color: vec3(0.5, 0.6, 0.7), roughness: float(0.5), metallic: float(0.0) }), {
    textures: { mask2d: { dimension: '2d' } },
  });
  const extSpecs1 = normalizeExtTextureSpecs(matNoU.fieldGraph.textures, null, 16);
  const cfNoUniforms = buildCustomFieldPbrWgsl(matNoU.fieldGraph.wgsl, 'mesh', { extTextures: extSpecs1 });
  assertNagaValid('buildCustomFieldPbrWgsl(1 ext texture, no uniforms)', cfNoUniforms);
});
