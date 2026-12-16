// Phase 3 + Phase 4A Renderer Integration Tests:
// Multi-scatter GGX + specular AA + IOR F0 + clearcoat (1-Fc) + sheen + hashed alpha + vertex baked light,
// selectable tone mapping (agx / pbr-neutral / none / extended HDR canvas) + triangular-PDF IGN dithering,
// true MRT WBOIT (rgba16float + r8unorm fragment RENDER_ATTACHMENT, 0 STORAGE_BINDING),
// indoor-probed glass/water + calm planar reflection, VisBuffer provider hook + FrameGraph targets + Mobile TBDR auto-detection,
// and end-to-end lazy Phase 3/4A subsystem wiring with 0 GPU leaks on dispose().
import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log, devices, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { normalizeMaterial } from '../src/core/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { packMaterialGpu } from '../src/gpu/material-pack.mjs';
import { AGX_WGSL, COMMON_WGSL, PBR_SHADING_INCLUDE_WGSL } from '../src/gpu/pbr-include.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { COMPOSITE_AGX_WGSL, TAA_WGSL } from '../src/gpu/post-shaders.mjs';
import { WATER_WGSL, GLASS_WGSL, WBOIT_ACCUM_WGSL, WBOIT_RESOLVE_WGSL } from '../src/gpu/trans-shaders.mjs';

const CAMERA = { pos: [0, 2.5, 8], target: [0, 0, 0], up: [0, 1, 0], fovY: 48, near: 0.1, far: 250 };
const ILLEGAL_STORAGE = /texture_storage_2d<\s*(rg8unorm|r8unorm|rg16float|rg16uint)\b/;
const WGSL_RESERVED_OF = /\blet\s+of\b|\bvar\s+of\b|\bvec3f\(\s*of\s*\)/;

test('Phase 3: Multi-scatter GGX, specular AA, IOR F0, clearcoat (1-Fc), sheen, hashed alpha, baked vertex light & 0 WGSL reserved keywords', () => {
  // Multi-scatter GGX energy compensation (Fdez-Aguera + Turquin)
  assert.match(COMMON_WGSL, /fn envBrdfAB\(/);
  assert.match(COMMON_WGSL, /1\.0\/max\(ab\.x\+ab\.y,0\.05\)-1\.0/);
  // Clearcoat energy conservation (1.0 - fc) + grazing sheen lobe
  assert.match(COMMON_WGSL, /ly=ly\*\(1\.0-fc\)/);
  assert.match(COMMON_WGSL, /if\(shn>0\.005\)/);
  // Tokuyoshi-Kaplanyan geometric specular AA (hoisted into uniform control flow in shaders-core!) + physical IOR F0
  assert.match(PBR_MESH_WGSL, /let dnx=dpdx\(Ng\);let dny=dpdy\(Ng\)/);
  assert.match(PBR_SHADING_INCLUDE_WGSL, /let dF0=pow\(\(ior-1\.0\)\/\(ior\+1\.0\),2\.0\)/);
  // Selectable AgX + Khronos PBR Neutral + None + triangular-PDF IGN dithering
  assert.match(AGX_WGSL, /fn pbrNeutral\(/);
  assert.match(AGX_WGSL, /fn triDither\(/);
  assert.match(AGX_WGSL, /fn tonemap\(/);
  // Ensure WGSL reserved keyword `of` is NOT used as an identifier anywhere in AGX/COMMON/PBR
  assert.doesNotMatch(AGX_WGSL, WGSL_RESERVED_OF);
  assert.doesNotMatch(PBR_SHADING_INCLUDE_WGSL, WGSL_RESERVED_OF);

  // Hashed alpha + baked vertex light + uvs1 lightmap support in shaders-core & material-pack (zero anisoParams.z/w touch!)
  assert.match(PBR_MESH_WGSL, /let xF=u32\(round\(max\(m\.windFlags\.z,0\.0\)\)\)/);
  assert.match(PBR_MESH_WGSL, /\(xF&2u\)!=0u/);
  assert.match(PBR_MESH_WGSL, /\(xF&4u\)!=0u/);

  const packed = packMaterialGpu({ ...normalizeMaterial({ color: '#88aaff', ior: 1.7 }), sheen: 0.65, hashedAlpha: true, bakedVertexLight: true, lightmapUv1: true }, new Float32Array(40), 0);
  const wfz = packed[38] | 0;
  assert.ok(Math.abs(((wfz >>> 8) & 255) / 255 - 0.65) < 0.005, 'sheen packed in windFlags.z bits 8..15');
  assert.equal(wfz & 0xe, 2 | 4 | 8, 'extra flags (hashedAlpha | bakedVertexLight | lightmapUv1) packed in windFlags.z bits 1..3');
  assert.equal(packed[26], 0); assert.equal(packed[27], 0);
});

test('Phase 3: Energy-conserving SSR replacement (no 0.45 hack), indoor-probed glass/water + calm planar reflection & legal WBOIT WGSL', () => {
  assert.doesNotMatch(COMPOSITE_AGX_WGSL, /h\s*\*\s*0\.45\s*\+\s*sr\.rgb/);
  assert.doesNotMatch(TAA_WGSL, /0\.45\s*\+\s*sr\.rgb|0\.45\s*\+\s*ssrAdd/);
  assert.match(TAA_WGSL, /1\.0-ssrMix\*indShare\*0\.55/);
  assert.match(COMPOSITE_AGX_WGSL, /tonemap\(/);
  assert.match(WATER_WGSL, /fn trEnv\(/);
  assert.match(WATER_WGSL, /fn calmPlanarRefl\(/);
  assert.match(GLASS_WGSL, /trEnv\(/);
  assert.match(WBOIT_ACCUM_WGSL, /fn fs_wboit_accum/);
  assert.match(WBOIT_RESOLVE_WGSL, /fn fs_wboit_resolve/);
  for (const wgsl of [COMPOSITE_AGX_WGSL, TAA_WGSL, WATER_WGSL, GLASS_WGSL, WBOIT_ACCUM_WGSL, WBOIT_RESOLVE_WGSL]) {
    assert.doesNotMatch(wgsl, ILLEGAL_STORAGE);
  }
});

test('Phase 3: Selectable tone mapping (agx / pbr-neutral / none / extended HDR canvas) & true MRT WBOIT render pass', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, toneMapping: 'pbr-neutral', wboit: true });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  const scene = createScene();
  scene.add('solid', geom.bevelBox(1, 1, 1), { color: '#cc8844' });
  scene.add('veil', geom.sphere(0.8, 16, 12), { color: '#44aaff', opacity: 0.45 });
  await r.setScene(scene);
  await r.whenTexturesReady();
  r.render(CAMERA, 0, { force: true });

  // Verify modeParams.w carries toneMode=1 (pbr-neutral) in bits 24..25
  assert.equal((r._fU[99] >>> 24) & 3, 1);

  // Switch to extended HDR canvas mode
  assert.equal(r.setToneMapping('extended'), true);
  assert.equal(r.capabilities().hdrCanvas, true);
  assert.equal(r.swapFormat, 'rgba16float');
  r.render(CAMERA, 0.016, { force: true });
  assert.equal((r._fU[99] >>> 24) & 3, 2);

  // Switch back to AgX
  assert.equal(r.setToneMapping('agx'), true);
  assert.equal(r.capabilities().hdrCanvas, false);
  r.render(CAMERA, 0.032, { force: true });
  assert.equal((r._fU[99] >>> 24) & 3, 0);

  // Verify true WBOIT allocated rgba16float accum + r8unorm fragment RENDER_ATTACHMENT revealage (0 STORAGE_BINDING!)
  assert.equal(r._world.lists.wboit.length, 1, 'opacity < 1 standard mesh routes to true WBOIT list');
  assert.ok(r._rt.wbA && r._rt.wbR, 'WBOIT MRT textures allocated');
  assert.equal(r._rt.wbA.format, 'rgba16float');
  assert.equal(r._rt.wbR.format, 'r8unorm');
  assert.equal(r._rt.wbR.usage & GPUTextureUsage.STORAGE_BINDING, 0, 'WBOIT r8unorm MUST NOT use STORAGE_BINDING');
  assert.ok((r._rt.wbR.usage & GPUTextureUsage.RENDER_ATTACHMENT) !== 0, 'WBOIT r8unorm uses RENDER_ATTACHMENT');

  r.dispose();
  assert.deepEqual(memory(devices.at(-1)), { buffers: 0, textures: 0, bytes: 0 });
  assert.deepEqual(log.errors, []);
});

test('Phase 3: Mobile TBDR detection, VisBuffer provider contract (#45/#46), FrameGraph targets & preLightingHook', async () => {
  install();
  // Desktop mock adapter -> isMobileTbdr === false
  const desktop = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await desktop.init(canvas(160, 90), { width: 160, height: 90 });
  assert.equal(desktop.capabilities().isMobileTbdr, false);

  const scene = createScene();
  scene.add('box', geom.bevelBox(1, 1, 1), { color: '#aaa' });
  await desktop.setScene(scene);

  const events = [];
  const fakeNormalView = { label: 'vis-normal' };
  const fakeMotionView = { label: 'vis-motion' };
  const unreg = desktop.registerVisBufferProvider({
    id: 'meshlet-vis',
    isActive: () => true,
    prepare: () => events.push('prepare'),
    rasterPass: () => events.push('raster'),
    resolvePass: () => events.push('resolve'),
    getNormalView: () => fakeNormalView,
    getMotionView: () => fakeMotionView,
    dispose: () => events.push('dispose'),
  });
  desktop.setPreLightingHook(({ targets, frameUniformBuffer }) => {
    assert.ok(targets.resolvedDepthView && frameUniformBuffer);
    events.push('preLighting');
  });

  desktop.render(CAMERA, 0, { force: true });
  assert.deepEqual(events, ['prepare', 'raster', 'resolve', 'preLighting']);

  const targets = desktop.getFrameGraphTargets();
  assert.equal(targets.width, 160);
  assert.equal(targets.height, 90);
  assert.equal(targets.normalView, fakeNormalView);
  assert.equal(targets.motionView, fakeMotionView);
  assert.ok(targets.colorView && targets.depthView && targets.resolvedDepthView && targets.frameUniformBuffer);

  unreg();
  assert.equal(events.at(-1), 'dispose');
  desktop.dispose();

  // Simulated mobile Mali GPU adapter -> isMobileTbdr === true -> preview TAAU auto-selects SGSR2!
  const prevAdapter = navigator.gpu.requestAdapter;
  navigator.gpu.requestAdapter = async () => {
    const a = await prevAdapter();
    a.info = { vendor: 'ARM', architecture: 'Valhall', device: 'Mali-G715' };
    return a;
  };
  try {
    const mobile = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
    await mobile.init(canvas(160, 90), { width: 160, height: 90 });
    assert.equal(mobile.capabilities().isMobileTbdr, true);
    const taau = await mobile.setTAAU({ preset: 'balanced', preview: true });
    assert.equal(taau.mode, 'sgsr2', 'mobile TBDR auto-selects SGSR2 lean 2-pass upscaler');
    mobile.dispose();
  } finally {
    navigator.gpu.requestAdapter = prevAdapter;
  }
  assert.deepEqual(log.errors, []);
});

test('Phase 3 + 4A: Deferred v1.2+ hooks warn honestly with 0 wasted GPU allocs, while explicit preview mode & PathTracer work with 0 leaks', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(128, 72), { width: 128, height: 72 });
  const dev = devices.at(-1);

  assert.equal(r.capabilities().preSkinning, false, 'capabilities() honestly reports preSkinning=false until v1.2+');
  assert.equal(r.capabilities().zBinning, false, 'capabilities() honestly reports zBinning=false until v1.2+');

  const scene = createScene({ preset: 'studio', bloomStrength: 0 });
  scene.add('floor', geom.plane(10, 10), { color: '#777' });
  scene.add('hero', geom.sphere(1, 16, 12), { color: '#e65533', roughness: 0.35 }, { pos: [0, 1, 0] });
  scene.addGiVolume?.({ id: 'room', min: [-4, 0, -4], max: [4, 4, 4], counts: [2, 2, 2] });
  await r.setScene(scene);

  // Default calls warn honestly, return null, allocate 0 GPU bytes, and do NOT force HDR!
  const memBefore = memory(dev).bytes;
  const warned = [];
  const origWarn = console.warn;
  console.warn = (...args) => { warned.push(args.join(' ')); };
  let deferredRes;
  try {
    deferredRes = await Promise.all([
      r.setTAAU({ preset: 'quality' }),
      r.setXeGTAO({ aoOnly: true }),
      r.setFroxelFog({ density: 0.02 }),
      r.setDecals([{ id: 'scuff', pos: [0, 0.05, 0], halfExtents: [0.5, 0.1, 0.5], color: [0.2, 0.2, 0.2] }]),
      r.setAreaLights([{ type: 'rect', pos: [0, 3, 0], width: 2, height: 1, intensity: 12 }]),
      r.setDoF({ enabled: true, focusDistance: 8 }),
      r.setReflectionProbes([{ id: 'p0', center: [0, 1.5, 0], boxMin: [-4, 0, -4], boxMax: [4, 4, 4] }]),
      r.setStyle({ mode: 'toon', bands: 3, outlineWidth: 2 }),
      r.setGI({ volumes: [{ id: 'v0', bounds: { min: [-4, 0, -4], max: [4, 4, 4] }, counts: [2, 2, 2] }] }),
    ]);
  } finally {
    console.warn = origWarn;
  }
  assert.ok(deferredRes.every((x) => x === null), 'deferred v1.2+ hooks return null by default');
  assert.equal(memory(dev).bytes, memBefore, 'deferred v1.2+ hooks allocate 0 unused GPU bytes');
  assert.equal(Boolean(r._rt.h), false, 'deferred v1.2+ hooks do not silently force HDR targets');
  assert.ok(warned.some((w) => w.includes('v1.2+')), `expected v1.2+ warning, got: ${warned.join(' | ')}`);

  // Explicit { preview: true } instantiates standalone preview passes cleanly (including fixed 2-buffer MotionVectorPass & fixed encode() method calls)
  const [taau, xegtao, fog, decals, area, dof, probes, style, ocean, preSkin, gi, pt] = await Promise.all([
    r.setTAAU({ preset: 'quality', preview: true }),
    r.setXeGTAO({ aoOnly: true, preview: true }),
    r.setFroxelFog({ density: 0.02, preview: true }),
    r.setDecals({ preview: true, items: [{ id: 'scuff', pos: [0, 0.05, 0], halfExtents: [0.5, 0.1, 0.5], color: [0.2, 0.2, 0.2] }] }),
    r.setAreaLights({ preview: true, items: [{ type: 'rect', pos: [0, 3, 0], width: 2, height: 1, intensity: 12 }] }),
    r.setDoF({ enabled: true, focusDistance: 8, preview: true }),
    r.setReflectionProbes({ preview: true, items: [{ id: 'p0', center: [0, 1.5, 0], boxMin: [-4, 0, -4], boxMax: [4, 4, 4] }] }),
    r.setStyle({ mode: 'toon', bands: 3, outlineWidth: 2, preview: true }),
    r.setOceanIfft({ resolution: 32 }),
    r.setPreSkin({ preview: true }),
    r.setGI({ preview: true, volumes: [{ id: 'v0', bounds: { min: [-4, 0, -4], max: [4, 4, 4] }, counts: [2, 2, 2] }] }),
    r.renderPathTraced(CAMERA, { width: 32, height: 32, tileSize: 16 }),
  ]);

  assert.ok(taau && xegtao && fog && decals && area && dof && probes && style && ocean && preSkin && gi && pt);
  assert.equal(taau.mode, 'taau');
  assert.ok(preSkin.pipeline, 'live PreSkinSystem compute pipeline created');
  assert.equal(r.getTelemetry().preSkinning, true);
  // Verify fixed MotionVectorPass 2-buffer VertexInCol layout (@location 0..5 across vertexBuffer + extraBuffer)
  const previewMotion = await r._ext.configure('preSkin', { preview: true });
  const mvBuffers = previewMotion.motionPass.pipeline.d.vertex.buffers;
  assert.equal(mvBuffers.length, 2, 'MotionVectorPass binds both vertexBuffer and extraBuffer');
  assert.equal(mvBuffers[1].arrayStride, 12);
  assert.deepEqual(mvBuffers[1].attributes.map((a) => a.shaderLocation), [4, 5]);
  assert.equal(r.render(CAMERA, 0.016, { force: true }), true);
  assert.deepEqual(log.errors, []);

  r.dispose();
  assert.deepEqual(memory(dev), { buffers: 0, textures: 0, bytes: 0 }, 'zero GPU resource leaks after full Phase 3+4A teardown');
});
