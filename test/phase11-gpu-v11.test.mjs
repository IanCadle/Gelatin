// Gelatin v1.1.0 GPU Renderer, Viewer & Meshlet Verification Suite:
// - P0-3: contactShadows wired into COMPOSITE_AGX_WGSL (bit 26 + csT binding 6), DynamicSkyBaker skips unread aerialPersp dispatch,
//         honest capabilities(), zero-alloc deferred v1.2+ warnings + fixed 2-buffer MotionVectorPass layout
// - P0-4: layer:'wboit' honored without extra wboit:true while alphaMode:'BLEND' stays sorted alpha; multi-slab meshlet warning
// - P1-1: P-23 lazy flat-slab movePosBatch + bundle preservation, P-12 static-camera scatter cull cache, P-16a zero-dead-module ultra-lean direct WGSL
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { install, canvas, log, devices, makeDevice, memory } from './helpers/fake-gpu.mjs';
import { createScene, geom, packCompactScatterFlat } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { COMPOSITE_AGX_WGSL } from '../src/gpu/post-shaders.mjs';
import * as GPU_SHADERS from '../src/gpu/shaders.mjs';
import { DynamicSkyBaker } from '../src/gpu/sky-baker.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';

const CAMERA = { eye: [0, 3, 8], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 300 };

test('v1.1 P0-3 / 6.3: contactShadows runs in surface shader (bit 21 + early depth, composite bit 26 VSM-only) & DynamicSkyBaker skips unread 3D aerial-persp dispatch', async () => {
  assert.match(COMPOSITE_AGX_WGSL, /@binding\(6\)var csT:texture_2d<f32>/);
  assert.match(COMPOSITE_AGX_WGSL, /modeParams\.w&\(1u<<26u\)/);

  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, contactShadows: true });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0 });
  sc.add('box', geom.bevelBox(1, 1, 1), { color: '#aaa' });
  await r.setScene(sc);
  await r.whenTexturesReady();
  log.calls.length = 0;
  r.render(CAMERA, 0, { force: true });
  assert.equal((r._fU[99] & (1 << 21)) !== 0, true, 'bit 21 signals direct-sun surface contactShadows when sun is up');
  assert.equal((r._fU[99] & (1 << 26)) !== 0, false, 'composite bit 26 stays off for contactShadows (VSM only)');
  assert.equal(r._rt.cs ?? null, null, 'contactShadows no longer allocates fullscreen r8unorm rt.cs');
  assert.ok(r._rt.odv, 'contactShadows binds single-sample early depth rt.odv');
  r.dispose();

  // DynamicSkyBaker skips unread cs_atmo_aerial_persp in bakeIfNeeded(), keeps explicit bakeAerialPerspective()
  const dev = makeDevice();
  const frameBuf = dev.createBuffer({ size: 1280, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const baker = new DynamicSkyBaker(dev, frameBuf);
  const dispatched = [];
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = () => {
    const enc = origEnc();
    const origCP = enc.beginComputePass.bind(enc);
    enc.beginComputePass = () => {
      const p = origCP();
      const origSet = p.setPipeline.bind(p);
      p.setPipeline = (pl) => { dispatched.push(pl?.d?.compute?.entryPoint); return origSet(pl); };
      return p;
    };
    return enc;
  };
  const env = { preset: 'day', sunDir: [0.4, 0.6, 0.7], sunIntensity: 3, cloudCoverage: 0.4, skyZenith: [0.15, 0.35, 0.78], skyHorizon: [0.65, 0.78, 0.92] };
  const enc1 = dev.createCommandEncoder();
  baker.bakeIfNeeded(enc1, env, 0);
  dev.queue.submit([enc1.finish()]);
  assert.equal(dispatched.includes('cs_atmo_aerial_persp'), false, 'bakeIfNeeded() must not waste GPU cycles on unread cs_atmo_aerial_persp');

  dispatched.length = 0;
  const enc2 = dev.createCommandEncoder();
  assert.equal(baker.bakeAerialPerspective(enc2), true);
  dev.queue.submit([enc2.finish()]);
  assert.deepEqual(dispatched, ['cs_atmo_aerial_persp'], 'opt-in bakeAerialPerspective() dispatches 3D LUT when explicitly called');

  baker.destroy();
  frameBuf.destroy();
  assert.equal(memory(dev).bytes, 0);
  assert.deepEqual(log.errors, []);
});

test('v1.1 P0-4: layer:"wboit" works without extra wboit:true while alphaMode:"BLEND" keeps sorted alpha, and multi-slab warns', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const sc = createScene({ preset: 'studio', bloomStrength: 0 });
  sc.add('solid', geom.bevelBox(1, 1, 1), { color: '#aaa' });
  sc.add('explicit_wboit_obj', geom.sphere(0.6, 12, 8), { color: '#4af' }, { layer: 'wboit' });
  sc.add('explicit_wboit_mat', geom.sphere(0.6, 12, 8), { color: '#f4a', opacity: 0.45, layer: 'wboit' });
  sc.add('sorted_blend', geom.sphere(0.6, 12, 8), { color: '#4fa', opacity: 0.45, alphaMode: 'BLEND' });
  await r.setScene(sc);
  assert.equal(r._world.lists.wboit.length, 2, 'explicit layer:"wboit" on object or material routes to MRT WBOIT without renderer wboit:true');
  assert.equal(r._world.lists.blend.length, 1, 'alphaMode:"BLEND" stays on sorted alpha blend list');
  // Verify WBOIT WGSL self-consistency & WebGPU 1.0 legality (struct FrameUniforms present + vec4f reveal for one-minus-src-alpha blend)
  assert.match(GPU_SHADERS.WBOIT_RESOLVE_WGSL, /\bstruct\s+FrameUniforms\b/, 'WBOIT_RESOLVE_WGSL must define struct FrameUniforms when declaring FrameUniforms');
  assert.match(GPU_SHADERS.WBOIT_ACCUM_WGSL, /@location\(1\)reveal:vec4f/, 'WBOIT_ACCUM_WGSL reveal output must be vec4f for WebGPU 1.0 one-minus-src-alpha blend legality');
  for (const [name, wgsl] of Object.entries(GPU_SHADERS)) {
    if (typeof wgsl === 'string' && name.endsWith('_WGSL') && /@(vertex|fragment|compute)\b/.test(wgsl) && /:\s*FrameUniforms\b/.test(wgsl)) {
      assert.match(wgsl, /\bstruct\s+FrameUniforms\b/, `${name} declares FrameUniforms without defining struct FrameUniforms`);
    }
  }
  await r.whenTexturesReady();
  assert.equal(r.render(CAMERA, 0, { force: true }), true, 'WBOIT accum + resolve frame renders cleanly');
  assert.ok(r._rt.wbA && r._rt.wbR && r._bg.wboitRes, 'WBOIT MRT render targets and resolve bind group allocated');

  // Multi-slab meshlet runtime emits explicit warning when packed assets exceed 1 geometry slab
  const asset = buildMeshletHierarchy(geom.sphere(1.2, 32, 20), { maxTrisPerMeshlet: 64, maxLodLevels: 4 });
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => { warns.push(a.join(' ')); };
  let rt;
  try {
    rt = attachMeshletRuntime(r, [asset, asset], {
      id: 'multi_slab_warn_test',
      instances: [{ assetIndex: 0, pos: [0, 0, 0] }, { assetIndex: 1, pos: [3, 0, 0] }],
      maxSlabBytes: 32 * 1024,
    });
  } finally {
    console.warn = origWarn;
  }
  assert.ok(rt.slabCount >= 2, `expected multi-slab split, got ${rt.slabCount}`);
  assert.ok(warns.some((w) => w.includes('geometry slabs') && w.includes('v1.2+')), `expected multi-slab warning, got: ${warns.join(' | ')}`);
  rt.dispose();
  r.dispose();
  assert.deepEqual(log.errors, []);
});

test('v1.1 P1-1: P-23 lazy movePosBatch preserves bundles, P-12 caches static scatter cull, P-16a compiles 0 dead shader modules', async () => {
  // 1. P-16a: zero dead shader modules (no 33KB PBR / 8KB Sky / 3KB Shadow parsed when lean direct path applies!)
  install();
  const r16 = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: true, shadowSize: 2048 });
  await r16.init(canvas(320, 180), { width: 320, height: 180 });
  const sc16 = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0, sunIntensity: 3, ambientIntensity: 0.6, shadowStrength: 1 });
  sc16.add('floor', geom.plane(40, 40, 1, 1), { color: [0.8, 0.8, 0.8], roughness: 0.8 }, { pos: [0, 0, 0], castShadow: false });
  sc16.add('ball', geom.sphere(1, 24, 16), { color: [0.8, 0.02, 0.02], roughness: 0.4 }, { pos: [0, 1, 0] });
  const compiledLens = [];
  const origMod = r16.device.createShaderModule.bind(r16.device);
  r16.device.createShaderModule = (d) => { compiledLens.push(d.code.length); return origMod(d); };
  await r16.setScene(sc16);
  assert.equal(r16._pipes.simpleFlags, 7, 'simple scalar scene enables simpleMat + agxOnly + noLocalShadows');
  assert.equal(compiledLens.length, 3, `expected exactly 3 lean shader modules (pbr, shO, sky), got ${JSON.stringify(compiledLens)}`);
  assert.ok(compiledLens.every((len) => len < 9000), `no dead uber-shader module should compile on cold direct boot, got ${JSON.stringify(compiledLens)}`);
  assert.equal(r16.render(CAMERA, 0, { force: true }), true);
  // Dynamic toneMapping or material wind edit updates simpleFlags cleanly
  r16.setToneMapping('pbr-neutral');
  assert.equal(r16._pipes.simpleFlags & 2, 0, 'switching away from AgX clears agxOnly bit');
  r16.updateMaterial('ball', { wind: 0.5 });
  assert.equal(r16._pipes.simpleFlags & 1, 0, 'adding wind clears simpleMat bit');
  r16.dispose();

  // 2. P-23: large movePosBatch (> 256) defers CPU pos64/transform.pos sync, preserves bundles, and materializes cleanly on flush/remove
  install();
  const r23 = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: false });
  await r23.init(canvas(320, 180), { width: 320, height: 180 });
  const sc23 = createScene({ preset: 'coastal', bloomStrength: 0, shadowStrength: 0 });
  const gBox = geom.bevelBox(0.38, 0.38, 0.38, 0.01, 1);
  const mat = sc23.addMaterial({ color: [0.8, 0.2, 0.2], roughness: 0.6 });
  const ids = [], N = 400;
  for (let i = 0; i < N; i++) { const id = `o${i}`; ids.push(id); sc23.add(id, gBox, mat, { pos: [i, 0, 0], castShadow: false }); }
  await r23.setScene(sc23);
  r23.render(CAMERA, 0, { force: true });
  const xyz = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) { xyz[i * 3] = i + 0.5; xyz[i * 3 + 1] = 3.25; xyz[i * 3 + 2] = -2; }
  assert.equal(r23.updatePositions(ids, xyz), N);
  assert.equal(r23._world._dirtyPosPlans.size, 1, 'large batch (>256) uses deferred flat-slab path');
  r23._world.sync();
  assert.equal(r23._world.bundlesDirty, false, 'in-place flush() does not invalidate GPURenderBundles');
  r23.flushPendingPositions();
  assert.equal(r23._world._dirtyPosPlans.size, 0);
  assert.deepEqual(Array.from(r23._world.records.find('o399').pos64), [399.5, 3.25, -2]);
  assert.deepEqual(r23._world.records.find('o399').obj.transform.pos, [399.5, 3.25, -2]);
  r23.dispose();

  // 3. P-12: static-camera scatter compute culling skips redundant dispatches on identical frames and re-runs on camera move
  install();
  const r12 = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await r12.init(canvas(320, 180), { width: 320, height: 180 });
  const sc12 = createScene({ preset: 'coastal', bloomStrength: 0, shadowStrength: 0, cloudCoverage: 0 });
  const gPos = new Float32Array(128 * 3), gSc = new Float32Array(128).fill(1), gYaw = new Float32Array(128), gSeed = new Uint16Array(128);
  for (let i = 0; i < 128; i++) { gPos[i * 3] = (i % 16) - 8; gPos[i * 3 + 2] = Math.floor(i / 16) - 4; }
  const grass = packCompactScatterFlat({ count: 128, positions: gPos, scales: gSc, rotY: gYaw, seeds: gSeed, bends: 0.5 });
  sc12.addScatter('grass', geom.bevelBox(0.1, 0.5, 0.1), { color: [0.2, 0.5, 0.1], roughness: 0.65, wind: 0.4 }, grass, 128, { castShadow: false });
  await r12.setScene(sc12);
  await r12.whenTexturesReady();
  let cullPasses = 0;
  const origEnc12 = r12.device.createCommandEncoder.bind(r12.device);
  r12.device.createCommandEncoder = () => {
    const enc = origEnc12();
    const origCP = enc.beginComputePass.bind(enc);
    enc.beginComputePass = () => { cullPasses++; return origCP(); };
    return enc;
  };
  r12.render(CAMERA, 0, { force: true });
  assert.equal(cullPasses, 1, 'frame 0 runs scatter compute cull once');
  cullPasses = 0;
  r12.render(CAMERA, 0.016, { force: true });
  r12.render(CAMERA, 0.032, { force: true });
  assert.equal(cullPasses, 0, 'static-camera frames skip redundant scatter compute cull');
  r12.render({ ...CAMERA, eye: [2, 3, 8] }, 0.048, { force: true });
  assert.equal(cullPasses, 1, 'moving camera immediately re-runs scatter compute cull');
  r12.dispose();
  assert.deepEqual(log.errors, []);
});

test('v1.1.1 BrowserStack fixes: WebGL2 FS_GLASS never shadows uniform H[10], and zero Naga-illegal ptr<storage, array<>> WGSL params exist', () => {
  const root = fileURLToPath(new URL('..', import.meta.url));

  // 1. Bug #1: WebGL2 glass shader env() must not declare a local `H` variable shadowing uniform `vec4 H[10]`
  const webgl2Src = fs.readFileSync(path.join(root, 'src', 'viewer', 'webgl2.mjs'), 'utf8');
  const viewerIoSrc = fs.readFileSync(path.join(root, 'src', 'viewer', 'viewer-io.mjs'), 'utf8');
  const glassMatch = webgl2Src.match(/const FS_GLASS\s*=\s*`([\s\S]*?)`;/)
    ?? viewerIoSrc.match(/export const GL_GLASS_FS\s*=\s*`([\s\S]*?)`;/);
  assert.ok(glassMatch, 'FS_GLASS / GL_GLASS_FS shader constant must exist in src/viewer/{webgl2,viewer-io}.mjs');
  const glassBody = glassMatch[1];
  assert.match(glassBody, /H\[0\]\.z/, 'FS_GLASS reads uniform H[0].z');
  assert.doesNotMatch(
    glassBody,
    /\b(?:vec[234]|float)\s+(?:[^;]*,\s*)?H\s*=/,
    'FS_GLASS must not declare local variable H shadowing uniform vec4 H[10]',
  );

  // 2. Bug #2: Firefox / wgpu Naga rejects runtime-sized ptr<storage, array<...>> function parameters across src/meshlet/ and src/gpu/
  const violations = [];
  for (const dir of ['src/meshlet', 'src/gpu']) {
    const absDir = path.join(root, dir);
    for (const file of fs.readdirSync(absDir)) {
      if (!file.endsWith('.mjs')) continue;
      const src = fs.readFileSync(path.join(absDir, file), 'utf8');
      if (/ptr<\s*storage\s*,\s*array</.test(src)) {
        violations.push(`${dir}/${file}`);
      }
    }
  }
  assert.deepEqual(
    violations,
    [],
    `Found Naga-illegal ptr<storage, array<...>> WGSL parameters in: ${violations.join(', ')}`,
  );
});
