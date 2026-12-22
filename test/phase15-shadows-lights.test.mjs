// Phase 1.5 tests: cached sun clipmaps, dynamic 2D local shadow atlas, Wronski tight spot-cone spheres,
// Drobot Z-binning & 256-light 2D tile bitmasks, PCSS + receiver-plane depth bias, SS contact shadows,
// GPU compute pre-skinning & rg16float raster motion vectors, and strict WebGPU 1.0 legality.
import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log, devices } from './helpers/fake-gpu.mjs';
import { createScene, geom, mat4, vec3 } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { shadowSphere, sunAreas, sunMatrix } from '../src/gpu/sun-shadow.mjs';
import {
  ClipmapDirtyGrid, LocalShadowAtlas, snapCascadeRadius, isInShadowFrustum,
  spotBoundingSphere, buildLightZBins, buildTileLightBitmasks, packLightsWithAtlas,
  ZBIN_COUNT, LIGHT_MASK_WORDS, MAX_ATLAS_SHADOWS,
} from '../src/gpu/shadow-light-grid.mjs';
import { PreSkinSystem, MotionVectorPass, PRE_SKIN_WGSL, MOTION_VECTORS_WGSL } from '../src/gpu/pre-skin.mjs';
import { packLights } from '../src/gpu/light-pack.mjs';
import { PBR_SHADING_INCLUDE_WGSL } from '../src/gpu/pbr-include.mjs';
import { SS_CONTACT_SHADOW_WGSL } from '../src/gpu/post-shaders.mjs';
import { ZBIN_TILE_LIGHTS_WGSL, CLUSTER_LIGHTS_WGSL } from '../src/gpu/extra-shaders.mjs';
import { extractReversedZFrustumPlanes } from '../src/gpu/frustum.mjs';

const CAMERA = { pos: [0, 3, 10], target: [0, 0, 0], up: [0, 1, 0], fovY: 48, near: 0.1, far: 250 };
const ILLEGAL_STORAGE_FMTS = /texture_storage_2d<\s*(rg8unorm|r8unorm|rg16float|rg16uint)\b/;

test('Phase 1.5: ClipmapDirtyGrid whole-texel scrolling marks only newly exposed edge strips and dynamic NDC rects', () => {
  const grid = new ClipmapDirtyGrid(8);
  const sun = vec3.normalize([0.4, 0.8, 0.3]);
  const r0 = grid.update({ center: [0, 0, 0], radius: 32 }, sun, 1024);
  assert.equal(r0.fullRebuild, true);
  assert.equal(r0.dirtyTileCount, 64);
  grid.clearDirty();
  assert.equal(grid.countDirty(), 0);

  // Small scroll (< 1 cascade width) triggers partial edge strip invalidation only, not full 64-tile rebuild!
  const r1 = grid.update({ center: [4, 0, 0], radius: 32 }, sun, 1024);
  assert.equal(r1.fullRebuild, false);
  assert.ok(r1.dirtyTileCount > 0 && r1.dirtyTileCount < 64, `expected partial dirty strip, got ${r1.dirtyTileCount}`);
  const rects = grid.dirtyRects(1024);
  assert.equal(rects.length, r1.dirtyTileCount);
  assert.ok(rects.every(([x, y, w, h]) => x >= 0 && y >= 0 && w === 128 && h === 128));

  // Dynamic caster NDC rect marks exact touched tiles
  grid.clearDirty();
  grid.markNdcRect(-0.1, -0.1, 0.1, 0.1);
  assert.ok(grid.countDirty() >= 1 && grid.countDirty() <= 4);

  // Sun angle change forces full rebuild
  const r2 = grid.update({ center: [4, 0, 0], radius: 32 }, vec3.normalize([0.7, 0.5, 0.3]), 1024);
  assert.equal(r2.fullRebuild, true);
  assert.equal(r2.dirtyTileCount, 64);
});

test('Phase 1.5: snapCascadeRadius, shadow-space frustum culling & LocalShadowAtlas (1024/512/256/128) non-overlapping packing', () => {
  assert.equal(snapCascadeRadius(19, true), 32);
  assert.equal(snapCascadeRadius(19, false), 19);

  const area = sunAreas(shadowSphere({ lo: [-10, 0, -10], hi: [10, 10, 10] }), [0, 5, 15], [0, 0, 0])[0];
  const mat = sunMatrix(area, vec3.normalize([0.4, 0.8, 0.4]), 1024, mat4.ortho01);
  const planes = new Float32Array(24);
  extractReversedZFrustumPlanes(mat, planes);
  assert.equal(isInShadowFrustum({ center: area.center, radius: 1 }, planes), true);
  assert.equal(isInShadowFrustum({ center: [area.center[0] + 5000, area.center[1], area.center[2]], radius: 1 }, planes), false);

  const atlas = new LocalShadowAtlas(2048, 128);
  const tiles = [atlas.allocate(1024), atlas.allocate(512), atlas.allocate(512), atlas.allocate(256), atlas.allocate(128)];
  assert.ok(tiles.every(Boolean));
  assert.deepEqual(tiles.map((t) => t.size), [1024, 512, 512, 256, 128]);
  // Verify strictly non-overlapping pixel rects
  for (let i = 0; i < tiles.length; i++) {
    for (let j = i + 1; j < tiles.length; j++) {
      const a = tiles[i], b = tiles[j];
      const overlap = a.x < b.x + b.size && a.x + a.size > b.x && a.y < b.y + b.size && a.y + a.size > b.y;
      assert.equal(overlap, false, `atlas tiles ${i} and ${j} overlap`);
    }
  }

  // Pack 20 shadow-casting spot lights into the 2D atlas (> legacy 12-slice cap!)
  const spots = Array.from({ length: 20 }, (_, i) => ({
    type: 'spot', pos: [i * 2 - 20, 6, 0], dir: [0, -1, 0], range: 25, outerCone: 0.45, castShadow: true, intensity: 40,
  }));
  const lightOut = new Float32Array(spots.length * 16);
  const matsOut = new Float32Array(MAX_ATLAS_SHADOWS * 16);
  const rectsOut = new Float32Array(MAX_ATLAS_SHADOWS * 4);
  const packedSlices = packLightsWithAtlas(spots, true, lightOut, matsOut, atlas, rectsOut, [0, 3, 10]);
  assert.equal(packedSlices, 20, '2D shadow atlas packs > 12 local shadow lights without silent drops');
  assert.ok(rectsOut[2] > 0 && rectsOut[3] > 0);
});

test('Phase 1.5: Wronski tight spot-cone sphere, Drobot Z-Binning & 2D 256-light bitmasks (0 silent drops)', () => {
  // Narrow 20-deg spot cone shrinks bounding sphere radius nearly in half vs naive range sphere
  const narrow = spotBoundingSphere([0, 0, 0], [0, 0, -1], 20, Math.cos(Math.PI / 9));
  assert.ok(narrow.radius < 11.0 && narrow.radius > 10.0, `expected tight Wronski radius ~10.64, got ${narrow.radius}`);
  const wide = spotBoundingSphere([0, 0, 0], [0, 0, -1], 20, Math.cos(Math.PI / 3));
  assert.ok(Math.abs(wide.radius - 20 * Math.sin(Math.PI / 3)) < 1e-4);

  // 256 lights in a single view frustum: Z-bins & 2D 8x u32 bitmasks record EVERY light with ZERO silent drops!
  const lights = Array.from({ length: 256 }, (_, i) => ({
    type: 'point', pos: [(i % 16) * 0.4 - 3, ((i >> 4) % 8) * 0.4 - 1.4, -5 - (i * 0.15)], range: 6, intensity: 10,
  }));
  const view = mat4.lookAt([0, 0, 10], [0, 0, 0], [0, 1, 0]);
  const proj = mat4.perspectiveReversedZ(Math.PI / 3, 16 / 9, 0.1, 200);
  const vp = mat4.multiply(proj, view);

  const zBins = buildLightZBins(lights, [0, 0, 10], [0, 0, -1], 0.1, 200);
  assert.equal(zBins.length, ZBIN_COUNT);
  let coveredMin = 0xffff, coveredMax = 0;
  for (let b = 0; b < ZBIN_COUNT; b++) {
    const v = zBins[b];
    if (v === 0xffff0000) continue;
    coveredMin = Math.min(coveredMin, v >>> 16);
    coveredMax = Math.max(coveredMax, v & 0xffff);
  }
  assert.equal(coveredMin, 0);
  assert.equal(coveredMax, 255);

  const { tilesX, tilesY, masks } = buildTileLightBitmasks(lights, vp, 320, 180);
  assert.equal(masks.length, tilesX * tilesY * LIGHT_MASK_WORDS);
  // Union of all tile bitmasks across screen must have every single one of the 256 light bits set (0 drops!)
  const union = new Uint32Array(LIGHT_MASK_WORDS);
  for (let t = 0; t < tilesX * tilesY; t++) {
    for (let w = 0; w < LIGHT_MASK_WORDS; w++) union[w] |= masks[t * LIGHT_MASK_WORDS + w];
  }
  for (let w = 0; w < LIGHT_MASK_WORDS; w++) {
    assert.equal(union[w], 0xffffffff, `word ${w} missing lights in 256-light tile bitmask`);
  }
});

test('Phase 1.5: WGSL PCSS blocker search, receiver-plane slope bias, SS contact shadow & Z-bin tile culler are WebGPU 1.0 legal', () => {
  // Verify PCSS blocker search uses legal textureLoad (NOT illegal textureSampleLevel without sampler on depth array!)
  assert.match(PBR_SHADING_INCLUDE_WGSL, /textureLoad\(shadowMap,/);
  assert.doesNotMatch(PBR_SHADING_INCLUDE_WGSL, /textureSampleLevel\(shadowMap,/);
  assert.match(PBR_SHADING_INCLUDE_WGSL, /rpB/);
  assert.match(PBR_SHADING_INCLUDE_WGSL, /fn evalDirectBRDF\([^)]*\)/);
  assert.match(PBR_SHADING_INCLUDE_WGSL, /fn evalDirectBRDFEx\([^)]*\)/);

  assert.match(SS_CONTACT_SHADOW_WGSL, /fn fs_contact_shadow/);
  assert.match(ZBIN_TILE_LIGHTS_WGSL, /fn cs_tile_light_masks/);
  assert.match(ZBIN_TILE_LIGHTS_WGSL, /var masks=array<u32,8>/);
  assert.match(CLUSTER_LIGHTS_WGSL, /0\.70710678/);

  for (const [name, wgsl] of [
    ['PBR_SHADING_INCLUDE_WGSL', PBR_SHADING_INCLUDE_WGSL],
    ['SS_CONTACT_SHADOW_WGSL', SS_CONTACT_SHADOW_WGSL],
    ['ZBIN_TILE_LIGHTS_WGSL', ZBIN_TILE_LIGHTS_WGSL],
    ['PRE_SKIN_WGSL', PRE_SKIN_WGSL],
    ['MOTION_VECTORS_WGSL', MOTION_VECTORS_WGSL],
  ]) {
    assert.doesNotMatch(wgsl, ILLEGAL_STORAGE_FMTS, `${name} must NEVER use illegal WebGPU 1.0 storage formats`);
  }
});

test('Phase 1.5: PreSkinSystem compute pre-skinning + MotionVectorPass (rg16float fragment RENDER_ATTACHMENT, 0 STORAGE_BINDING)', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, contactShadows: true });
  await r.init(canvas(160, 90), { width: 160, height: 90 });
  const mesh = geom.bevelBox(1, 1, 1);
  const vc = mesh.positions.length / 3;
  const skinnedMesh = {
    ...mesh,
    joints: new Uint16Array(vc * 4),
    weights: Float32Array.from({ length: vc * 4 }, (_, i) => (i % 4 === 0 ? 1 : 0)),
  };
  const scene = createScene();
  scene.add('char', skinnedMesh, { color: '#ccc' });
  await r.setScene(scene);

  const device = devices.at(-1);
  const preSkin = new PreSkinSystem(device);
  const enc = device.createCommandEncoder();
  const world = r._world;
  const dispatched = preSkin.dispatch(enc, world);
  assert.equal(dispatched, 1, 'dispatches once-per-frame compute pre-skinning for skinned mesh');
  assert.equal(preSkin.dispatchedVerts, vc);
  preSkin.snapshotHistory(enc, world.joints.buffer, world.instances.buffer);
  device.queue.submit([enc.finish()]);

  // Verify MotionVectorPass creates rg16float fragment RENDER_ATTACHMENT pipeline (0 STORAGE_BINDING!)
  const mvPass = new MotionVectorPass(device, r.getMainSceneBindGroupLayout(), [{
    arrayStride: 48, stepMode: 'vertex',
    attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }, { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' }],
  }]);
  assert.ok(mvPass.pipeline);

  // Request motion vectors on renderer & verify rg16float texture has RENDER_ATTACHMENT and ZERO STORAGE_BINDING
  r.requestMotionVectors(true);
  r.render(CAMERA, 0, { force: true });
  const targets = r.getFrameGraphTargets();
  assert.ok(targets.motionTexture && targets.motionView, 'motionTexture allocated when requested');
  assert.equal(targets.motionTexture.format, 'rg16float');
  assert.equal(targets.motionTexture.usage & GPUTextureUsage.STORAGE_BINDING, 0, 'rg16float MUST NOT have STORAGE_BINDING');
  assert.ok((targets.motionTexture.usage & GPUTextureUsage.RENDER_ATTACHMENT) !== 0, 'rg16float uses RENDER_ATTACHMENT');

  // Verify contactShadows uses single-sample depth32float early-depth target (rt.od) with ZERO STORAGE_BINDING and no rt.cs without VSM
  assert.equal(r._rt.cs ?? null, null, 'contactShadows no longer allocates r8unorm rt.cs without VSM');
  const odTex = r._rt.od;
  assert.ok(odTex, 'contactShadows allocates depth32float single-sample depth target rt.od');
  assert.equal(odTex.format, 'depth32float');
  assert.equal(odTex.usage & GPUTextureUsage.STORAGE_BINDING, 0, 'depth32float MUST NOT have STORAGE_BINDING');
  assert.ok((odTex.usage & GPUTextureUsage.RENDER_ATTACHMENT) !== 0, 'depth32float uses RENDER_ATTACHMENT');

  preSkin.destroy(); mvPass.destroy();
  r.dispose();
  assert.deepEqual(log.errors, []);
});

test('RTX 3060 regressions: uniform pbr-include, no reserved meta keyword, non-aliasing tail mips, no Depth32Float conflict', async () => {
  const { CULL_INSTANCES_WGSL } = await import('../src/gpu/cull-instances.mjs');
  const { bakeProceduralMaterialArrays } = await import('../src/gpu/pbr-baker.mjs');

  // Bug #1: ZERO dpdx/dpdy inside PBR_SHADING_INCLUDE_WGSL (sPcf, evSh, shadePbrSurface all uniform-safe even inside VisBuffer branches!)
  assert.doesNotMatch(PBR_SHADING_INCLUDE_WGSL, /\bdpd[xy]\s*\(/, 'pbr-include.mjs must not call dpdx/dpdy directly');
  assert.match(PBR_SHADING_INCLUDE_WGSL, /\(sv\*vec4f\(dx,0\.0\)\)\.xyz/, 'sPcf derives shadow gradients from uniform dx/dy');

  // Bug #2: ZERO WGSL §14.2 reserved keyword `meta` in CULL_INSTANCES_WGSL
  assert.doesNotMatch(CULL_INSTANCES_WGSL, /\bmeta\b/, 'CULL_INSTANCES_WGSL must not use reserved WGSL keyword meta');

  // Bug #3: 512px 10-mip PBR bake binds strictly distinct writable storage texture subresources on every compute dispatch (incl. tail mip 9)
  install();
  const dev = await (await navigator.gpu.requestAdapter()).requestDevice();
  const origBG = dev.createBindGroup.bind(dev);
  let checkedDispatches = 0;
  dev.createBindGroup = (desc) => {
    const stoKeys = new Set();
    for (const e of desc.entries) {
      const l = desc.layout?.entries?.find((x) => x.binding === e.binding);
      if (l?.storageTexture && e.resource?.tex) {
        const key = `${e.resource.tex.id}:${e.resource.v?.baseArrayLayer ?? 0}:${e.resource.v?.baseMipLevel ?? 0}`;
        assert.equal(stoKeys.has(key), false, `writable storage texture subresource aliasing detected: ${key}`);
        stoKeys.add(key);
      }
    }
    if (stoKeys.size === 4) checkedDispatches++;
    return origBG(desc);
  };
  const baker = await bakeProceduralMaterialArrays(dev, [], { size: 512, layers: [0, 2] });
  assert.ok(checkedDispatches >= 12, `verified ${checkedDispatches} 4-output mip dispatches without aliasing`);
  baker.destroy();
  assert.equal(dev.live.size, 0, 'baker.destroy() frees all textures including tail-mip dummy scratch textures');

  // Bug #4: Transparent/WBOIT passes NEVER alias writable depthStencilAttachment with sampled rt.odv
  const checkDepthAliasing = async (msaa, layer) => {
    install();
    const r = new WebGpuCinemaRenderer({ msaa, ssao: true, ssgi: false, shadows: false });
    await r.init(canvas(160, 90), { width: 160, height: 90 });
    const sc = createScene('studio');
    sc.add('floor', geom.bevelBox(4, 0.2, 4), { color: '#888' });
    sc.add('trans', geom.sphere(0.6), { color: '#4af', layer, transmission: layer === 'glass' ? 0.9 : 0, opacity: 0.5 });
    await r.setScene(sc);
    log.calls.length = 0;
    r.render(CAMERA, 0, { force: true });
    for (const call of log.calls) {
      const dsa = call.pass?.depthStencilAttachment;
      if (!dsa?.view?.tex || dsa.depthReadOnly) continue;
      const depthTexId = dsa.view.tex.id;
      for (const g of call.groups) {
        for (const e of g?.entries ?? []) {
          if (e.resource?.tex?.id === depthTexId) {
            assert.fail(`Depth32Float aliasing in msaa=${msaa} layer=${layer}: writable depth attachment #${depthTexId} also bound as sampled texture`);
          }
        }
      }
    }
    r.dispose();
    assert.deepEqual(log.errors, []);
  };
  await checkDepthAliasing(4, 'glass');
  await checkDepthAliasing(4, 'water');
  await checkDepthAliasing(1, 'water');
  await checkDepthAliasing(4, 'wboit');
});

test('Round-2 RTX 3060 fixes: executeBundles group-0 restore, RibbonLineDrawer format key, HDRI/texture traits, direct RTT, static sun shadows, TAA fused MRT, fast move', async () => {
  const directEnv = { preset: 'studio', bloomStrength: 0, vignette: 0 };
  // 1. Bug B: _tryExecuteBundle restores bind group 0 after executeBundles()
  install();
  const rB = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, environment: directEnv });
  await rB.init(canvas(160, 90), { width: 160, height: 90 });
  const scB = createScene(directEnv);
  scB.add('box', geom.bevelBox(1, 1, 1), { color: '#e22' });
  await rB.setScene(scB);
  const events = [];
  let shadowPasses = 0;
  rB.device.createRenderBundleEncoder = () => ({
    setBindGroup() {}, setPipeline() {}, setVertexBuffer() {}, setIndexBuffer() {}, drawIndexed() {}, finish: () => ({ kind: 'bundle' }),
  });
  const origEncB = rB.device.createCommandEncoder.bind(rB.device);
  rB.device.createCommandEncoder = () => {
    const enc = origEncB();
    const origRP = enc.beginRenderPass.bind(enc);
    enc.beginRenderPass = (desc) => {
      if (desc?.colorAttachments?.length === 0 && desc?.depthStencilAttachment) shadowPasses++;
      const p = origRP(desc);
      const origBG = p.setBindGroup.bind(p);
      p.executeBundles = () => { events.push('execBundle'); };
      p.setBindGroup = (i, bg, o) => { if (i === 0) events.push('bg0'); return origBG(i, bg, o); };
      return p;
    };
    return enc;
  };
  rB.render(CAMERA, 0, { force: true });
  const ebIdx = events.indexOf('execBundle');
  assert.ok(ebIdx >= 0 && events[ebIdx + 1] === 'bg0', `executeBundles must be immediately followed by setBindGroup(0, ...) (${events.join(',')})`);

  // 2. Part B #2 (P-16a): Direct-swapchain setScene compiles ONLY pODirect/skyDirect/shO (no unused HDR pO!)
  assert.equal(rB._pipes.ready.has('pO'), false, 'unused HDR pO must not compile during direct-swapchain boot');
  assert.ok([...rB._pipes.small.keys()].length >= 2, 'trimmed pODirect and skyDirect compiled');

  // 3. Part B #3: Static sun-shadow cache skips cascades after 8 identical settle frames & exposes isSunShadowDirty / invalidateSunShadow (#90 contract)
  assert.equal(rB.isSunShadowDirty(), true, 'frame 0 sun shadow is dirty');
  for (let i = 0; i < 8; i++) rB.render(CAMERA, 0.1 * (i + 1), { force: true });
  assert.equal(rB.isSunShadowDirty(), false, 'steady-state static scene skips sun shadow passes');
  shadowPasses = 0;
  rB.render(CAMERA, 0.5, { force: true });
  assert.equal(shadowPasses, 0, '0 shadow passes begun on static cached frame');
  rB.invalidateSunShadow();
  shadowPasses = 0;
  rB.render(CAMERA, 0.6, { force: true });
  assert.equal(rB.isSunShadowDirty(), true, 'invalidateSunShadow() marks dirty immediately');
  assert.equal(rB.activeSunCascades, 1, 'tight single-box caster sphere uses adaptive 1-cascade fast path');
  assert.equal(shadowPasses, 1, 'active sun cascade re-renders after invalidateSunShadow()');
  // Adding a distant shadow caster (> 36m radius) automatically expands to full 2-cascade CSM
  rB.addObject({ id: 'far_caster', mesh: geom.bevelBox(1, 1, 1), material: { color: '#22e' }, pos: [90, 0, 0] });
  shadowPasses = 0;
  rB.render(CAMERA, 0.7, { force: true });
  assert.equal(rB.activeSunCascades, 2, 'large caster bounds automatically expand to 2-cascade CSM');
  assert.equal(shadowPasses, 2, 'both sun cascades render for large scenes');
  rB.removeObject('far_caster');

  // 4. Bug E2: renderToTexture draws synchronously on direct-swapchain scenes without allocating rt.h
  assert.equal(Boolean(rB._rt.h), false, 'direct scene has no HDR rt.h');
  log.calls.length = 0;
  const rtt = rB.renderToTexture(CAMERA, 0, { width: 128, height: 128 });
  assert.ok(rtt && rtt.width === 128 && rtt.height === 128, 'renderToTexture returns 128x128 GPUTexture');
  const rttDraws = log.calls.filter((c) => c.pass?.colorAttachments?.[0]?.view?.tex === rtt);
  assert.ok(rttDraws.length >= 2, `renderToTexture synchronously drew mesh + sky directly into RTT (got ${rttDraws.length})`);
  assert.equal(Boolean(rB._rt.h), false, 'direct RTT did not allocate unnecessary HDR rt.h');
  rtt.destroy();

  // 5. Bug D: setHDRI sets G4_HDRI trait and compiles trimmed pODirect/skyDirect BEFORE resolving
  const hdriPx = new Float32Array(16 * 8 * 4).fill(0.5);
  for (let i = 3; i < hdriPx.length; i += 4) hdriPx[i] = 1;
  await rB.setHDRI({ data: hdriPx, width: 16, height: 8 }, { intensity: 1, background: true });
  const hdriBit = (await import('../src/gpu/pbr-include.mjs')).traitBits({ HDRI: true });
  assert.ok((rB._world.traits & hdriBit) !== 0, 'setHDRI sets HDRI bit on world.traits');
  assert.equal(rB._pipes.traits, rB._world.traits, 'setHDRI syncs pipes.traits before resolving');
  assert.ok(rB._pipes.small.has(rB._pipes._key('pODirect', rB._world.traits)), 'pODirect compiled with G4_HDRI=1 before setHDRI resolves');
  rB.dispose();

  // 6. Bug C: RibbonLineDrawer keys pipelines by (format, msaa, direct) + pLineDirect exists
  install();
  const rC = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: false });
  await rC.init(canvas(160, 90), { width: 160, height: 90 });
  const { RibbonLineDrawer } = await import('../src/gpu/ribbon-lines.mjs');
  const rib = new RibbonLineDrawer(rC.device, rC._pipes.layouts.mainScene, 4, 'bgra8unorm');
  const pBgra4 = rib.getPipeline('bgra8unorm', 4, true);
  const pHdr4 = rib.getPipeline('rgba16float', 4, false);
  const pRtt1 = rib.getPipeline('rgba8unorm', 1, true);
  assert.notEqual(pBgra4, pHdr4);
  assert.notEqual(pBgra4, pRtt1);
  assert.equal(pBgra4.d.fragment.targets[0].format, 'bgra8unorm');
  assert.equal(pHdr4.d.fragment.targets[0].format, 'rgba16float');
  assert.equal(pRtt1.d.multisample.count, 1);
  assert.ok(rC._pipes.described.pLineDirect, 'pLineDirect registered in Pipelines');
  rib.destroy();
  rC.dispose();

  // 7. Bug E1: External texture sets G4_PICTURES upfront & whenTexturesReady converges before resolving
  install();
  const rE = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false, environment: directEnv });
  await rE.init(canvas(160, 90), { width: 160, height: 90 });
  const scE = createScene(directEnv);
  scE.add('q', geom.bevelBox(1, 1, 0.1), { baseColorTexture: { rgba: new Uint8Array(16 * 16 * 4).fill(255), width: 16, height: 16, srgb: true } });
  await rE.setScene(scE);
  await rE.whenTexturesReady();
  const picBit = (await import('../src/gpu/pbr-include.mjs')).traitBits({ PICTURES: true });
  assert.ok((rE._world.traits & picBit) !== 0, 'G4_PICTURES trait set eagerly');
  assert.ok(rE._pipes.small.has(rE._pipes._key('pODirect', rE._world.traits)), 'pODirect compiled with G4_PICTURES=1 before whenTexturesReady resolves');
  assert.ok(rE._textures.arrays && rE._textures.arrays.layerCount >= 1, 'external texture array built before whenTexturesReady resolves');
  rE.dispose();

  // 8. Part B #5 (P-27): TAA compiles fused 2-target MRT taaComp and skips rt.d -> rt.od copy on msaa:1
  install();
  const rT = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, ssr: false, taa: true, shadows: false, environment: { preset: 'studio', bloomStrength: 0, vignette: 0 } });
  await rT.init(canvas(160, 90), { width: 160, height: 90 });
  assert.equal(rT.getMsaaCount(), 1, 'TAA auto-drops MSAA to 1x');
  const scT = createScene({ preset: 'studio', bloomStrength: 0, vignette: 0 });
  scT.add('b', geom.sphere(0.6), { color: '#e22' });
  await rT.setScene(scT);
  await rT.whenTexturesReady();
  let depthCopies = 0;
  const origEncT = rT.device.createCommandEncoder.bind(rT.device);
  rT.device.createCommandEncoder = () => {
    const enc = origEncT();
    const origCopy = enc.copyTextureToTexture.bind(enc);
    enc.copyTextureToTexture = (src, dst, sz) => { if (src.texture === rT._rt.d && dst.texture === rT._rt.od) depthCopies++; return origCopy(src, dst, sz); };
    return enc;
  };
  log.calls.length = 0;
  rT.render(CAMERA, 0, { force: true });
  assert.equal(depthCopies, 0, 'msaa:1 TAA-only path skips redundant rt.d -> rt.od copy');
  assert.ok(log.calls.some((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_taa_composite'), 'fused 2-target MRT fs_taa_composite executed');
  assert.equal(log.calls.some((c) => c.pipeline?.d?.fragment?.entryPoint === 'fs_comp'), false, 'separate fs_comp pass skipped when taaComp fused');

  // 9. Part B #1 (P-01 / P-23): moveRecordFast handles gelatin.mjs { pos, quat: null, rot: [0,0,0], scale: [1,1,1] } and rejects NaN
  const rec = rT._world.records.find('b');
  assert.equal(rT.updateTransform('b', { pos: [1, 2, 3], quat: null, rot: [0, 0, 0], scale: [1, 1, 1] }), true);
  assert.equal(rT.updateTransform('b', { pos: [4.5, -1.25, 2], quat: null, rot: [0, 0, 0], scale: [1, 1, 1] }), true);
  assert.deepEqual(Array.from(rec.pos64), [4.5, -1.25, 2]);
  assert.equal(rT.updateTransform('b', { pos: [NaN, 0, 0], quat: null, rot: [0, 0, 0], scale: [1, 1, 1] }), false, 'NaN rejected cleanly');
  assert.deepEqual(Array.from(rec.pos64), [4.5, -1.25, 2], 'pos64 unchanged after rejected NaN move');
  rT.dispose();
  assert.deepEqual(log.errors, []);
});

test('Round-3 blowouts: lean cold WGSL, direct-swapchain VisBuffer (#102), direct scatter (P-12), fast XeGTAO (P-08) & 10k move fast path (P-23)', async () => {
  const { buildLeanDirectPbrWgsl, buildLeanSkyDirectWgsl, traitBits } = await import('../src/gpu/pbr-include.mjs');
  const { SHADOW_OPAQUE_WGSL, SHADOW_WGSL, PBR_DIRECT_MESH_WGSL, SKY_WGSL } = await import('../src/gpu/shaders-core.mjs');
  const { SSAO_GEN_WGSL, SSAO_BLUR_WGSL } = await import('../src/gpu/post-shaders.mjs');
  const { packCompactScatter } = await import('../src/core/index.mjs');

  // 1. P-16a / P-10 lean pre-stripped WGSL sizes & inline vignette (directTm)
  const coldTraits = traitBits({ SKY: 1, SHADOW: 1 });
  const leanPbr = buildLeanDirectPbrWgsl(coldTraits);
  const leanSky = buildLeanSkyDirectWgsl(coldTraits);
  assert.ok(leanPbr.length < PBR_DIRECT_MESH_WGSL.length * 0.45, `leanPbr (${leanPbr.length}B) << full (${PBR_DIRECT_MESH_WGSL.length}B)`);
  assert.ok(leanSky.length < SKY_WGSL.length * 0.6, `leanSky (${leanSky.length}B) < full (${SKY_WGSL.length}B)`);
  assert.ok(SHADOW_OPAQUE_WGSL.length < SHADOW_WGSL.length * 0.75, `SHADOW_OPAQUE_WGSL (${SHADOW_OPAQUE_WGSL.length}B) < full (${SHADOW_WGSL.length}B)`);
  assert.match(leanPbr, /directTm\(/, 'lean direct PBR applies vignette inline via directTm');
  assert.match(leanSky, /directTm\(/, 'lean direct sky applies vignette inline via directTm');

  // 2. P-08 fast 2x2x3 XeGTAO & 5-tap bilateral blur
  assert.match(SSAO_GEN_WGSL, /for\(var sl=0u;sl<2u;sl\+\+\)/);
  assert.match(SSAO_GEN_WGSL, /for\(var st=1u;st<=3u;st\+\+\)/);
  assert.match(SSAO_BLUR_WGSL, /array<f32,5>/);

  // 3. Direct-Swapchain VisBuffer (#102/#104 contract) with studio vignette:0.12 & requestDepthResolve(true) on msaa:1
  install();
  const rV = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await rV.init(canvas(320, 180), { width: 320, height: 180 });
  const scV = createScene({ preset: 'studio', bloomStrength: 0, shadowStrength: 0, softboxes: [] });
  await rV.setScene(scV);
  let capturedTargets = null;
  let rasterCalls = 0, resolveCalls = 0;
  rV.registerVisBufferProvider({
    id: 'test-vis',
    supportsDirectSwapchain: true,
    resolveDrawsSky: true,
    isActive: () => true,
    prepare(ctx) { capturedTargets = ctx.targets; },
    rasterPass() { rasterCalls++; },
    resolvePass() { resolveCalls++; },
  });
  rV.requestDepthResolve(true);
  assert.equal(Boolean(rV._rt.h), false, 'direct-swapchain VisBuffer allocates zero HDR rt.h even with studio vignette');
  assert.equal(Boolean(rV._rt.oc), false, 'direct-swapchain VisBuffer allocates zero rt.oc');
  assert.equal(Boolean(rV._rt.od), false, 'msaa:1 VisBuffer shares rt.d without separate rt.od');
  log.calls.length = 0;
  rV.render(CAMERA, 0, { force: true });
  assert.equal(rasterCalls, 1);
  assert.equal(resolveCalls, 1);
  assert.equal(capturedTargets.isDirectSwapchain, true);
  assert.equal(capturedTargets.clearDepthFirst, true, 'empty solid pass skipped when lists.main is empty and resolveDrawsSky=true');
  assert.ok(capturedTargets.swapView, 'swapView passed in direct VisBuffer targets');
  assert.equal(capturedTargets.depthView, rV._rt.dv);
  assert.equal(capturedTargets.resolvedDepthView, rV._rt.dv);
  assert.equal(rV.hasValidPrevDepth(), true, 'prev depth valid for next-frame Hi-Z occlusion culling');
  assert.equal(rV.getResolvedDepthView(), rV._rt.dv, 'getResolvedDepthView returns rt.dv on msaa:1');
  assert.equal(log.calls.length, 0, 'no empty solid/sky draw executed when clearDepthFirst=true');

  // Mixed scene (wall in lists.main + VisBuffer) sets clearDepthFirst=false and runs solid pass before VisBuffer
  rV.addObject({ id: 'wall', mesh: geom.bevelBox(10, 5, 0.5), material: { color: '#445' }, transform: { pos: [0, 0, 2] }, castShadow: false });
  await rV.whenTexturesReady();
  log.calls.length = 0;
  rV.render(CAMERA, 0.016, { force: true });
  assert.equal(capturedTargets.clearDepthFirst, false, 'clearDepthFirst=false when lists.main has occluder wall');
  assert.equal(Boolean(rV._rt.h), false, 'mixed direct-swapchain VisBuffer still allocates zero HDR rt.h');
  assert.ok(log.calls.length >= 1, 'solid pass drew wall before VisBuffer');
  rV.dispose();

  // 4. P-12 Direct-Swapchain Scatter (coastal preset has vignette:0.1, bloomStrength:0, windSpeed:8.5)
  install();
  const rS = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 512 });
  await rS.init(canvas(160, 90), { width: 160, height: 90 });
  const scS = createScene({ preset: 'coastal', bloomStrength: 0, cloudCoverage: 0, fogDensity: 0, shadowStrength: 1.0 });
  const gm = scS.addMaterial({ color: '#394', roughness: 0.7, wind: 0.45, doubleSided: true });
  scS.add('ground', geom.bevelBox(10, 0.2, 10), { color: '#666' }, { pos: [0, -0.2, 0] });
  const packed = packCompactScatter([{ pos: [0, 0, 0], scale: 1, yaw: 0, materialIndex: 0 }]);
  scS.addScatter('grass', geom.bevelBox(0.1, 0.5, 0.1), gm, packed, 1, { castShadow: true });
  await rS.setScene(scS);
  await rS.whenTexturesReady();
  assert.equal(Boolean(rS._rt.h), false, 'P-12 direct-swapchain scatter skips HDR rt.h even with vignette:0.1');
  assert.ok(rS._pipes.small.has(rS._pipes._key('pScDDirect', rS._world.traits)), 'pScDDirect compiled on direct scatter boot');
  for (let f = 0; f < 10; f++) rS.render(CAMERA, f / 60, { force: true });
  assert.equal(rS.isSunShadowDirty(), true, 'C1.11: swaying wind scatter keeps sun shadows live while time advances');
  rS.setEnvironment({ shadowAutoUpdate: false });
  rS.render(CAMERA, 11 / 60, { force: true });
  rS.render(CAMERA, 12 / 60, { force: true });
  assert.equal(rS.isSunShadowDirty(), false, 'shadowAutoUpdate:false freezes static sun shadows cleanly even when windSpeed > 0');
  rS.dispose();

  // 5. P-23 single-function GpuScene.move + Float64Array center + in-place shadowBox expansion + updateTransformXYZ / updatePositions
  install();
  const rM = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 256 });
  await rM.init(canvas(160, 90), { width: 160, height: 90 });
  const scM = createScene({ preset: 'studio', bloomStrength: 0 });
  const boxM = geom.bevelBox(0.4, 0.4, 0.4);
  const mM = scM.addMaterial({ color: '#d44' });
  const ids = [];
  for (let i = 0; i < 80; i++) {
    const id = `m_${i}`;
    ids.push(id);
    scM.add(id, boxM, mM, { pos: [i - 40, 0, 0], castShadow: true });
  }
  await rM.setScene(scM);
  await rM.whenTexturesReady();
  rM.render(CAMERA, 0, { force: true });
  const rec0 = rM._world.records.find('m_0');
  assert.ok(rec0.center instanceof Float64Array, 'record center uses Float64Array for zero V8 write barriers');
  assert.equal(rec0._idRS, true, 'identity R/S cached on record');
  rM._world.shadowBox();
  assert.equal(rM._world.boundsDirty, false);
  // Move beyond box edge -> expands box in-place (+0.5m margin) without setting boundsDirty!
  assert.equal(rM.updateTransform('m_0', { pos: [-100, 12, 5], rot: [0, 0, 0], scale: [1, 1, 1] }), true);
  assert.equal(rM._world.boundsDirty, false, 'large scene (>=64) expands shadowBox in-place instead of full O(N) rebuild');
  assert.ok(rM._world.box.lo[0] <= -100, 'shadowBox lo[0] expanded in-place');
  assert.equal(rM.updateTransformXYZ('m_1', 3.5, 4.25, -2.0), true);
  assert.deepEqual(Array.from(rM._world.records.find('m_1').pos64), [3.5, 4.25, -2.0]);
  const xyz = new Float32Array(ids.length * 3);
  for (let i = 0; i < ids.length; i++) { xyz[i * 3] = i; xyz[i * 3 + 1] = 2.5; xyz[i * 3 + 2] = -1; }
  assert.equal(rM.updatePositions(ids, xyz), ids.length);
  assert.deepEqual(Array.from(rM._world.records.find('m_79').pos64), [79, 2.5, -1]);
  // Live setTexture proactively triggers G4_PICTURES pipeline compile
  rM.setTexture('m_0', 'baseColorTexture', { rgba: new Uint8Array(16 * 16 * 4).fill(200), width: 16, height: 16, srgb: true });
  await rM.whenTexturesReady();
  assert.ok((rM._world.traits & traitBits({ PICTURES: 1 })) !== 0);
  assert.ok(rM._pipes.small.has(rM._pipes._key('pODirect', rM._world.traits)), 'live setTexture compiled pODirect with G4_PICTURES=1');
  rM.dispose();
  assert.deepEqual(log.errors, []);
});

test('Round-4 fixes: direct->SSR+TAA compiles HDR pO before resolving, cloudless skyBaked parity, depth16unorm shadows, lean scatter+SSS & WeakMap updatePositions', async () => {
  const { buildLeanDirectPbrWgsl, buildLeanSkyDirectWgsl, LEAN_DIRECT_FORBIDDEN, traitBits } = await import('../src/gpu/pbr-include.mjs');
  const { packCompactScatter } = await import('../src/core/index.mjs');

  // 1. Test 10 SSR + TAA fix: direct-to-swapchain scene switching to SSR+TAA compiles HDR pO/sky BEFORE resolving
  install();
  const rSsr = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, ssr: false, taa: false, shadows: false });
  await rSsr.init(canvas(320, 180), { width: 320, height: 180 });
  const scSsr = createScene({ preset: 'studio', bloomStrength: 0, shadowStrength: 0, softboxes: [] });
  scSsr.add('floor', geom.bevelBox(10, 0.2, 10), { color: '#111', metallic: 0.95, roughness: 0.04 }, { pos: [0, -0.1, 0] });
  scSsr.add('beacon', geom.bevelBox(2, 2, 0.5), { color: '#f11', emissive: [1, 0.05, 0.05], emissiveIntensity: 3 }, { pos: [0, 1, -1.5] });
  await rSsr.setScene(scSsr);
  rSsr.render(CAMERA, 0, { force: true });
  assert.equal(Boolean(rSsr._rt.h), false, 'starts on direct path');
  await rSsr.setSSR(true, 1.0);
  await rSsr.setTAA(true);
  log.calls.length = 0;
  rSsr.render(CAMERA, 0.016, { force: true });
  const eps = log.calls.map((c) => c.pipeline?.d?.fragment?.entryPoint);
  assert.ok(eps.includes('fs_pbr'), `frame 0 after setSSR+setTAA must draw fs_pbr immediately, got ${JSON.stringify(eps)}`);
  assert.ok(eps.includes('fs_ssr'), 'fs_ssr executed on frame 0');
  assert.ok(eps.includes('fs_taa_composite') || (eps.includes('fs_taa') && eps.includes('fs_composite')), 'fused fs_taa_composite (or fs_taa + fs_composite) executed on frame 0');
  rSsr.dispose();

  // 2. meshlet_matches_mesh parity: _skyBaker does NOT force hdriParams.w=0.5 when cloudCoverage === 0
  install();
  const rSky = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: false });
  await rSky.init(canvas(160, 90), { width: 160, height: 90 });
  rSky._skyBaker = { envView: rSky._hdriFallback.envView, irrView: rSky._hdriFallback.irrView, sampler: rSky._hdriFallback.sampler, mipCount: 5, bakeIfNeeded() {}, invalidate() {}, destroy() {} };
  const scCloudless = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, vignette: 0, shadowStrength: 0 });
  scCloudless.add('s', geom.sphere(1), { color: '#ccc', roughness: 0.5 });
  await rSky.setScene(scCloudless);
  rSky.render(CAMERA, 0, { force: true });
  assert.equal(rSky._fF[315], 0, 'cloudCoverage===0 sets hdriParams.w=0 even when _skyBaker exists');
  rSky.setEnvironment({ cloudCoverage: 0.4 });
  rSky.render(CAMERA, 0.016, { force: true });
  assert.equal(rSky._fF[315], 0.5, 'cloudCoverage>0.01 activates skyBaked hdriParams.w=0.5');
  rSky.dispose();

  // 3. P-25 depth16unorm shadows (sun + local + custom shadow pass) & P-12 lean scatter+SSS
  install();
  const rSh = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, shadowSize: 1536 });
  await rSh.init(canvas(160, 90), { width: 160, height: 90 });
  assert.equal(rSh._sunShadow.format, 'depth16unorm', 'sun shadow uses depth16unorm (saves 9 MB on P-25!)');
  assert.equal(rSh._localShadow.format, 'depth16unorm', 'local shadow uses depth16unorm');
  assert.equal(rSh._pipes.described.shO().depthStencil.format, 'depth16unorm');
  const scSc = createScene({ preset: 'coastal', cloudCoverage: 0, fogDensity: 0, bloomStrength: 0, shadowStrength: 0 });
  const gm = scSc.addMaterial({ color: [0.22, 0.44, 0.14], roughness: 0.65, sss: 0.35, wind: 0.45, doubleSided: true });
  scSc.add('terrain', geom.bevelBox(10, 0.2, 10), { color: '#455', roughness: 0.8 }, { pos: [0, -0.2, 0], castShadow: false });
  scSc.addScatter('grass', geom.bevelBox(0.1, 0.5, 0.1), gm, packCompactScatter([{ pos: [0, 0, 0], scale: 1 }]), 1, { castShadow: false });
  await rSh.setScene(scSc);
  await rSh.whenTexturesReady();
  assert.equal((rSh._world.traits & LEAN_DIRECT_FORBIDDEN), 0, 'SSS no longer blocks lean direct shader on P-12');
  assert.ok([...rSh._pipes._leanMods.keys()].some((k) => k.startsWith('pbrSc:')), 'P-12 scatter grass uses lean pre-stripped pbrSc module');
  const leanSkyCode = buildLeanSkyDirectWgsl(traitBits({ SKY: 1 }));
  assert.ok(!leanSkyCode.includes('MaterialGpu') && !leanSkyCode.includes('RenderInstanceGpu') && leanSkyCode.length < 3900, 'lean sky direct stripped of unused mesh structs');
  assert.ok(buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SSS: 1 }), true).includes('vs_pbr_scatter'), 'lean scatter direct emits vs_pbr_scatter');
  rSh.dispose();

  // 4. P-23 WeakMap-cached flat-slab updatePositions + invalidation on scene mutation
  install();
  const rB = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  await rB.init(canvas(160, 90), { width: 160, height: 90 });
  const scB = createScene({ preset: 'studio', bloomStrength: 0 });
  const bMesh = geom.bevelBox(0.4, 0.4, 0.4), bMat = scB.addMaterial({ color: '#d44' });
  const ids = [];
  for (let i = 0; i < 64; i++) { const id = `b_${i}`; ids.push(id); scB.add(id, bMesh, bMat, { pos: [i, 0, 0], castShadow: false }); }
  await rB.setScene(scB);
  rB.render(CAMERA, 0, { force: true });
  const xyz = new Float32Array(ids.length * 3);
  for (let i = 0; i < ids.length; i++) { xyz[i * 3] = i + 1; xyz[i * 3 + 1] = 2.5; xyz[i * 3 + 2] = -3; }
  assert.equal(rB.updatePositions(ids, xyz), 64);
  assert.equal(rB._world._posPlans.get(ids)?.allFast, true, 'WeakMap flat-slab plan cached');
  assert.deepEqual(Array.from(rB._world.records.find('b_63').pos64), [64, 2.5, -3]);
  assert.deepEqual(rB._world.records.find('b_63').obj.transform.pos, [64, 2.5, -3]);
  const vBefore = rB._world._layoutVer;
  rB.removeObject('b_0');
  assert.ok(rB._world._layoutVer > vBefore, 'removeObject invalidates WeakMap batch plan');
  assert.equal(rB.updatePositions(ids, xyz), 63, 'gracefully falls back after id removed');
  rB.dispose();

  // 5. verify:gpu 12A fix: direct-boot 4x MSAA scene + synchronous addRenderPass draws floor (fs_pbr) + custom + fs_sky + fs_composite immediately on frame 0!
  install();
  const r12 = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: true, shadowSize: 512 });
  await r12.init(canvas(320, 180), { width: 320, height: 180 });
  const sc12 = createScene({ preset: 'coastal', bloomStrength: 0, shadowStrength: 1.0 });
  sc12.add('white_floor', geom.bevelBox(14, 0.2, 14), { color: [0.92, 0.92, 0.92], roughness: 0.85 }, { pos: [0, -1.6, 0], castShadow: false });
  await r12.setScene(sc12);
  r12.render(CAMERA, 0, { force: true });
  assert.equal(Boolean(r12._rt.h), false, 'starts on direct path before addRenderPass');
  let customDraws = 0;
  r12.addRenderPass({
    id: 'mock_meshlet',
    wgsl: '@vertex fn vs_main(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f { return vec4f(0.0, 0.0, 0.5, 1.0); } @fragment fn fs_main() -> @location(0) vec4f { return vec4f(1.0); }',
    draw(pass) { pass.draw(3); customDraws++; },
  });
  await r12.whenTexturesReady();
  log.calls.length = 0;
  r12.render(CAMERA, 0.016, { force: true });
  const eps12 = log.calls.map((c) => c.pipeline?.d?.fragment?.entryPoint);
  assert.equal(Boolean(r12._rt.h), true, 'addRenderPass transitioned to HDR');
  assert.ok(eps12.includes('fs_pbr'), `frame 0 after addRenderPass draws white_floor via fs_pbr, got ${JSON.stringify(eps12)}`);
  assert.ok(eps12.includes('fs_sky'), 'frame 0 draws fs_sky');
  assert.ok(eps12.includes('fs_composite'), 'frame 0 draws fs_composite');
  assert.equal(customDraws, 1, 'custom meshlet pass drew on frame 0');
  r12.dispose();

  // 6. verify:gpu Test 5 (#126/#129) guard:
  //    (a) HDR-boot msaa:4 registers post-shaders.mjs in init() so synchronous setScene() + render() never skips frame 0.
  //    (b) If comp is ever absent while msaa:4 has no rt.sm, render() returns false instead of binding 1x swapView + 4x rt.dv.
  install();
  let woke = 0;
  const r5 = new WebGpuCinemaRenderer({ msaa: 4, ssao: true, ssgi: true, shadows: true, shadowSize: 512, onNeedsFrame: () => { woke++; } });
  await r5.init(canvas(320, 180), { width: 320, height: 180 });
  const sc5 = createScene({ preset: 'studio', bloomStrength: 0.1 });
  sc5.add('rock', geom.bevelBox(1, 1, 1), { color: '#999' });
  r5.setScene(sc5); // intentionally NOT awaited (matches verify:gpu Test 5!)
  assert.equal(Boolean(r5._rt.h), true, 'HDR-boot scene allocated rt.h');
  assert.equal(Boolean(r5._rt.sm), false, 'HDR-boot scene skipped unused rt.sm');
  assert.equal(typeof r5._pipes.described.comp, 'function', 'init() registered post-shaders.mjs for eagerHdr');
  assert.equal(r5.render(CAMERA, 0, { force: true }), true, 'synchronous setScene + render draws frame 0 without skipping');
  const savedCompDesc = r5._pipes.described.comp;
  delete r5._pipes.described.comp;
  r5._pipes.ready.delete('comp');
  log.calls.length = 0;
  const drewUnready = r5.render(CAMERA, 0.008, { force: true });
  assert.equal(drewUnready, false, 'skips frame rather than binding 1x swapView with 4x rt.dv');
  assert.equal(log.calls.length, 0, 'encodes zero mismatched-sampleCount passes while comp is loading');
  r5._pipes.described.comp = savedCompDesc;
  await r5.whenTexturesReady();
  assert.equal(r5.render(CAMERA, 0.016, { force: true }), true, 'renders cleanly once comp is described');
  assert.ok(woke > 0, 'onNeedsFrame fired when comp became ready');
  r5.dispose();
  assert.deepEqual(log.errors, []);
});

test('Wave 5 hotfix: packLights shadow lookAt uses pz (not py) for target Z on spot and point lights', () => {
  const projectPoint = (matrices, sliceIdx, x, y, z) => {
    const o = sliceIdx * 16;
    const cx = matrices[o + 0] * x + matrices[o + 4] * y + matrices[o + 8] * z + matrices[o + 12];
    const cy = matrices[o + 1] * x + matrices[o + 5] * y + matrices[o + 9] * z + matrices[o + 13];
    const cz = matrices[o + 2] * x + matrices[o + 6] * y + matrices[o + 10] * z + matrices[o + 14];
    const cw = matrices[o + 3] * x + matrices[o + 7] * y + matrices[o + 11] * z + matrices[o + 15];
    return [cx / cw, cy / cw, cz / cw, cw];
  };

  // Spot light at [0, 5, 0] aiming straight down [0, -1, 0]: ground origin [0, 0, 0] MUST project to NDC (0, 0)!
  const outSpot = new Float32Array(16 * 8);
  const matSpot = new Float32Array(16 * 12);
  const spotSlices = packLights(
    [{ type: 'spot', pos: [0, 5, 0], dir: [0, -1, 0], outerCone: 0.6, range: 20, intensity: 40, castShadow: true }],
    true, outSpot, matSpot,
  );
  assert.equal(spotSlices, 1);
  const [sx, sy, sz, sw] = projectPoint(matSpot, 0, 0, 0, 0);
  assert.ok(sw > 0, `expected positive w, got ${sw}`);
  assert.ok(Math.abs(sx) < 1e-5 && Math.abs(sy) < 1e-5, `spot shadow center drifted from (0,0): (${sx}, ${sy})`);
  assert.ok(sz > 0 && sz < 1, `spot shadow depth out of [0,1]: ${sz}`);

  // Point light at [2, 5, -3]: each cubemap face must center the point 1 unit along that face's direction.
  const outPt = new Float32Array(16 * 8);
  const matPt = new Float32Array(16 * 12);
  const ptSlices = packLights(
    [{ type: 'point', pos: [2, 5, -3], range: 20, intensity: 40, castShadow: true }],
    true, outPt, matPt,
  );
  assert.equal(ptSlices, 6);
  const dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  for (let f = 0; f < 6; f++) {
    const [dx, dy, dz] = dirs[f];
    const [nx, ny, nz, nw] = projectPoint(matPt, f, 2 + dx * 3, 5 + dy * 3, -3 + dz * 3);
    assert.ok(nw > 0, `point face ${f} invalid w=${nw}`);
    assert.ok(Math.abs(nx) < 1e-5 && Math.abs(ny) < 1e-5, `point face ${f} center drifted: (${nx}, ${ny})`);
    assert.ok(nz > 0 && nz < 1, `point face ${f} depth out of [0,1]: ${nz}`);
  }
});
