import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom, defineMaterial } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectClipWgsl } from '../src/gpu/pbr-include.mjs';
import * as terrainGpu from '../src/gpu/terrain-cdlod.mjs';
import { createCdlodTerrain } from '../src/world/terrain-cdlod.mjs';

const NAGA_CANDIDATES = [
  path.resolve(import.meta.dirname, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  path.resolve(import.meta.dirname, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
];
const NAGA_LOADER_PATH = NAGA_CANDIDATES.find((p) => fs.existsSync(p)) ?? null;
let validateWgslSync = null;
if (NAGA_LOADER_PATH) {
  const mod = await import(pathToFileURL(NAGA_LOADER_PATH).href);
  await mod.loadGlslBridge();
  validateWgslSync = mod.validateWgslSync;
}

function makeSolidRgba(r, g, b, a = 255, w = 4, h = 4) {
  const rgba = new Uint8Array(w * h * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = r; rgba[i + 1] = g; rgba[i + 2] = b; rgba[i + 3] = a;
  }
  return { rgba, width: w, height: h };
}

function countStageBindings(pipeline, stageBit) {
  const bgls = pipeline?.d?.layout?.bindGroupLayouts ?? [];
  let sampled = 0, storage = 0, uniform = 0;
  for (const bgl of bgls) {
    for (const e of bgl?.entries ?? []) {
      if (!((e.visibility ?? 0) & stageBit)) continue;
      if (e.texture) sampled++;
      if (e.buffer) {
        const t = e.buffer.type ?? 'uniform';
        if (t === 'uniform') uniform++;
        else if (t === 'storage' || t === 'read-only-storage') storage++;
      }
    }
  }
  return { sampled, storage, uniform };
}

function findTerrainDraw(calls) {
  return calls.find((c) => c.kind === 'drawIndexed' && c.pipeline?.d?.vertex?.entryPoint === 'vs_terrain');
}

function readTerrainUniformF32(draw) {
  const res = draw.groups[1]?.entries?.find((e) => e.binding === 0)?.resource;
  assert.ok(res?.buffer, 'terrain uniform buffer must be bound at @group(1) @binding(0)');
  const off = res.offset ?? 0;
  const slice = res.buffer.mem.slice(off, off + res.buffer.size).buffer;
  return new Float32Array(slice);
}

function readMaterialSlotF32(renderer, slot) {
  const buf = renderer._world.materials.buffer;
  const off = slot * 160;
  const slice = buf.mem.slice(off, off + 160).buffer;
  return new Float32Array(slice);
}

test('default 3-colour biome terrain stays unchanged and obeys strict WebGPU 1.0 slot limits (<= 12 FS textures)', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(320, 180));

  const terrain = createCdlodTerrain(r, {
    worldSize: 1024,
    lodLevels: 4,
    tileResolution: 17,
    heightSource: (x, z) => Math.sin(x * 0.03) * Math.cos(z * 0.03) * 3,
    material: {
      lowColor: [0.22, 0.34, 0.16],
      rockColor: [0.42, 0.40, 0.36],
      snowColor: [0.90, 0.92, 0.95],
      roughness: 0.82,
    },
  });
  await terrain.whenReady();

  const scene = createScene({ preset: 'outdoor' });
  scene.add('box', geom.bevelBox(1, 1, 1, 0.05, 1), { color: '#cc5533' }, { pos: [0, 2, 0] });
  await r.setScene(scene);
  await r.whenReady();

  assert.equal(terrain.getStats().materialMode, 'biome', 'legacy 3-colour biome options must keep biome mode');

  const cam = { pos: [0, 12, 20], target: [0, 0, 0], up: [0, 1, 0] };
  terrain.update(cam.pos);
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(cam, 0, { force: true });

  assert.equal(log.errors.length, 0, `GPU errors: ${log.errors.join('; ')}`);
  const draw = findTerrainDraw(log.calls);
  assert.ok(draw, 'biome terrain must draw');
  const fsEntry = draw.pipeline?.d?.fragment?.entryPoint;
  assert.ok(fsEntry === 'fs_terrain' || fsEntry === 'fs_terrain_direct', `expected legacy biome fragment entry, got ${fsEntry}`);

  const fsSlots = countStageBindings(draw.pipeline, GPUShaderStage.FRAGMENT);
  assert.ok(fsSlots.sampled <= 12, `biome terrain FS sampled textures must be <= 12 (heightAtlas is vertex-only), got ${fsSlots.sampled}`);
  assert.ok(fsSlots.storage <= 8, `biome terrain FS storage buffers must be <= 8, got ${fsSlots.storage}`);
  assert.ok(fsSlots.uniform <= 12, `biome terrain FS uniform buffers must be <= 12, got ${fsSlots.uniform}`);

  terrain.dispose();
  r.dispose();
});

test('ordinary PBR material on streaming CDLOD terrain shades with full scene lighting, survives setScene(), and supports live updateMaterial()', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(320, 180));

  const albedoTex = makeSolidRgba(120, 150, 80, 255);
  const normalTex = makeSolidRgba(128, 128, 255, 255);
  const pbrMat = {
    color: [0.4, 0.5, 0.25],
    roughness: 0.72,
    metallic: 0.15,
    triplanar: 1,
    uvScale: 0.25,
    clearcoat: 0.2,
    baseColorTexture: albedoTex,
    normalTexture: normalTex,
  };

  // Create terrain BEFORE setScene() to verify setScene() re-binds terrain material into the new GpuScene
  const terrain = createCdlodTerrain(r, {
    id: 'pbr-terrain',
    worldSize: 1024,
    lodLevels: 4,
    tileResolution: 17,
    heightSource: (x, z) => 1.5 + Math.sin(x * 0.02) * 0.8 + Math.cos(z * 0.02) * 0.8,
    holeSource: (x, z) => Math.hypot(x - 10, z - 10) < 2,
    material: pbrMat,
  });
  await terrain.whenReady();

  const scene = createScene({ preset: 'outdoor', bloomStrength: 0 });
  scene.addLight({ type: 'point', pos: [5, 6, 5], color: '#ffaa55', intensity: 40, range: 30, castShadow: true });
  scene.addLight({ type: 'spot', pos: [-8, 10, 4], dir: [0, -1, 0], color: '#88ccff', intensity: 60, range: 40 });
  scene.materials = [{ id: 'ground_slate', color: [0.3, 0.32, 0.36], roughness: 0.65, metallic: 0.2 }];
  scene.add('post', geom.bevelBox(0.5, 2, 0.5, 0.02, 1), { color: '#dd6644' }, { pos: [0, 2, 0] });
  await r.setScene(scene);
  await r.whenReady();

  assert.equal(terrain.getStats().materialMode, 'pbr');

  // 1. Direct-to-swapchain path
  const cam = { pos: [0, 10, 18], target: [0, 1, 0], up: [0, 1, 0] };
  terrain.update(cam.pos);
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(cam, 0, { force: true });

  assert.equal(log.errors.length, 0, `Direct path GPU errors: ${log.errors.join('; ')}`);
  const directDraw = findTerrainDraw(log.calls);
  assert.ok(directDraw, 'PBR terrain must draw in direct path');
  assert.equal(directDraw.pipeline.d.fragment.entryPoint, 'fs_pbr_direct');
  assert.ok(directDraw.pipeline.d.fragment.module.code.includes('shadePbrSurfaceEx'), 'PBR terrain must use full scene lighting shadePbrSurfaceEx');

  const fsSlots = countStageBindings(directDraw.pipeline, GPUShaderStage.FRAGMENT);
  assert.equal(fsSlots.sampled, 12, `PBR terrain FS sampled textures must match ordinary meshes (12/16), got ${fsSlots.sampled}`);
  assert.equal(fsSlots.storage, 5, `PBR terrain FS storage buffers must match ordinary meshes (5/8), got ${fsSlots.storage}`);
  assert.equal(fsSlots.uniform, 3, `PBR terrain FS uniform buffers must match ordinary meshes (3/12), got ${fsSlots.uniform}`);

  const uniF32 = readTerrainUniformF32(directDraw);
  const matSlot = Math.round(uniF32[19]);
  assert.ok(matSlot >= 0, `expected valid registered materialId slot, got ${matSlot}`);
  const matGpu = readMaterialSlotF32(r, matSlot);
  assert.ok(Math.abs(matGpu[0] - 0.4) < 1e-3 && Math.abs(matGpu[1] - 0.5) < 1e-3 && Math.abs(matGpu[2] - 0.25) < 1e-3, 'packed material color must match PBR terrain material');
  assert.ok(Math.abs(matGpu[3] - 0.72) < 1e-3, `packed roughness must be 0.72, got ${matGpu[3]}`);
  assert.ok(Math.abs(matGpu[4] - 0.15) < 1e-3, `packed metallic must be 0.15, got ${matGpu[4]}`);
  assert.ok(matGpu[12] >= 0, `expected uploaded texture layer >= 0, got ${matGpu[12]}`);
  assert.ok(Math.abs(matGpu[14] - 1.0) < 1e-3, `expected triplanar weight 1.0, got ${matGpu[14]}`);

  // 2. Live updateMaterial() updates GPU materials[] slot in place
  assert.equal(terrain.updateMaterial({ color: [0.8, 0.3, 0.2], roughness: 0.35 }), true);
  r.render(cam, 0.016, { force: true });
  const matGpuAfter = readMaterialSlotF32(r, matSlot);
  assert.ok(Math.abs(matGpuAfter[0] - 0.8) < 1e-3 && Math.abs(matGpuAfter[3] - 0.35) < 1e-3, 'live updateMaterial must repack terrain material slot');

  // 3. HDR + 4x MSAA path
  r.setEnvironment({ bloomStrength: 0.2 });
  r.setMsaaCount(4);
  await r.setTAA(false);
  await r.whenReady();
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(cam, 0.032, { force: true });
  assert.equal(log.errors.length, 0, `HDR MSAA GPU errors: ${log.errors.join('; ')}`);
  const hdrDraw = findTerrainDraw(log.calls);
  assert.ok(hdrDraw, 'PBR terrain must draw after MSAA rebuild');
  assert.equal(hdrDraw.pipeline.d.fragment.entryPoint, 'fs_pbr', 'HDR path must use fs_pbr');

  // 4. Late DDGI activation injects ddgiSampleTwoCascades cleanly into terrain shader
  await r.setGI('ddgi');
  await r.whenReady();
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(cam, 0.04, { force: true });
  assert.equal(log.errors.length, 0, `DDGI GPU errors: ${log.errors.join('; ')}`);
  const ddgiDraw = findTerrainDraw(log.calls);
  assert.ok(ddgiDraw?.pipeline?.d?.fragment?.module?.code?.includes('ddgiSampleTwoCascades'), 'late setGI("ddgi") must rebuild terrain shader with DDGI sampling');

  // 5. Scene material ID string reference ('ground_slate') resolves to declared scene material slot
  terrain.setMaterial('ground_slate');
  await r.whenReady();
  assert.equal(terrain.getStats().materialMode, 'pbr');
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(cam, 0.048, { force: true });
  assert.equal(log.errors.length, 0, `scene material id GPU errors: ${log.errors.join('; ')}`);
  const refDraw = findTerrainDraw(log.calls);
  assert.ok(refDraw, 'terrain wearing scene material ID must draw');
  const refSlot = Math.round(readTerrainUniformF32(refDraw)[19]);
  const refMatGpu = readMaterialSlotF32(r, refSlot);
  assert.ok(Math.abs(refMatGpu[0] - 0.3) < 1e-3 && Math.abs(refMatGpu[3] - 0.65) < 1e-3 && Math.abs(refMatGpu[4] - 0.2) < 1e-3, 'terrain must read declared scene material slot');

  terrain.dispose();
  r.dispose();
});

test('defineMaterial() on streaming CDLOD terrain supports full lighting, RTE world coords past 256 m, live setUniform(), external textures, light cookies (@group(3)), and live setMaterial()', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(320, 180));

  const fieldMat = defineMaterial('alpine-field', ({ pos, uv, uniform, mix, smoothstep, fbm, vec3, sampleTexture }) => {
    const wet = uniform('wetness', 0.25);
    const n = fbm(pos.mul(0.05), 3);
    const snow = smoothstep(2.0, 6.0, pos.y);
    const splat = sampleTexture(uv.mul(0.05), { texture: 'splat' });
    return {
      color: mix(vec3(0.25, 0.35, 0.18).mul(splat.xyz), vec3(0.88, 0.9, 0.95), snow),
      roughness: mix(0.85, 0.18, wet),
      metallic: 0.0,
      height: n.mul(0.2),
    };
  }, {
    textures: { splat: { dimension: '2d' } },
  });

  const cookieImg = makeSolidRgba(255, 200, 120, 255, 8, 8);
  const scene = createScene({ preset: 'outdoor' });
  scene.addLight({
    type: 'spot',
    pos: [320, 14, 0],
    dir: [0, -1, 0],
    color: '#ffeecc',
    intensity: 120,
    range: 60,
    cookie: cookieImg,
  });
  scene.add('marker', geom.bevelBox(0.5, 2, 0.5, 0.02, 1), { color: '#ffffff' }, { pos: [320, 2, 0] });
  await r.setScene(scene);

  const terrain = createCdlodTerrain(r, {
    id: 'field-terrain',
    worldSize: 2048,
    lodLevels: 5,
    tileResolution: 17,
    heightSource: (x, z) => 2.0 + Math.sin(x * 0.02) + Math.cos(z * 0.02),
    material: fieldMat,
  });
  await terrain.whenReady();
  await r.whenReady();

  assert.equal(terrain.getStats().materialMode, 'field');

  // Move camera past 256 m RTE threshold so FloatingOrigin64 shifts
  const farCam = { pos: [320, 12, 18], target: [320, 2, 0], up: [0, 1, 0] };
  terrain.update(farCam.pos);
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(farCam, 0, { force: true });
  await r.whenReady();
  // Second frame ensures trimmed/injected LIGHT_EXT (@group(3)) pipeline is active
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(farCam, 0.016, { force: true });

  assert.equal(log.errors.length, 0, `defineMaterial + cookie GPU errors: ${log.errors.join('; ')}`);
  assert.equal(r._rteActive, true, 'RTE must be active at x = 320');

  const draw = findTerrainDraw(log.calls);
  assert.ok(draw, 'defineMaterial terrain must draw at x = 320');
  const code = draw.pipeline.d.fragment.module.code;
  assert.ok(code.includes('evalCfCore') && code.includes('shadePbrSurfaceEx'), 'defineMaterial terrain must use evalCfCore + shadePbrSurfaceEx');
  assert.ok(code.includes('i.worldPos+u_frame.rteOrigin.xyz'), 'defineMaterial terrain must pass RTE-corrected world pos');
  assert.ok(code.includes('u_frame.camPosTime.xyz+u_frame.rteOrigin.xyz'), 'defineMaterial terrain must pass RTE-corrected cameraPos');
  assert.ok(draw.groups[2], 'defineMaterial terrain must bind @group(2) for uniforms + external texture');
  assert.ok(draw.groups[3], 'defineMaterial terrain with light cookies must bind @group(3) lightExt');

  // Strict WebGPU 1.0 baseline check (12 main + 0 terrain + 1 splat + 1 cookie = 14 <= 16 textures; 5 + 2 = 7 <= 8 storage; 3 + 1 = 4 <= 12 uniform)
  const fsSlots = countStageBindings(draw.pipeline, GPUShaderStage.FRAGMENT);
  assert.ok(fsSlots.sampled <= 16, `FS sampled textures ${fsSlots.sampled} exceeded 16`);
  assert.ok(fsSlots.storage <= 8, `FS storage buffers ${fsSlots.storage} exceeded 8`);
  assert.ok(fsSlots.uniform <= 12, `FS uniform buffers ${fsSlots.uniform} exceeded 12`);

  // Verify initial uniform value and live setUniform() update in @group(2) @binding(0)
  const g2UniRes = draw.groups[2].entries.find((e) => e.binding === 0)?.resource;
  assert.ok(g2UniRes?.buffer, '@group(2) @binding(0) uniform buffer must exist');
  const readWet = () => new Float32Array(g2UniRes.buffer.mem.slice(0, 16).buffer)[0];
  assert.ok(Math.abs(readWet() - 0.25) < 1e-5, `initial wetness uniform must be 0.25, got ${readWet()}`);

  assert.equal(terrain.setUniform('wetness', 0.85), true);
  assert.ok(Math.abs(readWet() - 0.85) < 1e-5, `updated wetness uniform must be 0.85, got ${readWet()}`);

  // Live setMaterial(): switch field -> ordinary PBR -> legacy biome cleanly
  terrain.setMaterial({ color: '#886644', roughness: 0.6 });
  await r.whenReady();
  assert.equal(terrain.getStats().materialMode, 'pbr');
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(farCam, 0.032, { force: true });
  assert.equal(log.errors.length, 0, `setMaterial(pbr) GPU errors: ${log.errors.join('; ')}`);
  assert.ok(findTerrainDraw(log.calls), 'terrain must draw after switching field -> pbr');

  terrain.setMaterial({ lowColor: [0.2, 0.3, 0.15] });
  assert.equal(terrain.getStats().materialMode, 'biome');
  log.calls.length = 0;
  log.errors.length = 0;
  r.render(farCam, 0.048, { force: true });
  assert.equal(log.errors.length, 0, `setMaterial(biome) GPU errors: ${log.errors.join('; ')}`);
  assert.ok(findTerrainDraw(log.calls), 'terrain must draw after switching pbr -> biome');

  terrain.dispose();
  r.dispose();
});

test('WebGL 2 / Software fallback mesh preserves ordinary PBR and defineMaterial() materials, world metric UVs, and setUniform()', () => {
  const added = [];
  const updates = [];
  const uniforms = [];
  const removed = [];
  const fakeViewer = {
    backend: 'webgl2',
    add(desc) { added.push(desc); return true; },
    remove(id) { removed.push(id); return true; },
    setMesh() { return true; },
    updateTransform() { return true; },
    updateMaterial(id, patch) { updates.push({ id, patch }); return true; },
    setUniform(id, name, val) { uniforms.push({ id, name, val }); return true; },
  };

  const pbrMat = { color: '#775533', roughness: 0.45, uvScale: 0.2 };
  const t1 = createCdlodTerrain(fakeViewer, {
    id: 'fb-pbr',
    worldSize: 512,
    fallbackSide: 9,
    fallbackSpan: 64,
    heightSource: (x, z) => Math.sin(x * 0.05) + Math.cos(z * 0.05),
    material: pbrMat,
  });
  t1.update([16, 10, -16]);
  assert.equal(added.length, 1);
  assert.strictEqual(added[0].material, pbrMat, 'fallback mesh must preserve ordinary PBR material instead of downgrading to flat lowColor');
  // Metric world UVs must align with world position (cx + lx, cz + lz)
  const m0 = added[0].mesh;
  const cx = added[0].transform.pos[0], cz = added[0].transform.pos[2];
  assert.ok(Math.abs(m0.uvs[0] - (cx + m0.positions[0])) < 1e-3, 'fallback mesh UVs must align with world X meters');
  assert.ok(Math.abs(m0.uvs[1] - (cz + m0.positions[2])) < 1e-3, 'fallback mesh UVs must align with world Z meters');

  t1.updateMaterial({ roughness: 0.25 });
  assert.equal(updates.length, 1);
  assert.equal(updates[0].patch.roughness, 0.25);

  const fieldMat = defineMaterial('fb-field', ({ pos, uniform, vec3 }) => ({
    color: vec3(0.3, 0.5, 0.2).mul(uniform('gain', 1.0)),
    roughness: 0.6,
  }));
  t1.setMaterial(fieldMat);
  assert.equal(removed.includes('fb-pbr'), true, 'setMaterial on fallback must swap material cleanly');
  assert.strictEqual(added[added.length - 1].material, fieldMat, 'fallback mesh must accept defineMaterial() MaterialDesc');
  assert.equal(t1.setUniform('gain', 0.5), true);
  assert.deepEqual(uniforms[0], { id: 'fb-pbr', name: 'gain', val: 0.5 });

  t1.dispose();
});

test('Live Rust Naga 31.0.1 validates biome, ordinary PBR, and defineMaterial() CDLOD terrain WGSL (including LIGHT_EXT and CLIP injections)', (t) => {
  if (typeof validateWgslSync !== 'function') {
    t.skip('Sibling gelatin-three-bridge Naga 31.0.1 WASM validator not present');
    return;
  }

  const fieldSimple = defineMaterial('naga-simple', ({ pos, normal, uniform, mix, smoothstep, fbm, vec3 }) => ({
    color: mix(vec3(0.2, 0.35, 0.15), vec3(0.85, 0.85, 0.9), smoothstep(0.0, 20.0, pos.y)),
    roughness: uniform('rough', 0.7),
    metallic: 0.0,
    height: fbm(pos.mul(0.1), 3).mul(0.15),
  }));

  const fieldRich = defineMaterial('naga-rich', ({ localPos, uv1, uniform, sampleTexture, vec3 }) => {
    const s = sampleTexture(uv1, { texture: 'maskTex' });
    return {
      color: vec3(0.3, 0.4, 0.2).mul(s.xyz).add(localPos.mul(0.0001)),
      roughness: uniform('rough', 0.5),
      metallic: 0.1,
      normal: vec3(0.0, 0.0, 1.0),
      sheenColor: vec3(0.2, 0.25, 0.15),
      sheenRoughness: 0.6,
      sss: 0.1,
      clearcoat: 0.2,
      clearcoatRoughness: 0.15,
    };
  }, {
    textures: { maskTex: { dimension: '2d' } },
  });

  const fieldDisplaced = defineMaterial('naga-displaced', ({ pos, time, sin, vec3 }) => ({
    positionOffset: vec3(0, sin(pos.x.mul(0.2).add(time)).mul(0.05), 0),
    color: vec3(0.35, 0.42, 0.22),
    roughness: 0.78,
  }));

  const fieldWgslSimple = terrainGpu.buildCdlodTerrainFieldWgsl?.(fieldSimple.fieldGraph);
  const fieldWgslRich = terrainGpu.buildCdlodTerrainFieldWgsl?.(fieldRich.fieldGraph);
  const fieldWgslDisp = terrainGpu.buildCdlodTerrainFieldWgsl?.(fieldDisplaced.fieldGraph);
  assert.equal(typeof terrainGpu.CDLOD_TERRAIN_PBR_WGSL, 'string', 'CDLOD_TERRAIN_PBR_WGSL must be exported');
  assert.equal(typeof fieldWgslSimple, 'string', 'buildCdlodTerrainFieldWgsl must return WGSL');
  assert.equal(typeof fieldWgslRich, 'string', 'buildCdlodTerrainFieldWgsl must return WGSL for rich defineMaterial');
  assert.equal(typeof fieldWgslDisp, 'string', 'buildCdlodTerrainFieldWgsl must return WGSL for vertex-displaced defineMaterial');

  const shaders = [
    ['CDLOD_TERRAIN_WGSL', terrainGpu.CDLOD_TERRAIN_WGSL],
    ['CDLOD_TERRAIN_SHADOW_WGSL', terrainGpu.CDLOD_TERRAIN_SHADOW_WGSL],
    ['CDLOD_TERRAIN_PBR_WGSL', terrainGpu.CDLOD_TERRAIN_PBR_WGSL],
    ['CDLOD_TERRAIN_PBR_WGSL + LIGHT_EXT + CLIP', injectClipWgsl(injectLightExtWgsl(terrainGpu.CDLOD_TERRAIN_PBR_WGSL))],
    ['CDLOD_TERRAIN_FIELD (simple)', fieldWgslSimple],
    ['CDLOD_TERRAIN_FIELD (rich + extTex + sheen + sss)', fieldWgslRich],
    ['CDLOD_TERRAIN_FIELD (rich + LIGHT_EXT + CLIP)', injectClipWgsl(injectLightExtWgsl(fieldWgslRich))],
    ['CDLOD_TERRAIN_FIELD (vertex-displaced)', fieldWgslDisp],
  ];

  for (const [name, wgsl] of shaders) {
    const res = validateWgslSync(wgsl);
    assert.equal(res.ok, true, `${name} failed Naga 31.0.1 validation:\n${res.error ?? JSON.stringify(res)}`);
  }
});
