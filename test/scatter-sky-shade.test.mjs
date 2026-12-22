import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  createScene, geom, defineMaterial, packCompactScatterFlat, renderSoftware,
} from '../src/index.mjs';
import * as bakeMod from '../src/bake/index.mjs';
import * as bakePub from '../src/bake/public.mjs';
import { bakeSceneSnapshot, loadSceneSnapshot, G4PACK_VERSION } from '../src/bake/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { KEY_SPAN, injectContactShadowWgsl, resolveOptionalTextureSlots } from '../src/gpu/pipelines.mjs';
import {
  AREA_LIGHTS_BIT, MULTI_CASCADE_BIT, injectClipWgsl, injectDdgiWgsl, buildLeanDirectPbrWgsl, traitBits,
} from '../src/gpu/pbr-include.mjs';
import {
  PBR_SCATTER_WGSL, PBR_SCATTER_DIRECT_WGSL, LEAF_SCATTER_WGSL, buildCustomFieldPbrWgsl,
} from '../src/gpu/extra-shaders.mjs';
import { injectLightmapWgsl } from '../src/gpu/renderer-ops.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';
import { injectSurfaceDecalsWgsl, injectAreaLightWgsl } from '../src/gpu/ltc-decals.mjs';
import { injectGbufWgsl } from '../src/gpu/post-shaders.mjs';
import { DDGI_SAMPLE_INCLUDE_WGSL } from '../src/gpu/ddgi-cascade.mjs';
import { FallbackRenderer } from '../src/viewer/fallback.mjs';
import { install, canvas, devices, log, memory } from './helpers/fake-gpu.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const NAGA_LOADER = [
  resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
].find((p) => existsSync(p));

function makeRoofFieldScene(envOverrides = {}) {
  const scene = createScene({
    preset: 'outdoor',
    sunIntensity: 0,
    ambientIntensity: 1.5,
    fogDensity: 0,
    bloomStrength: 0,
    ...envOverrides,
  });
  const groundMesh = geom.plane(20, 20);
  scene.add('ground', groundMesh, { color: '#4c6638', roughness: 0.9 }, { pos: [0, 0, 0] });

  // Broad opaque overhang covering x in [-8, -0.5], z in [-5, 5], y in [2.3, 2.7]
  const roofMesh = geom.bevelBox(7.5, 0.4, 10, 0.02);
  scene.add('roof', roofMesh, { color: '#555555', roughness: 0.8 }, { pos: [-4.25, 2.5, 0] });

  // Transparent glass skylight over open side — must NOT occlude sky visibility
  const glassMesh = geom.bevelBox(4, 0.1, 4, 0.01);
  scene.add('skylight', glassMesh, {
    color: '#ffffff', roughness: 0.05, transmission: 0.95, layer: 'glass',
  }, { pos: [4, 2.5, 0], castShadow: false });

  // Scatter layer A (receives sky map by default): one tuft under roof, one tuft in open sky
  const tuftMesh = geom.sphere(0.45, 16, 12);
  const recA = packCompactScatterFlat({
    positions: new Float32Array([
      -3.5, 0.45, 0,
       3.5, 0.45, 0,
    ]),
    scales: new Float32Array([1, 1]),
  });
  scene.addScatter('tufts_shaded', tuftMesh, { color: '#d8e4d0', roughness: 0.85 }, recA, 2);

  // Scatter layer B (opts out via receiveSkyMap: false): one tuft under roof, one in open sky
  const recB = packCompactScatterFlat({
    positions: new Float32Array([
      -3.5, 0.45, 2.2,
       3.5, 0.45, 2.2,
    ]),
    scales: new Float32Array([1, 1]),
  });
  scene.addScatter('tufts_unshaded', tuftMesh, { color: '#d8e4d0', roughness: 0.85 }, recB, 2, {
    receiveSkyMap: false,
  });

  return scene;
}

function avgRegionLuma(rgba, width, height, pickIds, targetIdSet, xMinFrac, xMaxFrac) {
  let sum = 0;
  let count = 0;
  const x0 = Math.floor(width * xMinFrac);
  const x1 = Math.ceil(width * xMaxFrac);
  for (let y = 0; y < height; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = y * width + x;
      if (targetIdSet && !targetIdSet.has(pickIds[idx])) continue;
      const o = idx * 4;
      const l = 0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
      sum += l;
      count++;
    }
  }
  return { mean: count > 0 ? sum / count : 0, count };
}

test('4.7 API surface & cold-boot budget: bakeScatterSkyMap, sampleScatterSkyMap, renderer hooks, and receiveSkyMap option', () => {
  assert.equal(typeof bakeMod.bakeScatterSkyMap, 'function', 'bake/index.mjs must export bakeScatterSkyMap');
  assert.equal(typeof bakePub.bakeScatterSkyMap, 'function', 'bake/public.mjs must export bakeScatterSkyMap');
  assert.equal(typeof bakeMod.sampleScatterSkyMap, 'function', 'bake/index.mjs must export sampleScatterSkyMap');
  assert.equal(typeof bakePub.sampleScatterSkyMap, 'function', 'bake/public.mjs must export sampleScatterSkyMap');
  assert.equal(typeof WebGpuCinemaRenderer.prototype.bakeScatterSkyMap, 'function', 'WebGpuCinemaRenderer must expose bakeScatterSkyMap');
  assert.equal(typeof WebGpuCinemaRenderer.prototype.setScatterSkyMap, 'function', 'WebGpuCinemaRenderer must expose setScatterSkyMap');
  assert.equal(typeof WebGpuCinemaRenderer.prototype.getScatterSkyMap, 'function', 'WebGpuCinemaRenderer must expose getScatterSkyMap');
  assert.equal(typeof FallbackRenderer.prototype.bakeScatterSkyMap, 'function', 'FallbackRenderer must expose bakeScatterSkyMap');
  assert.equal(typeof FallbackRenderer.prototype.setScatterSkyMap, 'function', 'FallbackRenderer must expose setScatterSkyMap');
  assert.equal(typeof FallbackRenderer.prototype.getScatterSkyMap, 'function', 'FallbackRenderer must expose getScatterSkyMap');

  const scene = makeRoofFieldScene();
  assert.equal(scene.scatterLayers[0].receiveSkyMap ?? true, true, 'scatter defaults to receiving sky map');
  assert.equal(scene.scatterLayers[1].receiveSkyMap, false, 'scene.addScatter must preserve receiveSkyMap: false');

  const leanDirect = buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 }), false, { simpleMat: true, agxOnly: true });
  assert.ok(leanDirect.length <= 9000, `Cold-boot direct shader must stay <= 9000 chars, got ${leanDirect.length}`);
});

test('4.7 CPU top-down baker: darkens under solid roof, keeps open field bright, excludes scatter & glass, deterministic, supports progress & AbortSignal', async () => {
  const scene = makeRoofFieldScene();
  const seenProgress = [];
  const map = await bakeMod.bakeScatterSkyMap(scene, {
    resolution: 64,
    samples: 32,
    seed: 42,
    progress: (p) => seenProgress.push(p),
  });

  assert.equal(map.width, 64);
  assert.equal(map.height, 64);
  assert.ok(Array.isArray(map.bounds) && map.bounds.length === 4, 'bounds must be [minX, minZ, maxX, maxZ]');
  assert.ok(map.data instanceof Uint8Array && map.data.length === 64 * 64, 'data must be width*height Uint8Array');
  assert.equal(map.strength, 1);
  assert.ok(seenProgress.length >= 2 && seenProgress[seenProgress.length - 1] === 1, 'progress callback must advance to 1');
  for (let i = 1; i < seenProgress.length; i++) {
    assert.ok(seenProgress[i] >= seenProgress[i - 1], 'progress must be monotonic');
  }

  const visRoof = bakeMod.sampleScatterSkyMap(map, -4.0, 0.0);
  const visOpen = bakeMod.sampleScatterSkyMap(map, 4.0, 0.0);
  assert.ok(visRoof < 0.35, `Under solid roof sky visibility must be dark (< 0.35), got ${visRoof.toFixed(3)}`);
  assert.ok(visOpen > 0.90, `Open field (even under transparent glass) must stay bright (> 0.90), got ${visOpen.toFixed(3)}`);

  // Deterministic seed produces byte-identical output
  const mapRepeat = await bakeMod.bakeScatterSkyMap(scene, { resolution: 64, samples: 32, seed: 42 });
  assert.deepEqual(mapRepeat.data, map.data, 'same seed must yield identical sky visibility map');

  // Adding dense scatter (both ground-level and elevated receiveSkyMap:false canopy) must NOT occlude sky map
  const giantMesh = geom.bevelBox(6, 4, 6, 0.02);
  const giantRecs = packCompactScatterFlat({ positions: new Float32Array([4, 2, 0]), scales: new Float32Array([1]) });
  scene.addScatter('huge_canopy_scatter', giantMesh, { color: '#2a4a1e', roughness: 0.8 }, giantRecs, 1, { receiveSkyMap: false });
  const bushRecs = packCompactScatterFlat({ positions: new Float32Array([4, 0.45, 0]), scales: new Float32Array([1]) });
  scene.addScatter('huge_bush_scatter', giantMesh, { color: '#2a4a1e', roughness: 0.8 }, bushRecs, 1);
  const mapWithScatter = await bakeMod.bakeScatterSkyMap(scene, {
    resolution: 64, samples: 32, seed: 42, bounds: map.bounds,
  });
  assert.deepEqual(mapWithScatter.data, map.data, 'scatterLayers must be excluded from sky-map occluders');

  // Strength scaling
  const halfVis = bakeMod.sampleScatterSkyMap({ ...map, strength: 0.5 }, -4.0, 0.0);
  assert.ok(Math.abs(halfVis - (1 - 0.5 * (1 - visRoof))) < 0.02, 'strength must mix toward 1.0');

  // Custom groundHeight callback & AbortSignal cancellation
  const mapCustomGround = await bakeMod.bakeScatterSkyMap(scene, {
    resolution: 16, samples: 16, seed: 1, bounds: [-6, -6, 6, 6], groundHeight: () => 0.0,
  });
  assert.ok(bakeMod.sampleScatterSkyMap(mapCustomGround, -4, 0) < 0.35);

  const ac = new AbortController();
  ac.abort();
  await assert.rejects(
    () => bakeMod.bakeScatterSkyMap(scene, { resolution: 32, samples: 16, signal: ac.signal }),
    (err) => err?.name === 'AbortError',
    'pre-aborted AbortSignal must reject with AbortError',
  );
});

test('4.7 regression: castShadow:false ground plane under raised canopy roof shades ground scatter instead of snapping onto roof top', async () => {
  const scene = createScene({ preset: 'outdoor', sunIntensity: 0, ambientIntensity: 1.6 });
  scene.add('ground', geom.plane(20, 20, 1, 1), { color: '#45543e', roughness: 0.95 }, { pos: [0, 0, 0], isGround: true, castShadow: false });
  // Raised opaque canopy roof covering x in [-5.6, -0.2], z in [-3, 3] at y = 2.45..2.57
  scene.add('canopy_roof', geom.bevelBox(5.4, 0.12, 6.0, 0.01), { color: '#555555', roughness: 0.9 }, { pos: [-2.9, 2.51, 0], castShadow: true });

  const tuftMesh = geom.bevelBox(0.3, 0.4, 0.3, 0.01);
  const grassMat = scene.addMaterial({ id: 'reg_grass', color: '#4c7a34', roughness: 0.85 });
  const grassRecs = packCompactScatterFlat({
    positions: new Float32Array([-4.5, 0, 0, -2.5, 0, 0, -1.0, 0, 0, 1.5, 0, 0, 2.5, 0, 0, 4.0, 0, 0]),
    scales: new Float32Array([1, 1, 1, 1, 1, 1]),
    materialId: grassMat,
  });
  scene.addScatter('grass_ground', tuftMesh, grassMat, grassRecs, 6, { castShadow: false });

  // Also include a receiveSkyMap:false elevated layer above the canopy to confirm it never pulls refY up
  const upperRecs = packCompactScatterFlat({
    positions: new Float32Array([-2.5, 3.2, 0, 2.5, 3.2, 0]),
    scales: new Float32Array([1, 1]),
    materialId: grassMat,
  });
  scene.addScatter('canopy_crowns', tuftMesh, grassMat, upperRecs, 2, { castShadow: false, receiveSkyMap: false });

  const map = await bakeMod.bakeScatterSkyMap(scene, { resolution: 64, samples: 32, seed: 17 });
  const underRoof = bakeMod.sampleScatterSkyMap(map, -2.5, 0);
  const openSky = bakeMod.sampleScatterSkyMap(map, 2.5, 0);
  assert.ok(underRoof < 0.45, `Under canopy with castShadow:false ground must be shaded (< 0.45), got ${underRoof.toFixed(3)}`);
  assert.ok(openSky > 0.90, `Open grass outside canopy must remain bright (> 0.90), got ${openSky.toFixed(3)}`);
});

test('4.7 regression: open sloped hillside (isGround true & false) stays bright across full slope, and sloped castShadow:false hillside under raised roof shades cleanly', async () => {
  const slopeY = (x) => ((x + 10) / 20) * 4.0; // y = 0 at x = -10 rising to y = 4 at x = +10
  const makeSlopeMesh = () => {
    const m = geom.plane(20, 20, 20, 20);
    for (let i = 0; i < m.positions.length; i += 3) m.positions[i + 1] = slopeY(m.positions[i]);
    return m;
  };
  const tuftMesh = geom.bevelBox(0.25, 0.35, 0.25, 0.01);
  const buildSparseGrass = (matId) => {
    const count = 60;
    const positions = new Float32Array(count * 3);
    const scales = new Float32Array(count).fill(1);
    for (let i = 0; i < count; i++) {
      const gx = -9.5 + (i % 12) * (19 / 11);
      const gz = -8.0 + Math.floor(i / 12) * 4.0;
      positions[i * 3] = gx;
      positions[i * 3 + 1] = slopeY(gx);
      positions[i * 3 + 2] = gz;
    }
    return packCompactScatterFlat({ positions, scales, materialId: matId });
  };

  for (const isGround of [true, false]) {
    const scene = createScene({ preset: 'outdoor', sunIntensity: 0, ambientIntensity: 1.6 });
    scene.add('hill', makeSlopeMesh(), { color: '#4c6140', roughness: 0.95 }, { pos: [0, 0, 0], isGround, castShadow: true });
    const gMat = scene.addMaterial({ id: 'hill_grass', color: '#4c7a34', roughness: 0.85 });
    scene.addScatter('grass', tuftMesh, gMat, buildSparseGrass(gMat), 60, { castShadow: false });
    const map = await bakeMod.bakeScatterSkyMap(scene, { resolution: 64, samples: 32, seed: 23 });
    for (const x of [-8, 0, 4, 8]) {
      const vis = bakeMod.sampleScatterSkyMap(map, x, 0.3);
      assert.ok(vis > 0.90, `Open hillside (isGround=${isGround}) at x=${x} must stay bright (> 0.90), got ${vis.toFixed(3)}`);
    }
  }

  // Sloped castShadow:false hillside with a raised canopy roof above upper slope x in [2, 8]
  const roofHill = createScene({ preset: 'outdoor', sunIntensity: 0, ambientIntensity: 1.6 });
  roofHill.add('hill', makeSlopeMesh(), { color: '#4c6140', roughness: 0.95 }, { pos: [0, 0, 0], isGround: true, castShadow: false });
  roofHill.add('hill_canopy', geom.bevelBox(6.0, 0.15, 6.0, 0.01), { color: '#555555', roughness: 0.9 }, { pos: [5.0, slopeY(5.0) + 2.2, 0], castShadow: true });
  const gMat = roofHill.addMaterial({ id: 'hill_grass2', color: '#4c7a34', roughness: 0.85 });
  roofHill.addScatter('grass', tuftMesh, gMat, buildSparseGrass(gMat), 60, { castShadow: false });
  const roofMap = await bakeMod.bakeScatterSkyMap(roofHill, { resolution: 64, samples: 32, seed: 23 });
  const underHillRoof = bakeMod.sampleScatterSkyMap(roofMap, 5.0, 0.0);
  const openHill = bakeMod.sampleScatterSkyMap(roofMap, -5.0, 0.0);
  assert.ok(underHillRoof < 0.45, `Sloped castShadow:false hillside under canopy must be shaded (< 0.45), got ${underHillRoof.toFixed(3)}`);
  assert.ok(openHill > 0.90, `Sloped castShadow:false hillside open area must stay bright (> 0.90), got ${openHill.toFixed(3)}`);
});

test('4.7 Software parity: shaded scatter tufts under roof are visibly darker in ambient light, receiveSkyMap:false stays bright, no-map default unchanged', async () => {
  const scene = makeRoofFieldScene({ sunIntensity: 0, ambientIntensity: 1.8 });
  const cam = { eye: [0, 1.35, 9.5], target: [0, 0.45, 0.5], fovDeg: 46, near: 0.1, far: 100 };

  const findIds = (res, name) => {
    const out = new Set();
    for (const [pid, meta] of res.idMap.entries()) if (meta.id === name || meta.name === name) out.add(pid);
    return out;
  };

  // Baseline without sky map: under-roof and open tufts must match closely
  const before = renderSoftware(scene, cam, { width: 160, height: 120 });
  const idsA0 = findIds(before, 'tufts_shaded');
  const underBefore = avgRegionLuma(before.rgba, before.width, before.height, before.pickIds, idsA0, 0.0, 0.5);
  const openBefore = avgRegionLuma(before.rgba, before.width, before.height, before.pickIds, idsA0, 0.5, 1.0);
  assert.ok(underBefore.count > 15 && openBefore.count > 15, 'both tufts must be visible in software render');
  assert.ok(underBefore.mean / openBefore.mean > 0.92, `without sky map, tufts should match (got ${underBefore.mean.toFixed(1)} vs ${openBefore.mean.toFixed(1)})`);

  // Bake & attach sky map to scene
  scene.scatterSkyMap = await bakeMod.bakeScatterSkyMap(scene, { resolution: 64, samples: 32, seed: 7 });
  const after = renderSoftware(scene, cam, { width: 160, height: 120 });
  const idsA = findIds(after, 'tufts_shaded');
  const idsB = findIds(after, 'tufts_unshaded');

  const underAfter = avgRegionLuma(after.rgba, after.width, after.height, after.pickIds, idsA, 0.0, 0.5);
  const openAfter = avgRegionLuma(after.rgba, after.width, after.height, after.pickIds, idsA, 0.5, 1.0);
  const optOutUnder = avgRegionLuma(after.rgba, after.width, after.height, after.pickIds, idsB, 0.0, 0.5);
  const optOutOpen = avgRegionLuma(after.rgba, after.width, after.height, after.pickIds, idsB, 0.5, 1.0);

  assert.ok(underAfter.count > 15 && openAfter.count > 15 && optOutUnder.count > 15, 'all test tufts must cover pixels');
  assert.ok(
    underAfter.mean / openAfter.mean < 0.55,
    `under-roof tuft must be much darker in ambient sky light (under=${underAfter.mean.toFixed(1)}, open=${openAfter.mean.toFixed(1)})`,
  );
  assert.ok(
    Math.abs(openAfter.mean - openBefore.mean) < 8,
    `open-sky tuft should stay unchanged (before=${openBefore.mean.toFixed(1)}, after=${openAfter.mean.toFixed(1)})`,
  );
  assert.ok(
    optOutUnder.mean / optOutOpen.mean > 0.90,
    `receiveSkyMap: false tuft under roof must stay bright (under=${optOutUnder.mean.toFixed(1)}, open=${optOutOpen.mean.toFixed(1)})`,
  );
});

test('4.7 WebGPU strict 16-slot integration: @group(3) bindings 14..15 (mask 128), disjoint bits, non-scatter untouched, RTE safe, 16-slot shedding, zero VRAM leaks', async () => {
  const { SCATTER_SKY_MAP_BIT } = await import('../src/gpu/pbr-include.mjs');
  assert.equal(SCATTER_SKY_MAP_BIT, 1 << 25, 'SCATTER_SKY_MAP_BIT must use bit 25 (disjoint from 4.3 bit 24)');
  assert.equal(SCATTER_SKY_MAP_BIT & MULTI_CASCADE_BIT, 0, 'disjoint from MULTI_CASCADE_BIT');
  assert.equal(SCATTER_SKY_MAP_BIT & AREA_LIGHTS_BIT, 0, 'disjoint from AREA_LIGHTS_BIT');
  assert.equal(KEY_SPAN, 2 ** 40, 'KEY_SPAN must remain 2^40');

  // Verify resolveOptionalTextureSlots includes scatterSkyMap cleanly and preserves Plan §1.4 drop order
  const slot4 = resolveOptionalTextureSlots(16, 4, { contactShadows: true, areaLights: true, lightCookies: true, strandDom: true, scatterSkyMap: true }, 12);
  assert.equal(slot4.scatterSkyMap, false);
  assert.equal(slot4.total, 16);
  assert.ok(slot4.droppedFeatures.includes('scatter sky map'));

  const slot3 = resolveOptionalTextureSlots(16, 3, { contactShadows: true, scatterSkyMap: true }, 12);
  assert.equal(slot3.contactShadows, false);
  assert.equal(slot3.scatterSkyMap, true);
  assert.equal(slot3.total, 16);

  install();
  log.errors.length = 0;
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, forceBaseline: true });
  await r.init(canvas(128, 96), { width: 128, height: 96 });
  const dev = devices[beforeDev];

  // Check @group(3) layout mask 128 -> bindings 14..15 only; mask 63|128 -> 0..11, 14..15 (12..13 reserved for 4.3!)
  const g3Only = r._pipes.ensureGroup3Layout(128);
  assert.deepEqual(g3Only.entries.map((e) => e.binding), [14, 15], 'mask 128 must bind slots 14 and 15 only');
  const g3All = r._pipes.ensureGroup3Layout(63 | 128);
  assert.deepEqual(
    g3All.entries.map((e) => e.binding).sort((a, b) => a - b),
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15],
    'mask 63|128 must preserve bindings 12..13 for 4.3 local probes',
  );

  const scene = makeRoofFieldScene({ sunIntensity: 2.0, ambientIntensity: 1.0 });
  // Add a leaf-lighting scatter layer + a 4-texture defineMaterial scatter layer (tests 16-slot shedding!)
  const leafRecs = packCompactScatterFlat({ positions: new Float32Array([-2, 0.5, -1, 2, 0.5, -1]), scales: new Float32Array([1, 1]) });
  scene.addScatter('leaf_tufts', geom.plane(0.5, 0.5), { color: '#4d7a36', roughness: 0.7 }, leafRecs, 2, { leafLighting: true });

  const tex4Mat = defineMaterial((f) => ({
    color: f.sampleTexture(f.uv, { texture: 't0' }).xyz
      .add(f.sampleTexture(f.uv, { texture: 't1' }).xyz)
      .add(f.sampleTexture(f.uv, { texture: 't2' }).xyz)
      .add(f.sampleTexture(f.uv, { texture: 't3' }).xyz)
      .mul(0.25),
    roughness: 0.6,
  }), {
    textures: {
      t0: { source: { width: 4, height: 4, rgba: new Uint8Array(64).fill(200) } },
      t1: { source: { width: 4, height: 4, rgba: new Uint8Array(64).fill(180) } },
      t2: { source: { width: 4, height: 4, rgba: new Uint8Array(64).fill(160) } },
      t3: { source: { width: 4, height: 4, rgba: new Uint8Array(64).fill(140) } },
    },
  });
  const mat4Recs = packCompactScatterFlat({ positions: new Float32Array([0, 0.5, -2]), scales: new Float32Array([1]) });
  scene.addScatter('custom4_tufts', geom.sphere(0.3, 8, 6), tex4Mat, mat4Recs, 1);

  await r.setScene(scene);
  await r.whenReady();
  r.render({ eye: [0, 3, 10], target: [0, 0.5, 0] }, 0, { force: true });
  assert.equal(r.getScatterSkyMap(), null, 'default scene has no scatter sky map');

  const baked = await r.bakeScatterSkyMap({ resolution: 32, samples: 16, seed: 9 });
  assert.ok(baked && baked.width === 32 && baked.height === 32);
  assert.equal(r.getScatterSkyMap()?.width, 32);
  await r.whenReady();

  // Render near origin AND far away (> 256 m RTE shift)
  r.render({ eye: [0, 3, 10], target: [0, 0.5, 0] }, 0.1, { force: true });
  r.render({ eye: [400, 3, 410], target: [400, 0.5, 400] }, 0.2, { force: true });
  assert.equal(log.errors.length, 0, `expected 0 fake-gpu errors with sky map active, got: ${log.errors.join('; ')}`);

  // Verify active vs receiveSkyMap:false bind-group separation
  const bgActive = r._getGroup3ForLayout(g3Only, null);
  const bgDisabled = r._getGroup3ForLayout(g3Only, { scatterSky: false });
  assert.ok(bgActive && bgDisabled && bgActive !== bgDisabled, 'receiveSkyMap:false must bind a distinct disabled uniform bind group');

  // Verify non-scatter pO shader did NOT receive binding 14/15, while scatter pScO/pScLeaf DID
  const pODesc = r._pipes._desc(r._pipes.described.pO, r._pipes.traits);
  assert.ok(!(pODesc._code || '').includes('t_scatterSkyMap'), 'non-scatter pO must never bind t_scatterSkyMap');
  const pScDesc = r._pipes._desc(r._pipes.described.pScO, r._pipes.traits);
  assert.ok((pScDesc._code || '').includes('@group(3)@binding(14)var t_scatterSkyMap'), 'scatter pScO must bind @group(3) @binding(14)');
  assert.ok((pScDesc._code || '').includes('u_frame.rteOrigin.xz'), 'scatter sky map lookup must be RTE-safe via u_frame.rteOrigin.xz');
  const pLeafDesc = r._pipes._desc(r._pipes.described.pScLeaf, r._pipes.traits);
  assert.ok((pLeafDesc._code || '').includes('sampleScatterSkyVis('), 'leaf scatter must sample scatter sky map');

  // Auto-bind scene.scatterSkyMap on setScene() and clear cleanly when replaced by a plain scene
  const hydratedScene = makeRoofFieldScene();
  hydratedScene.scatterSkyMap = baked;
  await r.setScene(hydratedScene);
  await r.whenReady();
  assert.equal(r.getScatterSkyMap()?.width, 32, 'setScene(scene) must auto-bind scene.scatterSkyMap');
  await r.setScene(makeRoofFieldScene());
  assert.equal(r.getScatterSkyMap(), null, 'replacing with scene without scatterSkyMap must clear scene-owned sky map');

  // Clear sky map and dispose — zero VRAM leaks
  await r.setScatterSkyMap(null);
  assert.equal(r.getScatterSkyMap(), null);
  r.render({ eye: [0, 3, 10], target: [0, 0.5, 0] }, 0.3, { force: true });
  assert.equal(log.errors.length, 0, `expected 0 fake-gpu errors after clearing sky map, got: ${log.errors.join('; ')}`);

  r.dispose();
  assert.equal(memory(dev).bytes, 0, 'zero VRAM leaks after dispose');
});

test('4.7 .g4pack round-trip: preserves scatterSkyMap bytes + receiveSkyMap:false and keeps G4PACK_VERSION = 1', async () => {
  assert.equal(G4PACK_VERSION, 1, 'G4PACK_VERSION must remain 1');
  const scene = makeRoofFieldScene();
  const baked = await bakeMod.bakeScatterSkyMap(scene, { resolution: 32, samples: 16, seed: 11, strength: 0.85 });
  scene.scatterSkyMap = baked;

  const pack = await bakeSceneSnapshot(scene);
  const { scene: loaded } = await loadSceneSnapshot(pack.bytes);

  assert.ok(loaded.scatterSkyMap, 'loaded scene must hydrate scatterSkyMap');
  assert.equal(loaded.scatterSkyMap.width, 32);
  assert.equal(loaded.scatterSkyMap.height, 32);
  assert.deepEqual(loaded.scatterSkyMap.bounds, baked.bounds);
  assert.ok(Math.abs(loaded.scatterSkyMap.strength - 0.85) < 1e-6);
  assert.deepEqual(loaded.scatterSkyMap.data, baked.data, 'packed scatterSkyMap texels must round-trip byte-for-byte');
  assert.equal(loaded.scatterLayers[0].receiveSkyMap ?? true, true);
  assert.equal(loaded.scatterLayers[1].receiveSkyMap, false, 'receiveSkyMap: false must survive .g4pack round-trip');

  // Scene without scatterSkyMap stays clean
  const plainScene = makeRoofFieldScene();
  const plainPack = await bakeSceneSnapshot(plainScene);
  const { scene: plainLoaded } = await loadSceneSnapshot(plainPack.bytes);
  assert.equal(plainLoaded.scatterSkyMap, undefined, 'legacy/no-map packs must leave scatterSkyMap undefined');
});

test('4.7 Live Rust Naga 31.0.1 WGSL validation: all scatter shaders + full kitchen-sink injector composition compile with 0 errors', async (t) => {
  if (!NAGA_LOADER) { t.skip('gelatin-three-bridge Naga WASM not present'); return; }
  const { validateWgsl } = await import(`file:///${NAGA_LOADER.replace(/\\/g, '/')}`);
  const { injectScatterSkyMapWgsl } = await import('../src/bake/scatter-sky-map.mjs');

  const ddgiStart = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('const DDGI_PI');
  const ddgiEnd = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('@group(0) @binding(23)');
  const ddgiHelpers = DDGI_SAMPLE_INCLUDE_WGSL.slice(ddgiStart, ddgiEnd);

  const customMat = defineMaterial((f) => ({
    color: f.vec3(0.4, 0.65, 0.25),
    roughness: 0.7,
    height: f.fbm(f.uv.mul(4), { octaves: 2 }).mul(0.05),
  }), { relief: 'pom' });
  const customScatterWgsl = buildCustomFieldPbrWgsl(customMat.fieldGraph.wgsl, 'scatter', {
    ast: customMat.fieldGraph.ast,
    hasAnalyticalHeightGrad: customMat.fieldGraph.hasAnalyticalHeightGrad,
    heightGradFn: customMat.fieldGraph.heightGradFn,
  });

  const composeFull = (src, withGbuf = true) => {
    let code = src;
    code = injectClipWgsl(code);
    code = injectLightmapWgsl(code);
    code = injectDdgiWgsl(code, ddgiHelpers);
    code = injectLightExtWgsl(code);
    code = injectSunVisWgsl(code);
    code = injectContactShadowWgsl(code);
    code = injectSurfaceDecalsWgsl(code);
    code = injectAreaLightWgsl(code, true);
    code = injectScatterSkyMapWgsl(code);
    if (withGbuf) code = injectGbufWgsl(code);
    return code;
  };

  const cases = [
    ['PBR_SCATTER_WGSL + skyMap', injectScatterSkyMapWgsl(PBR_SCATTER_WGSL)],
    ['PBR_SCATTER_DIRECT_WGSL + skyMap', injectScatterSkyMapWgsl(PBR_SCATTER_DIRECT_WGSL)],
    ['LEAF_SCATTER_WGSL + skyMap', injectScatterSkyMapWgsl(LEAF_SCATTER_WGSL)],
    ['defineMaterial(POM, scatter) + skyMap', injectScatterSkyMapWgsl(customScatterWgsl)],
    ['PBR_SCATTER_WGSL full kitchen-sink + gbuf', composeFull(PBR_SCATTER_WGSL, true)],
    ['PBR_SCATTER_DIRECT_WGSL full kitchen-sink', composeFull(PBR_SCATTER_DIRECT_WGSL, false)],
    ['LEAF_SCATTER_WGSL full kitchen-sink', composeFull(LEAF_SCATTER_WGSL, false)],
    ['defineMaterial(POM, scatter) full kitchen-sink + gbuf', composeFull(customScatterWgsl, true)],
  ];

  for (const [label, wgsl] of cases) {
    assert.ok(wgsl.includes('t_scatterSkyMap'), `${label} must include t_scatterSkyMap`);
    const res = await validateWgsl(wgsl);
    assert.equal(res.ok, true, `Naga rejected ${label}: ${res.error}`);
  }
});
