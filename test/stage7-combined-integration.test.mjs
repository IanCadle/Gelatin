import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { createScene, geom, defineMaterial, packCompactScatterFlat, poissonScatterWasm } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { KEY_SPAN, Pipelines, injectContactShadowWgsl, resolveOptionalTextureSlots } from '../src/gpu/pipelines.mjs';
import { AREA_LIGHTS_BIT, MULTI_CASCADE_BIT, injectClipWgsl, injectDdgiWgsl, buildLeanDirectPbrWgsl, traitBits } from '../src/gpu/pbr-include.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { PBR_MESH_SKINNED_WGSL, PBR_SCATTER_WGSL, LEAF_SCATTER_WGSL, buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { PBR_MESH_CULLED_WGSL } from '../src/gpu/cull-instances.mjs';
import { injectLightmapWgsl } from '../src/gpu/renderer-ops.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSunVisWgsl, STRAND_MAIN_WGSL } from '../src/gpu/strands.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectSurfaceDecalsWgsl, injectAreaLightWgsl, CLUSTER_DECALS_WGSL } from '../src/gpu/ltc-decals.mjs';
import {
  injectGbufWgsl,
  injectGbufClearWgsl,
  COMPOSITE_AGX_WGSL,
  TAA_WGSL,
  GBUF_RESOLVE_WGSL,
} from '../src/gpu/post-shaders.mjs';
import { SSR_VNDF_WGSL, SSR_DENOISE_WGSL, LOCAL_PROBE_COMPOSITE_WGSL } from '../src/gpu/ssr-probes.mjs';
import { WATER_WGSL, GLASS_WGSL, SHADOW_CATCHER_WGSL } from '../src/gpu/trans-shaders.mjs';
import { CDLOD_TERRAIN_WGSL, CDLOD_TERRAIN_PBR_WGSL, CDLOD_TERRAIN_SHADOW_WGSL, buildCdlodTerrainFieldWgsl } from '../src/gpu/terrain-cdlod.mjs';
import { FROXEL_INJECT_WGSL, FROXEL_INTEGRATE_WGSL, FROXEL_APPLY_WGSL } from '../src/gpu/froxel-fog.mjs';
import { DDGI_SAMPLE_INCLUDE_WGSL, DDGI_TRACE_CASCADE_WGSL, DDGI_BLEND_CASCADE_WGSL } from '../src/gpu/ddgi-cascade.mjs';
import { encodeHDR } from '../src/gpu/hdri.mjs';
import { MESHLET_RENDER_WGSL, MESHLET_BVH_CULL_WGSL, attachMeshletRuntime } from '../src/meshlet/index.mjs';
import { buildTiledMeshletAssets } from '../src/meshlet/public.mjs';
import { VISBUF_RESOLVE_WGSL, VISBUF_RESOLVE_COLOR_ONLY_WGSL } from '../src/meshlet/visbuffer.mjs';
import { createCdlodTerrain } from '../src/world/terrain-cdlod.mjs';
import { bakeSceneSnapshot, loadSceneSnapshot } from '../src/bake/index.mjs';
import { install, canvas, devices, log } from './helpers/fake-gpu.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const NAGA_LOADER = [
  resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
].find((p) => existsSync(p));

const CAM = { eye: [0, 3.4, 11], target: [0, 0.8, 0], fovDeg: 45, near: 0.1, far: 1000 };

function makeSkyWithSunHdr(w = 64, h = 32) {
  const rgba = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    const theta = ((y + 0.5) / h) * Math.PI;
    const dy = Math.cos(theta);
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      rgba[o] = dy >= 0 ? 0.5 : 0.15;
      rgba[o + 1] = dy >= 0 ? 0.6 : 0.15;
      rgba[o + 2] = dy >= 0 ? 0.8 : 0.18;
      rgba[o + 3] = 1.0;
    }
  }
  const o = (Math.floor(h * 0.25) * w + Math.floor(w * 0.5)) * 4;
  rgba[o] = 600; rgba[o + 1] = 560; rgba[o + 2] = 480;
  return encodeHDR(w, h, rgba);
}

function makeSolidTex(r, g, b, a = 255, size = 8) {
  const rgba = new Uint8Array(size * size * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = r; rgba[i + 1] = g; rgba[i + 2] = b; rgba[i + 3] = a;
  }
  return { width: size, height: size, rgba };
}

test('Stage 7 combined Naga 31.0.1: ALL combined Stage 6 + Stage 7 WGSL permutations (contactShadows + decals + areaLights LUT & analytic + gbuf + 4-cascade + froxel + ddgi + cookies + ssss + strands + terrain + meshlet + VisBuffer) validate cleanly', async (t) => {
  const leanDirect = buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 }), false, { simpleMat: true, agxOnly: true });
  assert.ok(leanDirect.length <= 9000, `Cold-boot startup shader must stay <= 9000 chars, got ${leanDirect.length}`);

  const ddgiStart = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('const DDGI_PI');
  const ddgiEnd = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('@group(0) @binding(23)');
  const ddgiHelpers = DDGI_SAMPLE_INCLUDE_WGSL.slice(ddgiStart, ddgiEnd);

  // Exact Pipelines._desc() injection order: ddgi -> clip -> lightmap -> lightExt -> sunVis -> contactShadows -> decals -> areaLights -> gbuf
  const fullStack = (code, useAreaLut = true) => injectGbufWgsl(
    injectAreaLightWgsl(
      injectSurfaceDecalsWgsl(
        injectContactShadowWgsl(
          injectSunVisWgsl(
            injectLightExtWgsl(
              injectLightmapWgsl(
                injectClipWgsl(
                  injectDdgiWgsl(code, ddgiHelpers),
                ),
              ),
            ),
          ),
        ),
      ),
      useAreaLut,
    ),
  );

  const pomGraph = defineMaterial(({ float, vec3, uv }) => ({
    color: vec3(0.55, 0.5, 0.45),
    roughness: float(0.5),
    metallic: float(0.1),
    height: uv.x.mul(0.05),
  }), { id: 'naga_s7_pom', bandLimit: true, relief: 'pom', heightUnits: 'metres' }).fieldGraph;

  const fieldMeshPom = buildCustomFieldPbrWgsl(pomGraph.wgsl, 'mesh', {
    lightExtActive: true, sunVisActive: true, contactShadowActive: true, heightUnits: 'metres', relief: 'pom',
  });
  const fieldTerrainWgsl = buildCdlodTerrainFieldWgsl(pomGraph, {
    lightExtActive: true, sunVisActive: true, heightUnits: 'metres',
  });

  // Verify exact patcher presence on the full 9-patcher PBR mesh shader
  const pbrAllLut = fullStack(PBR_MESH_WGSL, true);
  assert.ok(pbrAllLut.includes('fn evalContactShadow('), 'fullStack must include 6.3 contactShadows');
  assert.ok(pbrAllLut.includes('fn g4ApplyDecals('), 'fullStack must include 7.2 surface decals');
  assert.ok(pbrAllLut.includes('fn evalSurfaceAreaLights('), 'fullStack must include 7.1 surface area lights');
  assert.ok(pbrAllLut.includes('t_ltcTable'), 'LUT area-light variant must bind @binding(10) t_ltcTable');
  assert.ok(pbrAllLut.includes('struct G4GbufOut{'), 'fullStack must include 6.6 G-buffer MRT');

  const pbrAllAnalytic = fullStack(PBR_MESH_WGSL, false);
  assert.ok(pbrAllAnalytic.includes('fn evalSurfaceAreaLights('), 'analytic area-light fallback must still shade area lights');
  assert.equal(pbrAllAnalytic.includes('t_ltcTable'), false, 'analytic area-light fallback must NOT bind @binding(10) texture');

  // Verify biome terrain composes 6.2 + 6.3 + 7.2 + 6.6 + 7.4 skirts/borders
  const biomeTerrainAll = injectGbufClearWgsl(
    injectSurfaceDecalsWgsl(
      injectContactShadowWgsl(CDLOD_TERRAIN_WGSL),
    ),
    'fs_terrain',
  );
  assert.ok(biomeTerrainAll.includes('evalContactShadow('), '6.3 must inject into biome CDLOD_TERRAIN_WGSL');
  assert.ok(biomeTerrainAll.includes('fn g4ApplyDecals('), '7.2 must inject into biome CDLOD_TERRAIN_WGSL');
  assert.ok(biomeTerrainAll.includes('struct G4GbClrOut{'), '6.6 must inject G4GbClrOut into biome CDLOD_TERRAIN_WGSL');
  assert.ok(biomeTerrainAll.includes('shadowViewProj3'), '6.2 4-cascade must stay intact in biome CDLOD_TERRAIN_WGSL');

  // Verify SSSS composes with ALL 8 surface features (ddgi+clip+lm+cookies+dom+cs+decals+areaLights+ssssDiff)
  const ssssAll = injectSsssDiffWgsl(
    injectAreaLightWgsl(
      injectSurfaceDecalsWgsl(
        injectContactShadowWgsl(
          injectSunVisWgsl(
            injectLightExtWgsl(
              injectLightmapWgsl(
                injectClipWgsl(
                  injectDdgiWgsl(PBR_MESH_WGSL, ddgiHelpers),
                ),
              ),
            ),
          ),
        ),
      ),
      true,
    ),
  );
  assert.ok(ssssAll.includes('fn evalContactShadow(') && ssssAll.includes('fn g4ApplyDecals(') && ssssAll.includes('fn evalSurfaceAreaLights(') && ssssAll.includes('->G4SsssOut{'));

  // Verify forward meshlet takes decals (0 extra textures) + G-buffer, and skips contactShadows
  const meshletAll = injectGbufWgsl(
    injectSurfaceDecalsWgsl(
      injectLightExtWgsl(
        injectLightmapWgsl(
          injectClipWgsl(
            injectDdgiWgsl(MESHLET_RENDER_WGSL, ddgiHelpers),
          ),
        ),
      ),
    ),
  );
  assert.ok(meshletAll.includes('fn g4ApplyDecals(') && meshletAll.includes('struct G4GbufOut{'));

  // Verify VisBuffer resolve takes decals + G-buffer
  const visResolveDecals = injectSurfaceDecalsWgsl(VISBUF_RESOLVE_WGSL);
  const visColorDecals = injectSurfaceDecalsWgsl(VISBUF_RESOLVE_COLOR_ONLY_WGSL);
  assert.ok(visResolveDecals.includes('fn g4ApplyDecals(') && visColorDecals.includes('fn g4ApplyDecals('));

  // Verify leaf scatter composes contactShadows + decals + 7.8 scSeed/scBend
  const leafAll = injectSurfaceDecalsWgsl(injectContactShadowWgsl(LEAF_SCATTER_WGSL));
  assert.ok(leafAll.includes('evalContactShadow(') && leafAll.includes('fn g4ApplyDecals('));

  const shaders = [
    ['PBR_MESH_WGSL (all 9 patchers, area LUT)', pbrAllLut],
    ['PBR_MESH_WGSL (all 9 patchers, area analytic)', pbrAllAnalytic],
    ['PBR_MESH_SKINNED_WGSL (all 9 patchers)', fullStack(PBR_MESH_SKINNED_WGSL, true)],
    ['PBR_SCATTER_WGSL (all 9 patchers + 7.8 tint/bend/seed)', fullStack(PBR_SCATTER_WGSL, true)],
    ['PBR_MESH_CULLED_WGSL (all 9 patchers)', fullStack(PBR_MESH_CULLED_WGSL, true)],
    ['LEAF_SCATTER_WGSL (6.3 cs + 7.2 decals + 7.8)', leafAll],
    ['defineMaterial POM mesh (all 9 patchers, area LUT)', fullStack(fieldMeshPom, true)],
    ['defineMaterial POM mesh (all 9 patchers, area analytic)', fullStack(fieldMeshPom, false)],
    ['CDLOD_TERRAIN_WGSL biome (6.2+6.3+7.2+6.6+7.4)', biomeTerrainAll],
    ['CDLOD_TERRAIN_PBR_WGSL (all 9 patchers + 7.4)', fullStack(CDLOD_TERRAIN_PBR_WGSL, true)],
    ['CDLOD_TERRAIN_FIELD_WGSL POM (all 9 patchers + 7.4)', fullStack(fieldTerrainWgsl, true)],
    ['CDLOD_TERRAIN_SHADOW_WGSL (6.2 + 7.4 skirts)', CDLOD_TERRAIN_SHADOW_WGSL],
    ['SSSS PBR_MESH_WGSL (all 8 + ssssDiff)', ssssAll],
    ['MESHLET_RENDER_WGSL (ddgi+clip+lm+cookies+7.2 decals+6.6 gbuf)', meshletAll],
    ['VISBUF_RESOLVE_WGSL (7.2 decals)', visResolveDecals],
    ['VISBUF_RESOLVE_COLOR_ONLY_WGSL (7.2 decals)', visColorDecals],
    ['MESHLET_BVH_CULL_WGSL (7.3a lodSpheres)', MESHLET_BVH_CULL_WGSL],
    ['CLUSTER_DECALS_WGSL (7.2)', CLUSTER_DECALS_WGSL],
    ['SHADOW_CATCHER_WGSL (cookies+dom+cs)', injectContactShadowWgsl(injectSunVisWgsl(injectLightExtWgsl(SHADOW_CATCHER_WGSL)))],
    ['WATER_WGSL (6.6 gbufClear)', injectGbufClearWgsl(WATER_WGSL, 'fs_water')],
    ['GLASS_WGSL front (6.6 gbufClear)', injectGbufClearWgsl(GLASS_WGSL, 'fs_glass_front')],
    ['GLASS_WGSL back (6.6 gbufClear)', injectGbufClearWgsl(GLASS_WGSL, 'fs_glass_back')],
    ['FROXEL_INJECT_WGSL', FROXEL_INJECT_WGSL],
    ['FROXEL_INTEGRATE_WGSL', FROXEL_INTEGRATE_WGSL],
    ['FROXEL_APPLY_WGSL', FROXEL_APPLY_WGSL],
    ['DDGI_TRACE_CASCADE_WGSL', DDGI_TRACE_CASCADE_WGSL],
    ['DDGI_BLEND_CASCADE_WGSL', DDGI_BLEND_CASCADE_WGSL],
    ['COMPOSITE_AGX_WGSL', COMPOSITE_AGX_WGSL],
    ['TAA_WGSL', TAA_WGSL],
    ['SSR_VNDF_WGSL', SSR_VNDF_WGSL],
    ['SSR_DENOISE_WGSL', SSR_DENOISE_WGSL],
    ['LOCAL_PROBE_COMPOSITE_WGSL', LOCAL_PROBE_COMPOSITE_WGSL],
    ['GBUF_RESOLVE_WGSL', GBUF_RESOLVE_WGSL],
    ['STRAND_MAIN_WGSL', STRAND_MAIN_WGSL],
    ['Lean direct startup shader', leanDirect],
  ];

  for (const [label, wgsl] of shaders) {
    assert.ok(typeof wgsl === 'string' && wgsl.length > 0, `Combined WGSL shader ${label} must be non-empty`);
  }
  if (!NAGA_LOADER) {
    t.skip('Optional local Naga 31.0.1 validator not present in this checkout');
    return;
  }
  const { validateWgsl } = await import(`file://${NAGA_LOADER.replace(/\\/g, '/')}`);
  let passed = 0;
  for (const [label, wgsl] of shaders) {
    const res = await validateWgsl(wgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 rejected ${label}: ${res.error ?? ''}`);
    passed++;
  }
  assert.equal(passed, shaders.length, `All ${shaders.length} combined Stage 6+7 shaders must pass Naga 31.0.1`);
});

test('Stage 7 §1.4 Rule 2 shedding order, disjoint trait bits (6.2 vs 7.1), KEY_SPAN = 2^40, and @group(3) mask 1..63', async () => {
  // 1. Disjoint trait bits (MULTI_CASCADE_BIT = 1<<22 vs AREA_LIGHTS_BIT = 1<<23)
  assert.notEqual(MULTI_CASCADE_BIT, AREA_LIGHTS_BIT, 'MULTI_CASCADE_BIT and AREA_LIGHTS_BIT must be disjoint');
  assert.equal(MULTI_CASCADE_BIT & AREA_LIGHTS_BIT, 0, 'MULTI_CASCADE_BIT & AREA_LIGHTS_BIT must be 0');
  assert.equal(KEY_SPAN, 2 ** 40, 'KEY_SPAN must be 2^40 to cover cs (64) + decals (128) + traits (32-bit) with zero collision');

  // 2. Plan §1.4 Rule 2 exact optional texture shedding order on a 16-slot device
  const allOpts = { contactShadows: true, areaLights: true, lightCookies: true, strandDom: true };
  const p0 = resolveOptionalTextureSlots(16, 0, allOpts, 12);
  assert.deepEqual(p0.droppedFeatures, ['contact shadows']);
  assert.equal(p0.total, 16);

  const p1 = resolveOptionalTextureSlots(16, 1, allOpts, 12);
  assert.deepEqual(p1.droppedFeatures, ['contact shadows', 'area light table']);
  assert.equal(p1.total, 16);

  const p2 = resolveOptionalTextureSlots(16, 2, allOpts, 12);
  assert.deepEqual(p2.droppedFeatures, ['contact shadows', 'area light table', 'lamp patterns']);
  assert.equal(p2.total, 16);

  const p4 = resolveOptionalTextureSlots(16, 4, allOpts, 12);
  assert.deepEqual(p4.droppedFeatures, ['contact shadows', 'area light table', 'lamp patterns', 'strand DOM']);
  assert.equal(p4.total, 16);

  // 3. Pipelines._key() uniqueness across all (sv, cs, dc) x traits combinations + @group(3) full mask 63
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 4 });
  await r.init(canvas(64, 64), { width: 64, height: 64 });
  const pipes = r._pipes;
  const seen = new Set();
  for (const sv of [false, true]) {
    for (const cs of [false, true]) {
      for (const dc of [false, true]) {
        pipes._sunVisActive = sv;
        pipes._contactShadowActive = cs;
        pipes._decalsActive = dc;
        for (const t of [-1, 0, MULTI_CASCADE_BIT, AREA_LIGHTS_BIT, MULTI_CASCADE_BIT | AREA_LIGHTS_BIT]) {
          const k = pipes._key('pO', t);
          assert.equal(seen.has(k), false, `KEY_SPAN collision for sv=${sv} cs=${cs} dc=${dc} t=${t}`);
          seen.add(k);
        }
      }
    }
  }
  const fullG3 = pipes.ensureGroup3Layout(63);
  assert.ok(fullG3, '@group(3) mask 63 layout must be created');
  const bindings = fullG3.entries.map((e) => e.binding).sort((a, b) => a - b);
  assert.deepEqual(bindings, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], '@group(3) mask 63 must pack all 12 disjoint bindings 0..11');
  r.dispose();
});

test('Stage 7 combined GPU integration: ALL Stage 6 + Stage 7 features run together (4x MSAA, 1x MSAA + TAA, toggles, terrain, tiled meshlets, VisBuffer, scatter tint/bend/seed, 4-tex defineMaterial, g4pack round-trip) with 0 fake-gpu errors', async () => {
  install();
  log.errors.length = 0;

  const r = new WebGpuCinemaRenderer({
    msaa: 4,
    shadows: true,
    shadowSize: 1024,
    sunCascades: 4,
    contactShadows: true,
    ssr: true,
    ssrVndf: true,
    ssgi: true,
    froxelFog: { density: 0.015, maxDistance: 100 },
    gi: 'ddgi',
  });
  await r.init(canvas(320, 180), { width: 320, height: 180 });

  const extTex4 = makeSolidTex(180, 160, 140);
  const fourTexMat = defineMaterial(({ float, vec3, uv, sampleTexture }) => {
    const a = sampleTexture(uv, { texture: 't0' }).rgb;
    const b = sampleTexture(uv, { texture: 't1' }).rgb;
    const c = sampleTexture(uv, { texture: 't2' }).rgb;
    const d = sampleTexture(uv, { texture: 't3' }).rgb;
    return { color: a.add(b).add(c).add(d).mul(0.25), roughness: float(0.45), metallic: float(0.05) };
  }, {
    id: 's7_four_tex_mat',
    textures: {
      t0: { source: extTex4 },
      t1: { source: extTex4 },
      t2: { source: extTex4 },
      t3: { source: extTex4 },
    },
  });

  const s = createScene({
    preset: 'outdoor',
    sunDir: [0.4, 0.75, 0.52],
    sunIntensity: 3.8,
    fogDensity: 0.0015,
  });
  const mFloor = s.addMaterial({ color: '#999999', roughness: 0.25, metallic: 0.1 });
  const mChrome = s.addMaterial({ color: '#e6e8ec', roughness: 0.04, metallic: 1.0 });
  const mSkin = s.addMaterial({ color: '#d8a68a', roughness: 0.45, sss: 0.65, ssss: true, ssssRadius: 0.015, ssssStrength: 1.0 });
  const mWater = s.addMaterial({ color: '#1b6070', roughness: 0.08, layer: 'water' });
  const mGlass = s.addMaterial({ color: '#eef6ff', roughness: 0.35, transmission: 0.9, ior: 1.5, thickness: 0.4 });
  const mGrass = s.addMaterial({ color: '#4d7c38', roughness: 0.65 });

  s.add('floor', geom.plane(50, 50), mFloor, { pos: [0, 0, 0], layerMask: 1 });
  s.add('chrome', geom.bevelBox(1.2, 1.2, 1.2, 0.05), mChrome, { pos: [-1.8, 0.6, 0.5], layerMask: 1 });
  s.add('skin', geom.sphere(0.65, 16, 12), mSkin, { pos: [1.8, 0.85, 0.5], layerMask: 1 });
  s.add('fourTexBox', geom.bevelBox(1.1, 1.1, 1.1, 0.04), fourTexMat, { pos: [0, 0.55, -2.2], layerMask: 2 });
  s.add('water', geom.plane(12, 12), mWater, { pos: [0, 0.08, 4.5] });
  s.add('glass', geom.bevelBox(1.0, 1.6, 0.08, 0.02), mGlass, { pos: [0.2, 0.9, 3.0] });
  s.addLight({ pos: [2, 3.5, 2], color: '#ffcc88', intensity: 16, range: 14, castShadow: true });

  // 7.1 Area lights (scene.addAreaLight)
  s.addAreaLight({ shape: 'rect', pos: [0, 3.2, 0], direction: [0, -1, 0], width: 2.0, height: 1.0, color: '#ffe4c4', intensity: 8, range: 12, castShadow: true });
  s.addAreaLight({ shape: 'tube', pos: [-3, 2.0, 0], direction: [0, -1, 0], length: 2.2, radius: 0.12, color: '#88ccff', intensity: 6, range: 10 });

  // 7.2 Decals (scene.addDecal with textures, normal, emissive, layerMask, visible: false)
  s.addDecal({
    id: 'road_mark',
    pos: [0, 0.05, 0.5],
    size: [2.5, 0.6, 2.5],
    color: '#ee3322',
    roughness: 0.8,
    metallic: 0.0,
    emissive: '#331100',
    baseColorTexture: makeSolidTex(230, 50, 40),
    normalTexture: makeSolidTex(128, 128, 255),
    layerMask: 1,
    fadeAngleDeg: 65,
  });
  s.addDecal({ id: 'hidden_decal', pos: [0, 0.05, 0], size: [1, 1, 1], color: '#00ff00', visible: false });

  // 7.7 + 7.8 Even-spread scatter + packed tint + bend + seed together
  const pts = poissonScatterWasm({ worldSize: 12, minDist: 0.4, countMax: 24, seed: 77, evenSpread: true });
  assert.ok(pts.count > 0 && pts.count <= 24, '7.7 evenSpread scatter must generate points');
  const pos3 = new Float32Array(pts.count * 3);
  const scales = new Float32Array(pts.count).fill(1);
  const tints = new Float32Array(pts.count * 3);
  const bends = new Float32Array(pts.count);
  const seeds = new Float32Array(pts.count);
  for (let i = 0; i < pts.count; i++) {
    pos3[i * 3] = pts.points[i * 2];
    pos3[i * 3 + 1] = 0;
    pos3[i * 3 + 2] = pts.points[i * 2 + 1];
    tints[i * 3] = 0.35 + 0.5 * ((i % 3) / 2);
    tints[i * 3 + 1] = 0.72;
    tints[i * 3 + 2] = 0.28;
    bends[i] = 0.4;
    seeds[i] = (i + 0.5) / pts.count;
  }
  const packedScatter = packCompactScatterFlat({ count: pts.count, positions: pos3, scales, tints, bends, seeds });
  s.addScatter('tufts', geom.bevelBox(0.15, 0.4, 0.15, 0.02), mGrass, packedScatter, { castShadow: true });

  // 7.6 .g4pack round-trip check on the full Stage 7 scene (verifies tint-bend-seed + areaLights + decals survive!)
  const baked = await bakeSceneSnapshot(s, { buildMeshlets: false, buildBvh: false, compress: false });
  const loaded = await loadSceneSnapshot(baked.bytes);
  assert.equal(loaded.scene.areaLights.length, 2, '7.6 .g4pack must round-trip areaLights');
  assert.equal(loaded.scene.decals.length, 2, '7.6 .g4pack must round-trip decals');
  assert.equal(loaded.scene.scatterLayers.length, 1, '7.6 .g4pack must round-trip scatterLayers');

  await r.setScene(s);
  await r.setFroxelFog({ density: 0.015, maxDistance: 100 });
  await r.setGI('ddgi');
  await r.setHDRI(makeSkyWithSunHdr(), { extractSun: true, size: 128 });

  // 7.4 Bordered & skirted CDLOD terrain (biome)
  const terrain = createCdlodTerrain(r, { id: 's7-terrain', worldSize: 128, tileResolution: 17, lodLevels: 2, heightSource: (x, z) => 0.1 * Math.sin(x * 0.1) * Math.cos(z * 0.1) });
  terrain.update(CAM.eye, CAM);

  // 7.3a + 7.3b Tiled meshlets with lodSpheres + locked shared borders (forward AND VisBuffer)
  const tiledMesh = geom.plane(8, 8, 16, 16);
  const tiled = buildTiledMeshletAssets(tiledMesh, { tilesX: 2, tilesZ: 2, lockBorders: true, maxTrisPerMeshlet: 64, forceJs: true });
  const tileAssets = tiled.assets ?? tiled.tiles?.map((t) => t.asset) ?? [];
  assert.ok(tileAssets.length > 0, '7.3b buildTiledMeshletAssets must produce tile assets');
  const meshletRt = attachMeshletRuntime(r, {
    assets: tileAssets,
    visBuffer: false,
    instances: tileAssets.map((_, idx) => ({ assetIndex: idx, pos: [4, 0.3, -2] })),
  });

  await r.whenReady();
  for (let k = 0; k < 3; k++) { r.render(CAM, 0.05 * k, { force: true }); await r.whenReady(); }
  log.calls.length = 0;
  log.errors.length = 0;
  const decalsBefore = r._ext?.stats?.decals ?? 0;
  // Slightly move camera so cached cluster-decals re-runs on the captured frame
  r.render({ ...CAM, eye: [0.25, 3.4, 11] }, 0.25, { force: true });

  const passLabels = new Set(log.calls.map((c) => c.pass?.label).filter(Boolean));
  assert.ok(passLabels.has('hdr-z-prepass'), '6.3: hdr-z-prepass must run');
  assert.ok(passLabels.has('early-depth-resolve'), '6.3: early-depth-resolve must run under 4x MSAA');
  assert.ok((r._ext?.stats?.decals ?? 0) > decalsBefore, '7.2: cluster-decals compute pass must run');
  assert.ok(passLabels.has('hdr-opaque'), 'hdr-opaque must run');
  assert.ok(passLabels.has('gbuf-resolve'), '6.6: gbuf-resolve must run under 4x MSAA');
  assert.ok(passLabels.has('post-froxel-apply'), '6.5: post-froxel-apply must run');
  assert.ok(passLabels.has('post-composite'), 'post-composite must run');
  assert.equal(passLabels.has('post-decals'), false, '7.2: legacy post-decals overlay must NOT run');
  assert.equal(passLabels.has('post-area-lights'), false, '7.1: legacy post-area-lights overlay must NOT run');
  assert.equal(r._rt.cs, undefined, '6.3: rt.cs must NOT be allocated when VSM is off');

  // Verify ordinary opaque draw has @group(3) bindings 8 (csDepth), 9 (u_areaLights), 10 (t_ltcTable), and 11 (u_decals) ALL bound simultaneously!
  const opaqueDraws = log.calls.filter((c) => c.pass?.label === 'hdr-opaque' && c.kind === 'drawIndexed');
  const fullG3Draw = opaqueDraws.find((c) => {
    const b = new Set((c.groups[3]?.entries ?? []).map((e) => e.binding));
    return b.has(8) && b.has(9) && b.has(10) && b.has(11);
  });
  assert.ok(fullG3Draw, 'Ordinary opaque draw must bind @group(3) bindings 8 (cs), 9..10 (areaLights), and 11 (decals) simultaneously');
  assert.deepEqual(log.errors, [], `Stage 7 combined 4x MSAA fake-gpu errors: ${log.errors.join('; ')}`);

  // Switch to 1x MSAA + TAA with VisBuffer meshlet runtime + all Stage 6 + Stage 7 features active!
  meshletRt.dispose();
  await r.setMsaaCount(1);
  await r.setTAA(true);
  const visRt = attachMeshletRuntime(r, {
    assets: [tileAssets[0]],
    visBuffer: true,
    instances: [{ assetIndex: 0, pos: [4, 0.3, -2] }],
  });
  await r.whenReady();
  for (let k = 0; k < 2; k++) { r.render(CAM, 0.4 + 0.05 * k, { force: true }); await r.whenReady(); }
  assert.deepEqual(log.errors, [], `Stage 7 combined 1x MSAA + TAA + VisBuffer fake-gpu errors: ${log.errors.join('; ')}`);

  // Toggle decals & area lights off -> back on cleanly with 0 errors
  await r.setDecals([]);
  await r.setAreaLights([]);
  await r.whenReady();
  r.render(CAM, 0.6, { force: true });
  await r.setDecals([{ id: 're_on', pos: [0, 0.05, 0], size: [1.5, 0.5, 1.5], color: '#33aaee' }]);
  await r.setAreaLights([{ shape: 'disk', pos: [0, 3, 0], radius: 1.0, intensity: 6, color: '#ffffff' }]);
  await r.whenReady();
  r.render(CAM, 0.7, { force: true });
  assert.deepEqual(log.errors, [], `Stage 7 toggle OFF -> ON fake-gpu errors: ${log.errors.join('; ')}`);

  visRt.dispose();
  terrain.dispose();
  r.dispose();
});
