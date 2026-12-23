import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  createScene,
  geom,
  defineMaterial,
  packCompactScatterFlat,
  renderSoftware,
  sceneAO,
  contactProximity,
  rainShelter,
} from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { KEY_SPAN, injectContactShadowWgsl, resolveOptionalTextureSlots } from '../src/gpu/pipelines.mjs';
import {
  MULTI_CASCADE_BIT,
  AREA_LIGHTS_BIT,
  LOCAL_PROBES_BIT,
  SCATTER_SKY_MAP_BIT,
  LEAN_DIRECT_FORBIDDEN,
  injectClipWgsl,
  injectDdgiWgsl,
  buildLeanDirectPbrWgsl,
  traitBits,
} from '../src/gpu/pbr-include.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import {
  PBR_MESH_SKINNED_WGSL,
  PBR_SCATTER_WGSL,
  PBR_SCATTER_DIRECT_WGSL,
  LEAF_SCATTER_WGSL,
  buildCustomFieldPbrWgsl,
} from '../src/gpu/extra-shaders.mjs';
import { PBR_MESH_CULLED_WGSL } from '../src/gpu/cull-instances.mjs';
import { injectLightmapWgsl, getGroup3ForLayoutOp } from '../src/gpu/renderer-ops.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSunVisWgsl } from '../src/gpu/strands.mjs';
import { injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import { injectSurfaceDecalsWgsl, injectAreaLightWgsl } from '../src/gpu/ltc-decals.mjs';
import {
  injectGbufWgsl,
  COMPOSITE_AGX_WGSL,
  TAA_WGSL,
  GBUF_RESOLVE_WGSL,
} from '../src/gpu/post-shaders.mjs';
import { injectLocalProbeWgsl, LOCAL_PROBE_COMPOSITE_WGSL } from '../src/gpu/ssr-probes.mjs';
import { DDGI_SAMPLE_INCLUDE_WGSL, DDGI_TRACE_CASCADE_WGSL, DDGI_BLEND_CASCADE_WGSL } from '../src/gpu/ddgi-cascade.mjs';
import { PATHTRACE_WGSL, PATHTRACE_PROBES_WGSL } from '../src/gpu/pathtrace.mjs';
import { BAKE_LIGHTING_WGSL } from '../src/bake/lighting.mjs';
import { injectScatterSkyMapWgsl, sampleScatterSkyMap } from '../src/bake/scatter-sky-map.mjs';
import {
  G4PACK_VERSION,
  G4PACK_SECTION,
  bakeLighting,
  bakeSurfaceMasks,
  bakeScatterSkyMap,
  bakeSceneSnapshot,
  inspectSceneSnapshot,
  loadSceneSnapshot,
} from '../src/bake/index.mjs';
import { install, canvas, log } from './helpers/fake-gpu.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const NAGA_LOADER = [
  resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  resolve(HERE, '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
].find((p) => existsSync(p));

const CAM = { eye: [0, 3.2, 9.5], target: [0, 0.8, 0], fovDeg: 45, near: 0.1, far: 500 };

function makeSolidTex(r, g, b, a = 255, size = 8) {
  const rgba = new Uint8Array(size * size * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = r; rgba[i + 1] = g; rgba[i + 2] = b; rgba[i + 3] = a;
  }
  return { width: size, height: size, rgba };
}

function makeCutoutTex(size = 8) {
  const rgba = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const o = (y * size + x) * 4;
      const dx = (x + 0.5) / size - 0.5;
      const dy = (y + 0.5) / size - 0.5;
      const inside = dx * dx + dy * dy < 0.14;
      rgba[o] = 72; rgba[o + 1] = 160; rgba[o + 2] = 68;
      rgba[o + 3] = inside ? 255 : 0;
    }
  }
  return { width: size, height: size, rgba };
}

function countPipelineResources(pipe) {
  const layout = pipe?.descriptor?.layout;
  const bgls = layout?.bindGroupLayouts ?? [];
  const counts = {
    fragTextures: 0,
    fragStorage: 0,
    fragUniforms: 0,
    vertTextures: 0,
    vertStorage: 0,
    vertUniforms: 0,
  };
  const F = globalThis.GPUShaderStage.FRAGMENT;
  const V = globalThis.GPUShaderStage.VERTEX;
  for (const bgl of bgls) {
    for (const e of bgl?.entries ?? []) {
      const vis = e.visibility ?? 0;
      if (e.texture || e.externalTexture) {
        if (vis & F) counts.fragTextures++;
        if (vis & V) counts.vertTextures++;
      } else if (e.buffer) {
        const ty = e.buffer.type ?? 'uniform';
        if (ty === 'uniform') {
          if (vis & F) counts.fragUniforms++;
          if (vis & V) counts.vertUniforms++;
        } else if (ty === 'storage' || ty === 'read-only-storage') {
          if (vis & F) counts.fragStorage++;
          if (vis & V) counts.vertStorage++;
        }
      }
    }
  }
  return counts;
}

test('Stage 4 combined bits, @group(3) unified mask 1..255 + bit 256 cache orthogonality, and §1.4 shedding order', async () => {
  // 1. Disjoint surface-shader trait bits (bits 22..25)
  assert.equal(MULTI_CASCADE_BIT, 1 << 22);
  assert.equal(AREA_LIGHTS_BIT, 1 << 23);
  assert.equal(LOCAL_PROBES_BIT, 1 << 24);
  assert.equal(SCATTER_SKY_MAP_BIT, 1 << 25);
  const bits = [MULTI_CASCADE_BIT, AREA_LIGHTS_BIT, LOCAL_PROBES_BIT, SCATTER_SKY_MAP_BIT];
  for (let i = 0; i < bits.length; i++) {
    for (let j = i + 1; j < bits.length; j++) {
      assert.equal(bits[i] & bits[j], 0, `Trait bits ${bits[i]} and ${bits[j]} must be disjoint`);
    }
  }
  assert.ok((LEAN_DIRECT_FORBIDDEN & AREA_LIGHTS_BIT) !== 0, 'AREA_LIGHTS_BIT must forbid lean direct');
  assert.ok((LEAN_DIRECT_FORBIDDEN & LOCAL_PROBES_BIT) !== 0, 'LOCAL_PROBES_BIT must forbid lean direct');
  assert.equal(KEY_SPAN, 2 ** 40, 'KEY_SPAN must remain 2^40');

  // 2. Plan §1.4 Rule 2 unified optional texture shedding order on a 16-slot baseline device:
  // localProbes -> contactShadows -> area light table -> lamp patterns -> strand DOM -> scatter sky map
  const all6 = {
    localProbes: true,
    contactShadows: true,
    areaLights: true,
    lightCookies: true,
    strandDom: true,
    scatterSkyMap: true,
  };
  const step0 = resolveOptionalTextureSlots(16, 0, all6, 12);
  assert.deepEqual(step0.droppedFeatures, ['surface local probes', 'contact shadows', 'area light table']);
  assert.equal(step0.localProbes, false);
  assert.equal(step0.contactShadows, false);
  assert.equal(step0.areaLights, false);
  assert.equal(step0.lightCookies, true);
  assert.equal(step0.strandDom, true);
  assert.equal(step0.scatterSkyMap, true);
  assert.equal(step0.total, 16);

  const step1 = resolveOptionalTextureSlots(16, 1, all6, 12);
  assert.deepEqual(step1.droppedFeatures, ['surface local probes', 'contact shadows', 'area light table', 'lamp patterns']);
  assert.equal(step1.strandDom, true);
  assert.equal(step1.scatterSkyMap, true);
  assert.equal(step1.total, 16);

  const step3 = resolveOptionalTextureSlots(16, 3, all6, 12);
  assert.deepEqual(step3.droppedFeatures, ['surface local probes', 'contact shadows', 'area light table', 'lamp patterns', 'strand DOM']);
  assert.equal(step3.scatterSkyMap, true);
  assert.equal(step3.total, 16);

  const step4 = resolveOptionalTextureSlots(16, 4, all6, 12);
  assert.deepEqual(step4.droppedFeatures, ['surface local probes', 'contact shadows', 'area light table', 'lamp patterns', 'strand DOM', 'scatter sky map']);
  assert.equal(step4.scatterSkyMap, false);
  assert.equal(step4.total, 16);

  // 3. @group(3) unified mask 255 packs all 16 disjoint bindings 0..15 AND bit 256 disabled-sky cache stays orthogonal
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 4 });
  await r.init(canvas(64, 64), { width: 64, height: 64 });
  const pipes = r._pipes;

  // SCATTER_SKY_MAP_BIT disables lean ONLY on scatter direct pipelines, leaving ordinary direct lean
  assert.equal(pipes._leanKind('pODirect', traitBits({ SKY: 1 }) | SCATTER_SKY_MAP_BIT), 1);
  assert.equal(pipes._leanKind('pScODirect', traitBits({ SKY: 1 }) | SCATTER_SKY_MAP_BIT), 0);

  const fullG3 = pipes.ensureGroup3Layout(255);
  assert.ok(fullG3, '@group(3) mask 255 layout must be created');
  const bindings = fullG3.entries.map((e) => e.binding).sort((a, b) => a - b);
  assert.deepEqual(bindings, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], '@group(3) mask 255 must pack all 16 disjoint bindings 0..15');

  const g3ScatterOnly = pipes.ensureGroup3Layout(128);
  const g3ProbeOnly = pipes.ensureGroup3Layout(64);
  assert.equal(pipes.layouts.localProbes, g3ProbeOnly, 'mask 64 must register layouts.localProbes');
  assert.equal(pipes.layouts.scatterSky, g3ScatterOnly, 'mask 128 must register layouts.scatterSky');
  assert.notEqual(g3ProbeOnly, g3ScatterOnly, 'localProbes and scatterSky layouts must remain distinct');

  // Verify bit 256 disabled-sky cache key stays strictly orthogonal to mask bits 0..255
  await r.setScatterSkyMap({ width: 4, height: 4, bounds: [-2, -2, 2, 2], data: new Uint8Array(16).fill(128), strength: 1 });
  const bgActive = getGroup3ForLayoutOp(r, g3ScatterOnly, null);
  const bgDisabled = getGroup3ForLayoutOp(r, g3ScatterOnly, { scatterSky: false });
  assert.ok(bgActive && bgDisabled && bgActive !== bgDisabled, 'mask 128 active vs mask 128|256 disabled bind groups must be distinct');
  assert.equal(r._bg._g3Map.has(128), true, 'active scatterSky must cache at key 128');
  assert.equal(r._bg._g3Map.has(128 | 256), true, 'disabled scatterSky must cache at orthogonal key 384 (128 | 256)');
  r.dispose();
});

test('Stage 4 combined Naga 31.0.1: ALL combined Stage 4 (4.2+4.3+4.4+4.5+4.6+4.7) + Stage 6 + Stage 7 WGSL permutations validate cleanly', async (t) => {
  const leanDirect = buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 }), false, { simpleMat: true, agxOnly: true });
  assert.ok(leanDirect.length <= 9000, `Cold-boot startup shader must stay <= 9000 chars, got ${leanDirect.length}`);

  const ddgiStart = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('const DDGI_PI');
  const ddgiEnd = DDGI_SAMPLE_INCLUDE_WGSL.indexOf('@group(0) @binding(23)');
  const ddgiHelpers = DDGI_SAMPLE_INCLUDE_WGSL.slice(ddgiStart, ddgiEnd);

  // Kitchen-sink NON-SCATTER stack (exact Pipelines._desc order: ddgi -> clip -> lightmap -> sunVis -> contactShadows -> decals -> areaLights -> localProbes -> gbuf)
  const nonScatterStack = (code, useAreaLut = true) => injectGbufWgsl(
    injectLocalProbeWgsl(
      injectAreaLightWgsl(
        injectSurfaceDecalsWgsl(
          injectContactShadowWgsl(
            injectSunVisWgsl(
              injectLightmapWgsl(
                injectClipWgsl(
                  injectDdgiWgsl(code, ddgiHelpers),
                ),
              ),
            ),
          ),
        ),
        useAreaLut,
      ),
    ),
  );

  // Kitchen-sink SCATTER stack (exact Pipelines._desc order: ddgi -> clip -> lightmap -> lightExt -> sunVis -> contactShadows -> decals -> areaLights -> scatterSkyMap -> gbuf)
  const scatterStack = (code, useAreaLut = true) => injectGbufWgsl(
    injectScatterSkyMapWgsl(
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
    ),
  );

  // 4.6 + 4.2 defineMaterial cutout reading sceneAO, contactProximity, rainShelter + POM
  const masksCutoutMat = defineMaterial(({ float, vec3, uv }) => ({
    color: vec3(0.35, 0.55, 0.25).mul(sceneAO.mul(0.6).add(0.4)).mix(vec3(0.18, 0.14, 0.1), float(1).sub(contactProximity).mul(0.5)),
    roughness: float(0.65).sub(rainShelter.mul(0.2)),
    metallic: float(0.05),
    opacity: uv.x.add(0.25),
    height: uv.y.mul(0.03),
  }), { id: 'naga_s4_masks_cutout_pom', alphaCutoff: 0.4, bandLimit: true, relief: 'pom', heightUnits: 'metres' });

  const fieldMeshMasks = buildCustomFieldPbrWgsl(masksCutoutMat.fieldGraph.wgsl, 'mesh', {
    sunVisActive: true,
    contactShadowActive: true,
    heightUnits: 'metres',
    relief: 'pom',
    usesSurfaceMasks: true,
  });
  const fieldSkinnedMasks = buildCustomFieldPbrWgsl(masksCutoutMat.fieldGraph.wgsl, 'skinned', {
    sunVisActive: true,
    contactShadowActive: true,
    heightUnits: 'metres',
    relief: 'pom',
    usesSurfaceMasks: true,
  });
  const fieldScatterMasks = buildCustomFieldPbrWgsl(masksCutoutMat.fieldGraph.wgsl, 'scatter', {
    lightExtActive: true,
    sunVisActive: true,
    contactShadowActive: true,
    heightUnits: 'metres',
    usesSurfaceMasks: true,
  });

  const meshAll = nonScatterStack(PBR_MESH_WGSL, true);
  assert.ok(meshAll.includes('fn evalSurfLocalProbes('), 'non-scatter kitchen sink must include 4.3 evalSurfLocalProbes');
  assert.ok(meshAll.includes('struct G4GbufCutOut{') && meshAll.includes('0.6666667'), '4.2 G4GbufCutOut + 4.3 gb1.a=2/3 must compose cleanly');
  assert.ok(meshAll.includes('!hasVI&&G4_DDGI'), '4.5 !hasVI DDGI suppression must stay intact');

  const scatterAll = scatterStack(PBR_SCATTER_WGSL, true);
  assert.ok(scatterAll.includes('fn sampleScatterSkyVis('), 'scatter kitchen sink must include 4.7 sampleScatterSkyVis');
  assert.ok(scatterAll.includes('struct G4GbufCutOut{'), 'scatter kitchen sink must include 4.2 G4GbufCutOut');
  assert.equal(scatterAll.includes('fn evalSurfLocalProbes('), false, 'scatter must NOT inject 4.3 surface probes');

  const ssssMasksAll = injectSsssDiffWgsl(
    injectLocalProbeWgsl(
      injectAreaLightWgsl(
        injectSurfaceDecalsWgsl(
          injectContactShadowWgsl(
            injectSunVisWgsl(
              injectLightmapWgsl(
                injectClipWgsl(
                  injectDdgiWgsl(fieldMeshMasks, ddgiHelpers),
                ),
              ),
            ),
          ),
        ),
        true,
      ),
    ),
  );
  assert.ok(ssssMasksAll.includes('->G4SsssOut{') && ssssMasksAll.includes('sMask:vec4f'), '4.6 surfaceMasks + 4.3 localProbes + SSSS must compose');

  const shaders = [
    ['PBR_MESH_WGSL (4.2+4.3+4.5+6+7, area LUT)', meshAll],
    ['PBR_MESH_WGSL (4.2+4.3+4.5+6+7, area analytic)', nonScatterStack(PBR_MESH_WGSL, false)],
    ['PBR_MESH_SKINNED_WGSL (4.2+4.3+4.5+6+7)', nonScatterStack(PBR_MESH_SKINNED_WGSL, true)],
    ['PBR_MESH_CULLED_WGSL (4.2+4.3+4.5+6+7)', nonScatterStack(PBR_MESH_CULLED_WGSL, true)],
    ['defineMaterial cutout+POM+4.6 surfaceMasks mesh (all + 4.3 + 4.2 + 6.6)', nonScatterStack(fieldMeshMasks, true)],
    ['defineMaterial cutout+POM+4.6 surfaceMasks skinned (all + 4.3 + 4.2 + 6.6)', nonScatterStack(fieldSkinnedMasks, true)],
    ['SSSS + 4.6 surfaceMasks + 4.3 localProbes + 6.3 + 7.1 + 7.2', ssssMasksAll],
    ['PBR_SCATTER_WGSL (4.2+4.5+4.7+6+7)', scatterAll],
    ['PBR_SCATTER_DIRECT_WGSL (4.2+4.7+7.1+7.2)', injectScatterSkyMapWgsl(injectAreaLightWgsl(injectSurfaceDecalsWgsl(PBR_SCATTER_DIRECT_WGSL), true))],
    ['LEAF_SCATTER_WGSL (4.2+4.7+6.3+7.2)', injectScatterSkyMapWgsl(injectSurfaceDecalsWgsl(injectContactShadowWgsl(LEAF_SCATTER_WGSL)))],
    ['defineMaterial cutout+4.6 surfaceMasks scatter (4.2+4.7+6+7)', scatterStack(fieldScatterMasks, true)],
    ['DDGI_TRACE_CASCADE_WGSL (4.4 ray-scene parity)', DDGI_TRACE_CASCADE_WGSL],
    ['DDGI_BLEND_CASCADE_WGSL', DDGI_BLEND_CASCADE_WGSL],
    ['PATHTRACE_WGSL (4.4 ray-scene parity)', PATHTRACE_WGSL],
    ['PATHTRACE_PROBES_WGSL (4.4 ray-scene parity)', PATHTRACE_PROBES_WGSL],
    ['BAKE_LIGHTING_WGSL (4.5 vertex radiosity + 4.6 cs_bake_masks)', BAKE_LIGHTING_WGSL],
    ['LOCAL_PROBE_COMPOSITE_WGSL (4.3 G-buffer fallback)', LOCAL_PROBE_COMPOSITE_WGSL],
    ['COMPOSITE_AGX_WGSL (4.5 coded-alpha SSGI skip + 6.6 SSR)', COMPOSITE_AGX_WGSL],
    ['TAA_WGSL (4.5 coded-alpha SSGI skip + 6.6 SSR)', TAA_WGSL],
    ['GBUF_RESOLVE_WGSL (4.3 + 6.6)', GBUF_RESOLVE_WGSL],
    ['Lean direct startup shader', leanDirect],
  ];

  for (const [label, wgsl] of shaders) assert.ok(typeof wgsl === 'string' && wgsl.length > 0, `Combined shader ${label} must be non-empty`);
  if (!NAGA_LOADER) { t.skip('Optional local Naga 31.0.1 validator not present in this checkout'); return; }
  const { validateWgsl } = await import(`file://${NAGA_LOADER.replace(/\\/g, '/')}`);
  for (const [label, wgsl] of shaders) {
    const res = await validateWgsl(wgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 rejected ${label}: ${res.error ?? ''}`);
  }
});

test('Stage 4 combined WebGPU integration: ALL 6 Stage 4 features (4.2+4.3+4.4+4.5+4.6+4.7) + Stage 6 + Stage 7 active together with 0 fake-gpu errors, strict <=16 tex / <=8 storage, and 0 leaks', async () => {
  install();
  log.errors.length = 0;

  const r = new WebGpuCinemaRenderer({
    msaa: 4,
    shadows: true,
    shadowSize: 1024,
    sunCascades: 3,
    contactShadows: true,
    ssr: true,
    ssgi: true,
    gi: 'ddgi',
  });
  await r.init(canvas(320, 180), { width: 320, height: 180 });

  const s = createScene({
    preset: 'outdoor',
    sunDir: [0.35, 0.78, 0.52],
    sunIntensity: 3.4,
    ambientIntensity: 0.45,
  });

  // 4.6 defineMaterial reading sceneAO, contactProximity, rainShelter
  const maskFieldMat = defineMaterial(({ float, vec3 }) => ({
    color: vec3(0.45, 0.52, 0.42).mul(sceneAO.mul(0.5).add(0.5)).mix(vec3(0.15, 0.18, 0.12), float(1).sub(contactProximity).mul(0.6)),
    roughness: float(0.75).sub(rainShelter.mul(0.25)),
    metallic: float(0.05),
  }), { id: 's4_mask_field' });

  // 4.6 + 4.2 SSSS defineMaterial reading surfaceMasks under 4x MSAA
  const maskSsssMat = defineMaterial(({ float, vec3 }) => ({
    color: vec3(0.82, 0.62, 0.52).mul(sceneAO.mul(0.3).add(0.7)),
    roughness: float(0.45),
    metallic: float(0.0),
    sss: float(0.65),
  }), { id: 's4_mask_ssss', ssss: true, ssssRadius: 0.014, ssssStrength: 1.0 });

  // 4.3 4-texture defineMaterial that sheds surface probes cleanly and uses G-buffer fallback without dropping its shader
  const solid4 = makeSolidTex(170, 150, 130);
  const fourTexMat = defineMaterial(({ float, uv, sampleTexture }) => {
    const a = sampleTexture(uv, { texture: 't0' }).rgb;
    const b = sampleTexture(uv, { texture: 't1' }).rgb;
    const c = sampleTexture(uv, { texture: 't2' }).rgb;
    const d = sampleTexture(uv, { texture: 't3' }).rgb;
    return { color: a.add(b).add(c).add(d).mul(0.25), roughness: float(0.25), metallic: float(0.3) };
  }, {
    id: 's4_four_tex',
    textures: { t0: { source: solid4 }, t1: { source: solid4 }, t2: { source: solid4 }, t3: { source: solid4 } },
  });

  const mFloor = s.addMaterial({ color: '#8e8a80', roughness: 0.65 });
  const mRoof = s.addMaterial({ color: '#6b5e50', roughness: 0.7 });
  const mChrome = s.addMaterial({ color: '#e4e8ee', roughness: 0.06, metallic: 1.0 });
  const mCutout = s.addMaterial({ color: '#5fa34b', roughness: 0.6, alphaCutoff: 0.45, baseColorTexture: makeCutoutTex() });
  const mGroupA = s.addMaterial({ color: '#cc4433', roughness: 0.4 });
  const mGroupB = s.addMaterial({ color: '#3366cc', roughness: 0.4 });
  const mGrass = s.addMaterial({ color: '#4c8838', roughness: 0.68, alphaCutoff: 0.4, baseColorTexture: makeCutoutTex() });
  const mCanopy = s.addMaterial({ color: '#3b702e', roughness: 0.6 });

  // Floor + roof overhang (for 4.5 radiosity + 4.6 rainShelter/sceneAO/contactProximity + 4.7 scatterSkyMap)
  s.add('floor', geom.plane(16, 16, 4, 4), maskFieldMat, { pos: [0, 0, 0], isGround: true });
  s.add('roof', geom.bevelBox(5, 0.3, 5, 0.02), mRoof, { pos: [-2.5, 3.0, 0] });
  s.add('chrome_pillar', geom.bevelBox(1.0, 2.2, 1.0, 0.04), mChrome, { pos: [-1.5, 1.1, 0.5] });
  s.add('ssss_bust', geom.sphere(0.6, 12, 10), maskSsssMat, { pos: [1.5, 0.8, 0.8] });
  s.add('four_tex_box', geom.bevelBox(1.0, 1.0, 1.0, 0.03), fourTexMat, { pos: [3.2, 0.5, -1.0] });

  // 4.2 + 4.4 Vertex-coloured textured cutout panel
  const cutoutMesh = geom.plane(1.4, 1.4, 2, 2);
  const vc = cutoutMesh.positions.length / 3;
  cutoutMesh.colors = new Float32Array(vc * 4).fill(1);
  s.add('cutout_panel', cutoutMesh, mCutout, { pos: [0, 1.1, -1.8] });

  // 4.4 Multi-material grouped box
  const grpMesh = geom.bevelBox(1.0, 1.0, 1.0, 0.03);
  const halfIdx = Math.floor(grpMesh.indices.length / 6) * 3;
  s.add('grouped_box', grpMesh, [mGroupA, mGroupB], {
    pos: [0.4, 0.5, 2.0],
    groups: [
      { start: 0, count: halfIdx, materialIndex: 0 },
      { start: halfIdx, count: grpMesh.indices.length - halfIdx, materialIndex: 1 },
    ],
  });

  // 4.7 Two scatter layers: ground cover (receives sky map) + tall canopy (receiveSkyMap: false)
  const grassRecs = packCompactScatterFlat({
    count: 6,
    positions: new Float32Array([-3, 0, 0, -2, 0, 0.5, -1.5, 0, -0.5, 2.5, 0, 0, 3.2, 0, 0.5, 4.0, 0, -0.5]),
    scales: new Float32Array(6).fill(1),
    tints: new Float32Array([0.5, 0.8, 0.4, 0.6, 0.8, 0.3, 0.4, 0.7, 0.3, 0.5, 0.85, 0.4, 0.6, 0.8, 0.35, 0.45, 0.75, 0.35]),
    bends: new Float32Array(6).fill(0.35),
    seeds: new Float32Array([0.1, 0.25, 0.4, 0.55, 0.7, 0.85]),
  });
  const canopyRecs = packCompactScatterFlat({
    count: 2,
    positions: new Float32Array([-2.5, 4.2, 0, 2.5, 4.2, 0]),
    scales: new Float32Array([1.2, 1.2]),
  });
  s.addScatter('ground_grass', geom.plane(0.5, 0.5), mGrass, grassRecs, 6, { castShadow: true });
  s.addScatter('tall_canopy', geom.bevelBox(0.8, 0.8, 0.8, 0.04), mCanopy, canopyRecs, 2, { castShadow: false, receiveSkyMap: false });

  // Static lamp + 7.1 area light + 7.2 decal
  s.addLight({ pos: [-2.5, 2.4, 0], color: '#ffddaa', intensity: 14, range: 12, castShadow: true });
  s.addAreaLight({ shape: 'rect', pos: [0, 3.2, 1.5], direction: [0, -1, 0], width: 1.6, height: 0.9, color: '#fff0dd', intensity: 7, range: 12 });
  s.addDecal({ id: 'stone_mark', pos: [0, 0.05, 0], size: [2.0, 0.5, 2.0], color: '#aa4422', roughness: 0.8 });

  await r.setScene(s);
  await r.setGI('ddgi');

  // 4.5 + 4.6 Bake lighting + surface masks together on the live renderer
  const bakedLit = await r.bakeLighting({ samples: 8, bounces: 2, denoise: false, masks: { samples: 8, denoise: false } });
  assert.ok(bakedLit && bakedLit.entries.length > 0, '4.5+4.6 bakeLighting({ masks }) must produce entries');
  const floorObj = s.objects.find((o) => o.id === 'floor');
  assert.ok(floorObj.mesh.attributes instanceof Float32Array, '4.5 must populate floor mesh.attributes (vertexIrradiance)');
  assert.ok(floorObj.mesh.surfaceMasks instanceof Uint8Array, '4.6 must populate floor mesh.surfaceMasks simultaneously');

  // 4.3 Local reflection probes
  await r.setReflectionProbes([{ pos: [-1.5, 1.2, 0.5], boxMin: [-6, -1, -6], boxMax: [6, 5, 6], size: 32, intensity: 1.0 }]);
  await r.bakeReflectionProbes(CAM, 0);

  // 4.7 Top-down scatter sky map
  const skyMap = await r.bakeScatterSkyMap({ resolution: 16, samples: 8, groundHeight: 0 });
  assert.ok(skyMap && skyMap.data.length === 256, '4.7 bakeScatterSkyMap must produce 16x16 r8unorm map');
  const underRoof = sampleScatterSkyMap(skyMap, -2.5, 0);
  const openField = sampleScatterSkyMap(skyMap, 4.5, 0);
  assert.ok(openField - underRoof > 0.25, `4.7 sky map must darken under roof (${underRoof.toFixed(2)}) vs open field (${openField.toFixed(2)})`);

  await r.whenReady();
  for (let k = 0; k < 2; k++) { r.render(CAM, 0.05 * k, { force: true }); await r.whenReady(); }
  log.calls.length = 0;
  log.errors.length = 0;
  r.render({ ...CAM, eye: [0.2, 3.2, 9.5] }, 0.2, { force: true });

  // Verify 0 fake-gpu errors and strict WebGPU 1.0 baseline slot budgets on EVERY drawn pipeline
  assert.deepEqual(log.errors, [], `Stage 4 combined 4x MSAA fake-gpu errors: ${log.errors.join('; ')}`);

  const drawnPipes = new Set();
  for (const call of log.calls) {
    if (call.pipeline) drawnPipes.add(call.pipeline);
  }
  assert.ok(drawnPipes.size > 0, 'Combined frame must execute render pipelines');
  for (const pipe of drawnPipes) {
    const res = countPipelineResources(pipe);
    assert.ok(res.fragTextures <= 16, `Fragment sampled textures (${res.fragTextures}) must stay <= 16 WebGPU 1.0 limit`);
    assert.ok(res.fragStorage <= 8, `Fragment storage buffers (${res.fragStorage}) must stay <= 8 WebGPU 1.0 limit`);
    assert.ok(res.fragUniforms <= 12, `Fragment uniform buffers (${res.fragUniforms}) must stay <= 12 WebGPU 1.0 limit`);
  }

  // Verify ordinary opaque PBR binds @group(3) 12..13 (4.3 probes) alongside 8 (cs), 9..10 (areaLights), 11 (decals), and NEVER 14..15
  const opaqueDraws = log.calls.filter((c) => c.pass?.label === 'hdr-opaque' && (c.kind === 'drawIndexed' || c.kind === 'drawIndexedIndirect'));
  const probeDraw = opaqueDraws.find((c) => {
    const b = new Set((c.groups[3]?.entries ?? []).map((e) => e.binding));
    return b.has(8) && b.has(9) && b.has(10) && b.has(11) && b.has(12) && b.has(13) && !b.has(14);
  });
  assert.ok(probeDraw, 'Ordinary PBR mesh must bind @group(3) 8, 9..10, 11, and 12..13 (localProbes) without 14..15');

  // Verify scatter draws bind @group(3) 14..15 (4.7 scatterSkyMap) with active vs disabled buffer for receiveSkyMap: false, and NEVER 12..13
  const scatterDraws = opaqueDraws.filter((c) => c.kind === 'drawIndexedIndirect');
  assert.ok(scatterDraws.length >= 2, `Expected >= 2 scatter layer draws, got ${scatterDraws.length}`);
  const scatterSkyBufs = new Set();
  for (const sc of scatterDraws) {
    const bMap = new Map((sc.groups[3]?.entries ?? []).map((e) => [e.binding, e.resource]));
    assert.equal(bMap.has(12), false, 'Scatter draw must NEVER bind @binding(12) localProbes');
    assert.equal(bMap.has(13), false, 'Scatter draw must NEVER bind @binding(13) localProbes');
    assert.ok(bMap.has(14) && bMap.has(15), 'Scatter draw must bind @binding(14..15) scatterSkyMap');
    scatterSkyBufs.add(bMap.get(15)?.buffer);
  }
  assert.equal(scatterSkyBufs.size, 2, 'receiveSkyMap:true and receiveSkyMap:false scatter layers must bind distinct active vs disabled @binding(15) uniform buffers');

  // Switch to 1x MSAA + TAA with everything still active
  await r.setMsaaCount(1);
  await r.setTAA(true);
  await r.whenReady();
  r.render(CAM, 0.35, { force: true });
  r.render(CAM, 0.4, { force: true });
  assert.deepEqual(log.errors, [], `Stage 4 combined 1x MSAA + TAA fake-gpu errors: ${log.errors.join('; ')}`);

  // Verify clean disposal of Stage 4 GPU resources
  const skyGpuRef = r._scatterSkyGpu;
  r.dispose();
  assert.equal(skyGpuRef?.disposed, true, 'dispose() must destroy scatterSkyGpu resources with 0 leaks');
  assert.equal(r._scatterSkyGpu, null);
  assert.equal(r._localProbesActive, false);
  assert.equal(r._scatterSkyActive, false);
});

test('Stage 4 combined .g4pack v1 round-trip + Software parity: Section 10 (4.5 irradiance + sunLayers + 4.6 surfaceMasks) AND 4.7 scatterSkyMap + receiveSkyMap:false coexist cleanly', async () => {
  const s = createScene({
    preset: 'outdoor',
    sunDir: [0.4, 0.8, 0.45],
    sunIntensity: 3.0,
    ambientIntensity: 0.5,
  });

  const maskMat = defineMaterial(({ float, vec3 }) => ({
    color: vec3(0.4, 0.6, 0.4).mul(sceneAO.mul(0.5).add(0.5)).mix(vec3(0.2, 0.15, 0.1), float(1).sub(contactProximity).mul(0.4)),
    roughness: float(0.7).sub(rainShelter.mul(0.2)),
    metallic: float(0.0),
  }), { id: 'pack_s4_mask_mat' });
  const mRoof = s.addMaterial({ color: '#706050', roughness: 0.7 });
  const mGrass = s.addMaterial({ color: '#559944', roughness: 0.7 });

  s.add('ground', geom.plane(12, 12, 4, 4), maskMat, { pos: [0, 0, 0], isGround: true });
  s.add('canopy_roof', geom.bevelBox(4, 0.3, 4, 0.02), mRoof, { pos: [-2.5, 2.5, 0] });
  s.add('post', geom.bevelBox(0.8, 1.5, 0.8, 0.02), mRoof, { pos: [1.5, 0.75, 0] });

  const grassRecs = packCompactScatterFlat({
    count: 4,
    positions: new Float32Array([-2.5, 0, 0, -2.0, 0, 0.4, 3.0, 0, 0, 3.5, 0, 0.4]),
    scales: new Float32Array(4).fill(1),
  });
  const tallRecs = packCompactScatterFlat({
    count: 1,
    positions: new Float32Array([-2.5, 3.5, 0]),
    scales: new Float32Array([1]),
  });
  s.addScatter('low_grass', geom.bevelBox(0.3, 0.4, 0.3, 0.02), mGrass, grassRecs, 4);
  s.addScatter('tall_crown', geom.bevelBox(0.6, 0.6, 0.6, 0.02), mGrass, tallRecs, 1, { receiveSkyMap: false });

  // Bake 4.5 (with 2 switchable sun layers) + 4.6 (surface masks) + 4.7 (scatterSkyMap)
  const bakedLighting = await bakeLighting(s, {
    backend: 'cpu',
    samples: 12,
    bounces: 2,
    denoise: false,
    sunDirections: [[0.5, 0.7, 0.5], [-0.5, 0.7, 0.5]],
    masks: { samples: 12, denoise: false },
  });
  const extraMasks = await bakeSurfaceMasks(s, { backend: 'cpu', samples: 12, denoise: false });
  assert.ok(extraMasks.entries.length > 0);
  const scatterSkyMap = await bakeScatterSkyMap(s, { resolution: 16, samples: 12, groundHeight: 0 });
  s.scatterSkyMap = scatterSkyMap;

  const snap = await bakeSceneSnapshot(s, { bakedLighting, scatterSkyMap, compress: true });
  const info = inspectSceneSnapshot(snap.bytes);
  assert.equal(info.version, G4PACK_VERSION, 'G4PACK_VERSION must remain 1');
  assert.equal(info.version, 1, 'G4PACK_VERSION must be exactly 1');
  assert.ok(info.sections.some((sec) => sec.kind === G4PACK_SECTION.BAKED_LIGHTING), '.g4pack must include Section 10 BAKED_LIGHTING');
  assert.ok(info.sections.some((sec) => sec.kind === G4PACK_SECTION.SCATTER_SLAB), '.g4pack must include Section 7 SCATTER_SLAB');

  const loaded = await loadSceneSnapshot(snap.bytes);

  // Verify 4.5 + 4.6 round-trip
  assert.ok(loaded.bakedLighting, 'Loaded snapshot must restore bakedLighting');
  assert.equal(loaded.bakedLighting.sunDirections.length, 2, 'Loaded snapshot must preserve baked sunDirections');
  const loadedGround = loaded.scene.objects.find((o) => o.id === 'ground');
  assert.ok(loadedGround?.mesh?.attributes instanceof Float32Array, 'Loaded ground must restore mesh.attributes (4.5)');
  assert.ok(loadedGround?.mesh?.surfaceMasks instanceof Uint8Array, 'Loaded ground must restore mesh.surfaceMasks (4.6)');
  const origGround = s.objects.find((o) => o.id === 'ground');
  assert.deepEqual(Array.from(loadedGround.mesh.surfaceMasks), Array.from(origGround.mesh.surfaceMasks), '4.6 surfaceMasks bytes must round-trip bit-exact');

  // Verify 4.7 round-trip
  assert.ok(loaded.scene.scatterSkyMap, 'Loaded snapshot must restore scene.scatterSkyMap (4.7)');
  assert.equal(loaded.scene.scatterSkyMap.width, scatterSkyMap.width);
  assert.equal(loaded.scene.scatterSkyMap.height, scatterSkyMap.height);
  assert.deepEqual(Array.from(loaded.scene.scatterSkyMap.bounds), scatterSkyMap.bounds);
  assert.deepEqual(Array.from(loaded.scene.scatterSkyMap.data), Array.from(scatterSkyMap.data), '4.7 scatterSkyMap texels must round-trip bit-exact');
  const loadedCrown = loaded.scene.scatterLayers.find((sl) => sl.id === 'tall_crown');
  assert.equal(loadedCrown?.receiveSkyMap, false, '4.7 receiveSkyMap:false must survive .g4pack round-trip');

  // Re-attach defineMaterial() after .g4pack load and verify Software renders 4.5 vertexIrradiance + 4.6 surfaceMasks + 4.7 scatterSkyMap cleanly
  loadedGround.material = maskMat;
  const sw = renderSoftware(
    loaded.scene,
    { eye: [0, 3.5, 9], target: [0, 0.4, 0], fovDeg: 48 },
    { width: 64, height: 48 },
  );
  assert.equal(sw.rgba.length, 64 * 48 * 4);
  let nonZero = 0;
  for (let i = 0; i < sw.rgba.length; i += 4) {
    if (sw.rgba[i] + sw.rgba[i + 1] + sw.rgba[i + 2] > 0) nonZero++;
  }
  assert.ok(nonZero > 100, 'Software renderer must render combined Stage 4 scene with non-black pixels');
});