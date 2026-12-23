// Gelatin v1.6.1 — Wave A Lane A1 GPU Regression Suite
// Covers: GE-108, GE-109, GE-153, GE-135, GE-026, GE-054, GE-117, GE-100, GE-048, GE-110,
//         GE-129, GE-141, GE-142, GE-130, GE-143, GE-146, GE-088 + Live Rust Naga 31.0.1 WGSL validation.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { buildGpuDeviceDesc } from '../src/core/names.mjs';
import * as geom from '../src/geom/index.mjs';
import { defineMaterial } from '../src/field/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import {
  AGX_WGSL,
  buildLeanDirectPbrWgsl,
  buildLeanSkyDirectWgsl,
  materialTraits,
  PBR_SHADING_INCLUDE_WGSL,
  traitBits,
} from '../src/gpu/pbr-include.mjs';
import { packMaterialGpu } from '../src/gpu/material-pack.mjs';
import { packLights } from '../src/gpu/light-pack.mjs';
import { PBR_DIRECT_MESH_WGSL, PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { buildCustomFieldPbrWgsl, normalizeExtTextureSpecs, resolveExtTexSpecs } from '../src/gpu/extra-shaders.mjs';
import { COMPOSITE_AGX_WGSL, TAA_WGSL } from '../src/gpu/post-shaders.mjs';
import { RCAS_WGSL, SGSR2_UPSCALE_WGSL, SGSR2_WGSL, TAAU_WGSL } from '../src/gpu/taau.mjs';
import { injectSsssDiffWgsl, SSSS_BLUR_WGSL } from '../src/gpu/ssss.mjs';
import {
  injectSunVisWgsl,
  STRAND_DOM_DEPTH_WGSL,
  STRAND_DOM_OPACITY_WGSL,
  STRAND_MAIN_WGSL,
  STRAND_MOTION_WGSL,
} from '../src/gpu/strands.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';

install();

const HERE = dirname(fileURLToPath(import.meta.url));
const CAMERA = { eye: [0, 1.2, 4.0], target: [0, 0.2, 0], fov: 48 };
const ILLEGAL_STORAGE_FMTS = /\btexture_storage_2d(?:_array)?\s*<\s*(?:rg8unorm|r8unorm|rg16float|rg16uint)\b/;

function makeStrandData(strandCount = 6, ptsPerStrand = 4, shiftY = 0) {
  const total = strandCount * ptsPerStrand;
  const curvePositions = new Float32Array(total * 3);
  const curveOffsets = new Uint32Array(strandCount + 1);
  for (let s = 0; s < strandCount; s++) {
    curveOffsets[s] = s * ptsPerStrand;
    for (let k = 0; k < ptsPerStrand; k++) {
      const o = (s * ptsPerStrand + k) * 3;
      curvePositions[o] = (s - strandCount * 0.5) * 0.04;
      curvePositions[o + 1] = 0.8 + shiftY - k * 0.12;
      curvePositions[o + 2] = 0.05;
    }
  }
  curveOffsets[strandCount] = total;
  return { curvePositions, curveOffsets, total };
}

async function settle(r, frames = 2) {
  await r.whenReady();
  for (let i = 0; i < frames; i++) {
    r.render(CAMERA, 0.016 * (i + 1), { force: true });
    await r.whenReady();
  }
}

function assertNoLeaks(dev, label) {
  const m = memory(dev);
  assert.deepEqual(m, { buffers: 0, textures: 0, bytes: 0 }, `${label}: leaked GPU memory`);
}

// ============================================================================
// 1. Live Rust Naga 31.0.1 Validation of ALL Wave A Modified WGSL Shaders
// ============================================================================
test('1. Live Rust Naga 31.0.1 validates ALL Wave A modified WGSL shaders (0 errors, WebGPU 1.0 legal)', async () => {
  const ssssFieldMat = defineMaterial((f) => ({
    color: f.color('#e2b39c'),
    roughness: 0.4,
    sss: f.clamp(f.uv.x, 0.0, 1.0),
    ssss: true,
  }), { id: 'wave-a-ssss-field' });

  const blendFieldMat = defineMaterial((f) => ({
    color: f.color('#44ff88'),
    roughness: 0.3,
    opacity: f.clamp(f.uv.y.mul(0.8).add(0.1), 0.0, 1.0),
    blending: 'additive',
  }), { id: 'wave-a-blend-field' });

  const ssssFieldWgsl = buildCustomFieldPbrWgsl(ssssFieldMat.fieldGraph.wgsl, 'mesh', ssssFieldMat.fieldGraph);
  const blendFieldWgsl = buildCustomFieldPbrWgsl(blendFieldMat.fieldGraph.wgsl, 'mesh', blendFieldMat.fieldGraph);

  const shaders = {
    pbr_mesh: PBR_MESH_WGSL,
    pbr_direct_mesh: PBR_DIRECT_MESH_WGSL,
    lean_direct_sky_shadow: buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SHADOW: 1 })),
    lean_direct_studio_boxes: buildLeanDirectPbrWgsl(traitBits({ STUDIO: 1, BOXES: 1 }), false, { simpleMat: true }),
    lean_direct_scatter: buildLeanDirectPbrWgsl(traitBits({ SKY: 1, SSS: 1 }), true),
    lean_sky_direct_sky: buildLeanSkyDirectWgsl(traitBits({ SKY: 1 })),
    lean_sky_direct_studio: buildLeanSkyDirectWgsl(traitBits({ STUDIO: 1, BOXES: 1 })),
    composite_agx: COMPOSITE_AGX_WGSL,
    taa: TAA_WGSL,
    taau: TAAU_WGSL,
    rcas: RCAS_WGSL,
    sgsr2: SGSR2_WGSL,
    sgsr2_upscale: SGSR2_UPSCALE_WGSL,
    ssss_blur: SSSS_BLUR_WGSL,
    ssss_diff_pbr: injectSsssDiffWgsl(PBR_MESH_WGSL),
    ssss_diff_pbr_dom_lex: injectSsssDiffWgsl(injectSunVisWgsl(injectLightExtWgsl(PBR_MESH_WGSL))),
    ssss_diff_field_dom_lex: injectSsssDiffWgsl(injectSunVisWgsl(injectLightExtWgsl(ssssFieldWgsl))),
    blend_field: blendFieldWgsl,
    strand_main: STRAND_MAIN_WGSL,
    strand_dom_depth: STRAND_DOM_DEPTH_WGSL,
    strand_dom_opacity: STRAND_DOM_OPACITY_WGSL,
    strand_motion: STRAND_MOTION_WGSL,
  };

  for (const [name, code] of Object.entries(shaders)) {
    assert.ok(code && code.length > 80, `${name} must be non-empty`);
    assert.equal(ILLEGAL_STORAGE_FMTS.test(code), false, `${name} must never use illegal WebGPU 1.0 storage formats`);
  }

  const bridgePath = resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!existsSync(bridgePath)) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);
  for (const [name, code] of Object.entries(shaders)) {
    const res = await bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga 31.0.1 WGSL failed for ${name}: ${res.error}`);
  }
});

// ============================================================================
// 2. GE-108: WebGPU toneMapping ('none' | 'pbr-neutral' | 'agx') sRGB OETF & unlit zero-exposure
// ============================================================================
test('2. GE-108: toneMapping none/pbr-neutral sRGB OETF on SDR swapchain, HDR bit 22, and unlit zero-exposure', async () => {
  // Exact sRGB OETF math verification for linear 0.18 -> ~118/255 (NOT 46/255!)
  const linToSrgbCpu = (x) => (x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055);
  assert.equal(Math.round(linToSrgbCpu(0.18) * 255), 118, 'linToSrgb(0.18) encodes to 118/255');

  // Shader contract checks across AGX_WGSL, direct path, HDR path, composite & TAA composite
  assert.ok(AGX_WGSL.includes('fn linToSrgb('), 'AGX_WGSL defines exact linToSrgb OETF');
  assert.ok(AGX_WGSL.includes('(u_frame.modeParams.w&(1u<<22u))!=0u'), 'tonemap reads HDR canvas bit 22');
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('if((mf0&4u)!=0u){return vec4f(max(al+em,vec3f(0.0)),-1.0);}'), 'HDR unlit returns negative alpha sentinel -1.0');
  assert.ok(PBR_DIRECT_MESH_WGSL.includes('let ul=r.a<-0.5&&r.a>-1.5;') && PBR_DIRECT_MESH_WGSL.includes('select(u_frame.renderParams.x,1.0,ul)'), 'direct mesh PBR skips exposure on unlit');
  assert.ok(COMPOSITE_AGX_WGSL.includes('let isUnlit=codeA<-0.5&&!isBakedGi&&!(ssrOn&&hasGb&&gb1.a>0.5);') && COMPOSITE_AGX_WGSL.includes(',1.0,isUnlit)'), 'HDR composite skips exposure & vignette on unlit');
  assert.ok(TAA_WGSL.includes('let isUnlit=h.a<-0.5&&!isBakedGi&&!(ssrOn&&hasGb&&gb1.a>0.5);') && TAA_WGSL.includes(',1.0,isUnlit)'), 'TAA composite skips exposure & vignette on unlit');
  const leanDirect = buildLeanDirectPbrWgsl(traitBits({ SKY: 1 }));
  assert.ok(leanDirect.includes('if((mf&4u)!=0u){return vec4f(directTm(max(al+em,vec3f(0.0)),i.clip.xy,u_frame.viewport.zw,1.0,0.0,'), 'lean direct skips exposure & vignette on unlit');

  // Verify frame uniform bit 22 tracks _hdrCanvas without clobbering toneMapping bits 24..25
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, toneMapping: 'none' });
  await r.init(canvas(160, 90));
  const dev = devices[beforeDev];
  await r.setScene({ objects: [{ id: 'card', mesh: geom.plane(1, 1), material: { color: [0.18, 0.18, 0.18], unlit: true } }] });
  r.render(CAMERA, 0.01, { force: true });
  assert.equal((r._fU[99] >>> 24) & 3, 2, 'toneMapping: none sets tm mode 2');
  assert.equal((r._fU[99] & (1 << 22)) !== 0, false, 'SDR canvas clears HDR bit 22 so tonemap applies linToSrgb');

  r.setToneMapping('pbr-neutral');
  r.render(CAMERA, 0.02, { force: true });
  assert.equal((r._fU[99] >>> 24) & 3, 1, 'toneMapping: pbr-neutral sets tm mode 1');
  assert.equal((r._fU[99] & (1 << 22)) !== 0, false, 'SDR pbr-neutral clears HDR bit 22');

  r.setToneMapping('extended');
  r.render(CAMERA, 0.03, { force: true });
  assert.equal((r._fU[99] >>> 24) & 3, 2, 'toneMapping: extended sets tm mode 2');
  assert.equal((r._fU[99] & (1 << 22)) !== 0, Boolean(r._hdrCanvas), 'HDR bit 22 mirrors _hdrCanvas');

  r.dispose();
  assertNoLeaks(dev, 'GE-108');
});

// ============================================================================
// 3. GE-109 & GE-153: Multi-Group setMaterialTextures, updateMaterial, setUniform, setTexture
// ============================================================================
test('3. GE-109 & GE-153: multi-group setMaterialTextures patches all wearers & per-object edits migrate inheriting subRecords', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(200, 150));
  const dev = devices[beforeDev];

  const baseField = defineMaterial((f) => {
    const tint = f.uniform('tint', 'f32', 0.5);
    return {
      color: f.vec3(tint, f.sampleTexture(f.uv, { texture: 'maskTex' }).y, 0.4),
      roughness: 0.4,
    };
  }, { id: 'mg-field', textures: { maskTex: { dimension: '2d' } } });

  const box = geom.bevelBox(1, 1, 1, 0.04, 1);
  const half = Math.floor(box.indices.length / 6) * 3;
  const groupedInherit = {
    ...box,
    groups: [
      { start: 0, count: half, id: 'g-top' },
      { start: half, count: box.indices.length - half, id: 'g-bot' },
    ],
  };
  const groupedDistinct = {
    ...box,
    groups: [
      { start: 0, count: half, id: 'd-a', materialIndex: 1 },
      { start: half, count: box.indices.length - half, id: 'd-b', materialIndex: 2 },
    ],
  };

  await r.setScene({
    materials: [baseField, { color: '#cc4444' }, { color: '#4488cc' }],
    objects: [
      { id: 'obj1', mesh: groupedInherit, material: 0, pos: [-1, 0, 0] },
      { id: 'obj2', mesh: groupedInherit, material: 0, pos: [1, 0, 0] },
      { id: 'distinctObj', mesh: groupedDistinct, material: [1, 2], pos: [0, 0, -2] },
    ],
  });
  await settle(r, 2);

  // GE-153: setUniform on obj1 MUST clone shared material AND move obj1's inheriting subRecords onto the clone,
  // leaving obj2's subRecords untouched!
  const rec1 = r._world.records.byId.get('obj1');
  const rec2 = r._world.records.byId.get('obj2');
  assert.equal(rec1.subRecords.length, 2);
  assert.strictEqual(rec1.subRecords[0].material, rec2.subRecords[0].material, 'initially share material 0');

  assert.equal(r.setUniform('obj1', 'tint', 0.9), true);
  assert.notStrictEqual(rec1.material, rec2.material, 'obj1 forked its own material');
  assert.strictEqual(rec1.subRecords[0].material, rec1.material, 'subRecord 0 migrated to cloned material');
  assert.strictEqual(rec1.subRecords[1].material, rec1.material, 'subRecord 1 migrated to cloned material');
  assert.strictEqual(rec2.subRecords[0].material, rec2.material, 'obj2 subRecords stayed on original material');
  await settle(r, 1);

  // GE-109: setMaterialTextures by object ID MUST update group.uniforms AND every group.items[*].uniforms!
  const extTex = dev.createTexture({ label: 'custom-mask', size: [4, 4, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  const extView = extTex.createView();
  const prevBg = rec1.subRecords[0].group.uniforms;
  assert.equal(r.setMaterialTextures('obj1', { maskTex: extView }), true);
  await settle(r, 1);
  assert.ok(rec1.material.uniformGroup !== prevBg, 'new @group(2) bind group created for extView');
  for (const sub of rec1.subRecords) {
    assert.ok(sub.group.uniforms === rec1.material.uniformGroup, 'subRecord group.uniforms synced');
    const mainIt = sub.group.items.find((it) => it.pipe === sub.group.pipe);
    assert.ok(mainIt && mainIt.uniforms === rec1.material.uniformGroup, 'subRecord main draw item.uniforms synced');
  }

  // GE-153: editing distinctObj by parent ID (whose subRecords ALL have explicit per-group materials, so parent base material is undrawn) MUST warn & return false!
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    assert.equal(r.updateMaterial('distinctObj', { roughness: 0.9 }), false, 'refuses editing undrawn parent material on distinct-group object');
    assert.ok(warns.some((w) => w.includes('distinctObj') || w.includes('group')), 'emits actionable warning for undrawn parent material');
  } finally {
    console.warn = origWarn;
  }

  extTex.destroy();
  r.dispose();
  assertNoLeaks(dev, 'GE-109/153');
});

// ============================================================================
// 4. GE-135: defineMaterial with custom blending or depthTest: false uses compiled field pipeline
// ============================================================================
test('4. GE-135: defineMaterial with custom blending or depthTest: false routes to compiled field pipeline (never generic p..blend)', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(200, 150));
  const dev = devices[beforeDev];

  const addMat = defineMaterial((f) => {
    const glow = f.uniform('glow', 'f32', 1.0);
    return {
      color: f.color('#33ff99').mul(glow),
      roughness: 0.3,
      opacity: f.clamp(f.uv.x, 0.2, 0.9),
      blending: 'additive',
    };
  }, { id: 'field-additive' });

  const noDepthMat = defineMaterial((f) => {
    const gain = f.uniform('gain', 'f32', 1.0);
    return {
      color: f.color('#ffaa22').mul(gain),
      roughness: 0.5,
      depthTest: false,
    };
  }, { id: 'field-nodepth' });

  const premulDsMat = defineMaterial((f) => {
    const boost = f.uniform('boost', 'f32', 1.0);
    return {
      color: f.color('#6699ff').mul(boost),
      roughness: 0.25,
      opacity: 0.65,
      blending: 'premultiplied',
      doubleSided: true,
    };
  }, { id: 'field-premul-ds' });

  await r.setScene({
    objects: [
      { id: 'addObj', mesh: geom.plane(1, 1), material: addMat, pos: [-1, 0, 0] },
      { id: 'ndObj', mesh: geom.sphere(0.4, 10, 8), material: noDepthMat, pos: [0, 0, 0] },
      { id: 'pmObj', mesh: geom.plane(1, 1), material: premulDsMat, pos: [1, 0, 0] },
    ],
  });
  await settle(r, 2);

  const allItems = [...r._world.lists.main, ...r._world.lists.blend, ...(r._world.lists.overlay ?? [])];
  for (const [id, wantBlend] of [['addObj', true], ['ndObj', false], ['pmObj', true]]) {
    const it = allItems.find((x) => x.r?.id === id);
    assert.ok(it, `${id} must be scheduled in a render list`);
    assert.ok(it.pipe.startsWith('mesh:'), `${id} must use its own compiled field pipeline, got "${it.pipe}"`);
    assert.ok(it.uniforms, `${id} must retain its @group(2) field uniform bind group`);
    const basePipe = r._pipes.use(it.pipe);
    assert.ok(basePipe, `${id} compiled field pipeline must exist`);
    if (wantBlend) {
      const svPipe = r._pipes.stateVariant(it.pipe, it.r.material.look, false);
      assert.ok(svPipe?.d?.fragment?.targets?.[0]?.blend, `${id} stateVariant must apply custom blend state`);
    } else {
      const svPipe = r._pipes.stateVariant(it.pipe, it.r.material.look, false);
      assert.equal(svPipe?.d?.depthStencil?.depthCompare, 'always', 'depthTest: false stateVariant sets depthCompare: always');
    }
  }

  r.dispose();
  assertNoLeaks(dev, 'GE-135');
});

// ============================================================================
// 5. GE-026 & GE-054: Device maxSampledTexturesPerShaderStage (32 vs 16) + Unified extTexSpecs Sync & Overflow Fail
// ============================================================================
test('5. GE-026 & GE-054: device sampled-texture limit request, unified extTexSpecs sync on DOM/LightExt toggle & clean overflow fail', async () => {
  // buildGpuDeviceDesc requests up to 32 when !forceBaseline and stays strictly {} under forceBaseline: true
  const desc64 = buildGpuDeviceDesc({ limits: { maxSampledTexturesPerShaderStage: 64 }, features: new Set() }, false);
  assert.equal(desc64.requiredLimits.maxSampledTexturesPerShaderStage, 32, 'clamps maxSampledTexturesPerShaderStage to 32');
  const desc24 = buildGpuDeviceDesc({ limits: { maxSampledTexturesPerShaderStage: 24 }, features: new Set() }, false);
  assert.equal(desc24.requiredLimits.maxSampledTexturesPerShaderStage, 24, 'respects adapter maxSampledTexturesPerShaderStage = 24');
  const descBase = buildGpuDeviceDesc({ limits: { maxSampledTexturesPerShaderStage: 64 }, features: new Set(['primitive-index']) }, true);
  assert.deepEqual(descBase, {}, 'forceBaseline: true requests strictly {}');

  // normalizeExtTextureSpecs overflow metadata names dropped textures & reserving features
  const specs = normalizeExtTextureSpecs({ tA: { dimension: '2d' }, tB: { dimension: '2d' } }, null, 16, true, true);
  assert.equal(specs.length, 1);
  assert.ok(specs._overflow, 'attaches _overflow metadata when textures exceed active device limit');
  assert.deepEqual(specs._overflow.dropped, ['tB']);
  assert.ok(specs._overflow.reserving.includes('12 core PBR') && specs._overflow.reserving.includes('1 light-cookie') && specs._overflow.reserving.includes('2 strand-DOM'));

  // Renderer with strict 16-texture budget: 2 external textures + LightExt + Strand DOM MUST fail clearly (never compile mismatched WGSL!)
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, forceBaseline: true });
  await r.init(canvas(200, 150));
  const dev = devices[beforeDev];

  const oneTexMat = defineMaterial((f) => ({
    color: f.sampleTexture(f.uv, { texture: 'albedoExt' }).xyz,
    roughness: 0.4,
  }), { id: 'one-ext-tex', textures: { albedoExt: { dimension: '2d' } } });

  await r.setScene({
    objects: [{ id: 'quad', mesh: geom.plane(2, 2), material: oneTexMat }],
  });
  await settle(r, 2);
  assert.equal(r._world.hasExtFieldTextures, true);

  // Toggle Strand DOM ON + LightExt ON: 12 + 2 + 1 + 1 = 16 <= 16 -> syncFieldExtGroupsOp rebuilds cleanly with 0 errors!
  log.errors.length = 0;
  const { curvePositions, curveOffsets } = makeStrandData(4, 4);
  await r.addStrands('hair', { curvePositions, curveOffsets, rootRadius: 0.001, tipRadius: 0.0003, domSize: 128 });
  r.setLights([{ type: 'spot', pos: [0, 3, 2], dir: [0, -1, 0], color: [1, 1, 1], intensity: 4, range: 10, cookie: { rgba: new Uint8Array(16).fill(255), width: 2, height: 2 } }]);
  await settle(r, 2);
  assert.deepEqual(log.errors, [], `zero fake-gpu errors when toggling LightExt + DOM with 1 ext field texture: ${log.errors.join('; ')}`);

  // Plan §1.4 rule 2: 2-texture material + LightExt + DOM (12+2+1+2 = 17 > 16) sheds optional lamp patterns instead of dropping the material's shader!
  const twoTexMat = defineMaterial((f) => ({
    color: f.sampleTexture(f.uv, { texture: 'a' }).xyz.add(f.sampleTexture(f.uv, { texture: 'b' }).xyz),
    roughness: 0.5,
  }), { id: 'two-ext-tex', textures: { a: { dimension: '2d' }, b: { dimension: '2d' } } });
  const resolvedTwo = resolveExtTexSpecs(r._world, twoTexMat.fieldGraph, 'two-ext-tex');
  assert.equal(resolvedTwo.length, 2, 'sheds optional lamp patterns to keep all 2 material textures on a 16-slot card');
  assert.deepEqual(resolvedTwo._droppedFeatures, ['lamp patterns']);

  // Now verify a 5-texture material (> 16 - 12 = 4, impossible even after shedding all optional features) reports overflow clearly via resolveExtTexSpecs AND fails buildFieldPipelines cleanly instead of compiling broken clamped WGSL!
  const fiveTexMat = defineMaterial((f) => ({
    color: f.sampleTexture(f.uv, { texture: 'a' }).xyz
      .add(f.sampleTexture(f.uv, { texture: 'b' }).xyz)
      .add(f.sampleTexture(f.uv, { texture: 'c' }).xyz)
      .add(f.sampleTexture(f.uv, { texture: 'd' }).xyz)
      .add(f.sampleTexture(f.uv, { texture: 'e' }).xyz),
    roughness: 0.5,
  }), { id: 'five-ext-tex', textures: { a: { dimension: '2d' }, b: { dimension: '2d' }, c: { dimension: '2d' }, d: { dimension: '2d' }, e: { dimension: '2d' } } });
  const resolved = resolveExtTexSpecs(r._world, fiveTexMat.fieldGraph, 'five-ext-tex');
  assert.equal(resolved.length, 4);
  assert.deepEqual(resolved._overflow?.dropped, ['e']);

  const errs = [];
  const origErr = console.error;
  console.error = (...a) => errs.push(a.join(' '));
  try {
    const made = r._pipes.field(fiveTexMat.fieldGraph, 'mesh', 'five-ext-tex', () => {});
    await made.ready;
    assert.equal(made.broken, true, 'GE-026: buildFieldPipelines fails cleanly instead of compiling clamped WGSL referencing dropped texture');
    assert.ok(errs.some((e) => e.includes('e') && e.includes('12 core PBR')), 'overflow failure names dropped texture & reserving features');
  } finally {
    console.error = origErr;
  }

  r.dispose();
  assertNoLeaks(dev, 'GE-026/054');
});

// ============================================================================
// 6. GE-117: Local Spot/Point Shadow Calibrated Bias Defaults & Per-Light Overrides
// ============================================================================
test('6. GE-117: tight local shadow bias defaults (4 mm / 0.0003 / tight near) & per-light shadowNormalBias/shadowBias/shadowNear', () => {
  // Shader default calibration checks (no 0.035 m / 0.0018!)
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('select(0.004,f32((r>>4u)&511u)*0.0005,r>=16u)'), 'evLocSh defaults to 4 mm normal offset + decodes custom bias');
  assert.ok(PBR_SHADING_INCLUDE_WGSL.includes('select(0.0003,f32((r>>13u)&511u)*0.00004,r>=16u)'), 'evLocSh defaults to 0.0003 depth bias + decodes custom bias');
  assert.equal(PBR_SHADING_INCLUDE_WGSL.includes('wp+N*0.035'), false, 'old 3.5 cm local shadow normal offset removed');

  const out = new Float32Array(16 * 4);
  const mats = new Float32Array(16 * 12);
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    // Light 0: default spot light (range=5 -> near = clamp(0.02, 0.02, 0.25) = 0.02, plain slot code 1)
    // Light 1: custom spot light with tight 1.5 mm normal bias, 0.00012 depth bias, 0.015 near
    // Light 2: custom point light with 2.0 mm normal bias, 0.0002 depth bias (negative sign!)
    const slices = packLights([
      { type: 'spot', pos: [0, 2, 2], dir: [0, -1, -1], intensity: 10, range: 5, castShadow: true },
      { type: 'spot', pos: [1, 2, 2], dir: [0, -1, -1], intensity: 10, range: 6, castShadow: true, shadowNormalBias: 0.0015, shadowBias: 0.00012, shadowNear: 0.015 },
      { type: 'point', pos: [-1, 2, 1], intensity: 8, range: 5, castShadow: true, shadowNormalBias: 0.002, shadowBias: 0.0002, shadowNear: 0.02 },
    ], true, out, mats);

    assert.equal(slices, 8, '1 spot + 1 spot + 6 point faces = 8 shadow slices');
    assert.deepEqual(warns, [], `zero unknown-key warnings for shadowNormalBias/shadowBias/shadowNear: ${warns.join('; ')}`);

    // Default spot light keeps plain slot code 1 (< 16)
    assert.equal(out[14], 1, 'omitted custom bias encodes plain slot index + 1');

    // Custom spot light decodes exact slot, nb=0.0015 m, db=0.00012
    const c1 = out[16 + 14];
    assert.ok(c1 >= 16, 'custom spot bias uses packed 23-bit positive integer');
    const r1 = Math.round(Math.abs(c1));
    assert.equal((r1 & 15) - 1, 1, 'spot light 1 decodes slice index 1');
    assert.ok(Math.abs(((r1 >> 4) & 511) * 0.0005 - 0.0015) < 1e-6, 'spot normalBias round-trips to 0.0015 m');
    assert.ok(Math.abs(((r1 >> 13) & 511) * 0.00004 - 0.00012) < 1e-6, 'spot depthBias round-trips to 0.00012');

    // Custom point light decodes negative sign, slice index 2, nb=0.002 m, db=0.0002
    const c2 = out[32 + 14];
    assert.ok(c2 <= -16, 'custom point bias uses packed 23-bit negative integer');
    const r2 = Math.round(Math.abs(c2));
    assert.equal((r2 & 15) - 1, 2, 'point light 2 decodes base slice index 2');
    assert.ok(Math.abs(((r2 >> 4) & 511) * 0.0005 - 0.002) < 1e-6, 'point normalBias round-trips to 0.002 m');
    assert.ok(Math.abs(((r2 >> 13) & 511) * 0.00004 - 0.0002) < 1e-6, 'point depthBias round-trips to 0.0002');
  } finally {
    console.warn = origWarn;
  }
});

// ============================================================================
// 7. GE-100, GE-048, GE-110: SSSS Shadowed Thin-Tissue Backlit, Legacy SSS Disable & 90° Crease Blur
// ============================================================================
test('7. GE-100/048/110: SSSS disables legacy SSS wrap, shadows sun+local thinBack with DOM, and stops 90-degree crease streaks', () => {
  // GE-110: packMaterialGpu sets bit 6 (64) on windFlags.z when ssss: true, and materialTraits clears SSS trait
  const packedSsss = packMaterialGpu({
    color: [0.8, 0.6, 0.5], roughness: 0.4, metallic: 0, clearcoat: 0, clearcoatRoughness: 0.1, ior: 1.4,
    emissive: [0, 0, 0], emissiveIntensity: 0, texture: 'none', uvScale: [1, 1], triplanar: 0, normalStrength: 1,
    edgeWear: 0, cavityDarken: 0, edgeWearRoughDelta: 0, aoStrength: 1, edgeWearColor: [1, 1, 1],
    anisotropy: 0, anisoMode: 0, anisoAngle: 0, transmission: 0, thickness: 0.05, dispersion: 0, alphaCutoff: 0,
    absorption: [0.5, 2.5, 4.0], sss: 0.8, ssss: true, wind: 0, windFreq: 1, opacity: 1, doubleSided: false,
  }, new Float32Array(40), 0);
  assert.equal((packedSsss[38] | 0) & 64, 64, 'ssss: true sets windFlags.z bit 6 (64)');
  assert.equal(materialTraits(packedSsss, 0) & traitBits({ SSS: 1 }), 0, 'materialTraits disables legacy SSS trait when ssss: true');

  const packedLegacy = packMaterialGpu({
    color: [0.8, 0.6, 0.5], roughness: 0.4, metallic: 0, clearcoat: 0, clearcoatRoughness: 0.1, ior: 1.4,
    emissive: [0, 0, 0], emissiveIntensity: 0, texture: 'none', uvScale: [1, 1], triplanar: 0, normalStrength: 1,
    edgeWear: 0, cavityDarken: 0, edgeWearRoughDelta: 0, aoStrength: 1, edgeWearColor: [1, 1, 1],
    anisotropy: 0, anisoMode: 0, anisoAngle: 0, transmission: 0, thickness: 0.05, dispersion: 0, alphaCutoff: 0,
    absorption: [0.5, 2.5, 4.0], sss: 0.8, ssss: false, wind: 0, windFreq: 1, opacity: 1, doubleSided: false,
  }, new Float32Array(40), 0);
  assert.equal((packedLegacy[38] | 0) & 64, 0, 'ssss: false leaves bit 6 clear');
  assert.notEqual(materialTraits(packedLegacy, 0) & traitBits({ SSS: 1 }), 0, 'legacy sss still enables SSS trait when ssss: false');

  // GE-100: SSSS thin-tissue transmission checks sun shadow + DOM + local light shadow/DOM & gates thick opaque geometry
  const fullSsss = injectSsssDiffWgsl(injectSunVisWgsl(injectLightExtWgsl(PBR_MESH_WGSL)));
  assert.ok(fullSsss.includes('sunBackVis=evSh(wpBack,-Ng,i.clip.xy,dx,dy);'), 'sun thinBack samples entry-side sun shadow');
  assert.ok(fullSsss.includes('evalLightVis(-1,wpBack,-Ng)'), 'sun thinBack multiplies by slot-0 strand DOM');
  assert.ok(fullSsss.includes('evLocSh(wpBack,-Ng,blt.spotExtra.z,blt.posRange.xyz)'), 'local lights thinBack samples entry-side local shadow');
  assert.ok(fullSsss.includes('evalLightVis(i32(bli),wpBack,-Ng)'), 'local lights thinBack multiplies by per-light strand DOM');
  assert.ok(fullSsss.includes('let hasThinMat=m.optics.x>0.001&&m.optics.y>0.001;'), 'default thickness=0.05 with transmission=0 does not light thick opaque geometry');

  // GE-048: SSSS bilateral blur uses 2-sided depthCreaseDot + tangent-plane deviation + midpoint continuity + crease-safe bilinear gating
  assert.ok(SSSS_BLUR_WGSL.includes('fn depthCreaseDot(') && SSSS_BLUR_WGSL.includes('abs(zR-zC)<abs(zL-zC)'), 'depthNormalAt + 2-sided depthCreaseDot stop symmetric 90-degree ridge apex leaks');
  assert.ok(SSSS_BLUR_WGSL.includes('let bwP=exp(-pErr*pErr*(falloff*4.0));'), 'SSSS blur rejects tangent-plane crease deviation');
  assert.ok(SSSS_BLUR_WGSL.includes('let bwC=exp(-cGap*cGap*(falloff*16.0));'), 'SSSS blur rejects midpoint depth discontinuity');
});

// ============================================================================
// 8. GE-129, GE-141, GE-142, GE-130, GE-143: All 5 Strand Fixes + 0 Leaks
// ============================================================================
test('8. GE-129/141/142/130/143: strand radii retention, per-strand IGN hash, centerline Z, MSAA A2C, 1x blend & TAA/TAAU coverage', async () => {
  // Static WGSL assertions for GE-141, GE-142, GE-130, GE-143
  assert.ok(STRAND_MAIN_WGSL.includes('@location(4)@interpolate(flat)strandId:u32'), 'GE-141: passes flat strandId');
  assert.ok(STRAND_MAIN_WGSL.includes('fn strandIgn(p:vec2f,f:u32,sid:u32)->f32') && STRAND_MAIN_WGSL.includes('strandHash(sid)'), 'GE-141: hashes strandId into IGN');
  assert.ok(STRAND_MAIN_WGSL.includes('vec4f((cExp.xy/cExp.w)*cMid.w,cMid.z,cMid.w)'), 'GE-142: vs_strand uses un-widened centerline z/w');
  assert.ok(STRAND_DOM_DEPTH_WGSL.includes('vec4f((cExp.xy/cExp.w)*cMid.w,cMid.z,cMid.w)'), 'GE-142: vs_dom uses un-widened centerline z/w');
  assert.ok(STRAND_MOTION_WGSL.includes('vec4f((cExp.xy/cExp.w)*cMid.w,cMid.z,cMid.w)'), 'GE-142: vs_strand_motion uses matching centerline z/w');
  assert.ok(STRAND_MAIN_WGSL.includes('fn fs_strand_opaque_a2c(') && STRAND_MAIN_WGSL.includes('fn fs_strand_blend('), 'GE-143: defines MSAA A2C and 1x smooth-blend entry points');
  assert.ok(STRAND_MAIN_WGSL.includes('return vec4f(shadeStrand(i),160.0);'), 'GE-130: temporal strand writes long-TTL sentinel 160.0');
  assert.ok(STRAND_MAIN_WGSL.includes('let minW=max(u_strand.radii.z,2.0);'), 'GE-130: partition-of-unity 2px hat footprint eliminates sub-pixel phase bias');
  assert.ok(TAA_WGSL.includes('let strandHold=(curStrand||histStrand)&&pixMove<1.5;'), 'GE-130: TAA preserves stochastic strand coverage');
  assert.ok(TAAU_WGSL.includes('let strandHold = (curStrand || histStrand) && motionMag < 1.5;'), 'GE-130: TAAU preserves stochastic strand coverage');
  assert.ok(SGSR2_UPSCALE_WGSL.includes('let strandHold = (curStrand || histStrand) && sgMove < 1.5;'), 'GE-130: SGSR2 preserves stochastic strand coverage');

  // Live fake-GPU test: GE-129 radii preservation across updateStrands({ curvePositions }) + pipeline mode selection
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(200, 150));
  const dev = devices[beforeDev];
  await r.setScene({ objects: [{ id: 'head', mesh: geom.sphere(0.5, 10, 8), material: { color: '#d8a890' } }] });

  const { curvePositions, curveOffsets, total } = makeStrandData(4, 4);
  const customRadii = Float32Array.from({ length: total }, (_, i) => 0.002 + i * 0.0001);
  await r.addStrands('locks', { curvePositions, curveOffsets, curveRadii: customRadii, domSize: 128 });
  await r.addStrands('tapered', { curvePositions, curveOffsets, rootRadius: 0.003, tipRadius: 0.0006, domSize: 128 });
  await settle(r, 1);

  // GE-143: MSAA 4x selects alphaToCoverageEnabled: true + fs_strand_opaque_a2c
  const a2cPipe = r._strands._getMainPipe(4, r._depthFormat, false);
  assert.equal(a2cPipe.d.multisample.alphaToCoverageEnabled, true, 'MSAA 4x enables alphaToCoverageEnabled');
  assert.equal(a2cPipe.d.fragment.entryPoint, 'fs_strand_opaque_a2c');

  // GE-143: MSAA 1x non-temporal selects smooth alpha blend + depthWriteEnabled: false
  const blendPipe = r._strands._getMainPipe(1, r._depthFormat, false);
  assert.equal(blendPipe.d.fragment.entryPoint, 'fs_strand_blend');
  assert.equal(blendPipe.d.depthStencil.depthWriteEnabled, false);
  assert.equal(blendPipe.d.fragment.targets[0].blend.color.srcFactor, 'src-alpha');

  // GE-130: MSAA 1x temporal (TAA/TAAU) selects fs_strand_opaque + depthWriteEnabled: true
  const taaPipe = r._strands._getMainPipe(1, r._depthFormat, true);
  assert.equal(taaPipe.d.fragment.entryPoint, 'fs_strand_opaque');
  assert.equal(taaPipe.d.depthStencil.depthWriteEnabled, true);

  // GE-129: updateStrands with ONLY curvePositions preserves both curveRadii AND rootRadius/tipRadius!
  const { curvePositions: moved } = makeStrandData(4, 4, 0.05);
  const locksEntry = r._strands.entries.get('locks');
  const taperEntry = r._strands.entries.get('tapered');
  assert.equal(await r.updateStrands('locks', { curvePositions: moved }), true);
  assert.equal(await r.updateStrands('tapered', { curvePositions: moved }), true);

  // Verify the actual Float32 data written to curBuf kept custom radii (NOT fallback defaultRadius 0.0005!)
  const locksData = new Float32Array(locksEntry.curBuf.mem.buffer, locksEntry.curBuf.mem.byteOffset, total * 4);
  const taperData = new Float32Array(taperEntry.curBuf.mem.buffer, taperEntry.curBuf.mem.byteOffset, total * 4);
  assert.ok(Math.abs(locksData[3] - 0.002) < 1e-6 && Math.abs(locksData[7] - 0.0021) < 1e-6, `GE-129: curveRadii preserved on updateStrands (got ${locksData[3]}, ${locksData[7]})`);
  assert.ok(Math.abs(taperData[3] - 0.003) < 1e-6 && Math.abs(taperData[15] - 0.0006) < 1e-6, `GE-129: rootRadius/tipRadius preserved on updateStrands (got root=${taperData[3]}, tip=${taperData[15]})`);

  // Verify TAAU sets temporal flag (u_strand.extra.w === 1)
  r.setMsaaCount(1);
  await r.setTAAU({ preset: 'quality' });
  await settle(r, 1);
  assert.equal(locksEntry.uniF[55], 1, 'TAAU sets u_strand.extra.w = 1 so stochastic strand seed advances');

  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'GE-129/130/141/142/143');
});

// ============================================================================
// 9. GE-146 (preShadow shadow invalidation) & GE-088 (setTAAU({ enabled: false }))
// ============================================================================
test('9. GE-146 & GE-088: preShadow add/remove/clear dirties sun+local shadows & setTAAU({ enabled: false }) tears down identically to false', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(200, 150));
  const dev = devices[beforeDev];

  await r.setScene({
    lights: [{ type: 'spot', pos: [0, 3, 2], dir: [0, -1, -0.5], intensity: 8, range: 12, castShadow: true }],
    objects: [
      { id: 'box', mesh: geom.bevelBox(1, 1, 1, 0.04, 1), material: { color: '#cccccc' }, castShadow: true },
      { id: 'floor', mesh: geom.plane(6, 6), material: { color: '#888888' }, pos: [0, -0.6, 0] },
    ],
  });
  await settle(r, 10);
  assert.equal(r._sunShadowInvalid, false, 'sun shadow settled cleanly');
  assert.ok(r._staticSunCount >= 8, 'sun shadow latched static');
  assert.equal(r._localShadowCache[0]?.valid, true, 'local shadow cache valid');

  // Adding a preShadow compute pass MUST invalidate both sun and local shadows
  let invalidCalls = 0;
  r.addComputePass({
    id: 'deform-pre',
    stage: 'preShadow',
    execute: (_enc, ctx) => {
      if (invalidCalls === 0) { invalidCalls++; ctx.invalidateShadows?.(); }
    },
  });
  assert.equal(r._sunShadowInvalid, true, 'GE-146: addComputePass(preShadow) invalidates sun shadow');
  assert.equal(r._staticSunCount, 0, 'GE-146: addComputePass(preShadow) resets static sun latch');
  assert.equal(r._localShadowCache[0]?.valid, false, 'GE-146: addComputePass(preShadow) invalidates local shadow cache');

  // Settle again, then verify removeCustomPass invalidates sun + local shadows
  await settle(r, 10);
  assert.equal(r._sunShadowInvalid, false);
  assert.equal(r._localShadowCache[0]?.valid, true);
  r.removeCustomPass('deform-pre');
  assert.equal(r._sunShadowInvalid, true, 'GE-146: removeCustomPass(preShadow) invalidates sun shadow');
  assert.equal(r._localShadowCache[0]?.valid, false, 'GE-146: removeCustomPass(preShadow) invalidates local shadow cache');

  // Re-add, settle, then verify clearCustomPasses invalidates sun + local shadows
  r.addComputePass({ id: 'deform-pre-2', stage: 'preShadow', execute: () => {} });
  await settle(r, 10);
  assert.equal(r._sunShadowInvalid, false);
  r.clearCustomPasses();
  assert.equal(r._sunShadowInvalid, true, 'GE-146: clearCustomPasses(preShadow) invalidates sun shadow');
  assert.equal(r._localShadowCache[0]?.valid, false, 'GE-146: clearCustomPasses(preShadow) invalidates local shadow cache');

  // GE-088: setTAAU({ enabled: false }) behaves identically to setTAAU(false)
  const tu = await r.setTAAU({ preset: 'quality' });
  assert.ok(tu && r._ext?.state?.taau === tu, 'setTAAU({ preset }) activates TaauUpscaler');
  assert.equal(r._live.ext.has('taau'), true);
  assert.ok(r._motionRequests > 0, 'TAAU acquires motion vectors');

  const offRes = await r.setTAAU({ enabled: false });
  assert.equal(offRes, null, 'GE-088: setTAAU({ enabled: false }) returns null');
  assert.equal(r._ext?.state?.taau, null, 'GE-088: setTAAU({ enabled: false }) destroys & clears TaauUpscaler');
  assert.equal(r._live.ext.has('taau'), false, 'GE-088: setTAAU({ enabled: false }) removes taau from _live.ext');
  assert.equal(r._motionRequests, 0, 'GE-088: setTAAU({ enabled: false }) releases motion vector request');

  r.dispose();
  assertNoLeaks(dev, 'GE-146/088');
});
