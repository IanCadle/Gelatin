// Wave 2 Lane 2A GPU Realism & Policy R1 Verification Suite:
//   - GE-054 / GE-026: 4-layer x up-to-4-light Strand DOM atlas (`evalLightVis` for sun + 3 local shadow-casters, <= 16 sampled textures)
//   - GE-018: preSkin `outCur` `norm.w` (offset 28) -> `G4FieldInput.vertexScalar` (`VB_PRESKIN_SCALAR`) + `0.0` non-pre-skinned fallback
//   - GE-016 / GE-028: `geometricAA: false` & `clearcoatMode: 'additive'` material packing, simpleMat bypass & shader flags
//   - GE-052: Debug AOVs `8` (`diffuse`), `9` (`specular`), `10` (`motion` w/ auto MotionVectorPass + `aov-motion` blit) & `FrameGraphTargets` `{ stencilView, ssssDiffuseView }`
//   - GE-063: Policy R1 `forceBaseline: true` full-stack twins + live Rust Naga 31.0.1 WGSL validation (0 errors)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { existsSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { canvas, install, log, memory } from './helpers/fake-gpu.mjs';
const reset = () => { log.submits = 0; log.errors.length = 0; log.shaderLayers.length = 0; log.draws.length = 0; log.calls.length = 0; };

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE_LOADER = path.resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');

import { geom } from '../src/index.mjs';
import { AOV_MODES } from '../src/core/environment.mjs';
import { normalizeMaterial } from '../src/core/material.mjs';
import { defineMaterial } from '../src/field/index.mjs';
import { WebGpuCinemaRenderer, buildGpuDeviceDesc } from '../src/gpu/index.mjs';
import { packMaterialGpu } from '../src/gpu/material-pack.mjs';
import { PBR_MESH_WGSL, PBR_DIRECT_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { buildLeanDirectPbrWgsl } from '../src/gpu/pbr-include.mjs';
import { buildCustomFieldPbrWgsl, buildPbrMrtWgsl, normalizeExtTextureSpecs } from '../src/gpu/extra-shaders.mjs';
import { COMPOSITE_AGX_WGSL } from '../src/gpu/post-shaders.mjs';
import { SHADOW_CATCHER_WGSL } from '../src/gpu/trans-shaders.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSsssDiffWgsl, SSSS_BLUR_WGSL } from '../src/gpu/ssss.mjs';
import { MOTION_AOV_WGSL } from '../src/gpu/hdr-frame.mjs';
import {
  DOM_UNIFORM_BYTES,
  MAX_DOM_LIGHTS,
  STRAND_DOM_DEPTH_WGSL,
  STRAND_DOM_OPACITY_WGSL,
  STRAND_MAIN_WGSL,
  STRAND_MOTION_WGSL,
  injectSunVisWgsl,
} from '../src/gpu/strands.mjs';
import { patchPreSkinVertexScalarWgsl, VB_PRESKIN_SCALAR } from '../src/gpu/pre-skin.mjs';

const CAM = { pos: [0, 1.5, 4], target: [0, 0.5, 0], fovY: 45, near: 0.1, far: 100 };

function makeSkinnedMesh(nVerts = 24) {
  const m = geom.sphere(0.4, 6, 4);
  const vc = Math.floor(m.positions.length / 3);
  const joints = new Uint16Array(vc * 4);
  const weights = new Float32Array(vc * 4);
  for (let i = 0; i < vc; i++) {
    joints[i * 4] = i % 2;
    weights[i * 4] = 1;
  }
  const tangents = new Float32Array(vc * 4);
  for (let i = 0; i < vc; i++) { tangents[i * 4] = 1; tangents[i * 4 + 3] = 1; }
  void nVerts;
  return { ...m, joints, weights, tangents };
}

function makeSkin(nJoints = 2) {
  const jointMatrices = new Float32Array(nJoints * 16);
  for (let j = 0; j < nJoints; j++) {
    jointMatrices[j * 16] = jointMatrices[j * 16 + 5] = jointMatrices[j * 16 + 10] = jointMatrices[j * 16 + 15] = 1;
  }
  return { id: 'rig', jointCount: nJoints, jointMatrices };
}

function makeSampleStrands(nStrands = 4, pps = 4) {
  const pos = new Float32Array(nStrands * pps * 3);
  const offs = new Uint32Array(nStrands + 1);
  for (let s = 0; s < nStrands; s++) {
    offs[s] = s * pps;
    for (let k = 0; k < pps; k++) {
      const o = (s * pps + k) * 3;
      pos[o] = (s - 1.5) * 0.08;
      pos[o + 1] = 1.0 - k * 0.12;
      pos[o + 2] = 0.05 * k;
    }
  }
  offs[nStrands] = nStrands * pps;
  return { curvePositions: pos, curveOffsets: offs };
}

async function settle(r, frames = 2, time = 0) {
  await r.whenLoaded?.();
  for (let i = 0; i < frames; i++) {
    r.render(CAM, time + i * 0.016);
    await new Promise((res) => setTimeout(res, 1));
  }
}

function countWgslStageResources(wgsl) {
  const texRe = /@group\(\d+\)\s*@binding\(\d+\)\s*var\s+\w+\s*:\s*texture_/g;
  const stoRe = /@group\(\d+\)\s*@binding\(\d+\)\s*var<storage\b/g;
  const uniRe = /@group\(\d+\)\s*@binding\(\d+\)\s*var<uniform>/g;
  const smpRe = /@group\(\d+\)\s*@binding\(\d+\)\s*var\s+\w+\s*:\s*sampler/g;
  return {
    textures: (wgsl.match(texRe) ?? []).length,
    storage: (wgsl.match(stoRe) ?? []).length,
    uniforms: (wgsl.match(uniRe) ?? []).length,
    samplers: (wgsl.match(smpRe) ?? []).length,
  };
}

test('1. GE-063 & GE-026: Live Rust Naga 31.0.1 validates ALL Wave 2 WGSL shaders & baseline WebGPU 1.0 resource budgets (<=16 textures, <=8 storage)', async () => {
  const vScalarMat = defineMaterial('wrinkle_skin', (f) => ({
    color: f.mix(f.vec3(0.8, 0.55, 0.45), f.vec3(0.92, 0.38, 0.34), f.clamp(f.vertexScalar, 0, 1)),
    roughness: f.mix(0.45, 0.25, f.clamp(f.vertexScalar, 0, 1)),
    metallic: 0,
    sss: 0.7,
  }));
  const extSpec = normalizeExtTextureSpecs({ wrinkleMask: { dimension: '2d' }, extraOverflow: { dimension: '2d' } }, null, 16, true, true);
  assert.equal(extSpec.length, 1, 'with LightExt (1) + 4-light DOM (2) + mainScene (12), user textures clamp cleanly to 1 so total <= 16');

  const fieldMeshWgsl = buildCustomFieldPbrWgsl(vScalarMat.fieldGraph.wgsl, 'mesh', { extTextures: extSpec, lightExtActive: true, sunVisActive: true });
  const fieldPreSkinWgsl = patchPreSkinVertexScalarWgsl(fieldMeshWgsl);
  assert.ok(fieldPreSkinWgsl, 'patchPreSkinVertexScalarWgsl must upgrade defineMaterial reading vertexScalar');

  const pbrDom = injectSunVisWgsl(PBR_MESH_WGSL);
  const pbrLxDom = injectSunVisWgsl(injectLightExtWgsl(PBR_MESH_WGSL));
  const pbrLxDomSsss = injectSsssDiffWgsl(pbrLxDom);
  const fieldLxDomSsss = injectSsssDiffWgsl(injectSunVisWgsl(injectLightExtWgsl(fieldPreSkinWgsl)));
  const scDom = injectSunVisWgsl(SHADOW_CATCHER_WGSL);

  // Explicit WebGPU 1.0 baseline binding budget assertions on worst-case composed shader!
  const worstCase = countWgslStageResources(fieldLxDomSsss);
  assert.ok(worstCase.textures <= 16, `expected <= 16 sampled textures in worst-case combo, got ${worstCase.textures}`);
  assert.ok(worstCase.storage <= 8, `expected <= 8 storage buffers in worst-case combo, got ${worstCase.storage}`);
  assert.ok(worstCase.uniforms <= 12, `expected <= 12 uniform buffers in worst-case combo, got ${worstCase.uniforms}`);
  assert.ok(worstCase.samplers <= 16, `expected <= 16 samplers in worst-case combo, got ${worstCase.samplers}`);

  // Verify forceBaseline strips ALL optional features cleanly.
  const fakeAdapter = {
    features: new Set(['texture-compression-bc', 'subgroups', 'shader-f16', 'primitive-index']),
    limits: { maxTextureDimension2D: 8192, maxStorageBufferBindingSize: 134217728 },
  };
  const baseDesc = buildGpuDeviceDesc(fakeAdapter, true);
  assert.deepStrictEqual(baseDesc.requiredFeatures ?? [], [], 'forceBaseline: true must request zero optional WebGPU features');

  if (!existsSync(BRIDGE_LOADER)) return;
  const loader = await import(pathToFileURL(BRIDGE_LOADER).href);
  const bridge = await loader.loadGlslBridge();
  const shaders = [
    ['STRAND_MAIN_WGSL', STRAND_MAIN_WGSL],
    ['STRAND_DOM_DEPTH_WGSL', STRAND_DOM_DEPTH_WGSL],
    ['STRAND_DOM_OPACITY_WGSL', STRAND_DOM_OPACITY_WGSL],
    ['STRAND_MOTION_WGSL', STRAND_MOTION_WGSL],
    ['PBR_MESH+DOM', pbrDom],
    ['PBR_MESH+LightExt+DOM', pbrLxDom],
    ['PBR_MESH+LightExt+DOM+SSSS', pbrLxDomSsss],
    ['Field(vertexScalar)+Mesh', fieldMeshWgsl],
    ['Field(vertexScalar)+PreSkin+LightExt+DOM+SSSS', fieldLxDomSsss],
    ['SHADOW_CATCHER+DOM', scDom],
    ['PBR_DIRECT_MESH_WGSL', PBR_DIRECT_MESH_WGSL],
    ['LEAN_DIRECT_PBR_FULL', buildLeanDirectPbrWgsl(0, false, { simpleMat: false })],
    ['PBR_MRT_WGSL', buildPbrMrtWgsl(['beauty', 'normal', 'albedo', 'depth'])],
    ['COMPOSITE_AGX_WGSL', COMPOSITE_AGX_WGSL],
    ['SSSS_BLUR_WGSL', SSSS_BLUR_WGSL],
    ['MOTION_AOV_WGSL', MOTION_AOV_WGSL],
  ];
  for (const [name, code] of shaders) {
    const res = bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga 31.0.1 failed on ${name}: ${res.error}`);
  }
});

test('2. GE-054 & GE-026: Per-light 4-layer Strand DOM atlas (sun + up to 3 local shadow-casters, 2d-array, 0 leaks)', async () => {
  install(); reset();
  const r = new WebGpuCinemaRenderer({ shadows: true, msaa: 1, ssao: false, ssgi: false, forceBaseline: true });
  await r.init(canvas(256, 256));

  const fieldMat = defineMaterial('face_recv', (f) => ({ color: f.vec3(0.85, 0.72, 0.62), roughness: 0.45, metallic: 0 }));
  await r.setScene({
    lights: [
      { id: 'spot-key', type: 'spot', pos: [1.5, 2.2, 1.8], dir: [-0.5, -0.7, -0.5], intensity: 28, outerCone: 0.9, castShadow: true },
      { id: 'fill-nosh', type: 'point', pos: [-2, 1.5, 2], intensity: 50, castShadow: false },
      { id: 'point-rim', type: 'point', pos: [-1.2, 2.0, -1.5], intensity: 18, castShadow: true },
      { id: 'dir-accent', type: 'directional', dir: [0.3, -0.9, -0.2], intensity: 4, castShadow: true },
      { id: 'spot-low', type: 'spot', pos: [0, 8, 8], dir: [0, -0.7, -0.7], intensity: 0.5, outerCone: 1.0, castShadow: true },
    ],
    objects: [
      { id: 'pbr-face', mesh: geom.sphere(0.45, 10, 8), material: { color: '#d8b49c', roughness: 0.5 }, castShadow: true },
      { id: 'field-neck', mesh: geom.plane(2, 2), material: fieldMat, transform: { pos: [0, -0.5, 0] }, castShadow: false },
      { id: 'ground-sc', mesh: geom.plane(4, 4), material: { shadowCatcher: true, opacity: 0.8 }, transform: { pos: [0, -0.8, 0] }, castShadow: false },
    ],
  });
  const { curvePositions, curveOffsets } = makeSampleStrands(6, 4);
  await r.addStrands('hair', { curvePositions, curveOffsets, rootRadius: 0.001, tipRadius: 0.0003, domSize: 128 });
  await settle(r, 2);

  assert.equal(r._strands.domDepthTex.layers, MAX_DOM_LIGHTS, 'domDepthTex must be a 4-layer 2d-array');
  assert.equal(r._strands.domOpacityTex.layers, MAX_DOM_LIGHTS, 'domOpacityTex must be a 4-layer 2d-array');
  assert.equal(r._strands.domUniBuf.size, DOM_UNIFORM_BYTES, 'domUniBuf must match 400 B DomAtlasUniforms');
  assert.equal(r._strands.domLayerCount, 4, 'sun + top 3 shadow-casting local lights should fill all 4 DOM atlas layers');
  assert.equal(r._strands.activeDomLights[0], -1, 'slot 0 must be sun (-1)');
  assert.ok(!r._strands.activeDomLights.includes(1), 'non-shadow-casting light (index 1) must NOT occupy a DOM slot');
  assert.equal(r._strands._domAtlasI[96], -1, 'u_dom.lightIds.x must store -1 for sun');
  for (let s = 1; s < 4; s++) {
    assert.equal(r._strands._domAtlasI[96 + s], r._strands.activeDomLights[s], `u_dom.lightIds[${s}] must match slot ${s} light index`);
  }

  // Verify DOM passes ran for all 4 layers (depth + opacity = 8 render passes).
  const domPassLabels = new Set(log.calls.map((c) => c.pass?.label).filter((l) => l?.startsWith('strand-dom-')));
  assert.ok(domPassLabels.has('strand-dom-depth') && domPassLabels.has('strand-dom-opacity'), 'sun layer 0 DOM passes must execute');
  assert.ok(domPassLabels.has('strand-dom-depth-l1') && domPassLabels.has('strand-dom-opacity-l1'), 'local light layer 1 DOM passes must execute');
  assert.ok(domPassLabels.has('strand-dom-depth-l2') && domPassLabels.has('strand-dom-opacity-l2'), 'local light layer 2 DOM passes must execute');
  assert.ok(domPassLabels.has('strand-dom-depth-l3') && domPassLabels.has('strand-dom-opacity-l3'), 'local light layer 3 DOM passes must execute');

  // Verify evalLightVis is wired into PBR, defineMaterial, and shadow-catcher pipelines.
  const pbrCode = r._pipes.use('pO')?.d?.fragment?.module?.code ?? '';
  assert.ok(pbrCode.includes('fn evalLightVis(') && pbrCode.includes('evalLightVis(g4_curLi,wp,Ng)'), 'PBR shader must attenuate local lights with evalLightVis');
  assert.ok(pbrCode.includes('*evalSunVis(wp,Ng)'), 'PBR shader must attenuate sun with evalSunVis');
  const scCode = injectSunVisWgsl(SHADOW_CATCHER_WGSL);
  assert.ok(scCode.includes('*evalLightVis(g4_curLi,wp,N)'), 'SHADOW_CATCHER_WGSL must attenuate local shadows with evalLightVis');

  assert.deepStrictEqual(log.errors, [], 'per-light 4-layer DOM rendering must produce zero fake-GPU validation errors');
  const dev = r.device;
  r.dispose();
  assert.equal(memory(dev).buffers, 0, 'all strand & DOM buffers (incl. domPassUniBuf) must be freed on dispose');
  assert.equal(memory(dev).textures, 0, 'all 2d-array DOM textures must be freed on dispose');
});

test('3. GE-018: preSkin outCur norm.w (offset 28) streams to G4FieldInput.vertexScalar with 0.0 fallback on non-pre-skinned meshes', async () => {
  install(); reset();
  const r = new WebGpuCinemaRenderer({ shadows: false, msaa: 1, ssao: false, ssgi: false, preSkin: true, forceBaseline: true });
  await r.init(canvas(128, 128));

  const wrinkleMat = defineMaterial('wrinkle_vscalar', (f) => ({
    color: f.mix(f.vec3(0.75, 0.55, 0.45), f.vec3(0.95, 0.30, 0.25), f.clamp(f.vertexScalar, 0, 1)),
    roughness: 0.4,
    metallic: 0,
    sss: 0.8,
  }), { ssss: true, ssssRadius: 0.018, ssssStrength: 0.9 });

  await r.setScene({
    skins: [makeSkin(2)],
    objects: [
      { id: 'skinned-head', mesh: makeSkinnedMesh(), skinIndex: 0, material: wrinkleMat },
      { id: 'rigid-prop', mesh: geom.sphere(0.3, 8, 6), material: wrinkleMat, transform: { pos: [1.5, 0, 0] } },
    ],
  });
  await settle(r, 2);

  // Verify VB_PRESKIN_SCALAR layout streams norm.w at byte offset 28, shaderLocation 7.
  const scalarAttr = VB_PRESKIN_SCALAR[0].attributes.find((a) => a.shaderLocation === 7);
  assert.deepStrictEqual(scalarAttr, { shaderLocation: 7, offset: 28, format: 'float32' }, 'VB_PRESKIN_SCALAR must read SkinnedOut.norm.w at offset 28');

  // Verify the pre-skinned draw call bound VB_PRESKIN_SCALAR & patched v.vScalar, while rigid mesh kept 0.0 fallback!
  const hdrCalls = log.calls.filter((c) => c.pass?.label === 'hdr-opaque' && c.kind === 'drawIndexed');
  const preSkinCall = hdrCalls.find((c) => c.pipeline?.d?.label?.startsWith('preskin:'));
  const rigidCall = hdrCalls.find((c) => !c.pipeline?.d?.label?.startsWith('preskin:') && c.pipeline?.d?.vertex?.module?.code?.includes('vScalar'));
  assert.ok(preSkinCall, 'pre-skinned vertexScalar mesh must draw via PreSkinSystem');
  assert.strictEqual(preSkinCall.pipeline.d.vertex.buffers, VB_PRESKIN_SCALAR, 'pre-skinned vertexScalar pipeline must bind VB_PRESKIN_SCALAR');
  assert.ok(preSkinCall.pipeline.d.vertex.module.code.includes('let g4_vs=v.vScalar;'), 'pre-skinned vertex shader must forward @location(7) v.vScalar');
  assert.ok(rigidCall, 'rigid mesh sharing vertexScalar material must draw normally');
  assert.ok(rigidCall.pipeline.d.vertex.module.code.includes('let g4_vs=0.0;'), 'non-pre-skinned vertex shader must fall back to exact 0.0');
  assert.ok(!rigidCall.pipeline.d.vertex.module.code.includes('@location(7)vScalar'), 'non-pre-skinned vertex shader must not require @location(7)');

  // Verify SSSS skin diffuse prepass on the pre-skinned vertexScalar mesh also uses VB_PRESKIN_SCALAR!
  const ssssCall = log.calls.find((c) => c.pass?.label === 'ssss-diffuse-prepass' && c.pipeline?.d?.vertex?.buffers === VB_PRESKIN_SCALAR);
  assert.ok(ssssCall, 'SSSS diffuse prepass on pre-skinned vertexScalar material must bind VB_PRESKIN_SCALAR');

  assert.deepStrictEqual(log.errors, [], 'vertexScalar preSkin + rigid + SSSS render must produce zero fake-GPU errors');
  r.dispose();
});

test('4. GE-016 & GE-028: geometricAA: false & clearcoatMode: additive packing, simpleMat guard & shader flags', async () => {
  const defM = normalizeMaterial({ color: '#cc8866', roughness: 0.2, clearcoat: 0.8 });
  const noAa = normalizeMaterial({ color: '#cc8866', roughness: 0.2, geometricAA: false });
  const addCc = normalizeMaterial({ color: '#cc8866', roughness: 0.2, clearcoat: 0.8, clearcoatMode: 'additive' });
  const both = normalizeMaterial({ color: '#cc8866', roughness: 0.2, doubleSided: true, geometricAA: false, clearcoat: 0.8, clearcoatMode: 'additive' });

  const pack = (m) => { const f = new Float32Array(40); packMaterialGpu(m, f, 0); return Math.round(f[38]); };
  assert.equal(pack(defM) & (16 | 32), 0, 'default material must keep geometricAA=true (bit4=0) and clearcoatMode=layered (bit5=0)');
  assert.equal(pack(noAa) & (16 | 32), 16, 'geometricAA: false must set windFlags.z bit 4 (16)');
  assert.equal(pack(addCc) & (16 | 32), 32, 'clearcoatMode: additive must set windFlags.z bit 5 (32)');
  assert.equal(pack(both) & (1 | 16 | 32), 1 | 16 | 32, 'flags must combine cleanly without clobbering doubleSided (bit 0)');

  install(); reset();
  const r = new WebGpuCinemaRenderer({ shadows: false, msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(128, 128));
  await r.setScene({ objects: [{ id: 'plain', mesh: geom.sphere(0.5, 8, 6), material: { color: '#888888', roughness: 0.4 } }] });
  assert.equal(r._world.hasSimpleMaterials(), true, 'plain default material qualifies for simpleMat fast path');

  await r.setScene({ objects: [{ id: 'noaa', mesh: geom.sphere(0.5, 8, 6), material: { color: '#888888', roughness: 0.1, geometricAA: false } }] });
  assert.equal(r._world.hasSimpleMaterials(), false, 'geometricAA: false must opt out of simpleMat so (xF & 16u) is honored');

  await r.setScene({ objects: [{ id: 'addcc', mesh: geom.sphere(0.5, 8, 6), material: { color: '#888888', roughness: 0.3, clearcoat: 0.9, clearcoatMode: 'additive' } }] });
  assert.equal(r._world.hasSimpleMaterials(), false, 'clearcoatMode: additive must opt out of simpleMat so g4_ccA is honored');

  await settle(r, 2);
  assert.ok(PBR_MESH_WGSL.includes('(xF&16u)!=0u'), 'PBR_MESH_WGSL must gate geometric specular AA on bit 4 (16)');
  assert.ok(PBR_MESH_WGSL.includes('g4_m.x=f32((xF0&32u)==0u)'), 'PBR_MESH_WGSL must set g4_m.x from bit 5 (32)');
  assert.ok(PBR_MESH_WGSL.includes('1.0-fc*g4_m.x') && PBR_MESH_WGSL.includes('let ccF=fSch(nv,vec3f(0.04)).r*cc*g4_m.x;indRd*=(1.0-ccF)'), 'direct & indirect clearcoat attenuation must scale by g4_m.x');
  assert.deepStrictEqual(log.errors, [], 'geometricAA: false & clearcoatMode: additive must render with zero fake-GPU errors');
  r.dispose();
});

test('5. GE-052: Debug AOVs 8 (diffuse), 9 (specular), 10 (motion) & FrameGraphTargets { stencilView, ssssDiffuseView }', async () => {
  assert.equal(AOV_MODES.beauty, 0);
  assert.equal(AOV_MODES.pickId, 7);
  assert.equal(AOV_MODES.diffuse, 8);
  assert.equal(AOV_MODES.specular, 9);
  assert.equal(AOV_MODES.motion, 10);

  install(); reset();
  const r = new WebGpuCinemaRenderer({ shadows: false, msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(128, 128));
  await r.setScene({
    objects: [
      { id: 'skin', mesh: geom.sphere(0.5, 8, 6), material: { color: '#e2b29a', roughness: 0.35, ssss: true, ssssRadius: 0.02 } },
      { id: 'metal', mesh: geom.sphere(0.3, 8, 6), material: { color: '#ffffff', metallic: 1.0, roughness: 0.15 }, transform: { pos: [1, 0, 0] } },
    ],
  });
  await settle(r, 2);

  // Verify FrameGraphTargets exposes stencilView & ssssDiffuseView at 1x MSAA when SSSS is active!
  const t1x = r.getFrameGraphTargets();
  assert.ok(t1x.stencilView, 'getFrameGraphTargets().stencilView must be populated when stencil/SSSS is active at 1x MSAA');
  assert.equal(t1x.stencilView.v?.aspect, 'stencil-only', 'stencilView must be a stencil-only texture view');
  assert.ok(t1x.ssssDiffuseView, 'getFrameGraphTargets().ssssDiffuseView must expose rt.ssssDiffv when SSSS is active');

  // Verify diffuse (8) & specular (9) AOV modes set u_frame.modeParams.y & G4_VIEWS trait immediately.
  assert.equal(r.setAOVMode('diffuse'), true);
  assert.equal(r.aovMode, 8);
  await settle(r, 1);
  assert.equal(r._fU[97], 8, 'u_frame.modeParams.y must be 8 in diffuse AOV');

  assert.equal(r.setAOVMode('specular'), true);
  assert.equal(r.aovMode, 9);
  await settle(r, 1);
  assert.equal(r._fU[97], 9, 'u_frame.modeParams.y must be 9 in specular AOV');

  // Verify motion (10) AOV mode auto-activates MotionVectorPass, encodes motion-vectors + aov-motion, and cleans up on beauty!
  log.calls.length = 0;
  assert.equal(r.setAOVMode('motion'), true);
  assert.equal(r.aovMode, 10);
  assert.ok(r._motionRequests > 0, 'setAOVMode("motion") must auto-request motion vectors');
  await settle(r, 2);
  assert.equal(r._fU[97], 10, 'u_frame.modeParams.y must be 10 in motion AOV');
  assert.ok(r._rt.mvv, 'rt.mvv must be allocated for motion AOV');
  const labels = new Set(log.calls.map((c) => c.pass?.label));
  assert.ok(labels.has('motion-vectors'), 'motion AOV must execute MotionVectorPass');
  assert.ok(labels.has('aov-motion'), 'motion AOV must execute fullscreen aov-motion visualization blit');

  assert.equal(r.setAOVMode('beauty'), true);
  assert.equal(r._motionRequests, 0, 'returning to beauty AOV must release the automatic motion vector request');

  // Also verify 4x MSAA stencilView and non-stencil null defaults!
  r.setMsaaCount(4);
  await settle(r, 1);
  const t4x = r.getFrameGraphTargets();
  assert.ok(t4x.stencilView && t4x.stencilView.v?.aspect === 'stencil-only', 'getFrameGraphTargets().stencilView must work at 4x MSAA too');
  assert.deepStrictEqual(log.errors, [], 'AOV 8/9/10 & FrameGraphTargets must produce zero fake-GPU errors');
  r.dispose();

  // Plain scene without stencil/SSSS must report null for stencilView & ssssDiffuseView.
  reset();
  const rPlain = new WebGpuCinemaRenderer({ shadows: false, msaa: 1, ssao: false, ssgi: false });
  await rPlain.init(canvas(64, 64));
  await rPlain.setScene({ objects: [{ id: 'box', mesh: geom.sphere(0.5, 8, 6), material: { color: '#777777' } }] });
  const tPlain = rPlain.getFrameGraphTargets();
  assert.equal(tPlain.stencilView, null, 'stencilView must be null when stencil & SSSS are inactive');
  assert.equal(tPlain.ssssDiffuseView, null, 'ssssDiffuseView must be null when SSSS is inactive');
  rPlain.dispose();
});

test('6. GE-063: Full-stack Policy R1 forceBaseline: true twin (PreSkin + SSSS + 4-light Strand DOM + LightExt + vertexScalar + AOV motion)', async () => {
  install(); reset();
  const r = new WebGpuCinemaRenderer({ shadows: true, msaa: 4, ssao: false, ssgi: false, preSkin: true, forceBaseline: true });
  await r.init(canvas(128, 128));
  const caps = r.capabilities();
  assert.equal(caps.forceBaseline, true);
  assert.deepStrictEqual(caps.optionalFeatures, [], 'forceBaseline: true must enable zero optional GPU features');

  const skinMat = defineMaterial('hero_skin', (f) => ({
    color: f.mix(f.vec3(0.82, 0.60, 0.48), f.vec3(0.95, 0.35, 0.30), f.clamp(f.vertexScalar, 0, 1)),
    roughness: 0.35,
    metallic: 0,
    clearcoat: 0.4,
    sss: 0.75,
  }), { ssss: true, ssssRadius: 0.016, ssssStrength: 0.9, geometricAA: false, clearcoatMode: 'additive' });

  const cookie = { rgba: new Uint8Array(16 * 16 * 4).fill(220), width: 16, height: 16 };
  await r.setScene({
    skins: [makeSkin(2)],
    lights: [
      { id: 'key', type: 'spot', pos: [1.5, 2.5, 2.0], dir: [-0.4, -0.7, -0.5], intensity: 22, outerCone: 0.85, castShadow: true, cookie },
      { id: 'rim', type: 'point', pos: [-1.5, 1.8, -1.5], intensity: 14, castShadow: true },
    ],
    objects: [
      { id: 'hero', mesh: makeSkinnedMesh(), skinIndex: 0, material: skinMat },
      { id: 'floor', mesh: geom.plane(6, 6), material: { color: '#999999', roughness: 0.6 }, transform: { pos: [0, -0.7, 0] } },
    ],
  });
  const { curvePositions, curveOffsets } = makeSampleStrands(4, 4);
  await r.addStrands('hero-hair', { curvePositions, curveOffsets, rootRadius: 0.001, tipRadius: 0.0003, domSize: 128 });
  await settle(r, 2);

  // Switch through all new Wave 2 AOVs under forceBaseline: true!
  for (const mode of ['diffuse', 'specular', 'motion', 'beauty']) {
    assert.equal(r.setAOVMode(mode), true);
    await settle(r, 1, 0.05);
  }
  assert.deepStrictEqual(log.errors, [], 'full-stack forceBaseline: true Wave 2 pipeline must have zero fake-GPU validation errors');
  const dev = r.device;
  r.dispose();
  assert.equal(memory(dev).buffers, 0, '0 leaked buffers after full-stack forceBaseline dispose');
  assert.equal(memory(dev).textures, 0, '0 leaked textures after full-stack forceBaseline dispose');
});
