// PR 0.5 Lane 3 — Lazy Curve-Expanded Strands, 4-Layer DOM, Generic @group(3) Sun Visibility Hook,
// Skinned/Field WBOIT & All 6 Zero-Workaround Core GPU/Field Root Fixes!
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene } from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import { defineMaterial } from '../src/field/index.mjs';
import { alignedStorageSlice, PRE_SKIN_LAYOUT, WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import {
  computeStrandAbsorption,
  evalStrandBsdfCpu,
  injectSunVisWgsl,
  STRAND_DOM_DEPTH_WGSL,
  STRAND_DOM_OPACITY_WGSL,
  STRAND_MAIN_WGSL,
  STRAND_MOTION_WGSL,
} from '../src/gpu/strands.mjs';
import { injectLightExtWgsl } from '../src/gpu/light-cookies.mjs';
import { injectSsssDiffWgsl, SSSS_BLUR_WGSL } from '../src/gpu/ssss.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { buildCustomFieldPbrWgsl, normalizeExtTextureSpecs, PBR_MESH_SKINNED_WGSL } from '../src/gpu/extra-shaders.mjs';
import { SHADOW_CATCHER_WGSL, WBOIT_ACCUM_WGSL, WBOIT_RESOLVE_WGSL, WBOIT_SKINNED_WGSL } from '../src/gpu/trans-shaders.mjs';
import { ensureCsrSkinBuffer, validateCsrJointIds } from '../src/gpu/pre-skin-csr.mjs';
import { glFieldFs } from '../src/viewer/viewer-io.mjs';

install();

const CAMERA = { eye: [0, 1.5, 4.5], target: [0, 0.5, 0] };
const ILLEGAL_STORAGE_FMTS = /\btexture_storage_2d(?:_array)?\s*<\s*(?:rg8unorm|r8unorm|rg16float|rg16uint)\b/;

function makeSkinnedBox(w = 1) {
  const m = geom.bevelBox(w, 1, 1, 0.04, 1);
  const vc = m.positions.length / 3;
  return {
    ...m,
    joints: new Uint16Array(vc * 4),
    weights: Float32Array.from({ length: vc * 4 }, (_, i) => (i % 4 === 0 ? 1 : 0)),
    tangents: Float32Array.from({ length: vc * 4 }, (_, i) => (i % 4 === 0 || i % 4 === 3 ? 1 : 0)),
  };
}

function makePose(tx = 0, joints = 8) {
  const f = new Float32Array(16 * joints);
  for (let j = 0; j < joints; j++) {
    const o = j * 16;
    f[o] = f[o + 5] = f[o + 10] = f[o + 15] = 1;
    f[o + 12] = tx;
  }
  return f;
}

function makeStrandData(strandCount = 12, ptsPerStrand = 5) {
  const total = strandCount * ptsPerStrand;
  const curvePositions = new Float32Array(total * 3);
  const curveOffsets = new Uint32Array(strandCount + 1);
  for (let s = 0; s < strandCount; s++) {
    curveOffsets[s] = s * ptsPerStrand;
    const x0 = (s - strandCount * 0.5) * 0.05;
    for (let k = 0; k < ptsPerStrand; k++) {
      const idx = (s * ptsPerStrand + k) * 3;
      curvePositions[idx] = x0 + Math.sin(k * 0.4 + s) * 0.02;
      curvePositions[idx + 1] = 1.2 - k * 0.14;
      curvePositions[idx + 2] = 0.05 * Math.cos(s);
    }
  }
  curveOffsets[strandCount] = total;
  return { curvePositions, curveOffsets, total };
}

function assertNoLeaks(dev, label) {
  const m = memory(dev);
  assert.deepEqual(m, { buffers: 0, textures: 0, bytes: 0 }, `${label}: zero GPU memory leaked on dispose()`);
}

async function settle(r, n = 2) {
  for (let i = 0; i < n; i++) {
    r.render(CAMERA, i * 0.016, { force: true });
    await r.whenReady();
  }
}

// ============================================================================
// 1. Live Rust Naga 31.0.1 Validation (ALL PR 0.5 WGSL & GLSL ES 3.00 Shaders)
// ============================================================================
test('1. Live Rust Naga 31.0.1 validates ALL PR 0.5 WGSL & GLSL ES 3.00 shaders (0 errors, WebGPU 1.0 legal)', async () => {
  const normalSssMat = defineMaterial((f) => ({
    color: f.color('#d4a38a'),
    roughness: 0.36,
    metallic: 0.0,
    normal: f.normalize(f.vec3(f.sin(f.uv.x.mul(12.0)).mul(0.3), f.cos(f.uv.y.mul(12.0)).mul(-0.25), 0.92)),
    sss: f.smoothstep(0.2, 0.8, f.uv.x),
    opacity: f.clamp(f.uv.y.mul(0.75).add(0.2), 0.0, 1.0),
    ssss: true,
    layer: 'wboit',
  }), { id: 'pr05-normal-sss-wboit' });

  const ctrlMat = defineMaterial((f) => {
    const k = f.Var(0.0);
    f.If(f.uv.x.gt(0.5), () => { k.assign(0.35); });
    return {
      color: f.vec3(0.75, 0.55, 0.48),
      roughness: 0.4,
      normal: f.vec3(k.neg(), 0.15, 0.92),
      sss: k,
    };
  }, { id: 'pr05-ctrl-normal' });

  const fieldMeshWgsl = buildCustomFieldPbrWgsl(normalSssMat.fieldGraph.wgsl, 'mesh', normalSssMat.fieldGraph);
  const fieldSkinWgsl = buildCustomFieldPbrWgsl(normalSssMat.fieldGraph.wgsl, 'skinned', normalSssMat.fieldGraph);
  const ctrlMeshWgsl = buildCustomFieldPbrWgsl(ctrlMat.fieldGraph.wgsl, 'mesh', ctrlMat.fieldGraph);

  const pbrWithDom = injectSunVisWgsl(PBR_MESH_WGSL);
  const pbrSkWithDom = injectSunVisWgsl(PBR_MESH_SKINNED_WGSL);
  const fieldWithDom = injectSunVisWgsl(fieldMeshWgsl);
  const shCatchWithDom = injectSunVisWgsl(SHADOW_CATCHER_WGSL);
  const pbrWithLxDom = injectSunVisWgsl(injectLightExtWgsl(PBR_MESH_WGSL));
  const fieldAllThree = injectSsssDiffWgsl(injectSunVisWgsl(injectLightExtWgsl(fieldMeshWgsl)));

  const cases = [
    ['STRAND_MAIN_WGSL', STRAND_MAIN_WGSL],
    ['STRAND_DOM_DEPTH_WGSL', STRAND_DOM_DEPTH_WGSL],
    ['STRAND_DOM_OPACITY_WGSL', STRAND_DOM_OPACITY_WGSL],
    ['STRAND_MOTION_WGSL', STRAND_MOTION_WGSL],
    ['WBOIT_ACCUM_WGSL', WBOIT_ACCUM_WGSL],
    ['WBOIT_SKINNED_WGSL', WBOIT_SKINNED_WGSL],
    ['WBOIT_RESOLVE_WGSL', WBOIT_RESOLVE_WGSL],
    ['fieldMeshWgsl (normal+sss+opacity+wboit)', fieldMeshWgsl],
    ['fieldSkinWgsl (normal+sss+opacity+wboit)', fieldSkinWgsl],
    ['ctrlMeshWgsl (control-flow normal+sss)', ctrlMeshWgsl],
    ['pbrWithDom (@group(3) DOM)', pbrWithDom],
    ['pbrSkWithDom (@group(3) DOM)', pbrSkWithDom],
    ['fieldWithDom (@group(3) DOM on defineMaterial)', fieldWithDom],
    ['shCatchWithDom (@group(3) DOM on shadow-catcher)', shCatchWithDom],
    ['pbrWithLxDom (@group(3) LightExt 0..3 + DOM 4..7)', pbrWithLxDom],
    ['fieldAllThree (LightExt + DOM + SSSS on defineMaterial)', fieldAllThree],
    ['SSSS_BLUR_WGSL (per-pixel radScale)', SSSS_BLUR_WGSL],
  ];

  // Static WebGPU 1.0 legality checks
  for (const [name, code] of cases) {
    assert.ok(code && code.length > 80, `${name} must be non-empty`);
    assert.equal(ILLEGAL_STORAGE_FMTS.test(code), false, `${name} must not use illegal WebGPU 1.0 storage formats`);
  }
  assert.ok(pbrWithDom.includes('fn evalSunVis(') && pbrWithDom.includes('*evalSunVis(wp,Ng)'), 'DOM hook modulates sh');
  assert.ok(fieldWithDom.includes('fn evalSunVis(') && fieldWithDom.includes('*evalSunVis(wp,Ng)'), 'DOM hook injects into defineMaterial');
  assert.ok(STRAND_DOM_OPACITY_WGSL.includes('textureLoad(domDepthTex,'), 'r32float DOM depth read strictly via textureLoad');
  assert.equal(STRAND_DOM_OPACITY_WGSL.includes('textureSample(domDepthTex') || STRAND_DOM_OPACITY_WGSL.includes('textureSampleLevel(domDepthTex'), false, 'never sample unfilterable r32float');
  assert.ok(fieldAllThree.includes('let sssScale=clamp(ss,0.0,4.0);'), 'field sss writes per-pixel scatter radius scale');

  // Verify WebGPU 1.0 per-stage texture budget with BOTH LightExt (1) + DOM (2) active = 15 <= 16!
  const specs = normalizeExtTextureSpecs({ t0: { dimension: '2d' }, t1: { dimension: '2d' } }, null, 16, true, true);
  assert.equal(specs.length, 1, '12 (g0) + 1 (lightExt) + 2 (DOM) + 1 (ext) = 16 <= maxSampledTexturesPerShaderStage');

  // Live Rust Naga 31.0.1 validation when sibling gelatin-three-bridge checkout is present!
  const here = dirname(fileURLToPath(import.meta.url));
  const bridgePath = resolve(here, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!existsSync(bridgePath)) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);

  for (const [name, code] of cases) {
    const res = await bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga 31.0.1 WGSL failed for ${name}: ${res.error}`);
  }

  // Validate GLSL ES 3.00 fragment shader for defineMaterial({ normal, sss }) via Rust Naga 31.0.1!
  const glVert = `#version 300 es
layout(location = 0) in vec3 aPos;
void main() { gl_Position = vec4(aPos, 1.0); }`;
  const glStubPrefix = `#version 300 es
precision highp float;
uniform vec4 E[16]; uniform vec4 M[23]; uniform int A;
float g4_fCr=-1.,g4_fSp=-1.,g4_fSs=-1.,g4_fShR=.5; vec3 g4_fShC=vec3(0.); bool g4_fShOn=false;
in vec3 wp, wn, lpos; in vec2 uv0, uv1; in vec4 at, vc, wt; out vec4 fc;
#define TIME E[0].w
vec3 vDir(vec3 p){return normalize(E[0].xyz-p);}
vec3 aov(vec3 a,vec3 n,float r,float c,float o){return a+n*0.+vec3(r+c+o);}
vec3 surface(vec3 G,vec3 N,vec3 al,float rg,float mt,float cc,float ao,vec3 em,vec3 vT,vec3 vB,bool h){return al+em+N*0.+G*0.+vT*0.+vB*0.+vec3(rg+mt+cc+ao+(h?0.:0.));}
vec4 show(vec3 c,float a){return vec4(c,a);}
mat3 frame(vec3 N,vec3 dx,vec3 dy,vec2 ux,vec2 uy){return mat3(normalize(dx+vec3(1e-5)),normalize(dy+vec3(0.,1e-5,0.)),N);}
`;
  for (const [tag, m] of [['pure normal+sss glFieldFs', normalSssMat], ['control-flow normal+sss glFieldFs', ctrlMat]]) {
    const fs = glStubPrefix + glFieldFs(m.fieldGraph.glsl, m.fieldGraph.uniforms ?? []);
    assert.ok(fs.includes('vec3 normal;'), `${tag} emits vec3 normal`);
    const glRes = await bridge.compileGlslToWgsl({ vertexGlsl: glVert, fragmentGlsl: fs });
    assert.equal(glRes.ok, true, `Naga 31.0.1 GLSL ES 3.00 failed for ${tag}: ${glRes.error}`);
  }
});

// ============================================================================
// 2. White-Furnace Hemisphere Integration of evalStrandBsdfCpu (<= 1.0 Energy!)
// ============================================================================
test('2. evalStrandBsdfCpu satisfies exact white-furnace energy conservation (<= 1.0) & monotonic melanin absorption', () => {
  const T = [0, 1, 0];
  const integrateFullSphere = (wo, params) => {
    const nTh = 64, nPh = 96;
    const dTh = Math.PI / nTh, dPh = (2 * Math.PI) / nPh;
    let sr = 0, sg = 0, sb = 0;
    for (let it = 0; it < nTh; it++) {
      const th = -Math.PI * 0.5 + (it + 0.5) * dTh;
      const sinT = Math.sin(th), cosT = Math.cos(th);
      const jac = cosT * dTh * dPh;
      for (let ip = 0; ip < nPh; ip++) {
        const ph = -Math.PI + (ip + 0.5) * dPh;
        const wi = [cosT * Math.cos(ph), sinT, cosT * Math.sin(ph)];
        const res = evalStrandBsdfCpu(wi, wo, T, params);
        sr += res.total[0] * jac;
        sg += res.total[1] * jac;
        sb += res.total[2] * jac;
      }
    }
    return [sr, sg, sb];
  };

  for (const deg of [0, 30, 60, 78]) {
    const rad = (deg * Math.PI) / 180;
    const wo = [Math.cos(rad), Math.sin(rad), 0];
    for (const rough of [0.18, 0.35, 0.65]) {
      const wf = integrateFullSphere(wo, { absorption: [0, 0, 0], roughness: rough, azimuthalRoughness: rough, cuticleTilt: 2.5, ior: 1.55 });
      for (let c = 0; c < 3; c++) {
        assert.ok(wf[c] <= 1.005, `white furnace overshoot at deg=${deg} rough=${rough} ch=${c}: ${wf[c]}`);
        assert.ok(wf[c] >= 0.72, `white furnace energy too dark at deg=${deg} rough=${rough} ch=${c}: ${wf[c]}`);
      }
    }
  }

  // Monotonic decrease with melanin concentration
  const wo0 = [1, 0, 0];
  const melLevels = [0.0, 0.25, 0.55, 0.90];
  const sums = melLevels.map((melanin) => {
    const e = integrateFullSphere(wo0, { melanin, melaninRedness: 0.3, roughness: 0.3, azimuthalRoughness: 0.35 });
    return (e[0] + e[1] + e[2]) / 3;
  });
  for (let i = 1; i < sums.length; i++) {
    assert.ok(sums[i] < sums[i - 1], `melanin ${melLevels[i]} (${sums[i]}) must absorb strictly more than ${melLevels[i - 1]} (${sums[i - 1]})`);
  }

  // Distinct R (reflection), TT (forward transmission), TRT (glint) lobes
  const back = evalStrandBsdfCpu([1, 0, 0], [1, 0, 0], T, { absorption: [0.1, 0.2, 0.4], roughness: 0.25, azimuthalRoughness: 0.3 });
  const fwd = evalStrandBsdfCpu([-1, 0, 0], [1, 0, 0], T, { absorption: [0.1, 0.2, 0.4], roughness: 0.25, azimuthalRoughness: 0.3 });
  assert.ok(back.R[0] > 0 && back.TRT[0] > 0, 'reflection view receives R + TRT lobes');
  assert.ok(fwd.TT[0] > back.TT[0] * 3, 'forward backlit view strongly dominated by TT lobe');
  assert.ok(fwd.TT[0] > fwd.TT[2], 'TT lobe carries pigment color (red > blue for warm brown absorption)');
  assert.equal(computeStrandAbsorption({ absorption: [1, 2, 3] })[2], 3);
});

// ============================================================================
// 3. Strands + 4-Layer DOM + @group(3) Receiver + SoftTips WBOIT + Zero-Copy Buffers + 0 Leaks
// ============================================================================
test('3. Lazy strands, 4-layer DOM, @group(3) receiver (incl. LightExt combo), softTips WBOIT, motion vectors & 0 leaks', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(320, 240));
  const dev = devices[beforeDev];

  const fieldMat = defineMaterial((f) => ({ color: f.color('#a8b8c8'), roughness: 0.4, normal: f.vec3(0.2, -0.1, 0.97) }), { id: 'cloth-field' });
  const scene = {
    skins: [{ id: 'hero-skin', jointCount: 4, jointMatrices: makePose(0.2, 4) }],
    objects: [
      { id: 'head', mesh: geom.sphere(0.6, 12, 8), material: { color: '#d8a890', ssss: true } },
      { id: 'floor', mesh: geom.plane(4, 4), material: fieldMat, pos: [0, -0.6, 0] },
      { id: 'hero', mesh: makeSkinnedBox(0.5), skinIndex: 0, material: { color: '#cc9977' } },
    ],
  };

  await r.setScene(scene);
  await settle(r, 1);

  // Lazy guarantee: strands subsystem NOT instantiated before addStrands()!
  assert.equal(r._strands, null, 'StrandSystem stays null (0 cost) until addStrands() is called');
  assert.equal(r._pipes._sunVisActive, false, 'DOM @group(3) hook inactive before strands');

  // Enable motion vectors + add strands with softTips & rootSkinId attachment
  r.requestMotionVectors(true);
  const { curvePositions, curveOffsets, total } = makeStrandData(10, 5);
  const key = await r.addStrands('hair', {
    curvePositions,
    curveOffsets,
    rootRadius: 0.0006,
    tipRadius: 0.00015,
    melanin: 0.45,
    softTips: true,
    rootSkinId: 'hero',
    rootJointIndex: 1,
    domSize: 256,
  });
  assert.equal(key, 'hair');
  assert.equal(r._pipes._sunVisActive, true, 'DOM @group(3) sun visibility hook auto-activates for casting strands');

  await r.whenReady();
  log.errors.length = 0;
  const mark = log.calls.length;
  r.render(CAMERA, 0.05, { force: true });
  await r.whenReady();
  const passLabels = log.calls.slice(mark).map((c) => c.pass?.label).filter(Boolean);
  assert.deepEqual(log.errors, [], `zero fake-gpu validation errors: ${log.errors.join('; ')}`);

  assert.ok(passLabels.includes('strand-dom-depth'), `missing strand-dom-depth pass (${passLabels.join(', ')})`);
  assert.ok(passLabels.includes('strand-dom-opacity'), `missing strand-dom-opacity pass (${passLabels.join(', ')})`);
  assert.ok(passLabels.includes('hdr-opaque'), 'missing hdr-opaque pass');
  assert.ok(passLabels.includes('hdr-wboit'), 'softTips strands trigger hdr-wboit pass');
  assert.ok(passLabels.includes('strand-motion-vectors'), 'strands emit per-strand velocity in strand-motion-vectors');
  assert.ok(r._strands.domDraws >= 2, 'DOM depth + opacity drew strands');
  assert.ok(r._strands.opaqueDraws >= 1, 'opaque core drew strands');
  assert.ok(r._strands.wboitDraws >= 1, 'softTips drew into WBOIT');
  assert.ok(r._strands.motionDraws >= 1, 'strand motion vectors drew');

  // Verify @group(3) combines cleanly with LightCookieSystem (bindings 0..3 + 4..7)!
  r.setLights([{ type: 'spot', pos: [0, 3, 2], dir: [0, -1, 0], color: [1, 1, 1], intensity: 5, range: 10, cookie: { rgba: new Uint8Array(16).fill(255), width: 2, height: 2 } }]);
  await settle(r, 2);
  const combinedG3 = r._getGroup3Bg();
  assert.ok(combinedG3, 'combined lightExt + domVis @group(3) bind group built cleanly');
  assert.ok(r._bg.lxDomVis && r._bg.lxDomVis === combinedG3, 'uses unified 8-binding lxDomVis @group(3) layout');

  // Test zero-copy external GPUBuffer hot-swap & updateStrands & removeStrands
  const extCur = dev.createBuffer({ label: 'ext-strand-cur', size: total * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const extPrev = dev.createBuffer({ label: 'ext-strand-prev', size: total * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  assert.equal(await r.setStrandBuffers('hair', extCur, extPrev, { bufferStrideFloats: 3 }), true);
  assert.equal(await r.updateStrands('hair', { opacity: 0.85, roughness: 0.32 }), true);
  r.render(CAMERA, 0.08, { force: true });

  assert.equal(await r.removeStrands('hair'), true);
  assert.equal(r._pipes._sunVisActive, false, 'DOM @group(3) hook deactivates cleanly when last casting strand is removed');

  // Regression: strands-only shadow scene (shadows: true, 0 mesh/scatter casters) MUST NOT black out sunlight via unrendered depth16unorm _sunShadow!
  await r.setScene({
    objects: [
      { id: 'pbr-recv', mesh: geom.plane(4, 4), material: { color: '#cccccc', roughness: 0.5 }, castShadow: false },
      { id: 'field-recv', mesh: geom.sphere(0.5, 10, 8), material: fieldMat, castShadow: false },
    ],
  });
  await r.addStrands('only-hair', { curvePositions, strandOffsets: curveOffsets, rootRadius: 0.001, tipRadius: 0.0003, domSize: 128 });
  await settle(r, 2);
  assert.equal(r._world.lists.shadow.length, 0, 'strands-only shadow scene has 0 mesh shadow casters');
  assert.equal(r._hasSunCasters, false, 'hasSunCasters is false when only strands cast shadows');
  assert.equal(r._fF[127], 0, 'u_frame.shadowParams.w is 0 so evSh() returns 1.0 instead of sampling zeroed _sunShadow');
  assert.equal(r._strands._domActive, true, '4-layer DOM remains active so evalSunVis() casts strand shadows');
  assert.ok(r._strands._domUniF[20] > 0 && r._strands._domUniF[23] === 1, 'u_dom.params carries non-zero shadow strength and active flag');
  // Adding a mesh shadow caster re-enables CSM shadowParams.w > 0 on the next frame!
  await r.addObject({ id: 'mesh-caster', mesh: geom.sphere(0.3, 8, 6), material: { color: '#888888' }, castShadow: true });
  await settle(r, 2);
  assert.equal(r._hasSunCasters, true, 'hasSunCasters turns true when mesh shadow caster is added');
  assert.ok(r._fF[127] > 0, 'u_frame.shadowParams.w is restored when mesh shadow caster is present');

  // Regression (#742): removeStrands -> addStrands (both awaited AND rapid concurrent toggle) MUST retain DOM @group(3) pipelines!
  const pbrDomPipeBefore = r._pipes.use('pO');
  const fieldKey = r._world.lists.main.find((it) => it.pipe.startsWith('mesh:'))?.pipe;
  const fieldDomPipeBefore = fieldKey ? r._pipes.use(fieldKey) : null;
  assert.ok(pbrDomPipeBefore?.d?.fragment?.module?.code?.includes('evalSunVis('), 'pO initially uses DOM-injected shader');
  assert.ok(fieldDomPipeBefore?.d?.fragment?.module?.code?.includes('evalSunVis('), 'defineMaterial initially uses DOM-injected shader');

  // Rapid unawaited removeStrands immediately followed by addStrands (worst-case async race!)
  const rmP = r.removeStrands('only-hair');
  await r.addStrands('only-hair', { curvePositions, strandOffsets: curveOffsets, rootRadius: 0.001, tipRadius: 0.0003, domSize: 128 });
  await rmP;
  await settle(r, 1);
  assert.equal(r._pipes._sunVisActive, true, 'sunVisActive stays true after rapid removeStrands -> addStrands');
  assert.ok(r._pipes.use('pO')?.d?.fragment?.module?.code?.includes('evalSunVis('), 'pO keeps DOM shader after rapid remove -> re-add');
  assert.ok(r._pipes.use(fieldKey)?.d?.fragment?.module?.code?.includes('evalSunVis('), 'defineMaterial keeps DOM shader after rapid remove -> re-add');

  // Awaited removeStrands -> non-DOM pipeline -> awaited addStrands -> 0ms cache hit back to DOM pipeline!
  assert.equal(await r.removeStrands('only-hair'), true);
  assert.equal(r._pipes._sunVisActive, false, 'sunVisActive flips false after awaited removeStrands');
  assert.ok(!r._pipes.use('pO')?.d?.fragment?.module?.code?.includes('evalSunVis('), 'pO switches cleanly to non-DOM shader when strands removed');
  await r.addStrands('only-hair', { curvePositions, strandOffsets: curveOffsets, rootRadius: 0.001, tipRadius: 0.0003, domSize: 128 });
  assert.equal(r._pipes._sunVisActive, true, 'sunVisActive flips true after re-add');
  assert.strictEqual(r._pipes.use('pO'), pbrDomPipeBefore, 're-add hits cached DOM pO pipeline in 0 ms');
  assert.strictEqual(r._pipes.use(fieldKey), fieldDomPipeBefore, 're-add hits cached DOM defineMaterial pipeline in 0 ms');

  assert.equal(await r.removeStrands('only-hair'), true);
  extCur.destroy();
  extPrev.destroy();

  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'Test 3 (strands + DOM + WBOIT + motion + LightCookies)');
});

// ============================================================================
// 4. Skinned & defineMaterial WBOIT (Vertex Skinning + PreSkinSystem)
// ============================================================================
test('4. Skinned meshes & defineMaterial (mesh + skinned) route cleanly to hdr-wboit (including under PreSkinSystem)', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, wboit: true });
  await r.init(canvas(256, 256));
  const dev = devices[beforeDev];

  const fieldWboit = defineMaterial((f) => ({
    color: f.color('#66aaff'),
    roughness: 0.25,
    opacity: f.clamp(f.uv.y.mul(0.5).add(0.2), 0.1, 0.9),
    layer: 'wboit',
  }), { id: 'field-wboit' });

  const scene = {
    skins: [{ id: 'sk0', jointCount: 4, jointMatrices: makePose(0, 4) }],
    objects: [
      { id: 'skinned-veil', mesh: makeSkinnedBox(0.8), skinIndex: 0, material: { color: '#ffffff', opacity: 0.45, layer: 'wboit' } },
      { id: 'skinned-veil-mirror', mesh: makeSkinnedBox(0.8), skinIndex: 0, scale: [-1, 1, 1], material: { color: '#ffffff', opacity: 0.45, layer: 'wboit' } },
      { id: 'field-mesh-wboit', mesh: geom.sphere(0.5, 10, 8), material: fieldWboit },
      { id: 'field-skinned-wboit', mesh: makeSkinnedBox(0.6), skinIndex: 0, material: fieldWboit },
    ],
  };

  await r.setScene(scene);
  await settle(r, 2);

  const wboitPipes = r._world.lists.wboit.map((it) => it.pipe);
  assert.equal(r._world.lists.wboit.length, 4, `expected all 4 meshes in lists.wboit, got ${r._world.lists.wboit.length}`);
  assert.ok(wboitPipes.includes('wboitS'), `expected wboitS pipe in ${wboitPipes.join(', ')}`);
  assert.ok(wboitPipes.includes('wboitSCW'), `expected wboitSCW pipe in ${wboitPipes.join(', ')}`);
  assert.ok(wboitPipes.some((p) => p.startsWith('mesh:') && p.endsWith(' wboit')), `expected mesh field wboit pipe in ${wboitPipes.join(', ')}`);
  assert.ok(wboitPipes.some((p) => p.startsWith('skinned:') && p.endsWith(' wboit')), `expected skinned field wboit pipe in ${wboitPipes.join(', ')}`);

  // Also verify PreSkinSystem draws skinned WBOIT + skinned defineMaterial WBOIT cleanly!
  await r.setPreSkin(true);
  const preDrawsBefore = r._preSkin.preSkinnedDraws;
  await settle(r, 2);
  assert.ok(r._preSkin.preSkinnedDraws > preDrawsBefore, 'PreSkinSystem draws skinned & field WBOIT meshes without fallback');

  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'Test 4 (skinned & field WBOIT)');
});

// ============================================================================
// 5. Root Fixes 1, 2, 3: defineMaterial({ normal }), Per-Pixel SSSS, Per-Group pickId
// ============================================================================
test('5. Root Fixes 1-3: defineMaterial({ normal }) preserves negatives across 3 backends, per-pixel SSSS radius, per-group pickId', async () => {
  // Fix 1: negative tangent-space normal components must NEVER be clamped or mangled by color()!
  const nMat = defineMaterial((f) => ({
    color: f.color('#cccccc'),
    roughness: 0.4,
    normal: f.vec3(-0.4, 0.3, 0.866),
    sss: f.select(f.uv.x.gt(0.5), 1.0, 0.0),
    ssss: true,
  }), { id: 'neg-normal-mat' });

  const cpuSample = nMat.fieldGraph.cpu({ pos: [0, 0, 0], normal: [0, 1, 0], uv: [0.25, 0.5] });
  assert.ok(Math.abs(cpuSample.normal[0] - (-0.4)) < 1e-5, `CPU normal.x must preserve -0.4, got ${cpuSample.normal[0]}`);
  assert.ok(Math.abs(cpuSample.normal[1] - 0.3) < 1e-5, `CPU normal.y must preserve 0.3, got ${cpuSample.normal[1]}`);
  assert.ok(Math.abs(cpuSample.normal[2] - 0.866) < 1e-4, `CPU normal.z must preserve 0.866, got ${cpuSample.normal[2]}`);
  assert.equal(cpuSample.sss, 0, 'CPU sss evaluates to 0 on left half');
  const cpuSampleRight = nMat.fieldGraph.cpu({ pos: [0, 0, 0], normal: [0, 1, 0], uv: [0.75, 0.5] });
  assert.equal(cpuSampleRight.sss, 1, 'CPU sss evaluates to 1 on right half');
  assert.ok(nMat.fieldGraph.wgsl.includes('normal: vec3<f32>'), 'WGSL emits vec3<f32> normal');
  assert.ok(nMat.fieldGraph.glsl.includes('vec3 normal;'), 'GLSL emits vec3 normal');

  // Fix 2: Per-pixel SSSS radius modulation vs plain { ssss: true } compatibility
  const plainSsssWgsl = injectSsssDiffWgsl(PBR_MESH_WGSL);
  const fieldSsssWgsl = injectSsssDiffWgsl(buildCustomFieldPbrWgsl(nMat.fieldGraph.wgsl, 'mesh', nMat.fieldGraph));
  assert.ok(plainSsssWgsl.includes('let sssScale=select(1.0,clamp(ss,0.0,4.0),ss>0.001);'), 'plain { ssss: true } defaults to radScale=1.0');
  assert.ok(fieldSsssWgsl.includes('let sssScale=clamp(ss,0.0,4.0);'), 'defineMaterial({ sss }) uses exact per-pixel radScale in [0..4]');
  assert.ok(SSSS_BLUR_WGSL.includes('if(c0.a<1.5){return c0;}'), 'fo.sss=0 pixels stay razor sharp with zero blur');

  // Fix 3: Per-group id / pickId on WebGPU
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(256, 256));
  const dev = devices[beforeDev];

  const box = geom.bevelBox(1, 1, 1, 0.04, 1);
  const half = Math.floor(box.indices.length / 6) * 3;
  const multiMesh = {
    ...box,
    groups: [
      { start: 0, count: half, id: 'head-zone', name: 'Head Zone', materialIndex: 0 },
      { start: half, count: box.indices.length - half, id: 'torso-zone', pickId: 7777, materialIndex: 1 },
    ],
  };
  const scene = {
    materials: [nMat, { color: '#336699', roughness: 0.3 }],
    objects: [{ id: 'character', mesh: multiMesh, material: [0, 1], layerMask: 3 }],
  };
  await r.setScene(scene);
  await settle(r, 2);

  const rec = r._world.records.byId.get('character');
  assert.equal(rec.subRecords.length, 2);
  const [sub0, sub1] = rec.subRecords;
  assert.equal(sub0.id, 'head-zone');
  assert.equal(sub1.id, 'torso-zone');
  assert.equal(sub1.pickId, 7777);
  assert.notEqual(sub0.pickId, sub1.pickId, 'each group gets a distinct pickId');
  assert.notEqual(sub0.pickId, rec.pickId, 'named group pickId is distinct from parent pickId');

  // Verify instance buffer carries per-group pickIds
  assert.equal(r._world.instances.u32[sub0.slot * 16 + 15], sub0.pickId);
  assert.equal(r._world.instances.u32[sub1.slot * 16 + 15], 7777);

  // Verify picked() resolves per-group metadata cleanly
  const p0 = r._world.picked(sub0.pickId);
  const p1 = r._world.picked(7777);
  assert.equal(p0.id, 'head-zone');
  assert.equal(p0.name, 'Head Zone');
  assert.equal(p0.parentId, 'character');
  assert.equal(p0.groupIndex, 0);
  assert.equal(p1.id, 'torso-zone');
  assert.equal(p1.parentId, 'character');
  assert.equal(p1.groupIndex, 1);

  // Verify getPickLayerMasks covers per-group pickIds
  const masks = r._world.getPickLayerMasks();
  assert.equal(masks.data[sub0.pickId & 0xfffff], 3);
  assert.equal(masks.data[7777], 3);

  // Verify SSSS pass ran on the skin sub-group
  assert.ok(r._ssss && r._ssss.executions >= 1, 'SsssPass executed on defineMaterial({ normal, sss, ssss: true })');

  // Verify removing parent removes per-group pickIds from byPick
  r.removeObject('character');
  assert.equal(r._world.picked(sub0.pickId), null);
  assert.equal(r._world.picked(7777), null);

  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'Test 5 (normal + per-pixel SSSS + per-group pickId)');
});

// ============================================================================
// 6. Root Fixes 4, 5, 6: resetHistory(id?), Smart Skinned Shadow Latch, Strict CSR RangeError & Public Exports
// ============================================================================
test('6. Root Fixes 4-6: resetHistory(id?), smart skinned shadow dirty latch, strict CSR RangeError & PRE_SKIN_LAYOUT/alignedStorageSlice', async () => {
  // Fix 6A: Public PRE_SKIN_LAYOUT & alignedStorageSlice
  assert.deepEqual(PRE_SKIN_LAYOUT, { strideBytes: 48, posOffset: 0, normOffset: 16, tanOffset: 32, version: 1 });
  const sl = alignedStorageSlice(480, 4800);
  assert.equal(sl.offset, 256);
  assert.equal(sl.relByteOffset, 224);
  assert.equal(sl.size, 5024);
  assert.equal(sl.offset % 256, 0);
  assert.throws(() => alignedStorageSlice(0, 134217729), RangeError, 'exceeding 128 MiB must throw RangeError');

  // Fix 6B: Strict CSR skinJointIds RangeError (never silent clamp!)
  const baseBox = geom.bevelBox(1, 1, 1, 0.04, 1);
  const vc = baseBox.positions.length / 3;
  const badOffsets = new Uint32Array(vc + 1);
  for (let v = 0; v <= vc; v++) badOffsets[v] = v;
  const badJointIds = new Uint32Array(vc);
  const badWeights = new Float32Array(vc).fill(1.0);
  badJointIds[0] = 99; // out of range for jointCount = 4!
  const badCsrMesh = { ...baseBox, skinOffsets: badOffsets, skinJointIds: badJointIds, skinJointWeights: badWeights };

  assert.throws(() => validateCsrJointIds({ id: 1, vertices: vc, source: badCsrMesh }, 4), RangeError);

  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, environment: { shadowAutoUpdate: false } });
  await r.init(canvas(256, 256));
  const dev = devices[beforeDev];

  assert.throws(() => ensureCsrSkinBuffer(dev, { id: 1, vertices: vc, source: badCsrMesh }, 4), RangeError);

  // Zero-weight out-of-range jointId should NOT throw
  const zeroWtMesh = { ...badCsrMesh, skinJointWeights: new Float32Array(vc) };
  assert.doesNotThrow(() => validateCsrJointIds({ id: 2, vertices: vc, source: zeroWtMesh }, 4));

  // Verify renderer.addObject / setScene loudly propagates RangeError (never swallowed by refuse())!
  const badScene = {
    skins: [{ id: 'sk4', jointCount: 4, jointMatrices: makePose(0, 4) }],
    objects: [{ id: 'bad-csr', mesh: badCsrMesh, skinIndex: 0, material: { color: '#aaaaaa' } }],
  };
  assert.throws(() => r.setScene(badScene), RangeError, 'setScene must propagate CSR joint-id RangeError');

  // Fix 5: Smart skinned sun-shadow dirty tracking (held pose latches to 0 shadow draws, edits re-render immediately!)
  const skMesh = makeSkinnedBox(0.8);
  skMesh.morphTargets = [{ positions: new Float32Array(skMesh.positions.length).fill(0.05) }];
  const scene = {
    skins: [{ id: 'sk-hero', jointCount: 4, jointMatrices: makePose(0, 4) }],
    objects: [
      { id: 'hero', mesh: skMesh, skinIndex: 0, material: { color: '#bb9977' } },
      { id: 'crate', mesh: geom.bevelBox(1, 1, 1, 0.04, 1), pos: [2, 0, 0], material: { color: '#8899aa' } },
    ],
  };
  await r.setScene(scene);
  await r.setPreSkin(true);
  // Add a NON-deforming preShadow compute pass (must NOT force sun shadow redraws!)
  r.addComputePass('non-deform-sim', {
    stage: 'preShadow',
    deformsShadowCasters: false,
    wgsl: '@compute @workgroup_size(1) fn main() {}',
    workgroups: [1, 1, 1],
  });
  await settle(r, 2);

  const countSunShadows = (t) => {
    const m = log.calls.length;
    r.render(CAMERA, t, { force: true });
    return log.calls.slice(m).filter((c) => c.pass?.label?.startsWith('sun-shadow-')).length;
  };

  // Held skinned pose latches cleanly to 0 shadow draws!
  assert.equal(countSunShadows(0.10), 0, 'held skinned pose with non-deforming preShadow compute must latch to 0 sun-shadow draws');
  assert.equal(countSunShadows(0.12), 0, 'stays latched on subsequent held frames');

  // Updating skin matrices immediately invalidates shadows for 1 frame, then re-latches!
  r.updateSkinMatrices('hero', makePose(0.5, 4));
  assert.ok(countSunShadows(0.14) > 0, 'updateSkinMatrices must immediately re-render sun shadow');
  assert.equal(countSunShadows(0.16), 0, 're-latches to 0 after pose settles');

  // Updating morph weights immediately invalidates shadows for 1 frame, then re-latches!
  r.updateMorphWeights('hero', [0.7]);
  assert.ok(countSunShadows(0.18) > 0, 'updateMorphWeights must immediately re-render sun shadow');
  assert.equal(countSunShadows(0.20), 0, 're-latches to 0 after morph settles');

  // A compute pass with deformsShadowCasters: true DOES keep shadows updating!
  r.addComputePass('deform-sim', {
    stage: 'preShadow',
    deformsShadowCasters: true,
    wgsl: '@compute @workgroup_size(1) fn main() {}',
    workgroups: [1, 1, 1],
  });
  assert.ok(countSunShadows(0.22) > 0, 'deformsShadowCasters: true forces sun shadow update');
  r.removeCustomPass('deform-sim');

  // Fix 4: resetHistory(id?) — single-object teleport preserves background TAA, global reset resets TAA + all slots!
  await r.setTAA(true);
  await settle(r, 2);
  assert.equal(r._taaReset, false, 'TAA settled before teleport');

  // Record prevInstanceBuf translation for crate BEFORE teleporting + resetHistory('crate')
  const crateSlot = r._world.records.byId.get('crate').slot;
  const prevInstF32 = () => new Float32Array(r._preSkin.prevInstanceBuf.mem.buffer);
  assert.ok(Math.abs(prevInstF32()[crateSlot * 16 + 3] - 2) < 1e-4, 'prevInstanceBuf initially holds crate x=2');

  r.updateTransform('crate', { pos: [8, 0, 0] });
  r.updateTransform('hero', { pos: [-5, 0, 0] });
  assert.equal(r.resetHistory('crate'), true);
  assert.equal(r.resetHistory('hero'), true);
  assert.equal(r._taaReset, false, 'single-object resetHistory(id) MUST NOT reset background TAA');
  assert.equal(r._preSkin.getSlot('hero').historyValid, false, 'PreSkin slot history invalidated for teleported hero');

  // Verify copyBufferToBuffer syncs crate's 64-byte slot BEFORE motion-vectors pass executes!
  let mvPassCratePrevX = null;
  const origEnc = dev.createCommandEncoder.bind(dev);
  dev.createCommandEncoder = (d) => {
    const enc = origEnc(d);
    const origCopy = enc.copyBufferToBuffer.bind(enc);
    enc.copyBufferToBuffer = (s, so, dst, dof, sz) => {
      if (dst === r._preSkin.prevInstanceBuf && so === crateSlot * 64 && sz === 64) {
        mvPassCratePrevX = new Float32Array(s.mem.buffer, so, 16)[3];
      }
      return origCopy(s, so, dst, dof, sz);
    };
    return enc;
  };
  r.render(CAMERA, 0.26, { force: true });
  dev.createCommandEncoder = origEnc;
  assert.equal(mvPassCratePrevX, 8, 'single-object resetHistory synced crate 64-byte slot (x=8) into prevInstanceBuf before MotionVectorPass');
  assert.equal(r._preSkin.getSlot('hero').historyValid, true, 'syncNewSlots re-validated hero outPrev = outCur');

  // Global resetHistory() resets TAA AND all slots
  assert.equal(r.resetHistory(), true);
  assert.equal(r._taaReset, true, 'global resetHistory() resets TAA');
  assert.equal(r._preSkin.getSlot('hero').historyValid, false, 'global resetHistory() invalidates all pre-skin slots');

  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'Test 6 (resetHistory + shadow latch + CSR RangeError)');
});
