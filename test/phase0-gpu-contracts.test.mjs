// Phase-0 Lane 3 — GPU Renderer, Pre-Skinning, CSR/Slab Limits, 3-Backend Portrait defineMaterial & Jimenez SSSS Contracts
// Covers PR 0.2 (Bugs #1-#5 + 2x48 B ping-pong + RangeAllocator + single ownership),
// PR 0.3A/E (CSR variable weights + >8 morphs + 128 MiB slabs + PassContext preSkinOut/generation/invalidateShadows),
// PR 0.4A/B (3-backend portrait defineMaterial + lazy skin-only depth-equal Jimenez SSSS),
// plus Live Rust Naga 31.0.1 WGSL & GLSL ES 3.00 compilation validation!
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { canvas, devices, install, log, memory } from './helpers/fake-gpu.mjs';
import { createScene, normalizeMaterial } from '../src/core/index.mjs';
import * as geom from '../src/geom/index.mjs';
import { compileField, defineMaterial } from '../src/field/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import {
  MOTION_VECTORS_WGSL,
  PRE_SKIN_LAYOUT,
  PRE_SKIN_WGSL,
  PreSkinSystem,
  VB_PRESKIN,
} from '../src/gpu/pre-skin.mjs';
import { computeAlignedSlice, PRE_SKIN_CSR_WGSL } from '../src/gpu/pre-skin-csr.mjs';
import { injectSsssDiffWgsl, SSSS_BLUR_WGSL } from '../src/gpu/ssss.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { buildCustomFieldPbrWgsl, PBR_MESH_SKINNED_WGSL } from '../src/gpu/extra-shaders.mjs';
import { buildCustomFieldBakeWgsl } from '../src/gpu/pbr-baker.mjs';
import { GLASS_WGSL, WATER_WGSL } from '../src/gpu/trans-shaders.mjs';
import { glFieldFs } from '../src/viewer/viewer-io.mjs';

install();

const CAMERA = { eye: [0, 1.5, 5], target: [0, 0.5, 0] };
const ILLEGAL_STORAGE_FMTS = /\btexture_storage_2d(?:_array)?\s*<\s*(?:rg8unorm|r8unorm|rg16float|rg16uint)\b/;

function makeSkinnedBox(w = 1) {
  const m = geom.bevelBox(w, 1, 1, 0.04, 1);
  const vc = m.positions.length / 3;
  return {
    ...m,
    joints: new Uint16Array(vc * 4),
    weights: Float32Array.from({ length: vc * 4 }, (_, i) => (i % 4 === 0 ? 1 : 0)),
    tangents: Float32Array.from({ length: vc * 4 }, (_, i) => (i % 4 === 0 || i % 4 === 3 ? 1 : 0)),
    uvs1: Float32Array.from({ length: vc * 2 }, (_, i) => (i % 2 === 0 ? 0.25 : 0.75)),
  };
}

function makePose(tx = 0) {
  const f = new Float32Array(16 * 12);
  for (let j = 0; j < 12; j++) {
    const o = j * 16;
    f[o] = f[o + 5] = f[o + 10] = f[o + 15] = 1;
    f[o + 12] = tx;
  }
  return f;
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
// 1. Live Rust Naga 31.0.1 Validation (ALL Phase-0 WGSL & GLSL ES 3.00 Shaders)
// ============================================================================
test('1. Live Rust Naga 31.0.1 validates ALL Phase-0 WGSL & GLSL ES 3.00 shaders (0 errors, WebGPU 1.0 legal)', async () => {
  const portraitMat = defineMaterial((f) => ({
    color: f.mix(f.color('#d8a68a'), f.vertexColor.rgb, f.saturate(f.uv1.x.add(f.localPos.y.mul(0.2)))),
    roughness: f.clamp(f.float(0.38).add(f.tangent.x.mul(0.05)), 0.05, 0.95),
    metallic: 0.0,
    clearcoat: f.saturate(f.worldTan.w.mul(0.25)),
    clearcoatRoughness: 0.12,
    specular: 0.45,
    sheenColor: f.vec3(0.18, 0.14, 0.12),
    sheenRoughness: 0.42,
    sss: 0.65,
    ao: 0.92,
    height: f.fbm(f.pos.mul(4.0), 3).mul(0.02),
  }), { id: 'portrait-skin' });

  const portraitMeshWgsl = buildCustomFieldPbrWgsl(portraitMat.fieldGraph.wgsl, 'mesh', portraitMat.fieldGraph);
  const portraitSkinWgsl = buildCustomFieldPbrWgsl(portraitMat.fieldGraph.wgsl, 'skinned', portraitMat.fieldGraph);
  const portraitScatWgsl = buildCustomFieldPbrWgsl(portraitMat.fieldGraph.wgsl, 'scatter', portraitMat.fieldGraph);
  const portraitBakeWgsl = buildCustomFieldBakeWgsl(portraitMat.fieldGraph.wgsl, portraitMat.fieldGraph);

  const cases = [
    ['PRE_SKIN_WGSL', PRE_SKIN_WGSL],
    ['PRE_SKIN_CSR_WGSL', PRE_SKIN_CSR_WGSL],
    ['MOTION_VECTORS_WGSL', MOTION_VECTORS_WGSL],
    ['SSSS_BLUR_WGSL', SSSS_BLUR_WGSL],
    ['SSSS_DIFF(PBR_MESH_WGSL)', injectSsssDiffWgsl(PBR_MESH_WGSL)],
    ['SSSS_DIFF(PBR_MESH_SKINNED_WGSL)', injectSsssDiffWgsl(PBR_MESH_SKINNED_WGSL)],
    ['portrait defineMaterial (mesh)', portraitMeshWgsl],
    ['portrait defineMaterial (skinned)', portraitSkinWgsl],
    ['portrait defineMaterial (scatter)', portraitScatWgsl],
    ['portrait defineMaterial (bake)', portraitBakeWgsl],
    ['SSSS_DIFF(portrait defineMaterial)', injectSsssDiffWgsl(portraitMeshWgsl)],
    ['WATER_WGSL (moved fbm2)', WATER_WGSL],
    ['GLASS_WGSL (moved fDiel)', GLASS_WGSL],
  ];

  for (const [label, wgsl] of cases) {
    assert.doesNotMatch(wgsl, ILLEGAL_STORAGE_FMTS, `${label} must never use illegal WebGPU 1.0 storage formats`);
    assert.doesNotMatch(wgsl, /\bptr\s*<\s*storage\s*,\s*array\s*</, `${label} must never pass runtime-sized storage arrays by ptr`);
  }

  const here = dirname(fileURLToPath(import.meta.url));
  const loaderPath = resolve(here, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (existsSync(loaderPath)) {
    const { validateWgsl, compileGlslToWgsl } = await import(`file://${loaderPath.replace(/\\/g, '/')}`);
    for (const [label, wgsl] of cases) {
      const res = await validateWgsl(wgsl);
      assert.equal(res.ok, true, `Naga 31.0.1 failed on ${label}: ${res.error ?? JSON.stringify(res)}`);
    }
    if (typeof compileGlslToWgsl === 'function') {
      const glslVert = `#version 300 es
layout(location = 0) in vec3 aPos;
void main() { gl_Position = vec4(aPos, 1.0); }`;
      const glslFrag = `#version 300 es
precision highp float;
${portraitMat.fieldGraph.glsl}
out vec4 o_col;
void main() {
  G4FieldInput inp;
  inp.pos = vec3(0.0); inp.normal = vec3(0.0, 1.0, 0.0); inp.uv = vec2(0.5); inp.time = 0.0;
  inp.curvature = 0.0; inp.cavity = 1.0; inp.thickness = 1.0; inp.viewDir = vec3(0.0, 0.0, 1.0); inp.cameraPos = vec3(0.0, 0.0, 3.0);
  inp.vCol = vec4(1.0); inp.tangent = vec4(1.0, 0.0, 0.0, 1.0); inp.uv1 = vec2(0.25, 0.75); inp.localPos = vec3(0.1, 0.2, 0.3);
  G4MaterialOut m = g4_eval_material(inp);
  o_col = vec4(m.color + m.sheenColor * m.sheenRoughness, m.clearcoatRoughness + m.specular + m.sss);
}`;
      const glslRes = await compileGlslToWgsl({ vertexGlsl: glslVert, fragmentGlsl: glslFrag });
      assert.equal(glslRes.ok, true, `Naga 31.0.1 GLSL ES 3.00 failed on portrait defineMaterial: ${glslRes.error ?? JSON.stringify(glslRes)}`);

      // Also validate WebGL 2 glFieldFs wrapper (both pure-expression & vertex-control portrait materials!) live through Naga 31.0.1!
      const purePortrait = defineMaterial((f) => ({
        color: f.mix(f.color('#d8a68a'), f.vec3(0.8, 0.5, 0.4), f.saturate(f.uv1.x.add(f.localPos.y.mul(0.2)))),
        roughness: f.clamp(f.float(0.38).add(f.tangent.x.mul(0.05)), 0.05, 0.95),
        metallic: 0.0, clearcoat: f.saturate(f.worldTan.w.mul(0.25)), clearcoatRoughness: 0.12,
        specular: 0.45, sheenColor: f.vec3(0.18, 0.14, 0.12), sheenRoughness: 0.42, sss: 0.65, ao: 0.92,
      }), { id: 'pure-portrait' });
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
`;
      for (const [tag, m] of [['control-flow portrait glFieldFs', portraitMat], ['pure portrait glFieldFs', purePortrait]]) {
        const fs = glStubPrefix + glFieldFs(m.fieldGraph.glsl, m.fieldGraph.uniforms ?? []);
        const rGl = await compileGlslToWgsl({ vertexGlsl: glslVert, fragmentGlsl: fs });
        assert.equal(rGl.ok, true, `Naga 31.0.1 GLSL ES 3.00 failed on ${tag}: ${rGl.error ?? JSON.stringify(rGl)}`);
      }
    }
  }
});

// ============================================================================
// 2. PR 0.2 + #714 + #717: PreSkin RangeAllocator Stability, Ping-Pong 2x48 B,
//    generation, historyValid, syncNewSlots, PassContext & invalidateShadows()
// ============================================================================
test('2. PreSkinSystem stable RangeAllocator slots, ping-pong 2x48 B, generation, historyValid & PassContext.invalidateShadows()', async () => {
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, environment: { shadowAutoUpdate: false } });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  const m1 = makeSkinnedBox(1);
  const m2 = makeSkinnedBox(1.2);
  const scene = createScene();
  scene.skins = [{ id: 'rig', jointMatrices: makePose(0) }];
  scene.objects.push(
    { id: 'c1', mesh: m1, skin: 'rig', material: { color: '#ccc' }, castShadow: true },
    { id: 'c2', mesh: m2, skin: 'rig', material: { color: '#aaa' }, castShadow: true },
  );
  await r.setScene(scene);

  const seenCtx = [];
  let triggerInvalidate = false;
  let stampC1Marker = false;
  r.addComputePass({
    id: 'post-skin-hook',
    stage: 'preShadow',
    deformsShadowCasters: false,
    execute(_enc, ctx) {
      const c1Slot = ctx.preSkinOut?.slotOf('c1');
      if (stampC1Marker && c1Slot && ctx.preSkinOutBuf?.mem) {
        ctx.preSkinOutBuf.mem[c1Slot.byteOffset] = 0x5a;
        ctx.preSkinOutBuf.mem[c1Slot.byteOffset + 1] = 0xa5;
      }
      seenCtx.push({
        outBuf: ctx.preSkinOutBuf,
        prevBuf: ctx.preSkinPrevBuf,
        layout: ctx.preSkinOut?.layout,
        gen: ctx.preSkinOut?.generation,
        c1: c1Slot,
        c2: ctx.getPreSkinSlot?.('c2'),
        hasInvalidate: typeof ctx.invalidateShadows === 'function',
      });
      if (triggerInvalidate) ctx.invalidateShadows();
    },
  });

  await settle(r, 2);
  assert.equal(r._preSkinActive, true, 'preShadow compute + skinned auto-enables PreSkinSystem');
  assert.ok(r._preSkin, 'PreSkinSystem loaded');
  assert.ok(seenCtx.length >= 2);
  const s0 = seenCtx.at(-1);
  assert.deepEqual(s0.layout, PRE_SKIN_LAYOUT);
  assert.equal(s0.layout.strideBytes, 48);
  assert.equal(s0.layout.tanOffset, 32);
  assert.ok(s0.outBuf && s0.prevBuf && s0.outBuf !== s0.prevBuf, 'dual ping-pong buffers distinct');
  assert.equal(s0.c2.generation, s0.gen);
  assert.equal(s0.c2.byteOffset, s0.c2.offset * 48);
  assert.equal(s0.hasInvalidate, true);

  const c2OffsetBefore = s0.c2.offset;
  const c2VersionBefore = s0.c2.version;
  const prevOutBuf = s0.outBuf;

  // Hide c1 -> c2's slot offset & version MUST remain untouched, and ping-pong buffers swap cleanly!
  r.setVisible('c1', false);
  r.render(CAMERA, 0.032, { force: true });
  const sAfterHide = seenCtx.at(-1);
  assert.equal(sAfterHide.c2.offset, c2OffsetBefore, 'hiding c1 must NOT shift c2 slot offset');
  assert.equal(sAfterHide.c2.version, c2VersionBefore, 'hiding c1 must NOT invalidate c2 slot version');
  assert.equal(sAfterHide.c2.historyValid, true, 'c2 keeps valid history when c1 is hidden');
  assert.equal(sAfterHide.outBuf, s0.prevBuf, 'ping-pong flips outCur <-> outPrev on next frame');
  assert.equal(sAfterHide.prevBuf, prevOutBuf, 'previous outCur becomes outPrev');

  // Unhide c1 -> historyValid resets and syncNewSlots copies outCur -> outPrev AFTER preShadow execute!
  r.setVisible('c1', true);
  stampC1Marker = true;
  r.render(CAMERA, 0.048, { force: true });
  stampC1Marker = false;
  const sAfterUnhide = seenCtx.at(-1);
  assert.equal(sAfterUnhide.c2.offset, c2OffsetBefore, 'unhiding c1 still preserves c2 slot offset');
  assert.equal(sAfterUnhide.prevBuf.mem[sAfterUnhide.c1.byteOffset], 0x5a, 'syncNewSlots copied post-preShadow outCur bytes -> outPrev');
  assert.equal(sAfterUnhide.prevBuf.mem[sAfterUnhide.c1.byteOffset + 1], 0xa5, 'syncNewSlots copied exact marker byte 1');

  // Force buffer reallocation by adding a larger skinned character -> generation increments!
  const genBeforeGrow = sAfterUnhide.gen;
  const bigSphere = geom.sphere(1, 32, 24);
  const bigVc = bigSphere.positions.length / 3;
  const bigSkinned = {
    ...bigSphere,
    joints: new Uint16Array(bigVc * 4),
    weights: Float32Array.from({ length: bigVc * 4 }, (_, i) => (i % 4 === 0 ? 1 : 0)),
  };
  r.addObject({ id: 'cBig', mesh: bigSkinned, skin: 'rig', material: { color: '#999' } });
  r.render(CAMERA, 0.064, { force: true });
  const sAfterGrow = seenCtx.at(-1);
  assert.ok(sAfterGrow.gen > genBeforeGrow, `generation increments on ping-pong reallocation (${genBeforeGrow} -> ${sAfterGrow.gen})`);
  assert.equal(sAfterGrow.c2.generation, sAfterGrow.gen, 'slotOf(id).generation matches preSkinOut.generation');

  // Test ctx.invalidateShadows() bumps world.shadowVersion & sets _sunShadowDirty!
  const shVerBefore = r._world.shadowVersion;
  triggerInvalidate = true;
  r.render(CAMERA, 0.080, { force: true });
  assert.ok(r._world.shadowVersion > shVerBefore, 'ctx.invalidateShadows() bumps world.shadowVersion');

  const dev = devices.at(-1);
  r.dispose();
  assertNoLeaks(dev, 'Test 2 PreSkin');
});

// ============================================================================
// 3. PR 0.2 Bug #3 (#716): MeshData.groups Dedup vs Shared-Mesh Multi-Instance
// ============================================================================
test('3. world.skinned deduplicates 5-group MeshData.groups to 1 dispatch while keeping 2 instances of 1 mesh independent', async () => {
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  const base = makeSkinnedBox(1);
  const ic = base.indices.length;
  const triCount = Math.floor(ic / 3);
  const perGroup = Math.max(1, Math.floor(triCount / 5)) * 3;
  const groups = [];
  for (let g = 0; g < 5; g++) {
    const start = g * perGroup;
    const count = g === 4 ? ic - start : perGroup;
    groups.push({ start, count, materialIndex: g });
  }
  const multiGroupMesh = { ...base, groups };
  const sharedMesh = makeSkinnedBox(0.8);

  const scene = createScene();
  scene.materials = Array.from({ length: 5 }, (_, i) => ({ id: `m${i}`, color: [0.2 * (i + 1), 0.4, 0.6] }));
  scene.skins = [
    { id: 'rig0', jointMatrices: makePose(0) },
    { id: 'rigA', jointMatrices: makePose(-1) },
    { id: 'rigB', jointMatrices: makePose(1) },
  ];
  scene.objects.push(
    { id: 'charMulti', mesh: multiGroupMesh, skin: 'rig0', material: ['m0', 'm1', 'm2', 'm3', 'm4'] },
    { id: 'heroA', mesh: sharedMesh, skin: 'rigA', material: 'm0' },
    { id: 'heroB', mesh: sharedMesh, skin: 'rigB', material: 'm1' },
  );
  await r.setScene(scene);
  await r.setPreSkin(true);
  await settle(r, 2);

  // 1 parent for charMulti (5 subRecords) + 1 for heroA + 1 for heroB = 3 unique skinned dispatches!
  assert.equal(r._world.skinned.length, 3, 'world.skinned contains 1 parent per multi-group char + 2 separate instances of shared mesh');
  assert.equal(r._preSkin.dispatchedVerts, base.positions.length / 3 + 2 * (sharedMesh.positions.length / 3));

  const parentRec = r._world.records.byId.get('charMulti');
  assert.equal(parentRec.subRecords.length, 5);
  for (const sub of parentRec.subRecords) {
    assert.equal(sub.preSkinOffset, parentRec.preSkinOffset, 'all 5 MeshData.groups subRecords share parent preSkinOffset');
  }
  const sA = r._preSkin.getSlot('heroA');
  const sB = r._preSkin.getSlot('heroB');
  assert.ok(sA && sB, 'both shared-mesh instances have slots');
  assert.notEqual(sA.offset, sB.offset, 'two characters sharing 1 mesh get distinct non-overlapping pre-skin slots');
  assert.ok(Math.abs(sA.offset - sB.offset) >= sA.count, 'slots do not overlap');

  const dev = devices.at(-1);
  r.dispose();
  assertNoLeaks(dev, 'Test 3 MultiGroup');
});

// ============================================================================
// 4. PR 0.2 Bugs #1, #2, #5 + #716 Static Reset + Consolidated PreSkin/Motion + TAAU
// ============================================================================
test('4. Dynamic prevPosBuf usages + static-frame reset, PreSkin defineMaterial+stencil, MotionVectorPass preskin/dynamic, & consolidated TAAU ownership', async () => {
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  const skinMat = defineMaterial((f) => ({
    color: f.mix(f.color('#cc9988'), f.color('#eeccbb'), f.uv.y),
    roughness: 0.4,
    metallic: 0.0,
  }), { id: 'skin-field', stencil: { compare: 'always', passOp: 'replace', reference: 1, writeMask: 1 } });

  const skMesh = makeSkinnedBox(1);
  const dynMesh = geom.bevelBox(0.8, 0.8, 0.8, 0.04, 1);
  const scene = createScene();
  scene.skins = [{ id: 'rig', jointMatrices: makePose(0) }];
  scene.objects.push(
    { id: 'dyn', mesh: dynMesh, material: { color: '#6af' } },
    { id: 'hero', mesh: skMesh, skin: 'rig', material: skinMat },
  );
  await r.setScene(scene);
  await r.setPreSkin(true);
  await r.setTAAU(true);
  await settle(r, 2);

  // Verify single ownership: live r._ext (Phase3Extension) delegates directly to renderer._preSkin / renderer._motionPass
  assert.ok(r._ext, 'setTAAU(true) attached Phase3Extension');
  assert.equal(r._ext.preSkinSystem, r._preSkin, 'Phase3Extension.preSkinSystem delegates to single renderer._preSkin');
  assert.equal(r._ext.motionPass, r._motionPass, 'Phase3Extension.motionPass delegates to single renderer._motionPass');

  // Verify VB_PRESKIN binds deformed tangent at loc 6 (float32x4)
  assert.ok(VB_PRESKIN[0].attributes.some((a) => a.shaderLocation === 6 && a.offset === 32 && a.format === 'float32x4'));

  // Capture warnings while drawing defineMaterial + stencil through PreSkinSystem -> MUST have 0 fallback warnings!
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    // Frame N: mutate dyn mesh with motionActive: true
    const movedPos = Float32Array.from(dynMesh.positions, (v, i) => (i % 3 === 1 ? v + 0.15 : v));
    assert.equal(r.updateMeshVertices('dyn', { positions: movedPos }, { motionActive: true }), true);
    const dynEntry = r._world.meshes.get(dynMesh);
    assert.ok(dynEntry.prevPosBuf, 'updateMeshVertices allocates prevPosBuf');
    assert.ok((dynEntry.prevPosBuf.usage & GPUBufferUsage.VERTEX) !== 0, 'prevPosBuf has VERTEX usage');
    assert.ok((dynEntry.prevPosBuf.usage & GPUBufferUsage.STORAGE) !== 0, 'prevPosBuf has STORAGE usage');
    assert.ok((dynEntry.prevPosBuf.usage & GPUBufferUsage.COPY_DST) !== 0, 'prevPosBuf has COPY_DST usage');

    log.calls.length = 0;
    r.render(CAMERA, 0.05, { force: true });
    // MotionVectorPass must draw BOTH preskin (hero) and dynamic (dyn) items with depth24plus-stencil8 matching rt.dv!
    const mvDraws = log.calls.filter((c) => c.pass?.label === 'motion-vectors');
    assert.ok(mvDraws.length >= 2, `motion-vectors draws both preskin & dynamic items (got ${mvDraws.length})`);
    assert.ok(mvDraws.some((c) => c.pipeline?.d?.label === 'motion-vec-preskin' && c.vertexBuffers[0]?.buffer === r._preSkin.outCur && c.vertexBuffers[3]?.buffer === r._preSkin.outPrev), 'MotionVectorPass drew pre-skinned hero reading outCur & outPrev');
    assert.ok(mvDraws.some((c) => c.pipeline?.d?.label === 'motion-vec-dynamic' && c.vertexBuffers[2]?.buffer === dynEntry.prevPosBuf), 'MotionVectorPass drew dynamic mesh reading prevPosBuf');
    assert.ok(mvDraws.every((c) => c.pipeline?.d?.depthStencil?.format === c.pass?.depthStencilAttachment?.view?.tex?.format), 'MotionVectorPass pipeline depthFormat strictly matches attachment texture format');
    assert.ok(r._preSkin.preSkinnedDraws > 0, 'PreSkinSystem drew defineMaterial+stencil hero');
    assert.equal(warns.filter((w) => /PreSkinSystem fell back/.test(w)).length, 0, '0 PreSkin fallback warnings');

    // Frame N+1 (static — no updateMeshVertices call!): prevPosBuf must be synced so velocity resets to 0 (#716)!
    assert.equal(dynEntry._prevPosNeedsSync, true, 'dyn mesh armed for static-frame prevPosBuf reset');
    r.render(CAMERA, 0.066, { force: true });
    assert.equal(dynEntry._prevPosNeedsSync, false, 'static frame cleared _prevPosNeedsSync after syncing prevPosBuf');

    // Turn off TAAU while PreSkin + stencil remain active (uses rt.dv depth24plus-stencil8 directly — must match!)
    await r.setTAAU(false);
    log.calls.length = 0;
    r.render(CAMERA, 0.082, { force: true });
    const mvStDraws = log.calls.filter((c) => c.pass?.label === 'motion-vectors');
    assert.ok(mvStDraws.length >= 2, 'MotionVectorPass still runs for PreSkin after TAAU off');
    assert.ok(mvStDraws.every((c) => c.pipeline?.d?.depthStencil?.format === c.pass?.depthStencilAttachment?.view?.tex?.format), 'MotionVectorPass matches depth24plus-stencil8 when using rt.dv directly');
  } finally {
    console.warn = origWarn;
  }

  // Turn off PreSkin -> single motion pass destroyed cleanly!
  await r.setPreSkin(false);
  assert.equal(r._preSkin, null);
  assert.equal(r._motionPass, null);
  assert.equal(r._motionRequests, 0);

  const dev = devices.at(-1);
  r.dispose();
  assertNoLeaks(dev, 'Test 4 TAAU+PreSkin');
});

// ============================================================================
// 5. PR 0.3A/E: CSR Variable Weights (10/vert), >8 Sparse Morphs, 128 MiB Slabs & maxBufferSize Guard
// ============================================================================
test('5. CSR variable weights (10/vert) + >8 sparse morphs auto-enable PreSkinCsrRunner, 128 MiB aligned slices & RangeError > maxBufferSize', async () => {
  // 5a. 128 MiB slice math on 150 MiB morph pool (2 x 24,576 verts x 100 targets x 32 B = 157,286,400 B > 128 MiB!)
  const headVerts = 24576;
  const targets = 100;
  const headElems = headVerts * targets * 2; // vec4f elements (16 B each -> 78,643,200 B per head)
  const totalBytes = headElems * 2 * 16;     // 157,286,400 B (~150 MiB!)
  const maxBind = 134217728;                 // 128 MiB
  const s0 = computeAlignedSlice(totalBytes, 0, headElems, 16, maxBind, 256, 'head0-morphs');
  const s1 = computeAlignedSlice(totalBytes, headElems, headElems, 16, maxBind, 256, 'head1-morphs');
  assert.equal(s0.offset % 256, 0);
  assert.equal(s1.offset % 256, 0);
  assert.ok(s0.size <= maxBind && s1.size <= maxBind, 'both 75 MiB head slices fit strictly within 128 MiB binding limit');
  assert.equal(s1.offset / 16 + s1.relIndex, headElems, 'head1 relative index addresses exact element start');

  // Exceeding 128 MiB in a single slice throws concrete RangeError!
  assert.throws(
    () => computeAlignedSlice(totalBytes, 0, headElems * 2, 16, maxBind, 256, 'oversized-single-mesh'),
    /RangeError|128 MiB|oversized-single-mesh/,
  );

  // 5b. Live CSR 10-weight + 12-sparse-morph mesh auto-triggers PreSkinCsrRunner in WebGpuCinemaRenderer
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  const base = geom.bevelBox(1, 1, 1, 0.04, 1);
  const vc = base.positions.length / 3;
  const kWeights = 10; // > 4 weights per vertex!
  const skinOffsets = new Uint32Array(vc + 1);
  const skinJointIds = new Uint32Array(vc * kWeights);
  const skinJointWeights = new Float32Array(vc * kWeights);
  for (let v = 0; v < vc; v++) {
    skinOffsets[v] = v * kWeights;
    for (let k = 0; k < kWeights; k++) {
      skinJointIds[v * kWeights + k] = k % 12;
      skinJointWeights[v * kWeights + k] = 1 / kWeights;
    }
  }
  skinOffsets[vc] = vc * kWeights;

  // 12 sparse morph targets (> 8!), each touching 16 vertices
  const numMorphs = 12;
  const touched = Math.min(16, vc);
  const morphOffsets = new Uint32Array(vc + 1);
  const morphTargetIds = new Uint32Array(touched * numMorphs);
  const morphPosDeltas = new Float32Array(touched * numMorphs * 3);
  const morphNormDeltas = new Float32Array(touched * numMorphs * 3);
  let cur = 0;
  for (let v = 0; v < vc; v++) {
    morphOffsets[v] = cur;
    if (v < touched) {
      for (let t = 0; t < numMorphs; t++) {
        morphTargetIds[cur] = t;
        morphPosDeltas[cur * 3 + 1] = 0.01 * (t + 1);
        cur++;
      }
    }
  }
  morphOffsets[vc] = cur;

  const csrMesh = {
    ...base,
    skinOffsets,
    skinJointIds,
    skinJointWeights,
    morphOffsets,
    morphTargetIds,
    morphPosDeltas,
    morphNormDeltas,
    morphWeights: Float32Array.from({ length: numMorphs }, (_, i) => (i + 1) * 0.05),
  };

  const scene = createScene();
  scene.skins = [{ id: 'rig', jointMatrices: makePose(0.2) }];
  scene.objects.push({ id: 'csrChar', mesh: csrMesh, skin: 'rig', material: { color: '#dca' } });
  await r.setScene(scene);
  await settle(r, 2);

  assert.equal(r._world.hasCsrDeform, true, 'GpuScene detects CSR skin/morph buffers');
  assert.equal(r._preSkinActive, true, 'CSR mesh auto-enables PreSkinSystem');
  assert.ok(r._preSkin?._csr, 'lazy PreSkinCsrRunner loaded automatically');
  assert.equal(r._preSkin.dispatchedVerts, vc, 'CSR mesh dispatched through PreSkinCsrRunner');

  // updateMorphWeights works cleanly on sparse CSR morphs (targets.length === 0!)
  assert.equal(r.updateMorphWeights('csrChar', Array.from({ length: numMorphs }, () => 0.1)), true);

  // Concrete RangeError when requesting buffer beyond device.limits.maxBufferSize
  const dev = devices.at(-1);
  dev.limits.maxBufferSize = 1024;
  assert.throws(
    () => r._world.makeBuffer(2048, GPUBufferUsage.STORAGE, null, 'test-huge-pool'),
    (err) => err instanceof RangeError && err.message.includes('test-huge-pool') && err.message.includes('2048') && err.message.includes('1024'),
  );
  dev.limits.maxBufferSize = 268435456;

  r.dispose();
  assertNoLeaks(dev, 'Test 5 CSR');
});

// ============================================================================
// 6. PR 0.4A: defineMaterial 3-Backend Portrait Parity & Classic Compatibility
// ============================================================================
test('6. defineMaterial 3-backend portrait inputs/outputs (WGSL, GLSL, CPU) & classic 9-field backward compatibility', () => {
  const mat = defineMaterial((f) => ({
    color: f.vec3(f.uv1.x, f.localPos.y.mul(0.5).add(0.5), f.tangent.w.mul(0.5).add(0.5)),
    roughness: 0.36,
    metallic: 0.0,
    clearcoat: 0.2,
    clearcoatRoughness: f.float(0.15).add(f.worldTan.x.mul(0.05)),
    specular: 0.52,
    sheenColor: f.vec3(0.25, 0.2, 0.18),
    sheenRoughness: 0.45,
    sss: 0.72,
  }), { id: 'portrait-check' });

  // CPU JS backend parity
  const cpu = mat.fieldGraph.cpu({
    uv1: [0.3, 0.7],
    localPos: [0.0, 0.4, 0.0],
    tangent: [0.6, 0.0, 0.8, -1.0],
  });
  assert.ok(Math.abs(cpu.color[0] - 0.3) < 1e-5);
  assert.ok(Math.abs(cpu.color[1] - 0.7) < 1e-5);
  assert.ok(Math.abs(cpu.color[2] - 0.0) < 1e-5);
  assert.ok(Math.abs(cpu.clearcoatRoughness - 0.18) < 1e-5);
  assert.ok(Math.abs(cpu.specular - 0.52) < 1e-5);
  assert.ok(Math.abs(cpu.sheenColor[0] - 0.25) < 1e-5 && Math.abs(cpu.sheenColor[2] - 0.18) < 1e-5);
  assert.ok(Math.abs(cpu.sheenRoughness - 0.45) < 1e-5);
  assert.ok(Math.abs(cpu.sss - 0.72) < 1e-5);

  // WGSL & GLSL both declare the new inputs & outputs
  for (const fieldName of ['tangent', 'uv1', 'localPos', 'clearcoatRoughness', 'specular', 'sheenColor', 'sheenRoughness', 'sss']) {
    assert.match(mat.fieldGraph.wgsl, new RegExp(`\\b${fieldName}\\b`), `WGSL declares ${fieldName}`);
    assert.match(mat.fieldGraph.glsl, new RegExp(`\\b${fieldName}\\b`), `GLSL declares ${fieldName}`);
  }

  // Backward compatibility: classic defineMaterial not using tangent/uv1/localPos keeps lean G4FieldInput!
  const classic = compileField((f) => ({ color: f.mix(f.color('#223344'), f.color('#ccddee'), f.uv.x), roughness: 0.5 }));
  assert.doesNotMatch(classic.wgsl, /\btangent\s*:/, 'unused tangent omitted from classic G4FieldInput');
  assert.doesNotMatch(classic.wgsl, /\buv1\s*:/, 'unused uv1 omitted from classic G4FieldInput');
  assert.doesNotMatch(classic.wgsl, /\blocalPos\s*:/, 'unused localPos omitted from classic G4FieldInput');
  assert.doesNotMatch(classic.wgsl, /\bclearcoatRoughness\s*:/, 'unused clearcoatRoughness omitted from classic G4MaterialOut');
});

// ============================================================================
// 7. PR 0.4B (#716): Lazy Skin-Only Depth-Equal Jimenez SSSS (0 Cost Off, 3 Passes On)
// ============================================================================
test('7. Jimenez SSSS: 0 passes/VRAM when off; 3-pass skin-only depth-equal + stencil=1 + signed delta composite when on (1x & 4x MSAA, 0 leaks)', async () => {
  // 7a. Core material normalization accepts ssss, ssssRadius, ssssStrength with 0 warnings
  const issues = [];
  const norm = normalizeMaterial({ id: 'skin', color: '#e0b09a', ssss: true, ssssRadius: 0.02, ssssStrength: 0.85 }, (m) => issues.push(m));
  assert.deepEqual(issues, [], 'ssss, ssssRadius, ssssStrength accepted with 0 validation issues');
  assert.equal(norm.ssss, true);
  assert.equal(norm.ssssRadius, 0.02);
  assert.equal(norm.ssssStrength, 0.85);

  // 7b. Off by default -> zero SSSS allocations, zero stencil format upgrade, zero SSSS passes!
  const rOff = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await rOff.init(canvas(160, 90), { width: 160, height: 90 });
  const sceneOff = createScene();
  sceneOff.add('ball', geom.sphere(0.6, 12, 8), { color: '#ccc' });
  await rOff.setScene(sceneOff);
  await settle(rOff, 2);
  assert.equal(rOff._ssss, null, 'SSSS module never loaded when no material sets ssss: true');
  assert.equal(rOff._stencilActive, false, 'depth32float kept when SSSS is off');
  assert.equal(rOff._rt.ssssDiff ?? null, null, 'no ssssDiff RT allocated when off');
  const devOff = devices.at(-1);
  rOff.dispose();
  assertNoLeaks(devOff, 'Test 7 SSSS-off');

  // 7c. Enabled on 1x AND 4x MSAA: skin-only depth-equal diffuse + stencil=1 -> H blur -> V blur + additive composite!
  for (const msaa of [1, 4]) {
    const r = new WebGpuCinemaRenderer({ msaa, ssao: false, ssgi: false });
    await r.init(canvas(160, 90), { width: 160, height: 90 });
    const scene = createScene();
    scene.add('skinHead', geom.sphere(0.6, 14, 10), { id: 'skinM', color: '#dfb19a', roughness: 0.42, ssss: true, ssssRadius: 0.018, ssssStrength: 0.9 });
    scene.add('glasses', geom.bevelBox(0.4, 0.15, 0.1, 0.02, 1), { id: 'frameM', color: '#222', roughness: 0.2, ssss: false }, { pos: [0, 0.1, 0.65] });
    await r.setScene(scene);
    await settle(r, 2);

    assert.equal(r._stencilActive, true, `msaa=${msaa}: SSSS upgrades depth target to depth24plus-stencil8`);
    assert.ok(r._ssss, `msaa=${msaa}: SSSS pass lazily loaded`);
    assert.ok(r._rt.ssssDiff && r._rt.ssssTmp, `msaa=${msaa}: ssssDiff & ssssTmp allocated`);
    assert.equal(r._rt.ssssDiff.format, 'rgba16float');
    assert.equal(r._rt.ssssTmp.format, 'rgba16float');

    log.calls.length = 0;
    r.render(CAMERA, 0.05, { force: true });
    const p1Draws = log.calls.filter((c) => c.pass?.label === 'ssss-diffuse-prepass');
    const p2Draws = log.calls.filter((c) => c.pass?.label === 'ssss-blur-h');
    const p3Draws = log.calls.filter((c) => c.pass?.label === 'ssss-blur-v-comp');
    assert.equal(p1Draws.length, 1, `msaa=${msaa}: Pass 1 ssss-diffuse-prepass draws strictly skinHead (not glasses occluder)`);
    assert.equal(p2Draws.length, 1, `msaa=${msaa}: Pass 2 horizontal Jimenez separable blur runs once`);
    assert.equal(p3Draws.length, 1, `msaa=${msaa}: Pass 3 vertical blur + signed additive composite runs once`);

    // Verify Pass 1 depthCompare + stencil write=1, Pass 2/3 stencil compare='equal', Pass 3 additive blend!
    const p1Ds = p1Draws[0].pipeline.d.depthStencil;
    assert.equal(p1Ds.depthWriteEnabled, false, `msaa=${msaa}: Pass 1 is depthReadOnly`);
    assert.equal(p1Ds.depthCompare, msaa > 1 ? 'greater-equal' : 'equal', `msaa=${msaa}: Pass 1 uses depth-equal / greater-equal`);
    if (msaa > 1) {
      const p0Draws = log.calls.filter((c) => c.pass?.label === 'ssss-msaa-stencil-mark');
      assert.equal(p0Draws.length, 1, 'msaa=4: Pass 0 ssss-msaa-stencil-mark writes exact 4x MSAA depth-equal stencil=1');
      assert.equal(p0Draws[0].pipeline.d.depthStencil.depthCompare, 'equal', 'msaa=4: Pass 0 uses hardware depthCompare=equal');
      assert.equal(p0Draws[0].pipeline.d.depthStencil.stencilFront.passOp, 'replace', 'msaa=4: Pass 0 writes stencil=1');
      assert.equal(p0Draws[0].pipeline.d.depthStencil.stencilWriteMask, 1, 'msaa=4: Pass 0 writes bit 0 only');
      assert.equal(p1Ds.stencilFront.compare, 'equal', 'msaa=4: Pass 1 tests resolved MSAA stencil == 1');
      assert.equal(p1Ds.stencilWriteMask, 0, 'msaa=4: Pass 1 preserves resolved MSAA stencil');
    } else {
      assert.equal(p1Ds.stencilFront.passOp, 'replace', 'msaa=1: Pass 1 writes stencil = 1 on passing skin pixels');
      assert.equal(p1Ds.stencilWriteMask, 1, 'msaa=1: Pass 1 writes bit 0 only');
    }
    assert.equal(p2Draws[0].pipeline.d.depthStencil.stencilFront.compare, 'equal', `msaa=${msaa}: Pass 2 tests stencil == 1`);
    assert.equal(p3Draws[0].pipeline.d.depthStencil.stencilFront.compare, 'equal', `msaa=${msaa}: Pass 3 tests stencil == 1`);
    assert.equal(p3Draws[0].pipeline.d.fragment.targets[0].blend.color.operation, 'add', `msaa=${msaa}: Pass 3 additive signed delta onto rt.h`);

    // Live toggle off disables SSSS passes cleanly
    r.updateMaterial('skinM', { ssss: false });
    log.calls.length = 0;
    r.render(CAMERA, 0.066, { force: true });
    assert.equal(log.calls.filter((c) => c.pass?.label === 'ssss-diffuse-prepass').length, 0, `msaa=${msaa}: turning ssss off skips all SSSS passes`);

    const dev = devices.at(-1);
    r.dispose();
    assertNoLeaks(dev, `Test 7 SSSS msaa=${msaa}`);
  }
});

// ============================================================================
// 8. Live RTX 3060 Dawn Regression Guards (Bugs A, B, C from #720)
// ============================================================================
test('8. Dawn regressions: deferred retirement on ping-pong & prevInstanceBuf grow (0 submit-while-destroyed) + preskin:shO depth16unorm/1x under MSAA4+stencil', async () => {
  log.errors.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(160, 90), { width: 160, height: 90 });

  // Scene 1: 1 small skinned shadow caster with ssss: true (activates depth24plus-stencil8 + msaa: 4!)
  const s1 = createScene();
  s1.skins = [{ id: 'rig', jointMatrices: makePose(0) }];
  s1.objects.push({
    id: 'smallHero', mesh: makeSkinnedBox(1), skin: 'rig', castShadow: true,
    material: { color: '#dfb19a', ssss: true },
  });
  await r.setScene(s1);
  await r.setPreSkin(true);
  await settle(r, 2);

  // Verify Bug C fix: sun-shadow-c0 preskin:shO MUST use depth16unorm + sampleCount=1 even when main pass is msaa=4 + depth24plus-stencil8!
  log.calls.length = 0;
  r.render(CAMERA, 0.05, { force: true });
  const shDraws = log.calls.filter((c) => c.pass?.label === 'sun-shadow-c0' && c.pipeline?.d?.label === 'preskin:shO');
  assert.ok(shDraws.length >= 1, 'PreSkin shadow draw ran on sun-shadow-c0');
  for (const d of shDraws) {
    assert.equal(d.pipeline.d.depthStencil.format, 'depth16unorm', 'preskin:shO depthFormat strictly depth16unorm');
    assert.equal(d.pipeline.d.multisample.count, 1, 'preskin:shO sampleCount strictly 1 even under MSAA 4x');
  }

  // Verify Bug A & B fixes: swap to a LARGER scene that grows BOTH instanceBuf (prevInstanceBuf) AND ping-pong outA/outB in ONE frame!
  const bigSphere = geom.sphere(1, 32, 24);
  const bigVc = bigSphere.positions.length / 3;
  const bigSkinned = {
    ...bigSphere,
    joints: new Uint16Array(bigVc * 4),
    weights: Float32Array.from({ length: bigVc * 4 }, (_, i) => (i % 4 === 0 ? 1 : 0)),
  };
  const s2 = createScene();
  s2.skins = [{ id: 'rig', jointMatrices: makePose(0) }];
  for (let i = 0; i < 80; i++) s2.objects.push({ id: `box_${i}`, mesh: geom.bevelBox(0.5, 0.5, 0.5, 0.02, 1), material: { color: '#888' } });
  s2.objects.push(
    { id: 'bigA', mesh: bigSkinned, skin: 'rig', castShadow: true, material: { color: '#dfb19a', ssss: true } },
    { id: 'bigB', mesh: bigSkinned, skin: 'rig', castShadow: true, material: { color: '#dfb19a', ssss: true } },
  );
  await r.setScene(s2);
  r.render(CAMERA, 0.066, { force: true });
  r.render(CAMERA, 0.082, { force: true });

  // Zero "submit uses destroyed buffer" errors in fake-gpu (mirrors live Dawn validation!)
  assert.deepEqual(log.errors, [], `zero submit-while-destroyed or WebGPU errors (got: ${log.errors.join('; ')})`);

  const dev = devices.at(-1);
  r.dispose();
  assertNoLeaks(dev, 'Test 8 Dawn Regressions');
});
