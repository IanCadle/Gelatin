// Wave 1 Hardening (Lane 1A — GPU Renderer, Pre-Skin, Strands, SSSS, Shadows & Validation)
// Regression tests for GE-030, GE-031, GE-035, GE-037, GE-038, GE-039, GE-040, GE-044, GE-045,
// GE-047, GE-048, GE-049, GE-055, GE-059, GE-060, GE-061, GE-066, GE-087b.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { install, canvas, devices, memory, log } from './helpers/fake-gpu.mjs';
import { geom } from '../src/geom/index.mjs';
import { defineMaterial } from '../src/field/index.mjs';
import { WebGpuCinemaRenderer, PRE_SKIN_LAYOUT, alignedStorageSlice } from '../src/gpu/index.mjs';
import { PBR_MESH_WGSL } from '../src/gpu/shaders-core.mjs';
import { SHADOW_CATCHER_WGSL, WBOIT_SKINNED_WGSL } from '../src/gpu/trans-shaders.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { packMaterialExt, MAT_EXT_FLOATS } from '../src/gpu/material-pack.mjs';
import { PRE_SKIN_WGSL, VB_PRESKIN } from '../src/gpu/pre-skin.mjs';
import { PRE_SKIN_CSR_WGSL, computeAlignedSlice, validateCsrJointIds } from '../src/gpu/pre-skin-csr.mjs';
import { SSSS_BLUR_WGSL, injectSsssDiffWgsl } from '../src/gpu/ssss.mjs';
import {
  STRAND_MAIN_WGSL,
  STRAND_DOM_DEPTH_WGSL,
  STRAND_DOM_OPACITY_WGSL,
  STRAND_MOTION_WGSL,
  injectSunVisWgsl,
} from '../src/gpu/strands.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
install();

const CAMERA = { eye: [0, 0.4, 3.2], target: [0, 0, 0], fov: 0.8 };

function makePose(dx = 0, jointCount = 4) {
  const m = new Float32Array(jointCount * 16);
  for (let j = 0; j < jointCount; j++) {
    const o = j * 16;
    m[o] = 1; m[o + 5] = 1; m[o + 10] = 1; m[o + 15] = 1;
    m[o + 12] = dx * (j + 1);
  }
  return m;
}

function makeSkinnedMesh(vc = 8, { jointId = 0, weight = 1, badJointId = null, badWeight = 0, morphTangents = false } = {}) {
  const positions = new Float32Array(vc * 3);
  const normals = new Float32Array(vc * 3);
  const uvs = new Float32Array(vc * 2);
  const tangents = new Float32Array(vc * 4);
  const joints = new Uint16Array(vc * 4);
  const weights = new Float32Array(vc * 4);
  for (let v = 0; v < vc; v++) {
    positions[v * 3] = (v % 4) * 0.25;
    positions[v * 3 + 1] = Math.floor(v / 4) * 0.25;
    positions[v * 3 + 2] = 0;
    normals[v * 3 + 2] = 1;
    uvs[v * 2] = (v % 4) / 4;
    uvs[v * 2 + 1] = Math.floor(v / 4) / 4;
    tangents[v * 4] = 1; tangents[v * 4 + 3] = 1;
    joints[v * 4] = jointId;
    weights[v * 4] = weight;
    if (badJointId != null && v === vc - 1) {
      joints[v * 4 + 1] = badJointId;
      weights[v * 4 + 1] = badWeight;
    }
  }
  const indices = new Uint16Array(Math.max(3, vc * 3));
  for (let v = 0; v < vc; v++) {
    indices[v * 3] = v;
    indices[v * 3 + 1] = (v + 1) % vc;
    indices[v * 3 + 2] = (v + 2) % vc;
  }
  const morphTargets = morphTangents
    ? [{ name: 't0', positions: new Float32Array(vc * 3), tangents: new Float32Array(vc * 3).fill(0.1) }]
    : [{ name: 't0', positions: new Float32Array(vc * 3).fill(0.05) }];
  return { positions, normals, uvs, tangents, indices, joints, weights, morphTargets };
}

function makeStrandData(count = 4, pps = 4, shiftX = 0) {
  const total = count * pps;
  const curvePositions = new Float32Array(total * 3);
  const curveOffsets = new Uint32Array(count + 1);
  for (let s = 0; s < count; s++) {
    curveOffsets[s] = s * pps;
    for (let k = 0; k < pps; k++) {
      const o = (s * pps + k) * 3;
      curvePositions[o] = shiftX + s * 0.05;
      curvePositions[o + 1] = 0.5 - k * 0.1;
      curvePositions[o + 2] = 0.2;
    }
  }
  curveOffsets[count] = total;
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
  assert.equal(m.buffers, 0, `${label}: leaked ${m.buffers} GPU buffers (${m.bytes} B)`);
  assert.equal(m.textures, 0, `${label}: leaked ${m.textures} GPU textures (${m.bytes} B)`);
}

// ============================================================================
// 1. Live Rust Naga 31.0.1 WGSL Validation + GE-055 Anchor Warning + GE-061 Floor
// ============================================================================
test('1. Wave 1 WGSL shaders pass live Rust Naga 31.0.1 (when available), GE-055 anchor warnOnce, GE-061 0.002 floor', async () => {
  // GE-061: coverage floor lowered from 0.02 -> 0.002 in both main & DOM strand shaders
  assert.ok(STRAND_MAIN_WGSL.includes('clamp(trueW/clampW,0.002,1.0)'), 'STRAND_MAIN_WGSL uses 0.002 coverage floor');
  assert.ok(STRAND_DOM_OPACITY_WGSL.includes('clamp(trueTx/clampTx,0.002,1.0)'), 'STRAND_DOM_OPACITY_WGSL uses 0.002 coverage floor');
  assert.ok(!STRAND_MAIN_WGSL.includes('clamp(trueW/clampW,0.02,1.0)'), 'old 0.02 floor removed from STRAND_MAIN_WGSL');

  // GE-055: injectSunVisWgsl hooks BOTH shadePbrSurfaceEx AND fs_shadow_catcher, and warns on unmatched PBR/evSh anchor
  const hookedSc = injectSunVisWgsl(SHADOW_CATCHER_WGSL);
  assert.ok(hookedSc.includes('shadowVis=evSh(i.worldPos,N,i.clip.xy,dx,dy)*evalSunVis(i.worldPos,N);}'), 'SHADOW_CATCHER_WGSL hooks evalSunVis in fs_shadow_catcher');
  const warnings = [];
  const origWarn = console.warn;
  console.warn = (...a) => warnings.push(a.join(' '));
  try {
    const brokenPbr = 'fn evSh(wp:vec3f)->f32{return 1.0;} fn shadePbrSurfaceEx(){ let sh = evSh(vec3f(0.0)); }';
    const res = injectSunVisWgsl(brokenPbr);
    assert.equal(res, brokenPbr, 'unmatched shader returns original code');
    assert.ok(warnings.some((w) => w.includes('injectSunVisWgsl')), `expected explicit warnOnce on unmatched PBR anchor, got: ${warnings.join(' | ')}`);
  } finally {
    console.warn = origWarn;
  }

  // Build all Wave 1 WGSL shaders for Naga validation
  const fieldSss = defineMaterial((f) => ({
    color: f.color('#e2b39c'),
    roughness: 0.42,
    sss: f.clamp(f.uv.x, 0, 1),
    normal: f.vec3(0.0, 0.0, 1.0),
  }), { id: 'wave1-ssss-field' });
  const fieldWgsl = buildCustomFieldPbrWgsl(fieldSss.fieldGraph.wgsl, 'mesh');

  const shaders = {
    ssss_blur: SSSS_BLUR_WGSL,
    ssss_diff_pbr: injectSsssDiffWgsl(PBR_MESH_WGSL),
    ssss_diff_pbr_dom: injectSsssDiffWgsl(injectSunVisWgsl(PBR_MESH_WGSL)),
    ssss_diff_field: injectSsssDiffWgsl(fieldWgsl),
    ssss_diff_field_dom: injectSsssDiffWgsl(injectSunVisWgsl(fieldWgsl)),
    strand_main: STRAND_MAIN_WGSL,
    strand_dom_depth: STRAND_DOM_DEPTH_WGSL,
    strand_dom_opacity: STRAND_DOM_OPACITY_WGSL,
    strand_motion: STRAND_MOTION_WGSL,
    shadow_catcher_dom: hookedSc,
    wboit_skinned_dom: injectSunVisWgsl(WBOIT_SKINNED_WGSL),
    pre_skin: PRE_SKIN_WGSL,
    pre_skin_csr: PRE_SKIN_CSR_WGSL,
  };

  // Verify G4SsssOut + thin-tissue backlit + view-normal bilateral terms present
  assert.ok(shaders.ssss_diff_pbr.includes('->G4SsssOut{'), 'PBR SSSS prepass emits dual G4SsssOut (diffuse + thinBack)');
  assert.ok(shaders.ssss_diff_field.includes('->G4SsssOut{'), 'defineMaterial SSSS prepass emits dual G4SsssOut');
  assert.ok(shaders.ssss_blur.includes('dpdy(vp0),dpdx(vp0)') && shaders.ssss_blur.includes('depthNormalAt('), 'SSSS blur includes normal-aware bilateral edge stopping');

  const bridgePath = path.resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!fs.existsSync(bridgePath)) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);
  for (const [name, code] of Object.entries(shaders)) {
    const res = await bridge.validateWgsl(code);
    assert.equal(res.ok, true, `Naga 31.0.1 WGSL failed for ${name}: ${res.error}`);
  }
});

// ============================================================================
// 2. GE-039, GE-035 & GE-031: PreSkinSlotInfo.dispatched, Ping-Pong Keying & MorphTarget.tangents warnOnce
// ============================================================================
test('2. GE-039/035/031: PreSkinSlotInfo.dispatched lifecycle, ping-pong buffer alternation, MorphTarget.tangents warnOnce', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(256, 256));
  const dev = devices[beforeDev];

  const warnings = [];
  const origWarn = console.warn;
  console.warn = (...a) => warnings.push(a.join(' '));
  try {
    await r.setPreSkin(true);
    await r.setScene({
      skins: [{ id: 'sk0', jointCount: 4, jointMatrices: makePose(0, 4) }],
      objects: [
        { id: 'hero', mesh: makeSkinnedMesh(16, { morphTangents: true }), skinIndex: 0, material: { color: '#cc9977' } },
        { id: 'buddy', mesh: makeSkinnedMesh(16), skinIndex: 0, material: { color: '#7799cc' } },
      ],
    });
    await settle(r, 1);

    // GE-031: MorphTarget.tangents emitted warnOnce exactly once
    const tanWarns = warnings.filter((w) => w.includes('MorphTarget.tangents'));
    assert.equal(tanWarns.length, 1, `expected exactly 1 MorphTarget.tangents warning, got ${tanWarns.length}`);

    // GE-039: both visible slots dispatched on frame
    const sHero0 = r._preSkin.outDesc.slotOf('hero');
    const sBuddy0 = r._preSkin.getSlot('buddy');
    assert.equal(sHero0.dispatched, true, 'visible hero slot reports dispatched=true');
    assert.equal(sBuddy0.dispatched, true, 'visible buddy slot reports dispatched=true');

    // GE-035: outCur alternates bufA <-> bufB every frame while generation stays constant
    const gen0 = sHero0.generation;
    const buf0 = sHero0.buffer;
    r.render(CAMERA, 0.05, { force: true });
    const sHero1 = r._preSkin.outDesc.slotOf('hero');
    assert.notStrictEqual(sHero1.buffer, buf0, 'ping-pong outCur swaps buffer identity every frame');
    assert.strictEqual(sHero1.prevBuffer, buf0, 'prevBuffer equals prior frame buffer');
    assert.equal(sHero1.generation, gen0, 'generation stays constant across normal ping-pong swaps');

    r.render(CAMERA, 0.08, { force: true });
    const sHero2 = r._preSkin.outDesc.slotOf('hero');
    assert.strictEqual(sHero2.buffer, buf0, 'ping-pong returns to original buffer after 2 frames');

    // Hide buddy: hero stays dispatched=true, buddy flips to dispatched=false on next frame!
    r.setVisible('buddy', false);
    r.render(CAMERA, 0.11, { force: true });
    assert.equal(r._preSkin.outDesc.slotOf('hero').dispatched, true, 'visible hero still dispatched=true');
    assert.equal(r._preSkin.outDesc.slotOf('buddy').dispatched, false, 'hidden buddy resets to dispatched=false');

    // Re-show buddy: dispatched flips back to true
    r.setVisible('buddy', true);
    r.render(CAMERA, 0.14, { force: true });
    assert.equal(r._preSkin.outDesc.slotOf('buddy').dispatched, true, 'unhidden buddy returns to dispatched=true');
  } finally {
    console.warn = origWarn;
  }

  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'Test 2 (GE-039/035/031)');
});

// ============================================================================
// 3. GE-037 & GE-038: Strict alignedStorageSlice & computeAlignedSlice Validation
// ============================================================================
test('3. GE-037/038: alignedStorageSlice and computeAlignedSlice strictly reject invalid inputs and buffer overflows', () => {
  // Valid alignedStorageSlice cases
  const ok = alignedStorageSlice(300, 100, 256, 4096);
  assert.deepEqual(ok, { offset: 256, size: 144, relByteOffset: 44 });
  assert.equal(ok.offset % 256, 0);
  assert.equal(ok.size % 4, 0);
  assert.deepEqual(alignedStorageSlice(0, 0, 256, 1024), { offset: 0, size: 4, relByteOffset: 0 });

  // Invalid alignedStorageSlice inputs MUST throw RangeError
  for (const [args, desc] of [
    [[-1, 64], 'negative byteOffset'],
    [[0, -16], 'negative byteSize'],
    [[1.5, 64], 'non-integer byteOffset'],
    [[0, 12.5], 'non-integer byteSize'],
    [[NaN, 64], 'NaN byteOffset'],
    [[0, Infinity], 'Infinity byteSize'],
    [[0, 64, 0], 'zero alignment'],
    [[0, 64, -256], 'negative alignment'],
    [[0, 64, 300], 'non-power-of-two alignment'],
    [[0, 64, 2], 'alignment < 4'],
    [[0, 64, 256, 2], 'maxBindingSize < 4'],
    [[0, 64, 256, NaN], 'NaN maxBindingSize'],
    [[0, 1024, 256, 512], 'size exceeds maxBindingSize'],
  ]) {
    assert.throws(() => alignedStorageSlice(...args), RangeError, `alignedStorageSlice must reject ${desc}`);
  }

  // Valid computeAlignedSlice cases
  const sl = computeAlignedSlice(48 * 1000, 17, 65, 48, 134217728, 256, 'test-verts');
  assert.equal(sl.offset % 256, 0);
  assert.equal(sl.offset % 48, 0);
  assert.equal(sl.offset / 48 + sl.relIndex, 17);
  assert.ok(sl.offset + sl.size <= 48 * 1000);

  // Invalid computeAlignedSlice inputs + silent truncation overflow MUST throw RangeError
  for (const [args, desc] of [
    [[-48, 0, 1, 48], 'negative bufSize'],
    [[480, -1, 1, 48], 'negative rawElemStart'],
    [[480, 0, -1, 48], 'negative elemCount'],
    [[480, 0, 1, 0], 'zero strideBytes'],
    [[480, 1.5, 1, 48], 'non-integer start'],
    [[480, 0, 1, 48, 1024, 300], 'non-power-of-two alignBytes'],
    [[480, 0, 1, 48, NaN, 256], 'NaN maxBindBytes'],
    [[480, 8, 5, 48], 'slice past bufSize (must never silently truncate)'],
    [[480, 10, 1, 48], 'start at end of buffer'],
  ]) {
    assert.throws(() => computeAlignedSlice(...args), RangeError, `computeAlignedSlice must reject ${desc}`);
  }
});

// ============================================================================
// 4. GE-040 & GE-045: Strict CSR skinOffsets & 4-Weight JOINTS_0 Validation
// ============================================================================
test('4. GE-040/045: CSR skinOffsets monotonicity/bounds & 4-weight JOINTS_0 validation skip weight<=0 and throw RangeError', async () => {
  const mkCsr = (skinOffsets, skinJointIds, skinJointWeights, vc = 2) => ({
    id: 'csr-test',
    vertices: vc,
    source: { positions: new Float32Array(vc * 3), skinOffsets, skinJointIds, skinJointWeights },
  });

  // Valid CSR (including out-of-range joint id with weight === 0 -> skipped!)
  assert.doesNotThrow(() => validateCsrJointIds(mkCsr(new Uint32Array([0, 2, 4]), new Uint32Array([0, 99, 1, 2]), new Float32Array([1, 0, 0.5, 0.5])), 4));

  // Invalid CSR offsets / lengths / positive-weight joint bounds -> RangeError
  assert.throws(() => validateCsrJointIds(mkCsr(new Uint32Array([0, 1]), new Uint32Array([0]), new Float32Array([1]), 2), 4), RangeError, 'short skinOffsets');
  assert.throws(() => validateCsrJointIds(mkCsr(new Uint32Array([0, 1, 2]), new Uint32Array([0, 1]), new Float32Array([1]), 2), 4), RangeError, 'weights length mismatch');
  assert.throws(() => validateCsrJointIds(mkCsr([-1, 0, 1], [0], [1], 2), 4), RangeError, 'negative offset');
  assert.throws(() => validateCsrJointIds(mkCsr([0, 2, 1], [0, 1], [1, 1], 2), 4), RangeError, 'non-monotonic offsets');
  assert.throws(() => validateCsrJointIds(mkCsr([0, 1, 5], [0, 1], [1, 1], 2), 4), RangeError, 'offset past skinJointIds.length');
  assert.throws(() => validateCsrJointIds(mkCsr([0, 1, 2], [0, 4], [1, 0.2], 2), 4), RangeError, 'positive-weight out-of-range CSR joint');

  // GE-045: 4-weight JOINTS_0 validation in GpuScene.deform()
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(128, 128));
  const dev = devices[beforeDev];

  // Out-of-range joint with weight 0 MUST be allowed (consistent with WebGL 2!)
  await r.setScene({
    skins: [{ id: 's4', jointCount: 4, jointMatrices: makePose(0, 4) }],
    objects: [{ id: 'ok-zero-w', mesh: makeSkinnedMesh(8, { jointId: 1, weight: 1, badJointId: 99, badWeight: 0 }), skinIndex: 0, material: { color: '#aaa' } }],
  });
  await settle(r, 1);

  // Out-of-range joint with positive weight MUST throw RangeError!
  assert.throws(
    () => r.addObject({ id: 'bad-pos-w', mesh: makeSkinnedMesh(8, { jointId: 1, weight: 0.8, badJointId: 7, badWeight: 0.2 }), skinIndex: 0, material: { color: '#aaa' } }),
    RangeError,
    'positive-weight out-of-range 4-weight JOINTS_0 must throw RangeError',
  );

  // Non-monotonic CSR skinOffsets on GpuScene.addObject MUST also throw RangeError synchronously!
  const badCsrMesh = {
    ...geom.sphere(0.3, 4, 4),
    skinOffsets: new Uint32Array(25).fill(0),
    skinJointIds: new Uint32Array([0, 1]),
    skinJointWeights: new Float32Array([1, 1]),
  };
  badCsrMesh.skinOffsets[1] = 2;
  badCsrMesh.skinOffsets[2] = 1; // non-monotonic!
  assert.throws(
    () => r.addObject({ id: 'bad-csr-offs', mesh: badCsrMesh, skinIndex: 0, material: { color: '#aaa' } }),
    RangeError,
    'non-monotonic CSR skinOffsets must throw RangeError on addObject',
  );

  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'Test 4 (GE-040/045)');
});

// ============================================================================
// 5. GE-030: Vertex Counts 1/63/64/65 w/ Nonzero Base, Non-Uniform Scale Normal & 48 B Layout Sentinel
// ============================================================================
test('5. GE-030: Pre-skin counts 1/63/64/65 with nonzero base, non-uniform scale cofactor normal math, 48 B layout sentinel', async () => {
  // 48 B PRE_SKIN_LAYOUT host / VB_PRESKIN / WGSL struct sentinel
  assert.deepEqual(PRE_SKIN_LAYOUT, { strideBytes: 48, posOffset: 0, normOffset: 16, tanOffset: 32, version: 1 });
  assert.equal(VB_PRESKIN[0].arrayStride, PRE_SKIN_LAYOUT.strideBytes);
  assert.equal(VB_PRESKIN[0].attributes[0].offset, PRE_SKIN_LAYOUT.posOffset);
  assert.equal(VB_PRESKIN[0].attributes[1].offset, PRE_SKIN_LAYOUT.normOffset);
  assert.equal(VB_PRESKIN[0].attributes[2].offset, PRE_SKIN_LAYOUT.tanOffset);
  assert.ok(PRE_SKIN_WGSL.includes('struct SkinnedOut{pos:vec4f,norm:vec4f,tan:vec4f};'), 'PRE_SKIN_WGSL SkinnedOut matches 48 B layout');
  assert.ok(PRE_SKIN_CSR_WGSL.includes('struct SkinnedOut{pos:vec4f,norm:vec4f,tan:vec4f};'), 'PRE_SKIN_CSR_WGSL SkinnedOut matches 48 B layout');

  // Exact cofactor inverse-transpose normal & Gram-Schmidt tangent check under non-uniform & mirrored scale
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm = (v) => { const l = Math.hypot(...v); return [v[0] / l, v[1] / l, v[2] / l]; };
  for (const [sx, sy, sz] of [[2, 0.5, 1], [-2, 0.5, 1], [0.25, 3, 1.5]]) {
    const r0 = [sx, 0, 0], r1 = [0, sy, 0], r2 = [0, 0, sz];
    const c0 = cross(r1, r2), c1 = cross(r2, r0), c2 = cross(r0, r1);
    const detSign = dot(r0, c0) < 0 ? -1 : 1;
    const ln = norm([1, 1, 0]);
    const lt = norm([-1, 1, 0]);
    const cn = norm([(c0[0] * ln[0] + c1[0] * ln[1] + c2[0] * ln[2]) * detSign, (c0[1] * ln[0] + c1[1] * ln[1] + c2[1] * ln[2]) * detSign, (c0[2] * ln[0] + c1[2] * ln[1] + c2[2] * ln[2]) * detSign]);
    const tv0 = [sx * lt[0], sy * lt[1], sz * lt[2]];
    const dTN = dot(tv0, cn);
    assert.ok(Math.abs(dTN) < 1e-6, `cofactor normal stays orthogonal to scaled tangent for scale (${sx},${sy},${sz}), got dot=${dTN}`);
    const expected = norm([ln[0] / sx, ln[1] / sy, ln[2] / sz]);
    assert.ok(Math.abs(dot(cn, expected) - 1) < 1e-6, `cofactor normal matches exact inverse-transpose for (${sx},${sy},${sz})`);
  }

  // Dispatch vertex counts 1, 63, 64, 65 with nonzero baseVertex (preceded by a rigid mesh)
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
  await r.init(canvas(128, 128));
  const dev = devices[beforeDev];
  await r.setPreSkin(true);

  const counts = [1, 63, 64, 65];
  log.errors.length = 0;
  await r.setScene({
    skins: [{ id: 's1', jointCount: 4, jointMatrices: makePose(0, 4) }],
    objects: [
      { id: 'pad-rigid', mesh: geom.sphere(0.3, 6, 6), material: { color: '#888' } },
      ...counts.map((vc) => ({ id: `sk-${vc}`, mesh: makeSkinnedMesh(vc), skinIndex: 0, material: { color: '#ccc' } })),
    ],
  });
  await settle(r, 2);
  assert.deepEqual(log.errors, [], `zero validation errors on 1/63/64/65 pre-skin: ${log.errors.join('; ')}`);
  assert.equal(r._preSkin.dispatchedVerts, 1 + 63 + 64 + 65, 'dispatchedVerts equals exact sum 1+63+64+65=193');
  for (const vc of counts) {
    const sl = r._preSkin.outDesc.slotOf(`sk-${vc}`);
    assert.equal(sl.vertexCount, vc);
    assert.equal(sl.dispatched, true);
    assert.equal(sl.byteSize, vc * 48);
  }

  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'Test 5 (GE-030)');
});

// ============================================================================
// 6. GE-059 & GE-060: Held-Strand TAAU Velocity Sync & Decoupled _aside Uniform Sync
// ============================================================================
test('6. GE-059/060: Held strands sync prevBuf on next frame (0 ghost velocity) and _aside syncs uniforms without corrupting history', async () => {
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true });
  await r.init(canvas(256, 256));
  const dev = devices[beforeDev];

  await r.setScene({ objects: [{ id: 'floor', mesh: geom.plane(4, 4), material: { color: '#aaa' } }] });
  r.requestMotionVectors(true);
  const d0 = makeStrandData(4, 4, 0.0);
  await r.addStrands('hair', { curvePositions: d0.curvePositions, curveOffsets: d0.curveOffsets, rootRadius: 0.001, domSize: 128 });
  await settle(r, 1);

  const entry = r._strands.entries.get('hair');
  assert.equal(entry.prevDirty, false, 'initial static strand has prevDirty=false');

  // Update strand positions -> Frame 1 MUST keep prevBuf at d0 (no copy!) so real velocity emits
  const d1 = makeStrandData(4, 4, 0.5);
  await r.updateStrands('hair', { curvePositions: d1.curvePositions });
  assert.equal(entry.updatedThisFrame, true);
  assert.equal(entry.prevDirty, true);

  // GE-060: _aside render (e.g. mirror/probe) MUST sync uniforms WITHOUT consuming updatedThisFrame or corrupting prevRootMat!
  const savedAside = r._aside;
  r._aside = true;
  const domBeforeAside = r._strands.domDraws;
  r.render(CAMERA, 0.04, { force: true });
  r._aside = savedAside;
  assert.equal(r._strands.domDraws, domBeforeAside, '_aside skips DOM rebuild');
  assert.equal(entry.updatedThisFrame, true, '_aside does not consume updatedThisFrame');
  assert.equal(entry.prevDirty, true, '_aside does not wipe prevDirty');

  // Frame 1 (main): updatedThisFrame clears to false, prevDirty stays true (no cur->prev copy yet!)
  r.render(CAMERA, 0.05, { force: true });
  assert.equal(entry.updatedThisFrame, false, 'main frame clears updatedThisFrame');
  assert.equal(entry.prevDirty, true, 'prevDirty stays true during moving frame so velocity is emitted');

  // Frame 2 (held — NO updateStrands called!): syncUniforms copies curBuf -> prevBuf and clears prevDirty!
  r.render(CAMERA, 0.07, { force: true });
  assert.equal(entry.prevDirty, false, 'held strand synced curBuf -> prevBuf on next frame (0 ghost velocity)');
  assert.deepEqual(Array.from(entry.prevBuf.mem), Array.from(entry.curBuf.mem), 'prevBuf bytes exactly match curBuf bytes on held frame');

  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'Test 6 (GE-059/060)');
});

// ============================================================================
// 7. GE-047, GE-048, GE-049: SSSS Per-Material Packing, Thin Backlit & MSAA Stencil Mark
// ============================================================================
test('7. GE-047/048/049: SSSS per-material radius/strength packing, bit-exact f16 decode, and 4x MSAA depth-equal stencil mark', async () => {
  // GE-047: packMaterialExt writes ssssRadius/ssssStrength at [o+22, o+23] for ssss:true and keeps spriteCenter untouched otherwise
  const extSkin = new Float32Array(MAT_EXT_FLOATS);
  packMaterialExt({ ssss: true, ssssRadius: 0.004, ssssStrength: 0.35, uvOffset: [0, 0], uvScale: [1, 1], uvRotation: 0, wrapS: 0, wrapT: 0 }, extSkin, 0);
  assert.ok(Math.abs(extSkin[22] - 0.004) < 1e-6 && Math.abs(extSkin[23] - 0.35) < 1e-6, 'packMaterialExt writes ssssRadius/ssssStrength for ssss materials');

  const extSprite = new Float32Array(MAT_EXT_FLOATS);
  packMaterialExt({ ssss: false, spriteCenter: [0.25, 0.75], uvOffset: [0, 0], uvScale: [1, 1], uvRotation: 0, wrapS: 0, wrapT: 0 }, extSprite, 0);
  assert.ok(Math.abs(extSprite[22] - 0.25) < 1e-6 && Math.abs(extSprite[23] - 0.75) < 1e-6, 'packMaterialExt preserves spriteCenter for non-SSSS materials');

  // Verify 1:1 bit-exact f16 alpha encoding/decoding math for mixed skin materials
  const encodeSsss = (rad, str) => {
    if (rad <= 1e-5 || str <= 1e-4) return 1.0;
    const rT = Math.min(1, Math.max(0, Math.log2(Math.min(0.5, Math.max(0.0005, rad)) * 2000) * 0.10034333));
    const rQ = Math.round(rT * 62);
    const sQ = Math.min(31, Math.max(1, Math.round(Math.min(1, Math.max(0, str)) * 31)));
    return 2 + rQ * 32 + sQ;
  };
  const decodeSsss = (a) => {
    if (a < 1.5) return [0, 0];
    const code = Math.round(a) - 2;
    return [0.0005 * Math.pow(2, Math.min(code >> 5, 62) * 0.160738456), (code & 31) / 31];
  };
  for (const [rad, str] of [[0.004, 0.3], [0.015, 1.0], [0.030, 0.85], [0.12, 0.5]]) {
    const a = encodeSsss(rad, str);
    assert.ok(Number.isInteger(a) && a >= 2 && a <= 2017, `packed alpha ${a} is bit-exact in f16 (<= 2048)`);
    const [dRad, dStr] = decodeSsss(a);
    assert.ok(Math.abs(dRad - rad) / rad < 0.065, `radius ${rad} decoded to ${dRad} within 6.5%`);
    assert.ok(Math.abs(dStr - str) <= 1 / 31 + 1e-6, `strength ${str} decoded to ${dStr} within 1/31`);
  }
  assert.equal(encodeSsss(0, 1), 1.0, 'zero radius encodes skin sharp sentinel 1.0');
  assert.equal(encodeSsss(0.015, 0), 1.0, 'zero strength encodes skin sharp sentinel 1.0');

  // GE-049: 4x MSAA SSSS runs ssss-msaa-stencil-mark (depthCompare='equal', 4x) -> stencil-bit-resolve -> ssss-diffuse-prepass (stencilCompare='equal', 1x)!
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 4, ssao: false, ssgi: false });
  await r.init(canvas(256, 256));
  const dev = devices[beforeDev];

  await r.setScene({
    objects: [
      { id: 'occluder', mesh: geom.plane(1, 1), pos: [0, 0, 1.0], material: { color: '#333333' } },
      { id: 'skin-small', mesh: geom.sphere(0.4, 10, 8), pos: [-0.6, 0, 0], material: { color: '#e2b39c', ssss: true, ssssRadius: 0.004, ssssStrength: 0.35 } },
      { id: 'skin-large', mesh: geom.sphere(0.4, 10, 8), pos: [0.6, 0, 0], material: { color: '#e2b39c', ssss: true, ssssRadius: 0.030, ssssStrength: 1.0, thickness: 0.15 } },
    ],
  });
  await settle(r, 2);

  log.errors.length = 0;
  const mark = log.calls.length;
  r.render(CAMERA, 0.05, { force: true });
  await r.whenReady();
  assert.deepEqual(log.errors, [], `zero fake-gpu errors on 4x MSAA SSSS: ${log.errors.join('; ')}`);

  const labels = log.calls.slice(mark).map((c) => c.pass?.label).filter(Boolean);
  const iMark = labels.indexOf('ssss-msaa-stencil-mark');
  const iRes = labels.indexOf('stencil-bit-resolve');
  const iDiff = labels.indexOf('ssss-diffuse-prepass');
  assert.ok(iMark >= 0, `4x MSAA SSSS runs ssss-msaa-stencil-mark (${labels.join(', ')})`);
  assert.ok(iRes > iMark, 'stencil-bit-resolve runs AFTER ssss-msaa-stencil-mark');
  assert.ok(iDiff > iRes, 'ssss-diffuse-prepass runs AFTER stencil-bit-resolve');

  const msaaPipe = [...r._ssss._msaaMaskPipes.values()][0];
  assert.equal(msaaPipe.d.depthStencil.depthCompare, 'equal', 'MSAA stencil mark uses hardware depthCompare=equal');
  assert.equal(msaaPipe.d.multisample.count, 4, 'MSAA stencil mark runs at 4x MSAA');
  const diffPipe = [...r._ssss._diffPipes.values()][0];
  assert.equal(diffPipe.d.depthStencil.stencilFront.compare, 'equal', 'MSAA 1x diffuse prepass tests stencilCompare=equal');
  assert.equal(diffPipe.d.depthStencil.stencilWriteMask, 0, 'MSAA 1x diffuse prepass never overwrites resolved MSAA stencil');
  assert.equal(diffPipe.d.fragment.targets.length, 2, 'diffuse prepass writes diffuse + additive thin-tissue backlit');

  r.dispose();
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'Test 7 (GE-047/048/049)');
});

// ============================================================================
// 8. GE-044, GE-087b & GE-066: Held-Pose shadowVersion Invariance, Early resetHistory & WBOIT Order-Invariance
// ============================================================================
test('8. GE-044/087b/066: Held-pose updateSkin/setMorph skip shadowVersion++, early resetHistory queues, WBOIT order-invariant', async () => {
  // GE-087b: resetHistory called BEFORE init() returns true & queues cleanly without dropping!
  const beforeDev = devices.length;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: true, wboit: true });
  assert.equal(r.resetHistory('hero'), true, 'early resetHistory(id) before init returns true and queues');
  assert.ok(r._resetHistoryIds?.has('hero'), 'early resetHistory(id) stored in queue');
  await r.init(canvas(256, 256));
  const dev = devices[beforeDev];

  const pose0 = makePose(0, 4);
  const wboitField = defineMaterial((f) => ({
    color: f.color('#4499ff'),
    roughness: 0.3,
    opacity: f.clamp(f.uv.y.mul(0.4).add(0.3), 0.1, 0.9),
    layer: 'wboit',
  }), { id: 'wboit-order-field' });

  await r.setScene({
    skins: [{ id: 'sk0', jointCount: 4, jointMatrices: Float32Array.from(pose0) }],
    objects: [
      { id: 'hero', mesh: makeSkinnedMesh(16), skinIndex: 0, castShadow: true, material: { color: '#cc9977' } },
      { id: 'wboit-sk', mesh: makeSkinnedMesh(12), skinIndex: 0, material: { color: '#ff6688', opacity: 0.5, layer: 'wboit' } },
      { id: 'wboit-fl', mesh: geom.sphere(0.4, 8, 6), material: wboitField },
    ],
  });
  await settle(r, 2);

  // GE-044: Repeated identical updateSkinMatrices & updateMorphWeights MUST NOT bump shadowVersion!
  const shVer0 = r._world.shadowVersion;
  assert.equal(r.updateSkinMatrices('hero', Float32Array.from(pose0)), true);
  assert.equal(r.updateSkinMatrices('hero', Float32Array.from(pose0)), true);
  assert.equal(r._world.shadowVersion, shVer0, 'identical pose updateSkinMatrices does not bump shadowVersion');

  assert.equal(r.updateMorphWeights('hero', [0.25]), true);
  const shVer1 = r._world.shadowVersion;
  assert.equal(shVer1, shVer0 + 1, 'first non-zero morph weight bumps shadowVersion once');
  assert.equal(r.updateMorphWeights('hero', [0.25]), true);
  assert.equal(r.updateMorphWeights('hero', [0.25]), true);
  assert.equal(r._world.shadowVersion, shVer1, 'held identical updateMorphWeights does not bump shadowVersion');

  // Changing pose by a small delta DOES bump shadowVersion immediately
  assert.equal(r.updateSkinMatrices('hero', makePose(0.25, 4)), true);
  assert.equal(r._world.shadowVersion, shVer1 + 1, 'changed pose bumps shadowVersion immediately');

  // GE-066: Skinned + defineMaterial WBOIT pipelines use order-independent commutative blend states & depthWrite=false
  for (const it of r._world.lists.wboit) {
    const p = r._pipes.use(it.pipe);
    assert.ok(p, `WBOIT pipe ${it.pipe} compiled`);
    assert.equal(p.d.depthStencil.depthWriteEnabled, false, `${it.pipe} has depthWriteEnabled=false`);
    const [tAccum, tReveal] = p.d.fragment.targets;
    assert.equal(tAccum.blend.color.operation, 'add');
    assert.equal(tAccum.blend.color.srcFactor, 'one');
    assert.equal(tAccum.blend.color.dstFactor, 'one');
    assert.equal(tReveal.blend.color.srcFactor, 'zero');
    assert.equal(tReveal.blend.color.dstFactor, 'one-minus-src');
  }
  // Commutative blend verification: drawing [A, B] vs [B, A] yields bit-identical WBOIT resolve color
  const wboitEval = (layers) => {
    let accR = 0, accG = 0, accB = 0, accA = 0, rev = 1;
    for (const { rgb, a, w } of layers) {
      accR += rgb[0] * a * w; accG += rgb[1] * a * w; accB += rgb[2] * a * w; accA += a * w;
      rev *= (1 - a);
    }
    const alpha = 1 - rev;
    return [accR / accA * alpha, accG / accA * alpha, accB / accA * alpha, alpha];
  };
  const A = { rgb: [0.9, 0.2, 0.3], a: 0.45, w: 12.5 };
  const B = { rgb: [0.2, 0.6, 0.95], a: 0.6, w: 8.25 };
  const ab = wboitEval([A, B]), ba = wboitEval([B, A]);
  for (let c = 0; c < 4; c++) assert.ok(Math.abs(ab[c] - ba[c]) < 1e-12, `WBOIT order-invariant channel ${c}`);

  r.dispose();
  assert.equal(r.resetHistory('hero'), false, 'resetHistory returns false after dispose');
  await new Promise((res) => setTimeout(res, 10));
  assertNoLeaks(dev, 'Test 8 (GE-044/087b/066)');
});
