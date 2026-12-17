// Wave A Lane A2 regression tests:
//   GE-109: scene.add(id, mesh, [matA, matB]) array material registration
//   GE-108: WebGL 2 & Software toneMapping ('agx' | 'pbr-neutral' | 'none') + unlit exposure parity
//   GE-101: WebGL 2 external 2d-array / 3d / cube textures, precision qualifiers & unit budget guard
//   GE-102: Software Tier 1 2d-array / 3d / cube CPU texture sampling (4th coord forwarding)
//   GE-088: Viewer taaOn vs taauOn separation
//   GE-104 & GE-149: bvh.mjs Float64 signature fix + TRUE zero-alloc closestPoint(..., out)
//   GE-084 residual: XPBD drapeCloth/dropToRest pseudoNormal inside/outside sign near sharp edges
//   GE-099: sampleKeyed negative-int non-collision, 0..0x7fffffff bit-exactness, SAMPLE_KEYED_STREAM & sampleKeyedPrehashed
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  bevelBox, createScene, defineMaterial, linearToSrgb, mountViewer, plane, renderSoftware, sphere,
} from '@gelatin/engine';
import { hashKeyId, SAMPLE_KEYED_STREAM, sampleKeyed, sampleKeyedPrehashed } from '@gelatin/engine/core';
import { buildTrimeshBVH, closestPoint, drapeCloth, dropToRest, refitTrimeshBVH } from '@gelatin/engine/sim';

import { SoftwareRenderer } from '../src/viewer/software.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { checkSceneKeys, packGlFrame } from '../src/viewer/viewer-io.mjs';

function makeQuadMesh() {
  return {
    positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  };
}

function makeSplitQuadMesh() {
  // Left half [-1..0], right half [0..1] with two material groups
  return {
    positions: new Float32Array([
      -1, -1, 0, 0, -1, 0, 0, 1, 0, -1, 1, 0,
       0, -1, 0, 1, -1, 0, 1, 1, 0,  0, 1, 0,
    ]),
    normals: new Float32Array(24).map((_, i) => (i % 3 === 2 ? 1 : 0)),
    uvs: new Float32Array([0, 0, 0.5, 0, 0.5, 1, 0, 1, 0.5, 0, 1, 0, 1, 1, 0.5, 1]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]),
    groups: [
      { start: 0, count: 6, materialIndex: 0 },
      { start: 6, count: 6, materialIndex: 1 },
    ],
  };
}

function makeMockGl2(maxTexUnits = 16) {
  const calls = { texImage2D: [], texImage3D: [], bindTexture: [], shaderSource: [], uniform1i: [] };
  let uid = 1;
  const shaders = new Map();
  const progs = new Map();
  const gl = {
    TEXTURE0: 0x84c0, TEXTURE_2D: 0x0de1, TEXTURE_3D: 0x806f, TEXTURE_2D_ARRAY: 0x8c1a, TEXTURE_CUBE_MAP: 0x8513,
    TEXTURE_CUBE_MAP_POSITIVE_X: 0x8515,
    RGBA: 0x1908, RGBA8: 0x8058, SRGB8_ALPHA8: 0x8c43, RGBA32F: 0x8814, UNSIGNED_BYTE: 0x1401, FLOAT: 0x1406, UNSIGNED_INT: 0x1405,
    DEPTH_COMPONENT24: 0x81a6, DEPTH_COMPONENT: 0x1902, DEPTH_ATTACHMENT: 0x8d00, COMPARE_REF_TO_TEXTURE: 0x884e,
    TEXTURE_COMPARE_MODE: 0x884c, TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803, TEXTURE_WRAP_R: 0x8072,
    LINEAR: 0x2601, NEAREST: 0x2600, LINEAR_MIPMAP_LINEAR: 0x2703, REPEAT: 0x2901, CLAMP_TO_EDGE: 0x812f, MIRRORED_REPEAT: 0x8370,
    ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893, UNIFORM_BUFFER: 0x8a11, STATIC_DRAW: 0x88e4, DYNAMIC_DRAW: 0x88e8,
    FRAMEBUFFER: 0x8d40, COLOR_BUFFER_BIT: 0x4000, DEPTH_BUFFER_BIT: 0x100,
    VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30, LINK_STATUS: 0x8b82, ACTIVE_UNIFORMS: 0x8b86,
    CULL_FACE: 0x0b44, BACK: 0x0405, FRONT: 0x0404, CW: 0x0900, CCW: 0x0901, BLEND: 0x0be2, DEPTH_TEST: 0x0b71, LEQUAL: 0x0203,
    SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303, ONE: 1,
    MAX_TEXTURE_IMAGE_UNITS: 0x8872,
    getParameter(p) { return p === gl.MAX_TEXTURE_IMAGE_UNITS ? maxTexUnits : 1; },
    getExtension() { return null; },
    isContextLost() { return false; },
    createTexture() { return { id: uid++, kind: 'tex' }; },
    deleteTexture() {},
    createBuffer() { return { id: uid++, kind: 'buf' }; },
    deleteBuffer() {},
    createFramebuffer() { return { id: uid++, kind: 'fbo' }; },
    deleteFramebuffer() {},
    createVertexArray() { return { id: uid++, kind: 'vao' }; },
    deleteVertexArray() {},
    createSampler() { return { id: uid++, kind: 'samp' }; },
    deleteSampler() {},
    createProgram() { const p = { id: uid++, unis: [] }; progs.set(p, p); return p; },
    deleteProgram() {},
    createShader(t) { const s = { id: uid++, t, src: '' }; shaders.set(s, s); return s; },
    deleteShader() {},
    shaderSource(s, src) { s.src = src; calls.shaderSource.push({ t: s.t, src }); },
    compileShader() {},
    attachShader(p, s) {
      if (s.t === gl.FRAGMENT_SHADER) {
        p.frag = s.src;
        for (const m of s.src.matchAll(/\buniform\s+\w+\s+([A-Za-z_]\w*)/g)) {
          if (!p.unis.includes(m[1])) p.unis.push(m[1]);
        }
      }
    },
    linkProgram() {},
    getProgramParameter(p, param) {
      if (param === gl.LINK_STATUS) return true;
      if (param === gl.ACTIVE_UNIFORMS) return p.unis.length;
      return 0;
    },
    getActiveUniform(p, i) { return { name: p.unis[i] }; },
    getUniformLocation(p, name) { return p.unis.includes(name) ? { prog: p.id, name } : null; },
    getUniformBlockIndex() { return 0xffffffff; },
    uniformBlockBinding() {},
    useProgram() {},
    uniform1i(loc, v) { if (loc) calls.uniform1i.push({ name: loc.name, v }); },
    uniform1ui() {}, uniform1f() {}, uniform2f() {}, uniform3fv() {}, uniform4f() {}, uniform4fv() {},
    uniformMatrix3fv() {}, uniformMatrix4fv() {},
    activeTexture(u) { gl._activeUnit = u - gl.TEXTURE0; },
    bindTexture(target, tex) { calls.bindTexture.push({ unit: gl._activeUnit ?? 0, target, tex }); },
    bindSampler() {},
    samplerParameteri() {},
    texParameteri() {},
    texImage2D(target, lvl, fmt, w, h) { calls.texImage2D.push({ target, lvl, fmt, w, h }); },
    texImage3D(target, lvl, fmt, w, h, d) { calls.texImage3D.push({ target, lvl, fmt, w, h, d }); },
    generateMipmap() {},
    bindBuffer() {}, bufferData() {}, bufferSubData() {}, bindBufferBase() {},
    bindFramebuffer() {}, framebufferTexture2D() {},
    bindVertexArray() {}, enableVertexAttribArray() {}, vertexAttribPointer() {}, vertexAttribDivisor() {}, vertexAttrib4f() {},
    viewport() {}, scissor() {}, clearColor() {}, clear() {}, enable() {}, disable() {}, cullFace() {}, frontFace() {}, depthMask() {}, depthFunc() {}, blendFunc() {}, blendFuncSeparate() {}, colorMask() {},
    drawElements() {}, drawElementsInstanced() {}, drawArrays() {},
  };
  const canvas = { width: 64, height: 48, getContext: () => gl, addEventListener() {}, removeEventListener() {} };
  return { gl, canvas, calls };
}

// ----------------------------------------------------------------------------
// 1. GE-109: scene.add(id, mesh, [matA, matB]) material array registration
// ----------------------------------------------------------------------------
test('GE-109: scene.add registers material arrays cleanly without junk 0/1 keys and renders per-group colors', () => {
  const sc = createScene({ preset: 'studio', sunDir: [0, 0, 1], sunIntensity: 2.0 });
  const red = { id: 'red', color: [1, 0, 0], unlit: true };
  const blue = { id: 'blue', color: [0, 0, 1], unlit: true };
  const entry = sc.add('split', makeSplitQuadMesh(), [red, blue]);

  assert.equal(sc.materials.length, 2, 'material array must register each material individually');
  assert.equal(sc.materials[0].id, 'red');
  assert.equal(sc.materials[1].id, 'blue');
  assert.ok(!('0' in sc.materials[0]), 'must not spread array into numeric keys 0/1');
  assert.ok(Array.isArray(entry.material) && entry.material.length === 2);
  assert.equal(entry.material[0], sc.materials[0]);
  assert.equal(entry.material[1], sc.materials[1]);
  assert.equal(entry.materialIndex, 0);

  // checkSceneKeys must flatten array materials without warning about numeric keys "0"/"1"
  const sceneWarns = [];
  checkSceneKeys(sc, (msg) => sceneWarns.push(msg));
  assert.deepEqual(sceneWarns, [], `checkSceneKeys must emit 0 warnings for array materials, got: ${sceneWarns.join(' | ')}`);

  // Mixed array references (string id + index + inline object)
  const entry2 = sc.add('split2', makeSplitQuadMesh(), ['blue', 0, { id: 'green', color: [0, 1, 0], unlit: true }]);
  assert.equal(sc.materials.length, 3);
  assert.equal(entry2.material[0].id, 'blue');
  assert.equal(entry2.material[1].id, 'red');
  assert.equal(entry2.material[2].id, 'green');
  assert.throws(() => sc.add('empty', makeQuadMesh(), []), /material array must not be empty/i);
  assert.throws(() => sc.addMaterial([red, blue]), /single material object/i);

  // Software render confirms left group is red and right group is blue
  const sc2 = createScene({ preset: 'studio' });
  sc2.add('split', makeSplitQuadMesh(), [red, blue]);
  const f = renderSoftware(sc2, { eye: [0, 0, 3.2], target: [0, 0, 0] }, { width: 64, height: 48, toneMapping: 'none' });
  const leftPx = (24 * 64 + 22) * 4, rightPx = (24 * 64 + 42) * 4;
  assert.ok(f.rgba[leftPx] > 240 && f.rgba[leftPx + 2] < 15, `left group should be red, got [${f.rgba.slice(leftPx, leftPx + 3)}]`);
  assert.ok(f.rgba[rightPx + 2] > 240 && f.rgba[rightPx] < 15, `right group should be blue, got [${f.rgba.slice(rightPx, rightPx + 3)}]`);
});

// ----------------------------------------------------------------------------
// 2. GE-108: WebGL 2 & Software toneMapping + unlit exposure parity
// ----------------------------------------------------------------------------
test('GE-108: Software & WebGL 2 honor toneMapping (agx, pbr-neutral, none) with sRGB OETF and unlit exposure invariance', async () => {
  const cam = { eye: [0, 0, 3.2], target: [0, 0, 0], fovY: Math.PI / 4 };
  const sLowExp = createScene({ preset: 'studio', exposure: 0.25 });
  const sHiExp = createScene({ preset: 'studio', exposure: 4.0 });
  sLowExp.add('q', makeQuadMesh(), { color: [0.18, 0.18, 0.18], unlit: true });
  sHiExp.add('q', makeQuadMesh(), { color: [0.18, 0.18, 0.18], unlit: true });

  const fLow = renderSoftware(sLowExp, cam, { width: 32, height: 24, toneMapping: 'none' });
  const fHi = renderSoftware(sHiExp, cam, { width: 32, height: 24, toneMapping: 'none' });
  const mid = (12 * 32 + 16) * 4;
  const expected = Math.round(linearToSrgb(0.18) * 255); // 118
  assert.ok(Math.abs(fLow.rgba[mid] - expected) <= 1, `unlit 0.18 + toneMapping:"none" must output ~${expected}, got ${fLow.rgba[mid]}`);
  assert.equal(fLow.rgba[mid], fHi.rgba[mid], 'unlit material must NOT be multiplied by camera exposure');

  // pbr-neutral compresses bright HDR (>0.76) cleanly and applies sRGB OETF
  const sHdr = createScene({ preset: 'studio', exposure: 1.0 });
  sHdr.add('q', makeQuadMesh(), { color: [0.5, 0.5, 0.5], emissive: [2.0, 0.5, 0.1], unlit: true });
  const fNone = renderSoftware(sHdr, cam, { width: 32, height: 24, toneMapping: 'none' });
  const fPbrN = renderSoftware(sHdr, cam, { width: 32, height: 24, toneMapping: 'pbr-neutral' });
  const fAgx = renderSoftware(sHdr, cam, { width: 32, height: 24, toneMapping: 'agx' });
  assert.equal(fNone.rgba[mid], 255, 'none clips HDR red > 1 to 255');
  assert.ok(fPbrN.rgba[mid] > 225 && fPbrN.rgba[mid] < 255, `pbr-neutral softly rolls off HDR red (${fPbrN.rgba[mid]})`);
  assert.notEqual(fPbrN.rgba[mid + 1], fAgx.rgba[mid + 1], 'pbr-neutral and agx must use distinct curves');

  // SoftwareRenderer forwards toneMapping + setToneMapping()
  const swr = new SoftwareRenderer(null, { toneMapping: 'none' });
  await swr.init();
  swr.resize(32, 24);
  swr.setScene(sHiExp);
  swr.render(cam, 0);
  assert.ok(Math.abs(swr.frame.rgba[mid] - expected) <= 1);
  assert.equal(swr.setToneMapping('pbr-neutral'), true);
  assert.equal(swr.setToneMapping('invalid-curve'), false);

  // WebGL 2 packGlFrame writes E[15].w = toneMapping mode, and GLSL skips exposure on unlit (M[5].z > .5)
  const fb = new Float32Array(104);
  const env = { preset: 'studio', sunDir: [0, 1, 0], sunColor: [1, 1, 1], sunIntensity: 1, ambientIntensity: 0.5, skyZenith: [0, 0, 0], skyHorizon: [0, 0, 0], groundColor: [0, 0, 0], fogDensity: 0, fogHeightFalloff: 0.01, waterLevel: 0, windSpeed: 0, windDir: [1, 0], exposure: 2, softboxes: [] };
  const fakeCam = { eye: [0, 0, 3], view: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -3, 1]), near: 0.1, far: 100 };
  packGlFrame(env, fakeCam, 0, 0, null, fb, 2);
  assert.equal(fb[63], 2);
  packGlFrame(env, fakeCam, 0, 0, null, fb, 1);
  assert.equal(fb[63], 1);

  const { canvas, calls } = makeMockGl2(16);
  const glr = new WebGl2FallbackRenderer(canvas, { toneMapping: 'none' });
  await glr.init(canvas);
  assert.equal(glr.setToneMapping('pbr-neutral'), true);
  const fragSrc = calls.shaderSource.find((s) => s.src.includes('vec3 pbrN('))?.src ?? '';
  assert.ok(fragSrc.includes('precision highp sampler2DArray;precision highp sampler3D;'), 'WebGL 2 head must declare sampler2DArray/sampler3D precision');
  assert.ok(fragSrc.includes('M[5].z>.5?1.:max(E[7].z,.05)'), 'WebGL 2 show() must skip exposure on unlit materials');
  assert.ok(fragSrc.includes('vec3 linSrgb(') && fragSrc.includes('vec3 pbrN('), 'WebGL 2 SKY must include sRGB OETF and Khronos PBR Neutral');
});

// ----------------------------------------------------------------------------
// 3. GE-101: WebGL 2 external 2d-array / 3d / cube textures & unit budget guard
// ----------------------------------------------------------------------------
test('GE-101: WebGL 2 uploads & binds 2d-array, 3d, cube external textures and refuses unit-0 aliasing when over budget', async () => {
  const { gl, canvas, calls } = makeMockGl2(16); // 4 external units available (12..15)
  const r = new WebGl2FallbackRenderer(canvas);
  await r.init(canvas);

  const arrMat = defineMaterial((b) => {
    const s = b.sampleTexture(b.uv, { texture: 'uArr', dimension: '2d-array', layer: 1 });
    const v = b.sampleTexture(b.vec3(b.uv.x, b.uv.y, 0.5), { texture: 'uVol', dimension: '3d' });
    const c = b.sampleTexture(b.normal, { texture: 'uCube', dimension: 'cube' });
    return { color: b.vec3(s.x, v.y, c.z), roughness: 0.5 };
  }, {
    id: 'wA_ext3',
    textures: {
      uArr: { dimension: '2d-array', width: 2, height: 2, depth: 2, rgba: new Uint8Array(2 * 2 * 2 * 4).fill(200) },
      uVol: { dimension: '3d', width: 2, height: 2, depth: 2, rgba: new Uint8Array(2 * 2 * 2 * 4).fill(150) },
      uCube: { dimension: 'cube', width: 1, height: 1, faces: Array.from({ length: 6 }, () => new Uint8Array([10, 20, 220, 255])) },
    },
  });

  const sc = createScene({ preset: 'studio' });
  sc.add('q', makeQuadMesh(), arrMat);
  r.setScene(sc);
  r.render({ eye: [0, 0, 3], target: [0, 0, 0] }, 0);

  assert.ok(calls.texImage3D.some((c) => c.target === gl.TEXTURE_2D_ARRAY && c.d === 2), 'must upload 2d-array via texImage3D(TEXTURE_2D_ARRAY)');
  assert.ok(calls.texImage3D.some((c) => c.target === gl.TEXTURE_3D && c.d === 2), 'must upload 3d via texImage3D(TEXTURE_3D)');
  const cubeFaces = calls.texImage2D.filter((c) => c.target >= gl.TEXTURE_CUBE_MAP_POSITIVE_X && c.target < gl.TEXTURE_CUBE_MAP_POSITIVE_X + 6);
  assert.equal(cubeFaces.length, 6, 'must upload all 6 cube faces');
  assert.ok(calls.bindTexture.some((c) => c.unit >= 12 && c.target === gl.TEXTURE_2D_ARRAY), 'must bind TEXTURE_2D_ARRAY on unit >= 12');
  assert.ok(calls.bindTexture.some((c) => c.unit >= 12 && c.target === gl.TEXTURE_3D), 'must bind TEXTURE_3D on unit >= 12');
  assert.ok(calls.bindTexture.some((c) => c.unit >= 12 && c.target === gl.TEXTURE_CUBE_MAP), 'must bind TEXTURE_CUBE_MAP on unit >= 12');

  // Exceeding available external texture units (5 textures on a 16-unit context -> budget is 4) must warn and NOT alias unit 0
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    const overMat = defineMaterial((b) => {
      const a0 = b.sampleTexture(b.uv, { texture: 't0' });
      const a1 = b.sampleTexture(b.uv, { texture: 't1' });
      const a2 = b.sampleTexture(b.uv, { texture: 't2' });
      const a3 = b.sampleTexture(b.uv, { texture: 't3' });
      const a4 = b.sampleTexture(b.uv, { texture: 't4' });
      return { color: b.vec3(b.add(a0.x, a4.x), b.add(a1.y, a2.y), a3.z), roughness: 0.5 };
    }, { id: 'wA_over5' });
    const prog = r._prog('field', false, overMat.fieldGraph);
    assert.equal(prog, null, 'over-budget external texture material must return null program instead of aliasing unit 0');
    assert.ok(warns.some((w) => w.includes('exceed') && /"t[0-4]"/.test(w)), `must warn naming excess texture; got: ${warns.join(' | ')}`);
  } finally {
    console.warn = origWarn;
  }
});

// ----------------------------------------------------------------------------
// 4. GE-102: Software Tier 1 2d-array / 3d / cube CPU texture sampling
// ----------------------------------------------------------------------------
test('GE-102: renderSoftware forwards 4th coordinate and samples exact 2d-array layer, 3d slice, and cube face', () => {
  const cam = { eye: [0, 0, 3.2], target: [0, 0, 0], fovY: Math.PI / 4 };
  const mid = (12 * 32 + 16) * 4;

  // 2d-array: layer 0 = red, layer 1 = green
  const arrData = new Uint8Array([
    255, 0, 0, 255,   // layer 0
    0, 255, 0, 255,   // layer 1
  ]);
  const arrMat = defineMaterial((b) => {
    const s = b.sampleTexture(b.uv, { texture: 'uArr', dimension: '2d-array', layer: 1 });
    return { color: b.vec3(s.x, s.y, s.z), roughness: 0.5 };
  }, { id: 'wA_sw_arr', unlit: true, textures: { uArr: { dimension: '2d-array', width: 1, height: 1, depth: 2, rgba: arrData } } });
  const sArr = createScene({ preset: 'studio' }); sArr.add('q', makeQuadMesh(), arrMat);
  const fArr = renderSoftware(sArr, cam, { width: 32, height: 24, toneMapping: 'none' });
  assert.ok(fArr.rgba[mid + 1] > 240 && fArr.rgba[mid] < 15, `2d-array layer 1 must be green, got [${fArr.rgba.slice(mid, mid + 3)}]`);

  // 3d: slice 0 = red, slice 1 = blue
  const volData = new Uint8Array([
    255, 0, 0, 255,
    0, 0, 255, 255,
  ]);
  const volMat = defineMaterial((b) => {
    const s = b.sampleTexture(b.vec3(0.5, 0.5, 0.75), { texture: 'uVol', dimension: '3d' });
    return { color: b.vec3(s.x, s.y, s.z), roughness: 0.5 };
  }, { id: 'wA_sw_vol', unlit: true, textures: { uVol: { dimension: '3d', width: 1, height: 1, depth: 2, rgba: volData } } });
  const sVol = createScene({ preset: 'studio' }); sVol.add('q', makeQuadMesh(), volMat);
  const fVol = renderSoftware(sVol, cam, { width: 32, height: 24, toneMapping: 'none' });
  assert.ok(fVol.rgba[mid + 2] > 240 && fVol.rgba[mid] < 15, `3d z=0.75 must sample slice 1 (blue), got [${fVol.rgba.slice(mid, mid + 3)}]`);

  // cube: 6 distinct faces (+X red, -X cyan, +Y green, -Y magenta, +Z blue, -Z yellow)
  const faces = [
    new Uint8Array([255, 0, 0, 255]),
    new Uint8Array([0, 255, 255, 255]),
    new Uint8Array([0, 255, 0, 255]),
    new Uint8Array([255, 0, 255, 255]),
    new Uint8Array([0, 0, 255, 255]),
    new Uint8Array([255, 255, 0, 255]),
  ];
  const cubeUpMat = defineMaterial((b) => {
    const s = b.sampleTexture(b.vec3(0, 1, 0), { texture: 'uCube', dimension: 'cube' });
    return { color: b.vec3(s.x, s.y, s.z), roughness: 0.5 };
  }, { id: 'wA_sw_cube_up', unlit: true, textures: { uCube: { dimension: 'cube', width: 1, height: 1, faces } } });
  const cubeDownMat = defineMaterial((b) => {
    const s = b.sampleTexture(b.vec3(0, -1, 0), { texture: 'uCube', dimension: 'cube' });
    return { color: b.vec3(s.x, s.y, s.z), roughness: 0.5 };
  }, { id: 'wA_sw_cube_dn', unlit: true, textures: { uCube: { dimension: 'cube', width: 1, height: 1, faces } } });
  const sCu = createScene({ preset: 'studio' }); sCu.add('q', makeQuadMesh(), cubeUpMat);
  const sCd = createScene({ preset: 'studio' }); sCd.add('q', makeQuadMesh(), cubeDownMat);
  const fCu = renderSoftware(sCu, cam, { width: 32, height: 24, toneMapping: 'none' });
  const fCd = renderSoftware(sCd, cam, { width: 32, height: 24, toneMapping: 'none' });
  assert.ok(fCu.rgba[mid + 1] > 240 && fCu.rgba[mid] < 15, `cube +Y must be green, got [${fCu.rgba.slice(mid, mid + 3)}]`);
  assert.ok(fCd.rgba[mid] > 240 && fCd.rgba[mid + 2] > 240 && fCd.rgba[mid + 1] < 15, `cube -Y must be magenta, got [${fCd.rgba.slice(mid, mid + 3)}]`);
});

// ----------------------------------------------------------------------------
// 5. GE-088: Viewer taaOn vs taauOn independence
// ----------------------------------------------------------------------------
test('GE-088: viewer tracks taaOn and taauOn independently so setTAA(false) does not disable TAAU settle frames', async () => {
  const rafQueue = [];
  const origRaf = globalThis.requestAnimationFrame;
  const origCaf = globalThis.cancelAnimationFrame;
  globalThis.requestAnimationFrame = (fn) => { rafQueue.push(fn); return rafQueue.length; };
  globalThis.cancelAnimationFrame = () => {};

  const canvas = {
    width: 64, height: 48, clientWidth: 64, clientHeight: 48, tagName: 'CANVAS', style: {},
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 64, height: 48 }),
    getContext: () => ({ createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }), putImageData() {}, drawImage() {} }),
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, remove() {},
  };
  globalThis.ImageData ??= class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } };

  try {
    const sc = createScene({ preset: 'studio' });
    sc.add('b', sphere(0.5, 8, 6), { color: '#ccc' });
    const v = await mountViewer(canvas, sc, { preferredBackend: 'software', continuous: false });
    // Spy on setTAA / setTAAU directly on the renderer
    let renders = 0;
    const origRender = v.renderer.render.bind(v.renderer);
    v.renderer.render = (...a) => { renders++; return origRender(...a); };
    v.renderer.setTAA = async () => {};
    v.renderer.setTAAU = async () => true;

    await v.setTAAU(true);
    await v.setTAA(false);
    // Drain any pending settle ticks from setTAAU/setTAA so raf returns to idle (0)
    let t = 10;
    while (rafQueue.length) { const fn = rafQueue.shift(); fn(t); t += 16; }
    renders = 0;

    // Trigger touch() via setVisible -> should schedule settle frames because taauOn is STILL true!
    v.setVisible('b', true);
    assert.ok(rafQueue.length > 0, 'touch() must schedule settle rAF frames while taauOn is true after setTAA(false)');
    // Run 3 ticks: each tick should re-schedule while taaSettle > 0
    for (let i = 0; i < 3; i++) {
      const fn = rafQueue.shift();
      assert.ok(fn, `expected settle rAF tick #${i + 1}`);
      fn(t); t += 16;
    }
    assert.ok(renders >= 3 && rafQueue.length > 0, `TAAU settle loop must render multiple frames (rendered=${renders})`);

    // Now disable TAAU with { enabled: false } -> settle loop stops after 1 dirty frame
    await v.setTAAU({ enabled: false });
    while (rafQueue.length) { rafQueue.shift()(t); t += 16; }
    v.setVisible('b', true);
    assert.equal(rafQueue.length, 1);
    rafQueue.shift()(t);
    assert.equal(rafQueue.length, 0, 'after setTAAU({ enabled: false }), touch() must only render 1 dirty frame (no settle loop)');

    v.dispose();
  } finally {
    globalThis.requestAnimationFrame = origRaf;
    globalThis.cancelAnimationFrame = origCaf;
  }
});

// ----------------------------------------------------------------------------
// 6. GE-104 & GE-149: Float64 BVH sig (no false stale refit) + zero-alloc closestPoint
// ----------------------------------------------------------------------------
test('GE-104 & GE-149: Float64Array mesh avoids false stale refit, refitTrimeshBVH updates lateral edits, and closestPoint(..., out) is near-zero-alloc', () => {
  const m = sphere(1, 20, 14);
  const m64 = { positions: new Float64Array(m.positions), indices: m.indices };
  const mArr = { positions: Array.from(m.positions), indices: Array.from(m.indices) };
  const bvh = buildTrimeshBVH(m.positions, m.indices);

  const pt = new Float32Array([1.25, 0.2, -0.3]);
  const out = {
    point: new Float32Array(3), normal: new Float32Array(3), pseudoNormal: new Float32Array(3),
    barycentric: new Float32Array(3), distance: 0.5, dist: 0.5, triIndex: 0, u: 0.5, v: 0.5,
  };

  // Warm up + confirm cached BVH identity is preserved across repeated Float64 & plain-Array queries
  const bvh64 = refitTrimeshBVH(m64);
  for (let i = 0; i < 2000; i++) {
    closestPoint(bvh, pt, out);
    closestPoint(m64, pt, out);
    closestPoint(mArr, pt, out);
  }
  const t0 = performance.now();
  for (let i = 0; i < 5000; i++) {
    pt[0] = 1.2 + (i & 7) * 0.01;
    closestPoint(m64, pt, out);
  }
  const f64Ms = performance.now() - t0;
  assert.ok(f64Ms < 400, `5000 Float64Array closestPoint queries must not false-refit (${f64Ms.toFixed(1)} ms)`);
  assert.equal(refitTrimeshBVH(m64), bvh64, 'Float64Array mesh must reuse the exact same cached BVH instance');

  // Explicit refitTrimeshBVH(rawMesh) after mutating an unsampled interior vertex updates closestPoint accurately
  const editMesh = {
    positions: new Float64Array(m.positions),
    indices: m.indices,
  };
  closestPoint(editMesh, [0, 0, 2.0], out);
  // Find a vertex near +Z that is not on sample index 0 and pull it out to z = +3.5
  let bestV = -1;
  for (let v = 1; v < editMesh.positions.length / 3 - 1; v++) {
    if (editMesh.positions[v * 3 + 2] > 0.9) { bestV = v; break; }
  }
  assert.ok(bestV > 0);
  editMesh.positions[bestV * 3 + 2] = 3.5;
  refitTrimeshBVH(editMesh);
  const hit = closestPoint(editMesh, [editMesh.positions[bestV * 3], editMesh.positions[bestV * 3 + 1], 3.6]);
  assert.ok(hit.distance < 0.12, `refitTrimeshBVH(rawMesh) must reflect edited vertex at z=3.5 (dist=${hit.distance})`);

  // GE-149: Near-zero heap allocation regression guard over 20,000 closestPoint(bvh, pt, out) calls
  const runBatch = (N) => {
    for (let i = 0; i < N; i++) {
      pt[0] = 1.15 + (i & 15) * 0.01;
      pt[1] = -0.3 + ((i >> 4) & 7) * 0.05;
      closestPoint(bvh, pt, out);
    }
  };
  runBatch(12000);
  let bytesPerCall = Infinity;
  for (let trial = 0; trial < 3; trial++) {
    const h0 = process.memoryUsage().heapUsed;
    runBatch(20000);
    const h1 = process.memoryUsage().heapUsed;
    const b = Math.max(0, h1 - h0) / 20000;
    if (b < bytesPerCall) bytesPerCall = b;
  }
  assert.ok(bytesPerCall < 32, `closestPoint(bvh, pt, out) must stay near zero-alloc (<32 B/call, got ${bytesPerCall.toFixed(2)} B/call)`);
});

// ----------------------------------------------------------------------------
// 7. GE-084 residual: XPBD drapeCloth & dropToRest use pseudoNormal near sharp edges
// ----------------------------------------------------------------------------
test('GE-084 residual: XPBD drapeCloth over sharp-edge box uses pseudoNormal without snapping exterior particles inward', () => {
  // Hard-edge sharp unit cube centered at [0, 0, 0] (top face y = +0.5, side edges at x = ±0.5, z = ±0.5)
  const box = bevelBox(1.0, 1.0, 1.0, 0, 1);
  // Cloth sheet hovering just above the sharp top edges (y = 0.65)
  const cloth = plane(1.4, 1.4, 8, 8);
  for (let i = 1; i < cloth.positions.length; i += 3) cloth.positions[i] += 0.65;

  const res = drapeCloth(cloth, box, { steps: 35, dt: 1 / 60, substeps: 3, thickness: 0.02 });
  // No cloth vertex may tunnel deep inside the sharp box interior (|x|<0.45 && |z|<0.45 && y < 0.42)
  let intruded = 0;
  for (let i = 0; i < res.positions.length; i += 3) {
    const x = res.positions[i], y = res.positions[i + 1], z = res.positions[i + 2];
    if (Math.abs(x) < 0.44 && Math.abs(z) < 0.44 && y < 0.44 && y > -0.44) intruded++;
  }
  assert.equal(intruded, 0, `no draped cloth vertices should snap inside sharp box edges (intruded=${intruded})`);

  // dropToRest onto sharp box collider near edge (balanced center x=0.25, right face x=0.40) must settle on top y >= 0.62
  const prop = bevelBox(0.3, 0.3, 0.3, 0, 1);
  const drop = dropToRest(prop, box, { pos: [0.25, 1.2, 0.0], maxSteps: 120 });
  assert.ok(drop.pos[1] >= 0.62, `prop resting near sharp edge must stay on top (y=${drop.pos[1]})`);
});

// ----------------------------------------------------------------------------
// 8. GE-099: sampleKeyed negative-int fix, 0..0x7fffffff bit-exactness, stream v2
// ----------------------------------------------------------------------------
test('GE-099: sampleKeyed preserves v1.6 0..0x7fffffff streams bit-identically and prevents negative-int collisions', () => {
  assert.equal(SAMPLE_KEYED_STREAM, 2);
  // v1.5 string & v1.6 non-negative integer pins
  assert.equal(sampleKeyed(42, 'scatter', 'tree_07', 0), 0.7140580944251269);
  assert.equal(sampleKeyed(42, 'texel', 123456, 0), 0.3840661100111902);
  assert.equal(sampleKeyed(42, hashKeyId('pores'), 123456, 2), 0.013412964530289173);
  assert.equal(sampleKeyedPrehashed(42, hashKeyId('pores'), 123456, 2), 0.013412964530289173);

  // Non-negative u32 range matches sampleKeyedPrehashed bit-identically
  for (const [f, id] of [[0, 0], [1, 0x7fffffff], [0x80000000, 0xffffffff], [hashKeyId('skin'), hashKeyId('pore_42')]]) {
    assert.equal(sampleKeyed(77, f, id, 5), sampleKeyedPrehashed(77, f, id, 5));
  }

  // Negative signed integers must NEVER collide with unsigned u32 bit-patterns or string forms
  for (const neg of [-1, -2, -123456, -2147483648]) {
    const u32 = neg >>> 0;
    assert.notEqual(sampleKeyed(42, 'id', neg, 0), sampleKeyed(42, 'id', u32, 0), `id=${neg} vs ${u32} must not collide`);
    assert.notEqual(sampleKeyed(42, neg, 'id', 0), sampleKeyed(42, u32, 'id', 0), `feature=${neg} vs ${u32} must not collide`);
    assert.notEqual(sampleKeyed(42, 'id', neg, 0), sampleKeyed(42, 'id', String(neg), 0), `int ${neg} vs string "${neg}" must not collide`);
    assert.notEqual(hashKeyId(neg), hashKeyId(u32), `hashKeyId(${neg}) vs hashKeyId(${u32}) must not collide`);
  }
});
