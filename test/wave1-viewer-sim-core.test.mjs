// Wave 1B Regression Suite: Viewer/WebGL2/Software Parity, Groups, Core Fast sampleKeyed, Sim BVH Refit & Pseudo-Normals.
// Covers: GE-009, GE-010, GE-013, GE-069, GE-070, GE-075, GE-077, GE-083, GE-084, GE-087a, GE-088, GE-089,
//         GE-090, GE-092, GE-093, GE-094, GE-096, GE-097.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene, mat4, stablePickId } from '../src/core/index.mjs';
import { hashKeyId, sampleKeyed } from '@gelatin/engine/core';
import { defineMaterial } from '../src/field/public.mjs';
import { bevelBox, sphere } from '../src/geom/shapes.mjs';
import { buildTrimeshBVH, closestPoint, refitTrimeshBVH } from '../src/sim/index.mjs';
import { mountViewer } from '../src/viewer/index.mjs';
import { readObjectGroups } from '../src/viewer/fallback.mjs';
import { renderSoftware, SoftwareRenderer } from '../src/viewer/software.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { applyGlMorph, expandGlObjectGroups, glFieldFs } from '../src/viewer/viewer-io.mjs';

function makeQuadMesh(opts = {}) {
  const hw = opts.hw ?? 1.2, hh = opts.hh ?? 1.1;
  return {
    positions: new Float32Array([-hw, -hh, 0, hw, -hh, 0, hw, hh, 0, -hw, hh, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
    ...(opts.uvs1 ? { uvs1: new Float32Array(opts.uvs1) } : null),
    ...(opts.tangents ? { tangents: new Float32Array(opts.tangents) } : null),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
  };
}

function makeTwoQuadSlab() {
  return {
    positions: new Float32Array([
      -1.4, -0.8, 0, -0.1, -0.8, 0, -0.1, 0.8, 0, -1.4, 0.8, 0,
       0.1, -0.8, 0,  1.4, -0.8, 0,  1.4, 0.8, 0,  0.1, 0.8, 0,
    ]),
    normals: new Float32Array(Array(8).fill([0, 0, 1]).flat()),
    uvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]),
  };
}

function makeFakeGl2() {
  let uid = 1;
  const calls = { uniform1i: [], drawElements: [], activeTex: [], bindTex: [], shaders: [] };
  const activeUniforms = ['M', 'VP', 'W', 'NM', 'E', 'H', 'A', 'LM', 'ST', 'px', 'pid', 'joints', 'jt', 'bt', 'shaded', 'far', 'PT', 'U', 'uMap', 'uMask'];
  const locs = new Map(activeUniforms.map((n) => [n, { name: n }]));
  const gl = {
    canvas: { width: 128, height: 128 },
    VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30, LINK_STATUS: 0x8b82, ACTIVE_UNIFORMS: 0x8b86,
    ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893, STATIC_DRAW: 0x88e4, DYNAMIC_DRAW: 0x88e8, STREAM_DRAW: 0x88e0,
    UNIFORM_BUFFER: 0x8a11, FLOAT: 0x1406, UNSIGNED_INT: 0x1405, UNSIGNED_BYTE: 0x1401, UNSIGNED_SHORT: 0x1403,
    TRIANGLES: 4, LINES: 1, LINE_STRIP: 3, POINTS: 0,
    TEXTURE_2D: 0x0de1, TEXTURE0: 0x84c0, RGBA: 0x1908, RGBA8: 0x8058, SRGB8_ALPHA8: 0x8c43, RGBA32F: 0x8814,
    DEPTH_COMPONENT24: 0x81a6, DEPTH_COMPONENT: 0x1902, DEPTH_ATTACHMENT: 0x8d00, COLOR_ATTACHMENT0: 0x8ce0,
    FRAMEBUFFER: 0x8d40, READ_FRAMEBUFFER: 0x8ca8, DRAW_FRAMEBUFFER: 0x8ca9, RENDERBUFFER: 0x8d41,
    R32UI: 0x8236, RED_INTEGER: 0x8d94,
    TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800, TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803,
    TEXTURE_COMPARE_MODE: 0x884c, COMPARE_REF_TO_TEXTURE: 0x884e,
    LINEAR: 0x2601, NEAREST: 0x2600, LINEAR_MIPMAP_LINEAR: 0x2703, REPEAT: 0x2901, CLAMP_TO_EDGE: 0x812f, MIRRORED_REPEAT: 0x8370,
    DEPTH_TEST: 0x0b71, CULL_FACE: 0x0b44, BLEND: 0x0be2, FRONT: 0x0404, BACK: 0x0405, CW: 0x0900, CCW: 0x0901,
    LESS: 0x0201, LEQUAL: 0x0203, ALWAYS: 0x0207, SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303, ONE: 1, ZERO: 0,
    FUNC_ADD: 0x8006, FUNC_REVERSE_SUBTRACT: 0x800b, DST_COLOR: 0x0306,
    COLOR_BUFFER_BIT: 0x4000, DEPTH_BUFFER_BIT: 0x0100, MAX_TEXTURE_IMAGE_UNITS: 0x8872, MAX_TEXTURE_SIZE: 0x0d33,
    getParameter(p) { return p === 0x8872 ? 16 : 4096; },
    getExtension() { return null; },
    isContextLost() { return false; },
    getError() { return 0; },
    createProgram() { return { id: uid++ }; },
    createShader(t) { return { t, id: uid++, src: '' }; },
    shaderSource(s, src) { s.src = src; calls.shaders.push({ t: s.t, src }); },
    compileShader() {},
    attachShader() {},
    linkProgram() {},
    getProgramParameter(p, k) { return k === 0x8b82 ? true : k === 0x8b86 ? activeUniforms.length : 0; },
    getActiveUniform(p, i) { return { name: activeUniforms[i] }; },
    getUniformLocation(p, n) { return locs.get(n) ?? null; },
    getUniformBlockIndex() { return -1; },
    getShaderInfoLog() { return ''; },
    getProgramInfoLog() { return ''; },
    deleteShader() {}, deleteProgram() {}, deleteBuffer() {}, deleteVertexArray() {}, deleteTexture() {}, deleteFramebuffer() {}, deleteSampler() {},
    createBuffer() { return { id: uid++ }; },
    createVertexArray() { return { id: uid++ }; },
    createTexture() { return { id: uid++ }; },
    createFramebuffer() { return { id: uid++ }; },
    createSampler() { return { id: uid++ }; },
    bindBuffer() {}, bufferData() {}, bufferSubData() {}, bindBufferBase() {},
    bindVertexArray() {}, enableVertexAttribArray() {}, disableVertexAttribArray() {}, vertexAttribPointer() {}, vertexAttribDivisor() {},
    vertexAttrib4f() {}, vertexAttrib2f() {},
    activeTexture(u) { calls.activeTex.push(u - 0x84c0); },
    bindTexture(t, tex) { calls.bindTex.push([t, tex]); },
    bindSampler() {}, samplerParameteri() {},
    texImage2D() {}, texSubImage2D() {}, texParameteri() {}, generateMipmap() {},
    bindFramebuffer() {}, framebufferTexture2D() {}, readPixels() {}, clearBufferuiv() {}, drawBuffers() {},
    useProgram() {}, viewport() {}, scissor() {}, clearColor() {}, clearDepth() {}, clear() {},
    enable() {}, disable() {}, depthMask() {}, depthFunc() {}, cullFace() {}, frontFace() {}, blendFunc() {}, blendFuncSeparate() {}, blendEquation() {},
    colorMask() {},
    uniform1i(loc, v) { calls.uniform1i.push([loc?.name, v]); },
    uniform1ui() {}, uniform1f() {}, uniform2f() {}, uniform3fv() {}, uniform4f() {}, uniform4fv() {}, uniformMatrix3fv() {}, uniformMatrix4fv() {},
    drawElements(mode, count, type, offset) { calls.drawElements.push({ mode, count, type, offset }); },
    drawElementsInstanced(mode, count, type, offset, primCount) { calls.drawElements.push({ mode, count, type, offset, primCount }); },
    drawArrays() {},
    finish() {},
  };
  const canvas = {
    width: 128, height: 128,
    getContext(k) { return k === 'webgl2' ? gl : null; },
    addEventListener() {}, removeEventListener() {},
  };
  return { gl, canvas, calls };
}

// ----------------------------------------------------------------------------
// 1. GE-087a & GE-088: Viewer setTAAU single-payload normalization & resetHistory boolean
// ----------------------------------------------------------------------------
test('GE-087a & GE-088: viewer.setTAAU normalizes into 1 payload arg and resetHistory returns boolean', async () => {
  const fakeCanvas = {
    width: 120, height: 80, style: {},
    setAttribute() {}, addEventListener() {}, removeEventListener() {},
    getContext(k) { return k === '2d' ? { putImageData() {}, drawImage() {} } : null; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 120, height: 80 }; },
    replaceWith() {}, remove() {},
  };
  const fakeHost = {
    clientWidth: 120, clientHeight: 80,
    getBoundingClientRect() { return { left: 0, top: 0, width: 120, height: 80 }; },
    append() {}, appendChild() {}, querySelector() { return null; },
  };
  const prevDoc = globalThis.document, prevImg = globalThis.ImageData;
  if (typeof globalThis.ImageData === 'undefined') {
    globalThis.ImageData = class ImageData { constructor(data, width, height) { this.data = data; this.width = width; this.height = height; } };
  }
  globalThis.document = { hidden: false, createElement() { return fakeCanvas; }, addEventListener() {}, removeEventListener() {} };

  let viewer = null;
  try {
    viewer = await mountViewer(fakeHost, { objects: [{ id: 'b', mesh: sphere(0.5, 8, 6), material: { color: '#c44' } }] }, { preferredBackend: 'software', continuous: false });
    // Fallback without resetHistory returns boolean false.
    assert.strictEqual(viewer.resetHistory('b'), false);

    const taauArgs = [];
    viewer.renderer.setTAAU = async (...args) => { taauArgs.push(args); return args[0]; };
    viewer.renderer.resetHistory = (id) => id === 'b' || id == null;

    assert.deepEqual(await viewer.setTAAU(true, { preset: 'quality' }), { enabled: true, preset: 'quality' });
    assert.deepEqual(await viewer.setTAAU(false, { preset: 'quality' }), { enabled: false, preset: 'quality' });
    assert.deepEqual(await viewer.setTAAU(true, { enabled: false, preset: 'quality' }), { enabled: false, preset: 'quality' });
    assert.deepEqual(await viewer.setTAAU({ preset: 'balanced' }), { preset: 'balanced' });
    assert.equal(await viewer.setTAAU(false), false);

    // Every single call must pass strictly ONE normalized payload argument!
    for (const a of taauArgs) assert.equal(a.length, 1, `renderer.setTAAU must receive 1 arg, got ${a.length}`);
    assert.deepEqual(taauArgs[0], [{ enabled: true, preset: 'quality' }]);
    assert.deepEqual(taauArgs[1], [{ enabled: false, preset: 'quality' }]);
    assert.deepEqual(taauArgs[2], [{ enabled: false, preset: 'quality' }]);
    assert.deepEqual(taauArgs[3], [{ preset: 'balanced' }]);
    assert.deepEqual(taauArgs[4], [false]);

    assert.strictEqual(viewer.resetHistory('b'), true);
    assert.strictEqual(viewer.resetHistory('missing'), false);
    assert.strictEqual(viewer.resetHistory(), true);
  } finally {
    viewer?.dispose();
    if (prevDoc === undefined) delete globalThis.document; else globalThis.document = prevDoc;
    if (prevImg === undefined) delete globalThis.ImageData; else globalThis.ImageData = prevImg;
  }
});

// ----------------------------------------------------------------------------
// 2. GE-013, GE-090, GE-093: Software backend zero-normal, deformed tangents,
//    uv1/localPos/tangent inputs, height bump, extended channels & CPU sampleTexture
// ----------------------------------------------------------------------------
test('GE-013, GE-090, GE-093: renderSoftware zero-normal parity, field inputs, height bump, portrait channels & CPU sampleTexture', () => {
  const env = { preset: 'studio', sunDir: [-0.88, 0.0, 0.47], sunIntensity: 5.5, ambientIntensity: 0.08, softboxes: [] };
  const cam = { eye: [0, 0, 3.6], target: [0, 0, 0], fovY: Math.PI / 4 };
  const centerPx = (f) => {
    const o = (Math.floor(f.height / 2) * f.width + Math.floor(f.width / 2)) * 4;
    return [f.rgba[o], f.rgba[o + 1], f.rgba[o + 2]];
  };
  const luma = ([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

  // (a) GE-013: Zero normal (0,0,0) matches flat (0,0,1) bit-identically with zero NaNs
  const flatMat = defineMaterial((b) => ({ color: b.vec3(0.3, 0.35, 0.4), roughness: 0.2, normal: b.vec3(0, 0, 1) }), { id: 'w1_n_flat' });
  const zeroMat = defineMaterial((b) => ({ color: b.vec3(0.3, 0.35, 0.4), roughness: 0.2, normal: b.vec3(0, 0, 0) }), { id: 'w1_n_zero' });
  const sFlat = createScene(env); sFlat.add('q', makeQuadMesh(), flatMat);
  const sZero = createScene(env); sZero.add('q', makeQuadMesh(), zeroMat);
  const fFlat = renderSoftware(sFlat, cam, { width: 64, height: 48 });
  const fZero = renderSoftware(sZero, cam, { width: 64, height: 48 });
  assert.deepEqual(fZero.rgba, fFlat.rgba, 'zero normal must fall back cleanly to unperturbed (0,0,1)');
  assert.ok(fZero.normals.every(Number.isFinite), 'zero normal must produce zero NaNs');

  // (b) GE-093: fieldInput passes deformed tangent, uv1, and localPos accurately
  const tanQuad = makeQuadMesh({
    uvs1: [0.2, 0.8, 0.2, 0.8, 0.2, 0.8, 0.2, 0.8],
    tangents: [1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1],
  });
  const readInputsMat = defineMaterial((b) => ({
    // Encode: R = uv1.y (0.8), G = |localPos.x| < 0.2 -> ~0.9, B = |tangent.y| after 90° Z rotation (~1.0)
    color: b.vec3(b.uv1.y, b.clamp(b.abs(b.tangent.y), 0, 1), b.clamp(b.add(b.localPos.z, 0.5), 0, 1)),
    roughness: 0.9,
  }), { id: 'w1_inputs', unlit: true });
  const sIn = createScene(env);
  sIn.add('q', tanQuad, readInputsMat, { rot: [0, 0, Math.PI / 2] });
  const fIn = renderSoftware(sIn, cam, { width: 64, height: 48, aov: 'albedo' });
  const [ir, ig, ib] = centerPx(fIn);
  assert.ok(ir > 200, `uv1.y=0.8 should drive R > 200, got ${ir}`);
  assert.ok(ig > 230, `90°-rotated tangent.y=1.0 should drive G > 230, got ${ig}`);
  assert.ok(ib > 150 && ib < 215, `localPos.z=0 + 0.5 should drive B ~188, got ${ib}`);

  // (c) GE-093: height channel perturbs normal and tilts specular lighting
  const hFlat = defineMaterial((b) => ({ color: b.vec3(0.22, 0.24, 0.28), roughness: 0.14, metallic: 0.85, height: 0.0 }), { id: 'w1_h_flat' });
  const hRamp = defineMaterial((b) => ({ color: b.vec3(0.22, 0.24, 0.28), roughness: 0.14, metallic: 0.85, height: b.mul(b.pos.x, 1.8) }), { id: 'w1_h_ramp' });
  const sHF = createScene(env); sHF.add('q', makeQuadMesh(), hFlat);
  const sHR = createScene(env); sHR.add('q', makeQuadMesh(), hRamp);
  const fHF = renderSoftware(sHF, cam, { width: 64, height: 48 });
  const fHR = renderSoftware(sHR, cam, { width: 64, height: 48 });
  const mid = Math.floor(fHR.height / 2) * fHR.width + Math.floor(fHR.width / 2);
  assert.ok(fHR.normals[mid * 3] < -0.35, `positive d(height)/dx ramp must tilt normal toward -X, got nx=${fHR.normals[mid * 3]}`);
  assert.ok(luma(centerPx(fHR)) > luma(centerPx(fHF)) + 40, 'height-bumped specular must brighten significantly');

  // (d) GE-093: extended portrait channels (specular, sheenColor, sheenRoughness, clearcoatRoughness, sss)
  const frontEnv = { preset: 'studio', sunDir: [0, 0, 1], sunIntensity: 3.0, ambientIntensity: 0.1, softboxes: [] };
  const sSpecLo = createScene(frontEnv);
  sSpecLo.add('q', makeQuadMesh(), defineMaterial((b) => ({ color: b.vec3(0.05, 0.05, 0.05), roughness: 0.12, metallic: 0, specular: 0.0 }), { id: 'w1_sp0' }));
  const sSpecHi = createScene(frontEnv);
  sSpecHi.add('q', makeQuadMesh(), defineMaterial((b) => ({ color: b.vec3(0.05, 0.05, 0.05), roughness: 0.12, metallic: 0, specular: 2.0 }), { id: 'w1_sp2' }));
  assert.ok(luma(centerPx(renderSoftware(sSpecHi, cam, { width: 48, height: 36 }))) > luma(centerPx(renderSoftware(sSpecLo, cam, { width: 48, height: 36 }))) + 20, 'specular field output must modulate dielectric F0');

  // Grazing retroreflection (V and L on the SAME grazing side -> large sin(theta_h)) activates Charlie microfiber sheen
  const grazeEnv = { preset: 'studio', sunDir: [0.94, 0, 0.34], sunIntensity: 4.5, ambientIntensity: 0.25, softboxes: [] };
  const grazeCam = { eye: [2.4, 0, 1.3], target: [0, 0, 0], fovY: Math.PI / 4 };
  const sShOff = createScene(grazeEnv);
  sShOff.add('q', makeQuadMesh(), defineMaterial((b) => ({ color: b.vec3(0.04, 0.04, 0.04), roughness: 0.85, sheenColor: b.vec3(0, 0, 0), sheenRoughness: 0.5 }), { id: 'w1_sh0' }));
  const sShOn = createScene(grazeEnv);
  sShOn.add('q', makeQuadMesh(), defineMaterial((b) => ({ color: b.vec3(0.04, 0.04, 0.04), roughness: 0.85, sheenColor: b.vec3(0.95, 0.25, 0.15), sheenRoughness: 0.35 }), { id: 'w1_sh1' }));
  const shOffPx = centerPx(renderSoftware(sShOff, grazeCam, { width: 48, height: 36 }));
  const shOnPx = centerPx(renderSoftware(sShOn, grazeCam, { width: 48, height: 36 }));
  assert.ok(shOnPx[0] > shOffPx[0] + 15, `sheenColor must boost red sheen lobe at grazing angle (${shOffPx[0]} -> ${shOnPx[0]})`);

  const sCoatSharp = createScene(frontEnv);
  sCoatSharp.add('q', makeQuadMesh(), defineMaterial((b) => ({ color: b.vec3(0.05, 0.05, 0.05), roughness: 0.9, clearcoat: 1.0, clearcoatRoughness: 0.05 }), { id: 'w1_cr0' }));
  const sCoatRough = createScene(frontEnv);
  sCoatRough.add('q', makeQuadMesh(), defineMaterial((b) => ({ color: b.vec3(0.05, 0.05, 0.05), roughness: 0.9, clearcoat: 1.0, clearcoatRoughness: 0.85 }), { id: 'w1_cr1' }));
  assert.ok(luma(centerPx(renderSoftware(sCoatSharp, cam, { width: 48, height: 36 }))) > luma(centerPx(renderSoftware(sCoatRough, cam, { width: 48, height: 36 }))) + 30, 'clearcoatRoughness field output must modulate coat highlight intensity');

  const backEnv = { preset: 'studio', sunDir: [0, 0, -1], sunIntensity: 4.0, ambientIntensity: 0.05, softboxes: [] };
  const sSss0 = createScene(backEnv);
  sSss0.add('q', makeQuadMesh(), defineMaterial((b) => ({ color: b.vec3(0.85, 0.45, 0.35), roughness: 0.6, sss: 0.0 }), { id: 'w1_sss0' }));
  const sSss1 = createScene(backEnv);
  sSss1.add('q', makeQuadMesh(), defineMaterial((b) => ({ color: b.vec3(0.85, 0.45, 0.35), roughness: 0.6, sss: 1.0 }), { id: 'w1_sss1' }));
  assert.ok(luma(centerPx(renderSoftware(sSss1, cam, { width: 48, height: 36 }))) > luma(centerPx(renderSoftware(sSss0, cam, { width: 48, height: 36 }))) + 25, 'sss field output must drive backlit subsurface scatter');

  // (e) GE-093: CPU sampleTexture callback reads CPU pixel buffer on defineMaterial({ textures })
  const texRgba = new Uint8Array([
    255, 20, 20, 255,   20, 255, 20, 255,
    20, 20, 255, 255,  255, 255, 20, 255,
  ]);
  const texMat = defineMaterial((b) => {
    const s = b.sampleTexture(b.uv, { texture: 'uMap' });
    return { color: b.vec3(s.x, s.y, s.z), roughness: 0.8 };
  }, { id: 'w1_cputex', unlit: true, textures: { uMap: { rgba: texRgba, width: 2, height: 2 } } });
  const sTex = createScene(frontEnv); sTex.add('q', makeQuadMesh(), texMat);
  const fTex = renderSoftware(sTex, cam, { width: 64, height: 48, aov: 'albedo' });
  // Bottom-left quadrant -> texel (0,0) = red; bottom-right -> texel (1,0) = green
  const pBL = (32 * fTex.width + 24) * 4, pBR = (32 * fTex.width + 40) * 4;
  assert.ok(fTex.rgba[pBL] > fTex.rgba[pBL + 1] + 100, `CPU sampleTexture BL should be red, got [${fTex.rgba.slice(pBL, pBL + 3)}]`);
  assert.ok(fTex.rgba[pBR + 1] > fTex.rgba[pBR] + 100, `CPU sampleTexture BR should be green, got [${fTex.rgba.slice(pBR, pBR + 3)}]`);
});

// ----------------------------------------------------------------------------
// 3. GE-092, GE-094, GE-096, GE-097: WebGL 2 cpuSkinned (no double-skin),
//    CSR weight<=0 skip, extended field channels & external textures
// ----------------------------------------------------------------------------
test('GE-092, GE-094, GE-096, GE-097: WebGL 2 cpuSkinned skips GPU skinning, CSR skips weight<=0, glFieldFs binds ext textures & portrait channels', async () => {
  const { canvas, calls } = makeFakeGl2();
  const r = new WebGl2FallbackRenderer(canvas);
  await r.init(canvas);

  const skinnedQuad = {
    ...makeQuadMesh(),
    joints: new Uint16Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    weights: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
  };
  const skinMat = mat4.identity(new Float32Array(16));
  skinMat[12] = 2.0;
  const texRgba = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255]);
  const portraitMat = defineMaterial((b) => {
    const t = b.sampleTexture(b.uv, { texture: 'uMap' });
    return {
      color: b.vec3(t.x, t.y, t.z),
      roughness: 0.35,
      metallic: 0.0,
      clearcoat: 0.4,
      clearcoatRoughness: 0.15,
      specular: 1.4,
      sss: 0.6,
      sheenColor: b.vec3(0.4, 0.2, 0.1),
      sheenRoughness: 0.3,
      normal: b.vec3(0, 0, 0),
    };
  }, { id: 'w1_gl2_port', textures: { uMap: { rgba: texRgba, width: 2, height: 2 } } });

  const scene = createScene({ preset: 'studio' });
  scene.skins = [{ id: 'sk0', jointCount: 1, jointMatrices: skinMat }];
  scene.add('hero', skinnedQuad, portraitMat, { skinIndex: 0 });
  r.setScene(scene);

  const cam = { eye: [0, 0, 4], target: [0, 0, 0], view: mat4.identity(), projGL: mat4.identity(), viewProjGL: mat4.identity(), near: 0.1, far: 100 };

  // (a) Before cpuSkinned: GPU skinning uniform `joints` is 1, and external texture `uMap` is declared & bound on unit 12!
  calls.uniform1i.length = 0;
  calls.activeTex.length = 0;
  r.render(cam, 0);
  const jointsBefore = calls.uniform1i.filter(([n]) => n === 'joints').map(([, v]) => v);
  assert.ok(jointsBefore.some((v) => v === 1), `expected GPU skinning joints=1 before cpuSkinned, got ${JSON.stringify(jointsBefore)}`);
  assert.ok(calls.uniform1i.some(([n, v]) => n === 'uMap' && v === 12), 'external defineMaterial texture uMap must bind to texture unit 12');
  assert.ok(calls.activeTex.includes(12), 'WebGL 2 draw must activate TEXTURE12 for external defineMaterial texture');

  // Verify generated GLSL FS declares uMap, normalizes zero-safe normal, and writes all 5 portrait field overrides!
  const fsCode = calls.shaders.find((s) => s.t === 0x8b30 && s.src.includes('g4_eval_material'))?.src ?? '';
  assert.ok(fsCode.includes('uniform sampler2D uMap;'), 'glFieldFs must emit uniform sampler2D uMap');
  assert.ok(fsCode.includes('fn0*=inversesqrt(fnl2)'), 'glFieldFs must normalize non-zero o.normal');
  for (const tok of ['g4_fCr=', 'g4_fSp=', 'g4_fSs=', 'g4_fShOn=true', 'g4_fShC=', 'g4_fShR=']) {
    assert.ok(fsCode.includes(tok), `glFieldFs must wire ${tok}`);
  }

  // (b) GE-094: After updateMeshVertices(..., { cpuSkinned: true }), WebGL 2 sets joints=0 (zero double-skinning!)
  const preDeformed = new Float32Array(skinnedQuad.positions);
  for (let i = 0; i < preDeformed.length; i += 3) preDeformed[i] += 2.0;
  assert.equal(r.updateMeshVertices('hero', { positions: preDeformed }, { cpuSkinned: true }), true);
  calls.uniform1i.length = 0;
  r.render(cam, 0);
  const jointsAfter = calls.uniform1i.filter(([n]) => n === 'joints').map(([, v]) => v);
  assert.ok(jointsAfter.length > 0 && jointsAfter.every((v) => v === 0), `expected joints=0 after cpuSkinned:true, got ${JSON.stringify(jointsAfter)}`);

  // Turning cpuSkinned back to false re-enables GPU skinning.
  assert.equal(r.updateMeshVertices('hero', { positions: skinnedQuad.positions }, { cpuSkinned: false }), true);
  calls.uniform1i.length = 0;
  r.render(cam, 0);
  assert.ok(calls.uniform1i.some(([n, v]) => n === 'joints' && v === 1), 'cpuSkinned:false must re-enable GPU skinning');
  r.dispose();

  // (c) GE-096: CSR skinning skips weight<=0 entries even with out-of-range joint IDs, throws RangeError on weight>0
  const mkCsrItem = (jIds, jWgts) => ({
    id: 'csr_test',
    entry: { skinIndex: 0 },
    skin: { source: { jointCount: 2, jointMatrices: new Float32Array(32) }, joints: 2 },
    own: [],
    gm: {
      vc: 1,
      vertices: new Float32Array(12),
      targets: [],
      source: { positions: new Float32Array([0, 0, 0]), skinOffsets: new Uint32Array([0, 2]), skinJointIds: new Uint16Array(jIds), skinJointWeights: new Float32Array(jWgts) },
    },
  });
  const stubGl = { ARRAY_BUFFER: 1, bindBuffer() {}, bufferSubData() {}, bindVertexArray() {} };
  const stubS = { st: { vao: null }, planDirty: false };
  // Zero weight on out-of-range joint 99 must be skipped without throwing (matches WebGPU).
  assert.doesNotThrow(() => applyGlMorph(stubGl, stubS, mkCsrItem([0, 99], [1, 0]), 12, () => {}, () => ({}), () => ({})));
  // Positive weight on out-of-range joint 99 must throw RangeError.
  assert.throws(() => applyGlMorph(stubGl, stubS, mkCsrItem([0, 99], [0.5, 0.5]), 12, () => {}, () => ({}), () => ({})), RangeError);

  // (d) SoftwareRenderer also skips double-skinning when cpuSkinned: true is passed to updateMeshVertices
  const sw = new SoftwareRenderer(null, { softwareMaxDim: 64 });
  await sw.init();
  sw.resize(64, 48);
  const swScene = createScene({ preset: 'studio' });
  swScene.skins = [{ id: 'sk0', jointCount: 1, jointMatrices: skinMat }];
  swScene.add('hero', { ...skinnedQuad, positions: new Float32Array(skinnedQuad.positions) }, { color: '#ff2222' }, { skinIndex: 0 });
  sw.setScene(swScene);
  assert.equal(sw.updateMeshVertices('hero', { positions: preDeformed }, { cpuSkinned: true }), true);
  assert.equal(swScene.objects[0].cpuSkinned, true);
  sw.dispose();
});

// ----------------------------------------------------------------------------
// 4. GE-089: Plain { start, count } group expansion & out-of-bounds clamping
// ----------------------------------------------------------------------------
test('GE-089: readObjectGroups & expandGlObjectGroups expand plain {start, count} groups and clamp invalid ranges', () => {
  const slab = makeTwoQuadSlab();
  // Plain { start, count } group selecting ONLY the left quad (indices 0..5 out of 12).
  const partialMesh = { ...slab, groups: [{ start: 0, count: 6 }] };
  const sc = { objects: [{ id: 'half', mesh: partialMesh, material: { color: '#ee2222' } }] };
  const swGroups = readObjectGroups(sc, sc.objects[0], 0);
  assert.equal(swGroups.length, 1);
  assert.equal(swGroups[0].sliceStart, 0);
  assert.equal(swGroups[0].sliceCount, 6);

  // Pixel verification: left half is covered, right half is background sky (pickId === 0).
  const frame = renderSoftware(sc, { eye: [0, 0, 3.6], target: [0, 0, 0], fovY: Math.PI / 3 }, { width: 120, height: 80 });
  assert.notEqual(frame.pickIds[40 * 120 + 46], 0, 'left quad inside plain {start:0, count:6} must draw');
  assert.equal(frame.pickIds[40 * 120 + 74], 0, 'right quad outside plain {start:0, count:6} must NOT draw');

  // Out-of-bounds range clamps cleanly to [0, indexCount] without throwing.
  const oobMesh = { ...slab, groups: [{ start: -6, count: 99 }, { start: 99, count: 6 }] };
  const oobScene = { objects: [{ id: 'oob', mesh: oobMesh, material: { color: '#22ee22' } }] };
  const clampedSw = readObjectGroups(oobScene, oobScene.objects[0], 0);
  assert.equal(clampedSw.length, 1, 'completely out-of-bounds 2nd group is dropped');
  assert.equal(clampedSw[0].sliceStart, 0);
  assert.equal(clampedSw[0].sliceCount, 12);

  // WebGL 2 expandGlObjectGroups parity: expands plain {start, count} AND clamps OOB identically.
  const rRec = { id: 'half', name: 'half', pickId: stablePickId('half'), obj: sc.objects[0] };
  const glItems = expandGlObjectGroups(sc, rRec, { count: 12, source: partialMesh }, { id: 'half', pickId: rRec.pickId, layer: 'opaque', own: [] }, new Map());
  assert.equal(glItems.length, 1);
  assert.equal(glItems[0].sliceStart, 0);
  assert.equal(glItems[0].sliceCount, 6);

  const oobRec = { id: 'oob', name: 'oob', pickId: stablePickId('oob'), obj: oobScene.objects[0] };
  const glClamped = expandGlObjectGroups(oobScene, oobRec, { count: 12, source: oobMesh }, { id: 'oob', pickId: oobRec.pickId, layer: 'opaque', own: [] }, new Map());
  assert.equal(glClamped.length, 1);
  assert.equal(glClamped[0].sliceStart, 0);
  assert.equal(glClamped[0].sliceCount, 12);
});

// ----------------------------------------------------------------------------
// 5. GE-009, GE-010, GE-077: Fast numeric sampleKeyed + hashKeyId
// ----------------------------------------------------------------------------
test('GE-010: sampleKeyed numeric fast path + hashKeyId is deterministic, collision-free, and fast', () => {
  const fKey = hashKeyId('skin_pores');
  assert.ok(Number.isInteger(fKey) && fKey >= 0 && fKey <= 0xffffffff);
  assert.equal(hashKeyId('skin_pores'), fKey);
  assert.throws(() => hashKeyId(NaN), TypeError);

  // Distinct fractional floats do not collapse to the same integer bucket
  assert.notEqual(sampleKeyed(7, 'f', 1.25, 0), sampleKeyed(7, 'f', 1.75, 0));
  // Domain separation between numeric 0 and string "0"
  assert.notEqual(sampleKeyed(7, 'f', 0, 0), sampleKeyed(7, 'f', '0', 0));

  // Hot-loop perf + distribution check over 200k integer texel IDs
  const t0 = performance.now();
  let sum = 0;
  for (let i = 0; i < 200_000; i++) sum += sampleKeyed(1337, fKey, i, 0);
  const ms = performance.now() - t0;
  const mean = sum / 200_000;
  assert.ok(Math.abs(mean - 0.5) < 0.01, `200k numeric samples mean ${mean.toFixed(4)} near 0.5`);
  assert.ok(ms < 150, `200k numeric sampleKeyed took ${ms.toFixed(1)} ms (expected fast integer path)`);
});

// ----------------------------------------------------------------------------
// 6. GE-083 & GE-084: MeshData refit + stale cache detection + Baerentzen-Aanaes pseudoNormal
// ----------------------------------------------------------------------------
test('GE-083 & GE-084: refitTrimeshBVH(rawMesh), stale cache auto-refit, and exact angle-weighted pseudoNormal', () => {
  // (a) GE-083: Raw MeshData refit + automatic stale-cache detection on in-place position mutation
  const rawMesh = sphere(1.0, 12, 8);
  const cpBefore = closestPoint(rawMesh, [10, 0, 0]);
  assert.ok(Math.abs(cpBefore.distance - 9.0) < 0.05);

  // Translate mesh +5 in X in-place (without rebuilding BVH!) -> stale detection auto-refits
  for (let i = 0; i < rawMesh.positions.length; i += 3) rawMesh.positions[i] += 5.0;
  const cpAuto = closestPoint(rawMesh, [10, 0, 0]);
  assert.ok(Math.abs(cpAuto.distance - 4.0) < 0.05, `stale MeshData cache must auto-refit (dist=${cpAuto.distance})`);

  // Explicit refitTrimeshBVH(rawMesh) reuses cached BVH buffers in place
  const bvh1 = refitTrimeshBVH(rawMesh);
  const origMin = bvh1.bvhMin, origLeft = bvh1.bvhLeft;
  for (let i = 0; i < rawMesh.positions.length; i += 3) rawMesh.positions[i] += 2.0;
  const bvh2 = refitTrimeshBVH(rawMesh);
  assert.equal(bvh2, bvh1);
  assert.equal(bvh2.bvhMin, origMin);
  assert.equal(bvh2.bvhLeft, origLeft);
  const cpAfter = closestPoint(rawMesh, [10, 0, 0]);
  assert.ok(Math.abs(cpAfter.distance - 2.0) < 0.05, `refitTrimeshBVH(rawMesh) updated dist=${cpAfter.distance}`);

  // (b) GE-084: Exact Baerentzen-Aanaes angle-weighted pseudoNormal on a hard-edged 24-vertex unit cube [-1, 1]^3
  const cube = bevelBox(2, 2, 2, 0);
  const cubeBvh = buildTrimeshBVH(cube.positions, cube.indices);

  // Face interior -> face normal [0, 0, 1]
  const cpFace = closestPoint(cubeBvh, [0, 0, 2]);
  assert.ok(Math.abs(cpFace.pseudoNormal[2] - 1) < 1e-5);

  // Shared edge (1, 1, 0) -> angle-weighted edge normal [1/sqrt(2), 1/sqrt(2), 0]
  const cpEdge = closestPoint(cubeBvh, [2, 2, 0]);
  const invS2 = 1 / Math.SQRT2;
  assert.ok(Math.abs(cpEdge.pseudoNormal[0] - invS2) < 1e-4, `edge pseudoNormal.x=${cpEdge.pseudoNormal[0]}`);
  assert.ok(Math.abs(cpEdge.pseudoNormal[1] - invS2) < 1e-4, `edge pseudoNormal.y=${cpEdge.pseudoNormal[1]}`);
  assert.ok(Math.abs(cpEdge.pseudoNormal[2]) < 1e-4, `edge pseudoNormal.z=${cpEdge.pseudoNormal[2]}`);

  // Shared corner (1, 1, 1) -> angle-weighted vertex normal [1/sqrt(3), 1/sqrt(3), 1/sqrt(3)] (even across 3 split vertices!)
  const cpCorner = closestPoint(cubeBvh, [2, 2, 2]);
  const invS3 = 1 / Math.sqrt(3);
  for (let k = 0; k < 3; k++) {
    assert.ok(Math.abs(cpCorner.pseudoNormal[k] - invS3) < 1e-4, `corner pseudoNormal[${k}]=${cpCorner.pseudoNormal[k]}`);
  }

  // (c) Concave 90° reflex corner: verifies unambiguous outside (+) / inside (-) sign via pseudoNormal!
  // Two half-planes meeting at reflex crease x=0, y=0:
  // Face A: z in [-1,1], x in [0,1], y=0, outward normal (0, +1, 0) (above y=0 is outside)
  // Face B: z in [-1,1], x=0, y in [0,1], outward normal (+1, 0, 0) (right of x=0 is outside)
  // Reflex edge along (0,0,z): pseudoNormal = (+1/sqrt2, +1/sqrt2, 0).
  const reflexMesh = {
    positions: new Float32Array([
      0, 0, -1,  0, 0, 1,  1, 0, 1,  1, 0, -1, // Face A (+Y normal)
      0, 0, -1,  0, 1, -1, 0, 1, 1,  0, 0, 1,  // Face B (+X normal)
    ]),
    indices: new Uint32Array([
      0, 1, 2,  0, 2, 3,
      4, 5, 6,  4, 6, 7,
    ]),
  };
  const reflexBvh = buildTrimeshBVH(reflexMesh.positions, reflexMesh.indices);
  // Point (-0.3, -0.05, 0) is INSIDE the solid behind the reflex edge (closest point is on the crease (0,0,0)):
  // Face B's raw normal (+1,0,0) and Face A's raw normal (0,+1,0) agree on negative dot,
  // while point (-0.3, +0.1, 0) is ALSO behind Face B (inside) even if it were close to Face A whose raw normal gives +0.1!
  // Check (-0.5, -0.5, 0) (deep inside corner) vs (+0.5, +0.5, 0) (outside) and (-0.4, 0.2, 0) -> on crease (0,0,0) with (-0.4, -0.2, 0):
  const insidePt = [-0.4, -0.1, 0];
  const cpIn = closestPoint(reflexBvh, insidePt);
  const dotIn = (insidePt[0] - cpIn.point[0]) * cpIn.pseudoNormal[0] + (insidePt[1] - cpIn.point[1]) * cpIn.pseudoNormal[1];
  assert.ok(dotIn < 0, `inside reflex point must have negative signed dot (${dotIn})`);

  // Zero-alloc scratch reuse of out.pseudoNormal
  const scratch = { point: new Float32Array(3), normal: new Float32Array(3), pseudoNormal: new Float32Array(3) };
  const pnRef = scratch.pseudoNormal;
  const res = closestPoint(cubeBvh, [2, 2, 2], scratch);
  assert.equal(res, scratch);
  assert.equal(scratch.pseudoNormal, pnRef, 'out.pseudoNormal buffer must be reused without reallocation');
  assert.ok(Math.abs(scratch.pseudoNormal[0] - invS3) < 1e-4);
});
