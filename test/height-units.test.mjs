// Item 5.2 (F36): Honest bump depth — opt-in heightUnits: 'metres' (45 deg for slope 1) vs default 1.x 'normalized' (19.3 deg).
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { existsSync } from 'node:fs';
import { createScene, defineMaterial, geom } from '../src/index.mjs';
import { normalizeMaterial } from '../src/core/material.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { buildMeshletFieldRenderWgsl } from '../src/meshlet/stats.mjs';
import { buildVisBufferFieldResolveWgsl } from '../src/meshlet/visbuffer.mjs';
import { renderSoftware } from '../src/viewer/software.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { glFieldFs } from '../src/viewer/viewer-io.mjs';
import { install, log, canvas } from './helpers/fake-gpu.mjs';

const DEG = 180 / Math.PI;
const DEFAULT_TILT_DEG = Math.atan(0.35) * DEG; // ~19.2900 deg
const METRES_TILT_DEG = 45.0;

/** Extract numeric bump multiplier applied to normalStrength in a generated WGSL/GLSL shader string. */
function extractBumpMultiplier(code, lang) {
  const m = lang === 'glsl'
    ? code.match(/\(M\[5\]\.y\*([0-9.]+)\)/)
    : code.match(/\((?:mt|m)\.texMapping\.w\*([0-9.]+)\)/);
  assert.ok(m, `Expected ${lang} height bump multiplier in shader`);
  return Number(m[1]);
}

/** Tilt angle in degrees of N = normalize((0, 1, 0) - (1, 0, 0) * mult) for slope dh/dx = 1, normalStrength = 1. */
function tiltDegFromMultiplier(mult) {
  return Math.atan(mult) * DEG;
}

function makeFakeGlCanvas(width = 64, height = 64) {
  const GL = {
    ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893, UNIFORM_BUFFER: 0x8a11,
    STATIC_DRAW: 0x88e4, DYNAMIC_DRAW: 0x88e8, FLOAT: 0x1406, UNSIGNED_SHORT: 0x1403, UNSIGNED_INT: 0x1405, UNSIGNED_BYTE: 0x1401, HALF_FLOAT: 0x140b,
    TRIANGLES: 4, LINES: 1, POINTS: 0,
    VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30, LINK_STATUS: 0x8b82, ACTIVE_UNIFORMS: 0x8b86,
    TEXTURE_2D: 0x0de1, TEXTURE0: 0x84c0, RGBA: 0x1908, RGBA8: 0x8058, SRGB8_ALPHA8: 0x8c43, RGBA16F: 0x881a, RGBA32F: 0x8814, RGBA32UI: 0x8d70, RGBA_INTEGER: 0x8d99,
    DEPTH_COMPONENT: 0x1902, DEPTH_COMPONENT24: 0x81a6, DEPTH_ATTACHMENT: 0x8d00, COLOR_ATTACHMENT0: 0x8ce0,
    TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800, TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803, TEXTURE_COMPARE_MODE: 0x884c, TEXTURE_MAX_LEVEL: 0x813d,
    NEAREST: 0x2600, LINEAR: 0x2601, LINEAR_MIPMAP_LINEAR: 0x2703, REPEAT: 0x2901, CLAMP_TO_EDGE: 0x812f, MIRRORED_REPEAT: 0x8370, COMPARE_REF_TO_TEXTURE: 0x884e,
    FRAMEBUFFER: 0x8d40, RENDERBUFFER: 0x8d41, CULL_FACE: 0x0b44, BACK: 0x0405, FRONT: 0x0404, CW: 0x0900, CCW: 0x0901,
    BLEND: 0x0be2, SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303, DEPTH_TEST: 0x0b71, LEQUAL: 0x0203, SCISSOR_TEST: 0x0c11,
    COLOR_BUFFER_BIT: 0x4000, DEPTH_BUFFER_BIT: 0x0100, COLOR: 0x1800, DEPTH: 0x1801,
  };
  let nextId = 0;
  const programs = [];
  const gl = {
    ...GL,
    getExtension: () => null,
    getParameter: () => 16,
    isContextLost: () => false,
    createShader: (type) => ({ type, src: '' }),
    shaderSource: (s, src) => { s.src = src; },
    compileShader: () => {},
    deleteShader: () => {},
    getShaderInfoLog: () => '',
    createProgram: () => { const p = { id: ++nextId, src: '', fs: '' }; programs.push(p); return p; },
    attachShader: (p, s) => { p.src += '\n' + s.src; if (s.type === GL.FRAGMENT_SHADER) p.fs = s.src; },
    linkProgram: () => {},
    getProgramInfoLog: () => '',
    getProgramParameter: (p, what) => {
      if (what === GL.LINK_STATUS) return true;
      if (what === GL.ACTIVE_UNIFORMS) { p.names = []; return 0; }
      return true;
    },
    getActiveUniform: () => ({ name: '' }),
    getUniformLocation: () => null,
    getUniformBlockIndex: () => 0xffffffff,
    uniformBlockBinding: () => {},
    useProgram: () => {},
    deleteProgram: () => {},
    createBuffer: () => ({ id: ++nextId }),
    deleteBuffer: () => {},
    bindBuffer: () => {},
    bindBufferBase: () => {},
    bufferData: () => {},
    bufferSubData: () => {},
    createVertexArray: () => ({ id: ++nextId }),
    deleteVertexArray: () => {},
    bindVertexArray: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    vertexAttrib4f: () => {},
    vertexAttribDivisor: () => {},
    createTexture: () => ({ id: ++nextId }),
    deleteTexture: () => {},
    activeTexture: () => {},
    bindTexture: () => {},
    texImage2D: () => {},
    texParameteri: () => {},
    texParameterf: () => {},
    generateMipmap: () => {},
    createFramebuffer: () => ({ id: ++nextId }),
    deleteFramebuffer: () => {},
    bindFramebuffer: () => {},
    framebufferTexture2D: () => {},
    createRenderbuffer: () => ({ id: ++nextId }),
    deleteRenderbuffer: () => {},
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},
    framebufferRenderbuffer: () => {},
    viewport: () => {},
    scissor: () => {},
    enable: () => {},
    disable: () => {},
    depthMask: () => {},
    depthFunc: () => {},
    cullFace: () => {},
    frontFace: () => {},
    blendFunc: () => {},
    blendFuncSeparate: () => {},
    blendEquationSeparate: () => {},
    colorMask: () => {},
    clearColor: () => {},
    clearDepth: () => {},
    clear: () => {},
    clearBufferuiv: () => {},
    clearBufferfv: () => {},
    uniform1i: () => {},
    uniform1ui: () => {},
    uniform1f: () => {},
    uniform2f: () => {},
    uniform3f: () => {},
    uniform3fv: () => {},
    uniform4f: () => {},
    uniform4fv: () => {},
    uniformMatrix3fv: () => {},
    uniformMatrix4fv: () => {},
    drawArrays: () => {},
    drawElements: () => {},
    drawElementsInstanced: () => {},
    pixelStorei: () => {},
    finish: () => {},
  };
  const canvas = { width, height, addEventListener: () => {}, removeEventListener: () => {}, getContext: () => gl };
  return { canvas, gl, programs };
}

test('defineMaterial and normalizeMaterial support heightUnits: "normalized" (default) and "metres" with distinct hashes and clean validation', () => {
  const warns = [];
  const origWarn = console.warn;
  console.warn = (...a) => warns.push(a.join(' '));
  try {
    const mDef = defineMaterial(({ pos }) => ({ color: '#cccccc', roughness: 0.5, height: pos.x }), { id: 'slope_def' });
    const mOpt = defineMaterial(({ pos }) => ({ color: '#cccccc', roughness: 0.5, height: pos.x }), { id: 'slope_opt', heightUnits: 'metres' });
    const mRet = defineMaterial(({ pos }) => ({ color: '#cccccc', roughness: 0.5, height: pos.x, heightUnits: 'metres' }), { id: 'slope_ret' });
    const mCf = defineMaterial(({ pos, Var }) => {
      const h = Var(pos.x);
      return { color: '#cccccc', roughness: 0.5, height: h };
    }, { id: 'slope_cf', heightUnits: 'metres' });
    const mCfDef = defineMaterial(({ pos, Var }) => {
      const h = Var(pos.x);
      return { color: '#cccccc', roughness: 0.5, height: h };
    }, { id: 'slope_cf_def' });

    assert.equal(mDef.heightUnits, 'normalized', 'default heightUnits must be "normalized" in 1.x');
    assert.equal(mDef.fieldGraph.heightUnits, 'normalized');
    assert.equal(mOpt.heightUnits, 'metres');
    assert.equal(mOpt.fieldGraph.heightUnits, 'metres');
    assert.equal(mRet.heightUnits, 'metres');
    assert.equal(mRet.fieldGraph.heightUnits, 'metres');
    assert.equal(mCf.heightUnits, 'metres');
    assert.equal(mCf.fieldGraph.heightUnits, 'metres');

    assert.notEqual(mDef.hash, mOpt.hash, 'metres and normalized graphs must have distinct hashes so pipeline caches never collide');
    assert.notEqual(mCfDef.hash, mCf.hash, 'control-flow metres and normalized graphs must have distinct hashes');
    assert.equal(mOpt.hash, mRet.hash, 'opts.heightUnits and returned heightUnits must produce identical hashes');
    assert.deepEqual(warns, [], `expected zero warnings, got: ${warns.join('; ')}`);

    assert.throws(
      () => defineMaterial(({ pos }) => ({ color: '#ccc', height: pos.x }), { heightUnits: 'feet' }),
      RangeError,
      'invalid heightUnits must throw RangeError in defineMaterial',
    );

    const nDef = normalizeMaterial(mDef);
    const nMet = normalizeMaterial(mOpt);
    const nOvr = normalizeMaterial({ ...mDef, heightUnits: 'metres' });
    assert.equal(nDef.heightUnits, 'normalized');
    assert.equal(nMet.heightUnits, 'metres');
    assert.equal(nOvr.heightUnits, 'metres');

    const issues = [];
    const nBad = normalizeMaterial({ ...mDef, heightUnits: 'yards' }, (i) => issues.push(i));
    assert.equal(nBad.heightUnits, 'normalized');
    assert.ok(issues.some((i) => i.key === 'heightUnits' && i.code === 'INVALID_NAME'), 'invalid heightUnits on material must report INVALID_NAME');
  } finally {
    console.warn = origWarn;
  }
});

test('Software renderer: height slope 1 tilts 19.3 deg by default and 45 deg with heightUnits: "metres"', () => {
  const measureCenterNormalTilt = (mat) => {
    const sc = createScene('studio');
    const plane = geom.plane(4, 4, 2, 2);
    sc.add('slab', plane, mat, { pos: [0, 0, 0] });
    const cam = { eye: [0, 3, 0.0001], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 20 };
    const img = renderSoftware(sc, cam, { width: 32, height: 32, aov: 'normal' });
    const idx = (16 * 32 + 16) * 4;
    const nx = img.rgba[idx] / 255 * 2 - 1;
    const ny = img.rgba[idx + 1] / 255 * 2 - 1;
    const nz = img.rgba[idx + 2] / 255 * 2 - 1;
    const deg = Math.atan2(Math.hypot(nx, nz), ny) * DEG;
    return { nx, ny, nz, deg };
  };

  const mDef = defineMaterial(({ pos }) => ({ color: '#cccccc', roughness: 0.5, height: pos.x }), { id: 'sw_def' });
  const mMet = defineMaterial(({ pos }) => ({ color: '#cccccc', roughness: 0.5, height: pos.x }), { id: 'sw_met', heightUnits: 'metres' });
  const mOvr = { ...mDef, id: 'sw_ovr', heightUnits: 'metres' };

  const rDef = measureCenterNormalTilt(mDef);
  const rMet = measureCenterNormalTilt(mMet);
  const rOvr = measureCenterNormalTilt(mOvr);

  assert.ok(rDef.nx < -0.2, `expected negative X normal tilt for slope +1, got nx=${rDef.nx.toFixed(4)}`);
  assert.ok(Math.abs(rDef.deg - DEFAULT_TILT_DEG) < 1.0, `default software tilt must be ~19.3 deg (got ${rDef.deg.toFixed(2)} deg)`);
  assert.ok(rMet.nx < -0.6, `expected ~-0.707 X normal for 45 deg tilt, got nx=${rMet.nx.toFixed(4)}`);
  assert.ok(Math.abs(rMet.deg - METRES_TILT_DEG) < 1.0, `metres software tilt must be ~45.0 deg (got ${rMet.deg.toFixed(2)} deg)`);
  assert.ok(Math.abs(rOvr.deg - METRES_TILT_DEG) < 1.0, `spread override heightUnits: "metres" must tilt ~45.0 deg (got ${rOvr.deg.toFixed(2)} deg)`);
});

test('WebGPU WGSL (analytic AD & dpdx/dpdy) + live WebGpuCinemaRenderer emit 0.35 (19.3 deg) by default and 1.0 (45 deg) for heightUnits: "metres"', async () => {
  // 1. Direct shader codegen checks: analytic AD (pos.x) AND screen-space dpdx/dpdy (uv.x)
  const mAdDef = defineMaterial(({ pos }) => ({ color: '#ccc', height: pos.x }), { id: 'ad_def' });
  const mAdMet = defineMaterial(({ pos }) => ({ color: '#ccc', height: pos.x }), { id: 'ad_met', heightUnits: 'metres' });
  const mUvDef = defineMaterial(({ uv }) => ({ color: '#ccc', height: uv.x }), { id: 'uv_def' });
  const mUvMet = defineMaterial(({ uv }) => ({ color: '#ccc', height: uv.x }), { id: 'uv_met', heightUnits: 'metres' });

  assert.equal(mAdDef.fieldGraph.hasAnalyticalHeightGrad, true);
  assert.equal(mUvDef.fieldGraph.hasAnalyticalHeightGrad, false);

  const wAdDef = buildCustomFieldPbrWgsl(mAdDef.fieldGraph.wgsl, 'mesh', { heightGradFn: mAdDef.fieldGraph.heightGradFn, heightUnits: mAdDef.heightUnits });
  const wAdMet = buildCustomFieldPbrWgsl(mAdMet.fieldGraph.wgsl, 'mesh', { heightGradFn: mAdMet.fieldGraph.heightGradFn, heightUnits: mAdMet.heightUnits });
  const wUvDef = buildCustomFieldPbrWgsl(mUvDef.fieldGraph.wgsl, 'mesh', { heightUnits: mUvDef.heightUnits });
  const wUvMet = buildCustomFieldPbrWgsl(mUvMet.fieldGraph.wgsl, 'mesh', { heightUnits: mUvMet.heightUnits });

  assert.ok(Math.abs(tiltDegFromMultiplier(extractBumpMultiplier(wAdDef, 'wgsl')) - DEFAULT_TILT_DEG) < 1e-4);
  assert.ok(Math.abs(tiltDegFromMultiplier(extractBumpMultiplier(wAdMet, 'wgsl')) - METRES_TILT_DEG) < 1e-4);
  assert.ok(Math.abs(tiltDegFromMultiplier(extractBumpMultiplier(wUvDef, 'wgsl')) - DEFAULT_TILT_DEG) < 1e-4);
  assert.ok(Math.abs(tiltDegFromMultiplier(extractBumpMultiplier(wUvMet, 'wgsl')) - METRES_TILT_DEG) < 1e-4);

  // 2. End-to-end WebGpuCinemaRenderer with both materials sharing identical height expr (verifies pipeline cache & no errors)
  install();
  log.errors.length = 0;
  log.calls.length = 0;
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  try {
    await r.init(canvas(64, 64), { width: 64, height: 64 });
    const sc = createScene('studio');
    const pl = geom.plane(2, 2, 1, 1);
    sc.add('plane_def', pl, mAdDef, { pos: [-2, 0, 0] });
    sc.add('plane_met', pl, mAdMet, { pos: [2, 0, 0] });
    sc.add('plane_ovr', pl, { ...mUvDef, id: 'uv_ovr', heightUnits: 'metres' }, { pos: [0, 0, 2] });
    await r.setScene(sc);
    await r.whenReady();
    r.render({ eye: [0, 4, 6], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 100 }, 0.1, { force: true });

    const fieldShaders = [...new Set(
      log.calls
        .map((c) => c.pipeline?.d?.fragment?.module?.code)
        .filter((code) => typeof code === 'string' && /g4_eval_material/.test(code)),
    )];
    const mults = fieldShaders.map((code) => extractBumpMultiplier(code, 'wgsl'));
    assert.ok(mults.some((v) => Math.abs(v - 0.35) < 1e-6), `expected default 0.35 WebGPU field shader, got mults=${JSON.stringify(mults)}`);
    assert.ok(mults.filter((v) => Math.abs(v - 1.0) < 1e-6).length >= 2, `expected both metres & spread-override 1.0 WebGPU field shaders, got mults=${JSON.stringify(mults)}`);
    assert.deepEqual(log.errors, [], `zero WebGPU errors expected, got: ${log.errors.join('; ')}`);
  } finally {
    r.dispose();
  }
});

test('Meshlet forward 1x & VisBuffer WGSL emit 0.35 (19.3 deg) by default and 1.0 (45 deg) for heightUnits: "metres"', () => {
  const mAdDef = defineMaterial(({ pos }) => ({ color: '#ccc', height: pos.x }), { id: 'm_ad_def' });
  const mAdMet = defineMaterial(({ pos }) => ({ color: '#ccc', height: pos.x }), { id: 'm_ad_met', heightUnits: 'metres' });
  const mUvDef = defineMaterial(({ uv }) => ({ color: '#ccc', height: uv.x }), { id: 'm_uv_def' });
  const mUvMet = defineMaterial(({ uv }) => ({ color: '#ccc', height: uv.x }), { id: 'm_uv_met', heightUnits: 'metres' });

  const fwdAdDef = buildMeshletFieldRenderWgsl(mAdDef.fieldGraph.wgsl, '', '', '', mAdDef);
  const fwdAdMet = buildMeshletFieldRenderWgsl(mAdMet.fieldGraph.wgsl, '', '', '', mAdMet);
  const fwdUvDef = buildMeshletFieldRenderWgsl(mUvDef.fieldGraph.wgsl, '', '', '', mUvDef);
  const fwdUvMet = buildMeshletFieldRenderWgsl(mUvMet.fieldGraph.wgsl, '', '', '', mUvMet);

  const visAdDef = buildVisBufferFieldResolveWgsl(mAdDef.fieldGraph.wgsl, true, false, mAdDef);
  const visAdMet = buildVisBufferFieldResolveWgsl(mAdMet.fieldGraph.wgsl, true, false, mAdMet);
  const visUvDef = buildVisBufferFieldResolveWgsl(mUvDef.fieldGraph.wgsl, true, false, mUvDef);
  const visUvMet = buildVisBufferFieldResolveWgsl(mUvMet.fieldGraph.wgsl, true, false, mUvMet);

  for (const [label, wgsl, expected] of [
    ['forward AD default', fwdAdDef, DEFAULT_TILT_DEG],
    ['forward AD metres', fwdAdMet, METRES_TILT_DEG],
    ['forward dpdx default', fwdUvDef, DEFAULT_TILT_DEG],
    ['forward dpdx metres', fwdUvMet, METRES_TILT_DEG],
    ['visbuf AD default', visAdDef, DEFAULT_TILT_DEG],
    ['visbuf AD metres', visAdMet, METRES_TILT_DEG],
    ['visbuf dpdx default', visUvDef, DEFAULT_TILT_DEG],
    ['visbuf dpdx metres', visUvMet, METRES_TILT_DEG],
  ]) {
    const tilt = tiltDegFromMultiplier(extractBumpMultiplier(wgsl, 'wgsl'));
    assert.ok(Math.abs(tilt - expected) < 1e-4, `${label}: expected ${expected.toFixed(2)} deg, got ${tilt.toFixed(2)} deg`);
  }
});

test('WebGL 2 glFieldFs and WebGl2FallbackRenderer emit 0.35 (19.3 deg) by default and 1.0 (45 deg) for heightUnits: "metres"', async () => {
  const mDef = defineMaterial(({ pos }) => ({ color: '#ccc', height: pos.x }), { id: 'gl_def' });
  const mMet = defineMaterial(({ pos }) => ({ color: '#ccc', height: pos.x }), { id: 'gl_met', heightUnits: 'metres' });

  const fsDef = glFieldFs(mDef.fieldGraph.glsl, [], null, { normalSpace: 'tangent', heightUnits: 'normalized' });
  const fsMet = glFieldFs(mMet.fieldGraph.glsl, [], null, { normalSpace: 'tangent', heightUnits: 'metres' });
  assert.ok(Math.abs(tiltDegFromMultiplier(extractBumpMultiplier(fsDef, 'glsl')) - DEFAULT_TILT_DEG) < 1e-4);
  assert.ok(Math.abs(tiltDegFromMultiplier(extractBumpMultiplier(fsMet, 'glsl')) - METRES_TILT_DEG) < 1e-4);

  const mock = makeFakeGlCanvas(64, 64);
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  try {
    await r.init(mock.canvas);
    const sc = createScene('studio');
    const pl = geom.plane(2, 2, 1, 1);
    sc.add('a', pl, mDef, { pos: [-2, 0, 0] });
    sc.add('b', pl, mMet, { pos: [2, 0, 0] });
    r.setScene(sc);
    r.render({ eye: [0, 3, 5], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 50 }, 0.1);

    const fieldProgs = mock.programs.filter((p) => /g4_eval_material/.test(p.fs));
    const mults = fieldProgs.map((p) => extractBumpMultiplier(p.fs, 'glsl'));
    assert.equal(fieldProgs.length, 2, `expected 2 distinct WebGL 2 field programs, got ${fieldProgs.length}`);
    assert.ok(mults.some((v) => Math.abs(v - 0.35) < 1e-6), `expected default 0.35 GLSL program, got ${JSON.stringify(mults)}`);
    assert.ok(mults.some((v) => Math.abs(v - 1.0) < 1e-6), `expected metres 1.0 GLSL program, got ${JSON.stringify(mults)}`);
  } finally {
    r.dispose();
  }
});

test('Live Rust Naga 31.0.1 validates heightUnits: "metres" WGSL shaders (WebGPU AD/dpdx + Meshlet forward/VisBuffer)', async (t) => {
  const bridgeLoader = path.resolve(process.cwd(), '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  const altBridgeLoader = path.resolve(process.cwd(), '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  const loaderPath = existsSync(bridgeLoader) ? bridgeLoader : (existsSync(altBridgeLoader) ? altBridgeLoader : null);
  if (!loaderPath) { t.skip('Sibling gelatin-three-bridge Naga 31.0.1 WASM validator not present'); return; }
  const { validateWgsl } = await import(pathToFileURL(loaderPath).href);

  const mAdMet = defineMaterial(({ pos }) => ({ color: '#ccc', height: pos.x }), { id: 'naga_ad', heightUnits: 'metres' });
  const mUvMet = defineMaterial(({ uv }) => ({ color: '#ccc', height: uv.x }), { id: 'naga_uv', heightUnits: 'metres' });
  const shaders = [
    ['webgpu-ad-metres', buildCustomFieldPbrWgsl(mAdMet.fieldGraph.wgsl, 'mesh', { heightGradFn: mAdMet.fieldGraph.heightGradFn, heightUnits: 'metres' })],
    ['webgpu-dpdx-metres', buildCustomFieldPbrWgsl(mUvMet.fieldGraph.wgsl, 'mesh', { heightUnits: 'metres' })],
    ['meshlet-vis-ad-metres', buildVisBufferFieldResolveWgsl(mAdMet.fieldGraph.wgsl, true, false, mAdMet)],
    ['meshlet-vis-dpdx-metres', buildVisBufferFieldResolveWgsl(mUvMet.fieldGraph.wgsl, true, false, mUvMet)],
  ];
  for (const [name, wgsl] of shaders) {
    const res = await validateWgsl(wgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 rejected ${name}: ${res.error ?? JSON.stringify(res)}`);
  }
});
