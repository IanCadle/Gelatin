// Item 6.4 (Fixes F18 & F23 + Opt-in extractSun): Correct solid-angle HDRI downsampling, full 256x128 irradiance integration,
// opt-in sun extraction (preserving author-set sun), default 512 reflection size & corrected docs, and Naga 31.0.1 validation.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createScene } from '../src/index.mjs';
import * as hdriMod from '../src/gpu/hdri.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/renderer.mjs';
import { projectEquirectSH } from '../src/viewer/gl-ibl.mjs';
import { readAsyncOption } from '../src/viewer/viewer-io.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { install, log, canvas } from './helpers/fake-gpu.mjs';

const TWO_PI = Math.PI * 2;
const DEG = Math.PI / 180;

/** Build an equirectangular RGBA Float32 HDRI with constant sky + optional circular peaks [{ dir, radiusDeg, color, flux }]. */
function makeSyntheticHdri(width, height, skyRgb = [1, 1, 1], peaks = []) {
  const data = new Float32Array(width * height * 4);
  const dPhi = TWO_PI / width;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      data[o] = skyRgb[0];
      data[o + 1] = skyRgb[1];
      data[o + 2] = skyRgb[2];
      data[o + 3] = 1;
    }
  }
  for (const pk of peaks) {
    const len = Math.hypot(pk.dir[0], pk.dir[1], pk.dir[2]) || 1;
    const sx = pk.dir[0] / len, sy = pk.dir[1] / len, sz = pk.dir[2] / len;
    const cosRad = Math.cos(pk.radiusDeg * DEG);
    const hit = [];
    let omegaSum = 0;
    for (let y = 0; y < height; y++) {
      const th0 = (y / height) * Math.PI, th1 = ((y + 1) / height) * Math.PI;
      const th = 0.5 * (th0 + th1), st = Math.sin(th), ct = Math.cos(th);
      const dw = (Math.cos(th0) - Math.cos(th1)) * dPhi;
      for (let x = 0; x < width; x++) {
        const phi = ((x + 0.5) / width - 0.5) * TWO_PI;
        const dx = st * Math.cos(phi), dy = ct, dz = st * Math.sin(phi);
        if (dx * sx + dy * sy + dz * sz >= cosRad) {
          hit.push((y * width + x) * 4);
          omegaSum += dw;
        }
      }
    }
    if (!hit.length) {
      // Fallback: place at exact nearest pixel for tiny disks on coarse grids
      const u = ((Math.atan2(sz, sx) / TWO_PI + 0.5) % 1 + 1) % 1;
      const v = Math.acos(Math.max(-1, Math.min(1, sy))) / Math.PI;
      const ix = Math.min(width - 1, Math.floor(u * width));
      const iy = Math.min(height - 1, Math.floor(v * height));
      const th0 = (iy / height) * Math.PI, th1 = ((iy + 1) / height) * Math.PI;
      hit.push((iy * width + ix) * 4);
      omegaSum = (Math.cos(th0) - Math.cos(th1)) * dPhi;
    }
    const radScale = pk.flux / Math.max(omegaSum, 1e-9);
    for (const o of hit) {
      data[o] += pk.color[0] * radScale;
      data[o + 1] += pk.color[1] * radScale;
      data[o + 2] += pk.color[2] * radScale;
    }
  }
  return { width, height, data };
}

/** Direct full-resolution ground-truth diffuse irradiance E(N)/pi = (1/pi) * sum L * max(N.d, 0) * dOmega. */
function groundTruthIrradiance(width, height, data, normal) {
  const nl = Math.hypot(normal[0], normal[1], normal[2]) || 1;
  const nx = normal[0] / nl, ny = normal[1] / nl, nz = normal[2] / nl;
  const dPhi = TWO_PI / width;
  let r = 0, g = 0, b = 0, wHemi = 0;
  for (let y = 0; y < height; y++) {
    const th0 = (y / height) * Math.PI, th1 = ((y + 1) / height) * Math.PI;
    const th = 0.5 * (th0 + th1), st = Math.sin(th), ct = Math.cos(th);
    const dw = (Math.cos(th0) - Math.cos(th1)) * dPhi;
    for (let x = 0; x < width; x++) {
      const phi = ((x + 0.5) / width - 0.5) * TWO_PI;
      const dx = st * Math.cos(phi), dy = ct, dz = st * Math.sin(phi);
      const ndl = dx * nx + dy * ny + dz * nz;
      if (ndl <= 0) continue;
      const w = ndl * dw;
      const o = (y * width + x) * 4;
      r += Math.min(data[o], 65000) * w;
      g += Math.min(data[o + 1], 65000) * w;
      b += Math.min(data[o + 2], 65000) * w;
      wHemi += w;
    }
  }
  return [r / wHemi, g / wHemi, b / wHemi];
}

function sphericalIntegral(width, height, data) {
  const dPhi = TWO_PI / width;
  let r = 0, g = 0, b = 0;
  for (let y = 0; y < height; y++) {
    const th0 = (y / height) * Math.PI, th1 = ((y + 1) / height) * Math.PI;
    const dw = (Math.cos(th0) - Math.cos(th1)) * dPhi;
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      r += data[o] * dw;
      g += data[o + 1] * dw;
      b += data[o + 2] * dw;
    }
  }
  return [r, g, b];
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
  const gl = {
    ...GL,
    getExtension: () => null,
    getParameter: () => 16,
    isContextLost: () => false,
    createShader: (type) => ({ type, src: '' }),
    shaderSource: () => {},
    compileShader: () => {},
    deleteShader: () => {},
    getShaderInfoLog: () => '',
    createProgram: () => ({ id: ++nextId }),
    attachShader: () => {},
    linkProgram: () => {},
    getProgramInfoLog: () => '',
    getProgramParameter: (_p, what) => (what === GL.LINK_STATUS ? true : 0),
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
  return { canvas: { width, height, addEventListener: () => {}, removeEventListener: () => {}, getContext: () => gl }, gl };
}

test('6.4a (F18): HDRI_MIP_WGSL weights rows by sin(theta) and downsampleEquirectSolidAngle conserves polar energy', () => {
  assert.match(hdriMod.HDRI_MIP_WGSL, /\bsin\s*\(/, 'HDRI_MIP_WGSL must weight equirectangular rows by sin(theta)');
  assert.doesNotMatch(hdriMod.HDRI_MIP_WGSL, /\b0\.25\*\(eqSmp/, 'HDRI_MIP_WGSL must not use unweighted 0.25 box average');

  assert.equal(typeof hdriMod.downsampleEquirectSolidAngle, 'function', 'downsampleEquirectSolidAngle must be exported');
  // Put a bright 100-nit polar cap inside theta < 12 deg on a 1.0-nit sky
  const w = 512, h = 256;
  const img = makeSyntheticHdri(w, h, [1, 1, 1]);
  for (let y = 0; y < Math.floor(h * 12 / 180); y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      img.data[o] = 100; img.data[o + 1] = 80; img.data[o + 2] = 60;
    }
  }
  const origInt = sphericalIntegral(w, h, img.data);
  const shrunk = hdriMod.downsampleEquirectSolidAngle(w, h, img.data, 64, 32);
  const shrunkInt = sphericalIntegral(shrunk.width, shrunk.height, shrunk.data);
  for (let c = 0; c < 3; c++) {
    const relErr = Math.abs(shrunkInt[c] - origInt[c]) / origInt[c];
    assert.ok(relErr < 0.01, `Solid-angle downsample channel ${c} must conserve spherical integral within 1% (got ${(relErr * 100).toFixed(2)}%)`);
  }
});

test('6.4b (F18): Ambient diffuse irradiance integrates every pixel of ~256x128 copy within 5% of direct ground truth with a small bright sun', () => {
  // Shader must integrate full ~256x128 mip, NOT old 128-sample Hammersley loop on maxLod - 3.0
  assert.doesNotMatch(hdriMod.HDRI_IRRADIANCE_WGSL, /maxLod\s*-\s*3\.0/, 'HDRI_IRRADIANCE_WGSL must not sample tiny maxLod - 3.0 mip');
  assert.doesNotMatch(hdriMod.HDRI_IRRADIANCE_WGSL, /\bhms\s*\(/, 'HDRI_IRRADIANCE_WGSL must integrate every pixel instead of 128 Hammersley samples');
  assert.match(hdriMod.HDRI_IRRADIANCE_WGSL, /256\.0/, 'HDRI_IRRADIANCE_WGSL must target ~256x128 mip');

  assert.equal(typeof hdriMod.integrateEquirectIrradiance, 'function', 'integrateEquirectIrradiance must be exported');

  // 1024x512 HDRI: uniform sky + small 0.7-deg sun carrying 3x total sky light (peak radiance ~47k < 65k rgba16float cap)
  const sunDir = [Math.cos(35 * DEG) * Math.sin(60 * DEG), Math.sin(35 * DEG), Math.cos(35 * DEG) * Math.cos(60 * DEG)];
  const skyRgb = [0.10, 0.14, 0.20];
  const skyAvg = (skyRgb[0] + skyRgb[1] + skyRgb[2]) / 3;
  const sunFlux = 3 * 4 * Math.PI * skyAvg;
  const img = makeSyntheticHdri(1024, 512, skyRgb, [
    { dir: sunDir, radiusDeg: 0.35, color: [1.0, 0.92, 0.78], flux: sunFlux },
  ]);

  const down = hdriMod.downsampleEquirectSolidAngle(img.width, img.height, img.data, 256, 128);
  assert.equal(down.width, 256);
  assert.equal(down.height, 128);

  const normals = [
    sunDir,
    [0, 1, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 0, 1],
    [-sunDir[0], -sunDir[1], -sunDir[2]],
  ];
  for (const n of normals) {
    const truth = groundTruthIrradiance(img.width, img.height, img.data, n);
    const est = hdriMod.integrateEquirectIrradiance(down.width, down.height, down.data, n);
    for (let c = 0; c < 3; c++) {
      const relErr = Math.abs(est[c] - truth[c]) / Math.max(truth[c], 1e-4);
      assert.ok(relErr < 0.05, `Diffuse irradiance at N=${JSON.stringify(n.map((v) => +v.toFixed(2)))} ch=${c} must be within 5% of ground truth (got ${(relErr * 100).toFixed(2)}%: est=${est[c].toFixed(3)} truth=${truth[c].toFixed(3)})`);
    }
  }

  // WebGL 2 projectEquirectSH must also capture the tiny sun within 5% (previously missed it by ~75% via point-sampling!)
  const shGl = projectEquirectSH(img.width, img.height, img.data);
  const origAvg = sphericalIntegral(img.width, img.height, img.data).map((v) => v / (4 * Math.PI));
  for (let c = 0; c < 3; c++) {
    const relErr = Math.abs(shGl[c] - origAvg[c]) / origAvg[c];
    assert.ok(relErr < 0.05, `WebGL 2 projectEquirectSH DC ch=${c} must be within 5% of full-res average (got ${(relErr * 100).toFixed(2)}%: sh=${shGl[c].toFixed(3)} truth=${origAvg[c].toFixed(3)})`);
  }
});

test('6.4c (Opt-in extractSun): extracts single compact above-horizon sun cleanly, rejects wide/multi/below-horizon peaks', () => {
  assert.equal(typeof hdriMod.extractSunFromEquirect, 'function', 'extractSunFromEquirect must be exported');

  // 1. Valid compact 0.7-deg sun above horizon
  const sunDir = [Math.cos(40 * DEG) * Math.sin(110 * DEG), Math.sin(40 * DEG), Math.cos(40 * DEG) * Math.cos(110 * DEG)];
  const sunColor = [1.0, 0.85, 0.65];
  const sunFlux = 18.0;
  const img = makeSyntheticHdri(1024, 512, [0.4, 0.6, 0.9], [
    { dir: sunDir, radiusDeg: 0.35, color: sunColor, flux: sunFlux },
  ]);
  const origSum = sphericalIntegral(img.width, img.height, img.data);

  const res = hdriMod.extractSunFromEquirect(img.width, img.height, img.data);
  assert.ok(res.sun, 'expected single compact above-horizon sun to be extracted');

  const dot = res.sun.dir[0] * sunDir[0] + res.sun.dir[1] * sunDir[1] + res.sun.dir[2] * sunDir[2];
  const angErrDeg = Math.acos(Math.max(-1, Math.min(1, dot))) / DEG;
  assert.ok(angErrDeg < 1.0, `extracted sun dir must match within 1 deg (got ${angErrDeg.toFixed(3)} deg)`);
  assert.ok(Math.abs(res.sun.intensity - sunFlux) / sunFlux < 0.05, `extracted intensity must match flux within 5% (got ${res.sun.intensity.toFixed(3)} vs ${sunFlux})`);
  for (let c = 0; c < 3; c++) {
    assert.ok(Math.abs(res.sun.color[c] - sunColor[c]) < 0.03, `extracted color[${c}] must match (got ${res.sun.color[c].toFixed(3)} vs ${sunColor[c]})`);
  }

  // Stripped HDRI must have peak removed AND conserve total energy (stripped + sun flux == original)
  let maxStripped = 0;
  for (let i = 0; i < res.data.length; i += 4) maxStripped = Math.max(maxStripped, res.data[i], res.data[i + 1], res.data[i + 2]);
  assert.ok(maxStripped < 2.0, `stripped HDRI must remove the bright solar spike (max=${maxStripped.toFixed(2)})`);
  const stripSum = sphericalIntegral(img.width, img.height, res.data);
  for (let c = 0; c < 3; c++) {
    const total = stripSum[c] + res.sun.color[c] * res.sun.intensity;
    const relErr = Math.abs(total - origSum[c]) / origSum[c];
    assert.ok(relErr < 0.01, `energy conservation channel ${c}: stripped + sun must equal original within 1% (got ${(relErr * 100).toFixed(3)}%)`);
  }

  // 2. Reject wide peak (~6 deg diameter softbox/cloud)
  const wide = makeSyntheticHdri(1024, 512, [0.4, 0.6, 0.9], [
    { dir: sunDir, radiusDeg: 3.0, color: [1, 1, 1], flux: 20.0 },
  ]);
  assert.equal(hdriMod.extractSunFromEquirect(wide.width, wide.height, wide.data).sun, null, 'wide 6-deg peak must be rejected');

  // 3. Reject two bright peaks above horizon
  const sunDir2 = [Math.cos(40 * DEG) * Math.sin(-60 * DEG), Math.sin(40 * DEG), Math.cos(40 * DEG) * Math.cos(-60 * DEG)];
  const twin = makeSyntheticHdri(1024, 512, [0.4, 0.6, 0.9], [
    { dir: sunDir, radiusDeg: 0.35, color: [1, 0.9, 0.8], flux: 15.0 },
    { dir: sunDir2, radiusDeg: 0.35, color: [1, 0.9, 0.8], flux: 14.0 },
  ]);
  assert.equal(hdriMod.extractSunFromEquirect(twin.width, twin.height, twin.data).sun, null, 'two bright peaks must be rejected');

  // 4. Reject peak below horizon
  const below = makeSyntheticHdri(512, 256, [0.4, 0.6, 0.9], [
    { dir: [0.5, -0.5, 0.7], radiusDeg: 0.35, color: [1, 0.9, 0.8], flux: 15.0 },
  ]);
  assert.equal(hdriMod.extractSunFromEquirect(below.width, below.height, below.data).sun, null, 'peak below horizon must be rejected');

  // 5. Reject flat overcast sky
  const flat = makeSyntheticHdri(256, 128, [0.8, 0.85, 0.9]);
  assert.equal(hdriMod.extractSunFromEquirect(flat.width, flat.height, flat.data).sun, null, 'flat sky must yield null sun');
});

test('6.4d (extractSun renderer & viewer wiring): sets sun only when author set none, respects hdriRotation, never overwrites author sun', async () => {
  const notes = [];
  const parsedOpts = readAsyncOption('setHDRI', { intensity: 1.2, rotation: 0.5, extractSun: true }, (m) => notes.push(m));
  assert.deepEqual(notes, [], `viewer setHDRI must accept extractSun without warnings: ${notes.join('; ')}`);
  assert.equal(parsedOpts.extractSun, true);

  const sunDir = [Math.cos(35 * DEG) * Math.sin(70 * DEG), Math.sin(35 * DEG), Math.cos(35 * DEG) * Math.cos(70 * DEG)];
  const img = makeSyntheticHdri(512, 256, [0.4, 0.6, 0.9], [
    { dir: sunDir, radiusDeg: 0.35, color: [1.0, 0.8, 0.5], flux: 12.0 },
  ]);

  // 1. WebGPU: author did NOT set a sun -> extractSun populates sun (rotated by -rotation, scaled by intensity)
  install();
  log.errors.length = 0;
  const r1 = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  try {
    await r1.init(canvas(64, 64), { width: 64, height: 64 });
    await r1.setScene(createScene('outdoor'));
    const rot = 0.6;
    const made = await r1.setHDRI(img, { intensity: 1.5, rotation: rot, extractSun: true });
    assert.ok(made?.extractedSun, 'WebGPU createHdriEnvironment must expose extractedSun');
    const c = Math.cos(rot), s = Math.sin(rot);
    const expDir = [sunDir[0] * c + sunDir[2] * s, sunDir[1], -sunDir[0] * s + sunDir[2] * c];
    const gotDir = r1._settings.environment.sunDir;
    const dot = expDir[0] * gotDir[0] + expDir[1] * gotDir[1] + expDir[2] * gotDir[2];
    assert.ok(Math.acos(Math.max(-1, Math.min(1, dot))) / DEG < 1.5, `rotated sunDir must match within 1.5 deg (got ${gotDir}, expected ${expDir})`);
    assert.ok(Math.abs(r1._settings.environment.sunIntensity - 18.0) / 18.0 < 0.08, `sunIntensity must equal flux * hdriIntensity (~18, got ${r1._settings.environment.sunIntensity})`);
    assert.ok(Math.abs(r1._settings.environment.sunColor[1] - 0.8) < 0.05, 'sunColor must match extracted sun colour');
    assert.ok(made.bgTex && made.bgTex !== made.envTex, 'keepBg + extractSun must keep separate unstripped backdrop texture');
    // Rotating/scaling HDRI while author has not set a sun must keep extracted sun in sync
    const rot2 = 1.25;
    r1.setEnvironment({ hdriRotation: rot2, hdriIntensity: 2.0 });
    const c2 = Math.cos(rot2), s2 = Math.sin(rot2);
    const expDir2 = [sunDir[0] * c2 + sunDir[2] * s2, sunDir[1], -sunDir[0] * s2 + sunDir[2] * c2];
    const gotDir2 = r1._settings.environment.sunDir;
    const dot2 = expDir2[0] * gotDir2[0] + expDir2[1] * gotDir2[1] + expDir2[2] * gotDir2[2];
    assert.ok(Math.acos(Math.max(-1, Math.min(1, dot2))) / DEG < 1.5, 'live hdriRotation update must rotate extracted sun');
    assert.ok(Math.abs(r1._settings.environment.sunIntensity - 24.0) / 24.0 < 0.08, 'live hdriIntensity update must scale extracted sun');
    // Once author explicitly sets a sun, subsequent hdriRotation must NOT touch the author's sun
    r1.setEnvironment({ sunElevation: 22, sunIntensity: 3.25 });
    r1.setEnvironment({ hdriRotation: 2.1, hdriIntensity: 0.5 });
    assert.ok(Math.abs(r1._settings.environment.sunElevation - 22) < 1e-4, 'author sun must lock against later hdriRotation updates');
    assert.equal(r1._settings.environment.sunIntensity, 3.25, 'author sunIntensity must lock against later hdriIntensity updates');
    assert.deepEqual(log.errors, []);
  } finally {
    r1.dispose();
  }

  // 2. WebGPU: author EXPLICITLY set a sun -> extractSun strips HDRI sun but NEVER replaces author sun
  install();
  const r2 = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  try {
    await r2.init(canvas(64, 64), { width: 64, height: 64 });
    await r2.setScene(createScene({ preset: 'outdoor', sunElevation: 12, sunAzimuth: 200, sunIntensity: 5.5, sunColor: [0.2, 0.4, 1.0] }));
    const made = await r2.setHDRI(img, { extractSun: true });
    assert.ok(made?.extractedSun, 'HDRI sun must still be extracted & stripped from reflections/IBL');
    assert.ok(Math.abs(r2._settings.environment.sunElevation - 12) < 1e-4, 'author sunElevation must NOT be replaced');
    const azMod = ((r2._settings.environment.sunAzimuth % 360) + 360) % 360;
    assert.ok(Math.abs(azMod - 200) < 1e-4, `author sunAzimuth must NOT be replaced (got ${r2._settings.environment.sunAzimuth})`);
    assert.equal(r2._settings.environment.sunIntensity, 5.5, 'author sunIntensity must NOT be replaced');
    assert.ok(Math.abs(r2._settings.environment.sunColor[2] - 1.0) < 1e-4, 'author sunColor must NOT be replaced');
  } finally {
    r2.dispose();
  }

  // 3. WebGL 2: extractSun strips SH spike and sets sun only when author set none
  const mock1 = makeFakeGlCanvas();
  const gl1 = new WebGl2FallbackRenderer(mock1.canvas, { shadows: false });
  await gl1.init(mock1.canvas);
  gl1.setScene(createScene('outdoor'));
  const glEnvRaw = await gl1.setHDRI(img, { extractSun: false });
  const dcRaw = glEnvRaw.sh[0];
  const glEnvExt = await gl1.setHDRI(img, { extractSun: true });
  assert.ok(glEnvExt?.extractedSun, 'WebGL 2 buildGlHdri must expose extractedSun');
  assert.ok(glEnvExt.sh[0] < dcRaw * 0.5, `WebGL 2 extracted SH DC must drop sharply after stripping sun (${glEnvExt.sh[0].toFixed(3)} vs ${dcRaw.toFixed(3)})`);
  assert.ok(Math.abs(gl1.environment.sunIntensity - 12.0) / 12.0 < 0.08, `WebGL 2 must set sunIntensity when author set none (got ${gl1.environment.sunIntensity})`);
  gl1.dispose();

  const mock2 = makeFakeGlCanvas();
  const gl2 = new WebGl2FallbackRenderer(mock2.canvas, { shadows: false });
  await gl2.init(mock2.canvas);
  gl2.setScene(createScene({ preset: 'outdoor', sunElevation: 15, sunIntensity: 7.25 }));
  await gl2.setHDRI(img, { extractSun: true });
  assert.ok(Math.abs(gl2.environment.sunElevation - 15) < 1e-4, 'WebGL 2 must NOT overwrite author sunElevation');
  assert.equal(gl2.environment.sunIntensity, 7.25, 'WebGL 2 must NOT overwrite author sunIntensity');
  gl2.dispose();
});

test('6.4e (F23): default reflection width stays capped at 512 in 1.x and types/gpu.d.ts documents the 512 cap honestly', async () => {
  install();
  const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, shadows: false });
  try {
    await r.init(canvas(64, 64), { width: 64, height: 64 });
    const big = makeSyntheticHdri(1024, 512, [0.5, 0.5, 0.5]);
    const made = await hdriMod.createHdriEnvironment(r.device, big);
    assert.equal(made.width, 512, 'default reflection width must stay capped at 512 in 1.x');
    assert.equal(made.height, 256);
    made.destroy();
  } finally {
    r.dispose();
  }

  const gpuDts = fs.readFileSync(path.resolve(process.cwd(), 'types/gpu.d.ts'), 'utf8');
  assert.doesNotMatch(gpuDts, /Left out, it follows the source\./, 'types/gpu.d.ts must fix misleading F23 HdriOptions.size comment');
  assert.match(gpuDts, /extractSun\?:\s*boolean/, 'types/gpu.d.ts must declare extractSun?: boolean on HdriOptions');
});

test('6.4f: Live Rust Naga 31.0.1 validates all HDRI WGSL compute shaders with 0 errors', async (t) => {
  const candidates = [
    path.resolve(process.cwd(), '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
    path.resolve(process.cwd(), '../../../gelatin-three-bridge/src/glsl-bridge-loader.mjs'),
  ];
  const loaderPath = candidates.find((p) => fs.existsSync(p));
  if (!loaderPath) { t.skip('Sibling gelatin-three-bridge Naga 31.0.1 WASM validator not present'); return; }
  const { validateWgsl } = await import(pathToFileURL(loaderPath).href);

  const shaders = [
    ['HDRI_BLIT_WGSL', hdriMod.HDRI_BLIT_WGSL],
    ['HDRI_MIP_WGSL', hdriMod.HDRI_MIP_WGSL],
    ['HDRI_GGX_PREFILTER_WGSL', hdriMod.HDRI_GGX_PREFILTER_WGSL],
    ['HDRI_IRRADIANCE_WGSL', hdriMod.HDRI_IRRADIANCE_WGSL],
    ['HDRI_EQUIRECT_TO_CUBE_WGSL', hdriMod.HDRI_EQUIRECT_TO_CUBE_WGSL],
    ['HDRI_CUBE_MIP_WGSL', hdriMod.HDRI_CUBE_MIP_WGSL],
    ['HDRI_CUBE_FIS_PMREM_WGSL', hdriMod.HDRI_CUBE_FIS_PMREM_WGSL],
    ['HDRI_CUBE_L2_SH_WGSL', hdriMod.HDRI_CUBE_L2_SH_WGSL],
    ['HDRI_SH_TO_IRR_WGSL', hdriMod.HDRI_SH_TO_IRR_WGSL],
  ];
  for (const [name, wgsl] of shaders) {
    const res = await validateWgsl(wgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 rejected ${name}: ${res.error ?? JSON.stringify(res)}`);
  }
});
