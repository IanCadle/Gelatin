// Phase 1 tests: WebGL 2 parity overhaul, Camera orthographic projection, Software renderer upgrades & BACKEND_SUPPORT.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createScene, defineMaterial, geom } from '../src/index.mjs';
import { createProceduralStudioHDRI } from '../src/gpu/hdri.mjs';
import { OrbitCameraController } from '../src/viewer/camera.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { projectEquirectSH } from '../src/viewer/gl-ibl.mjs';
import { BACKEND_SUPPORT, collectOmittedFeatures } from '../src/viewer/fallback.mjs';
import { clearSoftwareImageCache, MAX_SOFTWARE_IMAGES, renderSoftware, SoftwareRenderer } from '../src/viewer/software.mjs';

/** Rich mock WebGL 2 context supporting numeric GL enums, UBOs, WebGLSamplers, anisotropy, and call/state tracking. */
function makeRichGlCanvas(opts = {}) {
  const {
    width = 128, height = 96, ubo = true, samplers = true, instancing = true, aniso = true, failFloat16 = false,
  } = opts;
  const GL = {
    ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893, UNIFORM_BUFFER: 0x8a11,
    STATIC_DRAW: 0x88e4, DYNAMIC_DRAW: 0x88e8, FLOAT: 0x1406, UNSIGNED_SHORT: 0x1403, UNSIGNED_INT: 0x1405, UNSIGNED_BYTE: 0x1401, HALF_FLOAT: 0x140b,
    TRIANGLES: 4, LINES: 1, POINTS: 0,
    VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30, LINK_STATUS: 0x8b82, ACTIVE_UNIFORMS: 0x8b86,
    TEXTURE_2D: 0x0de1, TEXTURE0: 0x84c0,
    RGBA: 0x1908, RGBA8: 0x8058, SRGB8_ALPHA8: 0x8c43, RGBA16F: 0x881a, RGBA32F: 0x8814, RGBA32UI: 0x8d70, RGBA_INTEGER: 0x8d99, RGB8: 0x8051,
    DEPTH_COMPONENT: 0x1902, DEPTH_COMPONENT24: 0x81a6, DEPTH_ATTACHMENT: 0x8d00, COLOR_ATTACHMENT0: 0x8ce0,
    TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800, TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803, TEXTURE_COMPARE_MODE: 0x884c, TEXTURE_MAX_LEVEL: 0x813d,
    NEAREST: 0x2600, LINEAR: 0x2601, NEAREST_MIPMAP_NEAREST: 0x2700, LINEAR_MIPMAP_LINEAR: 0x2703,
    REPEAT: 0x2901, CLAMP_TO_EDGE: 0x812f, MIRRORED_REPEAT: 0x8370, COMPARE_REF_TO_TEXTURE: 0x884e,
    FRAMEBUFFER: 0x8d40, RENDERBUFFER: 0x8d41,
    CULL_FACE: 0x0b44, BACK: 0x0405, FRONT: 0x0404, CW: 0x0900, CCW: 0x0901,
    BLEND: 0x0be2, SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303,
    DEPTH_TEST: 0x0b71, LEQUAL: 0x0203, SCISSOR_TEST: 0x0c11,
    COLOR_BUFFER_BIT: 0x4000, DEPTH_BUFFER_BIT: 0x0100, COLOR: 0x1800, DEPTH: 0x1801,
  };
  const ANISO_EXT = { TEXTURE_MAX_ANISOTROPY_EXT: 0x84fe, MAX_TEXTURE_MAX_ANISOTROPY_EXT: 0x84ff };

  let nextId = 0, prog = null, vao = null, activeUnit = 0, fbo = null;
  let viewport = [0, 0, width, height], scissor = [0, 0, width, height], scissorOn = false;
  const boundBuf = new Map(), uboBindings = new Map(), unitTex = new Map(), unitSamp = new Map();
  const draws = [], clears = [], calls = [], counts = Object.create(null);
  const live = { Buffer: new Set(), Texture: new Set(), Sampler: new Set(), VertexArray: new Set(), Program: new Set(), Framebuffer: new Set(), Renderbuffer: new Set() };
  const programs = [];

  const inc = (k) => { counts[k] = (counts[k] ?? 0) + 1; };
  const snapTextures = () => Object.fromEntries([...unitTex.entries()]);
  const snapSamplers = () => Object.fromEntries([...unitSamp.entries()]);
  const snapUbos = () => Object.fromEntries([...uboBindings.entries()].map(([k, b]) => [k, b?.data ? new Float32Array(b.data.buffer, b.data.byteOffset, Math.floor(b.data.byteLength / 4)).slice() : null]));

  const gl = {
    ...GL,
    getExtension: (name) => (aniso && /anisotropic/i.test(name) ? ANISO_EXT : null),
    getParameter: (p) => (p === ANISO_EXT.MAX_TEXTURE_MAX_ANISOTROPY_EXT ? 16 : 0),
    isContextLost: () => false,
    createShader: (type) => ({ type, src: '' }),
    shaderSource: (s, src) => { s.src = src; },
    compileShader: () => {},
    deleteShader: () => {},
    getShaderInfoLog: () => '',
    createProgram: () => { const p = { id: ++nextId, src: '', values: {}, blocks: {} }; live.Program.add(p); programs.push(p); return p; },
    attachShader: (p, s) => { p.src += '\n' + s.src; },
    linkProgram: () => {},
    getProgramInfoLog: () => '',
    getProgramParameter: (p, what) => {
      if (what === GL.LINK_STATUS) return true;
      if (what === GL.ACTIVE_UNIFORMS) {
        const cleaned = p.src.replace(/layout\s*\(std140\)\s*uniform\s+\w+\s*\{[^}]*\};/g, '');
        p.names = [...cleaned.matchAll(/uniform\s+\w+\s+([^;]+);/g)].flatMap((m) => m[1].replace(/\[\d+\]/g, '').split(',').map((x) => x.trim()));
        return p.names.length;
      }
      return true;
    },
    getActiveUniform: (p, i) => ({ name: p.names[i] }),
    getUniformLocation: (p, name) => ({ p, name }),
    useProgram: (p) => { inc('useProgram'); prog = p; },
    deleteProgram: (p) => { live.Program.delete(p); },

    createBuffer: () => { const b = { id: ++nextId, data: null }; live.Buffer.add(b); return b; },
    deleteBuffer: (b) => { live.Buffer.delete(b); },
    bindBuffer: (t, b) => { inc('bindBuffer'); boundBuf.set(t, b); },
    bufferData: (t, data) => {
      const b = boundBuf.get(t);
      if (!b) return;
      b.data = typeof data === 'number' ? new Uint8Array(data) : new Uint8Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
    },
    bufferSubData: (t, off, data) => {
      const b = boundBuf.get(t);
      if (!b || !b.data) return;
      const src = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      b.data.set(src, off);
    },

    createVertexArray: () => { const v = { id: ++nextId, at: {}, off: {}, div: {} }; live.VertexArray.add(v); return v; },
    deleteVertexArray: (v) => { live.VertexArray.delete(v); },
    bindVertexArray: (v) => { inc('bindVertexArray'); vao = v; },
    enableVertexAttribArray: () => {},
    vertexAttribPointer: (loc, _sz, _t, _n, _s, off = 0) => { if (vao) { vao.at[loc] = boundBuf.get(GL.ARRAY_BUFFER); vao.off[loc] = off; } },
    vertexAttrib4f: () => {},

    createTexture: () => { const t = { id: ++nextId, mips: [], params: {} }; live.Texture.add(t); return t; },
    deleteTexture: (t) => { live.Texture.delete(t); },
    activeTexture: (u) => { inc('activeTexture'); activeUnit = u - GL.TEXTURE0; },
    bindTexture: (_t, tex) => { inc('bindTexture'); unitTex.set(activeUnit, tex); },
    texImage2D: (_t, level, internalFormat, w, h, _b, fmt, type, pixels) => {
      if (failFloat16 && internalFormat === GL.RGBA16F) throw new Error('RGBA16F unsupported');
      const tex = unitTex.get(activeUnit);
      if (tex) tex.mips[level] = { internalFormat, w, h, fmt, type, byteLength: pixels?.byteLength ?? 0 };
      calls.push(['texImage2D', activeUnit, level, internalFormat, w, h, type]);
    },
    texSubImage2D: () => {},
    texStorage2D: () => {},
    copyTexSubImage2D: () => {},
    generateMipmap: () => {},
    texParameteri: (_t, p, v) => { const tex = unitTex.get(activeUnit); if (tex) tex.params[p] = v; calls.push(['texParameteri', activeUnit, p, v]); },

    createFramebuffer: () => { const o = { id: ++nextId }; live.Framebuffer.add(o); return o; },
    deleteFramebuffer: (o) => { live.Framebuffer.delete(o); },
    bindFramebuffer: (_t, o) => { fbo = o; },
    framebufferTexture2D: () => {},
    framebufferRenderbuffer: () => {},
    createRenderbuffer: () => { const o = { id: ++nextId }; live.Renderbuffer.add(o); return o; },
    deleteRenderbuffer: (o) => { live.Renderbuffer.delete(o); },
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},

    enable: (cap) => { inc('enable'); if (cap === GL.SCISSOR_TEST) scissorOn = true; calls.push(['enable', cap]); },
    disable: (cap) => { inc('disable'); if (cap === GL.SCISSOR_TEST) scissorOn = false; calls.push(['disable', cap]); },
    cullFace: (f) => { inc('cullFace'); calls.push(['cullFace', f]); },
    frontFace: (f) => { inc('frontFace'); calls.push(['frontFace', f]); },
    depthMask: (m) => { inc('depthMask'); calls.push(['depthMask', m]); },
    depthFunc: (f) => { inc('depthFunc'); calls.push(['depthFunc', f]); },
    blendFunc: () => {},
    viewport: (x, y, w, h) => { viewport = [x, y, w, h]; calls.push(['viewport', x, y, w, h]); },
    scissor: (x, y, w, h) => { scissor = [x, y, w, h]; calls.push(['scissor', x, y, w, h]); },
    clear: (mask) => { clears.push({ fbo, mask, viewport: [...viewport], scissor: [...scissor], scissorOn }); },
    clearBufferuiv: () => {},
    clearBufferfv: () => {},
    readPixels: (_x, _y, _w, _h, _f, _t, out) => { out.fill(0); },

    uniform1i: (l, v) => { if (l) l.p.values[l.name] = v; },
    uniform1f: (l, v) => { if (l) l.p.values[l.name] = v; },
    uniform1ui: (l, v) => { if (l) l.p.values[l.name] = v; },
    uniform2f: (l, a, b) => { if (l) l.p.values[l.name] = [a, b]; },
    uniform3fv: (l, v) => { if (l) l.p.values[l.name] = Float32Array.from(v); },
    uniform4f: (l, a, b, c, d) => { if (l) l.p.values[l.name] = [a, b, c, d]; },
    uniform4fv: (l, v) => { if (l) l.p.values[l.name] = Float32Array.from(v); },
    uniformMatrix3fv: (l, _tr, v) => { if (l) l.p.values[l.name] = Float32Array.from(v); },
    uniformMatrix4fv: (l, _tr, v) => { if (l) l.p.values[l.name] = Float32Array.from(v); },

    drawArrays: (mode, first, count) => {
      draws.push({ kind: 'arrays', fbo, mode, first, count, prog, vao, values: { ...prog.values }, textures: snapTextures(), samplers: snapSamplers(), ubos: snapUbos(), viewport: [...viewport], scissor: [...scissor], scissorOn });
    },
    drawElements: (mode, count) => {
      draws.push({ kind: 'elements', fbo, mode, count, prog, vao, values: { ...prog.values }, textures: snapTextures(), samplers: snapSamplers(), ubos: snapUbos(), viewport: [...viewport], scissor: [...scissor], scissorOn });
    },
  };

  if (ubo) {
    gl.getUniformBlockIndex = (p, name) => (p.src.includes(`uniform ${name}{`) ? (name === 'FrameBlock' ? 0 : 1) : 0xffffffff);
    gl.uniformBlockBinding = (p, idx, binding) => { p.blocks[idx] = binding; };
    gl.bindBufferBase = (_t, idx, buf) => { uboBindings.set(idx, buf); };
  }
  if (samplers) {
    gl.createSampler = () => { const s = { id: ++nextId, params: {} }; live.Sampler.add(s); return s; };
    gl.deleteSampler = (s) => { live.Sampler.delete(s); };
    gl.samplerParameteri = (s, p, v) => { s.params[p] = v; };
    gl.samplerParameterf = (s, p, v) => { s.params[p] = v; };
    gl.bindSampler = (u, s) => { inc('bindSampler'); unitSamp.set(u, s); };
  }
  if (instancing) {
    gl.vertexAttribDivisor = (loc, div) => { if (vao) vao.div[loc] = div; };
    gl.drawElementsInstanced = (mode, count, _type, _off, instanceCount) => {
      const b = vao?.at?.[4]?.data;
      const batchData = b ? new Float32Array(b.buffer, b.byteOffset, Math.floor(b.byteLength / 4)).slice() : null;
      draws.push({ kind: 'instanced', fbo, mode, count, instanceCount, batchOff: vao?.off?.[4] ?? 0, batchData, prog, vao, values: { ...prog.values }, textures: snapTextures(), samplers: snapSamplers(), ubos: snapUbos(), viewport: [...viewport], scissor: [...scissor], scissorOn });
    };
  }

  const canvas = {
    width, height, listeners: {},
    addEventListener(name, fn) { this.listeners[name] = fn; },
    removeEventListener(name) { delete this.listeners[name]; },
    getContext: () => gl,
  };
  return { canvas, gl, GL, ANISO_EXT, draws, clears, calls, counts, live, programs, resetCounts: () => { for (const k of Object.keys(counts)) delete counts[k]; } };
}

const camAt = (eye = [0, 0, 5], target = [0, 0, 0], extra = {}) => new OrbitCameraController({ eye, target, fovDeg: 45, near: 0.1, far: 200, ...extra }).getCameraState(128 / 96);

test('webgl2: UBOs (FrameBlock + LightBlock) and WebGLSampler pool with anisotropy + clean disposal', async () => {
  const mock = makeRichGlCanvas({ ubo: true, samplers: true, aniso: true });
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const sc = createScene('studio');
  sc.add('box', geom.bevelBox(1, 1, 1), {
    color: [0.8, 0.3, 0.2],
    baseColorTexture: { rgba: new Uint8Array([255, 128, 64, 255]), width: 1, height: 1 },
    wrapS: 'mirror', wrapT: 'clamp',
  });
  sc.addLight({ type: 'point', pos: [1, 2, 3], color: [1, 0.8, 0.5], intensity: 4, range: 12 });
  r.setScene(sc);
  r.render(camAt(), 0.25);

  const solid = mock.draws.find((d) => d.kind === 'elements');
  assert.ok(solid, 'expected solid draw');
  assert.equal(solid.prog.blocks[0], 0, 'FrameBlock bound to binding 0');
  assert.equal(solid.prog.blocks[1], 1, 'LightBlock bound to binding 1');
  assert.ok(solid.ubos[0]?.length === 108, 'FrameBlock holds E[16] + H[10] + RTE (108 floats)');
  assert.equal(solid.ubos[1][0], 1, 'LightBlock header count === 1');
  assert.ok(Math.abs(solid.ubos[0][3] - 0.25) < 1e-6, 'FrameBlock E[0].w carries time');

  const samp = solid.samplers[0];
  assert.ok(samp, 'WebGLSampler bound on unit 0');
  assert.equal(samp.params[mock.GL.TEXTURE_WRAP_S], mock.GL.MIRRORED_REPEAT);
  assert.equal(samp.params[mock.GL.TEXTURE_WRAP_T], mock.GL.CLAMP_TO_EDGE);
  assert.equal(samp.params[mock.GL.TEXTURE_MIN_FILTER], mock.GL.LINEAR_MIPMAP_LINEAR);
  assert.equal(samp.params[mock.ANISO_EXT.TEXTURE_MAX_ANISOTROPY_EXT], 4, 'default anisotropy is 4 in 1.x');

  r.dispose();
  assert.equal(mock.live.Sampler.size, 0, 'all WebGLSamplers freed on dispose');
  assert.equal(mock.live.Buffer.size, 0, 'all buffers (including UBOs) freed on dispose');
  assert.equal(mock.live.Texture.size, 0, 'all textures freed on dispose');
  assert.equal(mock.live.VertexArray.size, 0, 'all VAOs freed on dispose');
});

test('webgl2: normal, ORM, AO, and emissive maps upload with proper sRGB/linear formats and bitmasks', async () => {
  const mock = makeRichGlCanvas({ ubo: true, samplers: true });
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const px = (r0, g0, b0, a0 = 255) => ({ rgba: new Uint8Array([r0, g0, b0, a0]), width: 1, height: 1 });
  const mesh = geom.bevelBox(1, 1, 1);
  mesh.uvs1 = new Float32Array(mesh.uvs.length).fill(0.5);
  const sc = createScene('studio');
  sc.add('hero', mesh, {
    color: [1, 1, 1], roughness: 0.8, metallic: 1, normalStrength: 1.5, aoStrength: 0.75,
    emissive: [1, 0.5, 0], emissiveIntensity: 3,
    baseColorTexture: px(200, 100, 50),
    normalTexture: { ...px(128, 128, 255), texCoord: 1 },
    metallicRoughnessTexture: px(0, 128, 255),
    occlusionTexture: { ...px(180, 180, 180), texCoord: 1 },
    emissiveTexture: px(255, 255, 255),
  });
  r.setScene(sc);
  r.render(camAt(), 0);

  const d = mock.draws.find((x) => x.kind === 'elements');
  assert.ok(d, 'solid draw recorded');
  assert.match(d.prog.src, /frame\(G,dFdx\(wp\),dFdy\(wp\),dFdx\(u\),dFdy\(u\)\)/, 'FS_PLAIN calls cotangent frame()');
  // Units: bt=0, uNormMap=4, uOrmMap=5, uAoMap=6, uEmisMap=7
  assert.equal(d.textures[0].mips[0].internalFormat, mock.GL.SRGB8_ALPHA8, 'baseColorTexture uses sRGB');
  assert.equal(d.textures[4].mips[0].internalFormat, mock.GL.RGBA8, 'normalTexture uses linear RGBA8');
  assert.equal(d.textures[5].mips[0].internalFormat, mock.GL.RGBA8, 'metallicRoughnessTexture uses linear RGBA8');
  assert.equal(d.textures[6].mips[0].internalFormat, mock.GL.RGBA8, 'occlusionTexture uses linear RGBA8');
  assert.equal(d.textures[7].mips[0].internalFormat, mock.GL.SRGB8_ALPHA8, 'emissiveTexture uses sRGB');
  // Material packing checks: M[9].z=tm (1|2|4|8|16 = 31), M[9].w=um (1|4 = 5), M[5].y=normalStrength, M[3].w=aoStrength, M[2].rgb=emissive*intensity
  const M = d.values.M;
  assert.equal(M[38], 31, 'all 4 extra texture bits + hasEmisMap bit set');
  assert.equal(M[39], 5, 'normalTexture (bit 0) and occlusionTexture (bit 2) use UV1');
  assert.equal(M[21], 1.5, 'normalStrength forwarded');
  assert.equal(M[15], 0.75, 'aoStrength forwarded');
  assert.deepEqual([...M.slice(8, 11)], [3, 1.5, 0], 'emissive * emissiveIntensity preserved on WebGL 2');

  // Updating normalTexture replaces and frees the old GPU texture cleanly.
  const oldNormId = d.textures[4].id;
  r.updateMaterial('hero', { normalTexture: px(140, 128, 255) });
  mock.draws.length = 0;
  r.render(camAt(), 0);
  const d2 = mock.draws.find((x) => x.kind === 'elements');
  assert.notEqual(d2.textures[4].id, oldNormId, 'new normalTexture uploaded');
  r.dispose();
  assert.equal(mock.live.Texture.size, 0);
});

test('webgl2: forward lights support point, spot, and directional up to 64 active lights + live edits', async () => {
  const mock = makeRichGlCanvas({ ubo: true });
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const sc = createScene('studio');
  sc.add('ball', geom.sphere(0.6), { color: [0.9, 0.9, 0.9] });
  sc.addLight({ type: 'point', pos: [2, 3, 4], color: [1, 0, 0], intensity: 5, range: 15, radius: 0.4 });
  sc.addLight({ type: 'spot', pos: [0, 5, 0], dir: [0, -1, 0], color: [0, 1, 0], intensity: 8, range: 20, innerCone: 0.2, outerCone: 0.5 });
  sc.addLight({ type: 'directional', dir: [0, -1, 0], color: [0, 0, 1], intensity: 2 });
  for (let i = 0; i < 67; i++) sc.addLight({ type: 'point', pos: [i * 0.1, 1, 0], intensity: 1 });
  r.setScene(sc);
  r.render(camAt(), 0);

  const lb = mock.draws.find((d) => d.kind === 'elements').ubos[1];
  assert.equal(lb[0], 64, 'clamped to 64 active forward lights');
  // Light 0: point
  assert.deepEqual([...lb.slice(4, 8)], [2, 3, 4, 15]);
  assert.deepEqual([...lb.slice(8, 12)], [1, 0, 0, 5]);
  assert.equal(lb[19], 1, 'point light active flag === 1');
  // Light 1: spot
  assert.ok(Math.abs(lb[4 + 16 + 11] - Math.cos(0.5)) < 1e-5, 'spot outerCone cos');
  assert.ok(Math.abs(lb[4 + 16 + 12] - Math.cos(0.2)) < 1e-5, 'spot innerCone cos');
  assert.equal(lb[4 + 16 + 15], 1, 'spot light active flag === 1');
  // Light 2: directional
  assert.equal(lb[4 + 32 + 15], 2, 'directional light type flag === 2');
  assert.equal(lb[4 + 32 + 7], 2, 'directional light intensity');

  // Live updateLight propagates immediately
  assert.equal(r.updateLight(0, { intensity: 12, pos: [-1, 4, 2] }), true);
  mock.draws.length = 0;
  r.render(camAt(), 0);
  const lb2 = mock.draws.find((d) => d.kind === 'elements').ubos[1];
  assert.equal(lb2[4], -1);
  assert.equal(lb2[11], 12);
  r.dispose();
});

test('webgl2: lazy HDRI + L2 SH IBL accuracy, RGBA16F upload, RGBE8 fallback, and setHDRI(null)', async () => {
  // 1. Validate L2 SH projection math analytically.
  const w = 32, h = 16;
  const white = new Float32Array(w * h * 4);
  for (let i = 0; i < w * h; i++) { white[i * 4] = 1; white[i * 4 + 1] = 1; white[i * 4 + 2] = 1; white[i * 4 + 3] = 1; }
  const shWhite = projectEquirectSH(w, h, white);
  assert.ok(Math.abs(shWhite[0] - 1) < 1e-3 && Math.abs(shWhite[1] - 1) < 1e-3 && Math.abs(shWhite[2] - 1) < 1e-3, `constant white SH[0] = ${shWhite.slice(0, 3)}`);
  for (let k = 1; k < 9; k++) assert.ok(Math.abs(shWhite[k * 4]) < 1e-3, `higher band ${k} ~ 0 for constant env`);

  const upper = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = y < h / 2 ? 1 : 0, o = (y * w + x) * 4;
    upper[o] = v; upper[o + 1] = v; upper[o + 2] = v; upper[o + 3] = 1;
  }
  const shUpper = projectEquirectSH(w, h, upper);
  assert.ok(Math.abs(shUpper[0] - 0.5) < 0.02, `upper hemi SH[0] ~ 0.5, got ${shUpper[0]}`);
  assert.ok(Math.abs(shUpper[4] - 0.5) < 0.03, `upper hemi SH[1] ~ 0.5, got ${shUpper[4]}`);

  // 2. RGBA16F HDRI path on WebGL 2
  const mock = makeRichGlCanvas({ ubo: true });
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const sc = createScene('studio');
  sc.add('ball', geom.sphere(0.6), { color: [1, 1, 1], metallic: 1, roughness: 0.2 });
  r.setScene(sc);
  const hdri = createProceduralStudioHDRI(32, 16);
  const env = await r.setHDRI(hdri, { intensity: 1.5, rotation: 0.4, background: false, size: 64, mipCount: 4 });
  assert.ok(env?.isActive && !env.isRgbe && env.mipCount === 4);
  await r.whenHdriReady();
  r.render(camAt(), 0);

  const solid = mock.draws.find((d) => d.kind === 'elements');
  const fb = solid.ubos[0];
  assert.equal(fb[64], 1.5, 'H[0].x = hdriIntensity');
  assert.ok(Math.abs(fb[65] - 0.4) < 1e-5, 'H[0].y = hdriRotation');
  assert.equal(fb[66], 3, 'H[0].z = maxMip (positive for RGBA16F)');
  assert.equal(fb[67], 1, 'H[0].w = 1 when hdriBackground is false');
  assert.ok(fb[68] > 0.01, 'L2 SH band 0 populated in H[1]');
  assert.equal(solid.textures[8].mips[0].internalFormat, mock.GL.RGBA16F);
  assert.equal(solid.textures[8].mips.length, 4, '4 prefiltered mips uploaded');

  // Clearing HDRI destroys texture and resets H[0].w to 0
  const texCountBefore = mock.live.Texture.size;
  await r.setHDRI(null);
  assert.equal(mock.live.Texture.size, texCountBefore - 1, 'setHDRI(null) frees HDRI texture');
  mock.draws.length = 0;
  r.render(camAt(), 0);
  assert.equal(mock.draws.find((d) => d.kind === 'elements').ubos[0][67], 0, 'H[0].w reset to 0');

  // 3. RGBE8 fallback when RGBA16F fails
  const mockRgbe = makeRichGlCanvas({ ubo: true, failFloat16: true });
  const r2 = new WebGl2FallbackRenderer(mockRgbe.canvas, { shadows: false });
  await r2.init(mockRgbe.canvas);
  r2.setScene(sc);
  r2.setEnvironment({ hdri });
  const env2 = await r2.whenHdriReady();
  assert.ok(env2?.isActive && env2.isRgbe, 'graceful RGBE8 fallback when RGBA16F throws');
  r2.render(camAt(), 0);
  const d2 = mockRgbe.draws.find((d) => d.kind === 'elements');
  assert.ok(d2.ubos[0][66] < 0, 'H[0].z negative signals RGBE8 decode in shader');
  assert.equal(d2.textures[8].mips[0].internalFormat, mockRgbe.GL.RGBA8);
  assert.equal(d2.textures[8].params[mockRgbe.GL.TEXTURE_MIN_FILTER], mockRgbe.GL.NEAREST_MIPMAP_NEAREST);
  r.dispose(); r2.dispose();
  assert.equal(mock.live.Texture.size, 0);
  assert.equal(mockRgbe.live.Texture.size, 0);
});

test('webgl2: auto-instancing batches identical opaque items, isolates incompatible items, and falls back cleanly', async () => {
  const mock = makeRichGlCanvas({ instancing: true });
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const sc = createScene('studio'), mesh = geom.bevelBox(0.3, 0.3, 0.3);
  const shared = sc.addMaterial({ id: 'shared', color: [0.8, 0.2, 0.2] });
  for (let i = 0; i < 5; i++) sc.add(`b${i}`, mesh, shared, { pos: [(i - 2) * 0.6, 0, 0] });
  sc.add('mirrored', mesh, shared, { pos: [0, 0.8, 0], scale: [-1, 1, 1] });
  sc.add('noShadow', mesh, shared, { pos: [0, -0.8, 0] });
  sc.objects.at(-1).receiveShadow = false;
  sc.add('fieldMat', mesh, defineMaterial((f) => ({ color: f.mix([1, 0, 0], [0, 0, 1], f.uv.x) })), { pos: [0, 0, 0.8] });
  r.setScene(sc);
  r.render(camAt([0, 0, 6]), 0);

  const inst = mock.draws.filter((d) => d.kind === 'instanced');
  const elem = mock.draws.filter((d) => d.kind === 'elements');
  assert.equal(inst.length, 1, '5 identical opaque boxes collapse into 1 drawElementsInstanced');
  assert.equal(inst[0].instanceCount, 5);
  for (let c = 4; c <= 7; c++) assert.equal(inst[0].vao.div[c], 1, `mat4 attribute col ${c} divisor === 1`);
  assert.equal(elem.length, 3, 'mirrored, receiveShadow:false, and field material stay separate');

  // pickId AOV disables auto-instancing so each object draws with its own pickId
  r.setAOVMode('pickId');
  mock.draws.length = 0;
  r.render(camAt([0, 0, 6]), 0);
  assert.equal(mock.draws.filter((d) => d.kind === 'instanced').length, 0);
  assert.equal(mock.draws.filter((d) => d.kind === 'elements').length, 8);
  r.dispose();

  // Fallback when drawElementsInstanced is absent
  const noInst = makeRichGlCanvas({ instancing: false });
  const r2 = new WebGl2FallbackRenderer(noInst.canvas, { shadows: false });
  await r2.init(noInst.canvas);
  const sc2 = createScene('studio');
  const m2 = sc2.addMaterial({ id: 'm', color: [1, 1, 1] });
  for (let i = 0; i < 4; i++) sc2.add(`c${i}`, mesh, m2, { pos: [(i - 1.5) * 0.6, 0, 0] });
  r2.setScene(sc2);
  r2.render(camAt([0, 0, 6]), 0);
  assert.equal(noInst.draws.filter((d) => d.kind === 'elements').length, 4);
  r2.dispose();
});

test('webgl2: CPU frustum culling skips off-screen spheres and reports non-enumerable culledInstances', async () => {
  const mock = makeRichGlCanvas();
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const sc = createScene('studio'), mesh = geom.sphere(0.4);
  // 3 visible in front of camera at [0,0,5] looking at [0,0,0]
  sc.add('v0', mesh, { color: [1, 0, 0] }, { pos: [0, 0, 0] });
  sc.add('v1', mesh, { color: [0, 1, 0] }, { pos: [-1, 0, 0] });
  sc.add('v2', mesh, { color: [0, 0, 1] }, { pos: [1, 0, 0] });
  // 4 outside frustum: behind, far left, far right, beyond far=200
  sc.add('behind', mesh, { color: [1, 1, 0] }, { pos: [0, 0, 20] });
  sc.add('left', mesh, { color: [1, 0, 1] }, { pos: [-80, 0, 0] });
  sc.add('right', mesh, { color: [0, 1, 1] }, { pos: [80, 0, 0] });
  sc.add('tooFar', mesh, { color: [0.5, 0.5, 0.5] }, { pos: [0, 0, -500] });
  r.setScene(sc);
  r.render(camAt([0, 0, 5], [0, 0, 0], { far: 200 }), 0);

  assert.equal(mock.draws.filter((d) => d.kind === 'elements').length, 3, 'only 3 visible spheres drawn');
  const tel = r.getTelemetry();
  assert.equal(tel.culledInstances, 4);
  assert.equal(Object.keys(tel).includes('culledInstances'), false, 'culledInstances stays non-enumerable for types/viewer.d.ts');
  r.dispose();
});

test('webgl2: GL state cache eliminates redundant program, cull, depth, and texture binds across draws', async () => {
  const mock = makeRichGlCanvas({ samplers: true });
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const sc = createScene('studio'), mesh = geom.sphere(0.3);
  for (let i = 0; i < 10; i++) sc.add(`o${i}`, mesh, { color: [i / 10, 0.5, 0.5] }, { pos: [(i - 4.5) * 0.4, 0, 0] });
  r.setScene(sc);
  // Frame 1: cold cache sets cullFace/frontFace once across all 10 opaque objects
  mock.resetCounts();
  mock.draws.length = 0;
  r.render(camAt([0, 0, 8]), 0);
  assert.equal(mock.counts.cullFace, 1, 'frame 1 sets cullFace once for all 10 opaque objects');
  assert.equal(mock.counts.frontFace, 1, 'frame 1 sets frontFace once for all 10 opaque objects');

  // Frame 2: persistent cross-frame GL state cache eliminates redundant cullFace/frontFace calls completely
  mock.resetCounts();
  mock.draws.length = 0;
  r.render(camAt([0, 0, 8]), 0);

  assert.equal(mock.draws.filter((d) => d.kind === 'elements').length, 10);
  assert.equal(mock.counts.useProgram, 2, 'only 2 useProgram calls (1 plain + 1 sky) for 10 objects');
  assert.equal(mock.counts.cullFace ?? 0, 0, 'persistent state cache skips redundant cullFace on frame 2');
  assert.equal(mock.counts.frontFace ?? 0, 0, 'persistent state cache skips redundant frontFace on frame 2');
  assert.equal(mock.counts.bindVertexArray, 2, 'shared mesh VAO bound once (+ null for sky; end-of-frame null deduplicated)');
  r.dispose();
});

test('webgl2: multi-view opts.viewport + opts.clear scissor conversion and orthographic camera', async () => {
  const mock = makeRichGlCanvas({ width: 200, height: 100 });
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const sc = createScene('studio');
  sc.add('cube', geom.bevelBox(1, 1, 1), { color: [0.4, 0.7, 0.9] });
  r.setScene(sc);

  const orthoCam = new OrbitCameraController({ eye: [0, 0, 10], target: [0, 0, 0], ortho: true, orthoHeight: 6, near: 0.1, far: 100 }).getCameraState(80 / 40);
  r.render(orthoCam, 0, { viewport: [0, 0, 100, 100], clear: true });
  r.render(orthoCam, 0, { viewport: [100, 10, 80, 40], clear: false });

  assert.equal(mock.clears.length, 2);
  assert.deepEqual(mock.clears[0].viewport, [0, 0, 100, 100]);
  assert.equal(mock.clears[0].scissorOn, true);
  assert.equal(mock.clears[0].mask, mock.GL.COLOR_BUFFER_BIT | mock.GL.DEPTH_BUFFER_BIT, 'clear:true clears color+depth');

  // Top-left (100, 10, 80, 40) in 200x100 -> WebGL bottom-left y = 100 - 10 - 40 = 50
  assert.deepEqual(mock.clears[1].viewport, [100, 50, 80, 40]);
  assert.deepEqual(mock.clears[1].scissor, [100, 50, 80, 40]);
  assert.equal(mock.clears[1].scissorOn, true);
  assert.equal(mock.clears[1].mask, mock.GL.DEPTH_BUFFER_BIT, 'clear:false preserves color, clears only depth');

  const d = mock.draws.find((x) => x.kind === 'elements');
  assert.equal(d.ubos[0][59], 1, 'E[14].w === 1 signals orthographic viewDir & sky');
  assert.equal(d.values.VP[15], 1, 'orthographic viewProjGL uploaded');
  r.dispose();
});

test('webgl2: Float64 RTE camera-relative transforms stay exact at 10,000 km coordinates', async () => {
  const mock = makeRichGlCanvas({ ubo: true });
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const FAR = 1e7;
  const sc = createScene('studio');
  sc.add('station', geom.sphere(0.5), { color: [0.9, 0.9, 0.9] }, { pos: [FAR + 0.125, 0, FAR] });
  sc.addLight({ type: 'point', pos: [FAR + 1.5, 2, FAR - 0.5], color: [1, 1, 1], intensity: 10, range: 50 });
  r.setScene(sc);

  const farCam = camAt([FAR, 0, FAR + 5], [FAR, 0, FAR]);
  const originCam = camAt([0, 0, 5], [0, 0, 0]);
  r.render(farCam, 0);

  const d = mock.draws.find((x) => x.kind === 'elements');
  assert.ok(d, 'far station inside frustum and drawn');
  assert.deepEqual([...d.ubos[0].slice(0, 3)], [0, 0, 0], 'camera eye is [0,0,0] in RTE frame');
  assert.ok(Math.abs(d.values.W[12] - 0.125) < 1e-6, `RTE W[12] exact 0.125, got ${d.values.W[12]}`);
  assert.ok(Math.abs(d.values.W[14] - (-5)) < 1e-6, `RTE W[14] exact -5, got ${d.values.W[14]}`);
  // Light pos shifted by RTE origin [FAR, 0, FAR + 5] -> [1.5, 2, -5.5]
  assert.ok(Math.abs(d.ubos[1][4] - 1.5) < 1e-5 && Math.abs(d.ubos[1][5] - 2) < 1e-5 && Math.abs(d.ubos[1][6] - (-5.5)) < 1e-5, 'light pos RTE-shifted');

  // Compare projected clip-space point of station center with an origin-centered camera (< 0.01 px on 1080p)
  const proj = (vp, x, y, z) => {
    const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
    const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
    return cx / cw;
  };
  const ndcFar = proj(d.values.VP, d.values.W[12], d.values.W[13], d.values.W[14]);
  const ndcOrigin = proj(originCam.viewProjGL, 0.125, 0, 0);
  assert.ok(Math.abs(ndcFar - ndcOrigin) < 1e-5, `NDC jitter ${(Math.abs(ndcFar - ndcOrigin) * 960).toFixed(4)} px`);
  r.dispose();
});

test('webgl2: FS_GLASS uses loop-free O(1) AgX inverse (<0.0015 error) and capabilities() reflects Phase 1 parity', async () => {
  const mock = makeRichGlCanvas();
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const sc = createScene('studio');
  sc.add('pane', geom.sphere(0.5), { layer: 'glass', color: [0.9, 0.95, 1], transmission: 1, ior: 1.5, thickness: 0.2 });
  r.setScene(sc);
  r.render(camAt(), 0);

  const glassProg = mock.programs.find((p) => p.src.includes('vec3 undo(vec3 c)'));
  assert.ok(glassProg, 'FS_GLASS compiled');
  const undoBody = glassProg.src.match(/vec3 undo\(vec3 c\)\{[^}]+\}/)[0];
  assert.doesNotMatch(undoBody, /\bfor\s*\(/, 'AgX undo() has zero loops');

  // Verify the O(1) rational + 1-step Newton inverse against exact AgX polynomial across [0, 1]
  const agxP = (v) => { const v2 = v * v, v4 = v2 * v2; return 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232; };
  const agxDp = (v) => { const v2 = v * v, v4 = v2 * v2; return 93 * v4 * v - 200.7 * v4 + 127.84 * v2 * v - 20.604 * v2 + 0.8596 * v + 0.1191; };
  let maxErr = 0;
  for (let i = 0; i <= 1000; i++) {
    const vTrue = i / 1000;
    const y = Math.min(1, Math.max(0, agxP(vTrue)));
    const s = Math.sqrt(y);
    let v = Math.min(1, Math.max(0, (-0.04537 + s * (1.79432 + s * (-2.64641 + s * 1.25252))) / (1 + s * (-0.51816 - 0.1177 * s))));
    v = Math.min(1, Math.max(0, v - (agxP(v) - y) / Math.max(agxDp(v), 0.08)));
    maxErr = Math.max(maxErr, Math.abs(agxP(v) - y));
  }
  assert.ok(maxErr < 0.0015, `O(1) AgX inverse max output error ${maxErr.toFixed(6)}`);

  const caps = r.capabilities();
  assert.equal(caps.backend, 'webgl2');
  assert.equal(caps.instancing, true);
  assert.equal(caps.autoInstancing, true);
  assert.equal(caps.normalMap, true);
  assert.equal(caps.lights, true);
  assert.equal(caps.maxLights, 64);
  assert.equal(caps.hdri, true);
  assert.equal(caps.views, true);
  assert.equal(caps.ortho, true);
  for (const slot of ['baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture']) {
    assert.ok(caps.pbrTextureSlots.includes(slot), `pbrTextureSlots includes ${slot}`);
  }
  r.dispose();
});

test('camera: orthographic mode pose, zoom, pan, reset, exact projGL/projReversedZ, and non-enumerable CameraState.ortho', () => {
  const warns = [];
  const cam = new OrbitCameraController({ eye: [0, 0, 10], target: [0, 0, 0], ortho: true, orthoHeight: 8, near: 1, far: 101 }, { onWarn: (m) => warns.push(m) });
  assert.equal(warns.length, 0, 'constructor accepts ortho + orthoHeight without warnings');

  const st = cam.getCameraState(2); // aspect = 2 -> halfH = 4, halfW = 8
  assert.equal(st.ortho, true);
  assert.equal(st.orthoHeight, 8);
  assert.equal(Object.keys(st).includes('ortho'), false, 'ortho is non-enumerable on CameraState');
  assert.equal(Object.keys(st).includes('orthoHeight'), false, 'orthoHeight is non-enumerable on CameraState');
  assert.equal(st.projGL[15], 1, 'projGL is orthographic');
  assert.equal(st.projReversedZ[15], 1, 'projReversedZ is orthographic');

  // Verify exact clip mapping for view-space corners: near z = -1, far z = -101, x = ±8, y = ±4
  const mul = (m, x, y, z) => [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14], m[3] * x + m[7] * y + m[11] * z + m[15]];
  assert.deepEqual(mul(st.projGL, 8, 4, -1).map((v) => Number(v.toFixed(5))), [1, 1, -1, 1]);
  assert.deepEqual(mul(st.projGL, -8, -4, -101).map((v) => Number(v.toFixed(5))), [-1, -1, 1, 1]);
  assert.deepEqual(mul(st.projReversedZ, 8, 4, -1).map((v) => Number(v.toFixed(5))), [1, 1, 1, 1], 'reversed-Z near -> 1');
  assert.deepEqual(mul(st.projReversedZ, -8, -4, -101).map((v) => Number(v.toFixed(5))), [-1, -1, 0, 1], 'reversed-Z far -> 0');

  // Zoom scales orthoHeight; reset restores saved home orthoHeight & ortho flag
  cam.saveHome();
  cam.zoom(1.5);
  assert.ok(cam.orthoHeight > 8 && Math.abs(cam.orthoHeight - 12) < 1e-6, 'zoom out increases orthoHeight');
  cam.setPose({ ortho: false, orthoHeight: 20 });
  assert.equal(warns.length, 0, 'setPose accepts ortho + orthoHeight without warnings');
  assert.equal(cam.ortho, false);
  cam.reset({ immediate: true });
  assert.equal(cam.ortho, true);
  assert.equal(cam.orthoHeight, 8);
});

test('software: bounded LRU image cache (64 entries), orthographic rendering, multi-scatter GGX, and collectOmittedFeatures', async () => {
  // 1. Bounded LRU image cache + clearSoftwareImageCache()
  clearSoftwareImageCache();
  const realOffscreen = globalThis.OffscreenCanvas;
  let drawCalls = 0;
  globalThis.OffscreenCanvas = class {
    getContext() {
      return {
        drawImage() { drawCalls++; },
        getImageData: () => ({ data: new Uint8ClampedArray(16).fill(200) }),
      };
    }
  };
  try {
    const bitmaps = Array.from({ length: MAX_SOFTWARE_IMAGES + 4 }, (_, i) => ({ width: 2, height: 2, id: i }));
    const makeCard = (bmp) => {
      const sc = createScene('studio');
      sc.add('card', geom.plane(2, 2), { baseColorTexture: { bitmap: bmp } });
      return sc;
    };
    const cam = { eye: [0, 3, 0.001], target: [0, 0, 0] };
    // Insert 0..63 (fills cache to capacity = 64)
    for (let i = 0; i < MAX_SOFTWARE_IMAGES; i++) renderSoftware(makeCard(bitmaps[i]), cam, { width: 8, height: 8, aov: 'albedo' });
    assert.equal(drawCalls, MAX_SOFTWARE_IMAGES);
    // Touch bitmap 0 -> becomes MRU, so bitmap 1 becomes LRU
    renderSoftware(makeCard(bitmaps[0]), cam, { width: 8, height: 8, aov: 'albedo' });
    assert.equal(drawCalls, MAX_SOFTWARE_IMAGES, 'bitmap 0 served from LRU cache');
    // Insert 64 -> evicts bitmap 1 (LRU), keeping bitmap 0
    renderSoftware(makeCard(bitmaps[MAX_SOFTWARE_IMAGES]), cam, { width: 8, height: 8, aov: 'albedo' });
    assert.equal(drawCalls, MAX_SOFTWARE_IMAGES + 1);
    renderSoftware(makeCard(bitmaps[0]), cam, { width: 8, height: 8, aov: 'albedo' });
    assert.equal(drawCalls, MAX_SOFTWARE_IMAGES + 1, 'bitmap 0 still cached after touch');
    renderSoftware(makeCard(bitmaps[1]), cam, { width: 8, height: 8, aov: 'albedo' });
    assert.equal(drawCalls, MAX_SOFTWARE_IMAGES + 2, 'bitmap 1 was evicted as LRU');
    clearSoftwareImageCache();
    renderSoftware(makeCard(bitmaps[0]), cam, { width: 8, height: 8, aov: 'albedo' });
    assert.equal(drawCalls, MAX_SOFTWARE_IMAGES + 3, 'clearSoftwareImageCache() clears all entries');
  } finally {
    globalThis.OffscreenCanvas = realOffscreen;
    clearSoftwareImageCache();
  }

  // 2. Orthographic projection in software renderer: identical spheres at z=0 and z=-10 have equal pixel width
  const scOrtho = createScene('studio'), sph = geom.sphere(0.6, 20, 14);
  scOrtho.add('nearBall', sph, { color: [1, 0, 0] }, { pos: [-1.1, 0, 0] });
  scOrtho.add('farBall', sph, { color: [0, 1, 0] }, { pos: [1.1, 0, -10] });
  const spanX = (pic, pid) => {
    let lo = pic.width, hi = -1;
    for (let y = 0; y < pic.height; y++) for (let x = 0; x < pic.width; x++) {
      if (pic.pickIds[y * pic.width + x] === pid) { if (x < lo) lo = x; if (x > hi) hi = x; }
    }
    return hi - lo + 1;
  };
  const orthoCam = new OrbitCameraController({ eye: [0, 0, 6], target: [0, 0, 0], ortho: true, orthoHeight: 4, near: 0.1, far: 100 });
  const picOrtho = renderSoftware(scOrtho, orthoCam, { width: 120, height: 80, aov: 'albedo' });
  const wNearO = spanX(picOrtho, scOrtho.objects[0].pickId), wFarO = spanX(picOrtho, scOrtho.objects[1].pickId);
  assert.ok(wNearO > 15 && Math.abs(wNearO - wFarO) <= 1, `ortho equal pixel widths: near=${wNearO}, far=${wFarO}`);
  const perspCam = new OrbitCameraController({ eye: [0, 0, 6], target: [0, 0, 0], fovDeg: 45, near: 0.1, far: 100 });
  const picPersp = renderSoftware(scOrtho, perspCam, { width: 120, height: 80, aov: 'albedo' });
  assert.ok(spanX(picPersp, scOrtho.objects[0].pickId) > spanX(picPersp, scOrtho.objects[1].pickId) * 2, 'perspective foreshortens far ball');

  // 3. Multi-scatter GGX energy conservation keeps rough metal luminous & chromatic
  const scMetal = createScene('studio');
  scMetal.add('roughGold', geom.sphere(0.8, 24, 18), { color: [1, 0.85, 0.45], metallic: 1, roughness: 0.9 });
  const picMetal = renderSoftware(scMetal, { eye: [0, 0, 3], target: [0, 0, 0] }, { width: 64, height: 64 });
  const pid = scMetal.objects[0].pickId;
  let rSum = 0, nPx = 0;
  for (let i = 0; i < picMetal.pickIds.length; i++) if (picMetal.pickIds[i] === pid) { rSum += picMetal.rgba[i * 4]; nPx++; }
  assert.ok(rSum / nPx > 75, `multi-scatter rough gold stays bright (avg R = ${(rSum / nPx).toFixed(1)})`);

  // 4. BACKEND_SUPPORT & collectOmittedFeatures()
  assert.equal(BACKEND_SUPPORT.normalTexture[0], true);
  assert.equal(BACKEND_SUPPORT.metallicRoughnessTexture[0], true);
  assert.equal(BACKEND_SUPPORT.occlusionTexture[0], true);
  assert.equal(BACKEND_SUPPORT.emissiveTexture[0], true);
  assert.equal(BACKEND_SUPPORT.hdri[0], true);
  assert.equal(BACKEND_SUPPORT.lights[0], true);
  assert.equal(BACKEND_SUPPORT.views[0], true);
  assert.deepEqual(BACKEND_SUPPORT.ortho.slice(0, 2), [true, true]);

  const richScene = createScene({ preset: 'studio', bloomStrength: 0.5 });
  richScene.add('m', geom.sphere(0.5), {
    normalTexture: { rgba: new Uint8Array(4), width: 1, height: 1 },
    metallicRoughnessTexture: { rgba: new Uint8Array(4), width: 1, height: 1 },
    occlusionTexture: { rgba: new Uint8Array(4), width: 1, height: 1 },
    emissiveTexture: { rgba: new Uint8Array(4), width: 1, height: 1 },
    triplanar: true,
  });
  richScene.addLight({ type: 'point', pos: [0, 2, 0] });
  const extraOpts = { hdri: 'env.hdr', taa: true, views: [{}, {}], ortho: true };

  assert.deepEqual(collectOmittedFeatures('webgpu', richScene, extraOpts), []);
  assert.deepEqual(collectOmittedFeatures('webgl2', richScene, extraOpts), ['bloomStrength', 'taa', 'triplanar']);
  const swOmitted = collectOmittedFeatures('software', richScene, extraOpts);
  for (const k of ['bloomStrength', 'emissiveTexture', 'hdri', 'lights', 'metallicRoughnessTexture', 'normalTexture', 'occlusionTexture', 'taa', 'triplanar', 'views']) {
    assert.ok(swOmitted.includes(k), `software omits ${k}`);
  }
  assert.equal(swOmitted.includes('ortho'), false, 'software supports ortho');
  assert.deepEqual(swOmitted, [...swOmitted].sort(), 'collectOmittedFeatures returns sorted deterministic list');

  const sw = new SoftwareRenderer();
  await sw.init();
  assert.equal(sw.capabilities().ortho, true);
  sw.dispose();
});

test('webgl2 + viewer RTX/C-03 regressions: Y-up normal frame, Float64 pos64 RTE, sync advance(), and no onTick during mount', async () => {
  // 1. WebGL 2 cotangent frame uses Y-up GL signs: T = +(q*ux.x + p*uy.x), B = -(q*ux.y + p*uy.y)
  const mock = makeRichGlCanvas({ ubo: true });
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const fragSrc = [...mock.live.Program].map((p) => p.src).find((s) => s.includes('mat3 frame('));
  assert.ok(fragSrc, 'plain fragment shader compiled');
  assert.ok(fragSrc.includes('T=q*ux.x+p*uy.x,B=-(q*ux.y+p*uy.y)'), 'WebGL 2 frame() uses Y-up cotangent TBN signs');

  // 2. Float64 RTE uses item.rec.pos64 even after live updateTransform at 1e5 m
  const sc = createScene('studio');
  sc.add('farBox', geom.bevelBox(1, 1, 1), { color: '#e22' }, { pos: [1e5, 0, 0] });
  r.setScene(sc);
  r.updateTransform('farBox', { pos: [1e5 + 0.004, 0, 0] });
  const cam = new OrbitCameraController({ eye: [1e5, 0, 5], target: [1e5, 0, 0], fovDeg: 45 });
  mock.draws.length = 0;
  r.render(cam.getCameraState(16 / 9), 0);
  const wMat = mock.draws.find((d) => d.kind === 'elements').values.W;
  assert.ok(Math.abs(wMat[12] - 0.004) < 1e-6, `Float64 RTE kept 0.004 m delta at 1e5 m (got ${wMat[12]})`);
  r.dispose();

  // 3. Viewer advance() draws SYNCHRONOUSLY before awaiting GPU, and IntersectionObserver cannot trigger onTick while mounting
  const { mountViewer } = await import('../src/viewer/index.mjs');
  let ioCb = null;
  const origIO = globalThis.IntersectionObserver;
  const origRAF = globalThis.requestAnimationFrame;
  const origCAF = globalThis.cancelAnimationFrame;
  const origDoc = globalThis.document;
  const rafQ = [];
  globalThis.IntersectionObserver = class { constructor(cb) { ioCb = cb; } observe() {} disconnect() {} };
  globalThis.requestAnimationFrame = (fn) => { rafQ.push(fn); return rafQ.length; };
  globalThis.cancelAnimationFrame = () => {};
  const glMock = makeRichGlCanvas({ ubo: true });
  Object.assign(glMock.canvas, { style: {}, setAttribute() {}, getAttribute: () => null, remove() {}, addEventListener() {}, removeEventListener() {} });
  const host = {
    clientWidth: 320, clientHeight: 180, style: {},
    getBoundingClientRect: () => ({ width: 320, height: 180 }),
    appendChild() {}, querySelector: () => null,
  };
  globalThis.document = {
    hidden: false,
    createElement: () => glMock.canvas,
    addEventListener() {}, removeEventListener() {},
  };
  let ticksDuringMount = 0;
  let mounted = false;
  try {
    const mountProm = mountViewer(host, async () => {
      // Simulate IntersectionObserver firing while mountViewer is still awaiting initial scene load!
      ioCb?.([{ isIntersecting: true }]);
      while (rafQ.length) rafQ.shift()(16);
      return null;
    }, {
      preferredBackend: 'webgl2', strictBackend: true, continuous: true, autoFrame: false,
      onTick() { if (!mounted) ticksDuringMount++; },
    });
    const viewer = await mountProm;
    mounted = true;
    assert.equal(ticksDuringMount, 0, 'onTick must NEVER fire during mountViewer initial scene load');

    // Calling setScene(syncScene) registers objects synchronously before awaiting!
    const syncScene = createScene('studio');
    syncScene.add('island/moored_skiff', geom.sphere(0.5), { color: '#fff' });
    const setProm = viewer.setScene(syncScene, { autoFrame: false });
    assert.equal(viewer.updateTransform('island/moored_skiff', { pos: [1, 2, 3] }), true, 'sync setScene populates records immediately');
    await setProm;

    // Calling advance(..., { waitGpu: false }) draws SYNCHRONOUSLY before returning Promise!
    const drawsBefore = glMock.draws.length;
    const advProm = viewer.advance(1 / 60, { waitGpu: false });
    assert.ok(glMock.draws.length > drawsBefore, 'viewer.advance() must invoke draw() synchronously before first await');
    await advProm;
    viewer.dispose();
  } finally {
    globalThis.IntersectionObserver = origIO;
    globalThis.requestAnimationFrame = origRAF;
    globalThis.cancelAnimationFrame = origCAF;
    globalThis.document = origDoc;
  }
});

test('webgl2: local spot and 6-face point shadow maps render into uLocSm and populate LC/LLM cleanly', async () => {
  const mock = makeRichGlCanvas({ ubo: true });
  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: true, shadowSize: 256 });
  await r.init(mock.canvas);
  const sc = createScene({ preset: 'coastal', sunIntensity: 0, ambientIntensity: 0.15, shadowStrength: 1 });
  sc.add('floor', geom.bevelBox(10, 0.2, 10), { color: '#fff' }, { pos: [0, -0.1, 0] });
  sc.add('box', geom.bevelBox(1, 0.2, 1), { color: '#e22' }, { pos: [0, 2, 0] });
  sc.lights = [{ type: 'spot', pos: [0, 5, 0], dir: [0, -1, 0], outerCone: 0.7, innerCone: 0.56, intensity: 400, range: 50, castShadow: true }];
  r.setScene(sc);
  mock.draws.length = 0;
  r.render(camAt([0, 9, 9]), 0);
  const spotMain = mock.draws.find((d) => d.kind === 'elements' && d.fbo === null);
  assert.ok(spotMain, 'spot shadow main draw recorded');
  assert.equal(spotMain.ubos[1][1], 1, 'LC.y = 1 (1-based shadow light index 0)');
  assert.equal(spotMain.ubos[1][2], 1, 'LC.z = 1 (spot shadow mode)');
  assert.ok(spotMain.textures[9], 'uLocSm bound on texture unit 9');

  // Switch to point light with 6-face 3x2 tile atlas shadow pass
  r.setLights([{ type: 'point', pos: [0, 5, 0], intensity: 300, range: 50, castShadow: true }]);
  mock.draws.length = 0;
  r.render(camAt([0, 9, 9]), 0);
  const ptMain = mock.draws.find((d) => d.kind === 'elements' && d.fbo === null);
  assert.ok(ptMain, 'point shadow main draw recorded');
  assert.equal(ptMain.ubos[1][2], 2, 'LC.z = 2 (6-face point shadow atlas mode)');
  const ptShadowDraws = mock.draws.filter((d) => d.fbo !== null);
  assert.ok(ptShadowDraws.length >= 7, `sun + 6 point faces rendered (got ${ptShadowDraws.length} shadow draws)`);
  r.dispose();
  assert.equal(mock.live.Texture.size, 0, 'all shadow/dummy textures freed on dispose');
});

test('Wave 12 P0/P1/P2: WebGL 2 _copyBg activeTexture fix, GLSL const array split, sheen/iridescence/per-slot UV/aniso/thickness & vertex TANGENT', async () => {
  const mock = makeRichGlCanvas({ ubo: true, samplers: true });
  const copyCaptures = [];
  let curUnit = 0;
  const boundByUnit = new Map();
  const origAct = mock.gl.activeTexture.bind(mock.gl);
  const origBind = mock.gl.bindTexture.bind(mock.gl);
  mock.gl.activeTexture = (u) => { curUnit = u - mock.GL.TEXTURE0; return origAct(u); };
  mock.gl.bindTexture = (t, tex) => { boundByUnit.set(curUnit, tex); return origBind(t, tex); };
  mock.gl.copyTexSubImage2D = () => { copyCaptures.push({ unit: curUnit, tex: boundByUnit.get(curUnit) }); };

  const r = new WebGl2FallbackRenderer(mock.canvas, { shadows: false });
  await r.init(mock.canvas);
  const px = (r0, g0, b0, a0 = 255) => ({ rgba: new Uint8Array([r0, g0, b0, a0]), width: 1, height: 1 });
  const mesh = geom.bevelBox(1, 1, 1);
  const nv = mesh.positions.length / 3;
  mesh.tangents = new Float32Array(nv * 4);
  for (let i = 0; i < nv; i++) { mesh.tangents[i * 4] = 1; mesh.tangents[i * 4 + 3] = -1; }

  const sc = createScene('studio');
  sc.add('chair', mesh, {
    color: [0.8, 0.4, 0.2],
    baseColorTexture: { ...px(220, 120, 80), uvScale: [7, 7] },
    normalTexture: { ...px(128, 128, 255), uvScale: [2, 2] },
    occlusionTexture: { ...px(200, 200, 200), uvScale: [1, 1] },
    anisotropy: 0.75,
    anisotropyTexture: px(255, 128, 200),
    sheenColor: [0.9, 0.5, 0.3],
    sheenRoughness: 0.65,
    iridescence: 0.85,
    iridescenceIor: 1.4,
    iridescenceThicknessRange: [120, 480],
  });
  sc.add('lens', geom.sphere(0.4), {
    layer: 'glass', color: [0.95, 0.98, 1], transmission: 1, ior: 1.5, thickness: 0.25,
    thicknessTexture: px(0, 200, 0), iridescence: 0.9, iridescenceIor: 1.35, iridescenceThicknessRange: [150, 500],
  }, { pos: [1.5, 0, 0], scale: [4, 4, 4] });
  r.setScene(sc);

  // Render 3 frames so opaque draw (which binds unit 0) precedes _copyBg on frames 2 & 3!
  r.render(camAt([0, 0, 6]), 0);
  r.render(camAt([0, 0, 6]), 0.1);
  r.render(camAt([0, 0, 6]), 0.2);

  assert.equal(copyCaptures.length, 3, 'copyTexSubImage2D ran once per frame for glass background copy');
  for (let i = 0; i < copyCaptures.length; i++) {
    assert.equal(copyCaptures[i].unit, 3, `frame ${i + 1}: _copyBg MUST activate unit 3 (UNITS.bg), got ${copyCaptures[i].unit}`);
    assert.equal(copyCaptures[i].tex, r._s.bg.tex, `frame ${i + 1}: _copyBg MUST bind bg.tex on unit 3`);
  }

  // GLSL ES 3.00: no multi-array comma declaration `const vec3 wa[6]=...,wb[6]=...;`
  for (const p of mock.programs) {
    assert.doesNotMatch(p.src, /const\s+vec3\s+wa\[6\]=[^;]+,\s*wb\[6\]=/, 'wa[6] and wb[6] must be separate const declarations for Naga GLSL');
  }

  const plainDraw = mock.draws.find((d) => d.kind === 'elements' && d.prog.src.includes('dCh('));
  const glassDraw = mock.draws.find((d) => d.kind === 'elements' && d.prog.src.includes('vec3 undo('));
  assert.ok(plainDraw, 'opaque draw compiled with Charlie sheen / Belcour-Barla iridescence / per-slot UV');
  assert.ok(glassDraw, 'glass draw compiled with iridescence / world-scaled thickness');
  assert.ok(plainDraw.prog.src.includes('evalIrid(') && plainDraw.prog.src.includes('muvS(') && plainDraw.prog.src.includes('uAnisoMap'));
  assert.ok(glassDraw.prog.src.includes('evalIrid(') && glassDraw.prog.src.includes('wSc') && glassDraw.prog.src.includes('uThickMap'));
  assert.equal(plainDraw.values.M.length, 92, 'WebGL 2 material uniform M has 23 vec4s (92 floats)');
  assert.deepEqual([...plainDraw.values.M.slice(44, 48)].map((v) => Number(v.toFixed(4))), [0.9, 0.5, 0.3, 0.65], 'M[11] carries sheenColor + sheenRoughness');
  assert.deepEqual([...plainDraw.values.M.slice(48, 52)].map((v) => Number(v.toFixed(4))), [0.85, 1.4, 120, 480], 'M[12] carries iridescence + ior + range');
  assert.deepEqual([...plainDraw.values.M.slice(34, 36)], [7, 7], 'baseColor UV scale [7,7]');
  assert.deepEqual([...plainDraw.values.M.slice(54, 56)], [2, 2], 'normal UV scale [2,2]');
  assert.deepEqual([...plainDraw.values.M.slice(70, 72)], [1, 1], 'occlusion UV scale [1,1]');
  assert.ok(plainDraw.textures[10] && plainDraw.textures[10] !== r._s.blank, 'uAnisoMap bound on texture unit 10');
  assert.ok(glassDraw.textures[11] && glassDraw.textures[11] !== r._s.blank, 'uThickMap bound on texture unit 11');
  assert.ok(plainDraw.vao.at[10], 'explicit vertex TANGENT buffer bound at attribute location 10');
  r.dispose();
  assert.equal(mock.live.Texture.size, 0);
});

test('Wave 12 P0/P1: mountViewer onDeviceLostPermanent whitelist, WebGPU->WebGL2 camera re-attach, split-pane clamp & silent AbortSignal', async () => {
  const { mountViewer } = await import('../src/viewer/index.mjs');
  const origDoc = globalThis.document;
  const origRAF = globalThis.requestAnimationFrame;
  const origCAF = globalThis.cancelAnimationFrame;
  const origWarn = console.warn;
  const warns = [];
  console.warn = (...a) => { warns.push(a.join(' ')); };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};

  const makeMockCanvas = (w = 320, h = 180) => {
    const m = makeRichGlCanvas({ width: w, height: h, ubo: true });
    const swap = { kind: 'texture', id: -1, format: 'bgra8unorm', createView: () => ({ kind: 'view' }) };
    const ev = Object.create(null);
    Object.assign(m.canvas, {
      style: {},
      setAttribute() {},
      getAttribute: () => null,
      remove() {},
      replaceWith(next) { this._replacedBy = next; },
      addEventListener(name, fn) { (ev[name] ??= []).push(fn); },
      removeEventListener(name, fn) { if (ev[name]) ev[name] = ev[name].filter((f) => f !== fn); },
      getContext: (k) => (k === 'webgpu' ? { configure() {}, unconfigure() {}, getCurrentTexture: () => swap } : m.gl),
      _ev: ev,
      _mock: m,
    });
    return m;
  };
  const host = {
    clientWidth: 320, clientHeight: 180, style: {},
    getBoundingClientRect: () => ({ width: 320, height: 180 }),
    appendChild() {}, querySelector: () => null,
  };
  const createdCanvases = [];
  globalThis.document = {
    hidden: false,
    createElement: () => { const m = makeMockCanvas(); createdCanvases.push(m); return m.canvas; },
    addEventListener() {}, removeEventListener() {},
  };

  try {
    // 1. Pre-aborted AbortSignal rejects with AbortError and emits ZERO console.warn noise
    const ac = new AbortController();
    ac.abort();
    await assert.rejects(
      () => mountViewer(host, createScene('studio'), { preferredBackend: 'webgl2', strictBackend: true, signal: ac.signal }),
      (e) => e?.name === 'AbortError',
    );
    assert.equal(warns.length, 0, `AbortSignal cancellation must not spam console.warn (got ${warns})`);

    // 2. onDeviceLostPermanent is whitelisted (zero unknown-option warning) + split-pane setViews() clamps to canvas bounds
    const notes = [];
    const viewer = await mountViewer(host, createScene('studio'), {
      preferredBackend: 'webgl2', strictBackend: true, autoFrame: false,
      onWarning: (msg) => notes.push(msg),
      onDeviceLostPermanent() {},
    });
    assert.ok(!notes.some((m) => m.includes('onDeviceLostPermanent')), `onDeviceLostPermanent must be whitelisted (notes: ${notes})`);
    const activeMock = createdCanvases.at(-1);
    activeMock.calls.length = 0;
    assert.equal(viewer.setViews([
      { camera: { eye: [0, 0, 5], target: [0, 0, 0] }, rect: [0, 0, 0.5, 1] },
      { camera: { eye: [0, 5, 0.1], target: [0, 0, 0] }, rect: [0.6, 0.5, 0.8, 0.8] },
      { camera: { eye: [5, 0, 0], target: [0, 0, 0] }, rect: [0.999, 0.999, 0.01, 0.01] },
    ]), true, 'setViews accepts valid [0..1] rects including overlapping x+w>1 edges');
    await viewer.advance(1 / 60, { waitGpu: false });
    const vpCalls = activeMock.calls.filter((c) => c[0] === 'viewport');
    const scCalls = activeMock.calls.filter((c) => c[0] === 'scissor');
    assert.ok(vpCalls.length >= 3 && scCalls.length >= 3, 'split-pane rendered all 3 views');
    for (const [, x, y, w, h] of [...vpCalls, ...scCalls]) {
      assert.ok(x >= 0 && y >= 0 && w >= 1 && h >= 1 && x + w <= 320 && y + h <= 180, `clamped rect [${x},${y},${w},${h}] inside 320x180`);
    }
    viewer.dispose();

    // 3. WebGPU -> WebGL 2 permanent device-loss fallback fires onDeviceLostPermanent AND re-attaches OrbitCameraController to new canvas
    const { install: installFakeGpu, devices } = await import('./helpers/fake-gpu.mjs');
    installFakeGpu();
    let permErr = null;
    const wgpuViewer = await mountViewer(host, createScene('studio'), {
      preferredBackend: 'webgpu', strictBackend: false, autoFrame: false,
      onDeviceLostPermanent(err) { permErr = err; },
    });
    assert.equal(wgpuViewer.backend, 'webgpu');
    const origCanvas = wgpuViewer.canvas;
    assert.ok((origCanvas._ev.pointerdown?.length ?? 0) > 0, 'camera initially attached to WebGPU canvas');
    // Trigger permanent loss callback directly on the renderer to verify fallback + camera re-attach without waiting 2.3s backoff
    await wgpuViewer.renderer.opts.onDeviceLostPermanent(new Error('GPU gone'));
    assert.ok(permErr instanceof Error && permErr.message === 'GPU gone', 'user onDeviceLostPermanent callback invoked');
    assert.equal(wgpuViewer.backend, 'webgl2', 'viewer switched automatically to webgl2');
    assert.notEqual(wgpuViewer.canvas, origCanvas, 'canvas replaced with fresh WebGL 2 canvas');
    assert.equal(origCanvas._ev.pointerdown?.length ?? 0, 0, 'camera detached from discarded WebGPU canvas');
    assert.ok((wgpuViewer.canvas._ev.pointerdown?.length ?? 0) > 0, 'OrbitCameraController re-attached to replacement WebGL 2 canvas');
    wgpuViewer.dispose();
  } finally {
    console.warn = origWarn;
    globalThis.document = origDoc;
    globalThis.requestAnimationFrame = origRAF;
    globalThis.cancelAnimationFrame = origCAF;
  }
});
