import test from 'node:test';
import assert from 'node:assert/strict';
import { install, canvas, log } from './helpers/fake-gpu.mjs';
import { createScene, geom } from '../src/index.mjs';
import { WebGpuCinemaRenderer } from '../src/gpu/index.mjs';
import { WebGl2FallbackRenderer } from '../src/viewer/webgl2.mjs';
import { prepareMountConfig } from '../src/viewer/viewer-io.mjs';
import { createGelatinReact } from '../src/react/index.mjs';

function boundTexSampler(calls) {
  const draw = calls.find((c) => c.kind === 'drawIndexed' && c.pipeline?.d?.vertex?.entryPoint?.startsWith('vs_pbr') && c.groups[0]);
  assert.ok(draw, 'expected at least one main PBR drawIndexed call');
  const entry = draw.groups[0].entries.find((e) => e.binding === 5);
  assert.ok(entry?.resource, 'expected texSampler bound at @group(0) @binding(5)');
  return entry.resource;
}

function makeFakeGl(hwMaxAniso = 16, hasExt = true) {
  const samplerParams = new Map();
  let nextId = 1;
  const ext = hasExt
    ? { MAX_TEXTURE_MAX_ANISOTROPY_EXT: 0x84ff, TEXTURE_MAX_ANISOTROPY_EXT: 0x84fe }
    : null;
  const gl = {
    TEXTURE_2D: 0x0de1, TEXTURE_2D_ARRAY: 0x8c1a, TEXTURE_3D: 0x806f, TEXTURE_CUBE_MAP: 0x8513,
    TEXTURE0: 0x84c0, RGBA8: 0x8058, RGBA: 0x1908, UNSIGNED_BYTE: 0x1401,
    DEPTH_COMPONENT24: 0x81a6, DEPTH_COMPONENT: 0x1902, UNSIGNED_INT: 0x1405,
    DEPTH_ATTACHMENT: 0x8d00, FRAMEBUFFER: 0x8d40, NONE: 0,
    TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803,
    TEXTURE_COMPARE_MODE: 0x884c, TEXTURE_COMPARE_FUNC: 0x884d,
    COMPARE_REF_TO_TEXTURE: 0x884e, LEQUAL: 0x0203,
    LINEAR: 0x2601, LINEAR_MIPMAP_LINEAR: 0x2703, NEAREST: 0x2600,
    REPEAT: 0x2901, CLAMP_TO_EDGE: 0x812f, MIRRORED_REPEAT: 0x8370,
    UNIFORM_BUFFER: 0x8a11, DYNAMIC_DRAW: 0x88e8, STATIC_DRAW: 0x88e4,
    VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30, LINK_STATUS: 0x8b82, COMPILE_STATUS: 0x8b81, ACTIVE_UNIFORMS: 0x8b86,
    MAX_TEXTURE_IMAGE_UNITS: 0x8872,
    getParameter(p) {
      if (p === gl.MAX_TEXTURE_IMAGE_UNITS) return 16;
      if (ext && p === ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT) return hwMaxAniso;
      return 0;
    },
    getExtension(name) {
      if (hasExt && name === 'EXT_texture_filter_anisotropic') return ext;
      return null;
    },
    createTexture() { return { id: nextId++ }; },
    deleteTexture() {},
    activeTexture() {},
    bindTexture() {},
    texImage2D() {},
    texParameteri() {},
    createFramebuffer() { return { id: nextId++ }; },
    deleteFramebuffer() {},
    bindFramebuffer() {},
    framebufferTexture2D() {},
    drawBuffers() {},
    readBuffer() {},
    createBuffer() { return { id: nextId++ }; },
    deleteBuffer() {},
    bindBuffer() {},
    bufferData() {},
    bindBufferBase() {},
    createSampler() { const s = { id: nextId++ }; samplerParams.set(s, new Map()); return s; },
    deleteSampler(s) { samplerParams.delete(s); },
    bindSampler() {},
    samplerParameteri(s, p, v) { samplerParams.get(s)?.set(p, v); },
    samplerParameterf(s, p, v) { samplerParams.get(s)?.set(p, v); },
    createProgram() { return { id: nextId++ }; },
    deleteProgram() {},
    createShader() { return { id: nextId++ }; },
    deleteShader() {},
    shaderSource() {},
    compileShader() {},
    attachShader() {},
    linkProgram() {},
    getProgramParameter(_p, pname) { return pname === gl.ACTIVE_UNIFORMS ? 0 : true; },
    getActiveUniform() { return null; },
    getUniformLocation() { return null; },
    getUniformBlockIndex() { return -1; },
    uniformBlockBinding() {},
    drawElementsInstanced() {},
    vertexAttribDivisor() {},
    vertexAttrib4f() {},
    viewport() {},
    isContextLost() { return false; },
    _samplerParams: samplerParams,
    _ext: ext,
  };
  const glProxy = new Proxy(gl, { get: (t, k) => (k in t ? t[k] : () => 0) });
  const cv = {
    width: 320,
    height: 180,
    getContext(kind) { return kind === 'webgl2' ? glProxy : null; },
    addEventListener() {},
    removeEventListener() {},
  };
  return { cv, gl: glProxy };
}

test('WebGPU anisotropy defaults to 4, accepts 4/8/16, warns & clamps invalid values, and updates live via setAnisotropy()', async () => {
  const origWarn = console.warn;
  const warnings = [];
  console.warn = (...a) => warnings.push(a.join(' '));
  try {
    // 1. Default stays 4 in 1.x
    install();
    const rDefault = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
    await rDefault.init(canvas(320, 180));
    const scene = createScene({ preset: 'studio' });
    scene.add('box', geom.bevelBox(1, 1, 1, 0.05, 1), { color: '#cccccc' });
    await rDefault.setScene(scene);
    await rDefault.whenReady();

    assert.equal(rDefault.getAnisotropy(), 4, 'default WebGPU anisotropy must stay 4 in 1.x');
    log.calls.length = 0;
    log.errors.length = 0;
    rDefault.render({ pos: [0, 1, 4], target: [0, 0, 0], up: [0, 1, 0] }, 0, { force: true });
    assert.equal(log.errors.length, 0);
    assert.equal(boundTexSampler(log.calls).d?.maxAnisotropy, 4, 'default bound texSampler must use maxAnisotropy: 4');
    assert.equal(warnings.length, 0, `unexpected warnings on default: ${warnings.join('; ')}`);

    // Live runtime setAnisotropy(16) recreates sampler and rebinds mainScene cleanly
    assert.equal(rDefault.setAnisotropy(16), 16);
    assert.equal(rDefault.getAnisotropy(), 16);
    log.calls.length = 0;
    log.errors.length = 0;
    rDefault.render({ pos: [0, 1, 4], target: [0, 0, 0], up: [0, 1, 0] }, 0.016, { force: true });
    assert.equal(log.errors.length, 0);
    assert.equal(boundTexSampler(log.calls).d?.maxAnisotropy, 16, 'setAnisotropy(16) must rebind texSampler with maxAnisotropy: 16');
    rDefault.dispose();

    // 2. Startup option 8 and 16
    for (const level of [4, 8, 16]) {
      install();
      const r = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, anisotropy: level });
      await r.init(canvas(320, 180));
      await r.setScene(scene);
      await r.whenReady();
      assert.equal(r.getAnisotropy(), level);
      log.calls.length = 0;
      log.errors.length = 0;
      r.render({ pos: [0, 1, 4], target: [0, 0, 0], up: [0, 1, 0] }, 0, { force: true });
      assert.equal(log.errors.length, 0);
      assert.equal(boundTexSampler(log.calls).d?.maxAnisotropy, level, `startup anisotropy:${level} must flow into texSampler`);
      r.dispose();
    }

    // 3. HDR water scene without oceanIfft: setAnisotropy(16) updates _oceanFallback.anisoSmp and _bg.water binding 2
    install();
    const rWater = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false });
    await rWater.init(canvas(320, 180));
    const waterScene = createScene({ preset: 'outdoor' });
    waterScene.add('sea', geom.plane(10, 10, 2, 2), { layer: 'water', color: '#1b4f66' });
    await rWater.setScene(waterScene);
    await rWater.whenReady();
    log.errors.length = 0;
    rWater.render({ pos: [0, 3, 6], target: [0, 0, 0], up: [0, 1, 0] }, 0, { force: true });
    assert.ok(rWater._oceanFallback, 'HDR water scene without oceanIfft must allocate _oceanFallback');
    assert.equal(rWater._oceanFallback.anisoSmp?.d?.maxAnisotropy, 4, 'default _oceanFallback.anisoSmp must be 4');
    assert.equal(rWater._bg.water?.entries?.find((e) => e.binding === 2)?.resource?.d?.maxAnisotropy, 4);

    assert.equal(rWater.setAnisotropy(16), 16);
    rWater.render({ pos: [0, 3, 6], target: [0, 0, 0], up: [0, 1, 0] }, 0.016, { force: true });
    assert.equal(log.errors.length, 0);
    assert.equal(rWater._oceanFallback.anisoSmp?.d?.maxAnisotropy, 16, 'setAnisotropy(16) must update _oceanFallback.anisoSmp to 16');
    assert.equal(rWater._bg.water?.entries?.find((e) => e.binding === 2)?.resource?.d?.maxAnisotropy, 16, 'setAnisotropy(16) must rebind _bg.water binding 2 sampler to 16');
    rWater.dispose();

    // 4. Invalid value warns once and clamps cleanly to allowed tier (4 | 8 | 16)
    warnings.length = 0;
    install();
    const rBad = new WebGpuCinemaRenderer({ msaa: 1, ssao: false, ssgi: false, anisotropy: 32 });
    await rBad.init(canvas(320, 180));
    assert.equal(rBad.getAnisotropy(), 16, 'anisotropy: 32 must clamp to 16');
    assert.ok(warnings.some((w) => /anisotropy/i.test(w) && /4,\s*8,\s*or\s*16/i.test(w)), `expected anisotropy warning, got: ${warnings.join('; ')}`);
    rBad.dispose();
  } finally {
    console.warn = origWarn;
  }
});

test('WebGL 2 anisotropy defaults to 4, accepts 4/8/16, clamps to MAX_TEXTURE_MAX_ANISOTROPY_EXT, and updates live via setAnisotropy()', async () => {
  const origWarn = console.warn;
  const warnings = [];
  console.warn = (...a) => warnings.push(a.join(' '));
  try {
    // 1. Default stays 4 even on hardware supporting 16x
    {
      const { cv, gl } = makeFakeGl(16, true);
      const r = new WebGl2FallbackRenderer(cv, {});
      await r.init(cv);
      assert.equal(r.getAnisotropy(), 4, 'default WebGL 2 anisotropy must stay 4 in 1.x');
      const smp = r._samp(0, 0, true);
      assert.equal(gl._samplerParams.get(smp).get(gl._ext.TEXTURE_MAX_ANISOTROPY_EXT), 4);
      // Runtime upgrade to 16x updates existing mipmapped sampler in place
      assert.equal(r.setAnisotropy(16), 16);
      assert.equal(gl._samplerParams.get(smp).get(gl._ext.TEXTURE_MAX_ANISOTROPY_EXT), 16);
      r.dispose();
    }

    // 2. Startup anisotropy: 16 clamped to hardware MAX_TEXTURE_MAX_ANISOTROPY_EXT = 8
    {
      const { cv, gl } = makeFakeGl(8, true);
      const r = new WebGl2FallbackRenderer(cv, { anisotropy: 16 });
      await r.init(cv);
      assert.equal(r.getAnisotropy(), 16);
      const smp = r._samp(0, 0, true);
      assert.equal(gl._samplerParams.get(smp).get(gl._ext.TEXTURE_MAX_ANISOTROPY_EXT), 8, 'WebGL 2 must clamp anisotropy to hardware max');
      r.dispose();
    }

    // 3. Startup anisotropy: 8 on hardware supporting 16x gets 8x
    {
      const { cv, gl } = makeFakeGl(16, true);
      const r = new WebGl2FallbackRenderer(cv, { anisotropy: 8 });
      await r.init(cv);
      const smp = r._samp(0, 0, true);
      assert.equal(gl._samplerParams.get(smp).get(gl._ext.TEXTURE_MAX_ANISOTROPY_EXT), 8);
      r.dispose();
    }

    // 4. Missing EXT_texture_filter_anisotropic warns cleanly when author explicitly requests anisotropy > 4
    {
      warnings.length = 0;
      const { cv, gl } = makeFakeGl(1, false);
      const r = new WebGl2FallbackRenderer(cv, { anisotropy: 16 });
      await r.init(cv);
      const smp = r._samp(0, 0, true);
      assert.equal(gl._samplerParams.get(smp).has(0x84fe), false);
      assert.ok(warnings.some((w) => /EXT_texture_filter_anisotropic/i.test(w)), `expected missing-extension warning, got: ${warnings.join('; ')}`);
      r.dispose();
    }
  } finally {
    console.warn = origWarn;
  }
});

test('mountViewer and React GelatinCanvas accept and forward anisotropy without unknown-key warnings or DOM leaks', async () => {
  // 1. mountViewer option forwarding via prepareMountConfig
  const notes = [];
  const cfg = prepareMountConfig({ anisotropy: 16 }, (m) => notes.push(m), (v) => v);
  assert.equal(notes.length, 0, `unexpected mountViewer option warnings: ${notes.join('; ')}`);
  assert.equal(cfg.rendererOptions.anisotropy, 16, 'prepareMountConfig must forward anisotropy to rendererOptions');

  // Default profiles stay at default 4 (not silently overridden)
  const cfgDefault = prepareMountConfig({ quality: 'high' }, (m) => notes.push(m), (v) => v);
  assert.equal(cfgDefault.rendererOptions.anisotropy, undefined, 'default quality profile must leave anisotropy unset (default 4 in 1.x)');

  // 2. React GelatinCanvas forwards anisotropy and never leaks it onto <div>
  let state = null;
  const refs = [];
  const effects = [];
  const mockReact = {
    createElement(type, props, ...children) { return { type, props: props ?? {}, children }; },
    useState(init) { if (state === null) state = typeof init === 'function' ? init() : init; return [state, (n) => { state = typeof n === 'function' ? n(state) : n; }]; },
    useRef(init) { const r = { current: init }; refs.push(r); return r; },
    useEffect(fn, deps) { effects.push({ fn, deps }); },
  };
  const { GelatinCanvas } = createGelatinReact(mockReact);
  const captured = [];
  const fakeMount = async (_el, _scene, opts) => {
    captured.push(opts);
    return { backend: 'software', dispose() {}, setScene() {}, setEnvironment() {}, setAOVMode() {} };
  };
  const origDoc = globalThis.document;
  globalThis.document = {};
  try {
    const el = GelatinCanvas({ id: 'aniso-canvas', scene: { objects: [] }, mount: fakeMount, anisotropy: 16 });
    assert.equal(Object.hasOwn(el.props, 'anisotropy'), false, 'anisotropy must NOT leak onto <div>');
    const hostRef = el.children?.[0]?.props?.ref ?? el.props.ref;
    hostRef.current = { tagName: 'DIV' };
    const cleanups = effects.map((e) => e.fn()).filter((c) => typeof c === 'function');
    await new Promise((r) => setTimeout(r, 15));
    assert.equal(captured.length, 1);
    assert.equal(captured[0].anisotropy, 16, 'GelatinCanvas must forward anisotropy to mountViewer');
    for (const c of cleanups) c();
  } finally {
    globalThis.document = origDoc;
  }
});
