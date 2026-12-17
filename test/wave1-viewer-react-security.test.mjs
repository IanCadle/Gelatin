// Wave 1 Lane 1B behavioral tests: shared R1 device desc, per-viewer warn isolation,
// early GPU diagnostics, WebGL 2 fallback state replay, DPR monitor watcher,
// loadSceneSrc security hardening, zero-reflow camera pointermove, React live prop sync, and setAOVMode return parity.
import test from 'node:test';
import assert from 'node:assert/strict';

import { R1_FEATURES, buildGpuDeviceDesc, createWarnOnce } from '../src/core/names.mjs';
import { createScene, geom, mountViewer, defineGelatinElement, OrbitCameraController } from '../src/index.mjs';
import { loadSceneSrc } from '../src/viewer/viewer-io.mjs';
import { createGelatinReact } from '../src/react/index.mjs';
import { install as installFakeGpu, canvas as makeGpuCanvas } from './helpers/fake-gpu.mjs';
import { webgl2Canvas } from './helpers/fake-webgl2.mjs';

if (typeof globalThis.ImageData === 'undefined') {
  globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } };
}

function makeSoftwareCanvas(w = 64, h = 48) {
  return {
    width: w, height: h, tagName: 'CANVAS', clientWidth: w, clientHeight: h, style: {},
    getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: this.clientHeight }; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, remove() {},
    getContext(kind) {
      if (kind !== '2d') return null;
      return {
        createImageData: (cw, ch) => ({ width: cw, height: ch, data: new Uint8ClampedArray(cw * ch * 4) }),
        putImageData() {},
        drawImage() {},
        getImageData: (_x, _y, cw, ch) => ({ data: new Uint8ClampedArray(cw * ch * 4) }),
      };
    },
  };
}

function makeSimpleScene() {
  const sc = createScene('studio');
  sc.add('cube', geom.bevelBox(1, 1, 1, 0.04, 1), { id: 'mat', color: '#cc3322' });
  return sc;
}

function flushMicrotasks(n = 8) {
  let p = Promise.resolve();
  for (let i = 0; i < n; i++) p = p.then(() => Promise.resolve());
  return p;
}

// --- 1. R1_FEATURES & buildGpuDeviceDesc (P0-4, 42.01) ---

test('buildGpuDeviceDesc includes primitive-index + clamped limits, and returns {} when forceBaseline is true', () => {
  assert.ok(R1_FEATURES.includes('primitive-index'));
  assert.ok(R1_FEATURES.includes('subgroups'));
  assert.ok(R1_FEATURES.includes('shader-f16'));

  const adapter = {
    features: new Set(['texture-compression-bc', 'subgroups', 'primitive-index', 'unrelated-feature']),
    limits: {
      maxTextureArrayLayers: 4096,
      maxTextureDimension2D: 16384,
      maxStorageBufferBindingSize: 2147483648,
      maxBufferSize: 1073741824,
    },
  };

  const full = buildGpuDeviceDesc(adapter, false);
  assert.deepEqual(full.requiredFeatures, ['texture-compression-bc', 'subgroups', 'primitive-index']);
  assert.deepEqual(full.requiredLimits, {
    maxTextureArrayLayers: 2048,
    maxStorageBufferBindingSize: 1073741824,
    maxBufferSize: 1073741824,
  });

  // Policy R1 baseline toggle must disable ALL optional features AND elevated limits
  assert.deepEqual(buildGpuDeviceDesc(adapter, true), {});
  assert.deepEqual(buildGpuDeviceDesc(null, false), {});
});

test('mountViewer early WebGPU init forwards primitive-index via buildGpuDeviceDesc and honors forceBaseline', async (t) => {
  installFakeGpu();
  const seenDescs = [];
  const origReqAdapter = navigator.gpu.requestAdapter;
  t.after(() => { navigator.gpu.requestAdapter = origReqAdapter; });

  navigator.gpu.requestAdapter = async () => {
    const base = await origReqAdapter.call(navigator.gpu);
    return {
      ...base,
      features: new Set(['subgroups', 'primitive-index']),
      limits: {
        maxTextureArrayLayers: 2048,
        maxTextureDimension2D: 8192,
        maxStorageBufferBindingSize: 536870912,
        maxBufferSize: 1073741824,
      },
      async requestDevice(desc) {
        seenDescs.push(desc);
        return base.requestDevice(desc);
      },
    };
  };

  const v1 = await mountViewer(makeGpuCanvas(), makeSimpleScene(), {
    preferredBackend: 'webgpu', strictBackend: true, continuous: false, autoFrame: false,
  });
  v1.dispose();
  assert.ok(seenDescs.length >= 1);
  assert.ok(seenDescs[0].requiredFeatures.includes('primitive-index'), 'early WebGPU init must request primitive-index');
  assert.equal(seenDescs[0].requiredLimits.maxTextureArrayLayers, 2048);

  seenDescs.length = 0;
  const v2 = await mountViewer(makeGpuCanvas(), makeSimpleScene(), {
    preferredBackend: 'webgpu', strictBackend: true, continuous: false, autoFrame: false, forceBaseline: true,
  });
  v2.dispose();
  assert.ok(seenDescs.length >= 1);
  assert.deepEqual(seenDescs[0], {}, 'forceBaseline must pass empty device descriptor');
});

// --- 2. Per-viewer createWarnOnce isolation (51.04) & setAOVMode boolean parity (45.02) ---

test('createWarnOnce isolates warning deduplication per viewer instance, and setAOVMode returns boolean', async (t) => {
  const logged = [];
  t.mock.method(console, 'warn', (...a) => logged.push(a.join(' ')));

  const wA = createWarnOnce((m) => logged.push(`A:${m}`));
  const wB = createWarnOnce((m) => logged.push(`B:${m}`));
  wA('dup'); wA('dup'); wB('dup'); wB('dup');
  assert.deepEqual(logged, ['A:dup', 'B:dup']);
  logged.length = 0;

  const v1 = await mountViewer(makeSoftwareCanvas(), makeSimpleScene(), {
    preferredBackend: 'software', strictBackend: true, continuous: false, autoFrame: false,
  });
  const v2 = await mountViewer(makeSoftwareCanvas(), makeSimpleScene(), {
    preferredBackend: 'software', strictBackend: true, continuous: false, autoFrame: false,
  });
  t.after(() => { v1.dispose(); v2.dispose(); });

  assert.equal(v1.setAOVMode('normal'), true);
  assert.equal(v1.setAOVMode('bogus-aov'), false);
  assert.equal(v1.setAOVMode('bogus-aov'), false);
  assert.equal(v2.setAOVMode('bogus-aov'), false);

  const bogusLogs = logged.filter((m) => m.includes('bogus-aov'));
  assert.equal(bogusLogs.length, 2, 'each viewer instance must emit its own once-per-viewer warning');
  assert.equal(v1.inspect({ samplePixels: false }).warnings.filter((w) => w.includes('bogus-aov')).length, 1);
  assert.equal(v2.inspect({ samplePixels: false }).warnings.filter((w) => w.includes('bogus-aov')).length, 1);

  v1.dispose();
  assert.equal(v1.setAOVMode('beauty'), false, 'disposed viewer setAOVMode must return false');
});

// --- 3. Preserved earlyGpu error diagnostics (42.11, 51.05) ---

test('earlyGpu requestDevice/requestAdapter failures surface diagnostics instead of being silently swallowed', async (t) => {
  installFakeGpu();
  t.mock.method(console, 'warn', () => {});
  const origReqAdapter = navigator.gpu.requestAdapter;
  t.after(() => { navigator.gpu.requestAdapter = origReqAdapter; });

  // Case A: early requestDevice fails once, renderer recovers on its own fallback requestDevice -> warning recorded
  let failOnce = true;
  navigator.gpu.requestAdapter = async () => {
    const base = await origReqAdapter.call(navigator.gpu);
    return {
      ...base,
      async requestDevice(desc) {
        if (failOnce) { failOnce = false; throw new Error('early-device-rejected-4211'); }
        return base.requestDevice(desc);
      },
    };
  };
  const v1 = await mountViewer(makeGpuCanvas(), makeSimpleScene(), {
    preferredBackend: 'webgpu', strictBackend: true, continuous: false, autoFrame: false,
  });
  const warns = v1.inspect({ samplePixels: false }).warnings.join('\n');
  assert.match(warns, /early-device-rejected-4211/);
  v1.dispose();

  // Case B: requestAdapter rejects completely -> fallbackHistory preserves the error
  navigator.gpu.requestAdapter = async () => { throw new Error('adapter-exploded-5105'); };
  const v2 = await mountViewer(makeSoftwareCanvas(), makeSimpleScene(), {
    preferredBackend: 'webgpu', strictBackend: false, continuous: false, autoFrame: false,
  });
  const history = v2.capabilities().fallbackHistory;
  const gpuFail = history.find((h) => h.backend === 'webgpu');
  assert.ok(gpuFail);
  assert.match(gpuFail.error, /adapter-exploded-5105/);
  v2.dispose();
});

// --- 4. onDeviceLostPermanent -> WebGL 2 fallback replays live scene state (44.13) ---

test('onDeviceLostPermanent WebGL 2 fallback replays live environment, lights, camera, AOV, and scene', async (t) => {
  installFakeGpu();
  t.mock.method(console, 'warn', () => {});

  const prevDoc = globalThis.document;
  const createdCanvases = [];
  const host = {
    tagName: 'DIV', clientWidth: 128, clientHeight: 96, style: {},
    children: [],
    getBoundingClientRect() { return { left: 0, top: 0, width: 128, height: 96 }; },
    appendChild(el) { this.children.push(el); return el; },
  };
  const makeHybridCanvas = (useWebgl2) => {
    const base = useWebgl2 ? webgl2Canvas(128, 96) : makeGpuCanvas(128, 96);
    return Object.assign(base, {
      tagName: 'CANVAS',
      style: base.style ?? {},
      clientWidth: 128,
      clientHeight: 96,
      setAttribute() {},
      remove() {},
      replaceWith(next) {
        const idx = host.children.indexOf(this);
        if (idx >= 0) host.children[idx] = next;
      },
      getBoundingClientRect() { return { left: 0, top: 0, width: 128, height: 96 }; },
    });
  };
  globalThis.document = {
    hidden: false,
    createElement(tag) {
      assert.equal(tag, 'canvas');
      const c = makeHybridCanvas(createdCanvases.length > 0);
      createdCanvases.push(c);
      return c;
    },
    addEventListener() {},
    removeEventListener() {},
  };
  t.after(() => {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
  });

  const backendEvents = [];
  const v = await mountViewer(host, makeSimpleScene(), {
    preferredBackend: 'webgpu', strictBackend: false, continuous: false, autoFrame: false,
    camera: { eye: [0, 0, 8], target: [0, 0, 0] },
    onBackendSelected: (b) => backendEvents.push(b),
  });
  t.after(() => v.dispose());

  assert.equal(v.backend, 'webgpu');
  // Mutate live state after mount
  v.setEnvironment({ exposure: 1.75, sunElevation: 22 });
  v.setLights([{ type: 'point', pos: [1, 4, 2], color: '#ffaa00', intensity: 12 }]);
  assert.equal(v.setAOVMode('albedo'), true);
  v.setCamera({ eye: [3, 4, 5], target: [0, 1, 0] }, { immediate: true });

  // Trigger permanent device loss -> automatic switchToWebGl2 -> commitFallback
  await v.renderer.opts.onDeviceLostPermanent(new Error('TDR permanent test'));

  assert.equal(v.backend, 'webgl2');
  assert.deepEqual(backendEvents, ['webgpu', 'webgl2']);
  assert.equal(v.getTelemetry().aovMode, 'albedo');
  assert.equal(v.renderer.environment.exposure, 1.75);
  assert.ok(Math.abs(v.renderer.environment.sunElevation - 22) < 1e-6, `sunElevation=${v.renderer.environment.sunElevation}`);
  assert.equal(v.renderer.lightCount, 1);
  const cam = v.getCamera();
  assert.ok(Math.hypot(cam.eye[0] - 3, cam.eye[1] - 4, cam.eye[2] - 5) < 1e-3, `camera eye lost: ${cam.eye}`);
  assert.ok(Math.hypot(cam.target[0] - 0, cam.target[1] - 1, cam.target[2] - 0) < 1e-3, `camera target lost: ${cam.target}`);
  assert.ok(v.project('cube').found, 'scene objects must survive WebGL 2 fallback');
});

// --- 5. matchMedia DPR monitor-switch watcher & cleanup (44.03) ---

test('mountViewer updates DPR on monitor switch via matchMedia and cleans up listener on dispose', async (t) => {
  const prevWin = globalThis.window;
  const activeQueries = [];
  let currentDpr = 1;

  globalThis.window = {
    get devicePixelRatio() { return currentDpr; },
    addEventListener() {},
    removeEventListener() {},
    matchMedia(query) {
      const listeners = new Set();
      const mq = {
        media: query,
        matches: true,
        listeners,
        addEventListener(type, fn) { if (type === 'change') listeners.add(fn); },
        removeEventListener(type, fn) { if (type === 'change') listeners.delete(fn); },
        fire() { for (const fn of [...listeners]) { listeners.delete(fn); fn({ matches: false, media: query }); } },
      };
      activeQueries.push(mq);
      return mq;
    },
  };
  t.after(() => {
    if (prevWin === undefined) delete globalThis.window;
    else globalThis.window = prevWin;
  });

  const c = makeSoftwareCanvas(100, 50);
  const v = await mountViewer(c, makeSimpleScene(), {
    preferredBackend: 'software', strictBackend: true, continuous: false, autoFrame: false, maxDpr: 2,
  });

  assert.equal(v.getTelemetry().dpr, 1);
  assert.equal(v.getTelemetry().width, 100);
  const dprQueries = () => activeQueries.filter((q) => q.media.includes('resolution:'));
  assert.equal(dprQueries().length, 1);
  assert.equal(dprQueries()[0].media, '(resolution: 1dppx)');
  assert.equal(dprQueries()[0].listeners.size, 1);

  // Drag window to 2x HiDPI monitor
  currentDpr = 2;
  dprQueries()[0].fire();

  assert.equal(v.getTelemetry().dpr, 2);
  assert.equal(v.getTelemetry().width, 200);
  assert.equal(v.getTelemetry().height, 100);
  assert.equal(dprQueries().length, 2, 'watcher must re-arm for the new DPR');
  assert.equal(dprQueries()[1].media, '(resolution: 2dppx)');
  assert.equal(dprQueries()[1].listeners.size, 1);

  // Dispose must remove active DPR listener
  v.dispose();
  assert.equal(dprQueries()[1].listeners.size, 0, 'dispose() must clean up matchMedia DPR listener');
});

// --- 6. loadSceneSrc security hardening (54.03, 54.05) ---

test('loadSceneSrc blocks default JS import, enforces byte cap (header & stream), and rejects prototype pollution & JSON DoS', async (t) => {
  const prevFetch = globalThis.fetch;
  t.after(() => {
    if (prevFetch === undefined) delete globalThis.fetch;
    else globalThis.fetch = prevFetch;
  });

  let fetchCalls = 0;
  globalThis.fetch = async () => { fetchCalls++; throw new Error('unexpected fetch'); };

  // 1. Default dynamic import refusal for .mjs/.js/data:text/javascript
  await assert.rejects(() => loadSceneSrc('https://evil.example/payload.mjs'), /Refusing to dynamically import/i);
  await assert.rejects(() => loadSceneSrc('./script.js?v=1'), /Refusing to dynamically import/i);
  await assert.rejects(() => loadSceneSrc('data:text/javascript,export default {}'), /Refusing to dynamically import/i);
  assert.equal(fetchCalls, 0);

  // 2. Explicit allowModuleSrc opt-in works
  const modScene = await loadSceneSrc('data:text/javascript,export default { objects: [{ id: "ok" }] }', { allowModuleSrc: true });
  assert.equal(modScene.objects[0].id, 'ok');

  // 3. Rejects oversized Content-Length BEFORE reading stream
  let readCalled = false;
  let cancelCalled = false;
  globalThis.fetch = async () => ({
    ok: true,
    headers: new Headers({ 'content-length': String(20 * 1024 * 1024) }),
    body: {
      cancel: async () => { cancelCalled = true; },
      getReader: () => ({ read: async () => { readCalled = true; return { done: true }; } }),
    },
  });
  await assert.rejects(() => loadSceneSrc('huge.json'), /exceeds maximum size/i);
  assert.equal(readCalled, false, 'must reject on Content-Length without reading stream');
  assert.equal(cancelCalled, true);

  // 4. Rejects oversized streamed body when Content-Length is missing/spoofed
  let streamCancelled = false;
  const bigChunk = new Uint8Array(600).fill(0x20);
  globalThis.fetch = async () => ({
    ok: true,
    headers: new Headers(),
    body: {
      getReader() {
        let count = 0;
        return {
          async read() { return count++ < 5 ? { done: false, value: bigChunk } : { done: true }; },
          async cancel() { streamCancelled = true; },
        };
      },
    },
  });
  await assert.rejects(() => loadSceneSrc('stream-bomb.json', { maxBytes: 1024 }), /exceeds maximum size/i);
  assert.equal(streamCancelled, true);

  // 5. Rejects prototype-pollution keys (__proto__, constructor, prototype)
  for (const payload of [
    '{"objects":[],"__proto__":{"polluted":true}}',
    '{"objects":[{"meta":{"constructor":{"prototype":{"pwn":1}}}}]}',
    '{"objects":[{"prototype":{"x":1}}]}',
  ]) {
    globalThis.fetch = async () => ({ ok: true, headers: new Headers(), text: async () => payload });
    await assert.rejects(() => loadSceneSrc('pollute.json'), /forbidden key/i);
  }

  // 6. Rejects excessive JSON nesting depth & maxWork DoS
  const deepJson = '{"a":'.repeat(40) + '1' + '}'.repeat(40);
  globalThis.fetch = async () => ({ ok: true, headers: new Headers(), text: async () => deepJson });
  await assert.rejects(() => loadSceneSrc('deep.json', { maxDepth: 32 }), /nesting depth/i);

  const wideJson = JSON.stringify({ objects: Array.from({ length: 300 }, (_, i) => ({ id: `o${i}` })) });
  globalThis.fetch = async () => ({ ok: true, headers: new Headers(), text: async () => wideJson });
  await assert.rejects(() => loadSceneSrc('wide.json', { maxWork: 200 }), /work budget/i);

  // 7. Clean JSON scene succeeds
  const cleanJson = JSON.stringify({ environment: 'studio', objects: [{ id: 'clean' }] });
  globalThis.fetch = async () => ({ ok: true, headers: new Headers(), text: async () => cleanJson });
  const loaded = await loadSceneSrc('clean.json');
  assert.equal(loaded.objects[0].id, 'clean');

  // 8. <gelatin-viewer src="evil.mjs"> refuses module import and emits gelatin-error
  const prevEls = {
    HTMLElement: globalThis.HTMLElement,
    customElements: globalThis.customElements,
    CustomEvent: globalThis.CustomEvent,
  };
  t.after(() => Object.assign(globalThis, prevEls));
  const tags = new Map();
  Object.assign(globalThis, {
    HTMLElement: class {
      isConnected = true; attributes = new Map(); events = [];
      attachShadow() { return { querySelector: () => makeSoftwareCanvas() }; }
      getAttribute(k) { return this.attributes.get(k) ?? null; }
      hasAttribute(k) { return this.attributes.has(k); }
      setAttribute(k, v) { this.attributes.set(k, v); }
      dispatchEvent(e) { this.events.push(e); }
    },
    customElements: { get: (k) => tags.get(k), define: (k, c) => tags.set(k, c) },
    CustomEvent: class { constructor(type, { detail }) { Object.assign(this, { type, detail }); } },
  });
  const El = defineGelatinElement('gelatin-sec-test');
  const el = new El();
  el.setAttribute('src', 'https://attacker.invalid/exploit.mjs');
  await el.connectedCallback();
  const errEvt = el.events.find((e) => e.type === 'gelatin-error');
  assert.ok(errEvt, '<gelatin-viewer> must emit gelatin-error for module src');
  assert.match(errEvt.detail.error.message, /Refusing to dynamically import/i);
  el.disconnectedCallback();
});

// --- 7. OrbitCameraController zero-reflow pointermove (39.02) ---

test('OrbitCameraController caches bounding rect for zero getBoundingClientRect calls during pointermove', (t) => {
  const prevRO = globalThis.ResizeObserver;
  const prevWin = globalThis.window;
  let roCb = null;
  let roDisconnected = false;
  let winResizeCount = 0;

  globalThis.ResizeObserver = class {
    constructor(cb) { roCb = cb; }
    observe() {}
    disconnect() { roDisconnected = true; }
  };
  globalThis.window = {
    addEventListener(type) { if (type === 'resize') winResizeCount++; },
    removeEventListener(type) { if (type === 'resize') winResizeCount--; },
  };
  t.after(() => {
    if (prevRO === undefined) delete globalThis.ResizeObserver; else globalThis.ResizeObserver = prevRO;
    if (prevWin === undefined) delete globalThis.window; else globalThis.window = prevWin;
  });

  const handlers = new Map();
  let rectCalls = 0;
  let rectW = 800, rectH = 600;
  const el = {
    style: {},
    getAttribute: () => '0',
    setAttribute() {},
    addEventListener(type, fn) { handlers.set(type, fn); },
    removeEventListener(type) { handlers.delete(type); },
    getBoundingClientRect() { rectCalls++; return { left: 0, top: 0, width: rectW, height: rectH }; },
  };

  const cam = new OrbitCameraController({ eye: [0, 0, 10], target: [0, 0, 0], reducedMotion: true });
  cam.attach(el);

  const yawBefore = cam.desiredYaw;
  handlers.get('pointerdown')({ pointerId: 1, clientX: 100, clientY: 100, button: 0 });
  assert.equal(rectCalls, 1, 'pointerdown reads rect once');

  // 50 pointermove events must trigger ZERO getBoundingClientRect() reflows
  for (let i = 1; i <= 50; i++) {
    handlers.get('pointermove')({ pointerId: 1, clientX: 100 + i * 2, clientY: 100 + i, shiftKey: i % 2 === 0 });
  }
  assert.equal(rectCalls, 1, '50 pointermove events must cause 0 getBoundingClientRect calls');
  assert.notEqual(cam.desiredYaw, yawBefore, 'orbit camera still updates on pointermove');

  // ResizeObserver invalidates cache -> next pointermove refreshes rect ONCE
  rectW = 1200; rectH = 900;
  roCb();
  for (let i = 51; i <= 70; i++) {
    handlers.get('pointermove')({ pointerId: 1, clientX: 100 + i * 2, clientY: 100 + i, shiftKey: true });
  }
  assert.equal(rectCalls, 2, 'ResizeObserver invalidates once, next 20 moves cause 0 additional reflows');

  handlers.get('pointerup')({ pointerId: 1, clientX: 240, clientY: 170, type: 'pointerup' });
  cam.detach();
  assert.equal(roDisconnected, true, 'detach() disconnects ResizeObserver');
  assert.equal(winResizeCount, 0, 'detach() removes window resize listener');
});

// --- 8. React live callback refs & shadows/quality/msaa/aov/environment/scene sync (52.03) ---

test('useGelatinViewer keeps onTick/onPick/onReady/onError live via refs and syncs shadows, quality, msaa, aov, environment, scene', async (t) => {
  const prevDoc = globalThis.document;
  globalThis.document = {};
  t.after(() => {
    if (prevDoc === undefined) delete globalThis.document;
    else globalThis.document = prevDoc;
  });

  // Minimal React hook harness
  let cursor = 0;
  const states = [], refs = [], effects = [], pending = [];
  const depsChanged = (a, b) => !a || !b || a.length !== b.length || a.some((v, i) => !Object.is(v, b[i]));
  const miniReact = {
    useState(init) {
      const i = cursor++;
      if (!(i in states)) states[i] = typeof init === 'function' ? init() : init;
      return [states[i], (n) => { states[i] = typeof n === 'function' ? n(states[i]) : n; }];
    },
    useRef(init) { const i = cursor++; if (!(i in refs)) refs[i] = { current: init }; return refs[i]; },
    useEffect(fn, deps) {
      const i = cursor++;
      if (!effects[i] || depsChanged(effects[i].deps, deps)) pending.push({ i, fn, deps });
    },
    createElement(type, props, ...children) { return { type, props: props ?? {}, children }; },
  };
  const render = (fn, assignHost = null) => {
    cursor = 0;
    const el = fn();
    const hostRef = el?.children?.[0]?.props?.ref ?? el?.props?.ref;
    if (assignHost && hostRef) hostRef.current = assignHost;
    while (pending.length) {
      const { i, fn: effFn, deps } = pending.shift();
      effects[i]?.cleanup?.();
      const cleanup = effFn();
      effects[i] = { deps, cleanup: typeof cleanup === 'function' ? cleanup : null };
    }
    return el;
  };

  const { GelatinCanvas } = createGelatinReact(miniReact);
  const mounts = [];
  const makeViewer = (id) => {
    const calls = { scenes: [], envs: [], aovs: [], shadows: [], setCameras: [], disposed: 0 };
    let camState = { eye: [9, 8, 7], target: [1, 2, 3] };
    return {
      id, backend: 'webgpu', calls,
      setScene(s) { calls.scenes.push(s); return Promise.resolve(s); },
      setEnvironment(e) { calls.envs.push(e); },
      setAOVMode(a) { calls.aovs.push(a); return true; },
      setShadows(sh) { calls.shadows.push(sh); return Promise.resolve(); },
      getCamera() { return camState; },
      setCamera(p, o) { camState = p; calls.setCameras.push({ pose: p, opts: o }); return camState; },
      dispose() { calls.disposed++; },
    };
  };

  const mockMount = async (_el, scene, opts) => {
    const v = makeViewer(`v${mounts.length + 1}`);
    mounts.push({ scene, opts, viewer: v });
    return v;
  };

  const events = [];
  const sceneA = { id: 'A' }, sceneB = { id: 'B' };
  const host = { tagName: 'DIV' };
  let props = {
    scene: sceneA,
    environment: 'studio',
    aov: 'beauty',
    shadows: true,
    quality: 'medium',
    msaa: 1,
    mount: mockMount,
    onTick: (dt) => events.push(`tick1:${dt}`),
    onPick: (h) => events.push(`pick1:${h.id}`),
    onReady: (v) => events.push(`ready1:${v.id}`),
    onError: (e) => events.push(`err1:${e.message}`),
  };

  render(() => GelatinCanvas(props), host);
  await flushMicrotasks();
  assert.equal(mounts.length, 1);
  assert.deepEqual(events, ['ready1:v1']);

  // Update callbacks + live-sync props -> ZERO remounts!
  props = {
    ...props,
    scene: sceneB,
    environment: 'dusk',
    aov: 'normal',
    shadows: false,
    onTick: (dt) => events.push(`tick2:${dt}`),
    onPick: (h) => events.push(`pick2:${h.id}`),
    onReady: (v) => events.push(`ready2:${v.id}`),
    onError: (e) => events.push(`err2:${e.message}`),
  };
  render(() => GelatinCanvas(props));
  await flushMicrotasks();

  assert.equal(mounts.length, 1, 'updating callbacks/scene/env/aov/shadows must NOT remount');
  const v1 = mounts[0].viewer;
  assert.deepEqual(v1.calls.scenes, [sceneB]);
  assert.deepEqual(v1.calls.envs, ['dusk']);
  assert.deepEqual(v1.calls.aovs, ['normal']);
  assert.deepEqual(v1.calls.shadows, [false]);

  // Verify mounted wrappers invoke the LATEST closures via refs
  mounts[0].opts.onTick(0.016, 1.0, v1);
  mounts[0].opts.onPick({ id: 'cube' });
  assert.deepEqual(events, ['ready1:v1', 'tick2:0.016', 'pick2:cube']);

  // Changing quality cleanly remounts with new quality AND preserves live camera pose
  props = { ...props, quality: 'high' };
  render(() => GelatinCanvas(props));
  await flushMicrotasks();
  assert.equal(mounts.length, 2);
  assert.equal(v1.calls.disposed, 1);
  assert.equal(mounts[1].opts.quality, 'high');
  assert.deepEqual(mounts[1].viewer.calls.setCameras[0].pose, { eye: [9, 8, 7], target: [1, 2, 3] });
  assert.ok(events.includes('ready2:v2'), 'updated onReady closure must fire on remount');

  // Changing msaa cleanly remounts with new msaa AND preserves camera pose
  props = { ...props, msaa: 4 };
  render(() => GelatinCanvas(props));
  await flushMicrotasks();
  assert.equal(mounts.length, 3);
  assert.equal(mounts[1].viewer.calls.disposed, 1);
  assert.equal(mounts[2].opts.msaa, 4);
  assert.deepEqual(mounts[2].viewer.calls.setCameras[0].pose, { eye: [9, 8, 7], target: [1, 2, 3] });

  // Clean unmount
  for (const eff of effects) eff?.cleanup?.();
  assert.equal(mounts[2].viewer.calls.disposed, 1);
});
