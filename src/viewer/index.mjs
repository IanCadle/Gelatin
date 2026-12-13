// @gelatin/engine/viewer — Unified Viewer (`mountViewer`), Software 2D Canvas Adapter,
// and `<gelatin-viewer>` Shadow-DOM Custom Element with lazy WebGPU -> WebGL 2 -> Software fallback.
import { mat4 } from '../core/index.mjs';
import { OrbitCameraController, AOV_HOTKEY_MODES, extractFrustumPlanes, resolveBounds } from './camera.mjs';

export { OrbitCameraController, AOV_HOTKEY_MODES, extractFrustumPlanes, resolveBounds };
export { renderSoftware, analyzeCoverage, encodePNG, ENVIRONMENT_PRESETS, normalizeEnvironment, normalizeMaterial } from './software.mjs';
export { WebGl2FallbackRenderer, WEBGL2_AOV_MODES } from './webgl2.mjs';

const PROFILES = {
  mobile: { maxDpr: 1.5, shadowSize: 0, msaa: 1, ssao: false, ssgi: false, shadows: false, pbrTexSize: 256, softwareMaxDim: 320 },
  low: { maxDpr: 1, shadowSize: 512, msaa: 1, ssao: false, ssgi: false, pbrTexSize: 256, softwareMaxDim: 320 },
  medium: { maxDpr: 1.5, shadowSize: 1024, softwareMaxDim: 480 },
  high: { maxDpr: 2, shadowSize: 1536, softwareMaxDim: 640 },
  cinema: { maxDpr: 2, shadowSize: 2048, softwareMaxDim: 640 },
};

class SoftwareCanvasRenderer {
  constructor(canvas = null, opts = {}, swMod = null) {
    this.canvas = canvas; this.opts = opts; this.backend = 'software'; this.ctx = null; this._sw = swMod;
    this.width = this.renderWidth = 320; this.height = this.renderHeight = 240; this.dpr = 1;
    this.aovMode = 'beauty'; this.environmentOverride = opts.environment ? { ...opts.environment } : null;
    this._sc = this._res = this._img = this._off = this._oCtx = null; this._dead = false;
    this._mxD = opts.softwareMaxDim ?? 480;
    this._tel = { backend: 'software', width: 320, height: 240, dpr: 1, drawCalls: 0, triangles: 0, instances: 0, frameTimeMs: 0, fps: 0, aovMode: 'beauty' };
  }

  async init(canvas = null, opts = {}) {
    if (canvas) this.canvas = canvas;
    this.opts = { ...this.opts, ...opts };
    if (!this._sw) this._sw = await import('./software.mjs');
    if (this.opts.softwareMaxDim) this._mxD = this.opts.softwareMaxDim;
    if (this.canvas?.getContext) {
      this.ctx = this.canvas.getContext('2d');
      if (!this.ctx) throw new Error('2D Canvas unavailable');
      this.width = Math.max(1, this.canvas.width || 320); this.height = Math.max(1, this.canvas.height || 240);
      this._updDim();
    }
    return this;
  }

  capabilities() { return { backend: 'software', instancing: true, shadows: false, computePasses: false, aovModes: [...AOV_HOTKEY_MODES] }; }
  _updDim() {
    const s = Math.min(1, this._mxD / Math.max(this.width, this.height, 1));
    this.renderWidth = Math.max(1, Math.round(this.width * s)); this.renderHeight = Math.max(1, Math.round(this.height * s));
    this._img = null;
  }
  setScene(sc) { this._sc = sc; }
  whenTexturesReady() { return Promise.resolve(); }
  setLights() {}
  updateLights() {}

  updateMaterial(idOrIdx, patch) {
    if (!this._sc || !patch || typeof patch !== 'object') return false;
    const objs = Array.isArray(this._sc) ? this._sc : (this._sc.objects ?? this._sc.nodes ?? []);
    let upd = false;
    for (let i = 0; i < objs.length; i++) {
      const o = objs[i];
      if (!o) continue;
      if (o.id === idOrIdx || o.name === idOrIdx || o.materialId === idOrIdx || o.materialIndex === idOrIdx || i === idOrIdx) {
        o.material = { ...(typeof o.material === 'object' ? o.material : {}), ...patch };
        if (patch.layer) o.layer = patch.layer;
        upd = true;
      }
    }
    return upd;
  }

  updateTransform(idOrIdx, tm) {
    if (!this._sc || !tm) return false;
    const objs = Array.isArray(this._sc) ? this._sc : (this._sc.objects ?? this._sc.nodes ?? []);
    const o = typeof idOrIdx === 'number' ? objs[idOrIdx] : objs.find((x) => x && (x.id === idOrIdx || x.name === idOrIdx));
    if (!o) return false;
    if (ArrayBuffer.isView(tm) || Array.isArray(tm)) o.matrix = new Float32Array(tm);
    else { o.transform = { ...(o.transform ?? {}), ...tm }; o.matrix = mat4.fromTRS(o.transform.pos, o.transform.rot, o.transform.scale, o.transform.quat); }
    return true;
  }

  setEnvironment(p) { this.environmentOverride = typeof p === 'string' ? { preset: p } : { ...(this.environmentOverride ?? {}), ...p }; }
  setAOVMode(m) {
    if (typeof m === 'number') this.aovMode = AOV_HOTKEY_MODES[Math.max(0, Math.min(AOV_HOTKEY_MODES.length - 1, m | 0))];
    else if (typeof m === 'string' && AOV_HOTKEY_MODES.includes(m)) this.aovMode = m;
    this._tel.aovMode = this.aovMode;
  }

  resize(w, h, dpr = 1) {
    this.width = Math.max(1, Math.round(w)); this.height = Math.max(1, Math.round(h)); this.dpr = dpr;
    if (this.canvas) { if (this.canvas.width !== this.width) this.canvas.width = this.width; if (this.canvas.height !== this.height) this.canvas.height = this.height; }
    this._updDim();
    this._tel.width = this.width; this._tel.height = this.height; this._tel.dpr = dpr;
  }

  render(camera, time = 0) {
    if (this._dead || !this._sw) return;
    const res = this._sw.renderSoftware(this._sc, camera, { width: this.renderWidth, height: this.renderHeight, aov: this.aovMode, environment: this.environmentOverride, time });
    this._res = res;
    if (this.ctx && this.canvas) {
      if (this.renderWidth === this.width && this.renderHeight === this.height) {
        if (!this._img || this._img.width !== this.width || this._img.height !== this.height) this._img = this.ctx.createImageData(this.width, this.height);
        this._img.data.set(res.rgba); this.ctx.putImageData(this._img, 0, 0);
      } else {
        if (!this._off && typeof document !== 'undefined') { this._off = document.createElement('canvas'); this._oCtx = this._off.getContext('2d'); }
        if (this._off && this._oCtx) {
          if (this._off.width !== this.renderWidth || this._off.height !== this.renderHeight) {
            this._off.width = this.renderWidth; this._off.height = this.renderHeight;
            this._img = this._oCtx.createImageData(this.renderWidth, this.renderHeight);
          }
          this._img.data.set(res.rgba); this._oCtx.putImageData(this._img, 0, 0);
          this.ctx.imageSmoothingEnabled = true; this.ctx.drawImage(this._off, 0, 0, this.width, this.height);
        }
      }
    }
    const ms = res.stats.renderTimeMs;
    this._tel.triangles = res.stats.trianglesRasterized; this._tel.drawCalls = 1;
    this._tel.frameTimeMs = ms; this._tel.fps = ms > 0 ? Math.min(120, 1000 / Math.max(ms, 1)) : 60;
  }

  async pickAt(x, y) {
    const r = this._res; if (!r) return null;
    const sx = Math.max(0, Math.min(r.width - 1, Math.floor((x / Math.max(1, this.width)) * r.width)));
    const sy = Math.max(0, Math.min(r.height - 1, Math.floor((y / Math.max(1, this.height)) * r.height)));
    const idx = sy * r.width + sx, pickId = r.pickIds[idx];
    if (!pickId) return null;
    const m = r.idMap.get(pickId) ?? { id: `pick_${pickId}`, name: `pick_${pickId}`, layer: 'opaque', objectIndex: -1 };
    return { pickId, id: m.id, name: m.name, layer: m.layer, objectIndex: m.objectIndex, depth: r.depth[idx], normal: [r.normals[idx * 3], r.normals[idx * 3 + 1], r.normals[idx * 3 + 2]], x: Math.floor(x), y: Math.floor(y) };
  }

  getTelemetry() { return { ...this._tel, renderWidth: this.renderWidth, renderHeight: this.renderHeight, capabilities: this.capabilities() }; }
  dispose() { this._dead = true; this._sc = this._res = this._img = this._off = this._oCtx = this.ctx = null; }
}

function resolveContainer(c) {
  if (!c) throw new Error('mountViewer requires a container');
  if (typeof c === 'string') {
    if (typeof document === 'undefined') throw new Error(`No DOM for "${c}"`);
    const el = document.querySelector(c); if (!el) throw new Error(`Container not found: "${c}"`);
    return el;
  }
  return c;
}

function makeCanvas(host, ariaLabel) {
  const c = document.createElement('canvas');
  Object.assign(c.style, { width: '100%', height: '100%', display: 'block', outline: 'none' });
  c.setAttribute('role', 'img'); c.setAttribute('aria-label', ariaLabel || 'Gelatin 4 interactive 3D scene'); c.setAttribute('tabindex', '0');
  host.appendChild(c); return c;
}

async function canvasToPng(c) {
  if (!c) return null;
  if (c.toBlob) { const b = await new Promise((r) => c.toBlob(r, 'image/png')); if (b) return new Uint8Array(await b.arrayBuffer()); }
  if (c.toDataURL) {
    const b64 = c.toDataURL('image/png').split(',')[1];
    if (b64 && typeof atob === 'function') { const bin = atob(b64), out = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i); return out; }
  }
  return null;
}

export async function mountViewer(container, sceneOrFactory = null, opts = {}) {
  const host = resolveContainer(container);
  const qKey = opts.quality && PROFILES[opts.quality] ? opts.quality : 'high', q = PROFILES[qKey];
  const maxDpr = Math.min(opts.maxDpr ?? q.maxDpr, 2);
  const isCanvas = typeof HTMLCanvasElement !== 'undefined' ? host instanceof HTMLCanvasElement : String(host.tagName || '').toUpperCase() === 'CANVAS';
  let canvas = isCanvas ? host : makeCanvas(host, opts.ariaLabel);
  const ownsCanvas = !isCanvas;

  const resetCanvas = () => {
    if (!ownsCanvas || !canvas?.parentNode) return;
    const rep = makeCanvas(host, opts.ariaLabel); rep.width = canvas.width; rep.height = canvas.height;
    canvas.parentNode.replaceChild(rep, canvas); canvas = rep;
  };
  const measure = () => {
    const r = host.getBoundingClientRect?.() ?? { width: canvas.width || 640, height: canvas.height || 480 };
    const cssW = Math.max(1, Math.round(r.width || canvas.clientWidth || 640)), cssH = Math.max(1, Math.round(r.height || canvas.clientHeight || 480));
    const dpr = Math.max(1, Math.min((typeof window !== 'undefined' && window.devicePixelRatio) || 1, maxDpr));
    return { cssW, cssH, backingW: Math.max(1, Math.round(cssW * dpr)), backingH: Math.max(1, Math.round(cssH * dpr)), dpr };
  };

  let size = measure(); canvas.width = size.backingW; canvas.height = size.backingH;
  const pref = opts.preferredBackend ?? 'auto';
  const cands = pref === 'software' ? ['software']
    : pref === 'webgl2' ? (opts.strictBackend ? ['webgl2'] : ['webgl2', 'software'])
    : pref === 'webgpu' ? (opts.strictBackend ? ['webgpu'] : ['webgpu', 'webgl2', 'software'])
    : ['webgpu', 'webgl2', 'software'];

  const rOpts = {
    quality: qKey, shadowSize: opts.shadowSize ?? q.shadowSize, softwareMaxDim: opts.softwareMaxDim ?? q.softwareMaxDim,
    environment: opts.environment, antialias: opts.antialias, powerPreference: opts.powerPreference,
    extraFieldMaterials: opts.extraFieldMaterials, msaa: opts.msaa ?? q.msaa, ssao: opts.ssao ?? q.ssao, ssgi: opts.ssgi ?? q.ssgi,
    ssr: opts.ssr, taa: opts.taa, shadows: opts.shadows ?? q.shadows, pbrTexSize: opts.pbrTexSize ?? q.pbrTexSize,
    pbrLayers: opts.pbrLayers, preserveDrawingBuffer: opts.preserveDrawingBuffer,
    prewarmPipelines: opts.prewarmPipelines, gpu: opts.gpu,
  };

  let renderer = null, activeBackend = null;
  const errs = [];
  for (let i = 0; i < cands.length; i++) {
    const c = cands[i]; if (i > 0) resetCanvas();
    try {
      if (c === 'webgpu') {
        if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('navigator.gpu missing');
        const Ctor = (await import('../gpu/index.mjs')).WebGpuCinemaRenderer;
        if (typeof Ctor !== 'function') throw new Error('WebGpuCinemaRenderer missing');
        const r = new Ctor(rOpts); await r.init(canvas, rOpts); renderer = r;
      } else if (c === 'webgl2') {
        const { WebGl2FallbackRenderer } = await import('./webgl2.mjs');
        const r = new WebGl2FallbackRenderer(canvas, rOpts);
        await r.init(canvas, rOpts); renderer = r;
      } else {
        const swMod = await import('./software.mjs');
        const r = new SoftwareCanvasRenderer(canvas, rOpts, swMod);
        await r.init(canvas, rOpts); renderer = r;
      }
      activeBackend = c; break;
    } catch (e) {
      errs.push({ backend: c, error: e?.message ?? String(e) });
      if (opts.debug || (pref !== 'auto' && c === pref) || (c === 'webgpu' && typeof navigator !== 'undefined' && Boolean(navigator.gpu))) {
        console?.warn?.(`[Gelatin4] Backend "${c}" unavailable:`, e?.message ?? e);
      }
    }
  }
  if (!renderer) throw new Error(`No viewer backend initialized (${errs.map((e) => `${e.backend}: ${e.error}`).join('; ')})`);

  renderer.resize(size.backingW, size.backingH, size.dpr);
  const camera = new OrbitCameraController({ ...(opts.camera ?? {}), reducedMotion: opts.reducedMotion ?? opts.camera?.reducedMotion, aspect: size.backingW / Math.max(1, size.backingH) });
  let curScene = null, curAov = opts.aov ?? 'beauty', disposed = false, rafId = 0, vis = true;
  let docVis = typeof document === 'undefined' ? true : !document.hidden, lastMs = 0, elapsed = 0, dirty = true;

  if (curAov) renderer.setAOVMode?.(curAov);
  if (opts.environment) renderer.setEnvironment?.(opts.environment);

  const aspect = () => size.backingW / Math.max(1, size.backingH);
  const fwdV = (fn) => (...a) => { if (!disposed) { dirty = true; renderer[fn]?.(...a); } };
  const fwdB = (fn) => (...a) => (disposed ? false : (dirty = true, typeof renderer[fn] === 'function' ? renderer[fn](...a) : false));
  const fwdP = (fn) => (...a) => (!disposed && typeof renderer[fn] === 'function' ? (dirty = true, renderer[fn](...a)) : null);

  const handle = {
    backend: activeBackend,
    get canvas() { return canvas; },
    capabilities() {
      const base = renderer.capabilities?.() ?? { backend: activeBackend, computePasses: activeBackend === 'webgpu', aovModes: [...AOV_HOTKEY_MODES] };
      return { ...base, fallbackHistory: [...errs] };
    },
    async setScene(next, scOpts = {}) {
      if (disposed) return null;
      const res = typeof next === 'function' ? await next(handle) : await next;
      if (disposed) return null;
      curScene = res ?? null;
      if (typeof renderer.setScene === 'function') await renderer.setScene(curScene);
      const af = scOpts.autoFrame ?? (opts.autoFrame !== false && !(opts.camera?.eye && opts.camera?.target));
      if (curScene && af) camera.frameBounds(curScene, scOpts.padding ?? 1.25, { aspect: aspect() });
      dirty = true; return curScene;
    },
    updateMaterial: fwdB('updateMaterial'),
    updateTransform: fwdB('updateTransform'),
    updateObjectTransform: fwdB('updateTransform'),
    updateLights: fwdV('updateLights'),
    setLights: fwdV('setLights'),
    whenTexturesReady() { return disposed || !renderer.whenTexturesReady ? Promise.resolve() : renderer.whenTexturesReady().then(() => { dirty = true; }); },
    whenHdriReady() { return disposed || !renderer.whenHdriReady ? Promise.resolve() : renderer.whenHdriReady().then(() => { dirty = true; }); },
    setHDRI(src, hOpts) { if (disposed || !renderer.setHDRI) return Promise.resolve(null); dirty = true; return renderer.setHDRI(src, hOpts).then((r) => { dirty = true; return r; }); },
    setTAA(en) { if (disposed || !renderer.setTAA) return Promise.resolve(); dirty = true; return renderer.setTAA(en); },
    setSSR(en, st) { if (disposed || !renderer.setSSR) return Promise.resolve(); dirty = true; return renderer.setSSR(en, st); },
    resetTAA: fwdV('resetTAA'),
    getMainSceneBindGroupLayout() { return renderer.getMainSceneBindGroupLayout?.() ?? null; },
    getMainSceneBindGroup() { return renderer.getMainSceneBindGroup?.() ?? null; },
    getFrameBuffer() { return renderer.getFrameBuffer?.() ?? null; },
    getMsaaCount() { return renderer.getMsaaCount?.() ?? 1; },
    requestDepthResolve(en = true) { renderer.requestDepthResolve?.(en); },
    getResolvedDepthView() { return renderer.getResolvedDepthView?.() ?? null; },
    getPrevViewProj() { return renderer.getPrevViewProj?.() ?? null; },
    hasValidPrevDepth() { return renderer.hasValidPrevDepth?.() ?? false; },
    expandShadowBounds: fwdV('expandShadowBounds'),
    updateSkinMatrices: fwdB('updateSkinMatrices'),
    updateMorphWeights: fwdB('updateMorphWeights'),
    async runGpuBenchmark(frames = 120) {
      if (disposed) return { frames: 0, wallMsPerFrame: 0, uncappedFps: 0 };
      const cs = camera.getCameraState(aspect());
      if (typeof renderer.runGpuBenchmark === 'function') return renderer.runGpuBenchmark(frames, cs);
      const n = Math.max(1, Number(frames) | 0), t0 = performance.now();
      for (let i = 0; i < n; i++) renderer.render?.(cs, elapsed + i / 60);
      renderer.gl?.finish?.();
      const ms = Math.max(0.001, performance.now() - t0), w = ms / n;
      return { frames: n, totalMs: Number(ms.toFixed(2)), wallMsPerFrame: Number(w.toFixed(3)), uncappedFps: Number((1000 / w).toFixed(1)) };
    },
    setEnvironment: fwdV('setEnvironment'),
    setAOVMode(mode) {
      if (disposed) return;
      curAov = typeof mode === 'number' ? (AOV_HOTKEY_MODES[mode] ?? 'beauty') : String(mode);
      renderer.setAOVMode?.(curAov); dirty = true; opts.onAovChange?.(curAov);
    },
    addComputePass: fwdP('addComputePass'),
    addRenderPass: fwdP('addRenderPass'),
    addShadowPass: fwdP('addShadowPass'),
    removeCustomPass: fwdV('removeCustomPass'),
    clearCustomPasses: fwdV('clearCustomPasses'),
    frame(bOrP = null, pad = 1.25) {
      if (disposed) return null;
      const st = camera.frameBounds(typeof bOrP === 'number' ? curScene : (bOrP || curScene), typeof bOrP === 'number' ? bOrP : pad, { aspect: aspect() });
      dirty = true; return st;
    },
    getCamera() { return camera.getCameraState(aspect()); },
    setCamera(pose, pOpts = {}) { if (disposed) return null; camera.setPose(pose, pOpts); dirty = true; return camera.getCameraState(aspect()); },
    getTelemetry() {
      return { ...(renderer.getTelemetry?.() ?? {}), backend: activeBackend, quality: qKey, aovMode: curAov, width: size.backingW, height: size.backingH, dpr: size.dpr, paused: !(vis && docVis), reducedMotion: camera.reducedMotion };
    },
    async capturePNG(cOpts = {}) {
      if (disposed) return new Uint8Array(0);
      const cs = camera.getCameraState(aspect());
      if (activeBackend !== 'software' && !cOpts.useSoftware) {
        renderer.render?.(cs, elapsed);
        const bytes = await canvasToPng(canvas); if (bytes) return bytes;
      }
      const { renderSoftware, encodePNG } = await import('./software.mjs');
      const r = renderSoftware(curScene, cs, { width: cOpts.width ?? size.backingW, height: cOpts.height ?? size.backingH, aov: cOpts.aov ?? curAov, time: elapsed });
      return encodePNG(r.rgba, r.width, r.height);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      if (rafId && typeof cancelAnimationFrame === 'function') { cancelAnimationFrame(rafId); rafId = 0; }
      if (resizeTimer) { clearTimeout(resizeTimer); resizeTimer = 0; }
      ro?.disconnect(); io?.disconnect();
      if (onWR && typeof window !== 'undefined') window.removeEventListener('resize', onWR);
      if (onVC && typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVC);
      camera.dispose(); renderer.dispose?.();
      if (ownsCanvas && canvas?.parentNode) canvas.parentNode.removeChild(canvas);
      curScene = null;
    },
  };

  if (opts.interactive !== false) {
    camera.attach(canvas, {
      onChange() { dirty = true; },
      async onClick(info) {
        if (disposed || typeof renderer.pickAt !== 'function') return;
        try { opts.onPick?.(await renderer.pickAt(info.x * size.dpr, info.y * size.dpr, camera.getCameraState(aspect()))); }
        catch (e) { if (opts.debug) console?.debug?.('[Gelatin4] pickAt:', e); }
      },
      onAovHotkey(m) { handle.setAOVMode(m); },
    });
  } else if (canvas?.style) {
    canvas.style.touchAction = 'pan-y';
  }

  let resizeTimer = 0;
  const commitResize = () => {
    resizeTimer = 0;
    if (disposed) return;
    const nx = measure();
    if (opts.ignoreAddressBarResize && nx.cssW === size.cssW && Math.abs(nx.cssH - size.cssH) < 130 && nx.dpr === size.dpr) return;
    if (nx.backingW !== size.backingW || nx.backingH !== size.backingH || nx.dpr !== size.dpr) {
      size = nx; renderer.resize(size.backingW, size.backingH, size.dpr); dirty = true;
    }
  };
  const applyResize = () => {
    if (disposed) return;
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(commitResize, opts.resizeDebounceMs ?? 120);
  };
  let ro = null, onWR = null, io = null, onVC = null;
  if (typeof ResizeObserver !== 'undefined') { ro = new ResizeObserver(applyResize); ro.observe(host); }
  else if (typeof window !== 'undefined') { onWR = applyResize; window.addEventListener('resize', onWR); }

  const wake = (wasPaused) => { if (wasPaused && vis && docVis) { lastMs = 0; dirty = true; schedule(); } };
  if (opts.pauseWhenHidden !== false && typeof IntersectionObserver !== 'undefined') {
    io = new IntersectionObserver((es) => { const wp = !(vis && docVis); vis = es[es.length - 1]?.isIntersecting ?? true; wake(wp); }, { threshold: 0.01 });
    io.observe(host);
  }
  if (opts.pauseWhenHidden !== false && typeof document !== 'undefined') {
    onVC = () => { const wp = !(vis && docVis); docVis = !document.hidden; wake(wp); };
    document.addEventListener('visibilitychange', onVC);
  }

  if (sceneOrFactory != null) await handle.setScene(sceneOrFactory);
  opts.onBackendSelected?.(activeBackend, handle.capabilities());

  const isAnim = typeof opts.onTick === 'function' || opts.continuous !== false;
  const tick = (now) => {
    rafId = 0; if (disposed || !(vis && docVis)) return;
    const dt = lastMs > 0 ? Math.min(0.1, Math.max(0, (now - lastMs) / 1000)) : 1 / 60;
    lastMs = now; if (!camera.reducedMotion) elapsed += dt;
    const moved = camera.update(dt);
    if (typeof opts.onTick === 'function') { opts.onTick(dt, elapsed, handle); dirty = true; }
    if (activeBackend === 'software' ? (dirty || moved || typeof opts.onTick === 'function') : (dirty || moved || (isAnim && !camera.reducedMotion))) {
      renderer.render(camera.getCameraState(aspect()), elapsed); dirty = false;
    }
    schedule();
  };
  const schedule = () => { if (!disposed && !rafId && vis && docVis && typeof requestAnimationFrame === 'function') rafId = requestAnimationFrame(tick); };

  if (!disposed) { renderer.render(camera.getCameraState(aspect()), elapsed); dirty = false; schedule(); }
  return handle;
}

async function loadSceneSrc(src) {
  const s = String(src || '').trim(); if (!s) return null;
  if (/\.json(\?|#|$)/i.test(s)) { const r = await fetch(s); if (!r.ok) throw new Error(`Fetch "${s}" (${r.status})`); return r.json(); }
  const url = typeof window !== 'undefined' && window.location ? new URL(s, window.location.href).href : s;
  const m = await import(/* @vite-ignore */ url);
  return m.default ?? m.buildScene ?? m.createScene ?? m.scene ?? m;
}

let cachedEl = null;

export function defineGelatinElement(tagName = 'gelatin-viewer') {
  if (typeof HTMLElement === 'undefined' || typeof customElements === 'undefined') return null;
  const ex = customElements.get(tagName); if (ex) return ex;
  if (!cachedEl) {
    cachedEl = class GelatinViewerElement extends HTMLElement {
      static get observedAttributes() { return ['src', 'aov', 'quality', 'reduced-motion', 'backend', 'environment']; }
      constructor() {
        super(); this._v = null; this._ps = null; this._tk = 0;
        const sh = this.attachShadow({ mode: 'open' });
        sh.innerHTML = `<style>:host{display:block;position:relative;width:100%;height:100%;min-height:200px;overflow:hidden;contain:layout style size;background:#0d1016}.stage{width:100%;height:100%;position:relative;outline:none}:host(:focus-within) .stage{outline:2px solid #58a6ff;outline-offset:-2px}.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}</style><div class="stage" part="stage" role="application" aria-roledescription="3D viewport" aria-label="Gelatin 4 interactive 3D viewer"></div><div class="sr-only" aria-live="polite"></div>`;
        this._st = sh.querySelector('.stage'); this._lr = sh.querySelector('.sr-only');
      }
      get viewer() { return this._v; }
      _ann(t) { if (this._lr) this._lr.textContent = t; }
      _em(n, detail) { this.dispatchEvent(new CustomEvent(n, { detail, bubbles: true, composed: true })); }
      async connectedCallback() {
        if (!this.hasAttribute('role')) this.setAttribute('role', 'region');
        if (!this.hasAttribute('aria-label')) this.setAttribute('aria-label', '3D Viewport');
        await this._mount();
      }
      async _mount() {
        const tk = ++this._tk; this._v?.dispose(); this._v = null;
        const src = this.getAttribute('src'), rm = this.hasAttribute('reduced-motion') ? ['', 'true', '1', 'reduce'].includes(this.getAttribute('reduced-motion')) : undefined;
        let sc = this._ps;
        if (!sc && src) { try { sc = await loadSceneSrc(src); } catch (e) { if (tk === this._tk) this._em('gelatin-error', { error: e, phase: 'load', src }); return; } }
        if (tk !== this._tk) return;
        try {
          const h = await mountViewer(this._st, sc, {
            preferredBackend: this.getAttribute('backend') || 'auto', quality: this.getAttribute('quality') || 'high',
            aov: this.getAttribute('aov') || 'beauty', environment: this.getAttribute('environment') || undefined,
            reducedMotion: rm, ariaLabel: this.getAttribute('aria-label') || 'Gelatin 4 interactive 3D scene',
            onPick: (p) => { if (p) this._ann(`Selected ${p.name || p.id}`); this._em('gelatin-pick', p); },
            onAovChange: (m) => { this._ann(`View mode: ${m}`); this._em('gelatin-aov-change', { aov: m }); },
          });
          if (tk !== this._tk) { h.dispose(); return; }
          this._v = h; this._em('gelatin-ready', { backend: h.backend, capabilities: h.capabilities() });
        } catch (e) { if (tk === this._tk) this._em('gelatin-error', { error: e, phase: 'mount' }); }
      }
      async attributeChangedCallback(name, o, n) {
        if (o === n || !this.isConnected) return;
        if (name === 'aov' && this._v) this._v.setAOVMode(n || 'beauty');
        else if (name === 'environment' && this._v && n) this._v.setEnvironment(n);
        else if (name === 'src') {
          if (!this._v) await this._mount();
          else { const tk = this._tk; try { const s = await loadSceneSrc(n); if (tk === this._tk && this._v) await this._v.setScene(s); } catch (e) { this._em('gelatin-error', { error: e, phase: 'load', src: n }); } }
        } else if (name === 'quality' || name === 'reduced-motion' || name === 'backend') await this._mount();
      }
      setScene(s, o) { this._ps = s; return this._v ? this._v.setScene(s, o) : Promise.resolve(null); }
      setAOVMode(m) { this.setAttribute('aov', String(m)); }
      frame(b, p) { return this._v?.frame(b, p) ?? null; }
      capturePNG(o) { return this._v ? this._v.capturePNG(o) : Promise.resolve(new Uint8Array(0)); }
      disconnectedCallback() { this._tk++; this._v?.dispose(); this._v = null; }
    };
  }
  customElements.define(tagName, cachedEl); return cachedEl;
}
