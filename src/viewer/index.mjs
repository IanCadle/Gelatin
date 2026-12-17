// @gelatin/engine/viewer — `mountViewer`: unified WebGPU -> WebGL 2 -> Software viewer with AbortSignal,
// adapter/TBDR quality:'auto' tiering, Dynamic Resolution Scaling (DRS), optional reference grid,
// inside-solid camera diagnostic warning, WebGL 2 permanent-TDR fallback, and `<gelatin-viewer>` element.
export { OrbitCameraController } from './camera.mjs';

const viewerIo = () => import('./viewer-io.mjs');
const backendLoaders = {
  webgpu: () => import('../gpu/renderer.mjs'),
  webgl2: () => import('./webgl2.mjs'),
  software: () => import('./software.mjs'),
};

function makeAbortError(reason) {
  if (reason instanceof Error && reason.name === 'AbortError') return reason;
  return Object.assign(new Error(typeof reason === 'string' && reason ? reason : 'mountViewer was aborted'), { name: 'AbortError' });
}

function resolveContainer(c) {
  if (!c) throw new Error('mountViewer requires a container');
  if (typeof c !== 'string') return c;
  if (typeof document === 'undefined') throw new Error(`No DOM for "${c}"`);
  const el = document.querySelector(c);
  if (!el) throw new Error(`Container not found: "${c}"`);
  return el;
}

/**
 * Show a scene in `container` (an element, a canvas or a CSS selector). Supports `signal` (AbortSignal for React StrictMode),
 * `quality: 'auto'` TBDR tiering, Dynamic Resolution Scaling (`drs`), optional reference `grid`, and automatic WebGL 2 fallback.
 */
export async function mountViewer(container, sceneOrFactory = null, opts = {}) {
  const signal = opts.signal ?? null;
  if (signal?.aborted) throw makeAbortError(signal.reason);
  const host = resolveContainer(container);
  const { mountViewerImpl } = await viewerIo();
  return mountViewerImpl(host, sceneOrFactory, opts, backendLoaders);
}

let cachedEl = null;

export function defineGelatinElement(tagName = 'gelatin-viewer') {
  if (typeof HTMLElement === 'undefined' || typeof customElements === 'undefined') return null;
  const ex = customElements.get(tagName); if (ex) return ex;
  if (!cachedEl) {
    cachedEl = class GelatinViewerElement extends HTMLElement {
      static get observedAttributes() { return ['src', 'aov', 'quality', 'reduced-motion', 'backend', 'environment']; }
      constructor() {
        super();
        const sh = this.attachShadow({ mode: 'open' });
        sh.innerHTML = `<div class="stage" part="stage" role="application" aria-roledescription="3D viewport" aria-label="Gelatin interactive 3D viewer"></div><div class="sr-only" aria-live="polite"></div>`;
        this._s = { v: null, ps: null, psOpts: undefined, psSeq: 0, psResolvers: [], pendingEnv: undefined, pendingCam: undefined, pendingAov: undefined, tk: 0, sh, styled: false, st: sh.querySelector('.stage'), lr: sh.querySelector('.sr-only') };
      }
      get viewer() { return this._s.v; }
      async connectedCallback() {
        if (!this.hasAttribute('role')) this.setAttribute('role', 'region');
        if (!this.hasAttribute('aria-label')) this.setAttribute('aria-label', '3D Viewport');
        await (await viewerIo()).mountGelatinEl(this, this._s, mountViewer);
      }
      async attributeChangedCallback(name, o, n) {
        if (o === n || !this.isConnected) return;
        await (await viewerIo()).handleGelatinAttr(this, this._s, name, n, mountViewer);
      }
      setScene(s, o) {
        const st = this._s; st.ps = s; st.psOpts = o; const seq = ++st.psSeq;
        if (st.v) return st.v.setScene(s, o);
        return new Promise((resolve) => { for (const p of st.psResolvers) p.resolve(null); st.psResolvers = [{ seq, resolve }]; });
      }
      setEnvironment(e) { if (this._s.v) this._s.v.setEnvironment(e); else this._s.pendingEnv = e; }
      setCamera(pose, opts) { if (this._s.v) return this._s.v.setCamera(pose, opts); this._s.pendingCam = { pose, opts }; return null; }
      setAOVMode(m) {
        if (this._s.v) { const ok = this._s.v.setAOVMode(m); if (ok) this.setAttribute('aov', String(m)); return ok; }
        this._s.pendingAov = m; this.setAttribute('aov', String(m)); return true;
      }
      frame(b, p) { return this._s.v?.frame(b, p) ?? null; }
      capturePNG(o) { return this._s.v ? this._s.v.capturePNG(o) : Promise.reject(new Error('[Gelatin] capturePNG: the <gelatin-viewer> is not ready; wait for "gelatin-ready".')); }
      disconnectedCallback() {
        const st = this._s; st.tk++;
        for (const p of st.psResolvers) p.resolve(null);
        st.psResolvers = []; st.v?.dispose(); st.v = null;
      }
    };
  }
  customElements.define(tagName, cachedEl); return cachedEl;
}
