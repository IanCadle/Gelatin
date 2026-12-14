// @gelatin/engine/viewer/viewer-io — Lazy-loaded PNG encoding, software PNG capture, WebGL 2 TDR fallback, and <gelatin-viewer> mount helpers
import { encodePNG, warnOnce } from '../core/index.mjs';

export async function canvasPng(copy) {
  const blob = await (copy.convertToBlob ? copy.convertToBlob({ type: 'image/png' }) : new Promise((done) => { copy.toBlob(done, 'image/png'); }));
  if (!blob) throw new Error('the browser could not encode the picture');
  return new Uint8Array(await blob.arrayBuffer());
}

export async function captureViewerPng(ctx, o) {
  if (!ctx.isDisposed()) await ctx.whenTexturesReady();
  if (ctx.isDisposed()) throw new Error('[Gelatin4] capturePNG: the viewer is disposed.');
  ctx.commitResize();
  const size = ctx.size(), width = Math.max(1, Math.round(o.width || size.backingW)), height = Math.max(1, Math.round(o.height || size.backingH));
  const aov = ctx.aov(), mode = (o.aov !== undefined && ctx.readAov(o.aov)) || aov, state = ctx.cameraState(width / height);
  let reason = null;
  if (ctx.backend() !== 'software' && !o.useSoftware) {
    const resized = width !== size.backingW || height !== size.backingH;
    let copy = null;
    if (resized) ctx.resize(width, height);
    if (mode !== aov) ctx.setAov(mode);
    try {
      if (!ctx.render(width, height)) reason = ctx.whyNotDrawn(); else copy = ctx.copyCanvas(width, height);
    } catch (e) { reason = e.message; }
    if (mode !== aov) ctx.setAov(aov);
    if (resized) ctx.restoreSize();
    if (resized || mode !== aov) ctx.draw();
    if (copy) try { return Object.assign(await canvasPng(copy), { backend: ctx.backend() }); } catch (e) { reason = e.message; }
    warnOnce(`capturePNG: ${reason}; the picture is drawn in software instead.`);
  }
  const { renderSoftware } = await import('./software.mjs');
  const r = renderSoftware(ctx.scene(), state, { width, height, aov: mode, time: ctx.elapsed(), environment: ctx.environment() });
  return Object.assign(encodePNG(r.rgba, r.width, r.height), { backend: 'software', ...(reason ? { reason } : {}) });
}

async function readSceneJson(json) {
  if (!json || Array.isArray(json) || json.objects) return json;
  const { isIRDocument, materializeIRToScene } = await import('../ir/index.mjs');
  return isIRDocument(json) ? materializeIRToScene(json) : json;
}

export async function loadSceneSrc(src) {
  const s = String(src || '').trim(); if (!s) return null;
  if (/\.json(\?|#|$)/i.test(s)) { const r = await fetch(s); if (!r.ok) throw new Error(`Fetch "${s}" (${r.status})`); return readSceneJson(await r.json()); }
  const url = typeof window !== 'undefined' && window.location ? new URL(s, window.location.href).href : s;
  const m = await import(/* @vite-ignore */ url);
  return m.default ?? m.buildScene ?? m.createScene ?? m.scene ?? m;
}

export function buildReferenceGrid(gridOpt) {
  const c = typeof gridOpt === 'object' && gridOpt ? gridOpt : {}, sz = Math.max(2, Number(c.size) || 20), st = Math.max(0.1, Number(c.step) || 1);
  const y = Number.isFinite(Number(c.y)) ? Number(c.y) : 0, h = sz * 0.5, n = Math.floor(sz / st), pts = [];
  for (let i = 0; i <= n; i++) { const v = -h + i * st; pts.push(v, y, -h, v, y, h, -h, y, v, h, y, v); }
  const positions = Float32Array.from(pts);
  return { id: '__gelatin_grid__', name: 'Reference Grid', mesh: { positions, indices: Uint32Array.from({ length: positions.length / 3 }, (_, i) => i), topology: 'line-list' }, material: { color: c.color ?? '#4a5568', unlit: true }, castShadow: false, receiveShadow: false };
}

export async function advanceViewer(ctx, seconds, o) {
  const { maxStep = 0, waitGpu = true, resumeRealtime = false } = o;
  if (ctx.isDisposed()) return ctx.result(false);
  ctx.commitResize();
  ctx.setStepped(!resumeRealtime);
  const total = Math.max(0, Number(seconds) || 0), steps = maxStep > 0 && total > maxStep ? Math.ceil(total / maxStep) : 1;
  for (let s = 0; s < steps; s++) ctx.step(total / steps);
  const rendered = ctx.draw();
  if (waitGpu) await ctx.waitGpu();
  return ctx.result(rendered);
}

export async function runViewerBenchmark(ctx, frameCount) {
  const n = Math.max(1, Number(frameCount) | 0);
  if (ctx.isDisposed()) return { frames: 0, totalMs: 0, wallMsPerFrame: 0, uncappedFps: 0 };
  const r = ctx.renderer();
  if (r.runGpuBenchmark) return r.runGpuBenchmark(n, ctx.view());
  const start = performance.now();
  for (let i = 0; i < n; i++) r.render(ctx.view(), ctx.elapsed() + i / 60, { force: true });
  r.gl?.finish?.();
  const ms = Math.max(0.001, performance.now() - start);
  return { frames: n, totalMs: Number(ms.toFixed(2)), wallMsPerFrame: Number((ms / n).toFixed(3)), uncappedFps: Number(((1000 * n) / ms).toFixed(1)) };
}

export async function switchToWebGl2(ctx) {
  if (ctx.isDisposed() || ctx.getBackend() !== 'webgpu') return;
  try {
    const canvas = ctx.swapCanvas();
    const glRenderer = new (await import('./webgl2.mjs')).WebGl2FallbackRenderer(canvas, ctx.rendererOptions);
    await glRenderer.init(canvas);
    if (ctx.isDisposed()) { glRenderer.dispose(); return; }
    ctx.commitFallback(glRenderer);
  } catch (err) {
    ctx.note(`Automatic WebGL 2 fallback failed after WebGPU device loss: ${err?.message ?? err}`);
  }
}

export async function pickViewer(ctx, x, y, space) {
  const k = space === 'css' ? ctx.dpr() : 1, px = x * k, py = y * k;
  const unknown = () => ({ hit: false, pickId: 0, id: null, objectId: null, name: null, layer: null, objectIndex: -1, x: Math.floor(px), y: Math.floor(py), reason: ctx.whyNotDrawn() });
  if (ctx.isDisposed()) return unknown();
  if (!Number.isFinite(px + py)) return { ...unknown(), reason: 'x and y are not numbers' };
  ctx.commitResize();
  if (ctx.isDirty() && !ctx.draw()) return unknown();
  if (!ctx.hasViews()) return ctx.pickMain(px, py);
  const all = ctx.panes(), i = all.findLastIndex(({ box: [x0, y0, w, h] }) => px >= x0 && py >= y0 && px < x0 + w && py < y0 + h);
  if (i < 0) return { ...unknown(), reason: 'no view covers this pixel' };
  const { box, state } = all[i];
  ctx.beginPick();
  try {
    if (!ctx.renderView(state, box)) return unknown();
    const hit = await ctx.pickView(px, py, box, state);
    return { ...hit, x: Math.floor(px), y: Math.floor(py), view: i };
  } finally { ctx.endPick(); }
}

export function flushElResolvers(st, winSeq, result) {
  const list = st.psResolvers;
  st.psResolvers = [];
  for (const item of list) item.resolve(item.seq === winSeq ? result : null);
}

export async function mountGelatinEl(el, st, mountViewer) {
  const tk = ++st.tk; st.v?.dispose(); st.v = null;
  const emit = (n, detail) => el.dispatchEvent(new CustomEvent(n, { detail, bubbles: true, composed: true }));
  const ann = (t) => { if (st.lr) st.lr.textContent = t; };
  const src = el.getAttribute('src'), rm = el.hasAttribute('reduced-motion') ? ['', 'true', '1', 'reduce'].includes(el.getAttribute('reduced-motion')) : undefined;
  const startSeq = st.psSeq;
  let sc = st.ps;
  if (!sc && src) { try { sc = await loadSceneSrc(src); } catch (e) { if (tk === st.tk) emit('gelatin-error', { error: e, phase: 'load', src }); return; } }
  if (tk !== st.tk || !el.isConnected) return;
  try {
    const h = await mountViewer(st.st, sc, {
      preferredBackend: el.getAttribute('backend') || 'auto', quality: el.getAttribute('quality') || 'auto',
      aov: el.getAttribute('aov') || 'beauty', environment: el.getAttribute('environment') || undefined,
      reducedMotion: rm, ariaLabel: el.getAttribute('aria-label') || 'Gelatin 4 interactive 3D scene',
      onPick: (p) => { ann(p ? `Selected ${p.name || p.id}` : ''); emit('gelatin-pick', p); },
      onAovChange: (m) => { ann(`View mode: ${m}`); emit('gelatin-aov-change', { aov: m }); },
    });
    if (tk !== st.tk || !el.isConnected) { h.dispose(); return; }
    st.v = h;
    if (st.psSeq !== startSeq) {
      const latestSeq = st.psSeq, applied = await h.setScene(st.ps, st.psOpts);
      if (tk !== st.tk || !el.isConnected) { flushElResolvers(st, -1, null); return; }
      flushElResolvers(st, latestSeq, applied);
    } else if (st.psResolvers.length > 0) flushElResolvers(st, startSeq, sc);
    if (st.pendingEnv !== undefined) { h.setEnvironment(st.pendingEnv); st.pendingEnv = undefined; }
    if (st.pendingAov !== undefined) { h.setAOVMode(st.pendingAov); st.pendingAov = undefined; }
    if (st.pendingCam !== undefined) { h.setCamera(st.pendingCam.pose, st.pendingCam.opts); st.pendingCam = undefined; }
    emit('gelatin-ready', { backend: h.backend, capabilities: h.capabilities() });
  } catch (e) {
    flushElResolvers(st, -1, null);
    if (tk === st.tk) emit('gelatin-error', { error: e, phase: 'mount' });
  }
}

export async function handleGelatinAttr(el, st, name, n, mountViewer) {
  if (name === 'aov') { if (st.v) st.v.setAOVMode(n || 'beauty'); else st.pendingAov = n || 'beauty'; }
  else if (name === 'environment' && n) { if (st.v) st.v.setEnvironment(n); else st.pendingEnv = n; }
  else if (name === 'src') {
    if (!st.v) await mountGelatinEl(el, st, mountViewer);
    else {
      const tk = st.tk;
      try { const s = await loadSceneSrc(n); if (tk === st.tk && st.v) await st.v.setScene(s); }
      catch (e) { el.dispatchEvent(new CustomEvent('gelatin-error', { detail: { error: e, phase: 'load', src: n }, bubbles: true, composed: true })); }
    }
  } else if (name === 'quality' || name === 'reduced-motion' || name === 'backend') await mountGelatinEl(el, st, mountViewer);
}
