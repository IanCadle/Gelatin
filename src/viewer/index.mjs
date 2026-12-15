// @gelatin/engine/viewer — `mountViewer`: unified WebGPU -> WebGL 2 -> Software viewer with AbortSignal,
// adapter/TBDR quality:'auto' tiering, Dynamic Resolution Scaling (DRS), optional reference grid,
// inside-solid camera diagnostic warning, WebGL 2 permanent-TDR fallback, and `<gelatin-viewer>` element.
import {
  ANYTHING, computeBounds, didYouMean, entryTransform, ENVIRONMENT_KEYS, findObject, MATERIAL_KEYS, numberFrom,
  oneOf as oneOfRule, readLight, readOptions, REMOVED_ENVIRONMENT_KEYS, REMOVED_MATERIAL_KEYS, resolveUniquePickId, timeOfDayPatch, transformBounds, vec3, warnOnce, warnUnknownKeys,
} from '../core/index.mjs';
import { FrameTimes } from '../gpu/frame-times.mjs';
import { OrbitCameraController, AOV_HOTKEY_MODES } from './camera.mjs';

const software = () => import('./software.mjs');
const viewerIo = () => import('./viewer-io.mjs');

export { OrbitCameraController } from './camera.mjs';

// Note: mobile TBDR keeps shadows + SSAO enabled (Bar 3 Iso-Quality) while avoiding 4x MSAA + SSGI thermal blowup!
const PROFILES = {
  mobile: { maxDpr: 1.5, shadowSize: 1024, msaa: 1, ssao: true, ssgi: false, shadows: true, pbrTexSize: 512, softwareMaxDim: 320, drs: true },
  low: { maxDpr: 1, shadowSize: 512, msaa: 1, ssao: false, ssgi: false, shadows: false, pbrTexSize: 256, softwareMaxDim: 320, drs: false },
  medium: { maxDpr: 1.5, shadowSize: 1024, msaa: 1, ssao: true, ssgi: false, shadows: true, softwareMaxDim: 480, drs: false },
  high: { maxDpr: 2, shadowSize: 1536, softwareMaxDim: 640, drs: false },
  cinema: { maxDpr: 2, shadowSize: 2048, softwareMaxDim: 640, drs: false },
};
const VALID_QUALITIES = ['auto', ...Object.keys(PROFILES)];

const RENDERER_OPTIONS = [
  'environment', 'antialias', 'powerPreference', 'extraFieldMaterials', 'msaa', 'ssao', 'ssgi', 'ssr', 'taa', 'shadows', 'shadowSize', 'pbrTexSize',
  'pbrLayers', 'preserveDrawingBuffer', 'prewarmPipelines', 'gpu', 'alphaMode', 'forceBaseline', 'gpuCull', 'recoveryBackoffMs', 'maxFieldPipelines',
  'gi', 'rvt', 'atmosphere', 'swRaster', 'floatingOrigin',
];
const MOUNT_OPTIONS = /* @__PURE__ */ new Set([
  ...RENDERER_OPTIONS, 'preferredBackend', 'strictBackend', 'quality', 'maxDpr', 'aov', 'interactive', 'ignoreAddressBarResize', 'resizeDebounceMs',
  'softwareMaxDim', 'camera', 'autoFrame', 'continuous', 'pauseWhenHidden', 'reducedMotion', 'ariaLabel', 'debug',
  'onPick', 'onAovChange', 'onBackendSelected', 'onTick', 'onDeviceLost', 'onDeviceRestored', 'onDeviceLostPermanent',
  'signal', 'drs', 'targetFrameMs', 'grid',
]);

function detectAutoQuality(info = null) {
  const ua = typeof navigator !== 'undefined' ? String(navigator.userAgent || '') : '';
  const desc = info ? `${info.vendor || ''} ${info.architecture || ''} ${info.device || ''} ${info.description || ''}` : '';
  if (/mali|adreno|powervr|imgtec|apple-gpu-mobile/i.test(desc) || /Mobi|Android|iPhone|iPad|iPod|Mobile/i.test(ua)) return 'mobile';
  if (/swiftshader|llvmpipe|software|warp/i.test(desc) || (typeof navigator !== 'undefined' && navigator.deviceMemory > 0 && navigator.deviceMemory <= 4)) return 'medium';
  return 'high';
}

function makeAbortError(reason) {
  if (reason instanceof Error && reason.name === 'AbortError') return reason;
  return Object.assign(new Error(typeof reason === 'string' && reason ? reason : 'mountViewer was aborted'), { name: 'AbortError' });
}

/** Easing curves for `viewer.flyTo()`. */
const FLY_EASINGS = /* @__PURE__ */ Object.freeze({
  linear: (t) => t,
  quadInOut: (t) => (t < 0.5 ? 2 * t * t : 1 - ((-2 * t + 2) ** 2) / 2),
  cubicOut: (t) => 1 - (1 - t) ** 3,
  cubicInOut: (t) => (t < 0.5 ? 4 * t * t * t : 1 - ((-2 * t + 2) ** 3) / 2),
  expoOut: (t) => (t >= 1 ? 1 : 1 - (2 ** (-10 * t))),
});

/** The settings of each call of the viewer, see readOptions(). */
const SETTINGS = /* @__PURE__ */ (() => {
  const space = oneOfRule(['backing', 'css']), pixels = numberFrom(1), view = numberFrom(0);
  return {
    setScene: { autoFrame: ANYTHING, padding: numberFrom(0.01) }, pickAt: { space }, project: { space, view }, inspect: { samplePixels: ANYTHING },
    setHDRI: { intensity: numberFrom(0), rotation: numberFrom(), background: ANYTHING, size: ANYTHING }, drawLines: { color: ANYTHING, closed: ANYTHING, pairs: ANYTHING },
    renderToTexture: { width: pixels, height: pixels, texture: ANYTHING }, advance: { maxStep: numberFrom(0), waitGpu: ANYTHING, resumeRealtime: ANYTHING },
    capturePNG: { width: pixels, height: pixels, aov: ANYTHING, useSoftware: ANYTHING }, setViews: { rect: ANYTHING, camera: ANYTHING },
    flyTo: { duration: numberFrom(0), easing: ANYTHING, saveHome: ANYTHING },
  };
})();

function readScene(input) {
  const raw = input ?? {};
  let scene = raw;
  if (Array.isArray(raw)) scene = { objects: raw };
  else if (raw.positions) scene = { objects: [{ id: raw.id ?? 'mesh_0', mesh: raw }] };
  if (scene.objects && !scene.objects.every(Boolean)) scene.objects = scene.objects.filter(Boolean);
  const objects = (scene.objects ??= []), used = new Set(objects.map((o) => o.pickId));
  scene.materials ??= [];
  objects.forEach((o, i) => {
    if (o.id != null && o.pickId != null) return;
    const id = String(o.id ?? `obj_${i}`), pickId = o.pickId ?? resolveUniquePickId(id, used);
    if (Object.isExtensible(o)) Object.assign(o, { id, pickId }); else objects[i] = { ...o, id, pickId };
  });
  return scene;
}

function resolveContainer(c) {
  if (!c) throw new Error('mountViewer requires a container');
  if (typeof c !== 'string') return c;
  if (typeof document === 'undefined') throw new Error(`No DOM for "${c}"`);
  const el = document.querySelector(c);
  if (!el) throw new Error(`Container not found: "${c}"`);
  return el;
}

function makeCanvas(host, ariaLabel) {
  const c = document.createElement('canvas');
  Object.assign(c.style, { width: '100%', height: '100%', display: 'block', outline: 'none' });
  c.setAttribute('role', 'img'); c.setAttribute('aria-label', ariaLabel || 'Gelatin 4 interactive 3D scene'); c.setAttribute('tabindex', '0');
  host.appendChild(c); return c;
}

function copyCanvas(source, width, height) {
  const copy = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(width, height) : Object.assign(document.createElement('canvas'), { width, height });
  const ctx = copy.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, width, height);
  return { copy, ctx };
}

const round = (v, digits) => Number(v.toFixed(digits));

function worldBounds(o) {
  const local = o.mesh?.bounds ?? (o.mesh?.positions ? computeBounds(o.mesh.positions) : null);
  return local && transformBounds(local, worldMatrix(o));
}
const worldMatrix = (o) => entryTransform(o).matrix;

function findSolidContainingCamera(scene, [ex, ey, ez]) {
  for (const o of scene.objects ?? []) {
    if (o.visible === false || o.id === '__gelatin_grid__') continue;
    const mat = typeof o.material === 'object' ? o.material : scene.materials?.find((m) => m?.id === o.material);
    if ((o.layer ?? mat?.layer ?? 'opaque') !== 'opaque' || mat?.doubleSided || (mat?.transmission ?? 0) > 0.05 || (mat?.opacity ?? 1) < 0.99 || (o.topology ?? o.mesh?.topology ?? 'triangle-list') !== 'triangle-list') continue;
    const b = worldBounds(o);
    if (b && b.max[0] - b.min[0] >= 0.05 && b.max[1] - b.min[1] >= 0.05 && b.max[2] - b.min[2] >= 0.05 && ex > b.min[0] + 1e-3 && ex < b.max[0] - 1e-3 && ey > b.min[1] + 1e-3 && ey < b.max[1] - 1e-3 && ez > b.min[2] + 1e-3 && ez < b.max[2] - 1e-3) return o;
  }
  return null;
}

/**
 * Show a scene in `container` (an element, a canvas or a CSS selector). Supports `signal` (AbortSignal for React StrictMode),
 * `quality: 'auto'` TBDR tiering, Dynamic Resolution Scaling (`drs`), optional reference `grid`, and automatic WebGL 2 fallback.
 */
export async function mountViewer(container, sceneOrFactory = null, opts = {}) {
  const signal = opts.signal ?? null;
  if (signal?.aborted) throw makeAbortError(signal.reason);

  const host = resolveContainer(container), warnings = [];
  const note = (text) => { warnOnce(text); if (warnings.length < 50 && !warnings.includes(text)) warnings.push(text); };
  const checkKeys = (obj, keys, where, removed) => { warnUnknownKeys(obj, keys, (_code, text, key) => note(`${where}: "${key}" ${text}`), removed); };
  const read = (call, obj) => readOptions(obj, SETTINGS[call], call, null, note);
  const checkLights = (lights) => { if (Array.isArray(lights)) lights.forEach((light, i) => readLight(light, i, note)); else if (lights != null) note(`Lights must be a list, got ${typeof lights}.`); };
  const oneOf = (value, names, what) => {
    const found = names.find((n) => n.toLowerCase() === String(value).toLowerCase());
    if (found) return found;
    note(`Unknown ${what} "${value}" (valid: ${names.join(', ')}).${didYouMean(value, names)}`);
    return null;
  };
  const readAov = (mode) => (Number.isInteger(mode) && AOV_HOTKEY_MODES[mode]) || oneOf(mode, AOV_HOTKEY_MODES, 'AOV mode');

  checkKeys(opts, MOUNT_OPTIONS, 'mountViewer options');
  const requestedQuality = oneOf(opts.quality ?? 'auto', VALID_QUALITIES, 'quality') ?? 'auto';
  let quality = requestedQuality === 'auto' ? detectAutoQuality(null) : requestedQuality;
  let profile = PROFILES[quality];
  const wanted = oneOf(opts.preferredBackend ?? 'auto', ['auto', 'webgpu', 'webgl2', 'software'], 'preferredBackend') ?? 'auto';
  let aov = (opts.aov !== undefined && readAov(opts.aov)) || 'beauty';

  const ownsCanvas = !(typeof HTMLCanvasElement !== 'undefined' ? host instanceof HTMLCanvasElement : String(host.tagName || '').toUpperCase() === 'CANVAS');
  let canvas = ownsCanvas ? makeCanvas(host, opts.ariaLabel) : host;
  const maxDpr = Math.min(opts.maxDpr ?? profile.maxDpr, 2);
  const measure = () => {
    const r = host.getBoundingClientRect?.() ?? { width: canvas.width, height: canvas.height };
    const cssW = Math.max(1, Math.round(r.width || canvas.clientWidth || 640)), cssH = Math.max(1, Math.round(r.height || canvas.clientHeight || 480));
    const dpr = Math.max(1, Math.min((typeof window !== 'undefined' && window.devicePixelRatio) || 1, maxDpr));
    return { cssW, cssH, backingW: Math.max(1, Math.round(cssW * dpr)), backingH: Math.max(1, Math.round(cssH * dpr)), dpr };
  };
  let size = measure(); canvas.width = size.backingW; canvas.height = size.backingH;

  let dirty = true, disposed = false;
  let renderer = null, backend = null;
  let drsEnabled = opts.drs ?? profile.drs ?? false;
  let drsScale = 1.0, drsEmaMs = 0, drsCooldown = 0;
  const targetFrameMs = Math.max(4, Number(opts.targetFrameMs) || 16.7);

  const rendererOptions = Object.fromEntries(RENDERER_OPTIONS.map((k) => [k, opts[k] ?? profile[k]]).filter(([, v]) => v !== undefined));
  rendererOptions.onDeviceLost = (info) => { note(`The graphics card was lost: ${info?.reason ?? 'unknown reason'}.`); opts.onDeviceLost?.(info); };
  rendererOptions.onDeviceRestored = (info) => { dirty = true; opts.onDeviceRestored?.(info); schedule(); };
  rendererOptions.onNeedsFrame = () => { dirty = true; };

  const scaled = () => [Math.max(1, Math.round(size.backingW * drsScale)), Math.max(1, Math.round(size.backingH * drsScale))];
  let reattachCamera = null;
  if (!opts.strictBackend) {
    rendererOptions.onDeviceLostPermanent = (err) => {
      opts.onDeviceLostPermanent?.(err);
      return viewerIo().then(({ switchToWebGl2 }) => switchToWebGl2({
        isDisposed: () => disposed, getBackend: () => backend, note, rendererOptions: { ...rendererOptions, ownsCanvas },
        swapCanvas() {
          if (ownsCanvas) { const f = makeCanvas(host, opts.ariaLabel); f.width = canvas.width; f.height = canvas.height; canvas.replaceWith(f); canvas = f; }
          return canvas;
        },
        commitFallback(gl) {
          renderer?.dispose(); renderer = gl; backend = 'webgl2';
          reattachCamera?.();
          renderer.resize(...scaled(), size.dpr); renderer.setAOVMode(aov); renderer.setScene(scene);
          note('WebGPU remained unavailable after recovery retries; switched automatically to WebGL 2.');
          dirty = true; opts.onBackendSelected?.(backend, handle.capabilities()); draw(); schedule();
        },
      }));
    };
  } else if (opts.onDeviceLostPermanent) {
    rendererOptions.onDeviceLostPermanent = (err) => { opts.onDeviceLostPermanent?.(err); };
  }

  const cleanupEarly = () => {
    disposed = true;
    try { renderer?.dispose(); } catch { /* already disposed */ }
    if (ownsCanvas) canvas.remove?.();
  };

  // Pre-parse plain initial scenes so WebGPU pipeline compilation can start immediately after init() (P-16a cold speedup).
  const isPlainInitScene = sceneOrFactory != null && typeof sceneOrFactory !== 'function' && typeof sceneOrFactory.then !== 'function' && !opts.grid;
  let preScene = null, earlySceneReady = null, earlySceneDone = false, earlySceneErr = null;
  if (isPlainInitScene) {
    try { preScene = readScene(sceneOrFactory); } catch { preScene = null; }
  }
  const EARLY_R1_FEATURES = ['texture-compression-bc', 'texture-compression-etc2', 'texture-compression-astc', 'subgroups', 'shader-f16'];

  const make = {
    async webgpu() {
      if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('navigator.gpu missing');
      // Overlap BOTH requestAdapter() AND requestDevice() with dynamic renderer chunk import (cuts ~30-45 ms off cold P-16a!).
      const windows = navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || '');
      const earlyGpu = !rendererOptions.gpu
        ? navigator.gpu.requestAdapter(windows ? undefined : { powerPreference: rendererOptions.powerPreference ?? 'high-performance' })
          .then((a) => a ?? (windows ? null : navigator.gpu.requestAdapter()))
          .then(async (adapter) => {
            if (!adapter) return null;
            const has = adapter.limits ?? {}, requiredLimits = {};
            for (const [k, standard, most] of [['maxTextureArrayLayers', 256, 2048], ['maxTextureDimension2D', 8192, 8192], ['maxStorageBufferBindingSize', 134217728, 1073741824], ['maxBufferSize', 268435456, 2147483648]]) {
              if (has[k] > standard && most > standard) requiredLimits[k] = Math.min(most, has[k]);
            }
            const requiredFeatures = rendererOptions.forceBaseline ? [] : EARLY_R1_FEATURES.filter((f) => adapter.features?.has?.(f));
            const desc = {};
            if (Object.keys(requiredLimits).length) desc.requiredLimits = requiredLimits;
            if (requiredFeatures.length) desc.requiredFeatures = requiredFeatures;
            try {
              const device = await adapter.requestDevice(desc);
              if (signal?.aborted) { try { device.destroy(); } catch { /* gone */ } return null; }
              return { adapter, device, ownsDevice: true };
            } catch {
              return { adapter };
            }
          }).catch(() => null)
        : null;
      const [{ WebGpuCinemaRenderer }, gpuPair] = await Promise.all([import('../gpu/renderer.mjs'), earlyGpu]);
      if (signal?.aborted) {
        if (gpuPair?.ownsDevice) try { gpuPair.device?.destroy?.(); } catch { /* gone */ }
        throw makeAbortError(signal.reason);
      }
      const initOpts = gpuPair && !rendererOptions.gpu ? { ...rendererOptions, gpu: gpuPair } : rendererOptions;
      let r = new WebGpuCinemaRenderer(initOpts);
      const info = await r.init(canvas);
      if (requestedQuality === 'auto' && info?.adapterInfo) {
        const refined = detectAutoQuality(info.adapterInfo);
        if (refined !== quality) {
          quality = refined; profile = PROFILES[quality];
          if (opts.drs === undefined) drsEnabled = Boolean(profile.drs);
          if (quality === 'mobile' && opts.msaa === undefined && opts.antialias === undefined && r.getMsaaCount() > 1) {
            r.dispose();
            r = new WebGpuCinemaRenderer({ ...rendererOptions, msaa: 1, ssao: true, ssgi: false, shadows: true, shadowSize: opts.shadowSize ?? 1024, pbrTexSize: opts.pbrTexSize ?? 512 });
            await r.init(canvas);
          }
        }
      }
      if (preScene && !signal?.aborted) {
        r.resize(size.backingW, size.backingH, size.dpr);
        r.setAOVMode(aov);
        try {
          earlySceneReady = r.setScene(preScene);
          if (opts.environment != null) r.setEnvironment(opts.environment);
          earlySceneDone = true;
        } catch (e) { earlySceneErr = e; }
      }
      return r;
    },
    async webgl2() {
      const r = new (await import('./webgl2.mjs')).WebGl2FallbackRenderer(canvas, { ...rendererOptions, ownsCanvas });
      await r.init(canvas);
      return r;
    },
    async software() { return new (await software()).SoftwareRenderer(canvas, { ...rendererOptions, softwareMaxDim: opts.softwareMaxDim ?? profile.softwareMaxDim }).init(); },
  };
  const order = ['webgpu', 'webgl2', 'software'], failed = [];
  for (const name of wanted === 'auto' ? order : opts.strictBackend ? [wanted] : order.slice(order.indexOf(wanted))) {
    if (signal?.aborted) { cleanupEarly(); throw makeAbortError(signal.reason); }
    if (failed.length && ownsCanvas) { const fresh = makeCanvas(host, opts.ariaLabel); fresh.width = canvas.width; fresh.height = canvas.height; canvas.replaceWith(fresh); canvas = fresh; }
    try { renderer = await make[name](); backend = name; break; } catch (e) {
      if (signal?.aborted || e?.name === 'AbortError') { cleanupEarly(); throw makeAbortError(signal?.reason ?? e); }
      failed.push({ backend: name, error: e?.message ?? String(e) });
      if (opts.debug || name === wanted || (name === 'webgpu' && typeof navigator !== 'undefined' && navigator.gpu)) console?.warn?.(`[Gelatin4] Backend "${name}" unavailable:`, e?.message ?? e);
    }
  }
  if (signal?.aborted) { cleanupEarly(); throw makeAbortError(signal.reason); }
  if (!renderer) { cleanupEarly(); throw new Error(`No viewer backend initialized (${failed.map((e) => `${e.backend}: ${e.error}`).join('; ')})`); }

  const softwarePicture = renderer.renderToTexture ? null : (await software()).renderSoftware;
  if (signal?.aborted) { cleanupEarly(); throw makeAbortError(signal.reason); }
  if (!earlySceneDone) {
    renderer.resize(size.backingW, size.backingH, size.dpr);
    renderer.setAOVMode(aov);
  }
  const camera = new OrbitCameraController({ ...opts.camera, reducedMotion: opts.reducedMotion ?? opts.camera?.reducedMotion, aspect: size.backingW / size.backingH, onWarning: note });
  const cameraGiven = ['eye', 'target', 'distance'].some((k) => opts.camera?.[k] != null);
  const times = new FrameTimes();
  let scene = readScene(null), mounting = true, loads = 0, framed = false;
  let elapsed = 0, frames = 0, stepped = false, lastTick = 0, raf = 0, onScreen = true, pageShown = typeof document === 'undefined' || !document.hidden, autoRender = true;
  let picks = Promise.resolve(), resizeTimer = 0;
  let lastFrameEnd = 0;
  let flight = null;
  let savedShadowStrength = null;

  const cancelFlight = () => {
    if (!flight) return;
    const f = flight;
    flight = null;
    f.resolve({ completed: false, cancelled: true, camera: disposed ? null : view() });
  };

  const applyFlightEnd = (f) => {
    const endPose = {
      target: f.endTarget, up: f.endUp, yaw: f.endYaw, pitch: f.endPitch, distance: f.endDist,
      fovY: f.endFovY, near: f.endNear, far: f.endFar, ortho: f.endOrtho,
      ...(f.endOrtho ? { orthoHeight: f.endOrthoHeight } : { orthoHeight: null }),
    };
    camera.setPose(endPose, { immediate: true, saveHome: f.saveHome });
    dirty = true;
  };

  const stepFlight = (dt) => {
    if (!flight) return false;
    const f = flight;
    f.elapsed += Math.max(0, dt);
    const rawT = camera.reducedMotion || f.duration <= 0 ? 1 : Math.min(1, f.elapsed / f.duration);
    if (rawT >= 1) {
      flight = null;
      applyFlightEnd(f);
      f.resolve({ completed: true, cancelled: false, camera: view() });
      return true;
    }
    const k = f.ease(rawT);
    const lerp = (a, b) => a + (b - a) * k;
    const target = [lerp(f.startTarget[0], f.endTarget[0]), lerp(f.startTarget[1], f.endTarget[1]), lerp(f.startTarget[2], f.endTarget[2])];
    const upRaw = [lerp(f.startUp[0], f.endUp[0]), lerp(f.startUp[1], f.endUp[1]), lerp(f.startUp[2], f.endUp[2])];
    const up = Math.hypot(upRaw[0], upRaw[1], upRaw[2]) > 1e-6 ? vec3.normalize(upRaw) : f.endUp;
    const stepPose = {
      target, up, yaw: f.startYaw + f.dYaw * k, pitch: lerp(f.startPitch, f.endPitch), distance: lerp(f.startDist, f.endDist),
      fovY: lerp(f.startFovY, f.endFovY), near: lerp(f.startNear, f.endNear), far: lerp(f.startFar, f.endFar),
      ortho: f.startOrtho && f.endOrtho,
    };
    if (f.startOrtho && f.endOrtho && f.startOrthoHeight != null && f.endOrthoHeight != null) {
      stepPose.orthoHeight = lerp(f.startOrthoHeight, f.endOrthoHeight);
    }
    camera.setPose(stepPose, { immediate: true });
    dirty = true;
    return true;
  };

  let views = [], picking = 0;
  const edges = ([x, y, w, h], width, height) => {
    const bw = Math.max(1, width | 0), bh = Math.max(1, height | 0);
    const x0 = Math.min(bw - 1, Math.max(0, Math.round(x * bw)));
    const y0 = Math.min(bh - 1, Math.max(0, Math.round(y * bh)));
    const vw = Math.min(bw - x0, Math.max(1, Math.round((x + w) * bw) - x0));
    const vh = Math.min(bh - y0, Math.max(1, Math.round((y + h) * bh) - y0));
    return [x0, y0, vw, vh];
  };
  const panes = (width, height) => (views.length ? views : [{ camera, rect: [0, 0, 1, 1] }]).map((v) => {
    const box = edges(v.rect, width, height);
    return { box, state: v.camera.getCameraState(box[2] / box[3]) };
  });
  const aspect = () => {
    if (!views.length) return size.backingW / Math.max(1, size.backingH);
    const [, , w, h] = edges(views.find((v) => v.camera === camera)?.rect ?? [0, 0, 1, 1], size.backingW, size.backingH);
    return w / h;
  };
  const view = () => camera.getCameraState(aspect());
  const render = (width, height, force) => {
    if (width < 1 || height < 1) return false;
    return !views.length
      ? renderer.render(camera.getCameraState(width / Math.max(1, height)), elapsed, { force }) !== false
      : panes(width, height).every(({ box, state }, i) => renderer.render(state, elapsed, { force: force || i > 0, viewport: box, clear: i === 0 }) !== false);
  };

  /** Dynamic Resolution Scaling (DRS) frame-time governor (scales internal render resolution 50%..100%). */
  const updateDrs = (frameMs) => {
    if (!drsEnabled || backend === 'software' || !Number.isFinite(frameMs) || frameMs <= 0) return;
    drsEmaMs = drsEmaMs > 0 ? drsEmaMs * 0.85 + frameMs * 0.15 : frameMs;
    if (drsCooldown > 0) { drsCooldown--; return; }
    let next = drsScale;
    if (drsEmaMs > targetFrameMs * 1.15 && drsScale > 0.5) next = Math.max(0.5, Number((drsScale - 0.05).toFixed(2)));
    else if (drsEmaMs < targetFrameMs * 0.78 && drsScale < 1.0) next = Math.min(1.0, Number((drsScale + 0.05).toFixed(2)));
    if (next !== drsScale) {
      drsScale = next;
      drsCooldown = 10;
      renderer.resize(...scaled(), size.dpr);
    }
  };

  const draw = (force = true) => {
    const start = performance.now();
    if (disposed || !render(...scaled(), force)) return false;
    dirty = false; frames++; times.add(start);
    if (lastFrameEnd > 0) updateDrs(start - lastFrameEnd);
    lastFrameEnd = start;
    return true;
  };
  const whyNotDrawn = () => (disposed ? 'the viewer is disposed' : handle.getTelemetry().deviceLost ? 'the graphics card is lost' : 'the renderer did not draw a frame');

  const commitResize = () => {
    clearTimeout(resizeTimer); resizeTimer = 0;
    const r = host.getBoundingClientRect?.();
    if (disposed || (r && !(r.width > 0 && r.height > 0))) return;
    const now = measure();
    if (opts.ignoreAddressBarResize && now.cssW === size.cssW && Math.abs(now.cssH - size.cssH) < 130 && now.dpr === size.dpr) return;
    if (now.backingW === size.backingW && now.backingH === size.backingH && now.dpr === size.dpr) return;
    size = now;
    renderer.resize(...scaled(), size.dpr);
    dirty = true;
  };
  const onResize = () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(commitResize, opts.resizeDebounceMs ?? 120); };

  const checkMaterial = (m, where = `material "${m.id ?? m.name ?? 'unnamed'}"`) => {
    if (!m.fieldGraph) checkKeys(m, MATERIAL_KEYS, where, REMOVED_MATERIAL_KEYS);
  };
  const checkEnvironment = (env) => { if (env && typeof env === 'object') checkKeys(env, ENVIRONMENT_KEYS, 'environment', REMOVED_ENVIRONMENT_KEYS); };

  const call = (name, miss) => (...args) => {
    if (disposed) return miss;
    if (typeof renderer[name] !== 'function') { note(`${name}() needs WebGPU; this viewer draws with ${backend}.`); return miss; }
    dirty = true;
    return renderer[name](...args);
  };
  const later = (name, miss) => async (...args) => {
    if (disposed || typeof renderer[name] !== 'function') return miss;
    dirty = true;
    const result = await renderer[name](...args);
    dirty = true;
    return result;
  };
  const ask = (name, miss) => () => renderer[name]?.() ?? miss;

  const projector = (space, index = 0) => {
    const all = panes(size.backingW, size.backingH), { box, state } = all[index] ?? all[0], css = space === 'css', toCss = css ? 1 : size.dpr;
    const kx = css ? size.cssW / size.backingW : 1, ky = css ? size.cssH / size.backingH : 1, vp = state.viewProjGL;
    const x0 = box[0] * kx, y0 = box[1] * ky, w = box[2] * kx, h = box[3] * ky;
    const point = (p) => {
      const [cx, cy, cz, cw] = [0, 1, 2, 3].map((k) => vp[k] * p[0] + vp[k + 4] * p[1] + vp[k + 8] * p[2] + vp[k + 12]);
      const inFront = cw > 1e-6, iw = Math.abs(cw) > 1e-6 ? 1 / cw : 0, ndc = [cx * iw, cy * iw, cz * iw], x = x0 + (ndc[0] * 0.5 + 0.5) * w, y = y0 + (0.5 - ndc[1] * 0.5) * h;
      return { x, y, cssX: x / toCss, cssY: y / toCss, ndc, inFront, inView: inFront && ndc.every((v) => v >= -1 && v <= 1) };
    };
    const object = (o) => {
      const box = worldBounds(o), visible = o.visible !== false, middle = point(box?.center ?? worldMatrix(o).slice(12, 15));
      if (!box) return { found: true, id: o.id, ...middle, visible: visible && middle.inView, bboxPx: null };
      const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => point([0, 1, 2].map((axis) => ((k >> axis) & 1 ? box.max : box.min)[axis]))).filter((c) => c.inFront);
      const xs = corners.map((c) => c.x), ys = corners.map((c) => c.y);
      const b = corners.length ? { minX: Math.min(...xs), minY: Math.min(...ys), maxX: Math.max(...xs), maxY: Math.max(...ys) } : null;
      const inView = middle.inView || Boolean(b && b.maxX >= x0 && b.minX <= x0 + w && b.maxY >= y0 && b.minY <= y0 + h);
      return { found: true, id: o.id, ...middle, inFront: middle.inFront || corners.length > 0, inView, visible: visible && inView, bboxPx: b && { ...b, width: b.maxX - b.minX, height: b.maxY - b.minY } };
    };
    return { point, object, state, x0, y0, w, h };
  };

  const samplePixels = () => {
    const w = 64, h = 48, data = copyCanvas(canvas, w, h).ctx.getImageData(0, 0, w, h).data, n = w * h;
    let luma = 0, brightest = 0, other = 0;
    for (let i = 0; i < data.length; i += 4) {
      luma += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
      brightest = Math.max(brightest, data[i], data[i + 1], data[i + 2]);
      if (Math.abs(data[i] - data[0]) + Math.abs(data[i + 1] - data[1]) + Math.abs(data[i + 2] - data[2]) > 18) other++;
    }
    return { canvasBlack: brightest <= 2 || luma / n < 1, meanLuma: round(luma / n, 2), nonBgPixelPct: round((other / n) * 100, 2) };
  };

  const handle = {
    get backend() { return backend; },
    get canvas() { return canvas; },
    get renderer() { return renderer; },
    capabilities() { return { ...renderer.capabilities(), fallbackHistory: [...failed] }; },

    async setScene(next, settings) {
      if (disposed) return null;
      const { autoFrame, padding } = read('setScene', settings);
      const turn = ++loads, first = mounting;
      if (first && earlySceneErr) { const err = earlySceneErr; earlySceneErr = null; throw err; }
      const usedEarly = first && earlySceneDone && next === sceneOrFactory;
      const given = usedEarly ? preScene : (typeof next === 'function' ? await next(handle) : (next && typeof next.then === 'function' ? await next : next));
      if (disposed || turn !== loads) return null;
      const loaded = usedEarly ? preScene : readScene(given);
      for (const m of [...loaded.materials, ...loaded.objects.map((o) => o.material)]) if (m && typeof m === 'object') checkMaterial(m);
      checkEnvironment(loaded.environment);
      checkLights(loaded.lights);
      scene = loaded;
      const hasContent = scene.objects.length > 0 || scene.scatterLayers?.length > 0;
      if (opts.grid && !scene.objects.some((o) => o.id === '__gelatin_grid__')) {
        scene.objects.push((await viewerIo()).buildReferenceGrid(opts.grid));
      }
      const ready = usedEarly ? earlySceneReady : renderer.setScene(scene);
      if (usedEarly) { earlySceneDone = false; earlySceneReady = null; }
      else if (first && opts.environment != null) renderer.setEnvironment(opts.environment);
      if (autoFrame ?? (opts.autoFrame !== false && !cameraGiven && !framed && hasContent)) {
        const frameTarget = opts.grid ? { ...scene, objects: scene.objects.filter((o) => o.id !== '__gelatin_grid__') } : scene;
        camera.frameBounds(frameTarget, padding, { aspect: aspect() });
        framed = true;
      }
      dirty = true;
      await ready;
      if (disposed || turn !== loads) return null;
      dirty = true;
      return scene;
    },

    add(obj) { if (disposed) return false; dirty = true; return renderer.addObject(obj); },
    remove(ref) { if (disposed) return false; dirty = true; return renderer.removeObject(ref); },
    setVisible(ref, vis) { if (disposed) return false; dirty = true; return renderer.setVisible(ref, vis); },
    setMesh(ref, mesh) { if (disposed) return false; dirty = true; return renderer.setMesh(ref, mesh); },
    updateTransform(ref, tm) { if (disposed) return false; dirty = true; return renderer.updateTransform(ref, tm); },
    updateTransforms(list) { if (disposed) return 0; dirty = true; return renderer.updateTransforms(list); },
    updateMaterial(ref, patch) {
      if (!patch || typeof patch !== 'object') { note(`updateMaterial("${ref}") needs an object with the settings to change.`); return false; }
      checkMaterial(patch, `updateMaterial("${ref}")`);
      return call('updateMaterial', false)(ref, patch);
    },
    setUniform: call('setUniform', false),
    setTexture: call('setTexture', false),
    updateSkinMatrices: call('updateSkinMatrices', false),
    updateMorphWeights: call('updateMorphWeights', false),
    updateLights(lights, changes) {
      if (typeof lights === 'number') readLight(changes, lights, note); else checkLights(lights);
      return call('updateLights')(lights, changes);
    },
    setLights(lights) { checkLights(lights); call('setLights')(lights); },

    pickAt(x, y, settings) {
      const { space } = read('pickAt', settings);
      if (!Number.isFinite(x + y)) note(`pickAt needs two numbers, got ${x}, ${y}.`);
      const next = picks.then(() => viewerIo().then(({ pickViewer }) => pickViewer({
        dpr: () => size.dpr, whyNotDrawn, isDisposed: () => disposed, commitResize, isDirty: () => dirty, draw,
        hasViews: () => views.length > 0, panes: () => panes(size.backingW, size.backingH),
        pickMain: (px, py) => renderer.pickAt(px * drsScale, py * drsScale, view()),
        beginPick: () => { picking++; dirty = true; }, endPick: () => { picking--; },
        renderView: (state, box) => renderer.render(state, elapsed, { force: true, viewport: box, targetTexture: null }) !== false,
        pickView: (px, py, box, state) => renderer.pickAt(((px - box[0]) / box[2]) * size.backingW, ((py - box[1]) / box[3]) * size.backingH, state),
      }, x, y, space)));
      picks = next.catch(() => { /* caller receives rejection; queue continues */ });
      return next;
    },

    whenTexturesReady: later('whenTexturesReady'),
    whenHdriReady: later('whenHdriReady', null),
    setHDRI(source, settings) { return later('setHDRI', null)(source, read('setHDRI', settings)); },
    setTAA: later('setTAA'),
    setSSR: later('setSSR'),
    async setShadows(enabled, strength) {
      if (disposed) return;
      if (enabled === 'vsm' || (enabled && typeof enabled === 'object')) return later('setVsm', null)(enabled === 'vsm' ? true : enabled);
      const on = Boolean(enabled);
      if (!on && renderer.getWorldSubsystems?.()?.vsmActive) await renderer.setVsm?.(false);
      if (typeof renderer.setShadows === 'function') {
        dirty = true;
        await renderer.setShadows(on, strength);
        dirty = true;
        return;
      }
      if (!on) {
        const cur = renderer.environment?.shadowStrength;
        if (typeof cur === 'number' && cur > 0.001) savedShadowStrength = cur;
        renderer.setEnvironment({ shadowStrength: 0 });
      } else {
        if (opts.shadows === false) note('setShadows(true): shadows were disabled at mount; pass shadows: true to mountViewer() to enable shadow maps.');
        const cur = renderer.environment?.shadowStrength;
        const target = typeof strength === 'number' && Number.isFinite(strength)
          ? Math.max(0, Math.min(1, strength))
          : (savedShadowStrength && savedShadowStrength > 0.001 ? savedShadowStrength : (typeof cur === 'number' && cur > 0.001 ? cur : 1));
        savedShadowStrength = target;
        renderer.setEnvironment({ shadowStrength: target });
      }
      renderer.resetTAA?.();
      dirty = true;
    },
    resetTAA: call('resetTAA'),
    setEnvironment(env) { checkEnvironment(env); call('setEnvironment')(env); },
    setTimeOfDay(hour, todOpts = null) {
      if (disposed) return null;
      const patch = timeOfDayPatch(hour, todOpts);
      if (todOpts && typeof todOpts === 'object') {
        const { azimuthOffset: _a, latitude: _l, ...rest } = todOpts;
        Object.assign(patch, rest);
        if (rest.sunDir == null && (rest.sunElevation != null || rest.sunAzimuth != null)) delete patch.sunDir;
      }
      handle.setEnvironment(patch);
      return renderer.environment ?? patch;
    },
    setOceanIfft: later('setOceanIfft', null),
    bakeShoreBathymetry: later('bakeShoreBathymetry', null),
    getOceanDebugViews: ask('getOceanDebugViews', null),
    setGI: later('setGI', null),
    setVsm: later('setVsm', null),
    setRvt: later('setRvt', null),
    setPlanetAtmosphere: later('setPlanetAtmosphere', null),
    setAOVMode(mode) {
      const found = disposed ? null : readAov(mode);
      if (!found) return;
      aov = found; renderer.setAOVMode(aov); dirty = true;
      opts.onAovChange?.(aov);
    },

    drawLines(id, points, settings) {
      if (disposed) return false;
      const { color = '#ffffff', closed = false, pairs = false } = read('drawLines', settings);
      const positions = Float32Array.from(Array.isArray(points) ? points.flat() : points ?? []), n = positions.length / 3;
      if (!Number.isInteger(n) || n < 2 || (pairs && n % 2) || !positions.every(Number.isFinite)) { note(`drawLines("${id}") needs at least two points of three numbers${pairs ? ', two for every line' : ''}.`); return false; }
      const count = pairs ? n : (closed ? n : n - 1) * 2;
      const mesh = { positions, indices: Uint32Array.from({ length: count }, (_, i) => (pairs ? i : ((i >> 1) + (i & 1)) % n)), topology: 'line-list' };
      if (scene.objects.some((o) => o.id === String(id))) return handle.setMesh(String(id), mesh) && handle.updateMaterial(String(id), { color });
      return handle.add({ id, mesh, material: { color, unlit: true }, castShadow: false });
    },

    setViews(list) {
      if (disposed) return false;
      if (list?.length && backend === 'software') { note(`setViews() needs WebGPU or WebGL 2; this viewer draws with ${backend} and shows the main camera only.`); return false; }
      const bad = (list ?? []).find(({ rect } = {}) => !(rect?.length === 4 && rect.every((v) => v >= 0 && v <= 1) && rect[2] > 0 && rect[3] > 0));
      if (bad !== undefined) { note(`setViews: rect is [x, y, width, height] with numbers from 0 to 1, got ${JSON.stringify(bad?.rect)}.`); return false; }
      for (const v of list ?? []) read('setViews', v);
      views = (list ?? []).map((v) => ({ rect: [...v.rect], camera: v.camera ? new OrbitCameraController({ ...v.camera, onWarning: note }) : camera }));
      dirty = true;
      return true;
    },

    renderToTexture(pose, settings) {
      if (disposed) return null;
      const { width = 512, height = 512, texture = null } = read('renderToTexture', settings);
      const state = new OrbitCameraController({ ...pose, onWarning: note }).getCameraState(width / height);
      dirty = true;
      if (renderer.renderToTexture) return renderer.renderToTexture(state, elapsed, { width, height, texture });
      const r = softwarePicture(scene, state, { width, height, time: elapsed, environment: renderer.environment });
      return { rgba: r.rgba, width: r.width, height: r.height };
    },

    ...Object.fromEntries([
      ...['addComputePass', 'addRenderPass', 'addShadowPass', 'addPickPass'].map((k) => [k, call(k, null)]),
      ...['removePickPass', 'removeCustomPass', 'clearCustomPasses', 'registerShadowBounds', 'unregisterShadowBounds', 'requestDepthResolve'].map((k) => [k, call(k)]),
      ...[['getMainSceneBindGroupLayout', null], ['getMainSceneBindGroup', null], ['getFrameBuffer', null], ['getMsaaCount', 1], ['getResolvedDepthView', null], ['getPrevViewProj', null], ['hasValidPrevDepth', false], ['getFloatingOrigin', null], ['getWorldSubsystems', null]].map(([k, v]) => [k, ask(k, v)]),
    ]),

    async runGpuBenchmark(frameCount = 120) {
      const prevAuto = autoRender;
      autoRender = false;
      if (raf) { if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(raf); raf = 0; }
      try {
        return await (await viewerIo()).runViewerBenchmark({ isDisposed: () => disposed, renderer: () => renderer, view, elapsed: () => elapsed }, frameCount);
      } finally {
        autoRender = prevAuto;
        if (autoRender && !disposed) wake();
      }
    },

    frame(what = null, padding = undefined) {
      if (disposed) return null;
      cancelFlight();
      renderer.flushPendingPositions?.();
      const number = typeof what === 'number', target = number ? scene : typeof what === 'string' ? findObject(scene, what) : what ?? scene;
      if (!target) { note(`frame: unknown object "${what}".${didYouMean(what, scene.objects.map((o) => o.id))}`); return null; }
      const state = camera.frameBounds(target, number ? what : padding, { aspect: aspect() });
      framed = dirty = true;
      return state;
    },
    getCamera: view,
    setCamera(pose, poseOpts = {}) { if (disposed) return null; cancelFlight(); camera.setPose(pose, poseOpts); dirty = true; return view(); },
    flyTo(pose, flyOpts = {}) {
      if (disposed) return Promise.resolve({ completed: false, cancelled: true, camera: null });
      cancelFlight();
      const { duration = 1.2, easing = 'cubicInOut', saveHome = false } = read('flyTo', flyOpts);
      let ease = FLY_EASINGS.cubicInOut;
      if (typeof easing === 'function') ease = easing;
      else if (typeof easing === 'string') {
        const names = Object.keys(FLY_EASINGS);
        const found = names.find((n) => n.toLowerCase() === easing.toLowerCase());
        if (found) ease = FLY_EASINGS[found];
        else note(`flyTo: unknown easing "${easing}" (valid: ${names.join(', ')}).${didYouMean(easing, names)}`);
      }
      const asp = aspect(), start = camera.getCameraState(asp);
      const probe = new OrbitCameraController({
        target: start.target, up: start.up, yaw: start.yaw, pitch: start.pitch, distance: start.distance,
        fovY: start.fovY, near: start.near, far: start.far, ortho: start.ortho, orthoHeight: start.orthoHeight ?? undefined,
        minDistance: camera.minDistance, maxDistance: camera.maxDistance, aspect: asp, reducedMotion: true, onWarning: note,
      });
      probe.setPose(pose ?? {}, { immediate: true });
      const end = probe.getCameraState(asp);
      probe.dispose();

      const dYaw = ((((end.yaw - start.yaw) + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
      const spec = {
        elapsed: 0, duration, ease, saveHome: Boolean(saveHome),
        startTarget: [...start.target], endTarget: [...end.target],
        startUp: [...start.up], endUp: [...end.up],
        startYaw: start.yaw, endYaw: end.yaw, dYaw,
        startPitch: start.pitch, endPitch: end.pitch,
        startDist: start.distance, endDist: end.distance,
        startFovY: start.fovY, endFovY: end.fovY,
        startNear: start.near, endNear: end.near,
        startFar: start.far, endFar: end.far,
        startOrtho: Boolean(start.ortho), endOrtho: Boolean(end.ortho),
        startOrthoHeight: start.orthoHeight ?? null, endOrthoHeight: end.orthoHeight ?? null,
      };
      if (duration <= 0 || camera.reducedMotion) {
        applyFlightEnd(spec);
        return Promise.resolve({ completed: true, cancelled: false, camera: view() });
      }
      return new Promise((resolve) => {
        flight = { ...spec, resolve };
        dirty = true;
        wake();
      });
    },

    getTelemetry() {
      const t = renderer.getTelemetry();
      return {
        ...t, ...times.stats(), backend, quality, aovMode: aov, width: size.backingW, height: size.backingH, dpr: size.dpr,
        paused: !(onScreen && pageShown), reducedMotion: camera.reducedMotion, deviceLost: t.deviceLost,
      };
    },

    async advance(seconds = 1 / 60, settings) {
      let maxStep = 0, waitGpu = true, resumeRealtime = false;
      if (settings !== undefined) {
        if (settings && typeof settings === 'object' && settings.maxStep === undefined && settings.resumeRealtime === undefined && Object.keys(settings).length === 1 && 'waitGpu' in settings) {
          waitGpu = settings.waitGpu;
        } else {
          ({ maxStep = 0, waitGpu = true, resumeRealtime = false } = read('advance', settings));
        }
      }
      if (!(seconds >= 0)) note(`advance needs a number of seconds from 0 up, got ${seconds}. The clock stays.`);
      if (disposed) return { time: elapsed, frameIndex: frames, rendered: false };
      if (resizeTimer) commitResize();
      stepped = !resumeRealtime;
      const total = Math.max(0, Number(seconds) || 0), steps = maxStep > 0 && total > maxStep ? Math.ceil(total / maxStep) : 1;
      for (let s = 0; s < steps; s++) { const dt = total / steps; elapsed += dt; stepFlight(dt); camera.update(dt); runTick(dt); }
      const rendered = draw();
      if (waitGpu) await renderer.device?.queue.onSubmittedWorkDone().catch(() => { /* the card was lost */ });
      return { time: elapsed, frameIndex: frames, rendered };
    },

    project(what, settings) {
      renderer.flushPendingPositions?.();
      const { space, view: index } = read('project', settings);
      const p = projector(space, index);
      if (Array.isArray(what) || ArrayBuffer.isView(what)) { const at = p.point(what); return { ...at, visible: at.inView, bboxPx: null }; }
      const o = findObject(scene, what);
      return o ? p.object(o) : { found: false, x: NaN, y: NaN, cssX: NaN, cssY: NaN, ndc: [NaN, NaN, NaN], inFront: false, inView: false, visible: false, bboxPx: null };
    },

    inspect(settings) {
      renderer.flushPendingPositions?.();
      const { samplePixels: sample = true } = read('inspect', settings);
      commitResize();
      const unknown = {}, drawn = dirty || (sample && backend !== 'software') ? draw() : true, p = projector(), { state } = p, tel = handle.getTelemetry();
      let pixels = { canvasBlack: null, nonBgPixelPct: null, meanLuma: null };
      if (!sample) unknown.pixels = 'samplePixels is false';
      else if (!drawn) unknown.pixels = whyNotDrawn();
      else try { pixels = samplePixels(); } catch (e) { unknown.pixels = `the canvas could not be read: ${e.message}`; }
      if (tel.fps === null) unknown.fps = 'fewer than two frames were drawn in a row';
      const shadowKnown = renderer.isInShadowRange(state.target);
      if (shadowKnown === null) unknown.inShadowRange = 'the last frame had no sun shadow';
      // Inside-solid-geometry camera diagnostic warning (surfaces actionable guidance in warnings without adding extra keys).
      const enclosing = findSolidContainingCamera(scene, state.eye);
      if (enclosing) {
        note(`Camera eye [${state.eye.map((v) => round(v, 2)).join(', ')}] is inside solid object "${enclosing.id}" — move camera outside or set doubleSided: true.`);
      }
      const objects = scene.objects.map((o) => {
        const at = p.object(o), center = worldBounds(o)?.center ?? [...worldMatrix(o).slice(12, 15)], b = at.bboxPx, part = (from, to, lo, length) => Math.max(0, Math.min(to, lo + length) - Math.max(from, lo));
        const area = at.visible && b ? part(b.minX, b.maxX, p.x0, p.w) * part(b.minY, b.maxY, p.y0, p.h) : 0;
        return {
          id: o.id, visible: o.visible !== false, inView: at.inView, projectedCenter: [round(at.x, 1), round(at.y, 1)],
          bboxPx: b && Object.fromEntries(Object.entries(b).map(([k, v]) => [k, round(v, 1)])), screenCoveragePct: round((area / (p.w * p.h)) * 100, 2),
          distance: round(vec3.dist(state.eye, center), 3), inShadowRange: shadowKnown === null ? null : renderer.isInShadowRange(center),
        };
      });
      return {
        backend, width: size.backingW, height: size.backingH, dpr: size.dpr, time: round(elapsed, 4), drawn,
        camera: { eye: state.eye.map((v) => round(v, 3)), target: state.target.map((v) => round(v, 3)), fovDeg: round((state.fovY * 180) / Math.PI, 2), near: state.near, far: state.far },
        telemetry: { drawCalls: tel.drawCalls, triangles: tel.triangles, frameMsP50: tel.frameMsP50, vramMB: tel.vramEstimateMB ?? null, fps: tel.fps, aovMode: aov },
        objectCount: objects.length, materialCount: scene.materials.length, lightCount: renderer.lightCount,
        warnings: [...warnings], loadErrors: renderer.getLoadErrors(), ...pixels, objects, unknown,
      };
    },

    async capturePNG(settings) {
      const o = read('capturePNG', settings), { captureViewerPng } = await viewerIo();
      return captureViewerPng({
        isDisposed: () => disposed, whenTexturesReady: () => renderer.whenTexturesReady(), commitResize,
        size: () => size, aov: () => aov, readAov, cameraState: (asp) => camera.getCameraState(asp), backend: () => backend,
        resize: (w, h) => renderer.resize(w, h, size.dpr), restoreSize: () => renderer.resize(...scaled(), size.dpr),
        setAov: (m) => renderer.setAOVMode(m), render: (w, h) => render(w, h, true), whyNotDrawn,
        copyCanvas: (w, h) => copyCanvas(canvas, w, h).copy, draw, scene: () => scene, elapsed: () => elapsed, environment: () => renderer.environment,
      }, o);
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      cancelFlight();
      signal?.removeEventListener?.('abort', onAbort);
      if (raf && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(raf);
      clearTimeout(resizeTimer);
      resizes?.disconnect(); visibility?.disconnect();
      if (typeof window !== 'undefined') window.removeEventListener?.('resize', onResize);
      if (typeof document !== 'undefined') document.removeEventListener?.('visibilitychange', onPageShown);
      camera.dispose(); renderer.dispose();
      if (ownsCanvas) canvas.remove();
      scene = readScene(null);
    },
  };

  // Expose DRS + fast batch transform helpers as non-enumerable so Object.keys(handle) matches types/viewer.d.ts.
  Object.defineProperties(handle, {
    getDrsScale: { value: () => drsScale, enumerable: false },
    setDrsEnabled: { value: (flag) => { drsEnabled = Boolean(flag); if (!drsEnabled && drsScale !== 1) { drsScale = 1; renderer.resize(size.backingW, size.backingH, size.dpr); dirty = true; } }, enumerable: false },
    updateTransformXYZ: { value: (ref, x, y, z) => { if (disposed) return false; dirty = true; return renderer.updateTransformXYZ ? renderer.updateTransformXYZ(ref, x, y, z) : renderer.updateTransform(ref, { pos: [x, y, z] }); }, enumerable: false },
    updatePositions: { value: (ids, xyz) => { if (disposed) return 0; dirty = true; return renderer.updatePositions ? renderer.updatePositions(ids, xyz) : 0; }, enumerable: false },
    setAutoRender: { value: (flag) => { autoRender = Boolean(flag); if (!autoRender) { if (raf) { if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(raf); raf = 0; } } else if (!disposed) wake(); }, enumerable: false },
  });

  const onAbort = () => { handle.dispose(); };
  signal?.addEventListener?.('abort', onAbort, { once: true });

  const bindCanvasCamera = () => {
    camera.dispose();
    if (opts.interactive !== false) {
      camera.attach(canvas, {
        onChange() { dirty = true; },
        onUserInput() { cancelFlight(); },
        onClick(info) { if (!disposed) handle.pickAt(info.x, info.y, { space: 'css' }).then((hit) => { if (!disposed) opts.onPick?.(hit.hit ? hit : null); }, (e) => console.error('[Gelatin4] pickAt failed:', e)); },
        onAovHotkey(mode) { handle.setAOVMode(mode); },
      });
    } else if (canvas.style) canvas.style.touchAction = 'pan-y';
  };
  reattachCamera = bindCanvasCamera;
  bindCanvasCamera();

  const runTick = (dt) => {
    if (typeof opts.onTick !== 'function') return;
    try { opts.onTick(dt, elapsed, handle); } catch (e) { console.error('[Gelatin4] onTick error:', e); }
    dirty = true;
  };
  const animated = typeof opts.onTick === 'function' || (opts.continuous !== false && backend !== 'software');
  const tick = (now) => {
    raf = 0;
    if (disposed || mounting || !autoRender || !onScreen || !pageShown) return;
    try {
      const dt = lastTick > 0 ? Math.min(0.1, Math.max(0, (now - lastTick) / 1000)) : 1 / 60;
      lastTick = now;
      if (!stepped && !camera.reducedMotion) elapsed += dt;
      if (stepFlight(dt)) dirty = true;
      if (camera.update(dt)) dirty = true;
      if (!stepped) runTick(dt);
      if (!picking && (dirty || flight || (animated && !camera.reducedMotion && !stepped))) draw(false);
    } catch (e) { console.error('[Gelatin4] render loop error:', e); } finally { schedule(); }
  };
  const schedule = () => { if (!disposed && !mounting && autoRender && !raf && onScreen && pageShown && typeof requestAnimationFrame === 'function') raf = requestAnimationFrame(tick); };
  const wake = () => { if (!mounting && autoRender && onScreen && pageShown && !raf) { lastTick = 0; dirty = true; schedule(); } };

  const onPageShown = () => { pageShown = !document.hidden; wake(); };
  let resizes = null, visibility = null;
  if (typeof ResizeObserver !== 'undefined') { resizes = new ResizeObserver(onResize); resizes.observe(host); } else if (typeof window !== 'undefined') window.addEventListener?.('resize', onResize);
  if (opts.pauseWhenHidden !== false) {
    if (typeof IntersectionObserver !== 'undefined') { visibility = new IntersectionObserver((seen) => { onScreen = seen[seen.length - 1]?.isIntersecting ?? true; wake(); }, { threshold: 0.01 }); visibility.observe(host); }
    if (typeof document !== 'undefined') document.addEventListener?.('visibilitychange', onPageShown);
  }

  try {
    await handle.setScene(sceneOrFactory);
    if (signal?.aborted) { handle.dispose(); throw makeAbortError(signal.reason); }
  } catch (e) { handle.dispose(); throw e; }
  mounting = false;
  opts.onBackendSelected?.(backend, handle.capabilities());
  draw();
  schedule();
  return handle;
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
        sh.innerHTML = `<style>:host{display:block;position:relative;width:100%;height:100%;min-height:200px;overflow:hidden;contain:layout style size;background:#0d1016}.stage{width:100%;height:100%;position:relative;outline:none}:host(:focus-within) .stage{outline:2px solid #58a6ff;outline-offset:-2px}.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap}</style><div class="stage" part="stage" role="application" aria-roledescription="3D viewport" aria-label="Gelatin 4 interactive 3D viewer"></div><div class="sr-only" aria-live="polite"></div>`;
        this._s = { v: null, ps: null, psOpts: undefined, psSeq: 0, psResolvers: [], pendingEnv: undefined, pendingCam: undefined, pendingAov: undefined, tk: 0, st: sh.querySelector('.stage'), lr: sh.querySelector('.sr-only') };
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
      setAOVMode(m) { if (this._s.v) this._s.v.setAOVMode(m); else this._s.pendingAov = m; this.setAttribute('aov', String(m)); }
      frame(b, p) { return this._s.v?.frame(b, p) ?? null; }
      capturePNG(o) { return this._s.v ? this._s.v.capturePNG(o) : Promise.reject(new Error('[Gelatin4] capturePNG: the <gelatin-viewer> is not ready; wait for "gelatin-ready".')); }
      disconnectedCallback() {
        const st = this._s; st.tk++;
        for (const p of st.psResolvers) p.resolve(null);
        st.psResolvers = []; st.v?.dispose(); st.v = null;
      }
    };
  }
  customElements.define(tagName, cachedEl); return cachedEl;
}
