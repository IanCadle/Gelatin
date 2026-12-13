// @gelatin/engine/viewer — `mountViewer`: a scene in a page element, drawn with WebGPU, WebGL 2 or in software, with picking,
// live edits, a clock that can be stepped, and answers about what is on screen. Also the `<gelatin-viewer>` element.
import {
  closestName, computeBounds, encodePNG, ENVIRONMENT_KEYS, findMaterial, findObject, MATERIAL_KEYS, normalizeTransform, REMOVED_ENVIRONMENT_KEYS,
  REMOVED_MATERIAL_KEYS, resolveUniquePickId, transformBounds, vec3, warnOnce, warnUnknownKeys,
} from '../core/index.mjs';
import { FrameTimes } from '../gpu/frame-times.mjs';
import { OrbitCameraController, AOV_HOTKEY_MODES } from './camera.mjs';
import { renderSoftware, SoftwareRenderer } from './software.mjs';

export { OrbitCameraController, AOV_HOTKEY_MODES, extractFrustumPlanes, resolveBounds } from './camera.mjs';
export { encodePNG, ENVIRONMENT_PRESETS, normalizeEnvironment, normalizeMaterial } from '../core/index.mjs';
export { renderSoftware, analyzeCoverage } from './software.mjs';
export { WebGl2FallbackRenderer } from './webgl2.mjs';

const PROFILES = {
  mobile: { maxDpr: 1.5, shadowSize: 0, msaa: 1, ssao: false, ssgi: false, shadows: false, pbrTexSize: 256, softwareMaxDim: 320 },
  low: { maxDpr: 1, shadowSize: 512, msaa: 1, ssao: false, ssgi: false, shadows: false, pbrTexSize: 256, softwareMaxDim: 320 },
  medium: { maxDpr: 1.5, shadowSize: 1024, softwareMaxDim: 480 },
  high: { maxDpr: 2, shadowSize: 1536, softwareMaxDim: 640 },
  cinema: { maxDpr: 2, shadowSize: 2048, softwareMaxDim: 640 },
};

// Options that go to the renderer as they are, or from the quality profile when they are not given.
const RENDERER_OPTIONS = [
  'environment', 'antialias', 'powerPreference', 'extraFieldMaterials', 'msaa', 'ssao', 'ssgi', 'ssr', 'taa', 'shadows', 'shadowSize', 'pbrTexSize',
  'pbrLayers', 'preserveDrawingBuffer', 'prewarmPipelines', 'gpu', 'alphaMode', 'picking', 'softwareMaxDim',
];
const MOUNT_OPTIONS = new Set([
  ...RENDERER_OPTIONS, 'preferredBackend', 'strictBackend', 'quality', 'maxDpr', 'aov', 'interactive', 'ignoreAddressBarResize', 'resizeDebounceMs',
  'camera', 'autoFrame', 'continuous', 'pauseWhenHidden', 'reducedMotion', 'ariaLabel', 'debug', 'onPick', 'onAovChange', 'onBackendSelected', 'onTick',
  'onDeviceLost', 'onDeviceRestored',
]);

/** Short names that `setTexture` takes as well. */
const TEXTURE_SHORT = {
  baseColor: 'baseColorTexture', albedo: 'baseColorTexture', normal: 'normalTexture', mr: 'metallicRoughnessTexture', orm: 'metallicRoughnessTexture',
  metallicRoughness: 'metallicRoughnessTexture', occ: 'occlusionTexture', occlusion: 'occlusionTexture', emissive: 'emissiveTexture',
  trans: 'transmissionTexture', transmission: 'transmissionTexture',
};

/** A scene from anything `setScene` takes. Every object gets an id and a pick id, which is how everything else refers to it. */
function readScene(input) {
  const raw = input ?? {};
  let scene = raw;
  if (Array.isArray(raw)) scene = { objects: raw };
  else if (raw.positions) scene = { objects: [{ id: raw.id ?? 'mesh_0', mesh: raw.indices ? raw : { ...raw, indices: Uint32Array.from({ length: raw.positions.length / 3 }, (_, i) => i) } }] };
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

/**
 * Make `o` an entry like those of `createScene()`: with the material itself, listed in the scene, and a whole transform. The fallback
 * renderers draw and edit only such entries; the WebGPU renderer does this on its own. Throws with the reason when it cannot.
 */
function completeEntry(scene, o) {
  const { materials } = scene, ref = o.material, want = ref ?? o.materialIndex;
  const m = ref && typeof ref === 'object' ? ref : findMaterial({ materials }, want ?? 0) ?? (want == null ? {} : null);
  if (!m) {
    const near = closestName(want, materials.flatMap((x) => [x.id, x.name]).filter(Boolean));
    throw new Error(`[Gelatin4] unknown material "${want}".${near ? ` Did you mean "${near}"?` : ''}`);
  }
  const at = materials.indexOf(m);
  o.material = m; o.materialIndex = at < 0 ? materials.push(m) - 1 : at;
  if (o.transform && o.matrix) return;
  const { matrix, ...parts } = normalizeTransform({ ...(o.transform ?? { pos: o.pos, rot: o.rot, quat: o.quat, scale: o.scale }), ...(o.matrix ? { matrix: o.matrix } : {}) }, null, `object "${o.id}"`);
  o.transform = parts; o.matrix = matrix;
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

/** A copy of what `source` shows right now. A canvas drawn by the graphics card can only be read before the current task ends. */
function copyCanvas(source, width, height) {
  const copy = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(width, height) : Object.assign(document.createElement('canvas'), { width, height });
  const ctx = copy.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, width, height);
  return { copy, ctx };
}

async function canvasPng(copy) {
  const blob = await (copy.convertToBlob ? copy.convertToBlob({ type: 'image/png' }) : new Promise((done) => { copy.toBlob(done, 'image/png'); }));
  if (!blob) throw new Error('the browser could not encode the picture');
  return new Uint8Array(await blob.arrayBuffer());
}

const round = (v, digits) => Number(v.toFixed(digits));

/** The box around an object in the world, or null when its mesh has none. */
function worldBounds(o) {
  const local = o.mesh?.bounds ?? (o.mesh?.positions ? computeBounds(o.mesh.positions) : null);
  return local && transformBounds(local, worldMatrix(o));
}
const worldMatrix = (o) => o.matrix ?? normalizeTransform(o.transform ?? { pos: o.pos, rot: o.rot, quat: o.quat, scale: o.scale }).matrix;

/**
 * Show a scene in `container` (an element, a canvas or a CSS selector). `scene` is a scene, a list of objects, a mesh, or a
 * function that gets the viewer and returns one. Resolves to the viewer handle after the first frame was asked for.
 */
export async function mountViewer(container, sceneOrFactory = null, opts = {}) {
  const host = resolveContainer(container), warnings = [];
  const note = (text) => { warnOnce(text); if (warnings.length < 50 && !warnings.includes(text)) warnings.push(text); };
  const checkKeys = (obj, keys, where, removed) => { for (const k of warnUnknownKeys(obj, keys, where, removed)) note(`Unknown key "${k}" in ${where}.`); };
  const oneOf = (value, names, what) => {
    const found = names.find((n) => n.toLowerCase() === String(value).toLowerCase());
    if (found) return found;
    const near = closestName(value, names);
    note(`Unknown ${what} "${value}" (valid: ${names.join(', ')}).${near ? ` Did you mean "${near}"?` : ''}`);
    return null;
  };
  const readAov = (mode) => (Number.isInteger(mode) && AOV_HOTKEY_MODES[mode]) || oneOf(mode, AOV_HOTKEY_MODES, 'AOV mode');

  checkKeys(opts, MOUNT_OPTIONS, 'mountViewer options');
  const quality = oneOf(opts.quality ?? 'high', Object.keys(PROFILES), 'quality') ?? 'high', profile = PROFILES[quality];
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
  const rendererOptions = Object.fromEntries(RENDERER_OPTIONS.map((k) => [k, opts[k] ?? profile[k]]).filter(([, v]) => v !== undefined));
  rendererOptions.onDeviceLost = (info) => { note(`The graphics card was lost: ${info?.reason ?? 'unknown reason'}.`); opts.onDeviceLost?.(info); };
  rendererOptions.onDeviceRestored = () => { dirty = true; opts.onDeviceRestored?.(); schedule(); };

  rendererOptions.onNeedsFrame = () => { dirty = true; };

  const make = {
    async webgpu() {
      if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('navigator.gpu missing');
      const r = new (await import('../gpu/index.mjs')).WebGpuCinemaRenderer(rendererOptions);
      await r.init(canvas);
      return r;
    },
    async webgl2() {
      const r = new (await import('./webgl2.mjs')).WebGl2FallbackRenderer(canvas, { ...rendererOptions, ownsCanvas });
      await r.init(canvas);
      return r;
    },
    async software() { return new SoftwareRenderer(canvas, rendererOptions).init(); },
  };
  const order = ['webgpu', 'webgl2', 'software'], failed = [];
  let renderer = null, backend = null;
  for (const name of wanted === 'auto' ? order : opts.strictBackend ? [wanted] : order.slice(order.indexOf(wanted))) {
    // A canvas that handed out one kind of context cannot hand out another.
    if (failed.length && ownsCanvas) { const fresh = makeCanvas(host, opts.ariaLabel); fresh.width = canvas.width; fresh.height = canvas.height; canvas.replaceWith(fresh); canvas = fresh; }
    try { renderer = await make[name](); backend = name; break; } catch (e) {
      failed.push({ backend: name, error: e?.message ?? String(e) });
      if (opts.debug || name === wanted || (name === 'webgpu' && typeof navigator !== 'undefined' && navigator.gpu)) console?.warn?.(`[Gelatin4] Backend "${name}" unavailable:`, e?.message ?? e);
    }
  }
  if (!renderer) throw new Error(`No viewer backend initialized (${failed.map((e) => `${e.backend}: ${e.error}`).join('; ')})`);

  renderer.resize(size.backingW, size.backingH, size.dpr);
  renderer.setAOVMode(aov);
  const camera = new OrbitCameraController({ ...(opts.camera ?? {}), reducedMotion: opts.reducedMotion ?? opts.camera?.reducedMotion, aspect: size.backingW / size.backingH });
  const cameraGiven = ['eye', 'target', 'distance'].some((k) => opts.camera?.[k] != null);
  const times = new FrameTimes();
  let scene = readScene(null), mounting = true, loads = 0, framed = false;
  let elapsed = 0, frames = 0, stepped = false, lastTick = 0, raf = 0, onScreen = true, pageShown = typeof document === 'undefined' || !document.hidden;
  let picks = Promise.resolve(), resizeTimer = 0;

  /** Parts of the canvas with a camera each, see setViews(). Empty: the main camera fills it. */
  let views = [], picking = 0;
  const edges = ([x, y, w, h], width, height) => { const x0 = Math.round(x * width), y0 = Math.round(y * height); return [x0, y0, Math.max(1, Math.round((x + w) * width) - x0), Math.max(1, Math.round((y + h) * height) - y0)]; };
  const panes = (width, height) => (views.length ? views : [{ camera, rect: [0, 0, 1, 1] }]).map((v) => {
    const box = edges(v.rect, width, height);
    return { box, state: v.camera.getCameraState(box[2] / box[3]) };
  });
  const aspect = () => { const [, , w, h] = edges(views.find((v) => v.camera === camera)?.rect ?? [0, 0, 1, 1], size.backingW, size.backingH); return w / h; };
  const view = () => camera.getCameraState(aspect());
  const render = (width, height, force) => panes(width, height).every(({ box, state }, i) => renderer.render(state, elapsed, views.length ? { force: force || i > 0, viewport: box, clear: i === 0 } : { force }) !== false);

  /** The one way a frame is drawn. False when the renderer did not draw, for example because it lost the graphics card; `dirty` then stays. */
  const draw = (force = true) => {
    const start = performance.now();
    if (disposed || !render(size.backingW, size.backingH, force)) return false;
    dirty = false; frames++; times.add(start);
    return true;
  };
  const whyNotDrawn = () => (disposed ? 'the viewer is disposed' : handle.getTelemetry().deviceLost ? 'the graphics card is lost' : 'the renderer did not draw a frame');

  const commitResize = () => {
    clearTimeout(resizeTimer); resizeTimer = 0;
    const r = host.getBoundingClientRect?.();
    // An element that is hidden for a while has no size. Its picture keeps the one it had.
    if (disposed || (r && !(r.width > 0 && r.height > 0))) return;
    const now = measure();
    if (opts.ignoreAddressBarResize && now.cssW === size.cssW && Math.abs(now.cssH - size.cssH) < 130 && now.dpr === size.dpr) return;
    if (now.backingW === size.backingW && now.backingH === size.backingH && now.dpr === size.dpr) return;
    size = now; renderer.resize(size.backingW, size.backingH, size.dpr); dirty = true;
  };
  const onResize = () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(commitResize, opts.resizeDebounceMs ?? 120); };

  const checkMaterial = (m, where = `material "${m.id ?? m.name ?? 'unnamed'}"`) => {
    // What defineMaterial() returns has more keys; normalizeMaterial() checks those.
    if (!m.fieldGraph) checkKeys(m, MATERIAL_KEYS, where, REMOVED_MATERIAL_KEYS);
  };
  const checkEnvironment = (env) => { if (env && typeof env === 'object') checkKeys(env, ENVIRONMENT_KEYS, 'environment', REMOVED_ENVIRONMENT_KEYS); };

  // Calls that go straight to the renderer. `miss` is the answer after dispose() and where the backend cannot do it.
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
  const read = (name, miss) => () => renderer[name]?.() ?? miss;

  /** Where a world point lands on screen, in view `index` of setViews(). */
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

  /** Brightness of the canvas, and how much of it differs from its first pixel. */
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
    backend,
    get canvas() { return canvas; },
    get renderer() { return renderer; },
    capabilities() { return { ...renderer.capabilities(), fallbackHistory: [...failed] }; },

    async setScene(next, { autoFrame, padding = 1.25 } = {}) {
      if (disposed) return null;
      const turn = ++loads, first = mounting, given = typeof next === 'function' ? await next(handle) : await next;
      if (disposed || turn !== loads) return null;
      const loaded = readScene(given);
      for (const m of [...loaded.materials, ...loaded.objects.map((o) => o.material)]) if (m && typeof m === 'object') checkMaterial(m);
      checkEnvironment(loaded.environment);
      if (backend !== 'webgpu') loaded.objects = loaded.objects.filter((o) => {
        try { completeEntry(loaded, o); return true; } catch (e) { note(`Object "${o.id}" is not drawn: ${e.message}`); return false; }
      });
      // Edits made while the shaders compile already belong to the new scene.
      scene = loaded;
      const ready = renderer.setScene(scene);
      if (first && opts.environment != null) renderer.setEnvironment(opts.environment);
      const hasContent = scene.objects.length > 0 || scene.scatterLayers?.length > 0;
      if (autoFrame ?? (opts.autoFrame !== false && !cameraGiven && !framed && hasContent)) { camera.frameBounds(scene, padding, { aspect: aspect() }); framed = true; }
      dirty = true;
      await ready;
      if (disposed || turn !== loads) return null;
      dirty = true;
      return scene;
    },

    // Edits. `ref` is an object's or material's id or name. A number is a pick id for an object, and for a material its index.
    add(object) {
      if (backend === 'webgpu' || disposed) return call('addObject', false)(object);
      const refuse = (why) => { note(`add("${object?.id ?? ''}"): ${why}`); return false; };
      if (!object?.mesh?.positions?.length) return refuse('it needs a mesh with positions.');
      if (object.id != null && scene.objects.some((o) => o.id === String(object.id))) return refuse('the scene already has an object with this id. Remove it first, or use another id.');
      let id = String(object.id ?? `obj_${scene.objects.length}`);
      for (let n = 2; scene.objects.some((o) => o.id === id); n++) id = `obj_${scene.objects.length}#${n}`;
      const entry = { ...object, id, pickId: resolveUniquePickId(id, new Set(scene.objects.map((o) => o.pickId)), object.pickId ?? null) };
      try { completeEntry(scene, entry); } catch (e) { return refuse(e.message); }
      const done = call('addObject', false)(entry);
      return done !== false && done !== -1;
    },
    remove: call('removeObject', false),
    setVisible: call('setVisible', false),
    setMesh: call('setMesh', false),
    updateTransform(ref, transform) {
      try { return call('updateTransform', false)(ref, transform); } catch (e) { note(`${e.message} The object was not moved.`); return false; }
    },
    /** Move many objects: `[{ id, pos, rot, quat, scale, matrix }]`. Returns how many were moved. */
    updateTransforms(list) {
      if (renderer.updateTransforms) return call('updateTransforms', 0)(list);
      return list.reduce((n, t) => n + Number(handle.updateTransform(t.id, t.matrix ?? t)), 0);
    },
    updateMaterial(ref, patch) {
      if (!patch || typeof patch !== 'object') { note(`updateMaterial("${ref}") needs an object with the settings to change.`); return false; }
      checkMaterial(patch, `updateMaterial("${ref}")`);
      return call('updateMaterial', false)(ref, patch);
    },
    setUniform: call('setUniform', false),
    /** `setTexture(ref, source)` sets the colour map; `setTexture(ref, slot, source)` any map. A null source takes it away. */
    setTexture(ref, slot, source) { return call('setTexture', false)(ref, typeof slot === 'string' && Object.hasOwn(TEXTURE_SHORT, slot) ? TEXTURE_SHORT[slot] : slot, source); },
    updateSkinMatrices: call('updateSkinMatrices', false),
    updateMorphWeights: call('updateMorphWeights', false),
    updateLights: call('updateLights'),
    setLights: call('setLights'),

    /** What is drawn at a pixel. `reason` says why a miss means nothing, when no frame could be looked at. */
    pickAt(x, y, { space } = {}) {
      const next = picks.then(async () => {
        const k = space === 'css' ? size.dpr : 1, px = x * k, py = y * k;
        const unknown = () => ({ hit: false, pickId: 0, id: null, objectId: null, name: null, layer: null, objectIndex: -1, x: Math.floor(px), y: Math.floor(py), reason: whyNotDrawn() });
        if (disposed) return unknown();
        commitResize();
        if (dirty && !draw()) return unknown();
        if (!views.length) return renderer.pickAt(px, py, view());
        const all = panes(size.backingW, size.backingH), i = all.findLastIndex(({ box: [x0, y0, w, h] }) => px >= x0 && py >= y0 && px < x0 + w && py < y0 + h);
        if (i < 0) return { ...unknown(), reason: 'no view covers this pixel' };
        // Ids are looked up with the camera of the last frame, so that camera goes last, without showing it, and the loop waits.
        const { box, state } = all[i];
        picking++; dirty = true;
        try {
          if (renderer.render(state, elapsed, { force: true, viewport: box, targetTexture: null }) === false) return unknown();
          const hit = await renderer.pickAt(((px - box[0]) / box[2]) * size.backingW, ((py - box[1]) / box[3]) * size.backingH, state);
          return { ...hit, x: Math.floor(px), y: Math.floor(py), view: i };
        } finally { picking--; }
      });
      picks = next.catch(() => { /* the caller of this pick is told; the next one goes on */ });
      return next;
    },

    whenTexturesReady: later('whenTexturesReady'),
    whenHdriReady: later('whenHdriReady', null),
    setHDRI: later('setHDRI', null),
    setTAA: later('setTAA'),
    setSSR: later('setSSR'),
    resetTAA: call('resetTAA'),
    setEnvironment(env) { checkEnvironment(env); call('setEnvironment')(env); },
    setAOVMode(mode) {
      const found = disposed ? null : readAov(mode);
      if (!found) return;
      aov = found; renderer.setAOVMode(aov); dirty = true;
      opts.onAovChange?.(aov);
    },

    /**
     * Draw lines through `points`, `[[x, y, z], ...]` or a flat array, as an object of the scene. The same id again replaces them,
     * and `remove(id)` takes them away. With `pairs` every two points are a line of their own.
     */
    drawLines(id, points, { color = '#ffffff', closed = false, pairs = false } = {}) {
      if (disposed) return false;
      if (backend === 'software') { note('drawLines() needs WebGPU or WebGL 2; this viewer draws with software, so the lines are not shown.'); return false; }
      const positions = Float32Array.from(Array.isArray(points) ? points.flat() : points ?? []), n = positions.length / 3;
      if (!Number.isInteger(n) || n < 2 || (pairs && n % 2) || !positions.every(Number.isFinite)) { note(`drawLines("${id}") needs at least two points of three numbers${pairs ? ', two for every line' : ''}.`); return false; }
      const count = pairs ? n : (closed ? n : n - 1) * 2;
      const mesh = { positions, indices: Uint32Array.from({ length: count }, (_, i) => (pairs ? i : ((i >> 1) + (i & 1)) % n)), topology: 'line-list' };
      if (scene.objects.some((o) => o.id === String(id))) return handle.setMesh(String(id), mesh) && handle.updateMaterial(String(id), { color });
      return handle.add({ id, mesh, material: { color, unlit: true }, castShadow: false });
    },

    /**
     * Show several cameras in one canvas: `[{ camera, rect }]`, drawn in order. `rect` is `[x, y, width, height]` in parts of the
     * canvas from its top left corner; `camera` is a pose as setCamera() takes, or left out for the main camera. Call it again to
     * move them; an empty list shows the main camera alone.
     */
    setViews(list) {
      if (disposed) return false;
      if (list?.length && backend !== 'webgpu') { note(`setViews() needs WebGPU; this viewer draws with ${backend} and shows the main camera only.`); return false; }
      const bad = (list ?? []).find(({ rect } = {}) => !(rect?.length === 4 && rect.every((v) => v >= 0 && v <= 1) && rect[2] > 0 && rect[3] > 0));
      if (bad !== undefined) { note(`setViews: rect is [x, y, width, height] with numbers from 0 to 1, got ${JSON.stringify(bad?.rect)}.`); return false; }
      views = (list ?? []).map((v) => ({ rect: [...v.rect], camera: v.camera ? new OrbitCameraController({ ...v.camera }) : camera }));
      dirty = true;
      return true;
    },

    /**
     * Draw what `camera` sees into a texture, for a mirror, a screen in the scene or a map. Give the result to setTexture(). To keep
     * it up to date, pass it back as `texture` and set it again. On the fallbacks it is drawn in software, so keep it small there.
     */
    renderToTexture(pose, { width = 512, height = 512, texture = null } = {}) {
      if (disposed) return null;
      const state = new OrbitCameraController({ ...pose }).getCameraState(width / height);
      dirty = true;
      if (renderer.renderToTexture) return renderer.renderToTexture(state, elapsed, { width, height, texture });
      const r = renderSoftware(scene, state, { width, height, time: elapsed, environment: renderer.environment });
      return { rgba: r.rgba, width: r.width, height: r.height };
    },

    // For custom passes.
    addComputePass: call('addComputePass', null),
    addRenderPass: call('addRenderPass', null),
    addShadowPass: call('addShadowPass', null),
    addPickPass: call('addPickPass', null),
    removePickPass: call('removePickPass'),
    removeCustomPass: call('removeCustomPass'),
    clearCustomPasses: call('clearCustomPasses'),
    registerShadowBounds: call('registerShadowBounds'),
    unregisterShadowBounds: call('unregisterShadowBounds'),
    requestDepthResolve: call('requestDepthResolve'),
    getMainSceneBindGroupLayout: read('getMainSceneBindGroupLayout', null),
    getMainSceneBindGroup: read('getMainSceneBindGroup', null),
    getFrameBuffer: read('getFrameBuffer', null),
    getMsaaCount: read('getMsaaCount', 1),
    getResolvedDepthView: read('getResolvedDepthView', null),
    getPrevViewProj: read('getPrevViewProj', null),
    hasValidPrevDepth: read('hasValidPrevDepth', false),

    async runGpuBenchmark(frameCount = 120) {
      const n = Math.max(1, Number(frameCount) | 0);
      if (disposed) return { frames: 0, totalMs: 0, wallMsPerFrame: 0, uncappedFps: 0 };
      if (renderer.runGpuBenchmark) return renderer.runGpuBenchmark(n, view());
      const start = performance.now();
      for (let i = 0; i < n; i++) renderer.render(view(), elapsed + i / 60, { force: true });
      renderer.gl?.finish?.();
      const ms = Math.max(0.001, performance.now() - start);
      return { frames: n, totalMs: round(ms, 2), wallMsPerFrame: round(ms / n, 3), uncappedFps: round((1000 * n) / ms, 1) };
    },

    /** Point the camera at the scene, at given bounds, or at the scene with another padding. */
    frame(what = null, padding = 1.25) {
      if (disposed) return null;
      const number = typeof what === 'number', state = camera.frameBounds(number ? scene : what ?? scene, number ? what : padding, { aspect: aspect() });
      framed = dirty = true;
      return state;
    },
    getCamera: view,
    setCamera(pose, poseOpts = {}) { if (disposed) return null; camera.setPose(pose, poseOpts); dirty = true; return view(); },

    /** Numbers of the last frame. Frame rate is the time between frames, and null until two were drawn. */
    getTelemetry() {
      const t = renderer.getTelemetry();
      return {
        ...t, ...times.stats(), backend, quality, aovMode: aov, width: size.backingW, height: size.backingH, dpr: size.dpr,
        paused: !(onScreen && pageShown), reducedMotion: camera.reducedMotion, deviceLost: Boolean(t.deviceLost ?? t.contextLost),
      };
    },

    /** Move the clock by `seconds` and draw. The clock then stands still until the next call, unless `resumeRealtime` is set. */
    async advance(seconds = 1 / 60, { maxStep = 0, waitGpu = true, resumeRealtime = false } = {}) {
      if (disposed) return { time: elapsed, frameIndex: frames, rendered: false };
      commitResize();
      stepped = !resumeRealtime;
      const total = Math.max(0, Number(seconds) || 0), steps = maxStep > 0 && total > maxStep ? Math.ceil(total / maxStep) : 1;
      for (let s = 0; s < steps; s++) { elapsed += total / steps; camera.update(total / steps); runTick(total / steps); }
      const rendered = draw();
      if (waitGpu) await renderer.device?.queue.onSubmittedWorkDone().catch(() => { /* the card was lost; `rendered` says what was drawn */ });
      return { time: elapsed, frameIndex: frames, rendered };
    },

    /** Where a world point, or an object given by id, name or pick id, is on screen. */
    project(what, { space, view: index } = {}) {
      const p = projector(space, index);
      if (Array.isArray(what) || ArrayBuffer.isView(what)) { const at = p.point(what); return { ...at, visible: at.inView, bboxPx: null }; }
      const o = findObject(scene, what);
      return o ? p.object(o) : { found: false, x: NaN, y: NaN, cssX: NaN, cssY: NaN, ndc: [NaN, NaN, NaN], inFront: false, inView: false, visible: false, bboxPx: null };
    },

    /** What is on screen, as data. Whatever could not be found out is null, and `unknown` says why. */
    inspect({ samplePixels: sample = true } = {}) {
      commitResize();
      const unknown = {}, drawn = dirty || (sample && backend !== 'software') ? draw() : true, p = projector(), { state } = p, tel = handle.getTelemetry();
      let pixels = { canvasBlack: null, nonBgPixelPct: null, meanLuma: null };
      if (!sample) unknown.pixels = 'samplePixels is false';
      else if (!drawn) unknown.pixels = whyNotDrawn();
      else try { pixels = samplePixels(); } catch (e) { unknown.pixels = `the canvas could not be read: ${e.message}`; }
      if (tel.fps === null) unknown.fps = 'fewer than two frames were drawn in a row';
      const shadowKnown = renderer.isInShadowRange?.(state.target) ?? null;
      if (shadowKnown === null) unknown.inShadowRange = renderer.isInShadowRange ? 'the last frame had no sun shadow' : `the ${backend} renderer does not report it`;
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
        objectCount: objects.length, materialCount: scene.materials.length, lightCount: renderer.lightCount ?? 0,
        warnings: [...warnings], loadErrors: renderer.getLoadErrors?.() ?? [], ...pixels, objects, unknown,
      };
    },

    /**
     * A picture of the current view as PNG bytes. `backend` on the result says what drew it: the software renderer steps in
     * when the canvas cannot be drawn or read, and then `reason` says why. Waits for pictures and shaders that are on their way.
     */
    async capturePNG(o = {}) {
      if (!disposed) await renderer.whenTexturesReady();
      if (disposed) throw new Error('[Gelatin4] capturePNG: the viewer is disposed.');
      commitResize();
      const width = Math.max(1, Math.round(o.width || size.backingW)), height = Math.max(1, Math.round(o.height || size.backingH));
      const mode = (o.aov !== undefined && readAov(o.aov)) || aov, state = camera.getCameraState(width / height);
      let reason = null;
      if (backend !== 'software' && !o.useSoftware) {
        const resized = width !== size.backingW || height !== size.backingH;
        let copy = null;
        if (resized) renderer.resize(width, height, size.dpr);
        if (mode !== aov) renderer.setAOVMode(mode);
        try {
          if (!render(width, height, true)) reason = whyNotDrawn(); else copy = copyCanvas(canvas, width, height).copy;
        } catch (e) { reason = e.message; }
        if (mode !== aov) renderer.setAOVMode(aov);
        if (resized) renderer.resize(size.backingW, size.backingH, size.dpr);
        if (resized || mode !== aov) draw();
        if (copy) try { return Object.assign(await canvasPng(copy), { backend }); } catch (e) { reason = e.message; }
        warnOnce(`capturePNG: ${reason}; the picture is drawn in software instead.`);
      }
      const r = renderSoftware(scene, state, { width, height, aov: mode, time: elapsed, environment: renderer.environment });
      return Object.assign(encodePNG(r.rgba, r.width, r.height), { backend: 'software', ...(reason ? { reason } : {}) });
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      if (raf) cancelAnimationFrame(raf);
      clearTimeout(resizeTimer);
      resizes?.disconnect(); visibility?.disconnect();
      if (typeof window !== 'undefined') window.removeEventListener?.('resize', onResize);
      if (typeof document !== 'undefined') document.removeEventListener?.('visibilitychange', onPageShown);
      camera.dispose(); renderer.dispose();
      if (ownsCanvas) canvas.remove();
      scene = readScene(null);
    },
  };
  // Other names for the same calls.
  Object.assign(handle, {
    addObject: handle.add, removeObject: handle.remove, updateMesh: handle.setMesh, updateTexture: handle.setTexture, updateObjectTransform: handle.updateTransform, pick: handle.pickAt,
  });

  if (opts.interactive !== false) {
    camera.attach(canvas, {
      onChange() { dirty = true; },
      onClick(info) { if (!disposed) handle.pickAt(info.x, info.y, { space: 'css' }).then((hit) => { if (!disposed) opts.onPick?.(hit.hit ? hit : null); }, (e) => console.error('[Gelatin4] pickAt failed:', e)); },
      onAovHotkey(mode) { handle.setAOVMode(mode); },
    });
  } else if (canvas.style) canvas.style.touchAction = 'pan-y';

  const runTick = (dt) => {
    if (typeof opts.onTick !== 'function') return;
    try { opts.onTick(dt, elapsed, handle); } catch (e) { console.error('[Gelatin4] onTick error:', e); }
    dirty = true;
  };
  const animated = typeof opts.onTick === 'function' || (opts.continuous !== false && backend !== 'software');
  const tick = (now) => {
    raf = 0;
    if (disposed || !onScreen || !pageShown) return;
    try {
      const dt = lastTick > 0 ? Math.min(0.1, Math.max(0, (now - lastTick) / 1000)) : 1 / 60;
      lastTick = now;
      if (!stepped && !camera.reducedMotion) elapsed += dt;
      if (camera.update(dt)) dirty = true;
      if (!stepped) runTick(dt);
      if (!picking && (dirty || (animated && !camera.reducedMotion && !stepped))) draw(false);
    } catch (e) { console.error('[Gelatin4] render loop error:', e); } finally { schedule(); }
  };
  const schedule = () => { if (!disposed && !raf && onScreen && pageShown && typeof requestAnimationFrame === 'function') raf = requestAnimationFrame(tick); };
  const wake = () => { if (onScreen && pageShown && !raf) { lastTick = 0; dirty = true; schedule(); } };

  const onPageShown = () => { pageShown = !document.hidden; wake(); };
  let resizes = null, visibility = null;
  if (typeof ResizeObserver !== 'undefined') { resizes = new ResizeObserver(onResize); resizes.observe(host); } else if (typeof window !== 'undefined') window.addEventListener?.('resize', onResize);
  if (opts.pauseWhenHidden !== false) {
    if (typeof IntersectionObserver !== 'undefined') { visibility = new IntersectionObserver((seen) => { onScreen = seen[seen.length - 1]?.isIntersecting ?? true; wake(); }, { threshold: 0.01 }); visibility.observe(host); }
    if (typeof document !== 'undefined') document.addEventListener?.('visibilitychange', onPageShown);
  }

  try { await handle.setScene(sceneOrFactory); } catch (e) { handle.dispose(); throw e; }
  mounting = false;
  opts.onBackendSelected?.(backend, handle.capabilities());
  draw();
  schedule();
  return handle;
}

/** A fetched file is a scene, or a document of the scene planner (see src/ir), which is built here. */
async function readSceneJson(json) {
  if (!json || Array.isArray(json) || json.objects) return json;
  // Loaded only when needed: it brings the shape generators and the layout solver with it.
  const { isIRDocument, materializeIRToScene } = await import('../ir/index.mjs');
  return isIRDocument(json) ? materializeIRToScene(json) : json;
}

/**
 * Load a `<gelatin-viewer src="...">` scene URL.
 * Security note: URLs ending in `.json` are fetched as static JSON; any other URL is loaded via
 * dynamic ES module `import()`. Never pass untrusted user input directly to the `src` attribute.
 */
async function loadSceneSrc(src) {
  const s = String(src || '').trim(); if (!s) return null;
  if (/\.json(\?|#|$)/i.test(s)) { const r = await fetch(s); if (!r.ok) throw new Error(`Fetch "${s}" (${r.status})`); return readSceneJson(await r.json()); }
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
        super();
        this._v = null;
        this._ps = null;
        this._psOpts = undefined;
        this._psSeq = 0;
        this._psResolvers = [];
        this._pendingEnv = undefined;
        this._pendingCam = undefined;
        this._pendingAov = undefined;
        this._tk = 0;
        const sh = this.attachShadow({ mode: 'open' });
        sh.innerHTML = `<style>:host{display:block;position:relative;width:100%;height:100%;min-height:200px;overflow:hidden;contain:layout style size;background:#0d1016}.stage{width:100%;height:100%;position:relative;outline:none}:host(:focus-within) .stage{outline:2px solid #58a6ff;outline-offset:-2px}.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}</style><div class="stage" part="stage" role="application" aria-roledescription="3D viewport" aria-label="Gelatin 4 interactive 3D viewer"></div><div class="sr-only" aria-live="polite"></div>`;
        this._st = sh.querySelector('.stage'); this._lr = sh.querySelector('.sr-only');
      }
      get viewer() { return this._v; }
      _ann(t) { if (this._lr) this._lr.textContent = t; }
      _em(n, detail) { this.dispatchEvent(new CustomEvent(n, { detail, bubbles: true, composed: true })); }
      _flushQueuedSceneResolvers(winSeq, result) {
        const list = this._psResolvers;
        this._psResolvers = [];
        for (const item of list) item.resolve(item.seq === winSeq ? result : null);
      }
      async connectedCallback() {
        if (!this.hasAttribute('role')) this.setAttribute('role', 'region');
        if (!this.hasAttribute('aria-label')) this.setAttribute('aria-label', '3D Viewport');
        await this._mount();
      }
      async _mount() {
        const tk = ++this._tk; this._v?.dispose(); this._v = null;
        const src = this.getAttribute('src'), rm = this.hasAttribute('reduced-motion') ? ['', 'true', '1', 'reduce'].includes(this.getAttribute('reduced-motion')) : undefined;
        const startSeq = this._psSeq;
        let sc = this._ps;
        if (!sc && src) { try { sc = await loadSceneSrc(src); } catch (e) { if (tk === this._tk) this._em('gelatin-error', { error: e, phase: 'load', src }); return; } }
        if (tk !== this._tk || !this.isConnected) return;
        try {
          const h = await mountViewer(this._st, sc, {
            preferredBackend: this.getAttribute('backend') || 'auto', quality: this.getAttribute('quality') || 'high',
            aov: this.getAttribute('aov') || 'beauty', environment: this.getAttribute('environment') || undefined,
            reducedMotion: rm, ariaLabel: this.getAttribute('aria-label') || 'Gelatin 4 interactive 3D scene',
            onPick: (p) => { if (p) this._ann(`Selected ${p.name || p.id}`); else this._ann(''); this._em('gelatin-pick', p); },
            onAovChange: (m) => { this._ann(`View mode: ${m}`); this._em('gelatin-aov-change', { aov: m }); },
          });
          if (tk !== this._tk || !this.isConnected) { h.dispose(); return; }
          this._v = h;
          // Replay calls made while mounting.
          if (this._psSeq !== startSeq) {
            const latestSeq = this._psSeq;
            const applied = await h.setScene(this._ps, this._psOpts);
            if (tk !== this._tk || !this.isConnected) { this._flushQueuedSceneResolvers(-1, null); return; }
            this._flushQueuedSceneResolvers(latestSeq, applied);
          } else if (this._psResolvers.length > 0) {
            this._flushQueuedSceneResolvers(startSeq, sc);
          }
          if (this._pendingEnv !== undefined) { h.setEnvironment(this._pendingEnv); this._pendingEnv = undefined; }
          if (this._pendingAov !== undefined) { h.setAOVMode(this._pendingAov); this._pendingAov = undefined; }
          if (this._pendingCam !== undefined) { h.setCamera(this._pendingCam.pose, this._pendingCam.opts); this._pendingCam = undefined; }
          this._em('gelatin-ready', { backend: h.backend, capabilities: h.capabilities() });
        } catch (e) {
          this._flushQueuedSceneResolvers(-1, null);
          if (tk === this._tk) this._em('gelatin-error', { error: e, phase: 'mount' });
        }
      }
      async attributeChangedCallback(name, o, n) {
        if (o === n || !this.isConnected) return;
        if (name === 'aov') {
          if (this._v) this._v.setAOVMode(n || 'beauty');
          else this._pendingAov = n || 'beauty';
        } else if (name === 'environment' && n) {
          if (this._v) this._v.setEnvironment(n);
          else this._pendingEnv = n;
        } else if (name === 'src') {
          if (!this._v) await this._mount();
          else { const tk = this._tk; try { const s = await loadSceneSrc(n); if (tk === this._tk && this._v) await this._v.setScene(s); } catch (e) { this._em('gelatin-error', { error: e, phase: 'load', src: n }); } }
        } else if (name === 'quality' || name === 'reduced-motion' || name === 'backend') await this._mount();
      }
      setScene(s, o) {
        this._ps = s;
        this._psOpts = o;
        const seq = ++this._psSeq;
        if (this._v) return this._v.setScene(s, o);
        return new Promise((resolve) => {
          // Supersede any earlier queued scene promises immediately with null
          for (const prev of this._psResolvers) prev.resolve(null);
          this._psResolvers = [{ seq, resolve }];
        });
      }
      setEnvironment(e) {
        if (this._v) this._v.setEnvironment(e);
        else this._pendingEnv = e;
      }
      setCamera(pose, pOpts) {
        if (this._v) return this._v.setCamera(pose, pOpts);
        this._pendingCam = { pose, opts: pOpts };
        return null;
      }
      setAOVMode(m) {
        if (this._v) this._v.setAOVMode(m);
        else this._pendingAov = m;
        this.setAttribute('aov', String(m));
      }
      frame(b, p) { return this._v?.frame(b, p) ?? null; }
      capturePNG(o) { return this._v ? this._v.capturePNG(o) : Promise.reject(new Error('[Gelatin4] capturePNG: the <gelatin-viewer> is not ready; wait for "gelatin-ready".')); }
      disconnectedCallback() {
        this._tk++;
        this._flushQueuedSceneResolvers(-1, null);
        this._v?.dispose();
        this._v = null;
      }
    };
  }
  customElements.define(tagName, cachedEl); return cachedEl;
}
