// @gelatin/engine/viewer/viewer-io — Lazy-loaded PNG encoding, software PNG capture, WebGPU init, WebGL 2 TDR fallback, and <gelatin-viewer> mount helpers
import {
  ANYTHING, buildGpuDeviceDesc, clamp, computeBounds, createWarnOnce, didYouMean, encodePNG, entryTransform, ENV_MODES, ENVIRONMENT_KEYS, findObject, linearToSrgb,
  MATERIAL_KEYS, numberFrom, oneOf as oneOfRule, parseColorLinear, readLight, readOptions, REMOVED_ENVIRONMENT_KEYS, REMOVED_MATERIAL_KEYS,
  resolveUniquePickId, timeOfDayPatch, transformBounds, vec3, warnOnce, warnUnknownKeys,
} from '../core/index.mjs';
import { FrameTimes } from '../gpu/frame-times.mjs';
import { OCEAN_WAVES } from '../gpu/ocean.mjs';
import { writePose } from '../gpu/live-scene.mjs';
import { OrbitCameraController, AOV_HOTKEY_MODES } from './camera.mjs';

export const VIEWER_PROFILES = /* @__PURE__ */ Object.freeze({
  mobile: { maxDpr: 1.5, shadowSize: 1024, msaa: 1, ssao: true, ssgi: false, shadows: true, pbrTexSize: 512, softwareMaxDim: 320, drs: true },
  low: { maxDpr: 1, shadowSize: 512, msaa: 1, ssao: false, ssgi: false, shadows: false, pbrTexSize: 256, softwareMaxDim: 320, drs: false },
  medium: { maxDpr: 1.5, shadowSize: 1024, msaa: 1, ssao: true, ssgi: false, shadows: true, softwareMaxDim: 480, drs: false },
  high: { maxDpr: 2, shadowSize: 1536, softwareMaxDim: 640, drs: false },
  cinema: { maxDpr: 2, shadowSize: 2048, softwareMaxDim: 640, drs: false },
});

const RENDERER_OPTIONS = 'environment antialias powerPreference extraFieldMaterials msaa anisotropy ssao contactShadows ssgi ssr ssrVndf taa shadows shadowSize sunCascades pbrTexSize maxExternalTextureSize compactTextures pbrLayers preserveDrawingBuffer prewarmPipelines gpu alphaMode forceBaseline gpuCull deferMaterialVariants recoveryBackoffMs maxFieldPipelines toneMapping froxelFog gi rvt atmosphere swRaster floatingOrigin timestampQueries taaMotionWeight taaJitterScale edgeSmoothing shadowRefreshMs trackVram scatterSkyMap'.split(' ');
const MOUNT_OPTIONS = /* @__PURE__ */ new Set([
  ...RENDERER_OPTIONS,
  ...'preferredBackend strictBackend quality maxDpr aov interactive ignoreAddressBarResize resizeDebounceMs softwareMaxDim camera autoFrame continuous pauseWhenHidden reducedMotion ariaLabel debug onPick onAovChange onBackendSelected onTick onDeviceLost onDeviceRestored onDeviceLostPermanent signal drs targetFrameMs grid'.split(' '),
]);

export function detectAutoQuality(info = null) {
  const ua = typeof navigator !== 'undefined' ? String(navigator.userAgent || '') : '';
  const desc = info ? `${info.vendor || ''} ${info.architecture || ''} ${info.device || ''} ${info.description || ''}` : '';
  if (/mali|adreno|powervr|imgtec|apple-gpu-mobile/i.test(desc) || /Mobi|Android|iPhone|iPad|iPod|Mobile/i.test(ua)) return 'mobile';
  if (/swiftshader|llvmpipe|software|warp/i.test(desc) || (typeof navigator !== 'undefined' && navigator.deviceMemory > 0 && navigator.deviceMemory <= 4)) return 'medium';
  return 'high';
}

export function prepareMountConfig(opts, note, oneOf) {
  warnUnknownKeys(opts, MOUNT_OPTIONS, (_code, text, key) => note(`mountViewer options: "${key}" ${text}`));
  const requestedQuality = oneOf(opts.quality ?? 'auto', ['auto', ...Object.keys(VIEWER_PROFILES)], 'quality') ?? 'auto';
  const quality = requestedQuality === 'auto' ? detectAutoQuality(null) : requestedQuality;
  const profile = VIEWER_PROFILES[quality];
  const wanted = oneOf(opts.preferredBackend ?? 'auto', ['auto', 'webgpu', 'webgl2', 'software'], 'preferredBackend') ?? 'auto';
  const rendererOptions = Object.fromEntries(RENDERER_OPTIONS.map((k) => [k, opts[k] ?? profile[k]]).filter(([, v]) => v !== undefined));
  return { requestedQuality, quality, profile, wanted, rendererOptions };
}

export function readViewerScene(input) {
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

const ASYNC_SETTINGS = /* @__PURE__ */ (() => {
  const space = oneOfRule(['backing', 'css']), pixels = numberFrom(1), view = numberFrom(0), A = ANYTHING;
  return {
    setScene: { autoFrame: A, padding: numberFrom(0.01) },
    pickAt: { space, layerMask: numberFrom(0) },
    setHDRI: { intensity: numberFrom(0), rotation: numberFrom(), background: A, size: A, extractSun: A },
    advance: { maxStep: numberFrom(0), waitGpu: A, resumeRealtime: A },
    capturePNG: { width: pixels, height: pixels, aov: A, useSoftware: A },
    flyTo: { duration: numberFrom(0), easing: A, saveHome: A },
    project: { space, view },
    inspect: { samplePixels: A },
    setViews: { rect: A, camera: A },
    drawLines: { id: A, color: A, colors: A, opacity: A, width: A, lineWidth: A, worldUnits: A, closed: A, pairs: A, dashSize: A, gapSize: A, blending: A, depthTest: A, depthWrite: A, layerMask: A, renderOrder: A },
    renderToTexture: { width: pixels, height: pixels, texture: A, format: A, opaqueOnly: A, mipmaps: A, clipPlane: A, excludeIds: A, gpuTexture: A, colorAttachments: A, depthTexture: A, stencil: A, draw: A, toneMapping: A, customOnly: A, layerMask: A },
  };
})();

export function readAsyncOption(call, obj, note) {
  return readOptions(obj, ASYNC_SETTINGS[call], call, null, note);
}

export function checkSceneKeys(scene, note) {
  const checkMat = (m, where) => { if (m && typeof m === 'object' && !m.fieldGraph) warnUnknownKeys(m, MATERIAL_KEYS, (_c, t, k) => note(`${where}: "${k}" ${t}`), REMOVED_MATERIAL_KEYS); };
  for (const m of [...(scene.materials ?? []), ...(scene.objects ?? []).flatMap((o) => (Array.isArray(o?.material) ? o.material : [o?.material]))]) {
    if (m && typeof m === 'object' && !Array.isArray(m)) checkMat(m, `material "${m.id ?? m.name ?? 'unnamed'}"`);
  }
  if (scene.environment && typeof scene.environment === 'object') {
    warnUnknownKeys(scene.environment, ENVIRONMENT_KEYS, (_c, t, k) => note(`environment: "${k}" ${t}`), REMOVED_ENVIRONMENT_KEYS);
  }
  if (Array.isArray(scene.lights)) scene.lights.forEach((light, i) => readLight(light, i, note));
  else if (scene.lights != null) note(`Lights must be a list, got ${typeof scene.lights}.`);
}

const FLY_EASINGS = /* @__PURE__ */ Object.freeze({
  linear: (t) => t,
  quadInOut: (t) => (t < 0.5 ? 2 * t * t : 1 - ((-2 * t + 2) ** 2) / 2),
  cubicOut: (t) => 1 - (1 - t) ** 3,
  cubicInOut: (t) => (t < 0.5 ? 4 * t * t * t : 1 - ((-2 * t + 2) ** 3) / 2),
  expoOut: (t) => (t >= 1 ? 1 : 1 - (2 ** (-10 * t))),
});

const GELATIN_EL_STYLE = `<style>:host{display:block;position:relative;width:100%;height:100%;min-height:200px;overflow:hidden;contain:layout style size;background:#0d1016}.stage{width:100%;height:100%;position:relative;outline:none}:host(:focus-within) .stage{outline:2px solid #58a6ff;outline-offset:-2px}.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap}</style>`;

export async function initWebGpuRenderer(ctx) {
  const { WebGpuCinemaRenderer, canvas, rendererOptions, signal, earlyAdapter, note, requestedQuality, detectAutoQuality, profiles, opts, preScene, size, aov, makeAbortError } = ctx;
  let earlyErr = null;
  const gpuPair = !rendererOptions.gpu && earlyAdapter
    ? await earlyAdapter.then(async (adapter) => {
      if (!adapter) return null;
      if (adapter.earlyErr) { earlyErr = adapter.earlyErr; return null; }
      try {
        const desc = buildGpuDeviceDesc(adapter, Boolean(rendererOptions.forceBaseline));
        if (rendererOptions.timestampQueries && !rendererOptions.forceBaseline && adapter.features?.has?.('timestamp-query')) {
          desc.requiredFeatures = [...(desc.requiredFeatures ?? []), 'timestamp-query'];
        }
        const device = await adapter.requestDevice(desc);
        if (signal?.aborted) { try { device.destroy(); } catch { /* gone */ } return null; }
        return { adapter, device, ownsDevice: true };
      } catch (err) {
        earlyErr = err;
        return { adapter };
      }
    }).catch((err) => { earlyErr = err; return null; })
    : null;
  if (earlyErr) note(`WebGPU early init failed: ${earlyErr?.message ?? earlyErr}`);
  if (signal?.aborted) {
    if (gpuPair?.ownsDevice) try { gpuPair.device?.destroy?.(); } catch { /* gone */ }
    throw makeAbortError(signal.reason);
  }
  const initOpts = gpuPair && !rendererOptions.gpu ? { ...rendererOptions, gpu: gpuPair } : rendererOptions;
  let r = new WebGpuCinemaRenderer(initOpts), info;
  try { info = await r.init(canvas); } catch (e) {
    throw earlyErr ? new Error(`${e?.message ?? e} (early GPU init: ${earlyErr?.message ?? earlyErr})`, { cause: e }) : e;
  }
  let quality = ctx.quality;
  if (requestedQuality === 'auto' && info?.adapterInfo) {
    const refined = detectAutoQuality(info.adapterInfo);
    if (refined !== quality) {
      quality = refined;
      if (quality === 'mobile' && opts.msaa === undefined && opts.antialias === undefined && r.getMsaaCount() > 1) {
        r.dispose();
        r = new WebGpuCinemaRenderer({ ...rendererOptions, msaa: 1, ssao: true, ssgi: false, shadows: true, shadowSize: opts.shadowSize ?? 1024, pbrTexSize: opts.pbrTexSize ?? 512 });
        await r.init(canvas);
      }
    }
  }
  let earlySceneReady = null, earlySceneDone = false, earlySceneErr = null;
  if (preScene && !signal?.aborted) {
    r.resize(size.backingW, size.backingH, size.dpr);
    r.setAOVMode(aov);
    try {
      earlySceneReady = r.setScene(preScene);
      if (opts.environment != null) r.setEnvironment(opts.environment);
      earlySceneDone = true;
    } catch (e) { earlySceneErr = e; }
  }
  return { renderer: r, quality, profile: profiles[quality], earlySceneReady, earlySceneDone, earlySceneErr };
}

export async function canvasPng(copy) {
  const blob = await (copy.convertToBlob ? copy.convertToBlob({ type: 'image/png' }) : new Promise((done) => { copy.toBlob(done, 'image/png'); }));
  if (!blob) throw new Error('the browser could not encode the picture');
  return new Uint8Array(await blob.arrayBuffer());
}

export async function captureViewerPng(ctx, rawOpts) {
  const o = readAsyncOption('capturePNG', rawOpts, ctx.note);
  if (!ctx.isDisposed()) await ctx.whenTexturesReady();
  if (ctx.isDisposed()) throw new Error('[Gelatin] capturePNG: the viewer is disposed.');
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
    (ctx.note ?? warnOnce)(`capturePNG: ${reason}; the picture is drawn in software instead.`);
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

const DEFAULT_MAX_SCENE_BYTES = 16 * 1024 * 1024;
const DEFAULT_MAX_JSON_DEPTH = 32;
const DEFAULT_MAX_JSON_WORK = 2_000_000;
const FORBIDDEN_JSON_KEYS = /* @__PURE__ */ new Set(['__proto__', 'constructor', 'prototype']);

function validateSceneJson(root, { maxDepth = DEFAULT_MAX_JSON_DEPTH, maxWork = DEFAULT_MAX_JSON_WORK } = {}) {
  if (!root || typeof root !== 'object') return root;
  const stack = [[root, 0]];
  let work = 0;
  while (stack.length) {
    const [node, depth] = stack.pop();
    if (depth > maxDepth) throw new Error(`Scene JSON exceeds maximum nesting depth (${maxDepth}).`);
    if (Array.isArray(node)) {
      work += node.length + 1;
      if (work > maxWork) throw new Error(`Scene JSON exceeds maximum work budget (${maxWork}).`);
      for (let i = 0; i < node.length; i++) {
        const v = node[i];
        if (v && typeof v === 'object') stack.push([v, depth + 1]);
      }
    } else {
      const keys = Object.keys(node);
      work += keys.length + 1;
      if (work > maxWork) throw new Error(`Scene JSON exceeds maximum work budget (${maxWork}).`);
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        if (FORBIDDEN_JSON_KEYS.has(k)) throw new Error(`Scene JSON contains forbidden key "${k}".`);
        const v = node[k];
        if (v && typeof v === 'object') stack.push([v, depth + 1]);
      }
    }
  }
  return root;
}

async function readBoundedResponseJson(res, src, maxBytes) {
  const lenHdr = res.headers?.get?.('content-length');
  if (lenHdr != null && lenHdr !== '') {
    const declared = Number(lenHdr);
    if (Number.isFinite(declared) && declared > maxBytes) {
      await res.body?.cancel?.().catch(() => { /* best-effort stream cancel */ });
      throw new Error(`Scene "${src}" exceeds maximum size (${declared} > ${maxBytes} bytes).`);
    }
  }
  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader();
    const chunks = [];
    let total = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const bytes = value instanceof Uint8Array ? value : new Uint8Array(value);
      total += bytes.byteLength;
      if (total > maxBytes) {
        await reader.cancel?.().catch(() => { /* best-effort stream cancel */ });
        throw new Error(`Scene "${src}" exceeds maximum size (${total} > ${maxBytes} bytes).`);
      }
      chunks.push(bytes);
    }
    const merged = new Uint8Array(total);
    let offset = 0;
    for (const c of chunks) { merged.set(c, offset); offset += c.byteLength; }
    return JSON.parse(new TextDecoder().decode(merged));
  }
  if (typeof res.text === 'function') {
    const text = await res.text();
    const byteLen = typeof TextEncoder !== 'undefined' ? new TextEncoder().encode(text).byteLength : text.length * 2;
    if (byteLen > maxBytes) throw new Error(`Scene "${src}" exceeds maximum size (${byteLen} > ${maxBytes} bytes).`);
    return JSON.parse(text);
  }
  return res.json();
}

export async function loadSceneSrc(src, opts = {}) {
  const s = String(src || '').trim(); if (!s) return null;
  const allowModuleSrc = opts?.allowModuleSrc === true;
  const maxBytes = Number.isFinite(opts?.maxBytes) && opts.maxBytes > 0 ? opts.maxBytes : DEFAULT_MAX_SCENE_BYTES;
  const isModuleLike = /\.(?:m?js|cjs)(\?|#|$)/i.test(s) || /^data:\s*(?:text|application)\/(?:javascript|ecmascript)/i.test(s);
  if (isModuleLike && !allowModuleSrc) {
    throw new Error(`Refusing to dynamically import "${s}" without explicit allowModuleSrc: true; <gelatin-viewer src> loads JSON/IR only.`);
  }
  if (allowModuleSrc && !/\.json(\?|#|$)/i.test(s)) {
    const url = typeof window !== 'undefined' && window.location ? new URL(s, window.location.href).href : s;
    const m = await import(/* @vite-ignore */ url);
    return m.default ?? m.buildScene ?? m.createScene ?? m.scene ?? m;
  }
  const r = await fetch(s);
  if (!r.ok) throw new Error(`Fetch "${s}" (${r.status})`);
  const json = await readBoundedResponseJson(r, s, maxBytes);
  validateSceneJson(json, opts);
  return readSceneJson(json);
}

export function drawFallbackPoints(handle, scene, pointsOrOpts, opts = {}) {
  const isCfg = pointsOrOpts && !Array.isArray(pointsOrOpts) && !ArrayBuffer.isView(pointsOrOpts) && typeof pointsOrOpts === 'object';
  const c = isCfg ? { ...pointsOrOpts, ...opts } : { ...opts, positions: pointsOrOpts };
  const id = String(c.id ?? `points_${scene.objects.length}`);
  const positions = Float32Array.from(Array.isArray(c.positions) ? c.positions.flat() : c.positions ?? []);
  const mesh = { positions, topology: 'point-list', ...(c.colors ? { colors: c.colors } : null), ...(c.sizes ? { sizes: c.sizes } : null) };
  const material = { color: c.color ?? '#ffffff', unlit: true, pointSize: c.size ?? 4, sizeAttenuation: Boolean(c.sizeAttenuation), pointShape: c.shape ?? 'disc', ...(c.opacity !== undefined ? { opacity: c.opacity } : null), ...(c.texture !== undefined ? { baseColorTexture: c.texture } : null), ...(c.blending ? { blending: c.blending } : null), ...(c.depthTest !== undefined ? { depthTest: c.depthTest } : null), ...(c.depthWrite !== undefined ? { depthWrite: c.depthWrite } : null) };
  if (scene.objects.some((x) => x.id === id)) { handle.setMesh(id, mesh); handle.updateMaterial(id, material); }
  else handle.add({ id, mesh, material, transform: c.transform, castShadow: false });
  return id;
}

export function addFallbackSprite(handle, scene, id, opts = {}) {
  const key = String(id ?? `sprite_${scene.objects.length}`);
  const o = opts ?? {};
  const sc = o.scale == null ? [1, 1, 1] : typeof o.scale === 'number' ? [o.scale, o.scale, 1] : [o.scale[0] ?? 1, o.scale[1] ?? o.scale[0] ?? 1, o.scale[2] ?? 1];
  const mesh = {
    positions: new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    uvs: new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
    topology: 'sprite',
  };
  const material = { color: o.color ?? '#ffffff', unlit: true, doubleSided: true, billboard: o.cylindrical ? 'cylindrical' : true, spriteRotation: o.rotation ?? 0, spriteCenter: o.center ?? [0.5, 0.5], sizeAttenuation: o.sizeAttenuation !== false, ...(o.opacity !== undefined ? { opacity: o.opacity } : null), ...(o.texture !== undefined ? { baseColorTexture: o.texture } : null), ...(o.blending ? { blending: o.blending } : null), ...(o.depthTest !== undefined ? { depthTest: o.depthTest } : null), ...(o.depthWrite !== undefined ? { depthWrite: o.depthWrite } : null) };
  handle.add({ id: key, mesh, material, transform: { pos: o.pos ?? [0, 0, 0], scale: sc }, castShadow: false });
  return key;
}

export function buildReferenceGrid(gridOpt) {
  const c = typeof gridOpt === 'object' && gridOpt ? gridOpt : {}, sz = Math.max(2, Number(c.size) || 20), st = Math.max(0.1, Number(c.step) || 1);
  const y = Number.isFinite(Number(c.y)) ? Number(c.y) : 0, h = sz * 0.5, n = Math.floor(sz / st), pts = [];
  for (let i = 0; i <= n; i++) { const v = -h + i * st; pts.push(v, y, -h, v, y, h, -h, y, v, h, y, v); }
  const positions = Float32Array.from(pts);
  return { id: '__gelatin_grid__', name: 'Reference Grid', mesh: { positions, indices: Uint32Array.from({ length: positions.length / 3 }, (_, i) => i), topology: 'line-list' }, material: { color: c.color ?? '#4a5568', unlit: true }, castShadow: false, receiveShadow: false };
}

export async function setViewerShadows(ctx, enabled, strength) {
  if (ctx.isDisposed()) return;
  if (enabled === 'vsm' || (enabled && typeof enabled === 'object')) return ctx.setVsm(enabled === 'vsm' ? true : enabled);
  const r = ctx.renderer(), on = Boolean(enabled);
  if (!on && r.getWorldSubsystems?.()?.vsmActive) await r.setVsm?.(false);
  if (typeof r.setShadows === 'function') {
    ctx.markDirty();
    await r.setShadows(on, strength);
    ctx.markDirty();
    return;
  }
  const cur = r.environment?.shadowStrength;
  if (!on) {
    if (typeof cur === 'number' && cur > 0.001) ctx.setSaved(cur);
    r.setEnvironment({ shadowStrength: 0 });
  } else {
    if (ctx.shadowsDisabledAtMount) ctx.note('setShadows(true): shadows were disabled at mount; pass shadows: true to mountViewer() to enable shadow maps.');
    const prev = ctx.getSaved();
    const target = typeof strength === 'number' && Number.isFinite(strength)
      ? Math.max(0, Math.min(1, strength))
      : (prev && prev > 0.001 ? prev : (typeof cur === 'number' && cur > 0.001 ? cur : 1));
    ctx.setSaved(target);
    r.setEnvironment({ shadowStrength: target });
  }
  r.resetTAA?.();
  ctx.markDirty();
}

export function startViewerFlight(ctx, pose, rawFlyOpts) {
  if (ctx.isDisposed()) return Promise.resolve({ completed: false, cancelled: true, camera: null });
  const { duration = 1.2, easing = 'cubicInOut', saveHome = false } = readAsyncOption('flyTo', rawFlyOpts, ctx.note);
  let ease = FLY_EASINGS.cubicInOut;
  if (typeof easing === 'function') ease = easing;
  else if (typeof easing === 'string') {
    const names = Object.keys(FLY_EASINGS);
    const found = names.find((n) => n.toLowerCase() === easing.toLowerCase());
    if (found) ease = FLY_EASINGS[found];
    else ctx.note(`flyTo: unknown easing "${easing}" (valid: ${names.join(', ')}).${didYouMean(easing, names)}`);
  }
  const camera = ctx.camera, asp = ctx.aspect(), start = camera.getCameraState(asp);
  const probe = new OrbitCameraController({
    ...start, ortho: start.ortho, orthoHeight: start.orthoHeight ?? undefined,
    minDistance: camera.minDistance, maxDistance: camera.maxDistance, aspect: asp, reducedMotion: true, onWarning: ctx.note,
  });
  probe.setPose(pose ?? {}, { immediate: true });
  const end = probe.getCameraState(asp);
  probe.dispose();

  const dYaw = ((((end.yaw - start.yaw) + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  const finish = () => { camera.setPose(end, { immediate: true, saveHome: Boolean(saveHome) }); ctx.markDirty(); };
  if (duration <= 0 || camera.reducedMotion) {
    finish();
    return Promise.resolve({ completed: true, cancelled: false, camera: ctx.view() });
  }
  let elapsed = 0;
  return new Promise((resolve) => {
    const active = {
      resolve,
      step(dt) {
        elapsed += Math.max(0, dt);
        const rawT = camera.reducedMotion || duration <= 0 ? 1 : Math.min(1, elapsed / duration);
        if (rawT >= 1) {
          ctx.clearFlight(active);
          finish();
          resolve({ completed: true, cancelled: false, camera: ctx.view() });
          return true;
        }
        const k = ease(rawT), mix = (x, y) => x + (y - x) * k, ortho = Boolean(start.ortho && end.ortho);
        const upRaw = vec3.lerp(start.up, end.up, k);
        camera.setPose({
          target: vec3.lerp(start.target, end.target, k), up: vec3.len(upRaw) > 1e-6 ? vec3.normalize(upRaw) : end.up,
          yaw: start.yaw + dYaw * k, pitch: mix(start.pitch, end.pitch), distance: mix(start.distance, end.distance),
          fovY: mix(start.fovY, end.fovY), near: mix(start.near, end.near), far: mix(start.far, end.far), ortho,
          ...(ortho && start.orthoHeight != null && end.orthoHeight != null ? { orthoHeight: mix(start.orthoHeight, end.orthoHeight) } : {}),
        }, { immediate: true });
        ctx.markDirty();
        return true;
      },
    };
    ctx.setFlight(active);
  });
}

export async function advanceViewer(ctx, seconds, rawOpts) {
  const { maxStep = 0, waitGpu = true, resumeRealtime = false } = rawOpts === undefined ? {} : readAsyncOption('advance', rawOpts, ctx.note);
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
    const gl = new (await import('./webgl2.mjs')).WebGl2FallbackRenderer(canvas, ctx.rendererOptions);
    await gl.init(canvas);
    const pic = gl.renderToTexture ? null : (await ctx.loadSoftware()).renderSoftware;
    if (ctx.isDisposed()) { gl.dispose(); return; }
    const { prevEnv, prevPose, size, scaled, aov, scene, liveLights, liveHdri, prevSkyMap } = ctx.swapRenderer(gl, pic);
    gl.resize(...scaled, size.dpr);
    gl.setAOVMode(aov);
    gl.setScene(scene);
    if (prevEnv) gl.setEnvironment?.(prevEnv);
    if (liveLights) gl.setLights?.(liveLights);
    if (liveHdri) gl.setHDRI?.(liveHdri.source, liveHdri.settings);
    if (prevSkyMap) gl.setScatterSkyMap?.(prevSkyMap);
    ctx.finishFallback(prevPose);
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
  if (!st.styled) { st.styled = true; st.sh?.insertAdjacentHTML?.('afterbegin', GELATIN_EL_STYLE); }
  const tk = ++st.tk; st.v?.dispose(); st.v = null;
  const emit = (n, detail) => el.dispatchEvent(new CustomEvent(n, { detail, bubbles: true, composed: true }));
  const ann = (t) => { if (st.lr) st.lr.textContent = t; };
  const src = el.getAttribute('src'), rm = el.hasAttribute('reduced-motion') ? ['', 'true', '1', 'reduce'].includes(el.getAttribute('reduced-motion')) : undefined;
  const startSeq = st.psSeq;
  const srcSeq = (st.srcSeq = (st.srcSeq || 0) + 1);
  let sc = st.ps;
  if (!sc && src) { try { sc = await loadSceneSrc(src); } catch (e) { if (tk === st.tk && srcSeq === st.srcSeq) emit('gelatin-error', { error: e, phase: 'load', src }); return; } }
  if (tk !== st.tk || srcSeq !== st.srcSeq || !el.isConnected) return;
  try {
    const h = await mountViewer(st.st, sc, {
      preferredBackend: el.getAttribute('backend') || 'auto', quality: el.getAttribute('quality') || 'auto',
      aov: el.getAttribute('aov') || 'beauty', environment: el.getAttribute('environment') || undefined,
      reducedMotion: rm, ariaLabel: el.getAttribute('aria-label') || 'Gelatin interactive 3D scene',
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
      const tk = st.tk, seq = (st.srcSeq = (st.srcSeq || 0) + 1);
      try { const s = await loadSceneSrc(n); if (seq === st.srcSeq && tk === st.tk && st.v) await st.v.setScene(s); }
      catch (e) {
        if (seq === st.srcSeq && tk === st.tk) {
          el.dispatchEvent(new CustomEvent('gelatin-error', { detail: { error: e, phase: 'load', src: n }, bubbles: true, composed: true }));
        }
      }
    }
  } else if (name === 'quality' || name === 'reduced-motion' || name === 'backend') await mountGelatinEl(el, st, mountViewer);
}

/** Lazy-loaded world-space MSDF / runtime Unicode SDF text helper (`0 B` in `@gelatin/engine/viewer`). */
export async function addViewerText(viewer, id, text, opts = {}) {
  const { createMsdfText } = await import('./msdf-text.mjs');
  return createMsdfText(viewer, id, text, opts);
}

/** Lazy-loaded interactive 3D transform gizmo (`0 B` in `@gelatin/engine/viewer`). */
export async function createViewerTransformGizmo(viewer, opts = {}) {
  const { createTransformGizmo } = await import('./transform-gizmo.mjs');
  return createTransformGizmo(viewer, opts);
}

export function copyCanvas(source, width, height) {
  const copy = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(width, height) : Object.assign(document.createElement('canvas'), { width, height });
  const ctx = copy.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, width, height);
  return { copy, ctx };
}

const round = (v, digits) => Number(v.toFixed(digits));
const worldMatrix = (o) => entryTransform(o).matrix;
const worldBounds = (o) => {
  const local = o.mesh?.bounds ?? (o.mesh?.positions ? computeBounds(o.mesh.positions) : null);
  return local && transformBounds(local, worldMatrix(o));
};

export function findSolidContainingCamera(scene, eye, worldBoundsFn = worldBounds) {
  for (const o of scene.objects ?? []) {
    if (o.visible === false || o.id === '__gelatin_grid__') continue;
    const rawMat = Array.isArray(o.material) ? o.material[0] : o.material;
    const mat = typeof rawMat === 'object' ? rawMat : scene.materials?.find((m) => m?.id === rawMat);
    if ((o.layer ?? mat?.layer ?? 'opaque') !== 'opaque' || mat?.doubleSided || (mat?.transmission ?? 0) > 0.05 || (mat?.opacity ?? 1) < 0.99 || (o.topology ?? o.mesh?.topology ?? 'triangle-list') !== 'triangle-list') continue;
    const b = worldBoundsFn(o);
    if (b && [0, 1, 2].every((i) => b.max[i] - b.min[i] >= 0.05 && eye[i] > b.min[i] + 1e-3 && eye[i] < b.max[i] - 1e-3)) return o;
  }
  return null;
}

export function createViewerProjector(panes, size, space, index = 0) {
  const all = panes(size.backingW, size.backingH), { box, state } = all[index] ?? all[0], css = space === 'css', toCss = css ? 1 : size.dpr;
  const kx = css ? size.cssW / size.backingW : 1, ky = css ? size.cssH / size.backingH : 1, vp = state.viewProjGL;
  const x0 = box[0] * kx, y0 = box[1] * ky, w = box[2] * kx, h = box[3] * ky;
  const point = (p) => {
    const [cx, cy, cz, cw] = [0, 1, 2, 3].map((k) => vp[k] * p[0] + vp[k + 4] * p[1] + vp[k + 8] * p[2] + vp[k + 12]);
    const inFront = cw > 1e-6, iw = Math.abs(cw) > 1e-6 ? 1 / cw : 0, ndc = [cx * iw, cy * iw, cz * iw], x = x0 + (ndc[0] * 0.5 + 0.5) * w, y = y0 + (0.5 - ndc[1] * 0.5) * h;
    return { x, y, cssX: x / toCss, cssY: y / toCss, ndc, inFront, inView: inFront && ndc.every((v) => v >= -1 && v <= 1) };
  };
  const object = (o) => {
    const box3 = worldBounds(o), visible = o.visible !== false, middle = point(box3?.center ?? worldMatrix(o).slice(12, 15));
    if (!box3) return { found: true, id: o.id, ...middle, visible: visible && middle.inView, bboxPx: null };
    const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => point([0, 1, 2].map((axis) => ((k >> axis) & 1 ? box3.max : box3.min)[axis]))).filter((c) => c.inFront);
    const xs = corners.map((c) => c.x), ys = corners.map((c) => c.y);
    const b = corners.length ? { minX: Math.min(...xs), minY: Math.min(...ys), maxX: Math.max(...xs), maxY: Math.max(...ys) } : null;
    const inView = middle.inView || Boolean(b && b.maxX >= x0 && b.minX <= x0 + w && b.maxY >= y0 && b.minY <= y0 + h);
    return { found: true, id: o.id, ...middle, inFront: middle.inFront || corners.length > 0, inView, visible: visible && inView, bboxPx: b && { ...b, width: b.maxX - b.minX, height: b.maxY - b.minY } };
  };
  return { point, object, state, x0, y0, w, h };
}

export function sampleViewerPixels(canvas) {
  const w = 64, h = 48, data = copyCanvas(canvas, w, h).ctx.getImageData(0, 0, w, h).data, n = w * h;
  let luma = 0, brightest = 0, other = 0;
  for (let i = 0; i < data.length; i += 4) {
    luma += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
    brightest = Math.max(brightest, data[i], data[i + 1], data[i + 2]);
    if (Math.abs(data[i] - data[0]) + Math.abs(data[i + 1] - data[1]) + Math.abs(data[i + 2] - data[2]) > 18) other++;
  }
  return { canvasBlack: brightest <= 2 || luma / n < 1, meanLuma: round(luma / n, 2), nonBgPixelPct: round((other / n) * 100, 2) };
}

export function projectViewer(ctx, what, settings) {
  ctx.renderer.flushPendingPositions?.();
  const { space, view: index } = readAsyncOption('project', settings, ctx.note);
  const p = createViewerProjector(ctx.panes, ctx.size, space, index);
  if (Array.isArray(what) || ArrayBuffer.isView(what)) { const at = p.point(what); return { ...at, visible: at.inView, bboxPx: null }; }
  const o = findObject(ctx.scene, what);
  return o ? p.object(o) : { found: false, x: NaN, y: NaN, cssX: NaN, cssY: NaN, ndc: [NaN, NaN, NaN], inFront: false, inView: false, visible: false, bboxPx: null };
}

export function inspectViewer(ctx, settings) {
  const { renderer, scene, backend, size, elapsed, aov, warnings, note, dirty, draw, commitResize, whyNotDrawn, canvas, panes, getTelemetry } = ctx;
  renderer.flushPendingPositions?.();
  const { samplePixels: sample = true } = readAsyncOption('inspect', settings, note);
  commitResize();
  const unknown = {}, drawn = dirty || (sample && backend !== 'software') ? draw() : true, p = createViewerProjector(panes, size), { state } = p, tel = getTelemetry();
  let pixels = { canvasBlack: null, nonBgPixelPct: null, meanLuma: null };
  if (!sample) unknown.pixels = 'samplePixels is false';
  else if (!drawn) unknown.pixels = whyNotDrawn();
  else try { pixels = sampleViewerPixels(canvas); } catch (e) { unknown.pixels = `the canvas could not be read: ${e.message}`; }
  if (tel.fps === null) unknown.fps = 'fewer than two frames were drawn in a row';
  const shadowKnown = renderer.isInShadowRange(state.target);
  if (shadowKnown === null) unknown.inShadowRange = 'the last frame had no sun shadow';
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
}

export function setViewerTimeOfDay(handle, renderer, hour, todOpts = null) {
  const patch = timeOfDayPatch(hour, todOpts);
  if (todOpts && typeof todOpts === 'object') {
    const { azimuthOffset: _a, latitude: _l, ...rest } = todOpts;
    Object.assign(patch, rest);
    if (rest.sunDir == null && (rest.sunElevation != null || rest.sunAzimuth != null)) delete patch.sunDir;
  }
  handle.setEnvironment(patch);
  return renderer.environment ?? patch;
}

export function drawViewerLines(handle, scene, note, idOrPts, pointsOrOpts, settings) {
  const named = typeof idOrPts === 'string', id = named ? idOrPts : (pointsOrOpts?.id ?? `lines_${scene.objects.length}`);
  const pts = named ? pointsOrOpts : idOrPts, o = readAsyncOption('drawLines', named ? settings : pointsOrOpts, note);
  const positions = Float32Array.from(Array.isArray(pts) ? pts.flat() : pts ?? []), n = positions.length / 3;
  if (!Number.isInteger(n) || n < 2 || (o.pairs && n % 2) || !positions.every(Number.isFinite)) { note(`drawLines("${id}") needs at least two points of three numbers${o.pairs ? ', two for every line' : ''}.`); return false; }
  const count = o.pairs ? n : (o.closed ? n : n - 1) * 2;
  const mesh = { positions, indices: Uint32Array.from({ length: count }, (_, i) => (o.pairs ? i : ((i >> 1) + (i & 1)) % n)), topology: 'line-list', ...(o.colors ? { colors: o.colors } : null) };
  const mat = { color: o.color ?? '#ffffff', unlit: true, ...(o.opacity !== undefined ? { opacity: o.opacity } : null), ...(o.width != null || o.lineWidth != null ? { lineWidth: o.lineWidth ?? o.width } : null), ...(o.worldUnits !== undefined ? { lineWorldUnits: o.worldUnits } : null), ...(o.dashSize != null || o.gapSize != null ? { lineDash: [o.dashSize ?? 4, o.gapSize ?? 2] } : null), ...(o.blending ? { blending: o.blending } : null), ...(o.depthTest !== undefined ? { depthTest: o.depthTest } : null), ...(o.depthWrite !== undefined ? { depthWrite: o.depthWrite } : null) };
  if (scene.objects.some((x) => x.id === String(id))) return handle.setMesh(String(id), mesh) && handle.updateMaterial(String(id), mat);
  const ok = handle.add({ id, mesh, material: mat, castShadow: false, ...(o.layerMask !== undefined ? { layerMask: o.layerMask } : null), ...(o.renderOrder !== undefined ? { renderOrder: o.renderOrder } : null) });
  return named ? ok : (ok ? String(id) : false);
}

export function setViewerViews(list, backend, camera, note) {
  if (list?.length && backend === 'software') { note(`setViews() needs WebGPU or WebGL 2; this viewer draws with ${backend} and shows the main camera only.`); return null; }
  const bad = (list ?? []).find(({ rect } = {}) => !(rect?.length === 4 && rect.every((v) => v >= 0 && v <= 1) && rect[2] > 0 && rect[3] > 0));
  if (bad !== undefined) { note(`setViews: rect is [x, y, width, height] with numbers from 0 to 1, got ${JSON.stringify(bad?.rect)}.`); return null; }
  for (const v of list ?? []) readAsyncOption('setViews', v, note);
  return (list ?? []).map((v) => ({ rect: [...v.rect], camera: v.camera ? new OrbitCameraController({ ...v.camera, onWarning: note }) : camera }));
}

export function renderViewerToTexture(ctx, pose, settings) {
  const o = readAsyncOption('renderToTexture', settings, ctx.note), width = o.width ?? 512, height = o.height ?? 512;
  const state = new OrbitCameraController({ ...pose, onWarning: ctx.note }).getCameraState(width / height);
  ctx.markDirty();
  if (ctx.renderer.renderToTexture) return ctx.renderer.renderToTexture(state, ctx.elapsed, { ...o, width, height });
  if (o.opaqueOnly) warnOnce(`The ${ctx.renderer.backend === 'software' ? 'software' : 'WebGL 2'} backend does not draw "opaqueOnly": offscreen captures draw all layers. WebGPU draws it.`);
  const r = ctx.softwarePicture(ctx.scene, state, { width, height, time: ctx.elapsed, environment: ctx.renderer.environment, layerMask: o.layerMask ?? ctx.camLayerMask });
  return { rgba: r.rgba, width: r.width, height: r.height };
}

/** Attach non-enumerable DRS, batch-transform, and Wave 6 extension helpers onto `handle` (`0 B` in eager `/viewer`). */
export function attachViewerExtensions(handle, ctx) {
  const { isDisposed, getRenderer, getScene, touch, mut, call, later, getDrs, setDrs, setAuto, getOrbit, setOrbit, getCamMask, setCamMask } = ctx;
  Object.defineProperties(handle, Object.fromEntries(Object.entries({
    getDrsScale: getDrs,
    setDrsEnabled: setDrs,
    updateTransformXYZ: (ref, x, y, z) => (isDisposed() ? false : (touch(), getRenderer().updateTransformXYZ ? getRenderer().updateTransformXYZ(ref, x, y, z) : getRenderer().updateTransform(ref, { pos: [x, y, z] }))),
    updatePositions: (ids, xyz) => (isDisposed() ? 0 : (touch(), getRenderer().updatePositions ? getRenderer().updatePositions(ids, xyz) : 0)),
    setAutoRender: setAuto,
    setOrbitEnabled: setOrbit,
    getOrbitEnabled: getOrbit,
    setRenderOrder: mut('setRenderOrder'),
    setLayerMask: mut('setLayerMask'),
    setCameraLayerMask: setCamMask,
    getCameraLayerMask: () => getRenderer().getCameraLayerMask?.() ?? getCamMask(),
    setSelection: (ids, selOpts) => {
      const r = getRenderer();
      if (isDisposed() || !r.setSelection) return false;
      touch();
      const res = r.setSelection(ids, selOpts);
      if (res && typeof res.then === 'function') res.then(() => { if (!isDisposed()) touch(); }, () => { /* caller handles rejection */ });
      return res;
    },
    compactMemory: (o) => (isDisposed() ? { compacted: false, freedBytes: 0, freedMB: 0 } : (getRenderer().compactMemory?.(o) ?? { compacted: false, freedBytes: 0, freedMB: 0 })),
    setMsaaCount: (count) => { if (isDisposed()) return 1; const r = getRenderer(); const n = r.setMsaaCount ? r.setMsaaCount(count) : (r.getMsaaCount?.() ?? 1); touch(); return n; },
    setAnisotropy: (level) => { if (isDisposed()) return 4; const r = getRenderer(); const n = r.setAnisotropy ? r.setAnisotropy(level) : (r.getAnisotropy?.() ?? 4); touch(); return n; },
    setSunCascades: (count) => { if (isDisposed()) return 2; const r = getRenderer(); const n = r.setSunCascades ? r.setSunCascades(count) : (r.getSunCascades?.() ?? 2); touch(); return n; },
    getLastSubmissionPromise: () => (isDisposed() ? Promise.resolve() : (getRenderer().getLastSubmissionPromise?.() ?? Promise.resolve())),
    getTimings: (opts) => (isDisposed()
      ? { cpuSubmitMs: 0, gpuFrameMs: null, gpuFrameSpanMs: null, gpuSampleFrameId: null, gpuDroppedSamples: 0, passTimingsMs: null, samples: [] }
      : (getRenderer().getTimings?.(opts) ?? { cpuSubmitMs: 0, gpuFrameMs: null, gpuFrameSpanMs: null, gpuSampleFrameId: null, gpuDroppedSamples: 0, passTimingsMs: null, samples: [] })),
    createExternalTexture: call('createExternalTexture', null),
    updateTexture: (targetOrSrc, slot) => (isDisposed() || !getRenderer().updateTexture ? false : (touch(), getRenderer().updateTexture(targetOrSrc, slot))),
    createPlanarReflection: later('createPlanarReflection', null),
    addPlanarMirror: later('addPlanarMirror', null),
    addText: (id, text, textOpts) => (isDisposed() ? Promise.resolve(null) : addViewerText(handle, id, text, textOpts)),
    createTransformGizmo: (gizmoOpts) => (isDisposed() ? Promise.resolve(null) : createViewerTransformGizmo(handle, { ...gizmoOpts, getScene })),
  }).map(([k, value]) => [k, { value, enumerable: false }])));
}

// --- Lazy-loaded WebGL 2 cold shaders (water/glass/field), texture refresh, & Software 2D selection outline ---

const glf = (n) => (Number.isInteger(n) ? `${n}.` : String(n));

export const GL_WATER_VS = `
float ws=clamp(E[6].y/8.,.15,2.2),a=pow(ws,.85)*(1.-smoothstep(140.,420.,length(wp.xz-E[0].xz))*.72),c=0.;vec3 q=wp,o=vec3(0.);vec2 h=vec2(0.);
const vec3 wa[6]=vec3[6](${OCEAN_WAVES.map((w) => `vec3(${w.slice(0, 3).map(glf)})`)});const vec3 wb[6]=vec3[6](${OCEAN_WAVES.map((w) => `vec3(${w.slice(3).map(glf)})`)});
for(int i=0;i<6;i++){vec2 d=wa[i].xy;float k=TAU/wb[i].x,e=wa[i].z*a,f=k*dot(d,q.xz)-sqrt(9.81*k)*wb[i].z*(.7+.3*ws)*TIME,s=sin(f),g=cos(f);o+=vec3(wb[i].y*e*d.x*g,e*s,wb[i].y*e*d.y*g);h+=k*e*d*g;c+=max(s,0.)*wb[i].y;}
wp+=o;wn=normalize(vec3(-h.x,1.,-h.y));at.x=c;`;

export const glFieldFs = (source, fields, extSpecs = null, opts = null) => {
  const s = String(source || '');
  const worldN = opts?.normalSpace === 'world';
  const hScale = opts?.heightUnits === 'metres' ? '1.' : '.35';
  const inBody = /\bstruct\s+G4FieldInput\s*\{([^}]*)\}/.exec(s)?.[1] ?? '';
  const outBody = /\bstruct\s+G4MaterialOut\s*\{([^}]*)\}/.exec(s)?.[1] ?? '';
  const hasIn = (k) => new RegExp(`\\b${k}\\b`).test(inBody);
  const hasOut = (k) => new RegExp(`\\b${k}\\b`).test(outBody);
  const usePom = Boolean(/\bfloat\s+g4_eval_material_height\b/.test(s) && /\bG4_POM_MIN\b/.test(s));
  const needDpPos = usePom || hasIn('dpPos') || hasIn('dposDx') || hasIn('dposDy');
  const needDpUv = usePom || hasIn('dpUv') || hasIn('duvDx') || hasIn('duvDy');
  const needDpLocal = hasIn('dpLocalPos') || hasIn('dlocalDx') || hasIn('dlocalDy') || (usePom && hasIn('localPos'));
  const buildFi = (posE, uvE, lpE) => {
    const fmMap = {
      pos: posE, normal: 'G', uv: uvE, time: 'TIME',
      curvature: 'at.x', cavity: 'at.y', thickness: 'at.w',
      viewDir: 'vDir(wp)', cameraPos: '(E[0].xyz+RTE.xyz)',
      tangent: 'wtF', worldTan: 'wtF', uv1: 'uv1', localPos: lpE, vertexScalar: '0.',
      sceneAO: 'sMk.x', contactProximity: 'sMk.y', rainShelter: 'sMk.z',
      dpPos: 'sqrt(g4_dx*g4_dx+g4_dy*g4_dy)', dpUv: 'sqrt(g4_ux*g4_ux+g4_uy*g4_uy)', dpLocalPos: 'sqrt(g4_lx*g4_lx+g4_ly*g4_ly)',
      duvDx: 'g4_ux', duvDy: 'g4_uy', dposDx: 'g4_dx', dposDy: 'g4_dy', dlocalDx: 'g4_lx', dlocalDy: 'g4_ly',
    };
    let args;
    if (inBody) {
      args = [];
      for (const fm of inBody.matchAll(/\b(float|int|uint|bool|vec[234])\s+([A-Za-z_][A-Za-z0-9_]*)\s*;/g)) {
        const ftp = fm[1], fnm = fm[2];
        if (fnm === 'vCol' || fnm === 'vertexColor') args.push(ftp === 'vec3' ? 'vc.rgb' : 'vc');
        else if (fnm in fmMap) args.push(fmMap[fnm]);
        else args.push(ftp === 'vec4' ? 'vec4(0.)' : ftp === 'vec3' ? 'vec3(0.)' : ftp === 'vec2' ? 'vec2(0.)' : ftp === 'uint' ? '0u' : ftp === 'int' ? '0' : ftp === 'bool' ? 'false' : '0.');
      }
    } else {
      args = [posE, 'G', uvE, 'TIME', 'at.x', 'at.y', 'at.w', 'vDir(wp)', '(E[0].xyz+RTE.xyz)'];
    }
    return `G4FieldInput(${args.join(',')})`;
  };
  const hAo = hasOut('ao'), hNo = hasOut('normalOffset'), hN = hasOut('normal'), hH = !outBody || hasOut('height');
  const hEm = !outBody || hasOut('emissive'), hCo = !outBody || hasOut('clearcoat');
  const hCr = hasOut('clearcoatRoughness'), hCcIor = hasOut('clearcoatIor'), hCcN = hasOut('clearcoatNormal'), hTh = hasOut('thickness');
  const hSp = hasOut('specular'), hSs = hasOut('sss'), hShC = hasOut('sheenColor'), hShR = hasOut('sheenRoughness'), hOp = hasOut('opacity');
  const extDecls = (extSpecs ?? [])
    .filter((t) => t?.name && !new RegExp(`\\buniform\\s+\\w*sampler\\w*\\s+${t.name}\\b`).test(s))
    .map((t) => `uniform ${t.dimension === 'cube' ? 'samplerCube' : t.dimension === '3d' ? 'sampler3D' : t.dimension === '2d-array' ? 'sampler2DArray' : 'sampler2D'} ${t.name};`)
    .join('\n');
  const dwpX = usePom ? 'g4_dx' : 'dFdx(wp)', dwpY = usePom ? 'g4_dy' : 'dFdy(wp)', duvX = usePom ? 'g4_ux' : 'dFdx(uv0)', duvY = usePom ? 'g4_uy' : 'dFdy(uv0)';
  const normPerturb = !hN ? '' : worldN
    ? 'vec3 fn0=o.normal;float fnl2=dot(fn0,fn0);N=fnl2>1e-8?fn0*inversesqrt(fnl2):G;'
    : `vec3 fn0=o.normal;float fnl2=dot(fn0,fn0);if(fnl2>1e-6){fn0*=inversesqrt(fnl2);mat3 ftbn=hasVT?mat3(vT,vB,N):frame(N,${dwpX},${dwpY},${duvX},${duvY});if(!hasVT&&dot(ftbn[0],ftbn[0])<1e-6){vec3 ft=normalize(cross(abs(N.y)>.95?vec3(1.,0.,0.):vec3(0.,1.,0.),N));ftbn=mat3(ft,cross(N,ft),N);}vec3 nw=ftbn*vec3(fn0.xy*M[5].y,max(fn0.z,.05));float nl2=dot(nw,nw);if(nl2>1e-12)N=nw*inversesqrt(nl2);}`;
  const glUniDecl = fields.length ? `G4FieldUniforms g4u=G4FieldUniforms(${fields.map((f, i) => `U[${i}]${{ f32: '.x', bool: '.x>.5', vec2: '.xy', vec3: '.xyz' }[f.type] ?? ''}`).join()});` : '';
  const glHCall = (fiE) => `g4_eval_material_height(${fiE}${fields.length ? ',g4u' : ''})`;
  const heightBump = usePom
    ? `{vec3 pT0=hasVT?vT:normalize(cross(abs(G.y)>.95?vec3(1.,0.,0.):vec3(0.,1.,0.),G));vec3 pB0=hasVT?vB:cross(G,pT0);float pEps=clamp(max(length(g4_dx),length(g4_dy))*.5,1e-4,.05);float pETx=dot(pT0*pEps,pR1)*pInv,pETy=dot(pT0*pEps,pR2)*pInv,pEBx=dot(pB0*pEps,pR1)*pInv,pEBy=dot(pB0*pEps,pR2)*pInv;float pHT=${glHCall(buildFi('pHitP+pT0*pEps', 'pHitU+g4_ux*pETx+g4_uy*pETy', needDpLocal ? 'pHitL+g4_lx*pETx+g4_ly*pETy' : 'lpos'))};float pHB=${glHCall(buildFi('pHitP+pB0*pEps', 'pHitU+g4_ux*pEBx+g4_uy*pEBy', needDpLocal ? 'pHitL+g4_lx*pEBx+g4_ly*pEBy' : 'lpos'))};N=normalize(N-(pT0*((pHT-o.height)/pEps)+pB0*((pHB-o.height)/pEps))*(M[5].y*${hScale}));}`
    : (hH ? `{vec3 dx=dFdx(wp),dy=dFdy(wp),r=cross(dy,G),q=cross(G,dx);float d=dot(dx,r);if(abs(d)>1e-30)N=normalize(N-(dFdx(o.height)*r+dFdy(o.height)*q)/d*(M[5].y*${hScale}));}` : '');
  const ccNormCode = !hCcN ? '' : worldN
    ? 'vec3 fc0=o.clearcoatNormal;float fcl2=dot(fc0,fc0);g4_fCcN=fcl2>1e-8?fc0*inversesqrt(fcl2):G;g4_fCcNOn=true;'
    : `vec3 fc0=o.clearcoatNormal;float fcl2=dot(fc0,fc0);if(fcl2>1e-6){fc0*=inversesqrt(fcl2);mat3 ctbn=hasVT?mat3(vT,vB,G):frame(G,${dwpX},${dwpY},${duvX},${duvY});if(!hasVT&&dot(ctbn[0],ctbn[0])<1e-6){vec3 ft=normalize(cross(abs(G.y)>.95?vec3(1.,0.,0.):vec3(0.,1.,0.),G));ctbn=mat3(ft,cross(G,ft),G);}vec3 cnw=ctbn*vec3(fc0.xy*M[5].y,max(fc0.z,.05));float cnl2=dot(cnw,cnw);if(cnl2>1e-12){g4_fCcN=cnw*inversesqrt(cnl2);g4_fCcNOn=true;}}`;
  const extOverrides = [
    hCr ? 'g4_fCr=clamp(o.clearcoatRoughness,.02,.95);' : '',
    hCcIor ? 'g4_fCcIor=clamp(o.clearcoatIor,1.,3.);' : '',
    hTh ? 'g4_fTh=clamp(o.thickness,0.,1.);' : '',
    hSp ? 'g4_fSp=max(o.specular,0.);' : '',
    hSs ? 'g4_fSs=clamp(o.sss,0.,1.);' : '',
    (hShC || hShR) ? `g4_fShOn=true;g4_fShC=${hShC ? 'max(o.sheenColor,vec3(0.))' : 'vec3(0.)'};g4_fShR=${hShR ? 'clamp(o.sheenRoughness,.07,1.)' : '.5'};` : '',
    ccNormCode,
  ].join('');
  const evalCode = usePom
    ? `${glUniDecl}vec3 p0W=wp+RTE.xyz,pHitP=p0W${needDpLocal ? ',pHitL=lpos' : ''};vec2 pHitU=uv0;g4_pomSh=1.;vec3 pR1=cross(g4_dy,G),pR2=cross(G,g4_dx);float pDt=dot(g4_dx,pR1),pInv=abs(pDt)>1e-24?1./pDt:0.;vec3 pVf=vDir(wp);float pNoV=dot(G,pVf),pSpan=max(G4_POM_MAX-G4_POM_MIN,0.),pDepth=pSpan*max(M[5].y*${hScale},0.)*smoothstep(.05,.25,pNoV);if(pDepth>1e-5&&pSpan>1e-6){vec3 pFullP=(-(pVf-G*pNoV)/max(pNoV,.25))*pDepth;float pFSx=dot(pFullP,pR1)*pInv,pFSy=dot(pFullP,pR2)*pInv;vec2 pFullU=g4_ux*pFSx+g4_uy*pFSy;${needDpLocal ? 'vec3 pFullL=g4_lx*pFSx+g4_ly*pFSy;' : ''}float pInvS=1./pSpan,pH0=clamp((${glHCall(buildFi('p0W', 'uv0', needDpLocal ? 'lpos' : 'lpos'))}-G4_POM_MIN)*pInvS,0.,1.),pT=0.;if(pH0<1.){int pN=int(floor(mix(24.,8.,clamp(pNoV,0.,1.))+.5));float pDtS=1./float(pN),pLo=0.,pHi=1.,pHLo=pH0,pHHi=pH0;bool pFound=false;for(int ps=1;ps<=24;ps++){if(ps>pN)break;float pt=float(ps)*pDtS,ph=clamp((${glHCall(buildFi('p0W+pFullP*pt', 'uv0+pFullU*pt', needDpLocal ? 'lpos+pFullL*pt' : 'lpos'))}-G4_POM_MIN)*pInvS,0.,1.);if(ph>=1.-pt){pHi=pt;pHHi=ph;pFound=true;break;}pLo=pt;pHLo=ph;}if(pFound){for(int pr=0;pr<4;pr++){float pm=.5*(pLo+pHi),phm=clamp((${glHCall(buildFi('p0W+pFullP*pm', 'uv0+pFullU*pm', needDpLocal ? 'lpos+pFullL*pm' : 'lpos'))}-G4_POM_MIN)*pInvS,0.,1.);if(phm>=1.-pm){pHi=pm;pHHi=phm;}else{pLo=pm;pHLo=phm;}}float dLo=(1.-pLo)-pHLo,dHi=pHHi-(1.-pHi);pT=mix(pLo,pHi,clamp(dLo/max(dLo+dHi,1e-6),0.,1.));}else pT=1.;}pHitP=p0W+pFullP*pT;pHitU=uv0+pFullU*pT;${needDpLocal ? 'pHitL=lpos+pFullL*pT;' : ''}float pHitH=1.-pT,pNoL=dot(G,SUN);if(E[1].w>1e-4&&pNoL>.01&&pHitH<.999){vec3 pShP=((SUN-G*pNoL)/max(pNoL,.15))*((1.-pHitH)*pDepth);float pSSx=dot(pShP,pR1)*pInv,pSSy=dot(pShP,pR2)*pInv;vec2 pShU=g4_ux*pSSx+g4_uy*pSSy;${needDpLocal ? 'vec3 pShL=g4_lx*pSSx+g4_ly*pSSy;' : ''}float pOcc=0.;for(int pk=1;pk<=8;pk++){float pu=(float(pk)-.5)*.125,pRayH=pHitH+pu*(1.-pHitH),pShH=clamp((${glHCall(buildFi('pHitP+pShP*pu', 'pHitU+pShU*pu', needDpLocal ? 'pHitL+pShL*pu' : 'lpos'))}-G4_POM_MIN)*pInvS,0.,1.);pOcc=max(pOcc,(pShH-pRayH-.015)*(1.-pu*.5)*4.5);}g4_pomSh=clamp(1.-pOcc,0.,1.);}}G4MaterialOut o=g4_eval_material(${buildFi('pHitP', 'pHitU', needDpLocal ? 'pHitL' : 'lpos')}${fields.length ? ',g4u' : ''});`
    : `${glUniDecl}G4MaterialOut o=g4_eval_material(${buildFi('(wp+RTE.xyz)', 'uv0', 'lpos')}${fields.length ? ',g4u' : ''});`;
  return `uniform vec4 U[${Math.max(1, fields.length)}];${extDecls ? `\n${extDecls}` : ''}
${s}
void main(){${needDpPos ? 'vec3 g4_dx=dFdx(wp),g4_dy=dFdy(wp);' : ''}${needDpUv ? 'vec2 g4_ux=dFdx(uv0),g4_uy=dFdy(uv0);' : ''}${needDpLocal ? 'vec3 g4_lx=dFdx(lpos),g4_ly=dFdy(lpos);' : ''}vec3 n0=normalize(wn);float fs=!gl_FrontFacing&&M[5].w>.5?-1.:1.;vec3 G=n0*fs;
bool hasVT=dot(wt.xyz,wt.xyz)>.25;vec3 vT=vec3(1.,0.,0.),vB=vec3(0.,0.,1.);vec4 wtF=vec4(0.);
if(hasVT){vec3 t0=wt.xyz-n0*dot(wt.xyz,n0);float tl=dot(t0,t0);if(tl>1e-8){vT=t0*inversesqrt(tl)*fs;float hs=wt.w<0.?-1.:1.;vB=cross(n0,vT)*hs;wtF=vec4(vT,hs);}else hasVT=false;}
${evalCode}
vec3 N=G;${normPerturb}${heightBump}${hNo ? 'N=normalize(N+o.normalOffset);' : ''}
vec3 al=max(o.color,vec3(0.))*vc.rgb;float rg=clamp(o.roughness,.03,.98),ao=clamp(mix(1.,hasVertexIrradiance()?1.:clamp(at.y,.05,1.),clamp(M[3].y*.45,0.,1.))${hAo ? '*clamp(o.ao,.05,1.)' : ''},.08,1.);${extOverrides}
fc=A!=0&&A!=8&&A!=9?vec4(aov(al,N,rg,at.x,ao),1.):show(surface(G,N,al,rg,clamp(o.metallic,0.,1.),${hCo ? 'clamp(o.clearcoat,0.,1.)' : 'M[1].y'},ao,${hEm ? 'max(o.emissive,vec3(0.))*M[2].w' : 'M[2].rgb*M[2].w'},vT,vB,hasVT),A==0?clamp(M[6].z*vc.a${hOp ? '*clamp(o.opacity,0.,1.)' : ''},0.,1.):1.);}`;
};

export const GL_WATER_FS = `const float DEEP=40.;
float h12(vec2 p){vec3 q=fract(p.xyx*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float vn(vec2 p){vec2 i=floor(p),f=p-i,u=f*f*(3.-2.*f);return mix(mix(h12(i),h12(i+vec2(1.,0.)),u.x),mix(h12(i+vec2(0.,1.)),h12(i+vec2(1.)),u.x),u.y);}
float rip(vec2 p,vec2 e){vec2 w=E[6].zw;float t=TIME;return vn(p*.65+w*(t*.42)+e)*.5+vn(p*1.45-vec2(-w.y,w.x)*(t*.68)+vec2(7.3,11.1)+e*2.2)*.32+vn(p*3.2+w*(t*1.05)+vec2(-4.2,19.7)+e*4.5)*.18;}
void main(){vec3 t=wp-E[0].xyz,V=vDir(wp),d=-V;float s=length(t),h=rip(wp.xz,vec2(0.)),k=.48*(1.-smoothstep(35.,240.,s)*.78)/.06;
vec3 c=normalize(vec3(-(rip(wp.xz,vec2(.06,0.))-h)*k,1.,-(rip(wp.xz,vec2(0.,.06))-h)*k)),N=normalize(vec3(wn.x+c.x*.55,wn.y*c.y,wn.z+c.z*.55));
if(A!=0&&A!=9){fc=A==8?vec4(0.,0.,0.,1.):vec4(aov(vec3(.03,.24,.34),N,.06,0.,1.),1.);return;}
float sv=shadow(N),nv=max(dot(N,V),1e-4),nl=max(dot(N,SUN),0.);vec3 H=normalize(V+SUN),R=reflect(-V,N);float nh=max(dot(N,H),0.);
vec3 b=mix(vec3(.022,.175,.205)*(.35+.65*max(SUN.y,.1)),vec3(.008,.042,.078)*max(E[2].w*.7+.3,.25),1.-exp(-DEEP*.22))*(1.-exp(-(dot(M[7].rgb,M[7].rgb)>.001?M[7].rgb:vec3(.42,.135,.058))*DEEP));
b+=vec3(.04,.36,.34)*E[2].rgb*(pow(max(dot(V,-SUN+N*.45),0.),4.)*clamp(at.x*.9,0.,1.)*.85*sv);
vec3 o=mix(b,envSky(vec3(R.x,max(R.y,.015),R.z),.25),fS(nv,vec3(.02)).r)+E[2].rgb*((D(nh,.028)*Vs(nv,nl,.028)*.06+D(nh,.14)*Vs(nv,nl,.14)*.025)*nl*E[1].w*sv);
o=air(o);if(!STUDIO){float q=smoothstep(min(E[7].y*.11,54.),min(E[7].y*.3,118.),s);o=mix(o,sky(d,false),clamp(max(q*q,(1.-smoothstep(0.,.09,abs(d.y)))*smoothstep(38.,96.,s)),0.,1.));}fc=show(max(o,vec3(0.)),1.);}`;

// O(1) rational AgX inverse (zero loops, <0.0012 error across [0,1]).
export const GL_GLASS_FS = `uniform sampler2D bg;uniform vec2 px;uniform int back;uniform vec4 uSpec;
mat3 gFrame(vec3 N,vec3 dx,vec3 dy,vec2 ux,vec2 uy){vec3 q=cross(dy,N),p=cross(N,dx),T=q*ux.x+p*uy.x,B=-(q*ux.y+p*uy.y);float t2=dot(T,T),b2=dot(B,B);return mat3(t2>1e-30?T*inversesqrt(t2):vec3(0.),b2>1e-30?B*inversesqrt(b2):vec3(0.),N);}
vec3 gBg(vec2 u,float l){if(l<.02)return textureLod(bg,u,0.).rgb;vec2 d=px*exp2(l)*1.15;
return textureLod(bg,u,l).rgb*.25+(textureLod(bg,u+vec2(-d.x,-d.y),l).rgb+textureLod(bg,u+vec2(d.x,-d.y),l).rgb+textureLod(bg,u+vec2(-d.x,d.y),l).rgb+textureLod(bg,u+vec2(d.x,d.y),l).rgb)*.125+(textureLod(bg,u+vec2(d.x*1.5,0.),l).rgb+textureLod(bg,u+vec2(-d.x*1.5,0.),l).rgb+textureLod(bg,u+vec2(0.,d.y*1.5),l).rgb+textureLod(bg,u+vec2(0.,-d.y*1.5),l).rgb)*.0625;}
vec3 undo(vec3 c){vec3 y=clamp(AGX_A*c,0.,1.),s=sqrt(y),v=clamp((-.04537+s*(1.79432+s*(-2.64641+s*1.25252)))/(1.+s*(-.51816-.1177*s)),0.,1.),v2=v*v,v4=v2*v2;
v=clamp(v-(agxP(v)-y)/max(93.*v4*v-200.7*v4+127.84*v2*v-20.604*v2+.8596*v+.1191,vec3(.08)),0.,1.);return max(AGX_B*exp2(v*16.5-12.47393),vec3(0.))/max(E[7].z,.05);}
vec3 envG(vec3 N,vec3 V,float rg,float ir,vec3 Fv){float nv=max(dot(N,V),1e-4),nl=max(dot(N,SUN),0.),a=max(rg*rg,.002);vec3 R=reflect(-V,N),Hv=normalize(V+SUN),o=envSky(R,rg*abs(H[0].z))*Fv+E[2].rgb*(Fv*D(max(dot(N,Hv),0.),a)*Vs(nv,nl,a)*nl*E[1].w);
if(STUDIO)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;float w=clamp(q.w,.06,.85);vec3 r=dot(b.xyz,R)*R-b.xyz,L=normalize(b.xyz+r*clamp(w/max(length(r),1e-4),0.,1.));float l=dot(N,L);
if(l>0.){vec3 h=normalize(V+L);float c=max(rg*rg+w*.14,.003);o+=q.rgb*(Fv*D(max(dot(N,h),0.),c)*Vs(nv,l,c)*l*b.w*.9);}}return o;}
void main(){vec3 bc=M[0].rgb*tex().rgb*vc.rgb,G0=normalize(wn),V=vDir(wp);uint tm=uint(M[9].z+.5),um=uint(M[9].w+.5);
float fl=back>0?-1.:1.;vec3 G=G0*fl,N=G;
if((tm&1u)!=0u){vec2 nu=muvS(1,(um&1u)!=0u);vec3 tn=texture(uNormMap,nu).xyz*2.-1.;bool hasVT=dot(wt.xyz,wt.xyz)>.25;mat3 tbn;
if(hasVT){vec3 vT=normalize(wt.xyz-G0*dot(wt.xyz,G0))*fl;tbn=mat3(vT,cross(G0,vT)*(wt.w<0.?-1.:1.),G);}else{tbn=gFrame(G,dFdx(wp),dFdy(wp),dFdx(nu),dFdy(nu));}
N=normalize(tbn*vec3(tn.xy*M[5].y,max(tn.z,.05)));}
float rgRaw=clamp(M[0].w*((tm&2u)!=0u?texture(uOrmMap,muvS(2,(um&2u)!=0u)).g:1.),0.,1.);
if(A!=0&&A!=9){fc=A==8?vec4(0.,0.,0.,1.):vec4(aov(bc,N,rgRaw,at.x,at.y),1.);return;}
float thM=(tm&64u)!=0u?texture(uThickMap,muvS(5,(um&32u)!=0u)).g:max(at.w,.25);
float ir=max(M[1].w,1.05),tr=M[6].x,q=M[6].y*max(wSc,1e-4)*thM,nv=max(dot(N,V),1e-4),f0s=(ir-1.)/(ir+1.),Fs=fD(nv,ir);
float spF=clamp(uSpec.w,0.,1.),gx=clamp(1.-nv,0.,1.),gx2=gx*gx;vec3 sc=max(uSpec.rgb,vec3(0.)),f0v=min(vec3(f0s*f0s)*sc,vec3(1.))*spF;
vec3 Fv=(spF<.9999||any(greaterThan(abs(sc-vec3(1.)),vec3(1e-4))))?f0v+(vec3(spF)-f0v)*(gx2*gx2*gx):vec3(Fs);
float irK=M[12].x;if(irK>.001)Fv=mix(Fv,evalIrid(1.,M[12].y,nv,M[12].w,f0v),irK);vec2 uv=gl_FragCoord.xy*px;
if(back>0){fc=show(undo(texture(bg,uv).rgb)+envG(N,V,clamp(rgRaw,.02,.65),ir,Fv)*.28*tr*exp(-M[7].rgb*max(q,.005))*bc,1.);return;}
float rg=clamp(rgRaw,.02,.85),th=max(q,.004),dp=clamp(M[2].w,0.,.18);
vec2 o=vec2(dot(N,E[14].xyz),dot(N,E[15].xyz))*((ir-1.)*clamp(th*.35+.035,.015,.16)*(1.-nv*.55));
float maxLod=min(5.,max(floor(log2(max(1./max(px.x,1e-5),1./max(px.y,1e-5)))),0.));
float bLod=clamp(rgRaw*clamp(.72+.65*sqrt(clamp(th,0.,2.)),.72,1.45)*maxLod,0.,maxLod);
vec3 b=undo(dp>.001?vec3(gBg(uv-o*(1.-dp*1.4),bLod).r,gBg(uv-o,bLod).g,gBg(uv-o*(1.+dp*1.4),bLod).b):gBg(uv-o,bLod));float ct=sqrt(max(1.-(1.-nv*nv)/(ir*ir),.02));
vec3 c=b*exp(-M[7].rgb*(th/max(ct,.15)))*mix(vec3(1.),bc,.55)*((1.-Fv)*tr)+bc/PI*(max(dot(N,SUN),0.)*E[2].rgb*E[1].w+max(E[2].w,.15)*.8)*((1.-Fv)*(1.-tr));
c+=envG(N,V,rg,ir,Fv)+envSky(reflect(-V,N),rg*abs(H[0].z))*(Fv*pow(1.-nv,4.)*(.18+.35*clamp(at.x,0.,1.))*tr)+M[2].rgb;fc=show(max(air(c),vec3(0.)),1.);}`;

export function updateGlTexture(gl, s, target, slot, redress) {
  let hit = false;
  for (const m of s.tex) for (const [k, img] of m) {
    if (img.tex && img.px && (target == null || k === target || img.px === target)) {
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, img.tex); s.st.u = 0; s.st.t[0] = img.tex;
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, img.px);
      hit = true;
    }
  }
  if (!hit && typeof target === 'string') {
    const it = s.items.find((x) => x.id === target);
    if (it) { redress({ id: it.id, source: it.raw }, { [slot ?? 'baseColorTexture']: it.raw?.[slot ?? 'baseColorTexture'] }); return true; }
  }
  return hit;
}

export function copyGlBg(gl, s, width, height, bgUnit, free, mk) {
  const b = (s.bg ??= { own: [] });
  const w = Math.max(1, gl.drawingBufferWidth || width), h = Math.max(1, gl.drawingBufferHeight || height);
  const mips = Math.floor(Math.log2(Math.max(w, h))) + 1;
  if (b.w !== w || b.h !== h || b.mips !== mips) {
    free(b.own);
    Object.assign(b, { tex: mk('Texture', b.own), w, h, mips });
    gl.activeTexture(gl.TEXTURE0 + bgUnit); s.st.u = bgUnit;
    gl.bindTexture(gl.TEXTURE_2D, b.tex); s.st.t[bgUnit] = b.tex; s.st.tg[bgUnit] = gl.TEXTURE_2D;
    gl.texStorage2D(gl.TEXTURE_2D, mips, gl.RGB8, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mips > 1 ? (gl.LINEAR_MIPMAP_LINEAR ?? gl.LINEAR) : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  } else {
    gl.activeTexture(gl.TEXTURE0 + bgUnit); s.st.u = bgUnit;
    gl.bindTexture(gl.TEXTURE_2D, b.tex); s.st.t[bgUnit] = b.tex; s.st.tg[bgUnit] = gl.TEXTURE_2D;
  }
  if (s.hasS && s.st.s[bgUnit] !== null) { gl.bindSampler(bgUnit, null); s.st.s[bgUnit] = null; }
  gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
  if (mips > 1) gl.generateMipmap?.(gl.TEXTURE_2D);
}

export const JOINT_TEX_WIDTH = 1024;
export const JOINTS_PER_ROW = 256;

export function uploadGlPose(gl, s, skin, jtUnit, mk, range = null) {
  const joints = Math.max(1, skin.joints | 0);
  const texH = Math.max(1, Math.ceil(joints / JOINTS_PER_ROW));
  const texW = texH === 1 ? joints * 4 : JOINT_TEX_WIDTH;
  const data = writePose(skin, new Float32Array(joints * 16));
  const known = s.skin.get(skin), own = known?.own ?? [], tex = known?.tex ?? mk('Texture', own);
  gl.activeTexture(gl.TEXTURE0 + jtUnit); gl.bindTexture(gl.TEXTURE_2D, tex); s.st.u = jtUnit; s.st.t[jtUnit] = tex;

  const uploadRows = (startJ, countJ) => {
    const endJ = Math.min(joints, startJ + countJ);
    let cur = Math.max(0, startJ);
    while (cur < endJ) {
      const row = cur >> 8;
      const colJ = cur & 255;
      const take = Math.min(endJ - cur, JOINTS_PER_ROW - colJ);
      if (colJ === 0 && take === JOINTS_PER_ROW) {
        const fullSpan = Math.floor((endJ - cur) / JOINTS_PER_ROW);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, row, JOINT_TEX_WIDTH, fullSpan, gl.RGBA, gl.FLOAT, data.subarray(cur * 16, (cur + fullSpan * JOINTS_PER_ROW) * 16));
        cur += fullSpan * JOINTS_PER_ROW;
      } else {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, colJ * 4, row, take * 4, 1, gl.RGBA, gl.FLOAT, data.subarray(cur * 16, (cur + take) * 16));
        cur += take;
      }
    }
  };

  if (!known || known.w !== texW || known.h !== texH) {
    s.skin.set(skin, { own, tex, w: texW, h: texH, joints });
    if (texH === 1) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, texW, 1, 0, gl.RGBA, gl.FLOAT, data);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, JOINT_TEX_WIDTH, texH, 0, gl.RGBA, gl.FLOAT, null);
      uploadRows(0, joints);
    }
    if (!known) {
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    return;
  }

  if (range && Number.isInteger(range.startJoint) && range.jointCount > 0) {
    uploadRows(range.startJoint, range.jointCount);
  } else if (texH === 1) {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, texW, 1, gl.RGBA, gl.FLOAT, data);
  } else {
    uploadRows(0, joints);
  }
}

const sstep = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t); };

function evalAtmoCpu(env, dx, dy, dz, out, off) {
  const sd = env.sunDir, sc = env.sunColor, sz = env.skyZenith, sh = env.skyHorizon, gc = env.groundColor;
  const c = clamp(dx * sd[0] + dy * sd[1] + dz * sd[2], -1, 1), y = clamp(dy, 0, 1), n = Math.max(1.6084 - 1.56 * c, 0.008);
  const omY = 1 - y, hz = Math.pow(omY, 3.2);
  const sunTerm = 0.55 * (1 - sstep(-0.05, 0.42, clamp(sd[1], -0.2, 1))) * Math.pow(omY, 6) * Math.pow(Math.max(c * 0.5 + 0.5, 0), 3)
    + 0.14 * Math.pow(omY, 4) + (0.3916 / (4 * Math.PI * n * Math.sqrt(n))) * (env.preset === 'night' ? 0.015 : 0.055) * Math.max(env.sunIntensity * 0.32, 0.25);
  let r = sz[0] + (sh[0] - sz[0]) * hz + sc[0] * sunTerm;
  let g = sz[1] + (sh[1] - sz[1]) * hz + sc[1] * sunTerm;
  let b = sz[2] + (sh[2] - sz[2]) * hz + sc[2] * sunTerm;
  if (dy < 0) {
    const gf = 1 - sstep(-0.35, 0, dy), ga = Math.max(env.ambientIntensity, 0.2);
    r += (gc[0] * ga - r) * gf; g += (gc[1] * ga - g) * gf; b += (gc[2] * ga - b) * gf;
  }
  out[off] = Math.max(r, 0); out[off + 1] = Math.max(g, 0); out[off + 2] = Math.max(b, 0); out[off + 3] = 0;
}

export function packGlFrame(env, cam, time, sh, rte, out, tm = 0) {
  const v = cam.view, oy = rte ? rte[1] : 0, sd = env.sunDir, sc = env.sunColor, sz = env.skyZenith, shz = env.skyHorizon, gc = env.groundColor, wd = env.windDir;
  const mode = ENV_MODES[env.preset] ?? 0;
  out[0] = rte ? 0 : cam.eye[0]; out[1] = rte ? 0 : cam.eye[1]; out[2] = rte ? 0 : cam.eye[2]; out[3] = time;
  out[4] = sd[0]; out[5] = sd[1]; out[6] = sd[2]; out[7] = env.sunIntensity;
  out[8] = sc[0]; out[9] = sc[1]; out[10] = sc[2]; out[11] = env.ambientIntensity;
  out[12] = sz[0]; out[13] = sz[1]; out[14] = sz[2]; out[15] = mode;
  out[16] = shz[0]; out[17] = shz[1]; out[18] = shz[2]; out[19] = env.fogDensity;
  out[20] = gc[0]; out[21] = gc[1]; out[22] = gc[2]; out[23] = env.fogHeightFalloff;
  out[24] = env.waterLevel - oy; out[25] = env.windSpeed; out[26] = wd[0]; out[27] = wd[1];
  out[28] = cam.near; out[29] = cam.far; out[30] = env.exposure; out[31] = sh;
  if (mode === 5) {
    const boxes = env.softboxes;
    for (let i = 0; i < 3; i++) {
      const o = 32 + i * 8, b = boxes[i];
      if (b) {
        out[o] = b.dir[0]; out[o + 1] = b.dir[1]; out[o + 2] = b.dir[2]; out[o + 3] = b.intensity;
        out[o + 4] = b.color[0]; out[o + 5] = b.color[1]; out[o + 6] = b.color[2]; out[o + 7] = b.width;
      } else {
        out[o] = 0; out[o + 1] = 1; out[o + 2] = 0; out[o + 3] = 0;
        out[o + 4] = 0; out[o + 5] = 0; out[o + 6] = 0; out[o + 7] = 0;
      }
    }
  } else {
    const hl = Math.hypot(sd[0], sd[2]);
    const hx = hl > 1e-4 ? sd[0] / hl : 0, hz = hl > 1e-4 ? sd[2] / hl : 1;
    evalAtmoCpu(env, 0, 1, 0, out, 32);
    evalAtmoCpu(env, hx * 0.9998, 0.02, hz * 0.9998, out, 36);
    evalAtmoCpu(env, -hx * 0.9998, 0.02, -hz * 0.9998, out, 40);
    evalAtmoCpu(env, hx * 0.9367, 0.35, hz * 0.9367, out, 44);
    const ga = Math.max(env.ambientIntensity, 0.2);
    out[48] = gc[0] * ga; out[49] = gc[1] * ga; out[50] = gc[2] * ga; out[51] = 0;
    out[52] = out[53] = out[54] = out[55] = 0;
  }
  out[56] = v[0]; out[57] = v[4]; out[58] = v[8]; out[59] = Number(cam.projGL?.[15] === 1 || Boolean(cam.ortho));
  out[60] = v[1]; out[61] = v[5]; out[62] = v[9]; out[63] = tm;
  out.fill(0, 64, 104);
  if (out.length >= 108) { out[104] = rte ? rte[0] : 0; out[105] = rte ? rte[1] : 0; out[106] = rte ? rte[2] : 0; out[107] = 0; }
}

const GL_MAT_SLOTS = ['baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture', 'anisotropyTexture', 'thicknessTexture', 'clearcoatNormalTexture'];

function slotUvXf(m, key) {
  const t = m[key];
  if (t && (t.uvOffset != null || t.uvScale != null || t.uvRotation != null)) {
    const off = t.uvOffset ?? [0, 0], sc = typeof t.uvScale === 'number' ? [t.uvScale, t.uvScale] : (t.uvScale ?? [1, 1]), r = t.uvRotation ?? 0;
    return [off[0] || 0, off[1] || 0, sc[0] ?? 1, sc[1] ?? 1, Math.cos(r), Math.sin(r)];
  }
  if (t && t.index !== undefined && (key === 'anisotropyTexture' || key === 'thicknessTexture')) return [0, 0, 1, 1, 1, 0];
  return [m.uvOffset[0], m.uvOffset[1], m.uvScale[0], m.uvScale[1], Math.cos(m.uvRotation), Math.sin(m.uvRotation)];
}

export function packGlMat(m, maps) {
  let tm = m.emissiveTexture ? 16 : 0, um = 0;
  if (m.vertexIrradiance && !m.wind && !m.scatterCollapse) tm |= 256;
  for (let i = 1; i < GL_MAT_SLOTS.length; i++) {
    if (maps[i]) tm |= 1 << (i <= 4 ? i - 1 : i);
    if (m[GL_MAT_SLOTS[i]]?.texCoord === 1) um |= 1 << (i - 1);
  }
  const s0 = slotUvXf(m, 'baseColorTexture');
  const s1 = slotUvXf(m, 'normalTexture'), s2 = slotUvXf(m, 'metallicRoughnessTexture'), s3 = slotUvXf(m, 'occlusionTexture'), s4 = slotUvXf(m, 'emissiveTexture');
  const s5 = slotUvXf(m, m.layer === 'glass' ? 'thicknessTexture' : 'anisotropyTexture');
  const s6 = slotUvXf(m, 'clearcoatNormalTexture');
  const shC = m.sheenColor ?? [0, 0, 0], irR = m.iridescenceThicknessRange ?? [100, 400];
  return Float32Array.of(
    ...m.color, m.roughness, m.metallic, m.clearcoat, m.clearcoatRoughness, m.ior,
    ...m.emissive, m.layer === 'glass' ? m.dispersion : m.emissiveIntensity, m.edgeWear, m.cavityDarken, m.edgeWearRoughDelta, m.aoStrength,
    ...m.edgeWearColor, m.anisotropy, m.anisoAngle, m.normalStrength, Number(m.unlit), Number(m.doubleSided),
    m.transmission, m.thickness, m.opacity, m.alphaCutoff, ...m.absorption, m.sss, s0[0], s0[1], s0[2], s0[3],
    s0[4], s0[5], tm, um, Number(Boolean(maps[0])), m.baseColorTexture?.texCoord ?? 0, m.wind, m.anisoMode,
    shC[0], shC[1], shC[2], m.sheenRoughness ?? 0,
    m.iridescence ?? 0, m.iridescenceIor ?? 1.3, irR[0], irR[1],
    s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], Number(m.clearcoatMode === 'additive'), m.clearcoatIor ?? 1.5,
    s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], m.clearcoatNormalTexture?.scale ?? m.normalStrength, m.ssss ? clamp(m.ssssStrength ?? 1, 0, 1) : 0,
    s3[0], s3[1], s3[2], s3[3], s3[4], s3[5], s6[0], s6[1],
    s4[0], s4[1], s4[2], s4[3], s4[4], s4[5], s6[2], s6[3],
    s5[0], s5[1], s5[2], s5[3], s5[4], s5[5], s6[4], s6[5],
  );
}

export function updateGlPositions(rHost, ids, xyz, growBox6, growLoHi) {
  const w = rHost._world;
  if (!w || !ids || !xyz) return 0;
  const s = rHost._s, n = Math.min(ids.length, Math.floor(xyz.length / 3));
  if (n <= 0) return 0;
  let cached = rHost._posCache.get(ids);
  if (!cached || cached.ver !== s.sceneVer || cached.n !== n) {
    const recs = w.records, byId = recs.byId, outRecs = new Array(n);
    let allLive = true;
    for (let i = 0; i < n; i++) {
      const id = ids[i];
      const r = typeof id === 'string' ? byId.get(id) : rHost._object(id, 'updatePositions');
      if (r === undefined || !r.item) { allLive = false; outRecs[i] = r ?? null; }
      else outRecs[i] = r;
    }
    cached = { ver: s.sceneVer, n, recs: outRecs, allLive };
    if (allLive) rHost._posCache.set(ids, cached);
  }
  const recs = cached.recs, bd = rHost._b.bd, writeSlab = s.bValid, recSize = w.records.size;
  const bBox = s.plan?.batchBox ?? null;
  let moved = 0, anyShadow = false, slabTouched = false;
  const box = w.boundsDirty ? null : w.box;
  const lo = box && recSize >= 64 ? box.lo : null, hi = lo ? box.hi : null;
  for (let i = 0; i < n; i++) {
    const r = recs[i];
    if (!r) continue;
    const i3 = i * 3, x = xyz[i3], y = xyz[i3 + 1], z = xyz[i3 + 2];
    if (!r.item || !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      if (w.movePosOnly(r, x, y, z)) moved++;
      continue;
    }
    const it = r.item, m = r.matrix, p64 = r.pos64;
    p64[0] = x; p64[1] = y; p64[2] = z;
    m[12] = x; m[13] = y; m[14] = z;
    if (r.center !== p64) { const o = r.center; o[0] = it.lc0 + x; o[1] = it.lc1 + y; o[2] = it.lc2 + z; }
    if (it.tPos) { const tp = it.tPos; tp[0] = x; tp[1] = y; tp[2] = z; }
    else {
      const t = r.obj.transform;
      if (t && typeof t === 'object' && t.length === undefined && t.matrix == null) { t.pos = [x, y, z]; it.tPos = t.pos; }
      else if (t && t.length >= 16) { t[12] = x; t[13] = y; t[14] = z; }
      else r.obj.pos = [x, y, z];
    }
    if (writeSlab && it.bSlot >= 0) {
      const off = it.bSlot;
      bd[off + 12] = x; bd[off + 13] = y; bd[off + 14] = z;
      slabTouched = true;
    }
    if (bBox && it.bSlot >= 0) growBox6(bBox, r.center, r.radius);
    if (r.visible && r.castShadow) {
      anyShadow = true;
      if (lo) growLoHi(lo, hi, r.center, r.radius);
      else if (!w.boundsDirty) w.boundsDirty = true;
    }
    moved++;
  }
  if (slabTouched) s.bDirty = true;
  if (anyShadow) w.shadowVersion++;
  return moved;
}

export function expandGlObjectGroups(scene, r, gm, base, groupPick) {
  const obj = r.obj;
  const rawG = obj.groups?.length ? obj.groups : (gm.source.groups?.length ? gm.source.groups : null);
  if (!rawG?.length) return [base];
  const usedPids = new Set();
  if (scene?.objects) for (const o of scene.objects) if (o?.pickId != null) usedPids.add(o.pickId >>> 0);
  if (r.pickId != null) usedPids.add(r.pickId >>> 0);
  if (groupPick) for (const pid of groupPick.keys()) usedPids.add(pid >>> 0);
  const objIndex = scene?.objects ? scene.objects.indexOf(obj) : -1;
  const items = [];
  for (let k = 0; k < rawG.length; k++) {
    const g = rawG[k];
    if (!g) continue;
    const origStart = (g.firstIndex ?? g.start ?? 0) | 0;
    const rawCnt = (g.count ?? 0) | 0;
    if (origStart < 0 || rawCnt < 0 || origStart + rawCnt > gm.count) {
      warnOnce(`Object "${r.id}" group [${origStart}, ${origStart + rawCnt}) exceeds index count ${gm.count}; clamping to valid range.`);
    }
    const rawStart = Math.max(0, Math.min(origStart, gm.count));
    const count = Math.max(0, Math.min(rawCnt, gm.count - rawStart));
    if (count <= 0) continue;
    const sub = r.subRecords?.find((sr) => sr.subIndex === k) ?? null;
    let matRef;
    if (g.material != null) matRef = g.material;
    else if (Array.isArray(obj.material)) matRef = obj.material[g.materialIndex ?? 0];
    else if (g.materialIndex != null) matRef = g.materialIndex;
    else matRef = sub?.material?.source ?? (Array.isArray(obj.material) ? obj.material[0] : obj.material);
    const matEntry = matRef !== undefined
      ? { ...obj, material: typeof matRef === 'number' ? undefined : matRef, materialIndex: typeof matRef === 'number' ? matRef : undefined, layer: g.layer ?? obj.layer }
      : (g.layer ? { ...obj, layer: g.layer } : obj);
    const hasOwnId = g.id != null || g.pickId != null || Boolean(sub && (sub.pickId !== r.pickId || sub.id !== r.id));
    const subId = g.id != null ? String(g.id) : (sub?.id != null ? String(sub.id) : r.id);
    const subName = g.name != null ? String(g.name) : (g.id != null ? subId : (sub?.name != null ? String(sub.name) : r.name));
    let subPickId = r.pickId;
    let groupPickInfo = null;
    if (hasOwnId) {
      const explicitPid = g.pickId != null
        ? ((g.pickId >>> 0) || 1)
        : (sub && sub.pickId != null && sub.pickId !== r.pickId ? (sub.pickId >>> 0) : null);
      subPickId = explicitPid != null ? explicitPid : resolveUniquePickId(`${r.id}/${subId}`, usedPids);
      usedPids.add(subPickId);
      groupPickInfo = { id: subId, name: subName, layer: g.layer ?? base.layer, objectIndex: objIndex, groupIndex: k, parentId: r.id };
      groupPick?.set(subPickId, groupPickInfo);
    }
    items.push({
      ...base,
      id: subId,
      name: subName,
      pickId: subPickId,
      own: [],
      matEntry,
      groupPickInfo,
      sliceStart: rawStart,
      sliceCount: count,
      groupIndex: k,
      isGroupSlice: true,
      groupSibling: items.length > 0,
    });
  }
  if (!items.length) return [];
  items[0].siblings = items;
  return items;
}

export function applyGlMorph(gl, s, item, stride, bindVao, buf, vao, restSkin = null, sceneSkins = null) {
  const { vertices, targets, source: mesh, vc } = item.gm;
  const w = item.entry.morphWeights ?? mesh.morphWeights;
  const hasCsrMorph = Boolean(mesh.morphOffsets && mesh.morphTargetIds && mesh.morphPosDeltas);
  const hasCsrSkin = Boolean(mesh.skinOffsets && mesh.skinJointIds && mesh.skinJointWeights);
  if (!w && !hasCsrSkin) return;

  const out = item._deformBuf && item._deformBuf.length === vertices.length ? item._deformBuf : (item._deformBuf = new Float32Array(vertices.length));
  out.set(vertices);
  const restTan = mesh.tangents && mesh.tangents.length >= vc * 4 ? mesh.tangents : null;
  let outTan = null;
  if (restTan) {
    outTan = item._deformTanBuf && item._deformTanBuf.length === vc * 4 ? item._deformTanBuf : (item._deformTanBuf = new Float32Array(vc * 4));
    outTan.set(restTan.subarray ? restTan.subarray(0, vc * 4) : restTan.slice(0, vc * 4));
  }

  // 1. Evaluate ALL active morph targets (dense morphTargets + sparse CSR, zero 8-target truncation).
  let morphedNormals = false;
  if (w) {
    for (let t = 0; t < targets.length; t++) {
      const wt = w[t];
      if (!wt) continue;
      const tg = targets[t];
      if (tg.positions) {
        const d = tg.positions;
        for (let v = 0; v < vc; v++) {
          const vo = v * stride, doff = v * 3;
          out[vo] += d[doff] * wt; out[vo + 1] += d[doff + 1] * wt; out[vo + 2] += d[doff + 2] * wt;
        }
      }
      if (tg.normals) {
        morphedNormals = true;
        const d = tg.normals;
        for (let v = 0; v < vc; v++) {
          const vo = v * stride + 3, doff = v * 3;
          out[vo] += d[doff] * wt; out[vo + 1] += d[doff + 1] * wt; out[vo + 2] += d[doff + 2] * wt;
        }
      }
    }
    if (hasCsrMorph) {
      const offs = mesh.morphOffsets, tIds = mesh.morphTargetIds, pD = mesh.morphPosDeltas, nD = mesh.morphNormDeltas;
      if (nD) morphedNormals = true;
      for (let v = 0; v < vc; v++) {
        const vo = v * stride;
        for (let k = offs[v], end = offs[v + 1]; k < end; k++) {
          const wt = w[tIds[k]];
          if (!wt) continue;
          const ko = k * 3;
          out[vo] += pD[ko] * wt; out[vo + 1] += pD[ko + 1] * wt; out[vo + 2] += pD[ko + 2] * wt;
          if (nD) { out[vo + 3] += nD[ko] * wt; out[vo + 4] += nD[ko + 1] * wt; out[vo + 5] += nD[ko + 2] * wt; }
        }
      }
    }
    if (morphedNormals) {
      for (let v = 0; v < vc; v++) {
        const vo = v * stride + 3;
        const nx = out[vo], ny = out[vo + 1], nz = out[vo + 2];
        const nl = Math.hypot(nx, ny, nz);
        if (nl > 1e-12) { out[vo] = nx / nl; out[vo + 1] = ny / nl; out[vo + 2] = nz / nl; }
      }
    }
  }

  // 2. Variable-weight CSR skinning (>4 influences/vert) on CPU fallback; 4-weight meshes stay on GPU vertex shader.
  if (hasCsrSkin) {
    let skinRec = item.skin && item.skin.source !== restSkin ? item.skin : null;
    if (!skinRec && sceneSkins?.length) {
      const ref = item.entry.skinIndex ?? item.entry.skin ?? 0;
      const src = typeof ref === 'object' && ref ? ref : (typeof ref === 'string' ? sceneSkins.find((sk) => sk?.id === ref || sk?.name === ref) : sceneSkins[ref]);
      if (src) {
        const jm = ArrayBuffer.isView(src) ? src : src.jointMatrices;
        const jc = Math.max(1, src.jointCount ?? (jm ? Math.floor(jm.length / 16) : 1));
        skinRec = { source: src, joints: jc };
      }
    }
    if (skinRec) {
      const jointCount = Math.max(1, skinRec.joints | 0);
      const needLen = jointCount * 16;
      const pose = item._poseBuf && item._poseBuf.length === needLen ? item._poseBuf : (item._poseBuf = new Float32Array(needLen));
      writePose(skinRec, pose);
      const offs = mesh.skinOffsets, jIds = mesh.skinJointIds, jWgts = mesh.skinJointWeights;
      if (offs.length < vc + 1) {
        throw new RangeError(`[Gelatin] WebGL 2 CSR skinning on "${item.id}": skinOffsets length (${offs.length}) < vertexCount + 1 (${vc + 1}).`);
      }
      let singularVerts = null;
      const detSigns = outTan ? (item._detSigns && item._detSigns.length === vc ? item._detSigns : (item._detSigns = new Float32Array(vc))) : null;
      const linearTans = outTan ? (item._linTans && item._linTans.length === vc * 3 ? item._linTans : (item._linTans = new Float32Array(vc * 3))) : null;
      for (let v = 0; v < vc; v++) {
        const vo = v * stride;
        const start = offs[v], end = offs[v + 1];
        if (start < 0 || end < start || end > jIds.length || end > jWgts.length) {
          throw new RangeError(`[Gelatin] WebGL 2 CSR skinning on "${item.id}": vertex ${v} CSR slice [${start}, ${end}) exceeds skinJointIds/skinJointWeights length (${jIds.length}/${jWgts.length}).`);
        }
        const px = out[vo], py = out[vo + 1], pz = out[vo + 2];
        const nx = out[vo + 3], ny = out[vo + 4], nz = out[vo + 5];
        let m0 = 0, m1 = 0, m2 = 0, m4 = 0, m5 = 0, m6 = 0, m8 = 0, m9 = 0, m10 = 0, m12 = 0, m13 = 0, m14 = 0, wSum = 0;
        for (let k = start; k < end; k++) {
          const wt = jWgts[k];
          if (!(wt > 0)) continue;
          const rawJ = jIds[k];
          if (!Number.isInteger(rawJ) || rawJ < 0 || rawJ >= jointCount) {
            throw new RangeError(`[Gelatin] WebGL 2 CSR skinning on "${item.id}": skinJointIds[${k}] (vertex ${v}) = ${rawJ} is out of range [0, ${jointCount - 1}] (jointCount=${jointCount}).`);
          }
          const j = rawJ * 16;
          m0 += pose[j] * wt; m1 += pose[j + 1] * wt; m2 += pose[j + 2] * wt;
          m4 += pose[j + 4] * wt; m5 += pose[j + 5] * wt; m6 += pose[j + 6] * wt;
          m8 += pose[j + 8] * wt; m9 += pose[j + 9] * wt; m10 += pose[j + 10] * wt;
          m12 += pose[j + 12] * wt; m13 += pose[j + 13] * wt; m14 += pose[j + 14] * wt;
          wSum += wt;
        }
        if (wSum > 1e-6) {
          const inv = 1 / wSum;
          m0 *= inv; m1 *= inv; m2 *= inv; m4 *= inv; m5 *= inv; m6 *= inv;
          m8 *= inv; m9 *= inv; m10 *= inv; m12 *= inv; m13 *= inv; m14 *= inv;
          out[vo] = m0 * px + m4 * py + m8 * pz + m12;
          out[vo + 1] = m1 * px + m5 * py + m9 * pz + m13;
          out[vo + 2] = m2 * px + m6 * py + m10 * pz + m14;

          // Exact 3x3 inverse-transpose cofactor matrix C = [c1 x c2, c2 x c0, c0 x c1], preserving orientation via detSign.
          const c0x = m5 * m10 - m6 * m9, c0y = m6 * m8 - m4 * m10, c0z = m4 * m9 - m5 * m8;
          const c1x = m9 * m2 - m10 * m1, c1y = m10 * m0 - m8 * m2, c1z = m8 * m1 - m9 * m0;
          const c2x = m1 * m6 - m2 * m5, c2y = m2 * m4 - m0 * m6, c2z = m0 * m5 - m1 * m4;
          const det = m0 * c0x + m1 * c0y + m2 * c0z;
          const detSign = det < 0 ? -1 : 1;
          const rnx = (c0x * nx + c1x * ny + c2x * nz) * detSign;
          const rny = (c0y * nx + c1y * ny + c2y * nz) * detSign;
          const rnz = (c0z * nx + c1z * ny + c2z * nz) * detSign;
          const nl = Math.hypot(rnx, rny, rnz);
          let cnx = nx, cny = ny, cnz = nz;
          if (nl > 1e-12 && Math.abs(det) > 1e-12) {
            cnx = rnx / nl; cny = rny / nl; cnz = rnz / nl;
          } else {
            // Near-singular scale fallback: try linear image, mark for geometric triangle normal fallback.
            const lnx = m0 * nx + m4 * ny + m8 * nz, lny = m1 * nx + m5 * ny + m9 * nz, lnz = m2 * nx + m6 * ny + m10 * nz;
            const ll = Math.hypot(lnx, lny, lnz);
            if (ll > 1e-12) { cnx = lnx / ll; cny = lny / ll; cnz = lnz / ll; }
            (singularVerts ??= new Set()).add(v);
          }
          out[vo + 3] = cnx; out[vo + 4] = cny; out[vo + 5] = cnz;

          if (outTan) {
            const t4 = v * 4, rtx = restTan[t4], rty = restTan[t4 + 1], rtz = restTan[t4 + 2], rtw = restTan[t4 + 3];
            const tv0x = m0 * rtx + m4 * rty + m8 * rtz;
            const tv0y = m1 * rtx + m5 * rty + m9 * rtz;
            const tv0z = m2 * rtx + m6 * rty + m10 * rtz;
            detSigns[v] = detSign;
            linearTans[v * 3] = tv0x; linearTans[v * 3 + 1] = tv0y; linearTans[v * 3 + 2] = tv0z;
            const dotTN = tv0x * cnx + tv0y * cny + tv0z * cnz;
            const tv1x = tv0x - cnx * dotTN, tv1y = tv0y - cny * dotTN, tv1z = tv0z - cnz * dotTN;
            const tLen2 = tv1x * tv1x + tv1y * tv1y + tv1z * tv1z;
            if ((rtx * rtx + rty * rty + rtz * rtz) > 1e-4 && tLen2 > 1e-8) {
              const invT = 1 / Math.sqrt(tLen2);
              outTan[t4] = tv1x * invT; outTan[t4 + 1] = tv1y * invT; outTan[t4 + 2] = tv1z * invT;
              outTan[t4 + 3] = (rtw < 0 ? -1 : 1) * detSign;
            } else {
              outTan[t4] = 0; outTan[t4 + 1] = 0; outTan[t4 + 2] = 0; outTan[t4 + 3] = 0;
            }
          }
        } else if (outTan) {
          detSigns[v] = 1;
          const t4 = v * 4;
          linearTans[v * 3] = restTan[t4]; linearTans[v * 3 + 1] = restTan[t4 + 1]; linearTans[v * 3 + 2] = restTan[t4 + 2];
        }
      }
      if (singularVerts?.size && mesh.indices?.length >= 3) {
        const ix = mesh.indices, acc = new Map();
        for (let i = 0; i + 2 < ix.length; i += 3) {
          const a = ix[i], b = ix[i + 1], c = ix[i + 2];
          if (!singularVerts.has(a) && !singularVerts.has(b) && !singularVerts.has(c)) continue;
          const ao = a * stride, bo = b * stride, co = c * stride;
          const e1x = out[bo] - out[ao], e1y = out[bo + 1] - out[ao + 1], e1z = out[bo + 2] - out[ao + 2];
          const e2x = out[co] - out[ao], e2y = out[co + 1] - out[ao + 1], e2z = out[co + 2] - out[ao + 2];
          const fx = e1y * e2z - e1z * e2y, fy = e1z * e2x - e1x * e2z, fz = e1x * e2y - e1y * e2x;
          for (const vi of [a, b, c]) {
            if (!singularVerts.has(vi)) continue;
            let cur = acc.get(vi);
            if (!cur) acc.set(vi, (cur = [0, 0, 0]));
            cur[0] += fx; cur[1] += fy; cur[2] += fz;
          }
        }
        for (const [v, [fx, fy, fz]] of acc) {
          const fl = Math.hypot(fx, fy, fz);
          if (fl > 1e-12) {
            const vo = v * stride + 3, cnx = fx / fl, cny = fy / fl, cnz = fz / fl;
            out[vo] = cnx; out[vo + 1] = cny; out[vo + 2] = cnz;
            if (outTan) {
              const t4 = v * 4, tv0x = linearTans[v * 3], tv0y = linearTans[v * 3 + 1], tv0z = linearTans[v * 3 + 2];
              const dotTN = tv0x * cnx + tv0y * cny + tv0z * cnz;
              const tv1x = tv0x - cnx * dotTN, tv1y = tv0y - cny * dotTN, tv1z = tv0z - cnz * dotTN;
              const tLen2 = tv1x * tv1x + tv1y * tv1y + tv1z * tv1z;
              if (tLen2 > 1e-8) {
                const invT = 1 / Math.sqrt(tLen2);
                outTan[t4] = tv1x * invT; outTan[t4 + 1] = tv1y * invT; outTan[t4 + 2] = tv1z * invT;
                outTan[t4 + 3] = (restTan[t4 + 3] < 0 ? -1 : 1) * detSigns[v];
              }
            }
          }
        }
      }
      item.cpuSkinned = true;
    }
  } else {
    item.cpuSkinned = false;
    // Re-orthogonalize rest tangents against morphed normals when morph deltas change normals.
    if (outTan && morphedNormals) {
      for (let v = 0; v < vc; v++) {
        const vo = v * stride + 3, t4 = v * 4;
        const cnx = out[vo], cny = out[vo + 1], cnz = out[vo + 2];
        const rtx = restTan[t4], rty = restTan[t4 + 1], rtz = restTan[t4 + 2], rtw = restTan[t4 + 3];
        const dotTN = rtx * cnx + rty * cny + rtz * cnz;
        const tv1x = rtx - cnx * dotTN, tv1y = rty - cny * dotTN, tv1z = rtz - cnz * dotTN;
        const tLen2 = tv1x * tv1x + tv1y * tv1y + tv1z * tv1z;
        if ((rtx * rtx + rty * rty + rtz * rtz) > 1e-4 && tLen2 > 1e-8) {
          const invT = 1 / Math.sqrt(tLen2);
          outTan[t4] = tv1x * invT; outTan[t4 + 1] = tv1y * invT; outTan[t4 + 2] = tv1z * invT;
          outTan[t4 + 3] = rtw < 0 ? -1 : 1;
        } else {
          outTan[t4] = 0; outTan[t4 + 1] = 0; outTan[t4 + 2] = 0; outTan[t4 + 3] = 0;
        }
      }
    }
  }

  bindVao(gl, s.st, null);
  let needVao = false;
  if (item.morphed) { gl.bindBuffer(gl.ARRAY_BUFFER, item.morphed); gl.bufferSubData(gl.ARRAY_BUFFER, 0, out); }
  else { item.morphed = buf(item.own, gl.ARRAY_BUFFER, out); needVao = true; }
  if (outTan) {
    if (item.morphedTan) { gl.bindBuffer(gl.ARRAY_BUFFER, item.morphedTan); gl.bufferSubData(gl.ARRAY_BUFFER, 0, outTan); }
    else { item.morphedTan = buf(item.own, gl.ARRAY_BUFFER, outTan); needVao = true; }
  }
  if (needVao) {
    item.vao = vao(item.own, item.gm, item.morphed, item.morphedTan ?? item.gm.tangents);
    s.planDirty = true;
  }
  if (item.siblings) {
    for (let i = 1; i < item.siblings.length; i++) {
      const sib = item.siblings[i];
      sib.vao = item.vao;
      sib.morphed = item.morphed;
      sib.morphedTan = item.morphedTan;
      sib.cpuSkinned = item.cpuSkinned;
    }
  }
}

export function applySoftwareSelectionOutline(rgba, pickIds, idMap, width, height, selectionIds, selectionOpts) {
  const sel = new Set();
  for (const [pid, info] of idMap) if (selectionIds.has(info.id) || selectionIds.has(info.name) || selectionIds.has(pid)) sel.add(pid);
  if (!sel.size) return;
  const [r, g, b] = parseColorLinear(selectionOpts?.color, [1, 0.35, 0]).map((v) => Math.round(linearToSrgb(clamp(v, 0, 1)) * 255));
  const w = clamp(Math.round(selectionOpts?.width ?? 2), 1, 4);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const idx = y * width + x;
    if (sel.has(pickIds[idx])) continue;
    let hit = false;
    for (let dy = -w; dy <= w && !hit; dy++) {
      const ny = y + dy;
      if (ny >= 0 && ny < height) for (let dx = -w; dx <= w; dx++) {
        const nx = x + dx;
        if (nx >= 0 && nx < width && sel.has(pickIds[ny * width + nx])) { hit = true; break; }
      }
    }
    if (hit) { const o = idx * 4; rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = 255; }
  }
}

function makeAbortError(reason) {
  if (reason instanceof Error && reason.name === 'AbortError') return reason;
  return Object.assign(new Error(typeof reason === 'string' && reason ? reason : 'mountViewer was aborted'), { name: 'AbortError' });
}

function makeCanvas(host, ariaLabel) {
  const c = document.createElement('canvas');
  Object.assign(c.style, { width: '100%', height: '100%', display: 'block', outline: 'none' });
  c.setAttribute('role', 'img'); c.setAttribute('aria-label', ariaLabel || 'Gelatin interactive 3D scene'); c.setAttribute('tabindex', '0');
  host.appendChild(c); return c;
}

export async function mountViewerImpl(host, sceneOrFactory, opts, loaders) {
  const signal = opts.signal ?? null;
  if (signal?.aborted) throw makeAbortError(signal.reason);

  const warnings = [], warn = createWarnOnce();
  const note = (text) => { warn(text); if (warnings.length < 50 && !warnings.includes(text)) warnings.push(text); };
  const checkKeys = (obj, keys, where, removed) => { warnUnknownKeys(obj, keys, (_code, text, key) => note(`${where}: "${key}" ${text}`), removed); };
  const checkLights = (lights) => { if (Array.isArray(lights)) lights.forEach((light, i) => readLight(light, i, note)); else if (lights != null) note(`Lights must be a list, got ${typeof lights}.`); };
  const oneOf = (value, names, what) => {
    const found = names.find((n) => n.toLowerCase() === String(value).toLowerCase());
    if (found) return found;
    note(`Unknown ${what} "${value}" (valid: ${names.join(', ')}).${didYouMean(value, names)}`);
    return null;
  };
  const readAov = (mode) => (Number.isInteger(mode) && AOV_HOTKEY_MODES[mode]) || oneOf(mode, AOV_HOTKEY_MODES, 'AOV mode');

  let { requestedQuality, quality, profile, wanted, rendererOptions } = prepareMountConfig(opts, note, oneOf);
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
  let drsScale = 1.0, drsEmaMs = 0, drsCooldown = 0, lowPowerLock = 0;
  const targetFrameMs = Math.max(4, Number(opts.targetFrameMs) || 16.7);

  let taaOn = Boolean(rendererOptions.taa), taauOn = false, taaSettle = 0;
  let touch = () => { dirty = true; };
  rendererOptions.onDeviceLost = (info) => { note(`The graphics card was lost: ${info?.reason ?? 'unknown reason'}.`); opts.onDeviceLost?.(info); };
  rendererOptions.onDeviceRestored = (info) => { touch(); opts.onDeviceRestored?.(info); };
  rendererOptions.onNeedsFrame = () => touch();

  const vpDrs = () => typeof renderer?.setDrsScale === 'function';
  const scaled = () => (vpDrs() ? [size.backingW, size.backingH] : [Math.max(1, Math.round(size.backingW * drsScale)), Math.max(1, Math.round(size.backingH * drsScale))]);
  const applyDrs = () => (vpDrs() ? renderer.setDrsScale(drsScale) : renderer.resize(...scaled(), size.dpr));
  let reattachCamera = null;
  if (!opts.strictBackend) {
    rendererOptions.onDeviceLostPermanent = (err) => {
      opts.onDeviceLostPermanent?.(err);
      return switchToWebGl2({
        isDisposed: () => disposed, getBackend: () => backend, note, rendererOptions: { ...rendererOptions, ownsCanvas }, loadSoftware: loaders.software,
        swapCanvas() {
          if (ownsCanvas) { const f = makeCanvas(host, opts.ariaLabel); f.width = canvas.width; f.height = canvas.height; canvas.replaceWith(f); canvas = f; }
          return canvas;
        },
        swapRenderer(gl, pic) {
          const prevEnv = renderer?.environment, prevPose = camera.getCameraState(aspect()), prevSkyMap = renderer?.getScatterSkyMap?.() ?? null;
          renderer?.dispose(); renderer = gl; backend = 'webgl2'; softwarePicture = pic; gl.setCameraLayerMask?.(camLayerMask); reattachCamera?.();
          return { prevEnv, prevPose, prevSkyMap, size, scaled: scaled(), aov, scene, liveLights, liveHdri };
        },
        finishFallback(prevPose) {
          camera.setPose(prevPose, { immediate: true });
          note('WebGPU remained unavailable after recovery retries; switched automatically to WebGL 2.');
          dirty = true; opts.onBackendSelected?.(backend, handle.capabilities()); draw(); schedule();
        },
      });
    };
  } else if (opts.onDeviceLostPermanent) {
    rendererOptions.onDeviceLostPermanent = (err) => { opts.onDeviceLostPermanent?.(err); };
  }

  const cleanupEarly = () => {
    disposed = true;
    try { renderer?.dispose(); } catch { /* already disposed */ }
    if (ownsCanvas) canvas.remove?.();
  };

  const isPlainInitScene = sceneOrFactory != null && typeof sceneOrFactory !== 'function' && typeof sceneOrFactory.then !== 'function' && !opts.grid;
  let preScene = null, earlySceneReady = null, earlySceneDone = false, earlySceneErr = null;
  if (isPlainInitScene) {
    try { preScene = readViewerScene(sceneOrFactory); } catch { preScene = null; }
  }
  const make = {
    async webgpu() {
      if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('navigator.gpu missing');
      const win = navigator.userAgentData?.platform === 'Windows' || /Win/i.test(navigator.userAgent || '');
      const earlyAdapter = !rendererOptions.gpu
        ? navigator.gpu.requestAdapter(win ? undefined : { powerPreference: rendererOptions.powerPreference ?? 'high-performance' })
          .then((a) => a ?? (win ? null : navigator.gpu.requestAdapter()))
          .catch((err) => ({ earlyErr: err }))
        : null;
      const { WebGpuCinemaRenderer } = await loaders.webgpu();
      const res = await initWebGpuRenderer({
        WebGpuCinemaRenderer, canvas, rendererOptions, signal, earlyAdapter, note, requestedQuality, quality, detectAutoQuality,
        profiles: VIEWER_PROFILES, opts, preScene, size, aov, makeAbortError,
      });
      quality = res.quality; profile = res.profile;
      if (opts.drs === undefined) drsEnabled = Boolean(profile.drs);
      earlySceneReady = res.earlySceneReady; earlySceneDone = res.earlySceneDone; earlySceneErr = res.earlySceneErr;
      return res.renderer;
    },
    async webgl2() {
      const r = new (await loaders.webgl2()).WebGl2FallbackRenderer(canvas, { ...rendererOptions, ownsCanvas });
      await r.init(canvas);
      return r;
    },
    async software() { return new (await loaders.software()).SoftwareRenderer(canvas, { ...rendererOptions, shadows: opts.shadows, softwareMaxDim: opts.softwareMaxDim ?? profile.softwareMaxDim }).init(); },
  };
  const order = ['webgpu', 'webgl2', 'software'], failed = [];
  for (const name of wanted === 'auto' ? order : opts.strictBackend ? [wanted] : order.slice(order.indexOf(wanted))) {
    if (signal?.aborted) { cleanupEarly(); throw makeAbortError(signal.reason); }
    if (failed.length && ownsCanvas) { const fresh = makeCanvas(host, opts.ariaLabel); fresh.width = canvas.width; fresh.height = canvas.height; canvas.replaceWith(fresh); canvas = fresh; }
    try { renderer = await make[name](); backend = name; break; } catch (e) {
      if (signal?.aborted || e?.name === 'AbortError') { cleanupEarly(); throw makeAbortError(signal?.reason ?? e); }
      failed.push({ backend: name, error: e?.message ?? String(e) });
      if (opts.debug || name === wanted || (name === 'webgpu' && typeof navigator !== 'undefined' && navigator.gpu)) console?.warn?.(`[Gelatin] Backend "${name}" unavailable:`, e?.message ?? e);
    }
  }
  if (signal?.aborted) { cleanupEarly(); throw makeAbortError(signal.reason); }
  if (!renderer) { cleanupEarly(); throw new Error(`No viewer backend initialized (${failed.map((e) => `${e.backend}: ${e.error}`).join('; ')})`); }

  let softwarePicture = renderer.renderToTexture ? null : (await loaders.software()).renderSoftware;
  if (signal?.aborted) { cleanupEarly(); throw makeAbortError(signal.reason); }
  if (!earlySceneDone) {
    renderer.resize(size.backingW, size.backingH, size.dpr);
    renderer.setAOVMode(aov);
  }
  const camera = new OrbitCameraController({ ...opts.camera, reducedMotion: opts.reducedMotion ?? opts.camera?.reducedMotion, aspect: size.backingW / size.backingH, onWarning: note });
  const cameraGiven = ['eye', 'target', 'distance'].some((k) => opts.camera?.[k] != null);
  const times = new FrameTimes();
  let scene = readViewerScene(null), mounting = true, loads = 0, framed = false;
  let elapsed = 0, frames = 0, stepped = false, lastTick = null, raf = 0, onScreen = true, pageShown = typeof document === 'undefined' || !document.hidden, autoRender = true;
  let picks = Promise.resolve(), resizeTimer = 0;
  let lastFrameEnd = 0;
  let flight = null;
  let savedShadowStrength = null, liveLights = null, liveHdri = null;
  let orbitEnabled = opts.interactive !== false, camLayerMask = 1;

  const cancelFlight = () => {
    if (!flight) return;
    const f = flight;
    flight = null;
    f.resolve({ completed: false, cancelled: true, camera: disposed ? null : view() });
  };
  const stepFlight = (dt) => Boolean(flight?.step(dt));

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
      ? renderer.render(camera.getCameraState(width / Math.max(1, height), true), elapsed, { force }) !== false
      : panes(width, height).every(({ box, state }, i) => renderer.render(state, elapsed, { force: force || i > 0, viewport: box, clear: i === 0 }) !== false);
  };

  const updateDrs = (drawMs, gapMs) => {
    if (!drsEnabled || backend === 'software') return;
    const g = renderer.getTimings ? renderer.getTimings().gpuFrameMs : renderer.getTelemetry?.().gpuFrameMs, ms = Number.isFinite(g) && g > 0 ? Math.max(g, drawMs) : drawMs;
    if (!(ms >= 0)) return;
    lowPowerLock = gapMs >= 29 && gapMs <= 38 && ms < targetFrameMs * 0.75 ? Math.min(8, lowPowerLock + 1) : Math.max(0, lowPowerLock - 1);
    drsEmaMs = drsEmaMs > 0 ? drsEmaMs * 0.85 + ms * 0.15 : ms;
    if (drsCooldown > 0) { drsCooldown--; return; }
    const next = drsEmaMs > targetFrameMs * 1.15 && drsScale > 0.5 && !(lowPowerLock >= 4 && ms < targetFrameMs)
      ? Math.max(0.5, Number((drsScale - 0.05).toFixed(2)))
      : drsEmaMs < targetFrameMs * 0.78 && drsScale < 1 ? Math.min(1, Number((drsScale + 0.05).toFixed(2))) : drsScale;
    if (next !== drsScale) { drsScale = next; drsCooldown = 10; applyDrs(); }
  };

  const stopRaf = () => { if (raf && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(raf); raf = 0; };
  const draw = (force = true) => {
    const start = performance.now();
    if (disposed || !render(...scaled(), force)) return false;
    const end = performance.now();
    dirty = false; frames++; if (taaSettle > 0) taaSettle--; times.add(start);
    updateDrs(end - start, lastFrameEnd > 0 ? start - lastFrameEnd : 0);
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
    if (vpDrs() && drsScale !== 1) renderer.setDrsScale(drsScale);
    touch();
  };
  const onResize = () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(commitResize, opts.resizeDebounceMs ?? 120); };

  const checkMaterial = (m, where = `material "${m.id ?? m.name ?? 'unnamed'}"`) => {
    if (!m.fieldGraph) checkKeys(m, MATERIAL_KEYS, where, REMOVED_MATERIAL_KEYS);
  };
  const checkEnvironment = (env) => { if (env && typeof env === 'object') checkKeys(env, ENVIRONMENT_KEYS, 'environment', REMOVED_ENVIRONMENT_KEYS); };

  const call = (name, miss) => (...args) => {
    if (disposed) return miss;
    if (typeof renderer[name] !== 'function') { note(`${name}() needs WebGPU; this viewer draws with ${backend}.`); return miss; }
    touch();
    return renderer[name](...args);
  };
  const later = (name, miss) => async (...args) => {
    if (disposed || typeof renderer[name] !== 'function') return miss;
    touch();
    const result = await renderer[name](...args);
    touch();
    return result;
  };
  const mut = (fn, miss = false) => (...a) => { if (disposed) return miss; touch(); return renderer[fn](...a); };

  const handle = {
    get backend() { return backend; },
    get canvas() { return canvas; },
    get renderer() { return renderer; },
    capabilities() { return { ...renderer.capabilities(), fallbackHistory: [...failed] }; },

    async setScene(next, settings) {
      if (disposed) return null;
      const { autoFrame, padding } = readAsyncOption('setScene', settings, note);
      const turn = ++loads, first = mounting;
      if (first && earlySceneErr) { const err = earlySceneErr; earlySceneErr = null; throw err; }
      const usedEarly = first && earlySceneDone && next === sceneOrFactory;
      const given = usedEarly ? preScene : (typeof next === 'function' ? await next(handle) : (next && typeof next.then === 'function' ? await next : next));
      if (disposed || turn !== loads) return null;
      const loaded = usedEarly ? preScene : readViewerScene(given);
      checkSceneKeys(loaded, note);
      scene = loaded; liveLights = null; liveHdri = null;
      const hasContent = scene.objects.length > 0 || scene.scatterLayers?.length > 0;
      if (opts.grid && !scene.objects.some((o) => o.id === '__gelatin_grid__')) {
        scene.objects.push(buildReferenceGrid(opts.grid));
      }
      const ready = usedEarly ? earlySceneReady : renderer.setScene(scene);
      if (usedEarly) { earlySceneDone = false; earlySceneReady = null; }
      else if (first && opts.environment != null) renderer.setEnvironment(opts.environment);
      if (autoFrame ?? (opts.autoFrame !== false && !cameraGiven && !framed && hasContent)) {
        const frameTarget = opts.grid ? { ...scene, objects: scene.objects.filter((o) => o.id !== '__gelatin_grid__') } : scene;
        camera.frameBounds(frameTarget, padding, { aspect: aspect() });
        framed = true;
      }
      touch();
      await ready;
      if (disposed || turn !== loads) return null;
      touch();
      return scene;
    },

    add: mut('addObject'),
    remove: mut('removeObject'),
    setVisible: mut('setVisible'),
    setMesh: mut('setMesh'),
    updateTransform: mut('updateTransform'),
    updateTransforms: mut('updateTransforms', 0),
    updateMaterial(ref, patch) {
      if (!patch || typeof patch !== 'object') { note(`updateMaterial("${ref}") needs an object with the settings to change.`); return false; }
      checkMaterial(patch, `updateMaterial("${ref}")`);
      return call('updateMaterial', false)(ref, patch);
    },
    updateLights(lights, changes) {
      if (typeof lights === 'number') {
        readLight(changes, lights, note);
        if (changes && typeof changes === 'object') { (liveLights ??= [...(scene.lights ?? [])])[lights] = { ...(liveLights[lights] ?? {}), ...changes }; }
      } else { checkLights(lights); if (Array.isArray(lights)) liveLights = lights; }
      return call('updateLights')(lights, changes);
    },
    setLights(lights) { checkLights(lights); if (Array.isArray(lights)) liveLights = lights; call('setLights')(lights); },

    pickAt(x, y, settings) {
      const { space, layerMask } = readAsyncOption('pickAt', settings, note);
      if (!Number.isFinite(x + y)) note(`pickAt needs two numbers, got ${x}, ${y}.`);
      const pickOpt = layerMask !== undefined ? { layerMask: layerMask >>> 0 } : undefined;
      const next = picks.then(() => pickViewer({
        dpr: () => size.dpr, whyNotDrawn, isDisposed: () => disposed, commitResize, isDirty: () => dirty, draw, note,
        hasViews: () => views.length > 0, panes: () => panes(size.backingW, size.backingH),
        pickMain: (px, py) => { const k = vpDrs() ? 1 : drsScale; return backend === 'webgpu' ? renderer.pickAt(px * k, py * k, pickOpt) : renderer.pickAt(px * k, py * k, view(), pickOpt); },
        beginPick: () => { picking++; dirty = true; }, endPick: () => { picking--; },
        renderView: (state, box) => renderer.render(state, elapsed, { force: true, viewport: box, targetTexture: null }) !== false,
        pickView: (px, py, box, state) => { const rx = ((px - box[0]) / box[2]) * size.backingW, ry = ((py - box[1]) / box[3]) * size.backingH; return backend === 'webgpu' ? renderer.pickAt(rx, ry, pickOpt) : renderer.pickAt(rx, ry, state, pickOpt); },
      }, x, y, space));
      picks = next.catch(() => { /* caller receives rejection; queue continues */ });
      return next;
    },

    setHDRI(source, settings) { const s = readAsyncOption('setHDRI', settings, note); liveHdri = source == null ? null : { source, settings: s }; return later('setHDRI', null)(source, s); },
    setTAA(on) { taaOn = Boolean(on); return later('setTAA')(on); },
    setTAAU(on, o) {
      const payload = o && typeof o === 'object' ? { enabled: Boolean(on), ...o } : on;
      taauOn = Boolean(payload && (typeof payload !== 'object' || payload.enabled !== false));
      return later('setTAAU', null)(payload);
    },
    setDecals(list) {
      if (disposed) return Promise.resolve(null);
      if (renderer.setDecals) return later('setDecals', null)(list);
      const arr = Array.isArray(list) ? list : (Array.isArray(list?.items) ? list.items : []);
      if (arr.some((d) => d && d.visible !== false)) {
        warnOnce(`The ${backend === 'webgl2' ? 'WebGL 2' : 'software'} backend does not draw "decals": projected decals are not drawn. WebGPU draws it.`);
      }
      return Promise.resolve(null);
    },
    setShadows(enabled, strength) {
      return setViewerShadows({
        isDisposed: () => disposed, renderer: () => renderer, setVsm: later('setVsm', null), note,
        shadowsDisabledAtMount: opts.shadows === false, markDirty: () => touch(),
        getSaved: () => savedShadowStrength, setSaved: (v) => { savedShadowStrength = v; },
      }, enabled, strength);
    },
    setEnvironment(env) { checkEnvironment(env); call('setEnvironment')(env); },
    setTimeOfDay(hour, todOpts = null) { return disposed ? null : setViewerTimeOfDay(handle, renderer, hour, todOpts); },
    async bakeLighting(bakeOpts = {}) {
      if (disposed || !scene) return null;
      if (backend === 'webgpu' && typeof renderer.bakeLighting === 'function') {
        const res = await renderer.bakeLighting({ ...bakeOpts, scene: bakeOpts?.scene ?? scene });
        touch();
        return res;
      }
      const mod = await import('../bake/lighting.mjs');
      const targetScene = bakeOpts?.scene ?? scene;
      const res = await mod.bakeLighting(targetScene, { backend: 'cpu', ...bakeOpts });
      if (bakeOpts?.apply !== false && !disposed) {
        await renderer.setScene(targetScene);
        touch();
      }
      return res;
    },
    async bakeSurfaceMasks(bakeOpts = {}) {
      if (disposed || !scene) return null;
      if (backend === 'webgpu' && typeof renderer.bakeSurfaceMasks === 'function') {
        const res = await renderer.bakeSurfaceMasks({ ...bakeOpts, scene: bakeOpts?.scene ?? scene });
        touch();
        return res;
      }
      const mod = await import('../bake/lighting.mjs');
      const targetScene = bakeOpts?.scene ?? scene;
      const res = await mod.bakeSurfaceMasks(targetScene, { backend: 'cpu', ...bakeOpts });
      if (bakeOpts?.apply !== false && !disposed) {
        let needReload = Boolean(res?.clonedMeshes) || typeof renderer.updateMeshVertices !== 'function';
        if (!needReload && Array.isArray(res?.entries)) {
          for (let i = 0; i < res.entries.length; i++) {
            const e = res.entries[i], obj = targetScene.objects?.[e.objectIndex];
            if (obj?.id && obj.mesh?.surfaceMasks) {
              if (!renderer.updateMeshVertices(obj.id, { surfaceMasks: obj.mesh.surfaceMasks })) { needReload = true; break; }
            }
          }
        }
        if (needReload) await renderer.setScene(targetScene);
        touch();
      }
      return res;
    },
    async setBakedSunLayer(layerOpts = {}) {
      if (disposed || !scene) return null;
      if (backend === 'webgpu' && typeof renderer.setBakedSunLayer === 'function') {
        const res = await renderer.setBakedSunLayer({ ...layerOpts, scene: layerOpts?.scene ?? scene });
        touch();
        return res;
      }
      const mod = await import('../bake/baked-light-codec.mjs');
      const targetScene = layerOpts?.scene ?? scene;
      const res = mod.setBakedSunLayerSync(targetScene, layerOpts?.baked ?? targetScene.bakedLighting, layerOpts);
      if (!disposed && res.updatedObjects.length > 0) {
        let needReload = false;
        if (typeof renderer.updateMeshVertices === 'function') {
          for (let i = 0; i < res.updatedObjects.length; i++) {
            const obj = res.updatedObjects[i];
            if (obj?.id && obj.mesh?.attributes) {
              if (!renderer.updateMeshVertices(obj.id, { attributes: obj.mesh.attributes })) { needReload = true; break; }
            }
          }
        } else {
          needReload = true;
        }
        if (needReload) await renderer.setScene(targetScene);
        touch();
      }
      return res;
    },
    setAOVMode(mode) {
      const found = disposed ? null : readAov(mode);
      if (!found) return false;
      aov = found; renderer.setAOVMode(aov); touch();
      opts.onAovChange?.(aov);
      return true;
    },

    drawLines(idOrPts, pointsOrOpts, settings) { return disposed ? false : drawViewerLines(handle, scene, note, idOrPts, pointsOrOpts, settings); },

    drawPoints(pointsOrOpts, opts2) {
      if (disposed) return '';
      if (renderer.drawPoints) { touch(); return renderer.drawPoints(pointsOrOpts, opts2); }
      return drawFallbackPoints(handle, scene, pointsOrOpts, opts2);
    },

    addSprite(id, opts2) {
      if (disposed) return '';
      if (renderer.addSprite) { touch(); return renderer.addSprite(id, opts2); }
      return addFallbackSprite(handle, scene, id, opts2);
    },

    setViews(list) {
      if (disposed) return false;
      const next = setViewerViews(list, backend, camera, note);
      if (!next) return false;
      views = next; touch();
      return true;
    },

    renderToTexture(pose, settings) {
      return disposed ? null : renderViewerToTexture({ renderer, scene, elapsed, camLayerMask, note, softwarePicture, markDirty: () => { dirty = true; } }, pose, settings);
    },

    ...Object.fromEntries([
      ...'setUniform setTexture setMaterialTextures updateScatter updateSkinMatrices updateMorphWeights updateMeshVertices updateStrands removeStrands setStrandBuffers resetHistory'.split(' ').map((k) => [k, call(k, false)]),
      ...'whenReady whenTexturesReady setSSR'.split(' ').map((k) => [k, later(k)]),
      ...'whenHdriReady setOceanIfft bakeShoreBathymetry setScatterSkyMap bakeScatterSkyMap setGI setVsm setRvt setPlanetAtmosphere setAreaLights setReflectionProbes bakeReflectionProbes setPreSkin addStrands'.split(' ').map((k) => [k, later(k, null)]),
      ...'addComputePass addRenderPass addShadowPass addPickPass renderToCubemap'.split(' ').map((k) => [k, call(k, null)]),
      ...'resetTAA removePickPass removeCustomPass clearCustomPasses registerShadowBounds unregisterShadowBounds invalidateSunShadow requestDepthResolve setClipPlanes'.split(' ').map((k) => [k, call(k)]),
      ...'getOceanDebugViews getScatterSkyMap getMainSceneBindGroupLayout getMainSceneBindGroup getFrameBuffer getResolvedDepthView getPrevViewProj getFloatingOrigin getWorldSubsystems'.split(' ').map((k) => [k, () => renderer[k]?.() ?? null]),
      ['getMsaaCount', () => renderer.getMsaaCount?.() ?? 1], ['getAnisotropy', () => renderer.getAnisotropy?.() ?? 4], ['getSunCascades', () => renderer.getSunCascades?.() ?? 2], ['hasValidPrevDepth', () => renderer.hasValidPrevDepth?.() ?? false],
    ]),

    async runGpuBenchmark(frameCount = 120) {
      const prevAuto = autoRender;
      autoRender = false; stopRaf();
      try {
        return await runViewerBenchmark({ isDisposed: () => disposed, renderer: () => renderer, view, elapsed: () => elapsed }, frameCount);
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
      framed = true; touch();
      return state;
    },
    getCamera: view,
    setCamera(pose, poseOpts = {}) { if (disposed) return null; cancelFlight(); camera.setPose(pose, poseOpts); touch(); return view(); },
    flyTo(pose, flyOpts = {}) {
      if (disposed) return Promise.resolve({ completed: false, cancelled: true, camera: null });
      cancelFlight();
      return startViewerFlight({
        isDisposed: () => disposed, camera, aspect, view, note, markDirty: () => { dirty = true; },
        setFlight: (f) => { flight = f; dirty = true; wake(); },
        clearFlight: (f) => { if (flight === f) flight = null; },
      }, pose, flyOpts);
    },

    getTelemetry() {
      const t = renderer.getTelemetry();
      return {
        ...t, ...times.stats(), backend, quality, aovMode: aov, width: size.backingW, height: size.backingH, dpr: size.dpr,
        paused: !(onScreen && pageShown), reducedMotion: camera.reducedMotion, deviceLost: t.deviceLost,
      };
    },

    advance(seconds = 1 / 60, settings) {
      if (!(seconds >= 0)) note(`advance needs a number of seconds from 0 up, got ${seconds}. The clock stays.`);
      return advanceViewer({
        isDisposed: () => disposed,
        commitResize: () => { if (resizeTimer) commitResize(); },
        setStepped: (v) => { stepped = v; },
        step: (dt) => { elapsed += dt; stepFlight(dt); camera.update(dt); runTick(dt); },
        draw,
        note,
        waitGpu: () => renderer.device?.queue.onSubmittedWorkDone().catch(() => { /* the card was lost */ }),
        result: (rendered) => ({ time: elapsed, frameIndex: frames, rendered }),
      }, seconds, settings);
    },

    project(what, settings) { return projectViewer({ renderer, scene, panes, size, note }, what, settings); },

    inspect(settings) {
      return inspectViewer({ renderer, scene, backend, size, elapsed, aov, warnings, note, dirty, draw, commitResize, whyNotDrawn, canvas, panes, getTelemetry: () => handle.getTelemetry() }, settings);
    },

    capturePNG(settings) {
      return captureViewerPng({
        isDisposed: () => disposed, whenTexturesReady: () => renderer.whenTexturesReady(), commitResize, note,
        size: () => size, aov: () => aov, readAov, cameraState: (asp) => camera.getCameraState(asp), backend: () => backend,
        resize: (w, h) => renderer.resize(w, h, size.dpr), restoreSize: () => renderer.resize(...scaled(), size.dpr),
        setAov: (m) => renderer.setAOVMode(m), render: (w, h) => render(w, h, true), whyNotDrawn,
        copyCanvas: (w, h) => copyCanvas(canvas, w, h).copy, draw, scene: () => scene, elapsed: () => elapsed, environment: () => renderer.environment,
      }, settings);
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      cancelFlight();
      signal?.removeEventListener?.('abort', onAbort);
      stopRaf();
      clearTimeout(resizeTimer);
      resizes?.disconnect(); visibility?.disconnect(); stopDpr();
      if (typeof window !== 'undefined') window.removeEventListener?.('resize', onResize);
      if (typeof document !== 'undefined') document.removeEventListener?.('visibilitychange', onPageShown);
      camera.dispose(); renderer.dispose();
      if (ownsCanvas) canvas.remove();
      scene = readViewerScene(null);
    },
  };

  attachViewerExtensions(handle, {
    isDisposed: () => disposed, getRenderer: () => renderer, getScene: () => scene, touch, mut, call, later,
    getDrs: () => drsScale,
    setDrs: (flag) => { drsEnabled = Boolean(flag); if (!drsEnabled && drsScale !== 1) { drsScale = 1; applyDrs(); touch(); } },
    setAuto: (flag) => { autoRender = Boolean(flag); if (!autoRender) stopRaf(); else if (!disposed) wake(); },
    getOrbit: () => orbitEnabled,
    setOrbit: (flag) => { const n = Boolean(flag); if (n !== orbitEnabled) { orbitEnabled = n; if (!disposed) bindCanvasCamera(); } return orbitEnabled; },
    getCamMask: () => camLayerMask,
    setCamMask: (mask) => { camLayerMask = mask == null ? 1 : (mask >>> 0); if (!disposed) { renderer.setCameraLayerMask?.(camLayerMask); touch(); } return camLayerMask; },
  });

  const onAbort = () => { handle.dispose(); };
  signal?.addEventListener?.('abort', onAbort, { once: true });

  const bindCanvasCamera = () => {
    camera.detach();
    if (orbitEnabled) {
      camera.attach(canvas, {
        onChange() { touch(); },
        onUserInput() { cancelFlight(); },
        onClick(info) { if (!disposed) handle.pickAt(info.x, info.y, { space: 'css' }).then((hit) => { if (!disposed) opts.onPick?.(hit.hit ? hit : null); }, (e) => console.error('[Gelatin] pickAt failed:', e)); },
        onAovHotkey(mode) { handle.setAOVMode(mode); },
      });
    } else if (canvas.style) canvas.style.touchAction = 'pan-y';
  };
  reattachCamera = bindCanvasCamera;
  bindCanvasCamera();

  const runTick = (dt) => {
    if (typeof opts.onTick !== 'function') return;
    try { opts.onTick(dt, elapsed, handle); } catch (e) { console.error('[Gelatin] onTick error:', e); }
    dirty = true;
  };
  const animated = typeof opts.onTick === 'function' || (opts.continuous !== false && backend !== 'software');
  const liveLoop = () => !stepped && (typeof opts.onTick === 'function' || (animated && !camera.reducedMotion));
  const keepTicking = (camMoved = false) => dirty || Boolean(flight) || camMoved || taaSettle > 0 || liveLoop();
  let inTick = false;
  const tick = (now) => {
    raf = 0;
    if (disposed || mounting || !autoRender || !onScreen || !pageShown) return;
    inTick = true;
    try {
      const dt = lastTick != null ? Math.min(0.1, Math.max(0, (now - lastTick) / 1000)) : 1 / 60;
      lastTick = now;
      if (!stepped && !camera.reducedMotion) elapsed += dt;
      if (stepFlight(dt)) dirty = true;
      if (camera.update(dt)) dirty = true;
      if (!stepped) runTick(dt);
      if (!picking && (dirty || flight || taaSettle > 0 || liveLoop())) draw(false);
    } catch (e) { console.error('[Gelatin] render loop error:', e); } finally { inTick = false; if (keepTicking(camera._damping)) schedule(); }
  };
  const schedule = () => { if (!disposed && !mounting && autoRender && !raf && onScreen && pageShown && typeof requestAnimationFrame === 'function') raf = requestAnimationFrame(tick); };
  // Live edits (e.g. a follow camera in onTick) also call wake. The current
  // tick owns rescheduling. Only reset the clock when resuming from idle.
  const wake = () => { if (!inTick && !mounting && autoRender && onScreen && pageShown && !raf) { lastTick = null; dirty = true; schedule(); } };
  touch = () => { dirty = true; if (taaOn || taauOn) taaSettle = 8; if (!mounting) wake(); };

  const onPageShown = () => { pageShown = !document.hidden; if (pageShown) wake(); };
  let resizes = null, visibility = null, dprMq = null;
  const stopDpr = () => { dprMq?.removeEventListener?.('change', onDpr); dprMq = null; };
  const onDpr = () => { stopDpr(); if (disposed) return; commitResize(); wake(); watchDpr(); };
  const watchDpr = () => {
    if (disposed || typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    dprMq = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
    dprMq?.addEventListener?.('change', onDpr, { once: true });
  };
  if (typeof ResizeObserver !== 'undefined') { resizes = new ResizeObserver(onResize); resizes.observe(host); } else if (typeof window !== 'undefined') window.addEventListener?.('resize', onResize);
  watchDpr();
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
  if (keepTicking(false)) schedule();
  return handle;
}
