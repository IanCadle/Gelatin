// @gelatin/engine/viewer/viewer-io — Lazy-loaded PNG encoding, software PNG capture, WebGPU init, WebGL 2 TDR fallback, and <gelatin-viewer> mount helpers
import {
  ANYTHING, buildGpuDeviceDesc, clamp, didYouMean, encodePNG, ENVIRONMENT_KEYS, linearToSrgb, MATERIAL_KEYS, numberFrom, oneOf as oneOfRule,
  parseColorLinear, readLight, readOptions, REMOVED_ENVIRONMENT_KEYS, REMOVED_MATERIAL_KEYS, resolveUniquePickId, vec3, warnOnce, warnUnknownKeys,
} from '../core/index.mjs';
import { OCEAN_WAVES } from '../gpu/ocean.mjs';
import { writePose } from '../gpu/live-scene.mjs';
import { OrbitCameraController } from './camera.mjs';

export const VIEWER_PROFILES = /* @__PURE__ */ Object.freeze({
  mobile: { maxDpr: 1.5, shadowSize: 1024, msaa: 1, ssao: true, ssgi: false, shadows: true, pbrTexSize: 512, softwareMaxDim: 320, drs: true },
  low: { maxDpr: 1, shadowSize: 512, msaa: 1, ssao: false, ssgi: false, shadows: false, pbrTexSize: 256, softwareMaxDim: 320, drs: false },
  medium: { maxDpr: 1.5, shadowSize: 1024, msaa: 1, ssao: true, ssgi: false, shadows: true, softwareMaxDim: 480, drs: false },
  high: { maxDpr: 2, shadowSize: 1536, softwareMaxDim: 640, drs: false },
  cinema: { maxDpr: 2, shadowSize: 2048, softwareMaxDim: 640, drs: false },
});

const RENDERER_OPTIONS = 'environment antialias powerPreference extraFieldMaterials msaa ssao ssgi ssr taa shadows shadowSize pbrTexSize pbrLayers preserveDrawingBuffer prewarmPipelines gpu alphaMode forceBaseline gpuCull recoveryBackoffMs maxFieldPipelines toneMapping gi rvt atmosphere swRaster floatingOrigin timestampQueries'.split(' ');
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
  const space = oneOfRule(['backing', 'css']), pixels = numberFrom(1), A = ANYTHING;
  return {
    setScene: { autoFrame: A, padding: numberFrom(0.01) },
    pickAt: { space, layerMask: numberFrom(0) },
    setHDRI: { intensity: numberFrom(0), rotation: numberFrom(), background: A, size: A },
    advance: { maxStep: numberFrom(0), waitGpu: A, resumeRealtime: A },
    capturePNG: { width: pixels, height: pixels, aov: A, useSoftware: A },
    flyTo: { duration: numberFrom(0), easing: A, saveHome: A },
  };
})();

export function readAsyncOption(call, obj, note) {
  return readOptions(obj, ASYNC_SETTINGS[call], call, null, note);
}

export function checkSceneKeys(scene, note) {
  const checkMat = (m, where) => { if (m && typeof m === 'object' && !m.fieldGraph) warnUnknownKeys(m, MATERIAL_KEYS, (_c, t, k) => note(`${where}: "${k}" ${t}`), REMOVED_MATERIAL_KEYS); };
  for (const m of [...(scene.materials ?? []), ...(scene.objects ?? []).map((o) => o.material)]) {
    if (m && typeof m === 'object') checkMat(m, `material "${m.id ?? m.name ?? 'unnamed'}"`);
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
    if (ctx.isDisposed()) { gl.dispose(); return; }
    const { prevEnv, prevPose, size, scaled, aov, scene, liveLights, liveHdri } = ctx.swapRenderer(gl);
    gl.resize(...scaled, size.dpr);
    gl.setAOVMode(aov);
    gl.setScene(scene);
    if (prevEnv) gl.setEnvironment?.(prevEnv);
    if (liveLights) gl.setLights?.(liveLights);
    if (liveHdri) gl.setHDRI?.(liveHdri.source, liveHdri.settings);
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
  let sc = st.ps;
  if (!sc && src) { try { sc = await loadSceneSrc(src); } catch (e) { if (tk === st.tk) emit('gelatin-error', { error: e, phase: 'load', src }); return; } }
  if (tk !== st.tk || !el.isConnected) return;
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
      const tk = st.tk;
      try { const s = await loadSceneSrc(n); if (tk === st.tk && st.v) await st.v.setScene(s); }
      catch (e) { el.dispatchEvent(new CustomEvent('gelatin-error', { detail: { error: e, phase: 'load', src: n }, bubbles: true, composed: true })); }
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

export const glFieldFs = (source, fields) => {
  const s = String(source || '');
  const inBody = /\bstruct\s+G4FieldInput\s*\{([^}]*)\}/.exec(s)?.[1] ?? '';
  const outBody = /\bstruct\s+G4MaterialOut\s*\{([^}]*)\}/.exec(s)?.[1] ?? '';
  const hasOut = (k) => new RegExp(`\\b${k}\\b`).test(outBody);
  const fiMap = {
    pos: 'wp', normal: 'G', uv: 'uv0', time: 'TIME',
    curvature: 'at.x', cavity: 'at.y', thickness: 'at.w',
    viewDir: 'vDir(wp)', cameraPos: 'E[0].xyz',
    tangent: 'wtF', worldTan: 'wtF', uv1: 'uv1', localPos: 'lpos',
  };
  let fiArgs;
  if (inBody) {
    fiArgs = [];
    for (const fm of inBody.matchAll(/\b(float|int|uint|bool|vec[234])\s+([A-Za-z_][A-Za-z0-9_]*)\s*;/g)) {
      const ftp = fm[1], fnm = fm[2];
      if (fnm === 'vCol' || fnm === 'vertexColor') fiArgs.push(ftp === 'vec3' ? 'vc.rgb' : 'vc');
      else if (fnm in fiMap) fiArgs.push(fiMap[fnm]);
      else fiArgs.push(ftp === 'vec4' ? 'vec4(0.)' : ftp === 'vec3' ? 'vec3(0.)' : ftp === 'vec2' ? 'vec2(0.)' : '0.');
    }
  } else {
    fiArgs = ['wp', 'G', 'uv0', 'TIME', 'at.x', 'at.y', 'at.w', 'vDir(wp)', 'E[0].xyz'];
  }
  const hAo = hasOut('ao'), hNo = hasOut('normalOffset'), hH = !outBody || hasOut('height');
  const hEm = !outBody || hasOut('emissive'), hCo = !outBody || hasOut('clearcoat');
  return `uniform vec4 U[${Math.max(1, fields.length)}];
${s}
void main(){vec3 n0=normalize(wn);float fs=!gl_FrontFacing&&M[5].w>.5?-1.:1.;vec3 G=n0*fs;
bool hasVT=dot(wt.xyz,wt.xyz)>.25;vec3 vT=vec3(1.,0.,0.),vB=vec3(0.,0.,1.);vec4 wtF=vec4(0.);
if(hasVT){vec3 t0=wt.xyz-n0*dot(wt.xyz,n0);float tl=dot(t0,t0);if(tl>1e-8){vT=t0*inversesqrt(tl)*fs;float hs=wt.w<0.?-1.:1.;vB=cross(n0,vT)*hs;wtF=vec4(vT,hs);}else hasVT=false;}
G4MaterialOut o=g4_eval_material(G4FieldInput(${fiArgs.join(',')})${fields.length ? `,G4FieldUniforms(${fields.map((f, i) => `U[${i}]${{ f32: '.x', bool: '.x>.5', vec2: '.xy', vec3: '.xyz' }[f.type] ?? ''}`).join()})` : ''});
vec3 N=G${hH ? ',dx=dFdx(wp),dy=dFdy(wp),r=cross(dy,G),q=cross(G,dx);float d=dot(dx,r);if(abs(d)>1e-30)N=normalize(G-(dFdx(o.height)*r+dFdy(o.height)*q)/d*(M[5].y*.35))' : ''};${hNo ? 'N=normalize(N+o.normalOffset);' : ''}
vec3 al=max(o.color,vec3(0.))*vc.rgb;float rg=clamp(o.roughness,.03,.98),ao=clamp(mix(1.,clamp(at.y,.05,1.),clamp(M[3].y*.45,0.,1.))${hAo ? '*clamp(o.ao,.05,1.)' : ''},.08,1.);
fc=A!=0?vec4(aov(al,N,rg,at.x,ao),1.):show(surface(G,N,al,rg,clamp(o.metallic,0.,1.),${hCo ? 'clamp(o.clearcoat,0.,1.)' : 'M[1].y'},ao,${hEm ? 'max(o.emissive,vec3(0.))*M[2].w' : 'M[2].rgb*M[2].w'},vT,vB,hasVT),M[6].z*vc.a);}`;
};

export const GL_WATER_FS = `const float DEEP=40.;
float h12(vec2 p){vec3 q=fract(p.xyx*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float vn(vec2 p){vec2 i=floor(p),f=p-i,u=f*f*(3.-2.*f);return mix(mix(h12(i),h12(i+vec2(1.,0.)),u.x),mix(h12(i+vec2(0.,1.)),h12(i+vec2(1.)),u.x),u.y);}
float rip(vec2 p,vec2 e){vec2 w=E[6].zw;float t=TIME;return vn(p*.65+w*(t*.42)+e)*.5+vn(p*1.45-vec2(-w.y,w.x)*(t*.68)+vec2(7.3,11.1)+e*2.2)*.32+vn(p*3.2+w*(t*1.05)+vec2(-4.2,19.7)+e*4.5)*.18;}
void main(){vec3 t=wp-E[0].xyz,V=vDir(wp),d=-V;float s=length(t),h=rip(wp.xz,vec2(0.)),k=.48*(1.-smoothstep(35.,240.,s)*.78)/.06;
vec3 c=normalize(vec3(-(rip(wp.xz,vec2(.06,0.))-h)*k,1.,-(rip(wp.xz,vec2(0.,.06))-h)*k)),N=normalize(vec3(wn.x+c.x*.55,wn.y*c.y,wn.z+c.z*.55));
if(A!=0){fc=vec4(aov(vec3(.03,.24,.34),N,.06,0.,1.),1.);return;}
float sv=shadow(N),nv=max(dot(N,V),1e-4),nl=max(dot(N,SUN),0.);vec3 H=normalize(V+SUN),R=reflect(-V,N);float nh=max(dot(N,H),0.);
vec3 b=mix(vec3(.022,.175,.205)*(.35+.65*max(SUN.y,.1)),vec3(.008,.042,.078)*max(E[2].w*.7+.3,.25),1.-exp(-DEEP*.22))*(1.-exp(-(dot(M[7].rgb,M[7].rgb)>.001?M[7].rgb:vec3(.42,.135,.058))*DEEP));
b+=vec3(.04,.36,.34)*E[2].rgb*(pow(max(dot(V,-SUN+N*.45),0.),4.)*clamp(at.x*.9,0.,1.)*.85*sv);
vec3 o=mix(b,envSky(vec3(R.x,max(R.y,.015),R.z),.25),fS(nv,vec3(.02)).r)+E[2].rgb*((D(nh,.028)*Vs(nv,nl,.028)*.06+D(nh,.14)*Vs(nv,nl,.14)*.025)*nl*E[1].w*sv);
o=air(o);if(!STUDIO){float q=smoothstep(min(E[7].y*.11,54.),min(E[7].y*.3,118.),s);o=mix(o,sky(d,false),clamp(max(q*q,(1.-smoothstep(0.,.09,abs(d.y)))*smoothstep(38.,96.,s)),0.,1.));}fc=show(max(o,vec3(0.)),1.);}`;

// O(1) rational AgX inverse (zero loops, <0.0012 error across [0,1]).
export const GL_GLASS_FS = `uniform sampler2D bg;uniform vec2 px;uniform int back;
vec3 undo(vec3 c){vec3 y=clamp(AGX_A*c,0.,1.),s=sqrt(y),v=clamp((-.04537+s*(1.79432+s*(-2.64641+s*1.25252)))/(1.+s*(-.51816-.1177*s)),0.,1.),v2=v*v,v4=v2*v2;
v=clamp(v-(agxP(v)-y)/max(93.*v4*v-200.7*v4+127.84*v2*v-20.604*v2+.8596*v+.1191,vec3(.08)),0.,1.);return max(AGX_B*exp2(v*16.5-12.47393),vec3(0.))/max(E[7].z,.05);}
vec3 envG(vec3 N,vec3 V,float rg,float ir,vec3 Fv){float nv=max(dot(N,V),1e-4),nl=max(dot(N,SUN),0.),a=max(rg*rg,.002);vec3 R=reflect(-V,N),Hv=normalize(V+SUN),o=envSky(R,rg*abs(H[0].z))*Fv+E[2].rgb*(Fv*D(max(dot(N,Hv),0.),a)*Vs(nv,nl,a)*nl*E[1].w);
if(STUDIO)for(int i=0;i<3;i++){vec4 b=E[8+2*i],q=E[9+2*i];if(b.w<=.001)continue;float w=clamp(q.w,.06,.85);vec3 r=dot(b.xyz,R)*R-b.xyz,L=normalize(b.xyz+r*clamp(w/max(length(r),1e-4),0.,1.));float l=dot(N,L);
if(l>0.){vec3 h=normalize(V+L);float c=max(rg*rg+w*.14,.003);o+=q.rgb*(Fv*D(max(dot(N,h),0.),c)*Vs(nv,l,c)*l*b.w*.9);}}return o;}
void main(){vec3 bc=M[0].rgb*tex().rgb*vc.rgb,N=normalize(wn),V=vDir(wp);if(A!=0){fc=vec4(aov(bc,N,M[0].w,at.x,at.y),1.);return;}
uint tm=uint(M[9].z+.5),um=uint(M[9].w+.5);
float thM=(tm&64u)!=0u?texture(uThickMap,muvS(5,(um&32u)!=0u)).g:max(at.w,.25);
float ir=max(M[1].w,1.05),tr=M[6].x,q=M[6].y*max(wSc,1e-4)*thM,nv=max(dot(back>0?-N:N,V),1e-4),f0s=(ir-1.)/(ir+1.),Fs=fD(nv,ir);
float irK=M[12].x;vec3 Fv=irK>.001?mix(vec3(Fs),evalIrid(1.,M[12].y,nv,M[12].w,vec3(f0s*f0s)),irK):vec3(Fs);vec2 uv=gl_FragCoord.xy*px;
if(back>0){fc=show(undo(texture(bg,uv).rgb)+envG(-N,V,clamp(M[0].w,.02,.65),ir,Fv)*.28*tr*exp(-M[7].rgb*max(q,.005))*bc,1.);return;}
float rg=clamp(M[0].w,.02,.85),th=max(q,.004),dp=clamp(M[2].w,0.,.18);
vec2 o=vec2(dot(N,E[14].xyz),dot(N,E[15].xyz))*((ir-1.)*clamp(th*.35+.035,.015,.16)*(1.-nv*.55));
vec3 b=undo(vec3(texture(bg,uv-o*(1.-dp*1.4)).r,texture(bg,uv-o).g,texture(bg,uv-o*(1.+dp*1.4)).b));float ct=sqrt(max(1.-(1.-nv*nv)/(ir*ir),.02));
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
  if (b.w !== w || b.h !== h) {
    free(b.own);
    Object.assign(b, { tex: mk('Texture', b.own), w, h });
    gl.activeTexture(gl.TEXTURE0 + bgUnit); s.st.u = bgUnit;
    gl.bindTexture(gl.TEXTURE_2D, b.tex); s.st.t[bgUnit] = b.tex;
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGB8, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  } else {
    gl.activeTexture(gl.TEXTURE0 + bgUnit); s.st.u = bgUnit;
    gl.bindTexture(gl.TEXTURE_2D, b.tex); s.st.t[bgUnit] = b.tex;
  }
  if (s.hasS && s.st.s[bgUnit] !== null) { gl.bindSampler(bgUnit, null); s.st.s[bgUnit] = null; }
  gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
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

export function applyGlMorph(gl, s, item, stride, bindVao, buf, vao, restSkin = null, sceneSkins = null) {
  const { vertices, targets, source: mesh, vc } = item.gm;
  const w = item.entry.morphWeights ?? mesh.morphWeights;
  const hasCsrMorph = Boolean(mesh.morphOffsets && mesh.morphTargetIds && mesh.morphPosDeltas);
  const hasCsrSkin = Boolean(mesh.skinOffsets && mesh.skinJointIds && mesh.skinJointWeights);
  if (!w && !hasCsrSkin) return;

  const out = item._deformBuf && item._deformBuf.length === vertices.length ? item._deformBuf : (item._deformBuf = new Float32Array(vertices.length));
  out.set(vertices);

  // 1. Evaluate ALL active morph targets (dense morphTargets + sparse CSR, zero 8-target truncation).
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
        const d = tg.normals;
        for (let v = 0; v < vc; v++) {
          const vo = v * stride + 3, doff = v * 3;
          out[vo] += d[doff] * wt; out[vo + 1] += d[doff + 1] * wt; out[vo + 2] += d[doff + 2] * wt;
        }
      }
    }
    if (hasCsrMorph) {
      const offs = mesh.morphOffsets, tIds = mesh.morphTargetIds, pD = mesh.morphPosDeltas, nD = mesh.morphNormDeltas;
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
      const needLen = skinRec.joints * 16;
      const pose = item._poseBuf && item._poseBuf.length === needLen ? item._poseBuf : (item._poseBuf = new Float32Array(needLen));
      writePose(skinRec, pose);
      const offs = mesh.skinOffsets, jIds = mesh.skinJointIds, jWgts = mesh.skinJointWeights, maxJ = skinRec.joints - 1;
      for (let v = 0; v < vc; v++) {
        const vo = v * stride;
        const px = out[vo], py = out[vo + 1], pz = out[vo + 2];
        const nx = out[vo + 3], ny = out[vo + 4], nz = out[vo + 5];
        let m0 = 0, m1 = 0, m2 = 0, m4 = 0, m5 = 0, m6 = 0, m8 = 0, m9 = 0, m10 = 0, m12 = 0, m13 = 0, m14 = 0, wSum = 0;
        for (let k = offs[v], end = offs[v + 1]; k < end; k++) {
          const wt = jWgts[k];
          if (!(wt > 0)) continue;
          const j = Math.max(0, Math.min(maxJ, jIds[k] | 0)) * 16;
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
          const rnx = m0 * nx + m4 * ny + m8 * nz, rny = m1 * nx + m5 * ny + m9 * nz, rnz = m2 * nx + m6 * ny + m10 * nz;
          const nl = Math.hypot(rnx, rny, rnz) || 1;
          out[vo + 3] = rnx / nl; out[vo + 4] = rny / nl; out[vo + 5] = rnz / nl;
        }
      }
      item.cpuSkinned = true;
    }
  } else {
    item.cpuSkinned = false;
  }

  bindVao(gl, s.st, null);
  if (item.morphed) { gl.bindBuffer(gl.ARRAY_BUFFER, item.morphed); gl.bufferSubData(gl.ARRAY_BUFFER, 0, out); }
  else { item.morphed = buf(item.own, gl.ARRAY_BUFFER, out); item.vao = vao(item.own, item.gm, item.morphed); s.planDirty = true; }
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
