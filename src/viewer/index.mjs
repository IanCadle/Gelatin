// @gelatin/engine/viewer — Unified Viewer (`mountViewer`), Software 2D Canvas Adapter,
// and `<gelatin-viewer>` Shadow-DOM Custom Element with WebGPU -> WebGL 2 -> Software fallback.

import { mat4, stablePickId } from '../core/index.mjs';
import {
  OrbitCameraController,
  AOV_HOTKEY_MODES,
  extractFrustumPlanes,
  resolveBounds,
} from './camera.mjs';
import {
  renderSoftware,
  analyzeCoverage,
  encodePNG,
  ENVIRONMENT_PRESETS,
  normalizeEnvironment,
  normalizeMaterial,
} from './software.mjs';
import {
  WebGl2FallbackRenderer,
  WEBGL2_AOV_MODES,
} from './webgl2.mjs';

export {
  OrbitCameraController,
  AOV_HOTKEY_MODES,
  extractFrustumPlanes,
  resolveBounds,
  renderSoftware,
  analyzeCoverage,
  encodePNG,
  ENVIRONMENT_PRESETS,
  normalizeEnvironment,
  normalizeMaterial,
  WebGl2FallbackRenderer,
  WEBGL2_AOV_MODES,
};

const QUALITY_PROFILES = {
  low: { maxDpr: 1.0, shadowSize: 512, softwareMaxDim: 320 },
  medium: { maxDpr: 1.5, shadowSize: 1024, softwareMaxDim: 480 },
  high: { maxDpr: 2.0, shadowSize: 1024, softwareMaxDim: 640 },
  cinema: { maxDpr: 2.0, shadowSize: 2048, softwareMaxDim: 640 },
};

// --- Software 2D Canvas Renderer Adapter ---

class SoftwareCanvasRenderer {
  constructor(canvas = null, opts = {}) {
    this.canvas = canvas;
    this.opts = opts;
    this.backend = 'software';
    this.ctx = null;
    this.width = 320;
    this.height = 240;
    this.renderWidth = 320;
    this.renderHeight = 240;
    this.dpr = 1;
    this.aovMode = 'beauty';
    this.environmentOverride = opts.environment ? { ...opts.environment } : null;
    this._scene = null;
    this._lastResult = null;
    this._imageData = null;
    this._offscreen = null;
    this._offCtx = null;
    this._disposed = false;
    this._maxDim = opts.softwareMaxDim ?? 480;
    this._telemetry = {
      backend: 'software',
      width: 320,
      height: 240,
      dpr: 1,
      drawCalls: 0,
      triangles: 0,
      instances: 0,
      frameTimeMs: 0,
      fps: 0,
      aovMode: 'beauty',
    };
  }

  async init(canvas = null, opts = {}) {
    if (canvas) this.canvas = canvas;
    this.opts = { ...this.opts, ...opts };
    if (this.opts.softwareMaxDim) this._maxDim = this.opts.softwareMaxDim;
    if (this.canvas && typeof this.canvas.getContext === 'function') {
      this.ctx = this.canvas.getContext('2d');
      if (!this.ctx) {
        throw new Error('2D Canvas context unavailable for software backend');
      }
      this.width = Math.max(1, this.canvas.width || 320);
      this.height = Math.max(1, this.canvas.height || 240);
      this._updateRenderDimensions();
    }
    return this;
  }

  capabilities() {
    return {
      backend: 'software',
      instancing: true,
      shadows: false,
      computePasses: false,
      aovModes: [...AOV_HOTKEY_MODES],
    };
  }

  _updateRenderDimensions() {
    const scale = Math.min(1, this._maxDim / Math.max(this.width, this.height, 1));
    this.renderWidth = Math.max(1, Math.round(this.width * scale));
    this.renderHeight = Math.max(1, Math.round(this.height * scale));
    this._imageData = null;
  }

  setScene(scene) {
    this._scene = scene;
  }

  updateMaterial(idOrIndex, patch) {
    if (!this._scene || !patch || typeof patch !== 'object') return false;
    const objects = Array.isArray(this._scene) ? this._scene : (this._scene.objects ?? this._scene.nodes ?? []);
    let updated = false;
    for (let i = 0; i < objects.length; i++) {
      const obj = objects[i];
      if (!obj) continue;
      const match =
        obj.id === idOrIndex ||
        obj.name === idOrIndex ||
        obj.materialId === idOrIndex ||
        obj.materialIndex === idOrIndex ||
        i === idOrIndex;
      if (match) {
        obj.material = { ...(typeof obj.material === 'object' ? obj.material : {}), ...patch };
        if (patch.layer) obj.layer = patch.layer;
        updated = true;
      }
    }
    return updated;
  }

  updateTransform(idOrIndex, transformOrMatrix) {
    if (!this._scene || !transformOrMatrix) return false;
    const objects = Array.isArray(this._scene) ? this._scene : (this._scene.objects ?? this._scene.nodes ?? []);
    const obj = typeof idOrIndex === 'number'
      ? objects[idOrIndex]
      : objects.find((o) => o && (o.id === idOrIndex || o.name === idOrIndex));
    if (!obj) return false;
    if (ArrayBuffer.isView(transformOrMatrix) || Array.isArray(transformOrMatrix)) {
      obj.matrix = new Float32Array(transformOrMatrix);
    } else {
      obj.transform = { ...(obj.transform ?? {}), ...transformOrMatrix };
      obj.matrix = mat4.fromTRS(obj.transform.pos, obj.transform.rot, obj.transform.scale, obj.transform.quat);
    }
    return true;
  }

  setEnvironment(envPatch) {
    if (typeof envPatch === 'string') {
      this.environmentOverride = { preset: envPatch };
    } else {
      this.environmentOverride = { ...(this.environmentOverride ?? {}), ...envPatch };
    }
  }

  setAOVMode(mode) {
    if (typeof mode === 'number') {
      const idx = Math.max(0, Math.min(AOV_HOTKEY_MODES.length - 1, mode | 0));
      this.aovMode = AOV_HOTKEY_MODES[idx];
    } else if (typeof mode === 'string' && AOV_HOTKEY_MODES.includes(mode)) {
      this.aovMode = mode;
    }
    this._telemetry.aovMode = this.aovMode;
  }

  resize(width, height, dpr = 1) {
    const w = Math.max(1, Math.round(width));
    const h = Math.max(1, Math.round(height));
    this.width = w;
    this.height = h;
    this.dpr = dpr;
    if (this.canvas) {
      if (this.canvas.width !== w) this.canvas.width = w;
      if (this.canvas.height !== h) this.canvas.height = h;
    }
    this._updateRenderDimensions();
    this._telemetry.width = w;
    this._telemetry.height = h;
    this._telemetry.dpr = dpr;
  }

  render(camera, timeSec = 0) {
    if (this._disposed) return;
    const res = renderSoftware(this._scene, camera, {
      width: this.renderWidth,
      height: this.renderHeight,
      aov: this.aovMode,
      environment: this.environmentOverride,
      time: timeSec,
    });
    this._lastResult = res;

    if (this.ctx && this.canvas) {
      if (this.renderWidth === this.width && this.renderHeight === this.height) {
        if (!this._imageData || this._imageData.width !== this.width || this._imageData.height !== this.height) {
          this._imageData = this.ctx.createImageData(this.width, this.height);
        }
        this._imageData.data.set(res.rgba);
        this.ctx.putImageData(this._imageData, 0, 0);
      } else {
        // Blit scaled cleanly to full backing canvas
        if (!this._offscreen && typeof document !== 'undefined') {
          this._offscreen = document.createElement('canvas');
          this._offCtx = this._offscreen.getContext('2d');
        }
        if (this._offscreen && this._offCtx) {
          if (this._offscreen.width !== this.renderWidth || this._offscreen.height !== this.renderHeight) {
            this._offscreen.width = this.renderWidth;
            this._offscreen.height = this.renderHeight;
            this._imageData = this._offCtx.createImageData(this.renderWidth, this.renderHeight);
          }
          this._imageData.data.set(res.rgba);
          this._offCtx.putImageData(this._imageData, 0, 0);
          this.ctx.imageSmoothingEnabled = true;
          this.ctx.drawImage(this._offscreen, 0, 0, this.width, this.height);
        }
      }
    }

    const ms = res.stats.renderTimeMs;
    this._telemetry.triangles = res.stats.trianglesRasterized;
    this._telemetry.drawCalls = 1;
    this._telemetry.frameTimeMs = ms;
    this._telemetry.fps = ms > 0 ? Math.min(120, 1000 / Math.max(ms, 1)) : 60;
  }

  async pickAt(x, y) {
    const res = this._lastResult;
    if (!res) return null;
    const sx = Math.max(0, Math.min(res.width - 1, Math.floor((x / Math.max(1, this.width)) * res.width)));
    const sy = Math.max(0, Math.min(res.height - 1, Math.floor((y / Math.max(1, this.height)) * res.height)));
    const idx = sy * res.width + sx;
    const pickId = res.pickIds[idx];
    if (!pickId) return null;
    const meta = res.idMap.get(pickId) ?? { id: `pick_${pickId}`, name: `pick_${pickId}`, layer: 'opaque', objectIndex: -1 };
    return {
      pickId,
      id: meta.id,
      name: meta.name,
      layer: meta.layer,
      objectIndex: meta.objectIndex,
      depth: res.depth[idx],
      normal: [res.normals[idx * 3], res.normals[idx * 3 + 1], res.normals[idx * 3 + 2]],
      x: Math.floor(x),
      y: Math.floor(y),
    };
  }

  getTelemetry() {
    return {
      ...this._telemetry,
      renderWidth: this.renderWidth,
      renderHeight: this.renderHeight,
      capabilities: this.capabilities(),
    };
  }

  dispose() {
    this._disposed = true;
    this._scene = null;
    this._lastResult = null;
    this._imageData = null;
    this._offscreen = null;
    this._offCtx = null;
    this.ctx = null;
  }
}

// --- Unified Viewer Mount ---

function resolveContainerElement(container) {
  if (!container) {
    throw new Error('mountViewer requires a container HTMLElement or CSS selector');
  }
  if (typeof container === 'string') {
    if (typeof document === 'undefined') {
      throw new Error(`Cannot query selector "${container}" outside a DOM environment`);
    }
    const el = document.querySelector(container);
    if (!el) throw new Error(`mountViewer container not found: "${container}"`);
    return el;
  }
  return container;
}

function createManagedCanvas(container, ariaLabel) {
  const canvas = document.createElement('canvas');
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  canvas.style.display = 'block';
  canvas.style.outline = 'none';
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', ariaLabel || 'Gelatin 4 interactive 3D scene');
  canvas.setAttribute('tabindex', '0');
  container.appendChild(canvas);
  return canvas;
}

async function canvasToPngBytes(canvas) {
  if (!canvas) return null;
  if (typeof canvas.toBlob === 'function') {
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (blob) {
      const ab = await blob.arrayBuffer();
      return new Uint8Array(ab);
    }
  }
  if (typeof canvas.toDataURL === 'function') {
    const dataUrl = canvas.toDataURL('image/png');
    const base64 = dataUrl.split(',')[1];
    if (base64 && typeof atob === 'function') {
      const bin = atob(base64);
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
  }
  return null;
}

/**
 * Mount a unified Gelatin 4 3D viewer into a DOM container.
 * Auto-selects WebGPU (dynamically imported) -> WebGL 2 -> Software 2D Canvas.
 */
export async function mountViewer(container, sceneOrFactory = null, opts = {}) {
  const host = resolveContainerElement(container);
  const qualityKey = opts.quality && QUALITY_PROFILES[opts.quality] ? opts.quality : 'high';
  const quality = QUALITY_PROFILES[qualityKey];
  const maxDpr = Math.min(opts.maxDpr ?? quality.maxDpr, 2);

  const isDirectCanvas = typeof HTMLCanvasElement !== 'undefined'
    ? host instanceof HTMLCanvasElement
    : (host.tagName && String(host.tagName).toUpperCase() === 'CANVAS');

  let canvas = isDirectCanvas ? host : createManagedCanvas(host, opts.ariaLabel);
  const ownsCanvas = !isDirectCanvas;

  // Recreate owned canvas when falling back between context types (webgpu -> webgl2 -> 2d)
  // because HTMLCanvasElement locks to the first requested context type.
  const resetCanvasForNextBackend = () => {
    if (!ownsCanvas || !canvas || !canvas.parentNode) return;
    const replacement = createManagedCanvas(host, opts.ariaLabel);
    replacement.width = canvas.width;
    replacement.height = canvas.height;
    canvas.parentNode.replaceChild(replacement, canvas);
    canvas = replacement;
  };

  // Compute initial backing size
  const measureSize = () => {
    const rect = host.getBoundingClientRect?.() ?? { width: canvas.width || 640, height: canvas.height || 480 };
    const cssW = Math.max(1, Math.round(rect.width || canvas.clientWidth || 640));
    const cssH = Math.max(1, Math.round(rect.height || canvas.clientHeight || 480));
    const rawDpr = (typeof window !== 'undefined' && window.devicePixelRatio) ? window.devicePixelRatio : 1;
    const dpr = Math.max(1, Math.min(rawDpr, maxDpr));
    return { cssW, cssH, backingW: Math.max(1, Math.round(cssW * dpr)), backingH: Math.max(1, Math.round(cssH * dpr)), dpr };
  };

  let size = measureSize();
  canvas.width = size.backingW;
  canvas.height = size.backingH;

  // Determine backend candidate order
  const pref = opts.preferredBackend ?? 'auto';
  let candidates;
  if (pref === 'software') candidates = ['software'];
  else if (pref === 'webgl2') candidates = opts.strictBackend ? ['webgl2'] : ['webgl2', 'software'];
  else if (pref === 'webgpu') candidates = opts.strictBackend ? ['webgpu'] : ['webgpu', 'webgl2', 'software'];
  else candidates = ['webgpu', 'webgl2', 'software'];

  const rendererOpts = {
    quality: qualityKey,
    shadowSize: opts.shadowSize ?? quality.shadowSize,
    softwareMaxDim: opts.softwareMaxDim ?? quality.softwareMaxDim,
    environment: opts.environment,
    antialias: opts.antialias,
    powerPreference: opts.powerPreference,
  };

  let renderer = null;
  let activeBackend = null;
  const fallbackErrors = [];

  for (let i = 0; i < candidates.length; i++) {
    const candidate = candidates[i];
    if (i > 0) resetCanvasForNextBackend();

    try {
      if (candidate === 'webgpu') {
        if (typeof navigator === 'undefined' || !navigator.gpu) {
          throw new Error('navigator.gpu not available');
        }
        const gpuMod = await import('../gpu/index.mjs');
        const Ctor = gpuMod.WebGpuCinemaRenderer;
        if (typeof Ctor !== 'function') {
          throw new Error('WebGpuCinemaRenderer export missing from ../gpu/index.mjs');
        }
        const gpuRenderer = new Ctor(rendererOpts);
        await gpuRenderer.init(canvas, rendererOpts);
        renderer = gpuRenderer;
        activeBackend = 'webgpu';
        break;
      } else if (candidate === 'webgl2') {
        const glRenderer = new WebGl2FallbackRenderer(canvas, rendererOpts);
        await glRenderer.init(canvas, rendererOpts);
        renderer = glRenderer;
        activeBackend = 'webgl2';
        break;
      } else {
        const swRenderer = new SoftwareCanvasRenderer(canvas, rendererOpts);
        await swRenderer.init(canvas, rendererOpts);
        renderer = swRenderer;
        activeBackend = 'software';
        break;
      }
    } catch (err) {
      fallbackErrors.push({ backend: candidate, error: err?.message ?? String(err) });
      if (typeof console !== 'undefined') {
        console.warn(`[Gelatin4] Backend "${candidate}" unavailable:`, err?.message ?? err);
      }
    }
  }

  if (!renderer) {
    const reasons = fallbackErrors.map((e) => `${e.backend}: ${e.error}`).join('; ');
    throw new Error(`No Gelatin 4 viewer backend could initialize (${reasons})`);
  }

  renderer.resize(size.backingW, size.backingH, size.dpr);

  // Camera setup
  const camera = new OrbitCameraController({
    ...(opts.camera ?? {}),
    reducedMotion: opts.reducedMotion ?? opts.camera?.reducedMotion,
    aspect: size.backingW / Math.max(1, size.backingH),
  });

  let currentScene = null;
  let currentAov = opts.aov ?? 'beauty';
  let disposed = false;
  let rafId = 0;
  let isVisible = true;
  let isDocVisible = typeof document === 'undefined' ? true : !document.hidden;
  let lastFrameMs = 0;
  let elapsedSec = 0;
  let needsRender = true;

  if (currentAov && typeof renderer.setAOVMode === 'function') {
    renderer.setAOVMode(currentAov);
  }
  if (opts.environment && typeof renderer.setEnvironment === 'function') {
    renderer.setEnvironment(opts.environment);
  }

  const getAspect = () => size.backingW / Math.max(1, size.backingH);

  // Build handle before invoking scene factory so factory can reference handle if needed
  const handle = {
    backend: activeBackend,
    get canvas() { return canvas; },

    capabilities() {
      if (typeof renderer.capabilities === 'function') {
        return { ...renderer.capabilities(), fallbackHistory: [...fallbackErrors] };
      }
      return {
        backend: activeBackend,
        computePasses: activeBackend === 'webgpu',
        aovModes: [...AOV_HOTKEY_MODES],
        fallbackHistory: [...fallbackErrors],
      };
    },

    async setScene(nextSceneOrFactory, sceneOpts = {}) {
      if (disposed) return null;
      const resolved = typeof nextSceneOrFactory === 'function'
        ? await nextSceneOrFactory(handle)
        : await nextSceneOrFactory;
      if (disposed) return null;
      currentScene = resolved ?? null;
      if (typeof renderer.setScene === 'function') {
        await renderer.setScene(currentScene);
      }
      const shouldAutoFrame = sceneOpts.autoFrame ?? (
        opts.autoFrame !== false && !(opts.camera?.eye && opts.camera?.target)
      );
      if (currentScene && shouldAutoFrame) {
        camera.frameBounds(currentScene, sceneOpts.padding ?? 1.25, { aspect: getAspect() });
      }
      needsRender = true;
      return currentScene;
    },

    updateMaterial(idOrIndex, patch) {
      if (disposed) return false;
      needsRender = true;
      return typeof renderer.updateMaterial === 'function'
        ? renderer.updateMaterial(idOrIndex, patch)
        : false;
    },

    updateTransform(idOrIndex, transformOrMatrix) {
      if (disposed) return false;
      needsRender = true;
      return typeof renderer.updateTransform === 'function'
        ? renderer.updateTransform(idOrIndex, transformOrMatrix)
        : false;
    },

    setEnvironment(envPatch) {
      if (disposed) return;
      needsRender = true;
      renderer.setEnvironment?.(envPatch);
    },

    setAOVMode(mode) {
      if (disposed) return;
      currentAov = typeof mode === 'number' ? (AOV_HOTKEY_MODES[mode] ?? 'beauty') : String(mode);
      renderer.setAOVMode?.(currentAov);
      needsRender = true;
      opts.onAovChange?.(currentAov);
    },

    addComputePass(passDef) {
      if (disposed) return null;
      if (typeof renderer.addComputePass === 'function') {
        needsRender = true;
        return renderer.addComputePass(passDef);
      }
      return null;
    },

    addRenderPass(passDef) {
      if (disposed) return null;
      if (typeof renderer.addRenderPass === 'function') {
        needsRender = true;
        return renderer.addRenderPass(passDef);
      }
      return null;
    },

    clearCustomPasses() {
      if (disposed) return;
      needsRender = true;
      renderer.clearCustomPasses?.();
    },

    frame(boundsOrPadding = null, padding = 1.25) {
      if (disposed) return null;
      let targetBounds = currentScene;
      let pad = padding;
      if (typeof boundsOrPadding === 'number') {
        pad = boundsOrPadding;
      } else if (boundsOrPadding) {
        targetBounds = boundsOrPadding;
      }
      const state = camera.frameBounds(targetBounds, pad, { aspect: getAspect() });
      needsRender = true;
      return state;
    },

    getCamera() {
      return camera.getCameraState(getAspect());
    },

    setCamera(pose, poseOpts = {}) {
      if (disposed) return null;
      camera.setPose(pose, poseOpts);
      needsRender = true;
      return camera.getCameraState(getAspect());
    },

    getTelemetry() {
      const base = typeof renderer.getTelemetry === 'function' ? renderer.getTelemetry() : {};
      return {
        ...base,
        backend: activeBackend,
        quality: qualityKey,
        aovMode: currentAov,
        width: size.backingW,
        height: size.backingH,
        dpr: size.dpr,
        paused: !(isVisible && isDocVisible),
        reducedMotion: camera.reducedMotion,
      };
    },

    async capturePNG(captureOpts = {}) {
      if (disposed) return new Uint8Array(0);
      const camState = camera.getCameraState(getAspect());
      // Render a fresh frame first so buffer is up to date
      if (activeBackend === 'software' || captureOpts.useSoftware) {
        const res = renderSoftware(currentScene, camState, {
          width: captureOpts.width ?? size.backingW,
          height: captureOpts.height ?? size.backingH,
          aov: captureOpts.aov ?? currentAov,
          time: elapsedSec,
        });
        return encodePNG(res.rgba, res.width, res.height);
      }
      renderer.render?.(camState, elapsedSec);
      const fromCanvas = await canvasToPngBytes(canvas);
      if (fromCanvas) return fromCanvas;
      // Fallback to software PNG capture if canvas readback is unavailable
      const res = renderSoftware(currentScene, camState, {
        width: captureOpts.width ?? size.backingW,
        height: captureOpts.height ?? size.backingH,
        aov: captureOpts.aov ?? currentAov,
        time: elapsedSec,
      });
      return encodePNG(res.rgba, res.width, res.height);
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      if (rafId && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      resizeObserver?.disconnect();
      intersectionObserver?.disconnect();
      if (onWinResize && typeof window !== 'undefined') {
        window.removeEventListener('resize', onWinResize);
      }
      if (onVisibilityChange && typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', onVisibilityChange);
      }
      camera.dispose();
      renderer.dispose?.();
      if (ownsCanvas && canvas && canvas.parentNode) {
        canvas.parentNode.removeChild(canvas);
      }
      currentScene = null;
    },
  };

  // Attach interactive camera controller to canvas
  camera.attach(canvas, {
    onChange() {
      needsRender = true;
    },
    async onClick(info) {
      if (disposed || typeof renderer.pickAt !== 'function') return;
      const px = info.x * size.dpr;
      const py = info.y * size.dpr;
      const camState = camera.getCameraState(getAspect());
      try {
        const hit = await renderer.pickAt(px, py, camState);
        opts.onPick?.(hit);
      } catch (err) {
        if (opts.debug && typeof console !== 'undefined') {
          console.debug('[Gelatin4] pickAt error:', err);
        }
      }
    },
    onAovHotkey(mode) {
      handle.setAOVMode(mode);
    },
  });

  // ResizeObserver (clamped DPR <= 2)
  const applyResize = () => {
    if (disposed) return;
    const next = measureSize();
    if (next.backingW !== size.backingW || next.backingH !== size.backingH || next.dpr !== size.dpr) {
      size = next;
      renderer.resize(size.backingW, size.backingH, size.dpr);
      needsRender = true;
    }
  };

  let resizeObserver = null;
  let onWinResize = null;
  if (typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(applyResize);
    resizeObserver.observe(host);
  } else if (typeof window !== 'undefined') {
    onWinResize = applyResize;
    window.addEventListener('resize', onWinResize);
  }

  // IntersectionObserver off-screen pause
  let intersectionObserver = null;
  if (opts.pauseWhenHidden !== false && typeof IntersectionObserver !== 'undefined') {
    intersectionObserver = new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1];
        const wasPaused = !(isVisible && isDocVisible);
        isVisible = entry ? entry.isIntersecting : true;
        if (wasPaused && isVisible && isDocVisible) {
          lastFrameMs = 0;
          needsRender = true;
          scheduleFrame();
        }
      },
      { threshold: 0.01 }
    );
    intersectionObserver.observe(host);
  }

  // Tab visibilitychange pause
  let onVisibilityChange = null;
  if (opts.pauseWhenHidden !== false && typeof document !== 'undefined') {
    onVisibilityChange = () => {
      const wasPaused = !(isVisible && isDocVisible);
      isDocVisible = !document.hidden;
      if (wasPaused && isVisible && isDocVisible) {
        lastFrameMs = 0;
        needsRender = true;
        scheduleFrame();
      }
    };
    document.addEventListener('visibilitychange', onVisibilityChange);
  }

  // Load initial scene if provided
  if (sceneOrFactory !== null && sceneOrFactory !== undefined) {
    await handle.setScene(sceneOrFactory);
  }

  opts.onBackendSelected?.(activeBackend, handle.capabilities());

  // Main requestAnimationFrame loop
  const isAnimated = typeof opts.onTick === 'function' || opts.continuous !== false;

  const tick = (nowMs) => {
    rafId = 0;
    if (disposed) return;
    if (!(isVisible && isDocVisible)) return;

    const dt = lastFrameMs > 0 ? Math.min(0.1, Math.max(0, (nowMs - lastFrameMs) / 1000)) : (1 / 60);
    lastFrameMs = nowMs;
    if (!camera.reducedMotion) {
      elapsedSec += dt;
    }

    const camMoved = camera.update(dt);
    if (typeof opts.onTick === 'function') {
      opts.onTick(dt, elapsedSec, handle);
      needsRender = true;
    }

    // In software mode, only re-render continuously if onTick is active or camera/scene changed
    const shouldRender = activeBackend === 'software'
      ? (needsRender || camMoved || typeof opts.onTick === 'function')
      : (needsRender || camMoved || (isAnimated && !camera.reducedMotion));

    if (shouldRender) {
      const camState = camera.getCameraState(getAspect());
      renderer.render(camState, elapsedSec);
      needsRender = false;
    }

    scheduleFrame();
  };

  const scheduleFrame = () => {
    if (disposed || rafId || !(isVisible && isDocVisible)) return;
    if (typeof requestAnimationFrame === 'function') {
      rafId = requestAnimationFrame(tick);
    }
  };

  // Render first frame synchronously & start animation loop
  if (!disposed) {
    renderer.render(camera.getCameraState(getAspect()), elapsedSec);
    needsRender = false;
    scheduleFrame();
  }

  return handle;
}

// --- `<gelatin-viewer>` Shadow-DOM Custom Element ---

async function loadSceneFromSrc(src) {
  if (!src) return null;
  const trimmed = String(src).trim();
  if (!trimmed) return null;
  if (/\.json(\?|#|$)/i.test(trimmed)) {
    const res = await fetch(trimmed);
    if (!res.ok) throw new Error(`Failed to fetch Gelatin scene "${trimmed}" (${res.status})`);
    return res.json();
  }
  // Load ES module scene (.mjs / .js)
  const resolvedUrl = typeof window !== 'undefined' && window.location
    ? new URL(trimmed, window.location.href).href
    : trimmed;
  const mod = await import(/* @vite-ignore */ resolvedUrl);
  if (typeof mod.default === 'function') return mod.default;
  if (mod.default && typeof mod.default === 'object') return mod.default;
  if (typeof mod.buildScene === 'function') return mod.buildScene;
  if (typeof mod.createScene === 'function') return mod.createScene;
  if (mod.scene) return mod.scene;
  return mod;
}

let cachedElementClass = null;

/**
 * Define and register the `<gelatin-viewer>` Shadow-DOM Custom Element.
 * Safe to invoke in both browser and SSR/Node environments (returns null outside DOM).
 */
export function defineGelatinElement(tagName = 'gelatin-viewer') {
  if (typeof HTMLElement === 'undefined' || typeof customElements === 'undefined') {
    return null;
  }
  const existing = customElements.get(tagName);
  if (existing) return existing;

  if (!cachedElementClass) {
    cachedElementClass = class GelatinViewerElement extends HTMLElement {
      static get observedAttributes() {
        return ['src', 'aov', 'quality', 'reduced-motion', 'backend', 'environment'];
      }

      constructor() {
        super();
        this._viewer = null;
        this._pendingScene = null;
        this._mountToken = 0;

        const shadow = this.attachShadow({ mode: 'open' });
        shadow.innerHTML = `
          <style>
            :host {
              display: block;
              position: relative;
              width: 100%;
              height: 100%;
              min-height: 200px;
              overflow: hidden;
              contain: layout style size;
              background: #0d1016;
            }
            .stage {
              width: 100%;
              height: 100%;
              position: relative;
              outline: none;
            }
            :host(:focus-within) .stage {
              outline: 2px solid #58a6ff;
              outline-offset: -2px;
            }
            .sr-only {
              position: absolute;
              width: 1px;
              height: 1px;
              padding: 0;
              margin: -1px;
              overflow: hidden;
              clip: rect(0, 0, 0, 0);
              white-space: nowrap;
              border: 0;
            }
          </style>
          <div
            class="stage"
            part="stage"
            role="application"
            aria-roledescription="3D viewport"
            aria-label="Gelatin 4 interactive 3D viewer"
          ></div>
          <div class="sr-only" aria-live="polite"></div>
        `;
        this._stage = shadow.querySelector('.stage');
        this._liveRegion = shadow.querySelector('.sr-only');
      }

      get viewer() {
        return this._viewer;
      }

      _announce(text) {
        if (this._liveRegion) this._liveRegion.textContent = text;
      }

      _parseReducedMotion() {
        if (!this.hasAttribute('reduced-motion')) return undefined;
        const val = this.getAttribute('reduced-motion');
        return val === '' || val === 'true' || val === '1' || val === 'reduce';
      }

      async connectedCallback() {
        if (!this.hasAttribute('role')) {
          this.setAttribute('role', 'region');
        }
        if (!this.hasAttribute('aria-label')) {
          this.setAttribute('aria-label', '3D Viewport');
        }
        await this._mount();
      }

      async _mount() {
        const token = ++this._mountToken;
        this._viewer?.dispose();
        this._viewer = null;

        const src = this.getAttribute('src');
        const aov = this.getAttribute('aov') || 'beauty';
        const quality = this.getAttribute('quality') || 'high';
        const backend = this.getAttribute('backend') || 'auto';
        const environment = this.getAttribute('environment') || undefined;
        const reducedMotion = this._parseReducedMotion();

        let sceneInput = this._pendingScene;
        if (!sceneInput && src) {
          try {
            sceneInput = await loadSceneFromSrc(src);
          } catch (err) {
            if (token !== this._mountToken) return;
            this.dispatchEvent(new CustomEvent('gelatin-error', {
              detail: { error: err, phase: 'load', src },
              bubbles: true,
              composed: true,
            }));
            return;
          }
        }
        if (token !== this._mountToken) return;

        try {
          const handle = await mountViewer(this._stage, sceneInput, {
            preferredBackend: backend,
            quality,
            aov,
            environment,
            reducedMotion,
            ariaLabel: this.getAttribute('aria-label') || 'Gelatin 4 interactive 3D scene',
            onPick: (pickInfo) => {
              if (pickInfo) this._announce(`Selected ${pickInfo.name || pickInfo.id}`);
              this.dispatchEvent(new CustomEvent('gelatin-pick', {
                detail: pickInfo,
                bubbles: true,
                composed: true,
              }));
            },
            onAovChange: (mode) => {
              this._announce(`View mode: ${mode}`);
              this.dispatchEvent(new CustomEvent('gelatin-aov-change', {
                detail: { aov: mode },
                bubbles: true,
                composed: true,
              }));
            },
          });

          if (token !== this._mountToken) {
            handle.dispose();
            return;
          }
          this._viewer = handle;
          this.dispatchEvent(new CustomEvent('gelatin-ready', {
            detail: { backend: handle.backend, capabilities: handle.capabilities() },
            bubbles: true,
            composed: true,
          }));
        } catch (err) {
          if (token !== this._mountToken) return;
          this.dispatchEvent(new CustomEvent('gelatin-error', {
            detail: { error: err, phase: 'mount' },
            bubbles: true,
            composed: true,
          }));
        }
      }

      async attributeChangedCallback(name, oldVal, newVal) {
        if (oldVal === newVal || !this.isConnected) return;
        if (name === 'aov' && this._viewer) {
          this._viewer.setAOVMode(newVal || 'beauty');
        } else if (name === 'environment' && this._viewer && newVal) {
          this._viewer.setEnvironment(newVal);
        } else if (name === 'src') {
          if (!this._viewer) {
            await this._mount();
          } else {
            const token = this._mountToken;
            try {
              const scene = await loadSceneFromSrc(newVal);
              if (token === this._mountToken && this._viewer) {
                await this._viewer.setScene(scene);
              }
            } catch (err) {
              this.dispatchEvent(new CustomEvent('gelatin-error', {
                detail: { error: err, phase: 'load', src: newVal },
                bubbles: true,
                composed: true,
              }));
            }
          }
        } else if (name === 'quality' || name === 'reduced-motion' || name === 'backend') {
          await this._mount();
        }
      }

      async setScene(sceneOrFactory, opts) {
        this._pendingScene = sceneOrFactory;
        if (this._viewer) {
          return this._viewer.setScene(sceneOrFactory, opts);
        }
        return null;
      }

      setAOVMode(mode) {
        this.setAttribute('aov', String(mode));
      }

      frame(boundsOrPadding, padding) {
        return this._viewer?.frame(boundsOrPadding, padding) ?? null;
      }

      async capturePNG(opts) {
        return this._viewer ? this._viewer.capturePNG(opts) : new Uint8Array(0);
      }

      disconnectedCallback() {
        this._mountToken++;
        this._viewer?.dispose();
        this._viewer = null;
      }
    };
  }

  customElements.define(tagName, cachedElementClass);
  return cachedElementClass;
}
