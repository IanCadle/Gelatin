// @gelatin/engine/react — SSR-safe React 18/19 StrictMode viewer hook and canvas adapter.
// Zero hard `react` runtime dependency: pass your React module (`createGelatinReact(React)` or `useGelatinViewer(React, ...)`).

const HOOK_ONLY_KEYS = ['enabled', 'mountKey', 'setSceneOptions', 'onReady', 'onError', 'signal'];

const DIRECT_VIEWER_PROPS = new Set([
  'preferredBackend', 'strictBackend', 'quality', 'maxDpr', 'shadowSize', 'sunCascades', 'softwareMaxDim', 'environment', 'aov',
  'antialias', 'msaa', 'ssao', 'contactShadows', 'ssgi', 'ssr', 'ssrVndf', 'taa', 'shadows', 'pbrTexSize', 'pbrLayers', 'preserveDrawingBuffer',
  'interactive', 'ignoreAddressBarResize', 'resizeDebounceMs', 'prewarmPipelines', 'gpu', 'powerPreference',
  'extraFieldMaterials', 'camera', 'autoFrame', 'continuous', 'pauseWhenHidden', 'reducedMotion', 'debug', 'alphaMode',
  'compactTextures', 'maxExternalTextureSize', 'anisotropy', 'shadowRefreshMs', 'taaMotionWeight', 'taaJitterScale', 'edgeSmoothing', 'scatterSkyMap',
  'drs', 'targetFrameMs', 'grid', 'forceBaseline', 'gpuCull', 'deferMaterialVariants', 'recoveryBackoffMs', 'maxFieldPipelines',
  'toneMapping', 'gi', 'rvt', 'atmosphere', 'swRaster', 'floatingOrigin',
  'onDeviceLostPermanent', 'ariaLabel',
  'onPick', 'onAovChange', 'onBackendSelected', 'onTick', 'onDeviceLost', 'onDeviceRestored',
  'enabled', 'mountKey', 'setSceneOptions', 'onReady', 'onError', 'mount', 'signal',
]);

function makeAbortController() {
  if (typeof AbortController === 'function') return new AbortController();
  const listeners = new Set();
  const signal = {
    aborted: false,
    reason: undefined,
    addEventListener(type, fn) { if (type === 'abort' && typeof fn === 'function') listeners.add(fn); },
    removeEventListener(type, fn) { if (type === 'abort') listeners.delete(fn); },
  };
  return {
    signal,
    abort(reason) {
      if (signal.aborted) return;
      signal.aborted = true;
      signal.reason = reason;
      for (const fn of [...listeners]) fn();
      listeners.clear();
    },
  };
}

function assertReactHooks(react, requireCreateElement = false) {
  if (!react || typeof react !== 'object') {
    throw new TypeError('@gelatin/engine/react requires your React module (e.g. createGelatinReact(React)).');
  }
  for (const fn of ['useEffect', 'useRef', 'useState']) {
    if (typeof react[fn] !== 'function') {
      throw new TypeError(`@gelatin/engine/react expected React.${fn} to be a function.`);
    }
  }
  if (requireCreateElement && typeof react.createElement !== 'function') {
    throw new TypeError('@gelatin/engine/react expected React.createElement to be a function.');
  }
}

function toError(err) {
  return err instanceof Error ? err : new Error(String(err));
}

function safeDispose(viewer) {
  if (!viewer || typeof viewer.dispose !== 'function') return;
  try {
    viewer.dispose();
  } catch { /* viewer already disposed during StrictMode or unmount cleanup */ }
}

/** Returns true when `error` represents an `AbortSignal` cancellation. */
export function isAbortError(error) {
  return Boolean(error && typeof error === 'object' && error.name === 'AbortError');
}

/**
 * Mounts a Gelatin viewer with `AbortSignal` cancellation for React 18/19 StrictMode safety.
 * Resolves to `null` (and disposes any late-arriving handle) if `signal` aborts before mount completes.
 */
export async function mountViewerWithAbort(container, sceneOrFactory = null, opts = {}) {
  const { signal = null, mount = null, ...viewerOpts } = opts ?? {};
  if (signal?.aborted) return null;
  if (!container) throw new Error('mountViewerWithAbort requires a container element, canvas, or selector.');
  if (typeof container === 'string' && typeof document === 'undefined') {
    throw new Error(`mountViewerWithAbort cannot resolve selector "${container}" during SSR (document is undefined).`);
  }

  let mountFn = mount;
  if (!mountFn) {
    const mod = await import('../viewer/index.mjs');
    mountFn = mod.mountViewer;
  }
  if (signal?.aborted) return null;

  const callOpts = signal ? { ...viewerOpts, signal } : viewerOpts;
  try {
    const handle = await mountFn(container, sceneOrFactory, callOpts);
    if (signal?.aborted) {
      safeDispose(handle);
      return null;
    }
    return handle;
  } catch (err) {
    if (signal?.aborted || isAbortError(err)) return null;
    throw err;
  }
}

/**
 * React 18/19 StrictMode-safe and SSR-safe hook that mounts a Gelatin viewer into `containerRef`.
 * Keeps `onTick`/`onPick`/`onReady`/`onError` callbacks live via refs and syncs `scene`, `environment`,
 * `aov`, `shadows`, `quality`, and `msaa` updates cleanly.
 */
export function useGelatinViewer(react, containerRef, sceneOrFactory = null, opts = {}) {
  assertReactHooks(react, false);

  const [state, setState] = react.useState(() => ({
    viewer: null,
    backend: null,
    ready: false,
    error: null,
  }));

  const viewerRef = react.useRef(null);
  const sceneRef = react.useRef(sceneOrFactory);
  const optsRef = react.useRef(opts);
  const appliedRef = react.useRef({ scene: undefined, environment: undefined, aov: undefined, shadows: undefined });
  const prevMountRef = react.useRef({ mountKey: opts?.mountKey ?? 0, enabled: opts?.enabled !== false });
  const savedCamRef = react.useRef(null);
  const updatesRef = react.useRef({});

  sceneRef.current = sceneOrFactory;
  optsRef.current = opts;

  const enabled = opts?.enabled !== false;
  const mountKey = opts?.mountKey ?? 0;
  const qualityProp = opts?.quality;
  const msaaProp = opts?.msaa;
  const hasOnTick = typeof opts?.onTick === 'function';

  // Follows a live update. Each source ('scene', 'shadows') keeps its latest call and the error that still holds for it, so a promise
  // that settles late changes nothing, and a success clears the error of its own source only.
  const follow = (source, promise) => {
    const update = { error: updatesRef.current[source]?.error ?? null };
    updatesRef.current[source] = update;
    const settle = (error) => {
      const updates = updatesRef.current;
      if (updates[source] !== update) return;
      update.error = error;
      const shown = error ?? updates.scene?.error ?? updates.shadows?.error ?? null;
      setState((prev) => (prev.error === shown ? prev : { ...prev, error: shown }));
      if (error) optsRef.current?.onError?.(error);
    };
    Promise.resolve(promise).then(() => settle(null), (rawErr) => { if (!isAbortError(rawErr)) settle(toError(rawErr)); });
  };

  react.useEffect(() => {
    if (mountKey !== prevMountRef.current.mountKey || !prevMountRef.current.enabled || !enabled) {
      savedCamRef.current = null;
    }
    prevMountRef.current = { mountKey, enabled };

    if (!enabled) {
      setState((prev) => (prev.viewer || prev.ready || prev.error ? { viewer: null, backend: null, ready: false, error: null } : prev));
      return undefined;
    }
    if (typeof document === 'undefined') return undefined;
    const container = containerRef?.current ?? null;
    if (!container) return undefined;

    setState((prev) => (prev.viewer || prev.ready || prev.error ? { viewer: null, backend: null, ready: false, error: null } : prev));

    const controller = makeAbortController();
    let active = true;

    const rawOpts = optsRef.current ?? {};
    const mountOpts = { ...rawOpts };
    const externalSignal = mountOpts.signal ?? null;
    for (const key of HOOK_ONLY_KEYS) delete mountOpts[key];

    // Live ref-backed callback wrappers so updated closures after mount run without remounting WebGPU.
    mountOpts.onPick = (...args) => optsRef.current?.onPick?.(...args);
    mountOpts.onAovChange = (...args) => optsRef.current?.onAovChange?.(...args);
    mountOpts.onBackendSelected = (...args) => optsRef.current?.onBackendSelected?.(...args);
    mountOpts.onDeviceLost = (...args) => optsRef.current?.onDeviceLost?.(...args);
    mountOpts.onDeviceRestored = (...args) => optsRef.current?.onDeviceRestored?.(...args);
    if (hasOnTick) mountOpts.onTick = (...args) => optsRef.current?.onTick?.(...args);

    const onExternalAbort = () => {
      updatesRef.current = {};
      controller.abort(externalSignal?.reason);
    };
    if (externalSignal) {
      if (externalSignal.aborted) controller.abort(externalSignal.reason);
      else externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }

    const initialScene = sceneRef.current;
    const initialEnv = mountOpts.environment;
    const initialAov = mountOpts.aov;
    const initialShadows = mountOpts.shadows;
    const restoredCam = savedCamRef.current;

    mountViewerWithAbort(container, initialScene, { ...mountOpts, signal: controller.signal }).then(
      (handle) => {
        if (!active || controller.signal.aborted || !handle) {
          safeDispose(handle);
          return;
        }
        viewerRef.current = handle;
        appliedRef.current = { scene: initialScene, environment: initialEnv, aov: initialAov, shadows: initialShadows };

        if (restoredCam && typeof handle.setCamera === 'function') {
          savedCamRef.current = null;
          handle.setCamera(restoredCam, { immediate: true });
        }

        const latestOpts = optsRef.current ?? {};
        if (latestOpts.environment !== undefined && latestOpts.environment !== initialEnv) {
          appliedRef.current.environment = latestOpts.environment;
          handle.setEnvironment(latestOpts.environment);
        }
        if (latestOpts.aov !== undefined && latestOpts.aov !== initialAov) {
          appliedRef.current.aov = latestOpts.aov;
          handle.setAOVMode(latestOpts.aov);
        }
        if (latestOpts.shadows !== undefined && latestOpts.shadows !== initialShadows) {
          appliedRef.current.shadows = latestOpts.shadows;
          follow('shadows', handle.setShadows?.(latestOpts.shadows));
        }
        if (sceneRef.current !== initialScene) {
          const nextScene = sceneRef.current;
          appliedRef.current.scene = nextScene;
          follow('scene', handle.setScene(nextScene, latestOpts.setSceneOptions));
        }

        setState({ viewer: handle, backend: handle.backend ?? null, ready: true, error: null });
        latestOpts.onReady?.(handle);
      },
      (rawErr) => {
        if (!active || controller.signal.aborted || isAbortError(rawErr)) return;
        const error = toError(rawErr);
        setState({ viewer: null, backend: null, ready: false, error });
        optsRef.current?.onError?.(error);
      },
    );

    return () => {
      active = false;
      externalSignal?.removeEventListener('abort', onExternalAbort);
      controller.abort();
      const current = viewerRef.current;
      if (current && typeof current.getCamera === 'function') {
        try { savedCamRef.current = current.getCamera(); } catch { /* viewer already disposed */ }
      }
      viewerRef.current = null;
      updatesRef.current = {};
      appliedRef.current = { scene: undefined, environment: undefined, aov: undefined, shadows: undefined };
      safeDispose(current);
    };
  }, [containerRef, enabled, mountKey, qualityProp, msaaProp, hasOnTick]);

  react.useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || sceneOrFactory === appliedRef.current.scene) return;
    appliedRef.current.scene = sceneOrFactory;
    follow('scene', viewer.setScene(sceneOrFactory, optsRef.current?.setSceneOptions));
  }, [sceneOrFactory]);

  const envProp = opts?.environment;
  react.useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || envProp === undefined || envProp === appliedRef.current.environment) return;
    appliedRef.current.environment = envProp;
    viewer.setEnvironment(envProp);
  }, [envProp]);

  const aovProp = opts?.aov;
  react.useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || aovProp === undefined || aovProp === appliedRef.current.aov) return;
    appliedRef.current.aov = aovProp;
    viewer.setAOVMode(aovProp);
  }, [aovProp]);

  const shadowsProp = opts?.shadows;
  react.useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || shadowsProp === undefined || shadowsProp === appliedRef.current.shadows) return;
    appliedRef.current.shadows = shadowsProp;
    follow('shadows', viewer.setShadows?.(shadowsProp));
  }, [shadowsProp]);

  return state;
}

/**
 * Binds Gelatin React helpers to the caller's React 18/19 module without adding a runtime dependency.
 * Returns `{ useGelatinViewer, GelatinCanvas }`.
 */
export function createGelatinReact(react) {
  assertReactHooks(react, true);

  function boundUseGelatinViewer(containerRef, sceneOrFactory = null, opts = {}) {
    return useGelatinViewer(react, containerRef, sceneOrFactory, opts);
  }

  function GelatinCanvas(props = {}) {
    const { scene = null, options = null, fallback = null, 'aria-label': ariaLabel, ...rest } = props ?? {};
    const containerRef = react.useRef(null);

    const hookOpts = options ? { ...options } : {};
    const divProps = {};
    if (ariaLabel !== undefined) {
      divProps['aria-label'] = ariaLabel;
      if (hookOpts.ariaLabel === undefined) hookOpts.ariaLabel = ariaLabel;
    }

    for (const [key, value] of Object.entries(rest)) {
      if (DIRECT_VIEWER_PROPS.has(key)) {
        if (value !== undefined) hookOpts[key] = value;
      } else {
        divProps[key] = value;
      }
    }

    const state = useGelatinViewer(react, containerRef, scene, hookOpts);
    const child = !state.ready && !state.error && fallback != null ? fallback : null;
    const outerStyle = divProps.style?.position ? divProps.style : { position: 'relative', ...(divProps.style ?? null) };
    return react.createElement(
      'div',
      { ...divProps, style: outerStyle },
      react.createElement('div', { ref: containerRef, 'data-gelatin-canvas-host': '', style: { position: 'absolute', inset: 0 } }),
      child != null ? react.createElement('div', { 'data-gelatin-fallback': '' }, child) : null,
    );
  }

  return { useGelatinViewer: boundUseGelatinViewer, GelatinCanvas };
}
