// @gelatin/engine/react — SSR-safe React 18/19 StrictMode viewer hook and canvas adapter.
// Zero hard `react` runtime dependency: pass your React module (`createGelatinReact(React)` or `useGelatinViewer(React, ...)`).

const HOOK_ONLY_KEYS = ['enabled', 'mountKey', 'setSceneOptions', 'onReady', 'onError', 'signal'];

const DIRECT_VIEWER_PROPS = new Set([
  'preferredBackend', 'strictBackend', 'quality', 'maxDpr', 'shadowSize', 'softwareMaxDim', 'environment', 'aov',
  'antialias', 'msaa', 'ssao', 'ssgi', 'ssr', 'taa', 'shadows', 'pbrTexSize', 'pbrLayers', 'preserveDrawingBuffer',
  'interactive', 'ignoreAddressBarResize', 'resizeDebounceMs', 'prewarmPipelines', 'gpu', 'powerPreference',
  'extraFieldMaterials', 'camera', 'autoFrame', 'continuous', 'pauseWhenHidden', 'reducedMotion', 'debug', 'alphaMode',
  'drs', 'targetFrameMs', 'grid', 'forceBaseline', 'gpuCull', 'recoveryBackoffMs', 'maxFieldPipelines',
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
 * Mounts a Gelatin 4 viewer with `AbortSignal` cancellation for React 18/19 StrictMode safety.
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
 * React 18/19 StrictMode-safe and SSR-safe hook that mounts a Gelatin 4 viewer into `containerRef`.
 * Dynamic `scene`, `environment`, and `aov` updates sync onto the live viewer without remounting WebGPU.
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
  const appliedRef = react.useRef({ scene: undefined, environment: undefined, aov: undefined });

  sceneRef.current = sceneOrFactory;
  optsRef.current = opts;

  const enabled = opts?.enabled !== false;
  const mountKey = opts?.mountKey ?? 0;

  react.useEffect(() => {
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

    const onExternalAbort = () => controller.abort(externalSignal?.reason);
    if (externalSignal) {
      if (externalSignal.aborted) controller.abort(externalSignal.reason);
      else externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }

    const initialScene = sceneRef.current;
    const initialEnv = mountOpts.environment;
    const initialAov = mountOpts.aov;

    mountViewerWithAbort(container, initialScene, { ...mountOpts, signal: controller.signal }).then(
      (handle) => {
        if (!active || controller.signal.aborted || !handle) {
          safeDispose(handle);
          return;
        }
        viewerRef.current = handle;
        appliedRef.current = { scene: initialScene, environment: initialEnv, aov: initialAov };

        const latestOpts = optsRef.current ?? {};
        if (latestOpts.environment !== undefined && latestOpts.environment !== initialEnv) {
          appliedRef.current.environment = latestOpts.environment;
          handle.setEnvironment(latestOpts.environment);
        }
        if (latestOpts.aov !== undefined && latestOpts.aov !== initialAov) {
          appliedRef.current.aov = latestOpts.aov;
          handle.setAOVMode(latestOpts.aov);
        }
        if (sceneRef.current !== initialScene) {
          const nextScene = sceneRef.current;
          appliedRef.current.scene = nextScene;
          Promise.resolve(handle.setScene(nextScene, latestOpts.setSceneOptions)).catch((rawErr) => {
            if (!active || controller.signal.aborted || isAbortError(rawErr)) return;
            const error = toError(rawErr);
            setState((prev) => ({ ...prev, error }));
            optsRef.current?.onError?.(error);
          });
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
      viewerRef.current = null;
      appliedRef.current = { scene: undefined, environment: undefined, aov: undefined };
      safeDispose(current);
    };
  }, [containerRef, enabled, mountKey]);

  react.useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || sceneOrFactory === appliedRef.current.scene) return undefined;
    appliedRef.current.scene = sceneOrFactory;
    let active = true;
    Promise.resolve(viewer.setScene(sceneOrFactory, optsRef.current?.setSceneOptions)).catch((rawErr) => {
      if (!active || isAbortError(rawErr)) return;
      const error = toError(rawErr);
      setState((prev) => ({ ...prev, error }));
      optsRef.current?.onError?.(error);
    });
    return () => { active = false; };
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

  return state;
}

/**
 * Binds Gelatin 4 React helpers to the caller's React 18/19 module without adding a runtime dependency.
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
    return react.createElement('div', { ...divProps, ref: containerRef }, child);
  }

  return { useGelatinViewer: boundUseGelatinViewer, GelatinCanvas };
}
