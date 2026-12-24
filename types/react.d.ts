/**
 * @module @gelatin/engine/react
 * SSR-safe React 18/19 StrictMode viewer hook and canvas adapter with zero hard `react` runtime dependency.
 */

import type { EnvironmentInput, PresetName } from './core.js';
import type { AOVModeName } from './gpu.js';
import type {
  MountViewerOptions, OrbitCameraOptions, PickHit, SceneFactory, SceneSource, SetSceneOptions, ViewerBackend,
  ViewerCapabilities, ViewerHandle, ViewerQuality, mountViewer,
} from './viewer.js';

/** Ref container compatible with React 18 and React 19 `useRef` objects. */
export interface ReactRefObject<T> {
  current: T | null;
}

/** Minimal React 18/19 hooks surface required by `useGelatinViewer`. */
export interface ReactHooksApi {
  useEffect(effect: () => void | (() => void), deps?: readonly unknown[]): void;
  useRef<T>(initialValue: T): { current: T };
  useState<S>(initialState: S | (() => S)): readonly [S, (value: S | ((prev: S) => S)) => void];
}

/** Minimal React 18/19 module surface required by `createGelatinReact`. */
export interface ReactApi extends ReactHooksApi {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  createElement(type: string, props?: Record<string, any> | null, ...children: any[]): any;
}

export interface MountViewerWithAbortOptions extends MountViewerOptions {
  /** Cancels an in-flight mount and disposes any late-resolving handle cleanly. */
  signal?: AbortSignal | null;
  /** Optional custom mount implementation (defaults to lazy `@gelatin/engine/viewer` `mountViewer`). */
  mount?: typeof mountViewer;
}

export interface UseGelatinViewerOptions extends MountViewerWithAbortOptions {
  /** Set to `false` to defer mounting or unmount the active viewer. Default `true`. */
  enabled?: boolean;
  /** Changing `mountKey` disposes the active viewer and mounts a fresh instance. */
  mountKey?: string | number;
  /** Options forwarded to `viewer.setScene(...)` when `scene` updates on an already-mounted viewer. */
  setSceneOptions?: SetSceneOptions;
  /** Called once the viewer is mounted and ready. */
  onReady?: (viewer: ViewerHandle) => void;
  /** Called when mounting or live scene updates fail with a non-abort error. */
  onError?: (error: Error) => void;
}

export interface UseGelatinViewerResult {
  readonly viewer: ViewerHandle | null;
  readonly backend: ViewerBackend | null;
  readonly ready: boolean;
  /** The error of the mount, or of the latest `scene` or `shadows` update that failed. An update of the same prop that succeeds clears it. */
  readonly error: Error | null;
}

export interface GelatinCanvasProps {
  scene?: SceneSource | Promise<SceneSource> | SceneFactory;
  options?: UseGelatinViewerOptions;
  preferredBackend?: 'auto' | ViewerBackend;
  strictBackend?: boolean;
  quality?: ViewerQuality;
  environment?: EnvironmentInput | PresetName;
  aov?: AOVModeName;
  camera?: OrbitCameraOptions;
  autoFrame?: boolean;
  continuous?: boolean;
  interactive?: boolean;
  shadows?: boolean;
  drs?: boolean;
  targetFrameMs?: number;
  grid?: boolean | Record<string, unknown>;
  forceBaseline?: boolean;
  gpuCull?: boolean | 'bounds';
  /** With gpuCull set to bounds, use scene-wide shaders until resumeMaterialVariants() on the WebGPU renderer. */
  deferMaterialVariants?: boolean;
  /** Minimum interval for fixed sun map updates from moving objects. Default 0. */
  shadowRefreshMs?: number;
  /** Pack external maps tightly. Adding more maps may require rebuilding the arrays. */
  compactTextures?: boolean;
  /** Cap uncompressed external material textures at a power of two, 256 through 2048. Defaults to 2048. */
  maxExternalTextureSize?: number;
  /** Texture sampler anisotropic filtering level (`4 | 8 | 16`, default `4` in 1.x). Recommended: `16` on desktop, `8` on medium, `4` on mobile. */
  anisotropy?: 4 | 8 | 16;
  /** Number of automatic sun shadow cascades on WebGPU (`2 | 3 | 4`, default `2` in 1.x; automatic bounds only). Four 4096 maps at 16 bits use 128 MiB. */
  sunCascades?: 2 | 3 | 4;
  /** Enable direct-sun-only screen-space contact shadows in the surface shader on WebGPU (default `false`; no-op on WebGL 2 / Software; leaves lamps, emissives, haze, glass, water, meshlets, mirrors/side views, and `sunIntensity <= 0` untouched). */
  contactShadows?: boolean;
  /** Opt-in WebGPU GGX VNDF importance-sampled glossy SSR (uses the lazy 2-target surface G-buffer). */
  ssrVndf?: boolean | Record<string, unknown>;
  /** TAA current-frame weight at full motion, 0.1 to 0.5. Defaults to 0.1. */
  taaMotionWeight?: number;
  /** Multiplier for the Halton sub-pixel TAA jitter spread (default `1`). */
  taaJitterScale?: number;
  /** Opt-in single-frame spatial edge smoothing in composite when TAA and TAAU are off (default `false`). */
  edgeSmoothing?: boolean;
  recoveryBackoffMs?: number;
  maxFieldPipelines?: number;
  onDeviceLostPermanent?: (info: { reason?: string; message?: string; attempts?: number }) => void;
  ariaLabel?: string;
  enabled?: boolean;
  mountKey?: string | number;
  setSceneOptions?: SetSceneOptions;
  signal?: AbortSignal | null;
  mount?: typeof mountViewer;
  onPick?: (hit: PickHit | null) => void;
  onAovChange?: (mode: AOVModeName) => void;
  onBackendSelected?: (backend: ViewerBackend, capabilities: ViewerCapabilities) => void;
  onTick?: (dt: number, elapsedSec: number, viewer: ViewerHandle) => void;
  onDeviceLost?: (info: { reason?: string; message?: string }) => void;
  onDeviceRestored?: () => void;
  onReady?: (viewer: ViewerHandle) => void;
  onError?: (error: Error) => void;
  /** Optional SSR/loading placeholder rendered until `ready` is true (or `error` is set). */
  fallback?: unknown;
  id?: string;
  className?: string;
  style?: Record<string, string | number | undefined>;
  title?: string;
  role?: string;
  'aria-label'?: string;
  [key: string]: unknown;
}

export interface GelatinReactBindings {
  useGelatinViewer(
    containerRef: ReactRefObject<HTMLElement | HTMLCanvasElement>,
    sceneOrFactory?: SceneSource | Promise<SceneSource> | SceneFactory,
    opts?: UseGelatinViewerOptions,
  ): UseGelatinViewerResult;
  GelatinCanvas(props?: GelatinCanvasProps): unknown;
}

/** Returns true when `error` represents an `AbortSignal` cancellation. */
export declare function isAbortError(error: unknown): boolean;

/**
 * Mounts a Gelatin viewer with `AbortSignal` cancellation for React 18/19 StrictMode safety.
 * Resolves to `null` (and disposes any late-arriving handle) if `signal` aborts before mount completes.
 */
export declare function mountViewerWithAbort(
  container: HTMLElement | HTMLCanvasElement | string,
  sceneOrFactory?: SceneSource | Promise<SceneSource> | SceneFactory,
  opts?: MountViewerWithAbortOptions,
): Promise<ViewerHandle | null>;

/**
 * React 18/19 StrictMode-safe and SSR-safe hook that mounts a Gelatin viewer into `containerRef`.
 * Dynamic `scene`, `environment`, and `aov` updates sync onto the live viewer without remounting WebGPU.
 */
export declare function useGelatinViewer(
  react: ReactHooksApi,
  containerRef: ReactRefObject<HTMLElement | HTMLCanvasElement>,
  sceneOrFactory?: SceneSource | Promise<SceneSource> | SceneFactory,
  opts?: UseGelatinViewerOptions,
): UseGelatinViewerResult;

/**
 * Binds Gelatin React helpers to the caller's React 18/19 module without adding a runtime dependency.
 * Returns `{ useGelatinViewer, GelatinCanvas }`.
 */
export declare function createGelatinReact(react: ReactApi): GelatinReactBindings;
