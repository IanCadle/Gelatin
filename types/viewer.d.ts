/**
 * @module @gelatin/engine/viewer
 * Unified interactive 3D viewer (`mountViewer`), `<gelatin-viewer>` Shadow-DOM Custom Element,
 * accessible `OrbitCameraController`. The renderers are loaded when one is mounted.
 */

import type { AreaLightDesc, AreaLightEntry, Bounds, ClipPlaneInput, ColorInput, DecalDesc, DecalEntry, EnvironmentInput, MeshData, NumericArray, PresetName, RenderLayer, ResolvedEnvironment, ScatterSkyMap, TimeOfDayOptions, Vec2, Vec2Input, Vec3, Vec3Input, Vec4 } from './core.js';
import type { BakeScatterSkyMapOptions } from './bake.js';
import type {
  AddSpriteOptions, AOVModeName, CustomComputePassDesc, CustomComputePassHandle, CustomPickPassDesc, CustomPickPassHandle, CustomRenderPassDesc,
  CustomRenderPassHandle, CustomShadowPassDesc, CustomShadowPassHandle, DrawLinesOptions, DrawPointsOptions, ExternalTextureHandle,
  ExternalTextureOptions, ExternalTextureSource, GpuBenchmarkResult, GpuCubemapHandle, GpuLoadError, GpuPickResult, GpuRenderToTextureHandle,
  GpuTimingsSnapshot, HdriEnvironment, HdriOptions, HdriSource, LightDesc, MaterialExternalTextureBinding, MeshVertexPatch, MrtColorAttachmentSpec, OceanDebugViews,
  OceanIfftOptions, OceanIfftSimulation, PlanarMirrorHandle, PlanarMirrorOptions, ReflectionProbeDesc, RenderCameraInput, RenderObjectInput,
  RenderSceneInput, RenderToCubemapOptions, RenderToTextureOptions, SceneEdits, SelectionHighlightOptions, ShoreBathymetryOptions,
  ShoreBathymetryResult, ShoreBathymetrySource, ToneMappingMode, UpdateMeshVerticesOptions, WebGpuCinemaRenderer,
} from './gpu.js';
import type {
  GPUAdapter, GPUBindGroup, GPUBindGroupLayout, GPUBuffer, GPUDevice, GPUTextureView,
} from './webgpu.js';
import type { FloatingOrigin64 } from './world.js';

export type ViewerBackend = 'webgpu' | 'webgl2' | 'software';
export type ViewerQuality = 'auto' | 'mobile' | 'low' | 'medium' | 'high' | 'cinema';

export interface CameraState {
  eye: Vec3;
  target: Vec3;
  up: Vec3;
  forward: Vec3;
  right: Vec3;
  yaw: number;
  pitch: number;
  distance: number;
  fovY: number;
  aspect: number;
  near: number;
  far: number;
  view: Float32Array;
  projReversedZ: Float32Array;
  projGL: Float32Array;
  viewProjReversedZ: Float32Array;
  viewProjGL: Float32Array;
  /** NDC optical-axis shift `[ox, oy]` (`ox = 2*cx/W - 1`, `oy = 1 - 2*cy/H`). */
  principalOffset: Vec2;
  /** Camera roll in radians, right-handed about `normalize(target - eye)`. */
  roll: number;
  readonly ortho?: boolean;
  readonly orthoHeight?: number;
}

export interface CameraPose {
  eye?: Vec3Input;
  target?: Vec3Input;
  up?: Vec3Input;
  yaw?: number;
  pitch?: number;
  distance?: number;
  fovY?: number;
  fovDeg?: number;
  near?: number;
  far?: number;
  /** Optional NDC optical-axis shift `[ox, oy]` (`ox = 2*cx/W - 1`, `oy = 1 - 2*cy/H`). */
  principalOffset?: Vec2Input;
  /** Optional camera roll in radians, right-handed about `normalize(target - eye)`. */
  roll?: number;
  ortho?: boolean;
  orthoHeight?: number | null;
  /** Optional app bookmark metadata ignored quietly by `setCamera()` and `flyTo()`. */
  id?: string;
  name?: string;
  label?: string;
  caption?: string;
  description?: string;
}

export type FlyToEasing = 'linear' | 'quadInOut' | 'cubicOut' | 'cubicInOut' | 'expoOut' | ((t: number) => number);

export interface FlyToOptions {
  /** Transition duration in seconds (default `1.2`; `0` or reduced-motion snaps immediately). */
  duration?: number;
  /** Easing curve name or custom `(t: number) => number` function (default `'cubicInOut'`). */
  easing?: FlyToEasing;
  /** Save the destination pose as the camera home pose upon completion (default `false`). */
  saveHome?: boolean;
}

export interface FlyToResult {
  completed: boolean;
  cancelled: boolean;
  camera: CameraState | null;
}

export interface OrbitCameraOptions extends CameraPose {
  minDistance?: number;
  maxDistance?: number;
  aspect?: number;
  orbitSpeed?: number;
  panSpeed?: number;
  zoomSpeed?: number;
  keyOrbitStep?: number;
  keyZoomFactor?: number;
  damping?: number;
  enableAovHotkeys?: boolean;
  reducedMotion?: boolean;
  /** Gets what is wrong with a setting or a pose, as text. Left out, it goes to the console. */
  onWarning?: (message: string) => void;
}

export interface OrbitCameraCallbacks {
  onChange?: (controller: OrbitCameraController) => void;
  onUserInput?: (controller: OrbitCameraController) => void;
  onClick?: (info: { x: number; y: number; width: number; height: number; event: PointerEvent }) => void;
  onAovHotkey?: (mode: AOVModeName, index: number) => void;
}

/** Smooth orbit/pan/zoom camera controller with touch, keyboard accessibility, and reduced-motion support. */
export declare class OrbitCameraController {
  target: Vec3;
  desiredTarget: Vec3;
  up: Vec3;
  yaw: number;
  pitch: number;
  distance: number;
  desiredYaw: number;
  desiredPitch: number;
  desiredDistance: number;
  roll: number;
  desiredRoll: number;
  principalOffset: Vec2;
  desiredPrincipalOffset: Vec2;
  fovY: number;
  near: number;
  far: number;
  minDistance: number;
  maxDistance: number;
  aspect: number;
  orbitSpeed: number;
  panSpeed: number;
  zoomSpeed: number;
  keyOrbitStep: number;
  keyZoomFactor: number;
  damping: number;
  enableAovHotkeys: boolean;

  constructor(opts?: OrbitCameraOptions);

  readonly reducedMotion: boolean;
  setReducedMotion(flag: boolean | null | undefined): void;
  saveHome(): void;
  reset(opts?: { immediate?: boolean }): void;
  lookAt(eye: Vec3Input, target?: Vec3Input, up?: Vec3Input, opts?: { immediate?: boolean; saveHome?: boolean }): void;
  setPose(pose?: CameraPose, opts?: { immediate?: boolean; saveHome?: boolean }): void;
  frameBounds(
    boundsInput: Bounds | MeshData | RenderSceneInput | readonly unknown[] | null,
    padding?: number,
    opts?: { aspect?: number; yaw?: number; pitch?: number; includeWater?: boolean; animate?: boolean; saveHome?: boolean },
  ): CameraState;
  orbit(deltaYaw: number, deltaPitch: number): void;
  zoom(factor: number): void;
  pan(dxNorm: number, dyNorm: number): void;
  update(dt?: number): boolean;
  getCameraState(aspect?: number, reuse?: boolean): CameraState;
  /** Alias for `getCameraState()`. */
  getState(aspect?: number): CameraState;
  /** Alias for `setPose()`. */
  setState(state?: CameraPose, opts?: { immediate?: boolean; saveHome?: boolean }): void;
  attach(element: HTMLElement | HTMLCanvasElement, callbacks?: OrbitCameraCallbacks): void;
  detach(): void;
  dispose(): void;
}

/** What is drawn at a pixel. `reason` is set on a miss that means nothing, when no frame could be looked at. */
export interface PickHit extends GpuPickResult {
  /** Which of the `setViews` views was hit, when there are any. */
  view?: number;
}

export interface AdvanceOptions {
  maxStep?: number;
  waitGpu?: boolean;
  resumeRealtime?: boolean;
}

export interface AdvanceResult {
  time: number;
  frameIndex: number;
  rendered: boolean;
}

export interface PickOptions {
  /** `'css'`: x and y are CSS pixels, as pointer events give them. */
  space?: 'backing' | 'css';
  /** Optional 32-bit visibility layer bitmask override for this pick query (default: camera layerMask). */
  layerMask?: number;
}

export interface ProjectOptions extends PickOptions {
  /** Which of the `setViews` views (default 0). */
  view?: number;
}

export interface ProjectBBoxPx {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  width: number;
  height: number;
}

/** Where something is on screen. An unknown object gives `found: false` and NaN numbers. */
export interface ProjectResult {
  /** Left out for a world point. */
  found?: boolean;
  id?: string;
  x: number;
  y: number;
  cssX: number;
  cssY: number;
  ndc: Vec3;
  inFront: boolean;
  inView: boolean;
  visible: boolean;
  bboxPx: ProjectBBoxPx | null;
}

export interface InspectOptions {
  samplePixels?: boolean;
}

export interface InspectedObject {
  id: string;
  visible: boolean;
  inView: boolean;
  projectedCenter: Vec2;
  bboxPx: ProjectBBoxPx | null;
  screenCoveragePct: number;
  distance: number;
  inShadowRange: boolean | null;
}

/** What is on screen, as data. A value that could not be found out is null, and `unknown` says why. */
export interface InspectResult {
  backend: ViewerBackend;
  width: number;
  height: number;
  dpr: number;
  time: number;
  /** Whether the picture these numbers describe was really drawn. */
  drawn: boolean;
  /** Field name and why it is null: `pixels`, `fps`, `inShadowRange`. */
  unknown: Record<string, string>;
  camera: {
    eye: Vec3;
    target: Vec3;
    fovDeg: number;
    near: number;
    far: number;
  };
  telemetry: {
    drawCalls: number;
    triangles: number;
    frameMsP50: number | null;
    vramMB: number | null;
    /** From the time between frames. */
    fps: number | null;
    aovMode: AOVModeName;
  };
  objectCount: number;
  materialCount: number;
  lightCount: number;
  warnings: string[];
  loadErrors: GpuLoadError[];
  canvasBlack: boolean | null;
  nonBgPixelPct: number | null;
  meanLuma: number | null;
  objects: InspectedObject[];
}

export interface ViewerCapabilities {
  backend: ViewerBackend;
  instancing?: boolean;
  shadows?: boolean;
  computePasses: boolean;
  aovModes: AOVModeName[];
  fallbackHistory: Array<{ backend: ViewerBackend; error: string }>;
  nativeHost?: boolean;
  rayQuery?: boolean;
  rayQueryBackend?: 'vulkan' | 'dx12' | 'metal' | null;
  nativeUpscalers?: Array<'metalfx' | 'dlss-sr'>;
  activeUpscaler?: 'taau' | 'sgsr2' | 'metalfx' | 'dlss-sr' | null;
  nativeHud?: boolean;
  [key: string]: unknown;
}

/** Numbers of the last frame. Frame rate is the time between frames, and null until two were drawn. */
export interface ViewerTelemetry {
  backend: ViewerBackend;
  quality: ViewerQuality;
  aovMode: AOVModeName;
  width: number;
  height: number;
  dpr: number;
  paused: boolean;
  reducedMotion: boolean;
  fps: number | null;
  frameMsP50: number | null;
  frameMsP95: number | null;
  cpuSubmitMs: number;
  drawCalls: number;
  triangles: number;
  totalInstances: number;
  deviceLost: boolean;
  /** From here on WebGPU only. */
  culledInstances?: number;
  batches?: number;
  customPasses?: number;
  vramEstimateMB?: number;
  msaa?: number;
  ssao?: boolean;
  ssgi?: boolean;
  ssr?: boolean;
  taa?: boolean;
  hdri?: boolean;
  shadowCascades?: number;
  /** Count of WebGPU `uncapturederror` events observed on the active device. */
  uncapturedErrors?: number;
  drsScale?: number;
  gpuFrameMs?: number | null;
  gpuFrameSpanMs?: number | null;
  gpuSampleFrameId?: number | null;
  gpuDroppedSamples?: number;
  passTimingsMs?: Record<string, number> | null;
  vramBreakdownMB?: Record<string, number>;
  vramLedger?: {
    liveBytes: number; peakBytes: number; texturesBytes: number; buffersBytes: number;
    liveMB: number; peakMB: number; texturesMB: number; buffersMB: number;
    liveTextures: number; liveBuffers: number; totalCreated: number; totalDestroyed: number;
    byLabel: Array<{ label: string; kind: 'texture' | 'buffer'; count: number; bytes: number; mb: number }>;
  } | null;
  uploadBytesLastFrame?: number;
  uploadBytesTotal?: number;
  shadowStats?: { sunCulled: number; localCulled: number; localCacheHits: number; localDraws: number };
  subgroupsCulling?: boolean;
  preSkinning?: boolean;
  /** The software renderer draws at this size and stretches the picture. */
  renderWidth?: number;
  renderHeight?: number;
}

export interface CapturePngOptions {
  width?: number;
  height?: number;
  aov?: AOVModeName;
  useSoftware?: boolean;
}

/**
 * PNG bytes. `backend` says what drew them: software steps in when the canvas cannot be drawn or read, and `reason` then says why.
 */
export type CapturedPng = Uint8Array & { backend: ViewerBackend; reason?: string };

export interface SetSceneOptions {
  autoFrame?: boolean;
  padding?: number;
}

/** Anything `setScene` takes. */
export type SceneSource = RenderSceneInput | readonly RenderObjectInput[] | MeshData | null;
export type SceneFactory = (viewer: ViewerHandle) => SceneSource | Promise<SceneSource>;

export interface MountViewerOptions {
  preferredBackend?: 'auto' | ViewerBackend;
  strictBackend?: boolean;
  quality?: ViewerQuality;
  maxDpr?: number;
  shadowSize?: number;
  /** Number of automatic sun shadow cascades on WebGPU (`2 | 3 | 4`, default `2` in 1.x; automatic bounds only — explicit `shadowBounds` keeps its own maps and small scenes keep the single-map shortcut). Four 4096 maps at 16 bits use 128 MiB. WebGL 2 stays on its single sun shadow map and warns once if `> 2` is requested. */
  sunCascades?: 2 | 3 | 4;
  softwareMaxDim?: number;
  environment?: EnvironmentInput | PresetName;
  aov?: AOVModeName;
  antialias?: boolean;
  msaa?: 1 | 4;
  ssao?: boolean;
  /** Enable direct-sun-only screen-space contact shadows in the surface shader on WebGPU (default `false`; no-op on WebGL 2 / Software; leaves lamps, emissives, haze, glass, water, meshlets, mirrors/side views, and `sunIntensity <= 0` untouched). */
  contactShadows?: boolean;
  ssgi?: boolean;
  ssr?: boolean;
  /** Opt-in WebGPU GGX VNDF importance-sampled glossy SSR (uses the lazy 2-target surface G-buffer; warns on WebGL 2 / Software). */
  ssrVndf?: boolean | Record<string, unknown>;
  taa?: boolean;
  /** Shadow rendering mode (`true`/`false` for standard CSM, or experimental `'vsm'` / VSM config which warns once; prefer `shadows: true` with optional `shadowBounds`). */
  shadows?: boolean | 'vsm' | Record<string, unknown>;
  /** Global illumination mode (`'ddgi'` for toroidal cascaded DDGI on WebGPU, `'off'` to disable; WebGPU-only, no-op on WebGL 2/Software). */
  gi?: 'ddgi' | 'off' | boolean | Record<string, unknown>;
  /** Experimental Runtime Virtual Texturing (RVT) overlay (warns once: wipes out normal shadows and lamp light on upward-facing surfaces; prefer standard PBR or `defineMaterial()`). */
  rvt?: boolean | Record<string, unknown>;
  /** Atmosphere backend (`'planet'` for orbital Hillaire multi-scattering atmosphere from 0 m to 500+ km). */
  atmosphere?: 'planet' | 'legacy' | Record<string, unknown>;
  /** Hybrid compute software rasterization for micro-triangle meshlet clusters (`true`, `false`, or `'auto'`). */
  swRaster?: boolean | 'auto' | Record<string, unknown>;
  /** Sector-quantized 64-bit floating-origin configuration for large worlds. */
  floatingOrigin?: boolean | Record<string, unknown>;
  pbrTexSize?: 128 | 256 | 512 | 1024 | 2048;
  pbrLayers?: readonly (string | number)[];
  preserveDrawingBuffer?: boolean;
  interactive?: boolean;
  ignoreAddressBarResize?: boolean;
  resizeDebounceMs?: number;
  prewarmPipelines?: readonly string[];
  gpu?: Promise<{ adapter: GPUAdapter; device: GPUDevice } | null> | { adapter: GPUAdapter; device: GPUDevice } | null;
  powerPreference?: 'high-performance' | 'low-power';
  extraFieldMaterials?: Array<Record<string, unknown>>;
  camera?: OrbitCameraOptions;
  autoFrame?: boolean;
  continuous?: boolean;
  pauseWhenHidden?: boolean;
  reducedMotion?: boolean;
  ariaLabel?: string;
  debug?: boolean;
  alphaMode?: 'opaque' | 'premultiplied';
  toneMapping?: ToneMappingMode;
  /** AbortSignal for React 18/19 StrictMode and SPA navigation cancellation. */
  signal?: AbortSignal | null;
  /** Enable Dynamic Resolution Scaling (DRS) frame-time governor (default true on mobile profile). */
  drs?: boolean;
  /** Target frame budget in milliseconds for DRS scaling. */
  targetFrameMs?: number;
  /** Optional world-space ground reference grid overlay. */
  grid?: boolean | { size?: number; step?: number; color?: string; y?: number };
  /** Force baseline WebGPU 1.0 path with all optional accelerators disabled (Policy R1 CI toggle). */
  forceBaseline?: boolean;
  /** True forces GPU Hi-Z culling. 'bounds' tests static batch bounds on CPU while scatter stays GPU culled. */
  gpuCull?: boolean | 'bounds';
  /** With gpuCull set to bounds, use scene-wide shaders until resumeMaterialVariants() on the WebGPU renderer. */
  deferMaterialVariants?: boolean;
  /** Minimum interval for fixed sun map updates from moving objects. Default 0. */
  shadowRefreshMs?: number;
  /** Pack external maps tightly within the 512 MiB texture budget, splitting small maps (<= 1024 px) off 2K pages at any material count (sharing the built-in texture page when built-ins are used). Adding more maps may require rebuilding the arrays. */
  compactTextures?: boolean;
  /** Cap uncompressed external material textures at a power of two, 256 through 2048. Defaults to 2048. */
  maxExternalTextureSize?: number;
  /** Texture sampler anisotropic filtering level (`4 | 8 | 16`, default `4` in 1.x). Recommended: `16` on desktop, `8` on medium, `4` on mobile. Clamped to hardware max on WebGL 2. */
  anisotropy?: 4 | 8 | 16;
  /** TAA current-frame weight at full motion, 0.1 to 0.5. Defaults to 0.1. */
  taaMotionWeight?: number;
  /** Multiplier for the Halton sub-pixel TAA jitter spread (default `1`). */
  taaJitterScale?: number;
  /** Opt-in single-frame spatial edge smoothing in composite when TAA and TAAU are off (default `false`). */
  edgeSmoothing?: boolean;
  /** Optional baked top-down sky-visibility shade map for scattered ground layers (`receiveSkyMap !== false`). */
  scatterSkyMap?: ScatterSkyMap | null;
  /** Exponential-backoff delays (ms) for TDR device-loss recovery. */
  recoveryBackoffMs?: readonly number[];
  /** Maximum cached custom field pipelines before LRU eviction. */
  maxFieldPipelines?: number;
  /** Opt-in WebGPU timestamp-query pass profiling (`gpuFrameMs` & `passTimingsMs` when supported). */
  timestampQueries?: boolean;
  /** Opt-in WebGPU device-level allocation ledger (`vramLedger` on `getTelemetry()`). */
  trackVram?: boolean;
  onPick?: (hit: PickHit | null) => void;
  onAovChange?: (mode: AOVModeName) => void;
  onBackendSelected?: (backend: ViewerBackend, capabilities: ViewerCapabilities) => void;
  onTick?: (dt: number, elapsedSec: number, viewer: ViewerHandle) => void;
  onDeviceLost?: (info: { reason?: string; message?: string }) => void;
  onDeviceRestored?: (info?: { device?: GPUDevice; lostCount?: number; invalidateTextures?: boolean }) => void;
  onDeviceLostPermanent?: (error: Error) => void;
}

export interface ViewInput {
  /** `[x, y, width, height]` from 0 to 1, from the top left corner of the canvas. */
  rect: readonly [number, number, number, number];
  /** Left out: the main camera, which the pointer moves. */
  camera?: CameraPose;
}

export interface MsdfFontSource {
  /** Parsed or raw MSDF font metrics JSON (`msdf-bmfont-xml` / `msdf-atlas-gen` format). */
  metrics: Record<string, unknown>;
  /** Atlas image (`GPUTexture`, `ImageBitmap`, `HTMLCanvasElement`, or RGBA `Uint8Array`). */
  atlas?: unknown;
}

export interface AddTextOptions {
  pos?: Vec3Input;
  rot?: Vec3Input | null;
  quat?: readonly [number, number, number, number] | Float32Array | null;
  scale?: number | Vec3Input;
  fontSize?: number;
  color?: ColorInput;
  opacity?: number;
  outlineWidth?: number;
  outlineColor?: ColorInput;
  shadowOffset?: readonly [number, number] | null;
  shadowColor?: ColorInput;
  shadowOpacity?: number;
  maxWidth?: number | null;
  align?: 'left' | 'center' | 'right';
  anchorX?: 'left' | 'center' | 'right';
  anchorY?: 'top' | 'middle' | 'bottom' | 'baseline';
  lineHeight?: number;
  letterSpacing?: number;
  billboard?: boolean;
  sizeAttenuation?: boolean;
  depthTest?: boolean;
  visible?: boolean;
  /** CSS font family string for runtime Unicode SDF atlas, or `{ metrics, atlas }` for a custom MSDF atlas. */
  font?: string | MsdfFontSource | null;
}

export interface TextHandle {
  readonly id: string;
  setText(text: string): void;
  setStyle(patch?: Partial<AddTextOptions>): void;
  setTransform(transform?: { pos?: Vec3Input; rot?: Vec3Input; quat?: readonly [number, number, number, number] | Float32Array; scale?: number | Vec3Input }): void;
  setVisible(visible: boolean): void;
  getBounds(): Bounds;
  getGlyphCount(): number;
  dispose(): void;
}

export type TransformGizmoMode = 'translate' | 'rotate' | 'scale';
export type TransformGizmoSpace = 'world' | 'local';
export type TransformGizmoAxis = 'X' | 'Y' | 'Z' | 'XY' | 'YZ' | 'XZ' | 'XYZ';

export interface TransformGizmoChangeEvent {
  id: string;
  pos: Vec3;
  quat: [number, number, number, number];
  scale: Vec3;
  axis: TransformGizmoAxis;
  mode: TransformGizmoMode;
}

export interface TransformGizmoDragEvent {
  ids: string[];
  axis: TransformGizmoAxis;
  mode: TransformGizmoMode;
}

export interface TransformGizmoOptions {
  mode?: TransformGizmoMode;
  space?: TransformGizmoSpace;
  size?: number;
  showX?: boolean;
  showY?: boolean;
  showZ?: boolean;
  translationSnap?: number | null;
  rotationSnap?: number | null;
  scaleSnap?: number | null;
  onChange?: (event: TransformGizmoChangeEvent) => void;
  onDragStart?: (event: TransformGizmoDragEvent) => void;
  onDragEnd?: (event: TransformGizmoDragEvent) => void;
}

export interface TransformGizmoHandle {
  readonly mode: TransformGizmoMode;
  readonly space: TransformGizmoSpace;
  readonly size: number;
  readonly attached: string[];
  readonly attachedId: string | null;
  readonly hoveredAxis: TransformGizmoAxis | null;
  readonly dragging: boolean;
  readonly visible: boolean;
  attach(idOrIds: string | readonly string[] | null): void;
  detach(): void;
  setMode(mode: TransformGizmoMode): void;
  setSpace(space: TransformGizmoSpace): void;
  setSize(size: number): void;
  setSnap(snaps?: { translate?: number | null; translationSnap?: number | null; rotate?: number | null; rotationSnap?: number | null; scale?: number | null; scaleSnap?: number | null }): void;
  update(): void;
  hitTestRay(rayOrigin: Vec3Input, rayDir: Vec3Input): TransformGizmoAxis | null;
  screenRay(clientX: number, clientY: number): { origin: Vec3; dir: Vec3 };
  startDrag(rayOrigin: Vec3Input, rayDir: Vec3Input, axisOverride?: TransformGizmoAxis | null): boolean;
  updateDrag(rayOrigin: Vec3Input, rayDir: Vec3Input): boolean;
  endDrag(): boolean;
  dispose(): void;
}

/** Mounted interactive Gelatin viewer handle. */
export interface ViewerHandle extends SceneEdits {
  readonly backend: ViewerBackend;
  readonly canvas: HTMLCanvasElement;
  readonly renderer: WebGpuCinemaRenderer | WebGl2FallbackRenderer | Record<string, unknown>;
  capabilities(): ViewerCapabilities;
  /** Show another scene. Resolves to it, or to null when a later call took over. */
  setScene(sceneOrFactory: SceneSource | Promise<SceneSource> | SceneFactory, opts?: SetSceneOptions): Promise<RenderSceneInput | null>;
  /** Wait until material textures and all async GPU pipelines finish compiling. */
  whenReady(): Promise<void>;
  /** Wait until every picture of the materials is loaded. */
  whenTexturesReady(): Promise<void>;
  whenHdriReady(): Promise<HdriEnvironment | null>;
  setHDRI(source: HdriSource | null, opts?: HdriOptions): Promise<HdriEnvironment | null>;
  setTAA(enabled: boolean): Promise<void>;
  /** Configure or toggle Temporal Anti-Aliasing & Upsampling (WebGPU; resolves `null` on fallback backends). */
  setTAAU(enabled: boolean | object | null, opts?: object | null): Promise<unknown>;
  /** Toggle compute pre-skinning for morph/skinned meshes with velocity buffers (WebGPU; resolves `null` on fallbacks). */
  setPreSkin(enabled?: boolean | object | null): Promise<unknown>;
  setSSR(enabled: boolean, strength?: number): Promise<void>;
  setShadows(enabled: boolean, strength?: number): Promise<void>;
  setShadows(enabled: 'vsm' | Record<string, unknown>): Promise<unknown>;
  resetTAA(): void;
  /** Reset temporal history buffers (TAA/TAAU, pre-skin, and strand previous positions) globally or for one `id`. */
  resetHistory(id?: string | number | null): boolean;
  /** Compact oversized GPU geometry slabs & external texture atlases after removals to reclaim peak VRAM. */
  compactMemory(opts?: { force?: boolean } | null): { compacted: boolean; freedBytes: number; freedMB: number };
  /** Add a GPU hair/fur/fiber strand system (WebGPU; resolves `null` on fallback backends). */
  addStrands(id: string, desc: object): Promise<unknown>;
  /** Patch material/shading/transform parameters on an existing strand system (WebGPU). */
  updateStrands(id: string, patch: object): boolean;
  /** Remove and destroy a GPU strand system by `id` (WebGPU). */
  removeStrands(id: string): boolean;
  /** Bind zero-copy GPU vertex/position buffers (`curBuf`, optional `prevBuf` for velocity) on a strand system (WebGPU). */
  setStrandBuffers(id: string, curBuf: GPUBuffer | Float32Array | ArrayBufferView, prevBuf?: GPUBuffer | Float32Array | ArrayBufferView | null): boolean;

  /** Add an object. False, after a warning, when the id is taken, the mesh is missing or the material is unknown. */
  add(object: RenderObjectInput): boolean;
  remove(ref: string | number): boolean;
  /** In-place GPU sub-buffer update for a scatter layer (`0` buffer reallocations; `GPURenderBundle` stays valid). */
  updateScatter(id: string | number, packedSubArray: ArrayBuffer | ArrayBufferView, recordOffset?: number): boolean;
  /** Stream vertex attribute patches in place (`cpuSkinned: true` skips GPU skinning on pre-deformed vertices). */
  updateMeshVertices(ref: string | number | MeshData, patch: MeshVertexPatch, opts?: UpdateMeshVerticesOptions & { cpuSkinned?: boolean }): boolean;
  /** Bind or hot-swap external 2D/3D/cube `GPUTextureView`s in `@group(2)` for a `defineMaterial({ textures })` material. */
  setMaterialTextures(ref: string | number, viewsMap: Record<string, MaterialExternalTextureBinding>): boolean;
  setLights(lights: readonly LightDesc[]): void;
  updateLights(lights: readonly LightDesc[]): void;
  updateLights(index: number, light: Partial<LightDesc>): boolean;
  /** Parts left out keep their value; naming a preset resets atmosphere keys while preserving active HDRI unless `hdri` is passed. */
  setEnvironment(env: EnvironmentInput | PresetName): void;
  /** Set a continuous 24-hour physical solar arc environment (`0..24`), preserving active HDRI unless overridden. */
  setTimeOfDay(hour: number, opts?: TimeOfDayOptions | null): ResolvedEnvironment | null;
  /** Configure live 3-cascade GPU JONSWAP/TMA iFFT ocean simulation (WebGPU; resolves `null` on fallback backends). */
  setOceanIfft(opts?: OceanIfftOptions | boolean | null): Promise<OceanIfftSimulation | null>;
  /** Toggle toroidal cascaded DDGI global illumination (`'ddgi'` | `'off'` | options; WebGPU-only, resolves `null` on WebGL 2/Software). */
  setGI(mode?: 'ddgi' | 'off' | boolean | Record<string, unknown> | null, opts?: Record<string, unknown>): Promise<unknown>;
  /** Toggle Virtual Shadow Maps (`true`/`false` or VSM config, WebGPU). */
  setVsm(opts?: boolean | Record<string, unknown> | null): Promise<unknown>;
  /** Toggle Runtime Virtual Texturing (`true`/`false` or RVT config, WebGPU). */
  setRvt(opts?: boolean | Record<string, unknown> | null): Promise<unknown>;
  /** Toggle orbital Hillaire planetary atmosphere (`true`/`false` or atmosphere parameters, WebGPU). */
  setPlanetAtmosphere(opts?: boolean | Record<string, unknown> | null): Promise<unknown>;
  /** Set projected OBB surface decals evaluated before PBR lighting across all surface routes (WebGPU; warns once on WebGL 2 / Software). */
  setDecals(list: readonly DecalDesc[] | readonly DecalEntry[] | null): Promise<unknown>;
  /** Bake a shore bathymetry distance/depth texture for breaking surf & shallow refraction (WebGPU; resolves `null` on fallbacks). */
  bakeShoreBathymetry(source: ShoreBathymetrySource, opts?: ShoreBathymetryOptions): Promise<ShoreBathymetryResult | null>;
  /** Return live GPU ocean spectrum/displacement/slope/foam/caustic/shore debug views (WebGPU; `null` on fallbacks). */
  getOceanDebugViews(): OceanDebugViews | null;
  setAOVMode(mode: AOVModeName | number): boolean;

  pickAt(x: number, y: number, opts?: PickOptions): Promise<PickHit>;

  /**
   * Draw lines through `points`, as an object of the scene. The same id again replaces them, and `remove(id)` takes them away.
   * Supports wide screen-space/world-space `RibbonLineDrawer` lines, per-vertex `colors`, dashes, and `depthTest: false` overlays.
   */
  drawLines(id: string, points: ReadonlyArray<Vec3Input> | NumericArray, opts?: DrawLinesOptions): boolean;
  drawLines(points: ReadonlyArray<Vec3Input> | NumericArray, opts?: DrawLinesOptions): string | false;
  /** Add or update a first-class attributed point cloud (`PointCloudDrawer`). */
  drawPoints(pointsOrOpts: Float32Array | readonly Vec3Input[] | DrawPointsOptions, opts?: DrawPointsOptions): string;
  /** Add or update a first-class camera-facing billboard sprite (`SpriteDrawer`). */
  addSprite(id: string, opts?: AddSpriteOptions): string;
  /** Set up to 6 scene-wide world-space clip planes (Float64 RTE shifted automatically). */
  setClipPlanes(planes: readonly ClipPlaneInput[] | null): void;
  /** Capture a 6-face right-handed cubemap at `position` with optional GPU FIS GGX PMREM and L2 SH projection (WebGPU). */
  renderToCubemap(position: Vec3Input, timeSec?: number, opts?: RenderToCubemapOptions): GpuCubemapHandle | null;
  /** Configure surface-shader Heitz LTC area lights (`rect`/`disk`/`tube`, up to 64 lights, soft local shadows on WebGPU; warns once on WebGL 2/software). */
  setAreaLights(list: readonly AreaLightDesc[] | readonly AreaLightEntry[] | { items: readonly AreaLightDesc[] } | null): Promise<unknown>;
  /** Configure and auto-bake live BPCEM local reflection probes (WebGPU). */
  setReflectionProbes(probes: readonly ReflectionProbeDesc[] | { items: readonly ReflectionProbeDesc[] } | null): Promise<unknown>;
  /** Re-bake all (or selected `ids`) active BPCEM local reflection probes on demand (WebGPU). */
  bakeReflectionProbes(ids?: readonly string[] | string | null): Promise<number>;
  /** Show several cameras in one canvas, drawn in order. An empty list shows the main camera alone. WebGPU and WebGL 2; software warns and returns false. */
  setViews(views: readonly ViewInput[] | null): boolean;
  /**
   * Draw what `camera` sees into a texture (single-target or multi-attachment MRT `colorAttachments[]`).
   */
  renderToTexture(camera: CameraPose, opts: RenderToTextureOptions & ({ gpuTexture: true } | { colorAttachments: readonly MrtColorAttachmentSpec[] })): GpuRenderToTextureHandle | ExternalTextureSource | null;
  renderToTexture(camera: CameraPose, opts?: RenderToTextureOptions): ExternalTextureSource | GpuRenderToTextureHandle | null;
  runGpuBenchmark(frames?: number): Promise<GpuBenchmarkResult>;

  // For custom passes. On WebGL 2 and software they warn and return null, false or nothing.
  registerShadowBounds: WebGpuCinemaRenderer['registerShadowBounds'];
  unregisterShadowBounds: WebGpuCinemaRenderer['unregisterShadowBounds'];
  /** Mark cached sun shadow maps dirty so the next frame re-renders them (useful with `shadowAutoUpdate: false`). */
  invalidateSunShadow(): void;
  requestDepthResolve(enable?: boolean): void;
  getResolvedDepthView(): GPUTextureView | null;
  getPrevViewProj(): Float32Array | null;
  hasValidPrevDepth(): boolean;
  /** Return the active 64-bit sector-quantized floating-origin controller (WebGPU; `null` on fallback backends). */
  getFloatingOrigin(): FloatingOrigin64 | null;
  /** Return active Huge Worlds v1.4 subsystem handles and enable flags (`null` on fallback backends). */
  getWorldSubsystems(): {
    ddgi: unknown;
    vsm: unknown;
    rvt: unknown;
    planetAtmo: unknown;
    ddgiActive: boolean;
    vsmActive: boolean;
    rvtActive: boolean;
    planetAtmoActive: boolean;
  } | null;
  getMainSceneBindGroupLayout(): GPUBindGroupLayout | null;
  getMainSceneBindGroup(): GPUBindGroup | null;
  getFrameBuffer(): GPUBuffer | null;
  getMsaaCount(): number;
  /** Active texture sampler anisotropy level (`4 | 8 | 16`, default `4` in 1.x). */
  getAnisotropy(): 4 | 8 | 16;
  /** Current configured sun shadow cascade count (`2 | 3 | 4` on WebGPU, `1` on WebGL 2). */
  getSunCascades(): 1 | 2 | 3 | 4;
  addComputePass(passDef: CustomComputePassDesc): CustomComputePassHandle | null;
  addComputePass(id: string, passOpts: Omit<CustomComputePassDesc, 'id'>): CustomComputePassHandle | null;
  addRenderPass(passDef: CustomRenderPassDesc): CustomRenderPassHandle | null;
  addRenderPass(id: string, passOpts: Omit<CustomRenderPassDesc, 'id'>): CustomRenderPassHandle | null;
  addShadowPass(passDef: CustomShadowPassDesc): CustomShadowPassHandle | null;
  addShadowPass(id: string, passOpts: Omit<CustomShadowPassDesc, 'id'>): CustomShadowPassHandle | null;
  addPickPass(passDef: CustomPickPassDesc): CustomPickPassHandle | null;
  addPickPass(id: string, passOpts: Omit<CustomPickPassDesc, 'id'>): CustomPickPassHandle | null;
  removePickPass(id: string): void;
  removeCustomPass(id: string): void;
  clearCustomPasses(): void;

  /** Point the camera at the scene, at an object (its id or name), at given bounds, or at the scene with another padding. Null for an unknown object. */
  frame(what?: string | Bounds | RenderSceneInput | number | null, padding?: number): CameraState | null;
  getCamera(): CameraState;
  setCamera(pose: CameraPose, opts?: { immediate?: boolean; saveHome?: boolean }): CameraState | null;
  /** Smoothly fly the camera to `pose`; cleanly cancels on user pointer/wheel/key input, another `flyTo`/`setCamera`, or `dispose()`. */
  flyTo(pose: CameraPose, opts?: FlyToOptions): Promise<FlyToResult>;
  getTelemetry(): ViewerTelemetry;
  /** Move the clock by `seconds`, run `onTick` and draw. `rendered` is false when no frame was drawn. */
  advance(seconds?: number, opts?: AdvanceOptions): Promise<AdvanceResult>;
  /** Where a world point, or an object given by id, name or pick id, is on screen. */
  project(objectOrPoint: string | number | Vec3Input, opts?: ProjectOptions): ProjectResult;
  /** Draw a frame and describe it: objects, coverage, warnings and load errors. With `setViews`, as the first view shows them. */
  inspect(opts?: InspectOptions): InspectResult;
  /** A picture of what is shown. One drawn in software shows the main camera only. Rejects after `dispose()`. */
  capturePNG(opts?: CapturePngOptions): Promise<CapturedPng>;
  getDrsScale(): number;
  setDrsEnabled(enabled: boolean): void;
  /** Pause or resume the viewer's internal `requestAnimationFrame` loop (useful for deterministic headless/benchmark loops). */
  setAutoRender?(enabled: boolean): void;
  /** Enable or pause OrbitCameraController pointer/wheel/key listeners without disposing the camera. */
  setOrbitEnabled(enabled: boolean): boolean;
  /** Return whether OrbitCameraController input listeners are currently active. */
  getOrbitEnabled(): boolean;
  /** Set explicit per-object render sort order (lower draws first; default `0`). */
  setRenderOrder(ref: string | number, renderOrder: number): boolean;
  /** Set 32-bit visibility/pick/shadow layer bitmask for an object (default `1`). */
  setLayerMask(ref: string | number, layerMask: number): boolean;
  /** Set 32-bit camera visibility/pick layer bitmask (default `1`). */
  setCameraLayerMask(layerMask: number): number;
  /** Return active 32-bit camera visibility layer bitmask. */
  getCameraLayerMask(): number;
  /** Highlight selected scene object IDs with a JFA outline + X-ray occluded silhouette pass. */
  setSelection(ids: string | readonly string[] | Set<string> | null, opts?: SelectionHighlightOptions | null): boolean | Promise<Set<string> | null>;
  /** Create a live zero-copy video (`GPUExternalTexture`) or dynamic canvas texture handle (WebGPU). */
  createExternalTexture(source: unknown, opts?: ExternalTextureOptions): Promise<ExternalTextureHandle | null> | null;
  /** Stream a modified canvas, video frame, or material texture slice in-place with zero atlas rebuilds. */
  updateTexture(targetOrSource?: unknown, slot?: string | null): boolean | Promise<boolean>;
  /** Create a standalone gimbal-lock-free planar reflection target (WebGPU). */
  createPlanarReflection(opts?: PlanarMirrorOptions): Promise<PlanarMirrorHandle | null>;
  /** Create and attach a live Fresnel/roughness planar mirror surface to the scene (WebGPU). */
  addPlanarMirror(id: string, opts?: PlanarMirrorOptions): Promise<PlanarMirrorHandle | null>;
  /** Add a lazy-loaded crisp world-space MSDF / runtime Unicode SDF text label (`0 B` in eager `/viewer`). */
  addText(id: string, text: string, opts?: AddTextOptions): Promise<TextHandle | null>;
  /** Create a lazy-loaded interactive 3D Translate/Rotate/Scale gizmo (`0 B` in eager `/viewer`). */
  createTransformGizmo(opts?: TransformGizmoOptions): Promise<TransformGizmoHandle | null>;
  /** Switch runtime MSAA sample count (`1 | 4`) on WebGPU, rebuilding targets and custom passes cleanly. */
  setMsaaCount(count: 1 | 4): number;
  /** Switch runtime texture sampler anisotropy (`4 | 8 | 16`, default `4` in 1.x; recommended: `16` on desktop, `8` on medium, `4` on mobile). */
  setAnisotropy(level: 4 | 8 | 16): 4 | 8 | 16;
  /** Update the automatic sun shadow cascade count (`2 | 3 | 4`) at runtime on WebGPU (four 4096 maps at 16 bits use 128 MiB). */
  setSunCascades(count: 2 | 3 | 4): 1 | 2 | 3 | 4;
  /** Return the active top-down sky-visibility shade map for scattered ground layers, or `null`. */
  getScatterSkyMap(): ScatterSkyMap | null;
  /** Bind or clear (`null`) a baked top-down sky-visibility shade map for scattered ground layers across WebGPU, WebGL 2, and Software. */
  setScatterSkyMap(map: ScatterSkyMap | null): Promise<ScatterSkyMap | null>;
  /** Lazily bake a top-down sky-visibility shade map from the current scene's opaque occluders and bind it to scatter layers (suited for ground cover / grass; opt tall crowns out via `receiveSkyMap: false`). */
  bakeScatterSkyMap(opts?: BakeScatterSkyMapOptions): Promise<ScatterSkyMap | null>;
  /** Return the shared `queue.onSubmittedWorkDone()` promise for the most recently submitted GPU frame. */
  getLastSubmissionPromise(): Promise<void>;
  /** Lightweight GPU/CPU timing snapshot without computing a VRAM breakdown or `vramLedger.snapshot()`. Pass `{ drain: true }` to consume queued completed timestamp samples. */
  getTimings(opts?: { drain?: boolean }): GpuTimingsSnapshot;
  /** Lazy-loaded static multi-bounce vertex radiosity baker (GPU compute on WebGPU, CPU on WebGL 2 / Software). */
  bakeLighting(opts?: import('./bake.js').BakeLightingOptions): Promise<import('./bake.js').BakedLightingResult | null>;
  /** Lazy-loaded static surface masks baker (`sceneAO`, `contactProximity`, `rainShelter`; GPU on WebGPU, CPU on WebGL 2 / Software). */
  bakeSurfaceMasks(opts?: import('./bake.js').BakeSurfaceMasksOptions): Promise<import('./bake.js').BakedSurfaceMasksResult | null>;
  /** Switch or blend baked sun-bounce layers without re-baking. */
  setBakedSunLayer(opts?: import('./bake.js').BakedSunLayerOptions): Promise<import('./bake.js').AppliedBakedLightingResult | null>;
  dispose(): void;
}

/** `<gelatin-viewer>` element. `src` is a scene or a planner document as JSON/IR. */
export interface GelatinViewerElement extends HTMLElement {
  readonly viewer: ViewerHandle | null;
  setScene(sceneOrFactory: SceneSource | Promise<SceneSource> | SceneFactory, opts?: SetSceneOptions): Promise<RenderSceneInput | null>;
  setEnvironment(env: EnvironmentInput | PresetName): void;
  setCamera(pose: CameraPose, opts?: { immediate?: boolean; saveHome?: boolean }): CameraState | null;
  setAOVMode(mode: AOVModeName | number): boolean;
  frame(what?: string | Bounds | RenderSceneInput | number | null, padding?: number): CameraState | null;
  capturePNG(opts?: CapturePngOptions): Promise<CapturedPng>;
}

export interface RenderSoftwareOptions {
  width?: number;
  height?: number;
  aov?: AOVModeName;
  environment?: EnvironmentInput | PresetName | null;
  time?: number;
  layerMask?: number;
  toneMapping?: ToneMappingMode;
  /** Optional baked top-down sky-visibility shade map applied to scattered ground layers (overrides `scene.scatterSkyMap` when provided). */
  scatterSkyMap?: ScatterSkyMap | null;
}

export interface SoftwareRenderStats {
  width: number;
  height: number;
  aov: AOVModeName;
  trianglesSubmitted: number;
  trianglesCulled: number;
  trianglesRasterized: number;
  pixelsShaded: number;
  renderTimeMs: number;
}

export interface SoftwareRenderResult {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  depth: Float32Array;
  pickIds: Uint32Array & { width?: number; height?: number };
  normals: Float32Array;
  idMap: Map<number, { id: string; name: string; layer: RenderLayer; objectIndex: number }>;
  camera: CameraState;
  stats: SoftwareRenderStats;
}

export interface CoverageAnalysisOptions {
  width?: number;
  height?: number;
  tinyThresholdPercent?: number;
}

export interface CoverageObjectReport {
  id: string;
  pickId: number;
  pixels: number;
  percent: number;
  coverage: number;
  visible: boolean;
  occluded: boolean;
  tiny: boolean;
  clipped: boolean;
  clippedEdges: Array<'left' | 'right' | 'top' | 'bottom'>;
  bbox: { minX: number; minY: number; maxX: number; maxY: number } | null;
  bounds: { minX: number; minY: number; maxX: number; maxY: number; width: number; height: number } | null;
}

export interface CoverageReport {
  totalPixels: number;
  coveredPixels: number;
  backgroundPixels: number;
  sceneCoveragePercent: number;
  backgroundPercent: number;
  objects: CoverageObjectReport[];
  byId: Record<string, CoverageObjectReport>;
}

/** Numbers of the last frame of a fallback, with the names that `GpuTelemetry` gives them. */
export interface FallbackTelemetry {
  backend: 'webgl2' | 'software';
  width: number;
  height: number;
  fps: number | null;
  frameMsP50: number | null;
  frameMsP95: number | null;
  cpuSubmitMs: number;
  drawCalls: number;
  triangles: number;
  totalInstances: number;
  readonly culledInstances?: number;
  aovMode: AOVModeName;
  deviceLost: boolean;
}

/** What `viewer.renderer` is on WebGL 2. What it does not draw is named once in a warning. */
export interface WebGl2FallbackRenderer extends SceneEdits {
  canvas: HTMLCanvasElement | null;
  backend: 'webgl2';
  width: number;
  height: number;

  init(canvas?: HTMLCanvasElement | null, opts?: Record<string, unknown>): Promise<this>;
  readonly deviceLost: boolean;
  readonly lightCount: number;
  capabilities(): Record<string, unknown>;
  setScene(scene: SceneSource): void;
  whenReady(): Promise<void>;
  whenTexturesReady(): Promise<void>;
  whenHdriReady(): Promise<unknown>;
  setHDRI(source: HdriSource | null, opts?: HdriOptions & { mipCount?: number }): Promise<unknown>;
  getScatterSkyMap(): ScatterSkyMap | null;
  setScatterSkyMap(map: ScatterSkyMap | null): Promise<ScatterSkyMap | null>;
  bakeScatterSkyMap(opts?: BakeScatterSkyMapOptions): Promise<ScatterSkyMap | null>;
  /** What could not be loaded since the last `setScene`. */
  getLoadErrors(): GpuLoadError[];
  /** Add a copy of `object`. False, with a warning that says why, when it cannot be added. */
  addObject(object: RenderObjectInput): boolean;
  removeObject(ref: string | number): boolean;
  setLights(lights?: readonly LightDesc[]): void;
  updateLights(lights: readonly LightDesc[]): void;
  updateLights(index: number, light: Partial<LightDesc>): boolean;
  updateLight(index: number, light: Partial<LightDesc>): boolean;
  /** Whether the sun's shadows reached this point in the last frame; null without a frame or a sun shadow. */
  isInShadowRange(point: Vec3Input): boolean | null;
  setEnvironment(env: EnvironmentInput | PresetName): void;
  setAOVMode(mode: AOVModeName | number): boolean;
  setToneMapping?(mode?: ToneMappingMode): boolean;
  setRenderOrder(ref: string | number, renderOrder: number): boolean;
  setLayerMask(ref: string | number, layerMask: number): boolean;
  setCameraLayerMask(layerMask: number): number;
  getCameraLayerMask(): number;
  setSelection(ids: readonly (string | number)[] | null, opts?: Record<string, unknown> | null): boolean;
  updateMeshVertices(ref: string | number | MeshData, patch: MeshVertexPatch, opts?: UpdateMeshVerticesOptions & { cpuSkinned?: boolean }): boolean;
  setMaterialTextures(ref: string | number, viewsMap: Record<string, MaterialExternalTextureBinding | ExternalTextureSource | null>): boolean;
  updateTexture(target?: unknown, slot?: string): boolean;
  resize(width: number, height: number, dpr?: number): void;
  render(camera: RenderCameraInput, timeSec?: number, opts?: { viewport?: readonly [number, number, number, number]; clear?: boolean }): boolean;
  pickAt(x: number, y: number, camera?: RenderCameraInput | null, opts?: { layerMask?: number }): Promise<PickHit>;
  getTelemetry(): FallbackTelemetry;
  dispose(): void;
}

/** Mount a unified Gelatin viewer into a container element or CSS selector (WebGPU -> WebGL 2 -> Software). */
export declare function mountViewer(
  container: HTMLElement | HTMLCanvasElement | string,
  sceneOrFactory?: SceneSource | Promise<SceneSource> | SceneFactory,
  opts?: MountViewerOptions,
): Promise<ViewerHandle>;

/** Register the `<gelatin-viewer>` Shadow-DOM Custom Element (safe no-op in SSR/Node). */
export declare function defineGelatinElement(tagName?: string): (new () => GelatinViewerElement) | null;
