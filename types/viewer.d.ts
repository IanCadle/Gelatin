/**
 * @module @gelatin/engine/viewer
 * Unified interactive 3D viewer (`mountViewer`), `<gelatin-viewer>` Shadow-DOM Custom Element,
 * accessible `OrbitCameraController`, WebGL 2 fallback renderer, and zero-GPU deterministic
 * software rasterizer (`renderSoftware`, `analyzeCoverage`, `encodePNG`).
 */

import type { Bounds, MeshData, NumericArray, RenderLayer, TransformTRS, Vec2, Vec3, Vec3Input, Vec4 } from './core.js';
import type {
  AOVModeName,
  CustomComputePassDesc,
  CustomComputePassHandle,
  CustomPickPassDesc,
  CustomPickPassHandle,
  CustomRenderPassDesc,
  CustomRenderPassHandle,
  CustomShadowPassDesc,
  CustomShadowPassHandle,
  EnvironmentConfig,
  EnvironmentPreset,
  EnvironmentPresetName,
  ExternalTextureSource,
  GpuBenchmarkResult,
  GpuLoadError,
  HdriEnvironment,
  HdriSource,
  LightDesc,
  PbrMaterialDesc,
  RenderCameraInput,
  RenderSceneInput,
  WebGpuCinemaRenderer,
} from './gpu.js';

export type ViewerBackend = 'webgpu' | 'webgl2' | 'software';
export type ViewerQuality = 'mobile' | 'low' | 'medium' | 'high' | 'cinema';

export declare const AOV_HOTKEY_MODES: readonly AOVModeName[];
export declare const ENVIRONMENT_PRESETS: Readonly<Record<EnvironmentPresetName, EnvironmentPreset>>;
export declare const WEBGL2_AOV_MODES: Readonly<Record<AOVModeName, number>>;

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
  frustumPlanes: Vec4[];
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
}

export interface OrbitCameraCallbacks {
  onChange?: (controller: OrbitCameraController) => void;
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
    opts?: { aspect?: number; yaw?: number; pitch?: number; animate?: boolean; saveHome?: boolean },
  ): CameraState;
  orbit(deltaYaw: number, deltaPitch: number): void;
  zoom(factor: number): void;
  pan(dxNorm: number, dyNorm: number): void;
  update(dt?: number): boolean;
  getCameraState(aspect?: number): CameraState;
  attach(element: HTMLElement | HTMLCanvasElement, callbacks?: OrbitCameraCallbacks): void;
  detach(): void;
  dispose(): void;
}

export interface PickHit {
  hit: boolean;
  pickId: number;
  id: string | null;
  objectId: string | null;
  name: string | null;
  layer: RenderLayer | null;
  objectIndex: number;
  isScatter?: boolean;
  instanceIndex?: number;
  depth?: number;
  normal?: Vec3;
  worldPos?: Vec3;
  x: number;
  y: number;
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

export interface ProjectOptions {
  space?: 'backing' | 'css';
}

export interface ProjectBBoxPx {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  width: number;
  height: number;
}

export interface ProjectResult {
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
  inShadowRange: boolean;
}

export interface InspectResult {
  backend: ViewerBackend;
  width: number;
  height: number;
  dpr: number;
  time: number;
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
    frameMsP50: number;
    vramMB: number;
    fps: number;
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
  [key: string]: unknown;
}

export interface ViewerTelemetry {
  backend: ViewerBackend;
  quality: ViewerQuality;
  aovMode: AOVModeName;
  width: number;
  height: number;
  dpr: number;
  paused: boolean;
  reducedMotion: boolean;
  drawCalls?: number;
  triangles?: number;
  frameTimeMs?: number;
  fps?: number;
  [key: string]: unknown;
}

export interface CapturePngOptions {
  width?: number;
  height?: number;
  aov?: AOVModeName;
  useSoftware?: boolean;
}

export interface SetSceneOptions {
  autoFrame?: boolean;
  padding?: number;
}

export type SceneFactory = (viewer: ViewerHandle) => RenderSceneInput | Promise<RenderSceneInput>;

export interface MountViewerOptions {
  preferredBackend?: 'auto' | ViewerBackend;
  strictBackend?: boolean;
  quality?: ViewerQuality;
  maxDpr?: number;
  shadowSize?: number;
  softwareMaxDim?: number;
  environment?: EnvironmentConfig | EnvironmentPresetName;
  aov?: AOVModeName;
  antialias?: boolean;
  msaa?: 1 | 4;
  ssao?: boolean;
  ssgi?: boolean;
  ssr?: boolean;
  taa?: boolean;
  shadows?: boolean;
  pbrTexSize?: 128 | 256 | 512;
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
  picking?: boolean;
  onPick?: (hit: PickHit | null) => void;
  onAovChange?: (mode: AOVModeName) => void;
  onBackendSelected?: (backend: ViewerBackend, capabilities: ViewerCapabilities) => void;
  onTick?: (dt: number, elapsedSec: number, viewer: ViewerHandle) => void;
  onDeviceLost?: (info: { reason?: string; message?: string }) => void;
  onDeviceRestored?: () => void;
}

/** Mounted interactive Gelatin 4 viewer handle. */
export interface ViewerHandle {
  readonly backend: ViewerBackend;
  readonly canvas: HTMLCanvasElement;
  readonly renderer: WebGpuCinemaRenderer | WebGl2FallbackRenderer | Record<string, unknown>;
  capabilities(): ViewerCapabilities;
  setScene(sceneOrFactory: RenderSceneInput | SceneFactory | null, opts?: SetSceneOptions): Promise<RenderSceneInput | null>;
  /** Wait until all asynchronous external material texture uploads have finished. */
  whenTexturesReady(): Promise<void>;
  whenHdriReady(): Promise<HdriEnvironment | null>;
  setHDRI(source: HdriSource | null, opts?: { intensity?: number; rotation?: number; background?: boolean; hdriIntensity?: number; hdriRotation?: number; hdriBackground?: boolean; size?: number }): Promise<HdriEnvironment | null>;
  setTAA(enabled: boolean): Promise<void>;
  setSSR(enabled: boolean, strength?: number): Promise<void>;
  resetTAA(): void;
  expandShadowBounds(center: Vec3Input, radius: number): void;
  requestDepthResolve(enable?: boolean): void;
  getResolvedDepthView(): GPUTextureView | null;
  getPrevViewProj(): Float32Array | null;
  hasValidPrevDepth(): boolean;
  /** Return the WebGPU main scene bind group layout (null on WebGL 2 / software). */
  getMainSceneBindGroupLayout(): GPUBindGroupLayout | null;
  /** Return the WebGPU main scene bind group (null on WebGL 2 / software). */
  getMainSceneBindGroup(): GPUBindGroup | null;
  /** Return the WebGPU frame uniform buffer (null on WebGL 2 / software). */
  getFrameBuffer(): GPUBuffer | null;
  /** Return active MSAA sample count (`1` or `4`). */
  getMsaaCount(): number;
  updateMaterial(idOrIndex: string | number, patch: Partial<PbrMaterialDesc>): boolean;
  setUniform(matIdOrIndex: string | number, nameOrMap: string | Record<string, number | readonly number[] | boolean>, value?: number | readonly number[] | boolean): boolean;
  updateTransform(idOrIndex: string | number, transformOrMatrix: TransformTRS | NumericArray): boolean;
  updateObjectTransform(idOrIndex: string | number, transformOrMatrix: TransformTRS | NumericArray): boolean;
  add(object: NonNullable<RenderSceneInput['objects']>[number]): boolean;
  addObject(object: NonNullable<RenderSceneInput['objects']>[number]): boolean;
  remove(idOrIndex: string | number): boolean;
  removeObject(idOrIndex: string | number): boolean;
  setVisible(idOrIndex: string | number, visible: boolean): boolean;
  setMesh(idOrIndex: string | number, mesh: MeshData): boolean;
  updateMesh(idOrIndex: string | number, mesh: MeshData): boolean;
  setTexture(matIdOrIndex: string | number, slotOrSrc: string | ExternalTextureSource | null, maybeSrc?: ExternalTextureSource | null): boolean;
  updateTexture(matIdOrIndex: string | number, slotOrSrc: string | ExternalTextureSource | null, maybeSrc?: ExternalTextureSource | null): boolean;
  pickAt(x: number, y: number, opts?: ProjectOptions): Promise<PickHit>;
  pick(x: number, y: number, opts?: ProjectOptions): Promise<PickHit>;
  setLights(lights: readonly LightDesc[]): void;
  updateLights(lights: readonly LightDesc[]): void;
  updateLights(index: number, lightDesc: Partial<LightDesc>): void;
  updateSkinMatrices(skinIndex: number, jointMatricesFloat32: NumericArray): boolean;
  updateMorphWeights(objectIndex: number, weights: NumericArray): boolean;
  runGpuBenchmark(frames?: number): Promise<GpuBenchmarkResult>;
  setEnvironment(envPatch: EnvironmentConfig | EnvironmentPresetName): void;
  setAOVMode(mode: AOVModeName | number): void;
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
  frame(boundsOrPadding?: Bounds | RenderSceneInput | number | null, padding?: number): CameraState | null;
  getCamera(): CameraState;
  setCamera(pose: CameraPose, opts?: { immediate?: boolean; saveHome?: boolean }): CameraState | null;
  getTelemetry(): ViewerTelemetry;
  /** Advance deterministic viewer clock by `seconds`, invoke `onTick`, and force-render a frame. */
  advance(seconds?: number, opts?: AdvanceOptions): Promise<AdvanceResult>;
  /** Project a world-space `[x, y, z]` point or semantic object ID/index to backing or CSS screen pixels. */
  project(idOrPoint: string | number | Vec3Input, opts?: ProjectOptions): ProjectResult;
  /** Return a structured GPU-truth diagnostic snapshot of objects, coverage, warnings, and load errors. */
  inspect(opts?: InspectOptions): InspectResult;
  capturePNG(opts?: CapturePngOptions): Promise<Uint8Array>;
  dispose(): void;
}

/** `<gelatin-viewer>` Shadow-DOM Custom Element interface. */
export interface GelatinViewerElement extends HTMLElement {
  readonly viewer: ViewerHandle | null;
  setScene(sceneOrFactory: RenderSceneInput | SceneFactory | null, opts?: SetSceneOptions): Promise<RenderSceneInput | null>;
  setEnvironment(envPatch: EnvironmentConfig | EnvironmentPresetName): void;
  setCamera(pose: CameraPose, opts?: { immediate?: boolean; saveHome?: boolean }): CameraState | null;
  setAOVMode(mode: AOVModeName | number): void;
  frame(boundsOrPadding?: Bounds | RenderSceneInput | number | null, padding?: number): CameraState | null;
  capturePNG(opts?: CapturePngOptions): Promise<Uint8Array>;
}

export interface RenderSoftwareOptions {
  width?: number;
  height?: number;
  aov?: AOVModeName;
  environment?: EnvironmentConfig | EnvironmentPresetName | null;
  time?: number;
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

/** WebGL 2 fallback renderer supporting PBR, custom `defineMaterial()` GLSL 300 es, shadows, and AOVs. */
export declare class WebGl2FallbackRenderer {
  canvas: HTMLCanvasElement | null;
  backend: 'webgl2';
  width: number;
  height: number;

  constructor(canvasOrOpts?: HTMLCanvasElement | Record<string, unknown> | null, opts?: Record<string, unknown>);
  init(canvas?: HTMLCanvasElement | null, opts?: Record<string, unknown>): Promise<this>;
  capabilities(): Record<string, unknown>;
  setScene(scene: RenderSceneInput | null): void;
  whenTexturesReady(): Promise<void>;
  whenHdriReady(): Promise<HdriEnvironment | null>;
  setHDRI(source: HdriSource | null, opts?: { intensity?: number; rotation?: number; background?: boolean; hdriIntensity?: number; hdriRotation?: number; hdriBackground?: boolean; size?: number }): Promise<HdriEnvironment | null>;
  setTAA(enabled: boolean): Promise<void>;
  setSSR(enabled: boolean, strength?: number): Promise<void>;
  resetTAA(): void;
  expandShadowBounds(center: Vec3Input, radius: number): void;
  requestDepthResolve(enable?: boolean): void;
  getResolvedDepthView(): GPUTextureView | null;
  getPrevViewProj(): Float32Array | null;
  hasValidPrevDepth(): boolean;
  updateMaterial(idOrIndex: string | number, patch: Partial<PbrMaterialDesc>): boolean;
  setUniform(matIdOrIndex: string | number, nameOrMap: string | Record<string, number | readonly number[] | boolean>, value?: number | readonly number[] | boolean): boolean;
  updateTransform(idOrIndex: string | number, transformOrMatrix: TransformTRS | NumericArray): boolean;
  updateObjectTransform(idOrIndex: string | number, transformOrMatrix: TransformTRS | NumericArray): boolean;
  setVisible(idOrIndex: string | number, visible: boolean): boolean;
  addObject(obj: NonNullable<RenderSceneInput['objects']>[number]): number;
  removeObject(idOrIndex: string | number): boolean;
  updateMesh(idOrIndex: string | number, mesh: MeshData): boolean;
  setMesh(idOrIndex: string | number, mesh: MeshData): boolean;
  updateTexture(matIdOrIndex: string | number, slotOrSrc: string | ExternalTextureSource | null, maybeSrc?: ExternalTextureSource | null): boolean;
  setTexture(matIdOrIndex: string | number, slotOrSrc: string | ExternalTextureSource | null, maybeSrc?: ExternalTextureSource | null): boolean;
  setLights(lights?: readonly LightDesc[]): void;
  updateLights(lightsOrIdx?: readonly LightDesc[] | number, maybeDesc?: Partial<LightDesc>): void;
  updateSkinMatrices(skinOrMeshIndex: number, jointMatrices: NumericArray): boolean;
  updateMorphWeights(objectIndex: number, weights: NumericArray): boolean;
  setEnvironment(envPatch: EnvironmentConfig | EnvironmentPresetName): void;
  setAOVMode(mode: AOVModeName | number): void;
  resize(width: number, height: number, dpr?: number): void;
  render(camera: RenderCameraInput, timeSec?: number): boolean;
  pickAt(x: number, y: number, camera?: RenderCameraInput | null): Promise<PickHit>;
  getTelemetry(): Record<string, unknown>;
  dispose(): void;
}

/** Mount a unified Gelatin 4 viewer into a container element or CSS selector (WebGPU -> WebGL 2 -> Software). */
export declare function mountViewer(
  container: HTMLElement | HTMLCanvasElement | string,
  sceneOrFactory?: RenderSceneInput | SceneFactory | null,
  opts?: MountViewerOptions,
): Promise<ViewerHandle>;

/** Register the `<gelatin-viewer>` Shadow-DOM Custom Element (safe no-op in SSR/Node). */
export declare function defineGelatinElement(tagName?: string): (new () => GelatinViewerElement) | null;

export declare function extractFrustumPlanes(m: NumericArray): Vec4[];
export declare function resolveBounds(input: Bounds | MeshData | RenderSceneInput | readonly unknown[] | null | undefined): Bounds;
export interface NormalizedEnvironment extends Required<Omit<EnvironmentPreset, 'preset' | 'sunDirection' | 'sunDir' | 'fogColor' | 'windStrength' | 'cyclorama'>> {
  preset: EnvironmentPresetName;
  sunDirection: Vec3;
  sunDir: Vec3;
  fogColor: Vec3;
  windStrength: number;
  cyclorama: boolean;
}

export declare function normalizeEnvironment(envInput?: EnvironmentConfig | EnvironmentPresetName, currentBase?: NormalizedEnvironment | null): NormalizedEnvironment;
export declare function normalizeMaterial(matInput?: PbrMaterialDesc, layerHint?: RenderLayer): Record<string, unknown>;

/** Deterministic zero-GPU CPU software rasterizer for offline verification, stills, and AI visual checks. */
export declare function renderSoftware(
  scene: RenderSceneInput | null,
  camera?: RenderCameraInput | CameraState | null,
  opts?: RenderSoftwareOptions,
): SoftwareRenderResult;

/** Compute per-object viewport pixel coverage, occlusion, and edge-clipping diagnostics from `pickIds`. */
export declare function analyzeCoverage(
  pickIds: Uint32Array,
  idMap?: Map<number, unknown> | RenderSceneInput | readonly unknown[] | Record<string, unknown> | null,
  opts?: CoverageAnalysisOptions,
): CoverageReport;

/** Zero-dependency RGBA PNG encoder returning a valid PNG byte stream (`Uint8Array`). */
export declare function encodePNG(rgba: Uint8ClampedArray | Uint8Array | readonly number[], width: number, height: number): Uint8Array;
