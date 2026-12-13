/**
 * @module @gelatin/engine/viewer
 * Unified interactive 3D viewer (`mountViewer`), `<gelatin-viewer>` Shadow-DOM Custom Element,
 * accessible `OrbitCameraController`, WebGL 2 fallback renderer, and zero-GPU deterministic
 * software rasterizer (`renderSoftware`, `analyzeCoverage`, `encodePNG`).
 */

import type { Bounds, MeshData, NumericArray, RenderLayer, TransformTRS, Vec3, Vec4 } from './core.js';
import type {
  AOVModeName,
  CustomComputePassDesc,
  CustomComputePassHandle,
  CustomRenderPassDesc,
  CustomRenderPassHandle,
  CustomShadowPassDesc,
  CustomShadowPassHandle,
  EnvironmentConfig,
  EnvironmentPreset,
  EnvironmentPresetName,
  GpuBenchmarkResult,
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
  eye?: Vec3;
  target?: Vec3;
  up?: Vec3;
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
  lookAt(eye: Vec3, target?: Vec3, up?: Vec3, opts?: { immediate?: boolean; saveHome?: boolean }): void;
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
  pickId: number;
  id: string;
  name?: string;
  layer?: RenderLayer;
  objectIndex: number;
  depth?: number;
  normal?: Vec3;
  x: number;
  y: number;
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
  onPick?: (hit: PickHit | null) => void;
  onAovChange?: (mode: AOVModeName) => void;
  onBackendSelected?: (backend: ViewerBackend, capabilities: ViewerCapabilities) => void;
  onTick?: (dt: number, elapsedSec: number, viewer: ViewerHandle) => void;
}

/** Mounted interactive Gelatin 4 viewer handle. */
export interface ViewerHandle {
  readonly backend: ViewerBackend;
  readonly canvas: HTMLCanvasElement;
  readonly renderer?: WebGpuCinemaRenderer | WebGl2FallbackRenderer | unknown;
  capabilities(): ViewerCapabilities;
  setScene(sceneOrFactory: RenderSceneInput | SceneFactory | null, opts?: SetSceneOptions): Promise<RenderSceneInput | null>;
  /** Wait until all asynchronous external material texture uploads have finished. */
  whenTexturesReady(): Promise<void>;
  whenHdriReady(): Promise<HdriEnvironment | null>;
  setHDRI(source: HdriSource | null, opts?: { intensity?: number; rotation?: number; background?: boolean; hdriIntensity?: number; hdriRotation?: number; hdriBackground?: boolean; size?: number }): Promise<HdriEnvironment | null>;
  setTAA(enabled: boolean): Promise<void>;
  setSSR(enabled: boolean, strength?: number): Promise<void>;
  resetTAA(): void;
  expandShadowBounds(center: Vec3, radius: number): void;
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
  updateTransform(idOrIndex: string | number, transformOrMatrix: TransformTRS | NumericArray): boolean;
  updateObjectTransform(idOrIndex: string | number, transformOrMatrix: TransformTRS | NumericArray): boolean;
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
  removeCustomPass?(id: string): void;
  clearCustomPasses(): void;
  frame(boundsOrPadding?: Bounds | RenderSceneInput | number | null, padding?: number): CameraState | null;
  getCamera(): CameraState;
  setCamera(pose: CameraPose, opts?: { immediate?: boolean; saveHome?: boolean }): CameraState | null;
  getTelemetry(): ViewerTelemetry;
  capturePNG(opts?: CapturePngOptions): Promise<Uint8Array>;
  dispose(): void;
}

/** `<gelatin-viewer>` Shadow-DOM Custom Element interface. */
export interface GelatinViewerElement extends HTMLElement {
  readonly viewer: ViewerHandle | null;
  setScene(sceneOrFactory: RenderSceneInput | SceneFactory | null, opts?: SetSceneOptions): Promise<RenderSceneInput | null>;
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
  trianglesSubmitted: number;
  trianglesRasterized: number;
  pixelsShaded: number;
  renderTimeMs: number;
  aov: AOVModeName;
}

export interface SoftwareRenderResult {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  depth: Float32Array;
  pickIds: Uint32Array & { width?: number; height?: number };
  normals: Float32Array;
  idMap: Map<number, { id: string; name: string; layer: RenderLayer; objectIndex: number }>;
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
  visible: boolean;
  tiny: boolean;
  clipped: boolean;
  clippedEdges: Array<'left' | 'right' | 'top' | 'bottom'>;
  bbox: { minX: number; minY: number; maxX: number; maxY: number } | null;
}

export interface CoverageReport {
  totalPixels: number;
  backgroundPixels: number;
  sceneCoveragePercent: number;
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
  expandShadowBounds(center: Vec3, radius: number): void;
  requestDepthResolve(enable?: boolean): void;
  getResolvedDepthView(): GPUTextureView | null;
  getPrevViewProj(): Float32Array | null;
  hasValidPrevDepth(): boolean;
  updateMaterial(idOrIndex: string | number, patch: Partial<PbrMaterialDesc>): boolean;
  updateTransform(idOrIndex: string | number, transformOrMatrix: TransformTRS | NumericArray): boolean;
  updateObjectTransform(idOrIndex: string | number, transformOrMatrix: TransformTRS | NumericArray): boolean;
  setLights(lights?: readonly LightDesc[]): void;
  updateLights(lightsOrIdx?: readonly LightDesc[] | number, maybeDesc?: Partial<LightDesc>): void;
  updateSkinMatrices(skinOrMeshIndex: number, jointMatrices: NumericArray): boolean;
  updateMorphWeights(objectIndex: number, weights: NumericArray): boolean;
  setEnvironment(envPatch: EnvironmentConfig | EnvironmentPresetName): void;
  setAOVMode(mode: AOVModeName | number): void;
  resize(width: number, height: number, dpr?: number): void;
  render(camera: RenderCameraInput, timeSec?: number): void;
  pickAt(x: number, y: number, camera?: RenderCameraInput | null): Promise<PickHit | null>;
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
export declare function normalizeEnvironment(envInput?: EnvironmentConfig | EnvironmentPresetName): EnvironmentPreset & { sunDir: Vec3 };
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
