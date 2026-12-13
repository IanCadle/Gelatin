/**
 * @module @gelatin/engine/gpu
 * Gelatin 4 WebGPU Cinema Render Graph public API.
 * 100% baseline WebGPU 1.0 (0 optional features, 0 COOP/COEP headers):
 * Reversed-Z 4x MSAA HDR, 2-cascade PCF CSM, half-res GTAO + SSGI bounce,
 * Gerstner ocean, Beer-Lambert + RGB dispersion glass, 3-level Dual-Kawase bloom,
 * AgX tone mapping, GPU skinning/morphs, external textures, and live `defineMaterial()` pipelines.
 */

import type {
  Bounds,
  ColorInput,
  MeshData,
  NumericArray,
  RenderLayer,
  SourceTag,
  TransformTRS,
  Vec2,
  Vec3,
} from './core.js';
import type { MaterialDesc } from './field.js';

// Minimal ambient WebGPU stubs so `tsc --noEmit` passes with zero extra dependencies
// while merging cleanly when `@webgpu/types` is also installed.
declare global {
  interface GPUAdapter {}
  interface GPUQueue {}
  interface GPUDevice {
    readonly queue: GPUQueue;
  }
  interface GPUBuffer {}
  interface GPUTexture {}
  interface GPUTextureView {}
  interface GPUSampler {}
  interface GPUBindGroup {}
  interface GPUBindGroupLayout {}
  interface GPUBindGroupLayoutEntry {}
  interface GPUPipelineLayout {}
  interface GPUShaderModule {}
  interface GPURenderPipeline {}
  interface GPUComputePipeline {}
  interface GPURenderPassEncoder {}
  interface GPUComputePassEncoder {}
  interface GPUCommandEncoder {}
  interface GPUCanvasContext {}
  interface GPUVertexBufferLayout {}
  interface GPUBlendState {}
  interface GPUMultisampleState {}
}

export declare const FRAME_UNIFORM_BYTES: 1280;
export declare const MATERIAL_GPU_BYTES: 160;
export declare const CULL_UNIFORM_BYTES: 144;
export declare const BLOOM_UNIFORM_BYTES: 32;
export declare const MAX_CLUSTER_LIGHTS: 256;
export declare const CLUSTER_COUNT: 2304;
export declare const CLUSTER_MAX_LIGHTS: 64;
export declare const PBR_TEX_SIZE: 512;
export declare const PBR_TEX_MIPS: 10;
export declare const PBR_BASE_LAYER_COUNT: 10;

export type AOVModeName =
  | 'beauty'
  | 'albedo'
  | 'normal'
  | 'roughness'
  | 'curvature'
  | 'cavity'
  | 'depth'
  | 'pickId';

export type EnvironmentPresetName = 'coastal' | 'dusk' | 'dawn' | 'night' | 'alpine' | 'studio';

export type MaterialTextureLayerName =
  | 'plaster' | 'matte' | 'neutral'
  | 'basalt' | 'cliff' | 'rock'
  | 'timber' | 'wood' | 'planks'
  | 'masonry' | 'stone' | 'lighthouse'
  | 'sand' | 'beach' | 'pebbles'
  | 'titanium' | 'steel' | 'brushedMetal' | 'metal'
  | 'bark' | 'pineBark'
  | 'brass' | 'gold' | 'bronze'
  | 'foliage' | 'pine' | 'needles' | 'leaves'
  | 'slate' | 'cobbles' | 'wetRock'
  | 'none' | 'solid';

export type AnisotropyMode = 0 | 1 | 2 | 'radial' | 'sunburst' | 'lathe' | 'cylindrical' | 'ring';

export declare const AOV_MODES: Readonly<Record<AOVModeName, number>>;
export declare const ENV_MODES: Readonly<Record<EnvironmentPresetName, number>>;
export declare const MATERIAL_TEXTURE_LAYERS: Readonly<Record<Exclude<MaterialTextureLayerName, 'none' | 'solid'>, number>>;
export declare const OCEAN_WAVES: ReadonlyArray<readonly [number, number, number, number, number, number]>;

export interface StudioSoftbox {
  dir: Vec3;
  color: ColorInput;
  intensity: number;
  width: number;
}

export interface EnvironmentPreset {
  mode: number;
  sunElevation: number;
  sunAzimuth: number;
  sunColor: Vec3;
  sunIntensity: number;
  ambientIntensity: number;
  skyZenith: Vec3;
  skyHorizon: Vec3;
  groundColor: Vec3;
  cloudCoverage: number;
  fogDensity: number;
  fogHeightFalloff: number;
  waterLevel: number;
  windSpeed: number;
  windDir: Vec2;
  exposure: number;
  bloomStrength: number;
  bloomThreshold: number;
  vignette: number;
  shadowStrength: number;
  softboxes: StudioSoftbox[];
}

export declare const ENVIRONMENT_PRESETS: Readonly<Record<EnvironmentPresetName, EnvironmentPreset>>;

export interface EnvironmentConfig {
  preset?: EnvironmentPresetName;
  mode?: EnvironmentPresetName | number;
  modeName?: EnvironmentPresetName;
  sunDir?: Vec3;
  sunElevation?: number;
  sunAzimuth?: number;
  sunColor?: ColorInput;
  sunIntensity?: number;
  ambientIntensity?: number;
  skyZenith?: ColorInput;
  skyHorizon?: ColorInput;
  groundColor?: ColorInput;
  cloudCoverage?: number;
  fogDensity?: number;
  fogHeightFalloff?: number;
  waterLevel?: number;
  windSpeed?: number;
  windDir?: Vec2;
  exposure?: number;
  bloomStrength?: number;
  bloomThreshold?: number;
  vignette?: number;
  shadowStrength?: number;
  ssrStrength?: number;
  hdri?: HdriSource | null;
  hdriIntensity?: number;
  hdriRotation?: number;
  hdriBackground?: boolean;
  softboxes?: StudioSoftbox[];
  lights?: LightDesc[];
}

export interface HdriImageData {
  width: number;
  height: number;
  data: Float32Array | Uint16Array;
  exposure?: number;
  gamma?: number;
}

export type HdriSource = string | ArrayBuffer | Uint8Array | HdriImageData;

export interface HdriEnvironment {
  envTex: GPUTexture;
  envView: GPUTextureView;
  irrTex: GPUTexture;
  irrView: GPUTextureView;
  sampler: GPUSampler;
  width: number;
  height: number;
  mipCount: number;
  isActive: boolean;
  bakeTimeMs?: number;
  destroy(): void;
}

export interface CustomShadowPassDesc {
  id: string;
  wgsl: string;
  vertexEntry?: string;
  fragmentEntry?: string;
  vertexBuffers?: GPUVertexBufferLayout[];
  bindGroupLayoutEntries?: GPUBindGroupLayoutEntry[];
  topology?: 'point-list' | 'line-list' | 'line-strip' | 'triangle-list' | 'triangle-strip';
  cullMode?: 'none' | 'front' | 'back';
  frontFace?: 'ccw' | 'cw';
  createResources?: (ctx: CustomPassContext) => CustomPassResources;
  draw?: (pass: GPURenderPassEncoder, ctx: CustomRenderPassDrawContext & { cascadeIndex: number }) => void;
}

export interface CustomShadowPassHandle {
  id: string;
  kind: 'shadow';
  pipeline: GPURenderPipeline;
  bindGroupLayout: GPUBindGroupLayout | null;
  draw: CustomShadowPassDesc['draw'] | null;
  resources: CustomPassResources;
}

/** Dynamic point or spot light supported by the clustered / forward+ lighting pipeline (up to 64 lights). */
export interface LightDesc {
  type?: 'point' | 'spot';
  pos: Vec3;
  color?: ColorInput;
  intensity?: number;
  power?: number;
  range?: number;
  radius?: number;
  /** Spot light world direction (required when `type === 'spot'`). */
  dir?: Vec3;
  direction?: Vec3;
  /** Inner cone half-angle in radians (spot light). */
  innerCone?: number;
  /** Outer cone half-angle in radians (spot light). */
  outerCone?: number;
  innerAngle?: number;
  outerAngle?: number;
  enabled?: boolean;
}

export interface PointLightDesc extends LightDesc {
  type?: 'point';
}

export interface SpotLightDesc extends LightDesc {
  type: 'spot';
  dir: Vec3;
}

/** External image/texture data accepted on PBR material texture slots. */
export type ExternalTextureSource =
  | GPUTexture
  | ImageBitmap
  | HTMLImageElement
  | HTMLCanvasElement
  | Uint8Array
  | ArrayBuffer
  | string
  | {
      index?: number;
      texCoord?: number;
      bytes?: Uint8Array | null;
      mimeType?: string;
      uri?: string | null;
      texture?: GPUTexture;
      image?: ImageBitmap | HTMLImageElement | HTMLCanvasElement;
      scale?: number;
      strength?: number;
    };

/** Declarative PBR material descriptor (compatible with `defineMaterial()` output and glTF materials). */
export interface PbrMaterialDesc {
  id?: string;
  name?: string;
  kind?: 'MaterialDesc' | 'water' | 'glass' | string;
  layer?: RenderLayer | MaterialTextureLayerName | number;
  baseColor?: ColorInput;
  color?: ColorInput;
  albedo?: ColorInput;
  roughness?: number;
  metallic?: number;
  metalness?: number;
  clearcoat?: number;
  clearcoatRoughness?: number;
  ior?: number;
  emissive?: ColorInput;
  emissiveIntensity?: number;
  emissiveStrength?: number;
  texture?: MaterialTextureLayerName | number;
  textureLayer?: MaterialTextureLayerName | number;
  pbrLayer?: MaterialTextureLayerName | number;
  /** Optional external PBR texture slots decoded and uploaded asynchronously (`whenTexturesReady()`). */
  baseColorTexture?: ExternalTextureSource | null;
  normalTexture?: ExternalTextureSource | null;
  metallicRoughnessTexture?: ExternalTextureSource | null;
  occlusionTexture?: ExternalTextureSource | null;
  emissiveTexture?: ExternalTextureSource | null;
  uvScale?: number;
  tiling?: number;
  triplanar?: boolean | number;
  triplanarWeight?: number;
  normalStrength?: number;
  bumpStrength?: number;
  edgeWear?: number;
  edgeWearStrength?: number;
  curvatureWear?: number;
  edgeWearColor?: ColorInput;
  wearColor?: ColorInput;
  edgeWearRoughDelta?: number;
  cavityDarken?: number;
  cavityStrength?: number;
  cavityAO?: number;
  aoStrength?: number;
  anisotropy?: number;
  anisoMode?: AnisotropyMode;
  anisotropyMode?: AnisotropyMode;
  brushedMode?: AnisotropyMode;
  anisoAngle?: number;
  anisoAngleRad?: number;
  shorelineWetness?: number;
  wetness?: number;
  moss?: number;
  mossTop?: number;
  mossAmount?: number;
  transmission?: number;
  thickness?: number;
  dispersion?: number;
  absorption?: ColorInput;
  beerLambert?: ColorInput;
  alphaCutoff?: number;
  alphaCutout?: number;
  transparent?: boolean;
  depthWrite?: boolean;
  doubleSided?: boolean;
  sss?: number;
  sssWrap?: number;
  subsurface?: number;
  wind?: number;
  windAmp?: number;
  windFreq?: number;
  flags?: number;
  fieldGraph?: MaterialDesc['fieldGraph'];
  sourceTag?: SourceTag;
}

export interface OceanState {
  height: number;
  displacement: Vec3;
  normal: Vec3;
}

export interface ProceduralMaterialArrayBake {
  albedoArray: GPUTexture;
  albedoView: GPUTextureView;
  normalArray: GPUTexture;
  normalView: GPUTextureView;
  ormArray: GPUTexture;
  ormView: GPUTextureView;
  layerCount: number;
  customLayerMap: Map<string, number>;
  bakeMs: number;
  dispose(): void;
}

export interface CustomPassContext {
  device: GPUDevice;
  queue: GPUQueue;
  pipeline: GPUComputePipeline | GPURenderPipeline;
  bindGroupLayout: GPUBindGroupLayout | null;
  frameUniformBuffer: GPUBuffer | null;
  mainSceneBindGroupLayout: GPUBindGroupLayout | null;
  mainSceneBindGroup: GPUBindGroup | null;
  msaa: number;
  renderer: WebGpuCinemaRenderer;
}

export interface CustomPassUpdateContext {
  device: GPUDevice;
  queue: GPUQueue;
  time: number;
  dt: number;
  frameIndex: number;
  width?: number;
  height?: number;
  camera?: RenderCameraInput;
  resources: Record<string, unknown>;
  renderer: WebGpuCinemaRenderer;
}

export interface CustomPassResources {
  bindGroup?: GPUBindGroup;
  buffers?: GPUBuffer[];
  textures?: GPUTexture[];
  destroy?: () => void;
  [key: string]: unknown;
}

export interface CustomComputePassDesc {
  id: string;
  wgsl: string;
  entryPoint?: string;
  bindGroupLayoutEntries?: GPUBindGroupLayoutEntry[];
  workgroups?: [number, number, number] | ((ctx: CustomPassUpdateContext) => [number, number, number]);
  createResources?: (ctx: CustomPassContext) => CustomPassResources;
  updateUniforms?: (ctx: CustomPassUpdateContext) => void;
  beforeDispatch?: (ctx: CustomPassUpdateContext & { encoder: GPUCommandEncoder }) => void;
}

export interface CustomComputePassHandle {
  id: string;
  kind: 'compute';
  pipeline: GPUComputePipeline;
  bindGroupLayout: GPUBindGroupLayout | null;
  workgroups: [number, number, number] | ((ctx: CustomPassUpdateContext) => [number, number, number]);
  updateUniforms: ((ctx: CustomPassUpdateContext) => void) | null;
  beforeDispatch: ((ctx: CustomPassUpdateContext & { encoder: GPUCommandEncoder }) => void) | null;
  resources: CustomPassResources;
}

export type CustomRenderPassBlend = 'none' | 'additive' | 'alpha' | 'premultiplied' | GPUBlendState;
export type CustomRenderPassStage = 'postOpaque' | 'transparent';

export interface CustomRenderPassDrawContext {
  device: GPUDevice;
  queue: GPUQueue;
  time: number;
  dt: number;
  frameIndex: number;
  width?: number;
  height?: number;
  camera?: RenderCameraInput;
  pipeline: GPURenderPipeline;
  resources: CustomPassResources;
  renderer: WebGpuCinemaRenderer;
}

export interface CustomRenderPassDesc {
  id: string;
  wgsl: string;
  stage?: CustomRenderPassStage;
  vertexEntry?: string;
  fragmentEntry?: string;
  vertexBuffers?: GPUVertexBufferLayout[];
  bindGroupLayoutEntries?: GPUBindGroupLayoutEntry[];
  includeFrameBindGroup?: boolean;
  /** Bind Gelatin's full main-scene PBR bind group (frame, lights, materials, shadows, IBL) at `@group(0)`. */
  includeMainSceneBindGroup?: boolean;
  blend?: CustomRenderPassBlend;
  topology?: 'point-list' | 'line-list' | 'line-strip' | 'triangle-list' | 'triangle-strip';
  cullMode?: 'none' | 'front' | 'back';
  frontFace?: 'ccw' | 'cw';
  depthWrite?: boolean;
  depthCompare?: 'never' | 'less' | 'equal' | 'less-equal' | 'greater' | 'not-equal' | 'greater-equal' | 'always';
  multisample?: GPUMultisampleState;
  createResources?: (ctx: CustomPassContext) => CustomPassResources;
  updateUniforms?: (ctx: CustomPassUpdateContext) => void;
  draw?: (pass: GPURenderPassEncoder, ctx: CustomRenderPassDrawContext) => void;
}

export interface CustomRenderPassHandle {
  id: string;
  kind: 'render';
  stage: CustomRenderPassStage;
  pipeline: GPURenderPipeline;
  bindGroupLayout: GPUBindGroupLayout | null;
  includeFrameBindGroup: boolean;
  includeMainSceneBindGroup: boolean;
  updateUniforms: ((ctx: CustomPassUpdateContext) => void) | null;
  draw: CustomRenderPassDesc['draw'] | null;
  resources: CustomPassResources;
}

export interface WebGpuCinemaRendererOptions {
  antialias?: boolean;
  msaa?: 1 | 4;
  ssao?: boolean;
  ssgi?: boolean;
  ssr?: boolean;
  taa?: boolean;
  shadows?: boolean;
  pbrTexSize?: 128 | 256 | 512;
  pbrLayers?: readonly (string | number)[];
  prewarmPipelines?: readonly string[];
  gpu?: Promise<{ adapter: GPUAdapter; device: GPUDevice } | null> | { adapter: GPUAdapter; device: GPUDevice } | null;
  shadowSize?: number;
  powerPreference?: 'high-performance' | 'low-power';
  environment?: EnvironmentConfig | EnvironmentPresetName;
  extraFieldMaterials?: Array<MaterialDesc | { id?: string; name?: string; wgsl?: string; fieldGraph?: { wgsl: string }; seed?: number; scale?: number; bumpScale?: number }>;
}

export interface WebGpuCapabilities {
  backend: 'webgpu';
  msaa: number;
  ssao: boolean;
  ssgi: boolean;
  shadowSize: number;
  maxLights: number;
  computePasses: true;
  skinning: true;
  morphTargets: true;
  customFieldMaterials: true;
  aovModes: AOVModeName[];
}

export interface GpuTelemetry {
  backend: 'webgpu';
  width: number;
  height: number;
  msaa: number;
  drawCalls: number;
  triangles: number;
  totalInstances: number;
  customPasses: number;
  aovMode: AOVModeName;
  cpuSubmitMs: number;
  vramMB?: number;
  [key: string]: unknown;
}

export interface GpuBenchmarkResult {
  frames: number;
  totalMs: number;
  wallMsPerFrame: number;
  uncappedFps: number;
  gpuMsPerFrame?: number;
}

export interface GpuPickResult {
  pickId: number;
  id: string;
  objectIndex: number;
  x: number;
  y: number;
}

export interface RenderCameraInput {
  eye?: Vec3;
  pos?: Vec3;
  position?: Vec3;
  target?: Vec3;
  lookAt?: Vec3;
  up?: Vec3;
  fovY?: number;
  fov?: number;
  near?: number;
  far?: number;
  aspect?: number;
  view?: Float32Array;
  projReversedZ?: Float32Array;
  viewProjReversedZ?: Float32Array;
}

export interface RenderSceneInput {
  environment?: EnvironmentConfig | EnvironmentPresetName;
  objects?: Array<{
    id?: string;
    pickId?: number;
    mesh: MeshData;
    material?: PbrMaterialDesc | MaterialDesc;
    materialIndex?: number;
    transform?: TransformTRS;
    matrix?: NumericArray;
    layer?: RenderLayer;
    castShadow?: boolean;
    receiveShadow?: boolean;
    visible?: boolean;
    skinIndex?: number | null;
    morphWeights?: NumericArray;
  }>;
  materials?: Array<PbrMaterialDesc | MaterialDesc>;
  scatterLayers?: Array<{
    id?: string;
    mesh: MeshData;
    material?: PbrMaterialDesc | MaterialDesc;
    materialIndex?: number;
    compact32?: ArrayBuffer;
    records?: ArrayBuffer;
    buffer?: ArrayBuffer;
    count: number;
    boundsRadius?: number;
    maxDistance?: number;
    castShadow?: boolean;
    alphaCutout?: number;
  }>;
  lights?: LightDesc[];
  skins?: Array<{ joints: readonly unknown[]; inverseBindMatrices?: Float32Array }>;
  textures?: Array<{ index?: number; name?: string; mimeType?: string; bytes?: Uint8Array | null; uri?: string | null }>;
}

/** Baseline WebGPU 1.0 Cinema Render Graph Renderer. */
export declare class WebGpuCinemaRenderer {
  opts: WebGpuCinemaRendererOptions;
  canvas: HTMLCanvasElement | null;
  context: GPUCanvasContext | null;
  adapter: GPUAdapter | null;
  device: GPUDevice | null;
  pbrBaker: ProceduralMaterialArrayBake | null;
  swapFormat: string;
  width: number;
  height: number;
  initialized: boolean;
  disposed: boolean;

  constructor(opts?: WebGpuCinemaRendererOptions);

  capabilities(): WebGpuCapabilities;
  init(canvas: HTMLCanvasElement, opts?: WebGpuCinemaRendererOptions): Promise<this>;
  resize(width: number, height: number): void;
  setScene(scene: RenderSceneInput): void | Promise<void>;
  /** Wait until all asynchronous external material texture uploads have completed. */
  whenTexturesReady(): Promise<void>;
  /** Wait until asynchronous HDRI PMREM & irradiance baking completes. */
  whenHdriReady(): Promise<HdriEnvironment | null>;
  /** Load a Radiance `.hdr` URL/buffer or float32 equirectangular HDRI for GPU PMREM specular + diffuse IBL. */
  setHDRI(source: HdriSource | null, opts?: { intensity?: number; rotation?: number; background?: boolean; hdriIntensity?: number; hdriRotation?: number; hdriBackground?: boolean; size?: number }): Promise<HdriEnvironment | null>;
  /** Toggle Temporal Anti-Aliasing (Halton-16 jitter + Catmull-Rom YCoCg variance clipping). */
  setTAA(enabled: boolean): Promise<void>;
  /** Toggle Screen-Space Reflections (half-res ray-march + binary refinement). */
  setSSR(enabled: boolean, strength?: number): Promise<void>;
  /** Reset TAA temporal history buffer (e.g., on camera teleport/cut). */
  resetTAA(): void;
  /** Expand 2-cascade shadow map bounds to enclose custom GPU-driven geometry (e.g. meshlets). */
  expandShadowBounds(center: Vec3, radius: number): void;
  /** Request resolved single-sample reversed-Z depth every frame (used by Hi-Z occlusion culling). */
  requestDepthResolve(enable?: boolean): void;
  getResolvedDepthView(): GPUTextureView | null;
  getPrevViewProj(): Float32Array;
  hasValidPrevDepth(): boolean;
  /** Return the main scene bind group layout (group 0: frame uniforms, materials, textures, lights, HDRI). */
  getMainSceneBindGroupLayout(): GPUBindGroupLayout | null;
  /** Return the active main scene bind group for custom render passes sharing Gelatin lighting/PBR state. */
  getMainSceneBindGroup(): GPUBindGroup | null;
  /** Return the GPU frame uniform buffer (`FrameUniforms`). */
  getFrameBuffer(): GPUBuffer | null;
  /** Return active MSAA sample count (`1` or `4`). */
  getMsaaCount(): number;
  updateSkinMatrices(skinIndex: number, jointMatricesFloat32: NumericArray): boolean;
  updateMorphWeights(objectIndex: number, weights: NumericArray): boolean;
  updateMaterial(materialIndex: number, materialDesc: Partial<PbrMaterialDesc>): void;
  updateTransform(objectIndex: number, matOrTrs: NumericArray | TransformTRS): void;
  updateObjectTransform(objectIndex: number, matOrTrs: NumericArray | TransformTRS): void;
  setEnvironment(envDesc?: EnvironmentConfig | EnvironmentPresetName): void;
  setLights(lights?: readonly LightDesc[]): void;
  /** Replace the dynamic light list or patch a single light by index (up to 256 clustered lights). */
  updateLights(lights: readonly LightDesc[]): void;
  updateLights(index: number, lightDesc: Partial<LightDesc>): void;
  updateLight(index: number, lightDesc: Partial<LightDesc>): void;
  setAOVMode(mode: AOVModeName | number): void;
  addComputePass(desc: CustomComputePassDesc): CustomComputePassHandle;
  addComputePass(id: string, opts: Omit<CustomComputePassDesc, 'id'>): CustomComputePassHandle;
  addRenderPass(desc: CustomRenderPassDesc): CustomRenderPassHandle;
  addRenderPass(id: string, opts: Omit<CustomRenderPassDesc, 'id'>): CustomRenderPassHandle;
  addShadowPass(desc: CustomShadowPassDesc): CustomShadowPassHandle;
  addShadowPass(id: string, opts: Omit<CustomShadowPassDesc, 'id'>): CustomShadowPassHandle;
  removeCustomPass(id: string): void;
  clearCustomPasses(): void;
  render(camera: RenderCameraInput, timeSec?: number): void;
  pickAt(x: number, y: number): Promise<GpuPickResult | null>;
  getTelemetry(): GpuTelemetry;
  runGpuBenchmark(frames?: number, camera?: RenderCameraInput | null): Promise<GpuBenchmarkResult>;
  dispose(): void;
}

export declare function parseColorLinear(input: ColorInput | null | undefined, fallback?: Vec3, allowHdr?: boolean): Vec3;
export declare function packMaterialGpu(desc: PbrMaterialDesc | MaterialDesc | null | undefined, out: Float32Array, o?: number, customLayerMap?: Map<string, number> | null): Float32Array;
export declare function extractReversedZFrustumPlanes(vp: NumericArray, out: Float32Array): void;

export declare function bakeProceduralMaterialArrays(
  device: GPUDevice,
  extraFieldMaterials?: WebGpuCinemaRendererOptions['extraFieldMaterials'],
): Promise<ProceduralMaterialArrayBake>;
export declare function resolveTextureLayer(nameOrIndex: MaterialTextureLayerName | string | number | null | undefined, customLayerMap?: Map<string, number> | null): number;

export interface ResolvedExternalTexture {
  bitmap?: ImageBitmap | HTMLImageElement | HTMLCanvasElement | null;
  rgba?: Uint8Array | Uint8ClampedArray | null;
  width?: number;
  height?: number;
  bytes?: Uint8Array | null;
  mimeType?: string;
  uri?: string | null;
  srgb?: boolean;
  texCoord?: number;
}

export interface ExternalMaterialTextureSpec {
  baseLayer: number;
  hasEmissive?: boolean;
  isOrm?: boolean;
  baseColor?: ResolvedExternalTexture | null;
  normal?: ResolvedExternalTexture | null;
  mr?: ResolvedExternalTexture | null;
  occ?: ResolvedExternalTexture | null;
  emissive?: ResolvedExternalTexture | null;
}

export interface ExternalMaterialArrays {
  albedoArray: GPUTexture;
  normalArray: GPUTexture;
  ormArray: GPUTexture;
  albedoView: GPUTextureView;
  normalView: GPUTextureView;
  ormView: GPUTextureView;
  layerCount: number;
  pendingAsync: ResolvedExternalTexture[];
  applyDecoded(decodedMap: Map<ResolvedExternalTexture, ImageBitmap | HTMLImageElement | { rgba: Uint8Array; width: number; height: number }>): void;
  destroy(): void;
}

export declare function resolveExternalTexSource(
  ref: ExternalTextureSource | number | null | undefined,
  scene?: RenderSceneInput | null,
): ResolvedExternalTexture | null;

export declare function createExternalMaterialArrays(
  device: GPUDevice,
  baker: ProceduralMaterialArrayBake,
  extSpecs: readonly ExternalMaterialTextureSpec[],
): ExternalMaterialArrays;

/** Build a custom live-WGSL PBR pipeline shader from a `defineMaterial()` field graph fragment. */
export declare function buildCustomFieldPbrWgsl(
  fieldWgsl: string,
  mode?: 'mesh' | 'scatter' | 'skinned' | PbrMaterialDesc,
): string;

/** Sample exact Gerstner ocean height at `(x, z, time)` matching `WATER_WGSL` 1:1. */
export declare function sampleOceanHeight(x: number, z: number, time?: number, windSpeed?: number, waterLevel?: number): number;
/** Sample exact Gerstner ocean height, 3D displacement, and surface normal matching `WATER_WGSL` 1:1. */
export declare function sampleOceanState(x: number, z: number, time?: number, windSpeed?: number, waterLevel?: number): OceanState;

export declare function isHDR(bytes: ArrayBuffer | Uint8Array): boolean;
export declare function parseHDR(input: ArrayBuffer | Uint8Array): HdriImageData & { data: Float32Array; exposure: number; gamma: number };
export declare function encodeHDR(width: number, height: number, rgbaFloat32: Float32Array): Uint8Array;
export declare function createProceduralStudioHDRI(width?: number, height?: number, opts?: Record<string, unknown>): { width: number; height: number; data: Float32Array };
export declare function float32ToFloat16Array(f32: Float32Array): Uint16Array;
export declare function createDefaultHdriFallback(device: GPUDevice): HdriEnvironment;
export declare function createHdriEnvironment(device: GPUDevice, source: HdriSource, opts?: { size?: number }): Promise<HdriEnvironment>;

export declare const BAKE_BUILTIN_WGSL: string;
export declare const BAKE_NORMAL_WGSL: string;
export declare const MIP_DOWNSAMPLE_WGSL: string;
export declare const EXT_PACK_WGSL: string;
export declare const COMMON_WGSL: string;
export declare const PBR_GROUP0_BINDINGS_WGSL: string;
export declare const PBR_SHADING_INCLUDE_WGSL: string;
export declare const SHADOW_WGSL: string;
export declare const SHADOW_SKINNED_WGSL: string;
export declare const SHADOW_SCATTER_WGSL: string;
export declare const SKY_WGSL: string;
export declare const PBR_MESH_WGSL: string;
export declare const PBR_MESH_SKINNED_WGSL: string;
export declare const PBR_SCATTER_WGSL: string;
export declare const WATER_WGSL: string;
export declare const GLASS_WGSL: string;
export declare const CLUSTER_LIGHTS_WGSL: string;
export declare const CULL_COMPUTE_WGSL: string;
export declare const SSR_WGSL: string;
export declare const TAA_WGSL: string;
export declare const BLOOM_WGSL: string;
export declare const COMPOSITE_AGX_WGSL: string;
export declare const PICK_MESH_WGSL: string;
export declare const PICK_SKINNED_WGSL: string;
export declare const PICK_SCATTER_WGSL: string;
