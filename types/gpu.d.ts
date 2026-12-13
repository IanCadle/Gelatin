/**
 * @module @gelatin/engine/gpu
 * Gelatin 4 WebGPU Cinema Render Graph public API.
 * 100% baseline WebGPU 1.0 (0 optional features, 0 COOP/COEP headers):
 * Reversed-Z 4x MSAA HDR, 2-cascade PCF CSM, half-res GTAO + SSGI bounce,
 * Gerstner ocean, Beer-Lambert + RGB dispersion glass, 3-level Dual-Kawase bloom,
 * AgX tone mapping, GPU skinning/morphs, external textures, and live `defineMaterial()` pipelines.
 */

import type {
  ColorInput, EnvironmentInput, GelatinScene, MaterialInput, MeshData, NumericArray, PresetName, RenderLayer, ResolvedEnvironment,
  ResolvedMaterial, SceneAddOptions, SceneObjectEntry, SceneScatterEntry, TextureInput, TransformInput, Vec3, Vec3Input,
} from './core.js';
import type { MaterialDesc } from './field.js';

export { ENV_MODES, ENVIRONMENT_PRESETS, MAX_CLUSTER_LIGHTS } from './core.js';

// Minimal ambient WebGPU stubs so `tsc --noEmit` passes with zero extra dependencies
// while merging cleanly when `@webgpu/types` is also installed.
declare global {
  interface GPUAdapter {
    readonly limits?: Record<string, number>;
    requestDevice?(descriptor?: Record<string, unknown>): Promise<GPUDevice>;
  }
  interface GPUQueue {
    submit(commandBuffers: Iterable<unknown>): void;
    writeBuffer(
      buffer: GPUBuffer,
      bufferOffset: number,
      data: BufferSource | SharedArrayBuffer,
      dataOffset?: number,
      size?: number,
    ): void;
    writeTexture?(...args: unknown[]): void;
    onSubmittedWorkDone(): Promise<undefined | void>;
  }
  interface GPUDevice {
    readonly queue: GPUQueue;
    readonly limits?: Record<string, number>;
    readonly lost?: Promise<{ reason?: string; message?: string }>;
    createBuffer(descriptor: { label?: string; size: number; usage: number; mappedAtCreation?: boolean }): GPUBuffer;
    createBindGroup(descriptor: {
      label?: string;
      layout: GPUBindGroupLayout | null;
      entries: Iterable<GPUBindGroupEntry>;
    }): GPUBindGroup;
    createBindGroupLayout(descriptor: { label?: string; entries: Iterable<GPUBindGroupLayoutEntry> }): GPUBindGroupLayout;
    createPipelineLayout(descriptor: { label?: string; bindGroupLayouts: Iterable<GPUBindGroupLayout | null> }): GPUPipelineLayout;
    createShaderModule(descriptor: { label?: string; code: string }): GPUShaderModule;
    createComputePipeline(descriptor: Record<string, unknown>): GPUComputePipeline;
    createRenderPipeline(descriptor: Record<string, unknown>): GPURenderPipeline;
    createTexture(descriptor: Record<string, unknown>): GPUTexture;
    createSampler(descriptor?: Record<string, unknown>): GPUSampler;
    createCommandEncoder(descriptor?: { label?: string }): GPUCommandEncoder;
    pushErrorScope?(filter: 'validation' | 'out-of-memory' | 'internal'): void;
    popErrorScope?(): Promise<{ message: string } | null>;
    destroy?(): void;
  }
  interface GPUBuffer {
    readonly size?: number;
    readonly usage?: number;
    mapAsync?(mode: number, offset?: number, size?: number): Promise<void>;
    getMappedRange?(offset?: number, size?: number): ArrayBuffer;
    unmap?(): void;
    destroy?(): void;
  }
  interface GPUTexture {
    createView?(descriptor?: Record<string, unknown>): GPUTextureView;
    destroy?(): void;
  }
  interface GPUTextureView {}
  interface GPUSampler {}
  interface GPUBindGroup {}
  interface GPUBindGroupEntry {
    binding: number;
    resource: GPUSampler | GPUTextureView | { buffer: GPUBuffer | null; offset?: number; size?: number } | unknown;
  }
  interface GPUBindGroupLayout {}
  interface GPUBindGroupLayoutEntry {
    binding: number;
    visibility: number;
    buffer?: { type?: 'uniform' | 'storage' | 'read-only-storage'; hasDynamicOffset?: boolean; minBindingSize?: number };
    sampler?: { type?: 'filtering' | 'non-filtering' | 'comparison' };
    texture?: { sampleType?: string; viewDimension?: string; multisampled?: boolean };
    storageTexture?: { access?: string; format: string; viewDimension?: string };
    externalTexture?: Record<string, unknown>;
  }
  interface GPUPipelineLayout {}
  interface GPUShaderModule {
    getCompilationInfo?(): Promise<{ messages: ReadonlyArray<{ type: string; message: string; lineNum?: number; linePos?: number }> }>;
  }
  interface GPURenderPipeline {
    getBindGroupLayout?(index: number): GPUBindGroupLayout;
  }
  interface GPUComputePipeline {
    getBindGroupLayout?(index: number): GPUBindGroupLayout;
  }
  interface GPURenderPassEncoder {
    setPipeline(pipeline: GPURenderPipeline): void;
    setBindGroup(index: number, bindGroup: GPUBindGroup | null | undefined, dynamicOffsets?: Iterable<number>): void;
    setVertexBuffer(slot: number, buffer: GPUBuffer | null, offset?: number, size?: number): void;
    setIndexBuffer(buffer: GPUBuffer, indexFormat: 'uint16' | 'uint32', offset?: number, size?: number): void;
    draw(vertexCount: number, instanceCount?: number, firstVertex?: number, firstInstance?: number): void;
    drawIndexed(indexCount: number, instanceCount?: number, firstIndex?: number, baseVertex?: number, firstInstance?: number): void;
    drawIndirect?(indirectBuffer: GPUBuffer, indirectOffset: number): void;
    drawIndexedIndirect?(indirectBuffer: GPUBuffer, indirectOffset: number): void;
    end(): void;
  }
  interface GPUComputePassEncoder {
    setPipeline(pipeline: GPUComputePipeline): void;
    setBindGroup(index: number, bindGroup: GPUBindGroup | null | undefined, dynamicOffsets?: Iterable<number>): void;
    dispatchWorkgroups(workgroupCountX: number, workgroupCountY?: number, workgroupCountZ?: number): void;
    dispatchWorkgroupsIndirect?(indirectBuffer: GPUBuffer, indirectOffset: number): void;
    end(): void;
  }
  interface GPUCommandEncoder {
    beginRenderPass(descriptor: Record<string, unknown>): GPURenderPassEncoder;
    beginComputePass(descriptor?: Record<string, unknown>): GPUComputePassEncoder;
    copyBufferToBuffer(source: GPUBuffer, sourceOffset: number, destination: GPUBuffer, destinationOffset: number, size: number): void;
    finish(descriptor?: { label?: string }): unknown;
  }
  interface GPUCanvasContext {}
  interface GPUVertexBufferLayout {}
  interface GPUBlendState {}
  interface GPUMultisampleState {}

  var GPUBufferUsage: {
    readonly MAP_READ: number;
    readonly MAP_WRITE: number;
    readonly COPY_SRC: number;
    readonly COPY_DST: number;
    readonly INDEX: number;
    readonly VERTEX: number;
    readonly UNIFORM: number;
    readonly STORAGE: number;
    readonly INDIRECT: number;
    readonly QUERY_RESOLVE: number;
  };
  var GPUShaderStage: {
    readonly VERTEX: number;
    readonly FRAGMENT: number;
    readonly COMPUTE: number;
  };
  var GPUMapMode: {
    readonly READ: number;
    readonly WRITE: number;
  };
  var GPUTextureUsage: {
    readonly COPY_SRC: number;
    readonly COPY_DST: number;
    readonly TEXTURE_BINDING: number;
    readonly STORAGE_BINDING: number;
    readonly RENDER_ATTACHMENT: number;
  };
}

export declare const FRAME_UNIFORM_BYTES: 1280;
export declare const MATERIAL_GPU_BYTES: 160;
export declare const CULL_UNIFORM_BYTES: 144;
export declare const BLOOM_UNIFORM_BYTES: 32;
export declare const SKIN_META_BYTES: number;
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

export declare const AOV_MODES: Readonly<Record<AOVModeName, number>>;
export declare const OCEAN_WAVES: ReadonlyArray<readonly [number, number, number, number, number, number]>;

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

/** Casts shadows into the two sun shadow maps. Group 0 holds the frame, group 1 your own resources. */
export interface CustomShadowPassDesc extends CustomPipelineDesc {
  id: string;
  /** Entry points: `vs_shadow`, and no fragment shader unless `fragmentEntry` is given. */
  wgsl: string;
  createResources?: (ctx: CustomPassContext) => CustomPassResources;
  draw?: (pass: GPURenderPassEncoder, ctx: CustomRenderPassDrawContext & {
    cascadeIndex: 0 | 1;
    shadowViewProj: Float32Array;
    /** Six planes of four numbers. */
    shadowFrustumPlanes: Float32Array;
  }) => void;
}

/** What every `add...Pass` call returns. A pass whose shader does not compile is reported, marked `broken` and skipped. */
export interface CustomPassHandle<Kind extends string, Desc, Pipeline> {
  id: string;
  kind: Kind;
  desc: Desc;
  pipeline: Pipeline;
  bindGroupLayout: GPUBindGroupLayout | null;
  broken: boolean;
  resources: CustomPassResources;
}
export type CustomShadowPassHandle = CustomPassHandle<'shadow', CustomShadowPassDesc, GPURenderPipeline>;

export interface CustomPickDrawContext {
  device: GPUDevice;
  queue: GPUQueue;
  encoder: GPUCommandEncoder;
  renderer: WebGpuCinemaRenderer;
  width: number;
  height: number;
  camera: RenderCameraInput | null;
  frustumPlanes: Float32Array;
  frameBindGroup: GPUBindGroup;
  mainSceneBindGroup: GPUBindGroup;
  pickColorFormat: 'r32uint';
  pickDepthFormat: 'depth32float';
  pipeline: GPURenderPipeline | null;
  resources: CustomPassResources;
}

/** Writes pick ids of things the scene does not know. */
export interface CustomPickPassDesc extends CustomPipelineDesc {
  id: string;
  /** Entry points: `vs_pick` and `fs_pick`. */
  wgsl?: string;
  pipeline?: GPURenderPipeline | null;
  /** Default true. */
  includeFrameBindGroup?: boolean;
  includeMainSceneBindGroup?: boolean;
  createResources?: (ctx: CustomPassContext) => CustomPassResources;
  draw?: (pass: GPURenderPassEncoder, ctx: CustomPickDrawContext) => void;
  /** Say what one of your pick ids stands for. The result is merged into the answer of `pickAt`. Null: not mine. */
  resolvePick?: (pickId: number) => ({ id: string; name?: string; instanceIndex?: number | null } & Record<string, unknown>) | null;
}
export type CustomPickPassHandle = CustomPassHandle<'pick', CustomPickPassDesc, GPURenderPipeline | null>;

/** A light besides the sun. Up to 256 in a scene, on WebGPU only. */
export interface LightDesc {
  id?: string;
  name?: string;
  /** Left out: `'spot'` with a `dir`, else `'point'`. */
  type?: 'point' | 'spot' | 'directional';
  /** Default `[0, 5, 0]`. A directional light has none. */
  pos?: Vec3Input;
  /** Way the light shines, for spot and directional lights. Default straight down. */
  dir?: Vec3Input;
  color?: ColorInput;
  /** Default 10. */
  intensity?: number;
  /** Metres. Left out, the light reaches as far as it can still be seen. */
  range?: number;
  /** Size of the lamp in metres, for soft highlights (default 0.25). */
  radius?: number;
  /** Half angle in radians within which a spot light is at full strength. Default 0.65 of `outerCone`. */
  innerCone?: number;
  /** Half angle in radians where a spot light ends (default 0.45). */
  outerCone?: number;
  /** False turns the light off. */
  enabled?: boolean;
  /** Point and spot lights. Twelve shadow maps are shared: a spot takes one, a point light six. */
  castShadow?: boolean;
  /** The glTF node an imported light came from. */
  nodeIndex?: number;
}

/** Picture for a material texture slot: a URL, encoded bytes, raw pixels `{ rgba, width, height }`, an image, or a glTF texture reference. */
export type ExternalTextureSource = TextureInput;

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
  frameUniformBuffer: GPUBuffer;
  mainSceneBindGroupLayout: GPUBindGroupLayout;
  mainSceneBindGroup: GPUBindGroup | null;
  msaa: number;
  renderer: WebGpuCinemaRenderer;
}

/** What the callbacks of a pass get while a frame is drawn. */
export interface CustomPassUpdateContext {
  device: GPUDevice;
  queue: GPUQueue;
  renderer: WebGpuCinemaRenderer;
  /** The frame's own encoder: extra work goes here, not into a submit of its own. */
  encoder: GPUCommandEncoder;
  time: number;
  dt: number;
  frameIndex: number;
  width: number;
  height: number;
  msaa: number;
  camera: RenderCameraInput;
  /** Six planes of four numbers each, of the camera and of the two sun shadow maps. */
  frustumPlanes: Float32Array;
  shadowFrustumPlanes0: Float32Array;
  shadowFrustumPlanes1: Float32Array;
  shadowViewProj0: Float32Array;
  shadowViewProj1: Float32Array;
  frameUniformBuffer: GPUBuffer;
  frameBindGroup: GPUBindGroup;
  mainSceneBindGroup: GPUBindGroup;
  resources: CustomPassResources;
}

export interface CustomPassResources {
  bindGroup?: GPUBindGroup;
  /** Compute passes: one per group, in place of `bindGroup`. */
  bindGroups?: ReadonlyArray<GPUBindGroup | null>;
  buffers?: GPUBuffer[];
  textures?: GPUTexture[];
  destroy?: () => void;
  [key: string]: any;
}

export interface CustomComputePassDesc {
  id: string;
  wgsl: string;
  entryPoint?: string;
  bindGroupLayoutEntries?: GPUBindGroupLayoutEntry[];
  workgroups?: [number, number, number] | ((ctx: CustomPassUpdateContext) => [number, number, number]);
  createResources?: (ctx: CustomPassContext) => CustomPassResources;
  updateUniforms?: (ctx: CustomPassUpdateContext) => void;
  beforeDispatch?: (ctx: CustomPassUpdateContext) => void;
  /** Dispatch yourself, in place of `workgroups`. */
  dispatch?: (pass: GPUComputePassEncoder, ctx: CustomPassUpdateContext) => void;
}

export type CustomComputePassHandle = CustomPassHandle<'compute', CustomComputePassDesc, GPUComputePipeline>;

export type CustomRenderPassBlend = 'none' | 'additive' | 'alpha' | 'premultiplied' | GPUBlendState;
export type CustomRenderPassStage = 'postOpaque' | 'transparent';

export interface CustomRenderPassDrawContext extends CustomPassUpdateContext {
  pipeline: GPURenderPipeline;
}

/** The parts of a pipeline that a pass may set. */
export interface CustomPipelineDesc {
  vertexEntry?: string;
  fragmentEntry?: string;
  vertexBuffers?: GPUVertexBufferLayout[];
  bindGroupLayoutEntries?: GPUBindGroupLayoutEntry[];
  topology?: 'point-list' | 'line-list' | 'line-strip' | 'triangle-list' | 'triangle-strip';
  cullMode?: 'none' | 'front' | 'back';
  frontFace?: 'ccw' | 'cw';
}

export interface CustomRenderPassDesc extends CustomPipelineDesc {
  id: string;
  /** Entry points: `vs_main` and `fs_main`. */
  wgsl: string;
  stage?: CustomRenderPassStage;
  includeFrameBindGroup?: boolean;
  /** Bind the whole main scene (frame, lights, materials, shadows, sky light) at `@group(0)`. */
  includeMainSceneBindGroup?: boolean;
  blend?: CustomRenderPassBlend;
  depthWrite?: boolean;
  depthCompare?: 'never' | 'less' | 'equal' | 'less-equal' | 'greater' | 'not-equal' | 'greater-equal' | 'always';
  multisample?: GPUMultisampleState;
  createResources?: (ctx: CustomPassContext) => CustomPassResources;
  updateUniforms?: (ctx: CustomPassUpdateContext) => void;
  draw?: (pass: GPURenderPassEncoder, ctx: CustomRenderPassDrawContext) => void;
}
export type CustomRenderPassHandle = CustomPassHandle<'render', CustomRenderPassDesc, GPURenderPipeline>;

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
  alphaMode?: 'opaque' | 'premultiplied';
  onDeviceLost?: (info: { reason?: string; message?: string }) => void;
  onDeviceRestored?: () => void;
  /** A shader or picture that a frame was waiting for has arrived: draw again. Until then its object is left out, or shows its old picture. */
  onNeedsFrame?: () => void;
  environment?: EnvironmentInput | PresetName;
  extraFieldMaterials?: Array<MaterialDesc | { id?: string; name?: string; wgsl?: string; fieldGraph?: { wgsl: string }; seed?: number; scale?: number; bumpScale?: number }>;
}

export interface GpuLoadError {
  materialId: string;
  slot: string;
  url: string | null;
  error: string;
}

export interface WebGpuCapabilities {
  backend: 'webgpu';
  msaa: number;
  ssao: boolean;
  ssgi: boolean;
  shadowSize: number;
  shadowCascades: number;
  maxLights: number;
  computePasses: true;
  skinning: true;
  aovModes: AOVModeName[];
  [feature: string]: unknown;
}

/** Numbers of the last frame. Frame rate is the time between frames, and null until two were drawn. */
export interface GpuTelemetry {
  backend: 'webgpu';
  width: number;
  height: number;
  msaa: number;
  fps: number | null;
  frameMsP50: number | null;
  frameMsP95: number | null;
  drawCalls: number;
  triangles: number;
  totalInstances: number;
  culledInstances: number;
  /** Draws of the camera's view: objects with the same mesh, material and state share one. */
  batches: number;
  customPasses: number;
  aovMode: AOVModeName;
  cpuSubmitMs: number;
  vramEstimateMB: number;
  deviceLost: boolean;
  [key: string]: unknown;
}

export interface GpuBenchmarkResult {
  frames: number;
  totalMs: number;
  wallMsPerFrame: number;
  uncappedFps: number;
}

export interface GpuPickResult {
  hit: boolean;
  /** Stable number of the object; 0 for a miss. */
  pickId: number;
  id: string | null;
  objectId: string | null;
  name: string | null;
  layer: RenderLayer | null;
  /** Place in `scene.objects` right now, -1 for anything else. Places move when objects are removed: keep the id. */
  objectIndex: number;
  isScatter?: boolean;
  /** Which instance of a scatter layer or meshlet runtime. Null when the layer is too large to tell. */
  instanceIndex?: number | null;
  x: number;
  y: number;
  /** Only on a miss that means nothing: why no picture could be looked at. */
  reason?: string;
  [extra: string]: unknown;
}

export interface RenderCameraInput {
  eye?: Vec3Input;
  pos?: Vec3Input;
  position?: Vec3Input;
  target?: Vec3Input;
  lookAt?: Vec3Input;
  up?: Vec3Input;
  fovY?: number;
  fov?: number;
  near?: number;
  far?: number;
  aspect?: number;
  view?: Float32Array;
  projReversedZ?: Float32Array;
  viewProjReversedZ?: Float32Array;
}

export type RenderMaterialInput = MaterialInput | MaterialDesc;

/** An object as the renderers take it: one that `createScene().add()` made, or plain data. Only `mesh` is required. */
export interface RenderObjectInput extends Omit<SceneAddOptions, 'skinIndex'> {
  id?: string;
  mesh: MeshData;
  /** A description, or the id, name or index of one in `scene.materials`. */
  material?: RenderMaterialInput | string | number;
  materialIndex?: number;
  transform?: TransformInput;
  /** A place in `scene.skins`, or a skin's id or name. */
  skinIndex?: number | string | null;
  skin?: string | RenderSkinInput;
}

export interface RenderSkinInput {
  id?: string;
  name?: string;
  joints?: readonly unknown[];
  jointCount?: number;
  inverseBindMatrices?: NumericArray;
  /** The pose: 16 numbers per joint. `updateSkinMatrices` keeps it up to date. */
  jointMatrices?: NumericArray;
}

export interface RenderScatterInput extends Partial<Omit<SceneScatterEntry, 'mesh' | 'material' | 'records'>> {
  mesh: MeshData;
  /** From `packCompactScatter`. */
  records: ArrayBuffer | ArrayBufferView;
  material?: RenderMaterialInput | string | number;
}

/** Everything a scene may hold. `createScene()` and `loadGLB()` return one; plain data works as well. */
export interface RenderSceneInput extends Partial<Pick<GelatinScene, 'environment' | 'lights'>> {
  objects?: RenderObjectInput[];
  materials?: RenderMaterialInput[];
  scatterLayers?: RenderScatterInput[];
  skins?: RenderSkinInput[];
  textures?: Array<{ index?: number; name?: string; mimeType?: string; bytes?: Uint8Array | null; uri?: string | null }>;
}

/** One move in `updateTransforms`: parts left out stay as they are. */
export interface TransformEdit extends TransformInput { id: string | number }

/** A value for a `uniform()` of `defineMaterial()`. */
export type UniformValue = number | readonly number[] | boolean;

/**
 * Edits of the scene on screen. They are the same on every backend and on the viewer. Each returns false, after a warning that
 * names the problem, when nothing was changed.
 *
 * `ref` for an object: its id, its name, or its pick id as a number. A number is never a place in a list.
 * `ref` for a material: the id of an object or scatter layer, which changes that one alone and gives it a copy of a shared
 * material; or a material's id, name, or the index `addMaterial` returned, which changes everything that wears it.
 */
export interface SceneEdits {
  updateMaterial(ref: string | number, patch: Partial<MaterialInput>): boolean;
  setUniform(ref: string | number, name: string, value: UniformValue): boolean;
  setUniform(ref: string | number, values: Record<string, UniformValue>): boolean;
  /** Set the colour map, or with `slot` any map. Null takes it away. */
  setTexture(ref: string | number, source: ExternalTextureSource | null): boolean;
  setTexture(ref: string | number, slot: string, source: ExternalTextureSource | null): boolean;
  updateTransform(ref: string | number, transform: NumericArray | TransformInput): boolean;
  /** Move many objects in one call. Returns how many were moved. */
  updateTransforms(edits: readonly TransformEdit[]): number;
  setVisible(ref: string | number, visible: boolean): boolean;
  setMesh(ref: string | number, mesh: MeshData): boolean;
  /** `ref`: the id of the object that wears the skin, the skin's id or name, or its place in `scene.skins`. */
  updateSkinMatrices(ref: string | number, jointMatrices: NumericArray): boolean;
  updateMorphWeights(ref: string | number, weights: NumericArray): boolean;
}

export interface HdriOptions {
  intensity?: number;
  /** Radians. */
  rotation?: number;
  background?: boolean;
  /** Width of the baked picture in pixels, or `[width, height]`. Left out, it follows the source. */
  size?: number | readonly [number, number];
}

export interface RenderFrameOptions {
  /** Draw even when the graphics card is still busy. */
  force?: boolean;
  /** `[x, y, width, height]` in pixels. */
  viewport?: readonly number[] | null;
  /** Draw here in place of the canvas. Null shows the frame nowhere: it only makes `camera` the one that `pickAt` uses. */
  targetTexture?: GPUTexture | GPUTextureView | null;
  /** Needed when `targetTexture` is a view. */
  targetFormat?: string;
  /** False keeps what the target already shows. */
  clear?: boolean;
}

export interface RenderToTextureOptions {
  /** Pixels (default 512). */
  width?: number;
  height?: number;
  /** The result of an earlier call, to draw over it. With another size it is destroyed and a new one is made. */
  texture?: ExternalTextureSource | null;
}

export interface WebGpuCinemaRenderer extends SceneEdits {}

/** Baseline WebGPU 1.0 Cinema Render Graph Renderer. `mountViewer()` drives one; use it directly for your own frame loop. */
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
  /** True from the loss of the graphics card until everything was made again. */
  deviceLost: boolean;
  /** Frames drawn so far. */
  readonly frameIndex: number;
  /** The environment in use, with every setting filled in. */
  readonly environment: ResolvedEnvironment;
  readonly lightCount: number;

  constructor(opts?: WebGpuCinemaRendererOptions);

  capabilities(): WebGpuCapabilities;
  init(canvas: HTMLCanvasElement, opts?: WebGpuCinemaRendererOptions & { width?: number; height?: number }): Promise<Record<string, unknown>>;
  resize(width: number, height: number): void;
  /** Resolves when the shaders are compiled. Pictures can arrive later, see `whenTexturesReady`. Nothing carries over from the last scene. */
  setScene(scene: RenderSceneInput | readonly RenderObjectInput[] | MeshData | null): Promise<unknown>;
  whenTexturesReady(): Promise<void>;
  whenHdriReady(): Promise<HdriEnvironment | null>;
  /** What could not be loaded since the last `setScene()`. */
  getLoadErrors(): GpuLoadError[];
  /** Light the scene with an HDR picture, or stop doing so with null. */
  setHDRI(source: HdriSource | null, opts?: HdriOptions): Promise<HdriEnvironment | null>;
  setTAA(enabled: boolean): Promise<void>;
  setSSR(enabled: boolean, strength?: number): Promise<void>;
  /** Forget earlier frames, after a camera cut. */
  resetTAA(): void;

  /** Add an object. False, after a warning, when the id is taken, the mesh is missing or the material is unknown. */
  addObject(object: RenderObjectInput): boolean;
  removeObject(ref: string | number): boolean;
  /** Parts left out keep their value; naming a preset starts from that preset. */
  setEnvironment(env?: EnvironmentInput | PresetName): void;
  setLights(lights?: readonly LightDesc[]): void;
  updateLights(lights: readonly LightDesc[]): void;
  updateLights(index: number, light: Partial<LightDesc>): boolean;
  /** Change light `index`, or add one at the end of the list. */
  updateLight(index: number, light: Partial<LightDesc>): boolean;
  setAOVMode(mode: AOVModeName | number): boolean;

  /** Let the sun's shadows cover things the scene does not know. `getBounds` runs every frame and may return null. */
  registerShadowBounds(id: string, getBounds: () => { center: Vec3Input; radius: number } | null): void;
  unregisterShadowBounds(id: string): void;
  /** Whether the sun's shadow maps reach a point. Null when the last frame had no sun shadow. */
  isInShadowRange(point: Vec3Input): boolean | null;
  /** Where a material of the scene is in the `materials` buffer of the main scene bind group, for shaders of your own. */
  sceneMaterial(index: number): { slot: number; look: ResolvedMaterial } | null;
  /** Ask for single-sample reversed-Z depth every frame, or with false stop asking. Calls are counted. */
  requestDepthResolve(enable?: boolean): void;
  getResolvedDepthView(): GPUTextureView | null;
  getPrevViewProj(): Float32Array;
  hasValidPrevDepth(): boolean;
  getMainSceneBindGroupLayout(): GPUBindGroupLayout | null;
  getMainSceneBindGroup(): GPUBindGroup | null;
  getFrameBuffer(): GPUBuffer | null;
  getMsaaCount(): number;

  addComputePass(desc: CustomComputePassDesc): CustomComputePassHandle;
  addComputePass(id: string, opts: Omit<CustomComputePassDesc, 'id'>): CustomComputePassHandle;
  addRenderPass(desc: CustomRenderPassDesc): CustomRenderPassHandle;
  addRenderPass(id: string, opts: Omit<CustomRenderPassDesc, 'id'>): CustomRenderPassHandle;
  addShadowPass(desc: CustomShadowPassDesc): CustomShadowPassHandle;
  addShadowPass(id: string, opts: Omit<CustomShadowPassDesc, 'id'>): CustomShadowPassHandle;
  addPickPass(desc: CustomPickPassDesc): CustomPickPassHandle;
  addPickPass(id: string, opts: Omit<CustomPickPassDesc, 'id'>): CustomPickPassHandle;
  removePickPass(id: string): void;
  removeCustomPass(id: string): void;
  clearCustomPasses(): void;

  /** Draw a frame. False when none was drawn: before init, while the graphics card is lost, or when it is still busy with two frames. */
  render(camera: RenderCameraInput, timeSec?: number, opts?: RenderFrameOptions): boolean;
  /** Draw what `camera` sees into an `rgba8unorm` texture. It is yours to destroy. Null when nothing was drawn. */
  renderToTexture(camera: RenderCameraInput, timeSec?: number, opts?: RenderToTextureOptions): GPUTexture | null;
  pickAt(x: number, y: number): Promise<GpuPickResult>;
  getTelemetry(): GpuTelemetry;
  runGpuBenchmark(frames?: number, camera?: RenderCameraInput | null): Promise<GpuBenchmarkResult>;
  dispose(): void;
}

/**
 * Write the 160 bytes of a material from `normalizeMaterial()` at `out[o]`. `images` says where its pictures are, null when it has
 * none: flags 1 pictures, 2 emissive picture, 16 in the separate arrays, 32 transmission map.
 */
export declare function packMaterialGpu(
  look: ResolvedMaterial, out: Float32Array, o?: number,
  opts?: { images?: { layer: number; flags: number } | null; customLayerMap?: ReadonlyMap<string, number> | null },
): Float32Array;
export declare function extractReversedZFrustumPlanes(vp: NumericArray, out: Float32Array): void;

export declare function bakeProceduralMaterialArrays(
  device: GPUDevice,
  extraFieldMaterials?: WebGpuCinemaRendererOptions['extraFieldMaterials'],
): Promise<ProceduralMaterialArrayBake>;
export declare function resolveTextureLayer(nameOrIndex: string | number | null | undefined, customLayerMap?: Map<string, number> | null): number;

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
  opts?: Record<string, unknown>,
): ExternalMaterialArrays;

export declare function extractFieldUniforms(
  fg: unknown,
): Array<{ name: string; type: string; defaultValue: number | number[] | boolean }>;

export declare function sniffImageDimensions(
  bytes: ArrayBuffer | ArrayBufferView,
): { width: number; height: number; isKtx2: boolean };

/** Build a custom live-WGSL PBR pipeline shader from a `defineMaterial()` field graph fragment. */
export declare function buildCustomFieldPbrWgsl(
  fieldWgsl: string,
  mode?: 'mesh' | 'scatter' | 'skinned',
): string;

/** Sample exact Gerstner ocean height at `(x, z, time)` matching `WATER_WGSL` 1:1. */
export declare function sampleOceanHeight(x: number, z: number, time?: number, windSpeed?: number, waterLevel?: number): number;
/** Sample exact Gerstner ocean height, 3D displacement, and surface normal matching `WATER_WGSL` 1:1. */
export declare function sampleOceanState(x: number, z: number, time?: number, windSpeed?: number, waterLevel?: number): OceanState;

export declare function isHDR(bytes: ArrayBuffer | Uint8Array): boolean;
export declare function parseHDR(input: ArrayBuffer | Uint8Array): HdriImageData & { data: Float32Array; exposure: number; gamma: number };
export declare function encodeHDR(width: number, height: number, rgbaFloat32: Float32Array): Uint8Array;
/** Brightness of each lamp in the studio. */
export interface StudioHdriSettings {
  /** Times everything (default 1). */
  exposure?: number;
  /** Default 15. */
  keyIntensity?: number;
  /** Default 6.5. */
  fillIntensity?: number;
  /** Default 9.5. */
  rimIntensity?: number;
  /** Default 8. */
  sunIntensity?: number;
}

export declare function createProceduralStudioHDRI(width?: number, height?: number, settings?: StudioHdriSettings): { width: number; height: number; data: Float32Array };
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
export declare const GLASS_SKINNED_WGSL: string;
export declare const CLUSTER_LIGHTS_WGSL: string;
export declare const CULL_COMPUTE_WGSL: string;
export declare const SSR_WGSL: string;
export declare const TAA_WGSL: string;
export declare const BLOOM_WGSL: string;
export declare const COMPOSITE_AGX_WGSL: string;
export declare const PICK_MESH_WGSL: string;
export declare const PICK_SKINNED_WGSL: string;
export declare const PICK_SCATTER_WGSL: string;
