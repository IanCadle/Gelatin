/**
 * @module @gelatin/engine/gpu
 * Gelatin WebGPU Cinema Render Graph public API.
 * 100% baseline WebGPU 1.0 (0 optional features, 0 COOP/COEP headers):
 * Reversed-Z 4x MSAA HDR, 2-cascade PCF CSM, half-res GTAO + SSGI bounce,
 * Gerstner ocean, Beer-Lambert + RGB dispersion glass, 3-level Dual-Kawase bloom,
 * AgX tone mapping, GPU skinning/morphs, external textures, and live `defineMaterial()` pipelines.
 */

import type {
  AreaLightDesc, AreaLightEntry, ClipPlaneInput, ColorInput, DecalDesc, DecalEntry, EnvironmentInput, GelatinScene, GiVolumeDesc,
  MaterialBlendPreset, MaterialInput, MeshData, NumericArray, PointShapeMode, PresetName, RenderLayer, ResolvedEnvironment,
  ResolvedMaterial, ScatterSkyMap, SceneAddOptions, SceneObjectEntry, SceneScatterEntry, SceneStyleInput, StencilStateInput, SunShadowBounds,
  TextureInput, TransformInput, Vec2Input, Vec3, Vec3Input,
} from './core.js';
import type { BakeScatterSkyMapOptions } from './bake.js';
import type { MaterialDesc } from './field.js';
import type {
  GPUAdapter, GPUBindGroup, GPUBindGroupLayout, GPUBindGroupLayoutEntry, GPUBlendState, GPUBuffer, GPUCanvasContext, GPUCommandEncoder,
  GPUComputePassEncoder, GPUComputePipeline, GPUDevice, GPUMultisampleState, GPUQueue, GPURenderPassEncoder, GPURenderPipeline, GPUSampler,
  GPUTexture, GPUTextureView, GPUVertexBufferLayout,
} from './webgpu.js';
import type { FloatingOrigin64 } from './world.js';
import type { AppliedBakedLightingResult, BakedLightingResult, BakedSurfaceMasksResult, BakedSunLayerOptions, BakeLightingOptions, BakeSurfaceMasksOptions } from './bake.js';

export type AOVModeName =
  | 'beauty'
  | 'albedo'
  | 'normal'
  | 'roughness'
  | 'curvature'
  | 'cavity'
  | 'depth'
  | 'pickId'
  | 'diffuse'
  | 'specular'
  | 'motion';

export interface HdriImageData {
  width: number;
  height: number;
  data: Float32Array | Uint16Array;
  exposure?: number;
  gamma?: number;
}

export type HdriSource = string | ArrayBuffer | Uint8Array | HdriImageData;

export interface ExtractedHdriSun {
  dir: [number, number, number];
  color: [number, number, number];
  intensity: number;
  angularDiameterDeg: number;
}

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
  extractedSun?: ExtractedHdriSun | null;
  destroy(): void;
}

/** Casts shadows into the two sun shadow maps. Group 0 holds the frame, group 1 your own resources. */
export interface CustomShadowPassDesc extends CustomPipelineDesc {
  id: string;
  /** Entry points: `vs_shadow`, and no fragment shader unless `fragmentEntry` is given (optional when `pipeline` is supplied). */
  wgsl?: string;
  pipeline?: GPURenderPipeline | null;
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
  directPipeline?: Pipeline | null;
  bindGroupLayout: GPUBindGroupLayout | null;
  directBindGroupLayout?: GPUBindGroupLayout | null;
  broken: boolean;
  /** What `createResources()` returned. */
  resources: Record<string, any>;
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
  /** What `createResources()` returned. */
  resources: Record<string, any>;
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
  /** World-space normal offset in metres for local shadow lookup (default `0.004`, range `[0, 0.255]`). */
  shadowNormalBias?: number;
  /** NDC depth bias for local shadow lookup (default `0.0003`, range `[0, 0.02]`). */
  shadowBias?: number;
  /** Near clip plane in metres for local shadow map projection (default `clamp(range * 0.004, 0.02, 0.25)`). */
  shadowNear?: number;
  /** The glTF node an imported light came from. */
  nodeIndex?: number;
  /** 32-bit lighting/shadow visibility layer bitmask (default `1`; intersects object `layerMask`). */
  layerMask?: number;
  /** Projected gobo / cookie texture (2D for spot/directional, 6-face cubemap or equirectangular for point). */
  cookie?: ExternalTextureSource | null;
  /** Cookie projection blend intensity in `[0, 1]` (default `1`). */
  cookieIntensity?: number;
  /** Directional cookie world footprint in metres (`number` or `[width, height]`). */
  cookieSize?: number | readonly [number, number];
  /** Optional 4x4 projection matrix override for directional/spot cookies. */
  cookieMatrix?: NumericArray | null;
  /** Tile directional cookie texture when `true` instead of clamping (default `false`). */
  cookieRepeat?: boolean;
  /** IESNA LM-63 photometric light profile (ASCII text, bytes, or parsed profile object). */
  ies?: string | ArrayBuffer | Uint8Array | Record<string, unknown> | null;
  /** Scale multiplier applied to IES candela intensity (default `1`). */
  iesIntensityScale?: number;
  /** Use raw IES candela values instead of peak-normalized profile × `intensity` (default `false`). */
  useRawCandela?: boolean;
  /** Exclude moving/dynamic lamps from static `bakeLighting()`. */
  dynamic?: boolean;
  /** Exclude switchable lamps from static `bakeLighting()`. */
  switches?: boolean;
  /** Exclude movable lamps from static `bakeLighting()`. */
  movable?: boolean;
  /** Set `false` to exclude this lamp from static `bakeLighting()`. */
  bakeLighting?: boolean;
}

export interface ExternalTextureOptions {
  /** Automatically re-import/upload new video frames each tick (default `true`). */
  autoUpdate?: boolean;
  /** Vertically flip copied canvas/video frames (default `false`). */
  flipY?: boolean;
  /** Generate GPU mipmap chain on the fallback 2D texture (default `false`; disables zero-copy `GPUExternalTexture`). */
  mipmaps?: boolean;
  /** Interpret color data as sRGB (default `true`). */
  srgb?: boolean;
}

export interface ExternalTextureHandle {
  readonly source: unknown;
  readonly dynamic: true;
  readonly autoUpdate: boolean;
  readonly flipY: boolean;
  readonly mipmaps: boolean;
  readonly srgb: boolean;
  readonly isExternal: boolean;
  readonly texture: GPUTexture | null;
  readonly view: GPUTextureView | null;
  readonly width: number;
  readonly height: number;
  readonly dirty: boolean;
  markDirty(): void;
  update(device?: GPUDevice | null): boolean;
  getExternalTexture(device?: GPUDevice | null): { resource: unknown; isExternal: boolean } | null;
  dispose(): void;
}

export interface PlanarMirrorOptions {
  id?: string;
  /** World-space point on the reflection plane (default `[0, 0, 0]`). */
  pos?: Vec3Input;
  /** Outward reflection plane normal (default `[0, 1, 0]`). */
  normal?: Vec3Input;
  /** Mirror plane `[width, height]` in metres when using the built-in quad mesh (default `[10, 10]`). */
  size?: number | readonly [number, number];
  /** Optional custom mirror mesh (overrides `size`). */
  mesh?: MeshData | null;
  transform?: TransformInput | null;
  /** Offscreen reflection target resolution scale in `[0.125, 1.0]` (default `0.5`). */
  resolutionScale?: number;
  format?: 'rgba16float' | 'rgba8unorm';
  /** Capture opaque meshes, scatter and sky in linear HDR without transparency or post effects.
   * Requires rgba16float, MSAA 1 and no stencil. Other modes use the regular capture. Default false. */
  opaqueOnly?: boolean;
  /** Generate GPU mipmaps for roughness-based glossy reflection blur (default `roughness > 0.02`). */
  mipmaps?: boolean;
  /** Surface roughness in `[0, 1]` driving mipmap blur level (default `0`). */
  roughness?: number;
  /** Subtle UV wave distortion amplitude for wet/rippled surfaces (default `0`). */
  normalDistortion?: number;
  /** Reflection color tint (default `'#ffffff'`). */
  tint?: ColorInput;
  /** Fresnel blend weight in `[0, 1]` (default `1`). */
  fresnel?: number;
  /** Base reflectivity in `[0, 1]` (default `1`). */
  reflectivity?: number;
  /** Oblique/clip-plane bias in metres to prevent self-intersection artifacts (default `0.005`). */
  clipBias?: number;
  /** Optional 32-bit visibility layer bitmask rendered into the reflection pass. */
  layerMask?: number | null;
  /** 32-bit visibility layer bitmask of the mirror surface object itself (default `1`). */
  objectLayerMask?: number;
  renderOrder?: number;
  excludeIds?: readonly (string | number)[];
  /** Frame update cadence (`1` = every frame, `0` = manual `update()` only; default `1`). */
  updateInterval?: number;
  doubleSided?: boolean;
}

export interface PlanarMirrorHandle {
  readonly id: string;
  readonly texture: GPUTexture | null;
  readonly view: GPUTextureView | null;
  readonly lastPose: Record<string, unknown> | null;
  readonly culled: boolean;
  update(camera?: RenderCameraInput | null, time?: number): boolean;
  setPlane(pos?: Vec3Input | null, normal?: Vec3Input | null): void;
  setOptions(patch?: Partial<PlanarMirrorOptions>): void;
  dispose(): void;
}

export interface SelectionHighlightOptions {
  /** Primary visible outline color (default `'#ffaa22'`). */
  color?: ColorInput;
  /** X-ray outline color behind occluding geometry (defaults to `color`). */
  occludedColor?: ColorInput;
  /** Outline thickness in pixels, clamped to `[0, 32]` (default `2.5`). */
  width?: number;
  /** Alias for `width`. */
  outlineWidth?: number;
  /** Visible outline opacity in `[0, 1]` (default `1.0`). */
  opacity?: number;
  /** Occluded X-ray outline opacity in `[0, 1]` (default `0.28`). */
  occludedOpacity?: number;
  /** Alias for `occludedOpacity`. */
  occludedAlpha?: number;
  /** Interior selection tint opacity in `[0, 1]` (default `0.08`). */
  fillOpacity?: number;
  /** Anti-aliased edge feather in pixels (default `0.65`). */
  aaSoftness?: number;
}

/** Picture for a material texture slot: a URL, encoded bytes, raw pixels `{ rgba, width, height }`, an image, or a glTF texture reference. */
export type ExternalTextureSource = TextureInput;

export interface OceanState {
  height: number;
  displacement: Vec3;
  normal: Vec3;
}

export interface CustomPassContext {
  device: GPUDevice;
  queue: GPUQueue;
  pipeline: GPUComputePipeline | GPURenderPipeline;
  directPipeline?: GPURenderPipeline | null;
  bindGroupLayout: GPUBindGroupLayout | null;
  directBindGroupLayout?: GPUBindGroupLayout | null;
  frameUniformBuffer: GPUBuffer;
  mainSceneBindGroupLayout: GPUBindGroupLayout;
  mainSceneBindGroup: GPUBindGroup | null;
  msaa: number;
  renderer: WebGpuCinemaRenderer;
}

export interface PreSkinBufferLayout {
  readonly strideBytes: 48;
  readonly posOffset: 0;
  readonly normOffset: 16;
  readonly tanOffset: 32;
  readonly version: 1;
}

export interface PreSkinSlotInfo {
  offset: number;
  count: number;
  vertexCount: number;
  byteOffset: number;
  byteSize: number;
  stride: 48;
  version: number;
  /**
   * Monotonic ping-pong buffer reallocation counter.
   * Note: `buffer` (`outCur`) alternates between `bufA` and `bufB` on every frame (`phase ^= 1`), so cached
   * compute/render bind groups that reference `slot.buffer` / `ctx.preSkinOutBuf` MUST be keyed by
   * `(slot.buffer, slot.generation)` (or `(outCur, generation)`) rather than `generation` alone!
   */
  generation: number;
  historyValid: boolean;
  /** Reset to `false` at the start of every frame; `true` iff Pass 1 (`PreSkinSystem.dispatch`) actually dispatched this slot on the current frame. */
  dispatched: boolean;
  /** Current-frame ping-pong output buffer (`bufA` on even phase, `bufB` on odd phase). Key bind groups on this buffer identity + `generation`. */
  buffer: GPUBuffer;
  /** Previous-frame ping-pong output buffer (`bufB` on even phase, `bufA` on odd phase). */
  prevBuffer: GPUBuffer | null;
}

export interface PreSkinOutView {
  readonly layout: PreSkinBufferLayout;
  readonly generation: number;
  /** Lookup stable pre-skin vertex slot for an object id (includes per-frame `dispatched` and current ping-pong `buffer`/`prevBuffer`). */
  slotOf(id: string | number): PreSkinSlotInfo | null;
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
  frame: number;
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
  frameBuffer: GPUBuffer | null;
  hdrColorView: GPUTextureView | null;
  opaqueColorView: GPUTextureView | null;
  resolvedDepthView: GPUTextureView | null;
  velocityView: GPUTextureView | null;
  /** Active ping-pong pre-skin output buffer (`48 B/vert { pos, norm, tan }`, alternates `bufA`/`bufB` each frame — key cached bind groups on `(buffer, generation)`). */
  preSkinOutBuf?: GPUBuffer | null;
  /** Previous-frame ping-pong pre-skin buffer used by `MotionVectorPass`. */
  preSkinPrevBuf?: GPUBuffer | null;
  /** Lookup stable pre-skin vertex slot for an object id. */
  getPreSkinSlot?: (id: string | number) => PreSkinSlotInfo | null;
  /** Typed pre-skin buffer layout + multi-slab-safe slot lookup descriptor. */
  preSkinOut?: PreSkinOutView | null;
  /**
   * Mark sun & local shadow caches dirty (e.g. after a `preShadow` pass deforms vertices on a held pose).
   * Calling this during `updateUniforms` or a `preShadow` compute pass refreshes shadows on the **current** frame;
   * calling it during `preOpaque`, `postOpaque`, or `postProcess` (after shadow maps have already rendered) takes effect on the **next** frame.
   */
  invalidateShadows?: () => void;
  /** Acquire WebGPU `timestampWrites` for a single custom pass in this stage when `timestampQueries: true` (else `null`). */
  acquireTimestampWrites?: () => { querySet: unknown; beginningOfPassWriteIndex: number; endOfPassWriteIndex: number } | null;
  /** Acquire raw begin/end query indices to bracket a multi-pass custom `execute(enc, ctx)` stage when `timestampQueries: true`. */
  acquireTimestampSlot?: () => { querySet: unknown; beginIndex: number; endIndex: number } | null;
  frameBindGroup: GPUBindGroup;
  mainSceneBindGroup: GPUBindGroup;
  /** What `createResources()` returned. */
  resources: Record<string, any>;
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

export type CustomComputePassStage = 'preShadow' | 'preOpaque' | 'postOpaque' | 'postProcess';

export interface CustomComputePassDesc {
  id: string;
  wgsl?: string;
  pipeline?: GPUComputePipeline | null;
  entryPoint?: string;
  stage?: CustomComputePassStage;
  needsOpaqueColor?: boolean;
  needsDepth?: boolean;
  needsVelocity?: boolean;
  /** Keep latched sun and local shadow maps updating each frame when this pass deforms shadow-casting geometry. */
  deformsShadowCasters?: boolean;
  bindGroupLayoutEntries?: GPUBindGroupLayoutEntry[];
  workgroups?: [number, number, number] | ((ctx: CustomPassUpdateContext) => [number, number, number]);
  createResources?: (ctx: CustomPassContext) => CustomPassResources;
  updateUniforms?: (ctx: CustomPassUpdateContext) => void;
  beforeDispatch?: (ctx: CustomPassUpdateContext) => void;
  shouldDispatch?: (ctx: CustomPassUpdateContext) => boolean;
  /** Dispatch yourself, in place of `workgroups`. */
  dispatch?: (pass: GPUComputePassEncoder, ctx: CustomPassUpdateContext) => void;
  /** Direct command-encoder hook (e.g. `ComputeGraphRunner.encode(encoder, bindings)`) without requiring `wgsl`. */
  execute?: (encoder: GPUCommandEncoder, ctx: CustomPassUpdateContext) => void;
}

export type CustomComputePassHandle = CustomPassHandle<'compute', CustomComputePassDesc, GPUComputePipeline | null>;

export type CustomRenderPassBlend = 'none' | 'additive' | 'alpha' | 'premultiplied' | GPUBlendState;
export type CustomRenderPassStage = 'postOpaque' | 'transparent' | 'postProcess';

export interface CustomRenderPassDrawContext extends CustomPassUpdateContext {
  pipeline: GPURenderPipeline | null;
  isDirect?: boolean;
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
  /** Entry points: `vs_main` and `fs_main` (optional when `pipeline` or `execute` is provided). */
  wgsl?: string;
  pipeline?: GPURenderPipeline | null;
  directPipeline?: GPURenderPipeline | null;
  directWgsl?: string;
  directFragmentEntry?: string;
  stage?: CustomRenderPassStage;
  needsOpaqueColor?: boolean;
  needsDepth?: boolean;
  needsVelocity?: boolean;
  includeFrameBindGroup?: boolean;
  /** Bind the whole main scene (frame, lights, materials, shadows, sky light) at `@group(0)`. */
  includeMainSceneBindGroup?: boolean;
  blend?: CustomRenderPassBlend;
  depthWrite?: boolean;
  depthCompare?: 'never' | 'less' | 'equal' | 'less-equal' | 'greater' | 'not-equal' | 'greater-equal' | 'always';
  /** Opt-in stencil test/write configuration for custom render passes. */
  stencil?: StencilStateInput | null;
  multisample?: GPUMultisampleState;
  createResources?: (ctx: CustomPassContext) => CustomPassResources;
  updateUniforms?: (ctx: CustomPassUpdateContext) => void;
  draw?: (pass: GPURenderPassEncoder, ctx: CustomRenderPassDrawContext) => void;
  execute?: (encoder: GPUCommandEncoder, ctx: CustomRenderPassDrawContext) => void;
}
export type CustomRenderPassHandle = CustomPassHandle<'render', CustomRenderPassDesc, GPURenderPipeline | null>;

export type ToneMappingMode = 'agx' | 'pbr-neutral' | 'none' | 'extended';

export interface FrameGraphTargets {
  width: number;
  height: number;
  msaa: number;
  swapFormat: string;
  isDirectSwapchain: boolean;
  swapView: GPUTextureView | null;
  clearDepthFirst: boolean;
  colorTexture: GPUTexture | null;
  colorView: GPUTextureView | null;
  opaqueColorTexture: GPUTexture | null;
  opaqueColorView: GPUTextureView | null;
  depthTexture: GPUTexture | null;
  depthView: GPUTextureView | null;
  resolvedDepthTexture: GPUTexture | null;
  resolvedDepthView: GPUTextureView | null;
  stencilView?: GPUTextureView | null;
  ssssDiffuseView?: GPUTextureView | null;
  motionTexture: GPUTexture | null;
  motionView: GPUTextureView | null;
  normalTexture: GPUTexture | null;
  normalView: GPUTextureView | null;
  /** Lazy surface G-buffer target 1 (`rgba8unorm`: `.rgb` = baseColor, `.a` = metallic); `null` when SSR and reflection probes are off. */
  gbufAlbedoMetalTexture?: GPUTexture | null;
  gbufAlbedoMetalView?: GPUTextureView | null;
  /** Lazy surface G-buffer target 2 (`rgb10a2unorm`: `.rg` = 10-bit octahedral world normal, `.b` = 10-bit roughness, `.a` = valid flag); `null` when SSR and reflection probes are off. */
  gbufNormalRoughTexture?: GPUTexture | null;
  gbufNormalRoughView?: GPUTextureView | null;
  reactiveTexture: GPUTexture | null;
  reactiveView: GPUTextureView | null;
  frameUniformBuffer: GPUBuffer | null;
  mainSceneBindGroupLayout: GPUBindGroupLayout | null;
  mainSceneBindGroup: GPUBindGroup | null;
  prevViewProj: Float32Array;
  viewProj: Float32Array;
  hasValidPrevDepth: boolean;
}

export interface VisBufferProvider {
  id: string;
  supportsDirectSwapchain?: boolean;
  resolveDrawsSky?: boolean;
  usePrimitiveIndex?: boolean;
  maxStorageBuffersPerStage?: number;
  maxSampledTexturesPerStage?: number;
  enabled?: () => boolean;
  isActive?: () => boolean;
  prepare?: (ctx: Record<string, unknown>) => void;
  renderVisBuffer?: (encoder: GPUCommandEncoder, ctx: Record<string, unknown>) => void;
  rasterPass?: (encoder: GPUCommandEncoder, ctx: Record<string, unknown>) => void;
  resolveShading?: (encoder: GPUCommandEncoder, ctx: Record<string, unknown>) => void;
  resolvePass?: (encoder: GPUCommandEncoder, ctx: Record<string, unknown>) => void;
  getVisBufferView?: () => GPUTextureView | null;
  getDepthView?: () => GPUTextureView | null;
  getMotionView?: () => GPUTextureView | null;
  getNormalView?: () => GPUTextureView | null;
  destroy?: () => void;
  dispose?: () => void;
}

export type PreLightingHook = (ctx: Record<string, unknown>) => void;

export interface FroxelFogOptions {
  enabled?: boolean;
  /** Froxel grid width in voxels (default `160`). */
  width?: number;
  /** Froxel grid height in voxels (default `90`). */
  height?: number;
  /** Froxel grid depth slices (default `64`). */
  depth?: number;
  /** Base extinction density in inverse meters (default `0.025`). */
  density?: number;
  /** Far plane of the 3D froxel volume in meters; ordinary distance haze starts smoothly here (default `120`). */
  maxDistance?: number;
  /** Exponential vertical falloff above `baseHeight` (default `0.08`). */
  heightFalloff?: number;
  /** World-space reference height in meters where fog density is full (default `0`). */
  baseHeight?: number;
  /** Henyey-Greenstein phase anisotropy `g` in `(-0.95, 0.95)` (default `0.55`). */
  anisotropy?: number;
  /** Temporal reprojection history blend factor in `[0, 0.95]` (default `0.85`). */
  temporalBlend?: number;
  /** Animated wisp noise modulation in `[0, 1]` (default `0.35`). */
  wispStrength?: number;
  /** Optional scattering albedo tint (default `[1, 1, 1]` neutral white so fog matches horizon brightness). */
  color?: readonly [number, number, number];
  /** Alias for `color` scattering albedo tint (default `[1, 1, 1]`). */
  fogColor?: readonly [number, number, number];
  [key: string]: unknown;
}

export interface WebGpuCinemaRendererOptions {
  antialias?: boolean;
  msaa?: 1 | 4;
  ssao?: boolean;
  ssgi?: boolean;
  ssr?: boolean;
  taa?: boolean;
  /** Shadow mode (`true`/`false` for standard CSM, or experimental `'vsm'` / VSM config which warns once; prefer `shadows: true` with optional `shadowBounds`). */
  shadows?: boolean | 'vsm' | Record<string, unknown>;
  /** Enable direct-sun-only screen-space contact shadows in the surface shader (default `false`; WebGPU only, no-op on WebGL 2 / Software; leaves lamps, emissives, haze, glass, water, meshlets, mirrors/side views, and `sunIntensity <= 0` untouched). */
  contactShadows?: boolean;
  /** Optional fixed world-space sun shadow volume (`SunShadowBounds`); `null` uses camera-fitted CSM. */
  shadowBounds?: SunShadowBounds | null;
  /** Automatically re-render sun shadows when the camera moves (default `true`). */
  shadowAutoUpdate?: boolean;
  pbrTexSize?: 128 | 256 | 512 | 1024 | 2048;
  pbrLayers?: readonly (string | number)[];
  prewarmPipelines?: readonly string[];
  gpu?: Promise<{ adapter: GPUAdapter; device: GPUDevice } | null> | { adapter: GPUAdapter; device: GPUDevice } | null;
  shadowSize?: number;
  /** Number of automatic sun shadow cascades (`2 | 3 | 4`, default `2` in 1.x; automatic bounds only — explicit `shadowBounds` keeps its own maps and small scenes keep the single-map shortcut). Four 4096 maps at 16 bits use 128 MiB. When `> 2`, PCSS softness follows the sun's real angular size (`0.533` degrees wide, radius `0.2665` degrees). */
  sunCascades?: 2 | 3 | 4;
  powerPreference?: 'high-performance' | 'low-power';
  alphaMode?: 'opaque' | 'premultiplied';
  toneMapping?: ToneMappingMode;
  autoExposure?: boolean | Record<string, unknown>;
  taau?: boolean | Record<string, unknown>;
  xegtao?: boolean | Record<string, unknown>;
  /** Volumetric froxel fog options (`WebGPU` only; CSM sun shadows + nearby lamps + smooth distance-haze join at `maxDistance`). */
  froxelFog?: boolean | FroxelFogOptions | Record<string, unknown>;
  /** Live toroidal cascaded DDGI global illumination (`'ddgi'` | `'off'` | options, WebGPU-only; samples loaded HDRI sky on ray miss, up to 64 active scene lamps, and energy-conserving multi-bounce with `multiBounceGain` default `1.0`, clamped `<= 1.0`). */
  gi?: 'ddgi' | 'off' | boolean | Record<string, unknown>;
  /** Experimental Runtime Virtual Texturing (RVT) overlay (warns once: repaints upward-facing surfaces without a per-object mask and wipes out normal shadows/lamp light; prefer standard PBR or `defineMaterial()`). */
  rvt?: boolean | Record<string, unknown>;
  /** Atmosphere backend (`'planet'` for orbital Hillaire multi-scattering atmosphere). */
  atmosphere?: 'planet' | 'legacy' | Record<string, unknown>;
  /** Hybrid compute software rasterization for micro-triangle meshlet clusters. */
  swRaster?: boolean | 'auto' | Record<string, unknown>;
  /** Sector-quantized 64-bit floating-origin configuration for large worlds. */
  floatingOrigin?: boolean | Record<string, unknown>;
  pathTrace?: boolean | Record<string, unknown>;
  decals?: readonly DecalDesc[] | readonly DecalEntry[];
  areaLights?: readonly AreaLightDesc[] | readonly AreaLightEntry[];
  dof?: boolean | Record<string, unknown>;
  reflectionProbes?: readonly Record<string, unknown>[];
  /** Opt-in GGX VNDF importance-sampled glossy SSR (`SsrHybridPass` reading the lazy 2-target surface G-buffer; supports `{ samples, maxRoughness, maxSteps, thickness, halfRes, temporalBlend }`). */
  ssrVndf?: boolean | Record<string, unknown>;
  preSkin?: boolean | Record<string, unknown>;
  style?: SceneStyleInput;
  oceanIfft?: boolean | Record<string, unknown>;
  wboit?: boolean;
  preLightingHook?: PreLightingHook | null;
  /** Experimental option not yet wired into live lamp shadows (warns once; renderer still uses the fixed 12-slice local shadow array with `shadows: true`). */
  localShadowAtlas?: boolean | Record<string, unknown>;
  /** Physical camera exposure settings; warns once when computed exposure falls below the renderer's `0.05` floor. */
  cameraExposure?: Record<string, unknown>;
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
  /** Texture sampler anisotropic filtering level (`4 | 8 | 16`, default `4` in 1.x). Recommended: `16` on desktop, `8` on medium, `4` on mobile. */
  anisotropy?: 4 | 8 | 16;
  /** TAA current-frame weight at full motion, 0.1 to 0.5. Defaults to 0.1. */
  taaMotionWeight?: number;
  /** Multiplier for the Halton sub-pixel TAA jitter spread (default `1`). */
  taaJitterScale?: number;
  /** Opt-in single-frame spatial edge smoothing in composite when TAA and TAAU are off (default `false`). */
  edgeSmoothing?: boolean;
  /** Optional baked top-down sky-visibility shade map for scattered ground layers (`receiveSkyMap !== false`). */
  scatterSkyMap?: ScatterSkyMap | null;
  /** Exponential-backoff delays (ms) for TDR device-loss recovery (default `[200, 600, 1500]`). */
  recoveryBackoffMs?: readonly number[];
  /** Maximum cached custom field material pipelines before LRU eviction. */
  maxFieldPipelines?: number;
  /** Opt-in WebGPU timestamp-query pass profiling (`gpuFrameMs` & `passTimingsMs` when supported). */
  timestampQueries?: boolean;
  /** Opt-in WebGPU device-level allocation ledger (`vramLedger` on `getTelemetry()`, tracking every buffer & texture on the device). */
  trackVram?: boolean;
  onDeviceLost?: (info: { reason?: string; message?: string }) => void;
  onDeviceRestored?: (info?: { device: GPUDevice; lostCount: number; invalidateTextures: boolean }) => void;
  onDeviceLostPermanent?: (error: Error) => void;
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
  gpuCulling: boolean;
  directSwapchain: boolean;
  rteFloat64: boolean;
  optionalFeatures: string[];
  isMobileTbdr: boolean;
  hdrCanvas: boolean;
  wboit: boolean;
  preSkinning: boolean;
  timestampQueries: boolean;
  externalTextures: boolean;
  taau: boolean;
  xegtao: boolean;
  froxelFog: boolean;
  autoExposure: boolean;
  dof: boolean;
  decals: boolean;
  areaLights: boolean;
  style: boolean;
  vsm: boolean;
  rvt: boolean;
  reflectionProbes: boolean;
  zBinning: boolean;
  visBufferHook: boolean;
  ssss?: boolean;
  strands?: boolean;
  deepOpacityMaps?: boolean;
  nativeHost?: boolean;
  rayQuery?: boolean;
  rayQueryBackend?: 'vulkan' | 'dx12' | 'metal' | null;
  nativeUpscalers?: Array<'metalfx' | 'dlss-sr'>;
  activeUpscaler?: 'taau' | 'sgsr2' | 'metalfx' | 'dlss-sr' | null;
  nativeHud?: boolean;
  [feature: string]: unknown;
}

export interface GpuVramLedgerEntry {
  label: string;
  kind: 'texture' | 'buffer';
  count: number;
  bytes: number;
  mb: number;
}

export interface GpuVramLedgerSnapshot {
  liveBytes: number;
  peakBytes: number;
  texturesBytes: number;
  buffersBytes: number;
  liveMB: number;
  peakMB: number;
  texturesMB: number;
  buffersMB: number;
  liveTextures: number;
  liveBuffers: number;
  totalCreated: number;
  totalDestroyed: number;
  byLabel: GpuVramLedgerEntry[];
}

/** Numbers of the last frame. Frame rate is the time between frames, and null until two were drawn. */
export interface GpuTimestampSample {
  frameId: number;
  gpuFrameMs: number;
  gpuFrameSpanMs: number;
  passTimingsMs: Record<string, number>;
}

export interface GpuTimingsSnapshot {
  cpuSubmitMs: number;
  gpuFrameMs: number | null;
  gpuFrameSpanMs: number | null;
  gpuSampleFrameId: number | null;
  gpuDroppedSamples: number;
  passTimingsMs: Record<string, number> | null;
  samples: GpuTimestampSample[];
}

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
  ssao: boolean;
  ssgi: boolean;
  ssr: boolean;
  taa: boolean;
  /** Whether an HDR picture lights the scene. */
  hdri: boolean;
  shadowCascades: number;
  deviceLost: boolean;
  /** Count of WebGPU `uncapturederror` events observed on the active device. */
  uncapturedErrors: number;
  /** Current viewport sub-rect DRS scale (`0.5..1.0`). */
  drsScale: number;
  /** Sum of timed GPU pass durations in milliseconds (when `timestampQueries: true` & supported; else `null`). */
  gpuFrameMs: number | null;
  /** First-to-last GPU timestamp span across built-in and custom passes in milliseconds (`null` until sampled). */
  gpuFrameSpanMs?: number | null;
  /** Frame index corresponding to the latest completed GPU timestamp sample (`null` until sampled). */
  gpuSampleFrameId?: number | null;
  /** Count of frames whose timestamp resolve was skipped because all 3 readback ring slots were still mapping. */
  gpuDroppedSamples?: number;
  /** Per-pass GPU timestamp durations in milliseconds (including `custom` when `timestampQueries: true`; else `null`). */
  passTimingsMs: Record<string, number> | null;
  /** Per-category estimated GPU VRAM usage in megabytes. */
  vramBreakdownMB: Record<string, number>;
  /** Exact WebGPU device-level allocation ledger (populated when `trackVram: true`; `null` otherwise). */
  vramLedger?: GpuVramLedgerSnapshot | null;
  /** Bytes uploaded via `queue.writeBuffer` in the last rendered frame. */
  uploadBytesLastFrame: number;
  /** Cumulative bytes uploaded via `queue.writeBuffer`. */
  uploadBytesTotal: number;
  /** Sun CSM & local shadow culling/caching counters for the last frame. */
  shadowStats: { sunCulled: number; localCulled: number; localCacheHits: number; localDraws: number };
  /** Whether WebGPU subgroup compaction is active in the GPU culling pass. */
  subgroupsCulling: boolean;
  /** Whether compute pre-skinning is active. */
  preSkinning: boolean;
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
  /** Parent object id when hitting a per-group `MeshData.groups` slice. */
  parentId?: string;
  /** Zero-based index inside `MeshData.groups` when hitting a per-group slice. */
  groupIndex?: number;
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
  /** A description, an array of descriptions (paired with `mesh.groups`), or the id, name or index of one in `scene.materials`. */
  material?: RenderMaterialInput | readonly (RenderMaterialInput | string | number)[] | string | number;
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
  material?: RenderMaterialInput | readonly (RenderMaterialInput | string | number)[] | string | number;
}

/** Everything a scene may hold. `createScene()` and `loadGLB()` return one; plain data works as well. */
export interface RenderSceneInput extends Partial<Pick<GelatinScene, 'environment' | 'lights'>> {
  objects?: RenderObjectInput[];
  materials?: RenderMaterialInput[];
  scatterLayers?: RenderScatterInput[];
  skins?: RenderSkinInput[];
  giVolumes?: readonly GiVolumeDesc[];
  style?: SceneStyleInput;
  decals?: readonly DecalEntry[];
  areaLights?: readonly AreaLightEntry[];
  /** Optional baked top-down sky-visibility shade map for scattered ground layers. */
  scatterSkyMap?: ScatterSkyMap | null;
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
 * `setUniform()` does not reach meshlets that are attached already: they keep the values from `attachMeshletRuntime()`.
 */
export interface SceneEdits {
  updateMaterial(ref: string | number, patch: Partial<MaterialInput>): boolean;
  setUniform(ref: string | number, name: string, value: UniformValue): boolean;
  setUniform(ref: string | number, values: Record<string, UniformValue>): boolean;
  /** Set the colour map, or with `slot` any map. Null takes it away. */
  setTexture(ref: string | number, source: ExternalTextureSource | null): boolean;
  setTexture(ref: string | number, slot: string, source: ExternalTextureSource | null): boolean;
  updateTransform(ref: string | number, transform: NumericArray | TransformInput): boolean;
  /** Fast zero-allocation position-only transform update by numeric coordinates. */
  updateTransformXYZ(ref: string | number, x: number, y: number, z: number): boolean;
  /** Batch zero-allocation position update: `ids[i]` -> `(xyz[i*3], xyz[i*3+1], xyz[i*3+2])`. Returns how many were moved. */
  updatePositions(ids: readonly (string | number)[], xyz: NumericArray): number;
  /** Move many objects in one call. Returns how many were moved. */
  updateTransforms(edits: readonly TransformEdit[]): number;
  setVisible(ref: string | number, visible: boolean): boolean;
  /** Set explicit per-object render sort order (lower draws first; default `0`). */
  setRenderOrder(ref: string | number, renderOrder: number): boolean;
  /** Set 32-bit visibility/pick/shadow layer bitmask for an object (default `1`). */
  setLayerMask(ref: string | number, layerMask: number): boolean;
  setMesh(ref: string | number, mesh: MeshData): boolean;
  /** In-place partial or full vertex slab streaming (`0` index/pipeline/bind-group rebuilds). */
  updateMeshVertices(ref: string | number | MeshData, patch: MeshVertexPatch, opts?: UpdateMeshVerticesOptions): boolean;
  /** `ref`: the id of the object that wears the skin, the skin's id or name, or its place in `scene.skins`. */
  updateSkinMatrices(ref: string | number, jointMatrices: NumericArray): boolean;
  updateMorphWeights(ref: string | number, weights: NumericArray): boolean;
}

export interface MeshVertexPatch {
  positions?: Float32Array | ArrayLike<number>;
  pos?: Float32Array | ArrayLike<number>;
  normals?: Float32Array | ArrayLike<number>;
  norm?: Float32Array | ArrayLike<number>;
  uvs?: Float32Array | ArrayLike<number>;
  uv?: Float32Array | ArrayLike<number>;
  uvs1?: Float32Array | ArrayLike<number>;
  attributes?: Float32Array | ArrayLike<number>;
  attr?: Float32Array | ArrayLike<number>;
  colors?: Float32Array | Uint8Array | ArrayLike<number>;
  col?: Float32Array | Uint8Array | ArrayLike<number>;
  tangents?: Float32Array | ArrayLike<number>;
  sizes?: Float32Array | ArrayLike<number>;
  surfaceMasks?: Uint8Array | Float32Array | ArrayLike<number>;
}

export interface UpdateMeshVerticesOptions {
  startVertex?: number;
  vertexCount?: number;
  recomputeNormals?: boolean;
  bounds?: { min: Vec3Input; max: Vec3Input } | { center: Vec3Input; half?: Vec3Input; radius: number };
  tightBounds?: boolean;
  isolate?: boolean;
  resetTaa?: boolean;
  /** Preserve previous positions in a vertex-readable `prevPosBuf` so `MotionVectorPass` emits exact dynamic vertex velocity. */
  motionActive?: boolean;
}

export interface DrawPointsOptions {
  id?: string;
  positions?: Float32Array | readonly Vec3Input[];
  colors?: Float32Array | Uint8Array | readonly number[];
  sizes?: Float32Array | readonly number[];
  color?: ColorInput;
  opacity?: number;
  size?: number;
  sizeAttenuation?: boolean;
  shape?: PointShapeMode;
  texture?: ExternalTextureSource;
  blending?: MaterialBlendPreset;
  blend?: GPUBlendState;
  depthTest?: boolean;
  depthWrite?: boolean;
  transform?: TransformInput;
}

export interface AddSpriteOptions {
  pos?: Vec3Input;
  scale?: Vec2Input | Vec3Input | number;
  rotation?: number;
  center?: Vec2Input;
  sizeAttenuation?: boolean;
  cylindrical?: boolean;
  color?: ColorInput;
  opacity?: number;
  texture?: ExternalTextureSource;
  uvOffset?: Vec2Input;
  uvScale?: Vec2Input;
  alphaCutoff?: number;
  blending?: MaterialBlendPreset;
  blend?: GPUBlendState;
  depthTest?: boolean;
  depthWrite?: boolean;
}

export interface DrawLinesOptions {
  id?: string;
  color?: ColorInput;
  colors?: Float32Array | Uint8Array | readonly number[];
  opacity?: number;
  width?: number;
  lineWidth?: number;
  worldUnits?: boolean;
  pairs?: boolean;
  closed?: boolean;
  dashSize?: number;
  gapSize?: number;
  blending?: MaterialBlendPreset;
  depthTest?: boolean;
  depthWrite?: boolean;
  layerMask?: number;
  renderOrder?: number;
}

export interface HdriOptions {
  intensity?: number;
  /** Radians. */
  rotation?: number;
  background?: boolean;
  /** Width of the baked reflection picture in pixels, or `[width, height]`. Left out, it picks a power of two between `256` and `512` in 1.x; pass e.g. `1024` or `2048` for sharper mirror reflections. */
  size?: number | readonly [number, number];
  /** Opt-in: detect a single compact sun peak above the horizon (under ~1 deg wide), remove it from the diffuse IBL and reflection textures, and populate the scene sun light if the author set none. */
  extractSun?: boolean;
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

export interface OceanIfftOptions {
  enabled?: boolean;
  size?: 128 | 256;
  cascades?: number;
  cascadeLengths?: readonly number[];
  windSpeed?: number;
  windDir?: readonly [number, number] | Vec3Input;
  choppiness?: number;
  fetch?: number;
  depth?: number;
  swellStrength?: number;
  foamThreshold?: number;
  foamDecay?: number;
  waterLevel?: number;
  [extra: string]: unknown;
}

export interface OceanIfftSimulation {
  readonly size: number;
  readonly cascades: number;
  readonly cascadeLengths: readonly number[];
  readonly displacementView?: GPUTextureView;
  readonly slopeView?: GPUTextureView;
  readonly foamView?: GPUTextureView;
  readbackHeight?(x: number, z: number): Promise<{ height: number; displacement: [number, number, number]; waterLevel: number }>;
  readbackHeights?(points: ReadonlyArray<readonly [number, number] | readonly [number, number, number] | { x: number; z: number }>): Promise<Array<{ height: number; displacement: [number, number, number]; waterLevel: number }>>;
  readonly causticView?: GPUTextureView;
  [extra: string]: unknown;
}

export type ShoreBathymetrySource =
  | ((x: number, z: number) => number)
  | { heights: Float32Array; width: number; height: number; size?: number };

export interface ShoreBathymetryOptions {
  extent?: number;
  resolution?: number;
  waterLevel?: number;
  center?: readonly [number, number];
}

export interface ShoreBathymetryResult {
  texture: GPUTexture;
  view: GPUTextureView;
  extent: number;
  resolution: number;
  center: [number, number];
}

export interface OceanDebugViews {
  displacementView: GPUTextureView;
  slopeView: GPUTextureView;
  foamView: GPUTextureView;
  causticView: GPUTextureView;
  shoreView: GPUTextureView;
  size: number;
  cascades: number;
  cascadeLengths: readonly number[];
  sampleSpectrumPreview(outRgba: Uint8ClampedArray, size: number, time?: number, cascade?: number): void;
}

export type RttAovSemantic = 'beauty' | 'normal' | 'albedo' | 'roughness' | 'depth' | 'pickId';

export interface MrtColorAttachmentSpec {
  format?: string;
  aov?: RttAovSemantic;
  texture?: GPUTexture | null;
  view?: GPUTextureView | null;
  loadOp?: 'clear' | 'load';
  clearValue?: { r: number; g: number; b: number; a: number } | readonly [number, number, number, number];
}

export interface GpuRenderToTextureHandle {
  texture: GPUTexture;
  view: GPUTextureView;
  textures: readonly GPUTexture[];
  views: readonly GPUTextureView[];
  depthTexture: GPUTexture | null;
  depthView: GPUTextureView | null;
  width: number;
  height: number;
  format: string;
  formats: readonly string[];
  mipLevelCount: number;
  destroy(): void;
  dispose(): void;
}

export interface RenderToCubemapOptions {
  size?: number;
  near?: number;
  far?: number;
  format?: 'rgba16float' | 'rgba8unorm';
  mipmaps?: boolean;
  pmrem?: boolean;
  computeSH?: boolean;
  excludeIds?: readonly (string | number)[] | Set<string | number> | null;
  target?: GpuCubemapHandle | null;
  clipPlanes?: readonly ClipPlaneInput[] | null;
}

export interface GpuCubemapHandle {
  texture: GPUTexture;
  cubeView: GPUTextureView;
  rawTexture: GPUTexture;
  faceViews: readonly GPUTextureView[];
  pmremTexture: GPUTexture | null;
  shCoefficients: Float32Array | null;
  shReady?: Promise<Float32Array | null> | null;
  size: number;
  format: string;
  mipLevelCount: number;
  dimension: 'cube';
  destroy(): void;
  dispose(): void;
}

export interface ReflectionProbeDesc {
  id: string;
  center: Vec3Input;
  boxMin: Vec3Input;
  boxMax: Vec3Input;
  size?: number;
  near?: number;
  far?: number;
  blendDistance?: number;
  intensity?: number;
  priority?: number;
  excludeIds?: readonly (string | number)[];
  cubemap?: GpuCubemapHandle | null;
  updateMode?: 'once' | 'manual' | 'realtime';
}

export type MaterialExternalTextureBinding =
  | GPUTextureView
  | GPUTexture
  | { view?: GPUTextureView; texture?: GPUTexture; sampler?: GPUSampler };

export interface RenderToTextureOptions {
  /** Pixels (default 512). */
  width?: number;
  height?: number;
  /** The result of an earlier call, to draw over it. With another size/format/mipCount it is destroyed and a new one is made. */
  texture?: ExternalTextureSource | GpuRenderToTextureHandle | null;
  /** Color target format (`'rgba8unorm'` default, or `'rgba16float'` for linear HDR reflections). */
  format?: 'rgba8unorm' | 'rgba16float' | string;
  /** Draw only opaque meshes, scatter and sky for single-target rgba16float with MSAA 1 and no stencil.
   * Other configurations use the regular capture. Default false. */
  opaqueOnly?: boolean;
  /** Generate full mipmap chain on GPU after rendering (default `false`). */
  mipmaps?: boolean;
  /** Optional world-space oblique near clip plane `[nx, ny, nz, d]` keeping `dot(N, P) + d >= 0`. */
  clipPlane?: readonly [number, number, number, number] | Float32Array | null;
  /** Optional object/scatter IDs excluded cleanly for this RTT render without mutating scene visibility. */
  excludeIds?: readonly (string | number)[] | Set<string | number> | null;
  /** Optional 32-bit visibility layer bitmask override for this offscreen render (default: active camera layerMask). */
  layerMask?: number;
  /** When `true`, returns `{ texture, view, textures, views, depthTexture, depthView, width, height, format, formats, mipLevelCount, destroy, dispose }` directly with zero CPU readback. */
  gpuTexture?: boolean;
  /** Multi-attachment MRT specification (`1..8` targets, `<= 32` B/sample). Single-target path untouched when omitted. */
  colorAttachments?: readonly MrtColorAttachmentSpec[];
  /** Expose and retain the offscreen depth(-stencil) attachment on the returned handle (default `false`). */
  depthTexture?: boolean | GPUTexture;
  /** Allocate `depth24plus-stencil8` for the offscreen RTT pass (default `false` -> `depth32float`). */
  stencil?: boolean;
  /** Skip built-in MRT AOV scene draw when supplying a custom `draw` callback (default `false`). */
  customOnly?: boolean;
  /** Optional custom MRT draw callback invoked inside the MRT render pass. */
  draw?: (ctx: { pass: GPURenderPassEncoder; encoder: GPUCommandEncoder; views: readonly GPUTextureView[]; depthView: GPUTextureView }) => void;
}

/** GPU compute surface-binding descriptor pinning strand roots to a target mesh's deformed or rigid triangles (GE-131). */
export interface StrandSurfaceBinding {
  /** Scene object ID of the target surface mesh (reads deformed `preSkin` `outCur` when skinned, or static vertex slab otherwise). */
  targetId: string | number;
  /** Per-strand triangle index on the target mesh (`length >= strandCount`). */
  triangleIndices: Uint32Array | Uint16Array | ArrayLike<number>;
  /** Per-strand barycentric coordinates: `(u, v)` with `w0 = 1 - u - v, w1 = u, w2 = v` (`length >= strandCount * 2`), or explicit `(w0, w1, w2)` (`length >= strandCount * 3`). */
  barycentrics: Float32Array | ArrayLike<number>;
  /** Optional rest-pose target mesh vertex positions (`3` floats/vertex, metres); defaults to the target mesh's rest positions in the scene. */
  restPositions?: Float32Array | ArrayLike<number> | null;
  /** Optional rest-pose target mesh vertex normals (`3` floats/vertex); used as fallback for degenerate triangles. */
  restNormals?: Float32Array | ArrayLike<number> | null;
  /** Optional rest-pose target mesh vertex tangents (`4` floats/vertex); used as fallback for degenerate triangles. */
  restTangents?: Float32Array | ArrayLike<number> | null;
}

/** Options object accepted by `computeStrandAbsorption(params)`. */
export interface StrandAbsorptionParams {
  /** Linear or hex/CSS base reflectance converted via Chiang (2016) mapping (default `[0.18, 0.11, 0.06]`). */
  color?: ColorInput;
  /** Alias for `color`. */
  baseColor?: ColorInput;
  /** Melanin concentration in `[0, 1]` (`0` = white/blonde, `1` = jet black; overrides `color` when set). */
  melanin?: number | null;
  /** Pheomelanin redness ratio in `[0, 1]` (default `0.35`). */
  melaninRedness?: number;
  /** Explicit RGB volumetric absorption `sigma_a` per fibre radius (clamped `>= 0`; overrides `melanin` and `color`). */
  absorption?: Vec3Input | null;
  /** Azimuthal roughness `beta_N` in `[0.05, 1.0]` used when converting `color` to `sigma_a` (default `0.35`). */
  azimuthalRoughness?: number;
  /** Alias for `azimuthalRoughness` (`[0.05, 1.0]`, default `0.35`). */
  betaN?: number;
}

/** Descriptor for a curve-expanded strand set (hair, fur, whiskers, grass, fibres) shaded with d'Eon/Chiang 3-lobe BSDF + 4-layer DOM. */
export interface StrandDesc {
  /** Packed control-vertex positions `[x0, y0, z0, ...]` in metres (`length = totalCvs * 3`). */
  curvePositions?: Float32Array | ArrayLike<number>;
  /** Optional previous-frame control-vertex positions in metres (`length = totalCvs * 3`) for exact TAAU motion vectors on frame 0. */
  prevCurvePositions?: Float32Array | ArrayLike<number>;
  /** Per-CV fibre **radius** in metres (`length = totalCvs`, clamped `>= 1e-5`), or a single uniform radius scalar in metres. */
  curveRadii?: Float32Array | ArrayLike<number> | number;
  /** Prefix-sum CV offset per strand (`length = strandCount + 1`, starting at `0` and ending at `totalCvs`). */
  curveOffsets?: Uint32Array | ArrayLike<number>;
  /** Alias for `curveOffsets`. */
  strandOffsets?: Uint32Array | ArrayLike<number>;
  /** Fixed number of CVs per strand (`>= 2`) when `curveOffsets` is omitted (defaults to all CVs as one strand). */
  pointsPerStrand?: number;
  /** Zero-copy external GPU storage buffer containing packed CVs (`stride = bufferStrideFloats * 4` bytes; overrides `curvePositions`). */
  curveBuffer?: GPUBuffer | null;
  /** Optional previous-frame external GPU storage buffer paired with `curveBuffer` for exact motion vectors. */
  prevCurveBuffer?: GPUBuffer | null;
  /** Float stride per CV inside `curveBuffer` / `prevCurveBuffer`: `3` (`xyz`) or `4` (`xyz + radius`, default `4`). */
  bufferStrideFloats?: 3 | 4;
  /** Total control-vertex count inside `curveBuffer` (inferred from `curveBuffer.size` when omitted). */
  vertexCount?: number;
  /** Alias for `vertexCount`. */
  cvCount?: number;
  /** Uniform fallback fibre **radius** in metres (clamped `>= 1e-5`, default `0.0005` = `0.5 mm`). */
  radius?: number;
  /** Alias for `radius` (metres, clamped `>= 1e-5`, default `0.0005`). */
  defaultRadius?: number;
  /** Root fibre **radius** in metres for automatic linear root-to-tip tapering when `curveRadii` is omitted (`>= 1e-5`). */
  rootRadius?: number;
  /** Tip fibre **radius** in metres for automatic linear root-to-tip tapering when `curveRadii` is omitted (`>= 1e-5`, default `0.25 * rootRadius`). */
  tipRadius?: number;
  /** Base diffuse/body reflectance color converted to Chiang `sigma_a` when `melanin` and `absorption` are omitted (default `[0.18, 0.11, 0.06]`). */
  color?: ColorInput;
  /** Alias for `color`. */
  baseColor?: ColorInput;
  /** Melanin pigment concentration in `[0, 1]` (`0` = pale/white, `1` = jet black; overrides `color` when non-null). */
  melanin?: number;
  /** Pheomelanin redness ratio in `[0, 1]` controlling warm ginger/auburn hue (default `0.35`). */
  melaninRedness?: number;
  /** Explicit RGB volumetric absorption `sigma_a` **per fibre radius** (clamped `>= 0`; overrides `melanin` and `color`). */
  absorption?: Vec3Input;
  /** Longitudinal roughness `beta_M` along the fibre axis, clamped `[0.05, 1.0]` (default `0.28`). */
  roughness?: number;
  /** Alias for `roughness` (`[0.05, 1.0]`, default `0.28`). */
  betaM?: number;
  /** Azimuthal roughness `beta_N` around the fibre cross-section, clamped `[0.05, 1.0]` (default `0.35`). */
  azimuthalRoughness?: number;
  /** Alias for `azimuthalRoughness` (`[0.05, 1.0]`, default `0.35`). */
  betaN?: number;
  /** Cuticle scale tilt angle in **degrees** (`R` shifts `-2*alpha`, `TT` `+alpha`, `TRT` `+4*alpha`; default `2.5` deg). */
  cuticleTilt?: number;
  /** Alias for `cuticleTilt` in **degrees** (default `2.5` deg). */
  alpha?: number;
  /** Fibre index of refraction, clamped `>= 1.01` (default `1.55` for human keratin). */
  ior?: number;
  /** Zinke (2008) dual-scattering multiple-scatter energy weight, clamped `[0, 1]` (default `0.85`). */
  dualScatter?: number;
  /** Per-strand melanin/roughness variation amplitude, clamped `[0, 0.5]` (default `0.08`). */
  colorVariation?: number;
  /** Minimum screen-space ribbon width in **pixels** for sub-pixel coverage anti-aliasing (clamped `>= 2.0`, default `2.0`). */
  minPixelWidth?: number;
  /** Global fibre coverage/opacity multiplier, clamped `[0, 1]` (default `1.0`). */
  opacity?: number;
  /** Enable WBOIT feathered soft tips past `tipFadeStart` (default `false`). */
  softTips?: boolean;
  /** Normalized root-to-tip parameter `v` where `softTips` WBOIT feathering begins, clamped `[0.05, 0.99]` (default `0.78`). */
  tipFadeStart?: number;
  /** Whether strands cast 4-layer Deep Opacity Map self- and receiver-shadows (default `true`). */
  castShadow?: boolean;
  /** Whether strands receive scene CSM shadows and 4-layer DOM self-shadowing (default `true`). */
  receiveShadow?: boolean;
  /** Optical density multiplier accumulated into the 4-layer Deep Opacity Map (`>= 0`, default `1.0`). */
  domDensity?: number;
  /** Resolution in pixels of the square Deep Opacity Map atlas created on first strand init, clamped `[128, 1024]` (default `512`). */
  domSize?: number;
  /** Toggle visibility without removing GPU buffers (default `true`). */
  visible?: boolean;
  /** 32-bit visibility layer bitmask matched against camera `layerMask` (default `1`). */
  layerMask?: number;
  /** Unsigned integer seed for deterministic per-strand color variation and stochastic IGN dithering (default auto-incrementing). */
  seed?: number;
  /** Optional skinned object ID whose joint `rootJointIndex` drives the strand set's rigid root transform. */
  rootSkinId?: string | number | null;
  /** Joint index inside `rootSkinId` used as rigid parent transform (`>= 0`, default `0`). */
  rootJointIndex?: number;
  /** Optional GPU compute surface binding pinning strand roots to a target mesh's deformed triangles every frame (GE-131). */
  surfaceBinding?: StrandSurfaceBinding | null;
  /** Optional per-strand melanin array in `[0, 1]` (`length >= strandCount`; overrides uniform `melanin`/`absorption`, GE-132). */
  strandMelanin?: Float32Array | ArrayLike<number> | null;
  /** Optional per-strand pheomelanin redness array in `[0, 1]` (`length >= strandCount`; defaults to `melaninRedness`, GE-132). */
  strandRedness?: Float32Array | ArrayLike<number> | null;
  /** Optional per-strand deterministic seed array (`length >= strandCount`, float `[0, 1]` or uint32; overrides hash seed, GE-132). */
  strandSeed?: Uint32Array | Float32Array | ArrayLike<number> | null;
  /** Optional per-CV linear RGB (`length = totalCvs * 3`) or RGBA (`length = totalCvs * 4`, alpha modulates coverage) pigment tint (GE-132). */
  cvColors?: Float32Array | ArrayLike<number> | null;
  /** Optional per-CV melanin array in `[0, 1]` (`length >= totalCvs`) interpolated along each segment for root-to-tip ombré/graying (GE-132). */
  cvMelanin?: Float32Array | ArrayLike<number> | null;
  /** Local-to-world transform of the strand set (default identity). */
  transform?: TransformInput;
  /** Optional explicit bounding sphere `{ center, radius }` in local metres (auto-computed from `curvePositions` when omitted). */
  bounds?: { center: Vec3Input; radius: number };
}

export type StrandPatch = Partial<StrandDesc>;

export interface AlignedStorageSlice {
  offset: number;
  size: number;
  relByteOffset: number;
}

export interface WebGpuCinemaRenderer extends SceneEdits {}

/** Baseline WebGPU 1.0 Cinema Render Graph Renderer. `mountViewer()` drives one; use it directly for your own frame loop. */
export declare class WebGpuCinemaRenderer {
  opts: WebGpuCinemaRendererOptions;
  canvas: HTMLCanvasElement | null;
  context: GPUCanvasContext | null;
  adapter: GPUAdapter | null;
  device: GPUDevice | null;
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
  /** Active viewport sub-rect DRS scale (`0.5..1.0`). */
  readonly drsScale: number;

  constructor(opts?: WebGpuCinemaRendererOptions);

  capabilities(): WebGpuCapabilities;
  init(canvas: HTMLCanvasElement, opts?: WebGpuCinemaRendererOptions & { width?: number; height?: number }): Promise<Record<string, unknown>>;
  resize(width: number, height: number): void;
  getDrsScale(): number;
  setDrsScale(scale: number): number;
  /** Resolves when the shaders are compiled. Pictures can arrive later, see `whenTexturesReady`. Nothing carries over from the last scene. */
  setScene(scene: RenderSceneInput | readonly RenderObjectInput[] | MeshData | null): Promise<unknown>;
  whenTexturesReady(): Promise<void>;
  /** Wait until material textures, HDRI/HDR targets, and all async GPU pipelines finish compiling. */
  whenReady(): Promise<void>;
  /** Schedule deferred material variants for subsequent draws, one per idle interval. */
  resumeMaterialVariants(): void;
  whenHdriReady(): Promise<HdriEnvironment | null>;
  /** What could not be loaded since the last `setScene()`. */
  getLoadErrors(): GpuLoadError[];
  /** Light the scene with an HDR picture, or stop doing so with null. */
  setHDRI(source: HdriSource | null, opts?: HdriOptions): Promise<HdriEnvironment | null>;
  setTAA(enabled: boolean): Promise<void>;
  setSSR(enabled: boolean, strength?: number): Promise<void>;
  /** Forget earlier frames, after a camera cut. */
  resetTAA(): void;
  /** Reset temporal motion history for one object/strand `id` (preserving background TAA/TAAU) or everything when omitted. */
  resetHistory(id?: string | number | null): boolean;
  /** Compact oversized GPU geometry slabs & external texture atlases after removals to reclaim peak VRAM. */
  compactMemory(opts?: { force?: boolean } | null): { compacted: boolean; freedBytes: number; freedMB: number };
  /** Lazily add a GPU curve-expanded strand set with 3-lobe BSDF + 4-layer Deep Opacity Maps. */
  addStrands(id: string, desc: StrandDesc): Promise<string | null>;
  /** Update strand geometry, material parameters, or external buffer bindings in place. */
  updateStrands(id: string, patch: StrandPatch): Promise<boolean>;
  /** Remove a strand set and retire its GPU buffers cleanly. */
  removeStrands(id: string): Promise<boolean>;
  /** Zero-copy hot-swap of external GPU compute strand CV buffers (`curBuf`, optional `prevBuf`). */
  setStrandBuffers(id: string, curBuf: GPUBuffer, prevBuf?: GPUBuffer | null, opts?: { bufferStrideFloats?: 3 | 4; bounds?: { center: Vec3Input; radius: number } } | null): Promise<boolean>;

  /** Add an object. False, after a warning, when the id is taken, the mesh is missing or the material is unknown. */
  addObject(object: RenderObjectInput): boolean;
  removeObject(ref: string | number): boolean;
  /** In-place GPU sub-buffer update for a scatter layer (`0` buffer reallocations; `GPURenderBundle` stays valid). */
  updateScatter(id: string | number, packedSubArray: ArrayBuffer | ArrayBufferView, recordOffset?: number): boolean;
  /** Bind or hot-swap external 2D/3D/cube `GPUTextureView`s in `@group(2)` for a `defineMaterial({ textures })` material. */
  setMaterialTextures(ref: string | number, viewsMap: Record<string, MaterialExternalTextureBinding>): boolean;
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
  /** Mark cached sun shadow maps dirty so the next frame re-renders them (useful with `shadowAutoUpdate: false`). */
  invalidateSunShadow(): void;
  /** Whether the sun shadow maps are scheduled to re-render on the current/last frame. */
  isSunShadowDirty(): boolean;
  /** Whether the sun's shadow maps reach a point. Null when the last frame had no sun shadow. */
  isInShadowRange(point: Vec3Input): boolean | null;
  /** Where a material of the scene is in the `materials` buffer of the main scene bind group, for shaders of your own. */
  sceneMaterial(index: number): { slot: number; look: ResolvedMaterial } | null;
  /** Ask for single-sample reversed-Z depth every frame, or with false stop asking. Calls are counted. */
  requestDepthResolve(enable?: boolean): void;
  /** Ask for `rg16float` raster motion vectors every frame, or with false stop asking. Calls are counted. */
  requestMotionVectors(enable?: boolean): void;
  setPreLightingHook(fn: PreLightingHook | null): void;
  setToneMapping(mode?: ToneMappingMode): boolean;
  registerVisBufferProvider(provider: VisBufferProvider): () => void;
  unregisterVisBufferProvider(id: string): void;
  getFrameGraphTargets(): FrameGraphTargets;
  setTAAU(opts: boolean | Record<string, unknown> | null): Promise<unknown>;
  setXeGTAO(opts: boolean | Record<string, unknown> | null): Promise<unknown>;
  /** Enable or disable WebGPU 3D froxel volumetric fog (shadowed by CSM sun shadows & nearby lamps, joined to ordinary distance haze at `maxDistance`). */
  setFroxelFog(opts: boolean | FroxelFogOptions | Record<string, unknown> | null): Promise<unknown>;
  setAutoExposure(opts: boolean | Record<string, unknown> | null): Promise<unknown>;
  setDecals(list: readonly DecalDesc[] | readonly DecalEntry[] | null): Promise<unknown>;
  setAreaLights(list: readonly AreaLightDesc[] | readonly AreaLightEntry[] | null): Promise<unknown>;
  setDoF(opts: boolean | Record<string, unknown> | null): Promise<unknown>;
  setReflectionProbes(list: readonly ReflectionProbeDesc[] | { items: readonly ReflectionProbeDesc[] } | null): Promise<unknown>;
  /** Re-bake all (or selected `ids`) active BPCEM reflection probes into the octahedral atlas. */
  bakeReflectionProbes(ids?: readonly string[] | string | null): Promise<number>;
  /** Set up to 6 scene-wide world-space clip planes (Float64 RTE shifted automatically). */
  setClipPlanes(planes: readonly ClipPlaneInput[] | null): void;
  /** Set 32-bit camera visibility/pick layer bitmask (default `1`). */
  setCameraLayerMask(layerMask?: number): number;
  /** Return active 32-bit camera visibility layer bitmask. */
  getCameraLayerMask(): number;
  /** Create a live zero-copy video (`GPUExternalTexture`) or dynamic canvas texture handle. */
  createExternalTexture(source: unknown, opts?: ExternalTextureOptions): Promise<ExternalTextureHandle | null>;
  /** Stream a modified canvas, video frame, or material texture slice in-place with zero atlas rebuilds. */
  updateTexture(targetOrSource?: unknown, slot?: string | null): Promise<boolean>;
  /** Create a standalone gimbal-lock-free planar reflection target (zero recursive mirror bounces). */
  createPlanarReflection(opts?: PlanarMirrorOptions): Promise<PlanarMirrorHandle | null>;
  /** Create and attach a live Fresnel/roughness planar mirror surface to the scene. */
  addPlanarMirror(id: string, opts?: PlanarMirrorOptions): Promise<PlanarMirrorHandle | null>;
  /** Highlight selected scene object IDs with a screen-space Jump Flooding (JFA) outline + X-ray pass. */
  setSelection(ids: string | readonly string[] | Set<string> | null, opts?: SelectionHighlightOptions | null): Promise<Set<string> | null>;
  /** Add or update a first-class attributed point cloud (`PointCloudDrawer`). */
  drawPoints(pointsOrOpts: Float32Array | readonly Vec3Input[] | DrawPointsOptions, opts?: DrawPointsOptions): string;
  /** Add or update a first-class camera-facing billboard sprite (`SpriteDrawer`). */
  addSprite(id: string, opts?: AddSpriteOptions): string;
  setStyle(style: SceneStyleInput | null): Promise<unknown>;
  /** Toggle toroidal cascaded DDGI global illumination (`'ddgi'` | `'off'` | options, WebGPU-only; samples loaded HDRI sky on miss, up to 64 active scene lamps, and energy-conserving multi-bounce with `multiBounceGain` default `1.0`, clamped `<= 1.0`). */
  setGI(mode?: 'ddgi' | 'off' | boolean | Record<string, unknown> | null, opts?: Record<string, unknown>): Promise<unknown>;
  /** Toggle Virtual Shadow Maps (`true`/`false` or VSM config). */
  setVsm(opts?: boolean | Record<string, unknown> | null): Promise<unknown>;
  /** Toggle Runtime Virtual Texturing (`true`/`false` or RVT config). */
  setRvt(opts?: boolean | Record<string, unknown> | null): Promise<unknown>;
  /** Toggle orbital Hillaire planetary atmosphere (`true`/`false` or atmosphere parameters). */
  setPlanetAtmosphere(opts?: boolean | Record<string, unknown> | null): Promise<unknown>;
  /** Return the active 64-bit sector-quantized floating-origin controller. */
  getFloatingOrigin(): FloatingOrigin64 | null;
  /** Return active Huge Worlds v1.4 subsystem handles and enable flags. */
  getWorldSubsystems(): {
    ddgi: unknown;
    vsm: unknown;
    rvt: unknown;
    planetAtmo: unknown;
    ddgiActive: boolean;
    vsmActive: boolean;
    rvtActive: boolean;
    planetAtmoActive: boolean;
  };
  setOceanIfft(opts?: OceanIfftOptions | boolean | null): Promise<OceanIfftSimulation | null>;
  bakeShoreBathymetry(source: ShoreBathymetrySource, opts?: ShoreBathymetryOptions): Promise<ShoreBathymetryResult | null>;
  getOceanDebugViews(): OceanDebugViews | null;
  setPreSkin(opts: boolean | Record<string, unknown> | null): Promise<unknown>;
  renderPathTraced(camera: RenderCameraInput, opts?: Record<string, unknown>): Promise<unknown>;
  getResolvedDepthView(): GPUTextureView | null;
  getPrevViewProj(): Float32Array;
  hasValidPrevDepth(): boolean;
  getMainSceneBindGroupLayout(): GPUBindGroupLayout | null;
  getMainSceneBindGroup(): GPUBindGroup | null;
  getFrameBuffer(): GPUBuffer | null;
  getMsaaCount(): number;
  /** Switch runtime MSAA sample count (`1 | 4`), rebuilding pipelines, render targets, and registered custom passes cleanly. */
  setMsaaCount(count: 1 | 4): number;
  /** Active texture sampler anisotropy level (`4 | 8 | 16`, default `4` in 1.x). */
  getAnisotropy(): 4 | 8 | 16;
  /** Switch runtime texture sampler anisotropy (`4 | 8 | 16`, default `4` in 1.x; recommended: `16` on desktop, `8` on medium, `4` on mobile). */
  setAnisotropy(level: 4 | 8 | 16): 4 | 8 | 16;
  /** Current configured sun shadow cascade count (`2 | 3 | 4`, default `2`). */
  getSunCascades(): 2 | 3 | 4;
  /** Update the automatic sun shadow cascade count (`2 | 3 | 4`) at runtime, reallocating the 16-bit depth array texture. Four 4096 maps at 16 bits use 128 MiB. */
  setSunCascades(count: 2 | 3 | 4): 2 | 3 | 4;
  /** Return the active top-down sky-visibility shade map for scattered ground layers, or `null`. */
  getScatterSkyMap(): ScatterSkyMap | null;
  /** Bind or clear (`null`) a baked top-down sky-visibility shade map for scattered ground layers (modulates ambient IBL only; leaves direct sun, lamps, emissives, and `receiveSkyMap: false` layers untouched). */
  setScatterSkyMap(map: ScatterSkyMap | null): Promise<ScatterSkyMap | null>;
  /** Lazily bake a top-down sky-visibility shade map from the current scene's opaque occluders and bind it to scatter shaders. */
  bakeScatterSkyMap(opts?: BakeScatterSkyMapOptions): Promise<ScatterSkyMap | null>;
  /** Return the shared `queue.onSubmittedWorkDone()` promise for the most recently submitted frame. */
  getLastSubmissionPromise(): Promise<void>;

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
  /** Draw what `camera` sees into a GPU texture (`rgba8unorm`/`rgba16float`, optional mipmaps, oblique `clipPlane`, `excludeIds`, or multi-attachment MRT `colorAttachments[]`). */
  renderToTexture(camera: RenderCameraInput, timeSec: number | undefined, opts: RenderToTextureOptions & ({ gpuTexture: true } | { colorAttachments: readonly MrtColorAttachmentSpec[] })): GpuRenderToTextureHandle | null;
  renderToTexture(camera: RenderCameraInput, timeSec?: number, opts?: RenderToTextureOptions): GPUTexture | GpuRenderToTextureHandle | null;
  /** Capture a 6-face right-handed cubemap at `position` with optional GPU FIS GGX PMREM and L2 SH projection. */
  renderToCubemap(position: Vec3Input, timeSec?: number, opts?: RenderToCubemapOptions): GpuCubemapHandle | null;
  pickAt(x: number, y: number, opts?: { layerMask?: number } | null): Promise<GpuPickResult>;
  getTelemetry(): GpuTelemetry;
  getTelemetry(opts: { exact: true }): Promise<GpuTelemetry>;
  getTelemetry(opts?: { exact?: boolean }): GpuTelemetry | Promise<GpuTelemetry>;
  /** Lightweight timing-only snapshot without computing a VRAM breakdown or `vramLedger.snapshot()`. Pass `{ drain: true }` to drain queued completed timestamp samples. */
  getTimings(opts?: { drain?: boolean }): GpuTimingsSnapshot;
  runGpuBenchmark(frames?: number, camera?: RenderCameraInput | null): Promise<GpuBenchmarkResult>;
  /** Lazy-loaded static multi-bounce vertex radiosity baker (GPU compute or CPU; 0 KB cold-boot impact). */
  bakeLighting(opts?: BakeLightingOptions): Promise<BakedLightingResult | null>;
  /** Lazy-loaded static surface masks baker (`sceneAO`, `contactProximity`, `rainShelter`; 0 KB cold-boot impact). */
  bakeSurfaceMasks(opts?: BakeSurfaceMasksOptions): Promise<BakedSurfaceMasksResult | null>;
  /** Switch or blend baked sun-bounce layers in-place on GPU without re-baking. */
  setBakedSunLayer(opts?: BakedSunLayerOptions): Promise<AppliedBakedLightingResult | null>;
  dispose(): void;
}

/** Sample exact Gerstner ocean height at `(x, z, time)` matching `WATER_WGSL` 1:1 (pass `{ cameraPos }` for far-distance damping parity). */
export declare function sampleOceanHeight(x: number, z: number, time?: number, windSpeed?: number, waterLevel?: number, opts?: { cameraPos?: Vec3Input | readonly [number, number] } | null): number;
/** Sample exact Gerstner ocean height, 3D displacement, and surface normal matching `WATER_WGSL` 1:1 (pass `{ cameraPos }` for far-distance damping parity). */
export declare function sampleOceanState(x: number, z: number, time?: number, windSpeed?: number, waterLevel?: number, opts?: { cameraPos?: Vec3Input | readonly [number, number] } | null): OceanState;
/** Convert melanin `[0, 1]` and redness `[0, 1]` (default `0.35`) to Chiang (2016) / d'Eon (2011) absorption `sigma_a` per fibre radius. */
export declare function computeStrandAbsorption(melanin: number, redness?: number): [number, number, number];
/** Convert linear RGB reflectance, melanin, or explicit absorption parameters to Chiang (2016) / d'Eon (2011) `sigma_a` per fibre radius. */
export declare function computeStrandAbsorption(params?: StrandAbsorptionParams): [number, number, number];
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
export declare const COMMON_WGSL: string;
/** Standalone WGSL lighting helpers (`PI`, `INV_PI`, `TWO_PI`, `safeNormalize`, `fSch`, `gSqrt`, `dGgx`, `vGgx`, `envBrdfAB`, `specE`, `boxL`, `boxSp`) with zero `u_frame` or bind-group dependencies. */
export declare const LIGHTING_HELPERS_WGSL: string;
/** Public 48-byte pre-skinned vertex layout contract (`{ pos, norm, tan }`). */
export declare const PRE_SKIN_LAYOUT: Readonly<{
  strideBytes: 48;
  posOffset: 0;
  normOffset: 16;
  tanOffset: 32;
  version: 1;
}>;
/** Compute a WebGPU 1.0 aligned storage buffer slice `{ offset, size, relByteOffset }`, throwing `RangeError` above `maxBindingSize`. */
export declare function alignedStorageSlice(
  byteOffset: number,
  byteSize: number,
  alignment?: number,
  maxBindingSize?: number,
): AlignedStorageSlice;
/** Policy R1 optional WebGPU features probed by `buildGpuDeviceDesc()`. */
export declare const R1_FEATURES: readonly [
  'texture-compression-bc',
  'texture-compression-etc2',
  'texture-compression-astc',
  'subgroups',
  'shader-f16',
  'primitive-index',
];
/** Build a `GPUDeviceDescriptor` clamped to `adapter.limits` and Policy R1 features (or `{}` when `forceBaseline` is true). */
export declare function buildGpuDeviceDesc(
  adapter: GPUAdapter | null | undefined,
  forceBaseline?: boolean,
): { requiredLimits?: Record<string, number>; requiredFeatures?: string[] };
