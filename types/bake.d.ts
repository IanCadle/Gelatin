/**
 * @module @gelatin/engine/bake
 * Cold-boot compiled binary scene snapshot (`.g4pack`) baker, inspector, and zero-copy hydrator.
 */

import type { GelatinScene, MaterialInput, MeshData, ScatterSkyMap, Vec2, Vec2Input, Vec3, Vec3Input } from './core.js';
export type { ScatterSkyMap } from './core.js';
import type { GltfAsset } from './gltf.js';
import type { RenderSceneInput, WebGpuCinemaRenderer } from './gpu.js';
import type { IRDocument } from './ir.js';
import type { ViewerHandle } from './viewer.js';
import type { BuildCwbvhOptions, BuildMeshletDagOptions, CwbvhResult, MeshletDagResult } from './wasm.js';
import type { GPUDevice, GPUTexture } from './webgpu.js';

export declare const G4PACK_MAGIC: 'G4PK';
export declare const G4PACK_VERSION: 1;

export declare const G4PACK_FLAGS: Readonly<{
  MESHLETS: number;
  CWBVH: number;
  PROBES: number;
  COMPRESSED: number;
  HAS_IR: number;
  BAKED_LIGHTING: number;
}>;

export declare const G4PACK_SECTION: Readonly<{
  MANIFEST: 1;
  GEOM_SLAB: 2;
  MESHLET_SLAB: 3;
  CWBVH_SLAB: 4;
  TEXTURE_SLAB: 5;
  PROBES_SLAB: 6;
  SCATTER_SLAB: 7;
  ANIM_SLAB: 8;
  IR_JSON: 9;
  BAKED_LIGHTING: 10;
}>;

export declare const G4PACK_COMPRESSION: Readonly<{
  NONE: 0;
  DEFLATE_RAW: 1;
  GZIP: 2;
}>;

export type G4PackCodec = 'none' | 'deflate-raw' | 'gzip';

export interface SnapshotSectionInfo {
  /** Runtime section kind id (`G4PACK_SECTION.*`). */
  kind: number;
  name: string;
  compression: number;
  /** Byte offset of the section payload within the snapshot buffer. */
  offset: number;
  /** Stored (possibly compressed) byte length. */
  storedBytes: number;
  /** Uncompressed raw byte length. */
  rawBytes: number;
  crc32: number;
  /** Section header flags. */
  flags: number;
  /** @deprecated Use `kind`. */
  id: number;
  /** @deprecated Use `offset`. */
  byteOffset: number;
  /** @deprecated Use `storedBytes`. */
  byteLength: number;
  /** @deprecated Use `rawBytes`. */
  rawByteLength: number;
}

export interface SnapshotHeaderInfo {
  version: number;
  flags: number;
  sectionCount: number;
  totalByteLength: number;
  totalRawBytes: number;
  contentHash: string;
  sections: SnapshotSectionInfo[];
}

export interface BakeSnapshotOptions {
  /** Pre-build CLOD meshlet DAGs per unique mesh (default `false`). */
  meshlets?: boolean;
  /** Pre-build 8-wide CWBVH BLAS per unique mesh (default `false`). */
  cwbvh?: boolean;
  /** Compress sections (`true` -> `'deflate-raw'`, `'deflate-raw'`, `'gzip'`, or `false`/`'none'`). */
  compress?: boolean | G4PackCodec;
  level?: number;
  /** Include full uncompressed vertex/index geometry slabs (default `true`). */
  includeGeometry?: boolean;
  /** Embed the source `gelatin.ir.v1` JSON document when baking an IR (default `false`). */
  includeIr?: boolean;
  bakedProbes?: unknown;
  bakedLighting?: BakedLightingResult | null;
  /** Optional baked top-down sky-visibility shade map to embed inside `SCATTER_SLAB` (falls back to `scene.scatterSkyMap`). */
  scatterSkyMap?: ScatterSkyMap | null;
  clodAssets?: readonly MeshletDagResult[] | Record<string, MeshletDagResult> | null;
  cwbvhBlas?: readonly CwbvhResult[] | Record<string, CwbvhResult> | null;
  meshletOptions?: BuildMeshletDagOptions;
  cwbvhOptions?: BuildCwbvhOptions;
  loadWasm?: boolean;
  preferWebStreams?: boolean;
  /** Optional callback invoked for every non-fatal serialization warning (also collected in `result.warnings`). */
  onWarning?: (message: string) => void;
}

export interface BakeSnapshotStats {
  rawBytes: number;
  compressedBytes: number;
  compressionRatio: number;
  buildMs: number;
  meshCount: number;
  objectCount: number;
  materialCount: number;
  textureCount: number;
  meshletCount: number;
  cwbvhNodes: number;
  probeCount: number;
  backend: { meshlet: string | null; cwbvh: string | null };
}

export interface BakeSnapshotResult {
  bytes: Uint8Array;
  manifest: Record<string, unknown>;
  /** Non-fatal warnings emitted during bake (e.g. dropped functions, symbols, circular refs, live DOM/GPU textures, stripped `fieldGraph`, or `includeGeometry: false`). */
  warnings: string[];
  stats: BakeSnapshotStats;
}

export interface InspectSnapshotOptions {
  maxSections?: number;
  maxSectionBytes?: number;
  maxTotalRawBytes?: number;
  verifyCrc?: boolean;
}

export interface LoadSnapshotOptions extends InspectSnapshotOptions {
  maxManifestBytes?: number;
  verifyHash?: boolean;
  preferWebStreams?: boolean;
  /** Optional callback invoked for every non-fatal hydration warning (also collected in `result.warnings`). */
  onWarning?: (message: string) => void;
}

export interface LoadedSceneSnapshot {
  scene: GelatinScene & Record<string, unknown>;
  /** Hydrated CLOD meshlet DAG assets ready to attach via `attachMeshletRuntime(viewer, { assets: snap.clodAssets, instances })`. */
  clodAssets: MeshletDagResult[];
  cwbvhBlas: CwbvhResult[];
  bakedProbes: unknown;
  bakedLighting: BakedLightingResult | null;
  ir: IRDocument | null;
  /** Non-fatal warnings emitted during hydration (e.g. snapshots baked with `includeGeometry: false`). */
  warnings: string[];
  manifest: Record<string, unknown>;
  loadMs: number;
}

/** Compile a live `Scene`, `gelatin.ir.v1` document, or loaded `GltfAsset` into a `.g4pack` cold-boot binary snapshot. */
export declare function bakeSceneSnapshot(
  sceneOrIr: GelatinScene | RenderSceneInput | IRDocument | GltfAsset | Record<string, unknown>,
  opts?: BakeSnapshotOptions,
): Promise<BakeSnapshotResult>;

/** Synchronously validate and inspect a `.g4pack` binary header and section table without decompressing slabs. */
export declare function inspectSceneSnapshot(
  arrayBufferOrUint8: ArrayBuffer | ArrayBufferView,
  opts?: InspectSnapshotOptions,
): SnapshotHeaderInfo;

/** Hydrate a `.g4pack` snapshot directly into a live Gelatin `Scene` plus zero-copy CLOD, CWBVH, and probe views. */
export declare function loadSceneSnapshot(
  arrayBufferOrUint8: ArrayBuffer | ArrayBufferView,
  opts?: LoadSnapshotOptions,
): Promise<LoadedSceneSnapshot>;

// ---------------------------------------------------------------------------
// Octahedral Impostor Baker & 3-Cell Barycentric Billboard Renderer (`B8.2`)
// ---------------------------------------------------------------------------

export interface BakeOctahedralImpostorOptions {
  /** Cells per side in the octahedral grid (default `12`, 144 angles). */
  grid?: number;
  /** Resolution in pixels per octahedral cell (default `128`). */
  tileSize?: number;
  /** `true` = upper-hemisphere octahedral (2x angular resolution for ground-locked assets); `false` = full sphere. */
  hemi?: boolean;
  /** Alpha border dilation pixels to prevent mip bleed (default `1`). */
  padding?: number;
  format?: 'rgba8unorm' | 'rgba8unorm-srgb';
  includeDepth?: boolean;
  radius?: number;
  center?: Vec3Input;
  material?: MaterialInput | null;
  excludeIds?: readonly string[] | Set<string> | null;
  forceCpu?: boolean;
  useMrt?: boolean;
  keepCpuBytes?: boolean;
}

export interface OctahedralBlendWeights {
  uv: Vec2;
  cells: [Vec2, Vec2, Vec2];
  weights: [number, number, number];
  dirs: [Vec3, Vec3, Vec3];
}

export interface OctahedralImpostorSample {
  albedo: Vec3;
  alpha: number;
  normal: Vec3;
  roughness: number;
  depth: number;
}

export interface SerializedOctahedralImpostor {
  magic: 'G4IMP1';
  version: 1;
  grid: number;
  tileSize: number;
  hemi: boolean;
  radius: number;
  center: Vec3;
  format?: 'rgba8unorm' | 'rgba8unorm-srgb';
  albedoAlphaBytes: Uint8Array | null;
  normalDepthBytes: Uint8Array | null;
}

export interface ImpostorMaterialOptions {
  parallaxStrength?: number;
  alphaCutoff?: number;
  hashedAlpha?: boolean;
  lodFade?: number;
}

export interface ImpostorMaterialDescriptor {
  type: 'octahedral-impostor';
  doubleSided: true;
  billboard: true;
  hashedAlpha: boolean;
  alphaCutoff: number;
  lodFade: number;
  parallaxStrength: number;
  grid: number;
  tileSize: number;
  hemi: boolean;
  radius: number;
  center: Vec3;
  wgsl: string;
  textures: { impAlbedoTex: GPUTexture | null; impNormalDepthTex: GPUTexture | null };
  uniforms: { gridParams: number[]; lodParams: number[]; centerOffset: number[] };
  impostorAsset: OctahedralImpostorAsset;
}

export interface OctahedralImpostorAsset {
  albedoAlphaTex: GPUTexture | null;
  normalDepthTex: GPUTexture | null;
  readonly albedoAlphaData: Uint8Array | null;
  readonly normalDepthData: Uint8Array | null;
  readonly grid: number;
  readonly tileSize: number;
  readonly atlasSize: number;
  readonly hemi: boolean;
  readonly radius: number;
  readonly center: Vec3;
  readonly format?: 'rgba8unorm' | 'rgba8unorm-srgb';
  readonly captureMode: 'mrt-gpu' | 'cpu-uploaded' | 'cpu' | 'deserialized';
  readonly mrtCalls: number;
  createMaterial(opts?: ImpostorMaterialOptions): ImpostorMaterialDescriptor;
  createQuadMesh(): MeshData;
  sampleCpu(viewDir: Vec3Input, uvLocal: Vec2Input, opts?: { parallaxStrength?: number }): OctahedralImpostorSample;
  serialize(): SerializedOctahedralImpostor;
  destroy(): void;
}

export declare function octahedralDirToUv(dir: Vec3Input, hemi?: boolean, out?: Vec2): Vec2;
export declare function octahedralUvToDir(u: number, v: number, hemi?: boolean, out?: Vec3): Vec3;
export declare function computeOctahedralBlendWeights(dir: Vec3Input, grid?: number, hemi?: boolean): OctahedralBlendWeights;
export declare function createImpostorQuadMesh(asset: Pick<OctahedralImpostorAsset, 'radius'>): MeshData;
export declare function createImpostorMaterial(asset: OctahedralImpostorAsset, opts?: ImpostorMaterialOptions): ImpostorMaterialDescriptor;
export declare function sampleOctahedralImpostorCpu(asset: OctahedralImpostorAsset, viewDir: Vec3Input, uvLocal: Vec2Input, opts?: { parallaxStrength?: number }): OctahedralImpostorSample;
export declare function deserializeOctahedralImpostor(blob: SerializedOctahedralImpostor, device?: GPUDevice | null): OctahedralImpostorAsset;

/** Bake a hemispherical or full-sphere octahedral impostor atlas via Wave 5 MRT `renderToTexture` or deterministic CPU rasterization. */
export declare function bakeOctahedralImpostor(
  rendererOrViewer: WebGpuCinemaRenderer | ViewerHandle | null,
  meshOrScene?: MeshData | { mesh: MeshData; material?: MaterialInput } | GelatinScene | RenderSceneInput | null,
  opts?: BakeOctahedralImpostorOptions,
): Promise<OctahedralImpostorAsset>;

// ---------------------------------------------------------------------------
// Static Multi-Bounce Vertex Radiosity Baker & `.g4pack` Section 10 Codec
// ---------------------------------------------------------------------------

export interface BakeLightingProgress {
  phase: 'trace' | 'denoise' | 'done';
  completedVertices: number;
  totalVertices: number;
  fraction: number;
}

export interface BakeLightingRegion {
  min: Vec3Input;
  max: Vec3Input;
}

export interface BakeLightingOptions {
  /** Compute backend: `'auto'` (GPU when `device` supplied, else CPU), `'gpu'`, or `'cpu'`. */
  backend?: 'auto' | 'gpu' | 'cpu';
  /** WebGPU device for GPU compute baking (must satisfy baseline WebGPU 1.0 limits). */
  device?: GPUDevice | null;
  /** Hemisphere samples per vertex (default `128`). */
  samples?: number;
  /** Maximum indirect bounce depth (default `6`). */
  bounces?: number;
  /** Enable surface-aware bilateral vertex denoiser (default `true`). */
  denoise?: boolean;
  /** Number of bilateral denoiser iterations (default `2`). */
  denoisePasses?: number;
  /** Separate sun directions (unit vectors toward sun) baked into independently switchable bounce layers. */
  sunDirections?: readonly Vec3Input[];
  /** Override sun intensity used when baking sun-bounce layers. */
  sunIntensity?: number;
  /** Override linear sun RGB colour used when baking sun-bounce layers. */
  sunColor?: Vec3Input;
  /** Optional world-space AABB restricting which static objects receive baked lighting. */
  region?: BakeLightingRegion | null;
  /** Clone meshes shared across multiple objects (`true`, default) or skip with a warning (`false`). */
  cloneSharedMeshes?: boolean;
  /** Include static scatter layers as ray occluders during baking (default `false`). */
  includeScatter?: boolean;
  /** Deterministic PRNG seed (default `1337`). */
  seed?: number;
  /** Progress callback fired during baking and on completion (`fraction === 1`). */
  onProgress?: (progress: BakeLightingProgress) => void;
  /** Optional `AbortSignal` to cancel cleanly without mutating the scene. */
  signal?: AbortSignal | null;
  /** Immediately unpack baked lighting into `mesh.attributes` & `material.vertexIrradiance` (default `true`). */
  apply?: boolean;
  /** Initial sun layer index when `sunDirections` has multiple entries. */
  sunIndex?: number;
  /** Initial per-layer sun blend weights when `sunDirections` has multiple entries. */
  sunWeights?: readonly number[];
  /** Also bake per-vertex surface masks (`sceneAO`, `contactProximity`, `rainShelter`) alongside baked lighting. */
  masks?: boolean | BakeSurfaceMasksOptions;
  /** Optional scene override when calling `renderer.bakeLighting()` / `viewer.bakeLighting()`. */
  scene?: GelatinScene | RenderSceneInput | null;
}

export interface BakeSurfaceMasksOptions {
  /** Compute backend: `'auto'` (GPU when `device` supplied, else CPU), `'gpu'`, or `'cpu'`. */
  backend?: 'auto' | 'gpu' | 'cpu';
  /** WebGPU device for GPU compute baking (must satisfy baseline WebGPU 1.0 limits). */
  device?: GPUDevice | null;
  /** Base ray samples per vertex (default `64`). */
  samples?: number;
  /** Override hemisphere sample count for `sceneAO`. */
  aoSamples?: number;
  /** Override upward-cone sample count for `rainShelter` (default `min(samples, 32)`). */
  rainSamples?: number;
  /** Override short-ray sample count for `contactProximity` (default `clamp(samples, 32, 64)`). */
  contactSamples?: number;
  /** Ambient occlusion hemisphere search radius in metres (default `4.0`). */
  aoRadius?: number;
  /** Maximum solid contact proximity distance in metres mapped to `[0, 1]` (default `1.0`). */
  maxContactDist?: number;
  /** Unit vector toward overhead rain source (default `[0, 1, 0]`). */
  rainDir?: Vec3Input;
  /** Half-angle in degrees of the upward rain cone (default `15`). */
  rainAngleDeg?: number;
  /** Enable surface-aware bilateral vertex denoising on `sceneAO` and `rainShelter` (default `true`). */
  denoise?: boolean;
  /** Number of bilateral denoiser iterations (default `2`). */
  denoisePasses?: number;
  /** Also lightly denoise `contactProximity` (default `false` to keep base seams crisp). */
  denoiseContact?: boolean;
  /** Optional world-space AABB restricting which static objects receive baked surface masks. */
  region?: BakeLightingRegion | null;
  /** Clone meshes shared across multiple objects (`true`, default) or skip with a warning (`false`). */
  cloneSharedMeshes?: boolean;
  /** Include static scatter layers as `sceneAO`/`rainShelter` occluders (`contactProximity` always excludes plants/scatter; default `false`). */
  includeScatter?: boolean;
  /** Deterministic PRNG seed (default `1337`). */
  seed?: number;
  /** Progress callback fired during baking and on completion (`fraction === 1`). */
  onProgress?: (progress: BakeLightingProgress) => void;
  /** Optional `AbortSignal` to cancel cleanly without mutating the scene. */
  signal?: AbortSignal | null;
  /** Immediately write baked masks into `mesh.surfaceMasks` (default `true`). */
  apply?: boolean;
  /** Optional scene override when calling `renderer.bakeSurfaceMasks()` / `viewer.bakeSurfaceMasks()`. */
  scene?: GelatinScene | RenderSceneInput | null;
}

export interface BakedSurfaceMasksEntry {
  objectId: string;
  objectIndex: number;
  meshIndex: number;
  vertexCount: number;
  /** Packed `Uint8Array(vertexCount * 4)` holding `[sceneAO, contactProximity, rainShelter, 255]`. */
  vertexMasks: Uint8Array;
}

export interface BakedSurfaceMasksResult {
  version: number;
  flags: number;
  backend: 'cpu' | 'gpu' | 'g4pack';
  samples: number;
  aoRadius: number;
  maxContactDist: number;
  rainAngleDeg: number;
  clonedMeshes: number;
  entries: BakedSurfaceMasksEntry[];
}

export interface BakedLightingEntry {
  objectId: string;
  objectIndex: number;
  meshIndex: number;
  vertexCount: number;
  /** Packed IEEE `rgb9e5ufloat` static incident irradiance (emissives + static lamps + bounced sky). */
  staticIrr?: Uint32Array;
  /** Quantized `Uint16` direct sky visibility in `[0, 65535]` (`0..1`). */
  skyVis?: Uint16Array;
  /** Optional per-sun-direction `rgb9e5ufloat` sun-bounce irradiance layers. */
  sunLayers?: Uint32Array[];
  /** Optional packed `Uint8Array(vertexCount * 4)` surface masks `[sceneAO, contactProximity, rainShelter, 255]`. */
  vertexMasks?: Uint8Array;
}

export interface BakedLightingResult {
  version: number;
  flags: number;
  backend: 'cpu' | 'gpu' | 'g4pack';
  samples?: number;
  bounces?: number;
  sunIntensity: number;
  sunDirections: Vec3[];
  activeSunWeights: number[];
  entries: BakedLightingEntry[];
}

export interface BakedSunLayerOptions {
  /** Select a single baked sun layer by index (`0..sunDirections.length - 1`). */
  sunIndex?: number;
  /** Explicit linear blend weights across baked `sunDirections`. */
  sunWeights?: readonly number[];
  /** Target sun direction (smoothly blended between the two nearest baked `sunDirections`). */
  sunDir?: Vec3Input;
  /** Global multiplier on baked sun-bounce radiance (default `1`). */
  sunScale?: number;
  /** Whether to ensure `material.vertexIrradiance = true` (default `true`). */
  enableMaterial?: boolean;
  /** Optional explicit `BakedLightingResult` override (defaults to `scene.bakedLighting`). */
  baked?: BakedLightingResult | null;
  /** Optional scene override when calling `renderer.setBakedSunLayer()` / `viewer.setBakedSunLayer()`. */
  scene?: GelatinScene | RenderSceneInput | null;
}

export interface AppliedBakedLightingResult {
  updatedObjects: unknown[];
  weights: number[];
}

/** Pack three linear HDR RGB floats into IEEE/WebGPU `rgb9e5ufloat` (`Uint32`). */
export declare function packRgb9e5(r: number, g: number, b: number): number;
/** Unpack a `rgb9e5ufloat` (`Uint32`) into `out[offset..offset+2]`. */
export declare function unpackRgb9e5(packed: number, out?: number[], offset?: number): number[];
/** Bake multi-bounce indirect lighting + direct sky visibility into static scene vertices (lazy-loaded). */
export declare function bakeLighting(scene: GelatinScene | RenderSceneInput, opts?: BakeLightingOptions): Promise<BakedLightingResult>;
/** Bake per-vertex `sceneAO`, `contactProximity`, and `rainShelter` surface masks into `mesh.surfaceMasks` (lazy-loaded). */
export declare function bakeSurfaceMasks(scene: GelatinScene | RenderSceneInput, opts?: BakeSurfaceMasksOptions): Promise<BakedSurfaceMasksResult>;
/** Unpack a `BakedLightingResult` into `mesh.attributes` & `material.vertexIrradiance` (and `mesh.surfaceMasks` when present). */
export declare function applyBakedLighting(scene: GelatinScene | RenderSceneInput, baked: BakedLightingResult, opts?: BakedSunLayerOptions): AppliedBakedLightingResult;
/** Apply baked surface masks (`mesh.surfaceMasks`) without modifying `mesh.attributes` or enabling `vertexIrradiance`. */
export declare function applySurfaceMasks(scene: GelatinScene | RenderSceneInput, baked: BakedSurfaceMasksResult | BakedLightingResult, opts?: BakedSunLayerOptions): AppliedBakedLightingResult;
/** Switch or blend baked sun-bounce layers on a scene without re-baking. */
export declare function setBakedSunLayer(scene: GelatinScene | RenderSceneInput, bakedOrOpts?: BakedLightingResult | BakedSunLayerOptions, opts?: BakedSunLayerOptions): AppliedBakedLightingResult;

// ---------------------------------------------------------------------------
// Opt-in Top-Down Sky-Visibility Shade Map for Scattered Ground Layers
// ---------------------------------------------------------------------------

export interface BakeScatterSkyMapOptions {
  /** Square map resolution in texels (`4..1024`, default `128`). */
  resolution?: number;
  /** Optional non-square width override (`4..1024`). */
  width?: number;
  /** Optional non-square height override (`4..1024`). */
  height?: number;
  /** Cosine-weighted upper-hemisphere occlusion rays per texel (`4..256`, default `32`). */
  samples?: number;
  /** Explicit world-space XZ bounds `[minX, minZ, maxX, maxZ]` in metres (auto-fitted when omitted). */
  bounds?: readonly [number, number, number, number];
  /** Extra margin in metres added around auto-fitted XZ bounds. */
  padding?: number;
  /** Vertical offset above detected ground where sky rays start (default `0.15` m). */
  sampleHeightOffset?: number;
  /** Explicit ground elevation (metres) or `(x, z) => y` callback; auto-detected when omitted. */
  groundHeight?: number | ((x: number, z: number) => number) | null;
  /** Maximum occlusion ray distance in metres. */
  maxDistance?: number;
  /** Shade blend strength (`0..1`, default `1`). */
  strength?: number;
  /** Deterministic integer seed for per-texel hemisphere rotation (default `1337`). */
  seed?: number;
  /** Optional scene object IDs excluded from occluder geometry. */
  excludeIds?: readonly string[] | Set<string> | null;
  /** Progress callback receiving a monotonic `0..1` fraction. */
  progress?: (fraction: number) => void;
  /** Optional `AbortSignal` to cancel the async bake (rejects with `AbortError`). */
  signal?: AbortSignal | null;
}

/**
 * Bake an opt-in top-down sky-visibility shade map (`r8unorm`) for scattered ground layers.
 * Casts cosine-weighted upper-hemisphere rays against opaque shadow-casting `scene.objects`
 * (excluding `scene.scatterLayers` and transparent water/glass). Worker-safe (zero GPU/DOM deps).
 * Suited for ground cover, grass, and low scatter; opt tall tree crowns out with `receiveSkyMap: false`.
 */
export declare function bakeScatterSkyMap(
  scene: GelatinScene | RenderSceneInput | Record<string, unknown>,
  options?: BakeScatterSkyMapOptions,
): Promise<ScatterSkyMap>;

/** Bilinearly sample a baked `ScatterSkyMap` at world `(x, z)` matching GPU half-texel clamping (`1` when unset). */
export declare function sampleScatterSkyMap(
  map: ScatterSkyMap | null | undefined,
  x: number,
  z: number,
): number;
