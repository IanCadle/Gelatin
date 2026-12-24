/**
 * @module @gelatin/engine/meshlet
 * Nanite-style GPU Cluster-LOD (DAG) Meshlet builder (Garland-Heckbert QEM edge-collapse),
 * 1:1 CPU reference cut evaluator, full PBR/CSM shadow casting, toggleable GPU Hi-Z occlusion culling,
 * procedural high-poly meshlet benchmark generator, and baseline WebGPU 1.0 indirect-draw runtime.
 */

import type { ColorInput, MaterialInput, MeshData, TransformInput, Vec3, Vec3Input } from './core.js';
import type { GpuLoadError, RenderCameraInput, RenderMaterialInput, VisBufferProvider, WebGpuCinemaRenderer } from './gpu.js';
import type { ViewerHandle } from './viewer.js';
import type {
  GPUBindGroup, GPUBindGroupLayout, GPUBuffer, GPUCommandEncoder, GPUComputePassEncoder, GPURenderPassEncoder, GPURenderPipeline,
} from './webgpu.js';
import type { SwVisRasterizer, OutOfCoreDagStreamer } from './world.js';
export type { SwVisRasterizer, OutOfCoreDagStreamer };

export type MeshletVizMode = 'beauty' | 'clusters' | 'lod' | 0 | 1 | 2;
export type MeshletRenderPath = 'forward-1x' | 'visbuffer-baseline' | 'visbuffer-prim-index' | 'selection-only';

export interface MeshletBuildOptions {
  /** Maximum triangles per meshlet cluster (`16..124`, default `64`). */
  maxTrisPerMeshlet?: number;
  /** Maximum unique vertices per meshlet (`16..64`, default `64`). */
  maxVertsPerMeshlet?: number;
  /** Maximum cap on hierarchy LOD levels to construct (`1..16`; default cap is `16` when `autoLodLevels` is `true`, or `6` when `autoLodLevels` is `false`). Actual generated level count may be smaller than the cap. */
  maxLodLevels?: number;
  /** Automatically compute sufficient LOD levels (up to `maxLodLevels`) to collapse down to <= 2 root clusters (default `true`). */
  autoLodLevels?: boolean;
  /** Target fraction of triangles removed per LOD step (`0.25..0.75`, default `0.5` — retains approximately `1 - targetReduction` triangles per step in both WASM and JS builders). */
  targetReduction?: number;
  coneWeight?: number;
  attrWeight?: number;
  /** Optional per-vertex lock mask (`1` = pinned across all LOD simplification levels, e.g. shared inter-tile borders). */
  lockedVerts?: Uint8Array | ArrayLike<number> | null;
  forceJs?: boolean;
}

export interface MeshletGroup {
  readonly groupId: number;
  readonly clusterStart: number;
  readonly clusterCount: number;
  readonly lodLevel: number;
  readonly sphere: readonly [number, number, number, number];
  readonly minError: number;
  readonly maxParentError: number;
  readonly parentGroupId?: number;
}

export interface QuantizedMeshletBuffers {
  readonly quantVerts: Uint32Array;
  readonly meshletVerts: Uint32Array;
  readonly meshletTris: Uint32Array;
  readonly boundsMin: Vec3;
  readonly boundsExtent: number;
}

export interface MeshletBlasProxy {
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly uvs: Float32Array;
  readonly indices: Uint32Array;
  readonly triangleCount: number;
  readonly vertexCount: number;
  readonly lodLevel: number;
  readonly ratio: number;
  readonly reductionRatio: number;
  readonly targetTris: number;
}

export interface DagPageStreamer {
  readonly pageResidentBits: Uint32Array;
  readonly pageTable: Uint32Array;
  processRequestMask(requestBitmaskUint32: Uint32Array, frameIndex?: number): {
    queuedPages: number[];
    fallbackPages: number[];
    residentPages: number[];
  };
  pollGpuRequestsAsync(device: unknown, queue: unknown, gpuRequestBuffer: unknown, frameIndex?: number): Promise<unknown>;
  resolveVisiblePage(pageId: number): number;
  /**
   * Wait until no page is pending or in flight. Rejects as soon as a page fails, while the other pages of its batch go
   * on; call it again to wait for those. A failed page can be requested again; `getStats()` has `lastError` and `fetchErrorCount`.
   */
  flushPending(): Promise<void>;
  evictToBudget(): number;
  getStats(): Record<string, unknown>;
  dispose(): void;
}

export interface MeshletLodRange {
  readonly start: number;
  readonly count: number;
  readonly minErr: number;
  readonly maxParentErr: number;
}

export interface MeshletHierarchyStats {
  readonly totalTriangles: number;
  readonly lod0Triangles: number;
  readonly lod0Tris: number;
  readonly lod0Meshlets: number;
  readonly totalMeshlets: number;
  readonly lodLevels: number;
  readonly perLodMeshlets: number[];
  readonly perLodTriangles: number[];
  readonly vertexCount: number;
  readonly buildMs: number;
  readonly buildBackend?: 'wasm' | 'js' | 'cache' | 'wasm-worker';
  readonly backend?: 'wasm' | 'js' | 'cache' | 'wasm-worker';
}
export type MeshletAssetStats = MeshletHierarchyStats;

export interface MeshletBounds {
  readonly min: Vec3;
  readonly max: Vec3;
  readonly center: Vec3;
  readonly radius: number;
}

/** Zero-copy flat typed-array Cluster-LOD DAG meshlet hierarchy ready for WebGPU multi-slab upload. */
export interface MeshletAsset {
  /** Interleaved 48-byte Gelatin vertex buffer (`pos3 + normal3 + uv2 + attr4`). */
  readonly vertexData: Float32Array;
  /** Packed triangle vertex index pool across all LOD meshlets. */
  readonly triangleIndices: Uint32Array;
  /** Raw 80-byte-per-meshlet GPU descriptor buffer (bounding spheres, normal cones, LOD errors, index offsets). */
  readonly meshletDescriptorBuffer: ArrayBuffer;
  readonly meshletDescriptors: Float32Array;
  readonly meshletDescriptorsU32: Uint32Array;
  readonly clodDescriptorBuffer: ArrayBuffer;
  readonly clodDescriptors: Uint32Array;
  readonly clodDescriptorsF32: Float32Array;
  /** Optional per-cluster monotonic group LOD spheres (`4 * totalMeshlets` floats: `[cx, cy, cz, r]`), stored apart from tight culling `selfSphere` (`null` on legacy `.g4pack`/cache assets). */
  readonly lodSpheres?: Float32Array | null;
  readonly bvhNodes: Uint32Array;
  readonly bvhNodeCount: number;
  readonly groups: MeshletGroup[];
  readonly quantized: QuantizedMeshletBuffers;
  readonly coneCullRatio: number;
  readonly isClodDag: boolean;
  readonly contentHash: string;
  readonly backend: 'wasm' | 'js' | 'cache' | 'wasm-worker';
  readonly fromCache?: boolean;
  readonly cacheKind?: string | null;
  readonly maxTrisPerMeshlet: number;
  readonly maxVertsPerMeshlet: number;
  readonly lodRanges: MeshletLodRange[];
  readonly bounds: MeshletBounds;
  readonly stats: MeshletHierarchyStats;
  /** Extract a 1–5% coarse proxy mesh for Phase 3 CWBVH BLAS raytracing. */
  getBlasProxy(opts?: { targetRatio?: number; minTriangles?: number }): MeshletBlasProxy;
}

/** One placed copy. Other keys warn; the old names `position`, `rotation`, `baseColor`, `albedo` and `metalness` are gone. */
export interface MeshletInstanceDesc extends TransformInput {
  /** Reported by `pickAt`. */
  id?: string;
  /** Index into `assets` (default 0). */
  assetIndex?: number;
  /** Index in the runtime's own `materials`, or else in `scene.materials` (default 0). */
  materialIndex?: number;
  /** Another name for `materialIndex`. */
  materialId?: number;
  /** Override the material's colour, roughness or metallic for this copy. */
  color?: ColorInput;
  roughness?: number;
  metallic?: number;
  pickId?: number;
  errorScale?: number;
  lodBias?: number;
  disableConeCull?: boolean;
}

export interface MeshletCutOptions {
  width?: number;
  height?: number;
  /** Projected screen-space error threshold in pixels (default `1.5`). */
  errorThresholdPx?: number;
  enableFrustumCull?: boolean;
  enableConeCull?: boolean;
  enableLodCut?: boolean;
  /** Force a specific LOD level (`-1` disables forcing). */
  forcedLod?: number;
  maxDrawDist?: number;
}

export interface VisibleMeshletItem {
  instanceIndex: number;
  meshletIndex: number;
  localMeshletIndex: number;
  lodLevel: number;
  triCount: number;
}

export interface MeshletCutResult {
  readonly visible: VisibleMeshletItem[];
  readonly totalClusters: number;
  readonly visibleClusters: number;
  readonly visibleTriangles: number;
  readonly lod0Triangles: number;
  readonly culledFrustum: number;
  readonly culledCone: number;
  readonly culledLod: number;
  readonly cullPercent: number;
  readonly perLodVisible: number[];
  readonly perLodTriangles: number[];
}

export interface MeshletStats {
  readonly totalClusters: number;
  readonly virtualTriangles: number;
  readonly visibleClusters: number;
  readonly visibleTriangles: number;
  readonly cullPercent: number;
  readonly drawCalls: number;
  readonly culledFrustum: number;
  readonly culledCone: number;
  readonly culledLod: number;
  readonly culledOcclusion: number;
  readonly perLodVisible: [number, number, number, number];
  readonly overflow: number;
  readonly droppedTiles: number;
  readonly traversalOverflowCount?: number;
  /** Scope covered by the reported counters: `'full'` (all active culling passes) or `'pass1'` (pass 1 only when two-pass Hi-Z depth is unavailable). */
  readonly statsScope?: 'full' | 'pass1';
}

export interface MeshletAttachOptions {
  /** One or more `MeshletAsset` hierarchies built by `buildMeshletHierarchy()`. */
  assets?: MeshletAsset | readonly MeshletAsset[];
  /** World-space instances sharing the attached meshlet asset(s). */
  instances?: readonly MeshletInstanceDesc[];
  /** Materials of its own, indexed by `instance.materialIndex`. Left out, instances use `scene.materials`. */
  materials?: readonly RenderMaterialInput[];
  /** Name of the runtime, also in pick results. Default: a free `'meshlet_<n>'`. */
  id?: string;
  /** Visualization mode: `'beauty'` (`0`), `'clusters'` (`1`), or `'lod'` (`2`). */
  vizMode?: MeshletVizMode;
  /** Screen-space pixel error threshold driving automatic Cluster-LOD cuts (default `1.5`). */
  errorThresholdPx?: number;
  enableConeCull?: boolean;
  enableFrustumCull?: boolean;
  enableLodCut?: boolean;
  forcedLod?: number;
  maxDrawDist?: number;
  /** Cast 2-cascade CSM shadows from visible meshlets via `addShadowPass` (default `true`). */
  castShadow?: boolean;
  /** Enable prev-frame Reversed-Z GPU Hi-Z occlusion culling (default `false`). */
  occlusionCulling?: boolean;
  /** Read PBR materials & textures from the renderer's `@group(0)` scene buffer (default `true` unless `materials` is supplied). */
  useSceneMaterials?: boolean;
  /** Face culling mode for meshlet render & shadow passes (default `'back'`). */
  cullMode?: 'none' | 'front' | 'back';
  /** Short for `cullMode: 'none'`. */
  doubleSided?: boolean;
  /** Most clusters drawn at once. `readStats().overflow` counts what did not fit. */
  maxVisibleClusters?: number;
  /** Explicitly enable/disable desktop fragment depth-equal VisBuffer (auto-disabled on mobile TBDR and small scenes). */
  visBuffer?: boolean;
  /** Hybrid compute software rasterizer for sub-pixel clusters (`true`, `false`, `'auto'`, or options). */
  swRaster?: boolean | 'auto' | { pixelThreshold?: number; maxHitsMultiplier?: number; hwEarlyZ?: boolean };
  preferVisBuffer?: boolean;
  visBufferMinClusters?: number;
  /** Maximum storage slab size in bytes (respects mobile 128 MiB limit). */
  maxSlabBytes?: number;
  /** Enable GPU culling counters (`override G4_STATS`). */
  enableStats?: boolean;
  /** Manual-only mode: keep GPU buffers, `updateInstances()`, and `createViewSelection()` while skipping automatic main culling, scene/VisBuffer draw, shadow, depth, and pick passes (default `false`). */
  selectionOnly?: boolean;
  hiZMinClusters?: number;
  bvhMinClusters?: number;
  /** Optional streamer controller handle; note GPU cull/draw shaders currently render from static resident slabs (emits a warning and uses lazy slab allocation to avoid unused VRAM). */
  streamer?: DagPageStreamer | OutOfCoreDagStreamer | null;
  /** Optional `OutOfCoreDagStreamer` handle or config; note GPU cull/draw shaders currently render from static resident slabs (slabs are allocated lazily on page commit). */
  dagStreamer?: boolean | OutOfCoreDagStreamer | { isMobile?: boolean; slabBytes?: number; maxPages?: number; maxUploadBytesPerFrame?: number; lazySlabs?: boolean } | null;
}

export interface MeshletRuntimeState {
  id: string;
  vizMode: 0 | 1 | 2;
  errorThresholdPx: number;
  enableConeCull: boolean;
  enableFrustumCull: boolean;
  enableLodCut: boolean;
  enableStats: boolean;
  selectionOnly?: boolean;
  forcedLod: number;
  maxDrawDist: number;
  castShadow: boolean;
  occlusionCulling: boolean;
  useSceneMaterials: boolean;
  attached: boolean;
  supported: boolean;
  instanceCount: number;
  totalClusters: number;
  virtualTriangles: number;
  slabCount: number;
  visBufferActive: boolean;
  renderPath: MeshletRenderPath;
  useBvhTraversal: boolean;
  twoPassHiZ: boolean;
}

/** Live GPU runtime controller managing compute Cluster-LOD culling, Hi-Z occlusion, VisBuffer/Forward rendering, CSM shadows, and DAG streaming. */
export interface MeshletRuntimeController {
  readonly id: string;
  readonly attached: boolean;
  /** `true` when attached to a WebGPU renderer; `false` on WebGL 2 or Software fallback. */
  readonly supported: boolean;
  readonly totalClusters: number;
  readonly virtualTriangles: number;
  readonly slabCount: number;
  readonly visBufferProvider: VisBufferProvider | null;
  readonly streamer: DagPageStreamer | null;
  readonly dagStreamer: OutOfCoreDagStreamer | null;
  readonly rteOrigin64: Float64Array;
  getDagStreamer(): OutOfCoreDagStreamer | null;
  setRteOrigin(ox?: number, oy?: number, oz?: number): void;
  setVizMode(mode: MeshletVizMode): number;
  setErrorThreshold(px: number): number;
  setConeCull(enabled: boolean): boolean;
  setFrustumCull(enabled: boolean): boolean;
  setLodCut(enabled: boolean): boolean;
  /** Pin a specific LOD level (`0..15`, clamped to each asset's max LOD), or `-1`/`null` for continuous LOD cut. */
  setForcedLod(lod: number | null): number;
  setCastShadow(enabled: boolean): boolean;
  setOcclusionCulling(enabled: boolean): boolean;
  updateInstances(nextInstances: readonly MeshletInstanceDesc[]): void;
  /** Change one of the runtime's own materials. Those of the scene are changed with the viewer's `updateMaterial`. */
  updateMaterial(index: number, patch: Partial<MaterialInput>): boolean;
  /** Wait until the pictures of its own materials are loaded. */
  whenTexturesReady(): Promise<void>;
  /** What could not be loaded for its own materials. */
  getLoadErrors(): GpuLoadError[];
  getState(): MeshletRuntimeState;
  /** Read back live GPU culling & cluster-LOD counters asynchronously via mapped staging buffer. */
  readStats(): Promise<MeshletStats>;
  /** Create an isolated per-view GPU cluster selection & custom-pass draw handle (e.g. reflection mirror, shadow, portal). */
  createViewSelection(opts?: MeshletViewSelectionOptions): MeshletViewSelection;
  dispose(): void;
}

export interface MeshletViewSelectionOptions {
  id?: string;
  maxVisible?: number;
  useHiZ?: boolean;
}

export interface MeshletViewSelectCamera extends RenderCameraInput {
  fovDeg?: number;
  width?: number;
  height?: number;
  frustum?: ArrayLike<number>;
  frustumPlanes?: ArrayLike<number>;
  orthographic?: boolean;
}

export interface MeshletViewSelectOptions {
  width?: number;
  height?: number;
  errorThresholdPx?: number;
  frustum?: ArrayLike<number>;
  orthographic?: boolean;
  forcedLod?: number;
  useHiZ?: boolean;
  rteOrigin?: Vec3Input;
  cullPass?: 'main' | 'shadow' | 'reflection' | string;
}

export interface MeshletViewBindings {
  readonly indirectBuf: GPUBuffer;
  readonly visibleBuf: GPUBuffer;
  readonly cullUniformBuf: GPUBuffer;
  readonly quantVertsBuf: GPUBuffer;
  readonly meshletVertsBuf: GPUBuffer;
  readonly meshletTrisBuf: GPUBuffer;
  readonly descriptorsBuf: GPUBuffer;
  readonly instanceBuf: GPUBuffer;
  readonly materialBuf: GPUBuffer;
  readonly geometryBindGroup: GPUBindGroup;
  readonly geometryBindGroupLayout: GPUBindGroupLayout;
  readonly maxVisible: number;
}

export interface MeshletViewDrawOptions {
  pipeline?: GPURenderPipeline;
  bindGroups?: Record<number, GPUBindGroup>;
  geometryGroupIndex?: number;
}

export interface MeshletViewSelection {
  readonly id: string;
  readonly maxVisible: number;
  readonly indirectBuf: GPUBuffer;
  readonly visibleBuf: GPUBuffer;
  readonly cullUniformBuf: GPUBuffer;
  readonly unpackWgsl: string;
  encodeSelect(
    encoder: GPUCommandEncoder | GPUComputePassEncoder,
    camera?: MeshletViewSelectCamera,
    opts?: MeshletViewSelectOptions,
  ): boolean;
  getBindings(): MeshletViewBindings;
  encodeDraw(pass: GPURenderPassEncoder, opts?: MeshletViewDrawOptions): boolean;
  dispose(): void;
}

/** Standalone WGSL meshlet vertex unpacker (`@group(1)` bindings, zero `u_frame` dependency) for custom render passes. */
export declare const MESHLET_VIEW_UNPACK_WGSL: string;

/** Build a Nanite-style spatial 64-triangle meshlet hierarchy + multi-LOD Cluster DAG using Garland-Heckbert QEM simplification. */
export declare function buildMeshletHierarchy(mesh: MeshData, opts?: MeshletBuildOptions): MeshletAsset;

/** Deterministically evaluate the exact Cluster-LOD DAG cut on CPU (1:1 mirror of `MESHLET_CULL_WGSL`). */
export declare function evaluateMeshletCutCPU(
  assetOrAssets: MeshletAsset | readonly MeshletAsset[],
  instances?: readonly MeshletInstanceDesc[],
  camera?: RenderCameraInput & { width?: number; height?: number },
  opts?: MeshletCutOptions,
): MeshletCutResult;

/**
 * Attach one or more `MeshletAsset` hierarchies to a Gelatin viewer or WebGPU renderer via compute culling + `drawIndirect`.
 * A `defineMaterial()` material is drawn with the uniform values it has now; a later `setUniform()` does not reach the
 * meshlets and warns once.
 */
export declare function attachMeshletRuntime(
  renderer: ViewerHandle | WebGpuCinemaRenderer,
  opts: MeshletAttachOptions,
): MeshletRuntimeController;
export declare function attachMeshletRuntime(
  renderer: ViewerHandle | WebGpuCinemaRenderer,
  assetOrAssets: MeshletAsset | readonly MeshletAsset[],
  opts?: Omit<MeshletAttachOptions, 'assets'>,
): MeshletRuntimeController;

export interface SplitMeshIntoTilesOptions {
  tiles?: number;
  tilesX?: number;
  tilesZ?: number;
  /** Lock shared inter-tile border vertices during LOD simplification so adjacent tiles match with zero cracks (default `true`). */
  lockBorders?: boolean;
}

export interface TiledMeshletAssetsResult {
  assets: MeshletAsset[];
  instances: Array<{ assetIndex: number }>;
  tileCount: number;
}

/** Split a large mesh into XZ tiles and build an independent `MeshletAsset` hierarchy per tile. */
export declare function buildTiledMeshletAssets(
  mesh: MeshData,
  opts?: SplitMeshIntoTilesOptions & MeshletBuildOptions,
): TiledMeshletAssetsResult;

export interface VisBufferModule {
  shouldUseVisBuffer(renderer: unknown, opts?: Record<string, unknown>, totalClusters?: number): boolean;
  hasPrimitiveIndexFeature(device: unknown, renderer?: unknown): boolean;
  createVisBufferController(opts: Record<string, unknown>): VisBufferProvider;
  [key: string]: unknown;
}

export interface MeshletStreamingModule {
  buildDagPages(asset: MeshletAsset, opts?: Record<string, unknown>): Promise<Record<string, unknown>>;
  decodeDagPage(compressedBytes: Uint8Array, pageMeta: Record<string, unknown>, opts?: Record<string, unknown>): Promise<Record<string, unknown>>;
  createDagPageStreamer(manifest: Record<string, unknown>, opts?: Record<string, unknown>): DagPageStreamer;
  MultiSlabPool: new (opts?: Record<string, unknown>) => Record<string, unknown>;
  [key: string]: unknown;
}

/** Lazily load the desktop fragment depth-equal Visibility Buffer chunk (`0 KB` in base bundle). */
export declare function loadVisBufferModule(): Promise<VisBufferModule>;
/** Lazily load the Phase 5 unique-geometry DAG-page streaming chunk (`0 KB` in base bundle). */
export declare function loadMeshletStreamingModule(): Promise<MeshletStreamingModule>;
