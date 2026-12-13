/**
 * @module @gelatin/engine/meshlet
 * Nanite-style GPU Cluster-LOD (DAG) Meshlet builder (Garland-Heckbert QEM edge-collapse),
 * 1:1 CPU reference cut evaluator, full PBR/CSM shadow casting, toggleable GPU Hi-Z occlusion culling,
 * procedural high-poly meshlet benchmark generator, and baseline WebGPU 1.0 indirect-draw runtime.
 */

import type { ColorInput, MaterialInput, MeshData, TransformInput, Vec3 } from './core.js';
import type { GpuLoadError, RenderCameraInput, RenderMaterialInput, WebGpuCinemaRenderer } from './gpu.js';
import type { ViewerHandle } from './viewer.js';

export declare const MESHLET_VERTEX_STRIDE_FLOATS: 12;
export declare const MESHLET_VERTEX_STRIDE_BYTES: 48;
export declare const MESHLET_DESC_FLOATS: 20;
export declare const MESHLET_DESC_BYTES: 80;
export declare const MESHLET_INSTANCE_BYTES: 96;

export type MeshletVizMode = 'beauty' | 'clusters' | 'meshlets' | 'nanite' | 'lod' | 'heatmap' | 0 | 1 | 2;

export declare const MESHLET_VIZ_MODES: Readonly<{
  beauty: 0;
  clusters: 1;
  lod: 2;
}>;

export declare const MESHLET_OBJECT_CULL_WGSL: string;
export declare const MESHLET_CULL_WGSL: string;
export declare const MESHLET_SHADOW_WGSL: string;
export declare const MESHLET_PICK_WGSL: string;
export declare const MESHLET_RENDER_WGSL: string;
export declare const HIZ_COPY_WGSL: string;
export declare const HIZ_DOWN_WGSL: string;

export interface MeshletBuildOptions {
  /** Maximum triangles per meshlet cluster (`4..128`, default `64`). */
  maxTrisPerMeshlet?: number;
  /** Maximum hierarchy LOD levels to construct (`1..8`, default `7`). */
  maxLodLevels?: number;
  /** Optional uniform triangle reduction ratio per LOD step (`0.25..0.75`). */
  targetReduction?: number;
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
  readonly lod0Meshlets: number;
  readonly totalMeshlets: number;
  readonly lodLevels: number;
  readonly perLodMeshlets: number[];
  readonly perLodTriangles: number[];
  readonly vertexCount: number;
  readonly buildMs: number;
}

export interface MeshletBounds {
  readonly min: Vec3;
  readonly max: Vec3;
  readonly center: Vec3;
  readonly radius: number;
}

/** Zero-copy flat typed-array Cluster-LOD meshlet hierarchy ready for WebGPU storage upload. */
export interface MeshletAsset {
  /** Interleaved 48-byte Gelatin vertex buffer (`pos3 + normal3 + uv2 + attr4`). */
  readonly vertexData: Float32Array;
  /** Packed triangle vertex index pool across all LOD meshlets. */
  readonly triangleIndices: Uint32Array;
  /** Raw 80-byte-per-meshlet GPU descriptor buffer (bounding spheres, normal cones, LOD errors, index offsets). */
  readonly meshletDescriptorBuffer: ArrayBuffer;
  readonly meshletDescriptors: Float32Array;
  readonly meshletDescriptorsU32: Uint32Array;
  readonly maxTrisPerMeshlet: number;
  readonly lodRanges: MeshletLodRange[];
  readonly bounds: MeshletBounds;
  readonly stats: MeshletHierarchyStats;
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
}

export interface MeshletAttachOptions {
  /** One or more `MeshletAsset` hierarchies built by `buildMeshletHierarchy()`. */
  assets?: MeshletAsset | readonly MeshletAsset[];
  /** Convenience alias for attaching a single `MeshletAsset`. */
  asset?: MeshletAsset;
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
}

export interface MeshletRuntimeState {
  id: string;
  vizMode: 0 | 1 | 2;
  errorThresholdPx: number;
  enableConeCull: boolean;
  enableFrustumCull: boolean;
  enableLodCut: boolean;
  forcedLod: number;
  maxDrawDist: number;
  castShadow: boolean;
  occlusionCulling: boolean;
  useSceneMaterials: boolean;
  attached: boolean;
  supported: boolean;
  instanceCount: number;
  totalClusters: number;
}

/** Live GPU runtime controller managing compute Cluster-LOD culling, Hi-Z occlusion, CSM shadow casting, and indirect rendering. */
export interface MeshletRuntimeController {
  readonly id: string;
  readonly attached: boolean;
  /** `true` when attached to a WebGPU renderer; `false` on WebGL 2 or Software fallback. */
  readonly supported: boolean;
  readonly totalClusters: number;
  setVizMode(mode: MeshletVizMode): number;
  setErrorThreshold(px: number): number;
  setConeCull(enabled: boolean): boolean;
  setFrustumCull(enabled: boolean): boolean;
  setLodCut(enabled: boolean): boolean;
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
  dispose(): void;
}

export interface HighPolyMeshletDemoOptions {
  preset?: 'sculpture' | 'canyon';
  /** Target triangle count (`512..1_000_000`, default `120_000`). */
  targetTriangles?: number;
  /** Canyon width/depth in metres (default `24`). */
  size?: number;
  /** Surface relief amplitude. */
  detailAmp?: number;
  /** Torus sculpture major radius (default `2.4`). */
  radius?: number;
  /** Torus sculpture tube radius (default `0.85`). */
  tube?: number;
  segmentsU?: number;
  segmentsV?: number;
}

/** Build a Nanite-style spatial 64-triangle meshlet hierarchy + multi-LOD Cluster DAG using Garland-Heckbert QEM simplification. */
export declare function buildMeshletHierarchy(mesh: MeshData, opts?: MeshletBuildOptions): MeshletAsset;

/** Deterministically evaluate the exact Cluster-LOD DAG cut on CPU (1:1 mirror of `MESHLET_CULL_WGSL`). */
export declare function evaluateMeshletCutCPU(
  assetOrAssets: MeshletAsset | readonly MeshletAsset[],
  instances?: readonly MeshletInstanceDesc[],
  camera?: RenderCameraInput & { width?: number; height?: number },
  opts?: MeshletCutOptions,
): MeshletCutResult;

/** Attach one or more `MeshletAsset` hierarchies to a Gelatin 4 viewer or WebGPU renderer via compute culling + `drawIndirect`. */
export declare function attachMeshletRuntime(
  renderer: ViewerHandle | WebGpuCinemaRenderer,
  opts: MeshletAttachOptions,
): MeshletRuntimeController;
export declare function attachMeshletRuntime(
  renderer: ViewerHandle | WebGpuCinemaRenderer,
  assetOrAssets: MeshletAsset | readonly MeshletAsset[],
  opts?: Omit<MeshletAttachOptions, 'asset' | 'assets'>,
): MeshletRuntimeController;

export interface SplitMeshIntoTilesOptions {
  tiles?: number;
  tilesX?: number;
  tilesZ?: number;
}

export interface TiledMeshletAssetsResult {
  assets: MeshletAsset[];
  instances: Array<{ assetIndex: number }>;
  tileCount: number;
}

/** Split a large mesh (e.g. terrain) into an XZ grid of tile meshes for per-tile Cluster-LOD cuts. */
export declare function splitMeshIntoTiles(mesh: MeshData, opts?: SplitMeshIntoTilesOptions): MeshData[];

/** Split a large mesh into XZ tiles and build an independent `MeshletAsset` hierarchy per tile. */
export declare function buildTiledMeshletAssets(
  mesh: MeshData,
  opts?: SplitMeshIntoTilesOptions & MeshletBuildOptions,
): TiledMeshletAssetsResult;

/** Generate a zero-asset 100K–500K+ triangle procedural sculpture or canyon mesh for meshlet benchmarking. */
export declare function createHighPolyMeshletDemoMesh(opts?: HighPolyMeshletDemoOptions): MeshData;
