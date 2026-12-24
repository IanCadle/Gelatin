/**
 * @module @gelatin/engine/wasm
 * Optional `#![no_std]` SIMD128 Rust/WASM kernels (`terrain`, `solid`, `spatial`, `meshlet`, `bvh`),
 * loaded on request in Node or the browser via bundler-safe static URLs and SSR-safe inline `Blob` Web Workers.
 * Every kernel has a pure-JavaScript fallback with matching output.
 */

import type { MeshData, NumericArray, Vec2, Vec3, Vec3Input } from './core.js';
import type { SdfShape } from './geom.js';

export type WasmKernelSource = WebAssembly.Module | Uint8Array | ArrayBuffer | string | URL | undefined;
export type ComputeBackend = 'wasm' | 'js' | 'wasm-worker';

export interface WasmLoadOptions {
  /** Throw on fetch/404 failure instead of warning and falling back to pure JS. */
  strict?: boolean;
}

export interface WasmLoadedStatus {
  terrain: boolean;
  solid: boolean;
  spatial: boolean;
  meshlet: boolean;
  bvh: boolean;
}

export interface WasmKernelExports {
  memory: WebAssembly.Memory;
  abi_version(): number;
  [fn: string]: unknown;
}

export interface ErodeHeightfieldOptions {
  /** Distance between samples. Default `worldSize / (side - 1)`, or 1 without a worldSize. */
  cellSize?: number;
  /** 0..256, default 24. */
  steps?: number;
  /** Rain per step, >= 0 (default 0.075). */
  rain?: number;
  /** Slope above which loose ground slides, >= 0 (default 0.85). */
  talus?: number;
  /** Side of the square that `sampleHeight` covers, centred on 0. Default `(side - 1) * cellSize`. */
  worldSize?: number;
  /** Use the JavaScript copy even when the kernel is loaded. */
  forceJs?: boolean;
}

export interface ErodeHeightfieldResult {
  height: Float32Array;
  /** 0..1 */
  moisture: Float32Array;
  /** -1 (hollow) .. 1 (ridge) */
  curvature: Float32Array;
  side: number;
  backend: ComputeBackend;
  /** Bilinear height at world (x, z), clamped to the edge. */
  sampleHeight(x: number, z: number): number;
}

export interface BuildSdfMeshWasmOptions {
  /** Cells per side, integer 4..96 (default 32). */
  resolution?: number;
  /** The shapes are meshed inside the cube -boundsHalf..+boundsHalf and cut flat at its faces (default 1.5). */
  boundsHalf?: number;
  /** Use the JavaScript copy even when the kernel is loaded. */
  forceJs?: boolean;
}

export interface PoissonScatterWasmOptions {
  /** Most points to place (default 256). */
  countMax?: number;
  /** Smallest distance between two points (default 1). */
  minDist?: number;
  /** Side of the square to fill, centred on 0 (default 32). */
  worldSize?: number;
  /** Any number or text. */
  seed?: number | string;
  /** maskSide x maskSide heights over the same square, at most 4097 x 4097. */
  mask?: NumericArray | null;
  /** Default: the square root of `mask.length`. */
  maskSide?: number;
  /** Only place points where the mask is at least this high. */
  minHeight?: number;
  /** Only place points where the mask is at most this high. */
  maxHeight?: number;
  /** Only place points where the mask's slope (rise over run) is at most this, >= 0. */
  maxSlope?: number;
  /** Optional square variable-density weight grid in `[0, 1]` over the world square. */
  density?: NumericArray | null;
  /** Side length of `density` (or sample resolution when using `densityFn`). */
  densitySide?: number;
  /** Analytic variable-density callback `(x, z) => weight` in `[0, 1]`. */
  densityFn?: ((x: number, z: number) => number) | null;
  /** Opt-in: when `countMax` is too low to fill the area at `minDist`, thin evenly across the whole usable area instead of clustering near the first seed (default `false` in 1.x to preserve seed output). */
  evenSpread?: boolean;
  /** Use the JavaScript copy even when the kernel is loaded. */
  forceJs?: boolean;
}

export interface PoissonScatterResult {
  /** Flat `[x0, z0, x1, z1, ...]` coordinates. */
  points: Float32Array;
  count: number;
  backend: ComputeBackend;
}

export interface MeshletDagMeshInput {
  positions: NumericArray;
  indices: NumericArray;
  normals?: NumericArray | null;
  uvs?: NumericArray | null;
}

export interface BuildMeshletDagOptions {
  /** Maximum unique vertices per meshlet (16..64, default 64). */
  maxVerts?: number;
  /** Maximum triangles per meshlet (16..124, default 124). */
  maxTris?: number;
  /** Normal-cone clustering weight (default 0.5). */
  coneWeight?: number;
  /** Vertex-attribute QEM weight (default 0.5). */
  attrWeight?: number;
  /** Target fraction of triangles removed per LOD step (`0.25..0.75`, default `0.5`). */
  targetReduction?: number;
  /** Optional per-vertex lock mask (`1` = pinned across all LOD simplification levels). */
  lockedVerts?: Uint8Array | ArrayLike<number> | null;
  /** Use the pure-JS fallback even when `meshlet.wasm` is loaded. */
  forceJs?: boolean;
}

export interface BuildMeshletDagWorkerOptions extends BuildMeshletDagOptions {
  /** Optional abort signal cancelling a queued or in-flight worker job. */
  signal?: AbortSignal | null;
  /** Per-task timeout in milliseconds (default `60000`). */
  timeoutMs?: number;
  /** Queue priority (higher runs sooner, default `0`). */
  priority?: number;
  /** Optional custom worker pool created via `createWorkerPool()`. */
  pool?: unknown;
}

export interface MeshletDagResult {
  header: Float32Array;
  boundsMin: Vec3;
  boundsExtent: number;
  clusterCount: number;
  groupCount: number;
  bvhNodeCount: number;
  vertexCount: number;
  lodLevels: number;
  coarseClusterStart: number;
  coarseClusterCount: number;
  leafCount: number;
  coneCullRatio: number;
  quantVerts: Uint32Array;
  meshletVerts: Uint32Array;
  meshletTris: Uint32Array;
  descriptors: Uint32Array;
  descriptorsF32: Float32Array;
  /** Optional per-cluster monotonic group LOD spheres (`4 * clusterCount` floats: `[cx, cy, cz, r]`), stored apart from tight culling `selfSphere`. */
  lodSpheres?: Float32Array | null;
  bvhNodes: Uint32Array;
  bvhNodesF32: Float32Array;
  backend: ComputeBackend;
}

export interface ComputeSurfaceDerivativesWasmOptions {
  /** Overwrite non-zero curvature/cavity attributes already present on `mesh.attributes`. */
  overwriteExisting?: boolean;
  /** Force the pure-JS fallback even when `meshlet.wasm` is loaded. */
  forceJs?: boolean;
}

export interface ComputeSurfaceDerivativesWasmResult {
  attributes: Float32Array;
  backend: ComputeBackend;
}

export interface BuildCwbvhOptions {
  /** SAH histogram bin count (8..32, default 16). */
  bins?: number;
  /** Use the pure-JS fallback even when `bvh.wasm` is loaded. */
  forceJs?: boolean;
}

export interface CwbvhResult {
  header: Float32Array;
  boundsMin: Vec3;
  boundsMax: Vec3;
  nodeCount: number;
  triCount: number;
  binCount: number;
  leafCount: number;
  nodeStrideBytes: number;
  nodes: Uint32Array;
  triIndices: Uint32Array;
  backend: ComputeBackend;
}

export interface CwbvhRayHit {
  hit: boolean;
  t: number;
  triIndex: number;
  u: number;
  v: number;
  triTests: number;
  nodeVisits: number;
}

export interface BlobWorkerHandle {
  worker: Worker;
  terminate(): void;
}

export declare function setWasmBaseUrl(baseUrl: string | null): void;
export declare function isWasmLoaded(): WasmLoadedStatus;
export declare function shrinkWasmArenas(): void;
export declare function loadTerrainWasm(source?: WasmKernelSource, opts?: WasmLoadOptions): Promise<WasmKernelExports | null>;
export declare function loadSolidWasm(source?: WasmKernelSource, opts?: WasmLoadOptions): Promise<WasmKernelExports | null>;
export declare function loadSpatialWasm(source?: WasmKernelSource, opts?: WasmLoadOptions): Promise<WasmKernelExports | null>;
export declare function loadMeshletWasm(source?: WasmKernelSource, opts?: WasmLoadOptions): Promise<WasmKernelExports | null>;
export declare function loadBvhWasm(source?: WasmKernelSource, opts?: WasmLoadOptions): Promise<WasmKernelExports | null>;
export declare function loadAllWasm(sources?: {
  terrain?: WasmKernelSource;
  solid?: WasmKernelSource;
  spatial?: WasmKernelSource;
  meshlet?: WasmKernelSource;
  bvh?: WasmKernelSource;
  strict?: boolean;
}): Promise<{
  terrain: WasmKernelExports | null;
  solid: WasmKernelExports | null;
  spatial: WasmKernelExports | null;
  meshlet: WasmKernelExports | null;
  bvh: WasmKernelExports | null;
}>;

/** Hydraulic + thermal erosion of a side x side heightfield. The input is not changed. */
export declare function erodeHeightfieldWasm(heightfield: NumericArray, side: number, opts?: ErodeHeightfieldOptions): ErodeHeightfieldResult;
/** Mesh a list of SDF shapes, the same list `sdfFromOps` takes. Throws when the result is empty. */
export declare function buildSdfMeshWasm(ops: readonly SdfShape[], opts?: BuildSdfMeshWasmOptions): MeshData & { backend: ComputeBackend };
/** Scatter points at least `minDist` apart, optionally filtered by a heightfield mask and variable density grid/function. */
export declare function poissonScatterWasm(opts?: PoissonScatterWasmOptions): PoissonScatterResult;

/** Build a Cluster LOD DAG + 8-way group BVH + quantized 16 B/vert & `u8x3` triangles via `gelatin-meshlet` WASM (or JS fallback). */
export declare function buildMeshletDagWasm(meshOrInputs: MeshData | MeshletDagMeshInput, opts?: BuildMeshletDagOptions): MeshletDagResult;
/** Build a Cluster LOD DAG off-thread inside an inline `Blob` Web Worker (Transferables only, SSR/Node safe fallback). */
export declare function buildMeshletDagWorker(meshOrInputs: MeshData | MeshletDagMeshInput, opts?: BuildMeshletDagWorkerOptions): Promise<MeshletDagResult>;
/** Compute Meyer (2003) cotangent curvature & cavity AO attributes via `#![no_std]` SIMD128 `meshlet.wasm` (with pure-JS fallback). */
export declare function computeSurfaceDerivativesWasm(
  meshOrInputs: MeshData | (MeshletDagMeshInput & { attributes?: NumericArray | null }),
  opts?: ComputeSurfaceDerivativesWasmOptions,
): ComputeSurfaceDerivativesWasmResult;
/** Build a 16–32 bin SAH BLAS collapsed into 8-wide 80-byte CWBVH GPU nodes via `gelatin-bvh` WASM (or JS fallback). */
export declare function buildCwbvhWasm(meshOrInputs: MeshData | Pick<MeshletDagMeshInput, 'positions' | 'indices'>, opts?: BuildCwbvhOptions): CwbvhResult;
/** Trace a ray against a built CWBVH BLAS. */
export declare function traceRayCwbvhWasm(
  cwbvh: CwbvhResult,
  meshOrInputs: MeshData | Pick<MeshletDagMeshInput, 'positions' | 'indices'>,
  origin: Vec3Input,
  dir: Vec3Input,
  tMax?: number,
): CwbvhRayHit;

/** Returns true when browser Web Workers + `Blob` object URLs are available (safe in SSR/Node). */
export declare function isWorkerSupported(): boolean;
/** Default worker pool concurrency based on `navigator.hardwareConcurrency`. */
export declare function defaultWorkerPoolSize(): number;
/** Spawn an inline `Blob` Web Worker from JS source text (zero COOP/COEP, auto-revokes object URL). */
export declare function createBlobWorker(sourceCode: string, opts?: { type?: 'classic' | 'module'; name?: string }): BlobWorkerHandle | null;
/**
 * Create a persistent cancellable Transferable worker pool. A task runs on the main thread through its `fallback` (or
 * the pool's) when workers are unavailable or one crashes. When it crashes after `transferables` were handed over, their
 * data is lost: reading it in the payload throws, so a fallback that needs it rejects.
 */
export declare function createWorkerPool(workerCode: string, opts?: {
  /** Workers at most, `1..16` (default: `defaultWorkerPoolSize()`, at most 4). */
  maxWorkers?: number;
  /** Other name for `maxWorkers`, which wins when both are given. */
  size?: number;
  name?: string;
  /** Kind of worker script (default `'classic'`). */
  type?: 'classic' | 'module';
  /** Timeout of tasks without a `timeoutMs` of their own (default: none). */
  defaultTimeoutMs?: number | null;
  /** Main-thread version of the work, for tasks without a `fallback` of their own. */
  fallback?: ((payload: any, taskOpts?: any) => unknown) | null;
  /** `false`: a task whose worker crashes rejects and does not fall back (default `true`). */
  fallbackOnError?: boolean;
  /** `true`: a task resolves with the `result` field of the worker's answer, not with the whole message (default `false`). */
  unwrapResult?: boolean;
  /** Creates the workers in place of `workerCode`. `null` as the answer means that workers are unavailable. */
  workerFactory?: ((slotId: number) => BlobWorkerHandle | null) | null;
}): {
  submit<T = unknown>(payload: unknown, opts?: { priority?: number; signal?: AbortSignal | null; timeoutMs?: number | null; transferables?: Transferable[]; fallback?: (payload: any, taskOpts?: any) => T | Promise<T> }): Promise<T>;
  stats(): {
    maxWorkers: number;
    activeWorkers: number;
    busyWorkers: number;
    idleWorkers: number;
    queued: number;
    completed: number;
    cancelled: number;
    timedOut: number;
    disposed: boolean;
  };
  /** Terminate every worker; queued and running tasks reject with an `AbortError`. */
  dispose(): void;
  /** Same as `dispose()`. */
  terminate(): void;
  /** Workers at most, the `maxWorkers` of this pool. */
  readonly size: number;
};
/** Shared meshlet build worker pool. */
export declare function getSharedMeshletWorkerPool(): ReturnType<typeof createWorkerPool>;
/** Terminate shared worker pools. */
export declare function disposeSharedWorkerPools(): void;
/** Run a self-contained function inside a one-shot inline `Blob` Worker using Transferables, falling back on main thread when unavailable. When the worker crashes after `transferables` were handed over, it rejects if `fn` reads their data. */
export declare function runInBlobWorker<T, R>(fn: (payload: T) => R | Promise<R>, payload: T, transferables?: Transferable[]): Promise<R>;

/** Unpack one 16-byte quantized meshlet vertex into `{ position, normal, uv }`. */
export declare function unpackQuantizedMeshletVertex(
  quantVerts: Uint32Array,
  idx: number,
  boundsMin: Vec3Input,
  boundsExtent: number,
): { position: Vec3; normal: Vec3; uv: Vec2 };
/** Unpack one packed `u8x3` local meshlet triangle word into `[i0, i1, i2]`. */
export declare function unpackMeshletTriangle(packedTri: number): [number, number, number];
