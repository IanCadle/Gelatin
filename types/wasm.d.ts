/**
 * @module @gelatin/engine/wasm
 * Zero-dependency ESM WASM lazy loader (Node + Browser), deterministic pure-JS fallbacks,
 * and calibrated Hardware Cost Router for Rust SIMD128 terrain, solid, and spatial kernels.
 */

import type { Bounds, NumericArray, Vec2Input, Vec3, Vec3Input } from './core.js';

export declare const WASM_ABI_VERSION: 4;
export declare const VERTEX_STRIDE_FLOATS: 12;
export declare const SDF_OP_STRIDE: 12;

export declare const SDF_PRIM: Readonly<{
  SPHERE: 0;
  BOX: 1;
  CYLINDER: 2;
  TORUS: 3;
  CAPSULE: 4;
}>;

export declare const SDF_OP: Readonly<{
  UNION: 0;
  SUBTRACT: 1;
  INTERSECT: 2;
  SMOOTH_UNION: 3;
  SMOOTH_SUBTRACT: 4;
  SMOOTH_INTERSECT: 5;
}>;

export type WasmKernelSource = WebAssembly.Module | Uint8Array | ArrayBuffer | string | URL | undefined;
export type ComputeBackend = 'wasm' | 'js';
export type ExecutionBackend = 'js' | 'wasm' | 'webgpu';
export type ExecutionWorkloadKind =
  | 'erosion'
  | 'hydraulic'
  | 'thermal'
  | 'sdf'
  | 'gear'
  | 'solid'
  | 'scatter'
  | 'overlaps'
  | 'spatial'
  | 'sweep'
  | 'field';

export interface WasmLoadedStatus {
  terrain: boolean;
  solid: boolean;
  spatial: boolean;
}

export interface WasmKernelExports {
  memory: WebAssembly.Memory;
  abi_version(): number;
  [fn: string]: unknown;
}

export interface ExecutionBackendOptions {
  kind?: ExecutionWorkloadKind;
  gridSize?: number;
  steps?: number;
  hasWebGPU?: boolean;
  needsCpuReadback?: boolean;
  hasWasm?: boolean;
}

export interface ErodeHeightfieldOptions {
  heightfield?: NumericArray;
  height?: NumericArray;
  side?: number;
  cellSize?: number;
  steps?: number;
  rain?: number;
  talus?: number;
  worldSize?: number;
  minH?: number;
  maxH?: number;
  forceJs?: boolean;
  kernel?: WasmKernelExports | null;
}

export interface ErodeHeightfieldResult {
  height: Float32Array;
  moisture: Float32Array;
  curvature: Float32Array;
  quantized: Uint16Array;
  minHeight: number;
  maxHeight: number;
  side: number;
  backend: ComputeBackend;
  sampleHeight(x: number, z: number, worldSize?: number): number;
}

export interface ShoreMapResult {
  shore: Float32Array;
  travel: Float32Array;
  surf: Float32Array;
  backend: ComputeBackend;
  bakeMs: number;
}

export interface WasmUnpackedMesh {
  vertices: Float32Array;
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  attributes: Float32Array;
  indices: Uint32Array;
  vertexCount: number;
  indexCount: number;
  backend: ComputeBackend;
}

export interface BuildInvoluteGearWasmOptions {
  teeth?: number;
  module?: number;
  moduleM?: number;
  thickness?: number;
  boreRadius?: number;
  boreR?: number;
  bevel?: number;
  pressureDeg?: number;
  forceJs?: boolean;
  kernel?: WasmKernelExports | null;
}

export interface SdfOpDescriptor {
  type?: 'sphere' | 'box' | 'cylinder' | 'torus' | 'capsule' | number;
  prim?: 'sphere' | 'box' | 'cylinder' | 'torus' | 'capsule' | number;
  op?: 'union' | 'subtract' | 'difference' | 'intersect' | 'intersection' | 'smooth_union' | 'smoothUnion' | 'smin' | 'smooth_subtract' | 'smoothSubtract' | 'smooth_intersect' | 'smoothIntersect' | number;
  combine?: 'union' | 'subtract' | 'difference' | 'intersect' | 'intersection' | 'smooth_union' | 'smoothUnion' | 'smin' | 'smooth_subtract' | 'smoothSubtract' | 'smooth_intersect' | 'smoothIntersect' | number;
  pos?: Vec3Input;
  center?: Vec3Input;
  rot?: Vec3Input;
  a?: Vec3Input;
  b?: Vec3Input;
  size?: Vec3Input;
  halfExtents?: Vec3Input;
  params?: NumericArray;
  radius?: number;
  r?: number;
  height?: number;
  h?: number;
  minorRadius?: number;
  k?: number;
  smooth?: number;
  smoothK?: number;
}

export interface BuildSdfMeshWasmOptions {
  resolution?: number;
  res?: number;
  boundsHalf?: number;
  forceJs?: boolean;
  kernel?: WasmKernelExports | null;
}

export interface PoissonScatterWasmOptions {
  countMax?: number;
  maxCount?: number;
  minDist?: number;
  worldSize?: number;
  seed?: number;
  mask?: NumericArray | null;
  maskSide?: number;
  minHeight?: number;
  minH?: number;
  maxHeight?: number;
  maxH?: number;
  maxSlope?: number;
  forceJs?: boolean;
  kernel?: WasmKernelExports | null;
}

export interface PoissonScatterResult {
  /** Flat `[x0, z0, x1, z1, ...]` coordinates. */
  points: Float32Array;
  count: number;
  backend: ComputeBackend;
}

export type AabbInput = Float32Array | ReadonlyArray<readonly [number, number, number, number, number, number] | Pick<Bounds, 'min' | 'max'>>;

export interface OverlapPair {
  i: number;
  j: number;
  pen: Vec3;
}

export interface CheckOverlapsResult {
  count: number;
  raw: Float32Array;
  pairs: OverlapPair[];
  truncated: boolean;
  backend: ComputeBackend;
}

export interface CapsuleSweepOptions {
  worldSize?: number;
  from?: Vec2Input | Vec3Input;
  start?: Vec2Input | Vec3Input;
  to?: Vec2Input | Vec3Input;
  end?: Vec2Input | Vec3Input;
  x0?: number;
  z0?: number;
  x1?: number;
  z1?: number;
  radius?: number;
  maxStepHeight?: number;
  bridges?: AabbInput;
  aabbs?: AabbInput;
  forceJs?: boolean;
  kernel?: WasmKernelExports | null;
}

export interface CapsuleSweepResult {
  fraction: number;
  reachable: boolean;
  backend: ComputeBackend;
}

export declare function setWasmBaseUrl(baseUrl: string | null): void;
export declare function isWasmLoaded(): WasmLoadedStatus;
export declare function loadTerrainWasm(source?: WasmKernelSource): Promise<WasmKernelExports>;
export declare function loadSolidWasm(source?: WasmKernelSource): Promise<WasmKernelExports>;
export declare function loadSpatialWasm(source?: WasmKernelSource): Promise<WasmKernelExports>;
export declare function loadAllWasm(sources?: { terrain?: WasmKernelSource; solid?: WasmKernelSource; spatial?: WasmKernelSource }): Promise<{
  terrain: WasmKernelExports;
  solid: WasmKernelExports;
  spatial: WasmKernelExports;
}>;

/** Calibrated cost router choosing `'js'`, `'wasm'`, or `'webgpu'` for a given workload size. */
export declare function selectExecutionBackend(opts?: ExecutionBackendOptions): ExecutionBackend;

/** Deterministic hydraulic + thermal heightfield erosion (WASM SIMD128 or pure-JS fallback). */
export declare function erodeHeightfieldWasm(heightfield: NumericArray, side: number, opts?: ErodeHeightfieldOptions): ErodeHeightfieldResult;
export declare function erodeHeightfieldWasm(opts: ErodeHeightfieldOptions & { heightfield: NumericArray; side: number }): ErodeHeightfieldResult;

export declare function quantizeHeightfieldWasm(
  heightfield: NumericArray,
  side: number,
  minH: number,
  maxH: number,
  opts?: { forceJs?: boolean; kernel?: WasmKernelExports | null },
): Uint16Array;

export declare function sampleHeightWasm(
  heightfield: NumericArray,
  side: number,
  worldSize: number,
  x: number,
  z: number,
  opts?: { forceJs?: boolean; alreadyStaged?: boolean; kernel?: WasmKernelExports | null },
): number;

/** 2D Exact EDT + Eikonal fast-sweeping shore distance, wave travel time, and surf shelter baker. */
export declare function bakeShoreMapWasm(
  heightGrid: NumericArray,
  domeHeightGrid: NumericArray | null,
  size: number,
  extent: number,
  opts?: { forceJs?: boolean; kernel?: WasmKernelExports | null },
): ShoreMapResult;

export declare function buildInvoluteGearWasm(opts?: BuildInvoluteGearWasmOptions): WasmUnpackedMesh;
export declare function packSdfOps(ops: readonly SdfOpDescriptor[] | Float32Array): { buffer: Float32Array; opCount: number };
export declare function buildSdfMeshWasm(ops: readonly SdfOpDescriptor[] | Float32Array, opts?: BuildSdfMeshWasmOptions): WasmUnpackedMesh;
export declare function poissonScatterWasm(opts?: PoissonScatterWasmOptions): PoissonScatterResult;
export declare function checkOverlapsWasm(aabbs: AabbInput, opts?: { count?: number; clearance?: number; forceJs?: boolean; kernel?: WasmKernelExports | null }): CheckOverlapsResult;
export declare function capsuleSweepHeightfieldWasm(heightfield: NumericArray, side: number, opts?: CapsuleSweepOptions): CapsuleSweepResult;
