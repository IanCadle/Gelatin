/**
 * @module @gelatin/engine/wasm
 * Optional Rust SIMD kernels, loaded on request in Node or the browser. Every function also works
 * without them, in JavaScript, with the same result.
 */

import type { MeshData, NumericArray } from './core.js';
import type { SdfShape } from './geom.js';

export declare const WASM_ABI_VERSION: 5;

export type WasmKernelSource = WebAssembly.Module | Uint8Array | ArrayBuffer | string | URL | undefined;
export type ComputeBackend = 'wasm' | 'js';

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
  /** maskSide x maskSide heights over the same square, at most 513 x 513. */
  mask?: NumericArray | null;
  /** Default: the square root of `mask.length`. */
  maskSide?: number;
  /** Only place points where the mask is at least this high. */
  minHeight?: number;
  /** Only place points where the mask is at most this high. */
  maxHeight?: number;
  /** Only place points where the mask's slope (rise over run) is at most this, >= 0. */
  maxSlope?: number;
  /** Use the JavaScript copy even when the kernel is loaded. */
  forceJs?: boolean;
}

export interface PoissonScatterResult {
  /** Flat `[x0, z0, x1, z1, ...]` coordinates. */
  points: Float32Array;
  count: number;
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

/** Hydraulic + thermal erosion of a side x side heightfield. The input is not changed. */
export declare function erodeHeightfieldWasm(heightfield: NumericArray, side: number, opts?: ErodeHeightfieldOptions): ErodeHeightfieldResult;
/** Mesh a list of SDF shapes, the same list `sdfFromOps` takes. Throws when the result is empty. */
export declare function buildSdfMeshWasm(ops: readonly SdfShape[], opts?: BuildSdfMeshWasmOptions): MeshData & { backend: ComputeBackend };
/** Scatter points at least `minDist` apart, optionally only where a heightfield allows. */
export declare function poissonScatterWasm(opts?: PoissonScatterWasmOptions): PoissonScatterResult;
