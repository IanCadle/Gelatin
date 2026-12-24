/**
 * @module @gelatin/engine/world/terrain
 * GPU CDLOD / clipmap streaming terrain wired to `FloatingOrigin64`, `WorldStreamer`,
 * `RuntimeVirtualTextureSystem` (RVT), `VirtualShadowMapSystem` (VSM), and `PhysicsSector64`.
 */

import type { MaterialInput, NumericArray, Vec2Input, Vec3, Vec3Input } from './core.js';
import type { MaterialDesc } from './field.js';
import type { MaterialExternalTextureBinding, UniformValue, WebGpuCinemaRenderer } from './gpu.js';
import type { HeightfieldShapeSpec } from './sim.js';
import type { ViewerHandle } from './viewer.js';
import type { FloatingOrigin64, PhysicsSector64 } from './world.js';

export declare const CDLOD_HOLE_SENTINEL: number;

export declare const CDLOD_DEFAULTS: Readonly<{
  worldSize: number;
  tileResolution: number;
  lodLevels: number;
  morphStartRatio: number;
  lodDistanceFactor: number;
  minHeight: number;
  maxHeight: number;
  atlasCapacity: number;
  maxPatches: number;
  fallbackSide: number;
  fallbackSpan: number;
}>;

export type CdlodHeightSampleResult = number | { height: number; hole?: boolean };

export type CdlodHeightSource =
  | ((x64: number, z64: number) => CdlodHeightSampleResult)
  | Float32Array
  | readonly number[]
  | {
      heights?: NumericArray;
      cols?: number;
      rows?: number;
      sizeX?: number;
      sizeZ?: number;
      originX?: number;
      originZ?: number;
      sample?: (x64: number, z64: number) => CdlodHeightSampleResult;
      heightAt?: (x64: number, z64: number) => CdlodHeightSampleResult;
      /**
       * Loads `tileResolution` * `tileResolution` heights, or one texel more on each side. `null` means that `sample()` heights are right for this tile.
       * If it rejects or the length is wrong, the terrain warns once per kind of error, shows a coarser tile or `sample()` heights
       * meanwhile, and asks again with a growing delay (0.25 to 30 s) while the tile is in view.
       */
      loadTile?: (tx: number, tz: number, lod: number, signal?: AbortSignal) => Promise<Float32Array | { heights: NumericArray } | null>;
    };

export interface CdlodTerrainMaterialOptions {
  lowColor?: Vec3Input;
  rockColor?: Vec3Input;
  snowColor?: Vec3Input;
  roughness?: number;
  slopeThreshold?: number;
  snowAltitude?: number;
}

export type CdlodTerrainMaterialMode = 'biome' | 'pbr' | 'field';

export type CdlodTerrainMaterialInput =
  | CdlodTerrainMaterialOptions
  | MaterialInput
  | MaterialDesc
  | string
  | number;

export interface CdlodTerrainOptions {
  id?: string;
  worldSize?: number;
  origin?: Vec2Input;
  tileResolution?: number;
  lodLevels?: number;
  basePatchSize?: number;
  morphStartRatio?: number;
  lodDistanceFactor?: number;
  minHeight?: number;
  maxHeight?: number;
  heightScale?: number;
  heightSource?: CdlodHeightSource;
  holeSource?: ((x64: number, z64: number) => boolean) | null;
  floatingOrigin?: FloatingOrigin64;
  sectorSize?: number;
  rvt?: boolean | Record<string, unknown>;
  vsm?: boolean | Record<string, unknown>;
  material?: CdlodTerrainMaterialInput;
  castShadow?: boolean;
  atlasCapacity?: number;
  maxPatches?: number;
  fallbackSide?: number;
  fallbackSpan?: number;
}

export interface CdlodPatchRecord {
  tx: number;
  tz: number;
  lod: number;
  originX64: number;
  originZ64: number;
  size: number;
  morphStart: number;
  morphEnd: number;
  distSq: number;
  tileLayer?: number;
  uMin?: number;
  vMin?: number;
  uSpan?: number;
  vSpan?: number;
}

export interface CdlodSelectionResult {
  patches: CdlodPatchRecord[];
  ranges: Float64Array;
  morphStarts: Float64Array;
  leafSize: number;
}

export interface CdlodUpdateResult {
  patchCount: number;
  visiblePatches: CdlodPatchRecord[];
  lodCounts: number[];
  residentTiles: number;
  rteOrigin64: Float64Array;
}

export interface CdlodVertexEval {
  x: number;
  y: number;
  z: number;
  morph: number;
  morphedGridX: number;
  morphedGridZ: number;
  isSkirt?: boolean;
}

export interface CdlodTerrainStats {
  patchCount: number;
  lodCounts: number[];
  residentTiles: number;
  atlasCapacity: number;
  triangleCount: number;
  gpuUploads: number;
  rvtEnabled: boolean;
  vsmEnabled: boolean;
  backend: 'webgpu' | 'fallback-mesh' | 'cpu';
  materialMode: CdlodTerrainMaterialMode;
}

/** `bakedBrushes` is the number of brushes already in `heights`. Keep it when you rebuild a payload, so that later edits are added at commit. */
export interface CdlodStreamerHooks {
  generateChunk(ctx: { cx: number; cz: number; lod: number; signal?: AbortSignal }): Promise<{ heights: Float32Array; byteLength: number; bakedBrushes?: number }>;
  onCommitChunk(record: { cx: number; cz: number; lod: number; payload?: { heights?: Float32Array; bakedBrushes?: number } | null }, payload?: { heights?: Float32Array; bakedBrushes?: number } | null): void;
  onEvictChunk(record: { cx: number; cz: number; lod: number }): void;
}

export declare function computeCdlodRanges(
  basePatchSize: number,
  lodLevels: number,
  morphStartRatio?: number,
  distanceFactor?: number,
): { ranges: Float64Array; morphStarts: Float64Array };

export declare function selectCdlodPatches(opts: {
  camPos64: Vec3Input | Float64Array;
  worldSize?: number;
  originX?: number;
  originZ?: number;
  lodLevels?: number;
  basePatchSize?: number | null;
  morphStartRatio?: number;
  lodDistanceFactor?: number;
  minHeight?: number;
  maxHeight?: number;
  frustumPlanes?: NumericArray | null;
  frustumOrigin64?: Vec3Input | Float64Array | null;
  maxPatches?: number;
}): CdlodSelectionResult;

export declare function evaluateCdlodVertexCpu(
  gridX: number,
  gridZ: number,
  patch: CdlodPatchRecord,
  camPos64: Vec3Input | Float64Array,
  sampleHeightFn: (x64: number, z64: number) => number,
  tileResolution?: number,
): CdlodVertexEval;

export declare class CdlodTerrain {
  readonly id: string;
  readonly worldSize: number;
  readonly originX: number;
  readonly originZ: number;
  readonly tileResolution: number;
  readonly lodLevels: number;
  readonly basePatchSize: number;
  readonly floatingOrigin: FloatingOrigin64;

  constructor(viewerOrRenderer?: ViewerHandle | WebGpuCinemaRenderer | null, opts?: CdlodTerrainOptions);
  whenReady(): Promise<unknown>;
  update(camPos64?: Vec3Input | Float64Array, opts?: { updateOrigin?: boolean; frustumPlanes?: NumericArray | null; frustumOrigin64?: Vec3Input | Float64Array | null }): CdlodUpdateResult;
  getHeightAt(x64: number, z64: number): number;
  getNormalAt(x64: number, z64: number, eps?: number | null): Vec3;
  isHoleAt(x64: number, z64: number): boolean;
  getHeightfieldDescriptor(centerX64?: number, centerZ64?: number, sizeMeters?: number, resolution?: number, physicsSector?: PhysicsSector64 | null): HeightfieldShapeSpec;
  createStreamerHooks(): CdlodStreamerHooks;
  setBrushHeight(x64: number, z64: number, radius: number, fn: (currentHeight: number, dist01: number, x64: number, z64: number) => number): number;
  setMaterial(material?: CdlodTerrainMaterialInput): boolean;
  updateMaterial(patch: CdlodTerrainMaterialOptions | Partial<MaterialInput>): boolean;
  setUniform(name: string, value: UniformValue): boolean;
  setMaterialTextures(viewsMap: Record<string, MaterialExternalTextureBinding>): boolean;
  getStats(): CdlodTerrainStats;
  dispose(): void;
}

export declare function createCdlodTerrain(
  viewerOrRenderer?: ViewerHandle | WebGpuCinemaRenderer | null,
  opts?: CdlodTerrainOptions,
): CdlodTerrain;
