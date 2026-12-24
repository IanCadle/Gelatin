/**
 * @module @gelatin/engine/world
 * Huge Worlds v1.4 subpath: Float64 floating-origin coordinates (`FloatingOrigin64`, `PhysicsSector64`,
 * `SpatialAudioOrigin64`), procedural chunk streaming (`createWorldStreamer`), Virtual Shadow Maps (`VirtualShadowMapSystem`),
 * Runtime Virtual Texturing (`RuntimeVirtualTextureSystem`), orbital Hillaire atmosphere (`PlanetaryAtmosphereSystem`),
 * cascaded DDGI global illumination (`CascadedDdgiSystem`), hybrid compute SW rasterization (`SwVisRasterizer`),
 * and out-of-core Cluster-LOD DAG page streaming (`OutOfCoreDagStreamer`).
 */

import type { NumericArray, Vec3, Vec3Input } from './core.js';
import type { ViewerHandle } from './viewer.js';
import type { GPUCommandEncoder, GPUDevice, GPUTextureView, GPUBuffer } from './webgpu.js';

// ---------------------------------------------------------------------------
// 64-Bit Floating Origin, Physics Sector & Spatial Audio Origin
// ---------------------------------------------------------------------------

export interface FloatingOriginOptions {
  /** Sector quantization size in metres (default `256`). */
  sectorSize?: number;
  initialEye64?: Vec3Input | Float64Array | null;
}

export interface FloatingOriginUpdateResult {
  shifted: boolean;
  epoch: number;
  deltaRte64: Float64Array;
  rteOrigin64: Float64Array;
  rteSector: Int32Array;
  eyeRel32: Float32Array;
  trueAltitudeY64: number;
}

export interface OrbitalPlanetFrame {
  r0Km: number;
  altitudeKm: number;
  planetRadiusKm: number;
  atmoTopKm: number;
  horizonCos: number;
  inVacuum: boolean;
  aerialMaxRangeKm: number;
  planetUp: Float32Array;
}

/** Sector-quantized 64-bit floating-origin coordinator (`256 m` default grid, ~15 um precision at 10,000 km). */
export declare class FloatingOrigin64 {
  sectorSize: number;
  rteOrigin64: Float64Array;
  prevRteOrigin64: Float64Array;
  deltaRte64: Float64Array;
  rteSector: Int32Array;
  eye64: Float64Array;
  eyeRel32: Float32Array;
  trueAltitudeY64: number;
  epoch: number;

  constructor(options?: FloatingOriginOptions);
  update(eye64: Vec3Input | NumericArray, opts?: { forceRebase?: boolean }): FloatingOriginUpdateResult;
  worldToRelative(pos64: Vec3Input | NumericArray, out?: Float32Array): Float32Array;
  relativeToWorld(rel32: Vec3Input | NumericArray, out?: Float64Array): Float64Array;
  chunkOriginToRelative(chunkOrigin64: Vec3Input | NumericArray, out?: Float32Array): Float32Array;
  packParticleShiftDelta(out?: Float32Array): Float32Array;
  buildViewProjRTE(
    target64: Vec3Input | NumericArray,
    up: Vec3Input | NumericArray,
    proj64: NumericArray,
    out?: Float32Array,
  ): { viewProj32: Float32Array; viewProj64: Float64Array };
  rebasePrevViewProj(prevViewProj64: NumericArray, out?: Float32Array): Float32Array;
  modularNoiseOffset(periodSectors?: number, out?: Float32Array): Float32Array;
  computePlanetFrame(opts?: {
    planetRadiusKm?: number;
    atmoTopKm?: number;
    planetCenter64?: Vec3Input | Float64Array | null;
  }): OrbitalPlanetFrame;
}

export declare function createFloatingOrigin(options?: FloatingOriginOptions): FloatingOrigin64;

export interface PhysicsSectorOptions {
  /** Quantized physics sector size in metres (default `1024`). */
  sectorSize?: number;
  hysteresisRatio?: number;
  initialFocus64?: Vec3Input | Float64Array | null;
}

export interface PhysicsSectorUpdateResult {
  rebased: boolean;
  shiftDelta32: Float32Array;
  origin64: Float64Array;
}

/** Quantized `1,024 m` physics sector coordinator keeping collision AABBs within sub-millimetre Float32 accuracy. */
export declare class PhysicsSector64 {
  sectorSize: number;
  recenterThreshold: number;
  origin64: Float64Array;
  prevOrigin64: Float64Array;
  delta64: Float64Array;
  rebaseCount: number;

  constructor(options?: PhysicsSectorOptions);
  updateFocus(
    focus64: Vec3Input | NumericArray,
    onRebase?: ((shiftDelta32: Float32Array, origin64: Float64Array) => void) | null,
  ): PhysicsSectorUpdateResult;
  worldToPhysics(pos64: Vec3Input | NumericArray, out?: Float32Array): Float32Array;
  physicsToWorld(phys32: Vec3Input | NumericArray, out?: Float64Array): Float64Array;
  rayToPhysics(origin64: Vec3Input | NumericArray, dir: Vec3Input | NumericArray, outOrigin?: Float32Array): {
    origin: Float32Array;
    dir: Vec3Input | NumericArray;
  };
}

export declare function createPhysicsSector(options?: PhysicsSectorOptions): PhysicsSector64;

/** Listener-centered 64-bit Web Audio spatializer transform pinning `AudioListener` at `(0, 0, 0)`. */
export declare class SpatialAudioOrigin64 {
  listenerPos64: Float64Array;
  forward: Float32Array;
  up: Float32Array;

  constructor();
  setListener(pos64: Vec3Input | NumericArray, forward?: Vec3Input | NumericArray | null, up?: Vec3Input | NumericArray | null): void;
  applyToAudioListener(listener: AudioListener | Record<string, unknown> | null, audioTime?: number): void;
  emitterRelative(emitterPos64: Vec3Input | NumericArray, out?: Float32Array): Float32Array;
}

export declare function createSpatialAudioOrigin(): SpatialAudioOrigin64;

// ---------------------------------------------------------------------------
// Content-Free Procedural Chunk Streamer
// ---------------------------------------------------------------------------

export interface WorldRingSpec {
  lod: number;
  radiusChunks: number;
  collider?: boolean;
  scatter?: boolean;
  clodErrorPx?: number;
}

export interface ChunkBounds64 {
  cx: number;
  cy: number;
  cz: number;
  lod: number;
  sizeMeters: number;
  origin64: Float64Array;
  min64: Float64Array;
  max64: Float64Array;
  center64: Float64Array;
}

export interface ChunkGenerateContext {
  key: string;
  cx: number;
  cy: number;
  cz: number;
  lod: number;
  origin64: Float64Array;
  sizeMeters: number;
  ring: Required<WorldRingSpec>;
  signal: AbortSignal;
}

export interface ChunkCommitRecord<TPayload = unknown, THandle = unknown> {
  key: string;
  cx: number;
  cy: number;
  cz: number;
  lod: number;
  ring: Required<WorldRingSpec>;
  bounds: ChunkBounds64;
  handles: THandle | null;
  payload: TPayload;
  uploadBytes: number;
  /** Origin relative to `floatingOrigin.rteOrigin64`; for `viewer.add()`, pass true world `bounds.origin64` so the renderer rebases objects itself. */
  relOrigin32: Float32Array;
}

export interface ChunkEvictRecord<THandle = unknown> {
  key: string;
  cx: number;
  cy: number;
  cz: number;
  lod: number;
  bounds: ChunkBounds64;
  handles: THandle;
}

/** A failure of one chunk that is not settled yet. */
export interface ChunkErrorRecord {
  key: string;
  cx: number;
  cy: number;
  cz: number;
  lod: number;
  error: unknown;
  message: string;
  /** Failed builds and commits in a row. */
  attempts: number;
  maxRetries: number;
  /** Builds that may still fail before the chunk is given up; `Infinity` after a failed commit, which is always retried. */
  retriesRemaining: number;
  /** The chunk is given up: its build failed more than `maxRetries` times in a row. */
  exhausted: boolean;
  firstFailedAtMs: number;
  lastFailedAtMs: number;
  nextRetryAtMs: number | null;
}

export interface WorldStreamerOptions<TPayload = unknown, THandle = unknown> {
  /** Base LOD-0 chunk edge size in metres (default `64`). */
  chunkSize?: number;
  mode?: '2.5d' | '3d';
  rings?: readonly WorldRingSpec[];
  hysteresisChunks?: number;
  maxConcurrentJobs?: number;
  workerPool?: number;
  maxCommitBytesPerFrame?: number;
  frameUploadBudgetBytes?: number;
  maxCommitMsPerFrame?: number;
  frameCommitBudgetMs?: number;
  maxCollidersPerFrame?: number;
  /** Maximum exponential-backoff retries after a chunk first fails to build (default `3`). A successful build starts the count again. */
  maxRetries?: number;
  /** Initial retry backoff delay in milliseconds, doubling per failed attempt (default `250`). */
  retryBaseDelayMs?: number;
  /** Upper clamp on retry backoff delay in milliseconds (default `30000`). */
  retryMaxDelayMs?: number;
  sectorSize?: number;
  floatingOrigin?: FloatingOrigin64;
  rvt?: RuntimeVirtualTextureSystem | null;
  vsm?: VirtualShadowMapSystem | null;
  nowFn?: () => number;
  generateChunk?: (ctx: ChunkGenerateContext) => TPayload | Promise<TPayload>;
  /**
   * Upload one built chunk and return its handles. If this throws, `update()` rethrows the error, the other chunks are unaffected,
   * and the chunk counts as failed: it is built and committed again under the same backoff as a failed build. `maxRetries` does not
   * apply: the retries go on, at most `retryMaxDelayMs` apart, for as long as the chunk is wanted.
   */
  onCommitChunk?: (record: ChunkCommitRecord<TPayload, THandle>) => THandle;
  onEvictChunk?: (record: ChunkEvictRecord<THandle>) => void;
  evictChunk?: (record: ChunkEvictRecord<THandle>) => void;
  /** Called once when a chunk first fails to generate/load or commit (subsequent retries update `getErrors()`). */
  onChunkError?: (error: ChunkErrorRecord) => void;
}

export interface WorldStreamerStats {
  generatedCount: number;
  committedCount: number;
  evictedCount: number;
  cancelledCount: number;
  failedCount: number;
  committedBytesTotal: number;
  lastFrameCommitBytes: number;
  lastFrameCommitMs: number;
  lastFrameCommittedChunks: number;
  activeChunks: number;
  inFlightJobs: number;
  pendingJobs: number;
  readyCommitQueue: number;
  originEpoch: number;
  rteOrigin64: Vec3;
  originShifted?: boolean;
}

export declare const DEFAULT_WORLD_RINGS: readonly Required<WorldRingSpec>[];
export declare function chunkKey(cx: number, cy: number, cz: number, lod: number): string;
export declare function parseChunkKey(key: string): { cx: number; cy: number; cz: number; lod: number };
export declare function computeChunkBounds64(
  cx: number,
  cy: number,
  cz: number,
  lod: number,
  baseChunkSize: number,
  mode?: '2.5d' | '3d',
): ChunkBounds64;

/** Content-free procedural chunk streaming coordinator with hysteresis, AbortController cancellation, and frame-budgeted commits. */
export declare class WorldStreamer<TPayload = unknown, THandle = unknown> {
  viewer: ViewerHandle | null;
  chunkSize: number;
  mode: '2.5d' | '3d';
  rings: Required<WorldRingSpec>[];
  hysteresisChunks: number;
  maxConcurrentJobs: number;
  maxCommitBytesPerFrame: number;
  maxCommitMsPerFrame: number;
  maxCollidersPerFrame: number;
  maxRetries: number;
  retryBaseDelayMs: number;
  retryMaxDelayMs: number;
  floatingOrigin: FloatingOrigin64;
  rvt: RuntimeVirtualTextureSystem | null;
  vsm: VirtualShadowMapSystem | null;
  stats: Omit<WorldStreamerStats, 'activeChunks' | 'inFlightJobs' | 'pendingJobs' | 'readyCommitQueue' | 'originEpoch' | 'rteOrigin64' | 'originShifted'>;

  constructor(viewerOrOptions?: ViewerHandle | WorldStreamerOptions<TPayload, THandle> | null, options?: WorldStreamerOptions<TPayload, THandle>);
  update(camPos64: Vec3Input | NumericArray, camForward?: Vec3Input | NumericArray | null): WorldStreamerStats;
  flushInFlight(): Promise<void>;
  getActiveChunks(): Array<{
    key: string;
    cx: number;
    cy: number;
    cz: number;
    lod: number;
    ring: Required<WorldRingSpec>;
    bounds: ChunkBounds64;
    handles: THandle | null;
  }>;
  getErrors(): ChunkErrorRecord[];
  getStats(): WorldStreamerStats;
  dispose(): void;
}

export declare function createWorldStreamer<TPayload = unknown, THandle = unknown>(
  options?: WorldStreamerOptions<TPayload, THandle>,
): WorldStreamer<TPayload, THandle>;
export declare function createWorldStreamer<TPayload = unknown, THandle = unknown>(
  viewer: ViewerHandle | null,
  options?: WorldStreamerOptions<TPayload, THandle>,
): WorldStreamer<TPayload, THandle>;

// ---------------------------------------------------------------------------
// Virtual Shadow Maps (VSM)
// ---------------------------------------------------------------------------

export interface VsmClipmapLevel {
  level: number;
  extentM: number;
  texelSizeM: number;
  texelWorldSize: number;
  pageSizeM: number;
  pageWorldSize: number;
  depthRangeM: number;
  pageOriginX: number;
  pageOriginY: number;
  pageOriginZ?: number;
  originModX: number;
  originModY: number;
  deltaX?: number;
  deltaY?: number;
  deltaZ?: number;
  snapX64: number;
  snapY64: number;
  snapZ64: number;
  viewProj: Float32Array;
  lightViewProj: Float32Array;
}

export interface VsmClipmapResult {
  levels: VsmClipmapLevel[];
  sunDir: Vec3;
  basis: { right: Vec3; up: Vec3; dir: Vec3; forward: Vec3 };
}

export interface VsmPagePoolOptions {
  levels?: number;
  isMobile?: boolean;
  mobile?: boolean;
  atlasDim?: number;
  pageTexels?: number;
  activePages?: number;
  backupPages?: number;
  maxRefreshPerFrame?: number;
}

export declare function computeVsmClipmapLevels(
  camPos64: Vec3Input | NumericArray,
  sunDir: Vec3Input | NumericArray,
  rteOrigin64?: Vec3Input | NumericArray,
  opts?: { levels?: number; baseExtentM?: number; extentRatio?: number; depthRangeM?: number; pageTexels?: number },
): VsmClipmapResult;

export declare class VsmPagePool {
  levels: number;
  atlasDim: number;
  pageTexels: number;
  activePages: number;
  backupPages: number;
  constructor(opts?: VsmPagePoolOptions);
  beginFrame(): void;
  invalidateToroidalShift(level: number, prevOriginX: number, prevOriginY: number, newOriginX: number, newOriginY: number, deltaZ?: number): number;
  allocatePage(level: number, tx: number, ty: number, opts?: Record<string, unknown>): Record<string, unknown> | null;
  pinCoarsestCenter(levelData: VsmClipmapLevel, span?: number): number;
  markDynamicDirty(level: number, tx: number, ty: number): void;
  reconcileDynamicPages(activeDynamicKeysThisFrame?: Set<number> | Set<string>): number;
  enqueueSunAngleRefresh(): number;
  stepSunAngleRefresh(maxPages?: number): number;
  processRequestBitmask(reqBitmask: Uint32Array, maxAllocationsPerFrame?: number): Record<string, unknown>;
  getPageTableBytes(): Uint32Array;
}

export interface VirtualShadowMapOptions extends VsmPagePoolOptions {
  mobile?: boolean;
  baseExtentM?: number;
  extentRatio?: number;
  depthRangeM?: number;
}

export declare class VirtualShadowMapSystem {
  device: GPUDevice | null;
  pool: VsmPagePool;
  currentClipmap: VsmClipmapResult | null;
  constructor(device?: GPUDevice | null, opts?: VirtualShadowMapOptions);
  update(
    camPos64: Vec3Input | NumericArray,
    sunDir: Vec3Input | NumericArray,
    rteOrigin64?: Vec3Input | NumericArray,
    opts?: Record<string, unknown>,
  ): Record<string, unknown>;
  packUniforms(width?: number, height?: number): Float32Array;
  encodeMarkPass(encoder: GPUCommandEncoder, depthTexView: GPUTextureView, frameBuffer: GPUBuffer, width: number, height: number): void;
  encodeShadowPasses(encoder: GPUCommandEncoder, renderPageFn?: ((rp: unknown, op: Record<string, unknown>, level: VsmClipmapLevel) => void) | null): void;
  invalidateWorldRect64(minX: number, minZ: number, maxX: number, maxZ: number, minY?: number, maxY?: number): number;
  getPageTableBytes(): Uint32Array;
  dispose(): void;
}

// ---------------------------------------------------------------------------
// Runtime Virtual Texturing (RVT)
// ---------------------------------------------------------------------------

export interface RvtOptions {
  atlasSize?: number;
  mobile?: boolean;
  mipCount?: number;
  indirectionSize?: number;
  baseTileMeters?: number;
  maxBakesPerFrame?: number;
  fieldEvalWgsl?: string;
}

export interface RvtPageLookup {
  resident: boolean;
  physX: number;
  physY: number;
  actualMip: number;
  localX: number;
  localY: number;
}

export interface RvtBakeJob {
  slot: number;
  mip: number;
  tx: number;
  ty: number;
  tileX: number;
  tileZ: number;
  physX: number;
  physY: number;
  worldOriginX64: number;
  worldOriginZ64: number;
  sectorX: number;
  sectorZ: number;
  localOriginX: number;
  localOriginZ: number;
  tileMeters: number;
}

export interface RvtFeedbackResult {
  hits: number;
  misses: number;
  queued: number;
}

export interface RvtFeedbackWindowSnapshot {
  originX: Int32Array;
  originY: Int32Array;
}

export declare function buildRvtBakeWgsl(fieldEvalWgsl?: string): string;

export declare class RuntimeVirtualTextureSystem {
  device: GPUDevice | null;
  mobile: boolean;
  atlasSize: number;
  mipCount: number;
  maxBakesPerFrame: number;
  constructor(device?: GPUDevice | null, options?: RvtOptions);
  tileMetersAt(mip: number): number;
  updateCamera(camPos64: Vec3Input | NumericArray, rteOrigin64?: Vec3Input | NumericArray | null): boolean;
  propagateAncestors(): number;
  lookupPage(worldX: number, worldZ: number, reqMip: number): RvtPageLookup;
  getFeedbackSnapshot(readbackSlot?: number): RvtFeedbackWindowSnapshot | null;
  processFeedbackKeys(keys: Iterable<number> | ArrayLike<number>, originSnapshot?: RvtFeedbackWindowSnapshot | number | null): RvtFeedbackResult;
  invalidateWorldRect64(minX: number, minZ: number, maxX: number, maxZ: number): number;
  dequeueBakeBatch(maxTiles?: number): RvtBakeJob[];
  packWorldUniforms(outBuffer?: ArrayBuffer): ArrayBuffer;
  uploadPageTables(): void;
  packFeedbackUniforms(invViewProj: NumericArray, fbWidth: number, fbHeight: number, downsampleScale?: number, outBuffer?: ArrayBuffer): ArrayBuffer;
  encodeFeedbackPass(
    encoder: GPUCommandEncoder,
    depthView: GPUTextureView,
    invViewProj: NumericArray,
    fbWidth: number,
    fbHeight: number,
    opts?: { downsampleScale?: number; readbackSlot?: number },
  ): void;
  encodeBakePass(encoder: GPUCommandEncoder, jobs: readonly RvtBakeJob[], opts?: { timeSec?: number; splineCount?: number }): number;
  dispose(): void;
}

export declare function createRuntimeVirtualTextureSystem(device?: GPUDevice | null, options?: RvtOptions): RuntimeVirtualTextureSystem;

// ---------------------------------------------------------------------------
// Orbital Multi-Scattering Planetary Atmosphere (Hillaire 2020)
// ---------------------------------------------------------------------------

export interface PlanetaryAtmosphereParams {
  planetRadiusKm: number;
  atmoTopKm: number;
  rayleighScattering: readonly [number, number, number];
  rayleighScaleHeightKm: number;
  mieScattering: number;
  mieAbsorption?: number;
  mieExtinction: number;
  mieAnisotropy: number;
  mieScaleHeightKm: number;
  ozoneAbsorption: readonly [number, number, number];
  ozoneCenterKm: number;
  ozoneHalfWidthKm: number;
  /** @deprecated Use `ozoneHalfWidthKm`. */
  ozoneWidthKm: number;
  groundAlbedo: readonly [number, number, number];
  sunIlluminance: readonly [number, number, number];
  aerialMinRangeKm?: number;
  aerialMaxRangeKm?: number;
  aerialAltSlope?: number;
}

export type PlanetaryAtmosphereOptions = Partial<PlanetaryAtmosphereParams>;

export interface PlanetaryAtmosphereStats {
  r0Km: number;
  altitudeKm: number;
  horizonCos: number;
  inVacuum: boolean;
  aerialMaxRangeKm: number;
  staticLutsReady: boolean;
  skyViewDirty: boolean;
  aerialDirty: boolean;
  staticBakeCount: number;
  skyViewBakeCount: number;
  aerialBakeCount: number;
  dispatchCounts: { transmittance: number; multiScat: number; skyView: number; aerial: number };
  disposed: boolean;
}

export declare const PLANET_ATMO_DEFAULTS: Readonly<PlanetaryAtmosphereParams>;
export declare function computeOrbitalPlanetFrame(opts?: {
  eye64?: Vec3Input | NumericArray;
  planetRadiusKm?: number;
  atmoTopKm?: number;
  planetCenter64?: Vec3Input | NumericArray | null;
  sunDir?: Vec3Input | NumericArray;
}): OrbitalPlanetFrame & Record<string, unknown>;

export declare class PlanetaryAtmosphereSystem {
  device: GPUDevice | null;
  params: PlanetaryAtmosphereParams;
  uniformData: Float32Array;
  constructor(device?: GPUDevice | null, options?: PlanetaryAtmosphereOptions);
  updatePlanetFrame(opts?: {
    eye64?: Vec3Input | NumericArray;
    sunDir?: Vec3Input | NumericArray;
    sunColor?: Vec3Input | NumericArray;
    planetCenter64?: Vec3Input | NumericArray | null;
    planetFrame?: OrbitalPlanetFrame;
    camForward?: Vec3Input | NumericArray;
    camFwd?: Vec3Input | NumericArray;
    camRightSpan?: Vec3Input | NumericArray;
    camUpSpan?: Vec3Input | NumericArray;
    aerialMaxRangeKm?: number;
    sunIntensity?: number;
    sunPower?: number;
    ambientScale?: number;
    tanHalfFovY?: number;
    nearKm?: number;
    farKm?: number;
    sunDiskIntensity?: number;
    aerialNearFadeKm?: number;
  }): OrbitalPlanetFrame & Record<string, unknown>;
  encodeLutPasses(encoder: GPUCommandEncoder, opts?: { forceStatic?: boolean; includeAerial?: boolean }): Record<string, boolean>;
  invalidate(opts?: { staticLuts?: boolean }): void;
  getStats(): PlanetaryAtmosphereStats;
  dispose(): void;
  destroy(): void;
}

export declare function createPlanetaryAtmosphereSystem(device?: GPUDevice | null, options?: PlanetaryAtmosphereOptions): PlanetaryAtmosphereSystem;

// ---------------------------------------------------------------------------
// Toroidal Cascaded DDGI Global Illumination
// ---------------------------------------------------------------------------

export interface CascadedDdgiOptions {
  nearSpacing?: number;
  farSpacing?: number;
  nearSpacingM?: number;
  farSpacingM?: number;
  nearBudget?: number;
  farBudget?: number;
  raysPerProbe?: number;
  probesPerFrame?: number;
  hysteresis?: number;
  normalBias?: number;
  viewBias?: number;
  intensity?: number;
  /** Multi-bounce feedback gain (default `1.0`; clamped to `[0, 1]` with a one-time warning above `1.0`). */
  multiBounceGain?: number;
}

export declare class CascadedDdgiSystem {
  device: GPUDevice | null;
  constructor(device?: GPUDevice | null, opts?: CascadedDdgiOptions);
  invalidateAllProbes(): void;
  updateOrigin64(
    camPos64: Vec3Input | NumericArray,
    rteOrigin64?: Vec3Input | NumericArray,
    envOpts?: Record<string, unknown>,
  ): Record<string, unknown>;
  packCascadeUniforms(): Float32Array;
  packTraceUniforms(envOpts?: Record<string, unknown>): Float32Array;
  packLightUniforms(
    lights?: readonly Record<string, unknown>[] | null,
    rteOrigin64?: Vec3Input | NumericArray,
    camPos64?: Vec3Input | NumericArray | null,
  ): ArrayBuffer;
  encodeTracePass(
    encoder: GPUCommandEncoder,
    cwbvhGpu: Record<string, unknown>,
    vsm?: Record<string, unknown> | null,
    env?: Record<string, unknown> | null,
    matTex?: Record<string, unknown> | null,
  ): boolean;
  encodeUpdatePass(encoder: GPUCommandEncoder): void;
  dispose(): void;
}

// ---------------------------------------------------------------------------
// Hybrid Compute Software Visibility Rasterizer
// ---------------------------------------------------------------------------

export interface SwVisRasterizerOptions {
  width?: number;
  height?: number;
  pixelThreshold?: number;
  maxHitsMultiplier?: number;
  hwEarlyZ?: boolean;
  doubleSided?: boolean;
}

export declare function resolveSwPixelThreshold(renderer?: unknown, opts?: { pixelThreshold?: number; mobile?: boolean }): number;

export declare class SwVisRasterizer {
  device: GPUDevice | null;
  width: number;
  height: number;
  constructor(device: GPUDevice | null, opts?: SwVisRasterizerOptions);
  resize(width: number, height: number): void;
  packUniforms(params?: Record<string, unknown>): Uint32Array;
  encodePasses(encoder: GPUCommandEncoder, params: Record<string, unknown>): void;
  dispose(): void;
}

// ---------------------------------------------------------------------------
// Out-of-Core Cluster-LOD DAG Page Streamer
// ---------------------------------------------------------------------------

export interface DualSlabAllocatorOptions {
  slabBytes?: number;
  mobile?: boolean;
}

export declare class DualSlabAllocator {
  slabBytes: number;
  constructor(opts?: DualSlabAllocatorOptions);
  alloc(byteLen: number): { slabIdx: number; byteOffset: number; byteLen: number } | null;
  free(slabIdx: number, byteOffset: number, byteLen: number): void;
}

export interface DagPageDescriptor {
  localPageId: number;
  parentLocalPageId?: number;
  byteLength: number;
  byteOffset?: number;
  codec?: number;
  clusterCount?: number;
  errorMetric?: number;
}

export interface OutOfCoreDagStreamerOptions {
  slabBytes?: number;
  mobile?: boolean;
  uploadBudgetBytes?: number;
  maxPages?: number;
}

export declare function evaluateCrackFreeDagCutCpu(opts: {
  clusters: ReadonlyArray<Record<string, unknown>>;
  residentPages: Set<number> | ReadonlyArray<number>;
  threshPx: number;
}): Record<string, unknown>;

export declare class OutOfCoreDagStreamer {
  device: GPUDevice | null;
  allocator: DualSlabAllocator;
  pageTableU32: Uint32Array;
  constructor(device?: GPUDevice | null, opts?: OutOfCoreDagStreamerOptions);
  beginFrame(): void;
  registerAsset(assetId: number, pageDescriptors: readonly DagPageDescriptor[]): number[];
  getPageRecord(assetId: number, localPageId: number): Record<string, unknown> | null;
  isPageResident(assetId: number, localPageId: number): boolean;
  evictLru(bytesNeeded?: number): number;
  commitLoadedPage(assetId: number, localPageId: number, payload: Uint8Array | ArrayBuffer, subOffsets?: Record<string, number>): Record<string, unknown> | null;
  processFeedback(reqKeysU32: Uint32Array, reqPrioU32: Uint32Array, touchBitsU32?: Uint32Array | null, maxRequests?: number): Array<Record<string, unknown>>;
  uploadDirtyPageTable(): number;
  encodeResetFeedback(encoder: GPUCommandEncoder): void;
  dispose(): void;
}
