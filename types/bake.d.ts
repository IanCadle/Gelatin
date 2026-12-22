/**
 * @module @gelatin/engine/bake
 * Cold-boot compiled binary scene snapshot (`.g4pack`) baker, inspector, and zero-copy hydrator.
 */

import type { GelatinScene, MaterialInput, MeshData, Vec2, Vec2Input, Vec3, Vec3Input } from './core.js';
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
