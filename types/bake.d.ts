/**
 * @module @gelatin/engine/bake
 * Cold-boot compiled binary scene snapshot (`.g4pack`) baker, inspector, and zero-copy hydrator.
 */

import type { GelatinScene } from './core.js';
import type { GltfAsset } from './gltf.js';
import type { RenderSceneInput } from './gpu.js';
import type { IRDocument } from './ir.js';
import type { BuildCwbvhOptions, BuildMeshletDagOptions, CwbvhResult, MeshletDagResult } from './wasm.js';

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
  id: number;
  name: string;
  compression: number;
  byteOffset: number;
  byteLength: number;
  rawByteLength: number;
  crc32: number;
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
  /** Non-fatal warnings emitted during bake (e.g. stripped procedural `fieldGraph` or `includeGeometry: false`). */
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
