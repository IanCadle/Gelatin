/**
 * @module @gelatin/engine/gltf
 * Zero-dependency, browser- and Node-safe glTF 2.0 / GLB binary importer & exporter.
 * Supports PBR + KHR extensions (transmission, IOR, clearcoat, volume, emissive strength),
 * `KHR_mesh_quantization`, `EXT_meshopt_compression`, `KHR_texture_basisu` (native KTX2),
 * optional `KHR_draco_mesh_compression` hook, embedded textures, `EXT_mesh_gpu_instancing`,
 * skins, morph targets, and animation clips.
 */

import type {
  EnvironmentInput, GelatinScene, MaterialInput, MeshData, NumericArray, PresetName, Quat, SceneObjectEntry, Vec2, Vec3,
} from './core.js';
import type { LightDesc, RenderSceneInput } from './gpu.js';
import type { AnimationClip, JointInput } from './anim.js';

export declare const GLB_MAGIC: 0x46546c67;
export declare const GLB_VERSION: 2;
export declare const GLB_CHUNK_JSON: 0x4e4f534a;
export declare const GLB_CHUNK_BIN: 0x004e4942;

export declare const COMPONENT_TYPES: Readonly<{
  BYTE: 5120;
  UNSIGNED_BYTE: 5121;
  SHORT: 5122;
  UNSIGNED_SHORT: 5123;
  UNSIGNED_INT: 5125;
  FLOAT: 5126;
}>;

export declare const COMPONENT_BYTE_SIZES: Readonly<Record<number, number>>;
export declare const TYPE_COMPONENTS: Readonly<{
  SCALAR: 1;
  VEC2: 2;
  VEC3: 3;
  VEC4: 4;
  MAT2: 4;
  MAT3: 9;
  MAT4: 16;
}>;

export declare const PRIMITIVE_MODES: Readonly<{
  POINTS: 0;
  LINES: 1;
  LINE_LOOP: 2;
  LINE_STRIP: 3;
  TRIANGLES: 4;
  TRIANGLE_STRIP: 5;
  TRIANGLE_FAN: 6;
}>;

export declare const SUPPORTED_EXTENSIONS: readonly string[];

export declare const KTX2_MAGIC: Uint8Array;
export declare const KTX2_SUPERCOMPRESSION: Readonly<{
  NONE: 0;
  BASIS_LZ: 1;
  ZSTANDARD: 2;
  ZLIB: 3;
}>;
export declare const KTX2_DF_MODEL: Readonly<{
  RGBSDA: 1;
  ETC1S: 163;
  UASTC: 166;
}>;
export declare const KTX2_DF_TRANSFER: Readonly<{
  UNSPECIFIED: 0;
  LINEAR: 1;
  SRGB: 2;
}>;
export declare const KTX2_VK_FORMATS: Readonly<{
  UNDEFINED: 0;
  R8_UNORM: 9;
  R8G8_UNORM: 16;
  R8G8B8_UNORM: 23;
  R8G8B8_SRGB: 29;
  R8G8B8A8_UNORM: 37;
  R8G8B8A8_SRGB: 43;
  B8G8R8A8_UNORM: 44;
  B8G8R8A8_SRGB: 50;
  R16G16B16A16_SFLOAT: 97;
  BC1_RGB_UNORM_BLOCK: 131;
  BC1_RGB_SRGB_BLOCK: 132;
  BC1_RGBA_UNORM_BLOCK: 133;
  BC1_RGBA_SRGB_BLOCK: 134;
  BC3_UNORM_BLOCK: 137;
  BC3_SRGB_BLOCK: 138;
  BC7_UNORM_BLOCK: 145;
  BC7_SRGB_BLOCK: 146;
  ETC2_R8G8B8_UNORM_BLOCK: 147;
  ETC2_R8G8B8_SRGB_BLOCK: 148;
  ETC2_R8G8B8A1_UNORM_BLOCK: 149;
  ETC2_R8G8B8A1_SRGB_BLOCK: 150;
  ETC2_R8G8B8A8_UNORM_BLOCK: 151;
  ETC2_R8G8B8A8_SRGB_BLOCK: 152;
  ASTC_4x4_UNORM_BLOCK: 157;
  ASTC_4x4_SRGB_BLOCK: 158;
}>;

export type MeshoptFilter = 'NONE' | 'OCTAHEDRAL' | 'QUATERNION' | 'EXPONENTIAL';

export interface Ktx2MipLevel {
  level: number;
  width: number;
  height: number;
  byteOffset: number;
  byteLength: number;
  uncompressedByteLength: number;
  data: Uint8Array;
}

export interface Ktx2DfdSample {
  bitOffset: number;
  bitLength: number;
  channelType: number;
  sampleLower: number;
  sampleUpper: number;
}

export interface Ktx2Dfd {
  totalSize: number;
  vendorId: number;
  descriptorType: number;
  versionNumber: number;
  descriptorBlockSize: number;
  colorModel: number;
  colorPrimaries: number;
  transferFunction: number;
  flags: number;
  alphaPremultiplied: boolean;
  texelBlockDimension: [number, number, number, number];
  bytesPlane: number[];
  samples: Ktx2DfdSample[];
}

export interface Ktx2ParseResult {
  width: number;
  height: number;
  pixelWidth: number;
  pixelHeight: number;
  pixelDepth: number;
  layerCount: number;
  faceCount: number;
  levelCount: number;
  typeSize: number;
  vkFormat: number;
  gpuFormat: string | null;
  srgb: boolean;
  compressed: boolean;
  supercompressionScheme: number;
  dfdByteOffset: number;
  dfdByteLength: number;
  kvdByteOffset: number;
  kvdByteLength: number;
  sgdByteOffset: number;
  sgdByteLength: number;
  dfd: Ktx2Dfd | null;
  kvd: Record<string, string | Uint8Array>;
  mipLevels: Ktx2MipLevel[];
  rgba: Uint8Array | null;
  basisFormat: 'etc1s' | 'uastc' | null;
  needsTranscoder: boolean;
  /** The KTX2 file itself. */
  bytes: Uint8Array;
}

export interface Ktx2TranscodeResult {
  width?: number;
  height?: number;
  rgba?: Uint8Array | ArrayBufferView | ArrayBuffer;
  gpuFormat?: string | null;
  compressed?: boolean;
  srgb?: boolean;
  mipLevels?: Ktx2MipLevel[];
}

export type Ktx2TranscoderFn = (
  parsed: Ktx2ParseResult,
  rawBytes: Uint8Array,
) => Ktx2TranscodeResult | Promise<Ktx2TranscodeResult>;

export interface Ktx2ParseOptions {
  ktx2Transcoder?: Ktx2TranscoderFn;
}

export interface Ktx2EncodeOptions {
  srgb?: boolean;
  premultipliedAlpha?: boolean;
}

export interface DracoDecodedPrimitive {
  positions?: NumericArray;
  normals?: NumericArray;
  uvs?: NumericArray;
  uvs1?: NumericArray;
  tangents?: NumericArray;
  joints?: NumericArray;
  weights?: NumericArray;
  colors?: NumericArray;
  indices?: NumericArray;
  attributes?: Record<string, NumericArray>;
}

export type DracoDecoderFn = (
  dracoBytes: Uint8Array,
  ext: Record<string, unknown>,
  primitive: Record<string, unknown>,
  json: Record<string, unknown>,
) => DracoDecodedPrimitive | Promise<DracoDecodedPrimitive>;

export interface GltfImage {
  index: number;
  name: string;
  mimeType: string;
  bytes: Uint8Array | null;
  uri: string | null;
  width?: number;
  height?: number;
  rgba?: Uint8Array;
  srgb?: boolean;
  ktx2?: Ktx2ParseResult;
}

export interface GltfTexture {
  index: number;
  name: string;
  mimeType: string;
  bytes: Uint8Array | null;
  uri: string | null;
  imageIndex: number | null;
  sampler: Record<string, unknown> | null;
  width?: number;
  height?: number;
  rgba?: Uint8Array;
  srgb?: boolean;
  ktx2?: Ktx2ParseResult;
}

/** A material's use of a texture of the file. */
export interface GltfTextureRef {
  /** Position in `asset.textures`. */
  index: number;
  /** UV set the texture is meant for: 0 is `mesh.uvs`, 1 is `mesh.uvs1`. */
  texCoord: number;
  scale?: number;
  strength?: number;
  textureName?: string;
  mimeType?: string;
  /**
   * Set only when the file places this texture differently from the material's first one. It is not drawn (a material has one
   * transform, `uvOffset`, `uvScale` and `uvRotation`), and is kept for export.
   */
  uvTransform?: { offset: Vec2; scale: Vec2; rotation: number };
}

/**
 * An imported material: plain settings that `normalizeMaterial` and `updateMaterial` accept.
 * `extensions` keeps, in glTF form, what nothing draws: unknown extensions, and the extra textures of known ones.
 */
export interface GltfMaterial extends MaterialInput {
  id: string;
  name: string;
  /** Linear RGB. */
  color: Vec3;
  opacity: number;
  metallic: number;
  roughness: number;
  emissive: Vec3;
  emissiveIntensity: number;
  alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  /** 0 unless `alphaMode` is 'MASK'. */
  alphaCutoff: number;
  doubleSided: boolean;
  transmission: number;
  ior: number;
  clearcoat: number;
  clearcoatRoughness: number;
  baseColorTexture?: GltfTextureRef;
  metallicRoughnessTexture?: GltfTextureRef;
  normalTexture?: GltfTextureRef;
  occlusionTexture?: GltfTextureRef;
  emissiveTexture?: GltfTextureRef;
  transmissionTexture?: GltfTextureRef;
}

export interface GltfMorphTarget {
  positionDeltas: Float32Array | null;
  normalDeltas: Float32Array | null;
  tangentDeltas?: Float32Array | null;
}

/** An imported mesh primitive. */
export interface GltfMeshData extends MeshData {
  name: string;
  /** Second UV set, when the file has one. */
  uvs1?: Float32Array;
  tangents?: Float32Array;
  /** Vertex colours, 3 or 4 numbers per vertex. */
  colors?: Float32Array;
  targets?: GltfMorphTarget[];
  /** Rest weight of each morph target. */
  morphWeights?: Float32Array;
  /** Set for points and lines; absent for triangles. */
  topology?: string;
  primitiveMode?: number;
}

export interface GltfPrimitiveEntry {
  primitiveIndex: number;
  materialIndex: number;
  mesh: GltfMeshData;
}

export interface GltfMeshEntry {
  index: number;
  name: string;
  weights: Float32Array | null;
  primitives: GltfPrimitiveEntry[];
}

export interface GltfCamera {
  index: number;
  name: string;
  type: 'perspective' | 'orthographic' | (string & {});
  perspective: Record<string, unknown> | null;
  orthographic: Record<string, unknown> | null;
}

export interface GltfJointDescriptor extends JointInput {
  index: number;
  name: string;
  /** Position in the skin's `joints`, or -1. */
  parent: number;
  pos: Vec3;
  rot: Quat;
  scale: Vec3;
  nodeIndex: number;
  inverseBindMatrix: Float32Array;
  /** World matrix of a parent node that is not a joint itself. */
  parentWorldMatrix?: Float32Array;
}

export interface GltfNode {
  index: number;
  name: string;
  parent: number;
  children: number[];
  translation: Vec3;
  rotation: Quat;
  scale: Vec3;
  localMatrix: Float32Array;
  /** Where the node is now: the rest pose on load, then what `mixer.update()` last computed. */
  worldMatrix: Float32Array;
  hasMatrix: boolean;
  meshIndex: number | null;
  skinIndex: number | null;
  camera: number | null;
  weights: Float32Array | null;
  extensions: Record<string, unknown> | null;
  extras: unknown;
}

export interface GltfSkin {
  index: number;
  name: string;
  skeletonRoot: number | null;
  jointNodeIndices: number[];
  joints: GltfJointDescriptor[];
  jointNames: string[];
  jointCount: number;
  inverseBindMatrices: Float32Array;
  /** Skinning matrices of the pose, ready for `viewer.updateSkinMatrices(skin.index, skin.jointMatrices)`. */
  jointMatrices: Float32Array;
  /** Undoes the placement of the objects that use the skin, or null when they are at the origin. */
  invMeshMatrix: Float32Array | null;
}

export interface GltfSceneObject extends SceneObjectEntry {
  mesh: GltfMeshData;
  /** Placement relative to its node, for an object that is one of several instances of a node. */
  instanceMatrix?: Float32Array;
}

/** A scene from `createScene`, plus the rest of the file. */
export interface GltfScene extends GelatinScene {
  objects: GltfSceneObject[];
  materials: GltfMaterial[];
  skins: GltfSkin[];
  animations: AnimationClip[];
  textures: GltfTexture[];
  images: GltfImage[];
  nodes: GltfNode[];
}

export interface GltfAsset {
  /** Pass this to `createViewer`, and the whole asset to `createAnimationMixer`. */
  scene: GltfScene;
  objects: GltfSceneObject[];
  meshes: GltfMeshEntry[];
  materials: GltfMaterial[];
  textures: GltfTexture[];
  images: GltfImage[];
  nodes: GltfNode[];
  skins: GltfSkin[];
  /** Clip names are unique: a repeated name gets the clip's number added. */
  animations: AnimationClip[];
  scatterLayers: GltfScene['scatterLayers'];
  lights: LightDesc[];
  cameras: GltfCamera[];
  /** Everything in the file that is not drawn as it was made, in words. Also printed to the console. */
  warnings: string[];
  asset: Record<string, unknown>;
  extensionsUsed: string[];
  extensionsRequired: string[];
  json: Record<string, unknown>;
}

export interface GltfLoadOptions {
  buffers?: Array<ArrayBuffer | ArrayBufferView>;
  baseUrl?: string | URL | null;
  /** Work out curvature and cavity data, for adding `edgeWear` or `cavityDarken` to imported materials. Slow on large meshes. */
  computeDerivatives?: boolean;
  /** Surroundings of the scene. Left out, the viewer picks them. */
  environment?: EnvironmentInput | PresetName;
  ktx2Transcoder?: Ktx2TranscoderFn;
  dracoDecoder?: DracoDecoderFn;
  ignoreUnsupportedExtensions?: boolean;
  /** Most memory the decoded model may take. Default: 64 MiB plus 256 times the size of the file's data. */
  maxDecodedBytes?: number;
}

export interface GltfExportOptions {
  generator?: string;
  copyright?: string;
  sceneName?: string;
  /** Also export objects with `visible: false`. */
  includeHidden?: boolean;
}

export type GlbBinaryInput = ArrayBuffer | ArrayBufferView;
export type GlbLoadInput = GlbBinaryInput | string | URL | Blob | Response;

/** Synchronously parse a glTF 2.0 JSON document + binary buffers into a ready-to-render `GltfAsset`. */
export declare function parseGLTF(
  json: Record<string, unknown>,
  binBuffers?: Array<ArrayBuffer | ArrayBufferView> | ArrayBuffer | ArrayBufferView,
  opts?: GltfLoadOptions,
): GltfAsset;

/** Asynchronously parse a glTF 2.0 JSON document + binary buffers (supports async KTX2 Zlib/transcoder & Draco decoder). */
export declare function loadGLTF(
  json: Record<string, unknown>,
  binBuffers?: Array<ArrayBuffer | ArrayBufferView> | ArrayBuffer | ArrayBufferView,
  opts?: GltfLoadOptions,
): Promise<GltfAsset>;

/** Synchronously parse a GLB 2.0 binary buffer into a `GltfAsset`. */
export declare function parseGLB(input: GlbBinaryInput, opts?: GltfLoadOptions): GltfAsset;

/** Load a GLB 2.0 binary asset from an `ArrayBuffer`/`Uint8Array` (sync when possible, Promise for async KTX2/Draco) or path/URL/`Blob`/`Response` (Promise). */
export declare function loadGLB(input: GlbBinaryInput, opts?: GltfLoadOptions): GltfAsset | Promise<GltfAsset>;
export declare function loadGLB(input: string | URL | Blob | Response | Promise<GlbLoadInput>, opts?: GltfLoadOptions): Promise<GltfAsset>;

/** Export a Gelatin 4 scene, `GltfAsset`, or bare `MeshData` to a spec-compliant GLB 2.0 `Uint8Array`. */
export declare function exportGLB(sceneOrAsset: RenderSceneInput | GltfAsset | MeshData, opts?: GltfExportOptions): Uint8Array;

/** Check whether a binary buffer starts with the 12-byte KTX2 file magic. */
export declare function isKTX2(input: unknown): boolean;

/** Synchronously parse a KTX2 container header, level index, DFD, KVD, and uncompressed mip 0 RGBA8. */
export declare function parseKTX2Sync(input: GlbBinaryInput): Ktx2ParseResult;

/** Parse a KTX2 container (uncompressed RGBA8/RGB8/RG8/R8/BGRA8/RGBA16F, Zlib inflation, GPU block metadata, and optional BasisLZ/UASTC transcoder). */
export declare function parseKTX2(input: GlbBinaryInput, opts?: Ktx2ParseOptions): Promise<Ktx2ParseResult>;

/** Encode an uncompressed RGBA8 pixel buffer into a spec-compliant KTX2 binary. */
export declare function encodeKTX2RGBA8(
  width: number,
  height: number,
  rgba: Uint8Array | Uint8ClampedArray | ArrayBuffer,
  opts?: Ktx2EncodeOptions,
): Uint8Array;

/** Decode an `EXT_meshopt_compression` `ATTRIBUTES` vertex buffer (meshoptimizer v0 & v1). */
export declare function decodeMeshoptVertexBuffer(src: GlbBinaryInput, count: number, stride: number): Uint8Array;

/** Decode an `EXT_meshopt_compression` `TRIANGLES` index buffer (meshoptimizer v0 & v1). */
export declare function decodeMeshoptIndexBuffer(src: GlbBinaryInput, count: number, indexSize: 2 | 4): Uint8Array;

/** Decode an `EXT_meshopt_compression` `INDICES` sequence buffer (meshoptimizer v0 & v1). */
export declare function decodeMeshoptIndexSequence(src: GlbBinaryInput, count: number, indexSize: 2 | 4): Uint8Array;

/** Apply an `EXT_meshopt_compression` post-decompression filter (`OCTAHEDRAL`, `QUATERNION`, `EXPONENTIAL`) in-place. */
export declare function applyMeshoptFilter(buf: Uint8Array, count: number, stride: number, filter?: MeshoptFilter | null): Uint8Array;

/** Encode raw vertex bytes into a spec-compliant meshoptimizer v0 `EXT_meshopt_compression` buffer. */
export declare function encodeMeshoptVertexBuffer(src: GlbBinaryInput, count: number, stride: number): Uint8Array;

/** Encode triangle indices into a spec-compliant meshoptimizer v0 `EXT_meshopt_compression` buffer. */
export declare function encodeMeshoptIndexBuffer(
  indices: Uint16Array | Uint32Array | Uint8Array | ArrayBuffer | number[],
  count: number,
  indexSize?: 2 | 4,
): Uint8Array;

/** Encode an index sequence into a spec-compliant meshoptimizer v0 `EXT_meshopt_compression` buffer. */
export declare function encodeMeshoptIndexSequence(
  indices: Uint16Array | Uint32Array | Uint8Array | ArrayBuffer | number[],
  count: number,
  indexSize?: 2 | 4,
): Uint8Array;
