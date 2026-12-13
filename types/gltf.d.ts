/**
 * @module @gelatin/engine/gltf
 * Zero-dependency, browser- and Node-safe glTF 2.0 / GLB binary importer & exporter.
 * Supports PBR + KHR extensions (transmission, IOR, clearcoat, volume, emissive strength),
 * `KHR_mesh_quantization`, `EXT_meshopt_compression`, `KHR_texture_basisu` (native KTX2),
 * optional `KHR_draco_mesh_compression` hook, embedded textures, `EXT_mesh_gpu_instancing`,
 * skins, morph targets, and animation clips.
 */

import type { MeshData, NumericArray, Quat, RenderLayer, SourceTag, TransformTRS, Vec3, Vec4 } from './core.js';
import type { EnvironmentConfig, LightDesc, PbrMaterialDesc, RenderSceneInput } from './gpu.js';
import type { AnimationClip, JointDescriptor } from './anim.js';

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

export interface GltfTextureRef {
  index: number;
  texCoord: number;
  scale?: number;
  strength?: number;
  textureName?: string;
  mimeType?: string;
}

export interface GltfMaterial extends PbrMaterialDesc {
  id: string;
  name: string;
  albedo: Vec3;
  baseColor: Vec3;
  baseColorFactor: Vec4;
  opacity: number;
  metallic: number;
  metallicFactor: number;
  roughness: number;
  roughnessFactor: number;
  emissive: Vec3;
  emissiveFactor: Vec3;
  emissiveIntensity: number;
  alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  alphaCutoff: number;
  alphaCutout: number;
  transparent: boolean;
  doubleSided: boolean;
  transmission: number;
  ior: number;
  clearcoat: number;
  clearcoatRoughness: number;
  layer: RenderLayer;
  baseColorTexture: GltfTextureRef | null;
  metallicRoughnessTexture: GltfTextureRef | null;
  normalTexture: GltfTextureRef | null;
  occlusionTexture: GltfTextureRef | null;
  emissiveTexture: GltfTextureRef | null;
}

export interface GltfPrimitiveEntry {
  primitiveIndex: number;
  materialIndex: number;
  mesh: MeshData;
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

export interface GltfJointDescriptor extends JointDescriptor {
  nodeIndex: number;
  inverseBindMatrix: Float32Array;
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
  jointMatrices: Float32Array;
  initialJointMatrices: Float32Array;
  rootMatrix: Float32Array | null;
  invMeshMatrix: Float32Array | null;
}

export interface GltfSceneObject {
  id: string;
  name: string;
  pickId: number;
  mesh: MeshData;
  material: GltfMaterial | PbrMaterialDesc;
  materialIndex: number;
  transform: TransformTRS;
  matrix: Float32Array;
  layer: RenderLayer;
  castShadow: boolean;
  receiveShadow: boolean;
  visible: boolean;
  sourceTag: SourceTag;
  nodeIndex?: number;
  meshIndex?: number;
  primitiveIndex?: number;
  skinIndex?: number;
  skin?: GltfSkin;
}

export interface GltfScatterLayer {
  id: string;
  pickId: number;
  mesh: MeshData;
  materialIndex: number;
  material: GltfMaterial | PbrMaterialDesc;
  compact32: ArrayBuffer;
  records: ArrayBuffer;
  buffer: ArrayBuffer;
  count: number;
  boundsRadius: number;
  maxDistance: number;
  castShadow: boolean;
  alphaCutout: number;
  instanceTransforms?: Float32Array;
  nodeIndex?: number;
}

export interface GltfScene extends RenderSceneInput {
  environment: EnvironmentConfig;
  objects: GltfSceneObject[];
  materials: GltfMaterial[];
  skins: GltfSkin[];
  animations: AnimationClip[];
  textures: GltfTexture[];
  images: GltfImage[];
  nodes: GltfNode[];
  scatterLayers: GltfScatterLayer[];
  lights: LightDesc[];
  addMaterial(matDesc: PbrMaterialDesc): number;
  add(id: string, mesh: MeshData, material: PbrMaterialDesc | number, opts?: Record<string, unknown>): GltfSceneObject;
  addScatter(id: string, mesh: MeshData, material: PbrMaterialDesc | number, compact32Buffer: ArrayBuffer, count: number, opts?: Record<string, unknown>): GltfScatterLayer;
  addLight(light: LightDesc): number;
}

export interface GltfAsset {
  scene: GltfScene;
  objects: GltfSceneObject[];
  meshes: GltfMeshEntry[];
  materials: GltfMaterial[];
  textures: GltfTexture[];
  images: GltfImage[];
  nodes: GltfNode[];
  skins: GltfSkin[];
  animations: AnimationClip[];
  scatterLayers: GltfScatterLayer[];
  lights: LightDesc[];
  cameras: GltfCamera[];
  warnings: string[];
  asset: Record<string, unknown>;
  extensionsUsed: string[];
  extensionsRequired: string[];
  json: Record<string, unknown>;
}

export interface GltfLoadOptions {
  buffers?: Array<ArrayBuffer | ArrayBufferView>;
  baseUrl?: string | URL | null;
  computeDerivatives?: boolean;
  environment?: EnvironmentConfig;
  ktx2Transcoder?: Ktx2TranscoderFn;
  dracoDecoder?: DracoDecoderFn;
  ignoreUnsupportedExtensions?: boolean;
}

export interface GltfExportOptions {
  generator?: string;
  copyright?: string;
  includeLights?: boolean;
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
