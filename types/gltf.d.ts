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
  hdr?: boolean;
  floatData?: Float32Array | ArrayBufferView | null;
  float32?: Float32Array | null;
  float16?: ArrayBufferView | null;
  rawFloat16?: Uint16Array | null;
  compressedData?: Uint8Array;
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
  /** Where the picture is, when `bytes` is null. */
  uri: string | null;
  width?: number;
  height?: number;
  rgba?: Uint8Array;
  srgb?: boolean;
  hdr?: boolean;
  floatData?: Float32Array | ArrayBufferView | null;
  float32?: Float32Array | null;
  float16?: ArrayBufferView | null;
  rawFloat16?: Uint16Array | null;
  gpuFormat?: string | null;
  compressed?: boolean;
  mipLevels?: Ktx2MipLevel[];
  compressedData?: Uint8Array;
  ktx2?: Ktx2ParseResult;
}

export interface GltfTexture {
  index: number;
  name: string;
  mimeType: string;
  bytes: Uint8Array | null;
  /** Where the picture is, when `bytes` is null. */
  uri: string | null;
  imageIndex: number | null;
  sampler: Record<string, unknown> | null;
  width?: number;
  height?: number;
  rgba?: Uint8Array;
  srgb?: boolean;
  hdr?: boolean;
  floatData?: Float32Array | ArrayBufferView | null;
  float32?: Float32Array | null;
  float16?: ArrayBufferView | null;
  rawFloat16?: Uint16Array | null;
  gpuFormat?: string | null;
  compressed?: boolean;
  mipLevels?: Ktx2MipLevel[];
  compressedData?: Uint8Array;
  ktx2?: Ktx2ParseResult;
}

/** A material's use of a texture of the file. */
export interface GltfTextureRef {
  /** Position in `asset.textures`. */
  index: number;
  /** UV set the texture is drawn with: 0 is `mesh.uvs`, 1 is `mesh.uvs1`. */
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
 * It also has copies, as they were in the file, of sheen, specular and iridescence. `exportGLB()` writes the settings, not the copies.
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

/** An imported mesh primitive. */
export interface GltfMeshData extends MeshData {
  name: string;
  tangents?: Float32Array;
  /** Rest weight of each morph target. */
  morphWeights?: Float32Array;
  /** Optional morph target names decoded from `mesh.extras.targetNames`. */
  morphTargetNames?: string[];
  /** Set for points and lines; absent for triangles. */
  topology?: string;
  /** False when the glTF primitive omitted `NORMAL` (preserves shared indices for `dpdx/dpdy` flat shading). */
  hasNormals?: boolean;
  /** True when the mesh should use flat face normals. */
  flatShaded?: boolean;
}

export interface GltfMaterialVariant {
  index: number;
  name: string;
}

export interface GltfVariantMapping {
  materialIndex: number;
  variants: number[];
}

export interface GltfPointerTrack {
  pointer: string;
  segments: string[];
  path: 'pointer';
  interpolation: string;
  times: Float32Array;
  values: Float32Array;
  stride: number;
}

export interface GltfAnimationClip extends AnimationClip {
  pointerTracks?: GltfPointerTrack[];
}

export interface GltfPrimitiveEntry {
  primitiveIndex: number;
  materialIndex: number;
  mesh: GltfMeshData;
  variantMappings?: GltfVariantMapping[];
  defaultMaterialIndex?: number;
}

export interface GltfMeshEntry {
  index: number;
  name: string;
  weights: Float32Array | null;
  /** Optional morph target names from `mesh.extras.targetNames`. */
  targetNames?: string[];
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
  visible: boolean;
  worldVisible: boolean;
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
  variantMappings?: GltfVariantMapping[];
  defaultMaterialIndex?: number;
  /** The variant whose material `applyMaterialVariant()` put on this object, or -1 when it gave back the default one. */
  activeVariant?: number;
}

/** A scene from `createScene`, plus the rest of the file. */
export interface GltfScene extends GelatinScene {
  objects: GltfSceneObject[];
  materials: GltfMaterial[];
  skins: GltfSkin[];
  animations: GltfAnimationClip[];
  textures: GltfTexture[];
  images: GltfImage[];
  nodes: GltfNode[];
  materialVariants?: GltfMaterialVariant[];
}

export interface GltfAsset {
  /** Pass this to `mountViewer`, and the whole asset to `createAnimationMixer`. */
  scene: GltfScene;
  objects: GltfSceneObject[];
  meshes: GltfMeshEntry[];
  materials: GltfMaterial[];
  materialVariants: GltfMaterialVariant[];
  applyMaterialVariant(variant?: number | string | null): number;
  textures: GltfTexture[];
  images: GltfImage[];
  nodes: GltfNode[];
  skins: GltfSkin[];
  /** Clip names are unique: a repeated name gets the clip's number added. */
  animations: GltfAnimationClip[];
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
  /** Allow loading external `file://` URIs in Node (default `false`; enable only for trusted local assets). */
  allowFileUris?: boolean;
  /** Maximum byte size per fetched external buffer or image resource (default 256 MiB). */
  maxExternalBytes?: number;
}

export interface GltfExportOptions {
  generator?: string;
  /** Written into the file as `asset.copyright`. */
  copyright?: string;
  sceneName?: string;
  /** Also export objects with `visible: false`. One that shares its node with something shown gets a node of its own, which clips of morph weights move too. */
  includeHidden?: boolean;
  /** Emit glTF 2.0 `accessor.sparse` for morph targets whose non-zero deltas cover < 40% of vertices (default `true`). */
  sparseMorphs?: boolean;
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

/** Export a Gelatin scene, `GltfAsset`, or bare `MeshData` to a spec-compliant GLB 2.0 `Uint8Array`. */
export declare function exportGLB(sceneOrAsset: RenderSceneInput | GltfAsset | MeshData, opts?: GltfExportOptions): Uint8Array;
