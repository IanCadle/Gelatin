/**
 * @module @gelatin/engine/gltf
 * Zero-dependency, browser- and Node-safe glTF 2.0 / GLB binary importer & exporter.
 * Supports PBR + KHR extensions (transmission, IOR, clearcoat, volume, emissive strength),
 * embedded textures, `EXT_mesh_gpu_instancing`, skins, morph targets, and animation clips.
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

export interface GltfTexture {
  index: number;
  name: string;
  mimeType: string;
  bytes: Uint8Array | null;
  uri: string | null;
  imageIndex: number | null;
  sampler: Record<string, unknown> | null;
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
  meshIndex: number | null;
  skinIndex: number | null;
}

export interface GltfSkin {
  index: number;
  name: string;
  skeletonRoot: number | null;
  jointNodeIndices: number[];
  joints: JointDescriptor[];
  inverseBindMatrices: Float32Array;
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
  meshes: MeshData[];
  materials: GltfMaterial[];
  textures: GltfTexture[];
  nodes: GltfNode[];
  skins: GltfSkin[];
  animations: AnimationClip[];
  scatterLayers: GltfScatterLayer[];
  asset: Record<string, unknown>;
  extensionsUsed: string[];
}

export interface GltfLoadOptions {
  buffers?: Array<ArrayBuffer | ArrayBufferView>;
  computeDerivatives?: boolean;
  environment?: EnvironmentConfig;
}

export interface GltfExportOptions {
  generator?: string;
  copyright?: string;
  includeLights?: boolean;
}

export type GlbBinaryInput = ArrayBuffer | ArrayBufferView;
export type GlbLoadInput = GlbBinaryInput | string | URL | Blob | Response;

/** Parse a glTF 2.0 JSON document + binary buffers into a ready-to-render `GltfAsset`. */
export declare function parseGLTF(
  json: Record<string, unknown>,
  binBuffers?: Array<ArrayBuffer | ArrayBufferView> | ArrayBuffer | ArrayBufferView,
  opts?: GltfLoadOptions,
): GltfAsset;

/** Synchronously parse a GLB 2.0 binary buffer into a `GltfAsset`. */
export declare function parseGLB(input: GlbBinaryInput, opts?: GltfLoadOptions): GltfAsset;

/** Load a GLB 2.0 binary asset from an `ArrayBuffer`/`Uint8Array` (sync) or path/URL/`Blob`/`Response` (Promise). */
export declare function loadGLB(input: GlbBinaryInput, opts?: GltfLoadOptions): GltfAsset;
export declare function loadGLB(input: string | URL | Blob | Response | Promise<GlbLoadInput>, opts?: GltfLoadOptions): Promise<GltfAsset>;

/** Export a Gelatin 4 scene, `GltfAsset`, or bare `MeshData` to a spec-compliant GLB 2.0 `Uint8Array`. */
export declare function exportGLB(sceneOrAsset: RenderSceneInput | GltfAsset | MeshData, opts?: GltfExportOptions): Uint8Array;
