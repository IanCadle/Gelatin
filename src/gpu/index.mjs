// @gelatin/engine/gpu — Gelatin 4 WebGPU Cinema Render Graph Public API
// Zero external assets, zero optional WebGPU features, zero COOP/COEP headers.

export { WebGpuCinemaRenderer } from './renderer.mjs';
export { extractReversedZFrustumPlanes } from './frustum.mjs';
export { packMaterialGpu } from './material-pack.mjs';
export { ENVIRONMENT_PRESETS } from '../core/index.mjs';

export {
  bakeProceduralMaterialArrays,
  resolveTextureLayer,
  resolveExternalTexSource,
  createExternalMaterialArrays,
  extractFieldUniforms,
  sniffImageDimensions,
  MATERIAL_TEXTURE_LAYERS,
  PBR_TEX_SIZE,
  PBR_TEX_MIPS,
  PBR_BASE_LAYER_COUNT,
  BAKE_BUILTIN_WGSL,
  BAKE_NORMAL_WGSL,
  MIP_DOWNSAMPLE_WGSL,
  EXT_PACK_WGSL,
} from './pbr-baker.mjs';

export {
  isHDR,
  parseHDR,
  encodeHDR,
  createProceduralStudioHDRI,
  float32ToFloat16Array,
  createDefaultHdriFallback,
  createHdriEnvironment,
} from './hdri.mjs';

export {
  sampleOceanHeight,
  sampleOceanState,
  OCEAN_WAVES,
  MATERIAL_GPU_BYTES,
  FRAME_UNIFORM_BYTES,
  CULL_UNIFORM_BYTES,
  BLOOM_UNIFORM_BYTES,
  SKIN_META_BYTES,
  MAX_CLUSTER_LIGHTS,
  CLUSTER_COUNT,
  CLUSTER_MAX_LIGHTS,
  AOV_MODES,
  ENV_MODES,
  COMMON_WGSL,
  PBR_GROUP0_BINDINGS_WGSL,
  PBR_SHADING_INCLUDE_WGSL,
  SHADOW_WGSL,
  SHADOW_SKINNED_WGSL,
  SHADOW_SCATTER_WGSL,
  SKY_WGSL,
  PBR_MESH_WGSL,
  PBR_MESH_SKINNED_WGSL,
  PBR_SCATTER_WGSL,
  WATER_WGSL,
  GLASS_WGSL,
  GLASS_SKINNED_WGSL,
  CLUSTER_LIGHTS_WGSL,
  CULL_COMPUTE_WGSL,
  SSR_WGSL,
  TAA_WGSL,
  BLOOM_WGSL,
  COMPOSITE_AGX_WGSL,
  PICK_MESH_WGSL,
  PICK_SKINNED_WGSL,
  PICK_SCATTER_WGSL,
  buildCustomFieldPbrWgsl,
} from './shaders.mjs';
