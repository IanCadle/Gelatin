// @gelatin/engine/gpu — Gelatin 4 WebGPU Cinema Render Graph Public API
// Zero external assets, zero optional WebGPU features, zero COOP/COEP headers.

export {
  WebGpuCinemaRenderer,
  ENVIRONMENT_PRESETS,
  packMaterialGpu,
  parseColorLinear,
  extractReversedZFrustumPlanes,
} from './renderer.mjs';

export {
  bakeProceduralMaterialArrays,
  resolveTextureLayer,
  MATERIAL_TEXTURE_LAYERS,
  PBR_TEX_SIZE,
  PBR_TEX_MIPS,
  PBR_BASE_LAYER_COUNT,
  BAKE_BUILTIN_WGSL,
  BAKE_NORMAL_WGSL,
  MIP_DOWNSAMPLE_WGSL,
} from './pbr-baker.mjs';

export {
  sampleOceanHeight,
  sampleOceanState,
  OCEAN_WAVES,
  MATERIAL_GPU_BYTES,
  FRAME_UNIFORM_BYTES,
  CULL_UNIFORM_BYTES,
  BLOOM_UNIFORM_BYTES,
  AOV_MODES,
  ENV_MODES,
  COMMON_WGSL,
  SHADOW_WGSL,
  SHADOW_SCATTER_WGSL,
  SKY_WGSL,
  PBR_MESH_WGSL,
  PBR_SCATTER_WGSL,
  WATER_WGSL,
  GLASS_WGSL,
  CULL_COMPUTE_WGSL,
  BLOOM_WGSL,
  COMPOSITE_AGX_WGSL,
  PICK_MESH_WGSL,
  PICK_SCATTER_WGSL,
} from './shaders.mjs';
