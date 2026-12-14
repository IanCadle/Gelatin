// @gelatin/engine/gpu/shaders — Compatibility barrel re-exporting core + code-split shader chunks
export * from './shaders-core.mjs';
export { DEPTH_RESOLVE_WGSL, COMPOSITE_AGX_WGSL, SS_CONTACT_SHADOW_WGSL, SSAO_GEN_WGSL, SSAO_BLUR_WGSL, BLOOM_WGSL, SSR_WGSL, TAA_WGSL } from './post-shaders.mjs';
export { WATER_WGSL, GLASS_WGSL, GLASS_SKINNED_WGSL, WBOIT_ACCUM_WGSL, WBOIT_RESOLVE_WGSL } from './trans-shaders.mjs';
export {
  SHADOW_SKINNED_WGSL, SHADOW_SCATTER_WGSL, SHADOW_SCATTER_RANGE_WGSL,
  PBR_MESH_SKINNED_WGSL, PBR_SCATTER_WGSL, buildCustomFieldPbrWgsl,
  CLUSTER_LIGHTS_WGSL, ZBIN_TILE_LIGHTS_WGSL, CULL_COMPUTE_WGSL, PICK_HDR, PICK_TAIL, PICK_MESH_WGSL, PICK_SKINNED_WGSL, PICK_SCATTER_WGSL,
} from './extra-shaders.mjs';
