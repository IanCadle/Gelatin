// @gelatin/engine/bake — Cold-boot `.g4pack` compiled scene snapshot pipeline.
// Pre-solves transforms, deduplicates geometry, builds CLOD meshlet DAGs & 8-wide CWBVH BLAS,
// packs textures/probes/scatter/animations into 16-byte aligned zero-copy binary slabs.

export {
  G4PACK_MAGIC,
  G4PACK_VERSION,
  G4PACK_HEADER_BYTES,
  G4PACK_TOC_ENTRY_BYTES,
  G4PACK_ALIGN,
  G4PACK_FLAGS,
  G4PACK_SECTION,
  G4PACK_SECTION_NAME,
  G4PACK_COMPRESSION,
  G4PACK_LIMITS,
  crc32Bytes,
  computeContentHash128,
  hashBytesToHex,
  encodeG4Pack,
  inspectG4Pack,
  decodeG4Pack,
} from './format.mjs';

export { bakeSceneSnapshot } from './bake.mjs';
export { inspectSceneSnapshot, loadSceneSnapshot } from './load.mjs';
export {
  IMPOSTOR_MAGIC,
  IMPOSTOR_PACK_CELL_WGSL,
  IMPOSTOR_BILLBOARD_WGSL,
  octahedralDirToUv,
  octahedralUvToDir,
  octEncodeNormal,
  octDecodeNormal,
  computeOctahedralBlendWeights,
  createImpostorQuadMesh,
  createImpostorMaterial,
  sampleOctahedralImpostorCpu,
  deserializeOctahedralImpostor,
  bakeOctahedralImpostor,
} from './impostor.mjs';
export {
  BAKED_LIGHTING_MAGIC,
  BAKED_LIGHTING_FORMAT_VERSION,
  packRgb9e5,
  unpackRgb9e5,
  packSkyVis16,
  unpackSkyVis16,
  encodeBakedLightingSection,
  decodeBakedLightingSection,
  applyBakedLightingSync as applyBakedLighting,
  applySurfaceMasksSync as applySurfaceMasks,
  setBakedSunLayerSync as setBakedSunLayer,
} from './baked-light-codec.mjs';

/** Lazy-loaded multi-bounce vertex radiosity baker (0 KB cold-boot impact). */
export async function bakeLighting(scene, opts = {}) {
  const mod = await import('./lighting.mjs');
  return mod.bakeLighting(scene, opts);
}

/** Lazy-loaded static surface masks baker (`sceneAO`, `contactProximity`, `rainShelter`; 0 KB cold-boot impact). */
export async function bakeSurfaceMasks(scene, opts = {}) {
  const mod = await import('./lighting.mjs');
  return mod.bakeSurfaceMasks(scene, opts);
}
