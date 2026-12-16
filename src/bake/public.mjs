// Public entrypoint for `@gelatin/engine/bake`: minimal surface aligned with `scripts/check-rules.mjs`.
export {
  bakeSceneSnapshot,
  loadSceneSnapshot,
  inspectSceneSnapshot,
  G4PACK_MAGIC,
  G4PACK_VERSION,
  G4PACK_FLAGS,
  G4PACK_SECTION,
  G4PACK_COMPRESSION,
  bakeOctahedralImpostor,
  createImpostorMaterial,
  createImpostorQuadMesh,
  deserializeOctahedralImpostor,
  octahedralDirToUv,
  octahedralUvToDir,
  computeOctahedralBlendWeights,
  sampleOctahedralImpostorCpu,
} from './index.mjs';
