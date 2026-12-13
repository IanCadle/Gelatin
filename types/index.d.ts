/**
 * @module @gelatin/engine
 * Gelatin 4 — AI-native programmable WebGPU/WASM 3D engine.
 * Zero runtime dependencies, zero COOP/COEP headers, tree-shakable subpath exports.
 */

export * from './core.js';

export {
  field,
  compileField,
  defineMaterial,
  compileSdfCpu,
  float,
  vec2,
  vec3 as fvec3,
  vec4 as fvec4,
  color,
  tag,
  pos,
  position,
  normal,
  uv,
  time,
  curvature,
  cavity,
  thickness,
  noise3D,
  noise,
  fbm,
  ridged,
  voronoi,
  checker,
  sdfSphere,
  sdfBox,
  sdfCylinder,
  sdfTorus,
  sdfCapsule,
  smoothUnion,
  smoothSubtract,
  smoothIntersect,
  repeat,
} from './field.js';
export type {
  Expr,
  ExprInput,
  FieldType,
  FieldBuilderContext,
  FieldBuilderFn,
  FieldPosBuilderFn,
  FieldUniformDesc,
  HoistCandidate,
  MaterialChannelsInput,
  DefineMaterialOptions,
  MaterialDesc,
  CompiledField,
  CompiledSdf,
} from './field.js';

export {
  geom,
  bevelBox,
  sphere,
  cylinder,
  torus,
  plane,
  raw,
  lathe,
  extrude2D,
  loftSpline,
  tubeSpline,
  involuteGear,
  sdfMesh,
  sdfFromOps,
  terrainMesh,
  text3D,
  computeNormals,
  computeSurfaceDerivatives,
  mergeMeshes,
  transformMesh,
} from './geom.js';
export type {
  InvoluteGearOptions,
  InvoluteGearMeshData,
  SdfMeshOptions,
  SdfShape,
  TerrainMeshOptions,
  Text3DOptions,
} from './geom.js';

export {
  constrain,
  solveConstraints,
  checkReachability,
  computeGearRatioAngle,
  computeTangentGearPose,
  getGearMeta,
  computeNodeOBB,
  testObbOverlap,
  testObbPinClearance,
} from './constraints.js';
export type {
  Constraint,
  ConstraintKind,
  ConstraintNodeInput,
  ResolvedConstraintNode,
  ConstraintPin,
  ConstraintConflict,
  SolveConstraintsResult,
  ReachabilityOptions,
  ReachabilityResult,
  OBB,
} from './constraints.js';

export {
  IR_SCHEMA,
  createIR,
  hashIR,
  evaluateIR,
  planPatch,
  applyPatch,
  undoPatch,
  extractAnchors,
  saveEntityAnchor,
  restoreEntityAnchor,
} from './ir.js';
export type {
  IRDocument,
  IRBaseEntry,
  IRPin,
  IRPatch,
  IRPatchOp,
  IRInversePatch,
  PlanPatchResult,
  ApplyPatchResult,
  UndoPatchResult,
  AnchorFrame,
  SavedEntityAnchor,
  RestoredEntityAnchor,
} from './ir.js';

export {
  mountViewer,
  defineGelatinElement,
  renderSoftware,
  analyzeCoverage,
  encodePNG,
  OrbitCameraController,
  WebGl2FallbackRenderer,
} from './viewer.js';
export type {
  ViewerBackend,
  ViewerQuality,
  MountViewerOptions,
  ViewerHandle,
  GelatinViewerElement,
  CameraState,
  CameraPose,
  PickHit,
  AdvanceOptions,
  AdvanceResult,
  ProjectOptions,
  ProjectResult,
  InspectOptions,
  InspectResult,
  NormalizedEnvironment,
  SoftwareRenderResult,
  CoverageReport,
} from './viewer.js';

export {
  loadTerrainWasm,
  loadSolidWasm,
  loadSpatialWasm,
  loadAllWasm,
  erodeHeightfieldWasm,
  buildSdfMeshWasm,
  poissonScatterWasm,
  setWasmBaseUrl,
  isWasmLoaded,
} from './wasm.js';

export {
  sampleOceanHeight,
  sampleOceanState,
  AOV_MODES,
  ENVIRONMENT_PRESETS,
} from './gpu.js';
export type {
  AOVModeName,
  EnvironmentPresetName,
  EnvironmentPreset,
  EnvironmentConfig,
  GpuLoadError,
  LightDesc,
  PbrMaterialDesc,
  OceanState,
  RenderSceneInput,
} from './gpu.js';
