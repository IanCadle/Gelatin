/**
 * @module @gelatin/engine
 * Gelatin 4 — AI-native programmable WebGPU/WASM 3D engine.
 * Zero runtime dependencies, zero COOP/COEP headers, tree-shakable subpath exports.
 */

export * from './core.js';

export { compileSdfCpu, defineMaterial } from './field.js';
export type {
  Expr,
  ExprInput,
  FieldType,
  FieldBuilderContext,
  FieldBuilderFn,
  FieldPosBuilderFn,
  FieldUniformDesc,
  FieldUniformLayoutStd140,
  Std140FieldLayout,
  HoistCandidate,
  MaterialChannelsInput,
  DefineMaterialOptions,
  MaterialDesc,
  CompiledSdf,
  VoronoiMode,
  VoronoiOptions,
} from './field.js';

export {
  geom,
  bevelBox,
  sphere,
  cylinder,
  torus,
  plane,
  panel,
  grid,
  raw,
  lathe,
  extrude2D,
  extrude,
  loftSpline,
  samplePathFrames,
  tubeSpline,
  sweep,
  polygonArea,
  pointInPolygon,
  offsetPolygon,
  clipPolygonByLine,
  convexHull3D,
  voronoiFracture,
  involuteGear,
  sdfMesh,
  sdfFromOps,
  terrainMesh,
  text3D,
  oceanClipmapGrid,
  computeNormals,
  computeSurfaceDerivatives,
  computePrincipalCurvature,
  validate,
  MeshBuilder,
  mergeMeshes,
  transformMesh,
} from './geom.js';
export type {
  BevelBoxOptions,
  ConvexHull3DOptions,
  GridOptions,
  InvoluteGearOptions,
  InvoluteGearMeshData,
  OceanClipmapGridOptions,
  OffsetPolygonOptions,
  PanelOptions,
  PathFrame,
  PrincipalCurvatureResult,
  SdfMeshOptions,
  SdfShape,
  SweepOptions,
  TerrainMeshOptions,
  Text3DOptions,
  ValidateMeshResult,
  VoronoiFractureOptions,
  VoronoiShard,
} from './geom.js';

export {
  constrain,
  solveConstraints,
  checkReachability,
  computeGearRatioAngle,
  testObbOverlap,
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
  createIR,
  hashIR,
  evaluateIR,
  planPatch,
  applyPatch,
  undoPatch,
  saveEntityAnchor,
  restoreEntityAnchor,
  materializeIRToScene,
} from './ir.js';
export type {
  IRDocument,
  IRBaseEntry,
  IRGiVolume,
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
  OrbitCameraController,
} from './viewer.js';
export { renderSoftware, analyzeCoverage } from './software.js';
export type {
  WebGl2FallbackRenderer,
  ViewerBackend,
  ViewerQuality,
  MountViewerOptions,
  ViewerHandle,
  FallbackTelemetry,
  GelatinViewerElement,
  CameraState,
  CameraPose,
  FlyToEasing,
  FlyToOptions,
  FlyToResult,
  PickHit,
  AdvanceOptions,
  AdvanceResult,
  ProjectOptions,
  ProjectResult,
  InspectOptions,
  InspectResult,
  SoftwareRenderResult,
  CoverageReport,
} from './viewer.js';

export {
  loadTerrainWasm,
  loadSolidWasm,
  loadSpatialWasm,
  loadAllWasm,
  erodeHeightfieldWasm,
  poissonScatterWasm,
  setWasmBaseUrl,
  isWasmLoaded,
} from './wasm.js';

export {
  sampleOceanHeight,
  sampleOceanState,
  createProceduralStudioHDRI,
} from './gpu.js';
export type {
  AOVModeName,
  FrameGraphTargets,
  GpuLoadError,
  LightDesc,
  OceanDebugViews,
  OceanIfftOptions,
  OceanIfftSimulation,
  OceanState,
  RenderObjectInput,
  RenderSceneInput,
  ShoreBathymetryOptions,
  ShoreBathymetryResult,
  ShoreBathymetrySource,
  StudioHdriSettings,
  ToneMappingMode,
  VisBufferProvider,
} from './gpu.js';
