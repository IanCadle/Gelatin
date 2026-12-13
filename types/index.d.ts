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
  buildInvoluteGearWasm,
  buildSdfMeshWasm,
  poissonScatterWasm,
  checkOverlapsWasm,
  capsuleSweepHeightfieldWasm,
  selectExecutionBackend,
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

import type { MeshData, NumericArray, Quat, QuatInput, RenderLayer, SourceTag, Vec3, Vec3Input } from './core.js';
import type { MaterialDesc } from './field.js';
import type { EnvironmentConfig, EnvironmentPresetName, LightDesc, PbrMaterialDesc, RenderSceneInput } from './gpu.js';

export interface SceneAddOptions {
  name?: string;
  pos?: Vec3Input;
  position?: Vec3Input;
  rot?: Vec3Input;
  rotation?: Vec3Input;
  scale?: Vec3Input | number;
  quat?: QuatInput | null;
  quaternion?: QuatInput | null;
  matrix?: NumericArray;
  layer?: RenderLayer;
  pickId?: number;
  castShadow?: boolean;
  receiveShadow?: boolean;
  visible?: boolean;
  skinIndex?: number | null;
  morphWeights?: NumericArray;
  sourceTag?: SourceTag;
}

export interface SceneObjectEntry {
  id: string;
  pickId: number;
  mesh: MeshData;
  material: PbrMaterialDesc | MaterialDesc;
  materialIndex: number;
  transform: { pos: Vec3; rot: Vec3; scale: Vec3; quat: Quat | null };
  matrix: Float32Array;
  layer: RenderLayer;
  castShadow: boolean;
  receiveShadow: boolean;
  visible: boolean;
  sourceTag: SourceTag;
}

export interface SceneScatterOptions {
  pickId?: number;
  boundsRadius?: number;
  maxDistance?: number;
  castShadow?: boolean;
  alphaCutout?: number;
}

export interface SceneScatterEntry {
  id: string;
  pickId: number;
  mesh: MeshData;
  materialIndex: number;
  material: PbrMaterialDesc | MaterialDesc;
  compact32: ArrayBuffer;
  records: ArrayBuffer;
  buffer: ArrayBuffer;
  count: number;
  boundsRadius: number;
  maxDistance: number;
  castShadow: boolean;
  alphaCutout: number;
}

/** Declarative Gelatin 4 scene builder returned by `createScene()`. */
export interface GelatinScene extends RenderSceneInput {
  environment: EnvironmentConfig | EnvironmentPresetName;
  objects: SceneObjectEntry[];
  materials: Array<PbrMaterialDesc | MaterialDesc>;
  scatterLayers: SceneScatterEntry[];
  lights: LightDesc[];
  addMaterial(matDesc: PbrMaterialDesc | MaterialDesc): number;
  add(id: string, mesh: MeshData, material: PbrMaterialDesc | MaterialDesc | number, opts?: SceneAddOptions): SceneObjectEntry;
  addScatter(
    id: string,
    mesh: MeshData,
    material: PbrMaterialDesc | MaterialDesc | number,
    compact32Buffer: ArrayBuffer,
    count: number,
    opts?: SceneScatterOptions,
  ): SceneScatterEntry;
  addLight(light: LightDesc): number;
}

/** Create a zero-preset composable Gelatin 4 scene ready for `mountViewer()` or `renderSoftware()`. */
export declare function createScene(environment?: EnvironmentConfig | EnvironmentPresetName): GelatinScene;
