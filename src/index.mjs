// @gelatin/engine v4.0 — AI-native programmable WebGPU/WASM 3D engine.
// Zero runtime dependencies, zero COOP/COEP headers, tree-shakable subpath exports.

export * from './core/index.mjs';
export {
  field, compileField, defineMaterial, compileSdfCpu,
  float, vec2, vec3 as fvec3, vec4 as fvec4, color, tag,
  pos, position, normal, uv, time, curvature, cavity, thickness,
  noise3D, noise, fbm, ridged, voronoi, checker,
  sdfSphere, sdfBox, sdfCylinder, sdfTorus, sdfCapsule,
  smoothUnion, smoothSubtract, smoothIntersect, repeat,
} from './field/index.mjs';
export { geom } from './geom/index.mjs';
export {
  bevelBox, sphere, cylinder, torus, plane, raw,
  lathe, extrude2D, loftSpline, tubeSpline, involuteGear,
  sdfMesh, tree3D, grassClump, terrainMesh, text3D,
  computeNormals, computeSurfaceDerivatives, mergeMeshes, transformMesh,
} from './geom/index.mjs';
export {
  constrain, solveConstraints, checkReachability,
  computeGearRatioAngle, computeTangentGearPose, getGearMeta,
  computeNodeOBB, testObbOverlap, testObbPinClearance,
} from './constraints/index.mjs';
export {
  IR_SCHEMA, createIR, hashIR, evaluateIR,
  planPatch, applyPatch, undoPatch,
  extractAnchors, saveEntityAnchor, restoreEntityAnchor,
} from './ir/index.mjs';
export {
  mountViewer, defineGelatinElement,
  renderSoftware, analyzeCoverage, encodePNG,
  OrbitCameraController, WebGl2FallbackRenderer,
} from './viewer/index.mjs';
export {
  loadTerrainWasm, loadSolidWasm, loadSpatialWasm, loadAllWasm,
  erodeHeightfieldWasm, buildInvoluteGearWasm, buildSdfMeshWasm,
  poissonScatterWasm, checkOverlapsWasm, capsuleSweepHeightfieldWasm,
  selectExecutionBackend, setWasmBaseUrl, isWasmLoaded,
} from './wasm/index.mjs';
export { sampleOceanHeight, sampleOceanState, AOV_MODES, ENVIRONMENT_PRESETS } from './gpu/index.mjs';
export { createScene } from './core/index.mjs';
