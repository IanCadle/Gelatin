// @gelatin/engine v4.0: what most pages need, from one import. The other modules have an entry of their own, see package.json.
import {
  computeNormals, computeSurfaceDerivatives, computePrincipalCurvature, raw, mergeMeshes, transformMesh, validate,
  MeshBuilder, bevelBox, sphere, cylinder, torus, plane, panel, grid, lathe, extrude2D, extrude, loftSpline, tubeSpline, sweep,
  samplePathFrames, polygonArea, pointInPolygon, offsetPolygon, clipPolygonByLine, triangulateContours, convexHull3D, voronoiFracture,
  involuteGear, sdfMesh, sdfFromOps, terrainMesh, text3D, oceanClipmapGrid,
  createSpline, catmullRomSpline, cubicBezierSpline, nurbsSpline, tubeFromCurve,
} from './geom/shapes.mjs';
export * from './core/public.mjs';
export { defineMaterial, compileSdfCpu, compileVertexField, MAX_LOOP_ITERATIONS, sceneAO, contactProximity, rainShelter } from './field/public.mjs';
export * from './geom/shapes.mjs';
export const geom = /* @__PURE__ */ Object.freeze({
  computeNormals, computeSurfaceDerivatives, computePrincipalCurvature, raw, mergeMeshes, transformMesh, validate,
  MeshBuilder, bevelBox, sphere, cylinder, torus, plane, panel, grid, lathe, extrude2D, extrude, loftSpline, tubeSpline, sweep,
  samplePathFrames, polygonArea, pointInPolygon, offsetPolygon, clipPolygonByLine, triangulateContours, convexHull3D, voronoiFracture,
  involuteGear, sdfMesh, sdfFromOps, terrainMesh, text3D, oceanClipmapGrid,
  createSpline, catmullRomSpline, cubicBezierSpline, nurbsSpline, tubeFromCurve,
});
export * from './constraints/public.mjs';
export * from './ir/public.mjs';
export * from './viewer/index.mjs';
export { renderSoftware, analyzeCoverage } from './viewer/software.mjs';
export {
  loadAllWasm, loadTerrainWasm, loadSolidWasm, loadSpatialWasm, isWasmLoaded, setWasmBaseUrl, erodeHeightfieldWasm, poissonScatterWasm,
} from './wasm/public.mjs';
export { sampleOceanHeight, sampleOceanState } from './gpu/ocean.mjs';
export { createProceduralStudioHDRI } from './gpu/studio-hdri.mjs';
