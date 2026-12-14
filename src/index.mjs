// @gelatin/engine v4.0: what most pages need, from one import. The other modules have an entry of their own, see package.json.
import {
  computeNormals, computeSurfaceDerivatives, computePrincipalCurvature, raw, mergeMeshes, transformMesh, validate,
  MeshBuilder, bevelBox, sphere, cylinder, torus, plane, panel, grid, lathe, extrude2D, loftSpline, tubeSpline, sweep,
  samplePathFrames, polygonArea, pointInPolygon, offsetPolygon, clipPolygonByLine, convexHull3D, voronoiFracture,
  involuteGear, sdfMesh, sdfFromOps, terrainMesh, text3D,
} from './geom/shapes.mjs';
export * from './core/public.mjs';
export * from './field/public.mjs';
export * from './geom/shapes.mjs';
export const geom = /* @__PURE__ */ Object.freeze({
  computeNormals, computeSurfaceDerivatives, computePrincipalCurvature, raw, mergeMeshes, transformMesh, validate,
  MeshBuilder, bevelBox, sphere, cylinder, torus, plane, panel, grid, lathe, extrude2D, loftSpline, tubeSpline, sweep,
  samplePathFrames, polygonArea, pointInPolygon, offsetPolygon, clipPolygonByLine, convexHull3D, voronoiFracture,
  involuteGear, sdfMesh, sdfFromOps, terrainMesh, text3D,
});
export * from './constraints/public.mjs';
export * from './ir/public.mjs';
export * from './viewer/index.mjs';
export { renderSoftware, analyzeCoverage } from './viewer/software.mjs';
export {
  loadAllWasm, loadTerrainWasm, loadSolidWasm, loadSpatialWasm, isWasmLoaded, setWasmBaseUrl, erodeHeightfieldWasm, poissonScatterWasm,
} from './wasm/public.mjs';
export { sampleOceanHeight, sampleOceanState } from './gpu/ocean.mjs';
