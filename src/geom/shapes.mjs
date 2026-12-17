// The one list of public geometry functions. index.mjs exports it flat and as `geom`.

export {
  computeNormals,
  computeSurfaceDerivatives,
  computePrincipalCurvature,
  buildMeshData as raw,
  mergeMeshes,
  transformMesh,
} from './derivatives.mjs';
export { validate } from './util.mjs';
export { MeshBuilder } from './builder.mjs';
export { bevelBox, sphere, cylinder, torus, plane, panel, grid } from './primitives.mjs';
import { extrude2D } from './parametric.mjs';
export { lathe, loftSpline, tubeSpline, sweep, samplePathFrames } from './parametric.mjs';
export { extrude2D };
/** Alias for `extrude2D`. */
export const extrude = extrude2D;
export { polygonArea, pointInPolygon, offsetPolygon, clipPolygonByLine, triangulateContours } from './polygon.mjs';
export { convexHull3D, voronoiFracture } from './hull.mjs';
export { involuteGear } from './gear.mjs';
export { sdfMesh } from './sdf-mesh.mjs';
export { sdfFromOps } from './sdf-ops.mjs';
export { terrainMesh } from './terrain.mjs';
export { oceanClipmapGrid } from './ocean-grid.mjs';
export { text3D } from './text3d.mjs';
export { createSpline, catmullRomSpline, cubicBezierSpline, nurbsSpline, tubeFromCurve } from './curves.mjs';
