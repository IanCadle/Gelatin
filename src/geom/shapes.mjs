// The one list of public geometry functions. index.mjs exports it flat and as `geom`.

export {
  computeNormals,
  computeSurfaceDerivatives,
  computeTriplanarUVs,
  buildMeshData,
  mergeMeshes,
  transformMesh,
} from './derivatives.mjs';
export { raw, bevelBox, sphere, cylinder, torus, plane } from './primitives.mjs';
export { lathe, extrude2D, triangulatePolygon2D, loftSpline, tubeSpline } from './parametric.mjs';
export { involuteGear } from './gear.mjs';
export { sdfMesh } from './sdf-mesh.mjs';
export { sdfFromOps } from './sdf-ops.mjs';
export { terrainMesh } from './terrain.mjs';
export { text3D } from './text3d.mjs';
