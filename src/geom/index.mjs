// @gelatin/engine/geom — Unified procedural & mathematical geometry library for Gelatin 4.

export {
  computeNormals,
  computeSurfaceDerivatives,
  computeTriplanarUVs,
  buildMeshData,
  mergeMeshes,
  transformMesh,
} from './derivatives.mjs';

export {
  raw,
  bevelBox,
  sphere,
  cylinder,
  torus,
  plane,
} from './primitives.mjs';

export {
  lathe,
  extrude2D,
  triangulatePolygon2D,
  loftSpline,
  tubeSpline,
  involuteGear,
} from './parametric.mjs';

export {
  sdfMesh,
} from './sdf-mesh.mjs';

export {
  tree3D,
  grassClump,
  terrainMesh,
} from './foliage.mjs';

export {
  text3D,
} from './text3d.mjs';

import {
  computeNormals,
  computeSurfaceDerivatives,
  computeTriplanarUVs,
  buildMeshData,
  mergeMeshes,
  transformMesh,
} from './derivatives.mjs';
import { raw, bevelBox, sphere, cylinder, torus, plane } from './primitives.mjs';
import { lathe, extrude2D, triangulatePolygon2D, loftSpline, tubeSpline, involuteGear } from './parametric.mjs';
import { sdfMesh } from './sdf-mesh.mjs';
import { tree3D, grassClump, terrainMesh } from './foliage.mjs';
import { text3D } from './text3d.mjs';

export const geom = {
  // Derivatives & utilities
  computeNormals,
  computeSurfaceDerivatives,
  computeTriplanarUVs,
  buildMeshData,
  mergeMeshes,
  transformMesh,
  // Primitives & raw escape hatch
  raw,
  bevelBox,
  sphere,
  cylinder,
  torus,
  plane,
  // Parametric & horological geometry
  lathe,
  extrude2D,
  triangulatePolygon2D,
  loftSpline,
  tubeSpline,
  involuteGear,
  // Implicit SDF Surface Nets
  sdfMesh,
  // Botanical & terrain geometry
  tree3D,
  grassClump,
  terrainMesh,
  // 3D geometric typography
  text3D,
};
