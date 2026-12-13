/**
 * @module @gelatin/engine/geom
 * Procedural & mathematical 3D geometry library.
 * Every generator outputs strict CCW outward-wound `MeshData` with automatic
 * `attributes` (`[curvature, cavityAO, windFactor, thickness]`).
 */

import type { Bounds, GearMeta, MeshData, NumericArray, SourceTag, Vec2, Vec3 } from './core.js';

export type Point2D = readonly [number, number] | { x?: number; r?: number; y?: number };

export interface SurfaceDerivativesOptions {
  overwriteExisting?: boolean;
}

export interface BuildMeshDataOptions {
  positions: NumericArray;
  normals?: NumericArray | null;
  uvs?: NumericArray | null;
  attributes?: NumericArray | null;
  indices?: NumericArray | null;
  computeDerivatives?: boolean;
  sourceTag?: SourceTag;
}

export interface LatheOptions {
  capBottom?: boolean;
  capTop?: boolean;
  creaseAngleDeg?: number;
  phiStart?: number;
  phiLength?: number;
}

export interface TriangulatePolygon2DResult {
  vertices: Vec2[];
  triangles: number[];
}

export interface Extrude2DOptions {
  bevelSize?: number;
  bevelSegs?: number;
  holes?: readonly (readonly Point2D[])[];
  centerZ?: boolean;
  axis?: 'z' | 'y';
  computeDerivatives?: boolean;
}

export interface LoftSplineOptions {
  closed?: boolean;
  ringClosed?: boolean;
  capStart?: boolean;
  capEnd?: boolean;
}

export interface TubeSplineOptions {
  radialSegs?: number;
  closed?: boolean;
  radiusFn?: ((t: number, segmentIndex: number) => number) | null;
  capEnds?: boolean;
}

export interface InvoluteGearOptions {
  teeth?: number;
  module?: number;
  thickness?: number;
  boreRadius?: number;
  spokes?: number;
  rimWidth?: number | null;
  bevel?: number;
  pressureAngleDeg?: number;
  hubRadius?: number | null;
  toothSteps?: number;
  backlash?: number;
}

export interface InvoluteGearMeshData extends MeshData {
  gearMeta: GearMeta;
}

export interface SdfMeshOptions {
  bounds?: readonly [number, number, number, number, number, number] | { min: Vec3; max: Vec3 };
  resolution?: number | [number, number, number];
  iso?: number;
  aoRadius?: number | null;
  aoSteps?: number;
  projectToSurface?: boolean;
}

export type Tree3DStyle = 'coastal_pine' | 'broadleaf';

export interface Tree3DOptions {
  seed?: number;
  height?: number;
  trunkRadius?: number;
  spread?: number;
  windLean?: Vec2;
  style?: Tree3DStyle;
}

export interface Tree3DResult {
  trunkMesh: MeshData;
  canopyMesh: MeshData;
  combinedBounds: Bounds;
}

export interface GrassClumpOptions {
  seed?: number;
  blades?: number;
  height?: number;
  spread?: number;
  bend?: number;
  segments?: number;
}

export type TerrainAttributeInput =
  | NumericArray
  | ((x: number, z: number, index: number) => number)
  | null;

export interface TerrainMeshOptions {
  size?: number;
  side?: number;
  waterLevel?: number;
  uvTile?: number;
}

export type Text3DAlign = 'left' | 'center' | 'right';
export type Text3DVerticalAlign = 'baseline' | 'center' | 'middle' | 'top';

export interface Text3DOptions {
  /** Cap height in metres (default `1.0`). */
  size?: number;
  /** Extrusion thickness along Z in metres (default `0.18`). */
  depth?: number;
  /** Edge chamfer size in metres (default `0.02`). */
  bevel?: number;
  /** Alias for `bevel`. */
  bevelSize?: number;
  /** Quarter-circle bevel subdivisions (default `2`). */
  bevelSegs?: number;
  /** Horizontal line alignment (default `'center'`). */
  align?: Text3DAlign;
  /** Vertical block anchor (default `'baseline'`). */
  verticalAlign?: Text3DVerticalAlign;
  /** Extra tracking in em units (fraction of `size`). */
  letterSpacing?: number;
  /** Vertical line pitch multiplier (default `1.32`). */
  lineHeight?: number;
  /** Scale factor applied to lowercase `a-z` (default `0.78`, `1.0` = full uppercase). */
  smallCapsScale?: number;
  /** Center extrusion on `[-depth/2, +depth/2]` (default `true`). */
  centerZ?: boolean;
}

export declare function computeNormals(positions: NumericArray, indices: NumericArray): Float32Array;
export declare function computeSurfaceDerivatives(
  positions: NumericArray,
  normals: NumericArray | null,
  indices: NumericArray,
  existingAttrs?: NumericArray | null,
  opts?: SurfaceDerivativesOptions,
): Float32Array;
export declare function computeTriplanarUVs(
  positions: NumericArray,
  normals: NumericArray,
  bounds: Pick<Bounds, 'min' | 'size'>,
): Float32Array;
export declare function buildMeshData(opts: BuildMeshDataOptions): MeshData;
export declare function mergeMeshes(meshes: readonly (MeshData | null | undefined)[]): MeshData;
export declare function transformMesh(mesh: MeshData, matrix: NumericArray): MeshData;

/** Escape hatch for arbitrary raw vertex/index buffers with automatic normals, UVs, and curvature/AO. */
export declare function raw(opts: BuildMeshDataOptions): MeshData;
/** Analytical filleted/beveled box with watertight corners and exact edge curvature. */
export declare function bevelBox(w?: number, h?: number, d?: number, bevel?: number, bevelSegs?: number): MeshData;
/** UV sphere centered at origin with analytical unit normals. */
export declare function sphere(r?: number, widthSegs?: number, heightSegs?: number): MeshData;
/** Cylinder, frustum, or cone along Y with optional beveled rims. */
export declare function cylinder(rTop?: number, rBot?: number, h?: number, segs?: number, bevel?: number): MeshData;
/** Torus in the XZ plane (axis along Y) with analytical curvature and inner-ring cavity AO. */
export declare function torus(majorR?: number, minorR?: number, majorSegs?: number, minorSegs?: number): MeshData;
/** Horizontal XZ plane centered at origin facing `+Y`. */
export declare function plane(w?: number, d?: number, segX?: number, segZ?: number): MeshData;

/** Axis-symmetric surface of revolution around Y with crease splitting and arc-length UVs. */
export declare function lathe(profile2D: readonly Point2D[], segs?: number, opts?: LatheOptions): MeshData;
/** Triangulate a 2D simple polygon (with optional holes) via Eberly hole bridging + ear clipping. */
export declare function triangulatePolygon2D(outerRaw: readonly Point2D[], holesRaw?: readonly (readonly Point2D[])[]): TriangulatePolygon2DResult;
/** Extrude a 2D polygon with optional holes and quarter-circle bevels. */
export declare function extrude2D(points2D: readonly Point2D[], depth?: number, opts?: Extrude2DOptions): MeshData;
/** Loft a smooth 3D mesh through a sequence of cross-section rings. */
export declare function loftSpline(rings3D: readonly (readonly Vec3[])[], opts?: LoftSplineOptions): MeshData;
/** Sweep a circular tube along a 3D path using twist-free parallel transport (Bishop) frames. */
export declare function tubeSpline(pathPoints3D: readonly Vec3[], radius?: number, opts?: TubeSplineOptions): MeshData;
/** Generate a precision ISO/AGMA involute spur gear in the XZ plane with spokes, bore, bevels, and `gearMeta`. */
export declare function involuteGear(opts?: InvoluteGearOptions): InvoluteGearMeshData;

/** Extract a watertight Surface Nets isosurface from an implicit SDF `(x, y, z) => dist` (negative inside). */
export declare function sdfMesh(sdfFn: (x: number, y: number, z: number) => number, opts?: SdfMeshOptions): MeshData;
/** Generate a multi-order sculptural 3D tree returning separate `trunkMesh` and `canopyMesh`. */
export declare function tree3D(opts?: Tree3DOptions): Tree3DResult;
/** Generate a curved, tapered 3D grass clump with `windFactor = t^1.6` and `cavityAO = 0.25 + 0.75 * t`. */
export declare function grassClump(opts?: GrassClumpOptions): MeshData;
/** Build an attribute-rich terrain mesh from a square heightfield with optional moisture and curvature maps. */
export declare function terrainMesh(
  heightfield: NumericArray,
  moisture?: TerrainAttributeInput,
  curvature?: TerrainAttributeInput,
  opts?: TerrainMeshOptions,
): MeshData;
/** Generate a watertight, beveled 3D vector typography mesh supporting multi-line kerning and alignment. */
export declare function text3D(text: string, opts?: Text3DOptions): MeshData;

/** Namespace bundling all Gelatin 4 geometry generators and mesh utilities. */
export declare const geom: {
  readonly computeNormals: typeof computeNormals;
  readonly computeSurfaceDerivatives: typeof computeSurfaceDerivatives;
  readonly computeTriplanarUVs: typeof computeTriplanarUVs;
  readonly buildMeshData: typeof buildMeshData;
  readonly mergeMeshes: typeof mergeMeshes;
  readonly transformMesh: typeof transformMesh;
  readonly raw: typeof raw;
  readonly bevelBox: typeof bevelBox;
  readonly sphere: typeof sphere;
  readonly cylinder: typeof cylinder;
  readonly torus: typeof torus;
  readonly plane: typeof plane;
  readonly lathe: typeof lathe;
  readonly extrude2D: typeof extrude2D;
  readonly triangulatePolygon2D: typeof triangulatePolygon2D;
  readonly loftSpline: typeof loftSpline;
  readonly tubeSpline: typeof tubeSpline;
  readonly involuteGear: typeof involuteGear;
  readonly sdfMesh: typeof sdfMesh;
  readonly tree3D: typeof tree3D;
  readonly grassClump: typeof grassClump;
  readonly terrainMesh: typeof terrainMesh;
  readonly text3D: typeof text3D;
};
