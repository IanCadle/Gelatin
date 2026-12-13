/**
 * @module @gelatin/engine/geom
 * Procedural & mathematical 3D geometry library.
 * Every generator outputs strict CCW outward-wound `MeshData` with automatic
 * `attributes` (`[curvature, cavityAO, windFactor, thickness]`).
 */

import type { Bounds, GearMeta, MeshData, NumericArray, SourceTag, Vec2, Vec3Input } from './core.js';

export type Point2D = readonly [number, number] | readonly number[] | { x?: number; r?: number; y?: number };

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
  creaseAngleDeg?: number;
}

export interface TubeSplineOptions {
  radialSegs?: number;
  closed?: boolean;
  radiusFn?: ((t: number, segmentIndex: number) => number) | null;
  capEnds?: boolean;
  /** Round the path through its points (default false). */
  smooth?: boolean;
  /** Curve pieces per path segment. Above 1 the path is rounded. Default 6 when `smooth`, else 1. */
  subdivisions?: number;
  /** Longest corner stretch, as a multiple of the radius (default 3.5). */
  miterLimit?: number;
}

export interface InvoluteGearOptions {
  /** Integer >= 6 (default 24). */
  teeth?: number;
  /** Tooth size: pitch diameter / teeth (default 0.0005). Two gears mesh when this is equal. */
  module?: number;
  /** Default 2.4 modules. */
  thickness?: number;
  /** 0 for no hole. At most 0.88 of the root radius. */
  boreRadius?: number;
  /** 0 for a solid web, or an integer >= 2 (default 5). Left out, with a warning if asked for, when they do not fit. */
  spokes?: number;
  rimWidth?: number | null;
  /** Edge chamfer, reduced to fit the tooth tip. Default 0.16 modules. */
  bevel?: number;
  /** Between 5 and 45 (default 20). */
  pressureAngleDeg?: number;
  hubRadius?: number | null;
  /** Points per tooth flank, integer >= 2. Default: fewer for larger gears. */
  toothSteps?: number;
  /** Gap between meshing teeth as a share of the tooth width, 0 up to 1 (default 0.025). */
  backlash?: number;
}

export interface InvoluteGearMeshData extends MeshData {
  gearMeta: GearMeta;
}

export interface SdfMeshOptions {
  bounds?: readonly [number, number, number, number, number, number] | readonly number[] | { min: Vec3Input; max: Vec3Input };
  resolution?: number | readonly [number, number, number];
  iso?: number;
  aoRadius?: number | null;
  aoSteps?: number;
  projectToSurface?: boolean;
}

/** One shape of a declarative distance field. Shapes apply in order; the first must be a union. */
export interface SdfShape {
  prim: 'sphere' | 'box' | 'cylinder' | 'torus' | 'capsule';
  /** Default 'union'. */
  combine?: 'union' | 'subtract' | 'intersect' | 'smoothUnion' | 'smoothSubtract' | 'smoothIntersect';
  pos?: Vec3Input;
  /** Euler angles in radians, in the same order as node rotation. */
  rot?: Vec3Input;
  /**
   * Sizes, all > 0: sphere [radius], box [halfWidth, halfHeight, halfDepth],
   * cylinder [radius, halfHeight], torus [ringRadius, tubeRadius], capsule [radius, halfHeight].
   * Cylinder, torus and capsule stand along Y.
   */
  params?: readonly number[];
  /** Blend width, > 0. Required by the smooth combines and not allowed with the others. */
  smoothK?: number;
}

export type TerrainAttributeInput =
  | NumericArray
  | ((x: number, z: number, index: number) => number)
  | null;

export interface TerrainMeshOptions {
  size?: number;
  side?: number;
  /** Without a moisture map, ground within 4 units above this height is shaded as wet (default 0). */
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
export declare function loftSpline(rings3D: readonly (readonly Vec3Input[])[], opts?: LoftSplineOptions): MeshData;
/** Sweep a circular tube along a 3D path using twist-free parallel transport (Bishop) frames. */
export declare function tubeSpline(pathPoints3D: readonly Vec3Input[], radius?: number, opts?: TubeSplineOptions): MeshData;
/** Generate a precision ISO/AGMA involute spur gear in the XZ plane with spokes, bore, bevels, and `gearMeta`. */
export declare function involuteGear(opts?: InvoluteGearOptions): InvoluteGearMeshData;

/**
 * Extract a watertight Surface Nets isosurface from an implicit SDF `(x, y, z) => dist` (negative inside).
 * Infinity is a valid distance; NaN throws. Warns when a wall is thinner than one grid cell.
 */
export declare function sdfMesh(sdfFn: (x: number, y: number, z: number) => number, opts?: SdfMeshOptions): MeshData;
/** Turn a list of shapes into one SDF, for `sdfMesh(sdfFromOps(shapes), opts)`. Throws on an unknown name, key or bad size. */
export declare function sdfFromOps(ops: readonly SdfShape[]): (x: number, y: number, z: number) => number;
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
  readonly sdfFromOps: typeof sdfFromOps;
  readonly terrainMesh: typeof terrainMesh;
  readonly text3D: typeof text3D;
};
