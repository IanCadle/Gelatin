/**
 * @module @gelatin/engine/geom
 * Procedural & mathematical 3D geometry library.
 * Every generator outputs strict CCW outward-wound `MeshData` with automatic
 * `attributes` (`[curvature, cavityAO, windFactor, thickness]`).
 */

import type { Bounds, GearMeta, MeshData, MeshGroup, MorphTarget, NumericArray, SourceTag, Vec2, Vec3, Vec3Input } from './core.js';

export type Point2D = readonly [number, number] | readonly number[] | { x?: number; r?: number; y?: number };
export type UvMode = 'unit' | 'metric';
export type BoxFaceName = '+x' | '-x' | '+y' | '-y' | '+z' | '-z' | 'right' | 'left' | 'top' | 'bottom' | 'front' | 'back';

export interface ComputeNormalsOptions {
  weighting?: 'angle' | 'area';
  creaseAngleDeg?: number;
  split?: boolean;
}

export interface SurfaceDerivativesOptions {
  overwriteExisting?: boolean;
  principalCurvature?: boolean;
  forceJs?: boolean;
}

export interface OceanClipmapGridOptions {
  /** Radial angular divisions (default `256`). */
  spokes?: number;
  /** Radial concentric rings (default `160`). */
  rings?: number;
  /** Radius of the dense sub-decimetre inner disc in metres (default `3.5`). */
  innerRadius?: number;
  /** Horizon outer radius in metres (default `8000`). */
  maxRadius?: number;
  /** Number of inner rings spanning `0..innerRadius` (default `28`). */
  innerRings?: number;
}

export type SplineType = 'catmull-rom' | 'bezier' | 'nurbs';
export type CatmullRomType = 'centripetal' | 'chordal' | 'catmullrom';
export type SplinePointInput = Vec3Input | { x: number; y: number; z: number };

export interface SplineOptions {
  type?: SplineType;
  points?: NumericArray | readonly SplinePointInput[];
  controlPoints?: NumericArray | readonly SplinePointInput[];
  closed?: boolean;
  catmullRomType?: CatmullRomType;
  tension?: number;
  arcLengthDivisions?: number;
  degree?: number;
  knots?: NumericArray | readonly number[];
  weights?: NumericArray | readonly number[];
}

export interface SplineFrameOptions {
  closed?: boolean;
  uniform?: boolean;
  up?: Vec3Input;
}

export interface SplineFrames {
  points: Float32Array;
  tangents: Float32Array;
  normals: Float32Array;
  binormals: Float32Array;
}

export interface TubeFromCurveOptions {
  tubularSegments?: number;
  radialSegments?: number;
  radius?: number;
  radiusFn?: ((u: number) => number) | null;
  closed?: boolean;
  uniform?: boolean;
  uvScale?: number | readonly [number, number];
  computeDerivatives?: boolean;
}

export interface SplineHandle {
  readonly type: string;
  readonly closed: boolean;
  readonly pointCount: number;
  evaluate<T extends number[] | Float32Array = Vec3>(t: number, out?: T): T;
  getPoint<T extends number[] | Float32Array = Vec3>(t: number, out?: T): T;
  getPointAt<T extends number[] | Float32Array = Vec3>(u: number, out?: T): T;
  getTangent<T extends number[] | Float32Array = Vec3>(t: number, out?: T): T;
  getTangentAt<T extends number[] | Float32Array = Vec3>(u: number, out?: T): T;
  getLength(): number;
  getUtoT(u: number): number;
  getFrames(segments?: number, opts?: SplineFrameOptions): SplineFrames;
  samplePoints(sampleCount?: number, uniform?: boolean): Float32Array;
  toTube(opts?: TubeFromCurveOptions): MeshData;
}

export interface PrincipalCurvatureResult {
  k1: Float32Array;
  k2: Float32Array;
  mean: Float32Array;
  gaussian: Float32Array;
  meanCurvature: Float32Array;
  gaussianCurvature: Float32Array;
  dir1: Float32Array;
  dir2: Float32Array;
}

export interface ValidateMeshOptions {
  requireWatertight?: boolean;
  allowDegenerate?: boolean;
  /** Relative spatial welding tolerance as a fraction of bounding radius (default `2e-5`; overridden by `weldEps`). */
  tolerance?: number;
  /** Weld vertices sharing the same 3D position when checking manifold/border topology (default `true`; set `false` to validate raw index-buffer seams). */
  weldPositions?: boolean;
  /** Optional absolute world-space position welding epsilon in metres (e.g. `1e-5`); overrides relative `tolerance`. */
  weldEps?: number;
}

export interface ValidateMeshStats {
  vertexCount: number;
  triangleCount: number;
  degenerateTriangles: number;
  invertedNormals: number;
  nonManifoldEdges: number;
  openBorderEdges: number;
  unreferencedVertices: number;
  duplicateVertices: number;
  isWatertight: boolean;
}

export interface ValidateMeshResult {
  valid: boolean;
  errors: string[];
  warnings: string[];
  stats: ValidateMeshStats;
}

export interface PrimitiveOptions {
  uvMode?: UvMode;
  computeDerivatives?: boolean;
}

export interface BevelBoxOptions extends PrimitiveOptions {
  omitFaces?: readonly BoxFaceName[];
}

export interface PanelOptions extends PrimitiveOptions {
  segX?: number;
  segY?: number;
  thickness?: number;
  omitFaces?: readonly BoxFaceName[];
  facing?: '+z' | '-z' | '+x' | '-x' | '+y' | '-y';
  doubleSided?: boolean;
}

export interface GridOptions extends PrimitiveOptions {
  wrapU?: boolean;
  wrapV?: boolean;
}

export interface MeshBuilderBuildOptions {
  computeDerivatives?: boolean;
  computeNormals?: boolean;
  uvMode?: UvMode;
}

/** High-throughput geometric-growth typed-array mesh builder for stamping thousands of meshes without GC churn. */
export declare class MeshBuilder {
  constructor(initialVerts?: number, initialIndices?: number);
  readonly vertexCount: number;
  readonly indexCount: number;
  readonly triangleCount: number;
  reserve(vertCount: number, indexCount?: number): this;
  addVertex(
    x: number, y: number, z: number,
    nx?: number, ny?: number, nz?: number,
    u?: number, v?: number,
    curv?: number, ao?: number, wind?: number, thick?: number,
  ): number;
  addTriangle(a: number, b: number, c: number): this;
  addQuad(a: number, b: number, c: number, d: number): this;
  addMesh(mesh: MeshData, matrix?: NumericArray | null): this;
  clear(): this;
  build(opts?: MeshBuilderBuildOptions): MeshData;
}

export interface BuildMeshDataOptions {
  positions: NumericArray;
  normals?: NumericArray | null;
  uvs?: NumericArray | null;
  attributes?: NumericArray | null;
  /** Three per triangle. Without them every three vertices make a triangle. */
  indices?: NumericArray | null;
  uvs1?: NumericArray | null;
  colors?: NumericArray | null;
  tangents?: NumericArray | null;
  joints?: NumericArray | null;
  weights?: NumericArray | null;
  skinOffsets?: NumericArray | null;
  skinJointIds?: NumericArray | null;
  skinJointWeights?: NumericArray | null;
  morphTargets?: MorphTarget[];
  morphWeights?: NumericArray | null;
  morphTargetNames?: readonly string[] | null;
  morphOffsets?: NumericArray | null;
  morphTargetIds?: NumericArray | null;
  morphPosDeltas?: NumericArray | null;
  morphNormDeltas?: NumericArray | null;
  groups?: readonly MeshGroup[];
  computeDerivatives?: boolean;
  sourceTag?: SourceTag;
}

export interface LatheOptions {
  capBottom?: boolean;
  capTop?: boolean;
  creaseAngleDeg?: number;
  phiStart?: number;
  phiLength?: number;
  uvMode?: UvMode;
  computeDerivatives?: boolean;
}

export interface Extrude2DOptions {
  bevelSize?: number;
  bevelSegs?: number;
  holes?: readonly (readonly Point2D[])[];
  centerZ?: boolean;
  axis?: 'z' | 'y';
  creaseAngleDeg?: number;
  uvMode?: UvMode;
  computeDerivatives?: boolean;
}

export interface LoftSplineOptions {
  closed?: boolean;
  ringClosed?: boolean;
  capStart?: boolean;
  capEnd?: boolean;
  creaseAngleDeg?: number;
  uvMode?: UvMode;
  computeDerivatives?: boolean;
}

/**
 * @deprecated Legacy AoS path-frame shape retained for 1.x compatibility; `samplePathFrames()` returns the SoA `SamplePathFramesResult` struct (`{ positions, tangents, normals, binormals, arcLengths }`).
 */
export interface PathFrame {
  pos: Vec3;
  tangent: Vec3;
  normal: Vec3;
  binormal: Vec3;
  t: number;
  arcLength: number;
}

export interface SamplePathFramesOptions {
  closed?: boolean;
  smooth?: boolean;
  subdivisions?: number;
  alpha?: number;
  up?: Vec3Input | null;
}

export interface SamplePathFramesResult {
  positions: Vec3[];
  tangents: Vec3[];
  normals: Vec3[];
  binormals: Vec3[];
  arcLengths: Float64Array;
}

export interface SweepOptions {
  closed?: boolean;
  profileClosed?: boolean;
  capStart?: boolean;
  capEnd?: boolean;
  smooth?: boolean;
  subdivisions?: number;
  miterLimit?: number;
  creaseAngleDeg?: number;
  scaleFn?: ((t: number, segmentIndex: number) => number | readonly [number, number]) | null;
  twistFn?: ((t: number, segmentIndex: number) => number) | null;
  up?: Vec3Input;
  upHint?: Vec3Input;
  uvMode?: UvMode;
  computeDerivatives?: boolean;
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
  uvMode?: UvMode;
  computeDerivatives?: boolean;
}

export interface OffsetPolygonOptions {
  join?: 'miter' | 'round' | 'square' | 'bevel';
  miterLimit?: number;
  arcSegs?: number;
  arcTolerance?: number;
  multi?: boolean;
}

export interface ConvexHull3DOptions {
  mergeCoplanar?: boolean;
  uvMode?: UvMode;
  computeDerivatives?: boolean;
}

export interface VoronoiFractureOptions {
  seed?: number | string;
  uvMode?: UvMode;
  computeDerivatives?: boolean;
  /** Minimum shard volume threshold; shards smaller than this are discarded (default `0`). */
  minVolume?: number;
  /** Separation gap between adjacent fractured shards (default `0`). */
  gap?: number;
  /** Crease split angle in degrees for cut-face normals (default `42`). */
  creaseAngleDeg?: number;
}

/** @deprecated `voronoiFracture()` returns `MeshData[]` directly. */
export interface VoronoiShard {
  mesh: MeshData;
  site: Vec3;
  center: Vec3;
  volume: number;
  index: number;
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
  prim: 'sphere' | 'box' | 'cylinder' | 'torus' | 'capsule' | 'ellipsoid' | 'cappedCone' | 'roundBox';
  /** Default 'union'. */
  combine?: 'union' | 'subtract' | 'intersect' | 'smoothUnion' | 'smoothSubtract' | 'smoothIntersect';
  pos?: Vec3Input;
  /** Euler angles in radians, in the same order as node rotation. */
  rot?: Vec3Input;
  /**
   * Sizes: sphere [radius], box [halfWidth, halfHeight, halfDepth],
   * cylinder [radius, halfHeight], torus [ringRadius, tubeRadius], capsule [radius, halfHeight],
   * ellipsoid [rx, ry, rz], cappedCone [rBot, rTop, halfHeight],
   * roundBox [halfWidth, halfHeight, halfDepth] (optional 4th round >= 0).
   * Cylinder, torus, capsule and cappedCone stand along Y.
   */
  params?: readonly number[];
  /** Blend width, > 0. Required by the smooth combines and not allowed with the others. */
  smoothK?: number;
  /** Corner radius >= 0 for `roundBox` (also accepted as `params[3]`). */
  round?: number;
  /** Optional domain-mirror fold axes applied to the query point (`p[axis] = abs(p[axis])`) before positioning and evaluating the primitive. */
  mirror?: readonly ('x' | 'y' | 'z')[];
  /** Optional shell half-thickness > 0 (`d -> abs(d) - shell`) applied before combining. */
  shell?: number;
}

export type TerrainAttributeInput =
  | NumericArray
  | ((x: number, z: number, index: number) => number)
  | null;

export type TerrainHoleSpec =
  | { minX: number; maxX: number; minZ: number; maxZ: number }
  | { x: number; z: number; width: number; depth: number }
  | { polygon: readonly Point2D[] }
  | readonly Point2D[]
  | ((x: number, z: number) => boolean);

export interface TerrainMeshOptions {
  size?: number;
  side?: number;
  /** Without a moisture map, ground within 4 units above this height is shaded as wet (default 0). */
  waterLevel?: number;
  uvTile?: number;
  uvMode?: UvMode;
  holes?: readonly TerrainHoleSpec[];
  computeDerivatives?: boolean;
}

export type Text3DAlign = 'left' | 'center' | 'right';
export type Text3DVerticalAlign = 'baseline' | 'center' | 'top';

export interface Text3DOptions {
  /** Cap height in metres (default `1.0`). */
  size?: number;
  /** Extrusion thickness along Z in metres (default `0.18`). */
  depth?: number;
  /** Edge chamfer size in metres (default `0.02`). */
  bevel?: number;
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

export declare function computeNormals(mesh: MeshData, opts?: ComputeNormalsOptions): Float32Array;
export declare function computeNormals(positions: NumericArray, indices: NumericArray, opts?: ComputeNormalsOptions): Float32Array;
export declare function computeSurfaceDerivatives(mesh: MeshData, opts?: SurfaceDerivativesOptions): Float32Array;
export declare function computeSurfaceDerivatives(
  positions: NumericArray,
  normals: NumericArray | null,
  indices: NumericArray,
  existingAttrs?: NumericArray | null,
  opts?: SurfaceDerivativesOptions,
): Float32Array;
export declare function computePrincipalCurvature(
  positions: NumericArray,
  normals: NumericArray | null,
  indices: NumericArray,
): PrincipalCurvatureResult;
export declare function validate(mesh: MeshData, opts?: ValidateMeshOptions): ValidateMeshResult;
/**
 * Join triangle meshes into one `MeshData`. Preserves `uvs1`, `colors`, `joints`/`weights`,
 * 4-wide `tangents` (generating fallback UV tangents for tangent-less siblings), and `groups`
 * (offsetting `start`/`firstIndex` by the accumulated index offset, preserving `count`,
 * `materialIndex`, `material`, `id`, `name`, `pickId`, and creating default single groups for
 * ungrouped siblings when mixed). Matching `morphTargets` are merged across all inputs.
 */
export declare function mergeMeshes(meshes: readonly (MeshData | null | undefined)[]): MeshData;
export declare function transformMesh(mesh: MeshData, matrix: NumericArray): MeshData;

/** Escape hatch for arbitrary raw vertex/index buffers with automatic normals, UVs, and curvature/AO. */
export declare function raw(opts: BuildMeshDataOptions): MeshData;
/** Analytical filleted/beveled box with watertight corners and exact edge curvature. */
export declare function bevelBox(w?: number, h?: number, d?: number, bevel?: number, bevelSegs?: number, opts?: BevelBoxOptions): MeshData;
/** UV sphere centered at origin with analytical unit normals. */
export declare function sphere(r?: number, widthSegs?: number, heightSegs?: number, opts?: PrimitiveOptions): MeshData;
/** Cylinder, frustum, or cone along Y with optional beveled rims. */
export declare function cylinder(rTop?: number, rBot?: number, h?: number, segs?: number, bevel?: number, opts?: PrimitiveOptions): MeshData;
/** Torus in the XZ plane (axis along Y) with analytical curvature and inner-ring cavity AO. */
export declare function torus(majorR?: number, minorR?: number, majorSegs?: number, minorSegs?: number, opts?: PrimitiveOptions): MeshData;
/** Horizontal XZ plane centered at origin facing `+Y`. */
export declare function plane(w?: number, d?: number, segX?: number, segZ?: number, opts?: PrimitiveOptions): MeshData;
/** Vertical or axis-oriented rectangular panel centered at origin with upright UVs. */
export declare function panel(width?: number, height?: number, opts?: PanelOptions): MeshData;
/** Parametric `(u, v) => [x, y, z]` surface grid with optional seam wrapping and metric UVs. */
export declare function grid(
  uSegs?: number,
  vSegs?: number,
  fn?: (u: number, v: number) => Vec3Input,
  opts?: GridOptions,
): MeshData;

/** Axis-symmetric surface of revolution around Y with crease splitting and arc-length UVs. */
export declare function lathe(profile2D: readonly Point2D[], segs?: number, opts?: LatheOptions): MeshData;
/** Extrude a 2D polygon with optional holes and quarter-circle bevels (Earcut + Lawson CDT caps). */
export declare function extrude2D(points2D: readonly Point2D[], depth?: number, opts?: Extrude2DOptions): MeshData;
/** Alias for `extrude2D`. */
export declare const extrude: typeof extrude2D;
/** Loft a smooth 3D mesh through a sequence of cross-section rings. */
export declare function loftSpline(rings3D: readonly (readonly Vec3Input[])[], opts?: LoftSplineOptions): MeshData;
/** Sample Wang (2008) double-reflection rotation-minimizing frames (RMF) along a 3D path. */
export declare function samplePathFrames(pathPoints3D: readonly Vec3Input[], opts?: SamplePathFramesOptions): SamplePathFramesResult;
/** Sweep a circular tube along a 3D path using twist-free parallel transport frames. */
export declare function tubeSpline(pathPoints3D: readonly Vec3Input[], radius?: number, opts?: TubeSplineOptions): MeshData;
/** Sweep an arbitrary 2D cross-section profile along a 3D path with miter/bevel joins, scale, and twist. */
export declare function sweep(profile2D: readonly Point2D[], pathPoints3D: readonly Vec3Input[], opts?: SweepOptions): MeshData;
/** Signed area of a 2D polygon (positive for CCW winding). */
export declare function polygonArea(points2D: readonly Point2D[]): number;
/** Returns true when 2D point `pt` lies inside `polygon` and outside every ring in optional `holes`. */
export declare function pointInPolygon(pt: Point2D, polygon: readonly Point2D[], holes?: readonly (readonly Point2D[])[] | null): boolean;
/** Clipper2-style 2D polygon offsetting with miter/round/square/bevel joins and self-intersection cleanup. */
export declare function offsetPolygon(pts: readonly Point2D[], delta: number, opts?: OffsetPolygonOptions & { multi?: false }): Vec2[];
export declare function offsetPolygon(pts: readonly Point2D[], delta: number, opts: OffsetPolygonOptions & { multi: true }): Vec2[][];
export declare function offsetPolygon(pts: readonly Point2D[], delta: number, opts?: OffsetPolygonOptions): Vec2[] | Vec2[][];
/** Clip a (possibly concave) 2D polygon against the positive half-plane of `(lineOrigin, lineDir)`. */
export declare function clipPolygonByLine(pts: readonly Point2D[], lineOrigin: Point2D, lineDir: Point2D): Vec2[][];
/**
 * Triangulate an outer 2D CCW contour (`contours[0]`) minus zero or more CW hole contours (`contours[1..]`)
 * using Eberly hole bridging, Earcut, and Lawson Constrained Delaunay edge flipping.
 * Returns flat CCW triangle vertex indices indexing the concatenated contour points (`contours.flat()`).
 */
export declare function triangulateContours(contours: readonly (readonly Point2D[])[]): number[];
/** Watertight 3D convex hull solid via Quickhull with coplanar face merging. */
export declare function convexHull3D(points: NumericArray | readonly Vec3Input[], opts?: ConvexHull3DOptions): MeshData;
/** Watertight 3D Voronoi half-space fracture splitting `mesh` into CDT-capped `MeshData` shards around `sites`. */
export declare function voronoiFracture(mesh: MeshData, sites: number | readonly Vec3Input[], opts?: VoronoiFractureOptions): MeshData[];
/** Generate a precision ISO/AGMA involute spur gear in the XZ plane with spokes, bore, bevels, and `gearMeta`. */
export declare function involuteGear(opts?: InvoluteGearOptions): InvoluteGearMeshData;

/**
 * Extract a watertight Surface Nets isosurface from an implicit SDF `(x, y, z) => dist` (negative inside).
 * Infinity is a valid distance; NaN throws. Warns when a wall is thinner than one grid cell.
 */
export declare function sdfMesh(sdfFn: (x: number, y: number, z: number) => number, opts?: SdfMeshOptions): MeshData;
/** Turn a list of shapes into one SDF, for `sdfMesh(sdfFromOps(shapes), opts)`. Throws on an unknown name, key or bad size. */
export declare function sdfFromOps(ops: readonly SdfShape[]): (x: number, y: number, z: number) => number;
/** Build an attribute-rich terrain mesh from a square heightfield with optional moisture, curvature, and hole cutouts. */
export declare function terrainMesh(
  heightfield: NumericArray,
  opts?: TerrainMeshOptions,
): MeshData;
export declare function terrainMesh(
  heightfield: NumericArray,
  moisture?: TerrainAttributeInput,
  curvature?: TerrainAttributeInput,
  opts?: TerrainMeshOptions,
): MeshData;
/** Generate a watertight, beveled 3D vector typography mesh supporting multi-line kerning and alignment. */
export declare function text3D(text: string, opts?: Text3DOptions): MeshData;
/** Generate a single-draw camera-centered radial polar ocean clipmap grid with C^infinity smooth horizon growth. */
export declare function oceanClipmapGrid(opts?: OceanClipmapGridOptions): MeshData;
/** Create a 3D spline evaluator (`'catmull-rom' | 'bezier' | 'nurbs'`) with uniform arc-length LUT and Wang (2008) RMF frames. */
export declare function createSpline(opts: SplineOptions): SplineHandle;
/** Create a centripetal (or chordal/uniform) Catmull-Rom 3D spline through `points`. */
export declare function catmullRomSpline(points: NumericArray | readonly SplinePointInput[], opts?: Omit<SplineOptions, 'type' | 'points' | 'controlPoints'>): SplineHandle;
/** Create a piecewise cubic Bezier 3D spline (`3*k + 1` points, or `3*k` when `closed: true`). */
export declare function cubicBezierSpline(points: NumericArray | readonly SplinePointInput[], opts?: Omit<SplineOptions, 'type' | 'points' | 'controlPoints'>): SplineHandle;
/** Create a rational/non-rational B-spline (NURBS) curve with optional custom `degree`, `knots`, and `weights`. */
export declare function nurbsSpline(controlPoints: NumericArray | readonly SplinePointInput[], opts?: Omit<SplineOptions, 'type' | 'points' | 'controlPoints'>): SplineHandle;
/** Build a smooth, twist-free tubular `MeshData` along any `createSpline` curve using Wang (2008) RMF frames. */
export declare function tubeFromCurve(spline: SplineHandle, opts?: TubeFromCurveOptions): MeshData;

/** Namespace bundling all Gelatin geometry generators and mesh utilities. */
export declare const geom: {
  readonly computeNormals: typeof computeNormals;
  readonly computeSurfaceDerivatives: typeof computeSurfaceDerivatives;
  readonly computePrincipalCurvature: typeof computePrincipalCurvature;
  readonly validate: typeof validate;
  readonly MeshBuilder: typeof MeshBuilder;
  readonly mergeMeshes: typeof mergeMeshes;
  readonly transformMesh: typeof transformMesh;
  readonly raw: typeof raw;
  readonly bevelBox: typeof bevelBox;
  readonly sphere: typeof sphere;
  readonly cylinder: typeof cylinder;
  readonly torus: typeof torus;
  readonly plane: typeof plane;
  readonly panel: typeof panel;
  readonly grid: typeof grid;
  readonly lathe: typeof lathe;
  readonly extrude2D: typeof extrude2D;
  readonly extrude: typeof extrude2D;
  readonly loftSpline: typeof loftSpline;
  readonly samplePathFrames: typeof samplePathFrames;
  readonly tubeSpline: typeof tubeSpline;
  readonly sweep: typeof sweep;
  readonly polygonArea: typeof polygonArea;
  readonly pointInPolygon: typeof pointInPolygon;
  readonly offsetPolygon: typeof offsetPolygon;
  readonly clipPolygonByLine: typeof clipPolygonByLine;
  readonly triangulateContours: typeof triangulateContours;
  readonly convexHull3D: typeof convexHull3D;
  readonly voronoiFracture: typeof voronoiFracture;
  readonly involuteGear: typeof involuteGear;
  readonly sdfMesh: typeof sdfMesh;
  readonly sdfFromOps: typeof sdfFromOps;
  readonly terrainMesh: typeof terrainMesh;
  readonly text3D: typeof text3D;
  readonly oceanClipmapGrid: typeof oceanClipmapGrid;
  readonly createSpline: typeof createSpline;
  readonly catmullRomSpline: typeof catmullRomSpline;
  readonly cubicBezierSpline: typeof cubicBezierSpline;
  readonly nurbsSpline: typeof nurbsSpline;
  readonly tubeFromCurve: typeof tubeFromCurve;
};
