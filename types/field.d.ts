/**
 * @module @gelatin/engine/field
 * Unified whole-graph mathematical field & programmable PBR material compiler.
 * Compiles ONE authored expression graph simultaneously to live WGSL (WebGPU),
 * GLSL 300 es (WebGL 2), and deterministic JIT CPU JavaScript with CSE & static-hoist analysis.
 *
 * NOTE: `noise`, `noise3D`, `fbm`, and `ridged` all return normalized values in `[0, 1]`.
 */

import type { MaterialInput, SourceTag, Vec2, Vec2Input, Vec3, Vec3Input, Vec4 } from './core.js';

export type FieldType = 'f32' | 'vec2' | 'vec3' | 'vec4' | 'bool';
export type FieldInputName =
  | 'pos'
  | 'normal'
  | 'uv'
  | 'time'
  | 'curvature'
  | 'cavity'
  | 'thickness'
  | 'viewDir'
  | 'cameraPos';

export type ExprInput = Expr | number | boolean | string | readonly (number | Expr)[];

export type VoronoiMode = 'f1' | 'edge' | 'f2-f1' | 'id' | 'cell' | 'all' | 'vec3';
export type VoronoiOptions = VoronoiMode | { mode?: VoronoiMode };

export interface FbmOptions {
  octaves?: number;
  lacunarity?: number;
  gain?: number;
}

export interface UniformOptions {
  isDynamic?: boolean;
  static?: boolean;
}

/** Typed mathematical field AST node with fluent chainable operations and swizzles. */
export interface Expr {
  readonly id: number;
  readonly op: string;
  readonly type: FieldType;
  readonly args: readonly Expr[];
  readonly value: unknown;
  readonly selfCost: number;
  readonly key: string;
  readonly isDynamic: boolean;
  readonly sourceTag: SourceTag | null;
  readonly estimatedCost: number;

  tag(label: string | SourceTag, file?: string | null, line?: number | null): Expr;
  swizzle(mask: string): Expr;

  readonly x: Expr;
  readonly y: Expr;
  readonly z: Expr;
  readonly w: Expr;
  readonly r: Expr;
  readonly g: Expr;
  readonly b: Expr;
  readonly a: Expr;
  readonly xy: Expr;
  readonly xz: Expr;
  readonly yz: Expr;
  readonly yx: Expr;
  readonly zx: Expr;
  readonly zy: Expr;
  readonly zw: Expr;
  readonly rg: Expr;
  readonly rb: Expr;
  readonly gb: Expr;
  readonly xyz: Expr;
  readonly rgb: Expr;
  readonly xzy: Expr;
  readonly yxz: Expr;
  readonly yzx: Expr;
  readonly zxy: Expr;
  readonly zyx: Expr;
  readonly xyzw: Expr;
  readonly rgba: Expr;

  add(other: ExprInput): Expr;
  sub(other: ExprInput): Expr;
  mul(other: ExprInput): Expr;
  div(other: ExprInput): Expr;
  neg(): Expr;
  mod(other: ExprInput): Expr;
  pow(exp: ExprInput): Expr;
  sqrt(): Expr;
  abs(): Expr;
  min(other: ExprInput): Expr;
  max(other: ExprInput): Expr;
  clamp(lo: ExprInput, hi: ExprInput): Expr;
  saturate(): Expr;
  mix(b: ExprInput, t: ExprInput): Expr;
  smoothstep(edge0: ExprInput, edge1: ExprInput): Expr;
  step(edge: ExprInput): Expr;
  fract(): Expr;
  floor(): Expr;
  ceil(): Expr;
  round(): Expr;
  sign(): Expr;
  sin(): Expr;
  cos(): Expr;
  tan(): Expr;
  asin(): Expr;
  acos(): Expr;
  atan(): Expr;
  atan2(x: ExprInput): Expr;
  exp(): Expr;
  log(): Expr;

  dot(other: ExprInput): Expr;
  cross(other: ExprInput): Expr;
  normalize(): Expr;
  length(): Expr;
  distance(other: ExprInput): Expr;
  reflect(n: ExprInput): Expr;

  lt(other: ExprInput): Expr;
  le(other: ExprInput): Expr;
  gt(other: ExprInput): Expr;
  ge(other: ExprInput): Expr;
  eq(other: ExprInput): Expr;
  ne(other: ExprInput): Expr;
  select(a: ExprInput, b: ExprInput): Expr;

  noise2D(): Expr;
  noise3D(): Expr;
  /** Multi-octave fractional Brownian motion returning `[0, 1]` (auto-dispatches 2D or 3D). */
  fbm(octaves?: number | FbmOptions, lacunarity?: number, gain?: number): Expr;
  /** Ridged multifractal noise returning `[0, 1]` (auto-dispatches 2D or 3D). */
  ridged(octaves?: number | FbmOptions, lacunarity?: number, gain?: number): Expr;
  /** Cellular Voronoi distance (`F1`, exact Quilez `F2 - F1` border edge, cell ID, or `vec3`). */
  voronoi(opts?: VoronoiOptions): Expr;
  /** Exact Quilez perpendicular-bisector Voronoi cell-edge distance (`F2 - F1`). */
  voronoiEdge(): Expr;
  /** Deterministic Voronoi cell ID in `[0, 1]`. */
  voronoiCell(): Expr;
  checker(): Expr;
  repeat(c: ExprInput): Expr;
}

/** What the callbacks of `defineMaterial()` and `compileSdfCpu()` get: the inputs of the surface, and every maths function. */
export interface FieldBuilderContext {
  readonly pos: Expr;
  readonly position: Expr;
  readonly normal: Expr;
  readonly uv: Expr;
  readonly time: Expr;
  readonly curvature: Expr;
  readonly cavity: Expr;
  readonly thickness: Expr;
  readonly viewDir: Expr;
  readonly cameraPos: Expr;
  input(name: string, type?: FieldType): Expr;
  /** A value to change later with `viewer.setUniform()`. A number or array alone gives the default and the type: `uniform('tide', 0.5)`. */
  uniform(name: string, defaultValue: number | readonly number[]): Expr;
  uniform(name: string, type?: FieldType, defaultValue?: number | readonly number[] | null, opts?: UniformOptions): Expr;
  float(v: number | Expr): Expr;
  vec2(...args: ExprInput[]): Expr;
  vec3(...args: ExprInput[]): Expr;
  vec4(...args: ExprInput[]): Expr;
  /**
   * A colour as linear vec3. Strings are sRGB ('#rrggbb', CSS names, 'rgb()', 'hsl()'); arrays and numbers follow `parseColorLinear`
   * in core. Three arguments are linear channels. Throws when the value is not a colour.
   */
  color(value: string | number | Expr | readonly ExprInput[]): Expr;
  color(r: ExprInput, g: ExprInput, b: ExprInput): Expr;
  /** Convert a single IEC 61966-2-1 sRGB component `[0..1]` to linear light. */
  srgbToLinear(c: number): number;
  /** Convert a single linear light component `[0..1]` to sRGB `[0..1]`. */
  linearToSrgb(c: number): number;
  tag(expr: ExprInput, label: string | SourceTag, file?: string | null, line?: number | null): Expr;
  add(a: ExprInput, b: ExprInput): Expr;
  sub(a: ExprInput, b: ExprInput): Expr;
  mul(a: ExprInput, b: ExprInput): Expr;
  div(a: ExprInput, b: ExprInput): Expr;
  neg(a: ExprInput): Expr;
  mod(a: ExprInput, b: ExprInput): Expr;
  pow(a: ExprInput, b: ExprInput): Expr;
  sqrt(a: ExprInput): Expr;
  abs(a: ExprInput): Expr;
  min(a: ExprInput, b: ExprInput): Expr;
  max(a: ExprInput, b: ExprInput): Expr;
  clamp(x: ExprInput, lo: ExprInput, hi: ExprInput): Expr;
  saturate(x: ExprInput): Expr;
  mix(a: ExprInput, b: ExprInput, t: ExprInput): Expr;
  smoothstep(edge0: ExprInput, edge1: ExprInput, x: ExprInput): Expr;
  step(edge: ExprInput, x: ExprInput): Expr;
  fract(x: ExprInput): Expr;
  floor(x: ExprInput): Expr;
  ceil(x: ExprInput): Expr;
  round(x: ExprInput): Expr;
  sign(x: ExprInput): Expr;
  sin(x: ExprInput): Expr;
  cos(x: ExprInput): Expr;
  tan(x: ExprInput): Expr;
  asin(x: ExprInput): Expr;
  acos(x: ExprInput): Expr;
  atan(x: ExprInput): Expr;
  atan2(y: ExprInput, x: ExprInput): Expr;
  exp(x: ExprInput): Expr;
  log(x: ExprInput): Expr;
  dot(a: ExprInput, b: ExprInput): Expr;
  cross(a: ExprInput, b: ExprInput): Expr;
  normalize(a: ExprInput): Expr;
  length(a: ExprInput): Expr;
  distance(a: ExprInput, b: ExprInput): Expr;
  reflect(i: ExprInput, n: ExprInput): Expr;
  select(cond: ExprInput, a: ExprInput, b: ExprInput): Expr;
  lt(a: ExprInput, b: ExprInput): Expr;
  le(a: ExprInput, b: ExprInput): Expr;
  gt(a: ExprInput, b: ExprInput): Expr;
  ge(a: ExprInput, b: ExprInput): Expr;
  eq(a: ExprInput, b: ExprInput): Expr;
  ne(a: ExprInput, b: ExprInput): Expr;
  /** PCG2D/PCG3D gradient noise returning `[0, 1]`; auto-dispatches 2D for `vec2` and 3D for `vec3`. */
  noise(p: ExprInput): Expr;
  /** Smooth 3D PCG3D value/gradient noise returning `[0, 1]`. */
  noise3D(p: ExprInput): Expr;
  /** Multi-octave fractional Brownian motion returning `[0, 1]` (auto-dispatches 2D or 3D; compile-time unrolled for constant octaves). */
  fbm(p: ExprInput, octaves?: number | FbmOptions, lacunarity?: number, gain?: number): Expr;
  /** Multi-octave ridged multifractal noise returning `[0, 1]` (auto-dispatches 2D or 3D; compile-time unrolled for constant octaves). */
  ridged(p: ExprInput, octaves?: number | FbmOptions, lacunarity?: number, gain?: number): Expr;
  /** Cellular Voronoi returning `F1` (`[0, 1]`), exact Quilez `F2 - F1` edge distance, cell ID, or `vec3(F1, F2-F1, cellId)` for 2D or 3D `p`. */
  voronoi(p: ExprInput, opts?: VoronoiOptions): Expr;
  /** 3D procedural checker pattern returning `0` or `1`. */
  checker(p: ExprInput): Expr;
  sdfSphere(p: ExprInput, r?: ExprInput): Expr;
  sdfBox(p: ExprInput, b?: ExprInput): Expr;
  sdfCylinder(p: ExprInput, r?: ExprInput, h?: ExprInput): Expr;
  sdfTorus(p: ExprInput, t?: ExprInput, minorR?: ExprInput): Expr;
  sdfCapsule(p: ExprInput, a?: ExprInput, b?: ExprInput, r?: ExprInput): Expr;
  smoothUnion(a: ExprInput, b: ExprInput, k?: ExprInput): Expr;
  smoothSubtract(a: ExprInput, b: ExprInput, k?: ExprInput): Expr;
  smoothIntersect(a: ExprInput, b: ExprInput, k?: ExprInput): Expr;
  repeat(p: ExprInput, c: ExprInput): Expr;
  readonly x: Expr;
  readonly y: Expr;
  readonly z: Expr;
  readonly xy: Expr;
  readonly xz: Expr;
  readonly yz: Expr;
  readonly xyz: Expr;
}

/** Material settings the field graph does not decide; they are passed on as given. Texture, UV and wear settings do nothing on a field material, and warn. */
export type MaterialSettings = Pick<MaterialInput,
  | 'id' | 'name' | 'layer' | 'alphaMode' | 'alphaCutoff' | 'opacity' | 'doubleSided' | 'unlit'
  | 'clearcoatRoughness' | 'emissiveIntensity' | 'ior' | 'transmission' | 'thickness' | 'dispersion' | 'absorption'
  | 'normalStrength' | 'aoStrength' | 'cavityDarken' | 'anisotropy' | 'anisoMode' | 'anisoAngle' | 'sss' | 'wind' | 'windFreq'
  | 'extensions' | 'extras'>;

/** What a `defineMaterial()` builder returns: expressions for the channels, plus any plain material setting. */
export interface MaterialChannelsInput extends Omit<MaterialSettings, 'transmission'> {
  color?: ExprInput;
  roughness?: ExprInput;
  metallic?: ExprInput;
  /** Bumps the shading normal, in metres. */
  height?: ExprInput;
  emissive?: ExprInput;
  clearcoat?: ExprInput;
  ao?: ExprInput;
  sheen?: ExprInput;
  transmission?: ExprInput;
}

export interface NormalizedMaterialChannels {
  color: Expr;
  roughness: Expr;
  metallic: Expr;
  height: Expr;
  emissive: Expr;
  clearcoat: Expr;
  ao?: Expr;
  sheen?: Expr;
  transmission?: Expr;
}

export interface FieldEvalInputs {
  pos?: Vec3Input;
  position?: Vec3Input;
  normal?: Vec3Input;
  uv?: Vec2Input;
  time?: number;
  curvature?: number;
  cavity?: number;
  thickness?: number;
  viewDir?: Vec3Input;
  cameraPos?: Vec3Input;
  uniforms?: Record<string, number | readonly number[] | boolean>;
}

export interface MaterialSample {
  color: Vec3;
  roughness: number;
  metallic: number;
  height: number;
  emissive: Vec3;
  clearcoat: number;
  ao?: number;
  sheen?: number;
  transmission?: number;
}

export interface Std140FieldLayout {
  name: string;
  type: FieldType;
  offset: number;
  floatOffset: number;
  size: number;
  align: number;
  components: number;
}

export interface FieldUniformLayoutStd140 {
  fields: Std140FieldLayout[];
  byName: Record<string, Std140FieldLayout>;
  byteLength: number;
  floatCount: number;
  alignment: number;
}

export interface HoistBakeSlice {
  sliceIndex: number;
  fnName: string;
  channels: string[];
  candidates: HoistCandidate[];
}

export interface HoistBakeResult {
  wgsl: string;
  fnName: string;
  isFullyStatic: boolean;
  staticChannels: string[];
  dynamicChannels: string[];
  hoistCandidates: HoistCandidate[];
  slices: HoistBakeSlice[];
  sliceCount: number;
  usedHelpers: string[];
}

export interface FieldUniformDesc {
  name: string;
  type: FieldType;
  defaultValue: number | number[] | boolean;
}

export interface HoistCandidate {
  id: string;
  key: string;
  tempVar: string;
  channel: string | null;
  type: FieldType;
  op: string;
  estimatedCost: number;
  isDynamic: boolean;
  bakeTarget: string;
  channelsRequired: number;
  sourceTag: SourceTag | null;
  sourceTags: SourceTag[];
  reason: string;
}

export interface FieldOptimizationReport {
  totalEstimatedCost: number;
  staticCost: number;
  dynamicCost: number;
  isDynamic: boolean;
  cseDeduplicatedCount: number;
  uniqueNodeCount: number;
  totalEdgeCount: number;
  hoistThreshold: number;
  hoistCandidates: HoistCandidate[];
  recommendedBakeSlices: number;
  sourceTags: SourceTag[];
}

export interface CompileFieldOptions {
  fnName?: string;
  hoistThreshold?: number;
  inputMode?: 'struct' | 'posOnly';
}

export interface MaterialFieldGraph {
  ast: NormalizedMaterialChannels;
  wgsl: string;
  glsl: string;
  cpu: (inputs?: FieldEvalInputs) => MaterialSample;
  uniforms: FieldUniformDesc[];
  uniformLayout: FieldUniformLayoutStd140;
  hasAnalyticalHeightGrad: boolean;
  heightGradFn: string | null;
  extendedChannels?: string[];
  isDynamic: boolean;
  estimatedCost: number;
  hoistCandidates: HoistCandidate[];
  sourceTags: SourceTag[];
  optimizationReport: FieldOptimizationReport;
  usedInputs: FieldInputName[];
  usedHelpers: string[];
  hash: string;
}

export interface DefineMaterialOptions extends MaterialSettings, Pick<CompileFieldOptions, 'fnName' | 'hoistThreshold'> {
  sourceTag?: string | SourceTag;
  file?: string | null;
  line?: number | null;
}

/** Programmable PBR material descriptor compiled to WGSL + GLSL 300 es + CPU JS. */
export interface MaterialDesc extends MaterialSettings {
  kind: 'MaterialDesc';
  id: string;
  name: string;
  /** The channels below are one sample of the graph, for whatever needs a plain value. The shader runs the graph itself. */
  color: Vec3;
  roughness: number;
  metallic: number;
  height: number;
  clearcoat: number;
  emissive: Vec3;
  uniforms: Record<string, number | number[] | boolean>;
  isDynamic: boolean;
  estimatedCost: number;
  sourceTag: SourceTag;
  hash: string;
  fieldGraph: MaterialFieldGraph;
}

export interface CompiledSdf {
  /** Evaluate signed distance at `(x, y, z, t?)` or `([x, y, z], t?)`. Negative inside. */
  eval(x: number | Vec3Input, y?: number, z?: number, t?: number): number;
  gradient(x: number | Vec3Input, y?: number, z?: number, eps?: number, t?: number): Vec3;
  normal(x: number | Vec3Input, y?: number, z?: number, eps?: number, t?: number): Vec3;
  curvature(x: number | Vec3Input, y?: number, z?: number, eps?: number, t?: number): number;
  ao(x: number | Vec3Input, y?: number, z?: number, steps?: number, stepSize?: number, t?: number): number;
  wgsl: string;
  glsl: string;
  ast: Expr;
  isDynamic: boolean;
  estimatedCost: number;
  hoistCandidates: HoistCandidate[];
  sourceTags: SourceTag[];
  optimizationReport: FieldOptimizationReport;
  hash: string;
}

/** Single-parameter field builder callback `(ctx) => ...` (contextually typed under strict `tsc`). */
export type FieldBuilderFn<R = Expr | MaterialChannelsInput> = (ctx: FieldBuilderContext) => R;
/** Two-parameter field builder callback `(pos, ctx) => ...`. */
export type FieldPosBuilderFn<R = Expr | MaterialChannelsInput> = (p: Expr, ctx: FieldBuilderContext) => R;
export declare function compileSdfCpu(sdfBuilderFn: FieldBuilderFn<Expr> | Expr, opts?: CompileFieldOptions): CompiledSdf;
export declare function compileSdfCpu(sdfBuilderFn: FieldPosBuilderFn<Expr>, opts?: CompileFieldOptions): CompiledSdf;

export interface Std430StructFieldLayout {
  name: string;
  type: FieldType | 'u32' | 'i32';
  offset: number;
  size: number;
  align: number;
}

export interface Std430StructLayout {
  fields: Std430StructFieldLayout[];
  byName: Record<string, Std430StructFieldLayout>;
  byteStride: number;
  alignment: number;
}

export interface CompiledComputeGraph {
  id: string;
  passes: Array<{
    name: string;
    kind: 'map' | 'reduce' | 'prefixSum' | 'compact' | 'radixSort';
    wgsl: string;
    entryPoint: string;
    workgroupSize: number;
    storageBindings: number;
    indirect?: boolean;
  }>;
  packedSlab: boolean;
  fusedCount: number;
  hash: string;
}

/** Define a live programmable PBR material executing on WebGPU, WebGL 2, and CPU software renderer. */
export declare function defineMaterial(builderFn: FieldBuilderFn<MaterialChannelsInput> | MaterialChannelsInput, opts?: DefineMaterialOptions): MaterialDesc;
export declare function defineMaterial(builderFn: FieldPosBuilderFn<MaterialChannelsInput>, opts?: DefineMaterialOptions): MaterialDesc;
export declare function defineMaterial(name: string, builderFn: FieldBuilderFn<MaterialChannelsInput> | MaterialChannelsInput, opts?: DefineMaterialOptions): MaterialDesc;
export declare function defineMaterial(name: string, builderFn: FieldPosBuilderFn<MaterialChannelsInput>, opts?: DefineMaterialOptions): MaterialDesc;
