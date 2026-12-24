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
  | 'cameraPos'
  | 'tangent'
  | 'uv1'
  | 'localPos'
  | 'vertexScalar'
  | 'sceneAO'
  | 'contactProximity'
  | 'rainShelter';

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
  /** Screen-space derivative sum `|d/dx| + |d/dy|` in fragment stage (`0` in vertex / CPU unless `derivativeFootprint` is supplied). */
  fwidth(): Expr;
  /** Screen-space X partial derivative in fragment stage (`0` in vertex / CPU unless `derivativeFootprint` is supplied). */
  dpdx(): Expr;
  /** Screen-space Y partial derivative in fragment stage (`0` in vertex / CPU unless `derivativeFootprint` is supplied). */
  dpdy(): Expr;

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

export type DisplacementSpace = 'local' | 'world';
export type DisplacedVertexPass = 'pbr' | 'depth' | 'vsm' | 'shadow' | 'pick' | 'visbuffer';
/** Opt-in relief shading mode on `defineMaterial()` surfaces with `height` (`'none'` default in 1.x; `'pom'` enables Parallax Occlusion Mapping with sun self-shadowing). */
export type ReliefMode = 'none' | 'pom';

/** Mutable scoped Region-SSA variable created by `Var(initVal)` inside a `defineMaterial` / `compileVertexField` builder. */
export interface VarExpr extends Expr {
  assign(val: ExprInput): VarExpr;
  addAssign(val: ExprInput): VarExpr;
  subAssign(val: ExprInput): VarExpr;
  mulAssign(val: ExprInput): VarExpr;
  divAssign(val: ExprInput): VarExpr;
}

/** Integer loop counter expression passed to `Loop(count, (i) => ...)` callbacks. */
export interface LoopIndexExpr extends Expr {
  toFloat(): Expr;
}

/** Chainable branch handle returned by `If(cond, () => ...)`. */
export interface IfChain {
  ElseIf(cond: ExprInput, bodyFn: () => void): IfChain;
  Else(bodyFn: () => void): void;
}

export interface TextureSampleOptions {
  texture?: string;
  sampler?: string;
  /** Optional integer/float array layer index when sampling a `'2d-array'` texture. */
  layer?: ExprInput;
  /** Optional explicit mip level (`textureSampleLevel` / `textureLod`); uniformity-free inside `If`/`Loop`. */
  level?: ExprInput;
  /** Optional explicit `[ddx, ddy]` screen-space coordinate derivatives (`textureSampleGrad` / `textureGrad`); uniformity-free inside `If`/`Loop`. */
  grad?: readonly [ExprInput, ExprInput];
  /** Optional explicit texture dimension override (`'2d' | '2d-array' | '3d' | 'cube'`). */
  dimension?: '2d' | '2d-array' | '3d' | 'cube';
}

export interface TextureLoadOptions {
  texture?: string;
  /** Optional integer/float array layer index when fetching from a `'2d-array'` texture. */
  layer?: ExprInput;
  /** Optional explicit integer mip level (default `0`). */
  level?: ExprInput;
  /** Optional explicit texture dimension override (`'2d' | '2d-array' | '3d'`). */
  dimension?: '2d' | '2d-array' | '3d';
}

/** External GPU texture binding descriptor for `defineMaterial({ textures })` bound in `@group(2)`. */
export interface ExternalMaterialTextureDesc {
  dimension?: '2d' | '2d-array' | '3d' | 'cube';
  sampleType?: 'float' | 'unfilterable-float';
  source?: unknown;
  srgb?: boolean;
  wrapS?: number;
  wrapT?: number;
  view?: unknown;
  texture?: unknown;
  sampler?: unknown;
  samplerName?: string;
}

/** Loop iteration handle passed to `Loop(count, ({ i, Break, Continue }) => ...)` callbacks. */
export interface LoopCallbackArg {
  readonly i: LoopIndexExpr;
  readonly index: LoopIndexExpr;
  Break(): void;
  Continue(): void;
}

export interface LoopOptions {
  count?: number | ExprInput;
  maxIterations?: number;
  clampIterations?: boolean;
}

export interface VertexEvalInputs extends FieldEvalInputs {
  tangent?: readonly [number, number, number, number];
  prevTime?: number;
  instanceId?: number;
  vertexColor?: readonly [number, number, number, number];
  sampleTexture?: (texture: string, u: number, v: number, w?: number, lod?: number) => readonly number[];
  loadTexture?: (texture: string, x: number, y: number, zOrLayer?: number, level?: number) => readonly number[];
}

export interface VertexEvalResult {
  positionOffset: Vec3;
  vertexNormal: Vec3;
  prevPositionOffset: Vec3;
  maxDisplacement: number;
}

export interface CompiledVertexField {
  hasVertexStage: boolean;
  hasSurfaceStage: boolean;
  hasControlFlow: boolean;
  hasPom?: boolean;
  /** Derived `[minHeight, maxHeight]` for the declared uniform values. */
  heightRange?: readonly [number, number] | null;
  /** The same range for other uniform values; uniforms left out keep their declared value. */
  heightRangeAt?: ((uniforms?: Record<string, unknown> | null) => readonly [number, number]) | null;
  displacementSpace: DisplacementSpace;
  maxDisplacement: number;
  maxDisplacementSource: 'explicit' | 'interval-arithmetic' | 'interval' | 'zero' | 'unbounded-fallback' | 'fallback';
  autoDerivedNormal: boolean;
  usesAnalyticalAd: boolean;
  usesTime: boolean;
  usedInputs: string[];
  usedUniforms: FieldUniformDesc[];
  texturesUsed: Array<{ texture: string; sampler: string | null; dimension?: string }>;
  hoistedNonUniformTextureIds: number[];
  diagnostics: Array<{ level: string; code: string; message: string }>;
  wgsl: string;
  wgslVertex: string;
  glsl: string;
  evalVertexCpu: (inputs?: VertexEvalInputs) => VertexEvalResult;
  evalSurfaceCpu: (inputs?: VertexEvalInputs) => Partial<MaterialSample> & Record<string, unknown>;
}

export interface BuildDisplacedVertexWgslOptions {
  pass?: DisplacedVertexPass;
  includeFragment?: boolean;
}

/** Maximum legal iteration ceiling enforced by `Loop()` to prevent GPU TDR timeouts. */
export declare const MAX_LOOP_ITERATIONS: 256;

/** What the callbacks of `defineMaterial()`, `compileVertexField()`, and `compileSdfCpu()` get: the inputs of the surface/vertex, control flow, and every maths function. */
export interface FieldBuilderContext {
  /** World-space surface/vertex position (reconstructed across 256 m RTE origin shifts; Float32-accurate to ~10 km). */
  readonly pos: Expr;
  /** Alias for `pos`. */
  readonly position: Expr;
  readonly normal: Expr;
  readonly uv: Expr;
  readonly time: Expr;
  readonly curvature: Expr;
  readonly cavity: Expr;
  readonly thickness: Expr;
  readonly viewDir: Expr;
  /** World-space camera position (reconstructed across 256 m RTE origin shifts; Float32-accurate to ~10 km). */
  readonly cameraPos: Expr;
  readonly tangent: Expr;
  readonly worldTan: Expr;
  readonly uv1: Expr;
  /** Vertex position in mesh / skinned model-space (post-morph and post-skinning, prior to object-to-world transform — NOT joint-local). */
  readonly localPos: Expr;
  /** Per-vertex scalar channel (from `preSkin` `norm.w` on WebGPU; `0.0` fallback on non-pre-skinned, WebGL 2, and Software). */
  readonly vertexScalar: Expr;
  /** Per-vertex baked hemisphere ambient occlusion in `[0, 1]` (`1.0` open/unbaked, `0.0` occluded). */
  readonly sceneAO: Expr;
  /** Per-vertex distance in metres to nearest solid static surface, clamped to `[0, 1]` (`0.0` touching, `1.0` `>= 1 m` or unbaked; excludes plants/foliage). */
  readonly contactProximity: Expr;
  /** Per-vertex overhead rain shelter mask in `[0, 1]` (`0.0` exposed/unbaked, `1.0` sheltered under roof/overhang). */
  readonly rainShelter: Expr;
  readonly prevTime: Expr;
  readonly instanceId: Expr;
  readonly vertexColor: Expr;
  /** Declare a mutable Region-SSA variable inside `defineMaterial()` / `compileVertexField()`. */
  Var(initVal: ExprInput, name?: string): VarExpr;
  /** Scoped structured branch (`If(cond, () => ...).ElseIf(...).Else(...)`). */
  If(cond: ExprInput, thenFn: () => void): IfChain;
  /** TDR-guarded bounded loop (`count <= MAX_LOOP_ITERATIONS = 256`). */
  Loop(countOrOpts: number | ExprInput | LoopOptions, bodyFn: (loop: LoopCallbackArg) => void): void;
  Loop(count: number | ExprInput, opts: LoopOptions, bodyFn: (loop: LoopCallbackArg) => void): void;
  /** Exit the innermost `Loop()`. */
  Break(): void;
  /** Advance to the next iteration of the innermost `Loop()`. */
  Continue(): void;
  /** Cast a loop index or scalar expression to `f32`. */
  toFloat(x: ExprInput): Expr;
  /** Uniformity-safe texture sample (auto-hoists `dpdx`/`dpdy` + `textureSampleGrad` inside `If`/`Loop`, or uses explicit `level`/`grad`). */
  sampleTexture(uv: ExprInput, opts?: TextureSampleOptions): Expr;
  textureSample(uv: ExprInput, opts?: TextureSampleOptions): Expr;
  /** Exact integer texel fetch (`textureLoad` / `texelFetch`), uniformity-free with zero extra sampler slots. */
  loadTexture(coord: ExprInput, opts?: TextureLoadOptions): Expr;
  noise2D(p: ExprInput): Expr;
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
  /** Screen-space derivative sum `|d/dx| + |d/dy|` in fragment stage (`0` in vertex / CPU unless `derivativeFootprint` is supplied). */
  fwidth(x: ExprInput): Expr;
  /** Screen-space X partial derivative in fragment stage (`0` in vertex / CPU unless `derivativeFootprint` is supplied). */
  dpdx(x: ExprInput): Expr;
  /** Screen-space Y partial derivative in fragment stage (`0` in vertex / CPU unless `derivativeFootprint` is supplied). */
  dpdy(x: ExprInput): Expr;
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
  | 'normalStrength' | 'aoStrength' | 'cavityDarken' | 'anisotropy' | 'anisoMode' | 'anisoAngle' | 'sss' | 'ssss' | 'ssssRadius' | 'ssssStrength' | 'stencil' | 'wind' | 'windFreq'
  | 'extensions' | 'extras'>;

/** What a `defineMaterial()` builder returns: expressions for surface/vertex channels, plus any plain material setting. */
export interface MaterialChannelsInput extends Omit<MaterialSettings, 'transmission' | 'thickness' | 'clearcoatRoughness' | 'sss'> {
  color?: ExprInput;
  roughness?: ExprInput;
  metallic?: ExprInput;
  /** Bumps the shading normal. Uses legacy `0.35` slope strength by default (`heightUnits: 'normalized'`) in 1.x; set `heightUnits: 'metres'` for exact physical slope (`dh/dx = 1` tilts `45°`). */
  height?: ExprInput;
  emissive?: ExprInput;
  clearcoat?: ExprInput;
  clearcoatRoughness?: ExprInput;
  /** Per-pixel clearcoat index of refraction (`1.0..3.0`, default `1.5`, e.g. `1.333` for water/tear film). */
  clearcoatIor?: ExprInput;
  /** Per-pixel clearcoat surface normal (`vec3`, in `normalSpace` — default tangent-space `(0, 0, 1)`). */
  clearcoatNormal?: ExprInput;
  /** Per-pixel optical/dermal thickness (`f32`, overrides vertex `attr.w` in SSSS thin-tissue transmission). */
  thickness?: ExprInput;
  specular?: ExprInput;
  sheenColor?: ExprInput;
  sheenRoughness?: ExprInput;
  sss?: ExprInput;
  /** Optional surface normal vector (`vec3`, in `normalSpace` — default tangent-space `(0, 0, 1)`). */
  normal?: ExprInput;
  /** Coordinate space for `normal` and `clearcoatNormal` channels (`'tangent'` default, or `'world'`). */
  normalSpace?: 'tangent' | 'world';
  /** Units for `height` bump slope (`'normalized'` default applies legacy `0.35` slope strength in 1.x; `'metres'` applies exact physical slope where `dh/dx = 1` tilts `45°`). */
  heightUnits?: 'normalized' | 'metres';
  ao?: ExprInput;
  sheen?: ExprInput;
  transmission?: ExprInput;
  /** Programmable vertex position displacement offset (`vec3`, local or world space). */
  positionOffset?: ExprInput;
  /** Explicit displaced vertex normal (`vec3`; omitted -> auto-derived via forward-mode AD Jacobian). */
  vertexNormal?: ExprInput;
  /** Conservative maximum displacement radius in metres for frustum/shadow bounds inflation (omitted -> derived via interval arithmetic). */
  maxDisplacement?: number;
  /** Coordinate space for `positionOffset` (`'local'` default, or `'world'`). */
  displacementSpace?: DisplacementSpace;
  /** Opt-in procedural pattern band-limiting for `noise`, `fbm`, `ridged`, `voronoi`, and `checker` (off by default in 1.x; measures pixel footprint once at the top of the fragment shader and folds lost `height` bump detail into `roughness`). */
  bandLimit?: boolean;
  /** Opt-in relief shading (`'none'` default in 1.x; `'pom'` ray-marches into `height` with sun self-shadowing using pre-shift screen derivatives across WebGPU, WebGL 2, and Software, auto-enables `bandLimit`, and stays out of depth prepass without writing `frag_depth`). */
  relief?: ReliefMode;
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
  thickness?: Expr;
  clearcoatRoughness?: Expr;
  clearcoatIor?: Expr;
  clearcoatNormal?: Expr;
  specular?: Expr;
  sheenColor?: Expr;
  sheenRoughness?: Expr;
  sss?: Expr;
  normal?: Expr;
}

export interface FieldEvalInputs {
  pos?: Vec3Input;
  position?: Vec3Input;
  normal?: Vec3Input;
  uv?: Vec2Input;
  uv1?: Vec2Input;
  tangent?: readonly [number, number, number, number] | Vec4;
  worldTan?: readonly [number, number, number, number] | Vec4;
  /** Vertex position in mesh / skinned model-space (post-morph and post-skinning, prior to object-to-world transform — NOT joint-local). */
  localPos?: Vec3Input;
  /** Per-vertex scalar channel (default `0`). */
  vertexScalar?: number;
  /** Per-vertex baked hemisphere ambient occlusion in `[0, 1]` (default `1`). */
  sceneAO?: number;
  /** Per-vertex distance to nearest solid surface in `[0, 1]` metres (default `1`). */
  contactProximity?: number;
  /** Per-vertex overhead rain shelter mask in `[0, 1]` (default `0`). */
  rainShelter?: number;
  time?: number;
  curvature?: number;
  cavity?: number;
  thickness?: number;
  viewDir?: Vec3Input;
  cameraPos?: Vec3Input;
  uniforms?: Record<string, number | readonly number[] | boolean>;
  /** Optional CPU texture sampler callback `(texture, u, v, wOrLayer?, lod?) => [r, g, b, a]`. */
  sampleTexture?: (texture: string, u: number, v: number, w?: number, lod?: number) => readonly number[];
  /** Optional CPU exact integer texel fetch callback `(texture, x, y, zOrLayer?, level?) => [r, g, b, a]`. */
  loadTexture?: (texture: string, x: number, y: number, zOrLayer?: number, level?: number) => readonly number[];
  /** Optional CPU footprint value returned by `fwidth`/`dpdx`/`dpdy` (default `0` / zero vector). */
  derivativeFootprint?: number | readonly number[];
  /** Optional per-component world-position pixel footprint `[dx, dy, dz]` used when `bandLimit: true` (computed automatically on WebGPU, WebGL 2, and `renderSoftware`). */
  dpPos?: number | Vec3Input;
  /** Optional per-component UV pixel footprint `[du, dv]` used when `bandLimit: true` (computed automatically on WebGPU, WebGL 2, and `renderSoftware`). */
  dpUv?: number | Vec2Input;
  /** Optional per-component model-space position pixel footprint `[dx, dy, dz]` used when `bandLimit: true` (computed automatically on WebGPU, WebGL 2, and `renderSoftware`). */
  dpLocalPos?: number | Vec3Input;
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
  thickness?: number;
  clearcoatRoughness?: number;
  clearcoatIor?: number;
  clearcoatNormal?: Vec3;
  specular?: number;
  sheenColor?: Vec3;
  sheenRoughness?: number;
  sss?: number;
  normal?: Vec3;
}

export interface Std140FieldLayout {
  name: string;
  type: FieldType;
  offset: number;
  floatOffset: number;
  size: number;
  align: number;
  components: number;
  width?: number;
  defaultValue?: number | number[] | boolean;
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
  /** Opt-in procedural pattern band-limiting (`false` by default in 1.x). */
  bandLimit?: boolean;
  /** Opt-in relief shading (`'none'` default in 1.x; `'pom'` enables Parallax Occlusion Mapping with self-shadowing). */
  relief?: ReliefMode;
  /** World-space bump amplitude scale (`normalStrength * 0.35`) used when converting lost bump variance into `roughness`. */
  bumpScale?: number;
}

export interface MaterialFieldGraph {
  ast: NormalizedMaterialChannels | null;
  wgsl: string;
  wgslVertex?: string;
  wgslVertexModule?: string;
  glsl: string;
  cpu: (inputs?: FieldEvalInputs) => MaterialSample | (Partial<MaterialSample> & Record<string, unknown>);
  uniforms: FieldUniformDesc[];
  uniformLayout: FieldUniformLayoutStd140;
  /** True when `height` is analytically differentiable w.r.t. `pos` (only `pos` plus spatially-constant inputs/uniforms); mixed `uv`/`localPos` heights fall back to screen-space surface gradients so detail is never dropped. */
  hasAnalyticalHeightGrad: boolean;
  heightGradFn: string | null;
  extendedChannels?: string[];
  hasThickness?: boolean;
  hasClearcoatIor?: boolean;
  hasClearcoatNormal?: boolean;
  hasNormal?: boolean;
  hasSss?: boolean;
  hasClearcoatRoughness?: boolean;
  /** Coordinate space of `normal` and `clearcoatNormal` outputs (`'tangent'` default, or `'world'`). */
  normalSpace?: 'tangent' | 'world';
  /** Units for `height` bump slope (`'normalized'` default applies legacy `0.35` slope strength in 1.x; `'metres'` applies exact physical slope). */
  heightUnits?: 'normalized' | 'metres';
  hasVertexStage?: boolean;
  hasSurfaceStage?: boolean;
  hasControlFlow?: boolean;
  displacementSpace?: DisplacementSpace;
  maxDisplacement?: number;
  maxDisplacementSource?: 'explicit' | 'interval-arithmetic' | 'interval' | 'zero' | 'unbounded-fallback' | 'fallback';
  autoDerivedNormal?: boolean;
  usesAnalyticalAd?: boolean;
  evalVertexCpu?: (inputs?: VertexEvalInputs) => VertexEvalResult;
  evalSurfaceCpu?: (inputs?: VertexEvalInputs) => Partial<MaterialSample> & Record<string, unknown>;
  vertexCompiled?: CompiledVertexField;
  texturesUsed?: Array<{ texture: string; sampler: string | null; dimension?: string }>;
  /** External `@group(2)` textures declared on `defineMaterial({ textures })`. */
  textures?: Record<string, ExternalMaterialTextureDesc>;
  hoistedNonUniformTextureIds?: number[];
  diagnostics?: Array<{ level: string; code: string; message: string }>;
  isDynamic: boolean;
  estimatedCost: number;
  hoistCandidates: HoistCandidate[];
  sourceTags: SourceTag[];
  /** True when opt-in procedural pattern band-limiting (`bandLimit: true`) is active on this graph. */
  bandLimit?: boolean;
  /** Opt-in relief shading mode (`'none'` default, or `'pom'`). */
  relief?: ReliefMode;
  /** True when POM ray-marching is active (`relief === 'pom'` with non-constant `height`). */
  hasPom?: boolean;
  /** Derived `[minHeight, maxHeight]` interval for POM ray-marching, for the declared uniform values. */
  heightRange?: readonly [number, number] | null;
  /** The same range for other uniform values; uniforms left out keep their declared value. */
  heightRangeAt?: ((uniforms?: Record<string, unknown> | null) => readonly [number, number]) | null;
  /** Lightweight CPU height-only evaluator used by Software POM ray-marching. */
  heightCpu?: ((inputs?: FieldEvalInputs) => number) | null;
  optimizationReport: FieldOptimizationReport | null;
  usedInputs: Array<FieldInputName | string>;
  usedHelpers: string[];
  hash: string;
}

export interface DefineMaterialOptions extends MaterialSettings, Pick<CompileFieldOptions, 'fnName' | 'hoistThreshold' | 'bandLimit' | 'relief'> {
  sourceTag?: string | SourceTag;
  file?: string | null;
  line?: number | null;
  /** Coordinate space for `normal` and `clearcoatNormal` field outputs (`'tangent'` default, or `'world'`). */
  normalSpace?: 'tangent' | 'world';
  /** Units for `height` bump slope (`'normalized'` default applies legacy `0.35` slope strength in 1.x; `'metres'` applies exact physical slope where `dh/dx = 1` tilts `45°`). */
  heightUnits?: 'normalized' | 'metres';
  /** Clearcoat index of refraction (`1.0..3.0`, default `1.5`). */
  clearcoatIor?: number;
  /** Opt-in frequency band-limiting for procedural `noise`, `fbm`, `ridged`, `voronoi`, and `checker` patterns (off by default in 1.x; measures pixel footprint once at the top of the fragment shader, preserves exact analytical AD bump, and transfers lost `height` bump detail to `roughness`). */
  bandLimit?: boolean;
  /** Opt-in close-up relief shading (`'none'` default in 1.x; `'pom'` enables Parallax Occlusion Mapping + sun self-shadowing using pre-shift derivatives, auto-enables `bandLimit`, and excludes the material from depth prepass without writing `frag_depth`). */
  relief?: ReliefMode;
  /** Optional external 2D/3D/cube GPU textures bound in `@group(2)` alongside `u_g4f` uniforms (obeys WebGPU 1.0 `<= 16` sampled textures/stage). */
  textures?: Record<string, ExternalMaterialTextureDesc>;
}

/** Programmable PBR material descriptor compiled to WGSL + GLSL 300 es + CPU JS. */
export interface MaterialDesc extends MaterialSettings {
  kind: 'MaterialDesc';
  id: string;
  name: string;
  /** Coordinate space for `normal` and `clearcoatNormal` field outputs (`'tangent'` default, or `'world'`). */
  normalSpace?: 'tangent' | 'world';
  /** Units for `height` bump slope (`'normalized'` default applies legacy `0.35` slope strength in 1.x; `'metres'` applies exact physical slope). */
  heightUnits?: 'normalized' | 'metres';
  /** Clearcoat index of refraction (`1.0..3.0`, default `1.5`). */
  clearcoatIor?: number;
  /** The channels below are one sample of the graph, for whatever needs a plain value. The shader runs the graph itself. */
  color: Vec3;
  roughness: number;
  metallic: number;
  height: number;
  clearcoat: number;
  emissive: Vec3;
  uniforms: Record<string, number | number[] | boolean>;
  /** True when opt-in procedural pattern band-limiting (`bandLimit: true`) is enabled on this material. */
  bandLimit?: boolean;
  /** Opt-in relief shading mode (`'pom'` when Parallax Occlusion Mapping is enabled). */
  relief?: ReliefMode;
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

export declare const sceneAO: Expr;
export declare const contactProximity: Expr;
export declare const rainShelter: Expr;

/** Define a live programmable PBR (and optional vertex-displaced / control-flow) material executing on WebGPU, WebGL 2, and CPU. */
export declare function defineMaterial(builderFn: FieldBuilderFn<MaterialChannelsInput> | MaterialChannelsInput, opts?: DefineMaterialOptions): MaterialDesc;
export declare function defineMaterial(builderFn: FieldPosBuilderFn<MaterialChannelsInput>, opts?: DefineMaterialOptions): MaterialDesc;
export declare function defineMaterial(name: string, builderFn: FieldBuilderFn<MaterialChannelsInput> | MaterialChannelsInput, opts?: DefineMaterialOptions): MaterialDesc;
export declare function defineMaterial(name: string, builderFn: FieldPosBuilderFn<MaterialChannelsInput>, opts?: DefineMaterialOptions): MaterialDesc;

/** Compile a programmable vertex + Region-SSA control-flow FieldGraph to WGSL, GLSL 300 es, and Float64 CPU JS. */
export declare function compileVertexField(
  builderFn: FieldBuilderFn<MaterialChannelsInput>,
  opts?: { maxLoopIterations?: number; clampLoops?: boolean; bandLimit?: boolean; relief?: ReliefMode; bumpScale?: number },
): CompiledVertexField;

/** Emit a standalone baseline WebGPU 1.0 + Naga WGSL geometry pass (`'pbr' | 'depth' | 'vsm' | 'shadow' | 'pick' | 'visbuffer'`) for a vertex-displaced FieldGraph. */
export declare function buildDisplacedVertexWgsl(
  compiledOrMat: CompiledVertexField | MaterialFieldGraph | MaterialDesc,
  opts?: BuildDisplacedVertexWgslOptions,
): string;
