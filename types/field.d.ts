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

export interface FbmOptions {
  octaves?: number;
  lacunarity?: number;
  gain?: number;
}

export interface UniformOptions {
  isDynamic?: boolean;
  static?: boolean;
}

export declare const TYPES: Readonly<{
  f32: 'f32';
  vec2: 'vec2';
  vec3: 'vec3';
  vec4: 'vec4';
  bool: 'bool';
}>;

export declare const TYPE_WIDTH: Readonly<{
  f32: 1;
  vec2: 2;
  vec3: 3;
  vec4: 4;
  bool: 1;
}>;

export declare const DYNAMIC_INPUTS: Set<FieldInputName>;
export declare const INPUT_TYPES: Readonly<Record<FieldInputName, FieldType>>;
export declare const MATERIAL_CHANNELS: Readonly<Record<'color' | 'roughness' | 'metallic' | 'height' | 'emissive' | 'clearcoat', { type: FieldType; defaultExpr(): Expr }>>;

/** Convert a single IEC 61966-2-1 sRGB component `[0..1]` to linear light. */
export declare function srgbToLinear(c: number): number;
/** Convert a single linear light component `[0..1]` to sRGB `[0..1]`. */
export declare function linearToSrgb(c: number): number;
export declare function fmtFloat(n: number): string;

/** Typed mathematical field AST node with fluent chainable operations and swizzles. */
export declare class Expr {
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

  constructor(op: string, type: FieldType, args?: readonly Expr[], value?: unknown, meta?: { sourceTag?: SourceTag | null });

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

  noise3D(): Expr;
  /** Multi-octave fractional Brownian motion returning `[0, 1]`. */
  fbm(octaves?: number | FbmOptions, lacunarity?: number, gain?: number): Expr;
  /** Ridged multifractal noise returning `[0, 1]`. */
  ridged(octaves?: number | FbmOptions, lacunarity?: number, gain?: number): Expr;
  /** 3D cellular Voronoi distance field returning `[0, 1]`. */
  voronoi(): Expr;
  checker(): Expr;
  repeat(c: ExprInput): Expr;
}

export declare function asExpr(v: ExprInput): Expr;
export declare function splatTo(expr: ExprInput, targetType: FieldType): Expr;
export declare function float(v: number | Expr): Expr;
export declare function vec2(...args: ExprInput[]): Expr;
export declare function vec3(...args: ExprInput[]): Expr;
export declare function vec4(...args: ExprInput[]): Expr;
/**
 * A colour as linear vec3. Strings are sRGB ('#rrggbb', CSS names, 'rgb()', 'hsl()'); arrays and numbers follow `parseColorLinear`
 * in core. Three arguments are linear channels. Throws when the value is not a colour.
 */
export declare function color(value: string | number | Expr | readonly ExprInput[]): Expr;
export declare function color(r: ExprInput, g: ExprInput, b: ExprInput): Expr;
export declare function input(name: string, type?: FieldType): Expr;
/** A value to change later with `viewer.setUniform()`. A number or array alone gives the default and the type: `uniform('tide', 0.5)`. */
export declare function uniform(name: string, defaultValue: number | readonly number[]): Expr;
export declare function uniform(name: string, type?: FieldType, defaultValue?: number | readonly number[] | null, opts?: UniformOptions): Expr;

export declare const pos: Expr;
export declare const position: Expr;
export declare const normal: Expr;
export declare const uv: Expr;
export declare const time: Expr;
export declare const curvature: Expr;
export declare const cavity: Expr;
export declare const thickness: Expr;
export declare const viewDir: Expr;
export declare const cameraPos: Expr;

export declare function tag(expr: ExprInput, label: string | SourceTag, file?: string | null, line?: number | null): Expr;
export declare function add(a: ExprInput, b: ExprInput): Expr;
export declare function sub(a: ExprInput, b: ExprInput): Expr;
export declare function mul(a: ExprInput, b: ExprInput): Expr;
export declare function div(a: ExprInput, b: ExprInput): Expr;
export declare function neg(a: ExprInput): Expr;
export declare function mod(a: ExprInput, b: ExprInput): Expr;
export declare function pow(a: ExprInput, b: ExprInput): Expr;
export declare function sqrt(a: ExprInput): Expr;
export declare function abs(a: ExprInput): Expr;
export declare function min(a: ExprInput, b: ExprInput): Expr;
export declare function max(a: ExprInput, b: ExprInput): Expr;
export declare function clamp(x: ExprInput, lo: ExprInput, hi: ExprInput): Expr;
export declare function saturate(x: ExprInput): Expr;
export declare function mix(a: ExprInput, b: ExprInput, t: ExprInput): Expr;
export declare function smoothstep(edge0: ExprInput, edge1: ExprInput, x: ExprInput): Expr;
export declare function step(edge: ExprInput, x: ExprInput): Expr;
export declare function fract(x: ExprInput): Expr;
export declare function floor(x: ExprInput): Expr;
export declare function ceil(x: ExprInput): Expr;
export declare function round(x: ExprInput): Expr;
export declare function sign(x: ExprInput): Expr;
export declare function sin(x: ExprInput): Expr;
export declare function cos(x: ExprInput): Expr;
export declare function tan(x: ExprInput): Expr;
export declare function asin(x: ExprInput): Expr;
export declare function acos(x: ExprInput): Expr;
export declare function atan(x: ExprInput): Expr;
export declare function atan2(y: ExprInput, x: ExprInput): Expr;
export declare function exp(x: ExprInput): Expr;
export declare function log(x: ExprInput): Expr;
export declare function dot(a: ExprInput, b: ExprInput): Expr;
export declare function cross(a: ExprInput, b: ExprInput): Expr;
export declare function normalize(a: ExprInput): Expr;
export declare function length(a: ExprInput): Expr;
export declare function distance(a: ExprInput, b: ExprInput): Expr;
export declare function reflect(i: ExprInput, n: ExprInput): Expr;
export declare function lt(a: ExprInput, b: ExprInput): Expr;
export declare function le(a: ExprInput, b: ExprInput): Expr;
export declare function gt(a: ExprInput, b: ExprInput): Expr;
export declare function ge(a: ExprInput, b: ExprInput): Expr;
export declare function eq(a: ExprInput, b: ExprInput): Expr;
export declare function ne(a: ExprInput, b: ExprInput): Expr;
export declare function select(cond: ExprInput, a: ExprInput, b: ExprInput): Expr;

/** Smooth 3D value noise returning `[0, 1]`. */
export declare function noise3D(p: ExprInput): Expr;
/** Alias of `noise3D`, returning `[0, 1]`. */
export declare const noise: typeof noise3D;
/** Multi-octave 3D fractional Brownian motion returning `[0, 1]`. */
export declare function fbm(p: ExprInput, octaves?: number | FbmOptions, lacunarity?: number, gain?: number): Expr;
/** Multi-octave 3D ridged multifractal noise returning `[0, 1]`. */
export declare function ridged(p: ExprInput, octaves?: number | FbmOptions, lacunarity?: number, gain?: number): Expr;
/** 3D cellular Voronoi distance returning `[0, 1]`. */
export declare function voronoi(p: ExprInput): Expr;
/** 3D procedural checker pattern returning `0` or `1`. */
export declare function checker(p: ExprInput): Expr;

export declare function sdfSphere(p: ExprInput, r?: ExprInput): Expr;
export declare function sdfBox(p: ExprInput, b?: ExprInput): Expr;
export declare function sdfCylinder(p: ExprInput, r?: ExprInput, h?: ExprInput): Expr;
export declare function sdfTorus(p: ExprInput, t?: ExprInput, minorR?: ExprInput): Expr;
export declare function sdfCapsule(p: ExprInput, a?: ExprInput, b?: ExprInput, r?: ExprInput): Expr;
export declare function smoothUnion(a: ExprInput, b: ExprInput, k?: ExprInput): Expr;
export declare function smoothSubtract(a: ExprInput, b: ExprInput, k?: ExprInput): Expr;
export declare function smoothIntersect(a: ExprInput, b: ExprInput, k?: ExprInput): Expr;
export declare function repeat(p: ExprInput, c: ExprInput): Expr;

/** Context object passed to `defineMaterial((ctx) => ...)` and `compileField((ctx) => ...)` callbacks. */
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
  readonly input: typeof input;
  readonly uniform: typeof uniform;
  readonly float: typeof float;
  readonly vec2: typeof vec2;
  readonly vec3: typeof vec3;
  readonly vec4: typeof vec4;
  readonly color: typeof color;
  readonly srgbToLinear: typeof srgbToLinear;
  readonly linearToSrgb: typeof linearToSrgb;
  readonly tag: typeof tag;
  readonly add: typeof add;
  readonly sub: typeof sub;
  readonly mul: typeof mul;
  readonly div: typeof div;
  readonly neg: typeof neg;
  readonly mod: typeof mod;
  readonly pow: typeof pow;
  readonly sqrt: typeof sqrt;
  readonly abs: typeof abs;
  readonly min: typeof min;
  readonly max: typeof max;
  readonly clamp: typeof clamp;
  readonly saturate: typeof saturate;
  readonly mix: typeof mix;
  readonly smoothstep: typeof smoothstep;
  readonly step: typeof step;
  readonly fract: typeof fract;
  readonly floor: typeof floor;
  readonly ceil: typeof ceil;
  readonly round: typeof round;
  readonly sign: typeof sign;
  readonly sin: typeof sin;
  readonly cos: typeof cos;
  readonly tan: typeof tan;
  readonly asin: typeof asin;
  readonly acos: typeof acos;
  readonly atan: typeof atan;
  readonly atan2: typeof atan2;
  readonly exp: typeof exp;
  readonly log: typeof log;
  readonly dot: typeof dot;
  readonly cross: typeof cross;
  readonly normalize: typeof normalize;
  readonly length: typeof length;
  readonly distance: typeof distance;
  readonly reflect: typeof reflect;
  readonly select: typeof select;
  readonly lt: typeof lt;
  readonly le: typeof le;
  readonly gt: typeof gt;
  readonly ge: typeof ge;
  readonly eq: typeof eq;
  readonly ne: typeof ne;
  readonly noise: typeof noise3D;
  readonly noise3D: typeof noise3D;
  readonly fbm: typeof fbm;
  readonly ridged: typeof ridged;
  readonly voronoi: typeof voronoi;
  readonly checker: typeof checker;
  readonly sdfSphere: typeof sdfSphere;
  readonly sdfBox: typeof sdfBox;
  readonly sdfCylinder: typeof sdfCylinder;
  readonly sdfTorus: typeof sdfTorus;
  readonly sdfCapsule: typeof sdfCapsule;
  readonly smoothUnion: typeof smoothUnion;
  readonly smoothSubtract: typeof smoothSubtract;
  readonly smoothIntersect: typeof smoothIntersect;
  readonly repeat: typeof repeat;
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
export interface MaterialChannelsInput extends MaterialSettings {
  color?: ExprInput;
  roughness?: ExprInput;
  metallic?: ExprInput;
  /** Bumps the shading normal, in metres. */
  height?: ExprInput;
  emissive?: ExprInput;
  clearcoat?: ExprInput;
}

export interface NormalizedMaterialChannels {
  color: Expr;
  roughness: Expr;
  metallic: Expr;
  height: Expr;
  emissive: Expr;
  clearcoat: Expr;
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

export interface FieldGraphAnalysis {
  isMaterial: boolean;
  channels: NormalizedMaterialChannels | null;
  rootEntries: Array<{ name: string; expr: Expr }>;
  topoNodes: Expr[];
  usedHelpers: Set<string>;
  usedInputs: Set<FieldInputName>;
  usedUniforms: Map<string, { name: string; type: FieldType; defaultValue: number | number[] }>;
  isDynamic: boolean;
  totalEstimatedCost: number;
  staticCost: number;
  dynamicCost: number;
  cseDeduplicatedCount: number;
  hoistCandidates: HoistCandidate[];
  sourceTags: SourceTag[];
  optimizationReport: FieldOptimizationReport;
  hash: string;
}

export interface CompileFieldOptions {
  fnName?: string;
  hoistThreshold?: number;
  inputMode?: 'struct' | 'posOnly';
}

export interface CompiledField {
  ast: Expr | NormalizedMaterialChannels;
  type: FieldType | 'material';
  wgsl: string;
  glsl: string;
  cpu: (inputs?: FieldEvalInputs) => number | Vec2 | Vec3 | Vec4 | boolean | MaterialSample;
  uniforms: FieldUniformDesc[];
  isDynamic: boolean;
  estimatedCost: number;
  hoistCandidates: HoistCandidate[];
  sourceTags: SourceTag[];
  optimizationReport: FieldOptimizationReport;
  usedInputs: FieldInputName[];
  usedHelpers: string[];
  hash: string;
}

export interface MaterialFieldGraph {
  ast: NormalizedMaterialChannels;
  wgsl: string;
  glsl: string;
  cpu: (inputs?: FieldEvalInputs) => MaterialSample;
  uniforms: FieldUniformDesc[];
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

export declare function isMaterialOutput(obj: unknown): obj is MaterialChannelsInput;
export declare function normalizeMaterialChannels(raw: MaterialChannelsInput): NormalizedMaterialChannels;
export declare function analyzeFieldGraph(exprOrMaterial: Expr | MaterialChannelsInput, opts?: CompileFieldOptions): FieldGraphAnalysis;
export declare function createBuilderContext(): FieldBuilderContext;
export declare function emitWGSL(exprOrMaterial: Expr | MaterialChannelsInput, opts?: CompileFieldOptions): { code: string; usedHelpers: string[]; isDynamic: boolean; estimatedCost: number };
export declare function emitGLSL(exprOrMaterial: Expr | MaterialChannelsInput, opts?: CompileFieldOptions): { code: string; usedHelpers: string[]; isDynamic: boolean; estimatedCost: number };
export declare function emitJS(exprOrMaterial: Expr | MaterialChannelsInput, opts?: CompileFieldOptions & { mode?: 'ctx' | 'inputs' | 'xyz' }): { code: string; fn: (...args: unknown[]) => unknown; usedInputs: FieldInputName[]; usedHelpers: string[]; isDynamic: boolean; estimatedCost: number };
export declare function compileSdfCpu(sdfBuilderFn: FieldBuilderFn<Expr> | Expr, opts?: CompileFieldOptions): CompiledSdf;
export declare function compileSdfCpu(sdfBuilderFn: FieldPosBuilderFn<Expr>, opts?: CompileFieldOptions): CompiledSdf;
export declare const FIELD_JS_RUNTIME: Readonly<Record<string, (...args: never[]) => unknown>>;

/** Compile a field expression or PBR material graph to WGSL, GLSL 300 es, and CPU JS. */
export declare function compileField(builderFn: FieldBuilderFn | Expr | MaterialChannelsInput, opts?: CompileFieldOptions): CompiledField;
export declare function compileField(builderFn: FieldPosBuilderFn, opts?: CompileFieldOptions): CompiledField;

/** Define a live programmable PBR material executing on WebGPU, WebGL 2, and CPU software renderer. */
export declare function defineMaterial(builderFn: FieldBuilderFn<MaterialChannelsInput> | MaterialChannelsInput, opts?: DefineMaterialOptions): MaterialDesc;
export declare function defineMaterial(builderFn: FieldPosBuilderFn<MaterialChannelsInput>, opts?: DefineMaterialOptions): MaterialDesc;
export declare function defineMaterial(name: string, builderFn: FieldBuilderFn<MaterialChannelsInput> | MaterialChannelsInput, opts?: DefineMaterialOptions): MaterialDesc;
export declare function defineMaterial(name: string, builderFn: FieldPosBuilderFn<MaterialChannelsInput>, opts?: DefineMaterialOptions): MaterialDesc;

export interface FieldNamespace extends Omit<FieldBuilderContext, 'x' | 'y' | 'z' | 'xy' | 'xz' | 'yz' | 'xyz'> {
  (builderFn: FieldBuilderFn | Expr | MaterialChannelsInput, opts?: CompileFieldOptions): CompiledField;
  (builderFn: FieldPosBuilderFn, opts?: CompileFieldOptions): CompiledField;
  readonly compile: typeof compileField;
  readonly compileSdf: typeof compileSdfCpu;
}

/** Callable field compiler and expression namespace (`field(fn)` or `field.fbm(field.pos)`). */
export declare const field: FieldNamespace;
