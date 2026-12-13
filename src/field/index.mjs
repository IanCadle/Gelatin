// @gelatin/engine/field — Unified whole-graph mathematical field & programmable material compiler.
// Compiles ONE authored expression graph simultaneously to WGSL (WebGPU), GLSL 300 es (WebGL 2),
// and fast JIT CPU JavaScript with 1:1 deterministic math and static-hoist optimization analysis.

import { clamp as clampNumber, MATERIAL_KEYS, REMOVED_MATERIAL_KEYS, sourceTag as makeSourceTag, warnUnknownKeys } from '../core/index.mjs';
import {
  Expr,
  TYPES,
  TYPE_WIDTH,
  DYNAMIC_INPUTS,
  INPUT_TYPES,
  MATERIAL_CHANNELS,
  srgbToLinear,
  linearToSrgb,
  fmtFloat,
  asExpr,
  splatTo,
  float,
  vec2,
  vec3,
  vec4,
  color,
  input,
  uniform,
  pos,
  position,
  normal,
  uv,
  time,
  curvature,
  cavity,
  thickness,
  viewDir,
  cameraPos,
  tag,
  add,
  sub,
  mul,
  div,
  neg,
  mod,
  pow,
  sqrt,
  abs,
  min,
  max,
  clamp,
  saturate,
  mix,
  smoothstep,
  step,
  fract,
  floor,
  ceil,
  round,
  sign,
  sin,
  cos,
  tan,
  asin,
  acos,
  atan,
  atan2,
  exp,
  log,
  dot,
  cross,
  normalize,
  length,
  distance,
  reflect,
  lt,
  le,
  gt,
  ge,
  eq,
  ne,
  select,
  noise3D,
  noise,
  fbm,
  ridged,
  voronoi,
  checker,
  sdfSphere,
  sdfBox,
  sdfCylinder,
  sdfTorus,
  sdfCapsule,
  smoothUnion,
  smoothSubtract,
  smoothIntersect,
  repeat,
  isMaterialOutput,
  normalizeMaterialChannels,
  analyzeFieldGraph,
  createBuilderContext,
  invokeBuilder,
} from './ast.mjs';
import { emitWGSL } from './emit-wgsl.mjs';
import { emitGLSL } from './emit-glsl.mjs';
import { emitJS, compileSdfCpu, evalGraphCpu, FIELD_JS_RUNTIME } from './emit-js.mjs';

export {
  Expr,
  TYPES,
  TYPE_WIDTH,
  DYNAMIC_INPUTS,
  INPUT_TYPES,
  MATERIAL_CHANNELS,
  srgbToLinear,
  linearToSrgb,
  fmtFloat,
  asExpr,
  splatTo,
  float,
  vec2,
  vec3,
  vec4,
  color,
  input,
  uniform,
  pos,
  position,
  normal,
  uv,
  time,
  curvature,
  cavity,
  thickness,
  viewDir,
  cameraPos,
  tag,
  add,
  sub,
  mul,
  div,
  neg,
  mod,
  pow,
  sqrt,
  abs,
  min,
  max,
  clamp,
  saturate,
  mix,
  smoothstep,
  step,
  fract,
  floor,
  ceil,
  round,
  sign,
  sin,
  cos,
  tan,
  asin,
  acos,
  atan,
  atan2,
  exp,
  log,
  dot,
  cross,
  normalize,
  length,
  distance,
  reflect,
  lt,
  le,
  gt,
  ge,
  eq,
  ne,
  select,
  noise3D,
  noise,
  fbm,
  ridged,
  voronoi,
  checker,
  sdfSphere,
  sdfBox,
  sdfCylinder,
  sdfTorus,
  sdfCapsule,
  smoothUnion,
  smoothSubtract,
  smoothIntersect,
  repeat,
  isMaterialOutput,
  normalizeMaterialChannels,
  analyzeFieldGraph,
  createBuilderContext,
  emitWGSL,
  emitGLSL,
  emitJS,
  compileSdfCpu,
  FIELD_JS_RUNTIME,
};

// --- Unified Triple-Target Field Compiler (WGSL + GLSL 300 es + CPU JS) ---
export function compileField(builderFn, opts = {}) {
  const built = invokeBuilder(builderFn);
  const graph = analyzeFieldGraph(built, opts);
  const ast = graph.isMaterial ? graph.channels : graph.rootEntries[0].expr;

  const wgslRes = emitWGSL(ast, { ...opts, _graph: graph });
  const glslRes = emitGLSL(ast, { ...opts, _graph: graph });
  const jsRes = emitJS(ast, { ...opts, _graph: graph });

  const uniforms = Array.from(graph.usedUniforms.values()).map((u) => ({
    name: u.name,
    type: u.type,
    defaultValue: Array.isArray(u.defaultValue) ? [...u.defaultValue] : u.defaultValue,
  }));

  return {
    ast,
    type: graph.isMaterial ? 'material' : ast.type,
    wgsl: wgslRes.code,
    glsl: glslRes.code,
    cpu: jsRes.fn,
    uniforms,
    isDynamic: graph.isDynamic,
    estimatedCost: graph.totalEstimatedCost,
    hoistCandidates: graph.hoistCandidates,
    sourceTags: graph.sourceTags,
    optimizationReport: graph.optimizationReport,
    usedInputs: Array.from(graph.usedInputs),
    usedHelpers: wgslRes.usedHelpers,
    hash: graph.hash,
  };
}

// --- Callable `field` Builder Namespace (supports both `field(fn)` and `field.fbm(field.pos)`) ---
export const field = /* @__PURE__ */ (() => {
  const build = (builderFn, opts = {}) => compileField(builderFn, opts);
  // defineProperty, because a function's own `length` cannot be assigned.
  const props = {
    pos,
    position,
    normal,
    uv,
    time,
    curvature,
    cavity,
    thickness,
    viewDir,
    cameraPos,
    input,
    uniform,
    float,
    vec2,
    vec3,
    vec4,
    color,
    srgbToLinear,
    linearToSrgb,
    tag,
    add,
    sub,
    mul,
    div,
    neg,
    mod,
    pow,
    sqrt,
    abs,
    min,
    max,
    clamp,
    saturate,
    mix,
    smoothstep,
    step,
    fract,
    floor,
    ceil,
    round,
    sign,
    sin,
    cos,
    tan,
    asin,
    acos,
    atan,
    atan2,
    exp,
    log,
    dot,
    cross,
    normalize,
    length,
    distance,
    reflect,
    lt,
    le,
    gt,
    ge,
    eq,
    ne,
    select,
    noise3D,
    noise,
    fbm,
    ridged,
    voronoi,
    checker,
    sdfSphere,
    sdfBox,
    sdfCylinder,
    sdfTorus,
    sdfCapsule,
    smoothUnion,
    smoothSubtract,
    smoothIntersect,
    repeat,
    compile: compileField,
    compileSdf: compileSdfCpu,
  };
  for (const [k, v] of Object.entries(props)) Object.defineProperty(build, k, { value: v, enumerable: true, configurable: true, writable: false });
  return build;
})();

// --- Programmable Material Definition (Astra-style unified GPU/CPU PBR material) ---
let materialSeq = 0;

// Field shaders read no images and draw their own wear, so these settings would do nothing.
const PAINTED = 'The graph paints a field material, so this would do nothing. Use the field functions, or a plain material.';
const PAINT_KEYS = ['texture', 'baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture', 'transmissionTexture',
  'uvScale', 'uvOffset', 'uvRotation', 'wrapS', 'wrapT', 'triplanar', 'edgeWear', 'edgeWearColor', 'edgeWearRoughDelta', 'fieldGraph', 'uniforms'];
const REMOVED_SETTINGS = /* @__PURE__ */ (() => ({ ...REMOVED_MATERIAL_KEYS, ...Object.fromEntries(PAINT_KEYS.map((k) => [k, PAINTED])) }))();
// Everything else a material accepts is passed on as given.
const SETTING_KEYS = /* @__PURE__ */ (() => [...MATERIAL_KEYS].filter((k) => !Object.hasOwn(MATERIAL_CHANNELS, k) && !PAINT_KEYS.includes(k) && k !== 'sourceTag'))();
const OPTION_KEYS = /* @__PURE__ */ (() => new Set([...SETTING_KEYS, 'sourceTag', 'file', 'line', 'fnName', 'hoistThreshold']))();

export function defineMaterial(builderOrName, maybeBuilderOrOpts = {}, maybeOpts = {}) {
  let builderFn = builderOrName;
  let opts = maybeBuilderOrOpts;
  if (typeof builderOrName === 'string') {
    builderFn = maybeBuilderOrOpts;
    opts = { name: builderOrName, ...maybeOpts };
  }
  opts = opts || {};
  warnUnknownKeys(opts, OPTION_KEYS, 'defineMaterial options', REMOVED_SETTINGS);

  const raw = invokeBuilder(builderFn);
  if (!isMaterialOutput(raw) || !Object.keys(raw).length) {
    throw new TypeError(
      'defineMaterial() must return an object with at least one PBR channel (color, roughness, metallic, height, clearcoat, emissive)'
    );
  }

  const channels = normalizeMaterialChannels(raw);
  warnUnknownKeys(raw, new Set([...SETTING_KEYS, ...Object.keys(MATERIAL_CHANNELS)]), 'defineMaterial result', REMOVED_SETTINGS);
  const graph = analyzeFieldGraph(channels, opts);
  const compiled = compileField(channels, {
    ...opts,
    fnName: opts.fnName ?? 'g4_eval_material',
  });

  // Sample representative PBR defaults via CSP-safe AST interpreter (avoids eager `new Function` under strict CSP)
  const sample = evalGraphCpu(graph, {
    pos: [0, 0, 0],
    normal: [0, 1, 0],
    uv: [0.5, 0.5],
    time: 0,
    curvature: 0,
    cavity: 1,
    thickness: 1,
    viewDir: [0, 0, 1],
    cameraPos: [0, 0, 2],
  });

  const uniformDefaults = {};
  for (const u of compiled.uniforms) {
    uniformDefaults[u.name] = Array.isArray(u.defaultValue) ? [...u.defaultValue] : u.defaultValue;
  }

  const name = opts.name ?? raw.name ?? `material_${++materialSeq}`;
  const id = opts.id ?? raw.id ?? name;
  const matSourceTag = opts.sourceTag
    ? (typeof opts.sourceTag === 'string'
      ? makeSourceTag(opts.sourceTag, { file: opts.file ?? null, line: opts.line ?? null, kind: 'material' })
      : opts.sourceTag)
    : makeSourceTag(id, { file: opts.file ?? null, line: opts.line ?? null, kind: 'material' });

  const settings = {};
  for (const key of SETTING_KEYS) {
    const value = opts[key] ?? raw[key];
    if (value != null) settings[key] = value;
  }
  const unit = (v) => clampNumber(v, 0, 1);

  return {
    kind: 'MaterialDesc',
    ...settings,
    id,
    name,
    // One sample of the graph, for whatever needs a plain colour (linting, picking a draw order, baking).
    color: sample.color.map(unit),
    roughness: unit(sample.roughness),
    metallic: unit(sample.metallic),
    height: sample.height,
    clearcoat: unit(sample.clearcoat),
    emissive: sample.emissive.map((v) => Math.max(0, v)),
    uniforms: uniformDefaults,
    isDynamic: compiled.isDynamic,
    estimatedCost: compiled.estimatedCost,
    sourceTag: matSourceTag,
    hash: compiled.hash,
    fieldGraph: {
      ast: channels,
      wgsl: compiled.wgsl,
      glsl: compiled.glsl,
      cpu: compiled.cpu,
      uniforms: compiled.uniforms,
      isDynamic: compiled.isDynamic,
      estimatedCost: compiled.estimatedCost,
      hoistCandidates: compiled.hoistCandidates,
      sourceTags: compiled.sourceTags,
      optimizationReport: compiled.optimizationReport,
      usedInputs: compiled.usedInputs,
      usedHelpers: compiled.usedHelpers,
      hash: compiled.hash,
    },
  };
}
