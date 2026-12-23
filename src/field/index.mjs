// @gelatin/engine/field — Unified whole-graph mathematical field & programmable material compiler.
// Compiles ONE authored expression graph simultaneously to WGSL (WebGPU), GLSL 300 es (WebGL 2),
// and fast JIT CPU JavaScript with 1:1 deterministic math, std140 uniform layout, analytical AD
// bump gradients, and static-hoist Texture2DArray bake codegen.

import { clamp as clampNumber, MATERIAL_KEYS, REMOVED_MATERIAL_KEYS, sourceTag as makeSourceTag, warnUnknownKeys } from '../core/index.mjs';
import { createCpuTextureSamplers } from './cpu-tex.mjs';
import {
  Expr,
  TYPES,
  TYPE_WIDTH,
  DYNAMIC_INPUTS,
  INPUT_TYPES,
  MATERIAL_CHANNELS,
  OPTIONAL_MATERIAL_CHANNELS,
  MATERIAL_CHANNEL_TYPES,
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
  tangent,
  worldTan,
  uv1,
  localPos,
  vertexScalar,
  sceneAO,
  contactProximity,
  rainShelter,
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
  fwidth,
  dpdx,
  dpdy,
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
  noise2D,
  noise3D,
  noise,
  fbm,
  ridged,
  voronoi,
  voronoi2D,
  voronoiEdge,
  voronoiCell,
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
import {
  emitWGSL,
  emitNodeExprWgsl,
  collectWgslHelpers,
  fmtWgslLiteral,
  FIELD_INPUT_STRUCT_WGSL,
  WGSL_TYPE,
} from './emit-wgsl.mjs';
import { emitGLSL } from './emit-glsl.mjs';
import { emitJS, compileSdfCpu, evalGraphCpu, FIELD_JS_RUNTIME } from './emit-js.mjs';
import {
  MAX_LOOP_ITERATIONS,
  VarExpr,
  LoopIndexExpr,
  createVertexFieldContext,
  FIELD_VERTEX_STRUCTS_WGSL,
  compileVertexField,
  defineVertexMaterial,
} from './vertex-control.mjs';
import { buildDisplacedVertexWgsl } from './vertex-pass-wgsl.mjs';

export {
  Expr,
  TYPES,
  TYPE_WIDTH,
  DYNAMIC_INPUTS,
  INPUT_TYPES,
  MATERIAL_CHANNELS,
  OPTIONAL_MATERIAL_CHANNELS,
  MATERIAL_CHANNEL_TYPES,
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
  tangent,
  worldTan,
  uv1,
  localPos,
  vertexScalar,
  sceneAO,
  contactProximity,
  rainShelter,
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
  fwidth,
  dpdx,
  dpdy,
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
  noise2D,
  noise3D,
  noise,
  fbm,
  ridged,
  voronoi,
  voronoi2D,
  voronoiEdge,
  voronoiCell,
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
  evalGraphCpu,
  FIELD_JS_RUNTIME,
};

export {
  defineComputeGraph,
  compileComputeGraph,
  ComputeGraphRunner,
  layoutStructStd430,
  packStructStd430,
  unpackStructStd430,
  serializeComputeGraph,
  deserializeComputeGraph,
} from './compute-graph.mjs';

export {
  MAX_LOOP_ITERATIONS,
  VarExpr,
  LoopIndexExpr,
  createVertexFieldContext,
  FIELD_VERTEX_STRUCTS_WGSL,
  compileVertexField,
  defineVertexMaterial,
  buildDisplacedVertexWgsl,
};

// --- std140 Uniform Buffer Layout & Packing (WebGPU / WebGL 2 UBO compatible) ---
const STD140_SPEC = /* @__PURE__ */ Object.freeze({
  f32: { align: 4, size: 4, width: 1 },
  bool: { align: 4, size: 4, width: 1 },
  vec2: { align: 8, size: 8, width: 2 },
  vec3: { align: 16, size: 12, width: 3 },
  vec4: { align: 16, size: 16, width: 4 },
});

function resolveUniformList(uniformsOrGraph) {
  if (Array.isArray(uniformsOrGraph)) return uniformsOrGraph;
  if (Array.isArray(uniformsOrGraph?.fieldGraph?.uniforms)) return uniformsOrGraph.fieldGraph.uniforms;
  if (Array.isArray(uniformsOrGraph?.uniforms)) return uniformsOrGraph.uniforms;
  return [];
}

/** Compute exact std140 uniform buffer byte offsets, sizes, alignments, and 16-byte padded byteLength. */
export function layoutFieldUniformsStd140(uniforms = []) {
  const list = resolveUniformList(uniforms);
  const fields = [];
  const byName = {};
  let cursor = 0;
  for (const u of list) {
    if (!u || !u.name) continue;
    const type = u.type in STD140_SPEC ? u.type : 'f32';
    const spec = STD140_SPEC[type];
    const offset = (cursor + spec.align - 1) & ~(spec.align - 1);
    const entry = {
      name: u.name,
      type,
      offset,
      floatOffset: offset >> 2,
      size: spec.size,
      align: spec.align,
      components: spec.width,
      width: spec.width,
      defaultValue: Array.isArray(u.defaultValue) ? [...u.defaultValue] : u.defaultValue,
    };
    fields.push(entry);
    byName[u.name] = entry;
    cursor = offset + spec.size;
  }
  const byteLength = fields.length === 0 ? 0 : ((cursor + 15) & ~15);
  return {
    fields,
    byName,
    byteLength,
    floatCount: byteLength >> 2,
    alignment: 16,
  };
}

/** Pack field uniform values into a std140-aligned ArrayBuffer / Float32Array (creating or writing into outBuf). */
export function packFieldUniformsStd140(uniforms, values = null, outBuf = null) {
  const layout = (uniforms && Array.isArray(uniforms.fields) && typeof uniforms.byteLength === 'number')
    ? uniforms
    : layoutFieldUniformsStd140(uniforms);

  let ab;
  let byteOffset = 0;
  let ret;
  if (outBuf == null) {
    ab = new ArrayBuffer(layout.byteLength);
    ret = new Float32Array(ab);
  } else if (outBuf instanceof ArrayBuffer) {
    if (outBuf.byteLength < layout.byteLength) {
      throw new RangeError(`packFieldUniformsStd140: outBuf (${outBuf.byteLength}B) is smaller than required ${layout.byteLength}B`);
    }
    ab = outBuf;
    ret = new Float32Array(ab, 0, layout.byteLength >> 2);
  } else if (ArrayBuffer.isView(outBuf)) {
    if (outBuf.byteLength < layout.byteLength) {
      throw new RangeError(`packFieldUniformsStd140: outBuf (${outBuf.byteLength}B) is smaller than required ${layout.byteLength}B`);
    }
    if ((outBuf.byteOffset & 3) !== 0) {
      throw new RangeError(`packFieldUniformsStd140: outBuf byteOffset (${outBuf.byteOffset}) must be 4-byte aligned`);
    }
    ab = outBuf.buffer;
    byteOffset = outBuf.byteOffset;
    ret = outBuf;
  } else {
    throw new TypeError('packFieldUniformsStd140: outBuf must be an ArrayBuffer or TypedArray');
  }

  if (layout.byteLength > 0) {
    const count = layout.byteLength >> 2;
    const f32 = new Float32Array(ab, byteOffset, count);
    const u32 = new Uint32Array(ab, byteOffset, count);
    u32.fill(0);
    for (const f of layout.fields) {
      const raw = (values && values[f.name] !== undefined) ? values[f.name] : f.defaultValue;
      const idx = f.offset >> 2;
      if (f.type === 'bool') {
        u32[idx] = raw ? 1 : 0;
      } else if (f.type === 'f32') {
        const n = (Array.isArray(raw) || ArrayBuffer.isView(raw)) ? Number(raw[0] ?? 0) : Number(raw ?? 0);
        f32[idx] = Number.isFinite(n) ? n : 0;
      } else if (typeof raw === 'number') {
        const n = Number.isFinite(raw) ? raw : 0;
        for (let k = 0; k < f.width; k++) f32[idx + k] = n;
      } else if (Array.isArray(raw) || ArrayBuffer.isView(raw)) {
        for (let k = 0; k < f.width; k++) {
          const n = Number(raw[k] ?? 0);
          f32[idx + k] = Number.isFinite(n) ? n : 0;
        }
      }
    }
  }
  return ret;
}

// --- Unified Triple-Target Field Compiler (WGSL + GLSL 300 es + CPU JS) ---
export function compileField(builderFn, opts = {}) {
  const graph = opts._graph ?? analyzeFieldGraph(invokeBuilder(builderFn), opts);
  const ast = graph.isMaterial ? graph.channels : graph.rootEntries[0].expr;

  const wgslRes = emitWGSL(ast, { ...opts, _graph: graph });
  const glslRes = emitGLSL(ast, { ...opts, _graph: graph });
  const jsRes = emitJS(ast, { ...opts, _graph: graph });

  const uniforms = Array.from(graph.usedUniforms.values()).map((u) => ({
    name: u.name,
    type: u.type,
    defaultValue: Array.isArray(u.defaultValue) ? [...u.defaultValue] : u.defaultValue,
  }));
  const uniformLayout = layoutFieldUniformsStd140(uniforms);

  const heightCpu = wgslRes.hasPom && graph.isMaterial && graph.channels.height
    ? emitJS(graph.channels.height, { ...opts, _graph: undefined, fnName: 'g4_eval_height' }).fn
    : null;

  return {
    ast,
    type: graph.isMaterial ? 'material' : ast.type,
    wgsl: wgslRes.code,
    glsl: glslRes.code,
    cpu: jsRes.fn,
    heightCpu,
    hasPom: wgslRes.hasPom,
    heightRange: wgslRes.heightRange,
    uniforms,
    uniformLayout,
    hasAnalyticalHeightGrad: wgslRes.hasAnalyticalHeightGrad,
    heightGradFn: wgslRes.heightGradFn,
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

/** Compile a material channel graph (including optional ao/sheen/transmission) to WGSL + GLSL + CPU JS. */
export function compileMaterial(builderFn, opts = {}) {
  const raw = invokeBuilder(builderFn);
  if (!isMaterialOutput(raw) || !Object.keys(raw).length) {
    throw new TypeError(
      'compileMaterial() must return an object with at least one PBR channel (color, roughness, metallic, height, clearcoat, emissive, ao, sheen, transmission)'
    );
  }
  const channels = normalizeMaterialChannels(raw);
  return compileField(channels, { ...opts, fnName: opts.fnName ?? 'g4_eval_material' });
}

// --- Static-Hoist PBR Texture2DArray Bake WGSL Generator (connects @hoist-candidate to pbr-baker.mjs) ---
const HOIST_BAKE_OUT_STRUCT = `struct G4HoistBakeOut {
  albedo: vec3<f32>,
  roughness: f32,
  metallic: f32,
  height: f32,
  ao: f32,
  sheen: f32,
  transmission: f32,
};`;

function emitStaticBodyLines(subGraph) {
  const exprCache = new Map();
  const ref = (child) => subGraph.boundVars.get(child.key) ?? exprCache.get(child.key);
  const lines = [];
  for (const node of subGraph.topoNodes) {
    const isCE = subGraph.constExprKeys ? subGraph.constExprKeys.has(node.key) : false;
    const code = emitNodeExprWgsl(node, ref, 'struct', isCE);
    const varName = subGraph.boundVars.get(node.key);
    if (varName) {
      lines.push(`  let ${varName}: ${WGSL_TYPE[node.type]} = ${code};`);
      exprCache.set(node.key, varName);
    } else {
      exprCache.set(node.key, code);
    }
  }
  return { lines, ref };
}

/**
 * Generates a ready-to-compile WGSL snippet for `pbr-baker.mjs` that evaluates static/hoistable
 * material channels (`albedo`, `roughness`, `metallic`, `height`, `ao`, `sheen`, `transmission`)
 * over `(pos, normal, uv)`, plus RGBA `vec4<f32>` slice evaluators for `@hoist-candidate` static subgraphs.
 */
export function buildHoistBakeWgsl(fieldGraphOrMat, opts = {}) {
  const fg = fieldGraphOrMat?.fieldGraph ?? fieldGraphOrMat;
  const rawAst = fg?.ast ?? fieldGraphOrMat;
  if (!rawAst) {
    throw new TypeError('buildHoistBakeWgsl() expects a compiled fieldGraph, MaterialDesc, or field AST');
  }

  const fnName = opts.fnName ?? 'g4_eval_hoist_bake';
  const sliceFnPrefix = opts.sliceFnPrefix ?? 'g4_eval_hoist_slice';
  const includeStructs = opts.includeStructs !== false;
  const uniformOverrides = opts.uniforms ?? fieldGraphOrMat?.uniforms ?? {};

  const fullGraph = analyzeFieldGraph(rawAst, { hoistThreshold: opts.hoistThreshold });
  const staticChannels = [];
  const dynamicChannels = [];

  // Map material (or single-expr) static channels to standard PBR bake channels
  const bakeChannelExprs = {
    color: MATERIAL_CHANNELS.color.defaultExpr(),
    roughness: MATERIAL_CHANNELS.roughness.defaultExpr(),
    metallic: MATERIAL_CHANNELS.metallic.defaultExpr(),
    height: MATERIAL_CHANNELS.height.defaultExpr(),
    ao: OPTIONAL_MATERIAL_CHANNELS.ao.defaultExpr(),
    sheen: OPTIONAL_MATERIAL_CHANNELS.sheen.defaultExpr(),
    transmission: OPTIONAL_MATERIAL_CHANNELS.transmission.defaultExpr(),
  };

  if (fullGraph.isMaterial) {
    for (const [chName, chExpr] of Object.entries(fullGraph.channels)) {
      if (chExpr.isDynamic) {
        dynamicChannels.push(chName);
      } else {
        staticChannels.push(chName);
        if (Object.hasOwn(bakeChannelExprs, chName)) {
          bakeChannelExprs[chName] = chExpr;
        }
      }
    }
  } else {
    const root = fullGraph.rootEntries[0].expr;
    if (root.isDynamic) {
      dynamicChannels.push('value');
    } else {
      staticChannels.push('value');
      if (root.type === 'vec3') bakeChannelExprs.color = root;
      else if (root.type === 'f32') bakeChannelExprs.height = root;
    }
  }

  const bakeGraph = analyzeFieldGraph(bakeChannelExprs, { hoistThreshold: opts.hoistThreshold });

  // Pack @hoist-candidate static subgraphs into RGBA vec4<f32> Texture2DArray slices
  const slices = [];
  const sliceGraphs = [];
  const hoistList = fullGraph.hoistCandidates;
  for (const hc of hoistList) {
    const hcNode = fullGraph.keyToNode.get(hc.key);
    if (!hcNode || hcNode.isDynamic) continue;
    const expr = hcNode.type === 'bool' ? select(hcNode, 1.0, 0.0) : hcNode;
    const width = TYPE_WIDTH[expr.type] ?? 1;
    let targetSlice = slices.find((s) => s.usedWidth + width <= 4);
    if (!targetSlice) {
      targetSlice = { slice: slices.length, fnName: `${sliceFnPrefix}_${slices.length}`, usedWidth: 0, entries: [], exprs: [] };
      slices.push(targetSlice);
    }
    targetSlice.entries.push({
      id: hc.id,
      tempVar: hc.tempVar,
      channel: hc.channel,
      type: expr.type,
      offset: targetSlice.usedWidth,
      width,
      estimatedCost: hc.estimatedCost,
    });
    targetSlice.exprs.push(expr);
    targetSlice.usedWidth += width;
  }

  for (const s of slices) {
    const parts = [...s.exprs];
    for (let pad = s.usedWidth; pad < 4; pad++) parts.push(float(pad === 3 ? 1.0 : 0.0));
    const packedExpr = parts.length === 1 && parts[0].type === 'vec4' ? parts[0] : vec4(...parts);
    sliceGraphs.push(analyzeFieldGraph(packedExpr, { hoistThreshold: opts.hoistThreshold }));
  }

  // Merge helpers & static uniforms across bake graph and slice graphs
  const mergedHelpers = new Set(bakeGraph.usedHelpers);
  const mergedUniforms = new Map(bakeGraph.usedUniforms);
  for (const sg of sliceGraphs) {
    for (const h of sg.usedHelpers) mergedHelpers.add(h);
    for (const [k, u] of sg.usedUniforms) if (!mergedUniforms.has(k)) mergedUniforms.set(k, u);
  }

  const sections = [];
  if (includeStructs) {
    sections.push(FIELD_INPUT_STRUCT_WGSL);
    sections.push(HOIST_BAKE_OUT_STRUCT);
    if (mergedUniforms.size > 0) {
      const uList = Array.from(mergedUniforms.values());
      const fields = uList.map((u) => `  u_${u.name}: ${WGSL_TYPE[u.type]},`).join('\n');
      const defaults = uList.map((u) => {
        const val = uniformOverrides[u.name] !== undefined ? uniformOverrides[u.name] : u.defaultValue;
        return fmtWgslLiteral(u.type, val);
      }).join(', ');
      sections.push(`struct G4FieldUniforms {\n${fields}\n};`);
      sections.push(`fn g4_hoist_uniforms() -> G4FieldUniforms {\n  return G4FieldUniforms(${defaults});\n}`);
    }
  }

  const { names: usedHelpers, blocks: helperBlocks } = collectWgslHelpers(mergedHelpers);
  if (helperBlocks.length > 0) sections.push(helperBlocks.join('\n\n'));

  const makeInpInit = (needsUniforms) => {
    const init = [
      '  let inp: G4FieldInput = G4FieldInput(pos, normal, uv, 0.0, 0.0, 1.0, 1.0, vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 2.0));',
    ];
    if (needsUniforms) init.push('  let u: G4FieldUniforms = g4_hoist_uniforms();');
    return init;
  };

  // Emit main static material bake evaluator
  const bakeBody = emitStaticBodyLines(bakeGraph);
  const bakeLines = [
    ...makeInpInit(bakeGraph.usedUniforms.size > 0),
    ...bakeBody.lines,
    '  var outBake: G4HoistBakeOut;',
    `  outBake.albedo = ${bakeBody.ref(bakeGraph.channels.color)};`,
    `  outBake.roughness = ${bakeBody.ref(bakeGraph.channels.roughness)};`,
    `  outBake.metallic = ${bakeBody.ref(bakeGraph.channels.metallic)};`,
    `  outBake.height = ${bakeBody.ref(bakeGraph.channels.height)};`,
    `  outBake.ao = ${bakeBody.ref(bakeGraph.channels.ao)};`,
    `  outBake.sheen = ${bakeBody.ref(bakeGraph.channels.sheen)};`,
    `  outBake.transmission = ${bakeBody.ref(bakeGraph.channels.transmission)};`,
    '  return outBake;',
  ];
  sections.push(`fn ${fnName}(pos: vec3<f32>, normal: vec3<f32>, uv: vec2<f32>) -> G4HoistBakeOut {\n${bakeLines.join('\n')}\n}`);

  // Emit per-slice @hoist-candidate evaluators
  for (let i = 0; i < slices.length; i++) {
    const sg = sliceGraphs[i];
    const sb = emitStaticBodyLines(sg);
    const sLines = [
      ...makeInpInit(sg.usedUniforms.size > 0),
      ...sb.lines,
      `  return ${sb.ref(sg.rootEntries[0].expr)};`,
    ];
    sections.push(`fn ${slices[i].fnName}(pos: vec3<f32>, normal: vec3<f32>, uv: vec2<f32>) -> vec4<f32> {\n${sLines.join('\n')}\n}`);
  }

  return {
    wgsl: sections.join('\n\n') + '\n',
    fnName,
    isFullyStatic: !fullGraph.isDynamic,
    staticChannels,
    dynamicChannels,
    hoistCandidates: hoistList,
    slices: slices.map(({ slice, fnName: sFn, usedWidth, entries }) => ({ slice, fnName: sFn, usedWidth, entries })),
    sliceCount: slices.length,
    usedHelpers,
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
    tangent,
    worldTan,
    uv1,
    localPos,
    vertexScalar,
    sceneAO,
    contactProximity,
    rainShelter,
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
    fwidth,
    dpdx,
    dpdy,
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
    noise2D,
    noise3D,
    noise,
    fbm,
    ridged,
    voronoi,
    voronoi2D,
    voronoiEdge,
    voronoiCell,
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
    compileMaterial,
    compileSdf: compileSdfCpu,
    compileVertex: compileVertexField,
    buildDisplacedVertexWgsl,
    MAX_LOOP_ITERATIONS,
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
const OPTION_KEYS = /* @__PURE__ */ (() => new Set([...SETTING_KEYS, 'sourceTag', 'file', 'line', 'fnName', 'hoistThreshold', 'textures', 'normalSpace', 'heightUnits', 'bandLimit', 'relief']))();

function normalizeDefineTextures(rawTex) {
  if (!rawTex || typeof rawTex !== 'object') return null;
  const out = {};
  for (const [k, s] of Object.entries(rawTex)) {
    if (!s || typeof s !== 'object') continue;
    out[k] = {
      ...s,
      dimension: s.dimension === '3d' || s.dimension === 'cube' || s.dimension === '2d-array' ? s.dimension : '2d',
      sampleType: s.sampleType === 'unfilterable-float' ? 'unfilterable-float' : 'float',
    };
  }
  return Object.keys(out).length ? out : null;
}

const VERTEX_RESULT_KEYS = ['positionOffset', 'vertexNormal', 'maxDisplacement', 'displacementSpace'];

function hashWgslStr(s) {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

const GLSL_CH_TYPE = { f32: 'float', vec2: 'vec2', vec3: 'vec3', vec4: 'vec4', bool: 'bool' };

function buildControlFlowMaterialCode(compiledVtx, surfaceKeys, target = 'wgsl') {
  const isWgsl = target === 'wgsl';
  const hasU = compiledVtx.usedUniforms.length > 0;
  const hasVCol = compiledVtx.usedInputs.includes('vertexColor');
  const hasTan = compiledVtx.usedInputs.includes('tangent') || compiledVtx.usedInputs.includes('worldTan');
  const hasUv1 = compiledVtx.usedInputs.includes('uv1');
  const hasLocal = compiledVtx.usedInputs.includes('localPos');
  const hasVScalar = compiledVtx.usedInputs.includes('vertexScalar');
  const hasSceneAO = compiledVtx.usedInputs.includes('sceneAO');
  const hasContactProx = compiledVtx.usedInputs.includes('contactProximity');
  const hasRainShelter = compiledVtx.usedInputs.includes('rainShelter');
  const surfExtra = compiledVtx.surfExtraInputs ?? [];
  const EXTRA_IN_TYPES = {
    dpPos: ['vec3<f32>', 'vec3'], dpUv: ['vec2<f32>', 'vec2'], dpLocalPos: ['vec3<f32>', 'vec3'],
    duvDx: ['vec2<f32>', 'vec2'], duvDy: ['vec2<f32>', 'vec2'],
    dposDx: ['vec3<f32>', 'vec3'], dposDy: ['vec3<f32>', 'vec3'],
    dlocalDx: ['vec3<f32>', 'vec3'], dlocalDy: ['vec3<f32>', 'vec3'],
  };
  const has = (k) => surfaceKeys.has(k);
  const optKeys = [...Object.keys(OPTIONAL_MATERIAL_CHANNELS).filter((k) => has(k)), ...(has('opacity') ? ['opacity'] : [])];

  if (isWgsl) {
    let extraIn = `${hasVCol ? '  vCol: vec4<f32>,\n' : ''}${hasTan ? '  tangent: vec4<f32>,\n' : ''}${hasUv1 ? '  uv1: vec2<f32>,\n' : ''}${hasLocal ? '  localPos: vec3<f32>,\n' : ''}${hasVScalar ? '  vertexScalar: f32,\n' : ''}${hasSceneAO ? '  sceneAO: f32,\n' : ''}${hasContactProx ? '  contactProximity: f32,\n' : ''}${hasRainShelter ? '  rainShelter: f32,\n' : ''}`;
    for (const k of surfExtra) if (k in EXTRA_IN_TYPES) extraIn += `  ${k}: ${EXTRA_IN_TYPES[k][0]},\n`;
    const inputStruct = extraIn ? FIELD_INPUT_STRUCT_WGSL.replace('};', `${extraIn}};`) : FIELD_INPUT_STRUCT_WGSL;
    const optFields = optKeys.map((k) => `  ${k}: ${WGSL_TYPE[OPTIONAL_MATERIAL_CHANNELS[k]?.type ?? 'f32']},`).join('\n');
    const parts = [
      compiledVtx.wgsl.trim(),
      inputStruct,
      `struct G4MaterialOut {\n  color: vec3<f32>,\n  roughness: f32,\n  metallic: f32,\n  height: f32,\n  clearcoat: f32,\n  emissive: vec3<f32>,\n${optFields ? `${optFields}\n` : ''}};`,
    ];
    if (compiledVtx.hasPom && compiledVtx.heightRange) {
      parts.push(`const G4_POM_MIN: f32 = ${fmtFloat(compiledVtx.heightRange[0])};\nconst G4_POM_MAX: f32 = ${fmtFloat(compiledVtx.heightRange[1])};`);
    }
    if (hasU) parts.push('fn g4_default_uniforms() -> G4FieldUniforms {\n  return g4_default_vertex_uniforms();\n}');
    const params = hasU ? 'inp: G4FieldInput, u: G4FieldUniforms' : 'inp: G4FieldInput';
    if (compiledVtx.hasSurfaceStage) {
      const extraArgs = surfExtra.map((k) => `, inp.${k}`).join('');
      const call = hasU ? `g4_eval_surface(vin, u${extraArgs})` : `g4_eval_surface(vin${extraArgs})`;
      const optArgs = optKeys.map((k) => `,\n    s.${k}`).join('');
      parts.push(
        `fn g4_eval_material(${params}) -> G4MaterialOut {\n` +
        `  let vin = G4FieldVertexIn(inp.pos, inp.normal, ${hasTan ? 'inp.tangent' : 'vec4<f32>(1.0, 0.0, 0.0, 1.0)'}, inp.uv, inp.time, inp.time, 0.0, ${hasVCol ? 'inp.vCol' : 'vec4<f32>(1.0)'});\n` +
        `  let s = ${call};\n` +
        `  return G4MaterialOut(\n` +
        `    ${has('color') ? 's.color' : 'vec3<f32>(0.8, 0.8, 0.8)'},\n` +
        `    ${has('roughness') ? 's.roughness' : '0.5'},\n` +
        `    ${has('metallic') ? 's.metallic' : '0.0'},\n` +
        `    ${has('height') ? 's.height' : '0.0'},\n` +
        `    ${has('clearcoat') ? 's.clearcoat' : '0.0'},\n` +
        `    ${has('emissive') ? 's.emissive' : 'vec3<f32>(0.0, 0.0, 0.0)'}${optArgs}\n` +
        `  );\n}`
      );
      if (compiledVtx.hasPom && has('height')) {
        parts.push(
          `fn g4_eval_material_height(${params}) -> f32 {\n` +
          `  let vin = G4FieldVertexIn(inp.pos, inp.normal, ${hasTan ? 'inp.tangent' : 'vec4<f32>(1.0, 0.0, 0.0, 1.0)'}, inp.uv, inp.time, inp.time, 0.0, ${hasVCol ? 'inp.vCol' : 'vec4<f32>(1.0)'});\n` +
          `  return ${call}.height;\n}`
        );
      }
    } else {
      parts.push(
        `fn g4_eval_material(${params}) -> G4MaterialOut {\n` +
        `  return G4MaterialOut(vec3<f32>(0.8, 0.8, 0.8), 0.5, 0.0, 0.0, 0.0, vec3<f32>(0.0, 0.0, 0.0));\n}`
      );
    }
    return parts.join('\n\n') + '\n';
  }

  const baseGlsl = compiledVtx.glsl.replace(/^#version\s+300\s+es\s*\n(?:precision\s+\w+\s+\w+;\s*\n)*/m, '').trim();
  let extraIn = `${hasVCol ? '  vec4 vCol;\n' : ''}${hasTan ? '  vec4 tangent;\n' : ''}${hasUv1 ? '  vec2 uv1;\n' : ''}${hasLocal ? '  vec3 localPos;\n' : ''}${hasVScalar ? '  float vertexScalar;\n' : ''}${hasSceneAO ? '  float sceneAO;\n' : ''}${hasContactProx ? '  float contactProximity;\n' : ''}${hasRainShelter ? '  float rainShelter;\n' : ''}`;
  for (const k of surfExtra) if (k in EXTRA_IN_TYPES) extraIn += `  ${EXTRA_IN_TYPES[k][1]} ${k};\n`;
  const inputStruct = `struct G4FieldInput {\n  vec3 pos;\n  vec3 normal;\n  vec2 uv;\n  float time;\n  float curvature;\n  float cavity;\n  float thickness;\n  vec3 viewDir;\n  vec3 cameraPos;\n${extraIn}};`;
  const optFields = optKeys.map((k) => `  ${GLSL_CH_TYPE[OPTIONAL_MATERIAL_CHANNELS[k]?.type ?? 'f32']} ${k};`).join('\n');
  const parts = [
    baseGlsl,
    inputStruct,
    `struct G4MaterialOut {\n  vec3 color;\n  float roughness;\n  float metallic;\n  float height;\n  float clearcoat;\n  vec3 emissive;\n${optFields ? `${optFields}\n` : ''}};`,
  ];
  if (compiledVtx.hasPom && compiledVtx.heightRange) {
    parts.push(`const float G4_POM_MIN = ${fmtFloat(compiledVtx.heightRange[0])};\nconst float G4_POM_MAX = ${fmtFloat(compiledVtx.heightRange[1])};`);
  }
  if (hasU) parts.push('G4FieldUniforms g4_default_uniforms() {\n  return g4_default_vertex_uniforms();\n}');
  const params = hasU ? 'G4FieldInput inp, G4FieldUniforms u' : 'G4FieldInput inp';
  if (compiledVtx.hasSurfaceStage) {
    const extraArgs = surfExtra.map((k) => `, inp.${k}`).join('');
    const call = hasU ? `g4_eval_surface(vin, u${extraArgs})` : `g4_eval_surface(vin${extraArgs})`;
    const optArgs = optKeys.map((k) => `,\n    s.${k}`).join('');
    parts.push(
      `G4MaterialOut g4_eval_material(${params}) {\n` +
      `  G4FieldVertexIn vin = G4FieldVertexIn(inp.pos, inp.normal, ${hasTan ? 'inp.tangent' : 'vec4(1.0, 0.0, 0.0, 1.0)'}, inp.uv, inp.time, inp.time, 0.0, ${hasVCol ? 'inp.vCol' : 'vec4(1.0)'});\n` +
      `  G4SurfaceOut s = ${call};\n` +
      `  return G4MaterialOut(\n` +
      `    ${has('color') ? 's.color' : 'vec3(0.8, 0.8, 0.8)'},\n` +
      `    ${has('roughness') ? 's.roughness' : '0.5'},\n` +
      `    ${has('metallic') ? 's.metallic' : '0.0'},\n` +
      `    ${has('height') ? 's.height' : '0.0'},\n` +
      `    ${has('clearcoat') ? 's.clearcoat' : '0.0'},\n` +
      `    ${has('emissive') ? 's.emissive' : 'vec3(0.0, 0.0, 0.0)'}${optArgs}\n` +
      `  );\n}`
    );
    if (compiledVtx.hasPom && has('height')) {
      parts.push(
        `float g4_eval_material_height(${params}) {\n` +
        `  G4FieldVertexIn vin = G4FieldVertexIn(inp.pos, inp.normal, ${hasTan ? 'inp.tangent' : 'vec4(1.0, 0.0, 0.0, 1.0)'}, inp.uv, inp.time, inp.time, 0.0, ${hasVCol ? 'inp.vCol' : 'vec4(1.0)'});\n` +
        `  return ${call}.height;\n}`
      );
    }
  } else {
    parts.push(
      `G4MaterialOut g4_eval_material(${params}) {\n` +
      `  return G4MaterialOut(vec3(0.8, 0.8, 0.8), 0.5, 0.0, 0.0, 0.0, vec3(0.0, 0.0, 0.0));\n}`
    );
  }
  return parts.join('\n\n') + '\n';
}

export function defineMaterial(builderOrName, maybeBuilderOrOpts = {}, maybeOpts = {}) {
  let builderFn = builderOrName;
  let opts = maybeBuilderOrOpts;
  if (typeof builderOrName === 'string') {
    builderFn = maybeBuilderOrOpts;
    opts = { name: builderOrName, ...maybeOpts };
  }
  opts = opts || {};
  warnUnknownKeys(opts, OPTION_KEYS, 'defineMaterial options', REMOVED_SETTINGS);

  let raw;
  let vtxPreBuilt = null;
  if (typeof builderFn === 'function') {
    const built = createVertexFieldContext(opts);
    raw = builderFn(built.ctx);
    const seenV = new WeakSet();
    const hasVInput = (e) => {
      if (!e || typeof e !== 'object' || seenV.has(e)) return false;
      seenV.add(e);
      if (Array.isArray(e)) return e.some(hasVInput);
      return e instanceof Expr && (e.op === 'vinput' || e.args.some(hasVInput));
    };
    const seenD = new WeakSet();
    const hasDerivNode = (e) => {
      if (!e || typeof e !== 'object' || seenD.has(e)) return false;
      seenD.add(e);
      if (Array.isArray(e)) return e.some(hasDerivNode);
      return e instanceof Expr && (e.op === 'fwidth' || e.op === 'dpdx' || e.op === 'dpdy' || e.args.some(hasDerivNode));
    };
    const wantPomRoute = (opts.relief ?? raw?.relief) === 'pom';
    const hasVertexOrControl = Boolean(
      built.scope.rootBlock.statements.length > 0 ||
      built.scope.texSampleCounter > 0 ||
      (raw && typeof raw === 'object' && (
        raw.positionOffset != null ||
        raw.vertexNormal != null ||
        raw.maxDisplacement != null ||
        raw.displacementSpace != null ||
        Object.values(raw).some(hasVInput) ||
        (wantPomRoute && Object.values(raw).some(hasDerivNode))
      ))
    );
    if (hasVertexOrControl) vtxPreBuilt = { ...built, rawOut: raw };
  } else {
    raw = invokeBuilder(builderFn);
  }

  const hasVertexChannel = Boolean(raw && typeof raw === 'object' && (raw.positionOffset != null || raw.vertexNormal != null));
  if ((!isMaterialOutput(raw) && !hasVertexChannel) || !Object.keys(raw).length) {
    throw new TypeError(
      'defineMaterial() must return an object with at least one PBR channel (color, roughness, metallic, height, clearcoat, emissive) or vertex channel (positionOffset, vertexNormal)'
    );
  }

  const allowedResultKeys = new Set([
    ...SETTING_KEYS,
    ...Object.keys(MATERIAL_CHANNELS),
    ...Object.keys(OPTIONAL_MATERIAL_CHANNELS),
    ...VERTEX_RESULT_KEYS,
    'normalSpace',
    'heightUnits',
    'bandLimit',
    'relief',
  ]);
  const removedResultKeys = { ...REMOVED_SETTINGS };
  delete removedResultKeys.ao;
  delete removedResultKeys.sheen;
  warnUnknownKeys(raw, allowedResultKeys, 'defineMaterial result', removedResultKeys);

  const normalSpaceRaw = opts.normalSpace ?? raw.normalSpace ?? 'tangent';
  if (normalSpaceRaw !== 'tangent' && normalSpaceRaw !== 'world') {
    throw new RangeError(`defineMaterial: normalSpace must be 'tangent' or 'world', got ${JSON.stringify(normalSpaceRaw)}`);
  }
  const normalSpace = normalSpaceRaw;
  const heightUnitsRaw = opts.heightUnits ?? raw.heightUnits ?? 'normalized';
  if (heightUnitsRaw !== 'normalized' && heightUnitsRaw !== 'metres') {
    throw new RangeError(`defineMaterial: heightUnits must be 'normalized' or 'metres', got ${JSON.stringify(heightUnitsRaw)}`);
  }
  const heightUnits = heightUnitsRaw;
  const reliefRaw = opts.relief ?? raw.relief ?? 'none';
  const relief = reliefRaw === false || reliefRaw == null ? 'none' : reliefRaw;
  if (relief !== 'none' && relief !== 'pom') {
    throw new RangeError(`defineMaterial: relief must be 'none' or 'pom', got ${JSON.stringify(reliefRaw)}`);
  }
  const bandLimit = Boolean(opts.bandLimit ?? raw.bandLimit ?? (relief === 'pom'));
  const rawNs = opts.normalStrength ?? raw.normalStrength;
  const hUnitScale = heightUnits === 'metres' ? 1.0 : 0.35;
  const bumpScale = typeof rawNs === 'number' && Number.isFinite(rawNs) ? Math.max(0, rawNs) * hUnitScale : hUnitScale;

  const name = opts.name ?? raw.name ?? `material_${++materialSeq}`;
  const id = opts.id ?? raw.id ?? name;
  const matSourceTag = opts.sourceTag
    ? (typeof opts.sourceTag === 'string'
      ? makeSourceTag(opts.sourceTag, { file: opts.file ?? null, line: opts.line ?? null, kind: 'material' })
      : opts.sourceTag)
    : makeSourceTag(id, { file: opts.file ?? null, line: opts.line ?? null, kind: 'material' });
  const unit = (v) => clampNumber(v, 0, 1);
  const extTex = normalizeDefineTextures(opts.textures);
  const extTexSig = extTex ? Object.entries(extTex).map(([k, v]) => `${k}:${v.dimension}:${v.sampleType}:${v.samplerName ?? ''}`).join('|') : '';
  const cpuTexSamplers = createCpuTextureSamplers(extTex);

  const sampleIn = {
    pos: [0, 0, 0], normal: [0, 1, 0], uv: [0.5, 0.5], time: 0, curvature: 0, cavity: 1, thickness: 1,
    viewDir: [0, 0, 1], cameraPos: [0, 0, 2], tangent: [1, 0, 0, 1], uv1: [0.5, 0.5], localPos: [0, 0, 0], vertexScalar: 0,
    sceneAO: 1, contactProximity: 1, rainShelter: 0,
    ...(cpuTexSamplers ? cpuTexSamplers : null),
  };
  const chFlags = (has) => ({
    extendedChannels: Object.keys(OPTIONAL_MATERIAL_CHANNELS).filter(has),
    hasThickness: has('thickness'), hasClearcoatIor: has('clearcoatIor'), hasClearcoatNormal: has('clearcoatNormal'),
    hasNormal: has('normal'), hasSss: has('sss'), hasClearcoatRoughness: has('clearcoatRoughness'), normalSpace, heightUnits,
  });
  let sample, usedUniforms, isDynamic, estimatedCost, hash, fg;
  if (vtxPreBuilt) {
    const cv = compileVertexField(builderFn, { ...opts, normalSpace, bandLimit, relief, bumpScale, _preBuilt: vtxPreBuilt });
    const withCpuTex = (fn) => (cpuTexSamplers
      ? (inp) => fn({ ...inp, sampleTexture: inp?.sampleTexture ?? cpuTexSamplers.sampleTexture, loadTexture: inp?.loadTexture ?? cpuTexSamplers.loadTexture })
      : fn);
    const evalSurf = withCpuTex(cv.evalSurfaceCpu), evalVtx = withCpuTex(cv.evalVertexCpu);
    const ss = evalSurf(sampleIn), sKeys = new Set(Object.keys(ss));
    sample = {
      ...ss,
      color: Array.isArray(ss.color) ? ss.color : [0.8, 0.8, 0.8],
      roughness: typeof ss.roughness === 'number' ? ss.roughness : 0.5,
      metallic: typeof ss.metallic === 'number' ? ss.metallic : 0,
      height: typeof ss.height === 'number' ? ss.height : 0,
      clearcoat: typeof ss.clearcoat === 'number' ? ss.clearcoat : 0,
      emissive: Array.isArray(ss.emissive) ? ss.emissive : [0, 0, 0],
    };
    usedUniforms = cv.usedUniforms;
    const wgslMat = buildControlFlowMaterialCode(cv, sKeys, 'wgsl');
    const glslMat = buildControlFlowMaterialCode(cv, sKeys, 'glsl');
    hash = hashWgslStr(wgslMat + cv.wgslVertex + extTexSig + normalSpace + (heightUnits === 'metres' ? '|metres' : '') + (bandLimit ? `|bl:${bumpScale}` : '') + (relief === 'pom' ? '|pom' : ''));
    isDynamic = cv.usesTime || usedUniforms.length > 0;
    estimatedCost = 1;
    fg = {
      ast: null, wgsl: wgslMat, wgslVertex: cv.wgslVertex, wgslVertexModule: cv.wgsl, glsl: glslMat, cpu: evalSurf,
      heightCpu: cv.hasPom ? (inp) => evalSurf(inp).height ?? 0 : null,
      uniforms: usedUniforms, uniformLayout: layoutFieldUniformsStd140(usedUniforms), hasAnalyticalHeightGrad: false, heightGradFn: null,
      bandLimit, relief, hasPom: cv.hasPom, heightRange: cv.heightRange,
      ...chFlags((ch) => sKeys.has(ch)),
      hasVertexStage: cv.hasVertexStage, hasSurfaceStage: cv.hasSurfaceStage, hasControlFlow: cv.hasControlFlow,
      displacementSpace: cv.displacementSpace, maxDisplacement: cv.maxDisplacement, maxDisplacementSource: cv.maxDisplacementSource,
      autoDerivedNormal: cv.autoDerivedNormal, usesAnalyticalAd: cv.usesAnalyticalAd, evalVertexCpu: evalVtx, evalSurfaceCpu: evalSurf,
      vertexCompiled: cv, texturesUsed: cv.texturesUsed, hoistedNonUniformTextureIds: cv.hoistedNonUniformTextureIds, diagnostics: cv.diagnostics,
      hoistCandidates: [], sourceTags: [], optimizationReport: null, usedInputs: cv.usedInputs, usedHelpers: [],
    };
  } else {
    const optsNorm = { ...opts, normalSpace, bandLimit, relief, bumpScale };
    const channels = normalizeMaterialChannels(raw, optsNorm);
    const graph = analyzeFieldGraph(channels, optsNorm);
    const compiled = compileField(channels, { ...optsNorm, _graph: graph, fnName: opts.fnName ?? 'g4_eval_material' });
    // Sample representative PBR defaults via CSP-safe AST interpreter (avoids eager `new Function` under strict CSP)
    sample = evalGraphCpu(graph, sampleIn, bandLimit ? { bandLimit: true, bumpScale } : null);
    usedUniforms = compiled.uniforms;
    isDynamic = compiled.isDynamic;
    estimatedCost = compiled.estimatedCost;
    hash = (extTexSig || normalSpace !== 'tangent' || heightUnits !== 'normalized' || bandLimit || relief === 'pom')
      ? hashWgslStr(compiled.hash + extTexSig + (normalSpace === 'world' ? '|world' : '') + (heightUnits === 'metres' ? '|metres' : '') + (bandLimit ? `|bl:${bumpScale}` : '') + (relief === 'pom' ? '|pom' : ''))
      : compiled.hash;
    fg = {
      ast: channels, wgsl: compiled.wgsl, glsl: compiled.glsl, cpu: compiled.cpu, heightCpu: compiled.heightCpu,
      uniforms: usedUniforms, uniformLayout: compiled.uniformLayout,
      hasAnalyticalHeightGrad: compiled.hasAnalyticalHeightGrad, heightGradFn: compiled.heightGradFn,
      bandLimit, relief, hasPom: compiled.hasPom, heightRange: compiled.heightRange,
      ...chFlags((ch) => Object.hasOwn(channels, ch)),
      hoistCandidates: compiled.hoistCandidates, sourceTags: compiled.sourceTags, optimizationReport: compiled.optimizationReport,
      usedInputs: compiled.usedInputs, usedHelpers: compiled.usedHelpers,
    };
  }

  const uniformDefaults = {};
  for (const u of usedUniforms) uniformDefaults[u.name] = Array.isArray(u.defaultValue) ? [...u.defaultValue] : u.defaultValue;
  const settings = {};
  for (const key of SETTING_KEYS) {
    let value = opts[key] ?? raw[key];
    if (value instanceof Expr && key in sample) {
      value = key === 'clearcoatIor' ? clampNumber(sample[key], 1.0, 3.0)
        : key === 'thickness' ? Math.max(0, Number(sample[key]) || 0)
        : Array.isArray(sample[key]) ? sample[key].map(unit) : unit(sample[key]);
    }
    if (value != null) settings[key] = value;
  }

  return {
    kind: 'MaterialDesc', ...settings, id, name, normalSpace, heightUnits, ...(bandLimit ? { bandLimit: true } : null), ...(relief === 'pom' ? { relief: 'pom' } : null),
    // One sample of the graph, for whatever needs a plain colour (linting, picking a draw order, baking).
    color: sample.color.map(unit), roughness: unit(sample.roughness), metallic: unit(sample.metallic),
    height: sample.height, clearcoat: unit(sample.clearcoat), emissive: sample.emissive.map((v) => Math.max(0, v)),
    uniforms: uniformDefaults, isDynamic, estimatedCost, sourceTag: matSourceTag, hash,
    fieldGraph: { ...fg, ...(extTex ? { textures: extTex } : null), isDynamic, estimatedCost, hash },
  };
}
