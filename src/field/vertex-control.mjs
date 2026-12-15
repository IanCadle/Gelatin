// @gelatin/engine/field/vertex-control — Programmable Vertex Channels (`positionOffset`, `vertexNormal`, `maxDisplacement`)
// + Scoped Region-SSA Imperative Control Flow (`Var`, `If`/`ElseIf`/`Else`, TDR-Bounded `Loop`, `Break`, `Continue`)
// + Forward-Mode Dual-Number Analytical AD across control flow + Non-Uniform `textureSample` -> `textureSampleGrad` hoisting.
//
// Compiles ONE authored FieldGraph simultaneously to:
//   1. Baseline WebGPU 1.0 + Naga 31.0.1 WGSL (plus PBR / Depth / VSM Shadow / Pick / VisBuffer-TAA pass builders)
//   2. WebGL 2 GLSL ES 3.00
//   3. Float64 CPU JavaScript (1:1 exact vertex displacement + analytical normal parity for physics/raycasts/streaming)

import {
  Expr,
  TYPE_WIDTH,
  asExpr,
  splatTo,
  float,
  vec3,
  fmtFloat,
  createBuilderContext,
  add,
  sub,
  mul,
  div,
  lt,
  le,
  gt,
  ge,
  eq,
  ne,
  select,
  noise2D,
} from './ast.mjs';
import {
  WGSL_TYPE,
  fmtWgslLiteral,
  collectWgslHelpers,
  emitNodeExprWgsl,
} from './emit-wgsl.mjs';
import {
  fmtGlslLiteral,
  collectGlslHelpers,
  emitNodeExprGlsl,
} from './emit-glsl.mjs';
import { FIELD_JS_RUNTIME } from './emit-js.mjs';

export const MAX_LOOP_ITERATIONS = 256;

const COMP = ['x', 'y', 'z', 'w'];
const SWIZ_IDX = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3 };

const GLSL_TYPE = /* @__PURE__ */ Object.freeze({
  f32: 'float',
  vec2: 'vec2',
  vec3: 'vec3',
  vec4: 'vec4',
  bool: 'bool',
  i32: 'int',
});

const AD_SUPPORTED_OPS = /* @__PURE__ */ new Set([
  'const', 'input', 'vinput', 'uniform', 'varRef', 'loopIndex', 'toFloat',
  'construct', 'splat', 'swizzle',
  'add', 'sub', 'mul', 'div', 'neg', 'pow', 'sqrt', 'abs',
  'sin', 'cos', 'tan', 'exp', 'log',
  'min', 'max', 'clamp', 'saturate', 'mix', 'smoothstep', 'select',
  'dot', 'cross', 'length', 'distance', 'normalize',
  'noise2D', 'noise3D', 'fbm', 'fbm2D', 'ridged', 'ridged2D',
  'sdfSphere', 'sdfBox', 'repeat',
]);

// ---------------------------------------------------------------------------
// Extended Region-SSA AST Nodes (`VarExpr`, `LoopIndexExpr`, `VInputExpr`, `TexSampleExpr`)
// ---------------------------------------------------------------------------

function makeUniqueExpr(op, type, args, value, uniqueKey) {
  const e = new Expr(op, type, args, value);
  e.key = uniqueKey;
  return e;
}

function coerceToType(val, targetType) {
  const e = asExpr(val);
  if (e.type === targetType) return e;
  if (e.type === 'i32' && targetType === 'f32') return makeToFloatExpr(e);
  if (e.type === 'f32' && (targetType === 'vec2' || targetType === 'vec3' || targetType === 'vec4')) {
    return splatTo(e, targetType);
  }
  throw new TypeError(`Cannot assign/coerce expression of type '${e.type}' to '${targetType}'`);
}

function coerceForCompound(val, varType, op) {
  const e = asExpr(val);
  if (e.type === 'i32') {
    const f = makeToFloatExpr(e);
    return varType === 'f32' ? f : ((op === '*=' || op === '/=') ? f : splatTo(f, varType));
  }
  if (e.type === varType) return e;
  if (e.type === 'f32' && (varType === 'vec2' || varType === 'vec3' || varType === 'vec4')) {
    return (op === '*=' || op === '/=') ? e : splatTo(e, varType);
  }
  throw new TypeError(`Incompatible compound assignment '${op}' between '${varType}' and '${e.type}'`);
}

function makeToFloatExpr(x) {
  if (x instanceof LoopIndexExpr) {
    return makeUniqueExpr('toFloat', 'f32', [x], { indexName: x.indexName }, `toFloat<f32>(${x.indexName})`);
  }
  const e = asExpr(x);
  if (e.type === 'f32') return e;
  if (e.type === 'bool') return select(e, float(1.0), float(0.0));
  if (e.type === 'i32') {
    return makeUniqueExpr('toFloat', 'f32', [e], null, `toFloat<f32>(${e.key})`);
  }
  throw new TypeError(`toFloat expects i32, bool, or f32; got '${e.type}'`);
}

function asBoolCond(c) {
  const e = asExpr(c);
  if (e.type === 'bool') return e;
  if (e.type === 'f32') return gt(e, float(0.0));
  if (e.type === 'i32') return gt(makeToFloatExpr(e), float(0.0));
  throw new TypeError(`Condition must be bool or f32, got '${e.type}'`);
}

export class VarExpr extends Expr {
  constructor(varId, type, name, scope) {
    super('varRef', type, [], { varId, name, type });
    this.varId = varId;
    this.varName = name;
    this.key = `varRef<${type}>${varId}`;
    this._scope = scope;
  }

  read() {
    return this;
  }

  assign(rhs) {
    const expr = coerceToType(rhs, this.type);
    this._scope.pushStmt({ kind: 'varAssign', varId: this.varId, op: '=', type: this.type, expr });
    return this;
  }

  addAssign(rhs) {
    const expr = coerceForCompound(rhs, this.type, '+=');
    this._scope.pushStmt({ kind: 'varAssign', varId: this.varId, op: '+=', type: this.type, expr });
    return this;
  }

  subAssign(rhs) {
    const expr = coerceForCompound(rhs, this.type, '-=');
    this._scope.pushStmt({ kind: 'varAssign', varId: this.varId, op: '-=', type: this.type, expr });
    return this;
  }

  mulAssign(rhs) {
    const expr = coerceForCompound(rhs, this.type, '*=');
    this._scope.pushStmt({ kind: 'varAssign', varId: this.varId, op: '*=', type: this.type, expr });
    return this;
  }

  divAssign(rhs) {
    const expr = coerceForCompound(rhs, this.type, '/=');
    this._scope.pushStmt({ kind: 'varAssign', varId: this.varId, op: '/=', type: this.type, expr });
    return this;
  }
}

export class LoopIndexExpr extends Expr {
  constructor(indexName) {
    super('loopIndex', 'i32', [], { indexName });
    this.indexName = indexName;
    this.key = `loopIndex<i32>${indexName}`;
  }

  toFloat() { return makeToFloatExpr(this); }
  add(other) { return add(this.toFloat(), other); }
  sub(other) { return sub(this.toFloat(), other); }
  mul(other) { return mul(this.toFloat(), other); }
  div(other) { return div(this.toFloat(), other); }
  lt(other) { return lt(this.toFloat(), other); }
  le(other) { return le(this.toFloat(), other); }
  gt(other) { return gt(this.toFloat(), other); }
  ge(other) { return ge(this.toFloat(), other); }
  eq(other) { return eq(this.toFloat(), other); }
  ne(other) { return ne(this.toFloat(), other); }
}

class ScopeRecorder {
  constructor({ clampIterations = false, maxLoopIterations = MAX_LOOP_ITERATIONS } = {}) {
    this.rootBlock = { kind: 'block', statements: [] };
    this.stack = [this.rootBlock];
    this.controlDepth = 0; // > 0 when inside If / ElseIf / Else / Loop (non-uniform!)
    this.loopDepth = 0;
    this.varCounter = 0;
    this.loopCounter = 0;
    this.texSampleCounter = 0;
    this.vars = new Map(); // varId -> { varId, type, name }
    this.clampIterations = Boolean(clampIterations);
    this.maxLoopIterations = Math.min(MAX_LOOP_ITERATIONS, Math.max(1, Math.floor(maxLoopIterations)));
    this.diagnostics = [];
  }

  currentBlock() {
    return this.stack[this.stack.length - 1];
  }

  inNonUniform() {
    return this.controlDepth > 0;
  }

  pushStmt(stmt) {
    this.currentBlock().statements.push(stmt);
  }

  declareVar(initVal, name = null) {
    let initExpr;
    if (initVal instanceof LoopIndexExpr) initExpr = initVal.toFloat();
    else initExpr = asExpr(initVal);
    if (initExpr.type === 'i32') initExpr = makeToFloatExpr(initExpr);
    const varId = `v${this.varCounter++}`;
    const vHandle = new VarExpr(varId, initExpr.type, name || varId, this);
    this.vars.set(varId, { varId, type: initExpr.type, name: name || varId });
    this.pushStmt({ kind: 'varDecl', varId, type: initExpr.type, init: initExpr });
    return vHandle;
  }

  recordBlock(fn, arg, { nonUniform = false, isLoop = false } = {}) {
    const block = { kind: 'block', statements: [] };
    this.stack.push(block);
    if (nonUniform) this.controlDepth++;
    if (isLoop) this.loopDepth++;
    try {
      fn(arg);
    } finally {
      if (isLoop) this.loopDepth--;
      if (nonUniform) this.controlDepth--;
      this.stack.pop();
    }
    return block;
  }

  recordIf(cond, thenFn) {
    const condExpr = asBoolCond(cond);
    const thenBody = this.recordBlock(thenFn, undefined, { nonUniform: true });
    const stmt = { kind: 'if', branches: [{ cond: condExpr, body: thenBody }], elseBody: null };
    this.pushStmt(stmt);
    const chain = {
      ElseIf: (cond2, fn2) => {
        if (stmt.elseBody !== null) {
          throw new Error('FieldGraph If: cannot call .ElseIf() after .Else()');
        }
        const bBody = this.recordBlock(fn2, undefined, { nonUniform: true });
        stmt.branches.push({ cond: asBoolCond(cond2), body: bBody });
        return chain;
      },
      Else: (elseFn) => {
        if (stmt.elseBody !== null) {
          throw new Error('FieldGraph If: .Else() already defined on this branch');
        }
        stmt.elseBody = this.recordBlock(elseFn, undefined, { nonUniform: true });
        return chain;
      },
    };
    return chain;
  }

  recordLoop(countOrOpts, maybeOptsOrFn, maybeFn) {
    let countInput = countOrOpts;
    let loopOpts = {};
    let bodyFn = maybeFn;

    if (typeof maybeOptsOrFn === 'function') {
      bodyFn = maybeOptsOrFn;
      if (countOrOpts && typeof countOrOpts === 'object' && !(countOrOpts instanceof Expr)) {
        countInput = countOrOpts.count ?? countOrOpts.iterations ?? countOrOpts.maxIterations;
        loopOpts = countOrOpts;
      }
    } else if (typeof maybeFn === 'function') {
      loopOpts = maybeOptsOrFn || {};
    } else {
      throw new TypeError('FieldGraph Loop requires a body callback function');
    }

    const allowClamp = Boolean(loopOpts.clampIterations ?? this.clampIterations);
    const capLimit = this.maxLoopIterations;

    let isConstCount = false;
    let constCount = 0;
    let countExpr = null;
    let maxIterations = loopOpts.maxIterations ?? capLimit;

    if (typeof countInput === 'number') {
      if (!Number.isFinite(countInput) || countInput < 0) {
        throw new RangeError(`FieldGraph Loop count must be a non-negative finite number, got ${countInput}`);
      }
      const rounded = Math.floor(countInput);
      if (rounded > MAX_LOOP_ITERATIONS) {
        if (allowClamp) {
          this.diagnostics.push({
            level: 'warning',
            code: 'TDR_LOOP_CLAMPED',
            message: `Loop count ${rounded} clamped to TDR safety ceiling ${MAX_LOOP_ITERATIONS}`,
          });
          constCount = MAX_LOOP_ITERATIONS;
        } else {
          throw new RangeError(
            `TDR loop bound exceeded: static loop count ${rounded} exceeds safety ceiling ${MAX_LOOP_ITERATIONS}`
          );
        }
      } else {
        constCount = rounded;
      }
      isConstCount = true;
      maxIterations = constCount;
    } else if (countInput instanceof Expr && countInput.op === 'const' && countInput.type === 'f32') {
      const raw = Math.floor(countInput.value);
      if (raw < 0) throw new RangeError(`FieldGraph Loop count must be >= 0, got ${raw}`);
      if (raw > MAX_LOOP_ITERATIONS) {
        if (allowClamp) {
          this.diagnostics.push({
            level: 'warning',
            code: 'TDR_LOOP_CLAMPED',
            message: `Loop count ${raw} clamped to TDR safety ceiling ${MAX_LOOP_ITERATIONS}`,
          });
          constCount = MAX_LOOP_ITERATIONS;
        } else {
          throw new RangeError(
            `TDR loop bound exceeded: constant loop count ${raw} exceeds safety ceiling ${MAX_LOOP_ITERATIONS}`
          );
        }
      } else {
        constCount = raw;
      }
      isConstCount = true;
      maxIterations = constCount;
    } else {
      countExpr = countInput instanceof LoopIndexExpr ? countInput.toFloat() : asExpr(countInput);
      if (countExpr.type !== 'f32') {
        throw new TypeError(`FieldGraph Loop dynamic count must be f32, got '${countExpr.type}'`);
      }
      if (!Number.isFinite(maxIterations) || maxIterations < 0) {
        throw new RangeError(`FieldGraph Loop maxIterations must be a non-negative finite integer, got ${maxIterations}`);
      }
      maxIterations = Math.floor(maxIterations);
      if (maxIterations > MAX_LOOP_ITERATIONS) {
        if (allowClamp) {
          this.diagnostics.push({
            level: 'warning',
            code: 'TDR_LOOP_CLAMPED',
            message: `Loop maxIterations ${maxIterations} clamped to TDR safety ceiling ${MAX_LOOP_ITERATIONS}`,
          });
          maxIterations = MAX_LOOP_ITERATIONS;
        } else {
          throw new RangeError(
            `TDR loop bound exceeded: maxIterations ${maxIterations} exceeds safety ceiling ${MAX_LOOP_ITERATIONS}`
          );
        }
      }
    }

    const indexName = `i${this.loopCounter++}`;
    const idxExpr = new LoopIndexExpr(indexName);
    const loopCtrl = {
      i: idxExpr,
      index: idxExpr,
      Break: () => this.recordBreak(),
      Continue: () => this.recordContinue(),
    };
    const body = this.recordBlock(bodyFn, loopCtrl, { nonUniform: true, isLoop: true });
    this.pushStmt({
      kind: 'loop',
      indexName,
      isConstCount,
      constCount,
      countExpr,
      maxIterations,
      body,
    });
  }

  recordBreak() {
    if (this.loopDepth <= 0) throw new Error('FieldGraph Break() is only valid inside f.Loop(...)');
    this.pushStmt({ kind: 'break' });
  }

  recordContinue() {
    if (this.loopDepth <= 0) throw new Error('FieldGraph Continue() is only valid inside f.Loop(...)');
    this.pushStmt({ kind: 'continue' });
  }

  recordTextureSample(uvInput, opts = {}) {
    const uvExpr = coerceToType(uvInput, 'vec2');
    const sampleId = this.texSampleCounter++;
    const texture = String(opts.texture ?? 'u_fieldTex');
    const sampler = String(opts.sampler ?? 'u_fieldSamp');
    return makeUniqueExpr(
      'texSample',
      'vec4',
      [uvExpr],
      { sampleId, texture, sampler, inNonUniform: this.inNonUniform() },
      `texSample<vec4>#${sampleId}`
    );
  }
}

/**
 * Create an imperative + vertex-capable FieldGraph builder context extending `createBuilderContext()`.
 */
export function createVertexFieldContext(opts = {}) {
  const base = createBuilderContext();
  const scope = new ScopeRecorder(opts);

  const tangent = makeUniqueExpr('vinput', 'vec4', [], 'tangent', 'vinput<vec4>tangent');
  const prevTime = makeUniqueExpr('vinput', 'f32', [], 'prevTime', 'vinput<f32>prevTime');
  const instanceId = makeUniqueExpr('vinput', 'f32', [], 'instanceId', 'vinput<f32>instanceId');
  const vertexColor = makeUniqueExpr('vinput', 'vec4', [], 'vertexColor', 'vinput<vec4>vertexColor');

  const ctx = {
    ...base,
    noise2D,
    // Additional vertex-stage inputs
    tangent,
    prevTime,
    instanceId,
    vertexColor,
    // Imperative Region-SSA control flow
    Var: (initVal, name) => scope.declareVar(initVal, name),
    If: (cond, thenFn) => scope.recordIf(cond, thenFn),
    Loop: (a, b, c) => scope.recordLoop(a, b, c),
    Break: () => scope.recordBreak(),
    Continue: () => scope.recordContinue(),
    toFloat: (x) => makeToFloatExpr(x),
    // Uniformity-safe texture sampling (auto-lowers inside If/Loop -> hoisted dpdx/dpdy + textureSampleGrad!)
    sampleTexture: (uvExpr, texOpts) => scope.recordTextureSample(uvExpr, texOpts),
    textureSample: (uvExpr, texOpts) => scope.recordTextureSample(uvExpr, texOpts),
  };

  return { ctx, scope };
}

// ---------------------------------------------------------------------------
// Graph Analysis: Inputs, Uniforms, Helpers, Texture Samples, AD Eligibility, Interval Bounds
// ---------------------------------------------------------------------------

function walkExpr(expr, visit) {
  if (!expr || typeof expr !== 'object') return;
  const seen = new Set();
  const stack = [expr];
  while (stack.length > 0) {
    const n = stack.pop();
    if (!n || seen.has(n.key)) continue;
    seen.add(n.key);
    visit(n);
    if (Array.isArray(n.args)) {
      for (let i = n.args.length - 1; i >= 0; i--) {
        if (n.args[i] && !seen.has(n.args[i].key)) stack.push(n.args[i]);
      }
    }
  }
}

function walkBlockExprs(block, visitStmt, visitExpr) {
  if (!block || !Array.isArray(block.statements)) return;
  for (const st of block.statements) {
    if (visitStmt) visitStmt(st);
    if (st.kind === 'varDecl') {
      walkExpr(st.init, visitExpr);
    } else if (st.kind === 'varAssign') {
      walkExpr(st.expr, visitExpr);
    } else if (st.kind === 'if') {
      for (const br of st.branches) {
        walkExpr(br.cond, visitExpr);
        walkBlockExprs(br.body, visitStmt, visitExpr);
      }
      if (st.elseBody) walkBlockExprs(st.elseBody, visitStmt, visitExpr);
    } else if (st.kind === 'loop') {
      if (st.countExpr) walkExpr(st.countExpr, visitExpr);
      walkBlockExprs(st.body, visitStmt, visitExpr);
    }
  }
}

function exprDependsOnLocalState(expr) {
  let dep = false;
  walkExpr(expr, (n) => {
    if (n.op === 'varRef' || n.op === 'loopIndex') dep = true;
  });
  return dep;
}

function collectHelpersForOp(node, helperSet, isAd) {
  const t = node.type;
  switch (node.op) {
    case 'mod': helperSet.add(`mod_${t}`); break;
    case 'pow': {
      const expArg = node.args[1];
      if (expArg && expArg.op === 'const') {
        const isAllVal = (v) => Array.isArray(expArg.value) ? expArg.value.every((x) => x === v) : expArg.value === v;
        if (isAllVal(2)) { helperSet.add(`pow2_${t}`); break; }
        if (isAllVal(3)) { helperSet.add(`pow3_${t}`); break; }
      }
      helperSet.add('pow_f32');
      if (t !== 'f32') helperSet.add(`pow_${t}`);
      break;
    }
    case 'normalize': helperSet.add(`normalize_${t}`); break;
    case 'smoothstep':
      helperSet.add('smoothstep_f32');
      if (t !== 'f32') helperSet.add(`smoothstep_${t}`);
      if (isAd) helperSet.add('dsmoothstep');
      break;
    case 'atan2':
      helperSet.add('atan2_f32');
      if (t !== 'f32') helperSet.add(`atan2_${t}`);
      break;
    case 'noise2D':
      helperSet.add('pcg2d'); helperSet.add('hash_lat2'); helperSet.add('grad2_vec');
      helperSet.add(isAd ? 'noise2d_d' : 'noise2d');
      break;
    case 'noise3D':
      helperSet.add('pcg3d'); helperSet.add('hash_lat');
      if (isAd) { helperSet.add('grad3_vec'); helperSet.add('noise3d_d'); }
      else { helperSet.add('grad3'); helperSet.add('noise3d'); }
      break;
    case 'fbm':
      helperSet.add('pcg3d'); helperSet.add('hash_lat');
      if (isAd) { helperSet.add('grad3_vec'); helperSet.add('noise3d_d'); helperSet.add(`fbm_d_${node.value.octaves}`); }
      else { helperSet.add('grad3'); helperSet.add('noise3d'); helperSet.add(`fbm_${node.value.octaves}`); }
      break;
    case 'fbm2D':
      helperSet.add('pcg2d'); helperSet.add('hash_lat2'); helperSet.add('grad2_vec');
      if (isAd) { helperSet.add('noise2d_d'); helperSet.add(`fbm2d_d_${node.value.octaves}`); }
      else { helperSet.add('noise2d'); helperSet.add(`fbm2d_${node.value.octaves}`); }
      break;
    case 'ridged':
      helperSet.add('pcg3d'); helperSet.add('hash_lat');
      if (isAd) { helperSet.add('grad3_vec'); helperSet.add('noise3d_d'); helperSet.add(`ridged_d_${node.value.octaves}`); }
      else { helperSet.add('grad3'); helperSet.add('noise3d'); helperSet.add(`ridged_${node.value.octaves}`); }
      break;
    case 'ridged2D':
      helperSet.add('pcg2d'); helperSet.add('hash_lat2'); helperSet.add('grad2_vec');
      if (isAd) { helperSet.add('noise2d_d'); helperSet.add(`ridged2d_d_${node.value.octaves}`); }
      else { helperSet.add('noise2d'); helperSet.add(`ridged2d_${node.value.octaves}`); }
      break;
    case 'voronoi':
      helperSet.add('pcg3d'); helperSet.add('hash33'); helperSet.add('voronoi');
      break;
    case 'voronoi2D':
      helperSet.add('pcg2d'); helperSet.add('hash22'); helperSet.add('voronoi2d');
      break;
    case 'voronoi3Ext':
      helperSet.add('pcg3d'); helperSet.add('hash33'); helperSet.add('hash3'); helperSet.add('voronoi3_ext');
      break;
    case 'voronoi2Ext':
      helperSet.add('pcg2d'); helperSet.add('hash22'); helperSet.add('hash2'); helperSet.add('voronoi2_ext');
      break;
    case 'checker': helperSet.add('checker'); break;
    case 'sdfSphere': helperSet.add('sdf_sphere'); break;
    case 'sdfBox': helperSet.add('sdf_box'); break;
    case 'sdfCylinder': helperSet.add('sdf_cylinder'); break;
    case 'sdfTorus': helperSet.add('sdf_torus'); break;
    case 'sdfCapsule': helperSet.add('sdf_capsule'); break;
    case 'smoothUnion': helperSet.add('smooth_union'); break;
    case 'smoothSubtract': helperSet.add('smooth_subtract'); break;
    case 'smoothIntersect': helperSet.add('smooth_intersect'); break;
    case 'repeat': helperSet.add('repeat'); break;
    default: break;
  }
}

// ---------------------------------------------------------------------------
// Conservative Interval Arithmetic for Automatic `maxDisplacement`
// ---------------------------------------------------------------------------

function ivUnbounded(w) {
  return Array.from({ length: w }, () => [-Infinity, Infinity]);
}

function ivConst(val, w) {
  if (Array.isArray(val)) return val.map((v) => [v, v]);
  return Array.from({ length: w }, () => [val, val]);
}

function ivBin(a, b, fn) {
  const w = Math.max(a.length, b.length);
  const out = new Array(w);
  for (let i = 0; i < w; i++) {
    const ia = a[Math.min(i, a.length - 1)];
    const ib = b[Math.min(i, b.length - 1)];
    out[i] = fn(ia, ib);
  }
  return out;
}

function ivAddPair(a, b) { return [a[0] + b[0], a[1] + b[1]]; }
function ivSubPair(a, b) { return [a[0] - b[1], a[1] - b[0]]; }
function ivMulPair(a, b) {
  if (!Number.isFinite(a[0]) || !Number.isFinite(a[1]) || !Number.isFinite(b[0]) || !Number.isFinite(b[1])) {
    if ((a[0] === 0 && a[1] === 0) || (b[0] === 0 && b[1] === 0)) return [0, 0];
    return [-Infinity, Infinity];
  }
  const p0 = a[0] * b[0], p1 = a[0] * b[1], p2 = a[1] * b[0], p3 = a[1] * b[1];
  return [Math.min(p0, p1, p2, p3), Math.max(p0, p1, p2, p3)];
}
function ivDivPair(a, b) {
  if (!Number.isFinite(a[0]) || !Number.isFinite(a[1]) || !Number.isFinite(b[0]) || !Number.isFinite(b[1])) {
    return [-Infinity, Infinity];
  }
  if (b[0] <= 0 && b[1] >= 0) return [-Infinity, Infinity];
  return ivMulPair(a, [1 / b[1], 1 / b[0]]);
}
function ivJoin(a, b) {
  return a.map((ia, i) => [Math.min(ia[0], b[i][0]), Math.max(ia[1], b[i][1])]);
}

function evalExprInterval(expr, varIntervals, loopIntervals) {
  const w = TYPE_WIDTH[expr.type] ?? 1;
  switch (expr.op) {
    case 'const':
      return expr.type === 'bool' ? [[0, 1]] : ivConst(expr.value, w);
    case 'varRef':
      return varIntervals.get(expr.value.varId) ?? ivUnbounded(w);
    case 'loopIndex':
      return loopIntervals.get(expr.value.indexName) ?? [[0, MAX_LOOP_ITERATIONS]];
    case 'toFloat':
      return evalExprInterval(expr.args[0], varIntervals, loopIntervals);
    case 'input':
    case 'vinput': {
      const name = expr.value;
      if (name === 'normal' || name === 'viewDir') return Array.from({ length: 3 }, () => [-1, 1]);
      if (name === 'uv') return [[0, 1], [0, 1]];
      if (name === 'vertexColor') return [[0, 1], [0, 1], [0, 1], [0, 1]];
      if (name === 'cavity' || name === 'thickness') return [[0, 1]];
      return ivUnbounded(w);
    }
    case 'uniform': {
      const dv = expr.value.defaultValue;
      return ivConst(dv, w);
    }
    case 'splat': {
      const s = evalExprInterval(expr.args[0], varIntervals, loopIntervals)[0];
      return Array.from({ length: w }, () => [s[0], s[1]]);
    }
    case 'construct': {
      const out = [];
      for (const a of expr.args) out.push(...evalExprInterval(a, varIntervals, loopIntervals));
      return out;
    }
    case 'swizzle': {
      const src = evalExprInterval(expr.args[0], varIntervals, loopIntervals);
      return Array.from(expr.value).map((ch) => [...src[SWIZ_IDX[ch]]]);
    }
    case 'add': return ivBin(evalExprInterval(expr.args[0], varIntervals, loopIntervals), evalExprInterval(expr.args[1], varIntervals, loopIntervals), ivAddPair);
    case 'sub': return ivBin(evalExprInterval(expr.args[0], varIntervals, loopIntervals), evalExprInterval(expr.args[1], varIntervals, loopIntervals), ivSubPair);
    case 'mul': return ivBin(evalExprInterval(expr.args[0], varIntervals, loopIntervals), evalExprInterval(expr.args[1], varIntervals, loopIntervals), ivMulPair);
    case 'div': return ivBin(evalExprInterval(expr.args[0], varIntervals, loopIntervals), evalExprInterval(expr.args[1], varIntervals, loopIntervals), ivDivPair);
    case 'neg': return evalExprInterval(expr.args[0], varIntervals, loopIntervals).map(([lo, hi]) => [-hi, -lo]);
    case 'abs': return evalExprInterval(expr.args[0], varIntervals, loopIntervals).map(([lo, hi]) => {
      if (lo >= 0) return [lo, hi];
      if (hi <= 0) return [-hi, -lo];
      return [0, Math.max(-lo, hi)];
    });
    case 'sin':
    case 'cos':
      return Array.from({ length: w }, () => [-1, 1]);
    case 'fract':
    case 'saturate':
    case 'smoothstep':
    case 'step':
    case 'noise2D':
    case 'noise3D':
    case 'fbm':
    case 'fbm2D':
    case 'ridged':
    case 'ridged2D':
    case 'voronoi':
    case 'voronoi2D':
    case 'checker':
      return Array.from({ length: w }, () => [0, 1]);
    case 'sign':
      return Array.from({ length: w }, () => [-1, 1]);
    case 'normalize':
      return Array.from({ length: w }, () => [-1, 1]);
    case 'clamp': {
      const ix = evalExprInterval(expr.args[0], varIntervals, loopIntervals);
      const ilo = evalExprInterval(expr.args[1], varIntervals, loopIntervals);
      const ihi = evalExprInterval(expr.args[2], varIntervals, loopIntervals);
      return ix.map((x, i) => [
        Math.max(x[0], ilo[Math.min(i, ilo.length - 1)][0]),
        Math.min(x[1], ihi[Math.min(i, ihi.length - 1)][1]),
      ]);
    }
    case 'min': return ivBin(evalExprInterval(expr.args[0], varIntervals, loopIntervals), evalExprInterval(expr.args[1], varIntervals, loopIntervals), (a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1])]);
    case 'max': return ivBin(evalExprInterval(expr.args[0], varIntervals, loopIntervals), evalExprInterval(expr.args[1], varIntervals, loopIntervals), (a, b) => [Math.max(a[0], b[0]), Math.max(a[1], b[1])]);
    case 'mix': {
      const ia = evalExprInterval(expr.args[0], varIntervals, loopIntervals);
      const ib = evalExprInterval(expr.args[1], varIntervals, loopIntervals);
      return ivJoin(ia, ib);
    }
    case 'select': {
      const ia = evalExprInterval(expr.args[1], varIntervals, loopIntervals);
      const ib = evalExprInterval(expr.args[2], varIntervals, loopIntervals);
      return ivJoin(ia, ib);
    }
    case 'pow': {
      const ia = evalExprInterval(expr.args[0], varIntervals, loopIntervals);
      const ib = evalExprInterval(expr.args[1], varIntervals, loopIntervals);
      return ivBin(ia, ib, (a, b) => {
        if (a[0] > 0 && Number.isFinite(a[1]) && Number.isFinite(b[0]) && Number.isFinite(b[1])) {
          const vals = [Math.pow(a[0], b[0]), Math.pow(a[0], b[1]), Math.pow(a[1], b[0]), Math.pow(a[1], b[1])];
          return [Math.min(...vals), Math.max(...vals)];
        }
        return [-Infinity, Infinity];
      });
    }
    default:
      return ivUnbounded(w);
  }
}

function evalBlockIntervals(block, varIntervals, loopIntervals) {
  for (const st of block.statements) {
    if (st.kind === 'varDecl') {
      varIntervals.set(st.varId, evalExprInterval(st.init, varIntervals, loopIntervals));
    } else if (st.kind === 'varAssign') {
      const prev = varIntervals.get(st.varId) ?? ivUnbounded(TYPE_WIDTH[st.type] ?? 1);
      const rhs = evalExprInterval(st.expr, varIntervals, loopIntervals);
      let next;
      if (st.op === '=') next = rhs;
      else if (st.op === '+=') next = ivBin(prev, rhs, ivAddPair);
      else if (st.op === '-=') next = ivBin(prev, rhs, ivSubPair);
      else if (st.op === '*=') next = ivBin(prev, rhs, ivMulPair);
      else next = ivBin(prev, rhs, ivDivPair);
      varIntervals.set(st.varId, next);
    } else if (st.kind === 'if') {
      const before = new Map(Array.from(varIntervals.entries(), ([k, v]) => [k, v.map((r) => [...r])]));
      const branchMaps = [];
      for (const br of st.branches) {
        const bm = new Map(Array.from(before.entries(), ([k, v]) => [k, v.map((r) => [...r])]));
        evalBlockIntervals(br.body, bm, loopIntervals);
        branchMaps.push(bm);
      }
      if (st.elseBody) {
        const em = new Map(Array.from(before.entries(), ([k, v]) => [k, v.map((r) => [...r])]));
        evalBlockIntervals(st.elseBody, em, loopIntervals);
        branchMaps.push(em);
      } else {
        branchMaps.push(before);
      }
      for (const k of varIntervals.keys()) {
        let acc = branchMaps[0].get(k);
        for (let bi = 1; bi < branchMaps.length; bi++) {
          const cur = branchMaps[bi].get(k);
          if (acc && cur) acc = ivJoin(acc, cur);
        }
        if (acc) varIntervals.set(k, acc);
      }
    } else if (st.kind === 'loop') {
      const count = st.isConstCount ? st.constCount : st.maxIterations;
      if (st.isConstCount && count <= 32) {
        for (let iter = 0; iter < count; iter++) {
          loopIntervals.set(st.indexName, [[iter, iter]]);
          evalBlockIntervals(st.body, varIntervals, loopIntervals);
        }
        loopIntervals.delete(st.indexName);
      } else {
        loopIntervals.set(st.indexName, [[0, Math.max(0, count - 1)]]);
        for (let pass = 0; pass < Math.min(count, 8); pass++) {
          evalBlockIntervals(st.body, varIntervals, loopIntervals);
        }
        loopIntervals.delete(st.indexName);
      }
    }
  }
}

function deriveMaxDisplacement(rootBlock, posOffsetExpr) {
  const varIv = new Map();
  const loopIv = new Map();
  evalBlockIntervals(rootBlock, varIv, loopIv);
  const iv = evalExprInterval(posOffsetExpr, varIv, loopIv);
  const maxComp = iv.map(([lo, hi]) => Math.max(Math.abs(lo), Math.abs(hi)));
  if (maxComp.every((v) => Number.isFinite(v))) {
    return {
      value: Math.hypot(maxComp[0] ?? 0, maxComp[1] ?? 0, maxComp[2] ?? 0),
      source: 'interval-arithmetic',
      componentBounds: iv,
    };
  }
  return {
    value: 0,
    source: 'unbounded-fallback',
    componentBounds: iv,
  };
}

// ---------------------------------------------------------------------------
// Unified Expression Emitter (WGSL & GLSL 300 es, with Primal + Forward-Mode Dual AD)
// ---------------------------------------------------------------------------

function topoSortExpr(root) {
  const visited = new Set();
  const topo = [];
  const stack = [{ node: root, idx: 0 }];
  while (stack.length > 0) {
    const top = stack[stack.length - 1];
    const n = top.node;
    if (top.idx === 0) {
      if (visited.has(n.key)) { stack.pop(); continue; }
    }
    if (n.args && top.idx < n.args.length) {
      const c = n.args[top.idx++];
      if (c && !visited.has(c.key)) stack.push({ node: c, idx: 0 });
    } else {
      stack.pop();
      if (!visited.has(n.key)) {
        visited.add(n.key);
        topo.push(n);
      }
    }
  }
  return topo;
}

function emitExprSingleTarget(node, ref, target, ctx) {
  const isWgsl = target === 'wgsl';
  switch (node.op) {
    case 'const':
      if (node.type === 'i32') return isWgsl ? `${Math.trunc(node.value)}i` : String(Math.trunc(node.value));
      return isWgsl ? fmtWgslLiteral(node.type, node.value) : fmtGlslLiteral(node.type, node.value);
    case 'input':
      if (node.value === 'time' && ctx.timeVar) return ctx.timeVar;
      return `inp.${node.value}`;
    case 'vinput':
      return `inp.${node.value}`;
    case 'varRef':
      return node.value.varId;
    case 'loopIndex':
      return node.value.indexName;
    case 'toFloat': {
      const a0 = ref(node.args[0]);
      return isWgsl ? `f32(${a0})` : `float(${a0})`;
    }
    case 'texSample': {
      const a0 = ref(node.args[0]);
      const { sampleId, texture, sampler, inNonUniform } = node.value;
      if (ctx.stage === 'vertex') {
        return isWgsl
          ? `textureSampleLevel(${texture}, ${sampler}, ${a0}, 0.0)`
          : `textureLod(${texture}, ${a0}, 0.0)`;
      }
      if (inNonUniform) {
        const hoist = ctx.hoistedGrads.get(sampleId);
        const ddxVar = hoist ? hoist.ddxVar : ctx.fallbackDdxVar;
        const ddyVar = hoist ? hoist.ddyVar : ctx.fallbackDdyVar;
        return isWgsl
          ? `textureSampleGrad(${texture}, ${sampler}, ${a0}, ${ddxVar}, ${ddyVar})`
          : `textureGrad(${texture}, ${a0}, ${ddxVar}, ${ddyVar})`;
      }
      return isWgsl
        ? `textureSample(${texture}, ${sampler}, ${a0})`
        : `texture(${texture}, ${a0})`;
    }
    default:
      return isWgsl ? emitNodeExprWgsl(node, ref, 'struct', false) : emitNodeExprGlsl(node, ref, 'struct');
  }
}

/**
 * Emit primal (+ optional forward-mode dual AD w.r.t. `pos`) for a single expression DAG
 * into `lines` at `indent`. Returns `{ valRef, derComps }` where `derComps` is an array of `w`
 * `vec3` expressions representing `d(val[k])/dpos`.
 */
function emitExprWithAd(expr, target, indent, lines, ctx, wantAd) {
  const isWgsl = target === 'wgsl';
  const v3T = isWgsl ? 'vec3<f32>' : 'vec3';
  const v3Zero = `${v3T}(0.0)`;
  const decl = (name, typeStr, rhs) => (isWgsl ? `${indent}let ${name} : ${typeStr} = ${rhs};` : `${indent}${typeStr} ${name} = ${rhs};`);
  const sel = (fVal, tVal, cond) => (isWgsl ? `select(${fVal}, ${tVal}, ${cond})` : `((${cond}) ? (${tVal}) : (${fVal}))`);

  const topo = topoSortExpr(expr);
  const vName = new Map();
  const dComps = new Map();
  const depPos = new Set();

  for (const n of topo) {
    if (n.op === 'input' && n.value === 'pos') depPos.add(n.key);
    else if (n.op === 'varRef') depPos.add(n.key); // mutable Var may carry pos derivative!
    else if (n.args && n.args.some((c) => depPos.has(c.key))) depPos.add(n.key);
  }

  const refV = (c) => vName.get(c.key);
  const valComp = (node, k) => {
    const v = vName.get(node.key);
    return (node.type === 'f32' || node.type === 'i32' || node.type === 'bool') ? v : `${v}.${COMP[k]}`;
  };
  const derComp = (node, k) => {
    if (!wantAd || !depPos.has(node.key)) return v3Zero;
    const dc = dComps.get(node.key);
    if (!dc) return v3Zero;
    return (node.type === 'f32') ? dc[0] : dc[k];
  };
  const derDotVec = (compExprs, vecExpr, swiz = COMP) =>
    `(${compExprs.map((c, k) => `(${c} * ${vecExpr}.${swiz[k]})`).join(' + ')})`;

  for (let i = 0; i < topo.length; i++) {
    const node = topo[i];
    const id = ctx.nextTmp();
    const vn = `_v${id}`;
    const dn = `_d${id}`;
    const w = TYPE_WIDTH[node.type] ?? 1;
    const hasD = wantAd && depPos.has(node.key) && node.type !== 'bool' && node.type !== 'i32';
    const typeStr = isWgsl ? (WGSL_TYPE[node.type] ?? 'i32') : GLSL_TYPE[node.type];

    // Fast-path leaves without binding redundant temps
    if (node.op === 'const' || node.op === 'input' || node.op === 'vinput' || node.op === 'uniform' || node.op === 'loopIndex') {
      vName.set(node.key, emitExprSingleTarget(node, refV, target, ctx));
      if (hasD && node.op === 'input' && node.value === 'pos') {
        dComps.set(node.key, [`${v3T}(1.0, 0.0, 0.0)`, `${v3T}(0.0, 1.0, 0.0)`, `${v3T}(0.0, 0.0, 1.0)`]);
      }
      continue;
    }
    if (node.op === 'varRef') {
      vName.set(node.key, node.value.varId);
      if (hasD) {
        dComps.set(node.key, Array.from({ length: w }, (_, k) => `d_${node.value.varId}_${k}`));
      }
      continue;
    }

    // Fused AD noise / fractal primitives (WGSL only; GLSL uses finite-diff fallback for noise inside AD)
    if (hasD && isWgsl && (node.op === 'noise2D' || node.op === 'noise3D' || node.op === 'fbm' || node.op === 'fbm2D' || node.op === 'ridged' || node.op === 'ridged2D')) {
      const a0 = node.args[0];
      const va0 = vName.get(a0.key);
      let call;
      let is2 = false;
      if (node.op === 'noise2D') { is2 = true; call = `g4_noise2d_d(${va0})`; }
      else if (node.op === 'noise3D') { call = `g4_noise3d_d(${va0})`; }
      else if (node.op === 'fbm') { call = `g4_fbm_d_${node.value.octaves}(${va0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`; }
      else if (node.op === 'fbm2D') { is2 = true; call = `g4_fbm2d_d_${node.value.octaves}(${va0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`; }
      else if (node.op === 'ridged') { call = `g4_ridged_d_${node.value.octaves}(${va0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`; }
      else { is2 = true; call = `g4_ridged2d_d_${node.value.octaves}(${va0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`; }
      const dType = is2 ? 'vec3<f32>' : 'vec4<f32>';
      const gSwiz = is2 ? ['y', 'z'] : ['y', 'z', 'w'];
      const da0Comps = is2 ? [derComp(a0, 0), derComp(a0, 1)] : [derComp(a0, 0), derComp(a0, 1), derComp(a0, 2)];
      lines.push(decl(`_an${id}`, dType, call));
      lines.push(decl(vn, 'f32', `_an${id}.x`));
      lines.push(decl(dn, v3T, derDotVec(da0Comps, `_an${id}`, gSwiz)));
      vName.set(node.key, vn);
      dComps.set(node.key, [dn]);
      continue;
    }

    // Standard primal evaluation
    const primalCode = emitExprSingleTarget(node, refV, target, ctx);
    lines.push(decl(vn, typeStr, primalCode));
    vName.set(node.key, vn);
    if (!hasD) continue;

    let derExprs;
    switch (node.op) {
      case 'splat': {
        const da = derComp(node.args[0], 0);
        derExprs = new Array(w).fill(da);
        break;
      }
      case 'construct': {
        derExprs = [];
        for (const arg of node.args) {
          const aw = TYPE_WIDTH[arg.type] ?? 1;
          for (let k = 0; k < aw; k++) derExprs.push(derComp(arg, k));
        }
        break;
      }
      case 'swizzle': {
        const src = node.args[0];
        derExprs = Array.from(node.value).map((ch) => derComp(src, SWIZ_IDX[ch]));
        break;
      }
      case 'add': {
        const [a, b] = node.args;
        derExprs = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} + ${derComp(b, k)})`);
        break;
      }
      case 'sub': {
        const [a, b] = node.args;
        derExprs = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} - ${derComp(b, k)})`);
        break;
      }
      case 'neg': {
        const a = node.args[0];
        derExprs = Array.from({ length: w }, (_, k) => `(-${derComp(a, k)})`);
        break;
      }
      case 'mul': {
        const [a, b] = node.args;
        const ha = depPos.has(a.key), hb = depPos.has(b.key);
        derExprs = Array.from({ length: w }, (_, k) => {
          const va = valComp(a, Math.min(k, (TYPE_WIDTH[a.type] ?? 1) - 1));
          const vb = valComp(b, Math.min(k, (TYPE_WIDTH[b.type] ?? 1) - 1));
          const da = derComp(a, Math.min(k, (TYPE_WIDTH[a.type] ?? 1) - 1));
          const db = derComp(b, Math.min(k, (TYPE_WIDTH[b.type] ?? 1) - 1));
          if (ha && hb) return `(${da} * ${vb} + ${db} * ${va})`;
          if (ha) return `(${da} * ${vb})`;
          return `(${db} * ${va})`;
        });
        break;
      }
      case 'div': {
        const [a, b] = node.args;
        const ha = depPos.has(a.key), hb = depPos.has(b.key);
        derExprs = Array.from({ length: w }, (_, k) => {
          const va = valComp(a, Math.min(k, (TYPE_WIDTH[a.type] ?? 1) - 1));
          const vb = valComp(b, Math.min(k, (TYPE_WIDTH[b.type] ?? 1) - 1));
          const da = derComp(a, Math.min(k, (TYPE_WIDTH[a.type] ?? 1) - 1));
          const db = derComp(b, Math.min(k, (TYPE_WIDTH[b.type] ?? 1) - 1));
          const safeB = sel('1.0', vb, `abs(${vb}) > 1e-12`);
          if (ha && !hb) return sel(v3Zero, `${da} / ${safeB}`, `abs(${vb}) > 1e-12`);
          if (!ha && hb) return sel(v3Zero, `(${db} * (-${va})) / (${safeB} * ${safeB})`, `abs(${vb}) > 1e-12`);
          return sel(v3Zero, `(${da} * ${vb} - ${db} * ${va}) / (${safeB} * ${safeB})`, `abs(${vb}) > 1e-12`);
        });
        break;
      }
      case 'pow': {
        const [a, b] = node.args;
        const ha = depPos.has(a.key), hb = depPos.has(b.key);
        derExprs = Array.from({ length: w }, (_, k) => {
          const va = valComp(a, k), vb = valComp(b, k), vr = valComp(node, k);
          const tA = ha
            ? sel(v3Zero, `(${vb} * g4_pow_f32(${va}, ${vb} - 1.0)) * ${derComp(a, k)}`, `(${vb} != 0.0) && (abs(${va}) > 1e-12 || ${vb} >= 1.0)`)
            : '';
          const tB = hb
            ? sel(v3Zero, `(${vr} * log(max(abs(${va}), 1e-12))) * ${derComp(b, k)}`, `${va} > 1e-12`)
            : '';
          if (tA && tB) return `(${tA} + ${tB})`;
          return tA || tB || v3Zero;
        });
        break;
      }
      case 'sqrt': {
        const a = node.args[0];
        derExprs = Array.from({ length: w }, (_, k) =>
          sel(v3Zero, `${derComp(a, k)} * (0.5 / max(${valComp(node, k)}, 1e-8))`, `${valComp(a, k)} > 1e-12`)
        );
        break;
      }
      case 'abs': {
        const a = node.args[0];
        derExprs = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} * sign(${valComp(a, k)}))`);
        break;
      }
      case 'sin': {
        const a = node.args[0];
        derExprs = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} * cos(${valComp(a, k)}))`);
        break;
      }
      case 'cos': {
        const a = node.args[0];
        derExprs = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} * (-sin(${valComp(a, k)})))`);
        break;
      }
      case 'tan': {
        const a = node.args[0];
        derExprs = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} / max(cos(${valComp(a, k)}) * cos(${valComp(a, k)}), 1e-8))`);
        break;
      }
      case 'exp': {
        const a = node.args[0];
        derExprs = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} * ${valComp(node, k)})`);
        break;
      }
      case 'log': {
        const a = node.args[0];
        derExprs = Array.from({ length: w }, (_, k) =>
          sel(v3Zero, `${derComp(a, k)} / max(${valComp(a, k)}, 1e-12)`, `${valComp(a, k)} > 1e-12`)
        );
        break;
      }
      case 'min': {
        const [a, b] = node.args;
        derExprs = Array.from({ length: w }, (_, k) => sel(derComp(b, k), derComp(a, k), `${valComp(a, k)} <= ${valComp(b, k)}`));
        break;
      }
      case 'max': {
        const [a, b] = node.args;
        derExprs = Array.from({ length: w }, (_, k) => sel(derComp(b, k), derComp(a, k), `${valComp(a, k)} >= ${valComp(b, k)}`));
        break;
      }
      case 'clamp': {
        const [x, lo, hi] = node.args;
        derExprs = Array.from({ length: w }, (_, k) =>
          sel(sel(derComp(x, k), derComp(hi, k), `${valComp(x, k)} > ${valComp(hi, k)}`), derComp(lo, k), `${valComp(x, k)} < ${valComp(lo, k)}`)
        );
        break;
      }
      case 'saturate': {
        const a = node.args[0];
        derExprs = Array.from({ length: w }, (_, k) =>
          sel(v3Zero, derComp(a, k), `${valComp(a, k)} > 0.0 && ${valComp(a, k)} < 1.0`)
        );
        break;
      }
      case 'mix': {
        const [a, b, tNode] = node.args;
        const tw = TYPE_WIDTH[tNode.type] ?? 1;
        derExprs = Array.from({ length: w }, (_, k) => {
          const tk = Math.min(k, tw - 1);
          const va = valComp(a, k), vb = valComp(b, k), vt = valComp(tNode, tk);
          return `(${derComp(a, k)} * (1.0 - ${vt}) + ${derComp(b, k)} * ${vt} + ${derComp(tNode, tk)} * (${vb} - ${va}))`;
        });
        break;
      }
      case 'smoothstep': {
        const [e0, e1, x] = node.args;
        derExprs = Array.from({ length: w }, (_, k) => {
          if (isWgsl) {
            return `g4_dsmoothstep(${valComp(e0, k)}, ${derComp(e0, k)}, ${valComp(e1, k)}, ${derComp(e1, k)}, ${valComp(x, k)}, ${derComp(x, k)})`;
          }
          // Inline GLSL derivative of smoothstep
          const dExpr = `(${valComp(e1, k)} - ${valComp(e0, k)})`;
          const uExpr = `clamp((${valComp(x, k)} - ${valComp(e0, k)}) / max(abs(${dExpr}), 1e-12), 0.0, 1.0)`;
          return `((abs(${dExpr}) > 1e-12 && ${valComp(x, k)} > ${valComp(e0, k)} && ${valComp(x, k)} < ${valComp(e1, k)}) ? (((${derComp(x, k)} - ${derComp(e0, k)}) - ${uExpr} * (${derComp(e1, k)} - ${derComp(e0, k)})) / ${dExpr} * (6.0 * ${uExpr} * (1.0 - ${uExpr}))) : ${v3Zero})`;
        });
        break;
      }
      case 'select': {
        const [c, tVal, fVal] = node.args;
        const condExpr = c.type === 'bool' ? refV(c) : `(${refV(c)} > 0.0)`;
        derExprs = Array.from({ length: w }, (_, k) => sel(derComp(fVal, k), derComp(tVal, k), condExpr));
        break;
      }
      case 'dot': {
        const [a, b] = node.args;
        const aw = TYPE_WIDTH[a.type] ?? 1;
        const tA = aw === 1 ? `(${derComp(a, 0)} * ${refV(b)})` : derDotVec(Array.from({ length: aw }, (_, k) => derComp(a, k)), refV(b));
        const tB = aw === 1 ? `(${derComp(b, 0)} * ${refV(a)})` : derDotVec(Array.from({ length: aw }, (_, k) => derComp(b, k)), refV(a));
        derExprs = [`(${tA} + ${tB})`];
        break;
      }
      case 'cross': {
        const [a, b] = node.args;
        const va = [valComp(a, 0), valComp(a, 1), valComp(a, 2)];
        const vb = [valComp(b, 0), valComp(b, 1), valComp(b, 2)];
        const da = [derComp(a, 0), derComp(a, 1), derComp(a, 2)];
        const db = [derComp(b, 0), derComp(b, 1), derComp(b, 2)];
        derExprs = [
          `(${da[1]} * ${vb[2]} + ${db[2]} * ${va[1]} - ${da[2]} * ${vb[1]} - ${db[1]} * ${va[2]})`,
          `(${da[2]} * ${vb[0]} + ${db[0]} * ${va[2]} - ${da[0]} * ${vb[2]} - ${db[2]} * ${va[0]})`,
          `(${da[0]} * ${vb[1]} + ${db[1]} * ${va[0]} - ${da[1]} * ${vb[0]} - ${db[0]} * ${va[1]})`,
        ];
        break;
      }
      case 'length': {
        const a = node.args[0];
        const aw = TYPE_WIDTH[a.type] ?? 1;
        derExprs = aw === 1
          ? [`(${derComp(a, 0)} * sign(${refV(a)}))`]
          : [sel(v3Zero, `${derDotVec(Array.from({ length: aw }, (_, k) => derComp(a, k)), refV(a))} / max(${vn}, 1e-8)`, `${vn} > 1e-8`)];
        break;
      }
      case 'distance': {
        const [a, b] = node.args;
        const aw = TYPE_WIDTH[a.type] ?? 1;
        const diffVar = `_df${id}`;
        const aTypeStr = isWgsl ? WGSL_TYPE[a.type] : GLSL_TYPE[a.type];
        lines.push(decl(diffVar, aTypeStr, `(${refV(a)} - ${refV(b)})`));
        const ddf = Array.from({ length: aw }, (_, k) => `(${derComp(a, k)} - ${derComp(b, k)})`);
        derExprs = aw === 1
          ? [`(${ddf[0]} * sign(${diffVar}))`]
          : [sel(v3Zero, `${derDotVec(ddf, diffVar)} / max(${vn}, 1e-8)`, `${vn} > 1e-8`)];
        break;
      }
      case 'normalize': {
        const a = node.args[0];
        const aw = TYPE_WIDTH[a.type] ?? 1;
        const lenVar = `_nl${id}`;
        lines.push(decl(lenVar, isWgsl ? 'f32' : 'float', `length(${refV(a)})`));
        const invL = `max(${lenVar}, 1e-8)`;
        const proj = derDotVec(Array.from({ length: aw }, (_, k) => derComp(a, k)), vn);
        derExprs = Array.from({ length: aw }, (_, k) =>
          sel(v3Zero, `(${derComp(a, k)} - ${proj} * ${valComp(node, k)}) / ${invL}`, `${lenVar} > 1e-8`)
        );
        break;
      }
      case 'repeat': {
        const [a] = node.args;
        derExprs = Array.from({ length: w }, (_, k) => derComp(a, k));
        break;
      }
      default:
        derExprs = new Array(w).fill(v3Zero);
        break;
    }

    const compNames = [];
    for (let k = 0; k < w; k++) {
      const cname = w === 1 ? dn : `${dn}_${k}`;
      lines.push(decl(cname, v3T, derExprs[k]));
      compNames.push(cname);
    }
    dComps.set(node.key, compNames);
  }

  const rootW = TYPE_WIDTH[expr.type] ?? 1;
  return {
    valRef: vName.get(expr.key),
    derComps: Array.from({ length: rootW }, (_, k) => derComp(expr, k)),
  };
}

function emitBlockTarget(block, target, indent, lines, ctx, wantAd) {
  const isWgsl = target === 'wgsl';
  const v3T = isWgsl ? 'vec3<f32>' : 'vec3';

  for (const st of block.statements) {
    if (st.kind === 'varDecl') {
      const res = emitExprWithAd(st.init, target, indent, lines, ctx, wantAd);
      const tStr = isWgsl ? WGSL_TYPE[st.type] : GLSL_TYPE[st.type];
      lines.push(isWgsl
        ? `${indent}var ${st.varId} : ${tStr} = ${res.valRef};`
        : `${indent}${tStr} ${st.varId} = ${res.valRef};`);
      if (wantAd) {
        const w = TYPE_WIDTH[st.type] ?? 1;
        for (let k = 0; k < w; k++) {
          lines.push(isWgsl
            ? `${indent}var d_${st.varId}_${k} : ${v3T} = ${res.derComps[k]};`
            : `${indent}${v3T} d_${st.varId}_${k} = ${res.derComps[k]};`);
        }
      }
    } else if (st.kind === 'varAssign') {
      const res = emitExprWithAd(st.expr, target, indent, lines, ctx, wantAd);
      const w = TYPE_WIDTH[st.type] ?? 1;
      const rhsW = TYPE_WIDTH[st.expr.type] ?? 1;
      const compOf = (v, k, width) => (width === 1 ? v : `${v}.${COMP[k]}`);
      const sel = (fVal, tVal, cond) => (isWgsl ? `select(${fVal}, ${tVal}, ${cond})` : `((${cond}) ? (${tVal}) : (${fVal}))`);

      if (wantAd) {
        for (let k = 0; k < w; k++) {
          const rk = Math.min(k, rhsW - 1);
          const vc = compOf(st.varId, k, w);
          const rc = compOf(res.valRef, rk, rhsW);
          const dc = `d_${st.varId}_${k}`;
          const rd = res.derComps[rk];
          if (st.op === '=') {
            lines.push(`${indent}${dc} = ${rd};`);
          } else if (st.op === '+=') {
            lines.push(`${indent}${dc} = ${dc} + ${rd};`);
          } else if (st.op === '-=') {
            lines.push(`${indent}${dc} = ${dc} - ${rd};`);
          } else if (st.op === '*=') {
            lines.push(`${indent}${dc} = ${dc} * ${rc} + ${rd} * ${vc};`);
          } else if (st.op === '/=') {
            const safeR = sel('1.0', rc, `abs(${rc}) > 1e-12`);
            lines.push(`${indent}${dc} = ${sel(`${v3T}(0.0)`, `(${dc} * ${rc} - ${rd} * ${vc}) / (${safeR} * ${safeR})`, `abs(${rc}) > 1e-12`)};`);
          }
        }
      }

      if (st.op === '=') lines.push(`${indent}${st.varId} = ${res.valRef};`);
      else if (st.op === '+=') lines.push(`${indent}${st.varId} = ${st.varId} + ${res.valRef};`);
      else if (st.op === '-=') lines.push(`${indent}${st.varId} = ${st.varId} - ${res.valRef};`);
      else if (st.op === '*=') lines.push(`${indent}${st.varId} = ${st.varId} * ${res.valRef};`);
      else if (st.op === '/=') lines.push(`${indent}${st.varId} = ${st.varId} / ${res.valRef};`);
    } else if (st.kind === 'if') {
      for (let bi = 0; bi < st.branches.length; bi++) {
        const br = st.branches[bi];
        const cRes = emitExprWithAd(br.cond, target, indent, lines, ctx, false);
        const kw = bi === 0 ? 'if' : 'else if';
        lines.push(`${indent}${kw} (${cRes.valRef}) {`);
        emitBlockTarget(br.body, target, indent + '  ', lines, ctx, wantAd);
        lines.push(`${indent}}`);
      }
      if (st.elseBody) {
        lines.push(`${indent}else {`);
        emitBlockTarget(st.elseBody, target, indent + '  ', lines, ctx, wantAd);
        lines.push(`${indent}}`);
      }
    } else if (st.kind === 'loop') {
      if (st.isConstCount) {
        if (isWgsl) {
          lines.push(`${indent}for (var ${st.indexName} : i32 = 0; ${st.indexName} < ${st.constCount}; ${st.indexName} = ${st.indexName} + 1) {`);
        } else {
          lines.push(`${indent}for (int ${st.indexName} = 0; ${st.indexName} < ${st.constCount}; ${st.indexName}++) {`);
        }
        emitBlockTarget(st.body, target, indent + '  ', lines, ctx, wantAd);
        lines.push(`${indent}}`);
      } else {
        const cntRes = emitExprWithAd(st.countExpr, target, indent, lines, ctx, false);
        const limVar = `_lim_${st.indexName}`;
        if (isWgsl) {
          lines.push(`${indent}let ${limVar} : i32 = clamp(i32(round(${cntRes.valRef})), 0, ${st.maxIterations});`);
          lines.push(`${indent}for (var ${st.indexName} : i32 = 0; ${st.indexName} < ${limVar}; ${st.indexName} = ${st.indexName} + 1) {`);
          emitBlockTarget(st.body, target, indent + '  ', lines, ctx, wantAd);
          lines.push(`${indent}}`);
        } else {
          lines.push(`${indent}int ${limVar} = clamp(int(roundEven(${cntRes.valRef})), 0, ${st.maxIterations});`);
          lines.push(`${indent}for (int ${st.indexName} = 0; ${st.indexName} < ${st.maxIterations}; ${st.indexName}++) {`);
          lines.push(`${indent}  if (${st.indexName} >= ${limVar}) { break; }`);
          emitBlockTarget(st.body, target, indent + '  ', lines, ctx, wantAd);
          lines.push(`${indent}}`);
        }
      }
    } else if (st.kind === 'break') {
      lines.push(`${indent}break;`);
    } else if (st.kind === 'continue') {
      lines.push(`${indent}continue;`);
    }
  }
}

// ---------------------------------------------------------------------------
// Float64 CPU Evaluator (Exact Primal + Forward-Mode Dual AD Jacobian)
// ---------------------------------------------------------------------------

function makeZeroGrad(w) {
  return Array.from({ length: w }, () => [0, 0, 0]);
}

function addG(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function subG(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function scaleG(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }

function evalExprCpuDual(expr, env, wantAd) {
  const rt = FIELD_JS_RUNTIME;
  const w = TYPE_WIDTH[expr.type] ?? 1;
  const isScalar = w === 1;

  switch (expr.op) {
    case 'const':
      return { v: Array.isArray(expr.value) ? [...expr.value] : expr.value, g: makeZeroGrad(w) };
    case 'input':
    case 'vinput': {
      const name = expr.value;
      const v = name === 'time' ? env.evalTime : env.inputs[name];
      if (wantAd && name === 'pos') {
        return { v: [...v], g: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] };
      }
      return { v: Array.isArray(v) ? [...v] : v, g: makeZeroGrad(w) };
    }
    case 'uniform': {
      const uName = expr.value.name;
      let v;
      if (env.uniforms && env.uniforms[uName] !== undefined) v = env.uniforms[uName];
      else v = expr.value.defaultValue;
      return { v: Array.isArray(v) ? [...v] : v, g: makeZeroGrad(w) };
    }
    case 'varRef': {
      const rec = env.vars.get(expr.value.varId);
      return {
        v: Array.isArray(rec.v) ? [...rec.v] : rec.v,
        g: rec.g.map((row) => [...row]),
      };
    }
    case 'loopIndex':
      return { v: env.loops.get(expr.value.indexName) ?? 0, g: [[0, 0, 0]] };
    case 'toFloat': {
      const a = evalExprCpuDual(expr.args[0], env, false);
      return { v: typeof a.v === 'boolean' ? (a.v ? 1 : 0) : Number(a.v), g: [[0, 0, 0]] };
    }
    case 'texSample': {
      const uvR = evalExprCpuDual(expr.args[0], env, false);
      const v = typeof env.sampleTexture === 'function'
        ? env.sampleTexture(expr.value.texture, uvR.v[0], uvR.v[1])
        : [0.5, 0.5, 0.5, 1.0];
      return { v: [v[0] ?? 0, v[1] ?? 0, v[2] ?? 0, v[3] ?? 1], g: makeZeroGrad(4) };
    }
    case 'splat': {
      const a = evalExprCpuDual(expr.args[0], env, wantAd);
      return {
        v: Array.from({ length: w }, () => a.v),
        g: Array.from({ length: w }, () => [...a.g[0]]),
      };
    }
    case 'construct': {
      const v = [];
      const g = [];
      for (const arg of expr.args) {
        const r = evalExprCpuDual(arg, env, wantAd);
        if (arg.type === 'f32') { v.push(r.v); g.push(r.g[0]); }
        else { v.push(...r.v); g.push(...r.g); }
      }
      return { v, g };
    }
    case 'swizzle': {
      const r = evalExprCpuDual(expr.args[0], env, wantAd);
      const mask = expr.value;
      if (mask.length === 1) {
        const idx = SWIZ_IDX[mask[0]];
        return { v: r.v[idx], g: [[...r.g[idx]]] };
      }
      return {
        v: Array.from(mask).map((ch) => r.v[SWIZ_IDX[ch]]),
        g: Array.from(mask).map((ch) => [...r.g[SWIZ_IDX[ch]]]),
      };
    }
    default: break;
  }

  const args = expr.args.map((a) => evalExprCpuDual(a, env, wantAd));
  const vAt = (arg, k) => (Array.isArray(arg.v) ? arg.v[Math.min(k, arg.v.length - 1)] : arg.v);
  const gAt = (arg, k) => arg.g[Math.min(k, arg.g.length - 1)];
  const mapComp = (fnVal, fnGrad) => {
    if (isScalar) {
      const v = fnVal(0);
      return { v, g: [wantAd ? fnGrad(0, v) : [0, 0, 0]] };
    }
    const v = new Array(w);
    const g = new Array(w);
    for (let k = 0; k < w; k++) {
      v[k] = fnVal(k);
      g[k] = wantAd ? fnGrad(k, v[k]) : [0, 0, 0];
    }
    return { v, g };
  };

  switch (expr.op) {
    case 'add': return mapComp((k) => vAt(args[0], k) + vAt(args[1], k), (k) => addG(gAt(args[0], k), gAt(args[1], k)));
    case 'sub': return mapComp((k) => vAt(args[0], k) - vAt(args[1], k), (k) => subG(gAt(args[0], k), gAt(args[1], k)));
    case 'neg': return mapComp((k) => -vAt(args[0], k), (k) => scaleG(gAt(args[0], k), -1));
    case 'mul': return mapComp(
      (k) => vAt(args[0], k) * vAt(args[1], k),
      (k) => addG(scaleG(gAt(args[0], k), vAt(args[1], k)), scaleG(gAt(args[1], k), vAt(args[0], k)))
    );
    case 'div': return mapComp(
      (k) => vAt(args[0], k) / vAt(args[1], k),
      (k) => {
        const a = vAt(args[0], k), b = vAt(args[1], k);
        if (Math.abs(b) <= 1e-12) return [0, 0, 0];
        return scaleG(subG(scaleG(gAt(args[0], k), b), scaleG(gAt(args[1], k), a)), 1 / (b * b));
      }
    );
    case 'mod': return mapComp((k) => rt.mod(vAt(args[0], k), vAt(args[1], k)), (k) => gAt(args[0], k));
    case 'pow': return mapComp(
      (k) => rt.pow(vAt(args[0], k), vAt(args[1], k)),
      (k, vr) => {
        const a = vAt(args[0], k), b = vAt(args[1], k);
        let res = [0, 0, 0];
        if (b !== 0 && (Math.abs(a) > 1e-12 || b >= 1)) {
          res = addG(res, scaleG(gAt(args[0], k), b * rt.pow(a, b - 1)));
        }
        if (a > 1e-12) {
          res = addG(res, scaleG(gAt(args[1], k), vr * Math.log(Math.max(Math.abs(a), 1e-12))));
        }
        return res;
      }
    );
    case 'sqrt': return mapComp(
      (k) => Math.sqrt(vAt(args[0], k)),
      (k, vr) => (vAt(args[0], k) > 1e-12 ? scaleG(gAt(args[0], k), 0.5 / Math.max(vr, 1e-8)) : [0, 0, 0])
    );
    case 'abs': return mapComp(
      (k) => Math.abs(vAt(args[0], k)),
      (k) => scaleG(gAt(args[0], k), Math.sign(vAt(args[0], k)))
    );
    case 'sin': return mapComp((k) => Math.sin(vAt(args[0], k)), (k) => scaleG(gAt(args[0], k), Math.cos(vAt(args[0], k))));
    case 'cos': return mapComp((k) => Math.cos(vAt(args[0], k)), (k) => scaleG(gAt(args[0], k), -Math.sin(vAt(args[0], k))));
    case 'tan': return mapComp(
      (k) => Math.tan(vAt(args[0], k)),
      (k) => { const c = Math.cos(vAt(args[0], k)); return scaleG(gAt(args[0], k), 1 / Math.max(c * c, 1e-8)); }
    );
    case 'asin': return mapComp((k) => Math.asin(vAt(args[0], k)), () => [0, 0, 0]);
    case 'acos': return mapComp((k) => Math.acos(vAt(args[0], k)), () => [0, 0, 0]);
    case 'atan': return mapComp((k) => Math.atan(vAt(args[0], k)), (k) => { const x = vAt(args[0], k); return scaleG(gAt(args[0], k), 1 / (1 + x * x)); });
    case 'atan2': return mapComp((k) => Math.atan2(vAt(args[0], k), vAt(args[1], k)), () => [0, 0, 0]);
    case 'exp': return mapComp((k) => Math.exp(vAt(args[0], k)), (k, vr) => scaleG(gAt(args[0], k), vr));
    case 'log': return mapComp((k) => Math.log(vAt(args[0], k)), (k) => (vAt(args[0], k) > 1e-12 ? scaleG(gAt(args[0], k), 1 / Math.max(vAt(args[0], k), 1e-12)) : [0, 0, 0]));
    case 'min': return mapComp((k) => Math.min(vAt(args[0], k), vAt(args[1], k)), (k) => (vAt(args[0], k) <= vAt(args[1], k) ? gAt(args[0], k) : gAt(args[1], k)));
    case 'max': return mapComp((k) => Math.max(vAt(args[0], k), vAt(args[1], k)), (k) => (vAt(args[0], k) >= vAt(args[1], k) ? gAt(args[0], k) : gAt(args[1], k)));
    case 'clamp': return mapComp(
      (k) => rt.clamp(vAt(args[0], k), vAt(args[1], k), vAt(args[2], k)),
      (k) => {
        const x = vAt(args[0], k), lo = vAt(args[1], k), hi = vAt(args[2], k);
        if (x < lo) return gAt(args[1], k);
        if (x > hi) return gAt(args[2], k);
        return gAt(args[0], k);
      }
    );
    case 'saturate': return mapComp(
      (k) => rt.sat(vAt(args[0], k)),
      (k) => { const x = vAt(args[0], k); return (x > 0 && x < 1) ? gAt(args[0], k) : [0, 0, 0]; }
    );
    case 'mix': return mapComp(
      (k) => rt.mix(vAt(args[0], k), vAt(args[1], k), vAt(args[2], k)),
      (k) => {
        const a = vAt(args[0], k), b = vAt(args[1], k), t = vAt(args[2], k);
        return addG(addG(scaleG(gAt(args[0], k), 1 - t), scaleG(gAt(args[1], k), t)), scaleG(gAt(args[2], k), b - a));
      }
    );
    case 'smoothstep': return mapComp(
      (k) => rt.smoothstep(vAt(args[0], k), vAt(args[1], k), vAt(args[2], k)),
      (k) => {
        const e0 = vAt(args[0], k), e1 = vAt(args[1], k), x = vAt(args[2], k);
        const d = e1 - e0;
        if (Math.abs(d) <= 1e-12) return [0, 0, 0];
        const u = (x - e0) / d;
        if (u <= 0 || u >= 1) return [0, 0, 0];
        const du = scaleG(subG(subG(gAt(args[2], k), gAt(args[0], k)), scaleG(subG(gAt(args[1], k), gAt(args[0], k)), u)), 1 / d);
        return scaleG(du, 6 * u * (1 - u));
      }
    );
    case 'step': return mapComp((k) => rt.step(vAt(args[0], k), vAt(args[1], k)), () => [0, 0, 0]);
    case 'fract': return mapComp((k) => rt.fract(vAt(args[0], k)), (k) => gAt(args[0], k));
    case 'floor': return mapComp((k) => Math.floor(vAt(args[0], k)), () => [0, 0, 0]);
    case 'ceil': return mapComp((k) => Math.ceil(vAt(args[0], k)), () => [0, 0, 0]);
    case 'round': return mapComp((k) => rt.round(vAt(args[0], k)), () => [0, 0, 0]);
    case 'sign': return mapComp((k) => Math.sign(vAt(args[0], k)), () => [0, 0, 0]);
    case 'lt': return { v: args[0].v < args[1].v, g: [[0, 0, 0]] };
    case 'le': return { v: args[0].v <= args[1].v, g: [[0, 0, 0]] };
    case 'gt': return { v: args[0].v > args[1].v, g: [[0, 0, 0]] };
    case 'ge': return { v: args[0].v >= args[1].v, g: [[0, 0, 0]] };
    case 'eq': return { v: args[0].v === args[1].v, g: [[0, 0, 0]] };
    case 'ne': return { v: args[0].v !== args[1].v, g: [[0, 0, 0]] };
    case 'select': {
      const cond = expr.args[0].type === 'bool' ? args[0].v : (args[0].v > 0);
      const picked = cond ? args[1] : args[2];
      return { v: Array.isArray(picked.v) ? [...picked.v] : picked.v, g: picked.g.map((r) => [...r]) };
    }
    case 'dot': {
      const aw = TYPE_WIDTH[expr.args[0].type] ?? 1;
      let v = 0;
      let g = [0, 0, 0];
      for (let k = 0; k < aw; k++) {
        const a = vAt(args[0], k), b = vAt(args[1], k);
        v += a * b;
        if (wantAd) g = addG(g, addG(scaleG(gAt(args[0], k), b), scaleG(gAt(args[1], k), a)));
      }
      return { v, g: [g] };
    }
    case 'cross': {
      const a = args[0].v, b = args[1].v;
      const v = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      if (!wantAd) return { v, g: makeZeroGrad(3) };
      const ga = args[0].g, gb = args[1].g;
      return {
        v,
        g: [
          subG(addG(scaleG(ga[1], b[2]), scaleG(gb[2], a[1])), addG(scaleG(ga[2], b[1]), scaleG(gb[1], a[2]))),
          subG(addG(scaleG(ga[2], b[0]), scaleG(gb[0], a[2])), addG(scaleG(ga[0], b[2]), scaleG(gb[2], a[0]))),
          subG(addG(scaleG(ga[0], b[1]), scaleG(gb[1], a[0])), addG(scaleG(ga[1], b[0]), scaleG(gb[0], a[1]))),
        ],
      };
    }
    case 'length': {
      const aw = TYPE_WIDTH[expr.args[0].type] ?? 1;
      const v = rt.length(args[0].v);
      if (!wantAd) return { v, g: [[0, 0, 0]] };
      if (aw === 1) return { v, g: [scaleG(gAt(args[0], 0), Math.sign(args[0].v))] };
      if (v <= 1e-8) return { v, g: [[0, 0, 0]] };
      let g = [0, 0, 0];
      for (let k = 0; k < aw; k++) g = addG(g, scaleG(gAt(args[0], k), vAt(args[0], k)));
      return { v, g: [scaleG(g, 1 / v)] };
    }
    case 'distance': {
      const aw = TYPE_WIDTH[expr.args[0].type] ?? 1;
      const v = rt.distance(args[0].v, args[1].v);
      if (!wantAd || v <= 1e-8) return { v, g: [[0, 0, 0]] };
      let g = [0, 0, 0];
      for (let k = 0; k < aw; k++) {
        const diff = vAt(args[0], k) - vAt(args[1], k);
        g = addG(g, scaleG(subG(gAt(args[0], k), gAt(args[1], k)), diff));
      }
      return { v, g: [scaleG(g, 1 / v)] };
    }
    case 'normalize': {
      const aw = TYPE_WIDTH[expr.args[0].type] ?? 1;
      const len = rt.length(args[0].v);
      const v = rt.normalize(args[0].v);
      if (!wantAd || len <= 1e-8) return { v, g: makeZeroGrad(aw) };
      let proj = [0, 0, 0];
      for (let k = 0; k < aw; k++) proj = addG(proj, scaleG(gAt(args[0], k), v[k]));
      const g = [];
      for (let k = 0; k < aw; k++) g.push(scaleG(subG(gAt(args[0], k), scaleG(proj, v[k])), 1 / len));
      return { v, g };
    }
    case 'noise2D': {
      const p = args[0].v;
      const v = rt.noise2d(p);
      if (!wantAd) return { v, g: [[0, 0, 0]] };
      const eps = 1e-5;
      const gx = (rt.noise2d([p[0] + eps, p[1]]) - rt.noise2d([p[0] - eps, p[1]])) / (2 * eps);
      const gy = (rt.noise2d([p[0], p[1] + eps]) - rt.noise2d([p[0], p[1] - eps])) / (2 * eps);
      return { v, g: [addG(scaleG(args[0].g[0], gx), scaleG(args[0].g[1], gy))] };
    }
    case 'noise3D': {
      const p = args[0].v;
      const v = rt.noise3d(p);
      if (!wantAd) return { v, g: [[0, 0, 0]] };
      const eps = 1e-5;
      const gx = (rt.noise3d([p[0] + eps, p[1], p[2]]) - rt.noise3d([p[0] - eps, p[1], p[2]])) / (2 * eps);
      const gy = (rt.noise3d([p[0], p[1] + eps, p[2]]) - rt.noise3d([p[0], p[1] - eps, p[2]])) / (2 * eps);
      const gz = (rt.noise3d([p[0], p[1], p[2] + eps]) - rt.noise3d([p[0], p[1], p[2] - eps])) / (2 * eps);
      return { v, g: [addG(addG(scaleG(args[0].g[0], gx), scaleG(args[0].g[1], gy)), scaleG(args[0].g[2], gz))] };
    }
    case 'fbm': {
      const p = args[0].v;
      const { octaves, lacunarity, gain } = expr.value;
      const v = rt.fbm(p, octaves, lacunarity, gain);
      if (!wantAd) return { v, g: [[0, 0, 0]] };
      const eps = 1e-5;
      const gx = (rt.fbm([p[0] + eps, p[1], p[2]], octaves, lacunarity, gain) - rt.fbm([p[0] - eps, p[1], p[2]], octaves, lacunarity, gain)) / (2 * eps);
      const gy = (rt.fbm([p[0], p[1] + eps, p[2]], octaves, lacunarity, gain) - rt.fbm([p[0], p[1] - eps, p[2]], octaves, lacunarity, gain)) / (2 * eps);
      const gz = (rt.fbm([p[0], p[1], p[2] + eps], octaves, lacunarity, gain) - rt.fbm([p[0], p[1], p[2] - eps], octaves, lacunarity, gain)) / (2 * eps);
      return { v, g: [addG(addG(scaleG(args[0].g[0], gx), scaleG(args[0].g[1], gy)), scaleG(args[0].g[2], gz))] };
    }
    case 'fbm2D': {
      const p = args[0].v;
      const { octaves, lacunarity, gain } = expr.value;
      const v = rt.fbm2d(p, octaves, lacunarity, gain);
      if (!wantAd) return { v, g: [[0, 0, 0]] };
      const eps = 1e-5;
      const gx = (rt.fbm2d([p[0] + eps, p[1]], octaves, lacunarity, gain) - rt.fbm2d([p[0] - eps, p[1]], octaves, lacunarity, gain)) / (2 * eps);
      const gy = (rt.fbm2d([p[0], p[1] + eps], octaves, lacunarity, gain) - rt.fbm2d([p[0], p[1] - eps], octaves, lacunarity, gain)) / (2 * eps);
      return { v, g: [addG(scaleG(args[0].g[0], gx), scaleG(args[0].g[1], gy))] };
    }
    case 'ridged': {
      const p = args[0].v;
      const { octaves, lacunarity, gain } = expr.value;
      const v = rt.ridged(p, octaves, lacunarity, gain);
      if (!wantAd) return { v, g: [[0, 0, 0]] };
      const eps = 1e-5;
      const gx = (rt.ridged([p[0] + eps, p[1], p[2]], octaves, lacunarity, gain) - rt.ridged([p[0] - eps, p[1], p[2]], octaves, lacunarity, gain)) / (2 * eps);
      const gy = (rt.ridged([p[0], p[1] + eps, p[2]], octaves, lacunarity, gain) - rt.ridged([p[0], p[1] - eps, p[2]], octaves, lacunarity, gain)) / (2 * eps);
      const gz = (rt.ridged([p[0], p[1], p[2] + eps], octaves, lacunarity, gain) - rt.ridged([p[0], p[1], p[2] - eps], octaves, lacunarity, gain)) / (2 * eps);
      return { v, g: [addG(addG(scaleG(args[0].g[0], gx), scaleG(args[0].g[1], gy)), scaleG(args[0].g[2], gz))] };
    }
    case 'ridged2D': {
      const p = args[0].v;
      const { octaves, lacunarity, gain } = expr.value;
      const v = rt.ridged2d(p, octaves, lacunarity, gain);
      if (!wantAd) return { v, g: [[0, 0, 0]] };
      const eps = 1e-5;
      const gx = (rt.ridged2d([p[0] + eps, p[1]], octaves, lacunarity, gain) - rt.ridged2d([p[0] - eps, p[1]], octaves, lacunarity, gain)) / (2 * eps);
      const gy = (rt.ridged2d([p[0], p[1] + eps], octaves, lacunarity, gain) - rt.ridged2d([p[0], p[1] - eps], octaves, lacunarity, gain)) / (2 * eps);
      return { v, g: [addG(scaleG(args[0].g[0], gx), scaleG(args[0].g[1], gy))] };
    }
    case 'voronoi': return { v: rt.voronoi(args[0].v), g: [[0, 0, 0]] };
    case 'voronoi2D': return { v: rt.voronoi2d(args[0].v), g: [[0, 0, 0]] };
    case 'voronoi3Ext': return { v: rt.voronoi3Ext(args[0].v), g: makeZeroGrad(4) };
    case 'voronoi2Ext': return { v: rt.voronoi2Ext(args[0].v), g: makeZeroGrad(3) };
    case 'checker': return { v: rt.checker(args[0].v), g: [[0, 0, 0]] };
    case 'sdfSphere': return { v: rt.sdfSphere(args[0].v, args[1].v), g: [[0, 0, 0]] };
    case 'sdfBox': return { v: rt.sdfBox(args[0].v, args[1].v), g: [[0, 0, 0]] };
    case 'sdfCylinder': return { v: rt.sdfCylinder(args[0].v, args[1].v, args[2].v), g: [[0, 0, 0]] };
    case 'sdfTorus': return { v: rt.sdfTorus(args[0].v, args[1].v), g: [[0, 0, 0]] };
    case 'sdfCapsule': return { v: rt.sdfCapsule(args[0].v, args[1].v, args[2].v, args[3].v), g: [[0, 0, 0]] };
    case 'smoothUnion': return { v: rt.smoothUnion(args[0].v, args[1].v, args[2].v), g: [[0, 0, 0]] };
    case 'smoothSubtract': return { v: rt.smoothSubtract(args[0].v, args[1].v, args[2].v), g: [[0, 0, 0]] };
    case 'smoothIntersect': return { v: rt.smoothIntersect(args[0].v, args[1].v, args[2].v), g: [[0, 0, 0]] };
    case 'repeat': return { v: rt.repeat(args[0].v, args[1].v), g: args[0].g.map((r) => [...r]) };
    default:
      throw new Error(`Unsupported CPU op '${expr.op}'`);
  }
}

function execBlockCpuDual(block, env, wantAd) {
  for (const st of block.statements) {
    if (st.kind === 'varDecl') {
      const r = evalExprCpuDual(st.init, env, wantAd);
      env.vars.set(st.varId, r);
    } else if (st.kind === 'varAssign') {
      const cur = env.vars.get(st.varId);
      const rhs = evalExprCpuDual(st.expr, env, wantAd);
      const w = TYPE_WIDTH[st.type] ?? 1;
      const rhsW = TYPE_WIDTH[st.expr.type] ?? 1;
      const isScalar = w === 1;
      const vAt = (val, k, width) => (width === 1 ? val : val[Math.min(k, width - 1)]);

      if (st.op === '=') {
        env.vars.set(st.varId, rhs);
      } else {
        const nextV = isScalar ? 0 : new Array(w);
        const nextG = new Array(w);
        for (let k = 0; k < w; k++) {
          const rk = Math.min(k, rhsW - 1);
          const a = vAt(cur.v, k, w);
          const b = vAt(rhs.v, rk, rhsW);
          const ga = cur.g[k];
          const gb = rhs.g[rk];
          let nv;
          let ng = [0, 0, 0];
          if (st.op === '+=') {
            nv = a + b;
            if (wantAd) ng = addG(ga, gb);
          } else if (st.op === '-=') {
            nv = a - b;
            if (wantAd) ng = subG(ga, gb);
          } else if (st.op === '*=') {
            nv = a * b;
            if (wantAd) ng = addG(scaleG(ga, b), scaleG(gb, a));
          } else {
            nv = a / b;
            if (wantAd) {
              ng = Math.abs(b) > 1e-12
                ? scaleG(subG(scaleG(ga, b), scaleG(gb, a)), 1 / (b * b))
                : [0, 0, 0];
            }
          }
          if (isScalar) {
            cur.v = nv;
          } else {
            nextV[k] = nv;
          }
          nextG[k] = ng;
        }
        if (!isScalar) cur.v = nextV;
        cur.g = nextG;
      }
    } else if (st.kind === 'if') {
      let taken = false;
      for (const br of st.branches) {
        const c = evalExprCpuDual(br.cond, env, false).v;
        if (c) {
          taken = true;
          const flow = execBlockCpuDual(br.body, env, wantAd);
          if (flow) return flow;
          break;
        }
      }
      if (!taken && st.elseBody) {
        const flow = execBlockCpuDual(st.elseBody, env, wantAd);
        if (flow) return flow;
      }
    } else if (st.kind === 'loop') {
      const lim = st.isConstCount
        ? st.constCount
        : Math.max(0, Math.min(st.maxIterations, Math.round(evalExprCpuDual(st.countExpr, env, false).v)));
      for (let i = 0; i < lim; i++) {
        env.loops.set(st.indexName, i);
        const flow = execBlockCpuDual(st.body, env, wantAd);
        if (flow === 'break') break;
        // 'continue' advances loop normally
      }
      env.loops.delete(st.indexName);
    } else if (st.kind === 'break') {
      return 'break';
    } else if (st.kind === 'continue') {
      return 'continue';
    }
  }
  return null;
}

function cofactorNormalCpu(dOffComps, baseNormal) {
  const r0 = [1 + dOffComps[0][0], dOffComps[0][1], dOffComps[0][2]];
  const r1 = [dOffComps[1][0], 1 + dOffComps[1][1], dOffComps[1][2]];
  const r2 = [dOffComps[2][0], dOffComps[2][1], 1 + dOffComps[2][2]];
  const cof0 = [r1[1] * r2[2] - r1[2] * r2[1], r1[2] * r2[0] - r1[0] * r2[2], r1[0] * r2[1] - r1[1] * r2[0]];
  const cof1 = [r2[1] * r0[2] - r2[2] * r0[1], r2[2] * r0[0] - r2[0] * r0[2], r2[0] * r0[1] - r2[1] * r0[0]];
  const cof2 = [r0[1] * r1[2] - r0[2] * r1[1], r0[2] * r1[0] - r0[0] * r1[2], r0[0] * r1[1] - r0[1] * r1[0]];
  const nx = cof0[0] * baseNormal[0] + cof0[1] * baseNormal[1] + cof0[2] * baseNormal[2];
  const ny = cof1[0] * baseNormal[0] + cof1[1] * baseNormal[1] + cof1[2] * baseNormal[2];
  const nz = cof2[0] * baseNormal[0] + cof2[1] * baseNormal[1] + cof2[2] * baseNormal[2];
  const len = Math.hypot(nx, ny, nz);
  if (len <= 1e-12) return [baseNormal[0], baseNormal[1], baseNormal[2]];
  return [nx / len, ny / len, nz / len];
}

// ---------------------------------------------------------------------------
// Main Triple-Target Compiler (`compileVertexField` / `defineVertexMaterial`)
// ---------------------------------------------------------------------------

export const FIELD_VERTEX_STRUCTS_WGSL = /* wgsl */ `
struct G4FieldVertexIn {
  pos : vec3<f32>,
  normal : vec3<f32>,
  tangent : vec4<f32>,
  uv : vec2<f32>,
  time : f32,
  prevTime : f32,
  instanceId : f32,
  vertexColor : vec4<f32>,
};

struct G4VertexSample {
  offset : vec3<f32>,
  normal : vec3<f32>,
};

struct G4FieldVertexOut {
  positionOffset : vec3<f32>,
  vertexNormal : vec3<f32>,
  prevPositionOffset : vec3<f32>,
  maxDisplacement : f32,
};
`;

const FIELD_VERTEX_STRUCTS_GLSL = /* glsl */ `
struct G4FieldVertexIn {
  vec3 pos;
  vec3 normal;
  vec4 tangent;
  vec2 uv;
  float time;
  float prevTime;
  float instanceId;
  vec4 vertexColor;
};

struct G4VertexSample {
  vec3 offset;
  vec3 normal;
};

struct G4FieldVertexOut {
  vec3 positionOffset;
  vec3 vertexNormal;
  vec3 prevPositionOffset;
  float maxDisplacement;
};
`;

/**
 * Compile a vertex + control-flow FieldGraph builder callback to WGSL, GLSL 300 es, and Float64 CPU JS.
 *
 * Builder returns an object with any subset of:
 *   - `positionOffset`: vec3 Expr (displacement in local or world space)
 *   - `vertexNormal`: optional vec3 Expr (if omitted, automatically derived via forward-mode AD Jacobian!)
 *   - `maxDisplacement`: optional number (if omitted, automatically bounded via interval arithmetic!)
 *   - `displacementSpace`: `'local'` (default) | `'world'`
 *   - optional surface channels (`color`, `roughness`, `metallic`, `emissive`, `ao`, `opacity`, `height`)
 */
export function compileVertexField(builderFn, opts = {}) {
  let scope, rawOut;
  if (opts?._preBuilt) {
    scope = opts._preBuilt.scope;
    rawOut = opts._preBuilt.rawOut;
  } else {
    if (typeof builderFn !== 'function') {
      throw new TypeError('compileVertexField expects a builder callback function (f) => ({ positionOffset, ... })');
    }
    const built = createVertexFieldContext(opts);
    scope = built.scope;
    rawOut = builderFn(built.ctx);
  }
  if (!rawOut || typeof rawOut !== 'object') {
    throw new TypeError('compileVertexField builder must return an object containing at least positionOffset or surface channels');
  }

  const displacementSpace = rawOut.displacementSpace === 'world' ? 'world' : 'local';
  const hasPositionOffset = rawOut.positionOffset !== undefined && rawOut.positionOffset !== null;
  const positionOffsetExpr = hasPositionOffset ? coerceToType(rawOut.positionOffset, 'vec3') : vec3(0, 0, 0);
  const hasExplicitNormal = rawOut.vertexNormal !== undefined && rawOut.vertexNormal !== null;
  const vertexNormalExpr = hasExplicitNormal ? coerceToType(rawOut.vertexNormal, 'vec3') : null;

  const surfaceChannelNames = ['color', 'roughness', 'metallic', 'emissive', 'ao', 'opacity', 'height', 'clearcoat'];
  const surfaceChannels = {};
  for (const ch of surfaceChannelNames) {
    if (rawOut[ch] !== undefined && rawOut[ch] !== null) {
      const targetT = (ch === 'color' || ch === 'emissive') ? 'vec3' : 'f32';
      surfaceChannels[ch] = coerceToType(rawOut[ch], targetT);
    }
  }
  const hasSurfaceChannels = Object.keys(surfaceChannels).length > 0;

  // Analyze inputs, uniforms, helpers, AD eligibility, and non-uniform texture samples
  const usedInputs = new Set();
  const usedUniforms = new Map();
  const wgslHelperSet = new Set();
  const wgslVertexHelperSet = new Set();
  const glslHelperSet = new Set();
  const nonUniformTexSamples = [];
  const allTexSamples = [];
  let usesTime = false;
  let hasControlFlow = false;

  // Determine exact dependency cone of `positionOffsetExpr` so unrelated surface-only ops
  // (such as `sampleTexture` or `voronoi` assigned to a color Var) never disable AD on `positionOffset`.
  const varWriters = new Map(); // varId -> Expr[]
  walkBlockExprs(
    scope.rootBlock,
    (st) => {
      if (st.kind === 'if' || st.kind === 'loop') hasControlFlow = true;
      if (st.kind === 'varDecl') {
        if (!varWriters.has(st.varId)) varWriters.set(st.varId, []);
        varWriters.get(st.varId).push(st.init);
      } else if (st.kind === 'varAssign') {
        if (!varWriters.has(st.varId)) varWriters.set(st.varId, []);
        varWriters.get(st.varId).push(st.expr);
      }
    },
    () => {}
  );

  let canAnalyticalAd = !hasExplicitNormal && hasPositionOffset;
  if (canAnalyticalAd) {
    const visitedVars = new Set();
    const exprQueue = [positionOffsetExpr];
    while (exprQueue.length > 0 && canAnalyticalAd) {
      const ex = exprQueue.pop();
      walkExpr(ex, (n) => {
        if (!AD_SUPPORTED_OPS.has(n.op)) {
          canAnalyticalAd = false;
          return;
        }
        if (n.op === 'varRef' && !visitedVars.has(n.value.varId)) {
          visitedVars.add(n.value.varId);
          const writes = varWriters.get(n.value.varId) ?? [];
          for (const wExpr of writes) exprQueue.push(wExpr);
        }
      });
    }
  }

  const visitExpr = (n, inVertexStage) => {
    if (n.op === 'input' || n.op === 'vinput') {
      usedInputs.add(n.value);
      if (n.value === 'time' || n.value === 'prevTime') usesTime = true;
    } else if (n.op === 'uniform') {
      usedUniforms.set(n.value.name, {
        name: n.value.name,
        type: n.type,
        defaultValue: n.value.defaultValue,
        isDynamic: n.value.isDynamic,
      });
    } else if (n.op === 'texSample') {
      allTexSamples.push(n);
      if (n.value.inNonUniform) nonUniformTexSamples.push(n);
    }
    // Collect both primal helpers (for non-AD / surface / branches) and AD helpers (when AD enabled)
    collectHelpersForOp(n, wgslHelperSet, false);
    if (canAnalyticalAd) collectHelpersForOp(n, wgslHelperSet, true);
    if (inVertexStage) {
      collectHelpersForOp(n, wgslVertexHelperSet, false);
      if (canAnalyticalAd) collectHelpersForOp(n, wgslVertexHelperSet, true);
    }
    collectHelpersForOp(n, glslHelperSet, false);
  };

  walkBlockExprs(scope.rootBlock, null, (n) => visitExpr(n, true));
  walkExpr(positionOffsetExpr, (n) => visitExpr(n, true));
  if (vertexNormalExpr) walkExpr(vertexNormalExpr, (n) => visitExpr(n, true));
  for (const chExpr of Object.values(surfaceChannels)) walkExpr(chExpr, (n) => visitExpr(n, false));

  // If AD needs pow_f32 for derivative of pow, make sure helper is included
  if (canAnalyticalAd) {
    const checkPow = (n) => {
      if (n.op === 'pow') {
        wgslHelperSet.add('pow_f32');
        wgslVertexHelperSet.add('pow_f32');
        glslHelperSet.add('pow_f32');
      }
    };
    walkBlockExprs(scope.rootBlock, null, checkPow);
    walkExpr(positionOffsetExpr, checkPow);
  }

  // Max displacement (explicit or interval arithmetic)
  let maxDisplacement;
  let maxDisplacementSource;
  if (rawOut.maxDisplacement !== undefined && rawOut.maxDisplacement !== null) {
    const v = Number(rawOut.maxDisplacement);
    if (!Number.isFinite(v) || v < 0) {
      throw new RangeError(`maxDisplacement must be a non-negative finite number, got ${rawOut.maxDisplacement}`);
    }
    maxDisplacement = v;
    maxDisplacementSource = 'explicit';
  } else if (hasPositionOffset) {
    const derived = deriveMaxDisplacement(scope.rootBlock, positionOffsetExpr);
    maxDisplacement = derived.value;
    maxDisplacementSource = derived.source;
  } else {
    maxDisplacement = 0;
    maxDisplacementSource = 'zero';
  }

  const uniformList = Array.from(usedUniforms.values());
  const hasUniforms = uniformList.length > 0;
  const autoDerivedNormal = hasPositionOffset && !hasExplicitNormal;

  // --- Emit WGSL Vertex (+ optional Surface) ---
  const emitTargetModule = (target, { includeSurface = true } = {}) => {
    const isWgsl = target === 'wgsl';
    const emitSurface = includeSurface && hasSurfaceChannels;
    const sections = [];
    if (!isWgsl) {
      sections.push('#version 300 es\nprecision highp float;\nprecision highp int;');
    }
    sections.push(isWgsl ? FIELD_VERTEX_STRUCTS_WGSL.trim() : FIELD_VERTEX_STRUCTS_GLSL.trim());

    if (hasUniforms) {
      if (isWgsl) {
        const fields = uniformList.map((u) => `  u_${u.name} : ${WGSL_TYPE[u.type]},`).join('\n');
        const defs = uniformList.map((u) => fmtWgslLiteral(u.type, u.defaultValue)).join(', ');
        sections.push(`struct G4FieldUniforms {\n${fields}\n};\nfn g4_default_vertex_uniforms() -> G4FieldUniforms {\n  return G4FieldUniforms(${defs});\n}`);
      } else {
        const fields = uniformList.map((u) => `  ${GLSL_TYPE[u.type]} u_${u.name};`).join('\n');
        const defs = uniformList.map((u) => fmtGlslLiteral(u.type, u.defaultValue)).join(', ');
        sections.push(`struct G4FieldUniforms {\n${fields}\n};\nG4FieldUniforms g4_default_vertex_uniforms() {\n  return G4FieldUniforms(${defs});\n}`);
      }
    }

    if (emitSurface) {
      const chFields = Object.entries(surfaceChannels)
        .map(([name, ex]) => (isWgsl ? `  ${name} : ${WGSL_TYPE[ex.type]},` : `  ${GLSL_TYPE[ex.type]} ${name};`))
        .join('\n');
      sections.push(`struct G4SurfaceOut {\n${chFields}\n};`);
    }

    const activeWgslHelpers = emitSurface ? wgslHelperSet : wgslVertexHelperSet;
    const helperBlocks = isWgsl ? collectWgslHelpers(activeWgslHelpers).blocks : collectGlslHelpers(glslHelperSet).blocks;
    if (helperBlocks.length > 0) sections.push(helperBlocks.join('\n\n'));

    // Vertex evaluation function `g4_eval_vertex_at(inp, evalTime [, u])`
    let tmpCounter = 0;
    const vtxCtx = {
      stage: 'vertex',
      timeVar: 'evalTime',
      hoistedGrads: new Map(),
      fallbackDdxVar: '',
      fallbackDdyVar: '',
      nextTmp: () => tmpCounter++,
    };
    const vLines = [];
    const wantAd = autoDerivedNormal && canAnalyticalAd;
    emitBlockTarget(scope.rootBlock, target, '  ', vLines, vtxCtx, wantAd);
    const offRes = emitExprWithAd(positionOffsetExpr, target, '  ', vLines, vtxCtx, wantAd);

    let normRef;
    if (hasExplicitNormal) {
      const nRes = emitExprWithAd(vertexNormalExpr, target, '  ', vLines, vtxCtx, false);
      normRef = nRes.valRef;
    } else if (wantAd) {
      const v3T = isWgsl ? 'vec3<f32>' : 'vec3';
      const fT = isWgsl ? 'f32' : 'float';
      const decl = (nm, ty, rh) => (isWgsl ? `  let ${nm} : ${ty} = ${rh};` : `  ${ty} ${nm} = ${rh};`);
      vLines.push(decl('_jr0', v3T, `${v3T}(1.0, 0.0, 0.0) + ${offRes.derComps[0]}`));
      vLines.push(decl('_jr1', v3T, `${v3T}(0.0, 1.0, 0.0) + ${offRes.derComps[1]}`));
      vLines.push(decl('_jr2', v3T, `${v3T}(0.0, 0.0, 1.0) + ${offRes.derComps[2]}`));
      vLines.push(decl('_c0', v3T, 'cross(_jr1, _jr2)'));
      vLines.push(decl('_c1', v3T, 'cross(_jr2, _jr0)'));
      vLines.push(decl('_c2', v3T, 'cross(_jr0, _jr1)'));
      vLines.push(decl('_dnRaw', v3T, `${v3T}(dot(_c0, inp.normal), dot(_c1, inp.normal), dot(_c2, inp.normal))`));
      vLines.push(decl('_dnLen', fT, 'length(_dnRaw)'));
      vLines.push(decl(
        '_dnOut',
        v3T,
        isWgsl
          ? 'select(inp.normal, _dnRaw / max(_dnLen, 1e-8), _dnLen > 1e-8)'
          : '(_dnLen > 1e-8 ? (_dnRaw / max(_dnLen, 1e-8)) : inp.normal)'
      ));
      normRef = '_dnOut';
    } else {
      normRef = 'inp.normal';
    }

    if (isWgsl) {
      vLines.push(`  return G4VertexSample(${offRes.valRef}, ${normRef});`);
      const paramsAt = hasUniforms
        ? 'inp : G4FieldVertexIn, evalTime : f32, u : G4FieldUniforms'
        : 'inp : G4FieldVertexIn, evalTime : f32';
      const paramsMain = hasUniforms ? 'inp : G4FieldVertexIn, u : G4FieldUniforms' : 'inp : G4FieldVertexIn';
      const callArgsCurr = hasUniforms ? 'inp, inp.time, u' : 'inp, inp.time';
      const callArgsPrev = hasUniforms ? 'inp, inp.prevTime, u' : 'inp, inp.prevTime';
      sections.push(`fn g4_eval_vertex_at(${paramsAt}) -> G4VertexSample {\n${vLines.join('\n')}\n}`);
      const prevLine = usesTime
        ? `  let prevS = g4_eval_vertex_at(${callArgsPrev});\n  let prevOff = prevS.offset;`
        : `  let prevOff = currS.offset;`;
      sections.push(
        `fn g4_eval_vertex(${paramsMain}) -> G4FieldVertexOut {\n` +
        `  let currS = g4_eval_vertex_at(${callArgsCurr});\n` +
        `${prevLine}\n` +
        `  return G4FieldVertexOut(currS.offset, currS.normal, prevOff, ${fmtFloat(maxDisplacement)});\n` +
        `}`
      );
    } else {
      vLines.push(`  return G4VertexSample(${offRes.valRef}, ${normRef});`);
      const paramsAt = hasUniforms
        ? 'G4FieldVertexIn inp, float evalTime, G4FieldUniforms u'
        : 'G4FieldVertexIn inp, float evalTime';
      const paramsMain = hasUniforms ? 'G4FieldVertexIn inp, G4FieldUniforms u' : 'G4FieldVertexIn inp';
      const callArgsCurr = hasUniforms ? 'inp, inp.time, u' : 'inp, inp.time';
      const callArgsPrev = hasUniforms ? 'inp, inp.prevTime, u' : 'inp, inp.prevTime';
      sections.push(`G4VertexSample g4_eval_vertex_at(${paramsAt}) {\n${vLines.join('\n')}\n}`);
      const prevLine = usesTime
        ? `  G4VertexSample prevS = g4_eval_vertex_at(${callArgsPrev});\n  vec3 prevOff = prevS.offset;`
        : `  vec3 prevOff = currS.offset;`;
      sections.push(
        `G4FieldVertexOut g4_eval_vertex(${paramsMain}) {\n` +
        `  G4VertexSample currS = g4_eval_vertex_at(${callArgsCurr});\n` +
        `${prevLine}\n` +
        `  return G4FieldVertexOut(currS.offset, currS.normal, prevOff, ${fmtFloat(maxDisplacement)});\n` +
        `}`
      );
    }

    // Optional surface function with automatic non-uniform textureSample -> hoisted dpdx/dpdy + textureSampleGrad!
    const hoistedTexIds = [];
    if (emitSurface) {
      let sTmp = 0;
      const hoistedGrads = new Map();
      const sLines = [];
      const sCtx = {
        stage: 'fragment',
        timeVar: 'inp.time',
        hoistedGrads,
        fallbackDdxVar: '_g4_base_ddx',
        fallbackDdyVar: '_g4_base_ddy',
        nextTmp: () => sTmp++,
      };

      // Hoist uniform-control-flow partial derivatives BEFORE any If/Loop!
      if (nonUniformTexSamples.length > 0) {
        const ddxFn = isWgsl ? 'dpdx' : 'dFdx';
        const ddyFn = isWgsl ? 'dpdy' : 'dFdy';
        const v2T = isWgsl ? 'vec2<f32>' : 'vec2';
        let needFallback = false;
        for (const ts of nonUniformTexSamples) {
          const uvExpr = ts.args[0];
          if (!exprDependsOnLocalState(uvExpr)) {
            const uvRes = emitExprWithAd(uvExpr, target, '  ', sLines, sCtx, false);
            const ddxVar = `_g4_ddx_${ts.value.sampleId}`;
            const ddyVar = `_g4_ddy_${ts.value.sampleId}`;
            sLines.push(isWgsl
              ? `  let ${ddxVar} : ${v2T} = ${ddxFn}(${uvRes.valRef});`
              : `  ${v2T} ${ddxVar} = ${ddxFn}(${uvRes.valRef});`);
            sLines.push(isWgsl
              ? `  let ${ddyVar} : ${v2T} = ${ddyFn}(${uvRes.valRef});`
              : `  ${v2T} ${ddyVar} = ${ddyFn}(${uvRes.valRef});`);
            hoistedGrads.set(ts.value.sampleId, { ddxVar, ddyVar });
            hoistedTexIds.push(ts.value.sampleId);
          } else {
            needFallback = true;
            hoistedTexIds.push(ts.value.sampleId);
          }
        }
        if (needFallback) {
          sLines.push(isWgsl
            ? `  let _g4_base_ddx : ${v2T} = ${ddxFn}(inp.uv);`
            : `  ${v2T} _g4_base_ddx = ${ddxFn}(inp.uv);`);
          sLines.push(isWgsl
            ? `  let _g4_base_ddy : ${v2T} = ${ddyFn}(inp.uv);`
            : `  ${v2T} _g4_base_ddy = ${ddyFn}(inp.uv);`);
        }
      }

      emitBlockTarget(scope.rootBlock, target, '  ', sLines, sCtx, false);
      if (isWgsl) {
        sLines.push('  var outSurf : G4SurfaceOut;');
      } else {
        sLines.push('  G4SurfaceOut outSurf;');
      }
      for (const [name, chExpr] of Object.entries(surfaceChannels)) {
        const res = emitExprWithAd(chExpr, target, '  ', sLines, sCtx, false);
        sLines.push(`  outSurf.${name} = ${res.valRef};`);
      }
      sLines.push('  return outSurf;');

      if (isWgsl) {
        const paramsSurf = hasUniforms ? 'inp : G4FieldVertexIn, u : G4FieldUniforms' : 'inp : G4FieldVertexIn';
        sections.push(`fn g4_eval_surface(${paramsSurf}) -> G4SurfaceOut {\n${sLines.join('\n')}\n}`);
      } else {
        const paramsSurf = hasUniforms ? 'G4FieldVertexIn inp, G4FieldUniforms u' : 'G4FieldVertexIn inp';
        sections.push(`G4SurfaceOut g4_eval_surface(${paramsSurf}) {\n${sLines.join('\n')}\n}`);
      }
    }

    return {
      code: sections.join('\n\n') + '\n',
      hoistedNonUniformTextureIds: hoistedTexIds,
    };
  };

  const wgslRes = emitTargetModule('wgsl', { includeSurface: true });
  const wgslVertexRes = emitTargetModule('wgsl', { includeSurface: false });
  const glslRes = emitTargetModule('glsl', { includeSurface: true });

  // --- Float64 CPU Evaluator Closure ---
  const buildCpuEnv = (inputCtx, evalTimeOverride) => {
    const c = inputCtx || {};
    const t = evalTimeOverride !== undefined ? evalTimeOverride : (c.time ?? 0);
    return {
      evalTime: t,
      uniforms: c.uniforms ?? null,
      sampleTexture: c.sampleTexture ?? null,
      vars: new Map(),
      loops: new Map(),
      inputs: {
        pos: c.pos || c.position || [0, 0, 0],
        normal: c.normal || [0, 1, 0],
        tangent: c.tangent || [1, 0, 0, 1],
        uv: c.uv || [0, 0],
        time: t,
        prevTime: c.prevTime ?? t,
        instanceId: c.instanceId ?? 0,
        vertexColor: c.vertexColor || [1, 1, 1, 1],
        curvature: c.curvature ?? 0,
        cavity: c.cavity ?? 1,
        thickness: c.thickness ?? 1,
        viewDir: c.viewDir || [0, 0, 1],
        cameraPos: c.cameraPos || [0, 0, 0],
      },
    };
  };

  const evalVertexAtCpu = (inputCtx, evalTimeOverride, wantAd = true) => {
    const env = buildCpuEnv(inputCtx, evalTimeOverride);
    execBlockCpuDual(scope.rootBlock, env, wantAd && autoDerivedNormal && canAnalyticalAd);
    const offRes = evalExprCpuDual(positionOffsetExpr, env, wantAd && autoDerivedNormal && canAnalyticalAd);
    let norm;
    if (hasExplicitNormal) {
      norm = evalExprCpuDual(vertexNormalExpr, env, false).v;
    } else if (autoDerivedNormal && canAnalyticalAd && wantAd) {
      norm = cofactorNormalCpu(offRes.g, env.inputs.normal);
    } else {
      norm = [...env.inputs.normal];
    }
    return { offset: offRes.v, normal: norm, jacobianOffsetRows: offRes.g };
  };

  const evalVertexCpu = (inputCtx = {}) => {
    const tCurr = inputCtx.time ?? 0;
    const tPrev = inputCtx.prevTime ?? tCurr;
    const curr = evalVertexAtCpu(inputCtx, tCurr, true);
    const prev = usesTime && tPrev !== tCurr ? evalVertexAtCpu(inputCtx, tPrev, false) : curr;
    const basePos = inputCtx.pos || inputCtx.position || [0, 0, 0];
    return {
      positionOffset: curr.offset,
      displacedPosition: [
        basePos[0] + curr.offset[0],
        basePos[1] + curr.offset[1],
        basePos[2] + curr.offset[2],
      ],
      vertexNormal: curr.normal,
      prevPositionOffset: prev.offset,
      maxDisplacement,
      jacobianOffsetRows: curr.jacobianOffsetRows,
    };
  };

  const evalSurfaceCpu = (inputCtx = {}) => {
    const env = buildCpuEnv(inputCtx, inputCtx.time ?? 0);
    execBlockCpuDual(scope.rootBlock, env, false);
    const out = {};
    for (const [name, chExpr] of Object.entries(surfaceChannels)) {
      out[name] = evalExprCpuDual(chExpr, env, false).v;
    }
    return out;
  };

  const texturesUsed = Array.from(new Set(allTexSamples.map((n) => `${n.value.texture}:${n.value.sampler}`)))
    .map((s) => {
      const [texture, sampler] = s.split(':');
      return { texture, sampler };
    });

  return {
    hasVertexStage: hasPositionOffset || hasExplicitNormal,
    hasSurfaceStage: hasSurfaceChannels,
    hasControlFlow,
    displacementSpace,
    maxDisplacement,
    maxDisplacementSource,
    autoDerivedNormal,
    usesAnalyticalAd: autoDerivedNormal && canAnalyticalAd,
    usesTime,
    usedInputs: Array.from(usedInputs),
    usedUniforms: uniformList,
    texturesUsed,
    hoistedNonUniformTextureIds: wgslRes.hoistedNonUniformTextureIds,
    diagnostics: [...scope.diagnostics],
    wgsl: wgslRes.code,
    wgslVertex: wgslVertexRes.code,
    glsl: glslRes.code,
    evalVertexCpu,
    evalSurfaceCpu,
  };
}

/** Alias matching `defineMaterial` ergonomics for vertex + surface procedural materials. */
export function defineVertexMaterial(builderFn, opts = {}) {
  return compileVertexField(builderFn, opts);
}

export { buildDisplacedVertexWgsl } from './vertex-pass-wgsl.mjs';
