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
  color,
  guardNormalExpr,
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
import {
  BL_OPS, addBandLimitHelpers, emitBandLimitCall, emitFwExpr, emitScalarFw, emitLostVarExpr,
  normDpVec, maxCompCpu, zeroFwCpu, evalNodeFwCpu, evalNodeLvCpu, applyLostBumpRoughnessCpu,
} from './band-limit.mjs';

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
  constructor(varId, type, name, scope, declBlock = null) {
    super('varRef', type, [], { varId, name, type });
    this.varId = varId;
    this.varName = name;
    this.key = `varRef<${type}>${varId}`;
    this._scope = scope;
    this._declBlock = declBlock;
  }

  read() {
    if (this._scope && this._declBlock && !this._scope.stack.includes(this._declBlock)) {
      throw new Error(`FieldGraph scope error: variable '${this.varName}' read outside its declaring block`);
    }
    return this;
  }

  assign(rhs) { return this._set('=', coerceToType(rhs, this.type)); }
  addAssign(rhs) { return this._set('+=', coerceForCompound(rhs, this.type, '+=')); }
  subAssign(rhs) { return this._set('-=', coerceForCompound(rhs, this.type, '-=')); }
  mulAssign(rhs) { return this._set('*=', coerceForCompound(rhs, this.type, '*=')); }
  divAssign(rhs) { return this._set('/=', coerceForCompound(rhs, this.type, '/=')); }
  _set(op, expr) {
    if (this._scope && this._declBlock && !this._scope.stack.includes(this._declBlock)) {
      throw new Error(`FieldGraph scope error: variable '${this.varName}' assigned outside its declaring block`);
    }
    this._scope.pushStmt({ kind: 'varAssign', varId: this.varId, op, type: this.type, expr });
    return this;
  }
}

export class LoopIndexExpr extends Expr {
  constructor(indexName, scope = null, declBlock = null) {
    super('loopIndex', 'i32', [], { indexName });
    this.indexName = indexName;
    this.key = `loopIndex<i32>${indexName}`;
    this._scope = scope;
    this._declBlock = declBlock;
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
  constructor({ clampLoops, clampIterations = false, maxLoopIterations = MAX_LOOP_ITERATIONS, textures = null } = {}) {
    this.rootBlock = { kind: 'block', statements: [] };
    this.stack = [this.rootBlock];
    this.controlDepth = 0; // > 0 when inside If / ElseIf / Else / Loop (non-uniform!)
    this.loopDepth = 0;
    this.varCounter = 0;
    this.loopCounter = 0;
    this.texSampleCounter = 0;
    this.vars = new Map(); // varId -> { varId, type, name }
    this.textures = textures && typeof textures === 'object' ? textures : null;
    // `clampLoops` is the documented compileVertexField option; `clampIterations` stays as an alias.
    this.clampIterations = Boolean(clampLoops ?? clampIterations);
    const cap = Math.floor(Number(maxLoopIterations));
    this.maxLoopIterations = Number.isNaN(cap) ? MAX_LOOP_ITERATIONS : Math.min(MAX_LOOP_ITERATIONS, Math.max(1, cap));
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
    const declBlock = this.currentBlock();
    const vHandle = new VarExpr(varId, initExpr.type, name || varId, this, declBlock);
    this.vars.set(varId, { varId, type: initExpr.type, name: name || varId });
    this.pushStmt({ kind: 'varDecl', varId, type: initExpr.type, init: initExpr });
    return vHandle;
  }

  recordBlock(fn, arg, { nonUniform = false, isLoop = false, block = null } = {}) {
    const blk = block ?? { kind: 'block', statements: [] };
    this.stack.push(blk);
    if (nonUniform) this.controlDepth++;
    if (isLoop) this.loopDepth++;
    try {
      fn(arg);
    } finally {
      if (isLoop) this.loopDepth--;
      if (nonUniform) this.controlDepth--;
      this.stack.pop();
    }
    return blk;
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

    const capBound = (n, kind) => {
      if (!Number.isFinite(n) || n < 0) throw new RangeError(`FieldGraph Loop ${kind} must be a non-negative finite number, got ${n}`);
      const r = Math.floor(n);
      if (r <= capLimit) return r;
      if (allowClamp) {
        this.diagnostics.push({ level: 'warning', code: 'TDR_LOOP_CLAMPED', message: `Loop ${kind} ${r} clamped to TDR safety ceiling ${capLimit}` });
        return capLimit;
      }
      throw new RangeError(`TDR loop bound exceeded: ${kind} ${r} exceeds safety ceiling ${capLimit}`);
    };
    let isConstCount = false, constCount = 0, countExpr = null, maxIterations = loopOpts.maxIterations ?? capLimit;
    if (typeof countInput === 'number') {
      isConstCount = true;
      constCount = maxIterations = capBound(countInput, 'count');
    } else if (countInput instanceof Expr && countInput.op === 'const' && countInput.type === 'f32') {
      isConstCount = true;
      constCount = maxIterations = capBound(countInput.value, 'count');
    } else {
      countExpr = countInput instanceof LoopIndexExpr ? countInput.toFloat() : asExpr(countInput);
      if (countExpr.type !== 'f32') throw new TypeError(`FieldGraph Loop dynamic count must be f32, got '${countExpr.type}'`);
      maxIterations = capBound(maxIterations, 'maxIterations');
    }

    const indexName = `i${this.loopCounter++}`;
    const loopBlock = { kind: 'block', statements: [] };
    const idxExpr = new LoopIndexExpr(indexName, this, loopBlock);
    const loopCtrl = {
      i: idxExpr,
      index: idxExpr,
      Break: () => this.recordJump('break'),
      Continue: () => this.recordJump('continue'),
    };
    const body = this.recordBlock(bodyFn, loopCtrl, { nonUniform: true, isLoop: true, block: loopBlock });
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

  recordJump(kind) {
    if (this.loopDepth <= 0) throw new Error(`FieldGraph ${kind === 'break' ? 'Break' : 'Continue'}() is only valid inside f.Loop(...)`);
    this.pushStmt({ kind });
  }

  recordTextureSample(uvInput, opts = {}) {
    const raw = asExpr(uvInput);
    const texture = String(opts.texture ?? 'u_fieldTex');
    const texSpec = this.textures?.[texture];
    const dim = opts.dimension ?? texSpec?.dimension ?? (opts.layer !== undefined ? '2d-array' : (raw.type === 'vec3' ? '3d' : '2d'));
    const is2dArr = dim === '2d-array';
    const is3 = dim === '3d' || dim === 'cube';
    const coordType = is3 ? 'vec3' : 'vec2';
    const uvExpr = coerceToType(raw, coordType);
    if (opts.grad !== undefined && opts.grad !== null && (!Array.isArray(opts.grad) || opts.grad.length !== 2)) {
      throw new TypeError('sampleTexture: opts.grad must be a 2-element [ddx, ddy] tuple');
    }
    const hasGrad = Array.isArray(opts.grad) && opts.grad.length === 2;
    const hasLevel = !hasGrad && opts.level !== undefined && opts.level !== null;
    const args = [uvExpr];
    let layerIdx = -1;
    let levelIdx = -1;
    let gradIdx = -1;
    if (is2dArr) {
      layerIdx = args.length;
      args.push(opts.layer instanceof LoopIndexExpr ? opts.layer.toFloat() : coerceToType(opts.layer ?? 0, 'f32'));
    }
    if (hasLevel) {
      levelIdx = args.length;
      args.push(opts.level instanceof LoopIndexExpr ? opts.level.toFloat() : coerceToType(opts.level, 'f32'));
    }
    if (hasGrad) {
      gradIdx = args.length;
      args.push(coerceToType(opts.grad[0], coordType), coerceToType(opts.grad[1], coordType));
    }
    const sampleId = this.texSampleCounter++;
    const sampler = String(opts.sampler ?? texSpec?.samplerName ?? (texSpec ? `${texture}_smp` : 'u_fieldSamp'));
    const inNonUniform = this.inNonUniform();
    return makeUniqueExpr(
      'texSample',
      'vec4',
      args,
      {
        sampleId,
        texture,
        sampler,
        dimension: is2dArr ? '2d-array' : is3 ? dim : '2d',
        coordType,
        inNonUniform,
        needsHoist: inNonUniform && !hasLevel && !hasGrad,
        layerIdx,
        levelIdx,
        gradIdx,
      },
      `texSample<vec4>#${sampleId}`
    );
  }

  recordTextureLoad(coordInput, opts = {}) {
    const raw = asExpr(coordInput);
    const texture = String(opts.texture ?? 'u_fieldTex');
    const texSpec = this.textures?.[texture];
    const dim = opts.dimension ?? texSpec?.dimension ?? (opts.layer !== undefined ? '2d-array' : (raw.type === 'vec3' ? '3d' : '2d'));
    if (dim === 'cube') {
      throw new TypeError('loadTexture: cube textures are not supported by textureLoad/texelFetch; use sampleTexture instead');
    }
    const is2dArr = dim === '2d-array';
    const is3 = dim === '3d';
    const coordType = is3 ? 'vec3' : 'vec2';
    const coordExpr = coerceToType(raw, coordType);
    const args = [coordExpr];
    let layerIdx = -1;
    if (is2dArr) {
      layerIdx = args.length;
      args.push(opts.layer instanceof LoopIndexExpr ? opts.layer.toFloat() : coerceToType(opts.layer ?? 0, 'f32'));
    }
    const levelIdx = args.length;
    args.push(opts.level instanceof LoopIndexExpr ? opts.level.toFloat() : coerceToType(opts.level ?? 0, 'f32'));
    const sampleId = this.texSampleCounter++;
    return makeUniqueExpr(
      'texLoad',
      'vec4',
      args,
      {
        sampleId,
        texture,
        sampler: null,
        dimension: is2dArr ? '2d-array' : is3 ? '3d' : '2d',
        coordType,
        inNonUniform: this.inNonUniform(),
        needsHoist: false,
        layerIdx,
        levelIdx,
      },
      `texLoad<vec4>#${sampleId}`
    );
  }
}

/**
 * Create an imperative + vertex-capable FieldGraph builder context extending `createBuilderContext()`.
 */
export function createVertexFieldContext(opts = {}) {
  const base = createBuilderContext();
  const scope = new ScopeRecorder(opts);

  const prevTime = makeUniqueExpr('vinput', 'f32', [], 'prevTime', 'vinput<f32>prevTime');
  const instanceId = makeUniqueExpr('vinput', 'f32', [], 'instanceId', 'vinput<f32>instanceId');
  const vertexColor = makeUniqueExpr('vinput', 'vec4', [], 'vertexColor', 'vinput<vec4>vertexColor');

  const ctx = {
    ...base,
    tangent: base.tangent,
    worldTan: base.worldTan,
    uv1: base.uv1,
    localPos: base.localPos,
    vertexScalar: base.vertexScalar,
    sceneAO: base.sceneAO,
    contactProximity: base.contactProximity,
    rainShelter: base.rainShelter,
    fwidth: base.fwidth,
    dpdx: base.dpdx,
    dpdy: base.dpdy,
    noise2D,
    // Additional vertex-stage inputs
    prevTime,
    instanceId,
    vertexColor,
    // Imperative Region-SSA control flow
    Var: (initVal, name) => scope.declareVar(initVal, name),
    If: (cond, thenFn) => scope.recordIf(cond, thenFn),
    Loop: (a, b, c) => scope.recordLoop(a, b, c),
    Break: () => scope.recordJump('break'),
    Continue: () => scope.recordJump('continue'),
    toFloat: (x) => makeToFloatExpr(x),
    // Uniformity-safe texture sampling (auto-lowers inside If/Loop -> hoisted dpdx/dpdy + textureSampleGrad!)
    sampleTexture: (uvExpr, texOpts) => scope.recordTextureSample(uvExpr, texOpts),
    textureSample: (uvExpr, texOpts) => scope.recordTextureSample(uvExpr, texOpts),
    // Exact integer texel fetch (uniformity-free, zero extra sampler slots!)
    loadTexture: (coordExpr, texOpts) => scope.recordTextureLoad(coordExpr, texOpts),
  };

  return { ctx, scope };
}

// ---------------------------------------------------------------------------
// Graph Analysis: Inputs, Uniforms, Helpers, Texture Samples, AD Eligibility, Interval Bounds
// ---------------------------------------------------------------------------

function walkExpr(expr, visit, seen = new Set()) {
  if (!expr || typeof expr !== 'object') return;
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

function walkBlockExprs(block, visitStmt, visitExpr, seen = null, nonUniformDepth = 0) {
  if (!block || !Array.isArray(block.statements)) return;
  const exprSeen = seen ?? new Set();
  for (const st of block.statements) {
    if (visitStmt) visitStmt(st, nonUniformDepth);
    if (st.kind === 'varDecl') {
      walkExpr(st.init, (n) => visitExpr(n, nonUniformDepth), exprSeen);
    } else if (st.kind === 'varAssign') {
      walkExpr(st.expr, (n) => visitExpr(n, nonUniformDepth), exprSeen);
    } else if (st.kind === 'if') {
      for (let bi = 0; bi < st.branches.length; bi++) {
        const br = st.branches[bi];
        const condDepth = bi === 0 ? nonUniformDepth : nonUniformDepth + 1;
        walkExpr(br.cond, (n) => visitExpr(n, condDepth), exprSeen);
        walkBlockExprs(br.body, visitStmt, visitExpr, exprSeen, nonUniformDepth + 1);
      }
      if (st.elseBody) walkBlockExprs(st.elseBody, visitStmt, visitExpr, exprSeen, nonUniformDepth + 1);
    } else if (st.kind === 'loop') {
      if (st.countExpr) walkExpr(st.countExpr, (n) => visitExpr(n, nonUniformDepth), exprSeen);
      walkBlockExprs(st.body, visitStmt, visitExpr, exprSeen, nonUniformDepth + 1);
    }
  }
}

const SURFACE_ONLY_VERTEX_INPUTS = /* @__PURE__ */ new Set(['curvature', 'cavity', 'thickness', 'viewDir', 'cameraPos']);
const vtxInputErr = (n) => new TypeError(`compileVertexField: surface-only input '${n}' is not available in vertex stage (positionOffset/vertexNormal).`);

function collectVertexBlock(rootBlock, vertexExprs) {
  const varDeps = new Map();
  const addDep = (id, ex) => { if (ex) (varDeps.get(id) ?? varDeps.set(id, []).get(id)).push(ex); };
  const scan = (block, enc, loops) => {
    for (const st of block.statements) {
      if (st.kind === 'varDecl' || st.kind === 'varAssign') {
        addDep(st.varId, st.kind === 'varDecl' ? st.init : st.expr);
        for (const c of enc) addDep(st.varId, c);
        for (const lp of loops) lp.w.add(st.varId);
      } else if (st.kind === 'break' || st.kind === 'continue') {
        const lp = loops[loops.length - 1];
        if (lp) lp.c.push(...enc);
      } else if (st.kind === 'if') {
        const nc = [...enc];
        for (const br of st.branches) { nc.push(br.cond); scan(br.body, nc, loops); }
        if (st.elseBody) scan(st.elseBody, nc, loops);
      } else if (st.kind === 'loop') {
        const lp = { w: new Set(), c: st.countExpr ? [st.countExpr] : [] };
        loops.push(lp);
        scan(st.body, st.countExpr ? [...enc, st.countExpr] : enc, loops);
        loops.pop();
        for (const id of lp.w) for (const c of lp.c) addDep(id, c);
      }
    }
  };
  scan(rootBlock, [], []);

  const needed = new Set(), q = [...vertexExprs], seen = new Set();
  while (q.length) {
    walkExpr(q.pop(), (n) => {
      if (n.op === 'varRef' && !needed.has(n.value.varId)) {
        needed.add(n.value.varId);
        const ds = varDeps.get(n.value.varId);
        if (ds) q.push(...ds);
      }
    }, seen);
  }

  const filter = (block, inLoop) => {
    const out = [];
    let writes = false;
    for (const st of block.statements) {
      if (st.kind === 'varDecl' || st.kind === 'varAssign') {
        if (needed.has(st.varId)) { out.push(st); writes = true; }
      } else if (st.kind === 'break' || st.kind === 'continue') {
        if (inLoop) out.push(st);
      } else if (st.kind === 'loop') {
        const r = filter(st.body, true);
        if (r.writes) { out.push({ ...st, body: r.block }); writes = true; }
      } else if (st.kind === 'if') {
        const brs = st.branches.map((b) => { const r = filter(b.body, inLoop); if (r.writes) writes = true; return { cond: b.cond, body: r.block }; });
        const el = st.elseBody ? filter(st.elseBody, inLoop) : null;
        if (el?.writes) writes = true;
        if (brs.some((b) => b.body.statements.length) || el?.block.statements.length) {
          out.push({ kind: 'if', branches: brs, elseBody: el?.block ?? null });
        }
      }
    }
    return { block: { statements: out }, writes };
  };
  return filter(rootBlock, false).block;
}

function exprDependsOnLocalState(expr) {
  let dep = false;
  walkExpr(expr, (n) => {
    if (n.op === 'varRef' || n.op === 'loopIndex') dep = true;
  });
  return dep;
}

function validateExprScope(expr, activeVars, activeLoops, varNames) {
  if (!expr) return;
  walkExpr(expr, (n) => {
    if (n.op === 'varRef' && !activeVars.has(n.value.varId)) {
      throw new Error(`FieldGraph scope error: variable '${varNames.get(n.value.varId)?.name ?? n.value.name ?? n.value.varId}' used outside its declaring block`);
    }
    if (n.op === 'loopIndex' && !activeLoops.has(n.value.indexName)) {
      throw new Error(`FieldGraph scope error: loop index '${n.value.indexName}' used outside its declaring Loop`);
    }
  });
}

function validateBlockScopes(block, activeVars, activeLoops, varNames) {
  for (const st of block.statements) {
    if (st.kind === 'varDecl') {
      validateExprScope(st.init, activeVars, activeLoops, varNames);
      activeVars.add(st.varId);
    } else if (st.kind === 'varAssign') {
      if (!activeVars.has(st.varId)) {
        throw new Error(`FieldGraph scope error: variable '${varNames.get(st.varId)?.name ?? st.varId}' assigned outside its declaring block`);
      }
      validateExprScope(st.expr, activeVars, activeLoops, varNames);
    } else if (st.kind === 'if') {
      for (const br of st.branches) {
        validateExprScope(br.cond, activeVars, activeLoops, varNames);
        validateBlockScopes(br.body, new Set(activeVars), new Set(activeLoops), varNames);
      }
      if (st.elseBody) validateBlockScopes(st.elseBody, new Set(activeVars), new Set(activeLoops), varNames);
    } else if (st.kind === 'loop') {
      if (!st.isConstCount && st.countExpr) validateExprScope(st.countExpr, activeVars, activeLoops, varNames);
      const childLoops = new Set(activeLoops);
      childLoops.add(st.indexName);
      validateBlockScopes(st.body, new Set(activeVars), childLoops, varNames);
    }
  }
}

const GLSL_AD_HELPERS = /* @__PURE__ */ Object.freeze({
  dsmoothstep: `vec3 g4_dsmoothstep(float e0, vec3 de0, float e1, vec3 de1, float x, vec3 dx) {
  float d = e1 - e0;
  if (abs(d) <= 1e-12) return vec3(0.0);
  float u = (x - e0) / d;
  if (u <= 0.0 || u >= 1.0) return vec3(0.0);
  vec3 du = ((dx - de0) - u * (de1 - de0)) / d;
  return du * (6.0 * u * (1.0 - u));
}`,
  grad3_vec: `vec3 g4_grad3_vec(uint h) {
  uint g = h & 15u;
  float a = ((g & 1u) == 0u) ? 1.0 : -1.0;
  float b = ((g & 2u) == 0u) ? 1.0 : -1.0;
  if (g < 4u) return vec3(a, b, 0.0);
  if (g < 8u) return vec3(a, 0.0, b);
  if (g == 12u || g == 14u) return vec3(b, a, 0.0);
  return vec3(0.0, a, b);
}`,
  noise2d_d: `vec3 g4_noise2d_d(vec2 p) {
  vec2 fl = floor(p);
  ivec2 ip = ivec2(fl);
  vec2 f = p - fl;
  vec2 u = f * f * f * (f * (f * 6.0 - vec2(15.0)) + vec2(10.0));
  vec2 du = 30.0 * f * f * (f * (f - vec2(2.0)) + vec2(1.0));
  vec2 g00 = g4_grad2_vec(g4_hash_lat2(ip + ivec2(0, 0)));
  vec2 g10 = g4_grad2_vec(g4_hash_lat2(ip + ivec2(1, 0)));
  vec2 g01 = g4_grad2_vec(g4_hash_lat2(ip + ivec2(0, 1)));
  vec2 g11 = g4_grad2_vec(g4_hash_lat2(ip + ivec2(1, 1)));
  float n00 = dot(g00, f - vec2(0.0, 0.0));
  float n10 = dot(g10, f - vec2(1.0, 0.0));
  float n01 = dot(g01, f - vec2(0.0, 1.0));
  float n11 = dot(g11, f - vec2(1.0, 1.0));
  float k1 = n10 - n00;
  float k2 = n01 - n00;
  float k3 = n00 - n10 - n01 + n11;
  float raw = n00 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
  vec2 grd = mix(mix(g00, g10, u.x), mix(g01, g11, u.x), u.y) + du * vec2(k1 + k3 * u.y, k2 + k3 * u.x);
  float val = clamp(raw * 0.5 + 0.5, 0.0, 1.0);
  vec2 drv = (raw > -1.0 && raw < 1.0) ? (grd * 0.5) : vec2(0.0);
  return vec3(val, drv);
}`,
  noise3d_d: `vec4 g4_noise3d_d(vec3 p) {
  vec3 fl = floor(p);
  ivec3 ip = ivec3(fl);
  vec3 f = p - fl;
  vec3 u = f * f * f * (f * (f * 6.0 - vec3(15.0)) + vec3(10.0));
  vec3 du = 30.0 * f * f * (f * (f - vec3(2.0)) + vec3(1.0));
  vec3 g000 = g4_grad3_vec(g4_hash_lat(ip + ivec3(0, 0, 0)));
  vec3 g100 = g4_grad3_vec(g4_hash_lat(ip + ivec3(1, 0, 0)));
  vec3 g010 = g4_grad3_vec(g4_hash_lat(ip + ivec3(0, 1, 0)));
  vec3 g110 = g4_grad3_vec(g4_hash_lat(ip + ivec3(1, 1, 0)));
  vec3 g001 = g4_grad3_vec(g4_hash_lat(ip + ivec3(0, 0, 1)));
  vec3 g101 = g4_grad3_vec(g4_hash_lat(ip + ivec3(1, 0, 1)));
  vec3 g011 = g4_grad3_vec(g4_hash_lat(ip + ivec3(0, 1, 1)));
  vec3 g111 = g4_grad3_vec(g4_hash_lat(ip + ivec3(1, 1, 1)));
  float n000 = dot(g000, f - vec3(0.0, 0.0, 0.0));
  float n100 = dot(g100, f - vec3(1.0, 0.0, 0.0));
  float n010 = dot(g010, f - vec3(0.0, 1.0, 0.0));
  float n110 = dot(g110, f - vec3(1.0, 1.0, 0.0));
  float n001 = dot(g001, f - vec3(0.0, 0.0, 1.0));
  float n101 = dot(g101, f - vec3(1.0, 0.0, 1.0));
  float n011 = dot(g011, f - vec3(0.0, 1.0, 1.0));
  float n111 = dot(g111, f - vec3(1.0, 1.0, 1.0));
  float k1 = n100 - n000;
  float k2 = n010 - n000;
  float k3 = n001 - n000;
  float k4 = n000 - n100 - n010 + n110;
  float k5 = n000 - n010 - n001 + n011;
  float k6 = n000 - n100 - n001 + n101;
  float k7 = -n000 + n100 + n010 - n110 + n001 - n101 - n011 + n111;
  float raw = n000 + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
  vec3 gx00 = mix(g000, g100, u.x);
  vec3 gx10 = mix(g010, g110, u.x);
  vec3 gx01 = mix(g001, g101, u.x);
  vec3 gx11 = mix(g011, g111, u.x);
  vec3 gxy0 = mix(gx00, gx10, u.y);
  vec3 gxy1 = mix(gx01, gx11, u.y);
  vec3 grd = mix(gxy0, gxy1, u.z) + du * vec3(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z, k2 + k4 * u.x + k5 * u.z + k7 * u.x * u.z, k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);
  float val = clamp(raw * 0.5 + 0.5, 0.0, 1.0);
  vec3 drv = (raw > -1.0 && raw < 1.0) ? (grd * 0.5) : vec3(0.0);
  return vec4(val, drv);
}`,
});

function buildUnrolledFractalAdGlsl(key) {
  const m = /^(fbm2d_d|ridged2d_d|fbm_d|ridged_d)_(\d+)$/.exec(key);
  if (!m) return null;
  const kind = m[1], oct = Number(m[2]), is2D = kind.includes('2d'), isRidged = kind.startsWith('ridged');
  const pType = is2D ? 'vec2' : 'vec3', retType = is2D ? 'vec3' : 'vec4', gSwiz = is2D ? 'yz' : 'yzw';
  const shift = is2D ? 'vec2(17.13, 31.71)' : 'vec3(17.13, 31.71, 47.29)';
  const noiseFn = is2D ? 'g4_noise2d_d' : 'g4_noise3d_d';
  if (oct === 1) {
    if (!isRidged) return `${retType} g4_${key}(${pType} p, float lac, float gn) {\n  return ${noiseFn}(p);\n}`;
    return `${retType} g4_${key}(${pType} p, float lac, float gn) {\n  ${retType} d0 = ${noiseFn}(p);\n  float s0 = d0.x * 2.0 - 1.0;\n  float r0 = 1.0 - abs(s0);\n  return ${retType}(r0 * r0, (-4.0 * r0 * sign(s0)) * d0.${gSwiz});\n}`;
  }
  const lines = [
    `${retType} g4_${key}(${pType} p, float lac, float gn) {`,
    `  float acc = 0.0;`, `  ${pType} grd = ${pType}(0.0);`,
    `  float amp = 0.5;`, `  float frq = 1.0;`, `  float nrm = 0.0;`, `  ${pType} q = p;`,
  ];
  for (let i = 0; i < oct; i++) {
    lines.push(`  ${retType} d${i} = ${noiseFn}(q);`);
    if (!isRidged) {
      lines.push(`  acc = acc + amp * d${i}.x;`);
      lines.push(`  grd = grd + (amp * frq) * d${i}.${gSwiz};`);
    } else {
      lines.push(`  float s${i} = d${i}.x * 2.0 - 1.0;`);
      lines.push(`  float r${i} = 1.0 - abs(s${i});`);
      lines.push(`  acc = acc + amp * r${i} * r${i};`);
      lines.push(`  grd = grd + (amp * frq * (-4.0 * r${i} * sign(s${i}))) * d${i}.${gSwiz};`);
    }
    lines.push(`  nrm = nrm + amp;`);
    if (i < oct - 1) lines.push(`  q = q * lac + ${shift};`, `  amp = amp * gn;`, `  frq = frq * lac;`);
  }
  lines.push(`  float invN = 1.0 / max(nrm, 1e-6);`, `  return ${retType}(acc * invN, grd * invN);`, `}`);
  return lines.join('\n');
}

function collectGlslAdHelpers(helperSet) {
  const blocks = [];
  for (const key of ['dsmoothstep', 'grad3_vec', 'noise2d_d', 'noise3d_d']) {
    if (helperSet.has(key)) blocks.push(GLSL_AD_HELPERS[key]);
  }
  for (const key of helperSet) {
    const dyn = buildUnrolledFractalAdGlsl(key);
    if (dyn) blocks.push(dyn);
  }
  return blocks;
}

const SIMPLE_HELPERS = /* @__PURE__ */ Object.freeze({
  voronoi: ['pcg3d', 'hash33', 'voronoi'], voronoi2D: ['pcg2d', 'hash22', 'voronoi2d'],
  voronoi3Ext: ['pcg3d', 'hash33', 'hash3', 'voronoi3_ext'], voronoi2Ext: ['pcg2d', 'hash22', 'hash2', 'voronoi2_ext'],
  checker: ['checker'], sdfSphere: ['sdf_sphere'], sdfBox: ['sdf_box'], sdfCylinder: ['sdf_cylinder'],
  sdfTorus: ['sdf_torus'], sdfCapsule: ['sdf_capsule'], smoothUnion: ['smooth_union'],
  smoothSubtract: ['smooth_subtract'], smoothIntersect: ['smooth_intersect'], repeat: ['repeat'],
});

function collectHelpersForOp(node, helperSet, isAd) {
  const t = node.type, op = node.op;
  const addAll = (...hs) => { for (const h of hs) helperSet.add(h); };
  if (SIMPLE_HELPERS[op]) { addAll(...SIMPLE_HELPERS[op]); return; }
  if (op === 'mod' || op === 'normalize') { helperSet.add(`${op}_${t}`); return; }
  if (op === 'smoothstep' || op === 'atan2') {
    helperSet.add(`${op}_f32`);
    if (t !== 'f32') helperSet.add(`${op}_${t}`);
    if (op === 'smoothstep' && isAd) helperSet.add('dsmoothstep');
    return;
  }
  if (op === 'pow') {
    const e = node.args[1];
    if (e?.op === 'const') {
      const all = (v) => (Array.isArray(e.value) ? e.value.every((x) => x === v) : e.value === v);
      if (all(2)) { helperSet.add(`pow2_${t}`); return; }
      if (all(3)) { helperSet.add(`pow3_${t}`); return; }
    }
    helperSet.add('pow_f32');
    if (t !== 'f32') helperSet.add(`pow_${t}`);
    return;
  }
  if (op === 'noise2D' || op === 'fbm2D' || op === 'ridged2D') {
    addAll('pcg2d', 'hash_lat2', 'grad2_vec', isAd ? 'noise2d_d' : 'noise2d');
    if (op !== 'noise2D') helperSet.add(`${op === 'fbm2D' ? 'fbm2d' : 'ridged2d'}${isAd ? '_d' : ''}_${node.value.octaves}`);
  } else if (op === 'noise3D' || op === 'fbm' || op === 'ridged') {
    addAll('pcg3d', 'hash_lat', isAd ? 'grad3_vec' : 'grad3', isAd ? 'noise3d_d' : 'noise3d');
    if (op !== 'noise3D') helperSet.add(`${op}${isAd ? '_d' : ''}_${node.value.octaves}`);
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

function evalExprInterval(expr, varIntervals, loopIntervals, memo = new Map(), useUniformDefaults = false) {
  const key = expr.key;
  const hit = memo.get(key);
  if (hit) return hit;
  const res = evalExprIntervalUncached(expr, varIntervals, loopIntervals, memo, useUniformDefaults);
  memo.set(key, res);
  return res;
}

function evalExprIntervalUncached(expr, varIntervals, loopIntervals, memo, useUniformDefaults = false) {
  const w = TYPE_WIDTH[expr.type] ?? 1;
  const ev = (x) => evalExprInterval(x, varIntervals, loopIntervals, memo, useUniformDefaults);
  const fill = (lo, hi, n = w) => Array.from({ length: n }, () => [lo, hi]);
  switch (expr.op) {
    case 'const': return expr.type === 'bool' ? [[0, 1]] : ivConst(expr.value, w);
    case 'varRef': return varIntervals.get(expr.value.varId) ?? ivUnbounded(w);
    case 'loopIndex': return loopIntervals.get(expr.value.indexName) ?? [[0, MAX_LOOP_ITERATIONS]];
    case 'toFloat': return ev(expr.args[0]);
    case 'input':
    case 'vinput': {
      const n = expr.value;
      if (n === 'normal' || n === 'viewDir') return fill(-1, 1, 3);
      if (n === 'tangent' || n === 'worldTan') return fill(-1, 1, 4);
      if (n === 'uv' || n === 'uv1') return fill(0, 1, 2);
      if (n === 'vertexColor') return fill(0, 1, 4);
      if (n === 'cavity' || n === 'thickness') return [[0, 1]];
      return ivUnbounded(w);
    }
    case 'uniform': {
      const u = expr.value;
      if (u && u.min !== undefined && u.max !== undefined) {
        const toArr = (v) => (Array.isArray(v) ? v : Array.from({ length: w }, () => Number(v)));
        const mins = toArr(u.min), maxs = toArr(u.max);
        if (mins.every(Number.isFinite) && maxs.every(Number.isFinite)) {
          return Array.from({ length: w }, (_, k) => [Math.min(mins[k], maxs[k]), Math.max(mins[k], maxs[k])]);
        }
      }
      if (u && (u.isDynamic === false || useUniformDefaults)) return ivConst(u.defaultValue, w);
      return ivUnbounded(w);
    }
    case 'splat': { const s = ev(expr.args[0])[0]; return fill(s[0], s[1]); }
    case 'construct': return expr.args.flatMap(ev);
    case 'swizzle': { const src = ev(expr.args[0]); return Array.from(expr.value, (ch) => [...src[SWIZ_IDX[ch]]]); }
    case 'add': return ivBin(ev(expr.args[0]), ev(expr.args[1]), ivAddPair);
    case 'sub': return ivBin(ev(expr.args[0]), ev(expr.args[1]), ivSubPair);
    case 'mul': return ivBin(ev(expr.args[0]), ev(expr.args[1]), ivMulPair);
    case 'div': return ivBin(ev(expr.args[0]), ev(expr.args[1]), ivDivPair);
    case 'neg': return ev(expr.args[0]).map(([lo, hi]) => [-hi, -lo]);
    case 'abs': return ev(expr.args[0]).map(([lo, hi]) => (lo >= 0 ? [lo, hi] : hi <= 0 ? [-hi, -lo] : [0, Math.max(-lo, hi)]));
    case 'sin': case 'cos': case 'sign': case 'normalize': return fill(-1, 1);
    case 'fract': case 'saturate': case 'smoothstep': case 'step':
    case 'noise2D': case 'noise3D': case 'fbm': case 'fbm2D': case 'ridged': case 'ridged2D':
    case 'voronoi': case 'voronoi2D': case 'voronoi2Ext': case 'voronoi3Ext': case 'checker':
    case 'texSample': case 'texLoad': return fill(0, 1);
    case 'clamp': {
      const ix = ev(expr.args[0]), ilo = ev(expr.args[1]), ihi = ev(expr.args[2]);
      return ix.map((x, i) => [Math.max(x[0], ilo[Math.min(i, ilo.length - 1)][0]), Math.min(x[1], ihi[Math.min(i, ihi.length - 1)][1])]);
    }
    case 'min': return ivBin(ev(expr.args[0]), ev(expr.args[1]), (a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1])]);
    case 'max': return ivBin(ev(expr.args[0]), ev(expr.args[1]), (a, b) => [Math.max(a[0], b[0]), Math.max(a[1], b[1])]);
    case 'mix': return ivJoin(ev(expr.args[0]), ev(expr.args[1]));
    case 'select': return ivJoin(ev(expr.args[1]), ev(expr.args[2]));
    case 'pow': return ivBin(ev(expr.args[0]), ev(expr.args[1]), (a, b) => {
      if (a[0] > 0 && Number.isFinite(a[1]) && Number.isFinite(b[0]) && Number.isFinite(b[1])) {
        const vs = [a[0] ** b[0], a[0] ** b[1], a[1] ** b[0], a[1] ** b[1]];
        return [Math.min(...vs), Math.max(...vs)];
      }
      return [-Infinity, Infinity];
    });
    default: return ivUnbounded(w);
  }
}

function evalBlockIntervals(block, varIntervals, loopIntervals, useUniformDefaults = false) {
  for (const st of block.statements) {
    if (st.kind === 'varDecl') {
      varIntervals.set(st.varId, evalExprInterval(st.init, varIntervals, loopIntervals, new Map(), useUniformDefaults));
    } else if (st.kind === 'varAssign') {
      const prev = varIntervals.get(st.varId) ?? ivUnbounded(TYPE_WIDTH[st.type] ?? 1);
      const rhs = evalExprInterval(st.expr, varIntervals, loopIntervals, new Map(), useUniformDefaults);
      let next;
      if (st.op === '=') next = rhs;
      else next = ivBin(prev, rhs, st.op === '+=' ? ivAddPair : st.op === '-=' ? ivSubPair : st.op === '*=' ? ivMulPair : ivDivPair);
      varIntervals.set(st.varId, next);
    } else if (st.kind === 'if') {
      const cloneM = (m) => new Map(Array.from(m.entries(), ([k, v]) => [k, v.map((r) => [...r])]));
      const before = cloneM(varIntervals), branchMaps = [];
      for (const br of st.branches) { const bm = cloneM(before); evalBlockIntervals(br.body, bm, loopIntervals, useUniformDefaults); branchMaps.push(bm); }
      if (st.elseBody) { const em = cloneM(before); evalBlockIntervals(st.elseBody, em, loopIntervals, useUniformDefaults); branchMaps.push(em); }
      else branchMaps.push(before);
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
        for (let iter = 0; iter < count; iter++) { loopIntervals.set(st.indexName, [[iter, iter]]); evalBlockIntervals(st.body, varIntervals, loopIntervals, useUniformDefaults); }
      } else {
        loopIntervals.set(st.indexName, [[0, Math.max(0, count - 1)]]);
        for (let pass = 0; pass < Math.min(count, 8); pass++) evalBlockIntervals(st.body, varIntervals, loopIntervals, useUniformDefaults);
      }
      loopIntervals.delete(st.indexName);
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
    value: Infinity,
    source: 'unbounded-fallback',
    componentBounds: iv,
  };
}

// ---------------------------------------------------------------------------
// Unified Expression Emitter (WGSL & GLSL 300 es, with Primal + Forward-Mode Dual AD)
// ---------------------------------------------------------------------------

function topoSortExpr(root, skipKeys = null) {
  const visited = new Set();
  const topo = [];
  const stack = [{ node: root, idx: 0 }];
  while (stack.length > 0) {
    const top = stack[stack.length - 1];
    const n = top.node;
    if (top.idx === 0) {
      if (visited.has(n.key) || (skipKeys && skipKeys.has(n.key))) { stack.pop(); continue; }
    }
    if (n.args && top.idx < n.args.length) {
      const c = n.args[top.idx++];
      if (c && !visited.has(c.key) && !(skipKeys && skipKeys.has(c.key))) stack.push({ node: c, idx: 0 });
    } else {
      stack.pop();
      if (!visited.has(n.key) && !(skipKeys && skipKeys.has(n.key))) {
        visited.add(n.key);
        topo.push(n);
      }
    }
  }
  return topo;
}

function zeroLiteralFor(type, isWgsl) {
  const w = TYPE_WIDTH[type] ?? 1;
  const val = w === 1 ? 0 : new Array(w).fill(0);
  return isWgsl ? fmtWgslLiteral(type, val) : fmtGlslLiteral(type, val);
}

function emitPreShiftDerivExpr(expr, axis, target, ref, ctx) {
  const isWgsl = target === 'wgsl';
  const z = () => zeroLiteralFor(expr.type, isWgsl);
  const suf = axis === 'x' ? 'Dx' : 'Dy';
  switch (expr.op) {
    case 'input':
    case 'vinput':
      if ((expr.value === 'uv' || expr.value === 'uv1') && ctx.extraInputs?.has(`duv${suf}`)) return `_ex_duv${suf}`;
      if (expr.value === 'pos' && ctx.extraInputs?.has(`dpos${suf}`)) return `_ex_dpos${suf}`;
      if (expr.value === 'localPos' && ctx.extraInputs?.has(`dlocal${suf}`)) return `_ex_dlocal${suf}`;
      return z();
    case 'const':
    case 'uniform':
    case 'loopIndex':
      return z();
    case 'add': return `(${emitPreShiftDerivExpr(expr.args[0], axis, target, ref, ctx)} + ${emitPreShiftDerivExpr(expr.args[1], axis, target, ref, ctx)})`;
    case 'sub': return `(${emitPreShiftDerivExpr(expr.args[0], axis, target, ref, ctx)} - ${emitPreShiftDerivExpr(expr.args[1], axis, target, ref, ctx)})`;
    case 'neg': return `(-(${emitPreShiftDerivExpr(expr.args[0], axis, target, ref, ctx)}))`;
    case 'mul': {
      const d0 = emitPreShiftDerivExpr(expr.args[0], axis, target, ref, ctx);
      const d1 = emitPreShiftDerivExpr(expr.args[1], axis, target, ref, ctx);
      const r0 = ref(expr.args[0]), r1 = ref(expr.args[1]);
      if (r0 && r1) return `(${d0} * ${r1} + ${r0} * ${d1})`;
      return z();
    }
    case 'div': {
      const d0 = emitPreShiftDerivExpr(expr.args[0], axis, target, ref, ctx);
      const r1 = ref(expr.args[1]);
      return r1 ? `(${d0} / ${r1})` : z();
    }
    case 'fract':
    case 'mod':
    case 'repeat':
      return emitPreShiftDerivExpr(expr.args[0], axis, target, ref, ctx);
    case 'swizzle': return `(${emitPreShiftDerivExpr(expr.args[0], axis, target, ref, ctx)}).${expr.value}`;
    case 'splat': {
      const t = isWgsl ? WGSL_TYPE[expr.type] : GLSL_TYPE[expr.type];
      return `${t}(${emitPreShiftDerivExpr(expr.args[0], axis, target, ref, ctx)})`;
    }
    case 'construct': {
      const t = isWgsl ? WGSL_TYPE[expr.type] : GLSL_TYPE[expr.type];
      return `${t}(${expr.args.map((c) => emitPreShiftDerivExpr(c, axis, target, ref, ctx)).join(', ')})`;
    }
    default: return z();
  }
}

function emitExprSingleTarget(node, ref, target, ctx) {
  const isWgsl = target === 'wgsl';
  switch (node.op) {
    case 'const':
      if (node.type === 'i32') return isWgsl ? `${Math.trunc(node.value)}i` : String(Math.trunc(node.value));
      return isWgsl ? fmtWgslLiteral(node.type, node.value) : fmtGlslLiteral(node.type, node.value);
    case 'input':
      if (node.value === 'time' && ctx.timeVar) return ctx.timeVar;
      if (node.value === 'worldTan') return 'inp.tangent';
      if (ctx.extraInputs?.has(node.value)) return `_ex_${node.value}`;
      if (ctx.stage === 'vertex') {
        if (node.value === 'localPos') return 'inp.pos';
        if (node.value === 'uv1') return 'inp.uv';
        if (node.value === 'vertexScalar') return '0.0';
        if (node.value === 'sceneAO' || node.value === 'contactProximity') return '1.0';
        if (node.value === 'rainShelter') return '0.0';
        if (SURFACE_ONLY_VERTEX_INPUTS.has(node.value)) throw vtxInputErr(node.value);
      }
      return `inp.${node.value}`;
    case 'vinput':
      return `inp.${node.value}`;
    case 'uniform':
      // WGSL forbids `bool` in the uniform address space: bool uniforms are stored as u32 (see G4FieldUniforms).
      if (isWgsl && node.type === 'bool') return `(u.u_${node.value.name} != 0u)`;
      return isWgsl ? emitNodeExprWgsl(node, ref, 'struct', false) : emitNodeExprGlsl(node, ref, 'struct');
    case 'varRef':
      return node.value.varId;
    case 'loopIndex':
      return node.value.indexName;
    case 'toFloat': {
      const a0 = ref(node.args[0]);
      return isWgsl ? `f32(${a0})` : `float(${a0})`;
    }
    case 'fwidth':
    case 'dpdx':
    case 'dpdy': {
      if (ctx.stage === 'vertex') {
        return zeroLiteralFor(node.type, isWgsl);
      }
      if (ctx.pomMode) {
        if (exprDependsOnLocalState(node.args[0])) return zeroLiteralFor(node.type, isWgsl);
        if (node.op === 'dpdx') return emitPreShiftDerivExpr(node.args[0], 'x', target, ref, ctx);
        if (node.op === 'dpdy') return emitPreShiftDerivExpr(node.args[0], 'y', target, ref, ctx);
        const dx = emitPreShiftDerivExpr(node.args[0], 'x', target, ref, ctx);
        const dy = emitPreShiftDerivExpr(node.args[0], 'y', target, ref, ctx);
        return `(abs(${dx}) + abs(${dy}))`;
      }
      if ((ctx.nonUniformDepth ?? 0) > 0) {
        return zeroLiteralFor(node.type, isWgsl);
      }
      const a0 = ref(node.args[0]);
      if (isWgsl) return `${node.op}(${a0})`;
      return node.op === 'dpdx' ? `dFdx(${a0})` : node.op === 'dpdy' ? `dFdy(${a0})` : `fwidth(${a0})`;
    }
    case 'texSample': {
      const a0 = ref(node.args[0]);
      const { sampleId, texture, sampler, dimension, layerIdx, levelIdx, gradIdx, needsHoist } = node.value;
      const isArr = dimension === '2d-array';
      const lyr = isArr ? (layerIdx >= 0 && node.args[layerIdx] ? ref(node.args[layerIdx]) : '0.0') : null;
      const wgslLyr = isArr ? `, i32(round(${lyr}))` : '';
      const glslUv = isArr ? `vec3(${a0}, round(${lyr}))` : a0;
      if (gradIdx >= 0) {
        const ddx = ref(node.args[gradIdx]);
        const ddy = ref(node.args[gradIdx + 1]);
        return isWgsl
          ? `textureSampleGrad(${texture}, ${sampler}, ${a0}${wgslLyr}, ${ddx}, ${ddy})`
          : `textureGrad(${texture}, ${glslUv}, ${ddx}, ${ddy})`;
      }
      if (levelIdx >= 0) {
        const lvl = ref(node.args[levelIdx]);
        return isWgsl
          ? `textureSampleLevel(${texture}, ${sampler}, ${a0}${wgslLyr}, f32(${lvl}))`
          : `textureLod(${texture}, ${glslUv}, float(${lvl}))`;
      }
      if (ctx.stage === 'vertex') {
        return isWgsl
          ? `textureSampleLevel(${texture}, ${sampler}, ${a0}${wgslLyr}, 0.0)`
          : `textureLod(${texture}, ${glslUv}, 0.0)`;
      }
      if (ctx.pomMode) {
        const is3 = node.value.coordType === 'vec3';
        const ddx = !exprDependsOnLocalState(node.args[0])
          ? emitPreShiftDerivExpr(node.args[0], 'x', target, ref, ctx)
          : (is3 ? (ctx.extraInputs?.has('dposDx') ? '_ex_dposDx' : zeroLiteralFor('vec3', isWgsl)) : (ctx.extraInputs?.has('duvDx') ? '_ex_duvDx' : zeroLiteralFor('vec2', isWgsl)));
        const ddy = !exprDependsOnLocalState(node.args[0])
          ? emitPreShiftDerivExpr(node.args[0], 'y', target, ref, ctx)
          : (is3 ? (ctx.extraInputs?.has('dposDy') ? '_ex_dposDy' : zeroLiteralFor('vec3', isWgsl)) : (ctx.extraInputs?.has('duvDy') ? '_ex_duvDy' : zeroLiteralFor('vec2', isWgsl)));
        return isWgsl
          ? `textureSampleGrad(${texture}, ${sampler}, ${a0}${wgslLyr}, ${ddx}, ${ddy})`
          : `textureGrad(${texture}, ${glslUv}, ${ddx}, ${ddy})`;
      }
      if (needsHoist || (ctx.nonUniformDepth ?? 0) > 0) {
        const hoist = ctx.hoistedGrads.get(sampleId);
        const is3 = node.value.coordType === 'vec3';
        const ddxVar = hoist ? hoist.ddxVar : (is3 ? ctx.fallbackDdx3Var : ctx.fallbackDdxVar);
        const ddyVar = hoist ? hoist.ddyVar : (is3 ? ctx.fallbackDdy3Var : ctx.fallbackDdyVar);
        return isWgsl
          ? `textureSampleGrad(${texture}, ${sampler}, ${a0}${wgslLyr}, ${ddxVar}, ${ddyVar})`
          : `textureGrad(${texture}, ${glslUv}, ${ddxVar}, ${ddyVar})`;
      }
      return isWgsl
        ? `textureSample(${texture}, ${sampler}, ${a0}${wgslLyr})`
        : `texture(${texture}, ${glslUv})`;
    }
    case 'texLoad': {
      const a0 = ref(node.args[0]);
      const { texture, dimension, layerIdx, levelIdx } = node.value;
      const lvl = levelIdx >= 0 && node.args[levelIdx] ? ref(node.args[levelIdx]) : '0.0';
      if (dimension === '2d-array') {
        const lyr = layerIdx >= 0 && node.args[layerIdx] ? ref(node.args[layerIdx]) : '0.0';
        return isWgsl
          ? `textureLoad(${texture}, vec2<i32>(${a0}), i32(${lyr}), i32(${lvl}))`
          : `texelFetch(${texture}, ivec3(ivec2(${a0}), int(${lyr})), int(${lvl}))`;
      }
      if (dimension === '3d') {
        return isWgsl
          ? `textureLoad(${texture}, vec3<i32>(${a0}), i32(${lvl}))`
          : `texelFetch(${texture}, ivec3(${a0}), int(${lvl}))`;
      }
      return isWgsl
        ? `textureLoad(${texture}, vec2<i32>(${a0}), i32(${lvl}))`
        : `texelFetch(${texture}, ivec2(${a0}), int(${lvl}))`;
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
function emitExprWithAd(expr, target, indent, lines, ctx, wantAd, sharedVName = null) {
  const isWgsl = target === 'wgsl';
  const v3T = isWgsl ? 'vec3<f32>' : 'vec3';
  const v3Zero = `${v3T}(0.0)`;
  const decl = (name, typeStr, rhs) => (isWgsl ? `${indent}let ${name} : ${typeStr} = ${rhs};` : `${indent}${typeStr} ${name} = ${rhs};`);
  const sel = (fVal, tVal, cond) => (isWgsl ? `select(${fVal}, ${tVal}, ${cond})` : `((${cond}) ? (${tVal}) : (${fVal}))`);
  const useBl = Boolean(ctx.bandLimit && !wantAd);
  const trackLv = Boolean(useBl && ctx.trackLostVar);

  const vName = (!wantAd && sharedVName) ? sharedVName : new Map();
  const fwName = useBl ? (ctx.sharedFwName ?? new Map()) : null;
  const lvName = trackLv ? (ctx.sharedLvName ?? new Map()) : null;
  if (!wantAd && !sharedVName && ctx.preBound && ctx.preBound.size > 0) {
    for (const [k, v] of ctx.preBound) vName.set(k, v);
  }
  const topo = topoSortExpr(expr, wantAd ? null : vName);
  const dComps = new Map();
  const depPos = new Set();

  for (const n of topo) {
    if (n.op === 'input' && n.value === 'pos') depPos.add(n.key);
    else if (n.op === 'varRef') depPos.add(n.key); // mutable Var may carry pos derivative!
    else if (n.args && n.args.some((c) => depPos.has(c.key))) depPos.add(n.key);
  }

  const refV = (c) => vName.get(c.key);
  const hasFw = (c) => Boolean(useBl && fwName.has(c.key));
  const fwRef = (c) => fwName.get(c.key);
  const hasLv = (c) => Boolean(trackLv && lvName.has(c.key));
  const lvRef = (c) => lvName.get(c.key);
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
      if (useBl && node.op === 'input') {
        if (node.value === 'pos' && ctx.extraInputs?.has('dpPos')) fwName.set(node.key, '_ex_dpPos');
        else if (node.value === 'uv' && ctx.extraInputs?.has('dpUv')) fwName.set(node.key, '_ex_dpUv');
        else if (node.value === 'localPos' && ctx.extraInputs?.has('dpLocalPos')) fwName.set(node.key, '_ex_dpLocalPos');
      }
      if (hasD && node.op === 'input' && node.value === 'pos') {
        dComps.set(node.key, [`${v3T}(1.0, 0.0, 0.0)`, `${v3T}(0.0, 1.0, 0.0)`, `${v3T}(0.0, 0.0, 1.0)`]);
      }
      continue;
    }
    if (node.op === 'varRef') {
      vName.set(node.key, node.value.varId);
      if (useBl && node.type !== 'bool' && node.type !== 'i32') {
        fwName.set(node.key, `fw_${node.value.varId}`);
        if (trackLv) lvName.set(node.key, `lv_${node.value.varId}`);
      }
      if (hasD) {
        dComps.set(node.key, Array.from({ length: w }, (_, k) => `d_${node.value.varId}_${k}`));
      }
      continue;
    }

    // Fused AD noise / fractal primitives (WGSL & GLSL)
    if (hasD && /^(noise|fbm|ridged)/.test(node.op)) {
      const a0 = node.args[0], va0 = vName.get(a0.key), is2 = node.op.endsWith('2D');
      const baseOp = node.op.replace(/2D|3D/, '') + (is2 ? '2d' : node.op === 'noise3D' ? '3d' : '');
      const call = node.op.startsWith('noise')
        ? `g4_${baseOp}_d(${va0})`
        : `g4_${baseOp}_d_${node.value.octaves}(${va0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
      lines.push(decl(`_an${id}`, isWgsl ? (is2 ? 'vec3<f32>' : 'vec4<f32>') : (is2 ? 'vec3' : 'vec4'), call));
      lines.push(decl(vn, isWgsl ? 'f32' : 'float', `_an${id}.x`));
      lines.push(decl(dn, v3T, derDotVec(is2 ? [derComp(a0, 0), derComp(a0, 1)] : [derComp(a0, 0), derComp(a0, 1), derComp(a0, 2)], `_an${id}`, is2 ? ['y', 'z'] : ['y', 'z', 'w'])));
      vName.set(node.key, vn);
      dComps.set(node.key, [dn]);
      continue;
    }

    // Standard (or band-limited) primal evaluation
    const isBlCall = useBl && BL_OPS.has(node.op) && node.args[0] && hasFw(node.args[0]);
    const primalCode = isBlCall
      ? emitBandLimitCall(node, refV(node.args[0]), fwRef(node.args[0]), emitScalarFw(fwRef(node.args[0]), node.args[0].type, target), false)
      : emitExprSingleTarget(node, refV, target, ctx);
    lines.push(decl(vn, typeStr, primalCode));
    vName.set(node.key, vn);
    if (useBl && node.type !== 'bool' && node.type !== 'i32') {
      const zeroDeriv = node.op === 'floor' || node.op === 'ceil' || node.op === 'round' || node.op === 'sign' || node.op === 'step';
      const anyChildFw = !zeroDeriv && (
        node.op === 'select'
          ? (hasFw(node.args[1]) || hasFw(node.args[2]))
          : (node.op === 'repeat' || node.op === 'mod' || node.op === 'fract' || node.op === 'clamp' || node.op === 'saturate')
            ? hasFw(node.args[0])
            : node.args.some(hasFw)
      );
      if (anyChildFw) {
        const fwCode = emitFwExpr(node, target, fwRef, refV, hasFw, '_ex_');
        lines.push(decl(`_fw${id}`, typeStr, fwCode));
        fwName.set(node.key, `_fw${id}`);
      }
      if (trackLv) {
        const anyChildLv = isBlCall || (!zeroDeriv && (
          node.op === 'select'
            ? (hasLv(node.args[1]) || hasLv(node.args[2]))
            : node.op === 'smoothstep'
              ? hasLv(node.args[2])
              : (node.op === 'clamp' || node.op === 'saturate' || node.op === 'pow')
                ? hasLv(node.args[0])
                : node.args.some(hasLv)
        ));
        if (anyChildLv) {
          const lvCode = emitLostVarExpr(node, target, lvRef, refV, hasLv, (c) => emitScalarFw(fwRef(c), c.type, target), '_bl_dpRef');
          lines.push(decl(`_lv${id}`, isWgsl ? 'f32' : 'float', lvCode));
          lvName.set(node.key, `_lv${id}`);
        }
      }
    }
    if (!hasD) continue;

    let derExprs;
    const [a, b, c] = node.args, mapW = (fn) => Array.from({ length: w }, (_, k) => fn(k)), aw = a ? (TYPE_WIDTH[a.type] ?? 1) : 1;
    const va = (k) => valComp(a, k), vb = (k) => valComp(b, k), vc = (k) => valComp(c, k);
    const da = (k) => derComp(a, k), db = (k) => derComp(b, k), dc = (k) => derComp(c, k);
    switch (node.op) {
      case 'splat': derExprs = new Array(w).fill(da(0)); break;
      case 'construct':
        derExprs = node.args.flatMap((arg) => Array.from({ length: TYPE_WIDTH[arg.type] ?? 1 }, (_, k) => derComp(arg, k)));
        break;
      case 'swizzle': derExprs = Array.from(node.value, (ch) => da(SWIZ_IDX[ch])); break;
      case 'add': derExprs = mapW((k) => `(${da(k)} + ${db(k)})`); break;
      case 'sub': derExprs = mapW((k) => `(${da(k)} - ${db(k)})`); break;
      case 'neg': derExprs = mapW((k) => `(-${da(k)})`); break;
      case 'mul':
      case 'div': {
        const ha = depPos.has(a.key), hb = depPos.has(b.key), bw = TYPE_WIDTH[b.type] ?? 1, isDiv = node.op === 'div';
        derExprs = mapW((k) => {
          const ka = Math.min(k, aw - 1), kb = Math.min(k, bw - 1);
          const x = va(ka), y = vb(kb), dx = da(ka), dy = db(kb);
          if (!isDiv) return ha && hb ? `(${dx} * ${y} + ${dy} * ${x})` : ha ? `(${dx} * ${y})` : `(${dy} * ${x})`;
          const ok = `abs(${y}) > 1e-12`, sy = sel('1.0', y, ok);
          return sel(v3Zero, ha && !hb ? `${dx} / ${sy}` : !ha && hb ? `(${dy} * (-${x})) / (${sy} * ${sy})` : `(${dx} * ${y} - ${dy} * ${x}) / (${sy} * ${sy})`, ok);
        });
        break;
      }
      case 'pow': {
        const ha = depPos.has(a.key), hb = depPos.has(b.key);
        derExprs = mapW((k) => {
          const x = va(k), y = vb(k), vr = valComp(node, k);
          const tA = ha ? sel(v3Zero, `(${y} * g4_pow_f32(${x}, ${y} - 1.0)) * ${da(k)}`, `(${y} != 0.0) && (abs(${x}) > 1e-12 || ${y} >= 1.0)`) : '';
          const tB = hb ? sel(v3Zero, `(${vr} * log(max(abs(${x}), 1e-12))) * ${db(k)}`, `${x} > 1e-12`) : '';
          return tA && tB ? `(${tA} + ${tB})` : tA || tB || v3Zero;
        });
        break;
      }
      case 'sqrt': derExprs = mapW((k) => sel(v3Zero, `${da(k)} * (0.5 / max(${valComp(node, k)}, 1e-8))`, `${va(k)} > 1e-12`)); break;
      case 'abs': derExprs = mapW((k) => `(${da(k)} * sign(${va(k)}))`); break;
      case 'sin': derExprs = mapW((k) => `(${da(k)} * cos(${va(k)}))`); break;
      case 'cos': derExprs = mapW((k) => `(${da(k)} * (-sin(${va(k)})))`); break;
      case 'tan': derExprs = mapW((k) => `(${da(k)} / max(cos(${va(k)}) * cos(${va(k)}), 1e-8))`); break;
      case 'exp': derExprs = mapW((k) => `(${da(k)} * ${valComp(node, k)})`); break;
      case 'log': derExprs = mapW((k) => sel(v3Zero, `${da(k)} / max(${va(k)}, 1e-12)`, `${va(k)} > 1e-12`)); break;
      case 'min': derExprs = mapW((k) => sel(db(k), da(k), `${va(k)} <= ${vb(k)}`)); break;
      case 'max': derExprs = mapW((k) => sel(db(k), da(k), `${va(k)} >= ${vb(k)}`)); break;
      case 'clamp': derExprs = mapW((k) => sel(sel(da(k), dc(k), `${va(k)} > ${vc(k)}`), db(k), `${va(k)} < ${vb(k)}`)); break;
      case 'saturate': derExprs = mapW((k) => sel(v3Zero, da(k), `${va(k)} > 0.0 && ${va(k)} < 1.0`)); break;
      case 'mix': {
        const tw = TYPE_WIDTH[c.type] ?? 1;
        derExprs = mapW((k) => { const tk = Math.min(k, tw - 1), vt = vc(tk); return `(${da(k)} * (1.0 - ${vt}) + ${db(k)} * ${vt} + ${dc(tk)} * (${vb(k)} - ${va(k)}))`; });
        break;
      }
      case 'smoothstep': derExprs = mapW((k) => `g4_dsmoothstep(${va(k)}, ${da(k)}, ${vb(k)}, ${db(k)}, ${vc(k)}, ${dc(k)})`); break;
      case 'select': {
        const condExpr = a.type === 'bool' ? refV(a) : `(${refV(a)} > 0.0)`;
        derExprs = mapW((k) => sel(dc(k), db(k), condExpr));
        break;
      }
      case 'dot': {
        const tA = aw === 1 ? `(${da(0)} * ${refV(b)})` : derDotVec(Array.from({ length: aw }, (_, k) => da(k)), refV(b));
        const tB = aw === 1 ? `(${db(0)} * ${refV(a)})` : derDotVec(Array.from({ length: aw }, (_, k) => db(k)), refV(a));
        derExprs = [`(${tA} + ${tB})`];
        break;
      }
      case 'cross': {
        const x = [0, 1, 2].map(va), y = [0, 1, 2].map(vb), dx = [0, 1, 2].map(da), dy = [0, 1, 2].map(db);
        derExprs = [[1, 2], [2, 0], [0, 1]].map(([i0, i1]) => `(${dx[i0]} * ${y[i1]} + ${dy[i1]} * ${x[i0]} - ${dx[i1]} * ${y[i0]} - ${dy[i0]} * ${x[i1]})`);
        break;
      }
      case 'length':
        derExprs = aw === 1 ? [`(${da(0)} * sign(${refV(a)}))`] : [sel(v3Zero, `${derDotVec(Array.from({ length: aw }, (_, k) => da(k)), refV(a))} / max(${vn}, 1e-8)`, `${vn} > 1e-8`)];
        break;
      case 'distance': {
        const diffVar = `_df${id}`;
        lines.push(decl(diffVar, isWgsl ? WGSL_TYPE[a.type] : GLSL_TYPE[a.type], `(${refV(a)} - ${refV(b)})`));
        const ddf = Array.from({ length: aw }, (_, k) => `(${da(k)} - ${db(k)})`);
        derExprs = aw === 1 ? [`(${ddf[0]} * sign(${diffVar}))`] : [sel(v3Zero, `${derDotVec(ddf, diffVar)} / max(${vn}, 1e-8)`, `${vn} > 1e-8`)];
        break;
      }
      case 'normalize': {
        const lenVar = `_nl${id}`;
        lines.push(decl(lenVar, isWgsl ? 'f32' : 'float', `length(${refV(a)})`));
        const proj = derDotVec(Array.from({ length: aw }, (_, k) => da(k)), vn);
        derExprs = Array.from({ length: aw }, (_, k) => sel(v3Zero, `(${da(k)} - ${proj} * ${valComp(node, k)}) / max(${lenVar}, 1e-8)`, `${lenVar} > 1e-8`));
        break;
      }
      case 'repeat': derExprs = mapW(da); break;
      case 'sdfSphere': {
        // d(|p| - r) = (dp . p) / |p| - dr
        const lenVar = `_sl${id}`;
        lines.push(decl(lenVar, isWgsl ? 'f32' : 'float', `length(${refV(a)})`));
        derExprs = [`(${sel(v3Zero, `${derDotVec([da(0), da(1), da(2)], refV(a))} / max(${lenVar}, 1e-8)`, `${lenVar} > 1e-8`)} - ${db(0)})`];
        break;
      }
      case 'sdfBox': {
        // q = |p| - b; outside: (dq . max(q,0)) / |max(q,0)|; inside: dq of the dominant face axis.
        const q = `_bq${id}`, m = `_bm${id}`, l = `_bl${id}`;
        lines.push(decl(q, v3T, `abs(${refV(a)}) - ${refV(b)}`));
        lines.push(decl(m, v3T, `max(${q}, ${v3Zero})`));
        lines.push(decl(l, isWgsl ? 'f32' : 'float', `length(${m})`));
        const dq = [0, 1, 2].map((k) => `_bd${id}_${k}`);
        for (let k = 0; k < 3; k++) lines.push(decl(dq[k], v3T, `(${da(k)} * sign(${va(k)}) - ${db(k)})`));
        const inner = sel(sel(dq[2], dq[1], `${q}.y >= ${q}.z`), dq[0], `${q}.x >= ${q}.y && ${q}.x >= ${q}.z`);
        derExprs = [sel(inner, `${derDotVec(dq, m)} / max(${l}, 1e-8)`, `${l} > 1e-8`)];
        break;
      }
      default: derExprs = new Array(w).fill(v3Zero); break;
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
    hasFw: Boolean(useBl && fwName.has(expr.key)),
    fwRef: useBl ? (fwName.get(expr.key) ?? zeroLiteralFor(expr.type, isWgsl)) : null,
    hasLv: Boolean(trackLv && lvName.has(expr.key)),
    lvRef: trackLv ? (lvName.get(expr.key) ?? '0.0') : null,
  };
}

function emitBlockTarget(block, target, indent, lines, ctx, wantAd) {
  const isWgsl = target === 'wgsl', v3T = isWgsl ? 'vec3<f32>' : 'vec3', fT = isWgsl ? 'f32' : 'float';
  const vDecl = (n, t, rhs) => lines.push(isWgsl ? `${indent}var ${n} : ${t} = ${rhs};` : `${indent}${t} ${n} = ${rhs};`);
  const useBl = Boolean(ctx.bandLimit && !wantAd);
  const trackLv = Boolean(useBl && ctx.trackLostVar);
  const sqExpr = (v, ty) => (ty === 'f32' ? `(${v} * ${v})` : `(dot(${v}, ${v}) * ${fmtFloat(1 / (TYPE_WIDTH[ty] || 1))})`);

  for (const st of block.statements) {
    if (st.kind === 'varDecl') {
      const res = emitExprWithAd(st.init, target, indent, lines, ctx, wantAd);
      const tStr = isWgsl ? WGSL_TYPE[st.type] : GLSL_TYPE[st.type];
      vDecl(st.varId, tStr, res.valRef);
      if (useBl && st.type !== 'bool' && st.type !== 'i32') {
        vDecl(`fw_${st.varId}`, tStr, res.fwRef);
        if (trackLv) vDecl(`lv_${st.varId}`, fT, res.lvRef);
      }
      if (wantAd) for (let k = 0; k < (TYPE_WIDTH[st.type] ?? 1); k++) vDecl(`d_${st.varId}_${k}`, v3T, res.derComps[k]);
    } else if (st.kind === 'varAssign') {
      const res = emitExprWithAd(st.expr, target, indent, lines, ctx, wantAd);
      const w = TYPE_WIDTH[st.type] ?? 1, rhsW = TYPE_WIDTH[st.expr.type] ?? 1;
      const sel = (fV, tV, cond) => (isWgsl ? `select(${fV}, ${tV}, ${cond})` : `((${cond}) ? (${tV}) : (${fV}))`);
      if (useBl && st.type !== 'bool' && st.type !== 'i32') {
        const fwV = `fw_${st.varId}`, rFw = res.fwRef, rVal = res.valRef;
        const splatFw = (st.type !== 'f32' && st.expr.type === 'f32') ? `${isWgsl ? WGSL_TYPE[st.type] : GLSL_TYPE[st.type]}(${rFw})` : rFw;
        if (st.op === '=') {
          lines.push(`${indent}${fwV} = ${splatFw};`);
        } else if (st.op === '+=' || st.op === '-=') {
          if (res.hasFw) lines.push(`${indent}${fwV} = ${fwV} + ${splatFw};`);
        } else if (st.op === '*=') {
          lines.push(res.hasFw
            ? `${indent}${fwV} = ${fwV} * abs(${rVal}) + abs(${st.varId}) * ${rFw};`
            : `${indent}${fwV} = ${fwV} * abs(${rVal});`);
        } else {
          const e1 = st.expr.type === 'f32' ? '1e-6' : `${isWgsl ? WGSL_TYPE[st.expr.type] : GLSL_TYPE[st.expr.type]}(1e-6)`;
          const e2 = st.expr.type === 'f32' ? '1e-12' : `${isWgsl ? WGSL_TYPE[st.expr.type] : GLSL_TYPE[st.expr.type]}(1e-12)`;
          lines.push(res.hasFw
            ? `${indent}${fwV} = (${fwV} / max(abs(${rVal}), ${e1})) + ((abs(${st.varId}) * ${rFw}) / max(${rVal} * ${rVal}, ${e2}));`
            : `${indent}${fwV} = ${fwV} / max(abs(${rVal}), ${e1});`);
        }
        if (trackLv) {
          const lvV = `lv_${st.varId}`, rLv = res.lvRef;
          if (st.op === '=') lines.push(`${indent}${lvV} = ${rLv};`);
          else if (st.op === '+=' || st.op === '-=') { if (res.hasLv) lines.push(`${indent}${lvV} = ${lvV} + ${rLv};`); }
          else if (st.op === '*=') {
            lines.push(res.hasLv
              ? `${indent}${lvV} = ${lvV} * ${sqExpr(rVal, st.expr.type)} + ${sqExpr(st.varId, st.type)} * ${rLv};`
              : `${indent}${lvV} = ${lvV} * ${sqExpr(rVal, st.expr.type)};`);
          } else {
            const b2 = `max(${sqExpr(rVal, st.expr.type)}, 1e-12)`;
            lines.push(res.hasLv
              ? `${indent}${lvV} = (${lvV} / ${b2}) + (${rLv} * ${sqExpr(st.varId, st.type)}) / (${b2} * ${b2});`
              : `${indent}${lvV} = ${lvV} / ${b2};`);
          }
        }
      }
      if (wantAd) {
        for (let k = 0; k < w; k++) {
          const rk = Math.min(k, rhsW - 1), vc = w === 1 ? st.varId : `${st.varId}.${COMP[k]}`, rc = rhsW === 1 ? res.valRef : `${res.valRef}.${COMP[rk]}`;
          const dc = `d_${st.varId}_${k}`, rd = res.derComps[rk];
          const rhs = st.op === '=' ? rd : (st.op === '+=' || st.op === '-=') ? `${dc} ${st.op[0]} ${rd}`
            : st.op === '*=' ? `${dc} * ${rc} + ${rd} * ${vc}`
            : sel(`${v3T}(0.0)`, `(${dc} * ${rc} - ${rd} * ${vc}) / (${sel('1.0', rc, `abs(${rc}) > 1e-12`)} * ${sel('1.0', rc, `abs(${rc}) > 1e-12`)})`, `abs(${rc}) > 1e-12`);
          lines.push(`${indent}${dc} = ${rhs};`);
        }
      }
      lines.push(st.op === '=' ? `${indent}${st.varId} = ${res.valRef};` : `${indent}${st.varId} = ${st.varId} ${st.op[0]} ${res.valRef};`);
    } else if (st.kind === 'if') {
      const emitBranch = (bi, curIndent) => {
        const br = st.branches[bi];
        const condRef = emitExprWithAd(br.cond, target, curIndent, lines, ctx, false).valRef;
        lines.push(`${curIndent}if (${condRef}) {`);
        ctx.nonUniformDepth = (ctx.nonUniformDepth ?? 0) + 1;
        emitBlockTarget(br.body, target, curIndent + '  ', lines, ctx, wantAd);
        ctx.nonUniformDepth--;
        lines.push(`${curIndent}}`);
        if (bi + 1 < st.branches.length || st.elseBody) {
          lines.push(`${curIndent}else {`);
          ctx.nonUniformDepth = (ctx.nonUniformDepth ?? 0) + 1;
          if (bi + 1 < st.branches.length) {
            emitBranch(bi + 1, curIndent + '  ');
          } else {
            emitBlockTarget(st.elseBody, target, curIndent + '  ', lines, ctx, wantAd);
          }
          ctx.nonUniformDepth--;
          lines.push(`${curIndent}}`);
        }
      };
      emitBranch(0, indent);
    } else if (st.kind === 'loop') {
      const idx = st.indexName;
      if (st.isConstCount) {
        lines.push(isWgsl ? `${indent}for (var ${idx} : i32 = 0; ${idx} < ${st.constCount}; ${idx} = ${idx} + 1) {` : `${indent}for (int ${idx} = 0; ${idx} < ${st.constCount}; ${idx}++) {`);
        ctx.nonUniformDepth = (ctx.nonUniformDepth ?? 0) + 1;
        emitBlockTarget(st.body, target, indent + '  ', lines, ctx, wantAd);
        ctx.nonUniformDepth--;
        lines.push(`${indent}}`);
      } else {
        const cntV = emitExprWithAd(st.countExpr, target, indent, lines, ctx, false).valRef, limVar = `_lim_${idx}`;
        if (isWgsl) {
          lines.push(`${indent}let ${limVar} : i32 = clamp(i32(round(${cntV})), 0, ${st.maxIterations});`);
          lines.push(`${indent}for (var ${idx} : i32 = 0; ${idx} < ${limVar}; ${idx} = ${idx} + 1) {`);
        } else {
          lines.push(`${indent}int ${limVar} = clamp(int(roundEven(${cntV})), 0, ${st.maxIterations});`);
          lines.push(`${indent}for (int ${idx} = 0; ${idx} < ${st.maxIterations}; ${idx}++) {`, `${indent}  if (${idx} >= ${limVar}) { break; }`);
        }
        ctx.nonUniformDepth = (ctx.nonUniformDepth ?? 0) + 1;
        emitBlockTarget(st.body, target, indent + '  ', lines, ctx, wantAd);
        ctx.nonUniformDepth--;
        lines.push(`${indent}}`);
      }
    } else if (st.kind === 'break' || st.kind === 'continue') {
      lines.push(`${indent}${st.kind};`);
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

function cloneDual(r) {
  return {
    v: Array.isArray(r.v) ? [...r.v] : r.v,
    g: r.g.map((row) => [...row]),
    fw: Array.isArray(r.fw) ? [...r.fw] : r.fw,
    lv: r.lv ?? 0,
  };
}

function evalExprCpuDual(expr, env, wantAd, memo = new Map()) {
  const key = expr.key;
  const hit = memo.get(key);
  if (hit && (!wantAd || hit.hasAd)) return hit;
  const res = evalExprCpuDualUncached(expr, env, wantAd, memo);
  res.hasAd = Boolean(wantAd);
  memo.set(key, res);
  return res;
}

function evalExprCpuDualUncached(expr, env, wantAd, memo) {
  const rt = FIELD_JS_RUNTIME;
  const w = TYPE_WIDTH[expr.type] ?? 1;
  const isScalar = w === 1;
  const useBl = Boolean(env.bandLimit && !wantAd);
  const zFw = useBl ? zeroFwCpu(expr.type) : undefined;

  switch (expr.op) {
    case 'const':
      return { v: Array.isArray(expr.value) ? [...expr.value] : expr.value, g: makeZeroGrad(w), fw: zFw, lv: 0 };
    case 'input':
    case 'vinput': {
      const name = expr.value;
      const v = name === 'time' ? env.evalTime : env.inputs[name];
      const fw = useBl
        ? (name === 'pos' ? [...env.dpPos] : name === 'uv' ? [...env.dpUv] : name === 'localPos' ? [...env.dpLocalPos] : zFw)
        : undefined;
      if (wantAd && name === 'pos') {
        return { v: [...v], g: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], fw, lv: 0 };
      }
      return { v: Array.isArray(v) ? [...v] : v, g: makeZeroGrad(w), fw, lv: 0 };
    }
    case 'uniform': {
      const uName = expr.value.name;
      let v;
      if (env.uniforms && env.uniforms[uName] !== undefined) v = env.uniforms[uName];
      else v = expr.value.defaultValue;
      return { v: Array.isArray(v) ? [...v] : v, g: makeZeroGrad(w), fw: zFw, lv: 0 };
    }
    case 'varRef': {
      const rec = env.vars.get(expr.value.varId);
      return cloneDual(rec);
    }
    case 'loopIndex':
      return { v: env.loops.get(expr.value.indexName) ?? 0, g: [[0, 0, 0]], fw: 0, lv: 0 };
    case 'toFloat': {
      const a = evalExprCpuDual(expr.args[0], env, false, memo);
      return { v: typeof a.v === 'boolean' ? (a.v ? 1 : 0) : Number(a.v), g: [[0, 0, 0]], fw: 0, lv: 0 };
    }
    case 'texSample': {
      const uvR = evalExprCpuDual(expr.args[0], env, false, memo);
      const { dimension, coordType, texture, layerIdx, levelIdx, gradIdx } = expr.value;
      const isArr = dimension === '2d-array';
      const lyrR = isArr && layerIdx >= 0 && expr.args[layerIdx]
        ? Math.round(evalExprCpuDual(expr.args[layerIdx], env, false, memo).v)
        : null;
      let lod;
      if (levelIdx >= 0 && expr.args[levelIdx]) {
        lod = evalExprCpuDual(expr.args[levelIdx], env, false, memo).v;
      } else if (gradIdx >= 0 && expr.args[gradIdx] && expr.args[gradIdx + 1]) {
        const ddx = evalExprCpuDual(expr.args[gradIdx], env, false, memo).v;
        const ddy = evalExprCpuDual(expr.args[gradIdx + 1], env, false, memo).v;
        let dx2 = 0, dy2 = 0;
        if (Array.isArray(ddx)) { for (let k = 0; k < ddx.length; k++) dx2 += ddx[k] * ddx[k]; } else dx2 = ddx * ddx;
        if (Array.isArray(ddy)) { for (let k = 0; k < ddy.length; k++) dy2 += ddy[k] * ddy[k]; } else dy2 = ddy * ddy;
        lod = 0.5 * Math.log2(Math.max(1e-12, dx2, dy2));
      }
      const hasExplicitLod = lod !== undefined;
      const v = typeof env.sampleTexture === 'function'
        ? (coordType === 'vec3'
          ? (hasExplicitLod ? env.sampleTexture(texture, uvR.v[0], uvR.v[1], uvR.v[2], lod) : env.sampleTexture(texture, uvR.v[0], uvR.v[1], uvR.v[2]))
          : isArr
            ? (hasExplicitLod ? env.sampleTexture(texture, uvR.v[0], uvR.v[1], lyrR ?? 0, lod) : env.sampleTexture(texture, uvR.v[0], uvR.v[1], lyrR ?? 0))
            : (hasExplicitLod ? env.sampleTexture(texture, uvR.v[0], uvR.v[1], 0, lod) : env.sampleTexture(texture, uvR.v[0], uvR.v[1])))
        : [0.5, 0.5, 0.5, 1.0];
      return { v: [v[0] ?? 0, v[1] ?? 0, v[2] ?? 0, v[3] ?? 1], g: makeZeroGrad(4) };
    }
    case 'texLoad': {
      const cR = evalExprCpuDual(expr.args[0], env, false, memo).v;
      const { dimension, texture, layerIdx, levelIdx } = expr.value;
      const ix = Math.trunc(cR[0] ?? 0);
      const iy = Math.trunc(cR[1] ?? 0);
      const zOrLayer = dimension === '3d'
        ? Math.trunc(cR[2] ?? 0)
        : (dimension === '2d-array' && layerIdx >= 0 && expr.args[layerIdx]
          ? Math.trunc(evalExprCpuDual(expr.args[layerIdx], env, false, memo).v)
          : 0);
      const lvl = levelIdx >= 0 && expr.args[levelIdx]
        ? Math.trunc(evalExprCpuDual(expr.args[levelIdx], env, false, memo).v)
        : 0;
      const v = typeof env.loadTexture === 'function'
        ? env.loadTexture(texture, ix, iy, zOrLayer, lvl)
        : typeof env.sampleTexture === 'function'
          ? env.sampleTexture(texture, ix, iy, zOrLayer, lvl)
          : [0.5, 0.5, 0.5, 1.0];
      return { v: [v[0] ?? 0, v[1] ?? 0, v[2] ?? 0, v[3] ?? 1], g: makeZeroGrad(4) };
    }
    case 'fwidth':
    case 'dpdx':
    case 'dpdy':
      return { v: rt.derivFootprint(w, env.derivativeFootprint), g: makeZeroGrad(w) };
    case 'splat': {
      const a = evalExprCpuDual(expr.args[0], env, wantAd, memo);
      return {
        v: Array.from({ length: w }, () => a.v),
        g: Array.from({ length: w }, () => [...a.g[0]]),
        fw: useBl ? Array.from({ length: w }, () => a.fw ?? 0) : undefined,
        lv: a.lv ?? 0,
      };
    }
    case 'construct': {
      const v = [];
      const g = [];
      const fw = useBl ? [] : undefined;
      let lvS = 0, lvC = 0;
      for (const arg of expr.args) {
        const r = evalExprCpuDual(arg, env, wantAd, memo);
        if (arg.type === 'f32') { v.push(r.v); g.push(r.g[0]); if (useBl) fw.push(r.fw ?? 0); }
        else { v.push(...r.v); g.push(...r.g); if (useBl) fw.push(...(r.fw ?? zeroFwCpu(arg.type))); }
        if (r.lv > 0) { lvS += r.lv; lvC++; }
      }
      return { v, g, fw, lv: lvC ? lvS / lvC : 0 };
    }
    case 'swizzle': {
      const r = evalExprCpuDual(expr.args[0], env, wantAd, memo);
      const mask = expr.value;
      const srcFw = useBl ? (r.fw ?? zeroFwCpu(expr.args[0].type)) : null;
      if (mask.length === 1) {
        const idx = SWIZ_IDX[mask[0]];
        return { v: r.v[idx], g: [[...r.g[idx]]], fw: useBl ? srcFw[idx] : undefined, lv: r.lv ?? 0 };
      }
      return {
        v: Array.from(mask).map((ch) => r.v[SWIZ_IDX[ch]]),
        g: Array.from(mask).map((ch) => [...r.g[SWIZ_IDX[ch]]]),
        fw: useBl ? Array.from(mask).map((ch) => srcFw[SWIZ_IDX[ch]]) : undefined,
        lv: r.lv ?? 0,
      };
    }
    default: break;
  }

  const args = expr.args.map((a) => evalExprCpuDual(a, env, wantAd, memo));
  const withBl = (res) => {
    if (!useBl) return res;
    const fwArgs = args.map((a, idx) => (a.fw !== undefined ? a.fw : zeroFwCpu(expr.args[idx].type)));
    const valArgs = args.map((a) => a.v);
    const lvArgs = args.map((a) => a.lv ?? 0);
    const fwS0 = args[0] ? maxCompCpu(fwArgs[0]) : 0;
    res.fw = evalNodeFwCpu(expr, fwArgs, valArgs, res.v);
    res.lv = evalNodeLvCpu(expr, lvArgs, valArgs, fwS0, env.dpRef);
    return res;
  };
  const [a0, a1, a2] = args;
  const vAt = (arg, k) => (Array.isArray(arg.v) ? arg.v[Math.min(k, arg.v.length - 1)] : arg.v);
  const gAt = (arg, k) => arg.g[Math.min(k, arg.g.length - 1)];
  const v0 = (k) => vAt(a0, k), v1 = (k) => vAt(a1, k), v2 = (k) => vAt(a2, k);
  const g0 = (k) => gAt(a0, k), g1 = (k) => gAt(a1, k), g2 = (k) => gAt(a2, k);
  const zFn = () => [0, 0, 0];
  const mapComp = (fnVal, fnGrad) => {
    if (isScalar) { const v = fnVal(0); return withBl({ v, g: [wantAd ? fnGrad(0, v) : [0, 0, 0]] }); }
    const v = new Array(w), g = new Array(w);
    for (let k = 0; k < w; k++) { v[k] = fnVal(k); g[k] = wantAd ? fnGrad(k, v[k]) : [0, 0, 0]; }
    return withBl({ v, g });
  };

  const mapU = (fV, fD) => mapComp((k) => fV(v0(k)), (k, vr) => scaleG(g0(k), fD(v0(k), vr)));
  switch (expr.op) {
    case 'add': return mapComp((k) => v0(k) + v1(k), (k) => addG(g0(k), g1(k)));
    case 'sub': return mapComp((k) => v0(k) - v1(k), (k) => subG(g0(k), g1(k)));
    case 'neg': return mapU((x) => -x, () => -1);
    case 'mul': return mapComp((k) => v0(k) * v1(k), (k) => addG(scaleG(g0(k), v1(k)), scaleG(g1(k), v0(k))));
    case 'div': return mapComp((k) => v0(k) / v1(k), (k) => { const a = v0(k), b = v1(k); return Math.abs(b) > 1e-12 ? scaleG(subG(scaleG(g0(k), b), scaleG(g1(k), a)), 1 / (b * b)) : [0, 0, 0]; });
    case 'mod': return mapComp((k) => rt.mod(v0(k), v1(k)), g0);
    case 'pow': return mapComp((k) => rt.pow(v0(k), v1(k)), (k, vr) => {
      const a = v0(k), b = v1(k);
      let res = [0, 0, 0];
      if (b !== 0 && (Math.abs(a) > 1e-12 || b >= 1)) res = addG(res, scaleG(g0(k), b * rt.pow(a, b - 1)));
      if (a > 1e-12) res = addG(res, scaleG(g1(k), vr * Math.log(Math.max(Math.abs(a), 1e-12))));
      return res;
    });
    case 'sqrt': return mapU(Math.sqrt, (x, vr) => (x > 1e-12 ? 0.5 / Math.max(vr, 1e-8) : 0));
    case 'abs': return mapU(Math.abs, Math.sign);
    case 'sin': return mapU(Math.sin, Math.cos);
    case 'cos': return mapU(Math.cos, (x) => -Math.sin(x));
    case 'tan': return mapU(Math.tan, (x) => { const c = Math.cos(x); return 1 / Math.max(c * c, 1e-8); });
    case 'atan': return mapU(Math.atan, (x) => 1 / (1 + x * x));
    case 'atan2': return mapComp((k) => Math.atan2(v0(k), v1(k)), zFn);
    case 'exp': return mapU(Math.exp, (_, vr) => vr);
    case 'log': return mapU(Math.log, (x) => (x > 1e-12 ? 1 / Math.max(x, 1e-12) : 0));
    case 'min': return mapComp((k) => Math.min(v0(k), v1(k)), (k) => (v0(k) <= v1(k) ? g0(k) : g1(k)));
    case 'max': return mapComp((k) => Math.max(v0(k), v1(k)), (k) => (v0(k) >= v1(k) ? g0(k) : g1(k)));
    case 'clamp': return mapComp((k) => rt.clamp(v0(k), v1(k), v2(k)), (k) => { const x = v0(k); return x < v1(k) ? g1(k) : x > v2(k) ? g2(k) : g0(k); });
    case 'saturate': return mapComp((k) => rt.sat(v0(k)), (k) => { const x = v0(k); return x > 0 && x < 1 ? g0(k) : [0, 0, 0]; });
    case 'mix': return mapComp((k) => rt.mix(v0(k), v1(k), v2(k)), (k) => { const t = v2(k); return addG(addG(scaleG(g0(k), 1 - t), scaleG(g1(k), t)), scaleG(g2(k), v1(k) - v0(k))); });
    case 'smoothstep': return mapComp((k) => rt.smoothstep(v0(k), v1(k), v2(k)), (k) => {
      const e0 = v0(k), e1 = v1(k), d = e1 - e0;
      if (Math.abs(d) <= 1e-12) return [0, 0, 0];
      const u = (v2(k) - e0) / d;
      if (u <= 0 || u >= 1) return [0, 0, 0];
      return scaleG(subG(subG(g2(k), g0(k)), scaleG(subG(g1(k), g0(k)), u)), 6 * u * (1 - u) / d);
    });
    case 'step': return mapComp((k) => rt.step(v0(k), v1(k)), zFn);
    case 'fract': return mapComp((k) => rt.fract(v0(k)), g0);
    case 'round': return mapComp((k) => rt.round(v0(k)), zFn);
    case 'asin': case 'acos': case 'floor': case 'ceil': case 'sign': return mapComp((k) => Math[expr.op](v0(k)), zFn);
    case 'lt': case 'le': case 'gt': case 'ge': case 'eq': case 'ne': {
      const a = a0.v, b = a1.v;
      return { v: expr.op === 'lt' ? a < b : expr.op === 'le' ? a <= b : expr.op === 'gt' ? a > b : expr.op === 'ge' ? a >= b : expr.op === 'eq' ? a === b : a !== b, g: [[0, 0, 0]] };
    }
    case 'select': {
      const picked = (expr.args[0].type === 'bool' ? a0.v : a0.v > 0) ? a1 : a2;
      return { v: Array.isArray(picked.v) ? [...picked.v] : picked.v, g: picked.g.map((r) => [...r]), fw: Array.isArray(picked.fw) ? [...picked.fw] : picked.fw, lv: picked.lv ?? 0 };
    }
    case 'dot': {
      const aw = TYPE_WIDTH[expr.args[0].type] ?? 1;
      let v = 0, g = [0, 0, 0];
      for (let k = 0; k < aw; k++) {
        const a = v0(k), b = v1(k);
        v += a * b;
        if (wantAd) g = addG(g, addG(scaleG(g0(k), b), scaleG(g1(k), a)));
      }
      return withBl({ v, g: [g] });
    }
    case 'cross': {
      const a = a0.v, b = a1.v, v = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      if (!wantAd) return withBl({ v, g: makeZeroGrad(3) });
      const ga = a0.g, gb = a1.g;
      return { v, g: [[1, 2], [2, 0], [0, 1]].map(([i0, i1]) => subG(addG(scaleG(ga[i0], b[i1]), scaleG(gb[i1], a[i0])), addG(scaleG(ga[i1], b[i0]), scaleG(gb[i0], a[i1])))) };
    }
    case 'length': {
      const aw = TYPE_WIDTH[expr.args[0].type] ?? 1, v = rt.length(a0.v);
      if (!wantAd) return withBl({ v, g: [[0, 0, 0]] });
      if (aw === 1) return { v, g: [scaleG(g0(0), Math.sign(a0.v))] };
      if (v <= 1e-8) return { v, g: [[0, 0, 0]] };
      let g = [0, 0, 0];
      for (let k = 0; k < aw; k++) g = addG(g, scaleG(g0(k), v0(k)));
      return { v, g: [scaleG(g, 1 / v)] };
    }
    case 'distance': {
      const aw = TYPE_WIDTH[expr.args[0].type] ?? 1, v = rt.distance(a0.v, a1.v);
      if (!wantAd || v <= 1e-8) return withBl({ v, g: [[0, 0, 0]] });
      let g = [0, 0, 0];
      for (let k = 0; k < aw; k++) g = addG(g, scaleG(subG(g0(k), g1(k)), v0(k) - v1(k)));
      return { v, g: [scaleG(g, 1 / v)] };
    }
    case 'normalize': {
      const aw = TYPE_WIDTH[expr.args[0].type] ?? 1, len = rt.length(a0.v), v = rt.normalize(a0.v);
      if (!wantAd || len <= 1e-8) return withBl({ v, g: makeZeroGrad(aw) });
      let proj = [0, 0, 0];
      for (let k = 0; k < aw; k++) proj = addG(proj, scaleG(g0(k), v[k]));
      return { v, g: Array.from({ length: aw }, (_, k) => scaleG(subG(g0(k), scaleG(proj, v[k])), 1 / len)) };
    }
    case 'noise2D': case 'noise3D': case 'fbm': case 'fbm2D': case 'ridged': case 'ridged2D': {
      const p = a0.v, is2 = expr.op.endsWith('2D'), { octaves, lacunarity, gain } = expr.value ?? {};
      if (useBl) {
        const fwS = maxCompCpu(a0.fw ?? zeroFwCpu(expr.args[0].type));
        const v = expr.op === 'noise2D' ? rt.noise2dBl(p, fwS)
          : expr.op === 'noise3D' ? rt.noise3dBl(p, fwS)
          : expr.op === 'fbm' ? rt.fbmBl(p, octaves, lacunarity, gain, fwS)
          : expr.op === 'fbm2D' ? rt.fbm2dBl(p, octaves, lacunarity, gain, fwS)
          : expr.op === 'ridged' ? rt.ridgedBl(p, octaves, lacunarity, gain, fwS)
          : rt.ridged2dBl(p, octaves, lacunarity, gain, fwS);
        return withBl({ v, g: [[0, 0, 0]] });
      }
      const fn = expr.op === 'noise2D' ? rt.noise2d : expr.op === 'noise3D' ? rt.noise3d
        : expr.op === 'fbm' ? (q) => rt.fbm(q, octaves, lacunarity, gain)
        : expr.op === 'fbm2D' ? (q) => rt.fbm2d(q, octaves, lacunarity, gain)
        : expr.op === 'ridged' ? (q) => rt.ridged(q, octaves, lacunarity, gain)
        : (q) => rt.ridged2d(q, octaves, lacunarity, gain);
      const v = fn(p);
      if (!wantAd) return { v, g: [[0, 0, 0]] };
      const e = 1e-5, inv = 1 / (2 * e), df = (d) => (fn(p.map((x, j) => x + (j === d ? e : 0))) - fn(p.map((x, j) => x - (j === d ? e : 0)))) * inv;
      let g = addG(scaleG(a0.g[0], df(0)), scaleG(a0.g[1], df(1)));
      if (!is2) g = addG(g, scaleG(a0.g[2], df(2)));
      return { v, g: [g] };
    }
    case 'sdfSphere': {
      const v = rt.sdfSphere(a0.v, a1.v);
      if (!wantAd) return withBl({ v, g: [[0, 0, 0]] });
      const len = rt.length(a0.v);
      let g = [0, 0, 0];
      if (len > 1e-8) for (let k = 0; k < 3; k++) g = addG(g, scaleG(g0(k), v0(k) / len));
      return { v, g: [subG(g, g1(0))] };
    }
    case 'sdfBox': {
      const v = rt.sdfBox(a0.v, a1.v);
      if (!wantAd) return withBl({ v, g: [[0, 0, 0]] });
      const q = [0, 1, 2].map((k) => Math.abs(v0(k)) - v1(k)), m = q.map((x) => Math.max(x, 0));
      const dq = [0, 1, 2].map((k) => subG(scaleG(g0(k), Math.sign(v0(k))), g1(k)));
      const l = Math.hypot(m[0], m[1], m[2]);
      if (l > 1e-8) return { v, g: [scaleG(addG(addG(scaleG(dq[0], m[0]), scaleG(dq[1], m[1])), scaleG(dq[2], m[2])), 1 / l)] };
      const ax = q[0] >= q[1] && q[0] >= q[2] ? 0 : q[1] >= q[2] ? 1 : 2;
      return { v, g: [[...dq[ax]]] };
    }
    case 'voronoi': case 'voronoi2D': case 'checker': {
      if (useBl) {
        const fw0 = a0.fw ?? zeroFwCpu(expr.args[0].type);
        const v = expr.op === 'checker' ? rt.checkerBl(a0.v, fw0)
          : expr.op === 'voronoi2D' ? rt.voronoi2dBl(a0.v, maxCompCpu(fw0))
          : rt.voronoiBl(a0.v, maxCompCpu(fw0));
        return withBl({ v, g: [[0, 0, 0]] });
      }
      return { v: rt[expr.op === 'voronoi2D' ? 'voronoi2d' : expr.op](a0.v), g: [[0, 0, 0]] };
    }
    case 'sdfCylinder': case 'sdfTorus': case 'sdfCapsule': case 'smoothUnion': case 'smoothSubtract': case 'smoothIntersect':
      return withBl({ v: rt[expr.op](...args.map((a) => a.v)), g: [[0, 0, 0]] });
    case 'voronoi3Ext': case 'voronoi2Ext': {
      if (useBl) {
        const fwS = maxCompCpu(a0.fw ?? zeroFwCpu(expr.args[0].type));
        return withBl({ v: expr.op === 'voronoi3Ext' ? rt.voronoi3ExtBl(a0.v, fwS) : rt.voronoi2ExtBl(a0.v, fwS), g: makeZeroGrad(3) });
      }
      return { v: rt[expr.op](a0.v), g: makeZeroGrad(expr.op === 'voronoi3Ext' ? 4 : 3) };
    }
    case 'repeat': return withBl({ v: rt.repeat(a0.v, a1.v), g: a0.g.map((r) => [...r]) });
    default:
      throw new Error(`Unsupported CPU op '${expr.op}'`);
  }
}

function execBlockCpuDual(block, env, wantAd) {
  for (const st of block.statements) {
    if (st.kind === 'varDecl') {
      env.vars.set(st.varId, cloneDual(evalExprCpuDual(st.init, env, wantAd)));
    } else if (st.kind === 'varAssign') {
      const cur = env.vars.get(st.varId), rhs = evalExprCpuDual(st.expr, env, wantAd);
      if (st.op === '=') { env.vars.set(st.varId, cloneDual(rhs)); continue; }
      const w = TYPE_WIDTH[st.type] ?? 1, rhsW = TYPE_WIDTH[st.expr.type] ?? 1;
      const nextV = w === 1 ? 0 : new Array(w), nextG = new Array(w);
      const useBl = Boolean(env.bandLimit && !wantAd);
      const nextFw = useBl ? (w === 1 ? 0 : new Array(w)) : undefined;
      const sqV = (v) => { if (!Array.isArray(v)) return v * v; let s = 0; for (let j = 0; j < v.length; j++) s += v[j] * v[j]; return s / (v.length || 1); };
      if (useBl) {
        const prevSq = sqV(cur.v), rhsSq = sqV(rhs.v), lA = cur.lv ?? 0, lB = rhs.lv ?? 0;
        if (st.op === '+=' || st.op === '-=') cur.lv = lA + lB;
        else if (st.op === '*=') cur.lv = lA * rhsSq + prevSq * lB;
        else { const b2 = Math.max(rhsSq, 1e-12); cur.lv = lA / b2 + (lB * prevSq) / (b2 * b2); }
      }
      for (let k = 0; k < w; k++) {
        const rk = Math.min(k, rhsW - 1);
        const a = w === 1 ? cur.v : cur.v[k], b = rhsW === 1 ? rhs.v : rhs.v[rk], ga = cur.g[k], gb = rhs.g[rk];
        if (useBl) {
          const fa = w === 1 ? (cur.fw ?? 0) : (cur.fw?.[k] ?? 0);
          const fb = rhsW === 1 ? (rhs.fw ?? 0) : (rhs.fw?.[rk] ?? 0);
          const nfw = (st.op === '+=' || st.op === '-=') ? (fa + fb)
            : st.op === '*=' ? (fa * Math.abs(b) + Math.abs(a) * fb)
            : (fa / Math.max(Math.abs(b), 1e-6) + (Math.abs(a) * fb) / Math.max(b * b, 1e-12));
          if (w === 1) cur.fw = nfw; else nextFw[k] = nfw;
        }
        const nv = st.op === '+=' ? a + b : st.op === '-=' ? a - b : st.op === '*=' ? a * b : a / b;
        const ng = !wantAd ? [0, 0, 0]
          : st.op === '+=' ? addG(ga, gb) : st.op === '-=' ? subG(ga, gb) : st.op === '*=' ? addG(scaleG(ga, b), scaleG(gb, a))
          : Math.abs(b) > 1e-12 ? scaleG(subG(scaleG(ga, b), scaleG(gb, a)), 1 / (b * b)) : [0, 0, 0];
        if (w === 1) cur.v = nv; else nextV[k] = nv;
        nextG[k] = ng;
      }
      if (w > 1) { cur.v = nextV; if (useBl) cur.fw = nextFw; }
      cur.g = nextG;
    } else if (st.kind === 'if') {
      let taken = false;
      for (const br of st.branches) {
        if (evalExprCpuDual(br.cond, env, false).v) {
          taken = true;
          const flow = execBlockCpuDual(br.body, env, wantAd);
          if (flow) return flow;
          break;
        }
      }
      if (!taken && st.elseBody) { const flow = execBlockCpuDual(st.elseBody, env, wantAd); if (flow) return flow; }
    } else if (st.kind === 'loop') {
      const lim = st.isConstCount ? st.constCount : Math.max(0, Math.min(st.maxIterations, FIELD_JS_RUNTIME.round(evalExprCpuDual(st.countExpr, env, false).v)));
      for (let i = 0; i < lim; i++) {
        env.loops.set(st.indexName, i);
        if (execBlockCpuDual(st.body, env, wantAd) === 'break') break;
      }
      env.loops.delete(st.indexName);
    } else if (st.kind === 'break' || st.kind === 'continue') {
      return st.kind;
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

  const normalSpace = (opts?.normalSpace ?? rawOut.normalSpace) === 'world' ? 'world' : 'tangent';
  const relief = (opts?.relief ?? rawOut.relief) === 'pom' ? 'pom' : 'none';
  const bandLimit = Boolean(opts?.bandLimit ?? rawOut.bandLimit ?? (relief === 'pom'));
  const bumpScale = opts?.bumpScale !== undefined ? Math.max(0, Number(opts.bumpScale) || 0) : 0.35;
  const surfaceChannelNames = [
    'color', 'roughness', 'metallic', 'emissive', 'ao', 'opacity', 'height', 'clearcoat',
    'clearcoatRoughness', 'clearcoatIor', 'clearcoatNormal', 'thickness', 'sheen', 'transmission',
    'specular', 'sheenColor', 'sheenRoughness', 'sss', 'normalOffset', 'normal',
  ];
  const surfaceChannels = {};
  for (const ch of surfaceChannelNames) {
    if (rawOut[ch] !== undefined && rawOut[ch] !== null) {
      surfaceChannels[ch] = (ch === 'normal' || ch === 'clearcoatNormal')
        ? guardNormalExpr(rawOut[ch], normalSpace)
        : (ch === 'color' || ch === 'emissive' || ch === 'sheenColor')
          ? color(rawOut[ch])
          : coerceToType(rawOut[ch], ch === 'normalOffset' ? 'vec3' : 'f32');
    }
  }
  if (bandLimit && surfaceChannels.height && !surfaceChannels.roughness) {
    surfaceChannels.roughness = float(0.5);
  }
  const hasSurfaceChannels = Object.keys(surfaceChannels).length > 0;

  // Validate lexical region-SSA scoping so Var/LoopIndex cannot escape their declaring If/Loop block
  const rootActiveVars = new Set();
  const rootActiveLoops = new Set();
  validateBlockScopes(scope.rootBlock, rootActiveVars, rootActiveLoops, scope.vars);
  validateExprScope(positionOffsetExpr, rootActiveVars, rootActiveLoops, scope.vars);
  if (vertexNormalExpr) validateExprScope(vertexNormalExpr, rootActiveVars, rootActiveLoops, scope.vars);
  for (const chExpr of Object.values(surfaceChannels)) validateExprScope(chExpr, rootActiveVars, rootActiveLoops, scope.vars);

  // Analyze inputs, uniforms, helpers, AD eligibility, texture samples/loads, and non-uniform derivatives
  const usedInputs = new Set();
  const usedUniforms = new Map();
  const wgslHelperSet = new Set();
  const wgslVertexHelperSet = new Set();
  const glslHelperSet = new Set();
  const glslAdHelperSet = new Set();
  const nonUniformTexSamples = [];
  const allTexSamples = [];
  const texNodeByKey = new Map();
  const surfTexKeys = new Set();
  const hoistableDerivNodes = new Map();
  const zeroedDerivKeys = new Set();
  let usesTime = false;
  let hasControlFlow = false;
  let surfHasBl = false;

  const needVtxBody = hasPositionOffset || hasExplicitNormal;
  const vertexExprs = needVtxBody ? [positionOffsetExpr, ...(vertexNormalExpr ? [vertexNormalExpr] : [])] : [];
  const vertexBlock = needVtxBody ? collectVertexBlock(scope.rootBlock, vertexExprs) : { statements: [] };

  let canAnalyticalAd = !hasExplicitNormal && hasPositionOffset;
  if (canAnalyticalAd) {
    const adSeen = new Set();
    const checkAd = (ex) => walkExpr(ex, (n) => { if (!AD_SUPPORTED_OPS.has(n.op)) canAnalyticalAd = false; }, adSeen);
    checkAd(positionOffsetExpr);
    walkBlockExprs(vertexBlock, (st) => {
      if (canAnalyticalAd && (st.kind === 'varDecl' || st.kind === 'varAssign')) checkAd(st.kind === 'varDecl' ? st.init : st.expr);
    }, () => {});
  }

  const visitExpr = (n, inVertexStage, nonUniformDepth = 0, isSurf = false) => {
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
    } else if (n.op === 'texSample' || n.op === 'texLoad') {
      allTexSamples.push(n);
      texNodeByKey.set(n.key, n);
      if (isSurf) surfTexKeys.add(n.key);
      if (n.op === 'texSample' && (n.value.needsHoist || (nonUniformDepth > 0 && n.value.levelIdx < 0 && n.value.gradIdx < 0))) {
        if (!nonUniformTexSamples.includes(n)) nonUniformTexSamples.push(n);
      }
    } else if ((n.op === 'fwidth' || n.op === 'dpdx' || n.op === 'dpdy') && nonUniformDepth > 0) {
      if (!exprDependsOnLocalState(n.args[0])) {
        if (!hoistableDerivNodes.has(n.key)) hoistableDerivNodes.set(n.key, n);
      } else if (!zeroedDerivKeys.has(n.key)) {
        zeroedDerivKeys.add(n.key);
        scope.diagnostics.push({
          level: 'warning',
          code: 'NON_UNIFORM_DERIVATIVE_ZEROED',
          message: `Screen-space derivative '${n.op}' depends on mutable local state inside non-uniform control flow and was zeroed for WGSL uniformity safety; compute '${n.op}' outside If/Loop.`,
        });
      }
    }
    // Collect both primal helpers (for non-AD / surface / branches) and AD helpers (when AD enabled)
    collectHelpersForOp(n, wgslHelperSet, false);
    if (bandLimit && isSurf && BL_OPS.has(n.op)) {
      surfHasBl = true;
      const hasLv = Boolean(surfaceChannels.height && bumpScale > 0);
      addBandLimitHelpers(wgslHelperSet, n, { isAd: false, hasLostVar: hasLv });
      addBandLimitHelpers(glslHelperSet, n, { isAd: false, hasLostVar: hasLv });
      wgslHelperSet.add('bl_fade');
      glslHelperSet.add('bl_fade');
    }
    if (canAnalyticalAd) collectHelpersForOp(n, wgslHelperSet, true);
    if (inVertexStage) {
      collectHelpersForOp(n, wgslVertexHelperSet, false);
      if (canAnalyticalAd) collectHelpersForOp(n, wgslVertexHelperSet, true);
    }
    if (canAnalyticalAd && inVertexStage && n.op === 'pow') { wgslHelperSet.add('pow_f32'); wgslVertexHelperSet.add('pow_f32'); glslHelperSet.add('pow_f32'); }
    collectHelpersForOp(n, glslHelperSet, false);
    if (canAnalyticalAd) {
      collectHelpersForOp(n, glslHelperSet, true);
      collectHelpersForOp(n, glslAdHelperSet, true);
    }
  };

  if (needVtxBody) {
    const checkVtxNode = (n) => {
      if ((n.op === 'input' || n.op === 'vinput') && SURFACE_ONLY_VERTEX_INPUTS.has(n.value)) throw vtxInputErr(n.value);
      collectHelpersForOp(n, wgslVertexHelperSet, false);
      if (canAnalyticalAd) {
        collectHelpersForOp(n, wgslVertexHelperSet, true);
        collectHelpersForOp(n, glslHelperSet, true);
        collectHelpersForOp(n, glslAdHelperSet, true);
        if (n.op === 'pow') { wgslHelperSet.add('pow_f32'); wgslVertexHelperSet.add('pow_f32'); glslHelperSet.add('pow_f32'); }
      }
    };
    walkBlockExprs(vertexBlock, null, (n) => checkVtxNode(n));
    for (const ex of vertexExprs) walkExpr(ex, checkVtxNode);
  }
  walkBlockExprs(scope.rootBlock, (st) => { if (st.kind === 'if' || st.kind === 'loop') hasControlFlow = true; }, (n, nuDepth) => visitExpr(n, false, nuDepth, hasSurfaceChannels));
  walkExpr(positionOffsetExpr, (n) => visitExpr(n, true, 0, false));
  if (vertexNormalExpr) walkExpr(vertexNormalExpr, (n) => visitExpr(n, true, 0, false));
  for (const chExpr of Object.values(surfaceChannels)) walkExpr(chExpr, (n) => visitExpr(n, false, 0, true));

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
    const derived = deriveMaxDisplacement(vertexBlock, positionOffsetExpr);
    maxDisplacement = derived.value;
    maxDisplacementSource = derived.source;
    if (derived.source === 'unbounded-fallback') {
      scope.diagnostics.push({
        level: 'warning',
        code: 'UNBOUNDED_DISPLACEMENT',
        message: 'Could not derive a finite maxDisplacement bound via interval arithmetic; supply an explicit maxDisplacement option.',
      });
    }
  } else {
    maxDisplacement = 0;
    maxDisplacementSource = 'zero';
  }

  // Derive height interval when opt-in `relief: 'pom'` is enabled on a surface with non-constant `height`
  let hasPom = false;
  let heightRange = null;
  if (relief === 'pom' && surfaceChannels.height && surfaceChannels.height.op !== 'const') {
    const hVarIv = new Map();
    const hLoopIv = new Map();
    evalBlockIntervals(scope.rootBlock, hVarIv, hLoopIv, true);
    const [hLo, hHi] = evalExprInterval(surfaceChannels.height, hVarIv, hLoopIv, new Map(), true)[0] ?? [0, 1];
    const [rMin, rMax] = Number.isFinite(hLo) && Number.isFinite(hHi) ? [hLo, hHi] : [0, 1];
    if (rMax > rMin + 1e-6) {
      hasPom = true;
      heightRange = [rMin, rMax];
    }
  }
  const hasImplicitSurfTex = hasPom && allTexSamples.some((n) => n.op === 'texSample' && surfTexKeys.has(n.key) && n.value.levelIdx < 0 && n.value.gradIdx < 0);
  const hasSurfDerivOp = hasPom && (hoistableDerivNodes.size > 0 || zeroedDerivKeys.size > 0 || (() => {
    let found = false;
    const scanD = (n) => { if (n.op === 'fwidth' || n.op === 'dpdx' || n.op === 'dpdy') found = true; };
    walkBlockExprs(scope.rootBlock, null, scanD);
    for (const ex of Object.values(surfaceChannels)) walkExpr(ex, scanD);
    return found;
  })());
  const needPomGrads = hasImplicitSurfTex || hasSurfDerivOp;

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
      const fields = uniformList.map((u) => (isWgsl ? `  u_${u.name} : ${u.type === 'bool' ? 'u32' : WGSL_TYPE[u.type]},` : `  ${GLSL_TYPE[u.type]} u_${u.name};`)).join('\n');
      const defs = uniformList.map((u) => (isWgsl ? (u.type === 'bool' ? (u.defaultValue ? '1u' : '0u') : fmtWgslLiteral(u.type, u.defaultValue)) : fmtGlslLiteral(u.type, u.defaultValue))).join(', ');
      sections.push(`struct G4FieldUniforms {\n${fields}\n};\n${isWgsl ? 'fn g4_default_vertex_uniforms() -> G4FieldUniforms' : 'G4FieldUniforms g4_default_vertex_uniforms()'} {\n  return G4FieldUniforms(${defs});\n}`);
    }

    if (emitSurface) {
      const chFields = Object.entries(surfaceChannels)
        .map(([name, ex]) => (isWgsl ? `  ${name} : ${WGSL_TYPE[ex.type]},` : `  ${GLSL_TYPE[ex.type]} ${name};`))
        .join('\n');
      sections.push(`struct G4SurfaceOut {\n${chFields}\n};`);
    }

    const activeWgslHelpers = emitSurface ? wgslHelperSet : wgslVertexHelperSet;
    const helperBlocks = isWgsl
      ? collectWgslHelpers(activeWgslHelpers).blocks
      : [...collectGlslHelpers(glslHelperSet).blocks, ...collectGlslAdHelpers(glslAdHelperSet)];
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
    let offRef = isWgsl ? 'vec3<f32>(0.0, 0.0, 0.0)' : 'vec3(0.0, 0.0, 0.0)';
    let normRef = 'inp.normal';
    if (needVtxBody) {
      emitBlockTarget(vertexBlock, target, '  ', vLines, vtxCtx, wantAd);
      const offRes = emitExprWithAd(positionOffsetExpr, target, '  ', vLines, vtxCtx, wantAd);
      offRef = offRes.valRef;
      if (hasExplicitNormal) {
        normRef = emitExprWithAd(vertexNormalExpr, target, '  ', vLines, vtxCtx, false).valRef;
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
      }
    }

    vLines.push(`  return G4VertexSample(${offRef}, ${normRef});`);
    const pAt = isWgsl ? `inp : G4FieldVertexIn, evalTime : f32${hasUniforms ? ', u : G4FieldUniforms' : ''}` : `G4FieldVertexIn inp, float evalTime${hasUniforms ? ', G4FieldUniforms u' : ''}`;
    const pMain = isWgsl ? `inp : G4FieldVertexIn${hasUniforms ? ', u : G4FieldUniforms' : ''}` : `G4FieldVertexIn inp${hasUniforms ? ', G4FieldUniforms u' : ''}`;
    const cCurr = hasUniforms ? 'inp, inp.time, u' : 'inp, inp.time', cPrev = hasUniforms ? 'inp, inp.prevTime, u' : 'inp, inp.prevTime';
    sections.push(`${isWgsl ? 'fn ' : 'G4VertexSample '}g4_eval_vertex_at(${pAt})${isWgsl ? ' -> G4VertexSample' : ''} {\n${vLines.join('\n')}\n}`);
    const sDecl = isWgsl ? 'let ' : 'G4VertexSample ', vDecl = isWgsl ? 'let ' : 'vec3 ';
    const prevLine = usesTime ? `  ${sDecl}prevS = g4_eval_vertex_at(${cPrev});\n  ${vDecl}prevOff = prevS.offset;` : `  ${vDecl}prevOff = currS.offset;`;
    const shaderMaxDisp = Number.isFinite(maxDisplacement) ? maxDisplacement : 3.4028234e38;
    sections.push(`${isWgsl ? 'fn ' : 'G4FieldVertexOut '}g4_eval_vertex(${pMain})${isWgsl ? ' -> G4FieldVertexOut' : ''} {\n  ${sDecl}currS = g4_eval_vertex_at(${cCurr});\n${prevLine}\n  return G4FieldVertexOut(currS.offset, currS.normal, prevOff, ${fmtFloat(shaderMaxDisp)});\n}`);

    // Optional surface function with automatic non-uniform textureSample -> hoisted dpdx/dpdy + textureSampleGrad!
    const SURF_EXTRA_TYPES = {
      uv1: 'vec2', localPos: 'vec3', vertexScalar: 'f32', sceneAO: 'f32', contactProximity: 'f32', rainShelter: 'f32', curvature: 'f32', cavity: 'f32', thickness: 'f32', viewDir: 'vec3', cameraPos: 'vec3',
      dpPos: 'vec3', dpUv: 'vec2', dpLocalPos: 'vec3',
      duvDx: 'vec2', duvDy: 'vec2', dposDx: 'vec3', dposDy: 'vec3', dlocalDx: 'vec3', dlocalDy: 'vec3',
    };
    const useSurfBl = Boolean(bandLimit && surfHasBl);
    const trackLostVar = Boolean(useSurfBl && surfaceChannels.height && bumpScale > 0);
    const surfExtraInputs = Object.keys(SURF_EXTRA_TYPES).filter((k) => {
      if (k === 'dpPos') return useSurfBl && (usedInputs.has('pos') || trackLostVar);
      if (k === 'dpUv') return useSurfBl && usedInputs.has('uv');
      if (k === 'dpLocalPos') return useSurfBl && usedInputs.has('localPos');
      if (k === 'duvDx' || k === 'duvDy') return needPomGrads && (usedInputs.has('uv') || usedInputs.has('uv1') || allTexSamples.some((n) => n.op === 'texSample' && n.value.coordType === 'vec2'));
      if (k === 'dposDx' || k === 'dposDy') return needPomGrads && (usedInputs.has('pos') || allTexSamples.some((n) => n.op === 'texSample' && n.value.coordType === 'vec3'));
      if (k === 'dlocalDx' || k === 'dlocalDy') return needPomGrads && usedInputs.has('localPos');
      return usedInputs.has(k);
    });
    const hoistedTexIds = [];
    if (emitSurface) {
      let sTmp = 0;
      const hoistedGrads = new Map();
      const preBound = new Map();
      const sLines = [];
      const sCtx = {
        stage: 'fragment',
        timeVar: 'inp.time',
        extraInputs: new Set(surfExtraInputs),
        bandLimit: useSurfBl,
        trackLostVar,
        pomMode: hasPom,
        hoistedGrads,
        preBound,
        nonUniformDepth: 0,
        fallbackDdxVar: '_g4_base_ddx',
        fallbackDdyVar: '_g4_base_ddy',
        fallbackDdx3Var: '_g4_base_ddx3',
        fallbackDdy3Var: '_g4_base_ddy3',
        nextTmp: () => sTmp++,
      };
      if (trackLostVar) {
        const hasP = surfExtraInputs.includes('dpPos'), hasU = surfExtraInputs.includes('dpUv'), hasL = surfExtraInputs.includes('dpLocalPos');
        const dpP = hasP ? 'max(_ex_dpPos.x, max(_ex_dpPos.y, _ex_dpPos.z))' : '0.0';
        const dpU = hasU ? 'max(_ex_dpUv.x, _ex_dpUv.y)' : '0.0';
        const dpL = hasL ? 'max(_ex_dpLocalPos.x, max(_ex_dpLocalPos.y, _ex_dpLocalPos.z))' : '0.0';
        const fT = isWgsl ? 'f32' : 'float';
        const declS = (nm, rhs) => (isWgsl ? `  let ${nm} : ${fT} = ${rhs};` : `  ${fT} ${nm} = ${rhs};`);
        sLines.push(declS('_bl_dpP', dpP));
        let refExpr = '_bl_dpP';
        if (hasU || hasL) {
          const fb = hasU && hasL
            ? (isWgsl ? `select(${dpL}, ${dpU}, ${dpU} > 1e-6)` : `((${dpU} > 1e-6) ? (${dpU}) : (${dpL}))`)
            : (hasU ? dpU : dpL);
          refExpr = isWgsl ? `select(${fb}, _bl_dpP, _bl_dpP > 1e-6)` : `((_bl_dpP > 1e-6) ? _bl_dpP : (${fb}))`;
        }
        sLines.push(declS('_bl_dpRef', refExpr));
      }

      // Hoist uniform-control-flow partial derivatives BEFORE any If/Loop (skipped when POM supplies pre-shift derivatives externally)!
      if (!hasPom && nonUniformTexSamples.length > 0) {
        const ddxFn = isWgsl ? 'dpdx' : 'dFdx', ddyFn = isWgsl ? 'dpdy' : 'dFdy';
        const v2T = isWgsl ? 'vec2<f32>' : 'vec2', v3T = isWgsl ? 'vec3<f32>' : 'vec3';
        const emitDeriv = (nm, t, rhs) => sLines.push(isWgsl ? `  let ${nm} : ${t} = ${rhs};` : `  ${t} ${nm} = ${rhs};`);
        let needFb2 = false, needFb3 = false;
        for (const ts of nonUniformTexSamples) {
          const uvExpr = ts.args[0], is3 = ts.value.coordType === 'vec3', gT = is3 ? v3T : v2T;
          if (!exprDependsOnLocalState(uvExpr)) {
            const uvVal = emitExprWithAd(uvExpr, target, '  ', sLines, sCtx, false, preBound).valRef;
            const ddxVar = `_g4_ddx_${ts.value.sampleId}`, ddyVar = `_g4_ddy_${ts.value.sampleId}`;
            emitDeriv(ddxVar, gT, `${ddxFn}(${uvVal})`); emitDeriv(ddyVar, gT, `${ddyFn}(${uvVal})`);
            hoistedGrads.set(ts.value.sampleId, { ddxVar, ddyVar });
          } else if (is3) needFb3 = true; else needFb2 = true;
          hoistedTexIds.push(ts.value.sampleId);
        }
        if (needFb2) { emitDeriv('_g4_base_ddx', v2T, `${ddxFn}(inp.uv)`); emitDeriv('_g4_base_ddy', v2T, `${ddyFn}(inp.uv)`); }
        if (needFb3) { emitDeriv('_g4_base_ddx3', v3T, `${ddxFn}(inp.pos)`); emitDeriv('_g4_base_ddy3', v3T, `${ddyFn}(inp.pos)`); }
      }

      // Hoist uniform-invariant fwidth/dpdx/dpdy used inside If/Loop to top-level uniform control flow (GE-138; skipped when POM supplies pre-shift derivatives externally)
      if (!hasPom && hoistableDerivNodes.size > 0) {
        for (const dn of hoistableDerivNodes.values()) {
          if (preBound.has(dn.key)) continue;
          const argRef = emitExprWithAd(dn.args[0], target, '  ', sLines, sCtx, false, preBound).valRef;
          const dVar = `_g4_dv_${sCtx.nextTmp()}`;
          const dOp = isWgsl ? dn.op : (dn.op === 'dpdx' ? 'dFdx' : dn.op === 'dpdy' ? 'dFdy' : 'fwidth');
          const dT = isWgsl ? WGSL_TYPE[dn.type] : GLSL_TYPE[dn.type];
          sLines.push(isWgsl ? `  let ${dVar} : ${dT} = ${dOp}(${argRef});` : `  ${dT} ${dVar} = ${dOp}(${argRef});`);
          preBound.set(dn.key, dVar);
        }
      }

      // Pre-bind uniform-scope texSample/texLoad nodes referenced in surface stage when rootBlock has statements (GE-115 CSE)
      if (scope.rootBlock.statements.length > 0 && surfTexKeys.size > 0) {
        for (const key of surfTexKeys) {
          if (preBound.has(key)) continue;
          const tn = texNodeByKey.get(key);
          if (!tn || tn.value.inNonUniform || tn.value.needsHoist || exprDependsOnLocalState(tn)) continue;
          emitExprWithAd(tn, target, '  ', sLines, sCtx, false, preBound);
        }
      }

      emitBlockTarget(scope.rootBlock, target, '  ', sLines, sCtx, false);
      sLines.push(isWgsl ? '  var outSurf : G4SurfaceOut;' : '  G4SurfaceOut outSurf;');
      const surfSharedVName = new Map(preBound);
      if (useSurfBl) { sCtx.sharedFwName = new Map(); sCtx.sharedLvName = new Map(); }
      const chResults = {};
      for (const [name, chExpr] of Object.entries(surfaceChannels)) {
        chResults[name] = emitExprWithAd(chExpr, target, '  ', sLines, sCtx, false, surfSharedVName);
      }
      for (const [name, res] of Object.entries(chResults)) {
        if (name === 'roughness' && trackLostVar && chResults.height) {
          const fT = isWgsl ? 'f32' : 'float';
          sLines.push(isWgsl
            ? `  let _bl_r0 : f32 = ${res.valRef};\n  let _bl_lostR : f32 = min(${chResults.height.lvRef} * ${fmtFloat(bumpScale * bumpScale)}, 0.72);\n  outSurf.roughness = select(_bl_r0, sqrt(clamp(_bl_r0 * _bl_r0 + _bl_lostR, 0.0, 0.9604)), _bl_lostR > 0.0);`
            : `  ${fT} _bl_r0 = ${res.valRef};\n  ${fT} _bl_lostR = min(${chResults.height.lvRef} * ${fmtFloat(bumpScale * bumpScale)}, 0.72);\n  outSurf.roughness = (_bl_lostR > 0.0) ? sqrt(clamp(_bl_r0 * _bl_r0 + _bl_lostR, 0.0, 0.9604)) : _bl_r0;`);
        } else {
          sLines.push(`  outSurf.${name} = ${res.valRef};`);
        }
      }
      sLines.push('  return outSurf;');
      const extraParamStr = surfExtraInputs.map((k) => (isWgsl ? `, _ex_${k} : ${WGSL_TYPE[SURF_EXTRA_TYPES[k]]}` : `, ${GLSL_TYPE[SURF_EXTRA_TYPES[k]]} _ex_${k}`)).join('');
      sections.push(`${isWgsl ? 'fn ' : 'G4SurfaceOut '}g4_eval_surface(${pMain}${extraParamStr})${isWgsl ? ' -> G4SurfaceOut' : ''} {\n${sLines.join('\n')}\n}`);
    }

    return {
      code: sections.join('\n\n') + '\n',
      hoistedNonUniformTextureIds: hoistedTexIds,
      surfExtraInputs,
    };
  };

  const wgslRes = emitTargetModule('wgsl', { includeSurface: true });
  const wgslVertexRes = emitTargetModule('wgsl', { includeSurface: false });
  const glslRes = emitTargetModule('glsl', { includeSurface: true });

  // --- Float64 CPU Evaluator Closure ---
  const buildCpuEnv = (inputCtx, evalTimeOverride, enableBl = false) => {
    const c = inputCtx || {};
    const t = evalTimeOverride !== undefined ? evalTimeOverride : (c.time ?? 0);
    const useBlCpu = Boolean(enableBl && bandLimit && surfHasBl);
    const dpPos = useBlCpu ? normDpVec(c.dpPos, 3) : null;
    const dpUv = useBlCpu ? normDpVec(c.dpUv, 2) : null;
    const dpLocalPos = useBlCpu ? normDpVec(c.dpLocalPos, 3) : null;
    const dpRef = useBlCpu
      ? (maxCompCpu(dpPos) > 1e-6 ? maxCompCpu(dpPos) : (maxCompCpu(dpUv) > 1e-6 ? maxCompCpu(dpUv) : maxCompCpu(dpLocalPos)))
      : 0;
    return {
      evalTime: t,
      uniforms: c.uniforms ?? null,
      sampleTexture: c.sampleTexture ?? null,
      loadTexture: c.loadTexture ?? null,
      derivativeFootprint: c.derivativeFootprint ?? null,
      bandLimit: useBlCpu,
      dpPos,
      dpUv,
      dpLocalPos,
      dpRef,
      vars: new Map(),
      loops: new Map(),
      inputs: {
        pos: c.pos || c.position || [0, 0, 0],
        normal: c.normal || [0, 1, 0],
        tangent: c.tangent || c.worldTan || [1, 0, 0, 1],
        worldTan: c.worldTan || c.tangent || [1, 0, 0, 1],
        uv: c.uv || [0, 0],
        uv1: c.uv1 || c.uv || [0, 0],
        localPos: c.localPos || c.pos || c.position || [0, 0, 0],
        vertexScalar: c.vertexScalar ?? 0,
        sceneAO: c.sceneAO ?? 1,
        contactProximity: c.contactProximity ?? 1,
        rainShelter: c.rainShelter ?? 0,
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
    if (!needVtxBody) return { offset: [0, 0, 0], normal: [...env.inputs.normal], jacobianOffsetRows: makeZeroGrad(3) };
    execBlockCpuDual(vertexBlock, env, wantAd && autoDerivedNormal && canAnalyticalAd);
    const vtxMemo = new Map();
    const offRes = evalExprCpuDual(positionOffsetExpr, env, wantAd && autoDerivedNormal && canAnalyticalAd, vtxMemo);
    let norm;
    if (hasExplicitNormal) {
      const nr = evalExprCpuDual(vertexNormalExpr, env, false, vtxMemo).v;
      norm = Array.isArray(nr) ? [...nr] : nr;
    } else if (autoDerivedNormal && canAnalyticalAd && wantAd) {
      norm = cofactorNormalCpu(offRes.g, env.inputs.normal);
    } else {
      norm = [...env.inputs.normal];
    }
    return {
      offset: Array.isArray(offRes.v) ? [...offRes.v] : offRes.v,
      normal: norm,
      jacobianOffsetRows: offRes.g.map((row) => [...row]),
    };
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
    const env = buildCpuEnv(inputCtx, inputCtx.time ?? 0, true);
    execBlockCpuDual(scope.rootBlock, env, false);
    const surfMemo = new Map();
    const out = {};
    let heightLv = 0;
    for (const [name, chExpr] of Object.entries(surfaceChannels)) {
      const r = evalExprCpuDual(chExpr, env, false, surfMemo);
      out[name] = Array.isArray(r.v) ? [...r.v] : r.v;
      if (name === 'height') heightLv = r.lv ?? 0;
    }
    if (env.bandLimit && surfaceChannels.height && bumpScale > 0 && typeof out.roughness === 'number') {
      out.roughness = applyLostBumpRoughnessCpu(out.roughness, heightLv, bumpScale);
    }
    return out;
  };

  const texMap = new Map();
  for (const n of allTexSamples) {
    const texName = n.value.texture;
    const smpName = n.value.sampler ?? null;
    const prev = texMap.get(texName);
    if (!prev) {
      texMap.set(texName, { texture: texName, sampler: smpName, ...(n.value.dimension !== '2d' ? { dimension: n.value.dimension } : {}) });
    } else if (!prev.sampler && smpName) {
      prev.sampler = smpName;
    }
  }
  const texturesUsed = Array.from(texMap.values());

  return {
    hasVertexStage: hasPositionOffset || hasExplicitNormal,
    hasSurfaceStage: hasSurfaceChannels,
    hasControlFlow,
    hasPom,
    heightRange,
    displacementSpace,
    maxDisplacement,
    maxDisplacementSource,
    autoDerivedNormal,
    usesAnalyticalAd: autoDerivedNormal && canAnalyticalAd,
    usesTime,
    usedInputs: Array.from(usedInputs),
    surfExtraInputs: wgslRes.surfExtraInputs ?? [],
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
