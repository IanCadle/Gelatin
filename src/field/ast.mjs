// @gelatin/engine/field/ast — Typed mathematical expression AST, sRGB->linear color,
// static/dynamic dependency & cost analysis, CSE planning, and SourceTag attribution.

import {
  canonicalJsonHash, didYouMean, linearToSrgb, MATERIAL_KEYS, parseColorLinear, REMOVED_MATERIAL_KEYS,
  sourceTag as makeSourceTag, srgbToLinear, warnAboveWhite,
} from '../core/index.mjs';

export { srgbToLinear, linearToSrgb };

export const TYPES = /* @__PURE__ */ Object.freeze({
  f32: 'f32',
  vec2: 'vec2',
  vec3: 'vec3',
  vec4: 'vec4',
  bool: 'bool',
});

export const TYPE_WIDTH = /* @__PURE__ */ Object.freeze({
  f32: 1,
  vec2: 2,
  vec3: 3,
  vec4: 4,
  bool: 1,
});

export const DYNAMIC_INPUTS = /* @__PURE__ */ new Set(['time', 'viewDir', 'cameraPos']);

export const INPUT_TYPES = /* @__PURE__ */ Object.freeze({
  pos: 'vec3',
  normal: 'vec3',
  uv: 'vec2',
  time: 'f32',
  curvature: 'f32',
  cavity: 'f32',
  thickness: 'f32',
  viewDir: 'vec3',
  cameraPos: 'vec3',
  tangent: 'vec4',
  uv1: 'vec2',
  localPos: 'vec3',
  vertexScalar: 'f32',
  sceneAO: 'f32',
  contactProximity: 'f32',
  rainShelter: 'f32',
});

const OP_SELF_COST = /* @__PURE__ */ Object.freeze({
  const: 0,
  input: 0,
  uniform: 0,
  swizzle: 0,
  construct: 1,
  splat: 0,
  add: 1,
  sub: 1,
  mul: 1,
  neg: 1,
  abs: 1,
  min: 1,
  max: 1,
  floor: 1,
  ceil: 1,
  round: 1,
  fract: 1,
  sign: 1,
  saturate: 1,
  step: 1,
  select: 1,
  lt: 1,
  le: 1,
  gt: 1,
  ge: 1,
  eq: 1,
  ne: 1,
  div: 2,
  clamp: 2,
  mix: 2,
  dot: 2,
  dpdx: 2,
  dpdy: 2,
  fwidth: 3,
  mod: 3,
  cross: 3,
  checker: 3,
  reflect: 3,
  smoothstep: 4,
  repeat: 4,
  sqrt: 4,
  sin: 4,
  cos: 4,
  tan: 5,
  asin: 6,
  acos: 6,
  atan: 5,
  atan2: 6,
  exp: 4,
  log: 4,
  pow: 6,
  length: 5,
  distance: 6,
  normalize: 6,
  sdfSphere: 5,
  sdfBox: 8,
  sdfCylinder: 9,
  sdfTorus: 9,
  sdfCapsule: 12,
  smoothUnion: 7,
  smoothSubtract: 7,
  smoothIntersect: 7,
  noise2D: 14,
  noise3D: 24,
  voronoi: 95,
  voronoi2D: 35,
  voronoi3Ext: 165,
  voronoi2Ext: 75,
});

let nextExprId = 1;

export function fmtFloat(n) {
  if (!Number.isFinite(n)) {
    throw new TypeError(`Field constant must be a finite number, got ${n}`);
  }
  if (Object.is(n, -0)) return '0.0';
  const s = String(Number(n.toPrecision(9)));
  if (s.includes('.') || s.includes('e') || s.includes('E')) return s;
  return s + '.0';
}

const MAX_F32 = 3.4028234e38;

function validateFiniteConst(v, label = 'Field constant') {
  const n = Number(v);
  if (!Number.isFinite(n)) {
    throw new TypeError(`${label} must be a finite number, got ${v}`);
  }
  if (Math.abs(n) > MAX_F32) {
    throw new RangeError(`${label} ${n} exceeds f32 range [-3.4e38, 3.4e38]`);
  }
  return Object.is(n, -0) ? 0 : n;
}

function computeSelfCost(op, value) {
  if (op === 'fbm') return (value?.octaves ?? 4) * 26;
  if (op === 'fbm2D') return (value?.octaves ?? 4) * 16;
  if (op === 'ridged') return (value?.octaves ?? 4) * 28;
  if (op === 'ridged2D') return (value?.octaves ?? 4) * 18;
  return OP_SELF_COST[op] ?? 1;
}

// Iterative deduplicated subgraph cost (safe on arbitrarily deep chains and heavy-sharing DAGs)
function computeSubgraphCost(root) {
  const seen = new Set();
  const stack = [root];
  let total = 0;
  while (stack.length > 0) {
    const n = stack.pop();
    if (seen.has(n.key)) continue;
    seen.add(n.key);
    total += n.selfCost;
    const args = n.args;
    for (let i = args.length - 1; i >= 0; i--) {
      const c = args[i];
      if (!seen.has(c.key)) stack.push(c);
    }
  }
  return total;
}

// Deterministic 128-bit structural fingerprint (O(1) size per node — prevents exponential key blowup on DAGs)
function hashStr128(str) {
  let h0 = 0x811c9dc5 | 0;
  let h1 = 0x9e3779b9 | 0;
  let h2 = 0x85ebca6b | 0;
  let h3 = 0xc2b2ae35 | 0;
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    h0 = Math.imul(h0 ^ c, 0x01000193);
    h1 = Math.imul(h1 ^ (c + i * 17), 0x85ebca6b);
    h2 = Math.imul(h2 ^ ((c << 5) ^ i), 0xc2b2ae35);
    h3 = Math.imul(h3 ^ (c * 31 + h0), 0x27d4eb2d);
  }
  // Final avalanche
  h0 = Math.imul(h0 ^ (h0 >>> 16), 0x85ebca6b) ^ h1;
  h1 = Math.imul(h1 ^ (h1 >>> 13), 0xc2b2ae35) ^ h2;
  h2 = Math.imul(h2 ^ (h2 >>> 16), 0x27d4eb2d) ^ h3;
  h3 = Math.imul(h3 ^ (h3 >>> 15), 0x01000193) ^ h0;
  const hex = (x) => (x >>> 0).toString(16).padStart(8, '0');
  return hex(h0) + hex(h1) + hex(h2) + hex(h3);
}

function fmtExactConstKey(n) {
  if (Object.is(n, -0)) return '0';
  return String(n);
}

function buildCanonicalKey(op, type, value, args) {
  let vPart = '';
  if (op === 'const') {
    vPart = Array.isArray(value)
      ? '[' + value.map(fmtExactConstKey).join(',') + ']'
      : (typeof value === 'boolean' ? String(value) : fmtExactConstKey(value));
    return `const<${type}>${vPart}`;
  } else if (op === 'input') {
    return `input<${type}>${value}`;
  } else if (op === 'uniform') {
    return `uniform<${type}>${value.name}`;
  } else if (op === 'swizzle') {
    vPart = String(value);
  } else if (op === 'fbm' || op === 'fbm2D' || op === 'ridged' || op === 'ridged2D') {
    vPart = `${value.octaves}:${fmtExactConstKey(value.lacunarity)}:${fmtExactConstKey(value.gain)}`;
  }
  const sig = `${op}<${type}>${vPart}(${args.map((a) => a.key).join(',')})`;
  return `${op}<${type}>#${hashStr128(sig)}`;
}

const SWIZZLE_INDEX = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3 };

function validateSwizzle(srcType, mask) {
  const width = TYPE_WIDTH[srcType];
  if (!width || srcType === 'f32' || srcType === 'bool') {
    throw new TypeError(`Cannot swizzle '${srcType}' with '.${mask}'`);
  }
  if (!mask || mask.length < 1 || mask.length > 4) {
    throw new TypeError(`Invalid swizzle mask '.${mask}'`);
  }
  for (let i = 0; i < mask.length; i++) {
    const idx = SWIZZLE_INDEX[mask[i]];
    if (idx === undefined || idx >= width) {
      throw new TypeError(`Swizzle component '${mask[i]}' out of bounds for '${srcType}'`);
    }
  }
  return mask.length === 1 ? 'f32' : `vec${mask.length}`;
}

export class Expr {
  constructor(op, type, args = [], value = null, meta = {}) {
    if (op === 'const' && type !== 'bool') {
      if (Array.isArray(value)) {
        value = value.map((v) => validateFiniteConst(v, `Field ${type} constant`));
      } else {
        value = validateFiniteConst(value, 'Field f32 constant');
      }
    }
    this.id = nextExprId++;
    this.op = op;
    this.type = type;
    this.args = args;
    this.value = value;
    this.selfCost = computeSelfCost(op, value);
    this.key = buildCanonicalKey(op, type, value, args);
    if (op === 'input') {
      this.isDynamic = DYNAMIC_INPUTS.has(value);
    } else if (op === 'uniform') {
      this.isDynamic = Boolean(value?.isDynamic ?? true);
    } else if (op === 'fwidth' || op === 'dpdx' || op === 'dpdy') {
      this.isDynamic = true;
    } else {
      let dyn = false;
      for (let i = 0; i < args.length; i++) {
        if (args[i].isDynamic) { dyn = true; break; }
      }
      this.isDynamic = dyn;
    }
    this.sourceTag = meta.sourceTag ?? null;
    this._estimatedCost = -1;
  }

  get estimatedCost() {
    if (this._estimatedCost < 0) {
      this._estimatedCost = computeSubgraphCost(this);
    }
    return this._estimatedCost;
  }

  [Symbol.toPrimitive](hint) {
    throw new TypeError(
      `Cannot coerce Field Expr (${this.type}) with JavaScript operators (${hint}). Use field methods like .add(), .sub(), .mul(), .div(), .sin(), .gt(), select().`
    );
  }

  // Attach SourceTag metadata (immutable clone preserving structural CSE key)
  tag(label, file = null, line = null) {
    let st;
    if (label && typeof label === 'object' && 'semanticId' in label) {
      st = { ...label, semanticId: String(label.semanticId), file: label.file != null ? String(label.file) : null };
    } else {
      st = makeSourceTag(String(label), { file: file != null ? String(file) : null, line, kind: 'field' });
    }
    return new Expr(this.op, this.type, this.args, this.value, { sourceTag: st });
  }

  swizzle(mask) {
    const outType = validateSwizzle(this.type, mask);
    return new Expr('swizzle', outType, [this], mask);
  }

  // --- Swizzle getters ---
  get x() { return this.swizzle('x'); }
  get y() { return this.swizzle('y'); }
  get z() { return this.swizzle('z'); }
  get w() { return this.swizzle('w'); }
  get r() { return this.swizzle('r'); }
  get g() { return this.swizzle('g'); }
  get b() { return this.swizzle('b'); }
  get a() { return this.swizzle('a'); }
  get xy() { return this.swizzle('xy'); }
  get xz() { return this.swizzle('xz'); }
  get yz() { return this.swizzle('yz'); }
  get yx() { return this.swizzle('yx'); }
  get zx() { return this.swizzle('zx'); }
  get zy() { return this.swizzle('zy'); }
  get zw() { return this.swizzle('zw'); }
  get rg() { return this.swizzle('rg'); }
  get rb() { return this.swizzle('rb'); }
  get gb() { return this.swizzle('gb'); }
  get xyz() { return this.swizzle('xyz'); }
  get rgb() { return this.swizzle('rgb'); }
  get xzy() { return this.swizzle('xzy'); }
  get yxz() { return this.swizzle('yxz'); }
  get yzx() { return this.swizzle('yzx'); }
  get zxy() { return this.swizzle('zxy'); }
  get zyx() { return this.swizzle('zyx'); }
  get xyzw() { return this.swizzle('xyzw'); }
  get rgba() { return this.swizzle('rgba'); }

  // --- Fluent arithmetic & math ops ---
  add(other) { return add(this, other); }
  sub(other) { return sub(this, other); }
  mul(other) { return mul(this, other); }
  div(other) { return div(this, other); }
  neg() { return neg(this); }
  mod(other) { return mod(this, other); }
  pow(exp) { return pow(this, exp); }
  sqrt() { return sqrt(this); }
  abs() { return abs(this); }
  min(other) { return min(this, other); }
  max(other) { return max(this, other); }
  clamp(lo, hi) { return clamp(this, lo, hi); }
  saturate() { return saturate(this); }
  mix(b, t) { return mix(this, b, t); }
  smoothstep(edge0, edge1) { return smoothstep(edge0, edge1, this); }
  step(edge) { return step(edge, this); }
  fract() { return fract(this); }
  floor() { return floor(this); }
  ceil() { return ceil(this); }
  round() { return round(this); }
  sign() { return sign(this); }
  sin() { return sin(this); }
  cos() { return cos(this); }
  tan() { return tan(this); }
  asin() { return asin(this); }
  acos() { return acos(this); }
  atan() { return atan(this); }
  atan2(x) { return atan2(this, x); }
  exp() { return exp(this); }
  log() { return log(this); }
  fwidth() { return fwidth(this); }
  dpdx() { return dpdx(this); }
  dpdy() { return dpdy(this); }

  // --- Fluent vector ops ---
  dot(other) { return dot(this, other); }
  cross(other) { return cross(this, other); }
  normalize() { return normalize(this); }
  length() { return length(this); }
  distance(other) { return distance(this, other); }
  reflect(n) { return reflect(this, n); }

  // --- Fluent comparisons & select ---
  lt(other) { return lt(this, other); }
  le(other) { return le(this, other); }
  gt(other) { return gt(this, other); }
  ge(other) { return ge(this, other); }
  eq(other) { return eq(this, other); }
  ne(other) { return ne(this, other); }
  select(a, b) { return select(this, a, b); }

  // --- Fluent procedural ops ---
  noise2D() { return noise2D(this); }
  noise3D() { return noise3D(this); }
  fbm(octaves = 4, lacunarity = 2.03, gain = 0.5) { return fbm(this, octaves, lacunarity, gain); }
  ridged(octaves = 4, lacunarity = 2.03, gain = 0.5) { return ridged(this, octaves, lacunarity, gain); }
  voronoi(opts) { return voronoi(this, opts); }
  voronoiEdge() { return voronoiEdge(this); }
  voronoiCell() { return voronoiCell(this); }
  checker() { return checker(this); }
  repeat(c) { return repeat(this, c); }
}

// --- Coercion & Promotion Helpers ---
export function asExpr(v) {
  if (v instanceof Expr) return v;
  if (v && v.__isFieldContext && v.pos instanceof Expr) return v.pos;
  if (typeof v === 'number') return float(v);
  if (typeof v === 'boolean') return new Expr('const', 'bool', [], v);
  if (typeof v === 'string') return color(v);
  if (Array.isArray(v)) {
    if (v.length === 2) return vec2(v[0], v[1]);
    if (v.length === 3) return vec3(v[0], v[1], v[2]);
    if (v.length === 4) return vec4(v[0], v[1], v[2], v[3]);
    throw new TypeError(`Cannot coerce array of length ${v.length} to Expr`);
  }
  throw new TypeError(`Cannot coerce value of type ${typeof v} to Expr`);
}

export function splatTo(expr, targetType) {
  const e = asExpr(expr);
  if (e.type === targetType) return e;
  if (e.type === 'f32' && (targetType === 'vec2' || targetType === 'vec3' || targetType === 'vec4')) {
    if (e.op === 'const') {
      const w = TYPE_WIDTH[targetType];
      return new Expr('const', targetType, [], new Array(w).fill(e.value));
    }
    return new Expr('splat', targetType, [e]);
  }
  throw new TypeError(`Cannot broadcast '${e.type}' to '${targetType}'`);
}

function commonType(a, b) {
  if (a === b) return a;
  if (a === 'f32' && b !== 'bool') return b;
  if (b === 'f32' && a !== 'bool') return a;
  throw new TypeError(`Incompatible field types '${a}' and '${b}'`);
}

function commonType3(a, b, c) {
  return commonType(commonType(a, b), c);
}

function ensureVec3Pos(p) {
  const e = asExpr(p);
  if (e.type === 'vec3') return e;
  if (e.type === 'vec2') return vec3(e, 0.0);
  if (e.type === 'f32') return vec3(e, 0.0, 0.0);
  if (e.type === 'vec4') return e.xyz;
  throw new TypeError(`Expected vec3 position, got '${e.type}'`);
}

function ensureVec2Pos(p) {
  const e = asExpr(p);
  if (e.type === 'vec2') return e;
  if (e.type === 'f32') return vec2(e, 0.0);
  if (e.type === 'vec3' || e.type === 'vec4') return e.xy;
  throw new TypeError(`Expected vec2 position, got '${e.type}'`);
}

function ensureFloat(v, label = 'argument') {
  const e = asExpr(v);
  if (e.type !== 'f32') {
    throw new TypeError(`Expected 'f32' for ${label}, got '${e.type}'`);
  }
  return e;
}

function ensureVecType(v, targetType, label = 'argument') {
  const e = asExpr(v);
  if (e.type === targetType) return e;
  if (e.type === 'f32') return splatTo(e, targetType);
  throw new TypeError(`Expected '${targetType}' for ${label}, got '${e.type}'`);
}

// --- Constructors ---
export function float(v) {
  if (v instanceof Expr) {
    if (v.type !== 'f32') throw new TypeError(`float() expects f32, got '${v.type}'`);
    return v;
  }
  return new Expr('const', 'f32', [], validateFiniteConst(v, 'float()'));
}

function buildVec(targetType, width, rawArgs) {
  if (rawArgs.length === 1) {
    const a = rawArgs[0];
    if (Array.isArray(a)) return buildVec(targetType, width, a);
    const e = asExpr(a);
    if (e.type === targetType) return e;
    if (e.type === 'f32') return splatTo(e, targetType);
    throw new TypeError(`${targetType}() cannot construct from single '${e.type}'`);
  }
  const parts = rawArgs.map(asExpr);
  let sumW = 0;
  let allConst = true;
  const constVals = [];
  for (const p of parts) {
    const w = TYPE_WIDTH[p.type];
    if (!w || p.type === 'bool') {
      throw new TypeError(`${targetType}() does not accept '${p.type}'`);
    }
    sumW += w;
    if (p.op === 'const') {
      if (Array.isArray(p.value)) constVals.push(...p.value);
      else constVals.push(p.value);
    } else {
      allConst = false;
    }
  }
  if (sumW !== width) {
    throw new TypeError(`${targetType}() expects ${width} scalar components, got ${sumW}`);
  }
  if (allConst) {
    return new Expr('const', targetType, [], constVals);
  }
  return new Expr('construct', targetType, parts);
}

export function vec2(...args) { return buildVec('vec2', 2, args); }
export function vec3(...args) { return buildVec('vec3', 3, args); }
export function vec4(...args) { return buildVec('vec4', 4, args); }

/**
 * A colour, as linear vec3. A string, a number or an array of numbers follows the engine's one colour rule
 * (parseColorLinear in core). Three arguments, or an array holding expressions, are the linear channels.
 */
export function color(value, g, b) {
  if (b !== undefined) return vec3(value, g, b);
  if (value instanceof Expr) {
    if (value.type === 'vec3') return value;
    if (value.type === 'vec4') return value.rgb;
    if (value.type === 'f32') return splatTo(value, 'vec3');
    throw new TypeError(`color() cannot convert '${value.type}' to vec3`);
  }
  if (Array.isArray(value) && value.some((v) => v instanceof Expr)) return vec3(value[0], value[1], value[2]);
  const rgb = parseColorLinear(value, null, 'color()');
  if (!rgb) throw new TypeError(`color() cannot read ${typeof value === 'string' ? `"${value}"` : String(value)} as a colour. Use '#rrggbb', a CSS name, or linear [r, g, b].`);
  return new Expr('const', 'vec3', [], rgb);
}

const VALID_IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

// --- Built-in Inputs & Custom Uniforms ---
export function input(name, type = INPUT_TYPES[name]) {
  const key = String(name);
  if (!(key in INPUT_TYPES)) {
    throw new TypeError(
      `Unknown built-in field input "${key}". Valid inputs: ${Object.keys(INPUT_TYPES).join(', ')}. Use uniform("${key}", type, defaultValue) for custom parameters.`
    );
  }
  const expectedType = INPUT_TYPES[key];
  if (type !== undefined && type !== expectedType) {
    throw new TypeError(`Built-in field input "${key}" has type "${expectedType}", got "${type}"`);
  }
  return new Expr('input', expectedType, [], key);
}

export function uniform(name, type = 'f32', defaultValue = null, opts = {}) {
  if (typeof name !== 'string' || !VALID_IDENT_RE.test(name)) {
    throw new TypeError(
      `Invalid uniform name "${name}": must be an identifier matching /^[A-Za-z_][A-Za-z0-9_]*$/`
    );
  }
  // Support 2-arg shorthand uniform(name, defaultValue) when 2nd arg is a number or array
  if (typeof type === 'number' && defaultValue === null) {
    defaultValue = type;
    type = 'f32';
  } else if (Array.isArray(type) && defaultValue === null) {
    const len = type.length;
    if (len < 2 || len > 4) {
      throw new TypeError(`Invalid uniform "${name}" default array length ${len}; expected 2, 3, or 4`);
    }
    defaultValue = type;
    type = `vec${len}`;
  }
  if (!TYPE_WIDTH[type]) throw new TypeError(`Invalid uniform type '${type}'`);
  const w = TYPE_WIDTH[type];
  let def;
  if (type === 'bool') {
    def = Boolean(defaultValue ?? false);
  } else if (type === 'f32') {
    if (defaultValue === null || defaultValue === undefined) {
      def = 0;
    } else if (typeof defaultValue !== 'number') {
      throw new TypeError(`Uniform "${name}" of type f32 expects a finite number default, got ${typeof defaultValue}`);
    } else {
      def = validateFiniteConst(defaultValue, `uniform("${name}") default`);
    }
  } else {
    if (defaultValue === null || defaultValue === undefined) {
      def = new Array(w).fill(0);
    } else if (typeof defaultValue === 'number') {
      const v = validateFiniteConst(defaultValue, `uniform("${name}") default`);
      def = new Array(w).fill(v);
    } else if (Array.isArray(defaultValue) && defaultValue.length === w) {
      def = defaultValue.map((v, idx) => validateFiniteConst(v, `uniform("${name}") default[${idx}]`));
    } else {
      throw new TypeError(`Uniform "${name}" of type ${type} expects an array of length ${w} (or scalar), got ${JSON.stringify(defaultValue)}`);
    }
  }
  return new Expr('uniform', type, [], {
    name,
    defaultValue: def,
    isDynamic: opts?.isDynamic ?? (opts?.static ? false : true),
  });
}

export const pos = /* @__PURE__ */ input('pos', 'vec3');
export const position = pos;
export const normal = /* @__PURE__ */ input('normal', 'vec3');
export const uv = /* @__PURE__ */ input('uv', 'vec2');
export const time = /* @__PURE__ */ input('time', 'f32');
export const curvature = /* @__PURE__ */ input('curvature', 'f32');
export const cavity = /* @__PURE__ */ input('cavity', 'f32');
export const thickness = /* @__PURE__ */ input('thickness', 'f32');
export const viewDir = /* @__PURE__ */ input('viewDir', 'vec3');
export const cameraPos = /* @__PURE__ */ input('cameraPos', 'vec3');
export const tangent = /* @__PURE__ */ input('tangent', 'vec4');
export const worldTan = tangent;
export const uv1 = /* @__PURE__ */ input('uv1', 'vec2');
export const localPos = /* @__PURE__ */ input('localPos', 'vec3');
export const vertexScalar = /* @__PURE__ */ input('vertexScalar', 'f32');
export const sceneAO = /* @__PURE__ */ input('sceneAO', 'f32');
export const contactProximity = /* @__PURE__ */ input('contactProximity', 'f32');
export const rainShelter = /* @__PURE__ */ input('rainShelter', 'f32');

export function tag(expr, label, file = null, line = null) {
  return asExpr(expr).tag(label, file, line);
}

// --- Arithmetic & Math Ops (with strict WGSL/GLSL-safe type promotion) ---
function binarySameType(op, aRaw, bRaw) {
  const a = asExpr(aRaw);
  const b = asExpr(bRaw);
  const t = commonType(a.type, b.type);
  return new Expr(op, t, [splatTo(a, t), splatTo(b, t)]);
}

function unarySameType(op, aRaw) {
  const a = asExpr(aRaw);
  if (a.type === 'bool') throw new TypeError(`${op}() does not accept bool`);
  return new Expr(op, a.type, [a]);
}

export function add(a, b) { return binarySameType('add', a, b); }
export function sub(a, b) { return binarySameType('sub', a, b); }
export function mul(a, b) {
  const ea = asExpr(a);
  const eb = asExpr(b);
  const t = commonType(ea.type, eb.type);
  // WGSL & GLSL natively allow vecN * f32 and f32 * vecN; keep scalar when multiplying for cleaner code.
  return new Expr('mul', t, [ea, eb]);
}
export function div(a, b) {
  const ea = asExpr(a);
  const eb = asExpr(b);
  const t = commonType(ea.type, eb.type);
  // In WGSL, f32 / vecN is ILLEGAL, so splat numerator to match denominator!
  // vecN / f32 is valid in both WGSL & GLSL.
  if (ea.type === 'f32' && eb.type !== 'f32') {
    return new Expr('div', t, [splatTo(ea, t), eb]);
  }
  return new Expr('div', t, [ea, eb]);
}
export function neg(a) { return unarySameType('neg', a); }
export function mod(a, b) { return binarySameType('mod', a, b); }
export function pow(a, b) { return binarySameType('pow', a, b); }
export function sqrt(a) { return unarySameType('sqrt', a); }
export function abs(a) { return unarySameType('abs', a); }
export function min(a, b) { return binarySameType('min', a, b); }
export function max(a, b) { return binarySameType('max', a, b); }

export function clamp(x, lo, hi) {
  const ex = asExpr(x);
  const elo = asExpr(lo);
  const ehi = asExpr(hi);
  const t = commonType3(ex.type, elo.type, ehi.type);
  return new Expr('clamp', t, [splatTo(ex, t), splatTo(elo, t), splatTo(ehi, t)]);
}

export function saturate(x) { return unarySameType('saturate', x); }

export function mix(a, b, t) {
  const ea = asExpr(a);
  const eb = asExpr(b);
  const et = asExpr(t);
  const outType = commonType3(ea.type, eb.type, et.type);
  // Both WGSL and GLSL allow mix(vecN, vecN, f32) and mix(vecN, vecN, vecN).
  return new Expr('mix', outType, [
    splatTo(ea, outType),
    splatTo(eb, outType),
    et.type === 'f32' ? et : splatTo(et, outType),
  ]);
}

export function smoothstep(edge0, edge1, x) {
  const e0 = asExpr(edge0);
  const e1 = asExpr(edge1);
  const ex = asExpr(x);
  const t = commonType3(e0.type, e1.type, ex.type);
  return new Expr('smoothstep', t, [splatTo(e0, t), splatTo(e1, t), splatTo(ex, t)]);
}

export function step(edge, x) { return binarySameType('step', edge, x); }
export function fract(x) { return unarySameType('fract', x); }
export function floor(x) { return unarySameType('floor', x); }
export function ceil(x) { return unarySameType('ceil', x); }
export function round(x) { return unarySameType('round', x); }
export function sign(x) { return unarySameType('sign', x); }
export function sin(x) { return unarySameType('sin', x); }
export function cos(x) { return unarySameType('cos', x); }
export function tan(x) { return unarySameType('tan', x); }
export function asin(x) { return unarySameType('asin', x); }
export function acos(x) { return unarySameType('acos', x); }
export function atan(x) { return unarySameType('atan', x); }
export function atan2(y, x) { return binarySameType('atan2', y, x); }
export function exp(x) { return unarySameType('exp', x); }
export function log(x) { return unarySameType('log', x); }
export function fwidth(x) { return unarySameType('fwidth', x); }
export function dpdx(x) { return unarySameType('dpdx', x); }
export function dpdy(x) { return unarySameType('dpdy', x); }

// --- Vector Ops ---
export function dot(a, b) {
  const ea = asExpr(a);
  const eb = asExpr(b);
  if (ea.type !== eb.type || ea.type === 'f32' || ea.type === 'bool') {
    throw new TypeError(`dot() expects matching vector types, got '${ea.type}' and '${eb.type}'`);
  }
  return new Expr('dot', 'f32', [ea, eb]);
}

export function cross(a, b) {
  const ea = asExpr(a);
  const eb = asExpr(b);
  if (ea.type !== 'vec3' || eb.type !== 'vec3') {
    throw new TypeError(`cross() expects two vec3 operands, got '${ea.type}' and '${eb.type}'`);
  }
  return new Expr('cross', 'vec3', [ea, eb]);
}

export function normalize(a) {
  const ea = asExpr(a);
  if (ea.type === 'f32' || ea.type === 'bool') {
    throw new TypeError(`normalize() expects a vector type, got '${ea.type}'`);
  }
  return new Expr('normalize', ea.type, [ea]);
}

export function length(a) {
  const ea = asExpr(a);
  if (ea.type === 'bool') throw new TypeError(`length() does not accept bool`);
  return new Expr('length', 'f32', [ea]);
}

export function distance(a, b) {
  const ea = asExpr(a);
  const eb = asExpr(b);
  const t = commonType(ea.type, eb.type);
  return new Expr('distance', 'f32', [splatTo(ea, t), splatTo(eb, t)]);
}

export function reflect(i, n) {
  const ei = asExpr(i);
  const en = asExpr(n);
  if (ei.type !== en.type || ei.type === 'f32' || ei.type === 'bool') {
    throw new TypeError(`reflect() expects matching vector types, got '${ei.type}' and '${en.type}'`);
  }
  return new Expr('reflect', ei.type, [ei, en]);
}

// --- Comparisons & Selection ---
function compareOp(op, a, b) {
  const ea = ensureFloat(a, `${op} lhs`);
  const eb = ensureFloat(b, `${op} rhs`);
  return new Expr(op, 'bool', [ea, eb]);
}

export function lt(a, b) { return compareOp('lt', a, b); }
export function le(a, b) { return compareOp('le', a, b); }
export function gt(a, b) { return compareOp('gt', a, b); }
export function ge(a, b) { return compareOp('ge', a, b); }
export function eq(a, b) { return compareOp('eq', a, b); }
export function ne(a, b) { return compareOp('ne', a, b); }

export function select(cond, a, b) {
  const ec = asExpr(cond);
  if (ec.type !== 'bool' && ec.type !== 'f32') {
    throw new TypeError(`select() condition must be 'bool' or 'f32', got '${ec.type}'`);
  }
  const ea = asExpr(a);
  const eb = asExpr(b);
  const t = commonType(ea.type, eb.type);
  return new Expr('select', t, [ec, splatTo(ea, t), splatTo(eb, t)]);
}

// --- Procedural Math Ops ---
export function noise2D(p) {
  return new Expr('noise2D', 'f32', [ensureVec2Pos(p)]);
}

export function noise3D(p) {
  return new Expr('noise3D', 'f32', [ensureVec3Pos(p)]);
}

export function noise(p) {
  const e = asExpr(p);
  if (e.type === 'vec2') return noise2D(e);
  return noise3D(e);
}

const FBM_OPTION_KEYS = /* @__PURE__ */ new Set(['octaves', 'lacunarity', 'gain']);

function parseFractalOpts(opName, octaves, lacunarity, gain) {
  let oct = octaves, lac = lacunarity, g = gain;
  if (octaves !== null && typeof octaves === 'object' && !(octaves instanceof Expr)) {
    for (const k of Object.keys(octaves)) {
      if (!FBM_OPTION_KEYS.has(k)) {
        throw new TypeError(
          `Unknown ${opName}() option "${k}". Valid options: octaves, lacunarity, gain`
        );
      }
    }
    oct = 'octaves' in octaves ? octaves.octaves : 4;
    lac = 'lacunarity' in octaves ? octaves.lacunarity : 2.03;
    g = 'gain' in octaves ? octaves.gain : 0.5;
  }
  if (oct instanceof Expr || lac instanceof Expr || g instanceof Expr) {
    throw new TypeError(`${opName}() octaves, lacunarity, and gain must be constant numbers, not Field Expr`);
  }
  if (typeof oct !== 'number' || !Number.isInteger(oct) || oct < 1 || oct > 12) {
    throw new RangeError(`${opName}() octaves must be an integer between 1 and 12, got ${oct}`);
  }
  if (typeof lac !== 'number' || !Number.isFinite(lac) || Math.abs(lac) > MAX_F32) {
    throw new RangeError(`${opName}() lacunarity must be a finite number, got ${lac}`);
  }
  if (typeof g !== 'number' || !Number.isFinite(g) || Math.abs(g) > MAX_F32) {
    throw new RangeError(`${opName}() gain must be a finite number, got ${g}`);
  }
  return { octaves: oct, lacunarity: Object.is(lac, -0) ? 0 : lac, gain: Object.is(g, -0) ? 0 : g };
}

export function fbm(p, octaves = 4, lacunarity = 2.03, gain = 0.5) {
  const opts = parseFractalOpts('fbm', octaves, lacunarity, gain);
  const e = asExpr(p);
  if (e.type === 'vec2') return new Expr('fbm2D', 'f32', [e], opts);
  return new Expr('fbm', 'f32', [ensureVec3Pos(e)], opts);
}

export function ridged(p, octaves = 4, lacunarity = 2.03, gain = 0.5) {
  const opts = parseFractalOpts('ridged', octaves, lacunarity, gain);
  const e = asExpr(p);
  if (e.type === 'vec2') return new Expr('ridged2D', 'f32', [e], opts);
  return new Expr('ridged', 'f32', [ensureVec3Pos(e)], opts);
}

function parseVoronoiMode(opts) {
  if (opts === undefined || opts === null) return 'f1';
  let raw = opts;
  if (typeof opts === 'object' && !(opts instanceof Expr)) {
    raw = opts.mode ?? 'f1';
  }
  const mode = String(raw).toLowerCase();
  if (mode === 'f1') return 'f1';
  if (mode === 'edge' || mode === 'f2-f1') return 'edge';
  if (mode === 'id' || mode === 'cell') return 'id';
  if (mode === 'all' || mode === 'vec3') return 'all';
  throw new TypeError(`Unknown voronoi() mode "${raw}". Valid modes: 'f1', 'edge', 'f2-f1', 'id', 'all', 'vec3'`);
}

export function voronoi(p, opts) {
  const e = asExpr(p);
  const mode = parseVoronoiMode(opts);
  const is2D = e.type === 'vec2';
  if (mode === 'f1') {
    return is2D ? new Expr('voronoi2D', 'f32', [e]) : new Expr('voronoi', 'f32', [ensureVec3Pos(e)]);
  }
  const ext = is2D ? new Expr('voronoi2Ext', 'vec3', [e]) : new Expr('voronoi3Ext', 'vec3', [ensureVec3Pos(e)]);
  if (mode === 'edge') return ext.y;
  if (mode === 'id') return ext.z;
  return ext;
}

export function voronoi2D(p, opts) {
  return voronoi(ensureVec2Pos(p), opts);
}

export function voronoiEdge(p) {
  return voronoi(p, 'edge');
}

export function voronoiCell(p) {
  return voronoi(p, 'id');
}

export function checker(p) {
  return new Expr('checker', 'f32', [ensureVec3Pos(p)]);
}

// --- SDF Ops ---
export function sdfSphere(p, r = 1.0) {
  return new Expr('sdfSphere', 'f32', [ensureVec3Pos(p), ensureFloat(r, 'sdfSphere radius')]);
}

export function sdfBox(p, b = [0.5, 0.5, 0.5]) {
  return new Expr('sdfBox', 'f32', [ensureVec3Pos(p), ensureVecType(b, 'vec3', 'sdfBox half-extents')]);
}

export function sdfCylinder(p, r = 0.5, h = 1.0) {
  return new Expr('sdfCylinder', 'f32', [
    ensureVec3Pos(p),
    ensureFloat(r, 'sdfCylinder radius'),
    ensureFloat(h, 'sdfCylinder half-height'),
  ]);
}

export function sdfTorus(p, t = [0.75, 0.25], minorR = undefined) {
  const torusRadii = minorR !== undefined ? vec2(t, minorR) : ensureVecType(t, 'vec2', 'sdfTorus radii');
  return new Expr('sdfTorus', 'f32', [ensureVec3Pos(p), torusRadii]);
}

export function sdfCapsule(p, a = [0, -0.5, 0], b = [0, 0.5, 0], r = 0.25) {
  return new Expr('sdfCapsule', 'f32', [
    ensureVec3Pos(p),
    ensureVecType(a, 'vec3', 'sdfCapsule point a'),
    ensureVecType(b, 'vec3', 'sdfCapsule point b'),
    ensureFloat(r, 'sdfCapsule radius'),
  ]);
}

export function smoothUnion(a, b, k = 0.1) {
  return new Expr('smoothUnion', 'f32', [
    ensureFloat(a, 'smoothUnion a'),
    ensureFloat(b, 'smoothUnion b'),
    ensureFloat(k, 'smoothUnion k'),
  ]);
}

export function smoothSubtract(a, b, k = 0.1) {
  return new Expr('smoothSubtract', 'f32', [
    ensureFloat(a, 'smoothSubtract a'),
    ensureFloat(b, 'smoothSubtract b'),
    ensureFloat(k, 'smoothSubtract k'),
  ]);
}

export function smoothIntersect(a, b, k = 0.1) {
  return new Expr('smoothIntersect', 'f32', [
    ensureFloat(a, 'smoothIntersect a'),
    ensureFloat(b, 'smoothIntersect b'),
    ensureFloat(k, 'smoothIntersect k'),
  ]);
}

export function repeat(p, c) {
  return new Expr('repeat', 'vec3', [ensureVec3Pos(p), ensureVecType(c, 'vec3', 'repeat period')]);
}

// --- Material & Root Normalization ---
export const MATERIAL_CHANNELS = /* @__PURE__ */ Object.freeze({
  color: { type: 'vec3', defaultExpr: () => new Expr('const', 'vec3', [], [0.8, 0.8, 0.8]) },
  roughness: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.5) },
  metallic: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.0) },
  height: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.0) },
  emissive: { type: 'vec3', defaultExpr: () => new Expr('const', 'vec3', [], [0.0, 0.0, 0.0]) },
  clearcoat: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.0) },
});

export const OPTIONAL_MATERIAL_CHANNELS = /* @__PURE__ */ Object.freeze({
  ao: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 1.0) },
  sheen: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.0) },
  transmission: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.0) },
  thickness: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 1.0) },
  clearcoatRoughness: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.15) },
  clearcoatIor: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 1.5) },
  clearcoatNormal: { type: 'vec3', defaultExpr: () => new Expr('const', 'vec3', [], [0.0, 0.0, 1.0]) },
  specular: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 1.0) },
  sheenColor: { type: 'vec3', defaultExpr: () => new Expr('const', 'vec3', [], [0.0, 0.0, 0.0]) },
  sheenRoughness: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.5) },
  sss: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.0) },
  normal: { type: 'vec3', defaultExpr: () => new Expr('const', 'vec3', [], [0.0, 0.0, 1.0]) },
});

export const MATERIAL_CHANNEL_TYPES = /* @__PURE__ */ Object.freeze({
  color: 'vec3', roughness: 'f32', metallic: 'f32', height: 'f32', emissive: 'vec3', clearcoat: 'f32',
  ao: 'f32', sheen: 'f32', transmission: 'f32', thickness: 'f32',
  clearcoatRoughness: 'f32', clearcoatIor: 'f32', clearcoatNormal: 'vec3',
  specular: 'f32', sheenColor: 'vec3', sheenRoughness: 'f32', sss: 'f32', normal: 'vec3',
});

// Other words people use for a channel.
const CHANNEL_SUGGESTIONS = {
  emission: 'emissive', emissiveColor: 'emissive', metal: 'metallic',
  bump: 'height', displacement: 'height', coat: 'clearcoat',
};

/** Whether a builder returned a material ({ color, roughness, ... }) rather than one expression. */
export function isMaterialOutput(obj) {
  return Boolean(obj) && typeof obj === 'object' && !Array.isArray(obj) && !(obj instanceof Expr) && !obj.__isFieldContext;
}

export function guardNormalExpr(v, normalSpace = 'tangent') {
  if (v instanceof Expr && v._g4GuardedNormal === normalSpace) return v;
  const n = ensureVecType(v, 'vec3', 'material.normal');
  const isWorld = normalSpace === 'world';
  const eps = isWorld ? 1e-8 : 1e-12;
  const fallback = isWorld ? normal : new Expr('const', 'vec3', [], [0.0, 0.0, 1.0]);
  let out;
  if (n.op === 'const' && Array.isArray(n.value)) {
    out = n.value[0] ** 2 + n.value[1] ** 2 + n.value[2] ** 2 > eps ? n : fallback;
  } else {
    out = select(gt(dot(n, n), float(eps)), n, fallback);
  }
  out._g4GuardedNormal = normalSpace;
  return out;
}

export function normalizeMaterialChannels(raw, opts = {}) {
  const normalSpace = opts?.normalSpace === 'world' ? 'world' : 'tangent';
  for (const key of Object.keys(raw)) {
    if (key === 'normalSpace' || key === 'heightUnits' || key === 'bandLimit' || key === 'relief' || Object.hasOwn(MATERIAL_CHANNELS, key) || Object.hasOwn(OPTIONAL_MATERIAL_CHANNELS, key) || MATERIAL_KEYS.has(key)) continue;
    const old = CHANNEL_SUGGESTIONS[key] ?? REMOVED_MATERIAL_KEYS[key];
    const hint = old ? (old.includes(' ') ? ` ${old}` : ` Use "${old}".`) : didYouMean(key, [...Object.keys(MATERIAL_CHANNELS), ...Object.keys(OPTIONAL_MATERIAL_CHANNELS), ...MATERIAL_KEYS]);
    throw new TypeError(`Unknown material channel "${key}".${hint} Channels: ${Object.keys(MATERIAL_CHANNELS).join(', ')}.`);
  }
  const out = {};
  for (const [ch, spec] of Object.entries(MATERIAL_CHANNELS)) {
    const val = raw[ch];
    if (val == null) out[ch] = spec.defaultExpr();
    else if (spec.type === 'vec3') {
      out[ch] = color(val);
      if (ch === 'color' && out[ch].op === 'const') warnAboveWhite(out[ch].value, val, 'defineMaterial color');
    } else out[ch] = ensureFloat(val, `material.${ch}`);
  }
  for (const [ch, spec] of Object.entries(OPTIONAL_MATERIAL_CHANNELS)) {
    const val = raw[ch];
    if (val != null) out[ch] = spec.type === 'vec3' ? ((ch === 'normal' || ch === 'clearcoatNormal') ? guardNormalExpr(val, normalSpace) : color(val)) : ensureFloat(val, `material.${ch}`);
  }
  if (raw.opacity instanceof Expr) out.opacity = ensureFloat(raw.opacity, 'material.opacity');
  return out;
}

/** The `// @tag` line written above a tagged expression, or null. Anything that could end or extend the comment is dropped. */
export function tagComment(tags) {
  if (!tags?.length) return null;
  const clean = (s) => String(s ?? '').replace(/[\p{C}\p{Zl}\p{Zp}\\]+/gu, ' ');
  return `  // @tag ${tags.map((t) => clean(t.semanticId) + (t.file ? ` (${clean(t.file)}${t.line != null ? `:${clean(t.line)}` : ''})` : '')).join(', ')}`;
}

// --- Shared DAG Analyzer, CSE Planner, Helper Tree-Shaker, & Static Hoist Detector ---
function addHelperDeps(usedHelpers, node, isConstExpr) {
  const { op, type } = node;
  switch (op) {
    case 'mod':
      usedHelpers.add(`mod_${type}`);
      break;
    case 'pow': {
      const expArg = node.args[1];
      if (expArg && expArg.op === 'const') {
        const isAllVal = (v) => Array.isArray(expArg.value) ? expArg.value.every((x) => x === v) : expArg.value === v;
        if (isAllVal(2)) { usedHelpers.add(`pow2_${type}`); break; }
        if (isAllVal(3)) { usedHelpers.add(`pow3_${type}`); break; }
      }
      usedHelpers.add('pow_f32');
      if (type !== 'f32') usedHelpers.add(`pow_${type}`);
      break;
    }
    case 'normalize':
      usedHelpers.add(`normalize_${type}`);
      break;
    case 'smoothstep':
      usedHelpers.add('smoothstep_f32');
      if (type !== 'f32') usedHelpers.add(`smoothstep_${type}`);
      break;
    case 'atan2':
      usedHelpers.add('atan2_f32');
      if (type !== 'f32') usedHelpers.add(`atan2_${type}`);
      break;
    case 'div':
    case 'sqrt':
    case 'log':
    case 'asin':
    case 'acos':
      if (isConstExpr) usedHelpers.add(`${op}_${type}`);
      break;
    case 'noise2D':
      usedHelpers.add('pcg2d');
      usedHelpers.add('hash_lat2');
      usedHelpers.add('grad2_vec');
      usedHelpers.add('noise2d');
      break;
    case 'noise3D':
      usedHelpers.add('pcg3d');
      usedHelpers.add('hash_lat');
      usedHelpers.add('grad3');
      usedHelpers.add('noise3d');
      break;
    case 'fbm':
      usedHelpers.add('pcg3d');
      usedHelpers.add('hash_lat');
      usedHelpers.add('grad3');
      usedHelpers.add('noise3d');
      usedHelpers.add(`fbm_${node.value.octaves}`);
      break;
    case 'fbm2D':
      usedHelpers.add('pcg2d');
      usedHelpers.add('hash_lat2');
      usedHelpers.add('grad2_vec');
      usedHelpers.add('noise2d');
      usedHelpers.add(`fbm2d_${node.value.octaves}`);
      break;
    case 'ridged':
      usedHelpers.add('pcg3d');
      usedHelpers.add('hash_lat');
      usedHelpers.add('grad3');
      usedHelpers.add('noise3d');
      usedHelpers.add(`ridged_${node.value.octaves}`);
      break;
    case 'ridged2D':
      usedHelpers.add('pcg2d');
      usedHelpers.add('hash_lat2');
      usedHelpers.add('grad2_vec');
      usedHelpers.add('noise2d');
      usedHelpers.add(`ridged2d_${node.value.octaves}`);
      break;
    case 'voronoi':
      usedHelpers.add('pcg3d');
      usedHelpers.add('hash33');
      usedHelpers.add('voronoi');
      break;
    case 'voronoi2D':
      usedHelpers.add('pcg2d');
      usedHelpers.add('hash22');
      usedHelpers.add('voronoi2d');
      break;
    case 'voronoi3Ext':
      usedHelpers.add('pcg3d');
      usedHelpers.add('hash33');
      usedHelpers.add('hash3');
      usedHelpers.add('voronoi3_ext');
      break;
    case 'voronoi2Ext':
      usedHelpers.add('pcg2d');
      usedHelpers.add('hash22');
      usedHelpers.add('hash2');
      usedHelpers.add('voronoi2_ext');
      break;
    case 'checker':
      usedHelpers.add('checker');
      break;
    case 'sdfSphere':
      usedHelpers.add('sdf_sphere');
      break;
    case 'sdfBox':
      usedHelpers.add('sdf_box');
      break;
    case 'sdfCylinder':
      usedHelpers.add('sdf_cylinder');
      break;
    case 'sdfTorus':
      usedHelpers.add('sdf_torus');
      break;
    case 'sdfCapsule':
      usedHelpers.add('sdf_capsule');
      break;
    case 'smoothUnion':
      usedHelpers.add('smooth_union');
      break;
    case 'smoothSubtract':
      usedHelpers.add('smooth_subtract');
      break;
    case 'smoothIntersect':
      usedHelpers.add('smooth_intersect');
      break;
    case 'repeat':
      usedHelpers.add('repeat');
      break;
    default:
      break;
  }
}

function uniformDefaultsEqual(a, b) {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) return false;
    }
    return true;
  }
  return false;
}

export function analyzeFieldGraph(exprOrMaterial, opts = {}) {
  const hoistThreshold = opts.hoistThreshold ?? 20;
  const isMaterial = isMaterialOutput(exprOrMaterial);
  const channels = isMaterial ? normalizeMaterialChannels(exprOrMaterial, opts) : null;
  const rootEntries = isMaterial
    ? Object.entries(channels).map(([name, expr]) => ({ name, expr }))
    : [{ name: null, expr: asExpr(exprOrMaterial) }];

  const keyToNode = new Map();
  const keyToTags = new Map();
  const refCounts = new Map();
  const parents = new Map();
  const topoNodes = [];
  const usedHelpers = new Set();
  const usedInputs = new Set();
  const usedUniforms = new Map();
  const constExprKeys = new Set();
  const allTagsMap = new Map();
  let totalEdges = 0;

  const recordTag = (key, st) => {
    if (!st) return;
    let arr = keyToTags.get(key);
    if (!arr) { arr = []; keyToTags.set(key, arr); }
    const sig = `${st.semanticId}|${st.file ?? ''}|${st.line ?? ''}|${st.kind ?? ''}`;
    if (!arr.some((x) => `${x.semanticId}|${x.file ?? ''}|${x.line ?? ''}|${x.kind ?? ''}` === sig)) {
      arr.push(st);
    }
    if (!allTagsMap.has(sig)) allTagsMap.set(sig, st);
  };

  const addParent = (childKey, parentKey) => {
    let set = parents.get(childKey);
    if (!set) { set = new Set(); parents.set(childKey, set); }
    set.add(parentKey);
  };

  // Iterative post-order DFS with cycle detection (handles 10,000+ chains without stack overflow)
  const visitState = new Map(); // key -> 1 (on stack), 2 (done)
  const visitRoot = (rootNode, rootMarker) => {
    const stack = [{ node: rootNode, parentKey: rootMarker, childIdx: 0, entered: false }];
    while (stack.length > 0) {
      const frame = stack[stack.length - 1];
      const node = frame.node;
      const k = node.key;

      if (!frame.entered) {
        frame.entered = true;
        totalEdges++;
        refCounts.set(k, (refCounts.get(k) ?? 0) + 1);
        if (frame.parentKey !== null) addParent(k, frame.parentKey);
        if (node.sourceTag) recordTag(k, node.sourceTag);

        const st = visitState.get(k) ?? 0;
        if (st === 1) {
          throw new Error(`Cyclic field expression graph detected at op "${node.op}"`);
        }
        if (st === 2) {
          // Even for already-visited uniform keys, check conflicting defaultValue!
          if (node.op === 'uniform') {
            const prev = usedUniforms.get(node.value.name);
            if (prev && (prev.type !== node.type || !uniformDefaultsEqual(prev.defaultValue, node.value.defaultValue))) {
              throw new Error(
                `Conflicting uniform "${node.value.name}": declared as ${prev.type} (default ${JSON.stringify(prev.defaultValue)}) and ${node.type} (default ${JSON.stringify(node.value.defaultValue)})`
              );
            }
          }
          stack.pop();
          continue;
        }

        visitState.set(k, 1);
        keyToNode.set(k, node);
      }

      if (frame.childIdx < node.args.length) {
        const child = node.args[frame.childIdx++];
        stack.push({ node: child, parentKey: k, childIdx: 0, entered: false });
      } else {
        stack.pop();
        visitState.set(k, 2);

        if (node.op === 'input') usedInputs.add(node.value);
        if (node.op === 'uniform') {
          const prev = usedUniforms.get(node.value.name);
          if (prev) {
            if (prev.type !== node.type || !uniformDefaultsEqual(prev.defaultValue, node.value.defaultValue)) {
              throw new Error(
                `Conflicting uniform "${node.value.name}": declared as ${prev.type} (default ${JSON.stringify(prev.defaultValue)}) and ${node.type} (default ${JSON.stringify(node.value.defaultValue)})`
              );
            }
          } else {
            usedUniforms.set(node.value.name, {
              name: node.value.name,
              type: node.type,
              defaultValue: Array.isArray(node.value.defaultValue) ? [...node.value.defaultValue] : node.value.defaultValue,
              isDynamic: node.isDynamic,
            });
          }
        }
        const isConstExpr = node.op === 'const' || (
          node.op !== 'input' && node.op !== 'uniform' &&
          node.args.length > 0 && node.args.every((c) => constExprKeys.has(c.key))
        );
        if (isConstExpr) constExprKeys.add(k);
        addHelperDeps(usedHelpers, node, isConstExpr);
        topoNodes.push(node);
      }
    }
  };

  const rootKeys = new Map();
  for (const r of rootEntries) {
    const rootMarker = `__root:${r.name ?? 'value'}`;
    visitRoot(r.expr, rootMarker);
    const list = rootKeys.get(r.expr.key) ?? [];
    list.push(r.name);
    rootKeys.set(r.expr.key, list);
  }

  // Cost & dynamic summary + upper-bound subgraph cost bottom-up in O(V+E)
  let totalEstimatedCost = 0;
  let staticCost = 0;
  let dynamicCost = 0;
  let cseDeduplicatedCount = 0;
  const upperCost = new Map();

  for (const node of topoNodes) {
    totalEstimatedCost += node.selfCost;
    if (node.isDynamic) dynamicCost += node.selfCost;
    else staticCost += node.selfCost;
    const rc = refCounts.get(node.key) ?? 1;
    if (rc > 1 && node.op !== 'const' && node.op !== 'input' && node.op !== 'uniform') {
      cseDeduplicatedCount += (rc - 1);
    }
    let ub = node.selfCost;
    for (let i = 0; i < node.args.length; i++) {
      ub += upperCost.get(node.args[i].key) ?? 0;
    }
    upperCost.set(node.key, ub);
  }

  const isDynamic = rootEntries.some((r) => r.expr.isDynamic);

  // Iterative tag collection inside a node's subgraph (highest-cost/closest first)
  const collectSubgraphTags = (rootNode) => {
    const tags = [];
    const seenSig = new Set();
    const seenKeys = new Set();
    const stack = [rootNode];
    while (stack.length > 0) {
      const n = stack.pop();
      if (seenKeys.has(n.key)) continue;
      seenKeys.add(n.key);
      const local = keyToTags.get(n.key);
      if (local) {
        for (const st of local) {
          const sig = `${st.semanticId}|${st.file ?? ''}|${st.line ?? ''}|${st.kind ?? ''}`;
          if (!seenSig.has(sig)) {
            seenSig.add(sig);
            tags.push(st);
          }
        }
      }
      if (n.args.length > 0) {
        // Push lowest-cost first so highest-cost is popped first
        const sortedArgs = [...n.args].sort((a, b) => (upperCost.get(a.key) ?? 0) - (upperCost.get(b.key) ?? 0));
        for (const c of sortedArgs) {
          if (!seenKeys.has(c.key)) stack.push(c);
        }
      }
    }
    return tags;
  };

  // Identify maximal pure-static expensive sub-expressions (!isDynamic && exactSubgraphCost >= hoistThreshold)
  const hoistKeySet = new Set();
  const hoistCandidates = [];
  for (const node of topoNodes) {
    if (node.isDynamic) continue;
    if ((upperCost.get(node.key) ?? 0) < hoistThreshold) continue;
    const pSet = parents.get(node.key) ?? new Set();
    let isMaximal = false;
    const channelsMatched = [];
    for (const pk of pSet) {
      if (pk.startsWith('__root:')) {
        isMaximal = true;
        const chName = pk.slice(7);
        if (chName !== 'value') channelsMatched.push(chName);
      } else {
        const parentNode = keyToNode.get(pk);
        if (parentNode && parentNode.isDynamic) {
          isMaximal = true;
        }
      }
    }
    if (!isMaximal) continue;
    const exactCost = computeSubgraphCost(node);
    if (exactCost < hoistThreshold) continue;
    hoistKeySet.add(node.key);
    const subTags = collectSubgraphTags(node);
    hoistCandidates.push({
      id: `hoist_${hoistCandidates.length}`,
      key: node.key,
      tempVar: null, // populated below after CSE binding
      channel: channelsMatched.length === 1 ? channelsMatched[0] : (channelsMatched.length > 1 ? channelsMatched : null),
      type: node.type,
      op: node.op,
      estimatedCost: exactCost,
      isDynamic: false,
      bakeTarget: 'Texture2DArray',
      channelsRequired: TYPE_WIDTH[node.type] ?? 1,
      sourceTag: subTags[0] ?? null,
      sourceTags: subTags,
      reason: `Pure-static subgraph (cost ${exactCost} >= ${hoistThreshold}) — hoistable to GPU Texture2DArray`,
    });
  }

  // Decide which nodes become local CSE `tN` variables
  const boundVars = new Map();
  const depths = new Map();
  let varCounter = 0;

  for (const node of topoNodes) {
    let d = 0;
    for (const a of node.args) {
      const ad = boundVars.has(a.key) ? 0 : (depths.get(a.key) ?? 0);
      if (ad + 1 > d) d = ad + 1;
    }
    depths.set(node.key, d);

    const isLeaf = node.op === 'const' || node.op === 'input' || node.op === 'uniform';
    if (isLeaf) continue;

    const rc = refCounts.get(node.key) ?? 1;
    const hasTag = keyToTags.has(node.key);
    const shouldBind =
      rc >= 2 ||
      node.selfCost >= 7 ||
      hoistKeySet.has(node.key) ||
      hasTag ||
      d >= 4;

    if (shouldBind) {
      boundVars.set(node.key, `t${varCounter++}`);
    }
  }

  for (const hc of hoistCandidates) {
    hc.tempVar = boundVars.get(hc.key) ?? null;
  }

  const totalChannelsRequired = hoistCandidates.reduce((s, c) => s + c.channelsRequired, 0);
  const sourceTags = Array.from(allTagsMap.values());
  const hash = canonicalJsonHash({
    roots: rootEntries.map((r) => [r.name, r.expr.key]),
  });

  const optimizationReport = {
    totalEstimatedCost,
    staticCost,
    dynamicCost,
    isDynamic,
    cseDeduplicatedCount,
    uniqueNodeCount: topoNodes.length,
    totalEdgeCount: totalEdges,
    hoistThreshold,
    hoistCandidates,
    recommendedBakeSlices: Math.ceil(totalChannelsRequired / 4),
    sourceTags,
  };

  return {
    isMaterial,
    channels,
    rootEntries,
    topoNodes,
    keyToNode,
    keyToTags,
    refCounts,
    boundVars,
    usedHelpers,
    usedInputs,
    usedUniforms,
    constExprKeys,
    isDynamic,
    totalEstimatedCost,
    staticCost,
    dynamicCost,
    cseDeduplicatedCount,
    hoistCandidates,
    sourceTags,
    optimizationReport,
    hash,
  };
}

// --- Unified Builder Context (supports destructured ({ pos, fbm, ... }) and direct (p) => ... SDF callbacks) ---
function dual1or2(fn) {
  return function (a, b) {
    if (arguments.length === 1 && this && this.__isFieldContext) {
      return fn(this.pos, a);
    }
    return fn(a, b);
  };
}

function dual0or1(fn) {
  return function (a) {
    if (arguments.length === 0 && this && this.__isFieldContext) {
      return fn(this.pos);
    }
    return fn(a);
  };
}

export function createBuilderContext() {
  const ctx = {
    __isFieldContext: true,
    // Inputs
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
    // Constructors
    float,
    vec2,
    vec3,
    vec4,
    color,
    srgbToLinear,
    linearToSrgb,
    // Tagging
    tag,
    // Arithmetic & Math
    add: dual1or2(add),
    sub: dual1or2(sub),
    mul: dual1or2(mul),
    div: dual1or2(div),
    neg: dual0or1(neg),
    mod: dual1or2(mod),
    pow: dual1or2(pow),
    sqrt: dual0or1(sqrt),
    abs: dual0or1(abs),
    min: dual1or2(min),
    max: dual1or2(max),
    clamp,
    saturate: dual0or1(saturate),
    mix,
    smoothstep,
    step,
    fract: dual0or1(fract),
    floor: dual0or1(floor),
    ceil: dual0or1(ceil),
    round: dual0or1(round),
    sign: dual0or1(sign),
    sin: dual0or1(sin),
    cos: dual0or1(cos),
    tan: dual0or1(tan),
    asin: dual0or1(asin),
    acos: dual0or1(acos),
    atan: dual0or1(atan),
    atan2,
    exp: dual0or1(exp),
    log: dual0or1(log),
    // Vector
    dot: dual1or2(dot),
    cross: dual1or2(cross),
    normalize: dual0or1(normalize),
    length: dual0or1(length),
    distance: dual1or2(distance),
    reflect: dual1or2(reflect),
    // Comparisons & Select
    select,
    lt: dual1or2(lt),
    le: dual1or2(le),
    gt: dual1or2(gt),
    ge: dual1or2(ge),
    eq: dual1or2(eq),
    ne: dual1or2(ne),
    // Procedural
    noise,
    noise3D,
    fbm,
    ridged,
    voronoi,
    checker,
    // SDF
    sdfSphere,
    sdfBox,
    sdfCylinder,
    sdfTorus,
    sdfCapsule,
    smoothUnion,
    smoothSubtract,
    smoothIntersect,
    repeat: dual1or2(repeat),
    // Swizzle delegation to pos for (p) => p.xz style callbacks
    get x() { return pos.x; },
    get y() { return pos.y; },
    get z() { return pos.z; },
    get xy() { return pos.xy; },
    get xz() { return pos.xz; },
    get yz() { return pos.yz; },
    get xyz() { return pos.xyz; },
  };
  Object.defineProperties(ctx, {
    tangent: { value: tangent },
    worldTan: { value: worldTan },
    uv1: { value: uv1 },
    localPos: { value: localPos },
    vertexScalar: { value: vertexScalar },
    sceneAO: { value: sceneAO },
    contactProximity: { value: contactProximity },
    rainShelter: { value: rainShelter },
    fwidth: { value: dual0or1(fwidth) },
    dpdx: { value: dual0or1(dpdx) },
    dpdy: { value: dual0or1(dpdy) },
  });
  return ctx;
}

export function invokeBuilder(builderOrExpr) {
  if (builderOrExpr instanceof Expr || isMaterialOutput(builderOrExpr)) {
    return builderOrExpr;
  }
  if (typeof builderOrExpr !== 'function') {
    return asExpr(builderOrExpr);
  }
  const ctx = createBuilderContext();
  if (builderOrExpr.length >= 2) {
    return builderOrExpr(pos, ctx);
  }
  return builderOrExpr(ctx);
}

