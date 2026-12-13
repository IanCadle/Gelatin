// @gelatin/engine/field/ast — Typed mathematical expression AST, sRGB->linear color,
// static/dynamic dependency & cost analysis, CSE planning, and SourceTag attribution.

import { sourceTag as makeSourceTag, canonicalJsonHash } from '../core/index.mjs';

export const TYPES = Object.freeze({
  f32: 'f32',
  vec2: 'vec2',
  vec3: 'vec3',
  vec4: 'vec4',
  bool: 'bool',
});

export const TYPE_WIDTH = Object.freeze({
  f32: 1,
  vec2: 2,
  vec3: 3,
  vec4: 4,
  bool: 1,
});

export const DYNAMIC_INPUTS = new Set(['time', 'viewDir', 'cameraPos']);

export const INPUT_TYPES = Object.freeze({
  pos: 'vec3',
  normal: 'vec3',
  uv: 'vec2',
  time: 'f32',
  curvature: 'f32',
  cavity: 'f32',
  thickness: 'f32',
  viewDir: 'vec3',
  cameraPos: 'vec3',
});

const OP_SELF_COST = Object.freeze({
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
  noise3D: 24,
  voronoi: 95,
});

let nextExprId = 1;

// --- IEC 61966-2-1 sRGB <-> Linear conversion ---
export function srgbToLinear(c) {
  const v = Math.max(0, Math.min(1, Number(c)));
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

export function linearToSrgb(c) {
  const v = Math.max(0, Math.min(1, Number(c)));
  return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}

export function parseHexToLinearRgb(hex) {
  const cleaned = String(hex).trim().replace(/^#/, '');
  let r, g, b;
  if (cleaned.length === 3 || cleaned.length === 4) {
    r = parseInt(cleaned[0] + cleaned[0], 16);
    g = parseInt(cleaned[1] + cleaned[1], 16);
    b = parseInt(cleaned[2] + cleaned[2], 16);
  } else if (cleaned.length === 6 || cleaned.length === 8) {
    r = parseInt(cleaned.slice(0, 2), 16);
    g = parseInt(cleaned.slice(2, 4), 16);
    b = parseInt(cleaned.slice(4, 6), 16);
  } else {
    throw new Error(`Invalid hex color: "${hex}"`);
  }
  if (Number.isNaN(r) || Number.isNaN(g) || Number.isNaN(b)) {
    throw new Error(`Invalid hex color: "${hex}"`);
  }
  return [srgbToLinear(r / 255), srgbToLinear(g / 255), srgbToLinear(b / 255)];
}

export function fmtFloat(n) {
  if (!Number.isFinite(n)) return '0.0';
  if (Object.is(n, -0)) return '0.0';
  const s = String(Number(n.toPrecision(7)));
  if (s.includes('.') || s.includes('e') || s.includes('E')) return s;
  return s + '.0';
}

function computeSelfCost(op, value) {
  if (op === 'fbm') return (value?.octaves ?? 4) * 26;
  if (op === 'ridged') return (value?.octaves ?? 4) * 28;
  return OP_SELF_COST[op] ?? 1;
}

function computeSubgraphCost(root) {
  const seen = new Set();
  let total = 0;
  const visit = (n) => {
    if (seen.has(n.key)) return;
    seen.add(n.key);
    total += n.selfCost;
    for (let i = 0; i < n.args.length; i++) {
      visit(n.args[i]);
    }
  };
  visit(root);
  return total;
}

function buildCanonicalKey(op, type, value, args) {
  let vPart = '';
  if (op === 'const') {
    vPart = Array.isArray(value)
      ? '[' + value.map(fmtFloat).join(',') + ']'
      : (typeof value === 'boolean' ? String(value) : fmtFloat(value));
  } else if (op === 'input' || op === 'swizzle') {
    vPart = String(value);
  } else if (op === 'uniform') {
    vPart = value.name;
  } else if (op === 'fbm' || op === 'ridged') {
    vPart = `${value.octaves}:${fmtFloat(value.lacunarity)}:${fmtFloat(value.gain)}`;
  }
  const aPart = args.length ? '(' + args.map((a) => a.key).join(',') + ')' : '';
  return `${op}<${type}>${vPart}${aPart}`;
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
    } else {
      let dyn = false;
      for (let i = 0; i < args.length; i++) {
        if (args[i].isDynamic) { dyn = true; break; }
      }
      this.isDynamic = dyn;
    }
    this.sourceTag = meta.sourceTag ?? null;
    this.estimatedCost = computeSubgraphCost(this);
  }

  // Attach SourceTag metadata (immutable clone preserving structural CSE key)
  tag(label, file = null, line = null) {
    const st = (label && typeof label === 'object' && 'semanticId' in label)
      ? label
      : makeSourceTag(String(label), { file, line, kind: 'field' });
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
  noise3D() { return noise3D(this); }
  fbm(octaves = 4, lacunarity = 2.03, gain = 0.5) { return fbm(this, octaves, lacunarity, gain); }
  ridged(octaves = 4, lacunarity = 2.03, gain = 0.5) { return ridged(this, octaves, lacunarity, gain); }
  voronoi() { return voronoi(this); }
  checker() { return checker(this); }
  repeat(c) { return repeat(this, c); }
}

// --- Coercion & Promotion Helpers ---
export function asExpr(v) {
  if (v instanceof Expr) return v;
  if (v && v.__isFieldContext && v.pos instanceof Expr) return v.pos;
  if (typeof v === 'number') return float(v);
  if (typeof v === 'boolean') return new Expr('const', 'bool', [], v);
  if (typeof v === 'string' && /^#?[0-9a-fA-F]{3,8}$/.test(v.trim())) {
    return color(v);
  }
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
  return new Expr('const', 'f32', [], Number(v));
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

export function color(inputVal, bOrOpts, cArg) {
  if (typeof inputVal === 'string') {
    const [r, g, b] = parseHexToLinearRgb(inputVal);
    return new Expr('const', 'vec3', [], [r, g, b]);
  }
  if (Array.isArray(inputVal)) {
    if (inputVal.length < 3) {
      throw new TypeError(`color([]) expects at least 3 channels, got ${inputVal.length}`);
    }
    const opts = (bOrOpts && typeof bOrOpts === 'object' && !(bOrOpts instanceof Expr)) ? bOrOpts : null;
    const allNum = typeof inputVal[0] === 'number' && typeof inputVal[1] === 'number' && typeof inputVal[2] === 'number';
    if (allNum) {
      const is255 = inputVal[0] > 1.0 || inputVal[1] > 1.0 || inputVal[2] > 1.0;
      if (is255) {
        return new Expr('const', 'vec3', [], [
          srgbToLinear(inputVal[0] / 255),
          srgbToLinear(inputVal[1] / 255),
          srgbToLinear(inputVal[2] / 255),
        ]);
      }
      if (opts?.srgb) {
        return new Expr('const', 'vec3', [], [
          srgbToLinear(inputVal[0]),
          srgbToLinear(inputVal[1]),
          srgbToLinear(inputVal[2]),
        ]);
      }
      return new Expr('const', 'vec3', [], [inputVal[0], inputVal[1], inputVal[2]]);
    }
    return vec3(inputVal[0], inputVal[1], inputVal[2]);
  }
  if (cArg !== undefined) {
    return vec3(inputVal, bOrOpts, cArg);
  }
  if (inputVal instanceof Expr) {
    if (inputVal.type === 'vec3') return inputVal;
    if (inputVal.type === 'vec4') return inputVal.rgb;
    if (inputVal.type === 'f32') return splatTo(inputVal, 'vec3');
    throw new TypeError(`color() cannot convert '${inputVal.type}' to vec3`);
  }
  if (typeof inputVal === 'number') {
    return new Expr('const', 'vec3', [], [inputVal, inputVal, inputVal]);
  }
  throw new TypeError(`Invalid color() argument: ${typeof inputVal}`);
}

// --- Built-in Inputs & Custom Uniforms ---
export function input(name, type = INPUT_TYPES[name]) {
  if (!type) throw new Error(`Unknown input '${name}' without explicit type`);
  return new Expr('input', type, [], name);
}

export function uniform(name, type = 'f32', defaultValue = null, opts = {}) {
  if (!TYPE_WIDTH[type]) throw new TypeError(`Invalid uniform type '${type}'`);
  const def = defaultValue ?? (type === 'f32' ? 0 : new Array(TYPE_WIDTH[type]).fill(0));
  return new Expr('uniform', type, [], {
    name: String(name),
    defaultValue: def,
    isDynamic: opts.isDynamic ?? (opts.static ? false : true),
  });
}

export const pos = input('pos', 'vec3');
export const position = pos;
export const normal = input('normal', 'vec3');
export const uv = input('uv', 'vec2');
export const time = input('time', 'f32');
export const curvature = input('curvature', 'f32');
export const cavity = input('cavity', 'f32');
export const thickness = input('thickness', 'f32');
export const viewDir = input('viewDir', 'vec3');
export const cameraPos = input('cameraPos', 'vec3');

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
export function noise3D(p) {
  return new Expr('noise3D', 'f32', [ensureVec3Pos(p)]);
}

export const noise = noise3D;

export function fbm(p, octaves = 4, lacunarity = 2.03, gain = 0.5) {
  let oct = octaves, lac = lacunarity, g = gain;
  if (octaves && typeof octaves === 'object') {
    oct = octaves.octaves ?? 4;
    lac = octaves.lacunarity ?? 2.03;
    g = octaves.gain ?? 0.5;
  }
  const clampedOct = Math.max(1, Math.min(12, Math.round(Number(oct) || 4)));
  return new Expr('fbm', 'f32', [ensureVec3Pos(p)], {
    octaves: clampedOct,
    lacunarity: Number(lac) || 2.03,
    gain: Number(g) || 0.5,
  });
}

export function ridged(p, octaves = 4, lacunarity = 2.03, gain = 0.5) {
  let oct = octaves, lac = lacunarity, g = gain;
  if (octaves && typeof octaves === 'object') {
    oct = octaves.octaves ?? 4;
    lac = octaves.lacunarity ?? 2.03;
    g = octaves.gain ?? 0.5;
  }
  const clampedOct = Math.max(1, Math.min(12, Math.round(Number(oct) || 4)));
  return new Expr('ridged', 'f32', [ensureVec3Pos(p)], {
    octaves: clampedOct,
    lacunarity: Number(lac) || 2.03,
    gain: Number(g) || 0.5,
  });
}

export function voronoi(p) {
  return new Expr('voronoi', 'f32', [ensureVec3Pos(p)]);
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
export const MATERIAL_CHANNELS = Object.freeze({
  color: { type: 'vec3', defaultExpr: () => new Expr('const', 'vec3', [], [0.8, 0.8, 0.8]) },
  roughness: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.5) },
  metallic: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.0) },
  height: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.0) },
  emissive: { type: 'vec3', defaultExpr: () => new Expr('const', 'vec3', [], [0.0, 0.0, 0.0]) },
  clearcoat: { type: 'f32', defaultExpr: () => new Expr('const', 'f32', [], 0.0) },
});

export function isMaterialOutput(obj) {
  if (!obj || typeof obj !== 'object' || obj instanceof Expr) return false;
  return (
    'color' in obj || 'albedo' in obj || 'baseColor' in obj ||
    'roughness' in obj || 'metallic' in obj || 'height' in obj ||
    'emissive' in obj || 'clearcoat' in obj
  );
}

export function normalizeMaterialChannels(raw) {
  const out = {};
  const rawColor = raw.color ?? raw.albedo ?? raw.baseColor;
  for (const [ch, spec] of Object.entries(MATERIAL_CHANNELS)) {
    const val = ch === 'color' ? rawColor : raw[ch];
    if (val === undefined || val === null) {
      out[ch] = spec.defaultExpr();
    } else if (spec.type === 'vec3') {
      const e = (typeof val === 'string' || Array.isArray(val)) ? color(val) : asExpr(val);
      if (e.type === 'vec3') out[ch] = e;
      else if (e.type === 'vec4') out[ch] = e.rgb;
      else if (e.type === 'f32') out[ch] = splatTo(e, 'vec3');
      else throw new TypeError(`Material channel '${ch}' expects vec3, got '${e.type}'`);
    } else {
      out[ch] = ensureFloat(val, `material.${ch}`);
    }
  }
  return out;
}

// --- Shared DAG Analyzer, CSE Planner, Helper Tree-Shaker, & Static Hoist Detector ---
function addHelperDeps(usedHelpers, op, type) {
  switch (op) {
    case 'mod':
      usedHelpers.add(`mod_${type}`);
      break;
    case 'noise3D':
      usedHelpers.add('hash_u32');
      usedHelpers.add('hash_lat');
      usedHelpers.add('grad3');
      usedHelpers.add('noise3d');
      break;
    case 'fbm':
      usedHelpers.add('hash_u32');
      usedHelpers.add('hash_lat');
      usedHelpers.add('grad3');
      usedHelpers.add('noise3d');
      usedHelpers.add('fbm');
      break;
    case 'ridged':
      usedHelpers.add('hash_u32');
      usedHelpers.add('hash_lat');
      usedHelpers.add('grad3');
      usedHelpers.add('noise3d');
      usedHelpers.add('ridged');
      break;
    case 'voronoi':
      usedHelpers.add('hash_u32');
      usedHelpers.add('hash33');
      usedHelpers.add('voronoi');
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

export function analyzeFieldGraph(exprOrMaterial, opts = {}) {
  const hoistThreshold = opts.hoistThreshold ?? 20;
  const isMaterial = isMaterialOutput(exprOrMaterial);
  const channels = isMaterial ? normalizeMaterialChannels(exprOrMaterial) : null;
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

  const visit = (node, parentKey) => {
    const k = node.key;
    totalEdges++;
    refCounts.set(k, (refCounts.get(k) ?? 0) + 1);
    if (parentKey !== null) addParent(k, parentKey);
    if (node.sourceTag) recordTag(k, node.sourceTag);

    if (keyToNode.has(k)) {
      return;
    }
    keyToNode.set(k, node);

    for (let i = 0; i < node.args.length; i++) {
      visit(node.args[i], k);
    }

    if (node.op === 'input') usedInputs.add(node.value);
    if (node.op === 'uniform') {
      usedUniforms.set(node.value.name, {
        name: node.value.name,
        type: node.type,
        defaultValue: node.value.defaultValue,
        isDynamic: node.isDynamic,
      });
    }
    addHelperDeps(usedHelpers, node.op, node.type);
    topoNodes.push(node);
  };

  const rootKeys = new Map();
  for (const r of rootEntries) {
    const rootMarker = `__root:${r.name ?? 'value'}`;
    visit(r.expr, rootMarker);
    const list = rootKeys.get(r.expr.key) ?? [];
    list.push(r.name);
    rootKeys.set(r.expr.key, list);
  }

  // Cost & dynamic summary
  let totalEstimatedCost = 0;
  let staticCost = 0;
  let dynamicCost = 0;
  let cseDeduplicatedCount = 0;

  for (const node of topoNodes) {
    totalEstimatedCost += node.selfCost;
    if (node.isDynamic) dynamicCost += node.selfCost;
    else staticCost += node.selfCost;
    const rc = refCounts.get(node.key) ?? 1;
    if (rc > 1 && node.op !== 'const' && node.op !== 'input' && node.op !== 'uniform') {
      cseDeduplicatedCount += (rc - 1);
    }
  }

  const isDynamic = rootEntries.some((r) => r.expr.isDynamic);

  // Collect all SourceTags inside a node's subgraph (highest-cost/closest first)
  const collectSubgraphTags = (rootNode) => {
    const tags = [];
    const seenSig = new Set();
    const seenKeys = new Set();
    const walk = (n) => {
      if (seenKeys.has(n.key)) return;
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
      // Prefer visiting highest-cost children first so primary tag comes from the expensive generator
      const sortedArgs = [...n.args].sort((a, b) => b.estimatedCost - a.estimatedCost);
      for (const c of sortedArgs) walk(c);
    };
    walk(rootNode);
    return tags;
  };

  // Identify maximal pure-static expensive sub-expressions (!isDynamic && estimatedCost >= hoistThreshold)
  const hoistKeySet = new Set();
  const hoistCandidates = [];
  for (const node of topoNodes) {
    if (node.isDynamic || node.estimatedCost < hoistThreshold) continue;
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
    if (isMaximal) {
      hoistKeySet.add(node.key);
      const subTags = collectSubgraphTags(node);
      hoistCandidates.push({
        id: `hoist_${hoistCandidates.length}`,
        key: node.key,
        tempVar: null, // populated below after CSE binding
        channel: channelsMatched.length === 1 ? channelsMatched[0] : (channelsMatched.length > 1 ? channelsMatched : null),
        type: node.type,
        op: node.op,
        estimatedCost: node.estimatedCost,
        isDynamic: false,
        bakeTarget: 'Texture2DArray',
        channelsRequired: TYPE_WIDTH[node.type] ?? 1,
        sourceTag: subTags[0] ?? null,
        sourceTags: subTags,
        reason: `Pure-static subgraph (cost ${node.estimatedCost} >= ${hoistThreshold}) — hoistable to GPU Texture2DArray`,
      });
    }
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

