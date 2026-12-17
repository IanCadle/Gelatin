import test from 'node:test';
import assert from 'node:assert/strict';

import {
  compileField,
  compileMaterial,
  defineMaterial,
  analyzeFieldGraph,
  evalGraphCpu,
  field,
  noise,
  noise2D,
  noise3D,
  voronoi,
  voronoi2D,
  voronoiEdge,
  voronoiCell,
  layoutFieldUniformsStd140,
  packFieldUniformsStd140,
  buildHoistBakeWgsl,
  FIELD_JS_RUNTIME,
} from '../src/field/index.mjs';
import { materialLayer, normalizeMaterial } from '../src/core/index.mjs';

const WGSL_RESERVED = new Set(('alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let loop override requires return struct switch true var while ' +
  'NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become cast catch class co_await co_return co_yield coherent column_major common compile compile_fragment concept const_cast consteval constexpr constinit crate debugger decltype delete demote demote_to_helper do dynamic_cast enum explicit export extends extern external fallthrough filter final finally friend from fxgroup get goto groupshared highp impl implements import inline instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut mutable namespace new nil noexcept noinline nointerpolation non_coherent noncoherent noperspective null nullptr of operator package packoffset partition pass patch pixelfragment precise precision premerge priv protected pub public readonly ref regardless register reinterpret_cast require resource restrict self set shared sizeof smooth snorm static static_assert static_cast std subroutine super target template this thread_local throw trait try type typedef typeid typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with writeonly yield').split(' '));
const GLSL_RESERVED = new Set(('const uniform layout centroid flat smooth break continue do for while switch case default if else in out inout float int void bool true false invariant discard return lowp mediump highp precision struct uint ' +
  'attribute varying coherent volatile restrict readonly writeonly resource atomic_uint noperspective patch sample subroutine common partition active asm class union enum typedef template this goto inline noinline volatile public static extern external interface long short double half fixed unsigned superp input output hvec2 hvec3 hvec4 dvec2 dvec3 dvec4 fvec2 fvec3 fvec4 sampler3DRect filter image1D image2D image3D sizeof cast namespace using').split(' '));

function assertNoReservedWords(wgsl, glsl = null, label = '') {
  const wgslIds = [...wgsl.matchAll(/\b(?:let|var|fn|const|struct)\s+(\w+)|\b(\w+)\s*:\s*(?:vec|f32|i32|u32|bool|mat)/g)].map((m) => m[1] ?? m[2]);
  for (const id of wgslIds) {
    assert.ok(!WGSL_RESERVED.has(id), `${label}: WGSL reserved word "${id}" used`);
  }
  if (glsl) {
    const glslIds = [...glsl.matchAll(/\b(?:float|int|uint|bool|[iub]?vec[234]|mat[234]|struct)\s+(\w+)/g)].map((m) => m[1]);
    for (const id of glslIds) {
      assert.ok(!GLSL_RESERVED.has(id), `${label}: GLSL reserved word "${id}" used`);
    }
  }
}

function approx(a, b, tol = 1e-4, msg = '') {
  assert.ok(Number.isFinite(a) && Number.isFinite(b), `${msg}: non-finite value (${a}, ${b})`);
  assert.ok(Math.abs(a - b) <= tol, `${msg}: got ${a}, expected ${b} (diff=${Math.abs(a - b)}, tol=${tol})`);
}

function approxVec(a, b, tol = 1e-3, msg = '') {
  assert.equal(a.length, b.length, `${msg}: length mismatch`);
  for (let i = 0; i < a.length; i++) approx(a[i], b[i], tol, `${msg}[${i}]`);
}

// --- Minimal WGSL Expression/Statement Runtime to ACTUALLY execute emitted WGSL height_grad & helpers ---
// Supports vec2/3/4 (f32/i32/u32), mat2x3/3x3/4x3, arithmetic, swizzles, bitcasts, select, and all WGSL math builtins.
const SWIZ = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3 };

function mkVec(kind, elems) {
  const arr = [...elems];
  arr.__vec = kind; // 'f' | 'i' | 'u' | 'b'
  return arr;
}
function mkMat(cols) {
  const arr = cols.map((c) => [...c]);
  arr.__mat = true;
  return arr;
}
const mkU32 = (n) => ({ __u32: n >>> 0 });
const isU32 = (x) => Boolean(x) && typeof x === 'object' && '__u32' in x;
const unbox = (x) => (isU32(x) ? x.__u32 : x);
const isVec = (x) => Array.isArray(x) && typeof x.__vec === 'string';
const isMat = (x) => Array.isArray(x) && x.__mat === true;

const WGSL_RT = {
  vec(kind, n, ...args) {
    const flat = [];
    for (const a of args) {
      if (Array.isArray(a)) flat.push(...a);
      else flat.push(unbox(a));
    }
    if (flat.length === 1) {
      const v = kind === 'u' ? (flat[0] >>> 0) : kind === 'i' ? (flat[0] | 0) : kind === 'b' ? Boolean(flat[0]) : Number(flat[0]);
      return mkVec(kind, new Array(n).fill(v));
    }
    return mkVec(kind, flat.slice(0, n).map((x) => kind === 'u' ? (x >>> 0) : kind === 'i' ? (x | 0) : kind === 'b' ? Boolean(x) : Number(x)));
  },
  mat(c, r, ...cols) { return mkMat(cols.map((col) => [...col])); },
  bitcastU32(v) {
    if (isVec(v)) return mkVec('u', v.map((x) => (x | 0) >>> 0));
    return mkU32(unbox(v) | 0);
  },
  f32(x) { return Number(unbox(x)); },
  i32(x) { return unbox(x) | 0; },
  u32(x) { return mkU32(unbox(x)); },
  add(a, b) {
    if (isU32(a) || isU32(b)) return mkU32((unbox(a) + unbox(b)) >>> 0);
    if (isMat(a) && isMat(b)) return mkMat(a.map((col, i) => col.map((x, j) => x + b[i][j])));
    if (isVec(a) && isVec(b)) {
      const k = a.__vec;
      return mkVec(k, a.map((x, i) => k === 'u' ? ((x + b[i]) >>> 0) : k === 'i' ? ((x + b[i]) | 0) : x + b[i]));
    }
    return a + b;
  },
  sub(a, b) {
    if (isU32(a) || isU32(b)) return mkU32((unbox(a) - unbox(b)) >>> 0);
    if (isMat(a) && isMat(b)) return mkMat(a.map((col, i) => col.map((x, j) => x - b[i][j])));
    if (isVec(a) && isVec(b)) {
      const k = a.__vec;
      return mkVec(k, a.map((x, i) => k === 'u' ? ((x - b[i]) >>> 0) : k === 'i' ? ((x - b[i]) | 0) : x - b[i]));
    }
    return a - b;
  },
  mul(a, b) {
    if (isU32(a) && isU32(b)) return mkU32(Math.imul(a.__u32, b.__u32) >>> 0);
    if (isMat(a) && isVec(b)) {
      // matCxR * vecC -> vecR
      const R = a[0].length;
      const out = new Array(R).fill(0);
      for (let c = 0; c < a.length; c++) for (let r = 0; r < R; r++) out[r] += a[c][r] * b[c];
      return mkVec('f', out);
    }
    if (isVec(a) && isVec(b)) {
      const k = a.__vec;
      return mkVec(k, a.map((x, i) => k === 'u' ? (Math.imul(x, b[i]) >>> 0) : k === 'i' ? Math.imul(x, b[i]) : x * b[i]));
    }
    if (isVec(a) && (typeof b === 'number' || isU32(b))) {
      const k = a.__vec, sb = unbox(b);
      return mkVec(k, a.map((x) => k === 'u' ? (Math.imul(x, sb) >>> 0) : k === 'i' ? Math.imul(x, sb) : x * sb));
    }
    if ((typeof a === 'number' || isU32(a)) && isVec(b)) {
      const k = b.__vec, sa = unbox(a);
      return mkVec(k, b.map((x) => k === 'u' ? (Math.imul(sa, x) >>> 0) : k === 'i' ? Math.imul(sa, x) : sa * x));
    }
    return unbox(a) * unbox(b);
  },
  div(a, b) {
    if (isVec(a) && isVec(b)) return mkVec('f', a.map((x, i) => x / b[i]));
    if (isVec(a) && typeof b === 'number') return mkVec('f', a.map((x) => x / b));
    return a / b;
  },
  neg(a) {
    if (isVec(a)) return mkVec(a.__vec, a.map((x) => -x));
    return -a;
  },
  xor(a, b) {
    if (isVec(a) && isVec(b)) return mkVec('u', a.map((x, i) => (x ^ b[i]) >>> 0));
    return mkU32((unbox(a) ^ unbox(b)) >>> 0);
  },
  shr(a, b) {
    if (isVec(a) && isVec(b)) return mkVec('u', a.map((x, i) => x >>> b[i]));
    return mkU32(unbox(a) >>> unbox(b));
  },
  and(a, b) { return mkU32((unbox(a) & unbox(b)) >>> 0); },
  gt(a, b) {
    if (isVec(a) && isVec(b)) return mkVec('b', a.map((x, i) => x > b[i]));
    return unbox(a) > unbox(b);
  },
  ge(a, b) { return unbox(a) >= unbox(b); },
  lt(a, b) { return unbox(a) < unbox(b); },
  le(a, b) { return unbox(a) <= unbox(b); },
  eq(a, b) { return unbox(a) === unbox(b); },
  ne(a, b) { return unbox(a) !== unbox(b); },
  swiz(v, mask) {
    if (mask.length === 1) {
      const val = v[SWIZ[mask[0]]];
      return v.__vec === 'u' ? mkU32(val) : val;
    }
    return mkVec(v.__vec ?? 'f', [...mask].map((ch) => v[SWIZ[ch]]));
  },
  idx(m, i) { return mkVec('f', m[i]); },
  select(f, t, c) {
    if (isVec(c)) return mkVec(t.__vec ?? 'f', c.map((b, i) => b ? t[i] : f[i]));
    return c ? t : f;
  },
  map1(x, fn) { return isVec(x) ? mkVec('f', x.map(fn)) : fn(x); },
  map2(a, b, fn) { return isVec(a) ? mkVec('f', a.map((x, i) => fn(x, isVec(b) ? b[i] : b))) : fn(a, b); },
  floor(x) { return WGSL_RT.map1(x, Math.floor); },
  abs(x) { return WGSL_RT.map1(x, Math.abs); },
  sqrt(x) { return WGSL_RT.map1(x, Math.sqrt); },
  sin(x) { return WGSL_RT.map1(x, Math.sin); },
  cos(x) { return WGSL_RT.map1(x, Math.cos); },
  tan(x) { return WGSL_RT.map1(x, Math.tan); },
  exp(x) { return WGSL_RT.map1(x, Math.exp); },
  log(x) { return WGSL_RT.map1(x, Math.log); },
  sign(x) { return WGSL_RT.map1(x, Math.sign); },
  round(x) { return WGSL_RT.map1(x, FIELD_JS_RUNTIME.round); },
  saturate(x) { return WGSL_RT.map1(x, FIELD_JS_RUNTIME.sat); },
  min(a, b) { return WGSL_RT.map2(a, b, Math.min); },
  max(a, b) { return WGSL_RT.map2(a, b, Math.max); },
  pow(a, b) { return WGSL_RT.map2(a, b, Math.pow); },
  clamp(x, lo, hi) {
    if (isVec(x)) return mkVec('f', x.map((v, i) => Math.min(Math.max(v, isVec(lo) ? lo[i] : lo), isVec(hi) ? hi[i] : hi)));
    return Math.min(Math.max(x, lo), hi);
  },
  mix(a, b, t) {
    if (isVec(a)) return mkVec('f', a.map((v, i) => v + (b[i] - v) * (isVec(t) ? t[i] : t)));
    return a + (b - a) * t;
  },
  dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; },
  length(a) { return isVec(a) ? Math.hypot(...a) : Math.abs(a); },
  distance(a, b) { return isVec(a) ? Math.hypot(...a.map((v, i) => v - b[i])) : Math.abs(a - b); },
};

// Tiny recursive-descent WGSL subset evaluator (parses structs + fns emitted by emit-wgsl.mjs)
function compileWgslModuleForTest(wgslCode) {
  const toks = [];
  const re = /\/\/[^\n]*|(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+|0x[0-9a-fA-F]+[ui]?|\d+[ui]?)|([A-Za-z_][A-Za-z0-9_]*)|(->|<=|>=|==|!=|&&|\|\||>>|<<|[+\-*/^&|<>()[\]{},.;:!=])/g;
  let m;
  while ((m = re.exec(wgslCode)) !== null) {
    if (m[0].startsWith('//')) continue;
    if (m[1]) toks.push({ t: 'num', v: m[1] });
    else if (m[2]) toks.push({ t: 'id', v: m[2] });
    else if (m[3]) toks.push({ t: 'op', v: m[3] });
  }
  let pos = 0;
  const peek = (k = 0) => toks[pos + k] ?? { t: 'eof', v: '' };
  const eat = (v) => {
    const tk = toks[pos++];
    if (v !== undefined && tk?.v !== v) throw new Error(`Expected '${v}', got '${tk?.v}' near ${toks.slice(Math.max(0, pos - 4), pos + 4).map((x) => x.v).join(' ')}`);
    return tk;
  };
  const parseAngle = () => {
    let s = '';
    let d = 0;
    do {
      const tk = eat();
      s += tk.v;
      if (tk.v === '<') d++;
      else if (tk.v === '>') d--;
      else if (tk.v === '>>') d -= 2;
    } while (d > 0);
    return s;
  };
  const skipType = () => {
    eat();
    if (peek().v === '<') parseAngle();
  };
  const parseTypeStr = () => {
    let s = eat().v;
    if (peek().v === '<') s += parseAngle();
    return s;
  };

  const structs = new Map();
  const fns = new Map();

  const parseExpr = () => parseOr();
  const parseOr = () => { let l = parseAnd(); while (peek().v === '||') { eat(); l = { k: 'or', l, r: parseAnd() }; } return l; };
  const parseAnd = () => { let l = parseBitOr(); while (peek().v === '&&') { eat(); l = { k: 'and', l, r: parseBitOr() }; } return l; };
  const parseBitOr = () => { let l = parseBitXor(); while (peek().v === '|') { eat(); l = { k: 'bin', op: '|', l, r: parseBitXor() }; } return l; };
  const parseBitXor = () => { let l = parseBitAnd(); while (peek().v === '^') { eat(); l = { k: 'bin', op: '^', l, r: parseBitAnd() }; } return l; };
  const parseBitAnd = () => { let l = parseEq(); while (peek().v === '&') { eat(); l = { k: 'bin', op: '&', l, r: parseEq() }; } return l; };
  const parseEq = () => { let l = parseRel(); while (peek().v === '==' || peek().v === '!=') { const op = eat().v; l = { k: 'bin', op, l, r: parseRel() }; } return l; };
  const parseRel = () => { let l = parseShift(); while (['<', '<=', '>', '>='].includes(peek().v)) { const op = eat().v; l = { k: 'bin', op, l, r: parseShift() }; } return l; };
  const parseShift = () => { let l = parseAdd(); while (peek().v === '>>' || peek().v === '<<') { const op = eat().v; l = { k: 'bin', op, l, r: parseAdd() }; } return l; };
  const parseAdd = () => { let l = parseMul(); while (peek().v === '+' || peek().v === '-') { const op = eat().v; l = { k: 'bin', op, l, r: parseMul() }; } return l; };
  const parseMul = () => { let l = parseUnary(); while (peek().v === '*' || peek().v === '/') { const op = eat().v; l = { k: 'bin', op, l, r: parseUnary() }; } return l; };
  const parseUnary = () => {
    if (peek().v === '-') { eat(); return { k: 'neg', a: parseUnary() }; }
    if (peek().v === '!') { eat(); return { k: 'not', a: parseUnary() }; }
    return parsePostfix();
  };
  const parsePostfix = () => {
    let e = parsePrimary();
    while (true) {
      if (peek().v === '.') { eat(); e = { k: 'member', o: e, m: eat().v }; }
      else if (peek().v === '[') { eat(); const i = parseExpr(); eat(']'); e = { k: 'index', o: e, i }; }
      else break;
    }
    return e;
  };
  const parseArgs = () => {
    eat('(');
    const args = [];
    if (peek().v !== ')') {
      args.push(parseExpr());
      while (peek().v === ',') { eat(); args.push(parseExpr()); }
    }
    eat(')');
    return args;
  };
  const parsePrimary = () => {
    const tk = peek();
    if (tk.v === '(') { eat(); const e = parseExpr(); eat(')'); return e; }
    if (tk.t === 'num') {
      eat();
      const s = tk.v;
      if (s.endsWith('u')) return { k: 'lit', v: mkU32(Number(s.slice(0, -1))), kind: 'u' };
      if (s.endsWith('i')) return { k: 'lit', v: Number(s.slice(0, -1)) | 0, kind: 'i' };
      return { k: 'lit', v: Number(s), kind: 'f' };
    }
    if (tk.v === 'true' || tk.v === 'false') { eat(); return { k: 'lit', v: tk.v === 'true', kind: 'b' }; }
    if (tk.t === 'id') {
      const name = eat().v;
      if (name === 'bitcast') {
        const ty = parseAngle();
        const args = parseArgs();
        return { k: 'bitcast', ty, args };
      }
      if (peek().v === '<' && /^(vec[234]|mat[234]x[234])$/.test(name)) {
        const inner = parseAngle();
        const args = parseArgs();
        return { k: 'ctor', name, inner, args };
      }
      if (peek().v === '(') {
        return { k: 'call', name, args: parseArgs() };
      }
      return { k: 'var', name };
    }
    throw new Error(`Unexpected WGSL token '${tk.v}'`);
  };

  const parseBlock = () => {
    eat('{');
    const stmts = [];
    while (peek().v !== '}') stmts.push(parseStmt());
    eat('}');
    return stmts;
  };
  const parseStmt = () => {
    const tk = peek();
    if (tk.v === 'let' || tk.v === 'var') {
      eat();
      const name = eat().v;
      let ty = null;
      if (peek().v === ':') { eat(); ty = parseTypeStr(); }
      let init = null;
      if (peek().v === '=') { eat(); init = parseExpr(); }
      eat(';');
      return { k: 'decl', name, ty, init };
    }
    if (tk.v === 'return') { eat(); const e = parseExpr(); eat(';'); return { k: 'ret', e }; }
    if (tk.v === 'continue') { eat(); eat(';'); return { k: 'cont' }; }
    if (tk.v === 'if') {
      eat(); eat('('); const cond = parseExpr(); eat(')');
      const thenB = parseBlock();
      let elseB = null;
      if (peek().v === 'else') { eat(); elseB = peek().v === 'if' ? [parseStmt()] : parseBlock(); }
      return { k: 'if', cond, thenB, elseB };
    }
    if (tk.v === 'for') {
      eat(); eat('(');
      const init = parseStmt();
      const cond = parseExpr(); eat(';');
      const stepName = eat().v; eat('='); const stepExpr = parseExpr(); eat(')');
      const body = parseBlock();
      return { k: 'for', init, cond, stepName, stepExpr, body };
    }
    // assignment `x = expr;` or `x.y = expr;`
    const lhs = parsePostfix();
    eat('=');
    const rhs = parseExpr();
    eat(';');
    return { k: 'assign', lhs, rhs };
  };

  while (peek().t !== 'eof') {
    const tk = peek();
    if (tk.v === 'struct') {
      eat(); const name = eat().v; eat('{');
      const fields = [];
      while (peek().v !== '}') {
        const fn = eat().v; eat(':'); skipType();
        if (peek().v === ',') eat();
        fields.push(fn);
      }
      eat('}'); if (peek().v === ';') eat();
      structs.set(name, fields);
    } else if (tk.v === 'const') {
      eat(); eat(); if (peek().v === ':') { eat(); skipType(); } eat('='); parseExpr(); eat(';');
    } else if (tk.v === 'fn') {
      eat(); const name = eat().v; eat('(');
      const params = [];
      while (peek().v !== ')') {
        const pn = eat().v; eat(':'); skipType();
        params.push(pn);
        if (peek().v === ',') eat();
      }
      eat(')');
      if (peek().v === '->') { eat(); skipType(); }
      const body = parseBlock();
      fns.set(name, { params, body });
    } else {
      throw new Error(`Unexpected top-level token '${tk.v}'`);
    }
  }

  function evalE(e, env) {
    switch (e.k) {
      case 'lit': return e.v;
      case 'var': return env.get(e.name);
      case 'neg': return WGSL_RT.neg(evalE(e.a, env));
      case 'not': return !evalE(e.a, env);
      case 'or': return evalE(e.l, env) || evalE(e.r, env);
      case 'and': return evalE(e.l, env) && evalE(e.r, env);
      case 'member': {
        const o = evalE(e.o, env);
        if (isVec(o)) return WGSL_RT.swiz(o, e.m);
        return o[e.m];
      }
      case 'index': return WGSL_RT.idx(evalE(e.o, env), evalE(e.i, env));
      case 'bin': {
        const l = evalE(e.l, env), r = evalE(e.r, env);
        switch (e.op) {
          case '+': return WGSL_RT.add(l, r);
          case '-': return WGSL_RT.sub(l, r);
          case '*': return WGSL_RT.mul(l, r);
          case '/': return WGSL_RT.div(l, r);
          case '^': return WGSL_RT.xor(l, r);
          case '&': return WGSL_RT.and(l, r);
          case '>>': return WGSL_RT.shr(l, r);
          case '>': return WGSL_RT.gt(l, r);
          case '>=': return WGSL_RT.ge(l, r);
          case '<': return WGSL_RT.lt(l, r);
          case '<=': return WGSL_RT.le(l, r);
          case '==': return WGSL_RT.eq(l, r);
          case '!=': return WGSL_RT.ne(l, r);
        }
        throw new Error(`op ${e.op}`);
      }
      case 'bitcast': return WGSL_RT.bitcastU32(evalE(e.args[0], env));
      case 'ctor': {
        const args = e.args.map((a) => evalE(a, env));
        if (e.name.startsWith('vec')) {
          const n = Number(e.name[3]);
          const kind = e.inner.includes('u32') ? 'u' : e.inner.includes('i32') ? 'i' : e.inner.includes('bool') ? 'b' : 'f';
          return WGSL_RT.vec(kind, n, ...args);
        }
        if (e.name.startsWith('mat')) {
          return WGSL_RT.mat(Number(e.name[3]), Number(e.name[5]), ...args);
        }
        throw new Error(`ctor ${e.name}`);
      }
      case 'call': {
        const args = e.args.map((a) => evalE(a, env));
        if (structs.has(e.name)) {
          const obj = {};
          structs.get(e.name).forEach((f, idx) => { obj[f] = args[idx]; });
          return obj;
        }
        if (fns.has(e.name)) return runFn(e.name, args);
        if (e.name in WGSL_RT) return WGSL_RT[e.name](...args);
        throw new Error(`Unknown WGSL call '${e.name}'`);
      }
    }
    throw new Error(`expr ${e.k}`);
  }

  function execBlock(stmts, env) {
    for (const s of stmts) {
      if (s.k === 'decl') {
        const v = s.init ? evalE(s.init, env) : (structs.has(s.ty) ? {} : 0);
        env.set(s.name, isVec(v) ? mkVec(v.__vec, v) : v);
      } else if (s.k === 'ret') {
        return { ret: true, v: evalE(s.e, env) };
      } else if (s.k === 'cont') {
        return { cont: true };
      } else if (s.k === 'assign') {
        const v = evalE(s.rhs, env);
        if (s.lhs.k === 'var') {
          env.set(s.lhs.name, isVec(v) ? mkVec(v.__vec, v) : v);
        } else if (s.lhs.k === 'member') {
          const o = evalE(s.lhs.o, env);
          if (isVec(o)) o[SWIZ[s.lhs.m]] = o.__vec === 'u' ? (unbox(v) >>> 0) : unbox(v);
          else o[s.lhs.m] = v;
        }
      } else if (s.k === 'if') {
        const br = evalE(s.cond, env) ? s.thenB : s.elseB;
        if (br) {
          const r = execBlock(br, env);
          if (r) return r;
        }
      } else if (s.k === 'for') {
        execBlock([s.init], env);
        while (evalE(s.cond, env)) {
          const r = execBlock(s.body, env);
          if (r?.ret) return r;
          env.set(s.stepName, evalE(s.stepExpr, env));
        }
      }
    }
    return null;
  }

  function runFn(name, args) {
    const fn = fns.get(name);
    const env = new Map();
    fn.params.forEach((p, idx) => env.set(p, args[idx]));
    const r = execBlock(fn.body, env);
    return r?.v;
  }

  return { runFn, fns, structs };
}

function makeWgslInput(p, extras = {}) {
  return {
    pos: mkVec('f', p),
    normal: mkVec('f', extras.normal ?? [0, 1, 0]),
    uv: mkVec('f', extras.uv ?? [0.25, 0.75]),
    time: extras.time ?? 0.5,
    curvature: extras.curvature ?? 0.2,
    cavity: extras.cavity ?? 0.8,
    thickness: extras.thickness ?? 0.9,
    viewDir: mkVec('f', extras.viewDir ?? [0, 0, 1]),
    cameraPos: mkVec('f', extras.cameraPos ?? [0, 0, 2]),
  };
}

// =========================================================================
// 1. PCG3D & PCG2D Hashing + Native 2D Noise
// =========================================================================
test('Phase 1.1: PCG3D/PCG2D hashing (no sin/fract) and native 2D noise parity across WGSL, GLSL, and JS', () => {
  const f3 = compileField(({ pos, noise3D }) => noise3D(pos));
  const f2 = compileField(({ pos, noise }) => noise(pos.xy));
  const f2Direct = compileField(({ uv }) => noise2D(uv));
  const f2Method = compileField(({ pos }) => pos.xz.noise2D());

  // Uses PCG3D/PCG2D and NEVER sin/43758.5453
  for (const code of [f3.wgsl, f3.glsl]) {
    assert.match(code, /g4_pcg3d/);
    assert.match(code, /1664525u/);
    assert.match(code, /1013904223u/);
    assert.doesNotMatch(code, /43758\.5453/);
  }
  for (const code of [f2.wgsl, f2.glsl, f2Direct.wgsl, f2Method.wgsl]) {
    assert.match(code, /g4_pcg2d/);
    assert.match(code, /g4_noise2d/);
    assert.doesNotMatch(code, /g4_noise3d/);
  }
  assertNoReservedWords(f3.wgsl, f3.glsl, 'noise3D');
  assertNoReservedWords(f2.wgsl, f2.glsl, 'noise2D');

  // Execute emitted WGSL and compare 1:1 with CPU JIT and AST interpreter across negative & positive coords
  const mod3 = compileWgslModuleForTest(f3.wgsl);
  const mod2 = compileWgslModuleForTest(f2.wgsl);
  const g3 = analyzeFieldGraph(f3.ast);
  const g2 = analyzeFieldGraph(f2.ast);
  const pts = [
    [-3.7, -1.2, -0.4], [-0.01, -0.01, -0.01], [0, 0, 0], [0.37, 1.82, -2.41],
    [12.5, -7.3, 4.9], [-100.2, 50.8, -33.1], [0.999, 0.999, 0.999], [1.001, 1.001, 1.001],
  ];
  const vals2 = [];
  for (const p of pts) {
    const cpu3 = f3.cpu({ pos: p });
    const interp3 = evalGraphCpu(g3, { pos: p });
    const wgsl3 = mod3.runFn('g4_eval_field', [makeWgslInput(p)]);
    approx(cpu3, interp3, 1e-12, `noise3D JIT vs interp at ${p}`);
    approx(wgsl3, cpu3, 1e-6, `noise3D WGSL vs CPU at ${p}`);
    assert.ok(cpu3 >= 0 && cpu3 <= 1);

    const cpu2 = f2.cpu({ pos: p });
    const interp2 = evalGraphCpu(g2, { pos: p });
    const wgsl2 = mod2.runFn('g4_eval_field', [makeWgslInput(p)]);
    approx(cpu2, interp2, 1e-12, `noise2D JIT vs interp at ${p}`);
    approx(wgsl2, cpu2, 1e-6, `noise2D WGSL vs CPU at ${p}`);
    assert.ok(cpu2 >= 0 && cpu2 <= 1);
    vals2.push(cpu2);
  }
  assert.ok(Math.max(...vals2) - Math.min(...vals2) > 0.15, 'noise2D should vary well');
  // Continuity across integer cell boundary
  approx(f2.cpu({ pos: [0.9999, 0.35, 0] }), f2.cpu({ pos: [1.0001, 0.35, 0] }), 1e-3, 'noise2D continuity');

  // Direct Jarzynski & Olano 2020 PCG3D exact 32-bit unsigned check on negative coords
  const refPcg3d = (ix, iy, iz) => {
    let x = (Math.imul(ix | 0, 1664525) + 1013904223) >>> 0;
    let y = (Math.imul(iy | 0, 1664525) + 1013904223) >>> 0;
    let z = (Math.imul(iz | 0, 1664525) + 1013904223) >>> 0;
    x = (x + Math.imul(y, z)) >>> 0;
    y = (y + Math.imul(z, x)) >>> 0;
    z = (z + Math.imul(x, y)) >>> 0;
    x = (x ^ (x >>> 16)) >>> 0;
    y = (y ^ (y >>> 16)) >>> 0;
    z = (z ^ (z >>> 16)) >>> 0;
    x = (x + Math.imul(y, z)) >>> 0;
    y = (y + Math.imul(z, x)) >>> 0;
    z = (z + Math.imul(x, y)) >>> 0;
    return [(x >>> 8) / 16777216, (y >>> 8) / 16777216, (z >>> 8) / 16777216];
  };
  approxVec(FIELD_JS_RUNTIME.hash33(-1, -2, -3), refPcg3d(-1, -2, -3), 1e-12, 'PCG3D hash33(-1,-2,-3)');
  approxVec(FIELD_JS_RUNTIME.hash33(0, 0, 0), refPcg3d(0, 0, 0), 1e-12, 'PCG3D hash33(0,0,0)');
});

// =========================================================================
// 2. Exact Quilez Voronoi (F1, F2 - F1 edge distance, cell ID) for 3D & 2D
// =========================================================================
test('Phase 1.2: Exact Quilez Voronoi F1, constant-width F2-F1 edge distance, cellId for 2D & 3D', () => {
  const v3All = compileField(({ pos, voronoi: v }) => v(pos, 'all'));
  const v3Edge = compileField(({ pos, voronoi: v }) => v(pos, 'edge'));
  const v3F2F1 = compileField(({ pos, voronoi: v }) => v(pos, { mode: 'f2-f1' }));
  const v3Id = compileField(({ pos, voronoi: v }) => v(pos, 'id'));
  const v3F1 = compileField(({ pos, voronoi: v }) => v(pos));

  const v2All = compileField(({ pos, voronoi: v }) => v(pos.xy, 'vec3'));
  const v2F1 = compileField(({ pos }) => voronoi2D(pos.xy));
  const v2Edge = compileField(({ pos }) => voronoiEdge(pos.xy));
  const v2Id = compileField(({ pos }) => voronoiCell(pos.xy));
  const vChain = compileField(({ pos }) => pos.voronoiEdge().add(pos.voronoiCell()));

  assert.equal(v3All.type, 'vec3');
  assert.equal(v3Edge.type, 'f32');
  assert.equal(v3Id.type, 'f32');
  assert.equal(v2All.type, 'vec3');
  assert.equal(v2F1.type, 'f32');

  // CSE deduplicates voronoiEdge(pos) + voronoiCell(pos) into ONE g4_voronoi3_ext call!
  assert.equal((vChain.wgsl.match(/g4_voronoi3_ext\(/g) ?? []).length, 2, '1 fn decl + 1 CSE call in WGSL');
  assert.equal((vChain.glsl.match(/g4_voronoi3_ext\(/g) ?? []).length, 2, '1 fn decl + 1 CSE call in GLSL');

  assertNoReservedWords(v3All.wgsl, v3All.glsl, 'voronoi3_ext');
  assertNoReservedWords(v2All.wgsl, v2All.glsl, 'voronoi2_ext');
  assertNoReservedWords(v2F1.wgsl, v2F1.glsl, 'voronoi2_f1');

  assert.throws(() => compileField(({ pos, voronoi: v }) => v(pos, 'bogus')), /Unknown voronoi\(\) mode/);

  // WGSL vs CPU JIT vs AST interpreter parity for 2D & 3D
  const mod3 = compileWgslModuleForTest(v3All.wgsl);
  const mod2 = compileWgslModuleForTest(v2All.wgsl);
  const g3 = analyzeFieldGraph(v3All.ast);
  const g2 = analyzeFieldGraph(v2All.ast);

  const testPts = [[-2.3, -1.7, 0.4], [0.15, 0.85, -0.3], [1.4, 2.2, 3.6], [-0.5, 4.1, -3.9], [0.52, 0.48, 0.51]];
  for (const p of testPts) {
    const a3 = v3All.cpu({ pos: p });
    const i3 = evalGraphCpu(g3, { pos: p });
    const w3 = mod3.runFn('g4_eval_field', [makeWgslInput(p)]);
    approxVec(a3, i3, 1e-12, `voronoi3Ext JIT vs interp at ${p}`);
    approxVec(w3, a3, 1e-5, `voronoi3Ext WGSL vs CPU at ${p}`);
    approx(v3F1.cpu({ pos: p }), a3[0], 1e-7, 'v3 F1 matches ext.x');
    approx(v3Edge.cpu({ pos: p }), a3[1], 1e-7, 'v3 edge matches ext.y');
    approx(v3F2F1.cpu({ pos: p }), a3[1], 1e-7, 'v3 f2-f1 matches ext.y');
    approx(v3Id.cpu({ pos: p }), a3[2], 1e-7, 'v3 id matches ext.z');
    assert.ok(a3[0] >= 0 && a3[0] <= 1 && a3[1] >= 0 && a3[2] >= 0 && a3[2] < 1);

    const a2 = v2All.cpu({ pos: p });
    const i2 = evalGraphCpu(g2, { pos: p });
    const w2 = mod2.runFn('g4_eval_field', [makeWgslInput(p)]);
    approxVec(a2, i2, 1e-12, `voronoi2Ext JIT vs interp at ${p}`);
    approxVec(w2, a2, 1e-5, `voronoi2Ext WGSL vs CPU at ${p}`);
    approx(v2F1.cpu({ pos: p }), a2[0], 1e-7, 'v2 F1 matches ext.x');
    approx(v2Edge.cpu({ pos: p }), a2[1], 1e-7, 'v2 edge matches ext.y');
    approx(v2Id.cpu({ pos: p }), a2[2], 1e-7, 'v2 id matches ext.z');
    assert.ok(a2[0] >= 0 && a2[0] <= 1 && a2[1] >= 0 && a2[2] >= 0 && a2[2] < 1);
  }

  // Verify TRUE constant-width bisector metric: gradient magnitude |∇(edge)| === 1.0 in interior near a border!
  // (Broken sqrt(d2) - sqrt(d1) has |∇| < 1 away from the line connecting sites; exact Quilez bisector has |∇| === 1.0!)
  const eps = 1e-4;
  let checkedBorders = 0;
  for (let i = 0; i < 40; i++) {
    const px = 0.2 + i * 0.13, py = -0.7 + i * 0.17;
    const c = v2All.cpu({ pos: [px, py, 0] });
    if (c[1] > 0.01 && c[1] < 0.12) {
      const gx = (v2All.cpu({ pos: [px + eps, py, 0] })[1] - v2All.cpu({ pos: [px - eps, py, 0] })[1]) / (2 * eps);
      const gy = (v2All.cpu({ pos: [px, py + eps, 0] })[1] - v2All.cpu({ pos: [px, py - eps, 0] })[1]) / (2 * eps);
      const gradMag = Math.hypot(gx, gy);
      approx(gradMag, 1.0, 2e-2, `2D Quilez bisector |∇edge| at (${px.toFixed(2)}, ${py.toFixed(2)})`);
      checkedBorders++;
    }
  }
  assert.ok(checkedBorders >= 5, `Expected to sample >= 5 near-border points, got ${checkedBorders}`);

  // Also verify 3D Quilez bisector |∇edge| === 1.0 near a 3D cell face
  let checked3D = 0;
  for (let i = 0; i < 40; i++) {
    const px = -0.5 + i * 0.11, py = 0.3 + i * 0.09, pz = 0.7 - i * 0.13;
    const c = v3All.cpu({ pos: [px, py, pz] });
    if (c[1] > 0.01 && c[1] < 0.1) {
      const gx = (v3All.cpu({ pos: [px + eps, py, pz] })[1] - v3All.cpu({ pos: [px - eps, py, pz] })[1]) / (2 * eps);
      const gy = (v3All.cpu({ pos: [px, py + eps, pz] })[1] - v3All.cpu({ pos: [px, py - eps, pz] })[1]) / (2 * eps);
      const gz = (v3All.cpu({ pos: [px, py, pz + eps] })[1] - v3All.cpu({ pos: [px, py, pz - eps] })[1]) / (2 * eps);
      approx(Math.hypot(gx, gy, gz), 1.0, 2e-2, `3D Quilez bisector |∇edge| at (${px.toFixed(2)},${py.toFixed(2)},${pz.toFixed(2)})`);
      checked3D++;
    }
  }
  assert.ok(checked3D >= 3, `Expected >= 3 near-border 3D samples, got ${checked3D}`);
});

// =========================================================================
// 3. Compile-time Unrolled fbm & ridged (2D & 3D)
// =========================================================================
test('Phase 1.3: Compile-time unrolled fbm & ridged (2D & 3D) have zero loops and 1:1 parity', () => {
  for (const oct of [1, 3, 5]) {
    const f3 = compileField(({ pos, fbm }) => fbm(pos, oct, 2.07, 0.48));
    const f2 = compileField(({ pos, fbm }) => fbm(pos.xy, oct, 2.07, 0.48));
    const r3 = compileField(({ pos, ridged }) => ridged(pos, oct, 2.1, 0.52));
    const r2 = compileField(({ pos, ridged }) => ridged(pos.xy, oct, 2.1, 0.52));

    for (const [label, res, fn] of [
      [`fbm_${oct}`, f3, `g4_fbm_${oct}`],
      [`fbm2d_${oct}`, f2, `g4_fbm2d_${oct}`],
      [`ridged_${oct}`, r3, `g4_ridged_${oct}`],
      [`ridged2d_${oct}`, r2, `g4_ridged2d_${oct}`],
    ]) {
      assert.ok(res.wgsl.includes(`fn ${fn}(`), `${label} WGSL missing unrolled ${fn}`);
      assert.ok(res.glsl.includes(`${fn}(`), `${label} GLSL missing unrolled ${fn}`);
      assert.doesNotMatch(res.wgsl, /\bfor\s*\(/, `${label} WGSL should be unrolled with no for-loop`);
      assert.doesNotMatch(res.glsl, /\bfor\s*\(/, `${label} GLSL should be unrolled with no for-loop`);
      assertNoReservedWords(res.wgsl, res.glsl, label);

      const mod = compileWgslModuleForTest(res.wgsl);
      const g = analyzeFieldGraph(res.ast);
      for (const p of [[-1.3, 0.7, 2.1], [0.4, -2.5, -0.8]]) {
        const cpu = res.cpu({ pos: p });
        const interp = evalGraphCpu(g, { pos: p });
        const wgsl = mod.runFn('g4_eval_field', [makeWgslInput(p)]);
        approx(cpu, interp, 1e-12, `${label} JIT vs interp`);
        approx(wgsl, cpu, 1e-5, `${label} WGSL vs CPU`);
        assert.ok(cpu >= 0 && cpu <= 1);
      }
    }
  }
  // 1-octave fbm equals noise exactly
  const p = [0.63, -1.42, 0.89];
  approx(compileField(({ pos, fbm }) => fbm(pos, 1)).cpu({ pos: p }), compileField(({ pos, noise3D: n }) => n(pos)).cpu({ pos: p }), 1e-7);
  approx(compileField(({ pos, fbm }) => fbm(pos.xy, 1)).cpu({ pos: p }), compileField(({ pos }) => noise2D(pos.xy)).cpu({ pos: p }), 1e-7);
});

// =========================================================================
// 4. Safe pow Division-by-Zero Fix
// =========================================================================
test('Phase 1.4: g4_pow_f32 eliminates 1.0 / abs(0.0) division-by-zero across WGSL, GLSL, and CPU JS', () => {
  const f = compileField(({ pos, pow }) => pow(pos.x, pos.y));
  assert.doesNotMatch(f.wgsl, /1\.0\s*\/\s*abs\(/, 'WGSL must not divide by abs(0)');
  assert.doesNotMatch(f.glsl, /1\.0\s*\/\s*abs\(/, 'GLSL must not divide by abs(0)');
  assert.match(f.wgsl, /1e30/);
  assert.match(f.glsl, /1e30/);

  const mod = compileWgslModuleForTest(f.wgsl);
  const g = analyzeFieldGraph(f.ast);
  const cases = [
    [0.0, -1.0, 1e30],
    [0.0, -3.5, 1e30],
    [1e-15, -2.0, 1e30],
    [0.0, 0.0, 1.0],
    [0.0, 2.5, 0.0],
    [-2.0, 3.0, -8.0],
    [-2.0, 2.0, 4.0],
    [2.5, 1.5, Math.pow(2.5, 1.5)],
  ];
  for (const [x, y, want] of cases) {
    const cpu = f.cpu({ pos: [x, y, 0] });
    const interp = evalGraphCpu(g, { pos: [x, y, 0] });
    const wgsl = mod.runFn('g4_eval_field', [makeWgslInput([x, y, 0])]);
    assert.ok(Number.isFinite(cpu) && Number.isFinite(interp) && Number.isFinite(wgsl));
    approx(cpu, want, Math.max(1e-5, Math.abs(want) * 1e-6), `pow(${x},${y}) CPU`);
    approx(interp, want, Math.max(1e-5, Math.abs(want) * 1e-6), `pow(${x},${y}) interp`);
    approx(wgsl, want, Math.max(1e-5, Math.abs(want) * 1e-6), `pow(${x},${y}) WGSL`);
  }
});

// =========================================================================
// 5. Analytical Forward-Mode AD Bump Gradients (tested against real emitted WGSL + finite diff)
// =========================================================================
test('Phase 1.5: Analytical forward-mode AD height gradients match finite differences across all differentiable ops', () => {
  const cases = [
    ['linear_swizzle_vec', ({ pos, vec3 }) => vec3(pos.z, pos.x, pos.y).dot([2.0, -3.0, 4.5]), [0.4, -0.7, 1.2]],
    ['add_sub_mul_div_neg', ({ pos }) => pos.x.mul(pos.y).sub(pos.z.neg()).div(pos.x.mul(pos.x).add(2.0)), [0.8, -0.5, 0.3]],
    ['pow_2_3_frac_var', ({ pos, pow }) => pos.x.pow(2).add(pos.y.pow(3).mul(0.2)).add(pow(pos.z.abs().add(0.5), 1.6)).add(pow(pos.x.abs().add(0.6), pos.y.mul(0.3).add(1.2))), [0.7, 0.4, -0.8]],
    ['sqrt_abs_exp_log', ({ pos, sqrt, abs, exp, log }) => sqrt(pos.x.mul(pos.x).add(0.5)).add(abs(pos.y)).add(exp(pos.z.mul(0.4))).add(log(pos.x.abs().add(1.2))), [0.6, -0.9, 0.5]],
    ['sin_cos_tan', ({ pos, sin, cos, tan }) => sin(pos.x.mul(2.1)).add(cos(pos.y.mul(1.7))).add(tan(pos.z.mul(0.45))), [0.5, -0.3, 0.7]],
    ['min_max_clamp_sat', ({ pos, min, max, clamp, saturate }) => min(pos.x, pos.y.mul(2.0)).add(max(pos.z, 0.1)).add(clamp(pos.x.add(pos.y), -0.8, 0.8)).add(saturate(pos.z.mul(0.5).add(0.5))), [0.3, 0.25, 0.4]],
    ['mix_smoothstep', ({ pos, mix, smoothstep }) => mix(pos.x.mul(2.0), pos.y.mul(-1.5), smoothstep(-0.5, 1.2, pos.z)).add(smoothstep(1.0, -0.5, pos.x)), [0.2, 0.6, 0.35]],
    ['dot_length_distance', ({ pos, vec2, dot, length, distance }) => dot(pos, pos.yzx).mul(0.2).add(length(pos)).add(length(vec2(pos.x, pos.z))).add(distance(pos, [1.2, -0.5, 0.4])), [0.4, 0.8, -0.6]],
    ['noise2D_quintic', ({ pos }) => noise2D(pos.xz.mul(1.9)), [0.37, 0.12, -0.64]],
    ['noise3D_quintic', ({ pos, noise3D: n }) => n(pos.mul(2.1)), [-0.43, 0.72, 0.29]],
    ['fbm_3d_unrolled', ({ pos, fbm }) => fbm(pos.mul(1.7), 4, 2.03, 0.5), [0.55, -0.31, 0.84]],
    ['fbm_2d_unrolled', ({ pos, fbm }) => fbm(pos.xy.mul(2.3), 3, 2.1, 0.45), [-0.71, 0.48, 0.2]],
    ['ridged_3d_unrolled', ({ pos, ridged }) => ridged(pos.mul(1.6), 3, 2.05, 0.5), [0.33, 0.62, -0.51]],
    ['ridged_2d_unrolled', ({ pos, ridged }) => ridged(pos.yz.mul(1.8), 3, 2.0, 0.5), [0.2, -0.44, 0.73]],
    ['repeat_sphere', ({ pos, repeat, sdfSphere }) => sdfSphere(repeat(pos, [2.0, 2.0, 2.0]), 0.6), [0.35, -0.25, 0.42]],
    ['repeat_var_period', ({ pos, repeat, length }) => length(repeat(pos, [pos.z.abs().add(2.0), 2.5, 3.0])), [0.3, -0.4, 0.5]],
    ['sdfSphere_var_r', ({ pos, sdfSphere }) => sdfSphere(pos, pos.x.mul(0.2).add(0.8)), [0.5, -0.6, 0.4]],
    ['sdfBox_outside', ({ pos, sdfBox }) => sdfBox(pos, [0.4, 0.5, 0.6]), [0.9, 0.75, 0.1]],
    ['sdfBox_inside', ({ pos, sdfBox }) => sdfBox(pos, [1.0, 1.0, 1.0]), [0.8, -0.2, 0.3]],
    ['sdfBox_var_b', ({ pos, sdfBox, vec3 }) => sdfBox(pos, vec3(0.4, pos.x.abs().mul(0.2).add(0.3), 0.5)), [0.8, 0.7, 0.1]],
    ['vec_smoothstep_mix_pow', ({ pos, smoothstep, mix, clamp, pow, dot }) => dot(mix(smoothstep([0.0, -0.5, 0.1], [1.0, 0.8, 0.9], pos), clamp(pos.abs(), 0.1, 0.9), pos.yzx.saturate()), pow(pos.abs().add(0.4), [1.3, 2.0, 3.0])), [0.45, 0.25, 0.55]],
    ['oct1_fbm_ridged_2d_3d', ({ pos, fbm, ridged }) => fbm(pos.mul(1.9), 1).add(fbm(pos.xy.mul(2.1), 1)).add(ridged(pos.mul(1.7), 1)).add(ridged(pos.xz.mul(2.2), 1)), [0.42, -0.33, 0.61]],
    ['with_uniform_and_const_inputs', ({ pos, time, cameraPos, uniform, fbm, sin }) => fbm(pos.mul(uniform('freq', 2.0)), 3).mul(uniform('amp', 0.4)).add(sin(pos.x.mul(3.0).add(time)).mul(cameraPos.z.mul(0.25))), [0.41, -0.62, 0.27]],
  ];

  const eps = 1e-4;
  for (const [label, heightFn, p] of cases) {
    const mat = defineMaterial((ctx) => ({
      color: [0.6, 0.5, 0.4],
      height: heightFn(ctx),
    }), { id: `ad_${label}` });

    assert.equal(mat.fieldGraph.hasAnalyticalHeightGrad, true, `${label}: expected hasAnalyticalHeightGrad=true`);
    assert.equal(mat.fieldGraph.heightGradFn, 'g4_eval_material_height_grad');
    assert.match(mat.fieldGraph.wgsl, /fn g4_eval_material_height_grad\(/);
    assertNoReservedWords(mat.fieldGraph.wgsl, mat.fieldGraph.glsl, `AD_${label}`);

    // Execute the ACTUAL emitted WGSL `g4_eval_material_height_grad` function
    const mod = compileWgslModuleForTest(mat.fieldGraph.wgsl);
    const inp = makeWgslInput(p);
    const args = mat.fieldGraph.uniforms.length > 0
      ? [inp, mod.runFn('g4_default_uniforms', [])]
      : [inp];
    const gradWgsl = mod.runFn('g4_eval_material_height_grad', args);

    // Compare with central finite differences from CPU evaluator
    const evalH = (q) => mat.fieldGraph.cpu({ pos: q, uv: [0.25, 0.75], time: 0.5, cameraPos: [0, 0, 2] }).height;
    const fd = [
      (evalH([p[0] + eps, p[1], p[2]]) - evalH([p[0] - eps, p[1], p[2]])) / (2 * eps),
      (evalH([p[0], p[1] + eps, p[2]]) - evalH([p[0], p[1] - eps, p[2]])) / (2 * eps),
      (evalH([p[0], p[1], p[2] + eps]) - evalH([p[0], p[1], p[2] - eps])) / (2 * eps),
    ];
    approxVec(gradWgsl, fd, 2e-3, `AD height grad vs finite diff (${label})`);
  }

  // Custom fnName propagation
  const customFnMat = defineMaterial(({ pos, sin }) => ({ color: [0.5, 0.5, 0.5], height: sin(pos.x) }), { fnName: 'g4_my_mat' });
  assert.equal(customFnMat.fieldGraph.hasAnalyticalHeightGrad, true);
  assert.equal(customFnMat.fieldGraph.heightGradFn, 'g4_my_mat_height_grad');
  assert.match(customFnMat.fieldGraph.wgsl, /fn g4_my_mat_height_grad\(/);

  // Graceful fallback (hasAnalyticalHeightGrad = false) for constant, non-pos, and discontinuous heights
  const fallbacks = [
    defineMaterial(() => ({ color: [0.5, 0.5, 0.5] })),
    defineMaterial(() => ({ color: [0.5, 0.5, 0.5], height: 0.25 })),
    defineMaterial(({ uv }) => ({ color: [0.5, 0.5, 0.5], height: uv.x.sin() })),
    defineMaterial(({ pos, uv, sin, fbm }) => ({ color: [0.5, 0.5, 0.5], height: fbm(pos.mul(2.0), 3).mul(0.02).add(sin(uv.x.mul(40.0)).mul(0.01)) })),
    defineMaterial(({ pos, localPos, sin }) => ({ color: [0.5, 0.5, 0.5], height: sin(pos.x).add(sin(localPos.y.mul(8.0))) })),
    defineMaterial(({ pos, voronoi: v }) => ({ color: [0.5, 0.5, 0.5], height: v(pos) })),
    defineMaterial(({ pos, checker }) => ({ color: [0.5, 0.5, 0.5], height: checker(pos) })),
    defineMaterial(({ pos, step }) => ({ color: [0.5, 0.5, 0.5], height: step(0.5, pos.x) })),
    defineMaterial(({ pos, floor }) => ({ color: [0.5, 0.5, 0.5], height: floor(pos.x) })),
    defineMaterial(({ pos, fract }) => ({ color: [0.5, 0.5, 0.5], height: fract(pos.x) })),
  ];
  for (const m of fallbacks) {
    assert.equal(m.fieldGraph.hasAnalyticalHeightGrad, false);
    assert.equal(m.fieldGraph.heightGradFn, null);
    assert.doesNotMatch(m.fieldGraph.wgsl, /_height_grad\(/);
  }
});

// =========================================================================
// 6. std140 Uniform Buffer Layout & Packing
// =========================================================================
test('Phase 1.6: std140 uniform buffer layout alignment, padding, packing & fieldGraph attachment', () => {
  // Empty
  const empty = layoutFieldUniformsStd140([]);
  assert.equal(empty.byteLength, 0);
  assert.deepEqual(empty.fields, []);
  assert.equal(packFieldUniformsStd140([]).byteLength, 0);

  // Tight std140 packing: [bool(0..4), vec2(8..16), vec3(16..28), f32(28..32), vec4(32..48)] => 48 bytes
  const decls = [
    { name: 'flag', type: 'bool', defaultValue: true },
    { name: 'scale2', type: 'vec2', defaultValue: [1.5, -2.5] },
    { name: 'tint', type: 'vec3', defaultValue: [0.2, 0.4, 0.6] },
    { name: 'gain', type: 'f32', defaultValue: 3.25 },
    { name: 'params', type: 'vec4', defaultValue: [1, 2, 3, 4] },
  ];
  const layout = layoutFieldUniformsStd140(decls);
  assert.equal(layout.byteLength, 48);
  assert.equal(layout.floatCount, 12);
  assert.equal(layout.byName.flag.offset, 0);
  assert.equal(layout.byName.scale2.offset, 8);
  assert.equal(layout.byName.tint.offset, 16);
  assert.equal(layout.byName.gain.offset, 28); // fits right after vec3 (16 + 12 = 28)!
  assert.equal(layout.byName.params.offset, 32);

  // [f32(0..4), vec3(16..28)] => padded to 32 bytes
  const l2 = layoutFieldUniformsStd140([{ name: 'a', type: 'f32', defaultValue: 1 }, { name: 'b', type: 'vec3', defaultValue: [2, 3, 4] }]);
  assert.equal(l2.byName.a.offset, 0);
  assert.equal(l2.byName.b.offset, 16);
  assert.equal(l2.byteLength, 32);

  // Pack defaults & overrides
  const packed = packFieldUniformsStd140(layout, { gain: 7.5, flag: false, tint: [0.9, 0.8, 0.7] });
  assert.ok(packed instanceof Float32Array);
  assert.equal(packed.byteLength, 48);
  const u32 = new Uint32Array(packed.buffer);
  assert.equal(u32[0], 0); // flag = false
  assert.equal(u32[1], 0); // padding byte zeroed
  approx(packed[2], 1.5, 1e-6);
  approx(packed[3], -2.5, 1e-6);
  approx(packed[4], 0.9, 1e-6);
  approx(packed[5], 0.8, 1e-6);
  approx(packed[6], 0.7, 1e-6);
  approx(packed[7], 7.5, 1e-6);
  approx(packed[8], 1, 1e-6);
  approx(packed[11], 4, 1e-6);

  // Pre-allocated outBuf (ArrayBuffer & Float32Array) + undersized throws RangeError
  const target = new Float32Array(12);
  const res = packFieldUniformsStd140(decls, { flag: true }, target);
  assert.equal(res, target);
  assert.equal(new Uint32Array(target.buffer)[0], 1);
  assert.throws(() => packFieldUniformsStd140(decls, {}, new ArrayBuffer(16)), RangeError);

  // Attached automatically to compileField & defineMaterial().fieldGraph
  const mat = defineMaterial(({ pos, uniform }) => ({
    color: uniform('tint', 'vec3', [0.8, 0.2, 0.1]),
    roughness: uniform('rough', 'f32', 0.35),
    height: pos.x.mul(uniform('bump', 'f32', 0.1)),
  }));
  assert.equal(mat.fieldGraph.uniformLayout.byteLength, 32);
  assert.equal(mat.fieldGraph.uniformLayout.byName.tint.offset, 0);
  assert.equal(mat.fieldGraph.uniformLayout.byName.rough.offset, 12);
  assert.equal(mat.fieldGraph.uniformLayout.byName.bump.offset, 16);
});

// =========================================================================
// 7. Extended Material Channels (ao, sheen, transmission) & buildHoistBakeWgsl
// =========================================================================
test('Phase 1.7: Optional ao/sheen/transmission channels & buildHoistBakeWgsl for static & mixed graphs', () => {
  // Default MaterialSample keys remain untouched when optional channels are NOT authored
  const plain = defineMaterial(({ pos, fbm }) => ({ color: [0.4, 0.5, 0.6], roughness: fbm(pos, 2) }));
  const plainSample = plain.fieldGraph.cpu({ pos: [0.1, 0.2, 0.3] });
  assert.deepEqual(Object.keys(plainSample).sort(), ['clearcoat', 'color', 'emissive', 'height', 'metallic', 'roughness']);
  assert.doesNotMatch(plain.fieldGraph.wgsl, /\bao\s*:/);
  assert.doesNotMatch(plain.fieldGraph.wgsl, /\bsheen\s*:/);
  assert.doesNotMatch(plain.fieldGraph.wgsl, /\btransmission\s*:/);

  // Authored optional channels (ao, sheen, transmission) work in defineMaterial & compileMaterial without warnings
  const warnings = [];
  const origWarn = console.warn;
  console.warn = (m) => warnings.push(String(m));
  let extMat;
  try {
    extMat = defineMaterial('velvet_glass', ({ pos, cavity, fbm }) => ({
      color: [0.3, 0.1, 0.5],
      roughness: 0.35,
      metallic: 0.0,
      height: fbm(pos.mul(2.0), 3).mul(0.05),
      ao: cavity.mul(0.5).add(0.5),
      sheen: fbm(pos.mul(4.0), 2).mul(0.8),
      transmission: pos.y.saturate().mul(0.6).add(0.2),
    }));
    normalizeMaterial(extMat);
  } finally {
    console.warn = origWarn;
  }
  assert.deepEqual(warnings, [], `Unexpected warnings: ${warnings.join('\n')}`);
  assert.deepEqual(extMat.fieldGraph.extendedChannels, ['ao', 'sheen', 'transmission']);
  assert.equal(materialLayer(extMat), 'glass');
  assert.match(extMat.fieldGraph.wgsl, /\bao\s*:\s*f32/);
  assert.match(extMat.fieldGraph.wgsl, /\bsheen\s*:\s*f32/);
  assert.match(extMat.fieldGraph.wgsl, /\btransmission\s*:\s*f32/);
  assert.match(extMat.fieldGraph.glsl, /\bfloat\s+ao;/);
  assert.match(extMat.fieldGraph.glsl, /\bfloat\s+sheen;/);
  assert.match(extMat.fieldGraph.glsl, /\bfloat\s+transmission;/);
  assertNoReservedWords(extMat.fieldGraph.wgsl, extMat.fieldGraph.glsl, 'extended_channels');

  const s = extMat.fieldGraph.cpu({ pos: [0.2, 0.5, 0.1], cavity: 0.6 });
  approx(s.ao, 0.8, 1e-6);
  assert.ok(s.sheen >= 0 && s.sheen <= 0.8);
  approx(s.transmission, 0.5, 1e-6);

  // compileMaterial alias
  const cm = compileMaterial(({ pos }) => ({ color: [1, 0, 0], ao: 0.9, sheen: 0.4 }));
  assert.equal(cm.type, 'material');
  approx(cm.cpu({ pos: [0, 0, 0] }).ao, 0.9, 1e-6);
  approx(cm.cpu({ pos: [0, 0, 0] }).sheen, 0.4, 1e-6);

  // buildHoistBakeWgsl on fully static material (executes emitted WGSL bake function!)
  const staticBake = buildHoistBakeWgsl(extMat);
  assert.equal(staticBake.isFullyStatic, true);
  assert.equal(staticBake.dynamicChannels.length, 0);
  assert.match(staticBake.wgsl, /struct G4HoistBakeOut/);
  assert.match(staticBake.wgsl, /fn g4_eval_hoist_bake\(pos: vec3<f32>, normal: vec3<f32>, uv: vec2<f32>\) -> G4HoistBakeOut/);
  assertNoReservedWords(staticBake.wgsl, null, 'hoist_bake_static');

  const bakeMod = compileWgslModuleForTest(staticBake.wgsl);
  const baked = bakeMod.runFn('g4_eval_hoist_bake', [mkVec('f', [0.2, 0.5, 0.1]), mkVec('f', [0, 1, 0]), mkVec('f', [0.5, 0.5])]);
  const expectedCpu = extMat.fieldGraph.cpu({ pos: [0.2, 0.5, 0.1], normal: [0, 1, 0], uv: [0.5, 0.5], cavity: 1.0 });
  approxVec(baked.albedo, expectedCpu.color, 1e-5, 'hoist bake albedo');
  approx(baked.roughness, expectedCpu.roughness, 1e-5, 'hoist bake roughness');
  approx(baked.height, expectedCpu.height, 1e-5, 'hoist bake height');
  approx(baked.ao, expectedCpu.ao, 1e-5, 'hoist bake ao');
  approx(baked.sheen, expectedCpu.sheen, 1e-5, 'hoist bake sheen');
  approx(baked.transmission, expectedCpu.transmission, 1e-5, 'hoist bake transmission');

  // buildHoistBakeWgsl on mixed dynamic/static material with @hoist-candidate static subgraphs
  const mixed = defineMaterial(({ pos, time, fbm, ridged, mix, color, sin }) => ({
    color: mix(color('#223344'), color('#dd8844'), fbm(pos.mul(2.5), 4).mul(sin(time).mul(0.5).add(0.5))),
    roughness: ridged(pos.mul(3.0), 3).mul(0.5).add(0.25),
    metallic: 0.1,
  }));
  const mixedBake = buildHoistBakeWgsl(mixed);
  assert.equal(mixedBake.isFullyStatic, false);
  assert.ok(mixedBake.dynamicChannels.includes('color'));
  assert.ok(mixedBake.staticChannels.includes('roughness'));
  assert.ok(mixedBake.sliceCount >= 1, 'Expected at least 1 packed RGBA slice for @hoist-candidate');
  assert.match(mixedBake.wgsl, /fn g4_eval_hoist_slice_0\(/);
  assertNoReservedWords(mixedBake.wgsl, null, 'hoist_bake_mixed');

  const mixedMod = compileWgslModuleForTest(mixedBake.wgsl);
  const slice0 = mixedMod.runFn('g4_eval_hoist_slice_0', [mkVec('f', [0.4, -0.3, 0.8]), mkVec('f', [0, 1, 0]), mkVec('f', [0.5, 0.5])]);
  assert.equal(slice0.length, 4);
  for (const v of slice0) assert.ok(Number.isFinite(v));

  // Verify static uniform overrides in buildHoistBakeWgsl
  const uniStatic = defineMaterial(({ pos, uniform, fbm }) => ({
    color: [0.5, 0.5, 0.5],
    roughness: fbm(pos.mul(uniform('sc', 'f32', 1.0, { static: true })), 2),
  }));
  const uniBake = buildHoistBakeWgsl(uniStatic, { uniforms: { sc: 3.5 } });
  assert.match(uniBake.wgsl, /g4_hoist_uniforms\(\)/);
  assert.match(uniBake.wgsl, /3\.5/);
  assertNoReservedWords(uniBake.wgsl, null, 'hoist_bake_uniforms');

  // Verify multi-slice packing (> 4 channels across multiple @hoist-candidate static subgraphs) + includeStructs:false
  const multiHoist = defineMaterial(({ pos, time, fbm, ridged, voronoi: v, mix, color, sin }) => ({
    color: mix(
      mix(color('#112233'), color('#ccaa88'), fbm(pos.mul(2.0), 4)),
      color('#ffffff'),
      sin(time).mul(0.5).add(0.5).mul(ridged(pos.mul(3.0), 3)),
    ),
    roughness: v(pos.mul(4.0), 'all').y.mul(sin(time).mul(0.1).add(0.5)),
  }));
  const multiBake = buildHoistBakeWgsl(multiHoist, { includeStructs: false, fnName: 'g4_custom_bake', sliceFnPrefix: 'g4_sl' });
  assert.ok(multiBake.sliceCount >= 1);
  assert.doesNotMatch(multiBake.wgsl, /struct G4FieldInput/);
  assert.match(multiBake.wgsl, /fn g4_custom_bake\(/);
  assert.match(multiBake.wgsl, /fn g4_sl_0\(/);
  assertNoReservedWords(multiBake.wgsl, null, 'hoist_bake_multi');
});
