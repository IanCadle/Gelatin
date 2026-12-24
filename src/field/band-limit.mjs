// @gelatin/engine/field/band-limit — Analytic pixel-footprint propagation & band-limited procedural nodes
// (`noise`, `fbm`, `ridged`, `voronoi`, `checker`) + lost-bump-to-roughness variance transfer.
// Zero `fwidth`/`dpdx`/`dpdy` inside field graphs or loops; preserves exact analytical AD height gradients.

import { warnOnce } from '../core/index.mjs';
import { fmtFloat, TYPE_WIDTH } from './ast.mjs';

export const BL_OPS = /* @__PURE__ */ new Set([
  'noise2D', 'noise3D', 'fbm', 'fbm2D', 'ridged', 'ridged2D',
  'voronoi', 'voronoi2D', 'voronoi2Ext', 'voronoi3Ext', 'checker',
]);

export const BL_MEANS = /* @__PURE__ */ Object.freeze({
  noise: 0.5,
  ridged2d: 0.6654,
  ridged3d: 0.6332,
  voronoi2d: 0.4294,
  voronoi3d: 0.5203,
  voronoi2Edge: 0.1664,
  voronoi3Edge: 0.1278,
  voronoiId: 0.5,
  checker: 0.5,
});

// Empirical per-axis gradient variance E[(df/dx)^2] of each unit-scale procedural primitive
export const BL_SLOPE_VAR = /* @__PURE__ */ Object.freeze({
  noise: 0.122,
  ridged: 1.33,
  voronoi: 0.45,
  checker: 0.5,
});

export const BL_HELPER_ORDER = [
  'bl_fade',
  'noise2d_bl',
  'noise2d_bl_d',
  'noise3d_bl',
  'noise3d_bl_d',
  'voronoi2d_bl',
  'voronoi2_ext_bl',
  'voronoi_bl',
  'voronoi3_ext_bl',
  'checker_axis',
  'checker_bl',
];

const WGSL_T = { f32: 'f32', vec2: 'vec2<f32>', vec3: 'vec3<f32>', vec4: 'vec4<f32>' };
const GLSL_T = { f32: 'float', vec2: 'vec2', vec3: 'vec3', vec4: 'vec4' };
const SWIZ_IDX = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3 };

function typeStr(type, target) {
  return target === 'wgsl' ? WGSL_T[type] : GLSL_T[type];
}

function litSplat(valStr, type, target) {
  return type === 'f32' ? valStr : `${typeStr(type, target)}(${valStr})`;
}

export function emitScalarFw(fwExpr, type, target) {
  if (type === 'f32') return fwExpr;
  if (type === 'vec2') return `max(${fwExpr}.x, ${fwExpr}.y)`;
  if (type === 'vec3') return `max(${fwExpr}.x, max(${fwExpr}.y, ${fwExpr}.z))`;
  return `max(max(${fwExpr}.x, ${fwExpr}.y), max(${fwExpr}.z, ${fwExpr}.w))`;
}

// ---------------------------------------------------------------------------
// Static Backward/Forward Reachability Plan for DAG Graphs
// ---------------------------------------------------------------------------

export function planBandLimit(graph, { bumpScale = 0.35 } = {}) {
  // 1. Backward reachability: nodes needed to compute coordinate footprints of BL_OPS
  const needFwKeys = new Set();
  const q = [];
  for (const node of graph.topoNodes) {
    if (BL_OPS.has(node.op) && node.args[0]) {
      if (!needFwKeys.has(node.args[0].key)) {
        needFwKeys.add(node.args[0].key);
        q.push(node.args[0]);
      }
    }
  }
  while (q.length > 0) {
    const n = q.pop();
    for (const c of n.args) {
      if (c && !needFwKeys.has(c.key)) {
        needFwKeys.add(c.key);
        q.push(c);
      }
    }
  }

  // 2. Forward propagation: which needed nodes actually have non-zero footprint from pos/uv/localPos
  const hasFwKeys = new Set();
  let needDpPos = false;
  let needDpUv = false;
  let needDpLocalPos = false;
  const zeroDerivOps = new Set(['floor', 'ceil', 'round', 'sign', 'step', 'lt', 'le', 'gt', 'ge', 'eq', 'ne']);

  for (const node of graph.topoNodes) {
    if (!needFwKeys.has(node.key)) continue;
    if (node.type === 'bool') continue;
    if (node.op === 'input') {
      if (node.value === 'pos') { hasFwKeys.add(node.key); needDpPos = true; }
      else if (node.value === 'uv') { hasFwKeys.add(node.key); needDpUv = true; }
      else if (node.value === 'localPos') { hasFwKeys.add(node.key); needDpLocalPos = true; }
      continue;
    }
    if (node.op === 'const' || node.op === 'uniform' || zeroDerivOps.has(node.op)) continue;
    if (node.op === 'select') {
      if (hasFwKeys.has(node.args[1]?.key) || hasFwKeys.has(node.args[2]?.key)) hasFwKeys.add(node.key);
      continue;
    }
    if (node.op === 'repeat' || node.op === 'mod' || node.op === 'fract' || node.op === 'clamp' || node.op === 'saturate') {
      if (hasFwKeys.has(node.args[0]?.key)) hasFwKeys.add(node.key);
      continue;
    }
    if (node.args.some((c) => hasFwKeys.has(c.key))) {
      hasFwKeys.add(node.key);
    }
  }

  // 3. Band-limited procedural nodes whose coordinate has a non-zero footprint
  const blNodeKeys = new Set();
  for (const node of graph.topoNodes) {
    if (BL_OPS.has(node.op) && node.args[0] && hasFwKeys.has(node.args[0].key)) {
      blNodeKeys.add(node.key);
    }
  }

  // 4. Lost bump variance reachability inside `height` channel (if material with non-const height & bumpScale > 0)
  const heightSubKeys = new Set();
  const heightVarKeys = new Set();
  if (graph.isMaterial && bumpScale > 0 && graph.channels?.height && graph.channels.height.op !== 'const' && blNodeKeys.size > 0) {
    const hStack = [graph.channels.height];
    while (hStack.length > 0) {
      const n = hStack.pop();
      if (!n || heightSubKeys.has(n.key)) continue;
      heightSubKeys.add(n.key);
      for (const c of n.args) if (c && !heightSubKeys.has(c.key)) hStack.push(c);
    }
    for (const node of graph.topoNodes) {
      if (!heightSubKeys.has(node.key)) continue;
      if (blNodeKeys.has(node.key)) {
        heightVarKeys.add(node.key);
      } else if (node.type !== 'bool' && !zeroDerivOps.has(node.op)) {
        if (node.op === 'select') {
          if (heightVarKeys.has(node.args[1]?.key) || heightVarKeys.has(node.args[2]?.key)) heightVarKeys.add(node.key);
        } else if (node.op === 'smoothstep') {
          if (heightVarKeys.has(node.args[2]?.key)) heightVarKeys.add(node.key);
        } else if (node.op === 'clamp' || node.op === 'saturate' || node.op === 'pow') {
          if (heightVarKeys.has(node.args[0]?.key)) heightVarKeys.add(node.key);
        } else if (node.args.some((c) => heightVarKeys.has(c.key))) {
          heightVarKeys.add(node.key);
        }
      }
    }
  }

  const hasLostBump = Boolean(graph.channels?.height && heightVarKeys.has(graph.channels.height.key));
  if (hasLostBump) needDpPos = true;

  return {
    hasAny: blNodeKeys.size > 0,
    needFwKeys,
    hasFwKeys,
    blNodeKeys,
    needDpPos,
    needDpUv,
    needDpLocalPos,
    heightVarKeys,
    hasLostBump,
    bumpScale,
  };
}

// ---------------------------------------------------------------------------
// Helper Registration & Procedural Call Emission (WGSL & GLSL)
// ---------------------------------------------------------------------------

export function addBandLimitHelpers(helperSet, node, { isAd = false, hasLostVar = false } = {}) {
  const op = node.op;
  if (op === 'checker') {
    helperSet.add('checker_axis');
    helperSet.add('checker_bl');
    return;
  }
  helperSet.add('bl_fade');
  if (op === 'noise2D') {
    helperSet.add('pcg2d'); helperSet.add('hash_lat2'); helperSet.add('grad2_vec');
    helperSet.add(isAd ? 'noise2d_d' : 'noise2d');
    helperSet.add(isAd ? 'noise2d_bl_d' : 'noise2d_bl');
  } else if (op === 'noise3D') {
    helperSet.add('pcg3d'); helperSet.add('hash_lat');
    helperSet.add(isAd ? 'grad3_vec' : 'grad3');
    helperSet.add(isAd ? 'noise3d_d' : 'noise3d');
    helperSet.add(isAd ? 'noise3d_bl_d' : 'noise3d_bl');
  } else if (op === 'fbm2D' || op === 'ridged2D') {
    const oct = node.value.octaves;
    helperSet.add('pcg2d'); helperSet.add('hash_lat2'); helperSet.add('grad2_vec');
    helperSet.add(isAd ? 'noise2d_d' : 'noise2d');
    helperSet.add(`${op === 'fbm2D' ? 'fbm2d' : 'ridged2d'}_bl${isAd ? '_d' : ''}_${oct}`);
    if (hasLostVar) helperSet.add(`fractal_lvar_${oct}`);
  } else if (op === 'fbm' || op === 'ridged') {
    const oct = node.value.octaves;
    helperSet.add('pcg3d'); helperSet.add('hash_lat');
    helperSet.add(isAd ? 'grad3_vec' : 'grad3');
    helperSet.add(isAd ? 'noise3d_d' : 'noise3d');
    helperSet.add(`${op}_bl${isAd ? '_d' : ''}_${oct}`);
    if (hasLostVar) helperSet.add(`fractal_lvar_${oct}`);
  } else if (op === 'voronoi') {
    helperSet.add('pcg3d'); helperSet.add('hash33'); helperSet.add('voronoi');
    helperSet.add('voronoi_bl');
  } else if (op === 'voronoi2D') {
    helperSet.add('pcg2d'); helperSet.add('hash22'); helperSet.add('voronoi2d');
    helperSet.add('voronoi2d_bl');
  } else if (op === 'voronoi3Ext') {
    helperSet.add('pcg3d'); helperSet.add('hash33'); helperSet.add('hash3'); helperSet.add('voronoi3_ext');
    helperSet.add('voronoi3_ext_bl');
  } else if (op === 'voronoi2Ext') {
    helperSet.add('pcg2d'); helperSet.add('hash22'); helperSet.add('hash2'); helperSet.add('voronoi2_ext');
    helperSet.add('voronoi2_ext_bl');
  }
}

export function emitBandLimitCall(node, a0, fwVecExpr, fwScalarExpr, isAd = false) {
  const op = node.op;
  if (op === 'checker') return `g4_checker_bl(${a0}, ${fwVecExpr})`;
  if (op === 'noise2D') return `g4_noise2d_bl${isAd ? '_d' : ''}(${a0}, ${fwScalarExpr})`;
  if (op === 'noise3D') return `g4_noise3d_bl${isAd ? '_d' : ''}(${a0}, ${fwScalarExpr})`;
  if (op === 'fbm') return `g4_fbm_bl${isAd ? '_d' : ''}_${node.value.octaves}(${a0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)}, ${fwScalarExpr})`;
  if (op === 'fbm2D') return `g4_fbm2d_bl${isAd ? '_d' : ''}_${node.value.octaves}(${a0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)}, ${fwScalarExpr})`;
  if (op === 'ridged') return `g4_ridged_bl${isAd ? '_d' : ''}_${node.value.octaves}(${a0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)}, ${fwScalarExpr})`;
  if (op === 'ridged2D') return `g4_ridged2d_bl${isAd ? '_d' : ''}_${node.value.octaves}(${a0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)}, ${fwScalarExpr})`;
  if (op === 'voronoi') return `g4_voronoi_bl(${a0}, ${fwScalarExpr})`;
  if (op === 'voronoi2D') return `g4_voronoi2_bl(${a0}, ${fwScalarExpr})`;
  if (op === 'voronoi3Ext') return `g4_voronoi3_ext_bl(${a0}, ${fwScalarExpr})`;
  if (op === 'voronoi2Ext') return `g4_voronoi2_ext_bl(${a0}, ${fwScalarExpr})`;
  return null;
}

// ---------------------------------------------------------------------------
// Footprint Propagation Expression Emitter (WGSL & GLSL)
// ---------------------------------------------------------------------------

export function emitFwExpr(node, target, fwRef, valRef, hasFw, inputPrefix = 'inp.') {
  const isWgsl = target === 'wgsl';
  const t = node.type;
  const zero = litSplat('0.0', t, target);
  const eps = (ty) => litSplat('1e-6', ty, target);
  const eps2 = (ty) => litSplat('1e-12', ty, target);
  const sel = (fVal, tVal, cond) => (isWgsl ? `select(${fVal}, ${tVal}, ${cond})` : `((${cond}) ? (${tVal}) : (${fVal}))`);
  const a = node.args;

  switch (node.op) {
    case 'input':
      if (node.value === 'pos') return `${inputPrefix}dpPos`;
      if (node.value === 'uv') return `${inputPrefix}dpUv`;
      if (node.value === 'localPos') return `${inputPrefix}dpLocalPos`;
      return zero;
    case 'swizzle':
      return `${fwRef(a[0])}.${node.value}`;
    case 'splat':
      return `${typeStr(t, target)}(${fwRef(a[0])})`;
    case 'construct': {
      const parts = a.map((c) => (hasFw(c) ? fwRef(c) : litSplat('0.0', c.type, target)));
      return `${typeStr(t, target)}(${parts.join(', ')})`;
    }
    case 'neg':
    case 'abs':
    case 'sin':
    case 'cos':
    case 'repeat':
    case 'mod':
    case 'fract':
    case 'clamp':
    case 'saturate':
      return fwRef(a[0]);
    case 'add':
    case 'sub': {
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]);
      if (h0 && h1) return `(${fwRef(a[0])} + ${fwRef(a[1])})`;
      return h0 ? fwRef(a[0]) : fwRef(a[1]);
    }
    case 'mul': {
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]);
      const t0 = h0 ? `(${fwRef(a[0])} * abs(${valRef(a[1])}))` : '';
      const t1 = h1 ? `(abs(${valRef(a[0])}) * ${fwRef(a[1])})` : '';
      return h0 && h1 ? `(${t0} + ${t1})` : (t0 || t1);
    }
    case 'div': {
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]);
      const v1 = valRef(a[1]), e1 = eps(a[1].type), e12 = eps2(a[1].type);
      const t0 = h0 ? `(${fwRef(a[0])} / max(abs(${v1}), ${e1}))` : '';
      const t1 = h1 ? `((abs(${valRef(a[0])}) * ${fwRef(a[1])}) / max(${v1} * ${v1}, ${e12}))` : '';
      return h0 && h1 ? `(${t0} + ${t1})` : (t0 || t1);
    }
    case 'sqrt':
      return `((${fwRef(a[0])} * 0.5) / sqrt(max(abs(${valRef(a[0])}), ${eps(t)})))`;
    case 'exp':
      return `(${fwRef(a[0])} * abs(${valRef(node)}))`;
    case 'log':
      return `(${fwRef(a[0])} / max(abs(${valRef(a[0])}), ${eps(t)}))`;
    case 'pow': {
      const v0 = valRef(a[0]), v1 = valRef(a[1]);
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]);
      const one = litSplat('1.0', t, target);
      const t0 = h0 ? `(${fwRef(a[0])} * (abs(${v1}) * pow(max(abs(${v0}), ${litSplat('1e-4', t, target)}), ${v1} - ${one})))` : '';
      const t1 = h1 ? `(${fwRef(a[1])} * (abs(${valRef(node)}) * abs(log(max(abs(${v0}), ${litSplat('1e-4', t, target)})))))` : '';
      return h0 && h1 ? `(${t0} + ${t1})` : (t0 || t1);
    }
    case 'min':
    case 'max': {
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]);
      if (h0 && h1) return `max(${fwRef(a[0])}, ${fwRef(a[1])})`;
      return h0 ? fwRef(a[0]) : fwRef(a[1]);
    }
    case 'mix': {
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]), h2 = hasFw(a[2]);
      const mt = `clamp(${valRef(a[2])}, ${litSplat('0.0', a[2].type, target)}, ${litSplat('1.0', a[2].type, target)})`;
      let base = '';
      if (h0 || h1) base = `mix(${h0 ? fwRef(a[0]) : zero}, ${h1 ? fwRef(a[1]) : zero}, ${mt})`;
      const tTerm = h2 ? `(abs(${valRef(a[1])} - ${valRef(a[0])}) * ${fwRef(a[2])})` : '';
      return base && tTerm ? `(${base} + ${tTerm})` : (base || tTerm);
    }
    case 'smoothstep': {
      const h2 = hasFw(a[2]);
      if (!h2) return zero;
      return `((${fwRef(a[2])} * 1.5) / max(abs(${valRef(a[1])} - ${valRef(a[0])}), ${eps(t)}))`;
    }
    case 'select': {
      const h1 = hasFw(a[1]), h2 = hasFw(a[2]);
      const cond = a[0].type === 'bool' ? valRef(a[0]) : `(${valRef(a[0])} > 0.0)`;
      return sel(h2 ? fwRef(a[2]) : zero, h1 ? fwRef(a[1]) : zero, cond);
    }
    case 'length':
      return emitScalarFw(fwRef(a[0]), a[0].type, target);
    case 'distance': {
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]);
      const s0 = h0 ? emitScalarFw(fwRef(a[0]), a[0].type, target) : '';
      const s1 = h1 ? emitScalarFw(fwRef(a[1]), a[1].type, target) : '';
      return h0 && h1 ? `(${s0} + ${s1})` : (s0 || s1);
    }
    case 'dot': {
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]);
      const s0 = h0 ? `length(${fwRef(a[0])} * ${valRef(a[1])})` : '';
      const s1 = h1 ? `length(${valRef(a[0])} * ${fwRef(a[1])})` : '';
      return h0 && h1 ? `(${s0} + ${s1})` : (s0 || s1);
    }
    case 'normalize':
      return `(${fwRef(a[0])} / max(length(${valRef(a[0])}), 1e-6))`;
    case 'atan2': {
      const h0 = hasFw(a[0]), h1 = hasFw(a[1]);
      const vy = valRef(a[0]), vx = valRef(a[1]);
      const num0 = h0 ? `(abs(${vx}) * ${fwRef(a[0])})` : '';
      const num1 = h1 ? `(abs(${vy}) * ${fwRef(a[1])})` : '';
      const num = h0 && h1 ? `(${num0} + ${num1})` : (num0 || num1);
      return `(${num} / max(${vx} * ${vx} + ${vy} * ${vy}, ${eps(t)}))`;
    }
    case 'noise2D':
    case 'noise3D':
    case 'fbm':
    case 'fbm2D':
    case 'ridged':
    case 'ridged2D':
    case 'voronoi':
    case 'voronoi2D':
    case 'voronoi2Ext':
    case 'voronoi3Ext':
    case 'checker': {
      // Domain-warping: bounded procedural value in [0,1] varies by at most ~0.5*fw*fade(fw) per pixel
      const sFw = emitScalarFw(fwRef(a[0]), a[0].type, target);
      const scale = `(min(${sFw}, 0.5) * g4_bl_fade(${sFw}))`;
      return node.type === 'f32' ? scale : `${typeStr(t, target)}(${scale})`;
    }
    default:
      return zero;
  }
}

// ---------------------------------------------------------------------------
// Lost Bump Slope-Variance Propagation Emitter (scalar f32, WGSL & GLSL)
// ---------------------------------------------------------------------------

function scalarSqExpr(valExpr, type) {
  if (type === 'f32') return `(${valExpr} * ${valExpr})`;
  const invW = 1 / (TYPE_WIDTH[type] || 1);
  return `(dot(${valExpr}, ${valExpr}) * ${fmtFloat(invW)})`;
}

export function emitLostVarExpr(node, target, lvRef, valRef, hasLv, fwScalarRef, dpRefVar) {
  const isWgsl = target === 'wgsl';
  const sel = (fVal, tVal, cond) => (isWgsl ? `select(${fVal}, ${tVal}, ${cond})` : `((${cond}) ? (${tVal}) : (${fVal}))`);
  const a = node.args;

  if (BL_OPS.has(node.op)) {
    const fwS = fwScalarRef(node.args[0]);
    const freqExpr = sel('0.0', `min(${fwS} / ${dpRefVar}, 10000.0)`, `${dpRefVar} > 1e-6`);
    const f2 = `(${freqExpr} * ${freqExpr})`;
    if (node.op === 'noise2D' || node.op === 'noise3D') {
      const w = `g4_bl_fade(${fwS})`;
      return `(${fmtFloat(BL_SLOPE_VAR.noise)} * (1.0 - ${w} * ${w}) * ${f2})`;
    }
    if (node.op === 'fbm' || node.op === 'fbm2D') {
      return `(${fmtFloat(BL_SLOPE_VAR.noise)} * g4_fractal_lvar_${node.value.octaves}(${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)}, ${fwS}) * ${f2})`;
    }
    if (node.op === 'ridged' || node.op === 'ridged2D') {
      return `(${fmtFloat(BL_SLOPE_VAR.ridged)} * g4_fractal_lvar_${node.value.octaves}(${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)}, ${fwS}) * ${f2})`;
    }
    if (node.op === 'voronoi' || node.op === 'voronoi2D' || node.op === 'voronoi2Ext' || node.op === 'voronoi3Ext') {
      const w = `g4_bl_fade(${fwS})`;
      return `(${fmtFloat(BL_SLOPE_VAR.voronoi)} * (1.0 - ${w} * ${w}) * ${f2})`;
    }
    if (node.op === 'checker') {
      const w = `clamp(1.0 - ${fwS} * 0.5, 0.0, 1.0)`;
      return `(${fmtFloat(BL_SLOPE_VAR.checker)} * (1.0 - ${w} * ${w}) * ${f2})`;
    }
  }

  switch (node.op) {
    case 'add':
    case 'sub': {
      const h0 = hasLv(a[0]), h1 = hasLv(a[1]);
      return h0 && h1 ? `(${lvRef(a[0])} + ${lvRef(a[1])})` : (h0 ? lvRef(a[0]) : lvRef(a[1]));
    }
    case 'neg':
    case 'abs':
    case 'clamp':
    case 'saturate':
    case 'swizzle':
    case 'splat':
    case 'sin':
    case 'cos':
      return lvRef(a[0]);
    case 'mul': {
      const h0 = hasLv(a[0]), h1 = hasLv(a[1]);
      const t0 = h0 ? `(${lvRef(a[0])} * ${scalarSqExpr(valRef(a[1]), a[1].type)})` : '';
      const t1 = h1 ? `(${lvRef(a[1])} * ${scalarSqExpr(valRef(a[0]), a[0].type)})` : '';
      return h0 && h1 ? `(${t0} + ${t1})` : (t0 || t1);
    }
    case 'div': {
      const h0 = hasLv(a[0]), h1 = hasLv(a[1]);
      const b2 = `max(${scalarSqExpr(valRef(a[1]), a[1].type)}, 1e-12)`;
      const t0 = h0 ? `(${lvRef(a[0])} / ${b2})` : '';
      const t1 = h1 ? `((${lvRef(a[1])} * ${scalarSqExpr(valRef(a[0]), a[0].type)}) / (${b2} * ${b2}))` : '';
      return h0 && h1 ? `(${t0} + ${t1})` : (t0 || t1);
    }
    case 'mix': {
      const h0 = hasLv(a[0]), h1 = hasLv(a[1]), h2 = hasLv(a[2]);
      const mt = a[2].type === 'f32' ? `clamp(${valRef(a[2])}, 0.0, 1.0)` : `clamp(${valRef(a[2])}.x, 0.0, 1.0)`;
      const terms = [];
      if (h0) terms.push(`(${lvRef(a[0])} * ((1.0 - ${mt}) * (1.0 - ${mt})))`);
      if (h1) terms.push(`(${lvRef(a[1])} * (${mt} * ${mt}))`);
      if (h2) terms.push(`(${lvRef(a[2])} * ${scalarSqExpr(`(${valRef(a[1])} - ${valRef(a[0])})`, a[0].type)})`);
      return terms.length === 1 ? terms[0] : `(${terms.join(' + ')})`;
    }
    case 'smoothstep': {
      const d = a[0].type === 'f32' ? `abs(${valRef(a[1])} - ${valRef(a[0])})` : `length(${valRef(a[1])} - ${valRef(a[0])})`;
      const invD = `min(1.0 / max(${d}, 1e-4), 10.0)`;
      return `(${lvRef(a[2])} * (${invD} * ${invD}))`;
    }
    case 'pow': {
      const v0 = a[0].type === 'f32' ? valRef(a[0]) : `${valRef(a[0])}.x`;
      const v1 = a[1].type === 'f32' ? valRef(a[1]) : `${valRef(a[1])}.x`;
      const d = `min(abs(${v1}) * pow(max(abs(${v0}), 1e-3), ${v1} - 1.0), 10.0)`;
      return `(${lvRef(a[0])} * (${d} * ${d}))`;
    }
    case 'sqrt': {
      const v0 = a[0].type === 'f32' ? valRef(a[0]) : `${valRef(a[0])}.x`;
      return `(${lvRef(a[0])} * (0.25 / max(abs(${v0}), 1e-4)))`;
    }
    case 'min':
    case 'max': {
      const h0 = hasLv(a[0]), h1 = hasLv(a[1]);
      return h0 && h1 ? `max(${lvRef(a[0])}, ${lvRef(a[1])})` : (h0 ? lvRef(a[0]) : lvRef(a[1]));
    }
    case 'select': {
      const h1 = hasLv(a[1]), h2 = hasLv(a[2]);
      const cond = a[0].type === 'bool' ? valRef(a[0]) : `(${valRef(a[0])} > 0.0)`;
      return sel(h2 ? lvRef(a[2]) : '0.0', h1 ? lvRef(a[1]) : '0.0', cond);
    }
    case 'construct': {
      const parts = a.filter((c) => hasLv(c)).map((c) => lvRef(c));
      return parts.length ? `((${parts.join(' + ')}) * ${fmtFloat(1 / parts.length)})` : '0.0';
    }
    default: {
      const parts = a.filter((c) => hasLv(c)).map((c) => lvRef(c));
      return parts.length ? (parts.length === 1 ? parts[0] : `(${parts.join(' + ')})`) : '0.0';
    }
  }
}

// ---------------------------------------------------------------------------
// WGSL & GLSL Band-Limited Helper Builders
// ---------------------------------------------------------------------------

function buildStaticBlHelper(key, target) {
  const w = target === 'wgsl';
  const f = w ? 'f32' : 'float';
  const v2 = w ? 'vec2<f32>' : 'vec2';
  const v3 = w ? 'vec3<f32>' : 'vec3';
  const v4 = w ? 'vec4<f32>' : 'vec4';
  const fn = (sig, ret, body) => (w ? `fn ${sig} -> ${ret} {\n${body}\n}` : `${ret} ${sig} {\n${body}\n}`);
  const decl = (nm, ty, rhs) => (w ? `  let ${nm}: ${ty} = ${rhs};` : `  ${ty} ${nm} = ${rhs};`);

  switch (key) {
    case 'bl_fade':
      return fn(
        `g4_bl_fade(${w ? 'fw: f32' : 'float fw'})`,
        f,
        `${decl('t', f, 'clamp((fw - 0.25) * (1.0 / 0.75), 0.0, 1.0)')}\n  return 1.0 - t * t * (3.0 - 2.0 * t);`
      );
    case 'noise2d_bl':
      return fn(
        `g4_noise2d_bl(${w ? 'p: vec2<f32>, fw: f32' : 'vec2 p, float fw'})`,
        f,
        `${decl('w', f, 'g4_bl_fade(fw)')}\n  if (w <= 0.0) { return 0.5; }\n  if (w >= 1.0) { return g4_noise2d(p); }\n  return mix(0.5, g4_noise2d(p), w);`
      );
    case 'noise3d_bl':
      return fn(
        `g4_noise3d_bl(${w ? 'p: vec3<f32>, fw: f32' : 'vec3 p, float fw'})`,
        f,
        `${decl('w', f, 'g4_bl_fade(fw)')}\n  if (w <= 0.0) { return 0.5; }\n  if (w >= 1.0) { return g4_noise3d(p); }\n  return mix(0.5, g4_noise3d(p), w);`
      );
    case 'noise2d_bl_d':
      return fn(
        `g4_noise2d_bl_d(${w ? 'p: vec2<f32>, fw: f32' : 'vec2 p, float fw'})`,
        v3,
        `${decl('w', f, 'g4_bl_fade(fw)')}\n  if (w <= 0.0) { return ${v3}(0.5, 0.0, 0.0); }\n${decl('d', v3, 'g4_noise2d_d(p)')}\n  if (w >= 1.0) { return d; }\n  return ${v3}(mix(0.5, d.x, w), d.yz * w);`
      );
    case 'noise3d_bl_d':
      return fn(
        `g4_noise3d_bl_d(${w ? 'p: vec3<f32>, fw: f32' : 'vec3 p, float fw'})`,
        v4,
        `${decl('w', f, 'g4_bl_fade(fw)')}\n  if (w <= 0.0) { return ${v4}(0.5, 0.0, 0.0, 0.0); }\n${decl('d', v4, 'g4_noise3d_d(p)')}\n  if (w >= 1.0) { return d; }\n  return ${v4}(mix(0.5, d.x, w), d.yzw * w);`
      );
    case 'voronoi2d_bl':
      return fn(
        `g4_voronoi2_bl(${w ? 'p: vec2<f32>, fw: f32' : 'vec2 p, float fw'})`,
        f,
        `${decl('w', f, 'g4_bl_fade(fw)')}\n  if (w <= 0.0) { return ${BL_MEANS.voronoi2d}; }\n  if (w >= 1.0) { return g4_voronoi2(p); }\n  return mix(${BL_MEANS.voronoi2d}, g4_voronoi2(p), w);`
      );
    case 'voronoi_bl':
      return fn(
        `g4_voronoi_bl(${w ? 'p: vec3<f32>, fw: f32' : 'vec3 p, float fw'})`,
        f,
        `${decl('w', f, 'g4_bl_fade(fw)')}\n  if (w <= 0.0) { return ${BL_MEANS.voronoi3d}; }\n  if (w >= 1.0) { return g4_voronoi(p); }\n  return mix(${BL_MEANS.voronoi3d}, g4_voronoi(p), w);`
      );
    case 'voronoi2_ext_bl':
      return fn(
        `g4_voronoi2_ext_bl(${w ? 'p: vec2<f32>, fw: f32' : 'vec2 p, float fw'})`,
        v3,
        `${decl('w', f, 'g4_bl_fade(fw)')}\n${decl('mu', v3, `${v3}(${BL_MEANS.voronoi2d}, ${BL_MEANS.voronoi2Edge}, 0.5)`)}\n  if (w <= 0.0) { return mu; }\n  if (w >= 1.0) { return g4_voronoi2_ext(p); }\n  return mix(mu, g4_voronoi2_ext(p), w);`
      );
    case 'voronoi3_ext_bl':
      return fn(
        `g4_voronoi3_ext_bl(${w ? 'p: vec3<f32>, fw: f32' : 'vec3 p, float fw'})`,
        v3,
        `${decl('w', f, 'g4_bl_fade(fw)')}\n${decl('mu', v3, `${v3}(${BL_MEANS.voronoi3d}, ${BL_MEANS.voronoi3Edge}, 0.5)`)}\n  if (w <= 0.0) { return mu; }\n  if (w >= 1.0) { return g4_voronoi3_ext(p); }\n  return mix(mu, g4_voronoi3_ext(p), w);`
      );
    case 'checker_axis':
      return fn(
        `g4_checker_axis(${w ? 'x: f32, w: f32' : 'float x, float w'})`,
        f,
        `${decl('xm', f, 'x - 2.0 * floor(x * 0.5)')}\n  if (w <= 1e-4) { return 1.0 - 2.0 * floor(xm); }\n  if (w >= 2.0) { return 0.0; }\n${decl('a', f, 'xm + 0.5 * w')}\n${decl('b', f, 'xm - 0.5 * w')}\n${decl('ga', f, '1.0 - abs(fract(a * 0.5) * 2.0 - 1.0)')}\n${decl('gb', f, '1.0 - abs(fract(b * 0.5) * 2.0 - 1.0)')}\n  return clamp((ga - gb) / w, -1.0, 1.0);`
      );
    case 'checker_bl':
      return fn(
        `g4_checker_bl(${w ? 'p: vec3<f32>, fw: vec3<f32>' : 'vec3 p, vec3 fw'})`,
        f,
        `  return 0.5 - 0.5 * g4_checker_axis(p.x, fw.x) * g4_checker_axis(p.y, fw.y) * g4_checker_axis(p.z, fw.z);`
      );
    default:
      return null;
  }
}

export function buildBandLimitHelper(key, target) {
  const staticFn = buildStaticBlHelper(key, target);
  if (staticFn) return staticFn;

  const isWgsl = target === 'wgsl';
  const f = isWgsl ? 'f32' : 'float';
  const mut = (nm, ty, rhs) => (isWgsl ? `  var ${nm}: ${ty} = ${rhs};` : `  ${ty} ${nm} = ${rhs};`);
  const letD = (nm, ty, rhs) => (isWgsl ? `  let ${nm}: ${ty} = ${rhs};` : `  ${ty} ${nm} = ${rhs};`);

  // Shared per-octave lost slope variance helper: `g4_fractal_lvar_<oct>(lac, gn, fw)`
  const mLv = /^fractal_lvar_(\d+)$/.exec(key);
  if (mLv) {
    const oct = Number(mLv[1]);
    const sig = isWgsl ? `fn g4_${key}(lac: f32, gn: f32, fw: f32) -> f32` : `float g4_${key}(float lac, float gn, float fw)`;
    const lines = [sig + ' {', mut('lacc', f, '0.0'), mut('amp', f, '0.5'), mut('frq', f, '1.0'), mut('nrm', f, '0.0')];
    for (let i = 0; i < oct; i++) {
      lines.push(letD(`w${i}`, f, 'g4_bl_fade(fw * abs(frq))'));
      lines.push(letD(`s${i}`, f, 'amp * frq'));
      lines.push(`  lacc = lacc + (${`s${i}`} * ${`s${i}`}) * (1.0 - w${i} * w${i});`);
      lines.push('  nrm = nrm + amp;');
      if (i < oct - 1) lines.push('  amp = amp * gn;', '  frq = frq * lac;');
    }
    lines.push('  return lacc / max(nrm * nrm, 1e-12);', '}');
    return lines.join('\n');
  }

  // Dynamic unrolled band-limited fractals (primal + AD)
  const m = /^(fbm2d_bl_d|ridged2d_bl_d|fbm_bl_d|ridged_bl_d|fbm2d_bl|ridged2d_bl|fbm_bl|ridged_bl)_(\d+)$/.exec(key);
  if (!m) return null;
  const kind = m[1];
  const oct = Number(m[2]);
  const is2D = kind.includes('2d');
  const isRidged = kind.startsWith('ridged');
  const isAd = kind.endsWith('_d');
  const pType = is2D ? (isWgsl ? 'vec2<f32>' : 'vec2') : (isWgsl ? 'vec3<f32>' : 'vec3');
  const retType = isAd ? (is2D ? (isWgsl ? 'vec3<f32>' : 'vec3') : (isWgsl ? 'vec4<f32>' : 'vec4')) : f;
  const shift = is2D ? `${pType}(17.13, 31.71)` : `${pType}(17.13, 31.71, 47.29)`;
  const noiseFn = is2D ? (isAd ? 'g4_noise2d_d' : 'g4_noise2d') : (isAd ? 'g4_noise3d_d' : 'g4_noise3d');
  const gSwiz = is2D ? 'yz' : 'yzw';
  const mu = isRidged ? (is2D ? String(BL_MEANS.ridged2d) : String(BL_MEANS.ridged3d)) : '0.5';

  const sig = isWgsl
    ? `fn g4_${key}(p: ${pType}, lac: f32, gn: f32, fw: f32) -> ${retType}`
    : `${retType} g4_${key}(${pType} p, float lac, float gn, float fw)`;

  const lines = [
    sig + ' {',
    mut('acc', f, '0.0'),
    ...(isAd ? [mut('grd', pType, `${pType}(0.0)`)] : []),
    mut('amp', f, '0.5'),
    mut('frq', f, '1.0'),
    mut('nrm', f, '0.0'),
    mut('q', pType, 'p'),
  ];

  for (let i = 0; i < oct; i++) {
    lines.push(letD(`w${i}`, f, 'g4_bl_fade(fw * abs(frq))'));
    lines.push(`  if (w${i} <= 0.0) {`);
    lines.push(`    acc = acc + amp * ${mu};`);
    lines.push('  } else {');
    if (!isAd) {
      if (!isRidged) {
        lines.push(`    acc = acc + amp * mix(${mu}, ${noiseFn}(q), w${i});`);
      } else {
        lines.push(`  ${letD(`r${i}`, f, `1.0 - abs(${noiseFn}(q) * 2.0 - 1.0)`)}`);
        lines.push(`    acc = acc + amp * mix(${mu}, r${i} * r${i}, w${i});`);
      }
    } else {
      lines.push(`  ${letD(`d${i}`, retType, `${noiseFn}(q)`)}`);
      if (!isRidged) {
        lines.push(`    acc = acc + amp * mix(${mu}, d${i}.x, w${i});`);
        lines.push(`    grd = grd + (amp * frq * w${i}) * d${i}.${gSwiz};`);
      } else {
        lines.push(`  ${letD(`s${i}`, f, `d${i}.x * 2.0 - 1.0`)}`);
        lines.push(`  ${letD(`r${i}`, f, `1.0 - abs(s${i})`)}`);
        lines.push(`    acc = acc + amp * mix(${mu}, r${i} * r${i}, w${i});`);
        lines.push(`    grd = grd + (amp * frq * w${i} * (-4.0 * r${i} * sign(s${i}))) * d${i}.${gSwiz};`);
      }
    }
    lines.push('  }');
    lines.push('  nrm = nrm + amp;');
    if (i < oct - 1) {
      lines.push(`  q = q * lac + ${shift};`, '  amp = amp * gn;', '  frq = frq * lac;');
    }
  }

  if (isAd) {
    lines.push(letD('invN', f, '1.0 / max(nrm, 1e-6)'), `  return ${retType}(acc * invN, grd * invN);`, '}');
  } else {
    lines.push('  return acc / max(nrm, 1e-6);', '}');
  }
  return lines.join('\n');
}

// ---------------------------------------------------------------------------
// CPU Runtime Helpers & Footprint / Lost-Variance Evaluators (1:1 GPU Parity)
// ---------------------------------------------------------------------------

export function blFadeCpu(fw) {
  const t = (fw - 0.25) * (1.0 / 0.75);
  const c = t <= 0.0 ? 0.0 : (t >= 1.0 ? 1.0 : t);
  return 1.0 - c * c * (3.0 - 2.0 * c);
}

export function checkerAxisCpu(x, w) {
  const xm = x - 2.0 * Math.floor(x * 0.5);
  if (w <= 1e-4) return 1.0 - 2.0 * Math.floor(xm);
  if (w >= 2.0) return 0.0;
  const a = xm + 0.5 * w;
  const b = xm - 0.5 * w;
  const fa = (a * 0.5 - Math.floor(a * 0.5)) * 2.0;
  const fb = (b * 0.5 - Math.floor(b * 0.5)) * 2.0;
  const ga = 1.0 - Math.abs(fa - 1.0);
  const gb = 1.0 - Math.abs(fb - 1.0);
  const v = (ga - gb) / w;
  return v < -1.0 ? -1.0 : (v > 1.0 ? 1.0 : v);
}

export function checkerBlCpu(p, fw) {
  return 0.5 - 0.5 * checkerAxisCpu(p[0], fw[0]) * checkerAxisCpu(p[1], fw[1]) * checkerAxisCpu(p[2], fw[2]);
}

export function fractalLostVarCpu(octaves, lacunarity, gain, fw) {
  let lacc = 0.0, amp = 0.5, frq = 1.0, nrm = 0.0;
  const n = octaves < 1 ? 1 : (octaves > 12 ? 12 : octaves);
  for (let i = 0; i < n; i++) {
    const w = blFadeCpu(fw * Math.abs(frq));
    const s = amp * frq;
    lacc += s * s * (1.0 - w * w);
    nrm += amp;
    amp *= gain;
    frq *= lacunarity;
  }
  const d = nrm * nrm;
  return lacc / (d > 1e-12 ? d : 1e-12);
}

export function makeBlCpuRuntime(rt) {
  const noise2dBl = (p, fw) => {
    const w = blFadeCpu(fw);
    if (w <= 0.0) return 0.5;
    if (w >= 1.0) return rt.noise2d(p);
    return 0.5 + (rt.noise2d(p) - 0.5) * w;
  };
  const noise3dBl = (p, fw) => {
    const w = blFadeCpu(fw);
    if (w <= 0.0) return 0.5;
    if (w >= 1.0) return rt.noise3d(p);
    return 0.5 + (rt.noise3d(p) - 0.5) * w;
  };
  const fbmBl = (p, octaves, lacunarity, gain, fw) => {
    let sum = 0.0, amp = 0.5, frq = 1.0, nrm = 0.0;
    let qx = p[0], qy = p[1], qz = p[2];
    const n = octaves < 1 ? 1 : (octaves > 12 ? 12 : octaves);
    for (let i = 0; i < n; i++) {
      const w = blFadeCpu(fw * Math.abs(frq));
      const v = w <= 0.0 ? 0.5 : (w >= 1.0 ? rt.noise3d([qx, qy, qz]) : (0.5 + (rt.noise3d([qx, qy, qz]) - 0.5) * w));
      sum += amp * v;
      nrm += amp;
      qx = qx * lacunarity + 17.13;
      qy = qy * lacunarity + 31.71;
      qz = qz * lacunarity + 47.29;
      amp *= gain;
      frq *= lacunarity;
    }
    return sum / (nrm > 1e-6 ? nrm : 1e-6);
  };
  const fbm2dBl = (p, octaves, lacunarity, gain, fw) => {
    let sum = 0.0, amp = 0.5, frq = 1.0, nrm = 0.0;
    let qx = p[0], qy = p[1];
    const n = octaves < 1 ? 1 : (octaves > 12 ? 12 : octaves);
    for (let i = 0; i < n; i++) {
      const w = blFadeCpu(fw * Math.abs(frq));
      const v = w <= 0.0 ? 0.5 : (w >= 1.0 ? rt.noise2d([qx, qy]) : (0.5 + (rt.noise2d([qx, qy]) - 0.5) * w));
      sum += amp * v;
      nrm += amp;
      qx = qx * lacunarity + 17.13;
      qy = qy * lacunarity + 31.71;
      amp *= gain;
      frq *= lacunarity;
    }
    return sum / (nrm > 1e-6 ? nrm : 1e-6);
  };
  const ridgedBl = (p, octaves, lacunarity, gain, fw) => {
    let sum = 0.0, amp = 0.5, frq = 1.0, nrm = 0.0;
    let qx = p[0], qy = p[1], qz = p[2];
    const n = octaves < 1 ? 1 : (octaves > 12 ? 12 : octaves);
    const mu = BL_MEANS.ridged3d;
    for (let i = 0; i < n; i++) {
      const w = blFadeCpu(fw * Math.abs(frq));
      let v = mu;
      if (w > 0.0) {
        const r = 1.0 - Math.abs(rt.noise3d([qx, qy, qz]) * 2.0 - 1.0);
        const r2 = r * r;
        v = w >= 1.0 ? r2 : (mu + (r2 - mu) * w);
      }
      sum += amp * v;
      nrm += amp;
      qx = qx * lacunarity + 17.13;
      qy = qy * lacunarity + 31.71;
      qz = qz * lacunarity + 47.29;
      amp *= gain;
      frq *= lacunarity;
    }
    return sum / (nrm > 1e-6 ? nrm : 1e-6);
  };
  const ridged2dBl = (p, octaves, lacunarity, gain, fw) => {
    let sum = 0.0, amp = 0.5, frq = 1.0, nrm = 0.0;
    let qx = p[0], qy = p[1];
    const n = octaves < 1 ? 1 : (octaves > 12 ? 12 : octaves);
    const mu = BL_MEANS.ridged2d;
    for (let i = 0; i < n; i++) {
      const w = blFadeCpu(fw * Math.abs(frq));
      let v = mu;
      if (w > 0.0) {
        const r = 1.0 - Math.abs(rt.noise2d([qx, qy]) * 2.0 - 1.0);
        const r2 = r * r;
        v = w >= 1.0 ? r2 : (mu + (r2 - mu) * w);
      }
      sum += amp * v;
      nrm += amp;
      qx = qx * lacunarity + 17.13;
      qy = qy * lacunarity + 31.71;
      amp *= gain;
      frq *= lacunarity;
    }
    return sum / (nrm > 1e-6 ? nrm : 1e-6);
  };
  const voronoiBl = (p, fw) => {
    const w = blFadeCpu(fw);
    if (w <= 0.0) return BL_MEANS.voronoi3d;
    if (w >= 1.0) return rt.voronoi(p);
    return BL_MEANS.voronoi3d + (rt.voronoi(p) - BL_MEANS.voronoi3d) * w;
  };
  const voronoi2dBl = (p, fw) => {
    const w = blFadeCpu(fw);
    if (w <= 0.0) return BL_MEANS.voronoi2d;
    if (w >= 1.0) return rt.voronoi2d(p);
    return BL_MEANS.voronoi2d + (rt.voronoi2d(p) - BL_MEANS.voronoi2d) * w;
  };
  const voronoi3ExtBl = (p, fw) => {
    const w = blFadeCpu(fw);
    if (w <= 0.0) return [BL_MEANS.voronoi3d, BL_MEANS.voronoi3Edge, 0.5];
    if (w >= 1.0) return rt.voronoi3Ext(p);
    const r = rt.voronoi3Ext(p);
    return [
      BL_MEANS.voronoi3d + (r[0] - BL_MEANS.voronoi3d) * w,
      BL_MEANS.voronoi3Edge + (r[1] - BL_MEANS.voronoi3Edge) * w,
      0.5 + (r[2] - 0.5) * w,
    ];
  };
  const voronoi2ExtBl = (p, fw) => {
    const w = blFadeCpu(fw);
    if (w <= 0.0) return [BL_MEANS.voronoi2d, BL_MEANS.voronoi2Edge, 0.5];
    if (w >= 1.0) return rt.voronoi2Ext(p);
    const r = rt.voronoi2Ext(p);
    return [
      BL_MEANS.voronoi2d + (r[0] - BL_MEANS.voronoi2d) * w,
      BL_MEANS.voronoi2Edge + (r[1] - BL_MEANS.voronoi2Edge) * w,
      0.5 + (r[2] - 0.5) * w,
    ];
  };

  return {
    blFade: blFadeCpu,
    noise2dBl,
    noise3dBl,
    fbmBl,
    fbm2dBl,
    ridgedBl,
    ridged2dBl,
    voronoiBl,
    voronoi2dBl,
    voronoi3ExtBl,
    voronoi2ExtBl,
    checkerBl: checkerBlCpu,
    fractalLostVar: fractalLostVarCpu,
  };
}

export function normDpVec(raw, width) {
  if (raw == null) return width === 2 ? [0, 0] : [0, 0, 0];
  if (typeof raw === 'number') {
    const a = Number.isFinite(raw) ? Math.abs(raw) : 0;
    return width === 2 ? [a, a] : [a, a, a];
  }
  const out = new Array(width);
  for (let i = 0; i < width; i++) {
    const v = Number(raw[i] ?? 0);
    out[i] = Number.isFinite(v) ? Math.abs(v) : 0;
  }
  return out;
}

export function maxCompCpu(fw) {
  if (typeof fw === 'number') return fw;
  let m = 0;
  for (let i = 0; i < fw.length; i++) if (fw[i] > m) m = fw[i];
  return m;
}

export function zeroFwCpu(type) {
  const w = TYPE_WIDTH[type] ?? 1;
  return w === 1 ? 0 : new Array(w).fill(0);
}

export function evalNodeFwCpu(node, fwArgs, valArgs, valSelf) {
  const w = TYPE_WIDTH[node.type] ?? 1;
  const fAt = (i, k) => {
    const x = fwArgs[i];
    return Array.isArray(x) ? x[Math.min(k, x.length - 1)] : (x ?? 0);
  };
  const vAt = (i, k) => {
    const x = valArgs[i];
    return Array.isArray(x) ? x[Math.min(k, x.length - 1)] : (x ?? 0);
  };
  const mapW = (fn) => {
    if (w === 1) return fn(0);
    const out = new Array(w);
    for (let k = 0; k < w; k++) out[k] = fn(k);
    return out;
  };

  switch (node.op) {
    case 'swizzle': {
      const src = fwArgs[0];
      if (node.value.length === 1) return src[SWIZ_IDX[node.value[0]]];
      return Array.from(node.value, (ch) => src[SWIZ_IDX[ch]]);
    }
    case 'splat':
      return new Array(w).fill(fwArgs[0]);
    case 'construct': {
      const out = [];
      for (let i = 0; i < fwArgs.length; i++) {
        if (Array.isArray(fwArgs[i])) out.push(...fwArgs[i]);
        else out.push(fwArgs[i] ?? 0);
      }
      return out;
    }
    case 'neg': case 'abs': case 'sin': case 'cos':
    case 'repeat': case 'mod': case 'fract': case 'clamp': case 'saturate':
      return Array.isArray(fwArgs[0]) ? [...fwArgs[0]] : fwArgs[0];
    case 'add': case 'sub':
      return mapW((k) => fAt(0, k) + fAt(1, k));
    case 'mul':
      return mapW((k) => fAt(0, k) * Math.abs(vAt(1, k)) + Math.abs(vAt(0, k)) * fAt(1, k));
    case 'div':
      return mapW((k) => {
        const b = vAt(1, k), ab = Math.max(Math.abs(b), 1e-6), b2 = Math.max(b * b, 1e-12);
        return fAt(0, k) / ab + (Math.abs(vAt(0, k)) * fAt(1, k)) / b2;
      });
    case 'sqrt':
      return mapW((k) => (fAt(0, k) * 0.5) / Math.sqrt(Math.max(Math.abs(vAt(0, k)), 1e-6)));
    case 'exp':
      return mapW((k) => fAt(0, k) * Math.abs(Array.isArray(valSelf) ? valSelf[k] : valSelf));
    case 'log':
      return mapW((k) => fAt(0, k) / Math.max(Math.abs(vAt(0, k)), 1e-6));
    case 'pow':
      return mapW((k) => {
        const a = Math.max(Math.abs(vAt(0, k)), 1e-4), b = vAt(1, k);
        const vr = Math.abs(Array.isArray(valSelf) ? valSelf[k] : valSelf);
        return fAt(0, k) * Math.abs(b) * Math.pow(a, b - 1) + fAt(1, k) * vr * Math.abs(Math.log(a));
      });
    case 'min': case 'max':
      return mapW((k) => Math.max(fAt(0, k), fAt(1, k)));
    case 'mix':
      return mapW((k) => {
        const t = Math.max(0, Math.min(1, vAt(2, k)));
        return fAt(0, k) * (1 - t) + fAt(1, k) * t + Math.abs(vAt(1, k) - vAt(0, k)) * fAt(2, k);
      });
    case 'smoothstep':
      return mapW((k) => (fAt(2, k) * 1.5) / Math.max(Math.abs(vAt(1, k) - vAt(0, k)), 1e-6));
    case 'select': {
      const pick = (node.args[0].type === 'bool' ? valArgs[0] : valArgs[0] > 0) ? fwArgs[1] : fwArgs[2];
      return Array.isArray(pick) ? [...pick] : pick;
    }
    case 'length':
      return maxCompCpu(fwArgs[0]);
    case 'distance':
      return maxCompCpu(fwArgs[0]) + maxCompCpu(fwArgs[1]);
    case 'dot': {
      const aw = TYPE_WIDTH[node.args[0].type] ?? 1;
      let s0 = 0, s1 = 0;
      for (let k = 0; k < aw; k++) {
        const p0 = fAt(0, k) * vAt(1, k), p1 = vAt(0, k) * fAt(1, k);
        s0 += p0 * p0; s1 += p1 * p1;
      }
      return Math.sqrt(s0) + Math.sqrt(s1);
    }
    case 'normalize': {
      const v = valArgs[0];
      let l2 = 0;
      for (let k = 0; k < v.length; k++) l2 += v[k] * v[k];
      const inv = 1 / Math.max(Math.sqrt(l2), 1e-6);
      return mapW((k) => fAt(0, k) * inv);
    }
    case 'atan2':
      return mapW((k) => {
        const y = vAt(0, k), x = vAt(1, k);
        return (Math.abs(x) * fAt(0, k) + Math.abs(y) * fAt(1, k)) / Math.max(x * x + y * y, 1e-6);
      });
    case 'noise2D': case 'noise3D': case 'fbm': case 'fbm2D': case 'ridged': case 'ridged2D':
    case 'voronoi': case 'voronoi2D': case 'voronoi2Ext': case 'voronoi3Ext': case 'checker': {
      const s = maxCompCpu(fwArgs[0]);
      const sc = Math.min(s, 0.5) * blFadeCpu(s);
      return w === 1 ? sc : new Array(w).fill(sc);
    }
    default:
      return zeroFwCpu(node.type);
  }
}

function scalarSqCpu(v) {
  if (!Array.isArray(v)) return v * v;
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return s / (v.length || 1);
}

export function evalNodeLvCpu(node, lvArgs, valArgs, fwScalarArg0, dpRef) {
  if (BL_OPS.has(node.op)) {
    const freq = dpRef > 1e-6 ? Math.min(fwScalarArg0 / dpRef, 10000.0) : 0.0;
    const f2 = freq * freq;
    if (f2 <= 0) return 0;
    if (node.op === 'noise2D' || node.op === 'noise3D') {
      const w = blFadeCpu(fwScalarArg0);
      return BL_SLOPE_VAR.noise * (1 - w * w) * f2;
    }
    if (node.op === 'fbm' || node.op === 'fbm2D') {
      return BL_SLOPE_VAR.noise * fractalLostVarCpu(node.value.octaves, node.value.lacunarity, node.value.gain, fwScalarArg0) * f2;
    }
    if (node.op === 'ridged' || node.op === 'ridged2D') {
      return BL_SLOPE_VAR.ridged * fractalLostVarCpu(node.value.octaves, node.value.lacunarity, node.value.gain, fwScalarArg0) * f2;
    }
    if (node.op === 'voronoi' || node.op === 'voronoi2D' || node.op === 'voronoi2Ext' || node.op === 'voronoi3Ext') {
      const w = blFadeCpu(fwScalarArg0);
      return BL_SLOPE_VAR.voronoi * (1 - w * w) * f2;
    }
    if (node.op === 'checker') {
      const w = Math.max(0, Math.min(1, 1 - fwScalarArg0 * 0.5));
      return BL_SLOPE_VAR.checker * (1 - w * w) * f2;
    }
  }
  const l0 = lvArgs[0] ?? 0, l1 = lvArgs[1] ?? 0, l2 = lvArgs[2] ?? 0;
  switch (node.op) {
    case 'add': case 'sub': return l0 + l1;
    case 'neg': case 'abs': case 'clamp': case 'saturate': case 'swizzle': case 'splat': case 'sin': case 'cos': return l0;
    case 'mul': return l0 * scalarSqCpu(valArgs[1]) + l1 * scalarSqCpu(valArgs[0]);
    case 'div': {
      const b2 = Math.max(scalarSqCpu(valArgs[1]), 1e-12);
      return l0 / b2 + (l1 * scalarSqCpu(valArgs[0])) / (b2 * b2);
    }
    case 'mix': {
      const mt = Math.max(0, Math.min(1, Array.isArray(valArgs[2]) ? valArgs[2][0] : valArgs[2]));
      const diff = Array.isArray(valArgs[0])
        ? valArgs[0].map((v, i) => valArgs[1][i] - v)
        : (valArgs[1] - valArgs[0]);
      return l0 * (1 - mt) * (1 - mt) + l1 * mt * mt + l2 * scalarSqCpu(diff);
    }
    case 'smoothstep': {
      const e0 = valArgs[0], e1 = valArgs[1];
      let d;
      if (Array.isArray(e0)) { let s = 0; for (let i = 0; i < e0.length; i++) s += (e1[i] - e0[i]) ** 2; d = Math.sqrt(s); }
      else d = Math.abs(e1 - e0);
      const invD = Math.min(1 / Math.max(d, 1e-4), 10);
      return l2 * invD * invD;
    }
    case 'pow': {
      const v0 = Array.isArray(valArgs[0]) ? valArgs[0][0] : valArgs[0];
      const v1 = Array.isArray(valArgs[1]) ? valArgs[1][0] : valArgs[1];
      const d = Math.min(Math.abs(v1) * Math.pow(Math.max(Math.abs(v0), 1e-3), v1 - 1), 10);
      return l0 * d * d;
    }
    case 'sqrt': {
      const v0 = Array.isArray(valArgs[0]) ? valArgs[0][0] : valArgs[0];
      return l0 * (0.25 / Math.max(Math.abs(v0), 1e-4));
    }
    case 'min': case 'max': return Math.max(l0, l1);
    case 'select': return (node.args[0].type === 'bool' ? valArgs[0] : valArgs[0] > 0) ? l1 : l2;
    case 'construct': {
      let s = 0, c = 0;
      for (let i = 0; i < lvArgs.length; i++) if (lvArgs[i] > 0) { s += lvArgs[i]; c++; }
      return c ? s / c : 0;
    }
    default: {
      let s = 0;
      for (let i = 0; i < lvArgs.length; i++) s += lvArgs[i] ?? 0;
      return s;
    }
  }
}

export function applyLostBumpRoughnessCpu(r0, lostHeightVar, bumpScale) {
  const lostR = Math.min(lostHeightVar * bumpScale * bumpScale, 0.72);
  if (!(lostR > 0)) return r0;
  const r2 = r0 * r0 + lostR;
  return Math.sqrt(r2 < 0 ? 0 : (r2 > 0.9604 ? 0.9604 : r2));
}

export function collectExprDeps(root) {
  const deps = new Set();
  if (!root) return deps;
  const stack = [root];
  while (stack.length > 0) {
    const n = stack.pop();
    if (!n || deps.has(n.key)) continue;
    deps.add(n.key);
    if (n.args) for (let i = 0; i < n.args.length; i++) stack.push(n.args[i]);
  }
  return deps;
}

const SW_IV = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3 };
const IV_W = { f32: 1, vec2: 2, vec3: 3, vec4: 4, bool: 1, i32: 1 };

const isNum = (...ends) => ends.every((x) => typeof x === 'number');
const UNBOUNDED = /* @__PURE__ */ Object.freeze([-Infinity, Infinity]);
const RANGE_TOO_LONG = /* @__PURE__ */ Symbol('range too long');
const MAX_RANGE_LOCALS = 512;

/**
 * Interval arithmetic that can follow live uniforms. An end of an interval is a number, or the text of a shader value;
 * `locals` collects the code of such values, which reads the same in WGSL and GLSL. `uniform(value, width, type)` gives
 * the interval of each component of a uniform. Infinity is 1e30 in a shader; a root or power, which would make an
 * ordinary number of that, has to keep it.
 */
export function intervalMath(uniform = null) {
  const locals = [], names = new Map();
  const text = (x) => (isNum(x) ? fmtFloat(Math.max(-1e30, Math.min(1e30, x))) : x);
  const local = (code) => {
    if (!names.has(code)) {
      if (locals.length === MAX_RANGE_LOCALS) throw RANGE_TOO_LONG;
      names.set(code, `r${locals.push(code) - 1}`);
    }
    return names.get(code);
  };
  const add = (a, b) => (isNum(a, b) ? a + b : a === 0 ? b : b === 0 ? a : local(`${text(a)} + ${text(b)}`));
  const mul = (a, b) => (a === 0 || b === 0 ? 0 : isNum(a, b) ? a * b : a === 1 ? b : b === 1 ? a : local(`${text(a)} * ${text(b)}`));
  const min = (a, b) => (isNum(a, b) ? Math.min(a, b) : a === b ? a : local(`min(${text(a)}, ${text(b)})`));
  const max = (a, b) => (isNum(a, b) ? Math.max(a, b) : a === b ? a : local(`max(${text(a)}, ${text(b)})`));
  const corners = (a, b, fn) => {
    const p = [...new Set([fn(a[0], b[0]), fn(a[0], b[1]), fn(a[1], b[0]), fn(a[1], b[1])])];
    return [p.reduce((x, y) => min(x, y)), p.reduce((x, y) => max(x, y))];
  };
  /** Without bounds while `bad`, a shader value, is 1. */
  const unless = (bad, [lo, hi]) => [add(lo, mul(-1e30, local(bad))), add(hi, mul(1e30, local(bad)))];
  const single = (a) => a[0] === a[1];
  const mulPair = (a, b) => {
    if (isNum(...a, ...b) && ![...a, ...b].every(Number.isFinite)) return [a, b].some(([lo, hi]) => lo === 0 && hi === 0) ? [0, 0] : UNBOUNDED;
    return corners(a, b, mul);
  };
  /** A power whose base may be 0, which gives 0 or, for a negative exponent, infinity. */
  const power = (x, y) => local(`min(pow(max(${x}, 1e-30), ${y}), 1e30) * max(step(1e-30, ${x}), step(${y}, 0.0)) + 1e30 * step(${x}, 0.0) * step(${y}, -1e-30)`);
  const each = (a, number, code) => a.map((x) => (isNum(x) ? number(x) : local(code(x))));
  return {
    locals, uniform, text,
    add: (a, b) => [add(a[0], b[0]), add(a[1], b[1])],
    sub: (a, b) => [add(a[0], mul(b[1], -1)), add(a[1], mul(b[0], -1))],
    mul: mulPair,
    div(a, b) {
      if (isNum(...b)) return b[0] > 0 || b[1] < 0 ? mulPair(a, [1 / b[1], 1 / b[0]]) : UNBOUNDED;
      const inverse = [b[1], b[0]].map((x) => local(`sign(${text(x)}) / max(abs(${text(x)}), 1e-30)`));
      return single(b) ? mulPair(a, inverse) : unless(`1.0 - step(1e-30, ${text(b[0])} * ${text(b[1])})`, mulPair(a, inverse));
    },
    neg: (a) => [mul(a[1], -1), mul(a[0], -1)],
    abs: (a) => (single(a) ? each(a, Math.abs, (x) => `abs(${x})`) : [max(max(a[0], mul(a[1], -1)), 0), max(mul(a[0], -1), a[1])]),
    sqrt: (a) => each(a, (x) => Math.sqrt(Math.max(0, x)), (x) => `sqrt(max(${x}, 0.0)) + 1e30 * step(1e20, ${x})`),
    min: (a, b) => [min(a[0], b[0]), min(a[1], b[1])],
    max: (a, b) => [max(a[0], b[0]), max(a[1], b[1])],
    join: (a, b) => [min(a[0], b[0]), max(a[1], b[1])],
    clamp: (x, lo, hi) => [min(max(x[0], lo[0]), hi[0]), min(max(x[1], lo[1]), hi[1])],
    pow(a, b) {
      if (isNum(a[0]) && !(a[0] >= 0)) return UNBOUNDED;
      if ([...a, ...b].some((x) => isNum(x) && !Number.isFinite(x))) return UNBOUNDED;
      const p = corners(a, b, (x, y) => (isNum(x, y) ? x ** y : power(text(x), text(y))));
      const ends = [a, b].flatMap((r) => (single(r) ? [] : r)).filter((x) => !isNum(x)).map((x) => local(`abs(${x})`));
      const kept = ends.length ? unless(`step(1e20, ${ends.reduce(max)})`, p) : p;
      return isNum(a[0]) ? kept : unless(`1.0 - step(0.0, ${a[0]})`, kept);
    },
  };
}

/**
 * What `relief: 'pom'` needs to know about a height. `evaluate(math)` gives its interval; it runs with the values of the
 * uniforms for `at(values)` and `heightRange` (the declared ones), and with the live ones for the shader code. There,
 * G4_POM_MIN and G4_POM_MAX hold the range. When it depends on uniforms, `g4_pom_range(u)` gives it for the live ones:
 * in GLSL the two names already stand for that, in WGSL the caller declares them again from it.
 */
export function planHeightRange(evaluate) {
  const at = (values) => {
    const [lo, hi] = evaluate(intervalMath((u, w) => {
      const v = values?.[u.name] ?? u.defaultValue;
      return Array.from({ length: w }, (_, k) => {
        const x = Number(typeof v === 'object' ? v[k] : v) || 0;
        return [x, x];
      });
    }));
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
    return hi > lo + 1e-6 ? [lo, hi] : [lo, lo];
  };
  const heightRange = at();
  const math = intervalMath((u, w, type) => Array.from({ length: w }, (_, k) => {
    const name = `u.u_${u.name}`, end = type === 'bool' ? `f32(${name})` : w > 1 ? `${name}.${'xyzw'[k]}` : name;
    return [end, end];
  }));
  let [lo, hi] = heightRange;
  try {
    [lo, hi] = evaluate(math);
  } catch (err) {
    if (err !== RANGE_TOO_LONG) throw err;
    warnOnce(`relief: 'pom': the height uses uniforms in a loop that is too long to follow, so its depth stays at the range [${heightRange.join(', ')}] of their declared values. Multiply the height by the uniform after the loop.`);
  }
  const live = !isNum(lo, hi);
  const code = (wgsl) => {
    const fixed = ['MIN', 'MAX'].map((end, i) => `const ${wgsl ? '' : 'float '}G4_POM_${end}${wgsl ? ': f32' : ''} = ${fmtFloat(heightRange[i])};`).join('\n');
    if (!live) return fixed;
    const lines = [
      ...math.locals.map((v, i) => `r${i} = ${wgsl ? v : v.replaceAll('f32(', 'float(')}`),
      `lo = clamp(${math.text(lo)}, -1e30, 1e30)`, `hi = clamp(${math.text(hi)}, -1e30, 1e30)`,
    ].map((v) => `  ${wgsl ? 'let' : 'float'} ${v};\n`).join('');
    // Without bounds it is [0, 1]. A choice, not a blend: 1e30 and 1 do not add up in 32 bits.
    const range = (head, result) => `${head} {\n${lines}  return ${result};\n}`;
    return wgsl
      ? `${fixed}\n${range('fn g4_pom_range(u: G4FieldUniforms) -> vec2<f32>', 'select(vec2<f32>(lo, hi), vec2<f32>(0.0, 1.0), hi - lo >= 1e6)')}`
      : `${range('vec2 g4_pom_range(G4FieldUniforms u)', 'hi - lo >= 1e6 ? vec2(0.0, 1.0) : vec2(lo, hi)')}\n#define G4_POM_MIN g4_pom_range(g4u).x\n#define G4_POM_MAX g4_pom_range(g4u).y`;
  };
  return { hasPom: live ? lo !== hi : heightRange[1] > heightRange[0], heightRange, at, wgsl: () => code(true), glsl: () => code(false) };
}

/** The height range of a graph without statements; see `planHeightRange`. */
export const deriveHeightRange = (expr) => planHeightRange((math) => heightInterval(expr, math));

function heightInterval(expr, math) {
  const memo = new Map();
  const fill = (lo, hi, w) => Array.from({ length: w }, () => [lo, hi]);
  const bin = (a, b, fn) => a.map((x, i) => fn(x, b[Math.min(i, b.length - 1)]));
  const ev = (n) => {
    const hit = memo.get(n.key);
    if (hit) return hit;
    const w = IV_W[n.type] ?? 1;
    let res;
    switch (n.op) {
      case 'const': {
        const v = n.value;
        res = Array.isArray(v)
          ? v.slice(0, w).map((x) => [Number(x) || 0, Number(x) || 0])
          : fill(Number(v) || 0, Number(v) || 0, w);
        break;
      }
      case 'uniform': res = math.uniform(n.value, w, n.type); break;
      case 'splat': { const s = ev(n.args[0])[0]; res = fill(s[0], s[1], w); break; }
      case 'construct': res = n.args.flatMap(ev); break;
      case 'swizzle': { const s = ev(n.args[0]); res = Array.from(n.value, (c) => [...(s[SW_IV[c]] ?? UNBOUNDED)]); break; }
      case 'add': case 'sub': case 'mul': case 'div': case 'min': case 'max': case 'pow':
        res = bin(ev(n.args[0]), ev(n.args[1]), math[n.op]); break;
      case 'neg': case 'abs': case 'sqrt': res = ev(n.args[0]).map(math[n.op]); break;
      case 'sin': case 'cos': case 'sign': case 'normalize': res = fill(-1, 1, w); break;
      case 'fract': case 'saturate': case 'smoothstep': case 'step':
      case 'noise2D': case 'noise3D': case 'fbm': case 'fbm2D': case 'ridged': case 'ridged2D':
      case 'voronoi': case 'voronoi2D': case 'voronoi2Ext': case 'voronoi3Ext': case 'checker':
      case 'texSample': case 'texLoad': res = fill(0, 1, w); break;
      case 'clamp': {
        const x = ev(n.args[0]), lo = ev(n.args[1]), hi = ev(n.args[2]);
        res = x.map((r, i) => math.clamp(r, lo[Math.min(i, lo.length - 1)], hi[Math.min(i, hi.length - 1)]));
        break;
      }
      case 'mix': res = bin(ev(n.args[0]), ev(n.args[1]), math.join); break;
      case 'select': res = bin(ev(n.args[1]), ev(n.args[2]), math.join); break;
      default: res = fill(-Infinity, Infinity, w);
    }
    memo.set(n.key, res);
    return res;
  };
  return ev(expr)[0] ?? [0, 1];
}
