// @gelatin/engine/field/emit-wgsl — CSE-deduplicated WGSL compiler with tree-shaken helpers
// and static-hoist optimization report for GPU Texture2DArray baking.

import { analyzeFieldGraph, fmtFloat } from './ast.mjs';

const WGSL_TYPE = Object.freeze({
  f32: 'f32',
  vec2: 'vec2<f32>',
  vec3: 'vec3<f32>',
  vec4: 'vec4<f32>',
  bool: 'bool',
});

const WGSL_HELPER_ORDER = [
  'mod_f32',
  'mod_vec2',
  'mod_vec3',
  'mod_vec4',
  'pow2_f32',
  'pow2_vec2',
  'pow2_vec3',
  'pow2_vec4',
  'pow3_f32',
  'pow3_vec2',
  'pow3_vec3',
  'pow3_vec4',
  'pow_f32',
  'pow_vec2',
  'pow_vec3',
  'pow_vec4',
  'normalize_vec2',
  'normalize_vec3',
  'normalize_vec4',
  'smoothstep_f32',
  'smoothstep_vec2',
  'smoothstep_vec3',
  'smoothstep_vec4',
  'atan2_f32',
  'atan2_vec2',
  'atan2_vec3',
  'atan2_vec4',
  'div_f32',
  'div_vec2',
  'div_vec3',
  'div_vec4',
  'sqrt_f32',
  'sqrt_vec2',
  'sqrt_vec3',
  'sqrt_vec4',
  'log_f32',
  'log_vec2',
  'log_vec3',
  'log_vec4',
  'asin_f32',
  'asin_vec2',
  'asin_vec3',
  'asin_vec4',
  'acos_f32',
  'acos_vec2',
  'acos_vec3',
  'acos_vec4',
  'hash_u32',
  'hash_lat',
  'grad3',
  'noise3d',
  'fbm',
  'ridged',
  'hash33',
  'voronoi',
  'checker',
  'sdf_sphere',
  'sdf_box',
  'sdf_cylinder',
  'sdf_torus',
  'sdf_capsule',
  'smooth_union',
  'smooth_subtract',
  'smooth_intersect',
  'repeat',
];

const WGSL_HELPERS = Object.freeze({
  mod_f32: `fn g4_mod_f32(x: f32, y: f32) -> f32 {
  return x - y * floor(x / y);
}`,
  mod_vec2: `fn g4_mod_vec2(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
  return x - y * floor(x / y);
}`,
  mod_vec3: `fn g4_mod_vec3(x: vec3<f32>, y: vec3<f32>) -> vec3<f32> {
  return x - y * floor(x / y);
}`,
  mod_vec4: `fn g4_mod_vec4(x: vec4<f32>, y: vec4<f32>) -> vec4<f32> {
  return x - y * floor(x / y);
}`,
  pow2_f32: `fn g4_pow2_f32(x: f32) -> f32 { return x * x; }`,
  pow2_vec2: `fn g4_pow2_vec2(x: vec2<f32>) -> vec2<f32> { return x * x; }`,
  pow2_vec3: `fn g4_pow2_vec3(x: vec3<f32>) -> vec3<f32> { return x * x; }`,
  pow2_vec4: `fn g4_pow2_vec4(x: vec4<f32>) -> vec4<f32> { return x * x; }`,
  pow3_f32: `fn g4_pow3_f32(x: f32) -> f32 { return x * x * x; }`,
  pow3_vec2: `fn g4_pow3_vec2(x: vec2<f32>) -> vec2<f32> { return x * x * x; }`,
  pow3_vec3: `fn g4_pow3_vec3(x: vec3<f32>) -> vec3<f32> { return x * x * x; }`,
  pow3_vec4: `fn g4_pow3_vec4(x: vec4<f32>) -> vec4<f32> { return x * x * x; }`,
  pow_f32: `fn g4_pow_f32(x: f32, y: f32) -> f32 {
  if (y == 0.0) { return 1.0; }
  if (x == 0.0) {
    if (y < 0.0) { return 1.0 / abs(x); }
    return 0.0;
  }
  if (x < 0.0) {
    let r: f32 = round(y);
    if (abs(y - r) < 1e-6) {
      let p: f32 = pow(-x, r);
      let odd: bool = abs(r - 2.0 * floor(r * 0.5)) > 0.5;
      return select(p, -p, odd);
    }
  }
  return pow(x, y);
}`,
  pow_vec2: `fn g4_pow_vec2(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(g4_pow_f32(x.x, y.x), g4_pow_f32(x.y, y.y));
}`,
  pow_vec3: `fn g4_pow_vec3(x: vec3<f32>, y: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(g4_pow_f32(x.x, y.x), g4_pow_f32(x.y, y.y), g4_pow_f32(x.z, y.z));
}`,
  pow_vec4: `fn g4_pow_vec4(x: vec4<f32>, y: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(g4_pow_f32(x.x, y.x), g4_pow_f32(x.y, y.y), g4_pow_f32(x.z, y.z), g4_pow_f32(x.w, y.w));
}`,
  normalize_vec2: `fn g4_normalize_vec2(v: vec2<f32>) -> vec2<f32> {
  let l: f32 = length(v);
  return select(vec2<f32>(0.0), v / max(l, 1e-8), l > 1e-8);
}`,
  normalize_vec3: `fn g4_normalize_vec3(v: vec3<f32>) -> vec3<f32> {
  let l: f32 = length(v);
  return select(vec3<f32>(0.0), v / max(l, 1e-8), l > 1e-8);
}`,
  normalize_vec4: `fn g4_normalize_vec4(v: vec4<f32>) -> vec4<f32> {
  let l: f32 = length(v);
  return select(vec4<f32>(0.0), v / max(l, 1e-8), l > 1e-8);
}`,
  smoothstep_f32: `fn g4_smoothstep_f32(e0: f32, e1: f32, x: f32) -> f32 {
  let d: f32 = e1 - e0;
  if (d == 0.0) { return select(1.0, 0.0, x < e0); }
  let t: f32 = clamp((x - e0) / d, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}`,
  smoothstep_vec2: `fn g4_smoothstep_vec2(e0: vec2<f32>, e1: vec2<f32>, x: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(g4_smoothstep_f32(e0.x, e1.x, x.x), g4_smoothstep_f32(e0.y, e1.y, x.y));
}`,
  smoothstep_vec3: `fn g4_smoothstep_vec3(e0: vec3<f32>, e1: vec3<f32>, x: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(g4_smoothstep_f32(e0.x, e1.x, x.x), g4_smoothstep_f32(e0.y, e1.y, x.y), g4_smoothstep_f32(e0.z, e1.z, x.z));
}`,
  smoothstep_vec4: `fn g4_smoothstep_vec4(e0: vec4<f32>, e1: vec4<f32>, x: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(g4_smoothstep_f32(e0.x, e1.x, x.x), g4_smoothstep_f32(e0.y, e1.y, x.y), g4_smoothstep_f32(e0.z, e1.z, x.z), g4_smoothstep_f32(e0.w, e1.w, x.w));
}`,
  atan2_f32: `fn g4_atan2_f32(y: f32, x: f32) -> f32 {
  if (x == 0.0 && y == 0.0) { return 0.0; }
  return atan2(y, x);
}`,
  atan2_vec2: `fn g4_atan2_vec2(y: vec2<f32>, x: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(g4_atan2_f32(y.x, x.x), g4_atan2_f32(y.y, x.y));
}`,
  atan2_vec3: `fn g4_atan2_vec3(y: vec3<f32>, x: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(g4_atan2_f32(y.x, x.x), g4_atan2_f32(y.y, x.y), g4_atan2_f32(y.z, x.z));
}`,
  atan2_vec4: `fn g4_atan2_vec4(y: vec4<f32>, x: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(g4_atan2_f32(y.x, x.x), g4_atan2_f32(y.y, x.y), g4_atan2_f32(y.z, x.z), g4_atan2_f32(y.w, x.w));
}`,
  div_f32: `fn g4_div_f32(a: f32, b: f32) -> f32 { return a / b; }`,
  div_vec2: `fn g4_div_vec2(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return a / b; }`,
  div_vec3: `fn g4_div_vec3(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> { return a / b; }`,
  div_vec4: `fn g4_div_vec4(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> { return a / b; }`,
  sqrt_f32: `fn g4_sqrt_f32(x: f32) -> f32 { return sqrt(x); }`,
  sqrt_vec2: `fn g4_sqrt_vec2(x: vec2<f32>) -> vec2<f32> { return sqrt(x); }`,
  sqrt_vec3: `fn g4_sqrt_vec3(x: vec3<f32>) -> vec3<f32> { return sqrt(x); }`,
  sqrt_vec4: `fn g4_sqrt_vec4(x: vec4<f32>) -> vec4<f32> { return sqrt(x); }`,
  log_f32: `fn g4_log_f32(x: f32) -> f32 { return log(x); }`,
  log_vec2: `fn g4_log_vec2(x: vec2<f32>) -> vec2<f32> { return log(x); }`,
  log_vec3: `fn g4_log_vec3(x: vec3<f32>) -> vec3<f32> { return log(x); }`,
  log_vec4: `fn g4_log_vec4(x: vec4<f32>) -> vec4<f32> { return log(x); }`,
  asin_f32: `fn g4_asin_f32(x: f32) -> f32 { return asin(x); }`,
  asin_vec2: `fn g4_asin_vec2(x: vec2<f32>) -> vec2<f32> { return asin(x); }`,
  asin_vec3: `fn g4_asin_vec3(x: vec3<f32>) -> vec3<f32> { return asin(x); }`,
  asin_vec4: `fn g4_asin_vec4(x: vec4<f32>) -> vec4<f32> { return asin(x); }`,
  acos_f32: `fn g4_acos_f32(x: f32) -> f32 { return acos(x); }`,
  acos_vec2: `fn g4_acos_vec2(x: vec2<f32>) -> vec2<f32> { return acos(x); }`,
  acos_vec3: `fn g4_acos_vec3(x: vec3<f32>) -> vec3<f32> { return acos(x); }`,
  acos_vec4: `fn g4_acos_vec4(x: vec4<f32>) -> vec4<f32> { return acos(x); }`,
  hash_u32: `fn g4_hash_u32(n_in: u32) -> u32 {
  var n: u32 = n_in;
  n = (n ^ 61u) ^ (n >> 16u);
  n = n + (n << 3u);
  n = n ^ (n >> 4u);
  n = n * 0x27d4eb2du;
  n = n ^ (n >> 15u);
  return n;
}`,
  hash_lat: `fn g4_hash_lat(ip: vec3<i32>) -> u32 {
  return g4_hash_u32(bitcast<u32>(ip.x) ^ g4_hash_u32(bitcast<u32>(ip.y) ^ g4_hash_u32(bitcast<u32>(ip.z))));
}`,
  grad3: `fn g4_grad3(h: u32, p: vec3<f32>) -> f32 {
  let g: u32 = h & 15u;
  let u: f32 = select(p.y, p.x, g < 8u);
  let v: f32 = select(select(p.z, p.x, g == 12u || g == 14u), p.y, g < 4u);
  let a: f32 = select(-u, u, (g & 1u) == 0u);
  let b: f32 = select(-v, v, (g & 2u) == 0u);
  return a + b;
}`,
  noise3d: `fn g4_noise3d(p: vec3<f32>) -> f32 {
  let fl: vec3<f32> = floor(p);
  let ip: vec3<i32> = vec3<i32>(fl);
  let f: vec3<f32> = p - fl;
  let u: vec3<f32> = f * f * f * (f * (f * 6.0 - vec3<f32>(15.0)) + vec3<f32>(10.0));
  let n000: f32 = g4_grad3(g4_hash_lat(ip + vec3<i32>(0, 0, 0)), f - vec3<f32>(0.0, 0.0, 0.0));
  let n100: f32 = g4_grad3(g4_hash_lat(ip + vec3<i32>(1, 0, 0)), f - vec3<f32>(1.0, 0.0, 0.0));
  let n010: f32 = g4_grad3(g4_hash_lat(ip + vec3<i32>(0, 1, 0)), f - vec3<f32>(0.0, 1.0, 0.0));
  let n110: f32 = g4_grad3(g4_hash_lat(ip + vec3<i32>(1, 1, 0)), f - vec3<f32>(1.0, 1.0, 0.0));
  let n001: f32 = g4_grad3(g4_hash_lat(ip + vec3<i32>(0, 0, 1)), f - vec3<f32>(0.0, 0.0, 1.0));
  let n101: f32 = g4_grad3(g4_hash_lat(ip + vec3<i32>(1, 0, 1)), f - vec3<f32>(1.0, 0.0, 1.0));
  let n011: f32 = g4_grad3(g4_hash_lat(ip + vec3<i32>(0, 1, 1)), f - vec3<f32>(0.0, 1.0, 1.0));
  let n111: f32 = g4_grad3(g4_hash_lat(ip + vec3<i32>(1, 1, 1)), f - vec3<f32>(1.0, 1.0, 1.0));
  let nx00: f32 = mix(n000, n100, u.x);
  let nx10: f32 = mix(n010, n110, u.x);
  let nx01: f32 = mix(n001, n101, u.x);
  let nx11: f32 = mix(n011, n111, u.x);
  let nxy0: f32 = mix(nx00, nx10, u.y);
  let nxy1: f32 = mix(nx01, nx11, u.y);
  return clamp(mix(nxy0, nxy1, u.z) * 0.5 + 0.5, 0.0, 1.0);
}`,
  fbm: `fn g4_fbm(p: vec3<f32>, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
  var sum: f32 = 0.0;
  var amp: f32 = 0.5;
  var norm: f32 = 0.0;
  var q: vec3<f32> = p;
  for (var i: i32 = 0; i < 12; i = i + 1) {
    if (i >= octaves) { break; }
    sum = sum + amp * g4_noise3d(q);
    norm = norm + amp;
    q = q * lacunarity + vec3<f32>(17.13, 31.71, 47.29);
    amp = amp * gain;
  }
  return sum / max(norm, 1e-6);
}`,
  ridged: `fn g4_ridged(p: vec3<f32>, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
  var sum: f32 = 0.0;
  var amp: f32 = 0.5;
  var norm: f32 = 0.0;
  var q: vec3<f32> = p;
  for (var i: i32 = 0; i < 12; i = i + 1) {
    if (i >= octaves) { break; }
    let n: f32 = 1.0 - abs(g4_noise3d(q) * 2.0 - 1.0);
    sum = sum + amp * n * n;
    norm = norm + amp;
    q = q * lacunarity + vec3<f32>(17.13, 31.71, 47.29);
    amp = amp * gain;
  }
  return sum / max(norm, 1e-6);
}`,
  hash33: `fn g4_hash33(ip: vec3<i32>) -> vec3<f32> {
  let hx: u32 = g4_hash_u32(bitcast<u32>(ip.x) ^ g4_hash_u32(bitcast<u32>(ip.y) ^ g4_hash_u32(bitcast<u32>(ip.z))));
  let hy: u32 = g4_hash_u32(hx ^ 0x9e3779b9u);
  let hz: u32 = g4_hash_u32(hy ^ 0x85ebca6bu);
  return vec3<f32>(f32(hx & 0x00ffffffu), f32(hy & 0x00ffffffu), f32(hz & 0x00ffffffu)) * (1.0 / 16777216.0);
}`,
  voronoi: `fn g4_voronoi(p: vec3<f32>) -> f32 {
  let fl: vec3<f32> = floor(p);
  let ip: vec3<i32> = vec3<i32>(fl);
  let fp: vec3<f32> = p - fl;
  var md: f32 = 8.0;
  for (var z: i32 = -1; z <= 1; z = z + 1) {
    for (var y: i32 = -1; y <= 1; y = y + 1) {
      for (var x: i32 = -1; x <= 1; x = x + 1) {
        let g: vec3<i32> = vec3<i32>(x, y, z);
        let o: vec3<f32> = g4_hash33(ip + g);
        let r: vec3<f32> = vec3<f32>(g) + o - fp;
        let d: f32 = dot(r, r);
        md = min(md, d);
      }
    }
  }
  return min(sqrt(md), 1.0);
}`,
  checker: `fn g4_checker(p: vec3<f32>) -> f32 {
  return fract((floor(p.x) + floor(p.y) + floor(p.z)) * 0.5) * 2.0;
}`,
  sdf_sphere: `fn g4_sdf_sphere(p: vec3<f32>, r: f32) -> f32 {
  return length(p) - r;
}`,
  sdf_box: `fn g4_sdf_box(p: vec3<f32>, b: vec3<f32>) -> f32 {
  let q: vec3<f32> = abs(p) - b;
  return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}`,
  sdf_cylinder: `fn g4_sdf_cylinder(p: vec3<f32>, r: f32, h: f32) -> f32 {
  let d: vec2<f32> = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
  return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}`,
  sdf_torus: `fn g4_sdf_torus(p: vec3<f32>, t: vec2<f32>) -> f32 {
  let q: vec2<f32> = vec2<f32>(length(p.xz) - t.x, p.y);
  return length(q) - t.y;
}`,
  sdf_capsule: `fn g4_sdf_capsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
  let pa: vec3<f32> = p - a;
  let ba: vec3<f32> = b - a;
  let h: f32 = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
  return length(pa - ba * h) - r;
}`,
  smooth_union: `fn g4_smooth_union(a: f32, b: f32, k: f32) -> f32 {
  let kk: f32 = max(k, 1e-6);
  let h: f32 = clamp(0.5 + 0.5 * (b - a) / kk, 0.0, 1.0);
  return mix(b, a, h) - kk * h * (1.0 - h);
}`,
  smooth_subtract: `fn g4_smooth_subtract(a: f32, b: f32, k: f32) -> f32 {
  let kk: f32 = max(k, 1e-6);
  let h: f32 = clamp(0.5 - 0.5 * (a + b) / kk, 0.0, 1.0);
  return mix(a, -b, h) + kk * h * (1.0 - h);
}`,
  smooth_intersect: `fn g4_smooth_intersect(a: f32, b: f32, k: f32) -> f32 {
  let kk: f32 = max(k, 1e-6);
  let h: f32 = clamp(0.5 - 0.5 * (b - a) / kk, 0.0, 1.0);
  return mix(b, a, h) + kk * h * (1.0 - h);
}`,
  repeat: `fn g4_repeat(p: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
  let active: vec3<bool> = abs(c) > vec3<f32>(1e-8);
  let safeC: vec3<f32> = select(vec3<f32>(1.0), c, active);
  let q: vec3<f32> = p + safeC * 0.5;
  let rep: vec3<f32> = (q - safeC * floor(q / safeC)) - safeC * 0.5;
  return select(p, rep, active);
}`,
});

const FIELD_INPUT_STRUCT = `struct G4FieldInput {
  pos: vec3<f32>,
  normal: vec3<f32>,
  uv: vec2<f32>,
  time: f32,
  curvature: f32,
  cavity: f32,
  thickness: f32,
  viewDir: vec3<f32>,
  cameraPos: vec3<f32>,
};`;

const MATERIAL_OUT_STRUCT = `struct G4MaterialOut {
  color: vec3<f32>,
  roughness: f32,
  metallic: f32,
  height: f32,
  emissive: vec3<f32>,
  clearcoat: f32,
};`;

function fmtWgslLiteral(type, val) {
  if (type === 'bool') return val ? 'true' : 'false';
  if (type === 'f32') return fmtFloat(val);
  return `${WGSL_TYPE[type]}(${val.map(fmtFloat).join(', ')})`;
}

function emitNodeExpr(node, ref, inputMode, isConstExpr) {
  const t = WGSL_TYPE[node.type];
  const a = node.args.map(ref);

  switch (node.op) {
    case 'const':
      return fmtWgslLiteral(node.type, node.value);
    case 'input':
      if (inputMode === 'posOnly' && node.value === 'pos') return 'p';
      return `inp.${node.value}`;
    case 'uniform':
      return `u.u_${node.value.name}`;
    case 'construct':
      return `${t}(${a.join(', ')})`;
    case 'splat':
      return `${t}(${a[0]})`;
    case 'swizzle':
      return /^[a-zA-Z_][a-zA-Z0-9_.]*$/.test(a[0]) ? `${a[0]}.${node.value}` : `(${a[0]}).${node.value}`;
    case 'add': return `(${a[0]} + ${a[1]})`;
    case 'sub': return `(${a[0]} - ${a[1]})`;
    case 'mul': return `(${a[0]} * ${a[1]})`;
    case 'div':
      if (isConstExpr) {
        const rhs = (node.type !== 'f32' && node.args[1].type === 'f32') ? `${t}(${a[1]})` : a[1];
        return `g4_div_${node.type}(${a[0]}, ${rhs})`;
      }
      return `(${a[0]} / ${a[1]})`;
    case 'neg': return `(-(${a[0]}))`;
    case 'mod': return `g4_mod_${node.type}(${a[0]}, ${a[1]})`;
    case 'pow': {
      const expArg = node.args[1];
      if (expArg && expArg.op === 'const') {
        const isAllVal = (v) => Array.isArray(expArg.value) ? expArg.value.every((x) => x === v) : expArg.value === v;
        if (isAllVal(2)) return `g4_pow2_${node.type}(${a[0]})`;
        if (isAllVal(3)) return `g4_pow3_${node.type}(${a[0]})`;
      }
      return `g4_pow_${node.type}(${a[0]}, ${a[1]})`;
    }
    case 'sqrt': return isConstExpr ? `g4_sqrt_${node.type}(${a[0]})` : `sqrt(${a[0]})`;
    case 'abs': return `abs(${a[0]})`;
    case 'min': return `min(${a[0]}, ${a[1]})`;
    case 'max': return `max(${a[0]}, ${a[1]})`;
    case 'clamp': return `min(max(${a[0]}, ${a[1]}), ${a[2]})`;
    case 'saturate': return `saturate(${a[0]})`;
    case 'mix': return `mix(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'smoothstep': return `g4_smoothstep_${node.type}(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'step': return `step(${a[0]}, ${a[1]})`;
    case 'fract': return `fract(${a[0]})`;
    case 'floor': return `floor(${a[0]})`;
    case 'ceil': return `ceil(${a[0]})`;
    case 'round': return `round(${a[0]})`;
    case 'sign': return `sign(${a[0]})`;
    case 'sin': return `sin(${a[0]})`;
    case 'cos': return `cos(${a[0]})`;
    case 'tan': return `tan(${a[0]})`;
    case 'asin': return isConstExpr ? `g4_asin_${node.type}(${a[0]})` : `asin(${a[0]})`;
    case 'acos': return isConstExpr ? `g4_acos_${node.type}(${a[0]})` : `acos(${a[0]})`;
    case 'atan': return `atan(${a[0]})`;
    case 'atan2': return `g4_atan2_${node.type}(${a[0]}, ${a[1]})`;
    case 'exp': return `exp(${a[0]})`;
    case 'log': return isConstExpr ? `g4_log_${node.type}(${a[0]})` : `log(${a[0]})`;
    case 'dot': return `dot(${a[0]}, ${a[1]})`;
    case 'cross': return `cross(${a[0]}, ${a[1]})`;
    case 'normalize': return `g4_normalize_${node.type}(${a[0]})`;
    case 'length': return `length(${a[0]})`;
    case 'distance': return `distance(${a[0]}, ${a[1]})`;
    case 'reflect': return `reflect(${a[0]}, ${a[1]})`;
    case 'lt': return `(${a[0]} < ${a[1]})`;
    case 'le': return `(${a[0]} <= ${a[1]})`;
    case 'gt': return `(${a[0]} > ${a[1]})`;
    case 'ge': return `(${a[0]} >= ${a[1]})`;
    case 'eq': return `(${a[0]} == ${a[1]})`;
    case 'ne': return `(${a[0]} != ${a[1]})`;
    case 'select': {
      const condExpr = node.args[0].type === 'bool' ? a[0] : `(${a[0]} > 0.0)`;
      // WGSL built-in order is select(falseValue, trueValue, cond)
      return `select(${a[2]}, ${a[1]}, ${condExpr})`;
    }
    case 'noise3D': return `g4_noise3d(${a[0]})`;
    case 'fbm':
      return `g4_fbm(${a[0]}, ${node.value.octaves}i, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
    case 'ridged':
      return `g4_ridged(${a[0]}, ${node.value.octaves}i, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
    case 'voronoi': return `g4_voronoi(${a[0]})`;
    case 'checker': return `g4_checker(${a[0]})`;
    case 'sdfSphere': return `g4_sdf_sphere(${a[0]}, ${a[1]})`;
    case 'sdfBox': return `g4_sdf_box(${a[0]}, ${a[1]})`;
    case 'sdfCylinder': return `g4_sdf_cylinder(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'sdfTorus': return `g4_sdf_torus(${a[0]}, ${a[1]})`;
    case 'sdfCapsule': return `g4_sdf_capsule(${a[0]}, ${a[1]}, ${a[2]}, ${a[3]})`;
    case 'smoothUnion': return `g4_smooth_union(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'smoothSubtract': return `g4_smooth_subtract(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'smoothIntersect': return `g4_smooth_intersect(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'repeat': return `g4_repeat(${a[0]}, ${a[1]})`;
    default:
      throw new Error(`Unsupported WGSL AST op: '${node.op}'`);
  }
}

export function emitWGSL(exprOrMaterial, opts = {}) {
  const graph = opts._graph ?? analyzeFieldGraph(exprOrMaterial, opts);
  const includeStructs = opts.includeStructs !== false;
  const debugComments = opts.release ? false : (opts.debugComments !== false);
  const fnName = opts.fnName ?? (graph.isMaterial ? 'g4_eval_material' : 'g4_eval_field');

  // posOnly mode is valid only when single-expr and only `pos` input (or none) is used
  const canPosOnly = !graph.isMaterial &&
    Array.from(graph.usedInputs).every((inp) => inp === 'pos');
  const inputMode = (opts.inputMode === 'posOnly' && canPosOnly) ? 'posOnly' : 'struct';

  const sections = [];

  // 1. Struct declarations
  if (includeStructs) {
    if (inputMode === 'struct') sections.push(FIELD_INPUT_STRUCT);
    if (graph.isMaterial) sections.push(MATERIAL_OUT_STRUCT);
    if (graph.usedUniforms.size > 0) {
      const uList = Array.from(graph.usedUniforms.values());
      const fields = uList
        .map((u) => `  u_${u.name}: ${WGSL_TYPE[u.type]},`)
        .join('\n');
      const defaults = uList.map((u) => fmtWgslLiteral(u.type, u.defaultValue)).join(', ');
      sections.push(`struct G4FieldUniforms {\n${fields}\n};\nconst g4uDefaults = G4FieldUniforms(${defaults});`);
      sections.push(`fn g4_default_uniforms() -> G4FieldUniforms {\n  return G4FieldUniforms(${defaults});\n}`);
    }
  }

  // 2. Tree-shaken helper functions
  const emittedHelperNames = [];
  const helperBlocks = [];
  for (const hKey of WGSL_HELPER_ORDER) {
    if (graph.usedHelpers.has(hKey)) {
      emittedHelperNames.push(hKey);
      helperBlocks.push(WGSL_HELPERS[hKey]);
    }
  }
  if (helperBlocks.length > 0) {
    sections.push(helperBlocks.join('\n\n'));
  }

  // 3. Function body with CSE-deduplicated local bindings
  const exprCache = new Map();
  const ref = (child) => {
    const bound = graph.boundVars.get(child.key);
    if (bound) return bound;
    return exprCache.get(child.key);
  };

  const hoistVarMap = new Map();
  for (const hc of graph.hoistCandidates) {
    if (hc.tempVar) hoistVarMap.set(hc.tempVar, hc);
  }

  const lines = [];
  for (const node of graph.topoNodes) {
    const isConstExpr = graph.constExprKeys ? graph.constExprKeys.has(node.key) : false;
    const code = emitNodeExpr(node, ref, inputMode, isConstExpr);
    const varName = graph.boundVars.get(node.key);
    if (varName) {
      if (debugComments) {
        const tags = graph.keyToTags.get(node.key);
        if (tags && tags.length > 0) {
          const desc = tags.map((st) => {
            const sid = String(st.semanticId ?? '').replace(/[\r\n]+/g, ' ');
            const fl = st.file ? String(st.file).replace(/[\r\n]+/g, ' ') : '';
            return fl ? `${sid} (${fl}${st.line != null ? ':' + st.line : ''})` : sid;
          }).join(', ');
          lines.push(`  // @tag ${desc}`);
        }
        const hc = hoistVarMap.get(varName);
        if (hc) {
          lines.push(`  // @hoist-candidate ${hc.id} (cost=${hc.estimatedCost}, target=${hc.bakeTarget})`);
        }
      }
      lines.push(`  let ${varName}: ${WGSL_TYPE[node.type]} = ${code};`);
      exprCache.set(node.key, varName);
    } else {
      exprCache.set(node.key, code);
    }
  }

  const params = [];
  params.push(inputMode === 'posOnly' ? 'p: vec3<f32>' : 'inp: G4FieldInput');
  if (graph.usedUniforms.size > 0) params.push('u: G4FieldUniforms');

  if (graph.isMaterial) {
    lines.push('  var outMat: G4MaterialOut;');
    for (const r of graph.rootEntries) {
      lines.push(`  outMat.${r.name} = ${ref(r.expr)};`);
    }
    lines.push('  return outMat;');
    sections.push(`fn ${fnName}(${params.join(', ')}) -> G4MaterialOut {\n${lines.join('\n')}\n}`);
  } else {
    const rootExpr = graph.rootEntries[0].expr;
    const retType = WGSL_TYPE[rootExpr.type];
    lines.push(`  return ${ref(rootExpr)};`);
    sections.push(`fn ${fnName}(${params.join(', ')}) -> ${retType} {\n${lines.join('\n')}\n}`);
  }

  const code = sections.join('\n\n') + '\n';

  return {
    code,
    fnName,
    inputMode,
    usedHelpers: emittedHelperNames,
    usedInputs: Array.from(graph.usedInputs),
    usedUniforms: Array.from(graph.usedUniforms.values()),
    optimizationReport: graph.optimizationReport,
    hoistCandidates: graph.hoistCandidates,
    sourceTags: graph.sourceTags,
    isDynamic: graph.isDynamic,
    estimatedCost: graph.totalEstimatedCost,
  };
}
