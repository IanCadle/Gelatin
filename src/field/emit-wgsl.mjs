// @gelatin/engine/field/emit-wgsl — CSE-deduplicated WGSL compiler with tree-shaken helpers,
// PCG3D/2D hashing, exact Quilez Voronoi, compile-time unrolled fbm/ridged,
// forward-mode analytical AD height gradients, and static-hoist optimization report.

import { analyzeFieldGraph, fmtFloat, tagComment, TYPE_WIDTH } from './ast.mjs';
import {
  BL_OPS, BL_HELPER_ORDER, planBandLimit, addBandLimitHelpers, emitBandLimitCall,
  emitFwExpr, emitScalarFw, emitLostVarExpr, buildBandLimitHelper, collectExprDeps, deriveHeightRange,
} from './band-limit.mjs';

export const WGSL_TYPE = /* @__PURE__ */ Object.freeze({
  f32: 'f32',
  vec2: 'vec2<f32>',
  vec3: 'vec3<f32>',
  vec4: 'vec4<f32>',
  bool: 'bool',
});

const COMP = ['x', 'y', 'z', 'w'];
const SWIZ_IDX = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3 };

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
  'dsmoothstep',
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
  'pcg2d',
  'hash_lat2',
  'hash22',
  'hash2',
  'grad2_vec',
  'noise2d',
  'noise2d_d',
  'pcg3d',
  'hash_lat',
  'hash33',
  'hash3',
  'grad3',
  'grad3_vec',
  'noise3d',
  'noise3d_d',
  'voronoi2d',
  'voronoi2_ext',
  'voronoi',
  'voronoi3_ext',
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

const WGSL_HELPERS = /* @__PURE__ */ Object.freeze({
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
  if (abs(x) < 1e-12) {
    if (y < 0.0) { return 1e30; }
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
  dsmoothstep: `fn g4_dsmoothstep(e0: f32, de0: vec3<f32>, e1: f32, de1: vec3<f32>, x: f32, dx: vec3<f32>) -> vec3<f32> {
  let d: f32 = e1 - e0;
  if (abs(d) <= 1e-12) { return vec3<f32>(0.0); }
  let u: f32 = (x - e0) / d;
  if (u <= 0.0 || u >= 1.0) { return vec3<f32>(0.0); }
  let du: vec3<f32> = ((dx - de0) - u * (de1 - de0)) / d;
  return du * (6.0 * u * (1.0 - u));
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
  pcg2d: `fn g4_pcg2d(v_in: vec2<u32>) -> vec2<u32> {
  var v: vec2<u32> = v_in * 1664525u + vec2<u32>(1013904223u);
  v.x = v.x + v.y * 1664525u;
  v.y = v.y + v.x * 1664525u;
  v = v ^ (v >> vec2<u32>(16u));
  v.x = v.x + v.y * 1664525u;
  v.y = v.y + v.x * 1664525u;
  v = v ^ (v >> vec2<u32>(16u));
  return v;
}`,
  hash_lat2: `fn g4_hash_lat2(ip: vec2<i32>) -> u32 {
  return g4_pcg2d(bitcast<vec2<u32>>(ip)).x;
}`,
  hash22: `fn g4_hash22(ip: vec2<i32>) -> vec2<f32> {
  let v: vec2<u32> = g4_pcg2d(bitcast<vec2<u32>>(ip));
  return vec2<f32>(v >> vec2<u32>(8u)) * (1.0 / 16777216.0);
}`,
  hash2: `fn g4_hash2(ip: vec2<i32>) -> f32 {
  let v: vec2<u32> = g4_pcg2d(bitcast<vec2<u32>>(ip));
  return f32((v.x ^ v.y) >> 8u) * (1.0 / 16777216.0);
}`,
  grad2_vec: `fn g4_grad2_vec(h: u32) -> vec2<f32> {
  let g: u32 = h & 7u;
  let a: f32 = select(-1.0, 1.0, (g & 1u) == 0u);
  let b: f32 = select(-0.5, 0.5, (g & 2u) == 0u);
  return select(vec2<f32>(b, a), vec2<f32>(a, b), g < 4u);
}`,
  noise2d: `fn g4_noise2d(p: vec2<f32>) -> f32 {
  let fl: vec2<f32> = floor(p);
  let ip: vec2<i32> = vec2<i32>(fl);
  let f: vec2<f32> = p - fl;
  let u: vec2<f32> = f * f * f * (f * (f * 6.0 - vec2<f32>(15.0)) + vec2<f32>(10.0));
  let n00: f32 = dot(g4_grad2_vec(g4_hash_lat2(ip + vec2<i32>(0, 0))), f - vec2<f32>(0.0, 0.0));
  let n10: f32 = dot(g4_grad2_vec(g4_hash_lat2(ip + vec2<i32>(1, 0))), f - vec2<f32>(1.0, 0.0));
  let n01: f32 = dot(g4_grad2_vec(g4_hash_lat2(ip + vec2<i32>(0, 1))), f - vec2<f32>(0.0, 1.0));
  let n11: f32 = dot(g4_grad2_vec(g4_hash_lat2(ip + vec2<i32>(1, 1))), f - vec2<f32>(1.0, 1.0));
  let nx0: f32 = mix(n00, n10, u.x);
  let nx1: f32 = mix(n01, n11, u.x);
  return clamp(mix(nx0, nx1, u.y) * 0.5 + 0.5, 0.0, 1.0);
}`,
  noise2d_d: `fn g4_noise2d_d(p: vec2<f32>) -> vec3<f32> {
  let fl: vec2<f32> = floor(p);
  let ip: vec2<i32> = vec2<i32>(fl);
  let f: vec2<f32> = p - fl;
  let u: vec2<f32> = f * f * f * (f * (f * 6.0 - vec2<f32>(15.0)) + vec2<f32>(10.0));
  let du: vec2<f32> = 30.0 * f * f * (f * (f - vec2<f32>(2.0)) + vec2<f32>(1.0));
  let g00: vec2<f32> = g4_grad2_vec(g4_hash_lat2(ip + vec2<i32>(0, 0)));
  let g10: vec2<f32> = g4_grad2_vec(g4_hash_lat2(ip + vec2<i32>(1, 0)));
  let g01: vec2<f32> = g4_grad2_vec(g4_hash_lat2(ip + vec2<i32>(0, 1)));
  let g11: vec2<f32> = g4_grad2_vec(g4_hash_lat2(ip + vec2<i32>(1, 1)));
  let n00: f32 = dot(g00, f - vec2<f32>(0.0, 0.0));
  let n10: f32 = dot(g10, f - vec2<f32>(1.0, 0.0));
  let n01: f32 = dot(g01, f - vec2<f32>(0.0, 1.0));
  let n11: f32 = dot(g11, f - vec2<f32>(1.0, 1.0));
  let k1: f32 = n10 - n00;
  let k2: f32 = n01 - n00;
  let k3: f32 = n00 - n10 - n01 + n11;
  let raw: f32 = n00 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
  let grd: vec2<f32> = mix(mix(g00, g10, u.x), mix(g01, g11, u.x), u.y) + du * vec2<f32>(k1 + k3 * u.y, k2 + k3 * u.x);
  let val: f32 = clamp(raw * 0.5 + 0.5, 0.0, 1.0);
  let drv: vec2<f32> = select(vec2<f32>(0.0), grd * 0.5, raw > -1.0 && raw < 1.0);
  return vec3<f32>(val, drv);
}`,
  pcg3d: `fn g4_pcg3d(v_in: vec3<u32>) -> vec3<u32> {
  var v: vec3<u32> = v_in * 1664525u + vec3<u32>(1013904223u);
  v.x = v.x + v.y * v.z;
  v.y = v.y + v.z * v.x;
  v.z = v.z + v.x * v.y;
  v = v ^ (v >> vec3<u32>(16u));
  v.x = v.x + v.y * v.z;
  v.y = v.y + v.z * v.x;
  v.z = v.z + v.x * v.y;
  return v;
}`,
  hash_lat: `fn g4_hash_lat(ip: vec3<i32>) -> u32 {
  return g4_pcg3d(bitcast<vec3<u32>>(ip)).x;
}`,
  hash33: `fn g4_hash33(ip: vec3<i32>) -> vec3<f32> {
  let v: vec3<u32> = g4_pcg3d(bitcast<vec3<u32>>(ip));
  return vec3<f32>(v >> vec3<u32>(8u)) * (1.0 / 16777216.0);
}`,
  hash3: `fn g4_hash3(ip: vec3<i32>) -> f32 {
  let v: vec3<u32> = g4_pcg3d(bitcast<vec3<u32>>(ip));
  return f32((v.x ^ v.y ^ v.z) >> 8u) * (1.0 / 16777216.0);
}`,
  grad3: `fn g4_grad3(h: u32, p: vec3<f32>) -> f32 {
  let g: u32 = h & 15u;
  let u: f32 = select(p.y, p.x, g < 8u);
  let v: f32 = select(select(p.z, p.x, g == 12u || g == 14u), p.y, g < 4u);
  let a: f32 = select(-u, u, (g & 1u) == 0u);
  let b: f32 = select(-v, v, (g & 2u) == 0u);
  return a + b;
}`,
  grad3_vec: `fn g4_grad3_vec(h: u32) -> vec3<f32> {
  let g: u32 = h & 15u;
  let a: f32 = select(-1.0, 1.0, (g & 1u) == 0u);
  let b: f32 = select(-1.0, 1.0, (g & 2u) == 0u);
  if (g < 4u) { return vec3<f32>(a, b, 0.0); }
  if (g < 8u) { return vec3<f32>(a, 0.0, b); }
  if (g == 12u || g == 14u) { return vec3<f32>(b, a, 0.0); }
  return vec3<f32>(0.0, a, b);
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
  noise3d_d: `fn g4_noise3d_d(p: vec3<f32>) -> vec4<f32> {
  let fl: vec3<f32> = floor(p);
  let ip: vec3<i32> = vec3<i32>(fl);
  let f: vec3<f32> = p - fl;
  let u: vec3<f32> = f * f * f * (f * (f * 6.0 - vec3<f32>(15.0)) + vec3<f32>(10.0));
  let du: vec3<f32> = 30.0 * f * f * (f * (f - vec3<f32>(2.0)) + vec3<f32>(1.0));
  let g000: vec3<f32> = g4_grad3_vec(g4_hash_lat(ip + vec3<i32>(0, 0, 0)));
  let g100: vec3<f32> = g4_grad3_vec(g4_hash_lat(ip + vec3<i32>(1, 0, 0)));
  let g010: vec3<f32> = g4_grad3_vec(g4_hash_lat(ip + vec3<i32>(0, 1, 0)));
  let g110: vec3<f32> = g4_grad3_vec(g4_hash_lat(ip + vec3<i32>(1, 1, 0)));
  let g001: vec3<f32> = g4_grad3_vec(g4_hash_lat(ip + vec3<i32>(0, 0, 1)));
  let g101: vec3<f32> = g4_grad3_vec(g4_hash_lat(ip + vec3<i32>(1, 0, 1)));
  let g011: vec3<f32> = g4_grad3_vec(g4_hash_lat(ip + vec3<i32>(0, 1, 1)));
  let g111: vec3<f32> = g4_grad3_vec(g4_hash_lat(ip + vec3<i32>(1, 1, 1)));
  let n000: f32 = dot(g000, f - vec3<f32>(0.0, 0.0, 0.0));
  let n100: f32 = dot(g100, f - vec3<f32>(1.0, 0.0, 0.0));
  let n010: f32 = dot(g010, f - vec3<f32>(0.0, 1.0, 0.0));
  let n110: f32 = dot(g110, f - vec3<f32>(1.0, 1.0, 0.0));
  let n001: f32 = dot(g001, f - vec3<f32>(0.0, 0.0, 1.0));
  let n101: f32 = dot(g101, f - vec3<f32>(1.0, 0.0, 1.0));
  let n011: f32 = dot(g011, f - vec3<f32>(0.0, 1.0, 1.0));
  let n111: f32 = dot(g111, f - vec3<f32>(1.0, 1.0, 1.0));
  let k1: f32 = n100 - n000;
  let k2: f32 = n010 - n000;
  let k3: f32 = n001 - n000;
  let k4: f32 = n000 - n100 - n010 + n110;
  let k5: f32 = n000 - n010 - n001 + n011;
  let k6: f32 = n000 - n100 - n001 + n101;
  let k7: f32 = -n000 + n100 + n010 - n110 + n001 - n101 - n011 + n111;
  let raw: f32 = n000 + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
  let gx00: vec3<f32> = mix(g000, g100, u.x);
  let gx10: vec3<f32> = mix(g010, g110, u.x);
  let gx01: vec3<f32> = mix(g001, g101, u.x);
  let gx11: vec3<f32> = mix(g011, g111, u.x);
  let gxy0: vec3<f32> = mix(gx00, gx10, u.y);
  let gxy1: vec3<f32> = mix(gx01, gx11, u.y);
  let grd: vec3<f32> = mix(gxy0, gxy1, u.z) + du * vec3<f32>(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z, k2 + k4 * u.x + k5 * u.z + k7 * u.x * u.z, k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);
  let val: f32 = clamp(raw * 0.5 + 0.5, 0.0, 1.0);
  let drv: vec3<f32> = select(vec3<f32>(0.0), grd * 0.5, raw > -1.0 && raw < 1.0);
  return vec4<f32>(val, drv);
}`,
  voronoi2d: `fn g4_voronoi2(p: vec2<f32>) -> f32 {
  let fl: vec2<f32> = floor(p);
  let ip: vec2<i32> = vec2<i32>(fl);
  let fp: vec2<f32> = p - fl;
  var md: f32 = 8.0;
  for (var y: i32 = -1; y <= 1; y = y + 1) {
    for (var x: i32 = -1; x <= 1; x = x + 1) {
      let g: vec2<i32> = vec2<i32>(x, y);
      let o: vec2<f32> = g4_hash22(ip + g);
      let r: vec2<f32> = vec2<f32>(g) + o - fp;
      let d: f32 = dot(r, r);
      md = min(md, d);
    }
  }
  return min(sqrt(md), 1.0);
}`,
  voronoi2_ext: `fn g4_voronoi2_ext(p: vec2<f32>) -> vec3<f32> {
  let fl: vec2<f32> = floor(p);
  let ip: vec2<i32> = vec2<i32>(fl);
  let fp: vec2<f32> = p - fl;
  var md: f32 = 8.0;
  var mr: vec2<f32> = vec2<f32>(0.0);
  var mg: vec2<i32> = vec2<i32>(0);
  for (var y: i32 = -1; y <= 1; y = y + 1) {
    for (var x: i32 = -1; x <= 1; x = x + 1) {
      let g: vec2<i32> = vec2<i32>(x, y);
      let o: vec2<f32> = g4_hash22(ip + g);
      let r: vec2<f32> = vec2<f32>(g) + o - fp;
      let d: f32 = dot(r, r);
      if (d < md) {
        md = d;
        mr = r;
        mg = g;
      }
    }
  }
  var md2: f32 = 8.0;
  for (var y: i32 = -2; y <= 2; y = y + 1) {
    for (var x: i32 = -2; x <= 2; x = x + 1) {
      if (x == 0 && y == 0) { continue; }
      let g: vec2<i32> = mg + vec2<i32>(x, y);
      let o: vec2<f32> = g4_hash22(ip + g);
      let r: vec2<f32> = vec2<f32>(g) + o - fp;
      let df: vec2<f32> = r - mr;
      let dl: f32 = dot(df, df);
      if (dl > 1e-6) {
        md2 = min(md2, dot(0.5 * (mr + r), df / sqrt(dl)));
      }
    }
  }
  let cid: f32 = g4_hash2(ip + mg);
  return vec3<f32>(min(sqrt(md), 1.0), max(md2, 0.0), cid);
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
  voronoi3_ext: `fn g4_voronoi3_ext(p: vec3<f32>) -> vec3<f32> {
  let fl: vec3<f32> = floor(p);
  let ip: vec3<i32> = vec3<i32>(fl);
  let fp: vec3<f32> = p - fl;
  var md: f32 = 8.0;
  var mr: vec3<f32> = vec3<f32>(0.0);
  var mg: vec3<i32> = vec3<i32>(0);
  for (var z: i32 = -1; z <= 1; z = z + 1) {
    for (var y: i32 = -1; y <= 1; y = y + 1) {
      for (var x: i32 = -1; x <= 1; x = x + 1) {
        let g: vec3<i32> = vec3<i32>(x, y, z);
        let o: vec3<f32> = g4_hash33(ip + g);
        let r: vec3<f32> = vec3<f32>(g) + o - fp;
        let d: f32 = dot(r, r);
        if (d < md) {
          md = d;
          mr = r;
          mg = g;
        }
      }
    }
  }
  var md2: f32 = 8.0;
  for (var z: i32 = -1; z <= 1; z = z + 1) {
    for (var y: i32 = -1; y <= 1; y = y + 1) {
      for (var x: i32 = -1; x <= 1; x = x + 1) {
        if (x == 0 && y == 0 && z == 0) { continue; }
        let g: vec3<i32> = mg + vec3<i32>(x, y, z);
        let o: vec3<f32> = g4_hash33(ip + g);
        let r: vec3<f32> = vec3<f32>(g) + o - fp;
        let df: vec3<f32> = r - mr;
        let dl: f32 = dot(df, df);
        if (dl > 1e-6) {
          md2 = min(md2, dot(0.5 * (mr + r), df / sqrt(dl)));
        }
      }
    }
  }
  let cid: f32 = g4_hash3(ip + mg);
  return vec3<f32>(min(sqrt(md), 1.0), max(md2, 0.0), cid);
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
  let isOn: vec3<bool> = abs(c) > vec3<f32>(1e-8);
  let safeC: vec3<f32> = select(vec3<f32>(1.0), c, isOn);
  let q: vec3<f32> = p + safeC * 0.5;
  let rep: vec3<f32> = (q - safeC * floor(q / safeC)) - safeC * 0.5;
  return select(p, rep, isOn);
}`,
});

function buildUnrolledFractalWgsl(key) {
  const m = /^(fbm2d_d|ridged2d_d|fbm_d|ridged_d|fbm2d|ridged2d|fbm|ridged)_(\d+)$/.exec(key);
  if (!m) return null;
  const kind = m[1];
  const oct = Number(m[2]);
  const is2D = kind.includes('2d');
  const isRidged = kind.startsWith('ridged');
  const isAd = kind.endsWith('_d');
  const pType = is2D ? 'vec2<f32>' : 'vec3<f32>';
  const shift = is2D ? 'vec2<f32>(17.13, 31.71)' : 'vec3<f32>(17.13, 31.71, 47.29)';
  const noiseFn = is2D ? (isAd ? 'g4_noise2d_d' : 'g4_noise2d') : (isAd ? 'g4_noise3d_d' : 'g4_noise3d');
  const retType = isAd ? (is2D ? 'vec3<f32>' : 'vec4<f32>') : 'f32';
  const gSwiz = is2D ? 'yz' : 'yzw';

  if (oct === 1) {
    if (!isAd && !isRidged) {
      return `fn g4_${key}(p: ${pType}, lac: f32, gn: f32) -> f32 {\n  return ${noiseFn}(p);\n}`;
    }
    if (!isAd && isRidged) {
      return `fn g4_${key}(p: ${pType}, lac: f32, gn: f32) -> f32 {\n  let r0: f32 = 1.0 - abs(${noiseFn}(p) * 2.0 - 1.0);\n  return r0 * r0;\n}`;
    }
    if (isAd && !isRidged) {
      return `fn g4_${key}(p: ${pType}, lac: f32, gn: f32) -> ${retType} {\n  return ${noiseFn}(p);\n}`;
    }
    return `fn g4_${key}(p: ${pType}, lac: f32, gn: f32) -> ${retType} {\n  let d0: ${retType} = ${noiseFn}(p);\n  let s0: f32 = d0.x * 2.0 - 1.0;\n  let r0: f32 = 1.0 - abs(s0);\n  return ${retType}(r0 * r0, (-4.0 * r0 * sign(s0)) * d0.${gSwiz});\n}`;
  }

  const lines = [
    `fn g4_${key}(p: ${pType}, lac: f32, gn: f32) -> ${retType} {`,
    `  var acc: f32 = 0.0;`,
    ...(isAd ? [`  var grd: ${pType} = ${pType}(0.0);`] : []),
    `  var amp: f32 = 0.5;`,
    ...(isAd ? [`  var frq: f32 = 1.0;`] : []),
    `  var nrm: f32 = 0.0;`,
    `  var q: ${pType} = p;`,
  ];
  for (let i = 0; i < oct; i++) {
    if (!isAd) {
      if (!isRidged) {
        lines.push(`  acc = acc + amp * ${noiseFn}(q);`);
      } else {
        lines.push(`  let r${i}: f32 = 1.0 - abs(${noiseFn}(q) * 2.0 - 1.0);`);
        lines.push(`  acc = acc + amp * r${i} * r${i};`);
      }
    } else {
      lines.push(`  let d${i}: ${retType} = ${noiseFn}(q);`);
      if (!isRidged) {
        lines.push(`  acc = acc + amp * d${i}.x;`);
        lines.push(`  grd = grd + (amp * frq) * d${i}.${gSwiz};`);
      } else {
        lines.push(`  let s${i}: f32 = d${i}.x * 2.0 - 1.0;`);
        lines.push(`  let r${i}: f32 = 1.0 - abs(s${i});`);
        lines.push(`  acc = acc + amp * r${i} * r${i};`);
        lines.push(`  grd = grd + (amp * frq * (-4.0 * r${i} * sign(s${i}))) * d${i}.${gSwiz};`);
      }
    }
    lines.push(`  nrm = nrm + amp;`);
    if (i < oct - 1) {
      lines.push(`  q = q * lac + ${shift};`);
      lines.push(`  amp = amp * gn;`);
      if (isAd) lines.push(`  frq = frq * lac;`);
    }
  }
  if (isAd) {
    lines.push(`  let invN: f32 = 1.0 / max(nrm, 1e-6);`);
    lines.push(`  return ${retType}(acc * invN, grd * invN);`);
  } else {
    lines.push(`  return acc / max(nrm, 1e-6);`);
  }
  lines.push(`}`);
  return lines.join('\n');
}

export const FIELD_INPUT_STRUCT_WGSL = `struct G4FieldInput {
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

export function fmtWgslLiteral(type, val) {
  if (type === 'bool') return val ? 'true' : 'false';
  if (type === 'f32') return fmtFloat(val);
  return `${WGSL_TYPE[type]}(${val.map(fmtFloat).join(', ')})`;
}

export function collectWgslHelpers(helperSet) {
  const names = [];
  const blocks = [];
  const emitted = new Set();
  for (const hKey of WGSL_HELPER_ORDER) {
    if (helperSet.has(hKey)) {
      names.push(hKey);
      blocks.push(WGSL_HELPERS[hKey]);
      emitted.add(hKey);
    }
  }
  for (const hKey of BL_HELPER_ORDER) {
    if (helperSet.has(hKey)) {
      const code = buildBandLimitHelper(hKey, 'wgsl');
      if (code) {
        names.push(hKey);
        blocks.push(code);
        emitted.add(hKey);
      }
    }
  }
  const dynKeys = [];
  for (const hKey of helperSet) {
    if (!emitted.has(hKey)) dynKeys.push(hKey);
  }
  dynKeys.sort();
  for (const hKey of dynKeys) {
    const code = buildUnrolledFractalWgsl(hKey) ?? buildBandLimitHelper(hKey, 'wgsl');
    if (code) {
      names.push(hKey);
      blocks.push(code);
    }
  }
  return { names, blocks };
}

export function emitNodeExprWgsl(node, ref, inputMode, isConstExpr) {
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
    case 'fwidth': return `fwidth(${a[0]})`;
    case 'dpdx': return `dpdx(${a[0]})`;
    case 'dpdy': return `dpdy(${a[0]})`;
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
    case 'noise2D': return `g4_noise2d(${a[0]})`;
    case 'noise3D': return `g4_noise3d(${a[0]})`;
    case 'fbm':
      return `g4_fbm_${node.value.octaves}(${a[0]}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
    case 'fbm2D':
      return `g4_fbm2d_${node.value.octaves}(${a[0]}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
    case 'ridged':
      return `g4_ridged_${node.value.octaves}(${a[0]}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
    case 'ridged2D':
      return `g4_ridged2d_${node.value.octaves}(${a[0]}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
    case 'voronoi': return `g4_voronoi(${a[0]})`;
    case 'voronoi2D': return `g4_voronoi2(${a[0]})`;
    case 'voronoi3Ext': return `g4_voronoi3_ext(${a[0]})`;
    case 'voronoi2Ext': return `g4_voronoi2_ext(${a[0]})`;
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

// --- Forward-Mode Analytical AD for Height Bump Gradients (d/dpos) ---
const AD_SUPPORTED_OPS = /* @__PURE__ */ new Set([
  'const', 'input', 'uniform', 'construct', 'splat', 'swizzle',
  'add', 'sub', 'mul', 'div', 'neg', 'pow', 'sqrt', 'abs',
  'sin', 'cos', 'tan', 'exp', 'log',
  'min', 'max', 'clamp', 'saturate', 'mix', 'smoothstep',
  'dot', 'length', 'distance',
  'noise2D', 'noise3D', 'fbm', 'fbm2D', 'ridged', 'ridged2D',
  'repeat', 'sdfSphere', 'sdfBox',
]);

// Inputs whose surface gradient d(input)/d(pos) is identically zero.
// Any other non-`pos` input (`uv`, `uv1`, `localPos`, `normal`, `curvature`, `cavity`,
// `thickness`, `tangent`, `vertexScalar`, `viewDir`) varies across the mesh surface, so
// differentiating only w.r.t. `pos` would silently drop its bump contribution; fall back
// cleanly to screen-space surface gradients (`dpdx/dpdy(fo.height)`) instead.
const AD_CONST_INPUTS = /* @__PURE__ */ new Set(['time', 'cameraPos']);

function collectHeightSubgraph(heightExpr) {
  if (!heightExpr || heightExpr.op === 'const' || heightExpr.type !== 'f32') return null;
  const visited = new Set();
  const topo = [];
  const stack = [{ node: heightExpr, idx: 0 }];
  const inStack = new Set();
  while (stack.length > 0) {
    const top = stack[stack.length - 1];
    const n = top.node;
    if (top.idx === 0) {
      if (visited.has(n.key)) { stack.pop(); continue; }
      if (!AD_SUPPORTED_OPS.has(n.op) || n.type === 'bool') return null;
      if (n.op === 'input' && n.value !== 'pos' && !AD_CONST_INPUTS.has(n.value)) return null;
      inStack.add(n.key);
    }
    if (top.idx < n.args.length) {
      const c = n.args[top.idx++];
      if (!visited.has(c.key) && !inStack.has(c.key)) stack.push({ node: c, idx: 0 });
    } else {
      stack.pop();
      inStack.delete(n.key);
      if (!visited.has(n.key)) {
        visited.add(n.key);
        topo.push(n);
      }
    }
  }
  const dependsOnPos = new Set();
  for (const n of topo) {
    if (n.op === 'input' && n.value === 'pos') dependsOnPos.add(n.key);
    else if (n.args.some((c) => dependsOnPos.has(c.key))) dependsOnPos.add(n.key);
  }
  if (!dependsOnPos.has(heightExpr.key)) return null;
  return { topo, dependsOnPos };
}

function buildHeightGradWgsl(heightExpr, fnName, params, helperSet, constExprKeys, blPlan = null) {
  const sub = collectHeightSubgraph(heightExpr);
  if (!sub) return null;
  const { topo, dependsOnPos } = sub;

  const vName = new Map();
  const fwName = new Map();
  const useBl = Boolean(blPlan?.hasAny);
  const hasFw = (c) => Boolean(useBl && blPlan.hasFwKeys.has(c.key) && fwName.has(c.key));
  const fwRef = (c) => fwName.get(c.key);
  // Per-component vec3<f32> derivative SSA bindings (`ad{i}` for f32, `ad{i}_{k}` for vec2/3/4).
  // Storing flat vec3<f32> components instead of mat{2,3,4}x3<f32> avoids indexing freshly composed
  // matrices (`m[k]`), which triggers a `naga` `process_overrides` `ExpressionAlreadyInScope` bug
  // whenever any column of a composed matrix is read more than once (Firefox/wgpu).
  const dComps = new Map();
  const lines = [];

  const valComp = (node, k) => {
    const v = vName.get(node.key);
    return node.type === 'f32' ? v : `${v}.${COMP[k]}`;
  };
  const derComp = (node, k) => {
    if (!dependsOnPos.has(node.key)) return 'vec3<f32>(0.0)';
    const dc = dComps.get(node.key);
    return node.type === 'f32' ? dc[0] : dc[k];
  };
  const derDotVec = (compExprs, vecExpr, swiz = COMP) =>
    `(${compExprs.map((c, k) => `(${c} * ${vecExpr}.${swiz[k]})`).join(' + ')})`;
  const refV = (c) => vName.get(c.key);

  for (let i = 0; i < topo.length; i++) {
    const node = topo[i];
    const vn = `av${i}`;
    const dn = `ad${i}`;
    const w = TYPE_WIDTH[node.type];
    const hasD = dependsOnPos.has(node.key);
    const isCE = constExprKeys ? constExprKeys.has(node.key) : false;
    vName.set(node.key, vn);
    if (hasD) {
      dComps.set(node.key, w === 1 ? [dn] : Array.from({ length: w }, (_, k) => `${dn}_${k}`));
    }

    // Special fused primal + derivative ops (noise / fractal / sdf)
    if (hasD && (node.op === 'noise2D' || node.op === 'noise3D' || node.op === 'fbm' || node.op === 'fbm2D' || node.op === 'ridged' || node.op === 'ridged2D')) {
      const a0 = node.args[0];
      const va0 = vName.get(a0.key);
      let call;
      let is2 = node.op === 'noise2D' || node.op === 'fbm2D' || node.op === 'ridged2D';
      if (useBl && blPlan.blNodeKeys.has(node.key) && hasFw(a0)) {
        addBandLimitHelpers(helperSet, node, { isAd: true, hasLostVar: false });
        const fwArg0 = fwRef(a0);
        call = emitBandLimitCall(node, va0, fwArg0, emitScalarFw(fwArg0, a0.type, 'wgsl'), true);
      } else if (node.op === 'noise2D') {
        helperSet.add('pcg2d'); helperSet.add('hash_lat2'); helperSet.add('grad2_vec'); helperSet.add('noise2d_d');
        call = `g4_noise2d_d(${va0})`;
      } else if (node.op === 'noise3D') {
        helperSet.add('pcg3d'); helperSet.add('hash_lat'); helperSet.add('grad3_vec'); helperSet.add('noise3d_d');
        call = `g4_noise3d_d(${va0})`;
      } else if (node.op === 'fbm') {
        helperSet.add('pcg3d'); helperSet.add('hash_lat'); helperSet.add('grad3_vec'); helperSet.add('noise3d_d');
        helperSet.add(`fbm_d_${node.value.octaves}`);
        call = `g4_fbm_d_${node.value.octaves}(${va0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
      } else if (node.op === 'fbm2D') {
        helperSet.add('pcg2d'); helperSet.add('hash_lat2'); helperSet.add('grad2_vec'); helperSet.add('noise2d_d');
        helperSet.add(`fbm2d_d_${node.value.octaves}`);
        call = `g4_fbm2d_d_${node.value.octaves}(${va0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
      } else if (node.op === 'ridged') {
        helperSet.add('pcg3d'); helperSet.add('hash_lat'); helperSet.add('grad3_vec'); helperSet.add('noise3d_d');
        helperSet.add(`ridged_d_${node.value.octaves}`);
        call = `g4_ridged_d_${node.value.octaves}(${va0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
      } else {
        helperSet.add('pcg2d'); helperSet.add('hash_lat2'); helperSet.add('grad2_vec'); helperSet.add('noise2d_d');
        helperSet.add(`ridged2d_d_${node.value.octaves}`);
        call = `g4_ridged2d_d_${node.value.octaves}(${va0}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
      }
      const dType = is2 ? 'vec3<f32>' : 'vec4<f32>';
      const gSwiz = is2 ? ['y', 'z'] : ['y', 'z', 'w'];
      const da0Comps = is2
        ? [derComp(a0, 0), derComp(a0, 1)]
        : [derComp(a0, 0), derComp(a0, 1), derComp(a0, 2)];
      lines.push(`  let an_${i}: ${dType} = ${call};`);
      lines.push(`  let ${vn}: f32 = an_${i}.x;`);
      lines.push(`  let ${dn}: vec3<f32> = ${derDotVec(da0Comps, `an_${i}`, gSwiz)};`);
      if (useBl && blPlan.hasFwKeys.has(node.key)) {
        helperSet.add('bl_fade');
        const fwc = emitFwExpr(node, 'wgsl', fwRef, refV, hasFw);
        lines.push(`  let afw_${i}: ${WGSL_TYPE[node.type]} = ${fwc};`);
        fwName.set(node.key, `afw_${i}`);
      }
      continue;
    }

    if (hasD && node.op === 'sdfSphere') {
      const [ap, ar] = node.args;
      const vp = vName.get(ap.key);
      const vr = vName.get(ar.key);
      const hasDp = dependsOnPos.has(ap.key);
      const hasDr = dependsOnPos.has(ar.key);
      lines.push(`  let asl_${i}: f32 = length(${vp});`);
      lines.push(`  let ${vn}: f32 = asl_${i} - ${vr};`);
      const pDot = hasDp ? derDotVec([derComp(ap, 0), derComp(ap, 1), derComp(ap, 2)], vp) : '';
      const pTerm = hasDp ? `select(vec3<f32>(0.0), ${pDot} / max(asl_${i}, 1e-8), asl_${i} > 1e-8)` : 'vec3<f32>(0.0)';
      const rTerm = hasDr ? ` - ${derComp(ar, 0)}` : '';
      lines.push(`  let ${dn}: vec3<f32> = ${pTerm}${rTerm};`);
      continue;
    }

    if (hasD && node.op === 'sdfBox') {
      const [ap, ab] = node.args;
      const vp = vName.get(ap.key);
      const vb = vName.get(ab.key);
      const hasDp = dependsOnPos.has(ap.key);
      const hasDb = dependsOnPos.has(ab.key);
      lines.push(`  let abq_${i}: vec3<f32> = abs(${vp}) - ${vb};`);
      lines.push(`  let abm_${i}: vec3<f32> = max(abq_${i}, vec3<f32>(0.0));`);
      lines.push(`  let abl_${i}: f32 = length(abm_${i});`);
      lines.push(`  let ${vn}: f32 = abl_${i} + min(max(abq_${i}.x, max(abq_${i}.y, abq_${i}.z)), 0.0);`);
      const dqs = [0, 1, 2].map((k) => {
        const pt = hasDp ? `(${derComp(ap, k)} * sign(${vp}.${COMP[k]}))` : '';
        const bt = hasDb ? derComp(ab, k) : '';
        if (pt && bt) return `(${pt} - ${bt})`;
        if (pt) return pt;
        return `(-${bt})`;
      });
      lines.push(`  let abdq_${i}_0: vec3<f32> = ${dqs[0]};`);
      lines.push(`  let abdq_${i}_1: vec3<f32> = ${dqs[1]};`);
      lines.push(`  let abdq_${i}_2: vec3<f32> = ${dqs[2]};`);
      lines.push(`  let abin_${i}: vec3<f32> = select(select(abdq_${i}_2, abdq_${i}_1, abq_${i}.y >= abq_${i}.z), abdq_${i}_0, abq_${i}.x >= abq_${i}.y && abq_${i}.x >= abq_${i}.z);`);
      lines.push(`  let ${dn}: vec3<f32> = select(abin_${i}, ${derDotVec([`abdq_${i}_0`, `abdq_${i}_1`, `abdq_${i}_2`], `abm_${i}`)} / max(abl_${i}, 1e-8), abl_${i} > 1e-8);`);
      continue;
    }

    // Standard primal evaluation
    const primalExpr = emitNodeExprWgsl(node, refV, 'struct', isCE);
    lines.push(`  let ${vn}: ${WGSL_TYPE[node.type]} = ${primalExpr};`);
    if (useBl && blPlan.hasFwKeys.has(node.key)) {
      const fwc = emitFwExpr(node, 'wgsl', fwRef, refV, hasFw);
      if (node.op === 'input') {
        fwName.set(node.key, fwc);
      } else {
        lines.push(`  let afw_${i}: ${WGSL_TYPE[node.type]} = ${fwc};`);
        fwName.set(node.key, `afw_${i}`);
      }
    }
    if (!hasD) continue;

    // Forward-mode derivative rules (always yields `w` per-component `vec3<f32>` expressions)
    let derComps;
    switch (node.op) {
      case 'input': // must be 'pos'
        derComps = ['vec3<f32>(1.0, 0.0, 0.0)', 'vec3<f32>(0.0, 1.0, 0.0)', 'vec3<f32>(0.0, 0.0, 1.0)'];
        break;
      case 'splat': {
        const da = derComp(node.args[0], 0);
        derComps = new Array(w).fill(da);
        break;
      }
      case 'construct': {
        derComps = [];
        for (const arg of node.args) {
          const aw = TYPE_WIDTH[arg.type];
          for (let k = 0; k < aw; k++) derComps.push(derComp(arg, k));
        }
        break;
      }
      case 'swizzle': {
        const src = node.args[0];
        derComps = Array.from(node.value).map((ch) => derComp(src, SWIZ_IDX[ch]));
        break;
      }
      case 'add': {
        const [a, b] = node.args;
        const ha = dependsOnPos.has(a.key), hb = dependsOnPos.has(b.key);
        derComps = Array.from({ length: w }, (_, k) =>
          (ha && hb ? `(${derComp(a, k)} + ${derComp(b, k)})` : (ha ? derComp(a, k) : derComp(b, k)))
        );
        break;
      }
      case 'sub': {
        const [a, b] = node.args;
        const ha = dependsOnPos.has(a.key), hb = dependsOnPos.has(b.key);
        derComps = Array.from({ length: w }, (_, k) => {
          if (ha && hb) return `(${derComp(a, k)} - ${derComp(b, k)})`;
          if (ha) return derComp(a, k);
          return `(-${derComp(b, k)})`;
        });
        break;
      }
      case 'neg': {
        const a = node.args[0];
        derComps = Array.from({ length: w }, (_, k) => `(-${derComp(a, k)})`);
        break;
      }
      case 'mul': {
        const [a, b] = node.args;
        const ha = dependsOnPos.has(a.key), hb = dependsOnPos.has(b.key);
        derComps = Array.from({ length: w }, (_, k) => {
          const va = valComp(a, k), vb = valComp(b, k);
          if (ha && hb) return `(${derComp(a, k)} * ${vb} + ${derComp(b, k)} * ${va})`;
          if (ha) return `(${derComp(a, k)} * ${vb})`;
          return `(${derComp(b, k)} * ${va})`;
        });
        break;
      }
      case 'div': {
        const [a, b] = node.args;
        const ha = dependsOnPos.has(a.key), hb = dependsOnPos.has(b.key);
        derComps = Array.from({ length: w }, (_, k) => {
          const va = valComp(a, k), vb = valComp(b, k);
          const safeB = `select(1.0, ${vb}, abs(${vb}) > 1e-12)`;
          if (ha && !hb) return `select(vec3<f32>(0.0), ${derComp(a, k)} / ${safeB}, abs(${vb}) > 1e-12)`;
          if (!ha && hb) return `select(vec3<f32>(0.0), (${derComp(b, k)} * (-${va})) / (${safeB} * ${safeB}), abs(${vb}) > 1e-12)`;
          return `select(vec3<f32>(0.0), (${derComp(a, k)} * ${vb} - ${derComp(b, k)} * ${va}) / (${safeB} * ${safeB}), abs(${vb}) > 1e-12)`;
        });
        break;
      }
      case 'pow': {
        const [a, b] = node.args;
        const ha = dependsOnPos.has(a.key), hb = dependsOnPos.has(b.key);
        const isConstB = b.op === 'const';
        const isAllVal = (v) => isConstB && (Array.isArray(b.value) ? b.value.every((x) => x === v) : b.value === v);
        if (!isAllVal(2) && !isAllVal(3)) helperSet.add('pow_f32');
        derComps = Array.from({ length: w }, (_, k) => {
          const va = valComp(a, k), vb = valComp(b, k), vr = valComp(node, k);
          if (ha && !hb && isAllVal(2)) return `((2.0 * ${va}) * ${derComp(a, k)})`;
          if (ha && !hb && isAllVal(3)) return `((3.0 * ${va} * ${va}) * ${derComp(a, k)})`;
          const tA = ha
            ? `select(vec3<f32>(0.0), (${vb} * g4_pow_f32(${va}, ${vb} - 1.0)) * ${derComp(a, k)}, (${vb} != 0.0) && (abs(${va}) > 1e-12 || ${vb} >= 1.0))`
            : '';
          const tB = hb
            ? `select(vec3<f32>(0.0), (${vr} * log(max(abs(${va}), 1e-12))) * ${derComp(b, k)}, ${va} > 1e-12)`
            : '';
          if (tA && tB) return `(${tA} + ${tB})`;
          return tA || tB;
        });
        break;
      }
      case 'sqrt': {
        const a = node.args[0];
        derComps = Array.from({ length: w }, (_, k) =>
          `select(vec3<f32>(0.0), ${derComp(a, k)} * (0.5 / max(${valComp(node, k)}, 1e-8)), ${valComp(a, k)} > 1e-12)`
        );
        break;
      }
      case 'abs': {
        const a = node.args[0];
        derComps = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} * sign(${valComp(a, k)}))`);
        break;
      }
      case 'sin': {
        const a = node.args[0];
        derComps = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} * cos(${valComp(a, k)}))`);
        break;
      }
      case 'cos': {
        const a = node.args[0];
        derComps = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} * (-sin(${valComp(a, k)})))`);
        break;
      }
      case 'tan': {
        const a = node.args[0];
        derComps = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} / max(cos(${valComp(a, k)}) * cos(${valComp(a, k)}), 1e-8))`);
        break;
      }
      case 'exp': {
        const a = node.args[0];
        derComps = Array.from({ length: w }, (_, k) => `(${derComp(a, k)} * ${valComp(node, k)})`);
        break;
      }
      case 'log': {
        const a = node.args[0];
        derComps = Array.from({ length: w }, (_, k) =>
          `select(vec3<f32>(0.0), ${derComp(a, k)} / max(${valComp(a, k)}, 1e-12), ${valComp(a, k)} > 1e-12)`
        );
        break;
      }
      case 'min': {
        const [a, b] = node.args;
        derComps = Array.from({ length: w }, (_, k) => `select(${derComp(b, k)}, ${derComp(a, k)}, ${valComp(a, k)} <= ${valComp(b, k)})`);
        break;
      }
      case 'max': {
        const [a, b] = node.args;
        derComps = Array.from({ length: w }, (_, k) => `select(${derComp(b, k)}, ${derComp(a, k)}, ${valComp(a, k)} >= ${valComp(b, k)})`);
        break;
      }
      case 'clamp': {
        const [x, lo, hi] = node.args;
        derComps = Array.from({ length: w }, (_, k) =>
          `select(select(${derComp(x, k)}, ${derComp(hi, k)}, ${valComp(x, k)} > ${valComp(hi, k)}), ${derComp(lo, k)}, ${valComp(x, k)} < ${valComp(lo, k)})`
        );
        break;
      }
      case 'saturate': {
        const a = node.args[0];
        derComps = Array.from({ length: w }, (_, k) =>
          `select(vec3<f32>(0.0), ${derComp(a, k)}, ${valComp(a, k)} > 0.0 && ${valComp(a, k)} < 1.0)`
        );
        break;
      }
      case 'mix': {
        const [a, b, t] = node.args;
        const ha = dependsOnPos.has(a.key), hb = dependsOnPos.has(b.key), ht = dependsOnPos.has(t.key);
        derComps = Array.from({ length: w }, (_, k) => {
          const va = valComp(a, k), vb = valComp(b, k), vt = valComp(t, k);
          const terms = [];
          if (ha) terms.push(`(${derComp(a, k)} * (1.0 - ${vt}))`);
          if (hb) terms.push(`(${derComp(b, k)} * ${vt})`);
          if (ht) terms.push(`(${derComp(t, k)} * (${vb} - ${va}))`);
          return terms.length === 1 ? terms[0] : `(${terms.join(' + ')})`;
        });
        break;
      }
      case 'smoothstep': {
        helperSet.add('dsmoothstep');
        const [e0, e1, x] = node.args;
        derComps = Array.from({ length: w }, (_, k) =>
          `g4_dsmoothstep(${valComp(e0, k)}, ${derComp(e0, k)}, ${valComp(e1, k)}, ${derComp(e1, k)}, ${valComp(x, k)}, ${derComp(x, k)})`
        );
        break;
      }
      case 'dot': {
        const [a, b] = node.args;
        const aw = TYPE_WIDTH[a.type];
        const ha = dependsOnPos.has(a.key), hb = dependsOnPos.has(b.key);
        const termA = ha
          ? (aw === 1 ? `(${derComp(a, 0)} * ${vName.get(b.key)})` : derDotVec(Array.from({ length: aw }, (_, k) => derComp(a, k)), vName.get(b.key)))
          : '';
        const termB = hb
          ? (aw === 1 ? `(${derComp(b, 0)} * ${vName.get(a.key)})` : derDotVec(Array.from({ length: aw }, (_, k) => derComp(b, k)), vName.get(a.key)))
          : '';
        derComps = [ha && hb ? `(${termA} + ${termB})` : (termA || termB)];
        break;
      }
      case 'length': {
        const a = node.args[0];
        const aw = TYPE_WIDTH[a.type];
        if (aw === 1) derComps = [`(${derComp(a, 0)} * sign(${vName.get(a.key)}))`];
        else derComps = [`select(vec3<f32>(0.0), ${derDotVec(Array.from({ length: aw }, (_, k) => derComp(a, k)), vName.get(a.key))} / max(${vn}, 1e-8), ${vn} > 1e-8)`];
        break;
      }
      case 'distance': {
        const [a, b] = node.args;
        const aw = TYPE_WIDTH[a.type];
        const ha = dependsOnPos.has(a.key), hb = dependsOnPos.has(b.key);
        lines.push(`  let adf_${i}: ${WGSL_TYPE[a.type]} = ${vName.get(a.key)} - ${vName.get(b.key)};`);
        const ddf = Array.from({ length: aw }, (_, k) => {
          if (ha && hb) return `(${derComp(a, k)} - ${derComp(b, k)})`;
          if (ha) return derComp(a, k);
          return `(-${derComp(b, k)})`;
        });
        if (aw === 1) derComps = [`(${ddf[0]} * sign(adf_${i}))`];
        else derComps = [`select(vec3<f32>(0.0), ${derDotVec(ddf, `adf_${i}`)} / max(${vn}, 1e-8), ${vn} > 1e-8)`];
        break;
      }
      case 'repeat': {
        const [a, c] = node.args;
        const hc = dependsOnPos.has(c.key);
        if (!hc) {
          derComps = Array.from({ length: w }, (_, k) => derComp(a, k));
        } else {
          const va = vName.get(a.key), vc = vName.get(c.key);
          lines.push(`  let asc_${i}: vec3<f32> = select(vec3<f32>(1.0), ${vc}, abs(${vc}) > vec3<f32>(1e-8));`);
          lines.push(`  let aqf_${i}: vec3<f32> = floor((${va} + asc_${i} * 0.5) / asc_${i});`);
          derComps = [0, 1, 2].map((k) =>
            `select(${derComp(a, k)}, ${derComp(a, k)} - aqf_${i}.${COMP[k]} * ${derComp(c, k)}, abs(${vc}.${COMP[k]}) > 1e-8)`
          );
        }
        break;
      }
      default:
        return null;
    }
    if (w === 1) {
      lines.push(`  let ${dn}: vec3<f32> = ${derComps[0]};`);
    } else {
      for (let k = 0; k < w; k++) {
        lines.push(`  let ${dn}_${k}: vec3<f32> = ${derComps[k]};`);
      }
    }
  }

  lines.push(`  return ${derComp(heightExpr, 0)};`);
  return `fn ${fnName}_height_grad(${params.join(', ')}) -> vec3<f32> {\n${lines.join('\n')}\n}`;
}

export function emitWGSL(exprOrMaterial, opts = {}) {
  const graph = opts._graph ?? analyzeFieldGraph(exprOrMaterial, opts);
  const includeStructs = opts.includeStructs !== false;
  const debugComments = opts.release ? false : (opts.debugComments !== false);
  const fnName = opts.fnName ?? (graph.isMaterial ? 'g4_eval_material' : 'g4_eval_field');
  const bandLimit = Boolean(opts.bandLimit);
  const bumpScale = opts.bumpScale !== undefined ? Math.max(0, Number(opts.bumpScale) || 0) : 0.35;
  const blPlan = bandLimit ? planBandLimit(graph, { bumpScale }) : null;
  const useBl = Boolean(blPlan?.hasAny);
  const wantPom = Boolean(opts.relief === 'pom' && graph.isMaterial && graph.channels.height && graph.channels.height.op !== 'const');
  const heightRange = wantPom ? deriveHeightRange(graph.channels.height) : null;
  const hasPom = Boolean(wantPom && heightRange && heightRange[1] > heightRange[0] + 1e-6);

  // posOnly mode is valid only when single-expr and only `pos` input (or none) is used
  const canPosOnly = !graph.isMaterial && !useBl &&
    Array.from(graph.usedInputs).every((inp) => inp === 'pos');
  const inputMode = (opts.inputMode === 'posOnly' && canPosOnly) ? 'posOnly' : 'struct';

  const params = [];
  params.push(inputMode === 'posOnly' ? 'p: vec3<f32>' : 'inp: G4FieldInput');
  if (graph.usedUniforms.size > 0) params.push('u: G4FieldUniforms');

  // Build helper set (including any AD / band-limit helpers)
  const helperSet = new Set(graph.usedHelpers);
  if (useBl) {
    const keepUnfiltered = new Set();
    for (const node of graph.topoNodes) {
      if (blPlan.blNodeKeys.has(node.key)) {
        addBandLimitHelpers(helperSet, node, { isAd: false, hasLostVar: blPlan.heightVarKeys.has(node.key) });
      } else if (BL_OPS.has(node.op)) {
        if (node.op === 'checker') keepUnfiltered.add('checker');
        else if (node.op === 'fbm' || node.op === 'fbm2D' || node.op === 'ridged' || node.op === 'ridged2D') {
          keepUnfiltered.add(`${node.op === 'fbm2D' ? 'fbm2d' : node.op === 'ridged2D' ? 'ridged2d' : node.op}_${node.value.octaves}`);
        }
      }
      if (blPlan.hasFwKeys.has(node.key) && BL_OPS.has(node.op)) helperSet.add('bl_fade');
    }
    for (const h of [...helperSet]) {
      if ((h === 'checker' || /^(fbm2d|ridged2d|fbm|ridged)_\d+$/.test(h)) && !keepUnfiltered.has(h)) helperSet.delete(h);
    }
  }
  let heightGradCode = null;
  if (graph.isMaterial && opts.analyticalHeightGrad !== false) {
    heightGradCode = buildHeightGradWgsl(graph.channels.height, fnName, params, helperSet, graph.constExprKeys, blPlan);
  }
  const hasAnalyticalHeightGrad = heightGradCode !== null;

  const sections = [];

  // 1. Struct declarations
  if (includeStructs) {
    if (inputMode === 'struct') {
      let extraIn = '';
      for (const [k, wt] of [['tangent', 'vec4<f32>'], ['uv1', 'vec2<f32>'], ['localPos', 'vec3<f32>'], ['vertexScalar', 'f32'], ['sceneAO', 'f32'], ['contactProximity', 'f32'], ['rainShelter', 'f32']]) {
        if (graph.usedInputs.has(k)) extraIn += `  ${k}: ${wt},\n`;
      }
      if (useBl) {
        if (blPlan.needDpPos) extraIn += '  dpPos: vec3<f32>,\n';
        if (blPlan.needDpUv) extraIn += '  dpUv: vec2<f32>,\n';
        if (blPlan.needDpLocalPos) extraIn += '  dpLocalPos: vec3<f32>,\n';
      }
      sections.push(extraIn ? FIELD_INPUT_STRUCT_WGSL.replace('};', `${extraIn}};`) : FIELD_INPUT_STRUCT_WGSL);
    }
    if (graph.isMaterial) {
      const matFields = graph.rootEntries
        .map((r) => `  ${r.name}: ${WGSL_TYPE[r.expr.type]},`)
        .join('\n');
      sections.push(`struct G4MaterialOut {\n${matFields}\n};`);
    }
    if (hasPom) {
      sections.push(`const G4_POM_MIN: f32 = ${fmtFloat(heightRange[0])};\nconst G4_POM_MAX: f32 = ${fmtFloat(heightRange[1])};`);
    }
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

  // 2. Tree-shaken helper functions (static + unrolled fractals + AD helpers)
  const { names: emittedHelperNames, blocks: helperBlocks } = collectWgslHelpers(helperSet);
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
  const fwCache = new Map();
  const lvCache = new Map();
  let fwIdx = 0;
  let lvIdx = 0;
  if (useBl && blPlan.hasLostBump) {
    const dpP = blPlan.needDpPos ? 'max(inp.dpPos.x, max(inp.dpPos.y, inp.dpPos.z))' : '0.0';
    const dpU = blPlan.needDpUv ? 'max(inp.dpUv.x, inp.dpUv.y)' : '0.0';
    const dpL = blPlan.needDpLocalPos ? 'max(inp.dpLocalPos.x, max(inp.dpLocalPos.y, inp.dpLocalPos.z))' : '0.0';
    lines.push(`  let _bl_dpP: f32 = ${dpP};`);
    let refExpr = '_bl_dpP';
    if (blPlan.needDpUv || blPlan.needDpLocalPos) {
      const fb = blPlan.needDpUv && blPlan.needDpLocalPos
        ? `select(${dpL}, ${dpU}, ${dpU} > 1e-6)`
        : (blPlan.needDpUv ? dpU : dpL);
      refExpr = `select(${fb}, _bl_dpP, _bl_dpP > 1e-6)`;
    }
    lines.push(`  let _bl_dpRef: f32 = ${refExpr};`);
  }
  const hasFw = (c) => Boolean(useBl && blPlan.hasFwKeys.has(c.key) && fwCache.has(c.key));
  const fwRef = (c) => fwCache.get(c.key);
  const hasLv = (c) => Boolean(useBl && blPlan.heightVarKeys.has(c.key) && lvCache.has(c.key));
  const lvRef = (c) => lvCache.get(c.key);

  for (const node of graph.topoNodes) {
    const isConstExpr = graph.constExprKeys ? graph.constExprKeys.has(node.key) : false;
    let code;
    if (useBl && blPlan.blNodeKeys.has(node.key)) {
      const a0 = node.args[0];
      const fwArg0 = fwRef(a0);
      code = emitBandLimitCall(node, ref(a0), fwArg0, emitScalarFw(fwArg0, a0.type, 'wgsl'), false);
    } else {
      code = emitNodeExprWgsl(node, ref, inputMode, isConstExpr);
    }
    const varName = graph.boundVars.get(node.key);
    if (varName) {
      if (debugComments) {
        const tags = tagComment(graph.keyToTags.get(node.key));
        if (tags) lines.push(tags);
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
    if (useBl && blPlan.hasFwKeys.has(node.key)) {
      const fwCode = emitFwExpr(node, 'wgsl', fwRef, ref, hasFw);
      if (node.op === 'input') {
        fwCache.set(node.key, fwCode);
      } else {
        const fn = `_fw${fwIdx++}`;
        lines.push(`  let ${fn}: ${WGSL_TYPE[node.type]} = ${fwCode};`);
        fwCache.set(node.key, fn);
      }
    }
    if (useBl && blPlan.heightVarKeys.has(node.key)) {
      const lvCode = emitLostVarExpr(node, 'wgsl', lvRef, ref, hasLv, (c) => emitScalarFw(fwRef(c), c.type, 'wgsl'), '_bl_dpRef');
      const ln = `_lv${lvIdx++}`;
      lines.push(`  let ${ln}: f32 = ${lvCode};`);
      lvCache.set(node.key, ln);
    }
  }

  if (graph.isMaterial) {
    lines.push('  var outMat: G4MaterialOut;');
    for (const r of graph.rootEntries) {
      if (r.name === 'roughness' && useBl && blPlan.hasLostBump) {
        lines.push(`  let _bl_r0: f32 = ${ref(r.expr)};`);
        lines.push(`  let _bl_lostR: f32 = min(${lvRef(graph.channels.height)} * ${fmtFloat(bumpScale * bumpScale)}, 0.72);`);
        lines.push('  outMat.roughness = select(_bl_r0, sqrt(clamp(_bl_r0 * _bl_r0 + _bl_lostR, 0.0, 0.9604)), _bl_lostR > 0.0);');
      } else {
        lines.push(`  outMat.${r.name} = ${ref(r.expr)};`);
      }
    }
    lines.push('  return outMat;');
    sections.push(`fn ${fnName}(${params.join(', ')}) -> G4MaterialOut {\n${lines.join('\n')}\n}`);
  } else {
    const rootExpr = graph.rootEntries[0].expr;
    const retType = WGSL_TYPE[rootExpr.type];
    lines.push(`  return ${ref(rootExpr)};`);
    sections.push(`fn ${fnName}(${params.join(', ')}) -> ${retType} {\n${lines.join('\n')}\n}`);
  }

  // 4. Lightweight sliced height-only evaluator for opt-in POM ray-marching (`relief: 'pom'`)
  if (hasPom) {
    const hExpr = graph.channels.height;
    const hDeps = collectExprDeps(hExpr);
    const hCache = new Map();
    const hFwCache = new Map();
    let hFwIdx = 0;
    const hLines = [];
    const hRef = (c) => graph.boundVars.get(c.key) ?? hCache.get(c.key);
    const hHasFw = (c) => Boolean(useBl && blPlan.hasFwKeys.has(c.key) && hFwCache.has(c.key));
    const hFwRef = (c) => hFwCache.get(c.key);
    for (const node of graph.topoNodes) {
      if (!hDeps.has(node.key)) continue;
      const isCE = graph.constExprKeys ? graph.constExprKeys.has(node.key) : false;
      let hCode;
      if (useBl && blPlan.blNodeKeys.has(node.key)) {
        const a0 = node.args[0];
        const fwA0 = hFwRef(a0);
        hCode = emitBandLimitCall(node, hRef(a0), fwA0, emitScalarFw(fwA0, a0.type, 'wgsl'), false);
      } else {
        hCode = emitNodeExprWgsl(node, hRef, inputMode, isCE);
      }
      const vNm = graph.boundVars.get(node.key);
      if (vNm) {
        hLines.push(`  let ${vNm}: ${WGSL_TYPE[node.type]} = ${hCode};`);
        hCache.set(node.key, vNm);
      } else {
        hCache.set(node.key, hCode);
      }
      if (useBl && blPlan.hasFwKeys.has(node.key)) {
        const fwCode = emitFwExpr(node, 'wgsl', hFwRef, hRef, hHasFw);
        if (node.op === 'input') {
          hFwCache.set(node.key, fwCode);
        } else {
          const fn = `_fw${hFwIdx++}`;
          hLines.push(`  let ${fn}: ${WGSL_TYPE[node.type]} = ${fwCode};`);
          hFwCache.set(node.key, fn);
        }
      }
    }
    hLines.push(`  return ${hRef(hExpr)};`);
    sections.push(`fn ${fnName}_height(${params.join(', ')}) -> f32 {\n${hLines.join('\n')}\n}`);
  }

  // 5. Analytical forward-mode AD height gradient function (when height is cleanly pos-differentiable)
  if (heightGradCode) {
    sections.push(heightGradCode);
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
    hasAnalyticalHeightGrad,
    heightGradFn: hasAnalyticalHeightGrad ? `${fnName}_height_grad` : null,
    hasPom,
    heightRange: hasPom ? heightRange : null,
  };
}
