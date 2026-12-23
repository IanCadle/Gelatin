// @gelatin/engine/field/emit-glsl — CSE-deduplicated GLSL 300 es (WebGL 2) compiler
// with tree-shaken helpers (PCG3D/2D, Quilez Voronoi, unrolled fbm/ridged) matching WGSL and CPU JS 1:1.

import { analyzeFieldGraph, fmtFloat, tagComment } from './ast.mjs';
import {
  BL_OPS, BL_HELPER_ORDER, planBandLimit, addBandLimitHelpers, emitBandLimitCall,
  emitFwExpr, emitScalarFw, emitLostVarExpr, buildBandLimitHelper, collectExprDeps, deriveHeightRange,
} from './band-limit.mjs';

const GLSL_TYPE = /* @__PURE__ */ Object.freeze({
  f32: 'float',
  vec2: 'vec2',
  vec3: 'vec3',
  vec4: 'vec4',
  bool: 'bool',
});

const GLSL_HELPER_ORDER = [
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
  'pcg2d',
  'hash_lat2',
  'hash22',
  'hash2',
  'grad2_vec',
  'noise2d',
  'pcg3d',
  'hash_lat',
  'hash33',
  'hash3',
  'grad3',
  'noise3d',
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

const GLSL_HELPERS = /* @__PURE__ */ Object.freeze({
  pow2_f32: `float g4_pow2_f32(float x) { return x * x; }`,
  pow2_vec2: `vec2 g4_pow2_vec2(vec2 x) { return x * x; }`,
  pow2_vec3: `vec3 g4_pow2_vec3(vec3 x) { return x * x; }`,
  pow2_vec4: `vec4 g4_pow2_vec4(vec4 x) { return x * x; }`,
  pow3_f32: `float g4_pow3_f32(float x) { return x * x * x; }`,
  pow3_vec2: `vec2 g4_pow3_vec2(vec2 x) { return x * x * x; }`,
  pow3_vec3: `vec3 g4_pow3_vec3(vec3 x) { return x * x * x; }`,
  pow3_vec4: `vec4 g4_pow3_vec4(vec4 x) { return x * x * x; }`,
  pow_f32: `float g4_pow_f32(float x, float y) {
  if (y == 0.0) return 1.0;
  if (abs(x) < 1e-12) {
    if (y < 0.0) return 1e30;
    return 0.0;
  }
  if (x < 0.0) {
    float r = roundEven(y);
    if (abs(y - r) < 1e-6) {
      float p = pow(-x, r);
      bool odd = abs(r - 2.0 * floor(r * 0.5)) > 0.5;
      return odd ? -p : p;
    }
  }
  return pow(x, y);
}`,
  pow_vec2: `vec2 g4_pow_vec2(vec2 x, vec2 y) {
  return vec2(g4_pow_f32(x.x, y.x), g4_pow_f32(x.y, y.y));
}`,
  pow_vec3: `vec3 g4_pow_vec3(vec3 x, vec3 y) {
  return vec3(g4_pow_f32(x.x, y.x), g4_pow_f32(x.y, y.y), g4_pow_f32(x.z, y.z));
}`,
  pow_vec4: `vec4 g4_pow_vec4(vec4 x, vec4 y) {
  return vec4(g4_pow_f32(x.x, y.x), g4_pow_f32(x.y, y.y), g4_pow_f32(x.z, y.z), g4_pow_f32(x.w, y.w));
}`,
  normalize_vec2: `vec2 g4_normalize_vec2(vec2 v) {
  float l = length(v);
  return l > 1e-8 ? (v / l) : vec2(0.0);
}`,
  normalize_vec3: `vec3 g4_normalize_vec3(vec3 v) {
  float l = length(v);
  return l > 1e-8 ? (v / l) : vec3(0.0);
}`,
  normalize_vec4: `vec4 g4_normalize_vec4(vec4 v) {
  float l = length(v);
  return l > 1e-8 ? (v / l) : vec4(0.0);
}`,
  smoothstep_f32: `float g4_smoothstep_f32(float e0, float e1, float x) {
  float d = e1 - e0;
  if (d == 0.0) return x < e0 ? 0.0 : 1.0;
  float t = clamp((x - e0) / d, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}`,
  smoothstep_vec2: `vec2 g4_smoothstep_vec2(vec2 e0, vec2 e1, vec2 x) {
  return vec2(g4_smoothstep_f32(e0.x, e1.x, x.x), g4_smoothstep_f32(e0.y, e1.y, x.y));
}`,
  smoothstep_vec3: `vec3 g4_smoothstep_vec3(vec3 e0, vec3 e1, vec3 x) {
  return vec3(g4_smoothstep_f32(e0.x, e1.x, x.x), g4_smoothstep_f32(e0.y, e1.y, x.y), g4_smoothstep_f32(e0.z, e1.z, x.z));
}`,
  smoothstep_vec4: `vec4 g4_smoothstep_vec4(vec4 e0, vec4 e1, vec4 x) {
  return vec4(g4_smoothstep_f32(e0.x, e1.x, x.x), g4_smoothstep_f32(e0.y, e1.y, x.y), g4_smoothstep_f32(e0.z, e1.z, x.z), g4_smoothstep_f32(e0.w, e1.w, x.w));
}`,
  atan2_f32: `float g4_atan2_f32(float y, float x) {
  if (x == 0.0 && y == 0.0) return 0.0;
  return atan(y, x);
}`,
  atan2_vec2: `vec2 g4_atan2_vec2(vec2 y, vec2 x) {
  return vec2(g4_atan2_f32(y.x, x.x), g4_atan2_f32(y.y, x.y));
}`,
  atan2_vec3: `vec3 g4_atan2_vec3(vec3 y, vec3 x) {
  return vec3(g4_atan2_f32(y.x, x.x), g4_atan2_f32(y.y, x.y), g4_atan2_f32(y.z, x.z));
}`,
  atan2_vec4: `vec4 g4_atan2_vec4(vec4 y, vec4 x) {
  return vec4(g4_atan2_f32(y.x, x.x), g4_atan2_f32(y.y, x.y), g4_atan2_f32(y.z, x.z), g4_atan2_f32(y.w, x.w));
}`,
  pcg2d: `uvec2 g4_pcg2d(uvec2 v) {
  v = v * 1664525u + uvec2(1013904223u);
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v ^= (v >> uvec2(16u));
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v ^= (v >> uvec2(16u));
  return v;
}`,
  hash_lat2: `uint g4_hash_lat2(ivec2 ip) {
  return g4_pcg2d(uvec2(ip)).x;
}`,
  hash22: `vec2 g4_hash22(ivec2 ip) {
  uvec2 v = g4_pcg2d(uvec2(ip));
  return vec2(v >> uvec2(8u)) * (1.0 / 16777216.0);
}`,
  hash2: `float g4_hash2(ivec2 ip) {
  uvec2 v = g4_pcg2d(uvec2(ip));
  return float((v.x ^ v.y) >> 8u) * (1.0 / 16777216.0);
}`,
  grad2_vec: `vec2 g4_grad2_vec(uint h) {
  uint g = h & 7u;
  float a = ((g & 1u) == 0u) ? 1.0 : -1.0;
  float b = ((g & 2u) == 0u) ? 0.5 : -0.5;
  return (g < 4u) ? vec2(a, b) : vec2(b, a);
}`,
  noise2d: `float g4_noise2d(vec2 p) {
  vec2 fl = floor(p);
  ivec2 ip = ivec2(fl);
  vec2 f = p - fl;
  vec2 u = f * f * f * (f * (f * 6.0 - vec2(15.0)) + vec2(10.0));
  float n00 = dot(g4_grad2_vec(g4_hash_lat2(ip + ivec2(0, 0))), f - vec2(0.0, 0.0));
  float n10 = dot(g4_grad2_vec(g4_hash_lat2(ip + ivec2(1, 0))), f - vec2(1.0, 0.0));
  float n01 = dot(g4_grad2_vec(g4_hash_lat2(ip + ivec2(0, 1))), f - vec2(0.0, 1.0));
  float n11 = dot(g4_grad2_vec(g4_hash_lat2(ip + ivec2(1, 1))), f - vec2(1.0, 1.0));
  float nx0 = mix(n00, n10, u.x);
  float nx1 = mix(n01, n11, u.x);
  return clamp(mix(nx0, nx1, u.y) * 0.5 + 0.5, 0.0, 1.0);
}`,
  pcg3d: `uvec3 g4_pcg3d(uvec3 v) {
  v = v * 1664525u + uvec3(1013904223u);
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v ^= (v >> uvec3(16u));
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  return v;
}`,
  hash_lat: `uint g4_hash_lat(ivec3 ip) {
  return g4_pcg3d(uvec3(ip)).x;
}`,
  hash33: `vec3 g4_hash33(ivec3 ip) {
  uvec3 v = g4_pcg3d(uvec3(ip));
  return vec3(v >> uvec3(8u)) * (1.0 / 16777216.0);
}`,
  hash3: `float g4_hash3(ivec3 ip) {
  uvec3 v = g4_pcg3d(uvec3(ip));
  return float((v.x ^ v.y ^ v.z) >> 8u) * (1.0 / 16777216.0);
}`,
  grad3: `float g4_grad3(uint h, vec3 p) {
  uint g = h & 15u;
  float u = (g < 8u) ? p.x : p.y;
  float v = (g < 4u) ? p.y : ((g == 12u || g == 14u) ? p.x : p.z);
  float a = ((g & 1u) == 0u) ? u : -u;
  float b = ((g & 2u) == 0u) ? v : -v;
  return a + b;
}`,
  noise3d: `float g4_noise3d(vec3 p) {
  vec3 fl = floor(p);
  ivec3 ip = ivec3(fl);
  vec3 f = p - fl;
  vec3 u = f * f * f * (f * (f * 6.0 - vec3(15.0)) + vec3(10.0));
  float n000 = g4_grad3(g4_hash_lat(ip + ivec3(0, 0, 0)), f - vec3(0.0, 0.0, 0.0));
  float n100 = g4_grad3(g4_hash_lat(ip + ivec3(1, 0, 0)), f - vec3(1.0, 0.0, 0.0));
  float n010 = g4_grad3(g4_hash_lat(ip + ivec3(0, 1, 0)), f - vec3(0.0, 1.0, 0.0));
  float n110 = g4_grad3(g4_hash_lat(ip + ivec3(1, 1, 0)), f - vec3(1.0, 1.0, 0.0));
  float n001 = g4_grad3(g4_hash_lat(ip + ivec3(0, 0, 1)), f - vec3(0.0, 0.0, 1.0));
  float n101 = g4_grad3(g4_hash_lat(ip + ivec3(1, 0, 1)), f - vec3(1.0, 0.0, 1.0));
  float n011 = g4_grad3(g4_hash_lat(ip + ivec3(0, 1, 1)), f - vec3(0.0, 1.0, 1.0));
  float n111 = g4_grad3(g4_hash_lat(ip + ivec3(1, 1, 1)), f - vec3(1.0, 1.0, 1.0));
  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  float nxy0 = mix(nx00, nx10, u.y);
  float nxy1 = mix(nx01, nx11, u.y);
  return clamp(mix(nxy0, nxy1, u.z) * 0.5 + 0.5, 0.0, 1.0);
}`,
  voronoi2d: `float g4_voronoi2(vec2 p) {
  vec2 fl = floor(p);
  ivec2 ip = ivec2(fl);
  vec2 fp = p - fl;
  float md = 8.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      ivec2 g = ivec2(x, y);
      vec2 o = g4_hash22(ip + g);
      vec2 r = vec2(g) + o - fp;
      float d = dot(r, r);
      md = min(md, d);
    }
  }
  return min(sqrt(md), 1.0);
}`,
  voronoi2_ext: `vec3 g4_voronoi2_ext(vec2 p) {
  vec2 fl = floor(p);
  ivec2 ip = ivec2(fl);
  vec2 fp = p - fl;
  float md = 8.0;
  vec2 mr = vec2(0.0);
  ivec2 mg = ivec2(0);
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      ivec2 g = ivec2(x, y);
      vec2 o = g4_hash22(ip + g);
      vec2 r = vec2(g) + o - fp;
      float d = dot(r, r);
      if (d < md) {
        md = d;
        mr = r;
        mg = g;
      }
    }
  }
  float md2 = 8.0;
  for (int y = -2; y <= 2; y++) {
    for (int x = -2; x <= 2; x++) {
      if (x == 0 && y == 0) continue;
      ivec2 g = mg + ivec2(x, y);
      vec2 o = g4_hash22(ip + g);
      vec2 r = vec2(g) + o - fp;
      vec2 df = r - mr;
      float dl = dot(df, df);
      if (dl > 1e-6) {
        md2 = min(md2, dot(0.5 * (mr + r), df / sqrt(dl)));
      }
    }
  }
  float cid = g4_hash2(ip + mg);
  return vec3(min(sqrt(md), 1.0), max(md2, 0.0), cid);
}`,
  voronoi: `float g4_voronoi(vec3 p) {
  vec3 fl = floor(p);
  ivec3 ip = ivec3(fl);
  vec3 fp = p - fl;
  float md = 8.0;
  for (int z = -1; z <= 1; z++) {
    for (int y = -1; y <= 1; y++) {
      for (int x = -1; x <= 1; x++) {
        ivec3 g = ivec3(x, y, z);
        vec3 o = g4_hash33(ip + g);
        vec3 r = vec3(g) + o - fp;
        float d = dot(r, r);
        md = min(md, d);
      }
    }
  }
  return min(sqrt(md), 1.0);
}`,
  voronoi3_ext: `vec3 g4_voronoi3_ext(vec3 p) {
  vec3 fl = floor(p);
  ivec3 ip = ivec3(fl);
  vec3 fp = p - fl;
  float md = 8.0;
  vec3 mr = vec3(0.0);
  ivec3 mg = ivec3(0);
  for (int z = -1; z <= 1; z++) {
    for (int y = -1; y <= 1; y++) {
      for (int x = -1; x <= 1; x++) {
        ivec3 g = ivec3(x, y, z);
        vec3 o = g4_hash33(ip + g);
        vec3 r = vec3(g) + o - fp;
        float d = dot(r, r);
        if (d < md) {
          md = d;
          mr = r;
          mg = g;
        }
      }
    }
  }
  float md2 = 8.0;
  for (int z = -1; z <= 1; z++) {
    for (int y = -1; y <= 1; y++) {
      for (int x = -1; x <= 1; x++) {
        if (x == 0 && y == 0 && z == 0) continue;
        ivec3 g = mg + ivec3(x, y, z);
        vec3 o = g4_hash33(ip + g);
        vec3 r = vec3(g) + o - fp;
        vec3 df = r - mr;
        float dl = dot(df, df);
        if (dl > 1e-6) {
          md2 = min(md2, dot(0.5 * (mr + r), df / sqrt(dl)));
        }
      }
    }
  }
  float cid = g4_hash3(ip + mg);
  return vec3(min(sqrt(md), 1.0), max(md2, 0.0), cid);
}`,
  checker: `float g4_checker(vec3 p) {
  return fract((floor(p.x) + floor(p.y) + floor(p.z)) * 0.5) * 2.0;
}`,
  sdf_sphere: `float g4_sdf_sphere(vec3 p, float r) {
  return length(p) - r;
}`,
  sdf_box: `float g4_sdf_box(vec3 p, vec3 b) {
  vec3 q = abs(p) - b;
  return length(max(q, vec3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}`,
  sdf_cylinder: `float g4_sdf_cylinder(vec3 p, float r, float h) {
  vec2 d = abs(vec2(length(p.xz), p.y)) - vec2(r, h);
  return min(max(d.x, d.y), 0.0) + length(max(d, vec2(0.0)));
}`,
  sdf_torus: `float g4_sdf_torus(vec3 p, vec2 t) {
  vec2 q = vec2(length(p.xz) - t.x, p.y);
  return length(q) - t.y;
}`,
  sdf_capsule: `float g4_sdf_capsule(vec3 p, vec3 a, vec3 b, float r) {
  vec3 pa = p - a;
  vec3 ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
  return length(pa - ba * h) - r;
}`,
  smooth_union: `float g4_smooth_union(float a, float b, float k) {
  float kk = max(k, 1e-6);
  float h = clamp(0.5 + 0.5 * (b - a) / kk, 0.0, 1.0);
  return mix(b, a, h) - kk * h * (1.0 - h);
}`,
  smooth_subtract: `float g4_smooth_subtract(float a, float b, float k) {
  float kk = max(k, 1e-6);
  float h = clamp(0.5 - 0.5 * (a + b) / kk, 0.0, 1.0);
  return mix(a, -b, h) + kk * h * (1.0 - h);
}`,
  smooth_intersect: `float g4_smooth_intersect(float a, float b, float k) {
  float kk = max(k, 1e-6);
  float h = clamp(0.5 - 0.5 * (b - a) / kk, 0.0, 1.0);
  return mix(b, a, h) + kk * h * (1.0 - h);
}`,
  repeat: `vec3 g4_repeat(vec3 p, vec3 c) {
  bvec3 isOn = greaterThan(abs(c), vec3(1e-8));
  vec3 safeC = mix(vec3(1.0), c, vec3(isOn));
  vec3 q = p + safeC * 0.5;
  vec3 rep = mod(q, safeC) - safeC * 0.5;
  return mix(p, rep, vec3(isOn));
}`,
});

function buildUnrolledFractalGlsl(key) {
  const m = /^(fbm2d|ridged2d|fbm|ridged)_(\d+)$/.exec(key);
  if (!m) return null;
  const kind = m[1];
  const oct = Number(m[2]);
  const is2D = kind.includes('2d');
  const isRidged = kind.startsWith('ridged');
  const pType = is2D ? 'vec2' : 'vec3';
  const shift = is2D ? 'vec2(17.13, 31.71)' : 'vec3(17.13, 31.71, 47.29)';
  const noiseFn = is2D ? 'g4_noise2d' : 'g4_noise3d';

  if (oct === 1) {
    if (!isRidged) return `float g4_${key}(${pType} p, float lac, float gn) {\n  return ${noiseFn}(p);\n}`;
    return `float g4_${key}(${pType} p, float lac, float gn) {\n  float r0 = 1.0 - abs(${noiseFn}(p) * 2.0 - 1.0);\n  return r0 * r0;\n}`;
  }

  const lines = [
    `float g4_${key}(${pType} p, float lac, float gn) {`,
    `  float acc = 0.0;`,
    `  float amp = 0.5;`,
    `  float nrm = 0.0;`,
    `  ${pType} q = p;`,
  ];
  for (let i = 0; i < oct; i++) {
    if (!isRidged) {
      lines.push(`  acc += amp * ${noiseFn}(q);`);
    } else {
      lines.push(`  float r${i} = 1.0 - abs(${noiseFn}(q) * 2.0 - 1.0);`);
      lines.push(`  acc += amp * r${i} * r${i};`);
    }
    lines.push(`  nrm += amp;`);
    if (i < oct - 1) {
      lines.push(`  q = q * lac + ${shift};`);
      lines.push(`  amp *= gn;`);
    }
  }
  lines.push(`  return acc / max(nrm, 1e-6);`);
  lines.push(`}`);
  return lines.join('\n');
}

const FIELD_INPUT_STRUCT = `struct G4FieldInput {
  vec3 pos;
  vec3 normal;
  vec2 uv;
  float time;
  float curvature;
  float cavity;
  float thickness;
  vec3 viewDir;
  vec3 cameraPos;
};`;

export function fmtGlslLiteral(type, val) {
  if (type === 'bool') return val ? 'true' : 'false';
  if (type === 'f32') return fmtFloat(val);
  if (type === 'i32') return String(Math.trunc(val));
  return `${GLSL_TYPE[type]}(${val.map(fmtFloat).join(', ')})`;
}

export function collectGlslHelpers(usedHelpers) {
  const names = [];
  const blocks = [];
  const emitted = new Set();
  for (const hKey of GLSL_HELPER_ORDER) {
    if (usedHelpers.has(hKey)) {
      names.push(hKey);
      blocks.push(GLSL_HELPERS[hKey]);
      emitted.add(hKey);
    }
  }
  for (const hKey of BL_HELPER_ORDER) {
    if (usedHelpers.has(hKey)) {
      const code = buildBandLimitHelper(hKey, 'glsl');
      if (code) {
        names.push(hKey);
        blocks.push(code);
        emitted.add(hKey);
      }
    }
  }
  const dynKeys = [];
  for (const hKey of usedHelpers) {
    if (!emitted.has(hKey)) dynKeys.push(hKey);
  }
  dynKeys.sort();
  for (const hKey of dynKeys) {
    const fnCode = buildUnrolledFractalGlsl(hKey) ?? buildBandLimitHelper(hKey, 'glsl');
    if (fnCode) {
      names.push(hKey);
      blocks.push(fnCode);
    }
  }
  return { names, blocks };
}

export function emitNodeExprGlsl(node, ref, inputMode) {
  const t = GLSL_TYPE[node.type];
  const a = node.args.map(ref);

  switch (node.op) {
    case 'const':
      return fmtGlslLiteral(node.type, node.value);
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
    case 'div': return `(${a[0]} / ${a[1]})`;
    case 'neg': return `(-(${a[0]}))`;
    case 'mod': return `mod(${a[0]}, ${a[1]})`;
    case 'pow': {
      const expArg = node.args[1];
      if (expArg && expArg.op === 'const') {
        const isAllVal = (v) => Array.isArray(expArg.value) ? expArg.value.every((x) => x === v) : expArg.value === v;
        if (isAllVal(2)) return `g4_pow2_${node.type}(${a[0]})`;
        if (isAllVal(3)) return `g4_pow3_${node.type}(${a[0]})`;
      }
      return `g4_pow_${node.type}(${a[0]}, ${a[1]})`;
    }
    case 'sqrt': return `sqrt(${a[0]})`;
    case 'abs': return `abs(${a[0]})`;
    case 'min': return `min(${a[0]}, ${a[1]})`;
    case 'max': return `max(${a[0]}, ${a[1]})`;
    case 'clamp': return `min(max(${a[0]}, ${a[1]}), ${a[2]})`;
    case 'saturate':
      return node.type === 'f32'
        ? `clamp(${a[0]}, 0.0, 1.0)`
        : `clamp(${a[0]}, ${t}(0.0), ${t}(1.0))`;
    case 'mix': return `mix(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'smoothstep': return `g4_smoothstep_${node.type}(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'step': return `step(${a[0]}, ${a[1]})`;
    case 'fract': return `fract(${a[0]})`;
    case 'floor': return `floor(${a[0]})`;
    case 'ceil': return `ceil(${a[0]})`;
    case 'round': return `roundEven(${a[0]})`;
    case 'sign': return `sign(${a[0]})`;
    case 'sin': return `sin(${a[0]})`;
    case 'cos': return `cos(${a[0]})`;
    case 'tan': return `tan(${a[0]})`;
    case 'asin': return `asin(${a[0]})`;
    case 'acos': return `acos(${a[0]})`;
    case 'atan': return `atan(${a[0]})`;
    case 'atan2': return `g4_atan2_${node.type}(${a[0]}, ${a[1]})`;
    case 'exp': return `exp(${a[0]})`;
    case 'log': return `log(${a[0]})`;
    case 'fwidth': return `fwidth(${a[0]})`;
    case 'dpdx': return `dFdx(${a[0]})`;
    case 'dpdy': return `dFdy(${a[0]})`;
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
      return `((${condExpr}) ? (${a[1]}) : (${a[2]}))`;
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
      throw new Error(`Unsupported GLSL AST op: '${node.op}'`);
  }
}

export function emitGLSL(exprOrMaterial, opts = {}) {
  const graph = opts._graph ?? analyzeFieldGraph(exprOrMaterial, opts);
  const includeStructs = opts.includeStructs !== false;
  const includeHeader = Boolean(opts.includeHeader || opts.standalone);
  const debugComments = opts.release ? false : (opts.debugComments !== false);
  const fnName = opts.fnName ?? (graph.isMaterial ? 'g4_eval_material' : 'g4_eval_field');
  const bandLimit = Boolean(opts.bandLimit);
  const bumpScale = opts.bumpScale !== undefined ? Math.max(0, Number(opts.bumpScale) || 0) : 0.35;
  const blPlan = bandLimit ? planBandLimit(graph, { bumpScale }) : null;
  const useBl = Boolean(blPlan?.hasAny);
  const wantPom = Boolean(opts.relief === 'pom' && graph.isMaterial && graph.channels.height && graph.channels.height.op !== 'const');
  const heightRange = wantPom ? deriveHeightRange(graph.channels.height) : null;
  const hasPom = Boolean(wantPom && heightRange && heightRange[1] > heightRange[0] + 1e-6);

  const canPosOnly = !graph.isMaterial && !useBl &&
    Array.from(graph.usedInputs).every((inp) => inp === 'pos');
  const inputMode = (opts.inputMode === 'posOnly' && canPosOnly) ? 'posOnly' : 'struct';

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

  const sections = [];

  if (includeHeader) {
    sections.push('#version 300 es\nprecision highp float;\nprecision highp int;');
  }

  if (includeStructs) {
    if (inputMode === 'struct') {
      let extraIn = '';
      for (const [k, gt] of [['tangent', 'vec4'], ['uv1', 'vec2'], ['localPos', 'vec3'], ['vertexScalar', 'float'], ['sceneAO', 'float'], ['contactProximity', 'float'], ['rainShelter', 'float']]) {
        if (graph.usedInputs.has(k)) extraIn += `  ${gt} ${k};\n`;
      }
      if (useBl) {
        if (blPlan.needDpPos) extraIn += '  vec3 dpPos;\n';
        if (blPlan.needDpUv) extraIn += '  vec2 dpUv;\n';
        if (blPlan.needDpLocalPos) extraIn += '  vec3 dpLocalPos;\n';
      }
      sections.push(extraIn ? FIELD_INPUT_STRUCT.replace('};', `${extraIn}};`) : FIELD_INPUT_STRUCT);
    }
    if (graph.isMaterial) {
      const matFields = graph.rootEntries
        .map((r) => `  ${GLSL_TYPE[r.expr.type]} ${r.name};`)
        .join('\n');
      sections.push(`struct G4MaterialOut {\n${matFields}\n};`);
    }
    if (hasPom) {
      sections.push(`const float G4_POM_MIN = ${fmtFloat(heightRange[0])};\nconst float G4_POM_MAX = ${fmtFloat(heightRange[1])};`);
    }
    if (graph.usedUniforms.size > 0) {
      const uList = Array.from(graph.usedUniforms.values());
      const fields = uList
        .map((u) => `  ${GLSL_TYPE[u.type]} u_${u.name};`)
        .join('\n');
      const defaults = uList.map((u) => fmtGlslLiteral(u.type, u.defaultValue)).join(', ');
      sections.push(`struct G4FieldUniforms {\n${fields}\n};\nconst G4FieldUniforms g4uDefaults = G4FieldUniforms(${defaults});`);
      sections.push(`G4FieldUniforms g4_default_uniforms() {\n  return G4FieldUniforms(${defaults});\n}`);
    }
  }

  // Tree-shaken GLSL helpers (static + unrolled fractals + band-limit helpers)
  const { names: emittedHelperNames, blocks: helperBlocks } = collectGlslHelpers(helperSet);
  if (helperBlocks.length > 0) {
    sections.push(helperBlocks.join('\n\n'));
  }

  // CSE-deduplicated function body
  const exprCache = new Map();
  const ref = (child) => {
    const bound = graph.boundVars.get(child.key);
    if (bound) return bound;
    return exprCache.get(child.key);
  };

  const lines = [];
  const fwCache = new Map();
  const lvCache = new Map();
  let fwIdx = 0;
  let lvIdx = 0;
  if (useBl && blPlan.hasLostBump) {
    const dpP = blPlan.needDpPos ? 'max(inp.dpPos.x, max(inp.dpPos.y, inp.dpPos.z))' : '0.0';
    const dpU = blPlan.needDpUv ? 'max(inp.dpUv.x, inp.dpUv.y)' : '0.0';
    const dpL = blPlan.needDpLocalPos ? 'max(inp.dpLocalPos.x, max(inp.dpLocalPos.y, inp.dpLocalPos.z))' : '0.0';
    lines.push(`  float _bl_dpP = ${dpP};`);
    let refExpr = '_bl_dpP';
    if (blPlan.needDpUv || blPlan.needDpLocalPos) {
      const fb = blPlan.needDpUv && blPlan.needDpLocalPos
        ? `((${dpU} > 1e-6) ? (${dpU}) : (${dpL}))`
        : (blPlan.needDpUv ? dpU : dpL);
      refExpr = `((_bl_dpP > 1e-6) ? _bl_dpP : (${fb}))`;
    }
    lines.push(`  float _bl_dpRef = ${refExpr};`);
  }
  const hasFw = (c) => Boolean(useBl && blPlan.hasFwKeys.has(c.key) && fwCache.has(c.key));
  const fwRef = (c) => fwCache.get(c.key);
  const hasLv = (c) => Boolean(useBl && blPlan.heightVarKeys.has(c.key) && lvCache.has(c.key));
  const lvRef = (c) => lvCache.get(c.key);

  for (const node of graph.topoNodes) {
    let code;
    if (useBl && blPlan.blNodeKeys.has(node.key)) {
      const a0 = node.args[0];
      const fwArg0 = fwRef(a0);
      code = emitBandLimitCall(node, ref(a0), fwArg0, emitScalarFw(fwArg0, a0.type, 'glsl'), false);
    } else {
      code = emitNodeExprGlsl(node, ref, inputMode);
    }
    const varName = graph.boundVars.get(node.key);
    if (varName) {
      if (debugComments) {
        const tags = tagComment(graph.keyToTags.get(node.key));
        if (tags) lines.push(tags);
      }
      lines.push(`  ${GLSL_TYPE[node.type]} ${varName} = ${code};`);
      exprCache.set(node.key, varName);
    } else {
      exprCache.set(node.key, code);
    }
    if (useBl && blPlan.hasFwKeys.has(node.key)) {
      const fwCode = emitFwExpr(node, 'glsl', fwRef, ref, hasFw);
      if (node.op === 'input') {
        fwCache.set(node.key, fwCode);
      } else {
        const fn = `_fw${fwIdx++}`;
        lines.push(`  ${GLSL_TYPE[node.type]} ${fn} = ${fwCode};`);
        fwCache.set(node.key, fn);
      }
    }
    if (useBl && blPlan.heightVarKeys.has(node.key)) {
      const lvCode = emitLostVarExpr(node, 'glsl', lvRef, ref, hasLv, (c) => emitScalarFw(fwRef(c), c.type, 'glsl'), '_bl_dpRef');
      const ln = `_lv${lvIdx++}`;
      lines.push(`  float ${ln} = ${lvCode};`);
      lvCache.set(node.key, ln);
    }
  }

  const params = [];
  params.push(inputMode === 'posOnly' ? 'vec3 p' : 'G4FieldInput inp');
  if (graph.usedUniforms.size > 0) params.push('G4FieldUniforms u');

  if (graph.isMaterial) {
    lines.push('  G4MaterialOut outMat;');
    for (const r of graph.rootEntries) {
      if (r.name === 'roughness' && useBl && blPlan.hasLostBump) {
        lines.push(`  float _bl_r0 = ${ref(r.expr)};`);
        lines.push(`  float _bl_lostR = min(${lvRef(graph.channels.height)} * ${fmtFloat(bumpScale * bumpScale)}, 0.72);`);
        lines.push('  outMat.roughness = (_bl_lostR > 0.0) ? sqrt(clamp(_bl_r0 * _bl_r0 + _bl_lostR, 0.0, 0.9604)) : _bl_r0;');
      } else {
        lines.push(`  outMat.${r.name} = ${ref(r.expr)};`);
      }
    }
    lines.push('  return outMat;');
    sections.push(`G4MaterialOut ${fnName}(${params.join(', ')}) {\n${lines.join('\n')}\n}`);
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
        let hCode;
        if (useBl && blPlan.blNodeKeys.has(node.key)) {
          const a0 = node.args[0];
          const fwA0 = hFwRef(a0);
          hCode = emitBandLimitCall(node, hRef(a0), fwA0, emitScalarFw(fwA0, a0.type, 'glsl'), false);
        } else {
          hCode = emitNodeExprGlsl(node, hRef, inputMode);
        }
        const vNm = graph.boundVars.get(node.key);
        if (vNm) {
          hLines.push(`  ${GLSL_TYPE[node.type]} ${vNm} = ${hCode};`);
          hCache.set(node.key, vNm);
        } else {
          hCache.set(node.key, hCode);
        }
        if (useBl && blPlan.hasFwKeys.has(node.key)) {
          const fwCode = emitFwExpr(node, 'glsl', hFwRef, hRef, hHasFw);
          if (node.op === 'input') {
            hFwCache.set(node.key, fwCode);
          } else {
            const fn = `_fw${hFwIdx++}`;
            hLines.push(`  ${GLSL_TYPE[node.type]} ${fn} = ${fwCode};`);
            hFwCache.set(node.key, fn);
          }
        }
      }
      hLines.push(`  return ${hRef(hExpr)};`);
      sections.push(`float ${fnName}_height(${params.join(', ')}) {\n${hLines.join('\n')}\n}`);
    }
  } else {
    const rootExpr = graph.rootEntries[0].expr;
    const retType = GLSL_TYPE[rootExpr.type];
    lines.push(`  return ${ref(rootExpr)};`);
    sections.push(`${retType} ${fnName}(${params.join(', ')}) {\n${lines.join('\n')}\n}`);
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
