// @gelatin/engine/field/emit-glsl — CSE-deduplicated GLSL 300 es (WebGL 2) compiler
// with tree-shaken helpers matching WGSL and CPU JS math 1:1.

import { analyzeFieldGraph, fmtFloat } from './ast.mjs';

const GLSL_TYPE = Object.freeze({
  f32: 'float',
  vec2: 'vec2',
  vec3: 'vec3',
  vec4: 'vec4',
  bool: 'bool',
});

const GLSL_HELPER_ORDER = [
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

const GLSL_HELPERS = Object.freeze({
  hash_u32: `uint g4_hash_u32(uint n) {
  n = (n ^ 61u) ^ (n >> 16u);
  n = n + (n << 3u);
  n = n ^ (n >> 4u);
  n = n * 0x27d4eb2du;
  n = n ^ (n >> 15u);
  return n;
}`,
  hash_lat: `uint g4_hash_lat(ivec3 ip) {
  return g4_hash_u32(uint(ip.x) ^ g4_hash_u32(uint(ip.y) ^ g4_hash_u32(uint(ip.z))));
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
  fbm: `float g4_fbm(vec3 p, int octaves, float lacunarity, float gain) {
  float sum = 0.0;
  float amp = 0.5;
  float norm = 0.0;
  vec3 q = p;
  for (int i = 0; i < 12; i++) {
    if (i >= octaves) break;
    sum += amp * g4_noise3d(q);
    norm += amp;
    q = q * lacunarity + vec3(17.13, 31.71, 47.29);
    amp *= gain;
  }
  return sum / max(norm, 1e-6);
}`,
  ridged: `float g4_ridged(vec3 p, int octaves, float lacunarity, float gain) {
  float sum = 0.0;
  float amp = 0.5;
  float norm = 0.0;
  vec3 q = p;
  for (int i = 0; i < 12; i++) {
    if (i >= octaves) break;
    float n = 1.0 - abs(g4_noise3d(q) * 2.0 - 1.0);
    sum += amp * n * n;
    norm += amp;
    q = q * lacunarity + vec3(17.13, 31.71, 47.29);
    amp *= gain;
  }
  return sum / max(norm, 1e-6);
}`,
  hash33: `vec3 g4_hash33(ivec3 ip) {
  uint hx = g4_hash_u32(uint(ip.x) ^ g4_hash_u32(uint(ip.y) ^ g4_hash_u32(uint(ip.z))));
  uint hy = g4_hash_u32(hx ^ 0x9e3779b9u);
  uint hz = g4_hash_u32(hy ^ 0x85ebca6bu);
  return vec3(float(hx & 0x00ffffffu), float(hy & 0x00ffffffu), float(hz & 0x00ffffffu)) * (1.0 / 16777216.0);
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
  return sqrt(md);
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
  vec3 q = p + c * 0.5;
  return mod(q, c) - c * 0.5;
}`,
});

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

const MATERIAL_OUT_STRUCT = `struct G4MaterialOut {
  vec3 color;
  float roughness;
  float metallic;
  float height;
  vec3 emissive;
  float clearcoat;
};`;

function emitNodeExpr(node, ref, inputMode) {
  const t = GLSL_TYPE[node.type];
  const a = node.args.map(ref);

  switch (node.op) {
    case 'const':
      if (node.type === 'bool') return node.value ? 'true' : 'false';
      if (node.type === 'f32') return fmtFloat(node.value);
      return `${t}(${node.value.map(fmtFloat).join(', ')})`;
    case 'input':
      if (inputMode === 'posOnly' && node.value === 'pos') return 'p';
      return `inp.${node.value}`;
    case 'uniform':
      return `u.${node.value.name}`;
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
    case 'pow': return `pow(${a[0]}, ${a[1]})`;
    case 'sqrt': return `sqrt(${a[0]})`;
    case 'abs': return `abs(${a[0]})`;
    case 'min': return `min(${a[0]}, ${a[1]})`;
    case 'max': return `max(${a[0]}, ${a[1]})`;
    case 'clamp': return `clamp(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'saturate':
      return node.type === 'f32'
        ? `clamp(${a[0]}, 0.0, 1.0)`
        : `clamp(${a[0]}, ${t}(0.0), ${t}(1.0))`;
    case 'mix': return `mix(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'smoothstep': return `smoothstep(${a[0]}, ${a[1]}, ${a[2]})`;
    case 'step': return `step(${a[0]}, ${a[1]})`;
    case 'fract': return `fract(${a[0]})`;
    case 'floor': return `floor(${a[0]})`;
    case 'ceil': return `ceil(${a[0]})`;
    case 'round': return `round(${a[0]})`;
    case 'sign': return `sign(${a[0]})`;
    case 'sin': return `sin(${a[0]})`;
    case 'cos': return `cos(${a[0]})`;
    case 'tan': return `tan(${a[0]})`;
    case 'asin': return `asin(${a[0]})`;
    case 'acos': return `acos(${a[0]})`;
    case 'atan': return `atan(${a[0]})`;
    case 'atan2': return `atan(${a[0]}, ${a[1]})`;
    case 'exp': return `exp(${a[0]})`;
    case 'log': return `log(${a[0]})`;
    case 'dot': return `dot(${a[0]}, ${a[1]})`;
    case 'cross': return `cross(${a[0]}, ${a[1]})`;
    case 'normalize': return `normalize(${a[0]})`;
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
    case 'noise3D': return `g4_noise3d(${a[0]})`;
    case 'fbm':
      return `g4_fbm(${a[0]}, ${node.value.octaves}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
    case 'ridged':
      return `g4_ridged(${a[0]}, ${node.value.octaves}, ${fmtFloat(node.value.lacunarity)}, ${fmtFloat(node.value.gain)})`;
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
      throw new Error(`Unsupported GLSL AST op: '${node.op}'`);
  }
}

export function emitGLSL(exprOrMaterial, opts = {}) {
  const graph = opts._graph ?? analyzeFieldGraph(exprOrMaterial, opts);
  const includeStructs = opts.includeStructs !== false;
  const includeHeader = Boolean(opts.includeHeader || opts.standalone);
  const debugComments = opts.release ? false : (opts.debugComments !== false);
  const fnName = opts.fnName ?? (graph.isMaterial ? 'g4_eval_material' : 'g4_eval_field');

  const canPosOnly = !graph.isMaterial &&
    Array.from(graph.usedInputs).every((inp) => inp === 'pos');
  const inputMode = (opts.inputMode === 'posOnly' && canPosOnly) ? 'posOnly' : 'struct';

  const sections = [];

  if (includeHeader) {
    sections.push('#version 300 es\nprecision highp float;\nprecision highp int;');
  }

  if (includeStructs) {
    if (inputMode === 'struct') sections.push(FIELD_INPUT_STRUCT);
    if (graph.isMaterial) sections.push(MATERIAL_OUT_STRUCT);
    if (graph.usedUniforms.size > 0) {
      const fields = Array.from(graph.usedUniforms.values())
        .map((u) => `  ${GLSL_TYPE[u.type]} ${u.name};`)
        .join('\n');
      sections.push(`struct G4FieldUniforms {\n${fields}\n};`);
    }
  }

  // Tree-shaken GLSL helpers
  const emittedHelperNames = [];
  const helperBlocks = [];
  for (const hKey of GLSL_HELPER_ORDER) {
    if (graph.usedHelpers.has(hKey)) {
      emittedHelperNames.push(hKey);
      helperBlocks.push(GLSL_HELPERS[hKey]);
    }
  }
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
  for (const node of graph.topoNodes) {
    const code = emitNodeExpr(node, ref, inputMode);
    const varName = graph.boundVars.get(node.key);
    if (varName) {
      if (debugComments) {
        const tags = graph.keyToTags.get(node.key);
        if (tags && tags.length > 0) {
          const desc = tags.map((st) =>
            st.file ? `${st.semanticId} (${st.file}${st.line != null ? ':' + st.line : ''})` : st.semanticId
          ).join(', ');
          lines.push(`  // @tag ${desc}`);
        }
      }
      lines.push(`  ${GLSL_TYPE[node.type]} ${varName} = ${code};`);
      exprCache.set(node.key, varName);
    } else {
      exprCache.set(node.key, code);
    }
  }

  const params = [];
  params.push(inputMode === 'posOnly' ? 'vec3 p' : 'G4FieldInput inp');
  if (graph.usedUniforms.size > 0) params.push('G4FieldUniforms u');

  if (graph.isMaterial) {
    lines.push('  G4MaterialOut outMat;');
    for (const r of graph.rootEntries) {
      lines.push(`  outMat.${r.name} = ${ref(r.expr)};`);
    }
    lines.push('  return outMat;');
    sections.push(`G4MaterialOut ${fnName}(${params.join(', ')}) {\n${lines.join('\n')}\n}`);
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
