// Gelatin v1.7.0 — Wave B Lane B3 permanent regression tests (Field DSL & AST Compiler):
// - GE-111, GE-112, GE-136: Optional `thickness`, `clearcoatIor`, `clearcoatNormal` channels
//                           + `hasThickness`, `hasClearcoatIor`, `hasClearcoatNormal` booleans.
// - GE-114: Explicit `level` & `grad` on `sampleTexture(uv, opts)` (WGSL/GLSL/CPU + uniformity-free).
// - GE-145: `c.loadTexture(coord, { texture, layer?, level? })` (exact integer texel fetch, 0 extra samplers).
// - GE-138: Screen-space derivative ops `fwidth`, `dpdx`, `dpdy` (f32/vec2/vec3/vec4, vertex=0, non-uniform hoisting/guard).
// - GE-137: `normalSpace?: 'tangent' | 'world'` on `defineMaterial` (world-space zero-normal fallback -> `inp.normal`).
// - GE-115: CSE deduplication of shared `sampleTexture` / `loadTexture` across channels & statements.
// - GE-116: Define-time CPU texture probe from `opts.textures[name].source` pixel data.
// - Live Rust Naga 31.0.1 WGSL validation + live `glslangValidator` GLSL ES 300 validation!

import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, writeFileSync, unlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  defineMaterial,
  compileField,
  compileVertexField,
  analyzeFieldGraph,
  evalGraphCpu,
  buildDisplacedVertexWgsl,
  OPTIONAL_MATERIAL_CHANNELS,
  MATERIAL_CHANNEL_TYPES,
  field,
} from '../src/field/index.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));

function wrapGlslFrag(mat, extraDecls = '') {
  const glsl = mat.fieldGraph.glsl;
  const inBody = /\bstruct\s+G4FieldInput\s*\{([^}]*)\}/.exec(glsl)?.[1] ?? '';
  const hasU = /\bstruct\s+G4FieldUniforms\b/.test(glsl);
  const hasVCol = /\bvec4\s+vCol\s*;/.test(inBody);
  const hasTan = /\bvec4\s+tangent\s*;/.test(inBody);
  const hasUv1 = /\bvec2\s+uv1\s*;/.test(inBody);
  const hasLocal = /\bvec3\s+localPos\s*;/.test(inBody);
  const hasVS = /\bfloat\s+vertexScalar\s*;/.test(inBody);
  const texUniforms = [];
  if (mat.fieldGraph.textures) {
    for (const [nm, spec] of Object.entries(mat.fieldGraph.textures)) {
      const st = spec.dimension === '2d-array' ? 'sampler2DArray'
        : spec.dimension === '3d' ? 'sampler3D'
          : spec.dimension === 'cube' ? 'samplerCube' : 'sampler2D';
      texUniforms.push(`uniform ${st} ${nm};`);
    }
  }
  const initExtra = [
    hasVCol ? 'i.vCol = vec4(1.0);' : '',
    hasTan ? 'i.tangent = vec4(1.0, 0.0, 0.0, 1.0);' : '',
    hasUv1 ? 'i.uv1 = vec2(0.5);' : '',
    hasLocal ? 'i.localPos = vec3(0.0);' : '',
    hasVS ? 'i.vertexScalar = 0.0;' : '',
  ].filter(Boolean).join(' ');
  return `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;
precision highp sampler3D;
${texUniforms.join('\n')}
${extraDecls}
${glsl}
out vec4 fragOut;
void main() {
  G4FieldInput i;
  i.pos = vec3(0.0); i.normal = vec3(0.0, 1.0, 0.0); i.uv = vec2(0.5);
  i.time = 0.0; i.curvature = 0.0; i.cavity = 1.0; i.thickness = 1.0;
  i.viewDir = vec3(0.0, 0.0, 1.0); i.cameraPos = vec3(0.0, 0.0, 2.0);
  ${initExtra}
  G4MaterialOut m = g4_eval_material(i${hasU ? ', g4_default_uniforms()' : ''});
  fragOut = vec4(m.color, 1.0);
}
`;
}

function validateGlsl(name, src) {
  const f = join(tmpdir(), `g4_waveb_${name}_${process.pid}.frag`);
  writeFileSync(f, src);
  try {
    execFileSync('glslangValidator', ['-S', 'frag', f], { encoding: 'utf8', stdio: 'pipe' });
  } catch (err) {
    if (err?.code === 'ENOENT') return; // optional external Vulkan SDK binary on CI runners
    throw new Error(`glslangValidator failed for ${name}:\n${err.stdout || ''}\n${err.stderr || ''}`);
  } finally {
    try { unlinkSync(f); } catch { /* ignore */ }
  }
}

// =========================================================================
// 1. GE-111, GE-112, GE-136: thickness, clearcoatIor, clearcoatNormal
// =========================================================================

test('GE-111 / GE-112 / GE-136: thickness, clearcoatIor, and clearcoatNormal work across pure DAG & control-flow WGSL/GLSL/CPU', () => {
  assert.equal(OPTIONAL_MATERIAL_CHANNELS.thickness.type, 'f32');
  assert.equal(OPTIONAL_MATERIAL_CHANNELS.clearcoatIor.type, 'f32');
  assert.equal(OPTIONAL_MATERIAL_CHANNELS.clearcoatNormal.type, 'vec3');
  assert.equal(MATERIAL_CHANNEL_TYPES.thickness, 'f32');
  assert.equal(MATERIAL_CHANNEL_TYPES.clearcoatIor, 'f32');
  assert.equal(MATERIAL_CHANNEL_TYPES.clearcoatNormal, 'vec3');

  // Pure DAG material
  const dagMat = defineMaterial(({ uv, vec3, float }) => ({
    color: [0.8, 0.6, 0.5],
    clearcoat: 1.0,
    thickness: uv.x.mul(0.8).add(0.05),
    clearcoatIor: float(1.333).add(uv.y.mul(0.2)),
    clearcoatNormal: vec3(uv.x.sub(0.5).mul(0.2), 0.0, 1.0),
  }), { id: 'waveb_dag_ch' });

  assert.equal(dagMat.fieldGraph.hasThickness, true);
  assert.equal(dagMat.fieldGraph.hasClearcoatIor, true);
  assert.equal(dagMat.fieldGraph.hasClearcoatNormal, true);
  assert.ok(dagMat.fieldGraph.extendedChannels.includes('thickness'));
  assert.ok(dagMat.fieldGraph.extendedChannels.includes('clearcoatIor'));
  assert.ok(dagMat.fieldGraph.extendedChannels.includes('clearcoatNormal'));
  assert.match(dagMat.fieldGraph.wgsl, /\bthickness:\s*f32,/);
  assert.match(dagMat.fieldGraph.wgsl, /\bclearcoatIor:\s*f32,/);
  assert.match(dagMat.fieldGraph.wgsl, /\bclearcoatNormal:\s*vec3<f32>,/);
  assert.match(dagMat.fieldGraph.glsl, /\bfloat\s+thickness;/);
  assert.match(dagMat.fieldGraph.glsl, /\bfloat\s+clearcoatIor;/);
  assert.match(dagMat.fieldGraph.glsl, /\bvec3\s+clearcoatNormal;/);

  // MaterialDesc sampled clearcoatIor must NOT be clamped to [0, 1]!
  assert.ok(Math.abs(dagMat.clearcoatIor - 1.433) < 1e-5, `expected clearcoatIor ~1.433, got ${dagMat.clearcoatIor}`);
  assert.ok(Math.abs(dagMat.thickness - 0.45) < 1e-5);

  // CPU JIT & CSP AST interpreter parity
  const cpuS = dagMat.fieldGraph.cpu({ uv: [0.25, 0.5] });
  const interpS = evalGraphCpu(analyzeFieldGraph(dagMat.fieldGraph.ast), { uv: [0.25, 0.5] });
  assert.ok(Math.abs(cpuS.thickness - 0.25) < 1e-6);
  assert.ok(Math.abs(cpuS.clearcoatIor - 1.433) < 1e-6);
  assert.ok(Math.abs(cpuS.clearcoatNormal[0] - (-0.05)) < 1e-6);
  assert.ok(Math.abs(interpS.thickness - cpuS.thickness) < 1e-6);
  assert.ok(Math.abs(interpS.clearcoatIor - cpuS.clearcoatIor) < 1e-6);

  // Zero clearcoatNormal guarded in tangent space -> (0, 0, 1)
  const zeroCcN = defineMaterial(({ vec3 }) => ({
    color: [0.5, 0.5, 0.5],
    clearcoat: 1.0,
    clearcoatNormal: vec3(0, 0, 0),
  }), { id: 'waveb_zero_ccn' });
  assert.deepEqual(zeroCcN.fieldGraph.cpu({}).clearcoatNormal, [0, 0, 1]);

  // Omitted channels -> flags are false
  const plain = defineMaterial(({ pos }) => ({ color: [pos.x.saturate(), 0.5, 0.5] }), { id: 'waveb_plain' });
  assert.equal(plain.fieldGraph.hasThickness, false);
  assert.equal(plain.fieldGraph.hasClearcoatIor, false);
  assert.equal(plain.fieldGraph.hasClearcoatNormal, false);

  // Control-flow / texture-sampling path
  const cfMat = defineMaterial((c) => {
    const t = c.sampleTexture(c.uv, { texture: 'skinMap' });
    return {
      color: [0.8, 0.6, 0.5],
      clearcoat: 1.0,
      thickness: t.r,
      clearcoatIor: c.float(1.333),
      clearcoatNormal: c.vec3(0, 0, 0), // zero -> guarded to (0, 0, 1)
    };
  }, { id: 'waveb_cf_ch', textures: { skinMap: { dimension: '2d' } } });

  assert.equal(cfMat.fieldGraph.hasThickness, true);
  assert.equal(cfMat.fieldGraph.hasClearcoatIor, true);
  assert.equal(cfMat.fieldGraph.hasClearcoatNormal, true);
  assert.match(cfMat.fieldGraph.wgsl, /\bthickness:\s*f32,/);
  assert.match(cfMat.fieldGraph.wgsl, /\bclearcoatIor:\s*f32,/);
  assert.match(cfMat.fieldGraph.wgsl, /\bclearcoatNormal:\s*vec3<f32>,/);
  const cfSample = cfMat.fieldGraph.cpu({ sampleTexture: () => [0.12, 0, 0, 1] });
  assert.ok(Math.abs(cfSample.thickness - 0.12) < 1e-6);
  assert.ok(Math.abs(cfSample.clearcoatIor - 1.333) < 1e-6);
  assert.deepEqual(cfSample.clearcoatNormal, [0, 0, 1]);
});

// =========================================================================
// 2. GE-114: Explicit `level` & `grad` on `sampleTexture(uv, opts)`
// =========================================================================

test('GE-114: sampleTexture supports explicit level and grad across 2D, 2D-array, 3D, cube, non-uniform If/Loop, and CPU lod', () => {
  const mat = defineMaterial((c) => {
    const out = c.Var(c.vec3(0, 0, 0));
    c.If(c.pos.x.gt(0), () => {
      const sLvl = c.sampleTexture(c.uv, { texture: 'tex2d', level: 2.5 });
      const sGrad = c.sampleTexture(c.uv, { texture: 'texArr', layer: 1, grad: [[0.04, 0], [0, 0.02]] });
      const s3d = c.sampleTexture(c.pos, { texture: 'tex3d', level: c.float(1.0) });
      out.assign(sLvl.rgb.add(sGrad.rgb).add(s3d.rgb));
    });
    return { color: out };
  }, {
    id: 'waveb_lvl_grad',
    textures: {
      tex2d: { dimension: '2d' },
      texArr: { dimension: '2d-array' },
      tex3d: { dimension: '3d' },
    },
  });

  // Explicit level & grad inside If must NOT trigger dpdx/dpdy hoisting!
  assert.equal(mat.fieldGraph.hoistedNonUniformTextureIds.length, 0);
  assert.match(mat.fieldGraph.wgsl, /textureSampleLevel\(tex2d, tex2d_smp, inp\.uv, f32\(2\.5\)\)/);
  assert.match(mat.fieldGraph.wgsl, /textureSampleGrad\(texArr, texArr_smp, inp\.uv, i32\(round\(1\.0\)\),/);
  assert.match(mat.fieldGraph.wgsl, /textureSampleLevel\(tex3d, tex3d_smp, inp\.pos, f32\(1\.0\)\)/);
  assert.match(mat.fieldGraph.glsl, /textureLod\(tex2d, inp\.uv, float\(2\.5\)\)/);
  assert.match(mat.fieldGraph.glsl, /textureGrad\(texArr, vec3\(inp\.uv, round\(1\.0\)\),/);
  assert.match(mat.fieldGraph.glsl, /textureLod\(tex3d, inp\.pos, float\(1\.0\)\)/);

  // CPU JS passes exact lod as 5th argument
  const calls = [];
  mat.fieldGraph.cpu({
    pos: [1, 0.2, 0.3],
    uv: [0.4, 0.6],
    sampleTexture: (name, u, v, w, lod) => {
      calls.push({ name, u, v, w, lod });
      return [0.1, 0.2, 0.3, 1];
    },
  });
  assert.equal(calls.length, 3);
  assert.equal(calls[0].name, 'tex2d');
  assert.equal(calls[0].lod, 2.5);
  assert.equal(calls[1].name, 'texArr');
  assert.equal(calls[1].w, 1);
  const wantGradLod = 0.5 * Math.log2(Math.max(1e-12, 0.04 * 0.04, 0.02 * 0.02));
  assert.ok(Math.abs(calls[1].lod - wantGradLod) < 1e-9, `grad lod got ${calls[1].lod}, want ${wantGradLod}`);
  assert.equal(calls[2].name, 'tex3d');
  assert.equal(calls[2].lod, 1.0);
});

// =========================================================================
// 3. GE-145: `c.loadTexture(coord, { texture, layer?, level? })`
// =========================================================================

test('GE-145: loadTexture emits exact WGSL textureLoad / GLSL texelFetch with 0 extra sampler slots and exact CPU integer fetch', () => {
  const mat = defineMaterial((c) => {
    const out = c.Var(c.vec3(0, 0, 0));
    c.If(c.pos.x.gt(-10), () => {
      const t2 = c.loadTexture(c.vec2(3.9, 7.2), { texture: 'lut2d', level: 1.8 });
      const ta = c.loadTexture(c.vec2(1.1, 2.9), { texture: 'lutArr', layer: 2.7, level: 0 });
      const t3 = c.loadTexture(c.vec3(4.5, 5.5, 6.5), { texture: 'lut3d' });
      out.assign(t2.rgb.add(ta.rgb).add(t3.rgb));
    });
    return { color: out };
  }, {
    id: 'waveb_load_tex',
    textures: {
      lut2d: { dimension: '2d' },
      lutArr: { dimension: '2d-array' },
      lut3d: { dimension: '3d' },
    },
  });

  // Zero samplers requested by loadTexture-only textures
  assert.equal(mat.fieldGraph.texturesUsed.length, 3);
  for (const t of mat.fieldGraph.texturesUsed) assert.equal(t.sampler, null);
  assert.equal(mat.fieldGraph.hoistedNonUniformTextureIds.length, 0);

  // WGSL & GLSL codegen
  assert.match(mat.fieldGraph.wgsl, /textureLoad\(lut2d, vec2<i32>\(vec2<f32>\(3\.9, 7\.2\)\), i32\(1\.8\)\)/);
  assert.match(mat.fieldGraph.wgsl, /textureLoad\(lutArr, vec2<i32>\(vec2<f32>\(1\.1, 2\.9\)\), i32\(2\.7\), i32\(0\.0\)\)/);
  assert.match(mat.fieldGraph.wgsl, /textureLoad\(lut3d, vec3<i32>\(vec3<f32>\(4\.5, 5\.5, 6\.5\)\), i32\(0\.0\)\)/);
  assert.match(mat.fieldGraph.glsl, /texelFetch\(lut2d, ivec2\(vec2\(3\.9, 7\.2\)\), int\(1\.8\)\)/);
  assert.match(mat.fieldGraph.glsl, /texelFetch\(lutArr, ivec3\(ivec2\(vec2\(1\.1, 2\.9\)\), int\(2\.7\)\), int\(0\.0\)\)/);
  assert.match(mat.fieldGraph.glsl, /texelFetch\(lut3d, ivec3\(vec3\(4\.5, 5\.5, 6\.5\)\), int\(0\.0\)\)/);

  // CPU exact integer fetch (truncated)
  const loadCalls = [];
  mat.fieldGraph.cpu({
    pos: [0, 0, 0],
    loadTexture: (name, x, y, zOrL, lvl) => {
      loadCalls.push([name, x, y, zOrL, lvl]);
      return [0.2, 0.3, 0.4, 1];
    },
  });
  assert.deepEqual(loadCalls, [
    ['lut2d', 3, 7, 0, 1],
    ['lutArr', 1, 2, 2, 0],
    ['lut3d', 4, 5, 6, 0],
  ]);

  // Fallback to sampleTexture when loadTexture omitted, and default [0.5,0.5,0.5,1] when both omitted
  const fbSample = mat.fieldGraph.cpu({ pos: [0, 0, 0] });
  assert.deepEqual(fbSample.color, [1.5, 1.5, 1.5]);

  // Cube texture rejects loadTexture cleanly
  assert.throws(() => defineMaterial((c) => ({
    color: c.loadTexture(c.pos, { texture: 'envCube', dimension: 'cube' }).rgb,
  })), /cube/i);
});

// =========================================================================
// 4. GE-138: Screen-space derivative ops `fwidth`, `dpdx`, `dpdy`
// =========================================================================

test('GE-138: fwidth/dpdx/dpdy work on f32/vec2/vec3/vec4 in pure DAG, vertex(=0), uniform & non-uniform control flow, and CPU', () => {
  // Pure DAG (f32, vec2, vec3, vec4 + fluent methods)
  const dagMat = defineMaterial(({ uv, pos, vec4, fwidth, dpdx, dpdy }) => {
    const fw1 = fwidth(uv.x.mul(10.0));
    const dx2 = dpdx(uv).x;
    const dy3 = pos.dpdy().y;
    const fw4 = vec4(pos, 1.0).fwidth().w;
    return {
      color: [fw1, dx2, dy3.add(fw4)],
      roughness: 0.4,
    };
  }, { id: 'waveb_deriv_dag' });

  assert.match(dagMat.fieldGraph.wgsl, /\bfwidth\(/);
  assert.match(dagMat.fieldGraph.wgsl, /\bdpdx\(/);
  assert.match(dagMat.fieldGraph.wgsl, /\bdpdy\(/);
  assert.match(dagMat.fieldGraph.glsl, /\bfwidth\(/);
  assert.match(dagMat.fieldGraph.glsl, /\bdFdx\(/);
  assert.match(dagMat.fieldGraph.glsl, /\bdFdy\(/);
  // CPU defaults to 0, honors derivativeFootprint when provided
  assert.deepEqual(dagMat.fieldGraph.cpu({}), { color: [0, 0, 0], roughness: 0.4, metallic: 0, height: 0, emissive: [0, 0, 0], clearcoat: 0 });
  const fpOut = dagMat.fieldGraph.cpu({ derivativeFootprint: 0.05 });
  assert.ok(Math.abs(fpOut.color[0] - 0.05) < 1e-6);
  assert.ok(Math.abs(fpOut.color[1] - 0.05) < 1e-6);
  assert.ok(Math.abs(fpOut.color[2] - 0.10) < 1e-6);
  const fpInterp = evalGraphCpu(analyzeFieldGraph(dagMat.fieldGraph.ast), { derivativeFootprint: 0.05 });
  assert.deepEqual(fpInterp.color, fpOut.color);

  // Also works on callable `field` namespace
  const fOnly = compileField(field.fwidth(field.uv.x));
  assert.match(fOnly.wgsl, /fwidth\(inp\.uv\.x\)/);

  // Control-flow: state-independent fwidth inside If is HOISTED to uniform top; mutable-Var fwidth is ZEROED with diagnostic; vertex emits 0
  const cfMat = defineMaterial((c) => {
    const acc = c.Var(c.float(0));
    const mut = c.Var(c.uv.x);
    c.If(c.pos.x.gt(0), () => {
      mut.addAssign(0.25);
      // State-independent: hoisted before If!
      acc.addAssign(c.fwidth(c.uv.x.mul(20.0)));
      // Depends on local Var inside non-uniform If: zeroed safely for WGSL uniformity!
      acc.addAssign(c.dpdx(mut));
    });
    return {
      positionOffset: c.vec3(0, c.fwidth(c.pos.x), 0), // vertex stage -> 0.0!
      color: [acc, c.dpdy(c.uv.y), 0.5],
    };
  }, { id: 'waveb_deriv_cf' });

  // Vertex WGSL must NOT contain fwidth/dpdx/dpdy!
  assert.doesNotMatch(cfMat.fieldGraph.wgslVertex, /\b(?:fwidth|dpdx|dpdy)\(/);
  // Surface WGSL hoists _g4_dv_* BEFORE the `if (`!
  const surfStart = cfMat.fieldGraph.wgsl.indexOf('fn g4_eval_surface');
  const surfBody = cfMat.fieldGraph.wgsl.slice(surfStart);
  const hoistIdx = surfBody.indexOf('_g4_dv_');
  const ifIdx = surfBody.indexOf('if (');
  assert.ok(hoistIdx > 0 && hoistIdx < ifIdx, 'state-independent fwidth inside If must be hoisted before If');
  assert.ok(cfMat.fieldGraph.diagnostics.some((d) => d.code === 'NON_UNIFORM_DERIVATIVE_ZEROED'));
  const cfFp = cfMat.fieldGraph.cpu({ pos: [1, 0, 0], derivativeFootprint: 0.1 });
  assert.ok(Math.abs(cfFp.color[1] - 0.1) < 1e-6);
});

// =========================================================================
// 5. GE-137: `normalSpace?: 'tangent' | 'world'`
// =========================================================================

test('GE-137: normalSpace defaults to tangent, stores world on MaterialDesc & fieldGraph, and guards zero normals to inp.normal', () => {
  const defMat = defineMaterial(({ vec3 }) => ({ color: [0.5, 0.5, 0.5], normal: vec3(0, 0, 0) }), { id: 'waveb_ns_def' });
  assert.equal(defMat.normalSpace, 'tangent');
  assert.equal(defMat.fieldGraph.normalSpace, 'tangent');
  assert.deepEqual(defMat.fieldGraph.cpu({ normal: [0, 1, 0] }).normal, [0, 0, 1]);

  // World space pure DAG: zero normal & zero clearcoatNormal fall back to inp.normal (Ng) when len^2 < 1e-8!
  const worldDag = defineMaterial(({ pos, vec3 }) => ({
    color: [0.5, 0.5, 0.5],
    normal: vec3(pos.x.mul(1e-6), 0, 0), // len^2 < 1e-8 -> fallback to inp.normal
    clearcoat: 1.0,
    clearcoatNormal: vec3(0, 0, 0),
  }), { id: 'waveb_ns_world_dag', normalSpace: 'world' });
  assert.equal(worldDag.normalSpace, 'world');
  assert.equal(worldDag.fieldGraph.normalSpace, 'world');
  const ws = worldDag.fieldGraph.cpu({ pos: [1, 0, 0], normal: [0, 0.6, 0.8] });
  assert.deepEqual(ws.normal, [0, 0.6, 0.8]);
  assert.deepEqual(ws.clearcoatNormal, [0, 0.6, 0.8]);
  // Non-zero world normal passes through untouched
  const worldNonZero = defineMaterial(({ vec3 }) => ({
    color: [0.5, 0.5, 0.5],
    normal: vec3(0, 1, 0),
  }), { id: 'waveb_ns_world_nz', normalSpace: 'world' });
  assert.deepEqual(worldNonZero.fieldGraph.cpu({ normal: [1, 0, 0] }).normal, [0, 1, 0]);

  // World space control-flow path
  const worldCf = defineMaterial((c) => {
    const t = c.sampleTexture(c.uv, { texture: 'nrmTex' });
    return {
      color: [0.5, 0.5, 0.5],
      normal: t.rgb,
      clearcoatNormal: c.vec3(0, 0, 0),
    };
  }, { id: 'waveb_ns_world_cf', normalSpace: 'world', textures: { nrmTex: { dimension: '2d' } } });
  assert.equal(worldCf.normalSpace, 'world');
  assert.equal(worldCf.fieldGraph.normalSpace, 'world');
  const wcfZero = worldCf.fieldGraph.cpu({ normal: [0, 1, 0], sampleTexture: () => [0, 0, 0, 1] });
  assert.deepEqual(wcfZero.normal, [0, 1, 0]);
  assert.deepEqual(wcfZero.clearcoatNormal, [0, 1, 0]);

  assert.throws(() => defineMaterial(() => ({ color: '#fff' }), { normalSpace: 'object' }), RangeError);
});

// =========================================================================
// 6. GE-115: CSE deduplication of shared sampleTexture / loadTexture
// =========================================================================

test('GE-115: single sampleTexture or loadTexture feeding 4 output channels (+ Var/If) emits ONLY 1 GPU fetch call', () => {
  // 1 sampleTexture -> 4 surface channels
  const matSmp = defineMaterial((c) => {
    const t = c.sampleTexture(c.uv, { texture: 'packed' });
    return {
      color: t.rgb,
      roughness: t.a,
      metallic: t.r,
      ao: t.g,
    };
  }, { id: 'waveb_cse_smp', textures: { packed: { dimension: '2d' } } });

  const wgslSmpCount = (matSmp.fieldGraph.wgsl.match(/\btextureSample\(/g) || []).length;
  const glslSmpCount = (matSmp.fieldGraph.glsl.match(/\btexture\(/g) || []).length;
  assert.equal(wgslSmpCount, 1, `expected 1 WGSL textureSample, got ${wgslSmpCount}`);
  assert.equal(glslSmpCount, 1, `expected 1 GLSL texture(), got ${glslSmpCount}`);

  // 1 loadTexture -> 4 surface channels
  const matLoad = defineMaterial((c) => {
    const t = c.loadTexture(c.vec2(1, 2), { texture: 'lut' });
    return {
      color: t.rgb,
      roughness: t.a,
      thickness: t.r,
      clearcoatIor: t.g.add(1.0),
    };
  }, { id: 'waveb_cse_load', textures: { lut: { dimension: '2d' } } });

  const wgslLoadCount = (matLoad.fieldGraph.wgsl.match(/\btextureLoad\(/g) || []).length;
  const glslLoadCount = (matLoad.fieldGraph.glsl.match(/\btexelFetch\(/g) || []).length;
  assert.equal(wgslLoadCount, 1, `expected 1 WGSL textureLoad, got ${wgslLoadCount}`);
  assert.equal(glslLoadCount, 1, `expected 1 GLSL texelFetch(), got ${glslLoadCount}`);

  // 1 uniform-scope sampleTexture shared across Var + If + multiple surface channels
  const matMixed = defineMaterial((c) => {
    const t = c.sampleTexture(c.uv, { texture: 'packed' });
    const v = c.Var(t.r);
    c.If(c.pos.x.gt(0), () => { v.addAssign(t.g); });
    return { color: [v, t.b, t.a], roughness: t.a, ao: t.g };
  }, { id: 'waveb_cse_mixed', textures: { packed: { dimension: '2d' } } });

  const wgslMixCount = (matMixed.fieldGraph.wgsl.match(/\btextureSample\(/g) || []).length;
  const glslMixCount = (matMixed.fieldGraph.glsl.match(/\btexture\(/g) || []).length;
  assert.equal(wgslMixCount, 1, `expected 1 WGSL textureSample across Var+If+channels, got ${wgslMixCount}`);
  assert.equal(glslMixCount, 1, `expected 1 GLSL texture() across Var+If+channels, got ${glslMixCount}`);
});

// =========================================================================
// 7. GE-116: Define-time CPU probe samples opts.textures[name].source pixels
// =========================================================================

test('GE-116: defineMaterial define-time CPU probe samples real pixel data from opts.textures[name].source', () => {
  // 2x2 red linear Uint8 texture + 2x2 Float32 LUT
  const redRgba = new Uint8Array([
    255, 0, 0, 255,  255, 0, 0, 255,
    255, 0, 0, 255,  255, 0, 0, 255,
  ]);
  const f32Data = new Float32Array([
    0.1, 0.2, 0.3, 1.0,  0.9, 0.8, 0.7, 1.0,
    0.4, 0.5, 0.6, 1.0,  0.2, 0.7, 0.9, 1.0,
  ]);

  const mat = defineMaterial((c) => {
    const s = c.sampleTexture(c.uv, { texture: 'albedoTex' });
    const l = c.loadTexture(c.vec2(1, 0), { texture: 'lutTex' });
    return {
      color: s.rgb,
      roughness: l.r, // texel (1, 0).r = 0.9!
    };
  }, {
    id: 'waveb_cpu_probe',
    textures: {
      albedoTex: { dimension: '2d', source: { width: 2, height: 2, rgba: redRgba } },
      lutTex: { dimension: '2d', source: { width: 2, height: 2, data: f32Data } },
    },
  });

  // Must sample real red [1, 0, 0] and lut texel 0.9 — NOT mid-grey 0.5!
  assert.deepEqual(mat.color, [1, 0, 0]);
  assert.ok(Math.abs(mat.roughness - 0.9) < 1e-6, `expected roughness 0.9 from loadTexture source, got ${mat.roughness}`);

  // sRGB conversion when source.srgb = true
  const srgbHalf = new Uint8Array([188, 188, 188, 255]); // sRGB 188/255 ≈ 0.503 linear
  const matSrgb = defineMaterial((c) => ({
    color: c.sampleTexture(c.uv, { texture: 'sTex' }).rgb,
  }), {
    id: 'waveb_cpu_srgb',
    textures: { sTex: { dimension: '2d', source: { width: 1, height: 1, rgba: srgbHalf, srgb: true } } },
  });
  assert.ok(Math.abs(matSrgb.color[0] - 0.503) < 0.01, `expected sRGB->linear ~0.503, got ${matSrgb.color[0]}`);
});

// =========================================================================
// 8. Live glslangValidator + Live Rust Naga 31.0.1 Validation
// =========================================================================

test('Wave B3 live compiler validation: glslangValidator (GLSL ES 300) + Rust Naga 31.0.1 (WGSL + uniformity)', async () => {
  const mats = {
    dag_channels: defineMaterial(({ uv, vec3, float }) => ({
      color: [0.8, 0.6, 0.5],
      clearcoat: 1.0,
      thickness: uv.x,
      clearcoatIor: float(1.333),
      clearcoatNormal: vec3(0.0, 0.0, 1.0),
    }), { id: 'naga_dag_ch' }),

    level_grad_nonuniform: defineMaterial((c) => {
      const out = c.Var(c.vec3(0, 0, 0));
      c.If(c.pos.x.gt(0), () => {
        const a = c.sampleTexture(c.uv, { texture: 'tex2d', level: 1.5 });
        const b = c.sampleTexture(c.uv, { texture: 'texArr', layer: 1, grad: [[0.02, 0], [0, 0.02]] });
        out.assign(a.rgb.add(b.rgb));
      });
      return { color: out };
    }, {
      id: 'naga_lvl_grad',
      textures: { tex2d: { dimension: '2d' }, texArr: { dimension: '2d-array' } },
    }),

    load_tex_nonuniform: defineMaterial((c) => {
      const out = c.Var(c.vec3(0, 0, 0));
      c.If(c.pos.x.gt(0), () => {
        const a = c.loadTexture(c.vec2(1, 2), { texture: 't2d', level: 0 });
        const b = c.loadTexture(c.vec2(1, 2), { texture: 'tArr', layer: 0, level: 0 });
        const d = c.loadTexture(c.vec3(1, 2, 0), { texture: 't3d', level: 0 });
        out.assign(a.rgb.add(b.rgb).add(d.rgb));
      });
      return { color: out };
    }, {
      id: 'naga_load_tex',
      textures: { t2d: { dimension: '2d' }, tArr: { dimension: '2d-array' }, t3d: { dimension: '3d' } },
    }),

    deriv_dag: defineMaterial(({ uv, pos, fwidth, dpdx, dpdy }) => ({
      color: [fwidth(uv.x), dpdx(uv.y), dpdy(pos.x)],
    }), { id: 'naga_deriv_dag' }),

    deriv_cf_hoist_and_guard: defineMaterial((c) => {
      const acc = c.Var(c.float(0));
      const mut = c.Var(c.uv.x);
      c.If(c.pos.x.gt(0), () => {
        mut.addAssign(0.2);
        acc.addAssign(c.fwidth(c.uv.x.mul(12.0)));
        acc.addAssign(c.dpdx(mut));
      });
      return {
        positionOffset: c.vec3(0, c.fwidth(c.pos.x), 0),
        color: [acc, c.dpdy(c.uv.y), 0.5],
      };
    }, { id: 'naga_deriv_cf' }),

    world_normal_cse: defineMaterial((c) => {
      const t = c.sampleTexture(c.uv, { texture: 'packed' });
      return {
        color: t.rgb,
        roughness: t.a,
        thickness: t.r,
        clearcoatIor: c.float(1.333),
        normal: t.rgb,
        clearcoatNormal: c.vec3(0, 0, 0),
      };
    }, { id: 'naga_world_cse', normalSpace: 'world', textures: { packed: { dimension: '2d' } } }),
  };

  // 1. Live glslangValidator on every emitted GLSL ES 300 shader
  for (const [name, mat] of Object.entries(mats)) {
    validateGlsl(name, wrapGlslFrag(mat));
  }

  // 2. Live Rust Naga 31.0.1 on every full WebGPU PBR WGSL shader + displaced vertex pass
  const bridgePath = resolve(HERE, '../../gelatin-three-bridge/src/glsl-bridge-loader.mjs');
  if (!existsSync(bridgePath)) return;
  const bridge = await import(`file:///${bridgePath.replace(/\\/g, '/')}`);

  for (const [name, mat] of Object.entries(mats)) {
    const pbrWgsl = buildCustomFieldPbrWgsl(mat.fieldGraph.wgsl, 'mesh', mat.fieldGraph);
    const res = await bridge.validateWgsl(pbrWgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 PBR WGSL failed for ${name}: ${res.error}`);
  }

  // Also validate displaced vertex passes (`pbr`, `depth`, `shadow`) for vertex fwidth (=0) + loadTexture
  const vtxLoad = compileVertexField((c) => ({
    positionOffset: c.vec3(0, c.loadTexture(c.vec2(0, 0), { texture: 'dispTex' }).r.add(c.fwidth(c.pos.x)), 0),
    color: [0.5, 0.5, 0.5],
  }), { textures: { dispTex: { dimension: '2d' } } });
  for (const pass of ['pbr', 'depth', 'shadow']) {
    const passWgsl = buildDisplacedVertexWgsl(vtxLoad, { pass });
    const res = await bridge.validateWgsl(passWgsl);
    assert.equal(res.ok, true, `Naga 31.0.1 displaced ${pass} WGSL failed: ${res.error}`);
  }
});
