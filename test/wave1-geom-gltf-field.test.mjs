import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import { createScene, mat4, quatNormalize } from '../src/core/index.mjs';
import { geom, samplePathFrames } from '../src/geom/index.mjs';
import { exportGLB, loadGLB } from '../src/gltf/index.mjs';
import { analyzeFieldGraph, defineMaterial, evalGraphCpu } from '../src/field/index.mjs';
import { createSkeleton, quatSwingTwist, skinVerticesLBS, skinVerticesDualQuat } from '../src/anim/index.mjs';
import { quatExtractTwistY, quatFromAxisAngle, quatMultiply } from '../src/anim/math.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function parseGlbJson(glb) {
  const dv = new DataView(glb.buffer, glb.byteOffset, glb.byteLength);
  assert.equal(dv.getUint32(0, true), 0x46546c67, 'valid glTF magic');
  const jsonLen = dv.getUint32(12, true);
  assert.equal(dv.getUint32(16, true), 0x4e4f534a, 'first chunk is JSON');
  return JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + jsonLen)));
}

function near(a, b, eps = 1e-5, msg = '') {
  assert.ok(Math.abs(a - b) <= eps, `${msg ? `${msg}: ` : ''}expected ${a} ≈ ${b} (diff=${Math.abs(a - b)}, eps=${eps})`);
}

function nearVec(a, b, eps = 1e-5, msg = '') {
  assert.equal(a.length, b.length, `${msg} length mismatch`);
  for (let i = 0; i < a.length; i++) near(a[i], b[i], eps, `${msg}[${i}]`);
}

// ============================================================================
// 1. GE-024: glTF mesh.extras.targetNames on dense & CSR morph export/import
// ============================================================================
describe('Wave 1 GE-024 — glTF mesh.extras.targetNames export & round-trip', () => {
  it('emits mesh.extras.targetNames for dense named morph targets and round-trips through loadGLB', async () => {
    const base = geom.raw({
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      uvs: new Float32Array([0, 0, 1, 0, 0, 1]),
      indices: new Uint32Array([0, 1, 2]),
      morphTargets: [
        { name: 'jawOpen', positions: new Float32Array([0, -0.05, 0, 0, -0.05, 0, 0, 0, 0]) },
        { name: 'eyeBlinkLeft', positions: new Float32Array([0, 0, 0, 0, 0, 0, 0, -0.02, 0.01]) },
        { name: 'cheekPuff', positions: new Float32Array([0.01, 0, 0.02, -0.01, 0, 0.02, 0, 0, 0.01]) },
      ],
      morphWeights: new Float32Array([0.25, 0.5, 0.1]),
    });

    const scene = createScene('studio');
    scene.add('head_dense', base, { color: [0.8, 0.6, 0.5] });
    const glb = exportGLB(scene);
    const json = parseGlbJson(glb);
    assert.deepEqual(json.meshes[0].extras?.targetNames, ['jawOpen', 'eyeBlinkLeft', 'cheekPuff']);

    const reloaded = await loadGLB(glb);
    const loadedMesh = reloaded.scene.objects[0].mesh;
    assert.deepEqual(reloaded.meshes[0].targetNames, ['jawOpen', 'eyeBlinkLeft', 'cheekPuff']);
    assert.deepEqual(loadedMesh.morphTargetNames, ['jawOpen', 'eyeBlinkLeft', 'cheekPuff']);
    assert.deepEqual(loadedMesh.morphTargets.map((t) => t.name), ['jawOpen', 'eyeBlinkLeft', 'cheekPuff']);
    nearVec(loadedMesh.morphTargets[0].positions, base.morphTargets[0].positions, 1e-6, 'jawOpen deltas');
    nearVec(loadedMesh.morphTargets[2].positions, base.morphTargets[2].positions, 1e-6, 'cheekPuff deltas');
  });

  it('emits mesh.extras.targetNames for CSR (>8) sparse morph targets via morphTargetNames or metadata-only morphTargets', async () => {
    const names9 = ['jawOpen', 'mouthSmileL', 'mouthSmileR', 'browUp', 'browDown', 'eyeBlinkL', 'eyeBlinkR', 'cheekSquint', 'noseSneer'];
    // Vertex 0 affected by targets 0, 4, 8; vertex 1 by target 2; vertex 2 by target 6
    const csrMesh = geom.raw({
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      uvs: new Float32Array([0, 0, 1, 0, 0, 1]),
      indices: new Uint32Array([0, 1, 2]),
      morphOffsets: new Uint32Array([0, 3, 4, 5]),
      morphTargetIds: new Uint32Array([0, 4, 8, 2, 6]),
      morphPosDeltas: new Float32Array([
        0, -0.04, 0,
        0, 0.01, 0,
        0.005, 0.003, 0.002,
        0.02, 0.01, 0,
        0, -0.015, 0.005,
      ]),
      morphTargetNames: names9,
      morphWeights: new Float32Array(9),
    });

    const glb = exportGLB({ objects: [{ id: 'csr_face', mesh: csrMesh }] });
    const json = parseGlbJson(glb);
    assert.equal(json.meshes[0].primitives[0].targets.length, 9);
    assert.deepEqual(json.meshes[0].extras?.targetNames, names9);

    const reloaded = await loadGLB(glb);
    const rm = reloaded.scene.objects[0].mesh;
    assert.equal(rm.morphTargets.length, 9);
    assert.deepEqual(rm.morphTargets.map((t) => t.name), names9);
    near(rm.morphTargets[8].positions[0], 0.005, 1e-6, 'target 8 v0.x');
    near(rm.morphTargets[8].positions[2], 0.002, 1e-6, 'target 8 v0.z');

    // Also verify CSR mesh carrying metadata-only morphTargets: [{ name }]
    const csrMetaMesh = {
      ...csrMesh,
      morphTargetNames: undefined,
      morphTargets: names9.map((name) => ({ name })),
    };
    const glb2 = exportGLB({ objects: [{ id: 'csr_face_meta', mesh: csrMetaMesh }] });
    const json2 = parseGlbJson(glb2);
    assert.deepEqual(json2.meshes[0].extras?.targetNames, names9);
    const reloaded2 = await loadGLB(glb2);
    near(reloaded2.scene.objects[0].mesh.morphTargets[8].positions[0], 0.005, 1e-6, 'metadata-only CSR export kept deltas');

    // Unnamed morph targets must NOT emit empty/noisy extras.targetNames
    const unnamed = geom.raw({
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      indices: new Uint32Array([0, 1, 2]),
      morphTargets: [{ positions: new Float32Array([0, 0.1, 0, 0, 0, 0, 0, 0, 0]) }],
    });
    const jsonUnnamed = parseGlbJson(exportGLB({ objects: [{ id: 'unnamed', mesh: unnamed }] }));
    assert.equal(jsonUnnamed.meshes[0].extras?.targetNames, undefined);
  });
});

// ============================================================================
// 2. GE-013 & GE-011: defineMaterial({ normal }) & PR 0.4A portrait parity
// ============================================================================
describe('Wave 1 GE-013 & GE-011 — defineMaterial normal, control-flow/texture path & 6-channel portrait parity', () => {
  it('evaluates ALL 6 PR 0.4A portrait channels identically across pure DAG (JIT + CSP) and control-flow/texture paths', () => {
    const pureMat = defineMaterial((f) => ({
      color: '#d8a48c',
      roughness: f.mix(0.3, 0.7, f.uv.x),
      metallic: 0.0,
      clearcoat: 0.25,
      clearcoatRoughness: f.mix(0.1, 0.4, f.uv.y),
      specular: f.mix(0.4, 0.9, f.uv.x),
      sheenColor: f.vec3(0.9, 0.75, 0.65).mul(f.uv.y.add(0.2)),
      sheenRoughness: f.mix(0.25, 0.85, f.uv.x),
      sss: f.select(f.uv.x.gt(0.4), f.uv.y.mul(0.8), 0.1),
      normal: f.vec3(f.uv.x.sub(0.5).mul(0.8), f.uv.y.sub(0.5).mul(-0.6), 0.9),
    }), { id: 'pure_portrait_6ch' });

    const ctrlMat = defineMaterial((f) => {
      const sssVar = f.Var(0.1, 'sssVar');
      const nrmVar = f.Var(f.vec3(0, 0, 1), 'nrmVar');
      f.If(f.uv.x.gt(0.4), () => {
        sssVar.assign(f.uv.y.mul(0.8));
      });
      nrmVar.assign(f.vec3(f.uv.x.sub(0.5).mul(0.8), f.uv.y.sub(0.5).mul(-0.6), 0.9));
      return {
        color: '#d8a48c',
        roughness: f.mix(0.3, 0.7, f.uv.x),
        metallic: 0.0,
        clearcoat: 0.25,
        clearcoatRoughness: f.mix(0.1, 0.4, f.uv.y),
        specular: f.mix(0.4, 0.9, f.uv.x),
        sheenColor: f.vec3(0.9, 0.75, 0.65).mul(f.uv.y.add(0.2)),
        sheenRoughness: f.mix(0.25, 0.85, f.uv.x),
        sss: sssVar,
        normal: nrmVar,
      };
    }, { id: 'ctrl_portrait_6ch' });

    const analyzedDag = analyzeFieldGraph(pureMat.fieldGraph.ast);
    const probes = [
      { pos: [0.1, 0.2, 0.3], normal: [0, 1, 0], uv: [0.2, 0.3] },
      { pos: [-0.4, 0.5, 0.1], normal: [0, 1, 0], uv: [0.75, 0.8] },
      { pos: [0, 0, 0], normal: [0, 0, 1], uv: [0.5, 0.5] },
    ];
    for (const inp of probes) {
      const a = pureMat.fieldGraph.cpu(inp);
      const b = evalGraphCpu(analyzedDag, inp);
      const c = ctrlMat.fieldGraph.cpu(inp);
      for (const ch of ['roughness', 'clearcoat', 'clearcoatRoughness', 'specular', 'sheenRoughness', 'sss']) {
        near(a[ch], b[ch], 1e-6, `pure JIT vs CSP ${ch}`);
        near(a[ch], c[ch], 1e-6, `pure vs control-flow ${ch}`);
      }
      for (const ch of ['color', 'sheenColor', 'normal']) {
        nearVec(a[ch], b[ch], 1e-6, `pure JIT vs CSP ${ch}`);
        nearVec(a[ch], c[ch], 1e-6, `pure vs control-flow ${ch}`);
      }
    }

    for (const [label, mat] of [['pure', pureMat], ['control-flow', ctrlMat]]) {
      for (const ch of ['normal', 'specular', 'clearcoatRoughness', 'sheenColor', 'sheenRoughness', 'sss']) {
        assert.ok(mat.fieldGraph.extendedChannels.includes(ch), `${label} extendedChannels includes ${ch}`);
        assert.ok(mat.fieldGraph.wgsl.includes(ch), `${label} WGSL emits ${ch}`);
        assert.ok(mat.fieldGraph.glsl.includes(ch), `${label} GLSL emits ${ch}`);
      }
    }
  });

  it('guards zero-length normal -> (0, 0, 1) identically on pure DAG, control-flow, and sampleTexture paths and compiles clean WGSL/GLSL', () => {
    const pureZeroConst = defineMaterial(() => ({
      color: [0.8, 0.6, 0.5],
      normal: [0, 0, 0],
    }));
    nearVec(pureZeroConst.fieldGraph.cpu({ uv: [0.5, 0.5] }).normal, [0, 0, 1], 1e-6, 'pure constant zero normal');
    assert.ok(pureZeroConst.fieldGraph.wgsl.includes('vec3<f32>(0.0, 0.0, 1.0)'), 'pure constant zero normal WGSL fallback');
    assert.ok(pureZeroConst.fieldGraph.glsl.includes('vec3(0.0, 0.0, 1.0)'), 'pure constant zero normal GLSL fallback');

    const pureZeroDyn = defineMaterial((f) => {
      const k = f.uniform('k', 0.0);
      return {
        color: [0.8, 0.6, 0.5],
        normal: f.vec3(k, k.mul(-0.5), k),
      };
    });
    nearVec(pureZeroDyn.fieldGraph.cpu({ uniforms: { k: 0 } }).normal, [0, 0, 1], 1e-6, 'pure dynamic zero normal');
    nearVec(pureZeroDyn.fieldGraph.cpu({ uniforms: { k: 0.6 } }).normal, [0.6, -0.3, 0.6], 1e-6, 'pure dynamic non-zero normal');

    // Control-flow + texture-sampling + fragment-only inputs (curvature / viewDir / localPos)
    const texCtrlMat = defineMaterial((f) => {
      const n = f.Var(f.vec3(0, 0, 0), 'n');
      f.If(f.curvature.gt(0.05), () => {
        const tex = f.sampleTexture(f.uv, { texture: 'nrmMap' });
        n.assign(tex.rgb.mul(2.0).sub(1.0));
      });
      return {
        color: '#cc9988',
        roughness: 0.35,
        normal: n,
        sss: f.saturate(f.viewDir.z.mul(0.5).add(0.5)),
        specular: f.saturate(f.localPos.y.add(0.5)),
        clearcoatRoughness: 0.2,
        sheenColor: '#fff4ec',
        sheenRoughness: 0.45,
      };
    }, { textures: { nrmMap: { dimension: '2d' } } });

    // Branch NOT taken -> n stays (0, 0, 0) -> guarded to (0, 0, 1)!
    nearVec(texCtrlMat.fieldGraph.cpu({ curvature: 0, uv: [0.5, 0.5] }).normal, [0, 0, 1], 1e-6, 'untaken branch zero normal');
    // Branch taken with default neutral-0.5 fallback sample -> 2*0.5-1 = (0,0,0) -> guarded to (0,0,1)!
    nearVec(texCtrlMat.fieldGraph.cpu({ curvature: 0.5, uv: [0.5, 0.5] }).normal, [0, 0, 1], 1e-6, 'sampleTexture 0.5 fallback zero normal');
    // Branch taken with real normal texel -> unpacked tangent-space normal preserved with negative x/y!
    const sampled = texCtrlMat.fieldGraph.cpu({
      curvature: 0.5,
      uv: [0.25, 0.75],
      sampleTexture: () => [0.3, 0.65, 0.95, 1.0],
    });
    nearVec(sampled.normal, [-0.4, 0.3, 0.9], 1e-6, 'sampleTexture non-zero normal');

    // Verify generated WGSL & GLSL contain zero-normal fallback and pass real compilers if installed locally
    const wgslPbr = buildCustomFieldPbrWgsl(texCtrlMat.fieldGraph.wgsl, 'mesh', texCtrlMat.fieldGraph);
    assert.ok(wgslPbr.includes('textureSampleGrad(nrmMap,'), 'non-uniform sampleTexture lowered to textureSampleGrad');
    assert.ok(texCtrlMat.fieldGraph.glsl.includes('textureGrad(nrmMap,'), 'GLSL non-uniform sampleTexture lowered to textureGrad');
    assert.ok(!texCtrlMat.fieldGraph.wgslVertex.includes('inp.curvature'), 'fragment-only curvature must not leak into G4FieldVertexIn');
    assert.ok(!texCtrlMat.fieldGraph.wgslVertex.includes('inp.viewDir'), 'fragment-only viewDir must not leak into G4FieldVertexIn');

    const glslStub = `#version 300 es
precision highp float;precision highp int;
uniform sampler2D nrmMap;
out vec4 fc;
${texCtrlMat.fieldGraph.glsl}
void main(){
  G4FieldInput inp = G4FieldInput(vec3(0.0), vec3(0.0, 1.0, 0.0), vec2(0.5), 0.0, 0.2, 1.0, 1.0, vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, 2.0), vec3(0.0));
  G4MaterialOut o = g4_eval_material(inp);
  fc = vec4(o.color + o.normal * 0.01 + o.sheenColor * o.sheenRoughness + vec3(o.specular, o.clearcoatRoughness, o.sss), 1.0);
}`;
    try {
      execFileSync('glslangValidator', ['--stdin', '-S', 'frag'], { input: glslStub, stdio: ['pipe', 'pipe', 'pipe'] });
    } catch (e) {
      if (e?.code !== 'ENOENT') throw new Error(`glslangValidator failed on control-flow+sampleTexture+normal GLSL:\n${e.stdout?.toString() || e.message}`);
    }
  });
});

// ============================================================================
// 3. GE-015 & GE-019: localPos JSDoc & PathFrame @deprecated + SamplePathFrames
// ============================================================================
describe('Wave 1 GE-015 & GE-019 — Field localPos docs & Geom PathFrame deprecation', () => {
  it('documents localPos coordinate space in types/field.d.ts and marks legacy PathFrame @deprecated in types/geom.d.ts', () => {
    const fieldDts = fs.readFileSync(path.join(ROOT, 'types', 'field.d.ts'), 'utf8');
    assert.match(fieldDts, /skinned model-space[\s\S]{0,120}localPos/i, 'types/field.d.ts documents localPos as mesh/skinned model-space');

    const geomDts = fs.readFileSync(path.join(ROOT, 'types', 'geom.d.ts'), 'utf8');
    assert.match(geomDts, /@deprecated[\s\S]{0,220}export interface PathFrame\b/, 'legacy PathFrame marked @deprecated (retained for 1.x compat)');

    const frames = samplePathFrames([[0, 0, 0], [1, 0, 0], [2, 1, 0]], { smooth: true, subdivisions: 4, up: [0, 1, 0] });
    assert.ok(Array.isArray(frames.positions) && frames.positions.length > 3);
    assert.equal(frames.tangents.length, frames.positions.length);
    assert.equal(frames.normals.length, frames.positions.length);
    assert.equal(frames.binormals.length, frames.positions.length);
    assert.ok(frames.arcLengths instanceof Float64Array);
  });
});

// ============================================================================
// 4. GE-023: geom.validate(mesh, { weldPositions, weldEps })
// ============================================================================
describe('Wave 1 GE-023 — geom.validate position welding for UV-seam split meshes', () => {
  it('distinguishes raw UV-seam splits (weldPositions: false) from welded logical manifold topology (weldPositions: true, weldEps)', () => {
    // Take a closed 24-vertex UV/normal-split box and inject a 1e-5 seam jitter straddling cell boundaries
    const box = geom.bevelBox(1, 1, 1, 0, 0);
    const jitteredPos = new Float32Array(box.positions);
    for (let v = 0; v < box.vertexCount; v++) {
      // Half the face-corner duplicates get a 4e-6 perturbation along x/y/z
      if ((v & 1) === 1) {
        jitteredPos[v * 3] += 4e-6;
        jitteredPos[v * 3 + 1] -= 3e-6;
        jitteredPos[v * 3 + 2] += 2e-6;
      }
    }
    const splitBox = { ...box, positions: jitteredPos };

    // Raw index-buffer mode sees every face seam as an open border edge
    const rawRes = geom.validate(splitBox, { weldPositions: false, requireWatertight: true });
    assert.equal(rawRes.valid, false);
    assert.equal(rawRes.stats.isWatertight, false);
    assert.ok(rawRes.stats.openBorderEdges > 0, `expected open borders without welding, got ${rawRes.stats.openBorderEdges}`);

    // Tight weldEps (1e-7 < 5.38e-6 jitter) must NOT merge drifted vertices
    const tightRes = geom.validate(splitBox, { weldPositions: true, weldEps: 1e-7, requireWatertight: true });
    assert.equal(tightRes.stats.isWatertight, false);
    assert.ok(tightRes.stats.openBorderEdges > 0);

    // Explicit weldEps (2e-5 > 5.38e-6 jitter) stitches every UV-seam duplicate into a watertight manifold!
    const weldedRes = geom.validate(splitBox, { weldPositions: true, weldEps: 2e-5, requireWatertight: true });
    assert.equal(weldedRes.valid, true, `expected welded box valid, got errors: ${weldedRes.errors.join('; ')}`);
    assert.equal(weldedRes.stats.isWatertight, true);
    assert.equal(weldedRes.stats.openBorderEdges, 0);
    assert.equal(weldedRes.stats.nonManifoldEdges, 0);

    // Negative weldEps throws RangeError
    assert.throws(() => geom.validate(splitBox, { weldEps: -1e-4 }), RangeError);
  });
});

// ============================================================================
// 5. GE-002: quatSwingTwist(q, axis, outSwing?, outTwist?)
// ============================================================================
describe('Wave 1 GE-002 — quatSwingTwist general-axis hemisphere-consistent decomposition', () => {
  it('decomposes arbitrary rotations around arbitrary axes into q = swing * twist with hemisphere consistency and 180-deg singularity safety', () => {
    const axes = [
      [0, 1, 0],
      [1, 0, 0],
      [0, 0, 1],
      [1, 2, -3], // non-unit arbitrary axis
      [-0.6, 0.8, 0],
    ];
    for (const rawAxis of axes) {
      const aLen = Math.hypot(rawAxis[0], rawAxis[1], rawAxis[2]);
      const u = [rawAxis[0] / aLen, rawAxis[1] / aLen, rawAxis[2] / aLen];
      // Build an orthogonal swing axis `sAxis`
      const ref = Math.abs(u[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
      const sx = u[1] * ref[2] - u[2] * ref[1];
      const sy = u[2] * ref[0] - u[0] * ref[2];
      const sz = u[0] * ref[1] - u[1] * ref[0];
      const sLen = Math.hypot(sx, sy, sz);
      const sAxis = [sx / sLen, sy / sLen, sz / sLen];

      const qSwingExpected = quatFromAxisAngle(sAxis, 0.85);
      const qTwistExpected = quatFromAxisAngle(u, -1.35);
      const q = quatNormalize(quatMultiply(qSwingExpected, qTwistExpected));

      const outSwing = new Float32Array(4);
      const outTwist = new Float32Array(4);
      const res = quatSwingTwist(q, rawAxis, outSwing, outTwist);
      assert.strictEqual(res.swing, outSwing);
      assert.strictEqual(res.twist, outTwist);

      // Hemisphere consistency
      assert.ok(outSwing[3] >= 0, 'swing.w >= 0');
      assert.ok(outTwist[3] >= 0, 'twist.w >= 0');

      // Exact reconstruction: swing * twist == ±q
      const recomposed = quatMultiply(outSwing, outTwist);
      const sign = recomposed[0] * q[0] + recomposed[1] * q[1] + recomposed[2] * q[2] + recomposed[3] * q[3] < 0 ? -1 : 1;
      nearVec(recomposed, q.map((v) => v * sign), 1e-5, 'swing * twist reconstruction');

      // Swing has 0 component along u; twist vector is parallel to u
      const swingDotU = outSwing[0] * u[0] + outSwing[1] * u[1] + outSwing[2] * u[2];
      near(swingDotU, 0, 1e-6, 'swing orthogonal to axis');
      const crossX = outTwist[1] * u[2] - outTwist[2] * u[1];
      const crossY = outTwist[2] * u[0] - outTwist[0] * u[2];
      const crossZ = outTwist[0] * u[1] - outTwist[1] * u[0];
      near(Math.hypot(crossX, crossY, crossZ), 0, 1e-6, 'twist parallel to axis');

      // Matches ground-truth swing & twist factors!
      nearVec(outSwing, qSwingExpected, 1e-5, 'exact swing factor');
      nearVec(outTwist, qTwistExpected, 1e-5, 'exact twist factor');

      // Antipodal invariance: quatSwingTwist(-q, axis) === quatSwingTwist(q, axis)
      const negQ = [-q[0], -q[1], -q[2], -q[3]];
      const resNeg = quatSwingTwist(negQ, rawAxis);
      nearVec(resNeg.swing, outSwing, 1e-6, 'antipodal swing parity');
      nearVec(resNeg.twist, outTwist, 1e-6, 'antipodal twist parity');
    }

    // Exact Y-axis parity with quatExtractTwistY
    const qArbitrary = quatNormalize([0.25, -0.45, 0.15, 0.84]);
    const yTwist = quatExtractTwistY(qArbitrary);
    const { twist } = quatSwingTwist(qArbitrary, [0, 1, 0]);
    nearVec(twist, yTwist, 1e-6, 'matches quatExtractTwistY on Y');

    // 180-degree orthogonal swing singularity (w == 0, proj == 0): 0 NaNs, exact reconstruction
    const q180X = [1, 0, 0, 0];
    const sing = quatSwingTwist(q180X, [0, 1, 0]);
    assert.ok(sing.swing.every(Number.isFinite) && sing.twist.every(Number.isFinite));
    nearVec(sing.twist, [0, 0, 0, 1], 1e-6, '180-deg singularity twist');
    nearVec(quatMultiply(sing.swing, sing.twist), q180X, 1e-6, '180-deg singularity recomposition');
  });
});

// ============================================================================
// 6. GE-003: CPU skinVertices / skinVerticesLBS CSR >4 weights + cofactor normals + tangents
// ============================================================================
describe('Wave 1 GE-003 — CPU skinVertices / skinVerticesLBS CSR (>4), cofactor normals & deformed tangents', () => {
  it('deforms 8- and 12-bone CSR meshes with exact 3x3 cofactor normals, Gram-Schmidt tangents & mirrored handedness', () => {
    // 12 independent joints with distinct translations, rotations, and non-uniform scales
    const jointDefs = Array.from({ length: 12 }, (_, i) => ({ name: `j${i}`, pos: [0, 0, 0] }));
    const skel = createSkeleton(jointDefs);
    for (let i = 0; i < 12; i++) {
      const ang = (i + 1) * 0.11;
      skel.setJointPose(i, {
        pos: [i * 0.1, -i * 0.05, i * 0.03],
        rot: quatFromAxisAngle([0, 0, 1], ang),
        scale: [2.0, 0.5, 1.0],
      });
    }
    skel.update();

    // Vertex 0: 8 influences (joints 0..7); Vertex 1: 12 influences (joints 0..11)
    const invSqrt2 = Math.SQRT1_2;
    const positions = new Float32Array([0.5, 0.3, -0.2, -0.4, 0.7, 0.1]);
    const normals = new Float32Array([invSqrt2, invSqrt2, 0, 0, invSqrt2, invSqrt2]);
    const tangents = new Float32Array([-invSqrt2, invSqrt2, 0, 1, 1, 0, 0, -1]);
    const skinOffsets = new Uint32Array([0, 8, 20]);
    const skinJointIds = new Uint32Array([
      0, 1, 2, 3, 4, 5, 6, 7,
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    ]);
    const skinJointWeights = new Float32Array([
      0.20, 0.18, 0.15, 0.12, 0.11, 0.10, 0.08, 0.06,
      0.15, 0.13, 0.11, 0.10, 0.09, 0.08, 0.08, 0.07, 0.06, 0.05, 0.04, 0.04,
    ]);

    const res = skel.skinVertices({ positions, normals, tangents, skinOffsets, skinJointIds, skinJointWeights });
    assert.ok(res.tangents instanceof Float32Array && res.tangents.length === 8);

    // Independent analytical oracle for both vertices (blended M -> pos, 3x3 cofactor normal, Gram-Schmidt tangent)
    const jm = skel.jointMatrices;
    for (let v = 0; v < 2; v++) {
      const M = new Float64Array(16);
      for (let k = skinOffsets[v]; k < skinOffsets[v + 1]; k++) {
        const j = skinJointIds[k], w = skinJointWeights[k];
        for (let c = 0; c < 16; c++) M[c] += jm[j * 16 + c] * w;
      }
      const px = positions[v * 3], py = positions[v * 3 + 1], pz = positions[v * 3 + 2];
      const ep = [
        M[0] * px + M[4] * py + M[8] * pz + M[12],
        M[1] * px + M[5] * py + M[9] * pz + M[13],
        M[2] * px + M[6] * py + M[10] * pz + M[14],
      ];
      nearVec(res.positions.subarray(v * 3, v * 3 + 3), ep, 1e-5, `v${v} CSR pos`);

      // 3x3 cofactor of M
      const c0 = [M[5] * M[10] - M[6] * M[9], M[6] * M[8] - M[4] * M[10], M[4] * M[9] - M[5] * M[8]];
      const c1 = [M[9] * M[2] - M[10] * M[1], M[10] * M[0] - M[8] * M[2], M[8] * M[1] - M[9] * M[0]];
      const c2 = [M[1] * M[6] - M[2] * M[5], M[2] * M[4] - M[0] * M[6], M[0] * M[5] - M[1] * M[4]];
      const det = M[0] * c0[0] + M[1] * c0[1] + M[2] * c0[2];
      const sgn = det < 0 ? -1 : 1;
      const nx = normals[v * 3], ny = normals[v * 3 + 1], nz = normals[v * 3 + 2];
      const cn = [
        (c0[0] * nx + c1[0] * ny + c2[0] * nz) * sgn,
        (c0[1] * nx + c1[1] * ny + c2[1] * nz) * sgn,
        (c0[2] * nx + c1[2] * ny + c2[2] * nz) * sgn,
      ];
      const cLen = Math.hypot(...cn);
      const en = cn.map((x) => x / cLen);
      nearVec(res.normals.subarray(v * 3, v * 3 + 3), en, 1e-5, `v${v} CSR cofactor normal`);

      // Tangent must be unit length, orthogonal to deformed normal, and preserve handedness w * sgn
      const outT = res.tangents.subarray(v * 4, v * 4 + 4);
      near(Math.hypot(outT[0], outT[1], outT[2]), 1.0, 1e-5, `v${v} tangent unit length`);
      near(outT[0] * en[0] + outT[1] * en[1] + outT[2] * en[2], 0, 1e-5, `v${v} tangent orthogonal to normal`);
      assert.equal(outT[3], tangents[v * 4 + 3] * sgn, `v${v} tangent handedness`);
    }

    // Mirrored negative scale (-2, 0.5, 1) -> flips tangent handedness w and preserves exact cofactor normal!
    const mirSkel = createSkeleton([{ name: 'root', pos: [0, 0, 0] }]);
    mirSkel.setJointPose(0, { scale: [-2, 0.5, 1] });
    mirSkel.update();
    const mirRes = mirSkel.skinVertices({
      positions: new Float32Array([1, 1, 0]),
      normals: new Float32Array([invSqrt2, invSqrt2, 0]),
      tangents: new Float32Array([0, 0, 1, 1]),
      joints: new Uint16Array([0, 0, 0, 0]),
      weights: new Float32Array([1, 0, 0, 0]),
    });
    // For diag(-2, 0.5, 1): det = -1, cofactor = diag(0.5, -2, -1), detSign = -1 -> (-0.5, 2, 1)*n -> (-0.5, 2, 0)/sqrt(4.25)
    const expLen = Math.hypot(-0.5, 2.0, 0);
    nearVec(mirRes.normals, [-0.5 / expLen, 2.0 / expLen, 0], 1e-5, 'mirrored 4-weight cofactor normal');
    assert.equal(mirRes.tangents[3], -1, 'mirrored scale flips tangent handedness w from +1 to -1');

    // Singular scale (1, 1, 0) with triangle indices -> geometric face normal fallback, 0 NaNs
    const singSkel = createSkeleton([{ name: 'root', pos: [0, 0, 0] }]);
    singSkel.setJointPose(0, { scale: [1, 1, 0] });
    singSkel.update();
    const singRes = singSkel.skinVertices({
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
      indices: new Uint32Array([0, 1, 2]),
      joints: new Uint16Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      weights: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    });
    assert.ok(singRes.normals.every(Number.isFinite), 'singular scale produces 0 NaNs in normals');
    nearVec(singRes.normals.subarray(0, 3), [0, 0, 1], 1e-5, 'singular scale geometric normal fallback');

    // CSR DQS also supports >4 influences + tangents cleanly
    skel.setSkinningMode('dqs');
    const dqsRes = skel.skinVertices({ positions, normals, tangents, skinOffsets, skinJointIds, skinJointWeights });
    assert.ok(dqsRes.positions.every(Number.isFinite));
    assert.ok(dqsRes.tangents.every(Number.isFinite));

    // Strict CSR joint-ID validation throws RangeError on positive-weight OOB joint, while skipping weight === 0 OOB entry
    const outP = new Float32Array(3);
    assert.throws(() => skinVerticesLBS(
      new Float32Array([0, 0, 0]), null, null, null, mirSkel.jointMatrices, outP, null,
      { skinOffsets: new Uint32Array([0, 1]), skinJointIds: new Uint32Array([5]), skinJointWeights: new Float32Array([1.0]) },
    ), RangeError);
    assert.doesNotThrow(() => skinVerticesLBS(
      new Float32Array([0, 0, 0]), null, null, null, mirSkel.jointMatrices, outP, null,
      { skinOffsets: new Uint32Array([0, 2]), skinJointIds: new Uint32Array([0, 99]), skinJointWeights: new Float32Array([1.0, 0.0]) },
    ));
    assert.throws(() => skinVerticesDualQuat(
      new Float32Array([0, 0, 0]), null, null, null, mirSkel.getDualQuatPalette(), outP, null,
      { skinOffsets: new Uint32Array([0, 1]), skinJointIds: new Uint32Array([5]), skinJointWeights: new Float32Array([1.0]) },
    ), RangeError);
  });
});
