import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';

import { createScene, mat4, quatNormalize } from '../src/core/index.mjs';
import { geom, triangulateContours } from '../src/geom/index.mjs';
import { exportGLB, loadGLB } from '../src/gltf/index.mjs';
import { analyzeFieldGraph, defineMaterial, evalGraphCpu } from '../src/field/index.mjs';
import { createSkeleton } from '../src/anim/index.mjs';
import { quatFromAxisAngle, quatRotateVec3 } from '../src/anim/math.mjs';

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

function validateGlslFrag(src) {
  try {
    execFileSync('glslangValidator', ['--stdin', '-S', 'frag'], { input: src, stdio: ['pipe', 'pipe', 'pipe'] });
  } catch (e) {
    if (e?.code !== 'ENOENT') {
      throw new Error(`glslangValidator failed:\n${e.stdout?.toString() || e.message}\n---\n${src}`);
    }
  }
}

// ============================================================================
// 1. GE-018: FieldGraph `vertexScalar` input across WGSL, GLSL, and CPU JS
// ============================================================================
describe('Wave 2 GE-018 — FieldGraph vertexScalar input across pure DAG & control-flow compilers', () => {
  it('evaluates input("vertexScalar") and f.vertexScalar identically across CPU JIT, CSP interpreter, control-flow CPU, WGSL, and GLSL', () => {
    const pureMat = defineMaterial((f) => {
      const s = f.input('vertexScalar').saturate();
      return {
        color: f.mix(f.vec3(0.8, 0.5, 0.4), f.vec3(0.95, 0.3, 0.25), s),
        roughness: f.mix(0.45, 0.2, s),
        normal: f.vec3(s.mul(0.35), s.mul(-0.2), 1.0).normalize(),
      };
    }, { id: 'vscalar_pure' });

    const ctrlMat = defineMaterial((f) => {
      const s = f.Var(f.vertexScalar.saturate(), 's');
      const r = f.Var(0.45, 'r');
      f.If(s.gt(0.0), () => {
        r.assign(f.mix(0.45, 0.2, s));
      });
      return {
        color: f.mix(f.vec3(0.8, 0.5, 0.4), f.vec3(0.95, 0.3, 0.25), s),
        roughness: r,
        normal: f.vec3(s.mul(0.35), s.mul(-0.2), 1.0).normalize(),
      };
    }, { id: 'vscalar_ctrl' });

    const analyzed = analyzeFieldGraph(pureMat.fieldGraph.ast);

    // Numeric parity across default (omitted -> 0), 0.0, 0.35, 1.0, and clamped > 1
    for (const vs of [undefined, 0, 0.35, 1.0, 1.5]) {
      const inp = vs === undefined ? { pos: [0, 0, 0], uv: [0.5, 0.5] } : { pos: [0, 0, 0], uv: [0.5, 0.5], vertexScalar: vs };
      const a = pureMat.fieldGraph.cpu(inp);
      const b = evalGraphCpu(analyzed, inp);
      const c = ctrlMat.fieldGraph.cpu(inp);
      const expectedS = Math.min(1, Math.max(0, vs ?? 0));
      near(a.roughness, 0.45 * (1 - expectedS) + 0.2 * expectedS, 1e-6, `analytical roughness vs=${vs}`);
      near(a.roughness, b.roughness, 1e-6, `JIT vs CSP roughness vs=${vs}`);
      near(a.roughness, c.roughness, 1e-6, `pure vs ctrl roughness vs=${vs}`);
      nearVec(a.color, b.color, 1e-6, `JIT vs CSP color vs=${vs}`);
      nearVec(a.color, c.color, 1e-6, `pure vs ctrl color vs=${vs}`);
      nearVec(a.normal, b.normal, 1e-6, `JIT vs CSP normal vs=${vs}`);
      nearVec(a.normal, c.normal, 1e-6, `pure vs ctrl normal vs=${vs}`);
    }

    // WGSL & GLSL struct declarations include vertexScalar ONLY when used
    for (const [label, m] of [['pure', pureMat], ['ctrl', ctrlMat]]) {
      assert.ok(m.fieldGraph.usedInputs.includes('vertexScalar'), `${label} tracks vertexScalar in usedInputs`);
      assert.ok(m.fieldGraph.wgsl.includes('vertexScalar: f32'), `${label} WGSL declares vertexScalar: f32`);
      assert.ok(m.fieldGraph.glsl.includes('float vertexScalar;'), `${label} GLSL declares float vertexScalar`);

      const glslFrag = `#version 300 es
precision highp float;precision highp int;
out vec4 fc;
${m.fieldGraph.glsl.replace(/^#version\s+300\s+es\s*\n(?:precision\s+\w+\s+\w+;\s*\n)*/m, '')}
void main(){
  G4FieldInput inp = G4FieldInput(vec3(0.0), vec3(0.0, 1.0, 0.0), vec2(0.5), 0.0, 0.0, 1.0, 1.0, vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, 2.0), 0.42);
  G4MaterialOut o = g4_eval_material(inp);
  fc = vec4(o.color + o.normal * 0.01, o.roughness);
}`;
      validateGlslFrag(glslFrag);
    }

    // Classic material NOT referencing vertexScalar keeps lean G4FieldInput
    const plain = defineMaterial(() => ({ color: [0.5, 0.5, 0.5], roughness: 0.5 }));
    assert.ok(!plain.fieldGraph.wgsl.includes('vertexScalar'), 'unused vertexScalar omitted from WGSL G4FieldInput');
    assert.ok(!plain.fieldGraph.glsl.includes('vertexScalar'), 'unused vertexScalar omitted from GLSL G4FieldInput');
  });
});

// ============================================================================
// 2. GE-022: triangulateContours publicly exported from @gelatin/engine/geom
// ============================================================================
describe('Wave 2 GE-022 — triangulateContours public export on @gelatin/engine/geom', () => {
  it('exports triangulateContours flat and on geom namespace and triangulates outer + CW hole accurately', () => {
    assert.equal(typeof triangulateContours, 'function');
    assert.strictEqual(geom.triangulateContours, triangulateContours);

    // Outer 4x4 CCW square (area 16) minus inner 2x2 CW hole (area 4) => exact area 12
    const outer = [[0, 0], [4, 0], [4, 4], [0, 4]];
    const hole = [[1, 1], [1, 3], [3, 3], [3, 1]];
    const pts = [...outer, ...hole];
    const tris = triangulateContours([outer, hole]);

    assert.ok(tris.length > 0 && tris.length % 3 === 0, 'returns flat triangle index list');
    let totalArea = 0;
    for (let i = 0; i < tris.length; i += 3) {
      const a = pts[tris[i]], b = pts[tris[i + 1]], c = pts[tris[i + 2]];
      assert.ok(a && b && c, 'every triangle index is within concatenated contour vertices');
      const area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      assert.ok(area2 > 0, `triangle ${i / 3} must have strictly positive CCW winding (area2=${area2})`);
      totalArea += 0.5 * area2;
    }
    near(totalArea, 12.0, 1e-6, 'triangulated holed square area == 16 - 4');
  });
});

// ============================================================================
// 3. GE-025: glTF 2.0 standard `accessor.sparse` morph export & round-trip
// ============================================================================
describe('Wave 2 GE-025 — glTF 2.0 accessor.sparse morph export & bit-exact round-trip', () => {
  it('emits spec-compliant accessor.sparse for <40% morphs, dense for >=40%, cuts GLB size >4x, and round-trips bit-exact', async () => {
    const vCount = 2000;
    const positions = new Float32Array(vCount * 3);
    const normals = new Float32Array(vCount * 3);
    const uvs = new Float32Array(vCount * 2);
    for (let v = 0; v < vCount; v++) {
      positions[v * 3] = (v % 50) * 0.02;
      positions[v * 3 + 1] = Math.floor(v / 50) * 0.02;
      positions[v * 3 + 2] = 0;
      normals[v * 3 + 2] = 1;
      uvs[v * 2] = (v % 50) / 50;
      uvs[v * 2 + 1] = Math.floor(v / 50) / 40;
    }
    const indices = new Uint32Array([0, 1, 50]);

    // 16 targets: 0..13 sparse (3% = 60 verts), 14 all-zero (0 verts), 15 dense (80% = 1600 verts)
    const morphTargets = [];
    for (let t = 0; t < 16; t++) {
      const pDelta = new Float32Array(vCount * 3);
      const nDelta = new Float32Array(vCount * 3);
      if (t < 14) {
        const start = t * 100;
        for (let k = 0; k < 60; k++) {
          const v = start + k;
          pDelta[v * 3] = (t + 1) * 0.001;
          pDelta[v * 3 + 1] = -0.002 * ((k % 5) + 1);
          pDelta[v * 3 + 2] = 0.003;
          nDelta[v * 3] = 0.05;
          nDelta[v * 3 + 1] = -0.03;
        }
      } else if (t === 15) {
        for (let v = 0; v < 1600; v++) {
          pDelta[v * 3 + 2] = 0.01;
          nDelta[v * 3 + 1] = 0.02;
        }
      }
      morphTargets.push({ name: `blend_${t}`, positions: pDelta, normals: nDelta });
    }

    const mesh = geom.raw({
      positions, normals, uvs, indices, morphTargets,
      morphWeights: new Float32Array(16),
      computeDerivatives: false,
    });
    const scene = createScene('studio');
    scene.add('sparse_rig', mesh, { color: [0.8, 0.7, 0.6] });

    const sparseGlb = exportGLB(scene); // sparseMorphs defaults to true
    const denseGlb = exportGLB(scene, { sparseMorphs: false });

    assert.ok(
      sparseGlb.byteLength * 4 < denseGlb.byteLength,
      `sparse GLB (${sparseGlb.byteLength} B) must be >4x smaller than dense GLB (${denseGlb.byteLength} B)`,
    );

    const json = parseGlbJson(sparseGlb);
    const primTargets = json.meshes[0].primitives[0].targets;
    assert.equal(primTargets.length, 16);
    assert.deepEqual(json.meshes[0].extras?.targetNames, morphTargets.map((t) => t.name));

    // Sparse target 0 (60/2000 = 3%): omitted bufferView, valid sparse, UNSIGNED_BYTE (maxIdx=59 <= 255), min/max includes 0, sparse bufferViews have NO target!
    const acc0Pos = json.accessors[primTargets[0].POSITION];
    assert.equal(acc0Pos.bufferView, undefined, 'sparse accessor omits base bufferView');
    assert.equal(acc0Pos.sparse?.count, 60);
    assert.equal(acc0Pos.sparse.indices.componentType, 5121, 'maxIdx <= 255 uses UNSIGNED_BYTE');
    assert.equal(json.bufferViews[acc0Pos.sparse.indices.bufferView].target, undefined, 'sparse indices bufferView omits target');
    assert.equal(json.bufferViews[acc0Pos.sparse.values.bufferView].target, undefined, 'sparse values bufferView omits target');
    assert.equal(acc0Pos.min[0], 0, 'sparse POSITION min includes implicit 0');
    assert.ok(acc0Pos.max[0] > 0 && acc0Pos.min[1] < 0);

    // Sparse target 5 (start=500, maxIdx=559 > 255): uses UNSIGNED_SHORT (5123)
    const acc5Pos = json.accessors[primTargets[5].POSITION];
    assert.equal(acc5Pos.sparse?.count, 60);
    assert.equal(acc5Pos.sparse.indices.componentType, 5123, '255 < maxIdx <= 65535 uses UNSIGNED_SHORT');

    // All-zero target 14: omits BOTH bufferView and sparse (glTF 2.0 spec forbids sparse.count === 0)
    const acc14Pos = json.accessors[primTargets[14].POSITION];
    assert.equal(acc14Pos.bufferView, undefined);
    assert.equal(acc14Pos.sparse, undefined);
    assert.deepEqual(acc14Pos.min, [0, 0, 0]);
    assert.deepEqual(acc14Pos.max, [0, 0, 0]);

    // Dense target 15 (1600/2000 = 80% >= 40%): stays dense with bufferView and no sparse
    const acc15Pos = json.accessors[primTargets[15].POSITION];
    assert.notEqual(acc15Pos.bufferView, undefined);
    assert.equal(acc15Pos.sparse, undefined);

    // Dense opt-out (`sparseMorphs: false`) emits dense bufferViews for all targets
    const denseJson = parseGlbJson(denseGlb);
    for (let t = 0; t < 16; t++) {
      const a = denseJson.accessors[denseJson.meshes[0].primitives[0].targets[t].POSITION];
      assert.notEqual(a.bufferView, undefined);
      assert.equal(a.sparse, undefined);
    }

    // Bit-exact round-trip through loadGLB!
    const reloaded = await loadGLB(sparseGlb);
    const rm = reloaded.scene.objects[0].mesh;
    assert.equal(rm.morphTargets.length, 16);
    assert.deepEqual(rm.morphTargets.map((t) => t.name), morphTargets.map((t) => t.name));
    for (let t = 0; t < 16; t++) {
      assert.deepEqual(rm.morphTargets[t].positions, morphTargets[t].positions, `target ${t} positions bit-exact`);
      assert.deepEqual(rm.morphTargets[t].normals, morphTargets[t].normals, `target ${t} normals bit-exact`);
    }
  });

  it('uses UNSIGNED_INT sparse indices cleanly when sparse vertex index exceeds 65535 and round-trips through loadGLB', async () => {
    const vCount = 66000;
    const positions = new Float32Array(vCount * 3);
    positions[0] = 0; positions[3] = 1; positions[7] = 1;
    const pDelta = new Float32Array(vCount * 3);
    pDelta[65999 * 3] = 0.125;
    pDelta[65999 * 3 + 1] = -0.25;
    pDelta[65999 * 3 + 2] = 0.5;
    const mesh = geom.raw({
      positions,
      normals: new Float32Array(vCount * 3).fill(0),
      uvs: new Float32Array(vCount * 2),
      indices: new Uint32Array([0, 1, 2]),
      morphTargets: [{ name: 'high_vert', positions: pDelta }],
      computeDerivatives: false,
    });
    const glb = exportGLB({ objects: [{ id: 'hi', mesh }] });
    const json = parseGlbJson(glb);
    const acc = json.accessors[json.meshes[0].primitives[0].targets[0].POSITION];
    assert.equal(acc.sparse?.count, 1);
    assert.equal(acc.sparse.indices.componentType, 5125, 'maxIdx > 65535 uses UNSIGNED_INT');

    const reloaded = await loadGLB(glb);
    const out = reloaded.scene.objects[0].mesh.morphTargets[0].positions;
    nearVec(out.subarray(65999 * 3, 65999 * 3 + 3), [0.125, -0.25, 0.5], 1e-7, 'high sparse vertex round-trip');
    near(out[0], 0, 1e-7, 'untouched vertex remains 0');
  });
});

// ============================================================================
// 4. GE-012: defineMaterial({ normal }) tangent-space pore normal rotates accurately with deformed worldTan
// ============================================================================
describe('Wave 2 GE-012 — defineMaterial({ normal }) pore normal rotation under joint rotation & non-uniform/mirrored scale', () => {
  function applyTangentSpaceNormal(N, T4, tsN) {
    // Re-orthogonalize T against N, build B = cross(N, T) * T4.w (glTF / WebGPU / WebGL2 convention)
    const dotTN = T4[0] * N[0] + T4[1] * N[1] + T4[2] * N[2];
    const tx = T4[0] - N[0] * dotTN, ty = T4[1] - N[1] * dotTN, tz = T4[2] - N[2] * dotTN;
    const tLen = Math.hypot(tx, ty, tz);
    const T = [tx / tLen, ty / tLen, tz / tLen];
    const w = T4[3] < 0 ? -1 : 1;
    const B = [
      (N[1] * T[2] - N[2] * T[1]) * w,
      (N[2] * T[0] - N[0] * T[2]) * w,
      (N[0] * T[1] - N[1] * T[0]) * w,
    ];
    const wx = T[0] * tsN[0] + B[0] * tsN[1] + N[0] * tsN[2];
    const wy = T[1] * tsN[0] + B[1] * tsN[1] + N[1] * tsN[2];
    const wz = T[2] * tsN[0] + B[2] * tsN[1] + N[2] * tsN[2];
    const wl = Math.hypot(wx, wy, wz);
    return [wx / wl, wy / wl, wz / wl];
  }

  it('rotates tangent-space pore normal rigidly under arbitrary 3D joint rotation and stays Gram-Schmidt exact under non-uniform & mirrored scales', () => {
    // Spatially-varying tangent-space pore detail normal via defineMaterial({ normal })
    const poreMat = defineMaterial((f) => ({
      color: [0.85, 0.62, 0.52],
      roughness: 0.35,
      normal: f.vec3(
        f.sin(f.uv.x.mul(10.0)).mul(0.35),
        f.cos(f.uv.y.mul(10.0)).mul(-0.25),
        0.9,
      ).normalize(),
    }), { id: 'pore_detail_mat' });

    const uv = [0.23, 0.67];
    const tsNormal = poreMat.fieldGraph.cpu({ uv, pos: [0, 0, 0], normal: [0, 0, 1] }).normal;
    near(Math.hypot(...tsNormal), 1.0, 1e-6, 'pore tangent-space normal is unit length');
    assert.ok(Math.abs(tsNormal[0]) > 0.1 && Math.abs(tsNormal[1]) > 0.1, 'pore normal has non-trivial X and Y detail');

    const restMesh = {
      positions: new Float32Array([0.1, 0.2, 0.0]),
      normals: new Float32Array([0, 0, 1]),
      tangents: new Float32Array([1, 0, 0, 1]),
      joints: new Uint16Array([0, 0, 0, 0]),
      weights: new Float32Array([1, 0, 0, 0]),
    };

    // Rest world-space perturbed pore normal (T=+X, B=+Y, N=+Z -> world pore normal === tsNormal)
    const restWorldPore = applyTangentSpaceNormal(restMesh.normals, restMesh.tangents, tsNormal);
    nearVec(restWorldPore, tsNormal, 1e-6, 'rest world pore normal matches tangent-space normal');

    // Case A: Rigid 3D rotation around arbitrary axis [0.3, 0.8, -0.5] by 1.15 rad
    const rotQ = quatFromAxisAngle([0.3, 0.8, -0.5], 1.15);
    const skelRot = createSkeleton([{ name: 'head', pos: [0, 0, 0] }]);
    skelRot.setJointPose(0, { rot: rotQ });
    skelRot.update();
    const defRot = skelRot.skinVertices(restMesh);
    const deformedWorldPore = applyTangentSpaceNormal(defRot.normals, defRot.tangents, tsNormal);
    const expectedRotatedPore = quatRotateVec3(rotQ, restWorldPore);
    nearVec(deformedWorldPore, expectedRotatedPore, 1e-5, 'pore normal rotates rigidly with deformed worldTan + normal');

    // Case B: Non-uniform scale (2.0, 0.5, 1.0) + 3D rotation -> verify exact Gram-Schmidt TBN & non-degenerate pore perturbation
    const skelScale = createSkeleton([{ name: 'head', pos: [0, 0, 0] }]);
    skelScale.setJointPose(0, { rot: rotQ, scale: [2.0, 0.5, 1.0] });
    skelScale.update();
    const defScale = skelScale.skinVertices(restMesh);
    const M = skelScale.jointMatrices;
    // Independent analytical TBN from M: N = normalize(cof(M) * n), T = normalize(gramSchmidt(M * t, N))
    const c0 = [M[5] * M[10] - M[6] * M[9], M[6] * M[8] - M[4] * M[10], M[4] * M[9] - M[5] * M[8]];
    const c1 = [M[9] * M[2] - M[10] * M[1], M[10] * M[0] - M[8] * M[2], M[8] * M[1] - M[9] * M[0]];
    const c2 = [M[1] * M[6] - M[2] * M[5], M[2] * M[4] - M[0] * M[6], M[0] * M[5] - M[1] * M[4]];
    const nLen = Math.hypot(...c2);
    const anaN = c2.map((v) => v / nLen);
    const linT = [M[0], M[1], M[2]];
    const dTN = linT[0] * anaN[0] + linT[1] * anaN[1] + linT[2] * anaN[2];
    const orthT = [linT[0] - anaN[0] * dTN, linT[1] - anaN[1] * dTN, linT[2] - anaN[2] * dTN];
    const tLen = Math.hypot(...orthT);
    const anaT4 = [orthT[0] / tLen, orthT[1] / tLen, orthT[2] / tLen, 1];
    nearVec(defScale.normals, anaN, 1e-5, 'non-uniform cofactor normal');
    nearVec(defScale.tangents, anaT4, 1e-5, 'non-uniform Gram-Schmidt worldTan');
    const scaledPore = applyTangentSpaceNormal(defScale.normals, defScale.tangents, tsNormal);
    const expectedScaledPore = applyTangentSpaceNormal(anaN, anaT4, tsNormal);
    nearVec(scaledPore, expectedScaledPore, 1e-5, 'non-uniform scaled pore world normal matches analytical TBN');
    // Perturbed normal must retain exact tangent-space elevation angle dot(scaledPore, anaN) === tsNormal.z!
    const dotWithN = scaledPore[0] * anaN[0] + scaledPore[1] * anaN[1] + scaledPore[2] * anaN[2];
    near(dotWithN, tsNormal[2], 1e-5, 'pore detail preserves exact elevation angle around cofactor normal');

    // Case C: Mirrored negative scale (-2.0, 0.5, 1.0) -> handedness w flips to -1 so bitangent stays +Y!
    const skelMir = createSkeleton([{ name: 'head', pos: [0, 0, 0] }]);
    skelMir.setJointPose(0, { scale: [-2.0, 0.5, 1.0] });
    skelMir.update();
    const defMir = skelMir.skinVertices(restMesh);
    assert.equal(defMir.tangents[3], -1, 'mirrored scale flips tangent handedness w');
    // Under diag(-2, 0.5, 1): N = (0,0,1), T = (-1,0,0), w = -1 => B = cross((0,0,1),(-1,0,0))*(-1) = (0,-1,0)*(-1) = (0,+1,0)!
    const mirPore = applyTangentSpaceNormal(defMir.normals, defMir.tangents, tsNormal);
    nearVec(mirPore, [-tsNormal[0], tsNormal[1], tsNormal[2]], 1e-5, 'mirrored scale flips T.x while preserving B.y via handedness w');
  });
});
