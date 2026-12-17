// Gelatin v1.6.1 Wave A — Lane A3 permanent regression tests:
// - GE-134: O(N) memoization across defineMaterial (`hasVInput` WeakSet + array traversal,
//           `evalExprCpuDual`, `evalExprInterval`, `evalGraphCpu`, WGSL/GLSL/JS emitters)
//           proving 30-deep doubling chains build & evaluate in < 50 ms on ALL paths.
// - GE-120: `geom.mergeMeshes()` preserves 4-wide `tangents` (with Lengyel/MikkTSpace fallback
//           for tangent-less siblings) and `groups` (offsetting `start`/`firstIndex`, preserving
//           metadata, and synthesizing default groups for ungrouped siblings).
// - GE-014: Analytical height-bump AD never silently drops spatially-varying non-`pos` inputs
//           (`uv`, `localPos`, `uv1`, `curvature`, `cavity`, `thickness`, `normal`, `tangent`,
//           `vertexScalar`, `viewDir`) when mixed with `pos`; falls back cleanly to screen-space
//           Mikkelsen surface gradients (`dpdx/dpdy(fo.height)`).

import test from 'node:test';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { defineMaterial, analyzeFieldGraph, evalGraphCpu } from '../src/field/index.mjs';
import { buildCustomFieldPbrWgsl } from '../src/gpu/extra-shaders.mjs';
import { geom } from '../src/geom/index.mjs';

const POW2_30 = 2 ** 30;

// =========================================================================
// GE-134: Exponential defineMaterial memoization & array vinput routing
// =========================================================================

test('GE-134: array channels containing vinput (vertexColor, instanceId, prevTime) route cleanly without throwing', () => {
  const mat = defineMaterial((c) => ({
    color: [c.vertexColor.x, 0.5, 0.5],
    roughness: 0.4,
  }), { id: 'ge134_vcol_arr' });

  assert.ok(mat.fieldGraph.wgsl.includes('vertexColor'), 'WGSL reads vertexColor');
  assert.ok(mat.fieldGraph.wgsl.includes('vCol: vec4<f32>'), 'WGSL G4FieldInput includes vCol');
  assert.ok(mat.fieldGraph.glsl.includes('vertexColor'), 'GLSL reads vertexColor');
  assert.ok(mat.fieldGraph.glsl.includes('vec4 vCol;'), 'GLSL G4FieldInput includes vCol');
  const s = mat.fieldGraph.cpu({ vertexColor: [0.25, 0.8, 0.9, 1.0] });
  assert.ok(Math.abs(s.color[0] - 0.25) < 1e-6);
  assert.ok(Math.abs(s.color[1] - 0.5) < 1e-6);
  assert.ok(Math.abs(s.color[2] - 0.5) < 1e-6);

  const mat2 = defineMaterial((c) => ({
    color: [c.instanceId.mul(0.1), c.prevTime.mul(0.2), 0.3],
  }), { id: 'ge134_inst_prev_arr' });
  const s2 = mat2.fieldGraph.cpu({ instanceId: 3, prevTime: 2.0 });
  assert.ok(Math.abs(s2.color[0] - 0.3) < 1e-6);
  assert.ok(Math.abs(s2.color[1] - 0.4) < 1e-6);
  assert.ok(Math.abs(s2.color[2] - 0.3) < 1e-6);
});

test('GE-134: 30-deep doubling chain builds & evaluates in < 50 ms on pure DAG, height AD, vertexColor, Var/control-flow, and positionOffset paths', () => {
  // 1. Pure DAG path (color + height analytical AD)
  const t0 = performance.now();
  const matDag = defineMaterial((f) => {
    let x = f.pos.x.mul(1e-9);
    for (let i = 0; i < 30; i++) x = x.add(x);
    return { color: [x, 0.5, 0.25], height: x, roughness: 0.4 };
  }, { id: 'ge134_dag30' });
  const sampleDag = matDag.fieldGraph.cpu({ pos: [0.5, 0, 0] });
  const interpDag = evalGraphCpu(analyzeFieldGraph(matDag.fieldGraph.ast), { pos: [0.5, 0, 0] });
  const dtDag = performance.now() - t0;

  assert.ok(dtDag < 50, `Pure DAG 30-deep doubling took ${dtDag.toFixed(2)} ms (must be < 50 ms)`);
  const wantDag = 0.5 * 1e-9 * POW2_30;
  assert.ok(Math.abs(sampleDag.color[0] - wantDag) < 1e-6, `got ${sampleDag.color[0]}, want ${wantDag}`);
  assert.ok(Math.abs(interpDag.color[0] - wantDag) < 1e-6);
  assert.equal(matDag.fieldGraph.hasAnalyticalHeightGrad, true);
  assert.ok(matDag.fieldGraph.wgsl.length < 12000, `WGSL must stay O(N), got ${matDag.fieldGraph.wgsl.length} chars`);
  assert.ok(matDag.fieldGraph.glsl.length < 12000, `GLSL must stay O(N), got ${matDag.fieldGraph.glsl.length} chars`);

  // 2. vertexColor array path (vinput + control-flow surface compiler)
  const t1 = performance.now();
  const matVcol = defineMaterial((f) => {
    let x = f.vertexColor.x.mul(1e-9);
    for (let i = 0; i < 30; i++) x = x.add(x);
    return { color: [x, 0.5, 0.5] };
  }, { id: 'ge134_vcol30' });
  const sampleVcol = matVcol.fieldGraph.cpu({ vertexColor: [0.75, 0, 0, 1] });
  const dtVcol = performance.now() - t1;

  assert.ok(dtVcol < 50, `vertexColor 30-deep doubling took ${dtVcol.toFixed(2)} ms (must be < 50 ms)`);
  const wantVcol = 0.75 * 1e-9 * POW2_30;
  assert.ok(Math.abs(sampleVcol.color[0] - wantVcol) < 1e-6, `got ${sampleVcol.color[0]}, want ${wantVcol}`);
  assert.ok(matVcol.fieldGraph.wgsl.length < 12000, `vcol WGSL must stay O(N), got ${matVcol.fieldGraph.wgsl.length} chars`);

  // 3. Var + If + Loop control-flow path
  const t2 = performance.now();
  const matCf = defineMaterial((f) => {
    const acc = f.Var(f.float(1e-9));
    f.If(f.pos.x.gt(0), () => {
      let x = acc.read();
      for (let i = 0; i < 30; i++) x = x.add(x);
      acc.assign(x);
    });
    return { color: [acc, 0.2, 0.3], emissive: [acc, 0.0, 0.0] };
  }, { id: 'ge134_cf30' });
  const sampleCf = matCf.fieldGraph.cpu({ pos: [1, 0, 0] });
  const dtCf = performance.now() - t2;

  assert.ok(dtCf < 50, `Var/If control-flow 30-deep doubling took ${dtCf.toFixed(2)} ms (must be < 50 ms)`);
  const wantCf = 1e-9 * POW2_30;
  assert.ok(Math.abs(sampleCf.color[0] - wantCf) < 1e-6, `got ${sampleCf.color[0]}, want ${wantCf}`);
  assert.ok(Math.abs(sampleCf.emissive[0] - wantCf) < 1e-6);

  // 4. Vertex displacement path (exercises evalExprInterval + evalExprCpuDual wantAd=true!)
  const t3 = performance.now();
  const matVtx = defineMaterial((f) => {
    let x = f.pos.x.sin().mul(1e-10);
    for (let i = 0; i < 30; i++) x = x.add(x);
    return {
      positionOffset: f.vec3(0, x, 0),
      color: [0.5, 0.6, 0.7],
    };
  }, { id: 'ge134_vtx30' });
  const vtxOut = matVtx.fieldGraph.evalVertexCpu({ pos: [0.5, 0, 0], normal: [0, 1, 0] });
  const dtVtx = performance.now() - t3;

  assert.ok(dtVtx < 50, `Vertex positionOffset 30-deep doubling took ${dtVtx.toFixed(2)} ms (must be < 50 ms)`);
  const wantY = Math.sin(0.5) * 1e-10 * POW2_30;
  const wantDyDx = Math.cos(0.5) * 1e-10 * POW2_30;
  assert.ok(Math.abs(vtxOut.positionOffset[1] - wantY) < 1e-6);
  assert.ok(Math.abs(vtxOut.jacobianOffsetRows[1][0] - wantDyDx) < 1e-6, `AD dy/dx got ${vtxOut.jacobianOffsetRows[1][0]}, want ${wantDyDx}`);
  assert.ok(Number.isFinite(matVtx.fieldGraph.maxDisplacement) && matVtx.fieldGraph.maxDisplacement > 0.1);
});

test('GE-134: memoization preserves Var mutations across statements and avoids cross-channel array aliasing', () => {
  const mat = defineMaterial((f) => {
    const v = f.Var(f.pos.x);
    const doubled = v.add(v);
    v.assign(doubled);
    v.assign(doubled); // must evaluate with updated v, NOT stale memo from first assign!
    const sharedRgb = f.vec3(v, 0.25, 0.5);
    return { color: sharedRgb, emissive: sharedRgb };
  }, { id: 'ge134_var_mutation' });

  const s = mat.fieldGraph.cpu({ pos: [0.2, 0, 0] });
  assert.ok(Math.abs(s.color[0] - 0.8) < 1e-6, `expected 4 * 0.2 = 0.8, got ${s.color[0]}`);
  s.color[0] = 999;
  assert.ok(Math.abs(s.emissive[0] - 0.8) < 1e-6, 'shared output channels must not alias mutable arrays');
});

// =========================================================================
// GE-120: mergeMeshes preserves tangents and groups
// =========================================================================

test('GE-120: mergeMeshes preserves 4-wide tangents and synthesizes orthonormal fallback tangents for tangent-less siblings', () => {
  // Mesh A: explicit tangents on a triangle
  const meshA = geom.raw({
    positions: [0, 0, 0, 1, 0, 0, 0, 0, -1],
    normals: [0, 1, 0, 0, 1, 0, 0, 1, 0],
    uvs: [0, 0, 1, 0, 0, 1],
    tangents: [1, 0, 0, -1, 1, 0, 0, -1, 1, 0, 0, -1],
    indices: [0, 1, 2],
  });
  // Mesh B: XZ plane facing +Y with UV (u=x, v=z), NO tangents
  const meshB = geom.raw({
    positions: [0, 0, 0, 0, 0, 1, 1, 0, 0],
    normals: [0, 1, 0, 0, 1, 0, 0, 1, 0],
    uvs: [0, 0, 0, 1, 1, 0],
    indices: [0, 1, 2],
  });
  // Mesh C: degenerate UVs (all 0,0), NO tangents
  const meshC = geom.raw({
    positions: [2, 0, 0, 2, 0, 1, 3, 0, 0],
    normals: [0, 1, 0, 0, 1, 0, 0, 1, 0],
    uvs: [0, 0, 0, 0, 0, 0],
    indices: [0, 1, 2],
  });

  const merged = geom.mergeMeshes([meshA, meshB, meshC]);
  assert.ok(merged.tangents instanceof Float32Array, 'merged.tangents must be Float32Array');
  assert.equal(merged.tangents.length, merged.vertexCount * 4);

  // Mesh A tangents preserved verbatim
  assert.deepEqual(merged.tangents.slice(0, 12), meshA.tangents);

  // Mesh B tangents: T = (+1, 0, 0), B = cross(N, T) * w = (0, 0, -1) * (-1) = (0, 0, +1) = dP/dv
  for (let v = 3; v < 6; v++) {
    const o = v * 4;
    assert.ok(Math.abs(merged.tangents[o] - 1) < 1e-5, `meshB T.x=${merged.tangents[o]}`);
    assert.ok(Math.abs(merged.tangents[o + 1]) < 1e-5, `meshB T.y=${merged.tangents[o + 1]}`);
    assert.ok(Math.abs(merged.tangents[o + 2]) < 1e-5, `meshB T.z=${merged.tangents[o + 2]}`);
    assert.equal(merged.tangents[o + 3], -1, 'meshB handedness w matches B = cross(N, T) * w');
  }

  // Mesh C degenerate-UV fallback: unit length, orthogonal to N=(0,1,0), finite, w=+1
  for (let v = 6; v < 9; v++) {
    const o = v * 4;
    const tx = merged.tangents[o], ty = merged.tangents[o + 1], tz = merged.tangents[o + 2], tw = merged.tangents[o + 3];
    assert.ok(Number.isFinite(tx) && Number.isFinite(ty) && Number.isFinite(tz) && Number.isFinite(tw));
    assert.ok(Math.abs(Math.hypot(tx, ty, tz) - 1) < 1e-5, 'fallback tangent must be unit length');
    assert.ok(Math.abs(ty) < 1e-5, 'fallback tangent must be orthogonal to normal (0,1,0)');
    assert.equal(tw, 1);
  }

  // No tangents on any input -> no tangents added
  const noTan = geom.mergeMeshes([meshB, meshC]);
  assert.equal(noTan.tangents, undefined);
});

test('GE-120: mergeMeshes preserves groups (offsetting start/firstIndex & metadata) and synthesizes default groups for ungrouped siblings', () => {
  const matAccent = { color: [0.9, 0.2, 0.1], roughness: 0.3 };
  const plain0 = geom.plane(1, 1, 1, 1); // 6 indices, ungrouped
  const box1 = geom.bevelBox(1, 1, 1, 0); // 36 indices
  const grouped1 = {
    ...box1,
    groups: [
      { start: 0, count: 18, materialIndex: 0, id: 'box_a', name: 'Box A', pickId: 101 },
      { firstIndex: 18, count: 18, material: matAccent, id: 'box_b', pickId: 102 },
    ],
  };
  const plain2 = geom.plane(2, 2, 1, 1); // 6 indices, ungrouped

  const merged = geom.mergeMeshes([plain0, grouped1, plain2]);
  assert.ok(Array.isArray(merged.groups), 'merged.groups must exist');
  assert.equal(merged.groups.length, 4);

  // 0: default group synthesized for ungrouped plain0
  assert.deepEqual(merged.groups[0], { start: 0, count: plain0.indexCount });

  // 1: first group of grouped1 shifted by plain0.indexCount (6)
  assert.equal(merged.groups[1].start, 6);
  assert.equal(merged.groups[1].count, 18);
  assert.equal(merged.groups[1].materialIndex, 0);
  assert.equal(merged.groups[1].id, 'box_a');
  assert.equal(merged.groups[1].name, 'Box A');
  assert.equal(merged.groups[1].pickId, 101);

  // 2: second group of grouped1 (with firstIndex) has BOTH start and firstIndex shifted to 6 + 18 = 24
  assert.equal(merged.groups[2].start, 24);
  assert.equal(merged.groups[2].firstIndex, 24);
  assert.equal(merged.groups[2].count, 18);
  assert.equal(merged.groups[2].material, matAccent, 'material reference preserved');
  assert.equal(merged.groups[2].id, 'box_b');
  assert.equal(merged.groups[2].pickId, 102);

  // 3: default group synthesized for ungrouped plain2 at 6 + 36 = 42
  assert.deepEqual(merged.groups[3], { start: 42, count: plain2.indexCount });

  // Sum of counts covers exact indexCount with zero gaps
  const totalCount = merged.groups.reduce((s, g) => s + g.count, 0);
  assert.equal(totalCount, merged.indexCount);

  // Ungrouped inputs do not gain a groups property
  const noGroups = geom.mergeMeshes([plain0, plain2]);
  assert.equal(noGroups.groups, undefined);
});

// =========================================================================
// GE-014: Height-bump non-pos derivative safety
// =========================================================================

test('GE-014: height mixing pos with uv/localPos or other spatially-varying inputs never drops detail (falls back to screen-space gradient)', () => {
  // Pure pos + spatially-constant inputs (time, cameraPos, uniform) keep analytical AD
  const purePos = defineMaterial(({ pos, uv, time, cameraPos, uniform, fbm, sin }) => ({
    color: [uv.x, uv.y, 0.5], // uv in color ONLY must NOT disable height AD!
    height: fbm(pos.mul(uniform('scale', 2.0)), 3).add(sin(pos.x.add(time)).mul(cameraPos.y.add(1.0))),
  }), { id: 'ge014_pure_pos' });
  assert.equal(purePos.fieldGraph.hasAnalyticalHeightGrad, true);
  assert.equal(purePos.fieldGraph.heightGradFn, 'g4_eval_material_height_grad');

  // Mixed pos + spatially-varying non-pos inputs in height MUST fall back cleanly
  const mixedCases = [
    ['pos+uv', ({ pos, uv, fbm, sin }) => fbm(pos.mul(2.0), 3).mul(0.01).add(sin(uv.x.mul(50.0)).mul(0.02))],
    ['pos+localPos', ({ pos, localPos, sin }) => sin(pos.x.mul(2.0)).mul(0.01).add(sin(localPos.y.mul(20.0)).mul(0.02))],
    ['pos+uv1', ({ pos, uv1, sin }) => sin(pos.x).add(sin(uv1.y.mul(10.0)))],
    ['pos+curvature', ({ pos, curvature, sin }) => sin(pos.x).mul(0.01).add(curvature.mul(0.02))],
    ['pos+cavity', ({ pos, cavity, sin }) => sin(pos.x).mul(0.01).add(cavity.mul(0.02))],
    ['pos+thickness', ({ pos, thickness, sin }) => sin(pos.x).mul(0.01).add(thickness.mul(0.02))],
    ['pos+normal', ({ pos, normal, sin }) => sin(pos.x).mul(0.01).add(normal.y.mul(0.02))],
    ['pos+tangent', ({ pos, tangent, sin }) => sin(pos.x).mul(0.01).add(tangent.x.mul(0.02))],
    ['pos+vertexScalar', ({ pos, vertexScalar, sin }) => sin(pos.x).mul(0.01).add(vertexScalar.mul(0.02))],
    ['pos+viewDir', ({ pos, viewDir, sin }) => sin(pos.x).mul(0.01).add(viewDir.z.mul(0.02))],
  ];

  for (const [label, heightFn] of mixedCases) {
    const mat = defineMaterial((ctx) => ({
      color: [0.6, 0.5, 0.4],
      height: heightFn(ctx),
    }), { id: `ge014_${label}` });
    assert.equal(mat.fieldGraph.hasAnalyticalHeightGrad, false, `${label}: must NOT emit partial d/dpos-only height_grad`);
    assert.equal(mat.fieldGraph.heightGradFn, null, `${label}: heightGradFn must be null`);
    assert.doesNotMatch(mat.fieldGraph.wgsl, /_height_grad\(/, `${label}: WGSL must not emit _height_grad`);

    // Verify buildCustomFieldPbrWgsl routes to screen-space dpdx/dpdy(fo.height) covering ALL terms
    const pbrWgsl = buildCustomFieldPbrWgsl(mat.fieldGraph.wgsl, 'mesh', {
      hasAnalyticalHeightGrad: mat.fieldGraph.hasAnalyticalHeightGrad,
      heightGradFn: mat.fieldGraph.heightGradFn,
    });
    assert.ok(pbrWgsl.includes('dpdx(fo.height)'), `${label}: GPU shader must use screen-space dpdx(fo.height)`);
    assert.ok(pbrWgsl.includes('dpdy(fo.height)'), `${label}: GPU shader must use screen-space dpdy(fo.height)`);
  }
});
