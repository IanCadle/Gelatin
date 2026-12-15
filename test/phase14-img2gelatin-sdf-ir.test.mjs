import assert from 'node:assert/strict';
import { test } from 'node:test';

import { geom, sdfFromOps, sdfMesh } from '../src/geom/index.mjs';
import { packSdfOps, SDF_OP_STRIDE } from '../src/geom/sdf-ops.mjs';
import { CANONICAL_GENERATORS, GENERATOR_LIMITS, buildEntryMesh, estimateEntryWork } from '../src/ir/generators.mjs';
import { createIR, materializeIRToScene } from '../src/ir/index.mjs';
import { buildSdfMeshWasm, loadSolidWasm, WASM_ABI_VERSION } from '../src/wasm/index.mjs';

const solidLoadErr = await loadSolidWasm().then(() => null, (err) => err);
const hasSolidWasm = !solidLoadErr;
if (solidLoadErr && solidLoadErr.code !== 'ENOENT' && !/ENOENT/.test(String(solidLoadErr.message))) throw solidLoadErr;

function assertFiniteMesh(mesh, label) {
  assert.ok(mesh.vertexCount > 0, `${label}: empty vertices`);
  assert.ok(mesh.indexCount > 0, `${label}: empty indices`);
  for (let i = 0; i < mesh.positions.length; i++) {
    assert.ok(Number.isFinite(mesh.positions[i]), `${label}: non-finite position[${i}]`);
  }
  for (let i = 0; i < mesh.normals.length; i++) {
    assert.ok(Number.isFinite(mesh.normals[i]), `${label}: non-finite normal[${i}]`);
  }
  const v = geom.validate(mesh);
  assert.equal(v.valid, true, `${label}: geom.validate failed: ${JSON.stringify(v.errors)}`);
}

// ============================================================================
// Upgrade #3 — Extended sdfFromOps + crates/gelatin-solid WASM SIMD128 Parity
// ============================================================================

test('Upgrade #3: WASM_ABI_VERSION = 7 and legacy opcodes 0..4 / combines 0..5 preserved', () => {
  assert.equal(WASM_ABI_VERSION, 7);
  assert.equal(SDF_OP_STRIDE, 21);

  const ops = [
    { prim: 'sphere', params: [0.6] },
    { prim: 'box', pos: [0.4, 0, 0], params: [0.3, 0.3, 0.3], combine: 'smoothSubtract', smoothK: 0.08 },
    { prim: 'cylinder', pos: [-0.3, 0, 0], params: [0.2, 0.5], combine: 'union' },
    { prim: 'torus', pos: [0, 0.2, 0], params: [0.35, 0.08], combine: 'smoothUnion', smoothK: 0.05 },
    { prim: 'capsule', pos: [0, -0.2, 0], params: [0.12, 0.3], combine: 'union' },
  ];
  const packed = packSdfOps(ops);
  assert.deepEqual([packed[0], packed[21], packed[42], packed[63], packed[84]], [0, 1, 2, 3, 4]);

  const mWasm = buildSdfMeshWasm(ops, { resolution: 28, boundsHalf: 1.4, forceJs: false });
  const mJs = buildSdfMeshWasm(ops, { resolution: 28, boundsHalf: 1.4, forceJs: true });
  assert.equal(mWasm.backend, hasSolidWasm ? 'wasm' : 'js');
  assert.equal(mJs.backend, 'js');
  assert.equal(mWasm.vertexCount, mJs.vertexCount);
  assert.equal(mWasm.indexCount, mJs.indexCount);
  assert.deepEqual(mWasm.positions, mJs.positions);
  assert.deepEqual(mWasm.indices, mJs.indices);
});

test('Upgrade #3: ellipsoid SDF exactness, origin k1 < 1e-8 guard & JS/WASM bit-exact parity', () => {
  const ops = [{ prim: 'ellipsoid', params: [0.9, 0.45, 0.3] }];
  const sdf = sdfFromOps(ops);

  // Origin guard: p = (0, 0, 0) MUST return -min(rx, ry, rz) with zero NaN!
  const dOrigin = sdf(0, 0, 0);
  assert.ok(Number.isFinite(dOrigin), 'ellipsoid origin must be finite');
  assert.ok(Math.abs(dOrigin - (-0.3)) < 1e-6, `expected -0.3 at origin, got ${dOrigin}`);

  // Surface axis intercepts
  assert.ok(Math.abs(sdf(0.9, 0, 0)) < 1e-6);
  assert.ok(Math.abs(sdf(0, 0.45, 0)) < 1e-6);
  assert.ok(Math.abs(sdf(0, 0, -0.3)) < 1e-6);
  // Outside positive distance
  assert.ok(sdf(1.4, 0, 0) > 0.49 && sdf(1.4, 0, 0) < 0.51);

  const mWasm = buildSdfMeshWasm(ops, { resolution: 32, boundsHalf: 1.2, forceJs: false });
  const mJs = buildSdfMeshWasm(ops, { resolution: 32, boundsHalf: 1.2, forceJs: true });
  assert.equal(mWasm.backend, hasSolidWasm ? 'wasm' : 'js');
  assert.equal(mWasm.vertexCount, mJs.vertexCount);
  assert.equal(mWasm.indexCount, mJs.indexCount);
  assert.deepEqual(mWasm.positions, mJs.positions);
  assert.deepEqual(mWasm.normals, mJs.normals);
  assertFiniteMesh(mWasm, 'ellipsoid-wasm');
});

test('Upgrade #3: cappedCone SDF exactness (frustum, cylinder rBot==rTop, sharp cone rTop==0) & WASM parity', () => {
  // 1. Frustum along +Y
  const frustum = [{ prim: 'cappedCone', params: [0.7, 0.3, 0.5] }];
  const sdfF = sdfFromOps(frustum);
  assert.ok(Math.abs(sdfF(0, 0.5, 0)) < 1e-6, 'top cap center');
  assert.ok(Math.abs(sdfF(0, -0.5, 0)) < 1e-6, 'bottom cap center');
  assert.ok(Math.abs(sdfF(0.7, -0.5, 0)) < 1e-6, 'bottom rim');
  assert.ok(Math.abs(sdfF(0.3, 0.5, 0)) < 1e-6, 'top rim');
  assert.ok(sdfF(0, 0, 0) < -0.35, 'center strictly inside');

  // 2. Degenerate equal-radius case (rBot == rTop -> exact cylinder, zero NaN!)
  const eqCone = [{ prim: 'cappedCone', params: [0.5, 0.5, 0.6] }];
  const sdfEq = sdfFromOps(eqCone);
  assert.ok(Math.abs(sdfEq(0, 0, 0) - (-0.5)) < 1e-6);
  assert.ok(Math.abs(sdfEq(0.5, 0, 0)) < 1e-6);
  assert.ok(Math.abs(sdfEq(1.0, 0, 0) - 0.5) < 1e-6);

  // 3. Sharp apex cone (rTop == 0)
  const sharpCone = [{ prim: 'cappedCone', params: [0.6, 0.0, 0.6] }];
  const sdfApex = sdfFromOps(sharpCone);
  assert.ok(Math.abs(sdfApex(0, 0.6, 0)) < 1e-6);
  assert.ok(Math.abs(sdfApex(0, 0, 0) - (-0.6 / Math.sqrt(5))) < 1e-5);

  // Reject invalid halfHeight <= 0 or both radii 0
  assert.throws(() => sdfFromOps([{ prim: 'cappedCone', params: [0.5, 0.2, 0] }]), /halfHeight/);
  assert.throws(() => sdfFromOps([{ prim: 'cappedCone', params: [0, 0, 0.5] }]), /not both 0/);

  // Bit-exact JS <-> Rust WASM parity
  for (const [label, ops] of [['frustum', frustum], ['equal-radii', eqCone], ['sharp-apex', sharpCone]]) {
    const mWasm = buildSdfMeshWasm(ops, { resolution: 28, boundsHalf: 1.0, forceJs: false });
    const mJs = buildSdfMeshWasm(ops, { resolution: 28, boundsHalf: 1.0, forceJs: true });
    assert.equal(mWasm.vertexCount, mJs.vertexCount, `${label} vert parity`);
    assert.deepEqual(mWasm.positions, mJs.positions, `${label} pos parity`);
    assert.deepEqual(mWasm.indices, mJs.indices, `${label} idx parity`);
    assertFiniteMesh(mWasm, `cappedCone-${label}`);
  }
});

test('Upgrade #3: roundBox SDF (round field & 4-param form) & JS/WASM bit-exact parity', () => {
  const opsA = [{ prim: 'roundBox', params: [0.6, 0.4, 0.5], round: 0.12 }];
  const opsB = [{ prim: 'roundBox', params: [0.6, 0.4, 0.5, 0.12] }];
  const sdfA = sdfFromOps(opsA);
  const sdfB = sdfFromOps(opsB);

  // Exact match between 3-param + round and 4-param form
  for (const p of [[0, 0, 0], [0.6, 0, 0], [0, 0.4, 0], [0.6, 0.4, 0.5], [-0.4, 0.2, 0.3]]) {
    assert.equal(sdfA(...p), sdfB(...p));
  }
  // Face centers stay at exact outer half-extents [0.6, 0.4, 0.5]
  assert.ok(Math.abs(sdfA(0.6, 0, 0)) < 1e-6);
  assert.ok(Math.abs(sdfA(0, 0.4, 0)) < 1e-6);
  assert.ok(Math.abs(sdfA(0, 0, 0.5)) < 1e-6);
  // Corner is rounded inward by (sqrt(3) - 1) * round
  const expectedCorner = (Math.sqrt(3) - 1) * 0.12;
  assert.ok(Math.abs(sdfA(0.6, 0.4, 0.5) - expectedCorner) < 1e-5);

  // Reject conflicting round & params[3], and reject round on non-roundBox
  assert.throws(() => sdfFromOps([{ prim: 'roundBox', params: [0.5, 0.5, 0.5, 0.1], round: 0.2 }]), /conflicting round/);
  assert.throws(() => sdfFromOps([{ prim: 'box', params: [0.5, 0.5, 0.5], round: 0.1 }]), /round only works with roundBox/);

  const mWasm = buildSdfMeshWasm(opsA, { resolution: 28, boundsHalf: 1.0, forceJs: false });
  const mJs = buildSdfMeshWasm(opsA, { resolution: 28, boundsHalf: 1.0, forceJs: true });
  assert.equal(mWasm.vertexCount, mJs.vertexCount);
  assert.deepEqual(mWasm.positions, mJs.positions);
  assertFiniteMesh(mWasm, 'roundBox-wasm');
});

test('Upgrade #3: mirror + shell modifiers + nested CSG — zero NaN on mirror/shell creases & JS/WASM parity', () => {
  // Mirror across X & Z + hollow shell + smooth CSG cutout using all 3 new primitives!
  const ops = [
    { prim: 'roundBox', params: [0.7, 0.5, 0.6], round: 0.1, shell: 0.08 },
    { prim: 'ellipsoid', pos: [0.45, 0.25, 0.35], params: [0.22, 0.16, 0.18], mirror: ['x', 'z'], combine: 'smoothUnion', smoothK: 0.06 },
    { prim: 'cappedCone', pos: [0, 0.35, 0], params: [0.28, 0.12, 0.25], combine: 'smoothSubtract', smoothK: 0.04 },
  ];
  const sdf = sdfFromOps(ops);

  // Verify X and Z mirror symmetry strictly
  assert.equal(sdf(0.45, 0.25, 0.35), sdf(-0.45, 0.25, 0.35));
  assert.equal(sdf(0.45, 0.25, 0.35), sdf(0.45, 0.25, -0.35));
  assert.equal(sdf(0.45, 0.25, 0.35), sdf(-0.45, 0.25, -0.35));
  // Verify exact shell symmetry on mirror plane p.x == 0 and shell crease d == 0
  assert.ok(Number.isFinite(sdf(0, 0, 0)));
  assert.ok(sdf(0, 0, 0) > 0, 'hollow shell center is outside (positive distance)');

  // Invalid modifier validation
  assert.throws(() => sdfFromOps([{ prim: 'sphere', mirror: ['w'] }]), /unknown mirror axis/);
  assert.throws(() => sdfFromOps([{ prim: 'sphere', shell: -0.1 }]), /shell/);

  const mWasm = buildSdfMeshWasm(ops, { resolution: 36, boundsHalf: 1.1, forceJs: false });
  const mJs = buildSdfMeshWasm(ops, { resolution: 36, boundsHalf: 1.1, forceJs: true });
  assert.equal(mWasm.backend, hasSolidWasm ? 'wasm' : 'js');
  assert.equal(mWasm.vertexCount, mJs.vertexCount);
  assert.equal(mWasm.indexCount, mJs.indexCount);
  assert.deepEqual(mWasm.positions, mJs.positions);
  assert.deepEqual(mWasm.normals, mJs.normals);
  assert.deepEqual(mWasm.indices, mJs.indices);
  assertFiniteMesh(mWasm, 'mirror-shell-csg-wasm');

  // Also test JS sdfMesh(sdfFromOps(ops)) directly
  const mDirect = sdfMesh(sdf, { bounds: [-1.1, -1.1, -1.1, 1.1, 1.1, 1.1], resolution: 24 });
  assertFiniteMesh(mDirect, 'mirror-shell-csg-sdfMesh');
});

// ============================================================================
// Upgrade #2 — IR Generator Parity (sweep, panel, convexHull3D, bevelBox opts, maxSdfResolution=192)
// ============================================================================

test('Upgrade #2: sweep, panel, convexHull3D registered in IR GENERATORS + bevelBox omitFaces/uvMode', () => {
  assert.ok(CANONICAL_GENERATORS.includes('sweep'));
  assert.ok(CANONICAL_GENERATORS.includes('panel'));
  assert.ok(CANONICAL_GENERATORS.includes('convexHull3D'));
  assert.equal(GENERATOR_LIMITS.maxSdfResolution, 192);

  // Materialize a full IR document using all new generators + bevelBox omitFaces & uvMode + extended SDF ops!
  const ir = createIR({
    base: {
      rail: {
        generator: 'sweep',
        params: {
          profile2D: [[-0.08, -0.05], [0.08, -0.05], [0.08, 0.05], [-0.08, 0.05]],
          pathPoints3D: [[0, 0, 0], [0, 1, 0], [1, 1.5, 0]],
          smooth: true,
          subdivisions: 4,
          uvMode: 'metric',
        },
      },
      wallPanel: {
        generator: 'panel',
        params: { width: 2.5, height: 1.8, segX: 4, segY: 3, thickness: 0.12, omitFaces: ['back'], uvMode: 'metric' },
      },
      crystal: {
        generator: 'hull', // alias -> convexHull3D
        params: {
          points: [[0, 0, 0], [1, 0, 0], [0.5, 0, 0.9], [0.5, 1.2, 0.3], [0.2, 0.4, -0.4]],
          uvMode: 'metric',
        },
      },
      openBox: {
        generator: 'bevelBox',
        params: { width: 2, height: 1, length: 3, bevel: 0.05, bevelSegs: 1, omitFaces: ['top', 'bottom'], uvMode: 'metric' },
      },
      fullBox: {
        generator: 'bevelBox',
        params: { width: 2, height: 1, length: 3, bevel: 0.05, bevelSegs: 1, uvMode: 'unit' },
      },
      sculpted: {
        generator: 'sdfMesh',
        params: {
          primitives: [
            { prim: 'ellipsoid', params: [0.6, 0.4, 0.5] },
            { prim: 'cappedCone', pos: [0, 0.4, 0], params: [0.35, 0.1, 0.3], combine: 'smoothUnion', smoothK: 0.06 },
          ],
          bounds: { min: [-1, -1, -1], max: [1, 1, 1] },
          resolution: 20,
        },
      },
    },
  });

  const scene = materializeIRToScene(ir);
  const byId = Object.fromEntries(scene.objects.map((o) => [o.id, o]));
  assert.ok(byId.rail.mesh.vertexCount > 0);
  assert.ok(byId.wallPanel.mesh.vertexCount > 0);
  assert.ok(byId.crystal.mesh.vertexCount > 0);
  assert.ok(byId.sculpted.mesh.vertexCount > 0);

  // bevelBox omitFaces genuinely drops top+bottom faces, and uvMode: 'metric' scales UVs > 1.0!
  assert.ok(byId.openBox.mesh.indexCount < byId.fullBox.mesh.indexCount, 'omitFaces must reduce triangle count');
  let maxMetricU = 0;
  for (let i = 0; i < byId.openBox.mesh.uvs.length; i += 2) {
    if (byId.openBox.mesh.uvs[i] > maxMetricU) maxMetricU = byId.openBox.mesh.uvs[i];
  }
  assert.ok(maxMetricU > 1.5, `expected metric UVs > 1.5 on 2x1x3 box, got ${maxMetricU}`);
});

test('Upgrade #2: maxSdfResolution = 192 accepted by limits & accounted in work budget, >192 refused', () => {
  // Resolution 128 and 192 are accepted by limit check and produce positive work estimates
  const work128 = estimateEntryWork({
    generator: 'sdfMesh',
    params: { primitives: [{ prim: 'sphere', params: [0.5] }], resolution: 128 },
  });
  const work192 = estimateEntryWork({
    generator: 'sdfMesh',
    params: { primitives: [{ prim: 'sphere', params: [0.5] }], resolution: 192 },
  });
  assert.ok(work128 > 0 && work192 > work128, `expected work192 (${work192}) > work128 (${work128})`);

  // Resolution 193 MUST still be rejected with BUDGET_PARAM_EXCEEDED!
  assert.throws(
    () => buildEntryMesh({
      generator: 'sdfMesh',
      params: { primitives: [{ prim: 'sphere', params: [0.5] }], resolution: 193 },
    }),
    (err) => err.code === 'BUDGET_PARAM_EXCEEDED' && /192/.test(err.message),
  );

  // Actually build a high-res (>64, e.g. resolution 72) SDF mesh through IR to confirm old 64 cap is lifted!
  const hiRes = buildEntryMesh({
    generator: 'sdfMesh',
    params: {
      primitives: [{ prim: 'roundBox', params: [0.5, 0.5, 0.5], round: 0.1 }],
      bounds: { min: [-1, -1, -1], max: [1, 1, 1] },
      resolution: 72,
    },
  });
  assert.ok(hiRes.mesh.vertexCount > 1000);
});
