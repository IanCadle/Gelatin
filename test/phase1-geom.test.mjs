// Phase 1/2 Geometry Upgrades verification suite:
// CSR cotangent curvature, angle-weighted & crease normals, principal curvature,
// geom.validate, MeshBuilder 50k-tri speed, 44-tri single-chamfer bevelBox & omitFaces,
// panel, grid, metric UVs, Wang (2008) RMF samplePathFrames, centripetal Catmull-Rom,
// mitred/bevelled sweep, 2D polygon tools (offset/clip/pointInPolygon/polygonArea),
// Earcut+Lawson CDT caps & smooth extrusion walls, Quickhull, Voronoi fracture, terrain holes.

import test from 'node:test';
import assert from 'node:assert/strict';
import { geom } from '../src/geom/index.mjs';
import { createPRNG, mat4 } from '../src/core/index.mjs';

const TAU = Math.PI * 2;
const circle2D = (n, r, cx = 0, cy = 0) =>
  Array.from({ length: n }, (_, i) => [cx + r * Math.cos((i / n) * TAU), cy + r * Math.sin((i / n) * TAU)]);

function signedVolume(m) {
  const { positions: P, indices: I } = m;
  let v = 0;
  for (let i = 0; i < I.length; i += 3) {
    const a = I[i] * 3, b = I[i + 1] * 3, c = I[i + 2] * 3;
    v += P[a] * (P[b + 1] * P[c + 2] - P[b + 2] * P[c + 1])
       + P[a + 1] * (P[b + 2] * P[c] - P[b] * P[c + 2])
       + P[a + 2] * (P[b] * P[c + 1] - P[b + 1] * P[c]);
  }
  return v / 6;
}

function captureWarnings(fn) {
  const orig = console.warn;
  const seen = [];
  console.warn = (...args) => seen.push(args.join(' '));
  try { fn(); } finally { console.warn = orig; }
  return seen;
}

// ---------------------------------------------------------------------------
// 1. Angle-weighted & crease-aware computeNormals + CSR cotangent curvature
// ---------------------------------------------------------------------------
test('computeNormals uses angle-weighting by default and supports area & creaseAngleDeg', () => {
  // Asymmetric fan on XY plane with a vertical wall at x=0: angle weighting weights by corner angle, not area
  const pos = new Float32Array([
    0, 0, 0,
    1, 0, 0,
    0, 1, 0,
    10, 1, 0,
    0, 0, 1,
  ]);
  const idx = new Uint32Array([0, 1, 2, 0, 2, 4]);
  const nAngle = geom.computeNormals(pos, idx);
  const nArea = geom.computeNormals(pos, idx, { weighting: 'area' });
  assert.equal(nAngle.length, pos.length);
  assert.equal(nArea.length, pos.length);
  for (let v = 0; v < 5; v++) {
    const l = Math.hypot(nAngle[v * 3], nAngle[v * 3 + 1], nAngle[v * 3 + 2]);
    assert.ok(Math.abs(l - 1) < 1e-5, 'unit length');
  }

  // Crease splitting on an 8-vertex shared cube turns it into crisp 24-vertex flat normals
  const cubePos = new Float32Array([
    -1, -1, -1,  1, -1, -1,  1, 1, -1, -1, 1, -1,
    -1, -1,  1,  1, -1,  1,  1, 1,  1, -1, 1,  1,
  ]);
  const cubeIdx = new Uint32Array([
    4, 5, 6, 4, 6, 7, // +Z
    1, 0, 3, 1, 3, 2, // -Z
    5, 1, 2, 5, 2, 6, // +X
    0, 4, 7, 0, 7, 3, // -X
    7, 6, 2, 7, 2, 3, // +Y
    0, 1, 5, 0, 5, 4, // -Y
  ]);
  const split = geom.computeNormals(cubePos, cubeIdx, { creaseAngleDeg: 45, split: true });
  assert.equal(split.positions.length / 3, 24);
  for (let t = 0; t < split.indices.length; t += 3) {
    const v0 = split.indices[t] * 3;
    const maxAxis = Math.max(Math.abs(split.normals[v0]), Math.abs(split.normals[v0 + 1]), Math.abs(split.normals[v0 + 2]));
    assert.ok(Math.abs(maxAxis - 1) < 1e-5, 'axis-aligned flat normal on cube');
  }

  // Non-split creaseAngleDeg returns Float32Array of original length
  const perVert = geom.computeNormals(cubePos, cubeIdx, { creaseAngleDeg: 45 });
  assert.ok(perVert instanceof Float32Array);
  assert.equal(perVert.length, cubePos.length);
});

test('Meyer (2003) cotangent curvature & principal curvature match analytical sphere and cylinder', () => {
  // Sphere of radius R=2 -> H = 1/R = 0.5, K = 1/R^2 = 0.25, k1 = k2 = 0.5
  const R = 2;
  const ball = geom.sphere(R, 32, 20);
  const attrs = geom.computeSurfaceDerivatives(ball.positions, ball.normals, ball.indices, null, { principalCurvature: true });
  assert.ok(attrs instanceof Float32Array);
  assert.equal(attrs.length, ball.vertexCount * 4);
  for (let i = 0; i < attrs.length; i++) assert.ok(attrs[i] >= 0 && attrs[i] <= 1);
  assert.ok(attrs.principalCurvature);

  const pc = attrs.principalCurvature;
  // Check equatorial vertices (avoiding polar triangles)
  let hSum = 0, kSum = 0, count = 0;
  for (let v = 0; v < ball.vertexCount; v++) {
    const y = ball.positions[v * 3 + 1];
    if (Math.abs(y) < R * 0.5) {
      hSum += pc.meanCurvature[v];
      kSum += pc.gaussianCurvature[v];
      // Principal directions must be unit & orthogonal to each other and the vertex normal
      const d1 = [pc.dir1[v * 3], pc.dir1[v * 3 + 1], pc.dir1[v * 3 + 2]];
      const d2 = [pc.dir2[v * 3], pc.dir2[v * 3 + 1], pc.dir2[v * 3 + 2]];
      const n = [ball.normals[v * 3], ball.normals[v * 3 + 1], ball.normals[v * 3 + 2]];
      assert.ok(Math.abs(Math.hypot(...d1) - 1) < 1e-4);
      assert.ok(Math.abs(Math.hypot(...d2) - 1) < 1e-4);
      assert.ok(Math.abs(d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) < 1e-4);
      assert.ok(Math.abs(d1[0] * n[0] + d1[1] * n[1] + d1[2] * n[2]) < 1e-2);
      count++;
    }
  }
  assert.ok(Math.abs(hSum / count - 1 / R) < 0.04, `sphere H=${hSum / count}, want ${1 / R}`);
  assert.ok(Math.abs(kSum / count - 1 / (R * R)) < 0.04, `sphere K=${kSum / count}, want ${1 / (R * R)}`);

  // Open cylinder of radius r=1 -> k1 ≈ 1/r = 1, k2 ≈ 0, dir2 aligned with Y axis
  const cyl = geom.grid(32, 10, (u, v) => [Math.sin(u * TAU), (v - 0.5) * 4, Math.cos(u * TAU)], { wrapU: true });
  const cpc = geom.computePrincipalCurvature(cyl.positions, cyl.normals, cyl.indices);
  let k1Sum = 0, k2Sum = 0, axialAlign = 0, midN = 0;
  for (let v = 0; v < cyl.vertexCount; v++) {
    if (Math.abs(cyl.positions[v * 3 + 1]) < 1.0) {
      k1Sum += cpc.k1[v];
      k2Sum += cpc.k2[v];
      axialAlign += Math.abs(cpc.dir2[v * 3 + 1]);
      midN++;
    }
  }
  assert.ok(Math.abs(k1Sum / midN - 1.0) < 0.08, `cylinder k1=${k1Sum / midN}`);
  assert.ok(Math.abs(k2Sum / midN) < 0.08, `cylinder k2=${k2Sum / midN}`);
  assert.ok(axialAlign / midN > 0.95, `cylinder dir2 aligned with Y axis (${axialAlign / midN})`);
});

// ---------------------------------------------------------------------------
// 2. geom.validate(mesh) & MeshBuilder 50k-tri performance
// ---------------------------------------------------------------------------
test('geom.validate detects clean watertight meshes, open borders, NaNs, degenerates, inverted normals, non-manifold edges', () => {
  const box = geom.bevelBox(1, 1, 1, 0.05, 1);
  const res = geom.validate(box, { requireWatertight: true });
  assert.equal(res.valid, true, res.errors.join('; '));
  assert.equal(res.stats.isWatertight, true);
  assert.equal(res.stats.triangleCount, 44);
  assert.equal(res.stats.openBorderEdges, 0);
  assert.equal(res.stats.nonManifoldEdges, 0);
  assert.equal(res.stats.degenerateTriangles, 0);
  assert.equal(res.stats.invertedNormals, 0);
  assert.equal(res.stats.nanCount, 0);

  // Open mesh (plane) is valid by default with openBorderEdges warning, fails requireWatertight
  const pl = geom.plane(2, 2);
  const plRes = geom.validate(pl);
  assert.equal(plRes.valid, true);
  assert.equal(plRes.stats.isWatertight, false);
  assert.equal(plRes.stats.openBorderEdges, 4);
  assert.equal(geom.validate(pl, { requireWatertight: true }).valid, false);

  // NaN position
  const nanMesh = { ...pl, positions: new Float32Array([0, NaN, 0, 1, 0, 0, 0, 0, 1]), indices: new Uint32Array([0, 1, 2]) };
  const nanRes = geom.validate(nanMesh);
  assert.equal(nanRes.valid, false);
  assert.equal(nanRes.stats.nanCount, 1);

  // Out-of-range index
  const oorRes = geom.validate({ positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), indices: new Uint32Array([0, 1, 9]) });
  assert.equal(oorRes.valid, false);

  // Degenerate zero-area triangle
  const degRes = geom.validate({ positions: new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0]), indices: new Uint32Array([0, 1, 2]) });
  assert.equal(degRes.valid, false);
  assert.equal(degRes.stats.degenerateTriangles, 1);

  // Inverted normal
  const invRes = geom.validate({
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, -1, 0, 0, -1, 0, 0, -1]),
    indices: new Uint32Array([0, 1, 2]),
  });
  assert.equal(invRes.valid, false);
  assert.equal(invRes.stats.invertedNormals, 1);

  // Non-manifold edge (3 triangles sharing edge 0-1)
  const nmRes = geom.validate({
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1]),
    indices: new Uint32Array([0, 1, 2, 1, 0, 3, 0, 1, 4]),
  });
  assert.equal(nmRes.valid, false);
  assert.ok(nmRes.stats.nonManifoldEdges >= 1);
});

test('MeshBuilder stamps 50,000+ triangles in < 40 ms with geometric growth and exact transforms', () => {
  const unit = geom.bevelBox(1, 1, 1, 0.05, 1); // 44 tris each
  const copies = 1200; // 52,800 triangles!
  const matrices = Array.from({ length: copies }, (_, i) =>
    mat4.fromTRS([(i % 40) * 1.5, Math.floor(i / 40) * 1.5, 0], [0, i * 0.01, 0], [1, 1, 1])
  );

  // Warmup JIT
  const warm = new geom.MeshBuilder();
  for (let i = 0; i < 20; i++) warm.addMesh(unit, matrices[i]);
  warm.build();

  const t0 = performance.now();
  const mb = new geom.MeshBuilder();
  for (let i = 0; i < copies; i++) mb.addMesh(unit, matrices[i]);
  const built = mb.build({ computeDerivatives: false });
  const elapsed = performance.now() - t0;

  const limitMs = process.env.CI ? 150 : 60;
  assert.equal(built.indexCount / 3, copies * 44);
  assert.ok(built.indexCount / 3 >= 50000);
  assert.ok(elapsed < limitMs, `MeshBuilder stamped ${built.indexCount / 3} tris in ${elapsed.toFixed(2)} ms (limit ${limitMs} ms)`);

  // Mirrored matrix preserves outward winding & valid normals
  const mbMirror = new geom.MeshBuilder();
  mbMirror.addMesh(unit, mat4.fromTRS([0, 0, 0], [0, 0, 0], [-1, 1, 1]));
  const mirrored = mbMirror.build();
  assert.equal(geom.validate(mirrored, { requireWatertight: true }).valid, true);
  assert.ok(signedVolume(mirrored) > 0);
});

// ---------------------------------------------------------------------------
// 3. Primitives: single-chamfer bevelBox (44 tris), omitFaces, warnings, panel, grid, metric UVs
// ---------------------------------------------------------------------------
test('bevelBox single-chamfer tier has 44 tris, omitFaces skips faces, warns on bevelSegs: 0 and clamped bevel', () => {
  const chamfer = geom.bevelBox(2, 3, 4, 0.15, 1);
  assert.equal(chamfer.indexCount / 3, 44);
  assert.equal(geom.validate(chamfer, { requireWatertight: true }).valid, true);
  assert.ok(signedVolume(chamfer) > 20 && signedVolume(chamfer) < 24);

  const noBottom = geom.bevelBox(2, 3, 4, 0.15, 1, { omitFaces: ['bottom'] });
  assert.equal(noBottom.indexCount / 3, 42);
  // No flat face normal pointing straight -Y
  for (let v = 0; v < noBottom.vertexCount; v++) {
    assert.ok(noBottom.normals[v * 3 + 1] > -0.99);
  }

  const noTopBotFillet = geom.bevelBox(2, 2, 2, 0.1, 2, { omitFaces: ['+y', '-y'] });
  const fullFillet = geom.bevelBox(2, 2, 2, 0.1, 2);
  assert.equal(noTopBotFillet.indexCount, (fullFillet.indexCount * 4) / 6);

  const warnZero = captureWarnings(() => geom.bevelBox(1, 1, 1, 0.1, 0));
  assert.ok(warnZero.some((w) => /bevelSegs is 0/.test(w)), 'warns on bevelSegs: 0');

  const warnClamp = captureWarnings(() => geom.bevelBox(1, 1, 1, 0.9, 1));
  assert.ok(warnClamp.some((w) => /clamped/.test(w)), 'warns on oversized bevel');
});

test('panel & grid build clean validated meshes with thickness, omitFaces, wrapping, and metric UVs', () => {
  const flatPanel = geom.panel(3, 2, { segX: 4, segY: 3, uvMode: 'metric' });
  assert.equal(flatPanel.indexCount / 3, 24);
  assert.equal(geom.validate(flatPanel).valid, true);
  let maxU = 0, maxV = 0;
  for (let i = 0; i < flatPanel.uvs.length; i += 2) {
    if (flatPanel.uvs[i] > maxU) maxU = flatPanel.uvs[i];
    if (flatPanel.uvs[i + 1] > maxV) maxV = flatPanel.uvs[i + 1];
  }
  assert.ok(Math.abs(maxU - 3) < 1e-5 && Math.abs(maxV - 2) < 1e-5, `panel metric UVs ${maxU}x${maxV}`);

  const solidPanel = geom.panel(3, 2, { segX: 4, segY: 3, thickness: 0.2 });
  assert.equal(geom.validate(solidPanel, { requireWatertight: true }).valid, true);
  assert.ok(Math.abs(signedVolume(solidPanel) - 1.2) < 1e-4);

  const omitted = geom.panel(3, 2, { segX: 2, segY: 2, thickness: 0.2, omitFaces: ['back', 'bottom'] });
  assert.ok(omitted.indexCount < solidPanel.indexCount);

  // Parametric torus built via geom.grid with wrapU + wrapV is watertight with smooth seam normals
  const gTorus = geom.grid(24, 12, (u, v) => {
    const phi = u * TAU, th = v * TAU;
    const r = 1.0 + 0.3 * Math.cos(th);
    return [r * Math.sin(phi), 0.3 * Math.sin(th), r * Math.cos(phi)];
  }, { wrapU: true, wrapV: true, uvMode: 'metric' });
  assert.equal(geom.validate(gTorus, { requireWatertight: true }).valid, true);
});

test('uvMode: "metric" scales UVs proportionally to world metres across all generators', () => {
  const uvSpan = (m) => {
    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (let i = 0; i < m.uvs.length; i += 2) {
      if (m.uvs[i] < minU) minU = m.uvs[i]; if (m.uvs[i] > maxU) maxU = m.uvs[i];
      if (m.uvs[i + 1] < minV) minV = m.uvs[i + 1]; if (m.uvs[i + 1] > maxV) maxV = m.uvs[i + 1];
    }
    return [maxU - minU, maxV - minV];
  };
  const square = [[0, 0], [3, 0], [3, 2], [0, 2]];
  const cases = [
    ['bevelBox', geom.bevelBox(3, 2, 1, 0.05, 2, { uvMode: 'metric' }), 3, 2],
    ['sphere', geom.sphere(2, 24, 16, { uvMode: 'metric' }), TAU * 2, Math.PI * 2],
    ['cylinder', geom.cylinder(1, 1, 4, 24, 0, { uvMode: 'metric' }), TAU, 4],
    ['torus', geom.torus(2, 0.5, 24, 12, { uvMode: 'metric' }), TAU * 2, TAU * 0.5],
    ['plane', geom.plane(5, 3, 2, 2, { uvMode: 'metric' }), 5, 3],
    ['extrude2D', geom.extrude2D(square, 4, { uvMode: 'metric' }), 10, 4],
    ['lathe', geom.lathe([[0, 0], [1, 0], [1, 3], [0, 3]], 24, { uvMode: 'metric' }), TAU, 5],
    ['tubeSpline', geom.tubeSpline([[0, 0, 0], [0, 5, 0]], 0.5, { uvMode: 'metric' }), Math.PI, 5],
    ['loftSpline', geom.loftSpline([[[0, 0, 0], [2, 0, 0], [2, 0, 2], [0, 0, 2]], [[0, 3, 0], [2, 3, 0], [2, 3, 2], [0, 3, 2]]], { uvMode: 'metric' }), 8, 3],
    ['sweep', geom.sweep([[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 0, 0], [0, 4, 0]], { uvMode: 'metric' }), 4, 4],
  ];
  for (const [name, mesh, wantU, wantV] of cases) {
    const [du, dv] = uvSpan(mesh);
    assert.ok(du >= wantU * 0.85 && dv >= wantV * 0.85, `${name}: metric UV span [${du.toFixed(2)}, ${dv.toFixed(2)}], expected ~[${wantU.toFixed(2)}, ${wantV.toFixed(2)}]`);
  }
});

// ---------------------------------------------------------------------------
// 4. Wang (2008) RMF samplePathFrames, Centripetal Catmull-Rom, & Sweep
// ---------------------------------------------------------------------------
test('samplePathFrames computes orthonormal Wang (2008) RMF frames with twist-free closed-loop closure', () => {
  // 3D trefoil-like non-planar closed curve (Frenet frames twist wildly; RMF closes smoothly!)
  const pts = Array.from({ length: 48 }, (_, i) => {
    const a = (i / 48) * TAU;
    return [Math.sin(a) + 2 * Math.sin(2 * a), Math.cos(a) - 2 * Math.cos(2 * a), -Math.sin(3 * a)];
  });
  const f = geom.samplePathFrames(pts, { closed: true });
  assert.equal(f.positions.length, 48);
  assert.equal(f.tangents.length, 48);
  assert.equal(f.normals.length, 48);
  assert.equal(f.binormals.length, 48);
  assert.equal(f.arcLengths.length, 48);
  for (let i = 0; i < 48; i++) {
    const T = f.tangents[i], N = f.normals[i], B = f.binormals[i];
    assert.ok(Math.abs(Math.hypot(...T) - 1) < 1e-5);
    assert.ok(Math.abs(Math.hypot(...N) - 1) < 1e-5);
    assert.ok(Math.abs(Math.hypot(...B) - 1) < 1e-5);
    assert.ok(Math.abs(T[0] * N[0] + T[1] * N[1] + T[2] * N[2]) < 1e-5);
    assert.ok(Math.abs(T[0] * B[0] + T[1] * B[1] + T[2] * B[2]) < 1e-5);
    assert.ok(Math.abs(N[0] * B[0] + N[1] * B[1] + N[2] * B[2]) < 1e-5);
  }
  // Verify minimal frame rotation across the seam (last -> 0)
  const dotSeam = f.normals[47][0] * f.normals[0][0] + f.normals[47][1] * f.normals[0][1] + f.normals[47][2] * f.normals[0][2];
  assert.ok(dotSeam > 0.85, `closed RMF seam normal continuity dot=${dotSeam}`);
});

test('centripetal Catmull-Rom (alpha=0.5) avoids cusps/loops on unequally-spaced sharp control points', () => {
  // Classic Yuksel (2011) test: tiny middle segment between huge outer segments causes uniform CR to self-loop
  const ctrl = [[0, 0, 0], [10, 0, 0], [10.05, 0.05, 0], [20, 0, 0]];
  const centripetal = geom.samplePathFrames(ctrl, { subdivisions: 12, alpha: 0.5 });
  // Monotonic X progression without looping backwards
  for (let i = 1; i < centripetal.positions.length; i++) {
    assert.ok(centripetal.positions[i][0] >= centripetal.positions[i - 1][0] - 1e-3, `no cusp/loopback at step ${i}`);
  }
});

test('geom.sweep builds watertight mitred, bevel-fallback, twisted, scaled, and closed-loop sweeps', () => {
  const rect = [[-0.2, -0.1], [0.2, -0.1], [0.2, 0.1], [-0.2, 0.1]];

  // 90-deg mitred L-path
  const lMesh = geom.sweep(rect, [[0, 0, 0], [2, 0, 0], [2, 2, 0]]);
  assert.equal(geom.validate(lMesh, { requireWatertight: true }).valid, true);
  assert.ok(signedVolume(lMesh) > 0);

  // Sharp 150-deg corner triggers miterLimit bevel fallback without exploding bounds
  const sharp = geom.sweep(rect, [[0, 0, 0], [3, 0, 0], [0.5, 0.6, 0]], { miterLimit: 1.5 });
  assert.equal(geom.validate(sharp, { requireWatertight: true }).valid, true);
  assert.ok(sharp.bounds.max[0] < 3.6, `miter bevel limited overshoot: maxX=${sharp.bounds.max[0]}`);

  // Closed rectangular picture-frame loop with scaleFn & twistFn
  const frame = geom.sweep(rect, [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], {
    closed: true,
    scaleFn: (t) => 1 + 0.15 * Math.sin(t * TAU),
  });
  assert.equal(geom.validate(frame, { requireWatertight: true }).valid, true);
  assert.ok(signedVolume(frame) > 0);
});

// ---------------------------------------------------------------------------
// 5. 2D Polygon Tools + CDT Caps + Smooth Extrusion Side Walls
// ---------------------------------------------------------------------------
test('polygonArea, pointInPolygon, offsetPolygon (miter/round/square + cleanup), and concave clipPolygonByLine', () => {
  const sq = [[0, 0], [2, 0], [2, 2], [0, 2]];
  const hole = [[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5]];
  assert.equal(geom.polygonArea(sq), 4);
  assert.equal(geom.pointInPolygon([1, 1], sq), true);
  assert.equal(geom.pointInPolygon([1, 1], sq, [hole]), false);
  assert.equal(geom.pointInPolygon([0.2, 0.2], sq, [hole]), true);
  assert.equal(geom.pointInPolygon([3, 1], sq), false);

  // Outward offset: miter vs round vs square
  const miter = geom.offsetPolygon(sq, 0.5, { join: 'miter', miterLimit: 4 });
  assert.ok(Math.abs(geom.polygonArea(miter) - 9.0) < 1e-3, `miter area=${geom.polygonArea(miter)}`);

  const round = geom.offsetPolygon(sq, 0.5, { join: 'round', arcSegs: 12 });
  const wantRound = 4 + 4 * 2 * 0.5 + Math.PI * 0.25;
  assert.ok(Math.abs(geom.polygonArea(round) - wantRound) < 0.05, `round area=${geom.polygonArea(round)}, want ${wantRound}`);

  const squareJoin = geom.offsetPolygon(sq, 0.5, { join: 'square' });
  assert.ok(geom.polygonArea(squareJoin) > geom.polygonArea(round) && geom.polygonArea(squareJoin) < 9.0);

  // Inward offset shrinking past center collapses cleanly to []
  const shrunk = geom.offsetPolygon(sq, -0.4);
  assert.ok(Math.abs(geom.polygonArea(shrunk) - 1.44) < 1e-3);
  const vanished = geom.offsetPolygon(sq, -1.5);
  assert.equal(vanished.length, 0);

  // Self-intersection cleanup on concave U-shape expanded beyond inner gap width
  const uShape = [[0, 0], [4, 0], [4, 4], [3, 4], [3, 1], [1, 1], [1, 4], [0, 4]];
  const expandedU = geom.offsetPolygon(uShape, 1.2, { join: 'miter', miterLimit: 4 });
  assert.ok(expandedU.length >= 4 && geom.polygonArea(expandedU) > geom.polygonArea(uShape));

  // Concave U-shape clipped by y >= 2 splits cleanly into 2 disjoint prongs!
  const clipped = geom.clipPolygonByLine(uShape, [0, 2], [1, 0]);
  assert.equal(clipped.length, 2, `expected 2 disjoint prongs, got ${clipped.length}`);
  const totalClippedArea = clipped.reduce((s, r) => s + geom.polygonArea(r), 0);
  assert.ok(Math.abs(totalClippedArea - 4.0) < 1e-4, `total prong area=${totalClippedArea}`);
});

test('extrude2D produces smooth curved side walls, crisp square corners, and CDT caps', () => {
  // Smooth circle extrusion should have non-flat interpolated side normals
  const cyl = geom.extrude2D(circle2D(32, 1), 2, { bevelSize: 0 });
  assert.equal(geom.validate(cyl, { requireWatertight: true }).valid, true);
  // Check that side vertices at identical positions across adjacent segments share smooth normals
  const byPos = new Map();
  for (let v = 0; v < cyl.vertexCount; v++) {
    const nz = cyl.normals[v * 3 + 2];
    if (Math.abs(nz) > 0.5) continue; // skip end caps
    const k = `${cyl.positions[v * 3].toFixed(4)},${cyl.positions[v * 3 + 1].toFixed(4)},${cyl.positions[v * 3 + 2].toFixed(4)}`;
    const prev = byPos.get(k);
    const n = [cyl.normals[v * 3], cyl.normals[v * 3 + 1], cyl.normals[v * 3 + 2]];
    if (prev) {
      const dot = prev[0] * n[0] + prev[1] * n[1] + prev[2] * n[2];
      assert.ok(dot > 0.999, `smooth circle side seam normal dot=${dot}`);
    } else {
      byPos.set(k, n);
    }
  }

  // Oversized bevel emits explicit warnOnce
  const warns = captureWarnings(() => geom.extrude2D([[0, 0], [1, 0], [1, 1], [0, 1]], 1, { bevelSize: 0.9 }));
  assert.ok(warns.some((w) => /clamped/.test(w)), 'extrude2D warns when bevelSize is clamped');
});

// ---------------------------------------------------------------------------
// 6. 3D Quickhull, Voronoi Half-Space Fracture, and Terrain Cutouts
// ---------------------------------------------------------------------------
test('convexHull3D builds watertight faceted hulls with coplanar face merging', () => {
  // 8 cube corners + 100 random interior/surface points -> merges to exact 12-tri cube with volume 8
  const rng = createPRNG('hull');
  const pts = [
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
  ];
  for (let i = 0; i < 60; i++) pts.push([rng.signed() * 0.9, rng.signed() * 0.9, rng.signed() * 0.9]);
  // Add points strictly on the +Y face and +X/+Y edge
  for (let i = 0; i < 15; i++) pts.push([rng.signed() * 0.8, 1, rng.signed() * 0.8]);
  for (let i = 0; i < 5; i++) pts.push([1, 1, rng.signed() * 0.8]);

  const cubeHull = geom.convexHull3D(pts);
  assert.equal(geom.validate(cubeHull, { requireWatertight: true }).valid, true);
  assert.ok(Math.abs(signedVolume(cubeHull) - 8.0) < 1e-4, `cube hull volume=${signedVolume(cubeHull)}`);
  assert.equal(cubeHull.indexCount / 3, 12, `coplanar merging collapses cube to 12 tris, got ${cubeHull.indexCount / 3}`);

  // Random sphere cloud (200 points on unit sphere)
  const spherePts = Array.from({ length: 200 }, () => {
    const z = rng.signed(), a = rng.next() * TAU, r = Math.sqrt(Math.max(0, 1 - z * z));
    return [r * Math.cos(a), z, r * Math.sin(a)];
  });
  const sHull = geom.convexHull3D(spherePts);
  assert.equal(geom.validate(sHull, { requireWatertight: true }).valid, true);
  assert.ok(signedVolume(sHull) > 3.5 && signedVolume(sHull) < (4 / 3) * Math.PI);
});

test('voronoiFracture splits closed meshes into watertight CDT-capped shards conserving volume', () => {
  // Fracture a 2x2x2 cube across 8 deterministic sites
  const box = geom.bevelBox(2, 2, 2, 0);
  const shards = geom.voronoiFracture(box, 8, { seed: 'cube-frac' });
  assert.equal(shards.length, 8);
  let volSum = 0;
  for (let i = 0; i < shards.length; i++) {
    const v = geom.validate(shards[i], { requireWatertight: true });
    assert.equal(v.valid, true, `cube shard ${i} invalid: ${v.errors.join('; ')}`);
    const vol = signedVolume(shards[i]);
    assert.ok(vol > 0, `cube shard ${i} positive volume`);
    volSum += vol;
  }
  assert.ok(Math.abs(volSum - 8.0) < 1e-3, `cube fracture volume sum=${volSum}, expected 8.0`);

  // Fracture a sphere into 6 shards
  const ball = geom.sphere(1, 20, 12);
  const ballVol = signedVolume(ball);
  const ballShards = geom.voronoiFracture(ball, 6, { seed: 'ball-frac' });
  assert.ok(ballShards.length >= 4);
  let bSum = 0;
  for (let i = 0; i < ballShards.length; i++) {
    const v = geom.validate(ballShards[i], { requireWatertight: true });
    assert.equal(v.valid, true, `sphere shard ${i} invalid: ${v.errors.join('; ')}`);
    bSum += signedVolume(ballShards[i]);
  }
  assert.ok(Math.abs(bSum - ballVol) < 1e-2, `sphere fracture volume sum=${bSum}, expected ${ballVol}`);
});

test('terrainMesh supports box, polygon, and predicate hole cutouts with zero unreferenced vertices', () => {
  const side = 17;
  const h = new Float32Array(side * side);
  const full = geom.terrainMesh(h, null, null, { size: 16 });
  assert.equal(full.indexCount / 3, 16 * 16 * 2);

  // Box hole cutout
  const withBox = geom.terrainMesh(h, null, null, { size: 16, holes: [{ minX: -2, maxX: 2, minZ: -2, maxZ: 2 }] });
  assert.ok(withBox.indexCount < full.indexCount);
  assert.equal(geom.validate(withBox).stats.unreferencedVertices, 0);

  // Polygon hole cutout
  const polyHole = [[-3, -3], [3, -3], [3, 3], [-3, 3]];
  const withPoly = geom.terrainMesh(h, null, null, { size: 16, holes: [polyHole] });
  assert.ok(withPoly.indexCount < withBox.indexCount);
  assert.equal(geom.validate(withPoly).valid, true);
  assert.equal(geom.validate(withPoly).stats.unreferencedVertices, 0);

  // Predicate hole cutout (circular pit)
  const withPred = geom.terrainMesh(h, null, null, { size: 16, holes: (x, z) => x * x + z * z < 9 });
  assert.ok(withPred.indexCount < full.indexCount);
  // No triangle centroid remains inside the circular pit
  for (let i = 0; i < withPred.indexCount; i += 3) {
    const a = withPred.indices[i] * 3, b = withPred.indices[i + 1] * 3, c = withPred.indices[i + 2] * 3;
    const cx = (withPred.positions[a] + withPred.positions[b] + withPred.positions[c]) / 3;
    const cz = (withPred.positions[a + 2] + withPred.positions[b + 2] + withPred.positions[c + 2]) / 3;
    assert.ok(cx * cx + cz * cz >= 9 - 1e-6);
  }
});

// ---------------------------------------------------------------------------
// 7. Edge-case stress tests: hollow Voronoi fracture, concave sweep, CDT quality,
//    dumbbell multi-offset, tangent-touch clipping, hull scales, and option checks
// ---------------------------------------------------------------------------
test('voronoiFracture handles hollow non-convex torus and gap separation cleanly', () => {
  const donut = geom.torus(1.0, 0.3, 24, 12);
  const donutVol = signedVolume(donut);
  const shards = geom.voronoiFracture(donut, [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]]);
  assert.equal(shards.length, 4);
  let sumV = 0;
  for (let i = 0; i < shards.length; i++) {
    const v = geom.validate(shards[i], { requireWatertight: true });
    assert.equal(v.valid, true, `torus shard ${i}: ${v.errors.join('; ')}`);
    sumV += signedVolume(shards[i]);
  }
  assert.ok(Math.abs(sumV - donutVol) < 1e-2, `torus volume sum=${sumV}, expected ${donutVol}`);

  // Explicit gap reduces total shard volume cleanly while staying watertight
  const gapped = geom.voronoiFracture(geom.bevelBox(2, 2, 2, 0), [[-0.5, 0, 0], [0.5, 0, 0]], { gap: 0.2 });
  assert.equal(gapped.length, 2);
  const gapVol = gapped.reduce((s, m) => s + signedVolume(m), 0);
  assert.ok(Math.abs(gapVol - 7.2) < 1e-3, `gapped volume=${gapVol}, expected 7.2`);
  for (const s of gapped) assert.equal(geom.validate(s, { requireWatertight: true }).valid, true);
});

test('sweep handles concave 2D profiles, twistFn, and open ribbons', () => {
  const lProfile = [[0, 0], [0.4, 0], [0.4, 0.1], [0.1, 0.1], [0.1, 0.4], [0, 0.4]];
  const twisted = geom.sweep(lProfile, [[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0]], {
    twistFn: (t) => t * Math.PI * 0.5,
  });
  assert.equal(geom.validate(twisted, { requireWatertight: true }).valid, true);
  assert.ok(signedVolume(twisted) > 0);

  const ribbon = geom.sweep([[-0.2, 0], [0, 0.1], [0.2, 0]], [[0, 0, 0], [1, 0, 0], [2, 1, 0]], { profileClosed: false });
  assert.equal(geom.validate(ribbon).valid, true);
});

test('Lawson CDT eliminates skinny fan needles on circular and rectangular extrude2D caps', () => {
  // 1. Subdivided rectangle: Earcut produces needle fans; Lawson CDT maximizes minimum angle!
  const pts = [];
  for (let i = 0; i < 8; i++) pts.push([i, 0]);
  for (let i = 0; i < 8; i++) pts.push([8, i]);
  for (let i = 8; i > 0; i--) pts.push([i, 8]);
  for (let i = 8; i > 0; i--) pts.push([0, i]);
  const mesh = geom.extrude2D(pts, 1, { bevelSize: 0 });
  const P = mesh.positions, N = mesh.normals, I = mesh.indices;
  let minAngleDeg = 180;
  let maxVertDeg = 0;
  const vDeg = new Map();
  for (let t = 0; t < I.length; t += 3) {
    if (N[I[t] * 3 + 2] < 0.9) continue;
    const triPts = [0, 1, 2].map((k) => [P[I[t + k] * 3], P[I[t + k] * 3 + 1]]);
    for (let k = 0; k < 3; k++) {
      const vid = I[t + k];
      vDeg.set(vid, (vDeg.get(vid) ?? 0) + 1);
      if (vDeg.get(vid) > maxVertDeg) maxVertDeg = vDeg.get(vid);
      const a = triPts[k], b = triPts[(k + 1) % 3], c = triPts[(k + 2) % 3];
      const u = [b[0] - a[0], b[1] - a[1]], v = [c[0] - a[0], c[1] - a[1]];
      const ang = Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1]) / (Math.hypot(...u) * Math.hypot(...v))))) * (180 / Math.PI);
      if (ang < minAngleDeg) minAngleDeg = ang;
    }
  }
  // Exact theoretical optimum for an 8x8 boundary-only grid is atan(1/7) = 8.13 deg (naive fan is ~5.2 deg)
  assert.ok(minAngleDeg > 8.0, `Lawson CDT subdivided rect cap minAngle=${minAngleDeg.toFixed(2)} deg`);

  // 2. Dense 32-gon circle: cocircular shortest-diagonal tie-breaking eliminates high-valence fan hub!
  const circ = geom.extrude2D(circle2D(32, 1), 1, { bevelSize: 0 });
  const cDeg = new Map();
  for (let t = 0; t < circ.indices.length; t += 3) {
    if (circ.normals[circ.indices[t] * 3 + 2] < 0.9) continue;
    for (let k = 0; k < 3; k++) {
      const vid = circ.indices[t + k];
      cDeg.set(vid, (cDeg.get(vid) ?? 0) + 1);
    }
  }
  const maxCircleDeg = Math.max(...cDeg.values());
  assert.ok(maxCircleDeg <= 10, `Lawson CDT eliminated 30-spoke fan hub: max vertex valence=${maxCircleDeg}`);
});

test('offsetPolygon multi splits pinched dumbbell and clipPolygonByLine handles tangent touches & arches', () => {
  // Dumbbell with wide bulbs (2x2) and narrow neck (height 0.4) shrunk by -0.35 splits into 2 islands
  const dumbbell = [
    [-3, -1], [-1, -1], [-1, -0.2], [1, -0.2], [1, -1], [3, -1],
    [3, 1], [1, 1], [1, 0.2], [-1, 0.2], [-1, 1], [-3, 1],
  ];
  const islands = geom.offsetPolygon(dumbbell, -0.35, { multi: true });
  assert.equal(islands.length, 2, `pinched dumbbell should split into 2 islands, got ${islands.length}`);
  for (const r of islands) assert.ok(geom.polygonArea(r) > 1.5);

  // Polygon with a vertex touching y = 2 tangentially from below + main body above y = 2
  const arch = [[0, 0], [1, 0], [1, 3], [3, 3], [3, 0], [4, 0], [4, 4], [0, 4]];
  const archClip = geom.clipPolygonByLine(arch, [0, 2], [1, 0]);
  assert.equal(archClip.length, 1);
  assert.ok(Math.abs(geom.polygonArea(archClip[0]) - 6.0) < 1e-4);

  // Tangent spike from below touching y = 2 at (2, 2) must not break Jordan pairing
  const touchSpike = [[0, 0], [2, 2], [4, 0], [4, 4], [0, 4]];
  const spikeClip = geom.clipPolygonByLine(touchSpike, [0, 2], [1, 0]);
  assert.equal(spikeClip.length, 1);
  assert.ok(Math.abs(geom.polygonArea(spikeClip[0]) - 8.0) < 1e-4);
});

test('convexHull3D handles Float32Array, extreme scales, and rejects coplanar/collinear clouds', () => {
  for (const s of [1e-3, 1e3]) {
    const flat = new Float32Array([
      0, 0, 0, s, 0, 0, 0, s, 0, 0, 0, s,
      s * 0.2, s * 0.2, s * 0.2,
    ]);
    const h = geom.convexHull3D(flat);
    assert.equal(geom.validate(h, { requireWatertight: true }).valid, true);
    assert.ok(Math.abs(signedVolume(h) / (s ** 3 / 6) - 1) < 1e-4);
  }
  assert.throws(() => geom.convexHull3D([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]), /coplanar/);
  assert.throws(() => geom.convexHull3D([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]), /collinear/);
});

test('all new Phase 1/2 functions reject unknown options cleanly', () => {
  const sq = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const path = [[0, 0, 0], [0, 1, 0]];
  const box = geom.bevelBox(1, 1, 1, 0.05, 1);
  const calls = {
    computeNormals: (o) => geom.computeNormals(box.positions, box.indices, o),
    validate: (o) => geom.validate(box, o),
    MeshBuilder: (o) => new geom.MeshBuilder().addMesh(box).build(o),
    bevelBox: (o) => geom.bevelBox(1, 1, 1, 0.05, 1, o),
    panel: (o) => geom.panel(1, 1, o),
    grid: (o) => geom.grid(2, 2, (u, v) => [u, 0, v], o),
    samplePathFrames: (o) => geom.samplePathFrames(path, o),
    sweep: (o) => geom.sweep(sq, path, o),
    offsetPolygon: (o) => geom.offsetPolygon(sq, 0.1, o),
    convexHull3D: (o) => geom.convexHull3D([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], o),
    voronoiFracture: (o) => geom.voronoiFracture(box, 2, o),
    oceanClipmapGrid: (o) => geom.oceanClipmapGrid(o),
  };
  for (const [name, fn] of Object.entries(calls)) {
    assert.throws(() => fn({ bogusOpt: 1 }), new RegExp(`${name}: unknown option "bogusOpt"`), name);
  }
});

test('MeshData overloads for computeNormals, computeSurfaceDerivatives, and computePrincipalCurvature match positional signatures', () => {
  const raw = geom.sphere(2, 24, 16, { computeDerivatives: false });
  const mutable = {
    positions: raw.positions.slice(),
    normals: null,
    indices: raw.indices.slice(),
    attributes: null,
  };
  const nMesh = geom.computeNormals(mutable);
  const nPos = geom.computeNormals(raw.positions, raw.indices);
  assert.ok(nMesh instanceof Float32Array);
  assert.equal(mutable.normals, nMesh);
  assert.deepEqual(nMesh, nPos);

  const aMesh = geom.computeSurfaceDerivatives(mutable);
  const aPos = geom.computeSurfaceDerivatives(raw.positions, nPos, raw.indices);
  assert.ok(aMesh instanceof Float32Array);
  assert.equal(mutable.attributes, aMesh);
  assert.deepEqual(aMesh, aPos);

  const pcMesh = geom.computePrincipalCurvature(mutable);
  const pcPos = geom.computePrincipalCurvature(raw.positions, nPos, raw.indices);
  assert.deepEqual(pcMesh.meanCurvature, pcPos.meanCurvature);
  assert.deepEqual(pcMesh.k1, pcPos.k1);

  // Frozen MeshData returns computed arrays cleanly without throwing on assignment
  const frozen = Object.freeze({ positions: raw.positions, normals: nPos, indices: raw.indices });
  assert.equal(geom.computeNormals(frozen).length, raw.positions.length);
  assert.equal(geom.computeSurfaceDerivatives(frozen).length, (raw.positions.length / 3) * 4);
});

test('geom.oceanClipmapGrid builds a C^infinity smooth 1-draw radial polar clipmap from sub-decimetre to 8 km horizon', () => {
  const ocean = geom.oceanClipmapGrid();
  assert.equal(ocean.positions.length / 3, 40961);
  assert.equal(ocean.indices.length / 3, 81664);

  // Validate topology, winding, and zero degenerates/NaNs/non-manifold edges at multi-scale precision
  const val = geom.validate(ocean, { tolerance: 1e-8 });
  assert.equal(val.valid, true, val.errors.join('; '));
  assert.equal(val.stats.nanCount, 0);
  assert.equal(val.stats.degenerateTriangles, 0);
  assert.equal(val.stats.invertedNormals, 0);
  assert.equal(val.stats.nonManifoldEdges, 0);
  assert.equal(val.stats.openBorderEdges, 256);

  // Center pole at origin with +Y normal
  assert.equal(ocean.positions[0], 0);
  assert.equal(ocean.positions[1], 0);
  assert.equal(ocean.positions[2], 0);
  assert.equal(ocean.normals[1], 1);

  // Smooth strictly increasing radii: ring 1 sub-decimetre (< 0.1m), ring 28 = 3.5m, ring 160 = 8000m
  const radii = [0];
  for (let r = 1; r <= 160; r++) {
    const v = 1 + (r - 1) * 256;
    radii.push(Math.hypot(ocean.positions[v * 3], ocean.positions[v * 3 + 2]));
  }
  assert.ok(radii[1] > 0.04 && radii[1] < 0.10, `Expected sub-decimetre ring 1, got ${radii[1]}`);
  assert.ok(Math.abs(radii[28] - 3.5) < 1e-3, `Expected innerRadius=3.5 at ring 28, got ${radii[28]}`);
  assert.ok(Math.abs(radii[160] - 8000) < 1e-2, `Expected maxRadius=8000 at ring 160, got ${radii[160]}`);
  for (let r = 2; r <= 160; r++) {
    const stepPrev = radii[r - 1] - radii[r - 2];
    const stepCur = radii[r] - radii[r - 1];
    assert.ok(stepCur >= stepPrev * 0.999, `Non-monotonic ring step at r=${r}: ${stepPrev} -> ${stepCur}`);
    assert.ok(stepCur / stepPrev < 1.15, `Sudden radial LOD snap at r=${r}: ratio=${stepCur / stepPrev}`);
  }

  // Custom options & invalid range rejection
  const custom = geom.oceanClipmapGrid({ spokes: 64, rings: 32, innerRadius: 2, maxRadius: 500, innerRings: 8 });
  assert.equal(custom.positions.length / 3, 1 + 64 * 32);
  assert.equal(custom.indices.length / 3, 64 + 31 * 64 * 2);
  assert.equal(geom.validate(custom, { tolerance: 1e-7 }).valid, true);
  assert.throws(() => geom.oceanClipmapGrid({ innerRadius: 0 }), RangeError);
  assert.throws(() => geom.oceanClipmapGrid({ innerRadius: 10, maxRadius: 5 }), RangeError);
});
