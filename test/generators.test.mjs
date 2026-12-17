// Every shape generator, in one table: the mesh has the size its options ask for, is closed or open as it should be,
// faces outwards, and a document that uses the generator is planned, built and checked with that same size.
import test from 'node:test';
import assert from 'node:assert/strict';
import { geom } from '../src/geom/index.mjs';
import { createIR, evaluateIR, materializeIRToScene, planPatch } from '../src/ir/index.mjs';
import { lintScene } from '../src/agent/index.mjs';
import { handleMcpRequest } from '../src/agent/mcp.mjs';

const square = [[0, 0], [2, 0], [2, 1], [0, 1]];
const ring = (y) => [[-1, y, -1], [-1, y, 1], [1, y, 1], [1, y, -1]];
const ramp = Float32Array.from({ length: 81 }, (_, i) => (i % 9) / 2); // rises along x, 0 to 4
/**
 * name -> { params: for a document, mesh: the same by hand, size, volume (closed shapes only), tolerance }
 * Round shapes are a little smaller than the ideal one, because they are made of flat faces.
 */
const SHAPES = {
  bevelBox: { params: { width: 2, height: 3, depth: 4 }, mesh: () => geom.bevelBox(2, 3, 4), size: [2, 3, 4], volume: 24 },
  sphere: { params: { radius: 1.5, widthSegs: 48, heightSegs: 32 }, mesh: () => geom.sphere(1.5, 48, 32), size: [3, 3, 3], volume: 4 / 3 * Math.PI * 1.5 ** 3 },
  cylinder: { params: { rTop: 0.5, rBot: 1, height: 3, segs: 48 }, mesh: () => geom.cylinder(0.5, 1, 3, 48), size: [2, 3, 2], volume: Math.PI * 3 * (1 + 0.5 + 0.25) / 3 },
  torus: { params: { majorR: 2, minorR: 0.5, majorSegs: 64, minorSegs: 32 }, mesh: () => geom.torus(2, 0.5, 64, 32), size: [5, 1, 5], volume: 2 * Math.PI ** 2 * 2 * 0.25 },
  plane: { params: { width: 4, depth: 6 }, mesh: () => geom.plane(4, 6), size: [4, 0, 6] },
  panel: { params: { width: 3, height: 2, thickness: 0.4 }, mesh: () => geom.panel(3, 2, { thickness: 0.4 }), size: [3, 2, 0.4], volume: 2.4 },
  lathe: { params: { profile2D: [[0, 0], [1, 0], [1, 2], [0, 2]], segs: 48 }, mesh: () => geom.lathe([[0, 0], [1, 0], [1, 2], [0, 2]], 48), size: [2, 2, 2], volume: 2 * Math.PI },
  extrude2D: { params: { points2D: square, depth: 3 }, mesh: () => geom.extrude2D(square, 3), size: [2, 1, 3], volume: 6 },
  loftSpline: { params: { rings3D: [ring(0), ring(4)], capStart: true, capEnd: true }, mesh: () => geom.loftSpline([ring(0), ring(4)], { capStart: true, capEnd: true }), size: [2, 4, 2], volume: 16 },
  tubeSpline: { params: { pathPoints3D: [[0, 0, 0], [0, 5, 0]], radius: 0.25, radialSegs: 32 }, mesh: () => geom.tubeSpline([[0, 0, 0], [0, 5, 0]], 0.25, { radialSegs: 32 }), size: [0.5, 5, 0.5], volume: Math.PI * 0.0625 * 5 },
  sweep: {
    params: { profile2D: [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], pathPoints3D: [[0, 0, 0], [0, 4, 0]] },
    mesh: () => geom.sweep([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], [[0, 0, 0], [0, 4, 0]]),
    size: [1, 4, 1],
    volume: 4,
  },
  convexHull3D: {
    params: { points: [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0, 0, 2], [2, 0, 2], [2, 2, 2], [0, 2, 2]] },
    mesh: () => geom.convexHull3D([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0, 0, 2], [2, 0, 2], [2, 2, 2], [0, 2, 2]]),
    size: [2, 2, 2],
    volume: 8,
  },
  involuteGear: { params: { teeth: 20, module: 0.1, thickness: 0.5, boreRadius: 0.3 }, mesh: () => geom.involuteGear({ teeth: 20, module: 0.1, thickness: 0.5, boreRadius: 0.3 }), size: [2.2, 0.5, 2.2] },
  sdfMesh: { params: { primitives: [{ prim: 'sphere', pos: [0, 0, 0], params: [1] }], bounds: [-1.5, -1.5, -1.5, 1.5, 1.5, 1.5], resolution: 32 }, mesh: () => geom.sdfMesh((x, y, z) => Math.hypot(x, y, z) - 1, { bounds: [-1.5, -1.5, -1.5, 1.5, 1.5, 1.5], resolution: 32 }), size: [2, 2, 2], volume: 4 / 3 * Math.PI },
  terrainMesh: { params: { heightfield: ramp, size: 20 }, mesh: () => geom.terrainMesh(ramp, null, null, { size: 20 }), size: [20, 4, 20] },
  text3D: { params: { text: 'I', size: 2, depth: 0.5, bevel: 0 }, mesh: () => geom.text3D('I', { size: 2, depth: 0.5, bevel: 0 }), size: [null, 2, 0.5] },
  raw: { params: { positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 2] }, mesh: () => geom.raw({ positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 2] }), size: [1, 1, 0] },
};

const sameSize = (is, want, what) => want.forEach((w, k) => {
  if (w !== null) assert.ok(Math.abs(is[k] - w) <= 0.012 * Math.max(w, 0.1), `${what} is ${[...is].map((v) => +v.toFixed(3))}, expected ${want}`);
});
const corner = (m, i) => m.positions.subarray(m.indices[i] * 3, m.indices[i] * 3 + 3);
const triangle = (m, t) => {
  const [a, b, c] = [0, 1, 2].map((k) => corner(m, t + k)), u = a.map((v, k) => b[k] - v), w = a.map((v, k) => c[k] - v);
  return { a, b, c, face: [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]] };
};
const volumeOf = (m) => { let v = 0; for (let t = 0; t < m.indices.length; t += 3) { const { a, face } = triangle(m, t); v += a[0] * face[0] + a[1] * face[1] + a[2] * face[2]; } return v / 6; };
/** Edges that are not shared by exactly two triangles. Points at the same place count as one. */
const openEdges = (m) => {
  const points = new Map(), edges = new Map(), name = (i) => { const k = [...corner(m, i)].map((v) => Math.round(v * 1e5)).join(); return points.get(k) ?? points.set(k, points.size).get(k); };
  for (let t = 0; t < m.indices.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => name(t + k));
    if (a !== b && b !== c && c !== a) for (const e of [[a, b], [b, c], [c, a]]) { const k = e.sort((x, y) => x - y).join(); edges.set(k, (edges.get(k) ?? 0) + 1); }
  }
  return [...edges.values()].filter((n) => n !== 2).length;
};

test('every generator that a document may name is in the table', async () => {
  const { result } = await handleMcpRequest({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'gelatin_capabilities', arguments: {} } });
  assert.deepEqual([...result.structuredContent.geometryGenerators].sort(), Object.keys(SHAPES).sort());
});
test('every shape function is in the table', () => {
  const tools = [
    'computeNormals', 'computeSurfaceDerivatives', 'computePrincipalCurvature',
    'mergeMeshes', 'sdfFromOps', 'transformMesh',
    'validate', 'MeshBuilder', 'grid', 'oceanClipmapGrid',
    'extrude', 'samplePathFrames',
    'createSpline', 'catmullRomSpline', 'cubicBezierSpline', 'nurbsSpline', 'tubeFromCurve',
    'polygonArea', 'pointInPolygon', 'offsetPolygon', 'clipPolygonByLine', 'triangulateContours',
    'voronoiFracture',
  ];
  assert.deepEqual(Object.keys(geom).filter((k) => typeof geom[k] === 'function' && !SHAPES[k] && !tools.includes(k)), []);
  assert.equal(geom.extrude, geom.extrude2D);
});

for (const [name, { params, mesh, size, volume }] of Object.entries(SHAPES)) {
  test(`${name}: the mesh is sound and has the size that was asked for`, () => {
    const m = mesh(), n = m.vertexCount;
    assert.equal(m.positions.length, n * 3); assert.equal(m.normals.length, n * 3); assert.equal(m.uvs.length, n * 2); assert.equal(m.indexCount, m.indices.length);
    for (const list of [m.positions, m.normals, m.uvs, m.attributes]) assert.ok(list.every(Number.isFinite));
    assert.ok(m.indices.every((i) => i < n));
    const span = [0, 1, 2].map((k) => { let lo = Infinity, hi = -Infinity; for (let i = k; i < n * 3; i += 3) { lo = Math.min(lo, m.positions[i]); hi = Math.max(hi, m.positions[i]); } return hi - lo; });
    sameSize(span, size, 'the mesh'); sameSize(m.bounds.size, span, 'mesh.bounds');
    for (let i = 0; i < n * 3; i += 3) assert.ok(Math.abs(Math.hypot(...m.normals.subarray(i, i + 3)) - 1) < 1e-3, 'every normal has length 1');
    let against = 0;
    for (let t = 0; t < m.indices.length; t += 3) {
      const { face } = triangle(m, t), area = Math.hypot(...face), i = m.indices[t] * 3;
      if (area > 1e-9 && (face[0] * m.normals[i] + face[1] * m.normals[i + 1] + face[2] * m.normals[i + 2]) / area < -0.1) against++;
    }
    assert.equal(against, 0, 'triangles that face away from their normals');
    if (volume) {
      assert.equal(openEdges(m), 0, 'a closed shape has no open edges');
      assert.ok(Math.abs(volumeOf(m) / volume - 1) < 0.03, `volume ${volumeOf(m)}, expected ${volume}`);
    }
  });

  const ir = () => createIR({ base: { a: { id: 'a', generator: name, version: '1.0.0', params } } });
  test(`${name}: a document builds the same mesh, and the checker accepts it`, () => {
    const [built] = materializeIRToScene(ir()).objects;
    assert.equal(built.id, 'a');
    sameSize(built.mesh.bounds.size, size, 'the built mesh');
    const found = lintScene(ir()).diagnostics.filter((d) => d.severity === 'error');
    assert.deepEqual(found.map((d) => `${d.code} ${d.message}`), []);
  });
  test(`${name}: planning uses the size of the mesh`, () => {
    const node = evaluateIR(ir()).resolvedNodes.a, { size: real } = mesh().bounds;
    sameSize(node.localBounds.size, real, 'the planned size');
    const plan = planPatch(ir(), { ops: [{ op: 'set_param', target: 'a', pos: [3, 0, 0] }] });
    assert.deepEqual([plan.ok, plan.conflicts], [true, []]);
  });
}

// --- Slopes ---
test('terrain that rises along x leans its normals against x, for a ramp along z against z', () => {
  const along = { x: ramp, z: Float32Array.from({ length: 81 }, (_, i) => Math.floor(i / 9) / 2) }, lean = 4 / 20, up = 1 / Math.hypot(1, lean);
  for (const [axis, heights] of Object.entries(along)) {
    const { normals } = geom.terrainMesh(heights, null, null, { size: 20 }), middle = normals.subarray(40 * 3, 40 * 3 + 3);
    const want = axis === 'x' ? [-lean * up, up, 0] : [0, up, -lean * up];
    want.forEach((w, k) => assert.ok(Math.abs(middle[k] - w) < 1e-3, `${axis}: ${middle}, expected ${want}`));
  }
});
test('terrain has the height of its grid at each point', () => {
  const { positions } = geom.terrainMesh(ramp, null, null, { size: 20 });
  for (const i of [0, 8, 40, 72, 80]) assert.deepEqual([...positions.subarray(i * 3, i * 3 + 3)], [((i % 9) / 8 - 0.5) * 20, ramp[i], (Math.floor(i / 9) / 8 - 0.5) * 20]);
});
