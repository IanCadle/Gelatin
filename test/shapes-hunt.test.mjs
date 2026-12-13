// Faults found by building every shape from random and broken settings and checking that it is a closed solid.
import test from 'node:test';
import assert from 'node:assert/strict';
import { geom } from '../src/geom/index.mjs';
import { OrbitCameraController } from '../src/viewer/camera.mjs';

/** Volume inside a mesh, after checking that every edge is shared by two triangles that agree on the outside. */
function solidVolume({ positions: P, indices: I }) {
  const ids = new Map(), edges = new Map();
  const id = (v) => { const key = [0, 1, 2].map((k) => P[v * 3 + k] + 0).join(); if (!ids.has(key)) ids.set(key, ids.size); return ids.get(key); };
  let volume = 0;
  for (let t = 0; t < I.length; t += 3) {
    const [a, b, c] = [I[t], I[t + 1], I[t + 2]], corners = [a, b, c].map(id);
    assert.equal(new Set(corners).size, 3, `triangle ${t / 3} has no area`);
    corners.forEach((p, k) => { const q = corners[(k + 1) % 3], key = p < q ? `${p} ${q}` : `${q} ${p}`; edges.set(key, (edges.get(key) ?? 0) + Math.sign(q - p)); });
    const at = (v, k) => P[v * 3 + k];
    volume += (at(a, 0) * (at(b, 1) * at(c, 2) - at(b, 2) * at(c, 1)) + at(a, 1) * (at(b, 2) * at(c, 0) - at(b, 0) * at(c, 2)) + at(a, 2) * (at(b, 0) * at(c, 1) - at(b, 1) * at(c, 0))) / 6;
  }
  assert.ok([...edges.values()].every((n) => n === 0), 'the surface is open');
  return volume;
}
const area = (p) => Math.abs(p.reduce((sum, a, i) => { const b = p[(i + 1) % p.length]; return sum + a[0] * b[1] - b[0] * a[1]; }, 0)) / 2;

test('end faces with several holes are filled, also where two cuts meet in one corner', () => {
  const outline = Array.from({ length: 21 }, (_, i) => [Math.cos((i / 21) * 2 * Math.PI), Math.sin((i / 21) * 2 * Math.PI)]);
  const holes = [
    [[0.3235, -0.0302], [0.6426, 0.0296], [0.4989, 0.1576]], [[-0.1945, 0.445], [0.0423, 0.269], [-0.0274, 0.5714]],
    [[-0.4653, -0.1534], [-0.4406, -0.0632], [-0.3867, -0.0653], [-0.386, 0.0185], [-0.3617, 0.0875], [-0.4237, 0.1301], [-0.5031, 0.0405], [-0.5282, 0.0127], [-0.6049, -0.0619]],
    [[-0.1524, -0.4078], [-0.1786, -0.5016], [-0.0144, -0.5125], [0.0302, -0.5537], [0.0686, -0.4851], [0.1092, -0.4016], [-0.0152, -0.2632]],
  ];
  const expected = area(outline) - holes.reduce((sum, h) => sum + area(h), 0);
  assert.ok(Math.abs(solidVolume(geom.extrude2D(outline, 1, { holes })) - expected) < 1e-5);
});

test('a tube that tapers to a point is closed, and its shading leans with the taper', () => {
  const path = Array.from({ length: 9 }, (_, i) => [0, i / 8, 0]), cone = geom.tubeSpline(path, 1, { radialSegs: 32, radiusFn: (t) => 0.5 * (1 - t) });
  assert.ok(Math.abs(solidVolume(cone) - (16 * Math.sin(Math.PI / 16) * 0.25) / 3) < 1e-5);
  for (let v = 0; v < 33 * 9; v++) assert.ok(Math.abs(cone.normals[v * 3 + 1] - 0.5 / Math.hypot(1, 0.5)) < 1e-6);
  assert.throws(() => geom.tubeSpline(path, 1, { radiusFn: (t) => 0.5 - t }), /radiusFn must return a radius of 0 or more, got -0.125/);
  assert.throws(() => geom.tubeSpline(path, 1, { radiusFn: 0.5 }), /radiusFn must be a function/);
});

test('settings that are not numbers, or not among the choices, are named', () => {
  const loop = [[0.5, 0], [0.5, 1]], square = [[0, 0], [1, 0], [1, 1]];
  assert.throws(() => geom.lathe(loop, 16, { creaseAngleDeg: NaN }), /lathe: creaseAngleDeg must be a finite number, got NaN/);
  assert.throws(() => geom.lathe(loop, 16, { phiLength: 180 }), /phiLength must be .* in radians .*, got 180/);
  assert.throws(() => geom.tubeSpline([[0, 0, 0], [1, 0, 0]], 0.1, { radialSegs: NaN }), /tubeSpline: radialSegs must be a finite number/);
  assert.throws(() => geom.text3D('A', { align: 'middle' }), /align must be 'left' or 'center' or 'right', got "middle"/);
  assert.throws(() => geom.text3D('A', { bevelSegs: NaN }), /text3D: bevelSegs/);
  assert.throws(() => geom.extrude2D(square, 1, { axis: 'x' }), /axis must be 'y' or 'z', got "x"/);
  assert.throws(() => geom.bevelBox('1', 1, 1), /got "1"/);
  assert.throws(() => geom.text3D('ok 😀'), /"😀" \(U\+1F600\)/);
  assert.deepEqual(geom.text3D('A\rB').positions, geom.text3D('A\nB').positions);
});

test('normals of meshed distance fields face the same way as the triangles around them', () => {
  const awayShare = ({ positions: P, normals: N, indices: I }) => {
    let away = 0;
    for (let t = 0; t < I.length; t += 3) {
      const [a, b, c] = [I[t], I[t + 1], I[t + 2]], u = [0, 1, 2].map((k) => P[b * 3 + k] - P[a * 3 + k]), v = [0, 1, 2].map((k) => P[c * 3 + k] - P[a * 3 + k]);
      const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      if ([a, b, c].some((i) => n[0] * N[i * 3] + n[1] * N[i * 3 + 1] + n[2] * N[i * 3 + 2] < -1e-9)) away++;
    }
    return away / (I.length / 3);
  };
  const sharp = [
    [{ prim: 'box', rot: [0.4, 0.7, 0.2] }, { prim: 'sphere', combine: 'subtract', pos: [0.3, 0.3, 0.3], params: [0.5] }],
    [{ prim: 'cylinder', params: [0.6, 0.2], rot: [0.3, 0, 0.5] }, { prim: 'torus', combine: 'subtract', params: [0.5, 0.15], pos: [0.1, 0.2, 0] }, { prim: 'box', params: [0.1, 0.7, 0.1], rot: [0, 0.4, 0.9] }],
  ];
  // The few that are left sit on folded triangles, where no direction faces them all
  for (const ops of sharp) {
    const share = awayShare(geom.sdfMesh(geom.sdfFromOps(ops), { resolution: 40, bounds: [-1.2, -1.2, -1.2, 1.2, 1.2, 1.2] }));
    assert.ok(share < 0.001, `${(share * 100).toFixed(2)}% of the triangles have a corner that looks away`);
  }
});

test('a detail setting that would freeze the page is refused, and large ones that work are not', () => {
  const square = [[0, 0], [1, 0], [1, 1], [0, 1]], path = [[0, 0, 0], [1, 0, 0], [1, 1, 0]];
  for (const [make, setting] of [
    [() => geom.bevelBox(1, 1, 1, 0.1, 1e6), 'bevelSegs'], [() => geom.sphere(1, 32000, 32000), 'widthSegs'], [() => geom.cylinder(1, 1, 1, 1e9), 'segs'],
    [() => geom.torus(1, 0.1, 1e9), 'majorSegs'], [() => geom.plane(1, 1, 1e5, 1e5), 'segX'], [() => geom.lathe(square, 1e9), 'segs'],
    [() => geom.extrude2D(square, 1, { bevelSize: 0.1, bevelSegs: 1e9 }), 'bevelSegs'], [() => geom.tubeSpline(path, 0.1, { radialSegs: 1e9 }), 'radialSegs'],
    [() => geom.tubeSpline(path, 0.1, { subdivisions: 1e9 }), 'subdivisions'], [() => geom.text3D('Hi', { bevel: 0.01, bevelSegs: 1e9 }), 'bevelSegs'],
    [() => geom.involuteGear({ teeth: 1e9 }), 'teeth'], [() => geom.sdfMesh(() => 1, { resolution: 5000 }), 'resolution'],
  ]) assert.throws(make, (e) => e instanceof RangeError && e.message.includes(`${setting} `) && /and the limit is \d+/.test(e.message), setting);
  assert.equal(geom.plane(1, 1, 1000, 1000).positions.length / 3, 1001 * 1001);
});

test('a model of two centimetres fills the picture like one of two metres', () => {
  const framed = (size) => { const c = new OrbitCameraController(); c.frameBounds(geom.bevelBox(size, size, size, 0)); return c.distance / size; };
  assert.ok(Math.abs(framed(0.02) / framed(2) - 1) < 1e-3, `${framed(0.02)} against ${framed(2)}`);
});
