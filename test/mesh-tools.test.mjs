// raw, transformMesh and mergeMeshes: nothing of a mesh is lost, and broken lists are named.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mat4 } from '../src/core/index.mjs';
import { geom } from '../src/geom/index.mjs';
import { near, warningsOf } from './helpers/glb.mjs';

const full = () => {
  const ball = geom.sphere(1, 5, 4), n = ball.vertexCount, some = (size, f) => Float32Array.from({ length: n * size }, (_, i) => f(i));
  return {
    ...ball, uvs1: some(2, (i) => i / 100), colors: some(3, (i) => (i % 5) / 5), joints: Uint16Array.from({ length: n * 4 }, (_, i) => i % 3), weights: some(4, () => 0.25),
    tangents: some(4, (i) => [1, 0, 0, 1][i % 4]), morphTargets: [{ name: 'puff', positions: some(3, (i) => Math.sin(i) / 4), normals: some(3, (i) => Math.cos(i) / 4) }],
  };
};
const MATRICES = { turned: mat4.fromTRS([1, 2, 3], [0.4, 1, -0.3], [1, 2, 0.5]), mirrored: mat4.fromTRS([1, 2, 3], [0.4, 1, -0.3], [-1, 2, 0.5]) };
const morphed = (m, list) => m[list].map((v, i) => v + m.morphTargets[0][list][i]);
const unit = (list) => list.map((v, i) => v / Math.hypot(...list.subarray(i - (i % 3), i - (i % 3) + 3)));

test('a transformed mesh keeps its colours, second UV set, joints, tangents and morph targets', () => {
  const mesh = full();
  for (const [name, matrix] of Object.entries(MATRICES)) {
    const out = geom.transformMesh(mesh, matrix);
    for (const part of ['uvs', 'uvs1', 'colors', 'joints', 'weights', 'attributes']) assert.deepEqual(out[part], mesh[part], part);
    // Morphing first and then transforming gives the same shape
    const { morphTargets, ...still } = mesh;
    const expected = geom.transformMesh({ ...still, positions: morphed(mesh, 'positions'), normals: morphed(mesh, 'normals') }, matrix);
    near(morphed(out, 'positions'), expected.positions, 1e-5);
    near(unit(morphed(out, 'normals')), expected.normals, 1e-5);
    const x = matrix.slice(0, 3), l = Math.hypot(...x);
    near(out.tangents.slice(0, 4), [...x.map((v) => v / l), name === 'mirrored' ? -1 : 1], 1e-6);
  }
  assert.throws(() => geom.transformMesh(mesh, [2, 0, 0]), /matrix must be 16 finite numbers/);
});

test('merging keeps colours, second UV set and joints, and fills them in where a mesh has none', () => {
  const mesh = full(), plain = geom.bevelBox(1, 1, 1, 0), n = mesh.vertexCount;
  delete mesh.morphTargets;
  const out = geom.mergeMeshes([mesh, { positions: plain.positions, indices: plain.indices }]);
  for (const [part, size] of [['uvs1', 2], ['colors', 3], ['joints', 4], ['weights', 4]]) assert.deepEqual(out[part].slice(0, n * size), mesh[part], part);
  assert.deepEqual([...out.colors.slice(n * 3, n * 3 + 3), ...out.weights.slice(n * 4, n * 4 + 4)], [1, 1, 1, 1, 0, 0, 0]);
  assert.deepEqual(out.uvs1.slice(n * 2), out.uvs.slice(n * 2));
  assert.deepEqual(out.indices.slice(mesh.indexCount), plain.indices.map((i) => i + n));
  // Matching morph targets are preserved across merged meshes; mismatched morph targets warn and are dropped.
  const m1 = full(), m2 = full();
  let mergedMorphs;
  assert.deepEqual(warningsOf(() => { mergedMorphs = geom.mergeMeshes([m1, m2]); }), []);
  assert.equal(mergedMorphs.morphTargets.length, 1);
  assert.equal(mergedMorphs.morphTargets[0].name, 'puff');
  assert.deepEqual(mergedMorphs.morphTargets[0].positions.slice(0, n * 3), m1.morphTargets[0].positions);
  assert.deepEqual(mergedMorphs.morphTargets[0].positions.slice(n * 3), m2.morphTargets[0].positions);
  assert.deepEqual(mergedMorphs.morphTargets[0].normals.slice(0, n * 3), m1.morphTargets[0].normals);
  assert.deepEqual(mergedMorphs.morphTargets[0].normals.slice(n * 3), m2.morphTargets[0].normals);
  assert.match(warningsOf(() => geom.mergeMeshes([full(), plain])).join(), /mismatched morph targets/);
  assert.throws(() => geom.mergeMeshes([{ ...plain, topology: 'line-list' }]), /only meshes made of triangles/);
});

test('raw keeps colours, and names a broken list', () => {
  const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0], colors = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  assert.deepEqual([...geom.raw({ positions, colors }).colors], colors);
  for (const [parts, message] of [
    [{ colour: colors }, /"colour"\. Did you mean "colors"\?/], [{ indices: [0, 1, 7] }, /indices\[2\] is 7, but the mesh has 3 vertices/],
    [{ indices: [0, 1] }, /multiple of 3/], [{ uvs: [0, 0, 1] }, /uvs must have 2 numbers for each of the 3 vertices, got 3/],
    [{ normals: [0, 0, 1] }, /normals must have 3 numbers/], [{ colors: [1, 2, 3, NaN, 1, 1, 1, 1, 1] }, /colors\[3\] is NaN/],
  ]) assert.throws(() => geom.raw({ positions, ...parts }), message);
});
