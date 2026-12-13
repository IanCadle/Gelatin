import test from 'node:test';
import assert from 'node:assert/strict';
import { geom, createPRNG } from '../src/index.mjs';
import { compileField } from '../src/field/index.mjs';
import { solveConstraints } from '../src/constraints/index.mjs';
import { buildSdfMeshWasm, loadAllWasm, poissonScatterWasm } from '../src/wasm/index.mjs';

const openEdges = (m) => {
  const id = new Map(), at = (i) => { const k = [0, 1, 2].map((c) => Math.round(m.positions[i * 3 + c] * 1e5)).join(); return id.get(k) ?? (id.set(k, id.size), id.size - 1); }, edges = new Map();
  for (let i = 0; i < m.indices.length; i += 3) {
    const t = [0, 1, 2].map((k) => at(m.indices[i + k]));
    if (new Set(t).size < 3) continue;
    for (let k = 0; k < 3; k++) { const [a, b] = [t[k], t[(k + 1) % 3]], e = `${Math.min(a, b)},${Math.max(a, b)}`; edges.set(e, (edges.get(e) ?? 0) + 1); }
  }
  return [...edges.values()].filter((n) => n !== 2).length;
};

test('MESH-22: different text and fraction seeds give different numbers', () => {
  const first = ['forest-1', 'forest-2', 0.3, 0.5, 1, 2].map((s) => createPRNG(s).next());
  assert.equal(new Set(first).size, first.length);
  assert.equal(createPRNG('forest-1').next(), first[0]);
});
test('FIELD-1: JavaScript operators on a field throw', () => {
  for (const f of [({ pos }) => pos.x * 2, ({ pos }) => Math.sin(pos.x), ({ pos }) => (pos.x > 0 ? 1 : 0)]) assert.throws(() => compileField(f), TypeError);
});
test('FIELD-2: shared sub-expressions compile quickly', () => {
  const t = performance.now();
  compileField(({ pos }) => { let x = pos.x; for (let i = 0; i < 22; i++) x = x.mul(x).add(0.1); return x; });
  assert.ok(performance.now() - t < 500);
});
test('FIELD-2: the field hash does not depend on what was compiled before', () => {
  const f = ({ pos }) => pos.x.sin().add(0.25), a = compileField(f).hash;
  compileField(({ pos }) => pos.y.cos().mul(3));
  assert.equal(compileField(f).hash, a);
});
test('FIELD-3: uniform defaults reach the shader', () => {
  assert.match(compileField(({ uniform }) => uniform('tint', 'vec3', [0.05, 0.8, 0.05])).wgsl, /0\.05,\s*0\.8,\s*0\.05/);
});
test('FIELD-9: constants that are not finite throw', () => {
  assert.throws(() => compileField(({ pos }) => pos.x.min(Infinity)), TypeError);
  assert.throws(() => compileField(({ pos }) => pos.x.mul(NaN)), TypeError);
});
test('GEOM-3: beveled cones are closed', () => {
  assert.equal(openEdges(geom.cylinder(0, 0.5, 1, 32, 0.1)), 0);
  assert.equal(openEdges(geom.cylinder(0.05, 1, 1, 16, 0.1)), 0);
});
test('GEOM-4: a round loft has no lighting seam', () => {
  const ring = (y) => Array.from({ length: 12 }, (_, i) => [Math.cos(i / 6 * Math.PI), y, Math.sin(i / 6 * Math.PI)]);
  const m = geom.loftSpline([ring(0), ring(1)], { capStart: false, capEnd: false });
  for (let k = 0; k < 3; k++) assert.ok(Math.abs(m.normals[k] - m.normals[12 * 3 + k]) < 1e-3);
});
test('CONS-4: ground() works without a height sampler', () => {
  const r = solveConstraints([{ id: 'plinth', pos: [0, 5, 0], bounds: { min: [-1, -0.2, -1], max: [1, 0.2, 1] } }], [{ kind: 'ground', subject: 'plinth' }]);
  assert.ok(Math.abs(r.resolvedNodes.plinth.pos[1] - 0.2) < 1e-6);
});
test('WASM-1: scatter keeps to the height limit when the other limit is infinite', async () => {
  await loadAllWasm().catch(() => null);
  const side = 64, mask = Float32Array.from({ length: side * side }, (_, i) => (i % side) / side * 10);
  for (const forceJs of [true, false]) {
    const a = poissonScatterWasm({ countMax: 400, minDist: 1, worldSize: 32, seed: 1, mask, maskSide: side, minHeight: 5, forceJs });
    const b = poissonScatterWasm({ countMax: 400, minDist: 1, worldSize: 32, seed: 1, mask, minHeight: 5, maxHeight: Infinity, forceJs });
    assert.ok(a.count > 0);
    assert.equal(b.count, a.count);
  }
});
test('WASM-4: unknown SDF names throw', () => {
  assert.throws(() => buildSdfMeshWasm([{ prim: 'cone' }]), RangeError);
  assert.throws(() => buildSdfMeshWasm([{ prim: 'sphere' }, { prim: 'box', combine: 'substract' }]), RangeError);
});
