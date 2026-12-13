import test from 'node:test';
import assert from 'node:assert/strict';
import * as wasm from '../src/wasm/index.mjs';
import * as engine from '../src/index.mjs';
import { sdfFromOps } from '../src/geom/index.mjs';
import { createPRNG } from '../src/core/index.mjs';

const { erodeHeightfieldWasm, buildSdfMeshWasm, poissonScatterWasm } = wasm;

const loadError = await wasm.loadAllWasm().then(() => null, (err) => err);
// dist/ is not in git, so a fresh checkout has no kernels until they are built
const missing = loadError?.code === 'ENOENT' || /ENOENT/.test(String(loadError?.message));
if (loadError && !missing) throw loadError;
const kernel = { skip: missing ? 'kernels are not built: run `npm run build:wasm`' : false };

/** Run fn and return its warnings. */
function warnings(fn) {
  const original = console.warn, seen = [];
  console.warn = (...a) => seen.push(a.join(' '));
  try { fn(); } finally { console.warn = original; }
  return seen;
}

function same(a, b, keys, what) {
  assert.equal(a.backend, 'wasm', what);
  assert.equal(b.backend, 'js', what);
  for (const key of keys) {
    assert.equal(a[key].length, b[key].length, `${what}: ${key} length`);
    const i = a[key].findIndex((v, k) => v !== b[key][k]);
    assert.equal(i, -1, `${what}: ${key}[${i}] is ${a[key][i]} in WASM and ${b[key][i]} in JS`);
  }
}

const PARAMS = {
  sphere: (a) => [a],
  box: (a, b, c) => [a, b, c],
  cylinder: (a, b) => [a, b],
  torus: (a, b) => [a, a * 0.5 * Math.min(1, b / a)],
  capsule: (a, b) => [a * 0.6, b],
};
function randomShapes(rng, size) {
  return Array.from({ length: rng.int(1, 6) }, (_, k) => {
    const prim = rng.pick(Object.keys(PARAMS));
    const combine = k ? rng.pick(['union', 'subtract', 'intersect', 'smoothUnion', 'smoothSubtract', 'smoothIntersect']) : 'union';
    const part = () => rng.range(0.2, 0.6) * size;
    return {
      prim,
      combine,
      pos: [0, 1, 2].map(() => rng.signed() * 0.4 * size),
      rot: [0, 1, 2].map(() => rng.signed() * 3),
      params: PARAMS[prim](part(), part(), part()),
      ...(combine.startsWith('smooth') ? { smoothK: rng.range(0.02, 0.3) * size } : {}),
    };
  });
}

test('SDF meshing gives the same mesh in WASM and JavaScript', kernel, () => {
  const rng = createPRNG('sdf agreement');
  let meshed = 0;
  warnings(() => {
    for (let i = 0; i < 60; i++) {
      const size = rng.pick([1e-3, 1, 100]);
      const ops = randomShapes(rng, size);
      const opts = { resolution: rng.int(6, 28), boundsHalf: size * rng.pick([0.7, 1.6]) };
      const run = (forceJs) => {
        try { return buildSdfMeshWasm(ops, { ...opts, forceJs }); } catch (err) { return err; }
      };
      const a = run(false), b = run(true);
      if (a instanceof Error || b instanceof Error) {
        // Carving everything away is a fair result, but both must say so
        assert.match(String(a.message), /surface is empty/);
        assert.equal(a.message, b.message);
        continue;
      }
      meshed++;
      same(a, b, ['positions', 'normals', 'uvs', 'attributes', 'indices'], `shape ${i}`);
    }
  });
  assert.ok(meshed > 40, `only ${meshed} shapes had a surface`);
});

test('erosion gives the same ground in WASM and JavaScript', kernel, () => {
  const rng = createPRNG('erosion agreement');
  for (let i = 0; i < 40; i++) {
    const side = rng.int(3, 60);
    const ground = Float32Array.from({ length: side * side }, () => rng.range(0, 8));
    const opts = { cellSize: rng.range(0.2, 4), steps: rng.int(0, 40), rain: rng.range(0, 0.3), talus: rng.range(0, 1.5) };
    same(erodeHeightfieldWasm(ground, side, opts), erodeHeightfieldWasm(ground, side, { ...opts, forceJs: true }), ['height', 'moisture', 'curvature'], `ground ${i}`);
  }
});

const randomScatter = (rng, i) => {
  const side = rng.int(2, 40);
  const mask = rng.next() < 0.6 ? Float32Array.from({ length: side * side }, () => rng.range(0, 8)) : null;
  return {
    countMax: rng.int(1, 600),
    minDist: rng.range(0.1, 3),
    worldSize: rng.range(1, 60),
    seed: rng.pick([rng.int(0, 1e9), `seed ${i}`, rng.next()]),
    mask,
    ...(mask && rng.next() < 0.5 ? { maxSlope: rng.range(0, 6) } : {}),
    ...(mask && rng.next() < 0.5 ? { minHeight: rng.range(0, 4) } : {}),
    ...(mask && rng.next() < 0.5 ? { maxHeight: rng.range(4, 8) } : {}),
  };
};

test('scatter gives the same points in WASM and JavaScript', kernel, () => {
  const rng = createPRNG('scatter agreement');
  for (let i = 0; i < 80; i++) {
    const opts = randomScatter(rng, i);
    same(poissonScatterWasm(opts), poissonScatterWasm({ ...opts, forceJs: true }), ['points'], `scatter ${i}`);
  }
});

test('scatter keeps its distance, stays inside the square and obeys the mask', () => {
  const rng = createPRNG('scatter limits');
  for (let i = 0; i < 40; i++) {
    const o = randomScatter(rng, i);
    const { points: P, count } = poissonScatterWasm({ ...o, forceJs: true });
    assert.ok(count <= o.countMax);
    for (let a = 0; a < count; a++) {
      assert.ok(Math.max(Math.abs(P[a * 2]), Math.abs(P[a * 2 + 1])) <= o.worldSize / 2 * (1 + 1e-6));
      for (let b = 0; b < a; b++) {
        assert.ok(Math.hypot(P[a * 2] - P[b * 2], P[a * 2 + 1] - P[b * 2 + 1]) >= o.minDist * (1 - 1e-5), `scatter ${i}`);
      }
    }
  }
  // Ground that rises along x: the height limits become limits on x
  const side = 33;
  const ramp = Float32Array.from({ length: side * side }, (_, k) => k % side);
  const { points, count } = poissonScatterWasm({ countMax: 500, minDist: 0.5, worldSize: 32, mask: ramp, minHeight: 8, maxHeight: 20, forceJs: true });
  assert.ok(count > 100);
  for (let k = 0; k < count; k++) assert.ok(points[k * 2] >= -8 - 1e-4 && points[k * 2] <= 4 + 1e-4, `x ${points[k * 2]}`);
  assert.equal(poissonScatterWasm({ mask: ramp, worldSize: 32, maxSlope: 0.5, forceJs: true }).count, 0);
});

test('every different seed scatters differently, and the same seed repeats', () => {
  const run = (seed, forceJs) => poissonScatterWasm({ seed, countMax: 50, forceJs }).points.join();
  for (const forceJs of missing ? [true] : [false, true]) {
    const seeds = ['oak', 'pine', 'a', 'b', '', 1, 2, 1.5, 1.25, -1];
    assert.equal(new Set(seeds.map((s) => run(s, forceJs))).size, seeds.length);
    for (const s of seeds) assert.equal(run(s, forceJs), run(s, forceJs));
  }
});

test('an SDF cut by its cube is closed and says so', () => {
  const ops = [{ prim: 'sphere', combine: 'union', params: [1] }];
  for (const forceJs of missing ? [true] : [false, true]) {
    let cut, whole;
    const seen = warnings(() => {
      cut = buildSdfMeshWasm(ops, { boundsHalf: forceJs ? 0.8 : 0.81, resolution: 20, forceJs });
      whole = buildSdfMeshWasm(ops, { boundsHalf: 1.5, resolution: 20, forceJs });
    });
    assert.equal(seen.filter((w) => /cut flat/.test(w)).length, 1, seen.join('\n'));
    for (const m of [cut, whole]) {
      const edges = new Map();
      for (let i = 0; i < m.indices.length; i += 3) {
        for (let k = 0; k < 3; k++) {
          const a = m.indices[i + k], b = m.indices[i + (k + 1) % 3];
          edges.set(`${a}_${b}`, (edges.get(`${a}_${b}`) ?? 0) + 1);
          edges.set(`${b}_${a}`, (edges.get(`${b}_${a}`) ?? 0) - 1);
        }
      }
      assert.ok([...edges.values()].every((c) => c === 0));
    }
    assert.ok(Math.abs(whole.bounds.max[0] - 1) < 0.05);
  }
});

test('sdfFromOps is what the mesh kernels build', () => {
  const rng = createPRNG('sdf distance');
  warnings(() => {
    for (let i = 0; i < 20; i++) {
      const ops = randomShapes(rng, 1).slice(0, 1);
      const sdf = sdfFromOps(ops);
      const { positions: P } = buildSdfMeshWasm(ops, { resolution: 40, boundsHalf: 2, forceJs: missing });
      for (let k = 0; k < P.length; k += 3) assert.ok(Math.abs(sdf(P[k], P[k + 1], P[k + 2])) < 0.06, `${ops[0].prim}`);
    }
  });
});

test('wrong SDF shapes, options and grids are refused with a useful name', () => {
  const ball = { prim: 'sphere', combine: 'union' };
  assert.throws(() => buildSdfMeshWasm([{ ...ball, prim: 'spere' }]), /spere.*sphere/s);
  assert.throws(() => buildSdfMeshWasm([ball, { ...ball, combine: 'substract' }]), /substract.*subtract/s);
  assert.throws(() => buildSdfMeshWasm([{ ...ball, radius: 1 }]), /radius/);
  assert.throws(() => buildSdfMeshWasm([{ ...ball, pos: [0, NaN, 0] }]), /pos/);
  assert.throws(() => buildSdfMeshWasm([]), /non-empty array/);
  assert.throws(() => buildSdfMeshWasm([ball], { resolutoin: 20 }), /resolutoin.*resolution/s);
  assert.throws(() => poissonScatterWasm({ minDistance: 2 }), /minDistance.*minDist/s);
  assert.throws(() => poissonScatterWasm({ mask: new Float32Array(10) }), /square/);
  assert.throws(() => erodeHeightfieldWasm(new Float32Array(16), 4, { stepz: 2 }), /stepz.*steps/s);
  assert.throws(() => erodeHeightfieldWasm([0, 0, 0, 0, NaN, 0, 0, 0, 0], 3), /index 4/);
});

test('the kernels that were never faster are gone', () => {
  for (const name of ['checkOverlapsWasm', 'capsuleSweepHeightfieldWasm', 'bakeShoreMapWasm', 'quantizeHeightfieldWasm', 'sampleHeightWasm', 'selectExecutionBackend', 'buildInvoluteGearWasm']) {
    assert.ok(!(name in wasm) && !(name in engine), name);
  }
});
