// Item 7.7 (Fixes F43): Opt-in evenSpread on poissonScatterWasm (JS + Rust WASM bit-exact parity),
// 1.x exact legacy seed compatibility by default, and one-time warning on early countMax truncation.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createPRNG } from '../src/core/index.mjs';
import { loadSpatialWasm, poissonScatterWasm } from '../src/wasm/index.mjs';

const spatialApi = await loadSpatialWasm();
const hasWasm = Boolean(spatialApi);

function quadrantCounts(points, count) {
  const q = [0, 0, 0, 0]; // (-,-), (+,-), (-,+), (+,+)
  for (let i = 0; i < count; i++) {
    const x = points[i * 2], z = points[i * 2 + 1];
    q[(x >= 0 ? 1 : 0) | (z >= 0 ? 2 : 0)]++;
  }
  return q;
}

function gridCellCounts(points, count, worldSize, cellsPerSide) {
  const counts = new Int32Array(cellsPerSide * cellsPerSide);
  const half = worldSize * 0.5;
  for (let i = 0; i < count; i++) {
    const gx = Math.min(cellsPerSide - 1, Math.max(0, Math.floor(((points[i * 2] + half) / worldSize) * cellsPerSide)));
    const gz = Math.min(cellsPerSide - 1, Math.max(0, Math.floor(((points[i * 2 + 1] + half) / worldSize) * cellsPerSide)));
    counts[gz * cellsPerSide + gx]++;
  }
  return counts;
}

function assertBoundsAndMinDist(points, count, worldSize, minDist, label) {
  const half = worldSize * 0.5;
  for (let a = 0; a < count; a++) {
    const ax = points[a * 2], az = points[a * 2 + 1];
    assert.ok(Math.abs(ax) <= half * (1 + 1e-5) && Math.abs(az) <= half * (1 + 1e-5), `${label}: point ${a} out of bounds`);
    for (let b = 0; b < a; b++) {
      const d = Math.hypot(ax - points[b * 2], az - points[b * 2 + 1]);
      assert.ok(d >= minDist * (1 - 1e-5), `${label}: points ${a} & ${b} closer than minDist (${d} < ${minDist})`);
    }
  }
}

test('7.7a (F43): evenSpread: true thins evenly across the entire area when countMax is far below capacity (no empty quadrants or large cells)', () => {
  for (const forceJs of hasWasm ? [false, true] : [true]) {
    const tag = forceJs ? 'js' : 'wasm';
    // 100x100 world at minDist=1 has capacity ~7,500; countMax=200 previously clustered into one tiny corner!
    const res = poissonScatterWasm({ countMax: 200, minDist: 1, worldSize: 100, seed: 'f43-even-100', evenSpread: true, forceJs });
    assert.equal(res.backend, tag);
    assert.equal(res.count, 200, `${tag}: expected 200 evenly thinned points, got ${res.count}`);
    assertBoundsAndMinDist(res.points, res.count, 100, 1, `${tag} 100x100`);

    const q = quadrantCounts(res.points, res.count);
    for (let i = 0; i < 4; i++) {
      assert.ok(q[i] >= 25, `${tag}: quadrant ${i} must not be empty or starved (got [${q.join(', ')}])`);
    }
    const cells = gridCellCounts(res.points, res.count, 100, 4);
    for (let i = 0; i < cells.length; i++) {
      assert.ok(cells[i] >= 3, `${tag}: 4x4 cell ${i} must be populated (got ${cells[i]}, all=[${[...cells].join(',')}])`);
    }

    // Masked & variable-density even spread: two separated valid halves (x < -10 and x > +10)
    const side = 33;
    const mask = new Float32Array(side * side);
    for (let r = 0; r < side; r++) {
      for (let c = 0; c < side; c++) {
        const x = (c / (side - 1)) * 100 - 50;
        mask[r * side + c] = Math.abs(x) >= 10 ? 5 : 0;
      }
    }
    const masked = poissonScatterWasm({
      countMax: 120, minDist: 1, worldSize: 100, seed: 'f43-islands',
      mask, minHeight: 3, densityFn: (_x, z) => (z >= 0 ? 1.0 : 0.4), evenSpread: true, forceJs,
    });
    assert.ok(masked.count >= 100 && masked.count <= 120, `${tag} masked count=${masked.count}`);
    assertBoundsAndMinDist(masked.points, masked.count, 100, 1, `${tag} masked`);
    let left = 0, right = 0, posZ = 0, negZ = 0;
    for (let i = 0; i < masked.count; i++) {
      const x = masked.points[i * 2], z = masked.points[i * 2 + 1];
      assert.ok(Math.abs(x) >= 9.5, `${tag}: masked point violated island gap at x=${x}`);
      if (x < 0) left++; else right++;
      if (z >= 0) posZ++; else negZ++;
    }
    assert.ok(left >= 30 && right >= 30, `${tag}: both islands must be evenly filled (left=${left}, right=${right})`);
    assert.ok(posZ > negZ, `${tag}: higher-density half (z>=0) should hold more points (${posZ} vs ${negZ})`);

    // Huge 1000x1000 world with low countMax=80 must stay fast and cover all 4 quadrants
    const t0 = performance.now();
    const huge = poissonScatterWasm({ countMax: 80, minDist: 0.5, worldSize: 1000, seed: 'f43-huge', evenSpread: true, forceJs });
    const dt = performance.now() - t0;
    assert.ok(dt < 200, `${tag}: huge sparse evenSpread must stay fast (${dt.toFixed(1)} ms)`);
    assert.equal(huge.count, 80);
    const qHuge = quadrantCounts(huge.points, huge.count);
    assert.ok(qHuge.every((c) => c >= 8), `${tag}: huge 1km world must populate all 4 quadrants (${qHuge.join(', ')})`);
  }
});

test('7.7b (JS/WASM bit-exact parity): both copies give identical points for the same seed with evenSpread: true', { skip: !hasWasm && 'spatial.wasm not built' }, () => {
  const rng = createPRNG('f43-parity');
  for (let i = 0; i < 30; i++) {
    const side = rng.int(4, 33);
    const useMask = rng.next() < 0.5;
    const useDens = rng.next() < 0.5;
    const mask = useMask ? Float32Array.from({ length: side * side }, () => rng.range(0, 8)) : null;
    const density = useDens ? Float32Array.from({ length: side * side }, () => rng.range(0, 1)) : null;
    const opts = {
      countMax: rng.int(1, 300),
      minDist: rng.range(0.5, 4),
      worldSize: rng.range(12, 120),
      seed: rng.pick([rng.int(0, 1e9), `even-${i}`]),
      evenSpread: true,
      ...(mask ? { mask, minHeight: rng.range(0, 3), maxHeight: rng.range(4, 8) } : {}),
      ...(density ? { density } : {}),
    };
    const w = poissonScatterWasm(opts);
    const j = poissonScatterWasm({ ...opts, forceJs: true });
    assert.equal(w.backend, 'wasm');
    assert.equal(j.backend, 'js');
    assert.equal(w.count, j.count, `case ${i}: count mismatch wasm=${w.count} vs js=${j.count}`);
    assert.deepEqual(w.points, j.points, `case ${i}: WASM and JS points must be bit-identical`);
  }
});

test('7.7c (1.x compatibility + warn-once): default path returns exact legacy points for the same seed and warns once when countMax truncates', () => {
  const origWarn = console.warn;
  const warns = [];
  console.warn = (...args) => warns.push(args.join(' '));
  try {
    const legacyFirst6 = [
      9.973739624023438, -5.655097961425781,
      10.997368812561035, -5.629531383514404,
      10.387640953063965, -4.737707614898682,
    ];
    const legacyLast4 = [
      9.854763984680176, -7.693674087524414,
      13.44919490814209, -1.0151523351669312,
    ];

    // Saturated default call (countMax >= full capacity) and evenSpread: true MUST emit 0 warnings!
    poissonScatterWasm({ countMax: 500, minDist: 4, worldSize: 32, seed: 'f43-saturated-default', forceJs: true });
    if (hasWasm) poissonScatterWasm({ countMax: 500, minDist: 4, worldSize: 32, seed: 'f43-saturated-default', forceJs: false });
    poissonScatterWasm({ countMax: 40, minDist: 1, worldSize: 80, seed: 'f43-even-no-warn', evenSpread: true, forceJs: true });
    if (hasWasm) poissonScatterWasm({ countMax: 40, minDist: 1, worldSize: 80, seed: 'f43-even-no-warn', evenSpread: true, forceJs: false });
    assert.equal(warns.filter((w) => /evenSpread/.test(w)).length, 0, `saturated default & evenSpread must emit 0 truncation warnings, got: ${warns.join(' | ')}`);

    for (const forceJs of hasWasm ? [false, true] : [true]) {
      const def = poissonScatterWasm({ countMax: 60, minDist: 1, worldSize: 64, seed: 'f43-legacy-check', forceJs });
      assert.equal(def.count, 60);
      assert.deepEqual([...def.points.slice(0, 6)], legacyFirst6, `forceJs=${forceJs}: default points must match 1.x legacy output bit-for-bit`);
      assert.deepEqual([...def.points.slice(-4)], legacyLast4, `forceJs=${forceJs}: default trailing points must match 1.x legacy output bit-for-bit`);
      // Confirm legacy clustered into 1 quadrant while evenSpread fills all 4
      const qDef = quadrantCounts(def.points, def.count);
      assert.ok(qDef.includes(0), 'legacy truncated default leaves empty quadrants');
    }

    // Call truncated default multiple times -> MUST warn EXACTLY ONCE mentioning evenSpread!
    poissonScatterWasm({ countMax: 40, minDist: 1, worldSize: 80, seed: 'f43-warn-2', forceJs: true });
    if (hasWasm) poissonScatterWasm({ countMax: 40, minDist: 1, worldSize: 80, seed: 'f43-warn-3', forceJs: false });

    const spreadWarns = warns.filter((w) => /evenSpread/.test(w));
    assert.equal(spreadWarns.length, 1, `expected exactly 1 default truncation warning mentioning evenSpread, got ${spreadWarns.length}: ${warns.join(' | ')}`);
  } finally {
    console.warn = origWarn;
  }
});

test('7.7d (Types & docs): types/wasm.d.ts declares evenSpread and llms.txt documents it', () => {
  const dts = fs.readFileSync(path.resolve(process.cwd(), 'types/wasm.d.ts'), 'utf8');
  assert.match(dts, /evenSpread\?:\s*boolean/, 'types/wasm.d.ts must declare evenSpread?: boolean');
  const llms = fs.readFileSync(path.resolve(process.cwd(), 'llms.txt'), 'utf8');
  assert.match(llms, /evenSpread/, 'llms.txt must document evenSpread');
});
