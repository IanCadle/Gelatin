// Item 7.5 (Fixes F42, F44, F48): WorldStreamer single-LOD partition, atomic parent/child swaps,
// once-reported errors with exponential backoff retries (maxRetries, onChunkError, getErrors), and Recipe 38 true world positions.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  DEFAULT_WORLD_RINGS,
  chunkKey,
  createWorldStreamer,
} from '../src/world/streamer.mjs';

/** Count how many active 2.5D chunks cover world point (x, z) using half-open [min, max). */
function countCovering2D(chunks, x, z) {
  let hits = 0;
  for (const c of chunks) {
    const b = c.bounds;
    if (x >= b.min64[0] && x < b.max64[0] && z >= b.min64[2] && z < b.max64[2]) hits++;
  }
  return hits;
}

/** Count how many active 3D chunks cover world point (x, y, z) using half-open [min, max). */
function countCovering3D(chunks, x, y, z) {
  let hits = 0;
  for (const c of chunks) {
    const b = c.bounds;
    if (
      x >= b.min64[0] && x < b.max64[0]
      && y >= b.min64[1] && y < b.max64[1]
      && z >= b.min64[2] && z < b.max64[2]
    ) hits++;
  }
  return hits;
}

/** Assert zero pairwise interior overlap between any two active chunks. */
function assertNoChunkOverlap(chunks, is3d = false) {
  for (let i = 0; i < chunks.length; i++) {
    const a = chunks[i].bounds;
    for (let j = i + 1; j < chunks.length; j++) {
      const b = chunks[j].bounds;
      const ovX = a.min64[0] < b.max64[0] && b.min64[0] < a.max64[0];
      const ovZ = a.min64[2] < b.max64[2] && b.min64[2] < a.max64[2];
      const ovY = !is3d || (a.min64[1] < b.max64[1] && b.min64[1] < a.max64[1]);
      assert.equal(
        ovX && ovY && ovZ,
        false,
        `Overlapping active chunks ${chunks[i].key} and ${chunks[j].key}`,
      );
    }
  }
}

async function settleStreamer(streamer, pos, fwd = [0, 0, -1], maxSteps = 80) {
  for (let i = 0; i < maxSteps; i++) {
    const st = streamer.update(pos, fwd);
    await streamer.flushInFlight();
    if (st.inFlightJobs === 0 && st.pendingJobs === 0 && st.readyCommitQueue === 0 && i > 0) break;
  }
  streamer.update(pos, fwd);
}

test('7.5a (F42): every covered point on the ground has exactly one LOD level (zero multi-LOD overlap across 3-ring and 5-ring defaults)', async () => {
  const streamer = createWorldStreamer({
    chunkSize: 64,
    rings: [
      { lod: 0, radiusChunks: 2, collider: true },
      { lod: 1, radiusChunks: 3 },
      { lod: 2, radiusChunks: 3 },
    ],
    maxConcurrentJobs: 64,
    maxCommitBytesPerFrame: 64 * 1024 * 1024,
    maxCommitMsPerFrame: 100,
    maxCollidersPerFrame: 64,
    generateChunk: async () => ({ byteLength: 1024 }),
  });

  await settleStreamer(streamer, [10_000_016, 20, -5_000_016]);
  const active = streamer.getActiveChunks();
  assert.ok(active.length > 0, 'must commit active chunks');

  const lods = new Set(active.map((c) => c.lod));
  assert.ok(lods.has(0), 'near camera must include LOD 0');
  assert.ok(lods.has(1), 'mid distance must include LOD 1');
  assert.ok(lods.has(2), 'far distance must include LOD 2');

  // Strict zero pairwise overlap across all active chunks!
  assertNoChunkOverlap(active, false);

  // Every sample point inside the coarse outer ring radius must be covered by EXACTLY 1 active chunk
  const cx0 = 10_000_016, cz0 = -5_000_016;
  const checkR = 500; // well inside LOD 2 (3 * 256m = 768m)
  let checked = 0;
  for (let dz = -checkR; dz <= checkR; dz += 32) {
    for (let dx = -checkR; dx <= checkR; dx += 32) {
      if (Math.hypot(dx, dz) > checkR) continue;
      const wx = cx0 + dx + 0.5, wz = cz0 + dz + 0.5;
      const cov = countCovering2D(active, wx, wz);
      assert.equal(cov, 1, `Point (${wx}, ${wz}) must be covered by exactly 1 LOD level, got ${cov}`);
      checked++;
    }
  }
  assert.ok(checked > 500, `expected dense grid check, checked ${checked}`);
  streamer.dispose();

  // Also check DEFAULT_WORLD_RINGS (5 levels: lod 0..4)
  const s5 = createWorldStreamer({
    chunkSize: 64,
    rings: DEFAULT_WORLD_RINGS,
    maxConcurrentJobs: 256,
    maxCommitBytesPerFrame: 256 * 1024 * 1024,
    maxCommitMsPerFrame: 500,
    maxCollidersPerFrame: 256,
    generateChunk: async () => ({ byteLength: 256 }),
  });
  await settleStreamer(s5, [16, 10, 16], [0, 0, -1], 60);
  const a5 = s5.getActiveChunks();
  assertNoChunkOverlap(a5, false);
  assert.equal(countCovering2D(a5, 16.5, 16.5), 1, 'camera position covered by exactly 1 LOD across 5 default rings');
  assert.equal(countCovering2D(a5, 400.5, 16.5), 1, 'mid ring point covered by exactly 1 LOD');
  assert.equal(countCovering2D(a5, 2500.5, 16.5), 1, 'far ring point covered by exactly 1 LOD');
  s5.dispose();
});

test('7.5b (F42): parent and children swap atomically during both refinement (1->4 / 1->8 in 3D) and coarsening (4->1) with zero holes or overlap', async () => {
  const resolvers = new Map();
  let frameEvents = [];

  const streamer = createWorldStreamer({
    chunkSize: 64,
    mode: '2.5d',
    rings: [
      { lod: 0, radiusChunks: 1 },
      { lod: 1, radiusChunks: 3 },
    ],
    hysteresisChunks: 0.25,
    maxConcurrentJobs: 64,
    maxCommitBytesPerFrame: 64 * 1024 * 1024,
    maxCommitMsPerFrame: 100,
    maxCollidersPerFrame: 64,
    lookAheadSeconds: 0,
    generateChunk({ key }) {
      return new Promise((resolve) => {
        resolvers.set(key, () => resolve({ byteLength: 512 }));
      });
    },
    onCommitChunk({ key }) {
      frameEvents.push(`+${key}`);
      return key;
    },
    onEvictChunk({ key }) {
      frameEvents.push(`-${key}`);
    },
  });

  const resolveAll = async () => {
    const fns = [...resolvers.values()];
    resolvers.clear();
    for (const fn of fns) fn();
    await Promise.resolve();
    await Promise.resolve();
  };

  // Sample centers of the 4 LOD-0 quadrants inside LOD-1 parent 1:0,0,0 ([0,128) x [0,128))
  const quadPts = [[32, 32], [96, 32], [32, 96], [96, 96]];
  const checkCoverageExactlyOne = (stage) => {
    const active = streamer.getActiveChunks();
    assertNoChunkOverlap(active, false);
    for (const [x, z] of quadPts) {
      assert.equal(countCovering2D(active, x, z), 1, `${stage}: point (${x},${z}) must have coverage === 1`);
    }
  };

  // 1. Start at x = 256 so [0, 128)^2 is covered by coarse parent 1:0,0,0 (boxDist = 128 > 64)
  streamer.update([256, 10, 64]);
  await resolveAll();
  streamer.update([256, 10, 64]);
  const parentKey = chunkKey(0, 0, 0, 1);
  assert.ok(streamer.getActiveChunks().some((c) => c.key === parentKey), 'parent 1:0,0,0 must be active at x=256');
  checkCoverageExactlyOne('initial coarse');

  // 2. Move camera into [64, 10, 64] -> parent 1:0,0,0 wants to refine into its 4 LOD-0 children!
  const childKeys = [
    chunkKey(0, 0, 0, 0),
    chunkKey(1, 0, 0, 0),
    chunkKey(0, 0, 1, 0),
    chunkKey(1, 0, 1, 0),
  ];
  streamer.update([64, 10, 64]);
  for (const ck of childKeys) assert.ok(resolvers.has(ck), `child ${ck} must be scheduled for refinement`);

  // Resolve children 1, 2, 3 one at a time -> parent MUST stay active & NONE of the children may commit yet!
  for (let i = 0; i < 3; i++) {
    frameEvents = [];
    const fn = resolvers.get(childKeys[i]);
    resolvers.delete(childKeys[i]);
    fn();
    await Promise.resolve();
    await Promise.resolve();
    streamer.update([64, 10, 64]);
    assert.ok(streamer.getActiveChunks().some((c) => c.key === parentKey), `after ${i + 1}/4 children ready, parent must remain active`);
    for (let j = 0; j <= i; j++) {
      assert.equal(streamer.getActiveChunks().some((c) => c.key === childKeys[j]), false, `child ${childKeys[j]} must NOT commit before all 4 siblings are ready`);
    }
    checkCoverageExactlyOne(`refine partial ${i + 1}/4`);
  }

  // Resolve 4th child -> ATOMIC SWAP in this single update()!
  frameEvents = [];
  const fn4 = resolvers.get(childKeys[3]);
  resolvers.delete(childKeys[3]);
  fn4();
  await Promise.resolve();
  await Promise.resolve();
  streamer.update([64, 10, 64]);

  assert.ok(frameEvents.includes(`-${parentKey}`), 'atomic refinement must evict parent in the swap frame');
  for (const ck of childKeys) {
    assert.ok(frameEvents.includes(`+${ck}`), `atomic refinement must commit child ${ck} in the swap frame`);
    assert.ok(streamer.getActiveChunks().some((c) => c.key === ck), `child ${ck} must be active after swap`);
  }
  assert.equal(streamer.getActiveChunks().some((c) => c.key === parentKey), false, 'parent must no longer be active after swap');
  checkCoverageExactlyOne('after atomic refinement');

  // 3. Move camera back out to [256, 10, 64] -> children want to coarsen back to parent 1:0,0,0!
  await resolveAll();
  streamer.update([256, 10, 64]);
  assert.ok(resolvers.has(parentKey), 'parent 1:0,0,0 must be scheduled for coarsening');
  // While parent is STILL in-flight, all 4 children MUST stay active (zero popping hole!)
  for (const ck of childKeys) {
    assert.ok(streamer.getActiveChunks().some((c) => c.key === ck), `child ${ck} must stay active while coarse parent builds`);
  }
  checkCoverageExactlyOne('coarsen pending');

  // Resolve parent -> ATOMIC COARSEN SWAP in one update()!
  frameEvents = [];
  const pFn = resolvers.get(parentKey);
  resolvers.delete(parentKey);
  pFn();
  await Promise.resolve();
  await Promise.resolve();
  streamer.update([256, 10, 64]);

  assert.ok(frameEvents.includes(`+${parentKey}`), 'atomic coarsening must commit parent in swap frame');
  for (const ck of childKeys) {
    assert.ok(frameEvents.includes(`-${ck}`), `atomic coarsening must evict child ${ck} in swap frame`);
  }
  checkCoverageExactlyOne('after atomic coarsening');
  streamer.dispose();

  // 4. 3D octree mode: zero overlap and exact coverage == 1
  const s3d = createWorldStreamer({
    chunkSize: 64,
    mode: '3d',
    rings: [
      { lod: 0, radiusChunks: 1 },
      { lod: 1, radiusChunks: 2 },
    ],
    maxConcurrentJobs: 128,
    maxCommitBytesPerFrame: 64 * 1024 * 1024,
    maxCommitMsPerFrame: 200,
    generateChunk: async () => ({ byteLength: 256 }),
  });
  await settleStreamer(s3d, [32, 32, 32]);
  const a3d = s3d.getActiveChunks();
  assertNoChunkOverlap(a3d, true);
  assert.equal(countCovering3D(a3d, 32.5, 32.5, 32.5), 1, '3D camera point covered by exactly 1 octree chunk');
  assert.equal(countCovering3D(a3d, 200.5, 32.5, 32.5), 1, '3D outer point covered by exactly 1 octree chunk');
  s3d.dispose();
});

test('7.5c (F48): errors are reported once, retried with exponential backoff up to maxRetries, and exposed via onChunkError & getErrors()', async () => {
  let simMs = 0;
  const callsByKey = new Map();
  const errorCallbacks = [];
  const failKey = chunkKey(0, 0, 0, 0);
  const flakyKey = chunkKey(1, 0, 0, 0);

  const origWarn = console.warn;
  const warns = [];
  console.warn = (...args) => warns.push(args.join(' '));
  try {
    const streamer = createWorldStreamer({
      chunkSize: 64,
      rings: [{ lod: 0, radiusChunks: 1 }],
      maxConcurrentJobs: 16,
      maxCommitBytesPerFrame: 16 * 1024 * 1024,
      maxCommitMsPerFrame: 100,
      maxRetries: 3,
      retryBaseDelayMs: 100,
      nowFn: () => simMs,
      onChunkError: (info) => errorCallbacks.push({ ...info }),
      async generateChunk({ key }) {
        const n = (callsByKey.get(key) ?? 0) + 1;
        callsByKey.set(key, n);
        if (key === failKey) throw new Error(`permanent failure on ${key}`);
        if (key === flakyKey && n <= 2) throw new Error(`transient failure #${n}`);
        return { byteLength: 256 };
      },
    });

    assert.equal(typeof streamer.getErrors, 'function', 'WorldStreamer must expose getErrors()');

    // Attempt 1 at t = 0
    streamer.update([16, 0, 16]);
    await streamer.flushInFlight();
    assert.equal(callsByKey.get(failKey), 1, 'attempt 1 ran at t=0');
    assert.equal(callsByKey.get(flakyKey), 1, 'flaky attempt 1 ran at t=0');

    // Reported ONCE on first error!
    assert.equal(errorCallbacks.filter((e) => e.key === failKey).length, 1, 'onChunkError must report failKey once');
    assert.equal(errorCallbacks.filter((e) => e.key === flakyKey).length, 1, 'onChunkError must report flakyKey once');
    assert.ok(warns.some((w) => w.includes(failKey) && w.includes('permanent failure')), 'console warnOnce must report chunk error');

    const errs1 = streamer.getErrors();
    const fe1 = errs1.find((e) => e.key === failKey);
    assert.ok(fe1, 'getErrors() must list failing chunk');
    assert.equal(fe1.attempts, 1);
    assert.equal(fe1.exhausted, false);
    assert.equal(fe1.nextRetryAtMs, 100);

    // Calling update() 20 times BEFORE backoff expires (t = 10..90) MUST NOT retry!
    for (let t = 10; t <= 90; t += 10) {
      simMs = t;
      streamer.update([16, 0, 16]);
      await streamer.flushInFlight();
    }
    assert.equal(callsByKey.get(failKey), 1, 'must NOT retry before first backoff delay (100 ms)');

    // Retry #1 at t = 100 (delay 100 ms -> next delay 200 ms -> nextRetryAtMs = 300)
    simMs = 100;
    streamer.update([16, 0, 16]);
    await streamer.flushInFlight();
    assert.equal(callsByKey.get(failKey), 2, 'retry #1 ran at t=100');
    assert.equal(callsByKey.get(flakyKey), 2, 'flaky retry #1 ran at t=100');

    // Before second backoff (200 ms -> t = 300), MUST NOT retry!
    simMs = 250;
    streamer.update([16, 0, 16]);
    await streamer.flushInFlight();
    assert.equal(callsByKey.get(failKey), 2, 'must NOT retry before growing 2nd delay (t=300)');

    // Retry #2 at t = 300 (flakyKey succeeds on attempt 3; failKey fails -> next delay 400 ms -> t=700)
    simMs = 300;
    streamer.update([16, 0, 16]);
    await streamer.flushInFlight();
    streamer.update([16, 0, 16]);
    assert.equal(callsByKey.get(failKey), 3, 'retry #2 ran at t=300');
    assert.equal(callsByKey.get(flakyKey), 3, 'flaky retry #2 succeeded on attempt 3');
    assert.ok(streamer.getActiveChunks().some((c) => c.key === flakyKey), 'recovered flaky chunk must commit');
    assert.equal(streamer.getErrors().some((e) => e.key === flakyKey), false, 'recovered chunk must clear from getErrors()');

    // Before third backoff (400 ms -> t = 700), MUST NOT retry!
    simMs = 699;
    streamer.update([16, 0, 16]);
    await streamer.flushInFlight();
    assert.equal(callsByKey.get(failKey), 3, 'must NOT retry before growing 3rd delay (t=700)');

    // Retry #3 (final retry, attempt 4 = 1 + maxRetries) at t = 700 -> exhausted!
    simMs = 700;
    streamer.update([16, 0, 16]);
    await streamer.flushInFlight();
    assert.equal(callsByKey.get(failKey), 4, 'final retry #3 ran at t=700');

    const feFinal = streamer.getErrors().find((e) => e.key === failKey);
    assert.ok(feFinal && feFinal.exhausted === true && feFinal.attempts === 4 && feFinal.nextRetryAtMs === null);

    // Advance far into the future and hammer update() -> NEVER calls failing builder again!
    for (let i = 1; i <= 25; i++) {
      simMs = 700 + i * 10_000;
      streamer.update([16, 0, 16]);
      await streamer.flushInFlight();
    }
    assert.equal(callsByKey.get(failKey), 4, 'exhausted chunk must never exceed 1 + maxRetries calls');
    assert.equal(errorCallbacks.filter((e) => e.key === failKey).length, 1, 'onChunkError must STILL have fired only ONCE for failKey');
    assert.equal(warns.filter((w) => w.includes(failKey)).length, 1, 'console warning must have fired only ONCE for failKey');
    streamer.dispose();

    // Also verify maxRetries: 0 tries once and stops immediately
    let zeroCalls = 0;
    const s0 = createWorldStreamer({
      chunkSize: 64,
      rings: [{ lod: 0, radiusChunks: 1 }],
      maxRetries: 0,
      nowFn: () => simMs,
      generateChunk: async ({ key }) => {
        if (key === failKey) { zeroCalls++; throw new Error('zero-retry boom'); }
        return { byteLength: 64 };
      },
    });
    s0.update([16, 0, 16]);
    await s0.flushInFlight();
    simMs += 60_000;
    s0.update([16, 0, 16]);
    await s0.flushInFlight();
    assert.equal(zeroCalls, 1, 'maxRetries: 0 must attempt once and never retry');
    assert.equal(s0.getErrors().find((e) => e.key === failKey)?.exhausted, true);
    s0.dispose();
  } finally {
    console.warn = origWarn;
  }
});

test('7.5d (F44): Recipe 38 in llms-cookbook.txt uses true Float64 world positions and types/world.d.ts declares retry/error API', () => {
  const cookbook = fs.readFileSync(path.resolve(process.cwd(), 'llms-cookbook.txt'), 'utf8');
  const start = cookbook.indexOf('### 38.');
  const end = cookbook.indexOf('### 39.');
  assert.ok(start >= 0 && end > start, 'Recipe 38 section must exist in llms-cookbook.txt');
  const r38 = cookbook.slice(start, end);

  assert.doesNotMatch(r38, /pos:\s*\[\s*relOrigin32\[0\]/, 'Recipe 38 must NOT pass relOrigin32 to viewer.add() transform.pos (F44)');
  assert.match(r38, /bounds\.origin64\[0\]/, 'Recipe 38 must place chunks at true world bounds.origin64');
  assert.doesNotMatch(r38, /eye:\s*\[\s*24\s*,\s*18\s*,\s*36\s*\]/, 'Recipe 38 camera must match the 10,000 km world position rather than [24, 18, 36]');

  const worldDts = fs.readFileSync(path.resolve(process.cwd(), 'types/world.d.ts'), 'utf8');
  assert.match(worldDts, /maxRetries\?:\s*number/, 'types/world.d.ts must declare maxRetries');
  assert.match(worldDts, /onChunkError\?:/, 'types/world.d.ts must declare onChunkError');
  assert.match(worldDts, /getErrors\(\)/, 'types/world.d.ts must declare getErrors()');
});
