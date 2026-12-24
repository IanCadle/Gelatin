// Review fixes, world lane: height tile loads that fail (D1), brush edits that race a tile build (D2),
// commit callbacks that throw in the middle of a WorldStreamer pump (D3), and older defects next to them (Extra).
import test from 'node:test';
import assert from 'node:assert/strict';

import { createWorldStreamer } from '../src/world/index.mjs';
import { createCdlodTerrain } from '../src/world/terrain-cdlod.mjs';

const RES = 33;
const flat = (height, side = RES) => new Float32Array(side * side).fill(height);
const settle = () => new Promise((resolve) => setImmediate(resolve));

/** Stop the clock and collect warnings. */
function harness(t) {
  const env = { ms: 1000, warnings: [] };
  t.mock.method(performance, 'now', () => env.ms);
  t.mock.method(console, 'warn', (...args) => { env.warnings.push(args.join(' ')); });
  return env;
}

// Two LOD levels over 1024 m: from HIGH the root tile is selected, from LOW its four children are.
const TWO_LEVELS = { worldSize: 1024, tileResolution: RES, lodLevels: 2, minHeight: 0, maxHeight: 100 };
const HIGH = [0, 3000, 0];
const LOW = [0, 50, 0];

// ---------------------------------------------------------------------------------------------------------------
// D1: failed tile loads
// ---------------------------------------------------------------------------------------------------------------

test('D1: a height tile whose loadTile() failed is retried after a backoff and replaces the placeholder', async (t) => {
  const env = harness(t);
  let calls = 0;
  const terrain = createCdlodTerrain(null, {
    id: 'd1-retry',
    tileResolution: RES,
    lodLevels: 1,
    heightSource: {
      async loadTile() {
        if (++calls === 1) throw new Error('503 from the tile server');
        return flat(7);
      },
    },
  });

  for (let i = 0; i < 40; i++) { terrain.update([0, 40, 0]); await settle(); }
  assert.equal(calls, 1, 'no retry before the backoff has passed');
  assert.equal(terrain.getHeightAt(1, 1), 0, 'the placeholder stands in meanwhile');

  env.ms += 60_000;
  terrain.update([0, 40, 0]);
  await settle();
  assert.equal(calls, 2, 'the failed tile is asked for again');
  assert.equal(terrain.getHeightAt(1, 1), 7, 'real heights replace the placeholder');

  env.ms += 60_000;
  terrain.update([0, 40, 0]);
  await settle();
  assert.equal(calls, 2, 'a loaded tile is not loaded again');
  assert.equal(env.warnings.length, 1, `one warning for the failure, got ${JSON.stringify(env.warnings)}`);
  assert.match(env.warnings[0], /d1-retry.*503 from the tile server/);
  terrain.dispose();
});

test('D1: a tile that keeps failing backs off but is never given up, also with a coarser tile standing in', async (t) => {
  const env = harness(t);
  let down = true;
  let childCalls = 0;
  const terrain = createCdlodTerrain(null, {
    ...TWO_LEVELS,
    id: 'd1-backoff',
    heightSource: {
      async loadTile(tx, tz, lod) {
        if (lod === 1) return flat(7);
        if (tx === 0 && tz === 0) childCalls++;
        if (down) throw new Error('offline');
        return flat(9);
      },
    },
  });
  terrain.update(HIGH);
  await settle();

  // Ten minutes at 10 updates a second.
  for (let i = 0; i < 6000; i++) { env.ms += 100; terrain.update(LOW); await Promise.resolve(); await settle(); }
  assert.ok(childCalls > 10 && childCalls < 40, `retries spread out and go on, got ${childCalls} loads in 6000 updates`);
  assert.equal(terrain.getHeightAt(-1, -1), 7, 'the coarser tile stands in');
  assert.equal(env.warnings.length, 1, 'the four failed tiles share one warning');

  down = false;
  env.ms += 60_000;
  terrain.update(LOW);
  await settle();
  assert.equal(terrain.getHeightAt(-1, -1), 9, 'the tile loads when the source is back');
  terrain.dispose();
});

test('D1: a placeholder never hides real heights of a coarser tile', async (t) => {
  harness(t);
  const terrain = createCdlodTerrain(null, {
    ...TWO_LEVELS,
    id: 'd1-ancestor',
    heightSource: {
      async loadTile(tx, tz, lod) {
        if (lod === 0) throw new Error('no fine tiles');
        return flat(7);
      },
    },
  });
  terrain.update(LOW); // first boot: nothing coarser is resident, so placeholders are seeded
  await settle();
  const root = terrain.update(HIGH).visiblePatches;
  await settle();
  assert.equal(root.length, 1);

  const near = terrain.update(LOW).visiblePatches;
  assert.equal(near.length, 4);
  for (const p of near) {
    assert.equal(p.tileLayer, root[0].tileLayer, `patch ${p.tx},${p.tz} draws the loaded coarser tile, not its placeholder`);
    assert.equal(p.uSpan, 0.5);
  }
  assert.equal(terrain.getHeightAt(-1, -1), 7, 'getHeightAt() agrees with what is drawn');
  terrain.dispose();
});

test('D1: a cancelled load is not reported as a failure', async (t) => {
  const env = harness(t);
  const signals = [];
  const terrain = createCdlodTerrain(null, {
    id: 'd1-abort',
    tileResolution: RES,
    lodLevels: 1,
    heightSource: {
      loadTile: (_tx, _tz, _lod, signal) => new Promise((_resolve, reject) => {
        signals.push(signal);
        signal.addEventListener('abort', () => reject(signal.reason));
      }),
    },
  });
  terrain.update([0, 40, 0]);
  await settle();
  terrain.dispose();
  await settle();
  assert.equal(signals[0].aborted, true);
  assert.deepEqual(env.warnings, []);
});

test('D1: a load the source cancels itself is asked for again, without a warning and not on every update', async (t) => {
  const env = harness(t);
  let calls = 0;
  const terrain = createCdlodTerrain(null, {
    id: 'd1-self-abort',
    tileResolution: RES,
    lodLevels: 1,
    heightSource: {
      async loadTile() {
        if (++calls === 1) throw new DOMException('queue is full', 'AbortError');
        return flat(7);
      },
    },
  });
  for (let i = 0; i < 10; i++) { terrain.update([0, 40, 0]); await settle(); }
  assert.equal(calls, 1);
  env.ms += 1000;
  terrain.update([0, 40, 0]);
  await settle();
  assert.equal(terrain.getHeightAt(1, 1), 7);
  assert.deepEqual(env.warnings, []);
  terrain.dispose();
});

test('D1: the WebGL 2 fallback mesh shows a loaded tile without the camera moving', async (t) => {
  harness(t);
  let shown = null;
  const viewer = {
    add: ({ mesh }) => { shown = mesh; },
    setMesh: (_id, mesh) => { shown = mesh; },
    updateTransform() {},
    remove() {},
  };
  const terrain = createCdlodTerrain(viewer, {
    id: 'd1-fallback',
    tileResolution: RES,
    lodLevels: 1,
    fallbackSide: 9,
    heightSource: { loadTile: async () => flat(7) },
  });
  const middleHeight = () => shown.positions[(4 * 9 + 4) * 3 + 1];
  terrain.update([0, 40, 0]);
  assert.equal(middleHeight(), 0, 'placeholder first');
  await settle();
  terrain.update([0, 40, 0]);
  assert.equal(middleHeight(), 7, 'the mesh follows the loaded heights');
  const settled = shown;
  terrain.update([0, 40, 0]);
  assert.equal(shown, settled, 'and is not rebuilt when nothing changed');
  terrain.dispose();
});

test('D1: a loaded tile rebuilds the WebGL 2 fallback mesh only when the mesh covers it', async (t) => {
  harness(t);
  let builds = 0;
  const count = () => { builds++; };
  const loads = [];
  // Default sizes: a world of 16384 m, and a mesh of 512 m around the camera.
  const terrain = createCdlodTerrain({ add: count, setMesh: count, updateTransform() {}, remove() {} }, {
    id: 'd1-fallback-far',
    tileResolution: RES,
    fallbackSide: 9,
    heightSource: { loadTile: (tx, tz, lod) => new Promise((resolve) => loads.push({ tx, tz, lod, resolve })) },
  });
  terrain.update([0, 80, 0]);
  const far = [], near = [];
  for (const load of loads) {
    const size = terrain.basePatchSize * 2 ** load.lod;
    const x = terrain.originX + load.tx * size, z = terrain.originZ + load.tz * size;
    (x > 256 || z > 256 || x + size < -256 || z + size < -256 ? far : near).push(load);
  }
  assert.ok(far.length > 10 && near.length > 0);
  for (const load of far) { load.resolve(flat(5)); await settle(); terrain.update([0, 80, 0]); }
  assert.equal(builds, 1, `${far.length} tiles outside the mesh do not change it`);
  near[0].resolve(flat(5));
  await settle();
  terrain.update([0, 80, 0]);
  assert.equal(builds, 2, 'a tile inside the mesh does');
  terrain.dispose();
});

test('D1: a patch without its own tile never takes the atlas layer of a tile that is drawn in the same update', async (t) => {
  const env = harness(t);
  /** Frustum between two vertical planes through the camera. */
  const wedge = (yaw) => {
    const planes = new Float32Array(24);
    planes[0] = Math.cos(yaw); planes[2] = Math.sin(yaw);
    planes[4] = -Math.cos(yaw + 1.2); planes[6] = -Math.sin(yaw + 1.2);
    for (let i = 2; i < 6; i++) planes[i * 4 + 3] = 1e9;
    return planes;
  };
  const terrain = createCdlodTerrain(null, {
    id: 'd1-layers',
    worldSize: 2048,
    lodLevels: 3,
    tileResolution: 5,
    atlasCapacity: 12,
    lodDistanceFactor: 3,
    minHeight: 0,
    maxHeight: 50,
    heightSource: {
      async loadTile(tx, tz, lod) {
        if (lod === 0) throw new Error('no fine tiles');
        return flat(1, 5);
      },
    },
  });
  for (const [position, yaw] of [[[-800, 500, 0], 0], [[300, 1400, 700], 4.7], [[900, 400, 800], null]]) {
    env.ms += 1000;
    const { visiblePatches } = terrain.update(position, yaw === null ? {} : { frustumPlanes: wedge(yaw), frustumOrigin64: position });
    const owners = new Map([...terrain._tiles.values()].map((tile) => [tile.layer, tile]));
    for (const p of visiblePatches) {
      const tile = owners.get(p.tileLayer), span = 2 ** (tile.lod - p.lod);
      assert.ok(span >= 1 && Math.floor(p.tx / span) === tile.tx && Math.floor(p.tz / span) === tile.tz,
        `patch ${p.lod}:${p.tx},${p.tz} draws the heights of tile ${tile.key}`);
    }
    await settle();
  }
  terrain.dispose();
});

test('D1: a long flight over tiles that fail keeps a bounded number of failure records and prints one warning', async (t) => {
  const env = harness(t);
  const terrain = createCdlodTerrain(null, {
    id: 'd1-flight',
    worldSize: 1048576,
    lodLevels: 12,
    tileResolution: 5,
    heightSource: { loadTile: async () => { throw new Error('404'); } },
  });
  let most = 0;
  const fly = async (from, to) => {
    for (let i = from; i < to; i++) {
      env.ms += 1000;
      terrain.update([-500000 + i * 1000, 50, 1000]);
      await settle();
      most = Math.max(most, terrain._loadFailures.size);
    }
    return most;
  };
  const early = await fly(0, 200);
  assert.ok(await fly(200, 900) < early * 1.5, `${early} records in the first 200 km, ${most} after 900 km`);
  assert.equal(env.warnings.length, 1);
  terrain.dispose();
});

test('D1: each kind of load error is reported, not only the first one of the terrain', async (t) => {
  const env = harness(t);
  const terrain = createCdlodTerrain(null, {
    ...TWO_LEVELS,
    id: 'd1-kinds',
    heightSource: {
      async loadTile(tx, tz) {
        if (tx === 0 && tz === 0) throw new TypeError('Failed to fetch');
        throw new Error('404');
      },
    },
  });
  terrain.update(LOW);
  await settle();
  assert.equal(env.warnings.length, 2, JSON.stringify(env.warnings));
  assert.match(env.warnings.join(' '), /Failed to fetch.*404|404.*Failed to fetch/s);
  terrain.dispose();
});

test('Extra: heights of the wrong length are reported and asked for again, not taken as flat ground', async (t) => {
  const env = harness(t);
  let side = RES - 1;
  const heightSource = { loadTile: async () => flat(50, side) };
  const terrain = createCdlodTerrain(null, { id: 'extra-length', tileResolution: RES, lodLevels: 1, heightSource });
  terrain.update([0, 40, 0]);
  await settle();
  assert.equal(env.warnings.length, 1);
  assert.match(env.warnings[0], /extra-length.*1024 heights.*33 \* 33/);
  await assert.rejects(terrain.createStreamerHooks().generateChunk({ cx: 0, cz: 0, lod: 0 }), RangeError, 'a WorldStreamer build fails too');

  side = RES;
  env.ms += 60_000;
  terrain.update([0, 40, 0]);
  await settle();
  assert.equal(terrain.getHeightAt(1, 1), 50, 'the right heights replace the placeholder');
  terrain.dispose();
});

// ---------------------------------------------------------------------------------------------------------------
// D2: brushes against tiles that are being built
// ---------------------------------------------------------------------------------------------------------------

const BRUSH_SIZE = { worldSize: 256, tileResolution: RES, lodLevels: 1, origin: [0, 0] };
const hill = (x, z) => 3 * Math.sin(x * 0.05) + 2 * Math.cos(z * 0.04);
/** Heights of tile (0, 0), `border` texels wider on each side. */
const hillTile = (border) => {
  const side = RES + 2 * border, step = 256 / (RES - 1);
  return Float32Array.from({ length: side * side }, (_, i) => hill(((i % side) - border) * step, (Math.floor(i / side) - border) * step));
};
const SOURCES = {
  'a function': hill,
  'loadTile() without a border': { loadTile: async () => hillTile(0) },
  'loadTile() with a border': { loadTile: async () => hillTile(1) },
  'loadTile() without a border, next to sample()': { loadTile: async () => hillTile(0), sample: hill },
};
const job = { cx: 0, cz: 0, lod: 0 };
const nearlyEqual = (a, b, what) => {
  assert.equal(a.length, b.length);
  for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) < 1e-5, `${what}: texel ${i} is ${a[i]}, expected ${b[i]}`);
};

for (const [name, heightSource] of Object.entries(SOURCES)) {
  test(`D2: a brush between generateChunk() and onCommitChunk() is applied once, borders included (heights from ${name})`, async () => {
    // The first brush is baked in by generateChunk(). The second one covers a corner, so also border texels.
    const sculpt = (terrain) => terrain.setBrushHeight(4, 4, 60, (h, d) => h + 5 * (1 - d));
    const run = async (commitFirst) => {
      const terrain = createCdlodTerrain(null, { ...BRUSH_SIZE, heightSource });
      const hooks = terrain.createStreamerHooks();
      terrain.setBrushHeight(100, 100, 50, (h) => h + 3);
      const payload = await hooks.generateChunk(job);
      if (!commitFirst) sculpt(terrain);
      hooks.onCommitChunk({ ...job, payload });
      if (commitFirst) sculpt(terrain);
      return { terrain, hooks, payload };
    };
    const expected = await run(true);
    const raced = await run(false);
    assert.ok(Math.abs(raced.terrain.getHeightAt(4, 4) - expected.terrain.getHeightAt(4, 4)) < 1e-5,
      `late brush survives the commit: ${raced.terrain.getHeightAt(4, 4)}, expected ${expected.terrain.getHeightAt(4, 4)}`);
    const texels = ({ terrain }) => terrain._tiles.get('0:0,0').atlasHeights;
    nearlyEqual(texels(raced), texels(expected), 'raced commit');

    // The same payload once more, after an edit of the live tile: still each brush once.
    expected.terrain.setBrushHeight(200, 200, 30, (h) => h - 4);
    raced.terrain.setBrushHeight(200, 200, 30, (h) => h - 4);
    raced.hooks.onCommitChunk({ ...job, payload: raced.payload });
    nearlyEqual(texels(raced), texels(expected), 'second commit of one payload');

    // A payload rebuilt from the plain heights keeps the count of brushes it has.
    const { heights, bakedBrushes } = raced.payload;
    raced.hooks.onCommitChunk({ ...job, payload: { heights, bakedBrushes } });
    assert.ok(Math.abs(raced.terrain.getHeightAt(4, 4) - expected.terrain.getHeightAt(4, 4)) < 1e-5);
    assert.ok(Math.abs(raced.terrain.getHeightAt(100, 100) - expected.terrain.getHeightAt(100, 100)) < 1e-5);
    if (heightSource.sample || heightSource === hill) nearlyEqual(texels(raced), texels(expected), 'plain heights with sampled borders');
    expected.terrain.dispose();
    raced.terrain.dispose();
  });
}

test('D2: update() keeps brushes made while its own tile load is running, each once', async () => {
  const tile = Promise.resolve(flat(1));
  const terrain = createCdlodTerrain(null, { ...BRUSH_SIZE, heightSource: { loadTile: () => tile } });
  terrain.update([128, 40, 128]);
  terrain.setBrushHeight(128, 128, 20, (h) => h + 5); // before the heights arrive
  const between = tile.then(() => terrain.setBrushHeight(128, 128, 20, (h) => h + 30)); // after they are baked, before the commit
  await between;
  await settle();
  assert.equal(terrain.getHeightAt(128, 128), 36);
  assert.equal(terrain.getHeightAt(10, 10), 1);
  terrain.dispose();
});

// ---------------------------------------------------------------------------------------------------------------
// D3: commit callbacks that throw
// ---------------------------------------------------------------------------------------------------------------

/** A streamer whose commits and evictions are counted per chunk; `failing(key)` decides which commits throw. */
function countingStreamer(options, failing) {
  const s = { ms: 0, commits: new Map(), evictions: new Map(), tries: new Map() };
  const bump = (map, key) => map.set(key, (map.get(key) ?? 0) + 1);
  s.streamer = createWorldStreamer({
    chunkSize: 64,
    hysteresisChunks: 0,
    lookAheadSeconds: 0,
    maxConcurrentJobs: 64,
    maxCommitMsPerFrame: 1000,
    nowFn: () => s.ms,
    generateChunk: async () => ({ byteLength: 64 }),
    onCommitChunk({ key }) {
      bump(s.tries, key);
      if (failing(key, s)) throw new Error(`upload of ${key} failed`);
      bump(s.commits, key);
      return `handle ${key}`;
    },
    onEvictChunk({ key }) { bump(s.evictions, key); },
    ...options,
  });
  return s;
}
const once = (map) => [...map.values()].every((n) => n === 1);

test('D3: a throwing onCommitChunk reaches the caller and no committed chunk is committed again', async (t) => {
  t.mock.method(console, 'warn', () => {});
  let thrown = null;
  const reported = [];
  const s = countingStreamer({
    rings: [{ lod: 0, radiusChunks: 1 }],
    onChunkError: (e) => reported.push(e.key),
  }, (key, { tries }) => {
    if (thrown || tries.size < 3) return false;
    thrown = key;
    return true;
  });
  const at = [32, 0, 32];
  s.streamer.update(at);
  await s.streamer.flushInFlight();

  assert.throws(() => s.streamer.update(at), /upload of .* failed/);
  assert.equal(s.commits.size, 2, 'two chunks were committed before the third threw');
  const { readyCommitQueue, lastFrameCommittedChunks } = s.streamer.getStats();

  s.streamer.update(at);
  assert.ok(once(s.commits), `each chunk once, got ${JSON.stringify([...s.commits])}`);
  assert.equal(readyCommitQueue, 2, 'the chunks behind the one that threw stayed queued');
  assert.equal(lastFrameCommittedChunks, 2);
  assert.equal(s.commits.size, 4, 'and commit on the next update');
  assert.equal(s.streamer.getStats().readyCommitQueue, 0);
  assert.equal(s.streamer.getErrors()[0]?.key, thrown, 'the chunk that threw is listed as failed');
  assert.deepEqual(reported, [thrown]);

  s.ms = 60_000; // past the backoff: built and committed again
  s.streamer.update(at);
  await s.streamer.flushInFlight();
  s.streamer.update(at);
  assert.equal(s.commits.size, 5);
  assert.ok(once(s.commits), `each chunk once, got ${JSON.stringify([...s.commits])}`);
  assert.equal(s.streamer.getStats().committedCount, 5);
  assert.deepEqual(s.streamer.getErrors(), []);

  s.streamer.dispose();
  assert.equal(s.evictions.size, 5);
  assert.ok(once(s.evictions));
});

test('D3: a chunk that throws on every commit does not hold up the others and is retried with a growing delay', async (t) => {
  t.mock.method(console, 'warn', () => {});
  const bad = '0:0,0,0'; // the camera chunk: first in the queue
  const options = { rings: [{ lod: 0, radiusChunks: 1 }], maxRetries: 2, retryBaseDelayMs: 100, retryMaxDelayMs: 2000 };
  const s = countingStreamer(options, (key) => key === bad);
  let throws = 0;
  for (let i = 0; i < 1200; i++) { // one minute
    s.ms += 50;
    try { s.streamer.update([32, 0, 32]); } catch { throws++; /* counted: the callback above throws on purpose */ }
    await s.streamer.flushInFlight();
  }
  assert.equal(s.commits.size, 4, 'the other chunks are live');
  assert.ok(once(s.commits));
  const tries = s.tries.get(bad);
  assert.ok(tries >= 30 && tries <= 36, `100, 200, 400, 800, 1600 and then every 2000 ms, got ${tries} tries`);
  assert.equal(throws, tries, 'update() throws only when the commit is tried');
  s.streamer.dispose();
});

test('D3: commits that fail for longer than maxRetries lasts leave no chunk empty afterwards', async (t) => {
  t.mock.method(console, 'warn', () => {});
  const s = countingStreamer({ rings: [{ lod: 0, radiusChunks: 1 }, { lod: 1, radiusChunks: 2 }] }, () => s.ms < 60_000); // no renderer for a minute
  const run = async (untilMs) => {
    while (s.ms < untilMs) {
      s.ms += 50;
      try { s.streamer.update([32, 0, 32]); } catch { /* the callback above throws on purpose */ }
      await s.streamer.flushInFlight();
    }
  };
  await run(59_000);
  assert.equal(s.streamer.getActiveChunks().length, 0);
  for (const e of s.streamer.getErrors()) {
    assert.ok(e.attempts > e.maxRetries && !e.exhausted && e.retriesRemaining === Infinity && e.nextRetryAtMs - e.lastFailedAtMs <= 30_000, JSON.stringify(e));
  }
  await run(60_000 + 31_000);
  const missing = [...s.streamer._desired.keys()].filter((key) => !s.commits.has(key));
  assert.deepEqual(missing, [], 'every chunk is live one retryMaxDelayMs later');
  assert.ok(once(s.commits));
  assert.deepEqual(s.streamer.getErrors(), []);
  s.streamer.dispose();
});

test('D3: failed builds use up maxRetries on their own, also after failed commits', async (t) => {
  t.mock.method(console, 'warn', () => {});
  const key = '0:0,0,0';
  let builds = 0, buildFails = false;
  const s = countingStreamer({
    rings: [{ lod: 0, radiusChunks: 1 }],
    maxRetries: 2,
    async generateChunk(job) {
      if (job.key !== key) return { byteLength: 64 };
      builds++;
      if (buildFails) throw new Error('503');
      return { byteLength: 64 };
    },
  }, (k) => k === key);
  const run = async (updates) => {
    for (let i = 0; i < updates; i++) {
      s.ms += 60_000;
      try { s.streamer.update([32, 0, 32]); } catch { /* the callback above throws on purpose */ }
      await s.streamer.flushInFlight();
    }
  };
  await run(20);
  assert.ok(s.tries.get(key) > 5);
  buildFails = true;
  await run(1); // a build that was ready before is committed, or the first build fails
  builds = 0;
  await run(20);
  assert.ok(builds >= 2 && builds <= 3, `first failure and two retries, got ${builds} builds`);
  assert.equal(s.streamer.getErrors()[0].exhausted, true);
  s.streamer.dispose();
});

test('D3: separate build failures of a chunk do not add up to maxRetries', async (t) => {
  t.mock.method(console, 'warn', () => {});
  const key = '0:0,0,0', here = [32, 0, 32], away = [9000, 0, 9000];
  let builds = 0;
  const reported = [];
  const s = countingStreamer({
    rings: [{ lod: 0, radiusChunks: 1 }],
    async generateChunk(job) {
      if (job.key === key && ++builds <= 8 && builds % 2 === 1) throw new Error('503');
      return { byteLength: 64 };
    },
    onChunkError: (e) => reported.push([e.key, e.attempts]),
  }, () => false);
  for (let visit = 1; visit <= 4; visit++) {
    s.streamer.update(here); // the build fails
    await s.streamer.flushInFlight();
    assert.equal(s.streamer.getErrors().length, 1);
    s.ms += 60_000;
    s.streamer.update(here); // the retry succeeds
    await s.streamer.flushInFlight();
    assert.deepEqual(s.streamer.getErrors(), [], `visit ${visit}: a good build settles the failure`);
    s.streamer.update(away); // gone before the commit
    await s.streamer.flushInFlight();
  }
  s.streamer.update(here);
  await s.streamer.flushInFlight();
  s.streamer.update(here);
  assert.ok(s.commits.has(key), 'the chunk is live');
  assert.deepEqual(reported, Array(4).fill([key, 1]));
  s.streamer.dispose();
});

test('Extra: dispose() evicts every chunk when onEvictChunk throws, and throws the first error afterwards', async (t) => {
  const { warnings } = harness(t);
  const evicted = [];
  const s = countingStreamer({
    rings: [{ lod: 0, radiusChunks: 1 }],
    onEvictChunk({ key }) {
      evicted.push(key);
      if (evicted.length <= 2) throw new Error(`cannot free buffer ${evicted.length}`);
    },
  }, () => false);
  s.streamer.update([32, 0, 32]);
  await s.streamer.flushInFlight();
  s.streamer.update([32, 0, 32]);
  assert.equal(s.commits.size, 5);
  assert.throws(() => s.streamer.dispose(), /cannot free buffer 1/);
  assert.deepEqual(evicted.sort(), [...s.commits.keys()].sort());
  assert.equal(s.streamer.getActiveChunks().length, 0);
  assert.equal(warnings.length, 1, 'the second error is not lost');
  assert.match(warnings[0], /cannot free buffer 2/);
  s.streamer.dispose();
  assert.equal(evicted.length, 5);
});

test('Extra: dispose() inside onCommitChunk leaves no handle behind and stops the commits', async (t) => {
  t.mock.method(console, 'warn', () => {});
  for (const inSwap of [false, true]) {
    let armed = !inSwap;
    const s = countingStreamer({
      rings: inSwap ? [{ lod: 0, radiusChunks: 1 }, { lod: 1, radiusChunks: 3 }] : [{ lod: 0, radiusChunks: 1 }],
    }, (key) => {
      if (armed && key.startsWith('0:')) s.streamer.dispose();
      return false;
    });
    const run = async (position) => {
      for (let i = 0; i < 4; i++) { s.streamer.update(position); await s.streamer.flushInFlight(); }
    };
    await run([1000, 0, 1000]);
    if (inSwap) {
      const before = s.commits.size;
      armed = true;
      await run([1100, 0, 1000]);
      assert.equal(s.commits.size, before + 1, 'the rest of the swap is not committed');
    } else assert.equal(s.commits.size, 1);
    assert.deepEqual([...s.evictions.keys()].sort(), [...s.commits.keys()].sort());
    assert.ok(once(s.evictions));
    assert.equal(s.streamer.getActiveChunks().length, 0);
  }
});

test('Extra: dispose() inside onEvictChunk of a swap commits nothing afterwards', async (t) => {
  t.mock.method(console, 'warn', () => {});
  // The first chunk evicted by the swap from one coarse chunk to four, and by the swap from four to one.
  for (const trigger of ['1:9,0,7', '0:15,0,15']) {
    const evictions = new Map();
    let commitsAtDispose = -1;
    const s = countingStreamer({
      rings: [{ lod: 0, radiusChunks: 1 }, { lod: 1, radiusChunks: 3 }],
      onEvictChunk({ key }) {
        evictions.set(key, (evictions.get(key) ?? 0) + 1);
        if (key !== trigger) return;
        commitsAtDispose = s.commits.size;
        s.streamer.dispose();
      },
    }, () => false);
    for (const position of [[1000, 0, 1000], [1100, 0, 1000]]) {
      for (let i = 0; i < 4; i++) { s.streamer.update(position); await s.streamer.flushInFlight(); }
    }
    assert.ok(commitsAtDispose > 0, `the swap that evicts ${trigger} was reached`);
    assert.equal(s.commits.size, commitsAtDispose, `no commit after ${trigger}`);
    assert.deepEqual([...evictions.keys()].sort(), [...s.commits.keys()].sort());
    assert.ok(once(evictions));
  }
});

test('D3: a throw in the middle of a 1 -> 4 swap leaves handles and coverage consistent', async (t) => {
  t.mock.method(console, 'warn', () => {});
  let armed = false;
  const s = countingStreamer({
    rings: [{ lod: 0, radiusChunks: 1 }, { lod: 1, radiusChunks: 3 }],
  }, (key, { tries }) => {
    if (!armed || !key.startsWith('0:') || [...tries.keys()].filter((k) => k.startsWith('0:')).length < 3) return false;
    armed = false;
    return true;
  });
  const settleAt = async (pos, rounds = 4) => {
    let threw = 0;
    for (let i = 0; i < rounds; i++) {
      s.ms += 1000;
      try { s.streamer.update(pos); } catch { threw++; /* counted: the callback above throws once on purpose */ }
      await s.streamer.flushInFlight();
    }
    return threw;
  };
  const live = () => {
    const keys = new Set(s.streamer.getActiveChunks().map((c) => c.key));
    for (const key of new Set([...s.commits.keys(), ...s.evictions.keys()])) {
      const open = (s.commits.get(key) ?? 0) - (s.evictions.get(key) ?? 0);
      assert.equal(open, keys.has(key) ? 1 : 0, `${key}: ${s.commits.get(key)} commits, ${s.evictions.get(key) ?? 0} evictions`);
    }
    return keys;
  };

  await settleAt([1000, 0, 1000]);
  live();
  armed = true;
  assert.equal(await settleAt([1100, 0, 1000]), 1, 'the callback threw once');
  const fine = [...live()].filter((k) => k.startsWith('0:')).length;
  assert.ok(fine >= 4, `the swapped-in chunks are live, got ${fine}`);

  // Far away and back: with a wrong descendant count the coarse chunks would be dropped or never swap.
  await settleAt([1000, 0, 5000]);
  live();
  await settleAt([1100, 0, 1000]);
  assert.equal([...live()].filter((k) => k.startsWith('0:')).length, fine);
  s.streamer.dispose();
  live();
});
