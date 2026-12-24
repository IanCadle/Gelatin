// Regression tests for the meshlet streaming and WASM worker defects D29-D32.
import test from 'node:test';
import assert from 'node:assert/strict';
import { resolveObjectURL } from 'node:buffer';

import { geom } from '../src/index.mjs';
import { buildMeshletHierarchy } from '../src/meshlet/index.mjs';
import { buildDagPages, createDagPageStreamer } from '../src/meshlet/stream.mjs';
import { DAG_NO_FINER_PAGE, DualSlabAllocator, OutOfCoreDagStreamer } from '../src/meshlet/dag-streamer.mjs';
import { createWorkerPool, disposeSharedWorkerPools, runInBlobWorker } from '../src/wasm/worker.mjs';
import { transcodeKtx2Async } from '../src/gltf/ktx2.mjs';
import { encodeKTX2RGBA8 } from './helpers/compress.mjs';

const KIB = 1024;

// ============================================================================
// D29: pages of a failed batch
// ============================================================================

const packedBall = () => buildDagPages(
  buildMeshletHierarchy(geom.sphere(1, 64, 48), { maxLodLevels: 3 }),
  { targetPageBytes: 2048, compression: 'none' },
);

const residentCount = (streamer) => streamer.getStats().residentPageCount;
const isResident = (streamer, id) => ((streamer.pageResidentBits[id >>> 5] >>> (id & 31)) & 1) === 1;
const pageMask = (...ids) => new Uint32Array([ids.reduce((mask, id) => mask | (1 << id), 0)]);
const packedPage = ({ manifest, pagesBlob }, id) => pagesBlob.slice(manifest.pages[id].byteOffset, manifest.pages[id].byteOffset + manifest.pages[id].byteLength);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

test('D29: every page of a failed fetch batch can be requested again', async () => {
  const { manifest, pagesBlob, rootPageData } = await packedBall();
  let offline = true;
  let refused = 0;
  const streamer = createDagPageStreamer(manifest, {
    rootPageData,
    opfsCache: false,
    maxConcurrentFetches: 2,
    maxCoalesceGapBytes: 0,
    maxCoalesceBytes: 4096,
    async fetchRange(start, end) {
      if (offline) {
        refused++;
        throw new Error('offline');
      }
      return pagesBlob.subarray(start, end + 1);
    },
  });
  const all = new Uint32Array(Math.ceil(manifest.pageCount / 32)).fill(0xffffffff);
  const first = streamer.processRequestMask(all, 1).queuedPages;
  assert.ok(first.length >= 12, `expected many more pages than fetch workers, got ${first.length}`);

  await assert.rejects(() => streamer.flushPending(), /offline/);
  await streamer.flushPending(); // the first error came at once; this waits for the rest of the batch
  const failed = streamer.getStats();
  assert.equal(failed.inFlightCount, 0, 'no page of the failed batch may stay in flight');
  assert.match(failed.lastError.message, /offline/);
  assert.equal(failed.fetchErrorCount, refused, 'one error for each fetch that failed');

  offline = false;
  assert.deepEqual(streamer.processRequestMask(all, 2).queuedPages, first);
  await streamer.flushPending();
  assert.equal(residentCount(streamer), manifest.pageCount);
  streamer.dispose();
});

test('D29: a batch with one failed fetch finishes its other spans, and only the lost pages are fetched again', async () => {
  const { manifest, pagesBlob, rootPageData } = await packedBall();
  let calls = 0;
  const streamer = createDagPageStreamer(manifest, {
    rootPageData,
    opfsCache: false,
    maxConcurrentFetches: 2,
    maxCoalesceGapBytes: 0,
    maxCoalesceBytes: 4096,
    async fetchRange(start, end) {
      if (calls++ === 0) throw new Error('one bad request');
      await new Promise((resolve) => setTimeout(resolve, 1));
      return pagesBlob.subarray(start, end + 1);
    },
  });
  const all = new Uint32Array(Math.ceil(manifest.pageCount / 32)).fill(0xffffffff);
  streamer.processRequestMask(all, 1);
  await assert.rejects(() => streamer.flushPending(), /one bad request/);
  await streamer.flushPending();
  assert.equal(streamer.getStats().inFlightCount, 0);
  const fetches = calls;

  // Only the pages of the bad request are missing, and only they are fetched again
  const again = streamer.processRequestMask(all, 2).queuedPages;
  assert.ok(again.length > 0 && again.length < manifest.pageCount - 1);
  await streamer.flushPending();
  assert.equal(calls, fetches + 1);
  assert.equal(residentCount(streamer), manifest.pageCount);
  streamer.dispose();
});

test('D29: a cached page that cannot be installed does not keep the rest of its batch in flight', async () => {
  const { manifest, pagesBlob, rootPageData } = await packedBall();
  const probe = createDagPageStreamer(manifest, { rootPageData, opfsCache: false });
  const rootBytes = probe.pool.getAllocation(0).byteLength;
  probe.dispose();

  const streamer = createDagPageStreamer(manifest, {
    rootPageData,
    maxStreamBytes: rootBytes, // the pinned root fills the pool
    opfsCache: {
      get: async (_key, id) => pagesBlob.slice(manifest.pages[id].byteOffset, manifest.pages[id].byteOffset + manifest.pages[id].byteLength),
      set: async () => {},
    },
    fetchRange: async (start, end) => pagesBlob.subarray(start, end + 1),
  });
  const all = new Uint32Array(Math.ceil(manifest.pageCount / 32)).fill(0xffffffff);
  const first = streamer.processRequestMask(all, 1).queuedPages;
  await assert.rejects(() => streamer.flushPending(), RangeError);
  await streamer.flushPending();
  const st = streamer.getStats();
  assert.equal(st.inFlightCount, 0, 'no page of the failed batch may stay in flight');
  assert.ok(st.lastError instanceof RangeError, 'the failure is reported in the stats');
  assert.deepEqual(streamer.processRequestMask(all, 2).queuedPages, first);
  await assert.rejects(() => streamer.flushPending(), RangeError);
  streamer.dispose();
});

test('D29: pages load although as many spans as fetch workers before them fail for ever', async () => {
  for (const opfsCache of [false, { get: async () => null, set: async () => {} }]) {
    const { manifest, pagesBlob, rootPageData } = await packedBall();
    const missing = [1, 2, 3, 4].map((id) => manifest.pages[id].byteOffset);
    const streamer = createDagPageStreamer(manifest, {
      rootPageData,
      opfsCache,
      maxCoalesceGapBytes: 0,
      maxCoalesceBytes: 4096,
      async fetchRange(start, end) {
        await sleep(0);
        if (missing.some((offset) => offset >= start && offset <= end)) throw new Error('404');
        return pagesBlob.subarray(start, end + 1);
      },
    });
    streamer.processRequestMask(new Uint32Array([0xffffffff]), 1);
    await assert.rejects(() => streamer.flushPending(), /404/);
    await streamer.flushPending();
    assert.equal(residentCount(streamer), manifest.pageCount - 4, 'only the four missing pages are not resident');
    assert.equal(streamer.getStats().inFlightCount, 0);
    streamer.dispose();
  }
});

test('D29: one bad page does not keep the other pages of its fetch or of the cache from being installed', async () => {
  const ball = await packedBall();
  const { manifest, pagesBlob, rootPageData } = ball;
  // The bytes of page 1 are damaged; pages 1 to 3 come in one fetch
  const damaged = pagesBlob.slice();
  damaged.fill(0xff, manifest.pages[1].byteOffset, manifest.pages[1].byteOffset + manifest.pages[1].byteLength);
  const fetched = createDagPageStreamer(manifest, { rootPageData, opfsCache: false, fetchRange: async (start, end) => damaged.subarray(start, end + 1) });
  fetched.processRequestMask(pageMask(1, 2, 3), 1);
  await assert.rejects(() => fetched.flushPending());
  await fetched.flushPending();
  assert.equal(fetched.getStats().networkFetches, 1);
  assert.deepEqual([1, 2, 3].map((id) => isResident(fetched, id)), [false, true, true]);
  fetched.dispose();

  // Beside the pinned root there is room for any page but the largest one, which is asked for first
  const probe = createDagPageStreamer(manifest, { rootPageData, opfsCache: false, fetchRange: async (start, end) => pagesBlob.subarray(start, end + 1) });
  probe.processRequestMask(new Uint32Array([0xffffffff]), 1);
  await probe.flushPending();
  const sizes = manifest.pages.map((page) => probe.pool.getAllocation(page.id).byteLength);
  probe.dispose();
  const largest = sizes.indexOf(Math.max(...sizes.slice(1)));
  const small = sizes.findIndex((size, id) => id > largest && size < sizes[largest] / 2);
  assert.ok(largest > 0 && small > largest);
  const budget = sizes[0] + sizes[largest] - 16;
  const cached = createDagPageStreamer(manifest, {
    rootPageData,
    maxStreamBytes: budget,
    slabBytes: budget,
    opfsCache: { get: async (_key, id) => packedPage(ball, id), set: async () => {} },
    fetchRange: async () => { throw new Error('everything is cached'); },
  });
  cached.processRequestMask(pageMask(largest, small), 1);
  await assert.rejects(() => cached.flushPending(), RangeError);
  await cached.flushPending();
  assert.equal(isResident(cached, largest), false);
  assert.equal(isResident(cached, small), true, 'the cached page after it is installed');
  cached.dispose();
});

test('D29: flushPending rejects at once when one fetch fails and another stalls', async () => {
  const { manifest, pagesBlob, rootPageData } = await packedBall();
  let answer = null;
  const streamer = createDagPageStreamer(manifest, {
    rootPageData,
    opfsCache: false,
    maxConcurrentFetches: 2,
    maxCoalesceGapBytes: 0,
    maxCoalesceBytes: 4096,
    fetchRange(start, end) {
      if (start === manifest.pages[1].byteOffset) return Promise.reject(new Error('503'));
      const bytes = pagesBlob.subarray(start, end + 1);
      return start === manifest.pages[2].byteOffset ? new Promise((resolve) => { answer = () => resolve(bytes); }) : Promise.resolve(bytes);
    },
  });
  streamer.processRequestMask(pageMask(1, 2), 1);
  const outcome = await Promise.race([streamer.flushPending().catch((err) => err.message), sleep(1000).then(() => 'still pending')]);
  assert.equal(outcome, '503');

  // The stalled fetch keeps one of the two places; the other one serves new requests
  streamer.processRequestMask(pageMask(3), 2);
  for (let i = 0; i < 50 && !isResident(streamer, 3); i++) await sleep(2);
  assert.equal(isResident(streamer, 3), true);
  answer();
  await streamer.flushPending();
  assert.equal(isResident(streamer, 2), true, 'the next flushPending waits for the rest of the failed batch');
  streamer.dispose();
});

test('Extra: maxConcurrentFetches also holds without a cache', async () => {
  const { manifest, pagesBlob, rootPageData } = await packedBall();
  for (const maxConcurrentFetches of [1, 2, 4]) {
    let running = 0;
    let peak = 0;
    const streamer = createDagPageStreamer(manifest, {
      rootPageData,
      opfsCache: false,
      maxConcurrentFetches,
      maxCoalesceGapBytes: 0,
      maxCoalesceBytes: 4096,
      async fetchRange(start, end) {
        peak = Math.max(peak, ++running);
        await sleep(1);
        running--;
        return pagesBlob.subarray(start, end + 1);
      },
    });
    streamer.processRequestMask(new Uint32Array([0xffffffff]), 1);
    await streamer.flushPending();
    assert.equal(peak, maxConcurrentFetches);
    streamer.dispose();
  }
});

// ============================================================================
// D30 / D31: eviction in OutOfCoreDagStreamer.commitLoadedPage
// ============================================================================

/** Streamer of 2 x 128 KiB slabs; each page is `[parentLocalPageId, pinned]`, committed one frame apart. */
function residentStreamer(pages, pageKiB, extra = []) {
  const streamer = new OutOfCoreDagStreamer(null, { slabBytes: 128 * KIB, maxPages: 64 });
  streamer.registerAsset(0, [...pages, ...extra].map(([parentLocalPageId, pinned], localPageId) => ({ localPageId, parentLocalPageId, pinned })));
  pages.forEach((_, id) => {
    streamer.beginFrame();
    assert.equal(streamer.commitLoadedPage(0, id, new Uint8Array(pageKiB * KIB)).ok, true);
  });
  streamer.beginFrame();
  return streamer;
}
const ROOT = [DAG_NO_FINER_PAGE, true];
const residentIds = (streamer, count) => Array.from({ length: count }, (_, id) => id).filter((id) => streamer.isPageResident(0, id));

test('D30: committing a page never evicts its own parent', () => {
  // Page 1 is the oldest page without children, so it is the first candidate for eviction; page 4 is its child
  const streamer = residentStreamer([ROOT, [0, false], [0, false], [0, false]], 64, [[1, false], [4, false]]);
  assert.equal(streamer.commitLoadedPage(0, 4, new Uint8Array(64 * KIB)).ok, true);
  assert.equal(streamer.isPageResident(0, 1), true, 'the parent of the new page stays resident');
  assert.deepEqual(residentIds(streamer, 6), [0, 1, 3, 4]);

  // The parent is held for its resident child only: once page 4 is gone, page 1 can go too
  streamer.evictLru(3 * 64 * KIB);
  assert.deepEqual(residentIds(streamer, 6), [0]);
  streamer.dispose();
});

test('D30: a commit fails when only its own parent could make room', () => {
  const streamer = residentStreamer([ROOT, [0, false], [0, true], [0, true]], 64, [[1, false]]);
  const res = streamer.commitLoadedPage(0, 4, new Uint8Array(64 * KIB));
  assert.equal(res.ok, false);
  assert.equal(res.reason, 'out-of-slab-memory');
  assert.deepEqual(residentIds(streamer, 5), [0, 1, 2, 3]);

  // The failed commit does not hold the parent
  assert.equal(streamer.evictLru(), 64 * KIB);
  assert.equal(streamer.isPageResident(0, 1), false);
  streamer.dispose();
});

test('D31: a commit evicts until a contiguous block is free, however fragmented the slabs are', () => {
  // Slab 0 holds pages 0-3 and slab 1 pages 4-7. Page 2 was just used, so the two oldest pages (1, 3) are not neighbours
  const leaf = [0, false];
  const streamer = residentStreamer([ROOT, leaf, leaf, leaf, leaf, leaf, leaf, leaf], 32, [leaf]);
  streamer.processFeedback(null, null, new Uint32Array([1 << 2]));
  const res = streamer.commitLoadedPage(0, 8, new Uint8Array(64 * KIB));
  assert.equal(res.ok, true, `commit failed: ${res.reason}`);
  assert.deepEqual(residentIds(streamer, 9), [0, 2, 6, 7, 8]);
  assert.equal(streamer.stats.evictions, 4, 'eviction stops as soon as the page fits');
  assert.equal(streamer.stats.residentPages, 5);
  streamer.dispose();
});

test('D31: a commit that can never fit evicts nothing', () => {
  const leaf = [0, false];
  const held = [0, true];
  // Pinned pages in the middle of both slabs leave 32 KiB gaps at most
  const streamer = residentStreamer([ROOT, held, held, leaf, leaf, held, held, leaf], 32, [leaf, leaf]);
  for (const kib of [64, 256]) {
    const res = streamer.commitLoadedPage(0, 8, new Uint8Array(kib * KIB));
    assert.equal(res.ok, false);
    assert.equal(res.reason, 'out-of-slab-memory');
    assert.equal(streamer.stats.evictions, 0, `${kib} KiB can never fit, so no page may be lost for it`);
  }
  assert.equal(streamer.commitLoadedPage(0, 9, new Uint8Array(32 * KIB)).ok, true, 'a page that fits a gap still commits');
  streamer.dispose();
});

test('D31: the number of passes over the pages does not grow with the evictions of a commit', () => {
  const leaf = [0, false];
  const count = 256;
  const streamer = new OutOfCoreDagStreamer(null, { slabBytes: 128 * 4 * KIB, maxPages: 512 });
  streamer.registerAsset(0, [ROOT, ...Array(count).fill(leaf)].map(([parentLocalPageId, pinned], localPageId) => ({ localPageId, parentLocalPageId, pinned })));
  for (let id = 0; id < count; id++) assert.equal(streamer.commitLoadedPage(0, id, new Uint8Array(4 * KIB)).ok, true);
  // Every second page is older than the others, so half of the pool goes before two neighbours are free
  streamer.beginFrame();
  const newer = new Uint32Array(count / 32).fill(0x55555555);
  streamer.processFeedback(null, null, newer);
  streamer.beginFrame();

  const pages = streamer._slotToPage;
  let passes = 0;
  pages.values = function values() {
    passes++;
    return Map.prototype.values.call(this);
  };
  assert.equal(streamer.commitLoadedPage(0, count, new Uint8Array(8 * KIB)).ok, true);
  assert.equal(streamer.stats.evictions, count / 2 + 1);
  assert.ok(passes <= 4, `${passes} passes over the pages for one commit`);
  streamer.dispose();
});

test('D31: a commit that can never fit does not try it page by page', (t) => {
  const held = [0, true];
  const leaf = [0, false];
  const streamer = residentStreamer([ROOT, held, held, leaf, leaf, held, held, leaf], 32, [leaf]);
  const free = t.mock.method(DualSlabAllocator.prototype, 'free');
  assert.equal(streamer.commitLoadedPage(0, 8, new Uint8Array(64 * KIB)).reason, 'out-of-slab-memory');
  assert.equal(free.mock.callCount(), 0);
  streamer.dispose();
});

// ============================================================================
// D32: main-thread fallback after the payload was transferred
// ============================================================================

/** Worker double that takes the payload like a real one (transferred buffers are detached), then crashes. */
class CrashingWorker {
  onmessage = null;
  onerror = null;
  postMessage(msg, transfer) {
    structuredClone(msg, { transfer: transfer ?? [] });
    setTimeout(() => this.onerror?.({ message: 'simulated crash' }), 1);
  }
  terminate() {}
}

test('D32: runInBlobWorker does not run the fallback on transferred buffers', async (t) => {
  const { Worker } = globalThis;
  globalThis.Worker = CrashingWorker;
  t.after(() => {
    if (Worker) globalThis.Worker = Worker;
    else delete globalThis.Worker;
  });

  const a = new Float32Array([1, 2, 3]);
  await assert.rejects(() => runInBlobWorker((p) => p.a.length, { a }, [a.buffer]), /simulated crash.*transferred/);

  // Without a transfer the payload is still whole, so the fallback gives the right result
  const kept = new Float32Array([1, 2, 3]);
  assert.equal(await runInBlobWorker((p) => p.a.length, { a: kept }), 3);
});

test('D32: a worker pool does not hand transferred buffers to a fallback', async () => {
  const workerFactory = () => {
    const worker = new CrashingWorker();
    return { worker, terminate: () => worker.terminate() };
  };
  const readsPayload = (p) => p.a.length;
  const pool = createWorkerPool('/* crash */', { maxWorkers: 1, fallback: readsPayload, workerFactory });
  const bytes = () => new Uint8Array([1, 2, 3]);

  let a = bytes();
  await assert.rejects(() => pool.submit({ a }, { transferables: [a.buffer] }), /simulated crash.*transferred/);
  a = bytes();
  await assert.rejects(() => pool.submit({ a }, { transferables: [a.buffer], fallback: readsPayload }), /simulated crash.*transferred/);
  a = bytes();
  await assert.rejects(() => pool.submit({ a }, { transferables: [a.buffer], fallback: (...args) => args[0].a.length }), TypeError);

  // A fallback with its own data, and one whose payload was not transferred, still recover
  a = bytes();
  const own = a.slice();
  assert.equal(await pool.submit({ a }, { transferables: [a.buffer], fallback: () => own.length }), 3);
  assert.equal(await pool.submit({ a: bytes() }), 3);
  pool.dispose();
});

const crashingPool = (opts = {}) => createWorkerPool('/* crash */', {
  maxWorkers: 1,
  workerFactory() {
    const worker = new CrashingWorker();
    return { worker, terminate: () => worker.terminate() };
  },
  ...opts,
});

/** Replace the global `Worker` until the end of the test. */
function useWorker(t, WorkerDouble) {
  const { Worker } = globalThis;
  globalThis.Worker = WorkerDouble;
  t.after(() => {
    if (Worker) globalThis.Worker = Worker;
    else delete globalThis.Worker;
  });
}

test('D32: trying again with the same transferred payload rejects as well', async (t) => {
  useWorker(t, CrashingWorker);
  const sum = (p) => {
    let total = 0;
    for (let i = 0; i < p.a.length; i++) total += p.a[i];
    return total;
  };
  const pool = crashingPool({ fallback: sum });
  const calls = {
    pool: (a, transferables) => pool.submit({ a }, { transferables }),
    runInBlobWorker: (a, transferables) => runInBlobWorker(sum, { a }, transferables),
  };
  for (const [name, call] of Object.entries(calls)) {
    const a = new Float32Array([1, 2, 3]);
    await assert.rejects(() => call(a, [a.buffer]), /simulated crash.*transferred/, name);
    await assert.rejects(() => call(a, [a.buffer]), /cannot read "a".*transferred/, `${name}, second try`);
    await assert.rejects(() => call(a, []), /cannot read "a".*transferred/, `${name}, second try without transferables`);
    // A payload that cannot be cloned for another reason was not transferred, so the fallback still works
    const whole = { a: new Float32Array([1, 2, 3]), onDone() {} };
    assert.equal(await (name === 'pool' ? pool.submit(whole) : runInBlobWorker(sum, whole)), 6);
  }
  pool.dispose();
});

test('D32: a fallback runs with the part of the payload that was not transferred', async (t) => {
  useWorker(t, CrashingWorker);
  const pool = crashingPool();
  const crash = (fallback, rest = {}) => {
    const out = new Float32Array(4);
    return pool.submit({ out, job: { seed: 7, buffers: [out] }, ...rest }, { transferables: [out.buffer], fallback });
  };
  const own = [1, 2, 3];
  assert.equal(await crash((p) => p.job.seed * 2), 14);
  assert.equal(await crash((_payload, _taskOpts) => own.length), 3);
  assert.equal(await crash((p) => p.kept.length, { kept: new Uint8Array(5) }), 5);

  // Whatever way the fallback reaches the transferred data, it never reads as empty
  await assert.rejects(() => crash(({ out = [] } = {}) => out.length), /cannot read "out"/);
  await assert.rejects(() => crash((p) => p.job.buffers[0].length), /cannot read "0"/);
  await assert.rejects(() => crash((p) => ({ ...p }).out.length), /cannot read "out"/);
  await assert.rejects(() => crash((p) => new Uint8Array(p.out)), /cannot read "out"/);
  await assert.rejects(() => crash((p) => p.out), /cannot read "out"/);
  pool.dispose();

  const out = new Float32Array(4);
  assert.equal(await runInBlobWorker((p) => p.seed * 2, { seed: 7, out }, [out.buffer]), 14);
  const bytes = new Uint8Array(3);
  await assert.rejects(() => runInBlobWorker((p) => p.length, bytes, [bytes.buffer]), /transferred/);
});

test('D32: a fallback that does not read the payload runs, also when the payload itself is what was transferred', async (t) => {
  useWorker(t, CrashingWorker);
  const pool = crashingPool(), own = new Float32Array([1, 2, 3]);
  for (const [name, pick] of Object.entries({ view: (a) => a, buffer: (a) => a.buffer })) {
    const submit = (fallback) => { const a = own.slice(); return pool.submit(pick(a), { transferables: [a.buffer], fallback, copy: own }); };
    assert.equal(await submit(() => own.length), 3, name);
    assert.equal(await submit((_payload, { copy }) => copy.length), 3, name);
    await assert.rejects(() => submit((p) => p.byteLength), /simulated crash.*cannot read "payload".*transferred/, name);
  }
  pool.dispose();
  const a = own.slice();
  assert.equal(await runInBlobWorker((_payload) => 5, a, [a.buffer]), 5);
});

test('D32: a fallback can put a copy of its own in the place of the transferred data', async () => {
  const pool = crashingPool(), own = new Float32Array([1, 2, 3]);
  const crash = (fallback) => {
    const a = own.slice();
    return pool.submit({ a, parts: new Map([['x', { a }]]), all: new Set([a]) }, { transferables: [a.buffer], fallback });
  };
  assert.equal(await crash((p) => { p.a = own; return p.a.length; }), 3);
  assert.equal(await crash((p) => ({ ...p, a: own }).a.length), 3);
  assert.equal(await crash((p) => p.parts.size + p.all.size), 2);
  await assert.rejects(() => crash((p) => p.parts.get('x').a.length), /cannot read "a"/);
  await assert.rejects(() => crash((p) => [...p.all][0].length), /cannot read "a Set"/);
  pool.dispose();
});

test('D32: with nothing transferred the fallback gets the payload itself, which nobody has walked through', async (t) => {
  const self = new Map([['k', 1]]);
  self.set('self', self);
  let deep = null;
  for (let i = 0; i < 20000; i++) deep = { deep };
  for (const Double of [CrashingWorker, class extends CrashingWorker { postMessage() { throw new Error('cannot be cloned'); } }]) {
    useWorker(t, Double);
    const worker = new Double(), pool = createWorkerPool('', { workerFactory: () => ({ worker, terminate() {} }) });
    let reads = 0;
    const job = Object.defineProperty({}, 'big', { enumerable: true, get: () => { reads++; return 1; } });
    // The double that crashes copies the message once, as a real worker does, and cannot copy one as deep as this
    const copied = Double === CrashingWorker ? 1 : 0;
    const payload = { self, job, kept: new Uint8Array(4), ...(copied ? {} : { deep }) };
    assert.equal(await pool.submit(payload, { fallback: (p) => p === payload }), true);
    assert.equal(reads, copied, 'pool');
    const transferables = copied ? [] : [payload.kept.buffer]; // these stay when the message is not sent
    assert.equal(await runInBlobWorker((p) => p, payload, transferables), payload);
    assert.equal(reads, 2 * copied, 'runInBlobWorker');
    pool.dispose();
  }
});

test('D32: a fallback gets a long text at once', async (t) => {
  useWorker(t, class { constructor() { throw new Error('blocked by the page'); } });
  const text = 'x'.repeat(40_000_000), start = performance.now();
  assert.equal(await runInBlobWorker((p) => p.length, text), text.length);
  assert.ok(performance.now() - start < 500, 'the text was taken apart');
});

test('D32: runInBlobWorker settles after a crash when transferables is null', async (t) => {
  useWorker(t, CrashingWorker);
  const call = runInBlobWorker((p) => p.a.length, { a: new Float32Array(3) }, null);
  assert.equal(await Promise.race([call, sleep(1000).then(() => 'never settled')]), 3);
});

test('Extra: transcodeKtx2Async with transferInput names the cause when its worker crashes', async () => {
  const ktx2 = () => new Uint8Array(encodeKTX2RGBA8(4, 4, new Uint8Array(64).fill(200), { srgb: true })).slice();
  const pool = crashingPool();
  await assert.rejects(() => transcodeKtx2Async(ktx2(), { pool, transferInput: true }), /simulated crash.*transferred/);
  assert.equal((await transcodeKtx2Async(ktx2(), { pool })).width, 4);
  pool.dispose();

  // Without any worker nothing is transferred, so the input itself is still good
  const noWorkers = createWorkerPool('', { workerFactory: () => null });
  assert.equal((await transcodeKtx2Async(ktx2(), { pool: noWorkers, transferInput: true })).width, 4);
  noWorkers.dispose();
});

test('Extra: transcodeKtx2Async with transferInput works when the worker cannot import the decoder', async (t) => {
  /** Runs the real worker script on this thread, with `import()` blocked as a strict CSP does. */
  class ImportlessWorker {
    onmessage = null;
    constructor(url) {
      const scope = {
        postMessage: (data, transfer) => {
          const message = structuredClone(data, { transfer });
          setTimeout(() => this.onmessage({ data: message }));
        },
      };
      this.scope = resolveObjectURL(url).text().then((code) => {
        assert.match(code, /await import\(moduleUrl\)/);
        new Function('self', code.replace('await import(moduleUrl)', 'await Promise.reject(new Error("import blocked"))'))(scope);
        return scope;
      });
    }
    postMessage(message, transfer) {
      const data = structuredClone(message, { transfer });
      this.scope.then((scope) => scope.onmessage({ data }));
    }
    terminate() {}
  }
  useWorker(t, ImportlessWorker);
  t.after(disposeSharedWorkerPools);
  for (const transferInput of [false, true]) {
    const input = new Uint8Array(encodeKTX2RGBA8(4, 4, new Uint8Array(64).fill(200), { srgb: true })).slice();
    const texture = await transcodeKtx2Async(input, { transferInput });
    assert.equal(texture.width, 4);
    assert.deepEqual([...texture.rgba], Array(64).fill(200));
    assert.equal(input.byteLength === 0, transferInput);
  }
});

test('Extra: createWorkerPool takes size as another name for maxWorkers and has a size', () => {
  const pool = createWorkerPool('', { size: 7 });
  assert.equal(pool.stats().maxWorkers, 7);
  assert.equal(pool.size, 7);
  pool.terminate();
  assert.equal(createWorkerPool('', { size: 7, maxWorkers: 2 }).size, 2);
});
