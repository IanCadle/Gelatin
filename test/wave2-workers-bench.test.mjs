// Wave 2 Lane 2C behavioral test suite (100% CPU-only, real persistent worker pool, real Transferables,
// real Rust Naga 31.0.1 WGSL validation, real Fake-GPU shadow-ortho uniform capture, real PNG/MS-SSIM/prod bundles).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { execFileSync, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { deflateSync } from 'node:zlib';

import {
  createWorkerPool,
  defaultWorkerPoolSize,
  disposeSharedWorkerPools,
} from '../src/wasm/worker.mjs';
import {
  loadMeshletWasm,
  buildMeshletDagWorker,
  buildMeshletDagWasm,
} from '../src/wasm/index.mjs';
import { parseKTX2, transcodeKtx2Async } from '../src/gltf/ktx2.mjs';
import { defineComputeGraph } from '../src/field/compute-graph.mjs';
import { buildMeshletHierarchy, attachMeshletRuntime } from '../src/meshlet/index.mjs';
import { sunMatrix } from '../src/gpu/sun-shadow.mjs';
import { extractReversedZFrustumPlanes } from '../src/gpu/frustum.mjs';
import { geom, mat4 } from '../src/index.mjs';
import { encodeKTX2RGBA8 } from './helpers/compress.mjs';
import { install, makeDevice } from './helpers/fake-gpu.mjs';
import {
  decodePngRgba,
  computeMsSsimAndTileMin,
  evaluateBenchPairVisualParity,
  collectBenchProvenance,
  buildGelatinProdBundles,
  buildBenchHtml,
  buildFirstFrameHtml,
  resolveBenchImports,
} from '../scripts/bench-gpu-vs-three.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function findNagaFuzzer() {
  const exe = process.platform === 'win32' ? 'naga-fuzzer.exe' : 'naga-fuzzer';
  const candidates = [
    process.env.NAGA_FUZZER_BIN,
    fileURLToPath(new URL(`../crates/naga-fuzzer/target/release/${exe}`, import.meta.url)),
  ].filter(Boolean);
  for (const p of candidates) if (fs.existsSync(p)) return p;
  return null;
}

// Pure-Node PNG encoder supporting filter types 0..4 to verify decodePngRgba bit-exact round-trips
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makePngChunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)), false);
  return out;
}

function encodeTestPngRgba(width, height, rgba, filterCycle = [0, 1, 2, 3, 4]) {
  const stride = width * 4;
  const raw = new Uint8Array(height * (stride + 1));
  const paeth = (a, b, c) => {
    const p = a + b - c;
    const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
    return (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
  };
  for (let y = 0; y < height; y++) {
    const f = filterCycle[y % filterCycle.length];
    const dst = y * (stride + 1);
    raw[dst] = f;
    for (let x = 0; x < stride; x++) {
      const cur = rgba[y * stride + x];
      const a = x >= 4 ? rgba[y * stride + x - 4] : 0;
      const b = y > 0 ? rgba[(y - 1) * stride + x] : 0;
      const c = (x >= 4 && y > 0) ? rgba[(y - 1) * stride + x - 4] : 0;
      if (f === 0) raw[dst + 1 + x] = cur;
      else if (f === 1) raw[dst + 1 + x] = (cur - a) & 0xff;
      else if (f === 2) raw[dst + 1 + x] = (cur - b) & 0xff;
      else if (f === 3) raw[dst + 1 + x] = (cur - ((a + b) >> 1)) & 0xff;
      else raw[dst + 1 + x] = (cur - paeth(a, b, c)) & 0xff;
    }
  }
  const ihdr = new Uint8Array(13);
  const idv = new DataView(ihdr.buffer);
  idv.setUint32(0, width, false);
  idv.setUint32(4, height, false);
  ihdr[8] = 8; // bitDepth
  ihdr[9] = 6; // RGBA
  const idat = deflateSync(raw);
  const sig = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const c1 = makePngChunk('IHDR', ihdr);
  const c2 = makePngChunk('IDAT', idat);
  const c3 = makePngChunk('IEND', new Uint8Array(0));
  const png = new Uint8Array(sig.length + c1.length + c2.length + c3.length);
  let off = 0;
  for (const part of [sig, c1, c2, c3]) { png.set(part, off); off += part.length; }
  return png;
}

// ============================================================================
// 1. Persistent Cancellable Transferable Worker Pool (P1-1, 08.01-08.08)
// ============================================================================

test('createWorkerPool enforces bounded concurrency, persistent reuse, priority ordering, AbortSignal cancellation, timeout, and crash recovery', async () => {
  // defaultWorkerPoolSize clamps to Math.min(hardwareConcurrency || 4, 4)
  const origNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  try {
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { hardwareConcurrency: 16 } });
    assert.equal(defaultWorkerPoolSize(4), 4);
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { hardwareConcurrency: 2 } });
    assert.equal(defaultWorkerPoolSize(4), 2);
  } finally {
    if (origNav) Object.defineProperty(globalThis, 'navigator', origNav);
    else delete globalThis.navigator;
  }

  // (a) Bounded concurrency + persistent worker reuse + Transferables
  let spawned = 0;
  let terminated = 0;
  const seenTransfers = [];
  const pool = createWorkerPool('/* mock */', {
    maxWorkers: 2,
    unwrapResult: true,
    workerFactory() {
      spawned++;
      let alive = true;
      const worker = {
        onmessage: null,
        onerror: null,
        postMessage(msg, xfer = []) {
          seenTransfers.push(xfer.length);
          setTimeout(() => {
            if (!alive) return;
            worker.onmessage?.({ data: { id: msg.id, ok: true, result: { label: msg.label, sum: msg.buf[0] + msg.buf[1] } } });
          }, 8);
        },
        terminate() {
          if (alive) { alive = false; terminated++; }
        },
      };
      return { worker, terminate: () => worker.terminate() };
    },
  });

  const jobs = Array.from({ length: 6 }, (_, i) => {
    const buf = new Uint8Array([i, i * 2]);
    return pool.submit({ label: `j${i}`, buf }, { transferables: [buf.buffer] });
  });
  const results = await Promise.all(jobs);
  assert.equal(results.length, 6);
  assert.equal(results[5].sum, 15);
  assert.equal(spawned, 2, 'persistent pool must spawn at most maxWorkers=2 across 6 tasks');
  assert.equal(terminated, 0, 'persistent workers must stay alive across tasks');
  assert.ok(seenTransfers.every((n) => n === 1), 'Transferable ArrayBuffers must be forwarded');
  assert.deepEqual(pool.stats(), {
    maxWorkers: 2, activeWorkers: 2, busyWorkers: 0, idleWorkers: 2,
    queued: 0, completed: 6, cancelled: 0, timedOut: 0, disposed: false,
  });
  pool.dispose();
  assert.equal(terminated, 2, 'dispose() must terminate all persistent workers');

  // (b) Priority queue ordering + FIFO tie-break + queued AbortSignal + in-flight AbortSignal + timeout
  const order = [];
  let inFlightResolvers = [];
  let prioSpawned = 0;
  let prioTerminated = 0;
  const prioPool = createWorkerPool('/* prio */', {
    maxWorkers: 1,
    unwrapResult: true,
    workerFactory() {
      prioSpawned++;
      let alive = true;
      const worker = {
        onmessage: null,
        onerror: null,
        postMessage(msg) {
          order.push(msg.tag);
          if (msg.hang) return; // simulates hung/long task for timeout or in-flight abort
          const finish = () => {
            if (!alive) return;
            worker.onmessage?.({ data: { id: msg.id, ok: true, result: msg.tag } });
          };
          if (msg.hold) inFlightResolvers.push(finish);
          else setTimeout(finish, 2);
        },
        terminate() {
          if (alive) { alive = false; prioTerminated++; }
        },
      };
      return { worker, terminate: () => worker.terminate() };
    },
  });

  // Pre-aborted signal rejects immediately without spawning
  const preAborted = new AbortController();
  preAborted.abort('already-cancelled');
  await assert.rejects(() => prioPool.submit({ tag: 'never' }, { signal: preAborted.signal }), { name: 'AbortError' });
  assert.equal(prioSpawned, 0);

  // Occupy single worker, enqueue mixed priorities + one queued task that gets aborted before dispatch
  const pFirst = prioPool.submit({ tag: 'first', hold: true }, { priority: 0 });
  const abortQueued = new AbortController();
  const pQueuedCancelled = prioPool.submit({ tag: 'cancelled-in-queue' }, { priority: 100, signal: abortQueued.signal });
  const pLow = prioPool.submit({ tag: 'p1' }, { priority: 1 });
  const pHighA = prioPool.submit({ tag: 'p10_a' }, { priority: 10 });
  const pMid = prioPool.submit({ tag: 'p5' }, { priority: 5 });
  const pHighB = prioPool.submit({ tag: 'p10_b' }, { priority: 10 });

  abortQueued.abort('skip');
  await assert.rejects(() => pQueuedCancelled, { name: 'AbortError' });

  // Release first task so priority queue drains in strict [p10_a, p10_b, p5, p1] order
  inFlightResolvers.shift()();
  const drained = await Promise.all([pFirst, pLow, pHighA, pMid, pHighB]);
  assert.deepEqual(drained, ['first', 'p1', 'p10_a', 'p5', 'p10_b']);
  assert.deepEqual(order, ['first', 'p10_a', 'p10_b', 'p5', 'p1']);
  assert.equal(prioSpawned, 1, 'same persistent worker reused across all 5 completed jobs');

  // In-flight AbortSignal terminates stuck worker slot and immediately pumps next queued job on replacement worker
  const abortInFlight = new AbortController();
  const pStuck = prioPool.submit({ tag: 'stuck-abort', hang: true }, { signal: abortInFlight.signal });
  const pAfterAbort = prioPool.submit({ tag: 'after-abort' });
  abortInFlight.abort('user-cancel');
  await assert.rejects(() => pStuck, { name: 'AbortError' });
  assert.equal(await pAfterAbort, 'after-abort');
  assert.equal(prioTerminated, 1, 'aborted in-flight worker must be terminated cleanly');

  // Per-task timeoutMs rejects hung worker with TimeoutError, terminates slot, and keeps pool healthy
  const pTimedOut = prioPool.submit({ tag: 'hang-timeout', hang: true }, { timeoutMs: 25 });
  const pAfterTimeout = prioPool.submit({ tag: 'after-timeout' });
  await assert.rejects(() => pTimedOut, { name: 'TimeoutError' });
  assert.equal(await pAfterTimeout, 'after-timeout');
  assert.equal(prioPool.stats().timedOut, 1);
  prioPool.dispose();

  // (c) Worker crash recovery + CSP/null workerFactory inline fallback
  const crashPool = createWorkerPool('/* crash */', {
    maxWorkers: 1,
    fallback: (p) => ({ recovered: true, x: p.x * 3 }),
    workerFactory() {
      const worker = {
        onmessage: null,
        onerror: null,
        postMessage() { setTimeout(() => worker.onerror?.({ message: 'simulated worker crash' }), 2); },
        terminate() {},
      };
      return { worker, terminate: () => {} };
    },
  });
  const recovered = await crashPool.submit({ x: 7 });
  assert.deepEqual(recovered, { recovered: true, x: 21 });
  crashPool.dispose();

  const cspPool = createWorkerPool('/* csp */', {
    maxWorkers: 2,
    fallback: (p) => p.v + 1,
    workerFactory: () => null,
  });
  assert.equal(await cspPool.submit({ v: 41 }), 42);
  cspPool.dispose();
});

test('buildMeshletDagWorker reuses persistent Transferable pool, preserves caller buffers, and honors AbortSignal + Node fallback', async () => {
  let hasWasm = false;
  try { await loadMeshletWasm(); hasWasm = true; } catch { hasWasm = false; }
  const sphere = geom.sphere(1.0, 16, 12);

  // Verify pre-aborted AbortSignal rejects immediately
  const ac = new AbortController();
  ac.abort('cancelled');
  await assert.rejects(() => buildMeshletDagWorker(sphere, { signal: ac.signal }), { name: 'AbortError' });

  // Verify persistent pool reuse + Transferables + non-neutered caller buffers
  let poolSpawns = 0;
  let lastXferCount = 0;
  const mockMeshletPool = createWorkerPool('/* wasm-meshlet */', {
    maxWorkers: 1,
    workerFactory() {
      poolSpawns++;
      const worker = {
        onmessage: null,
        onerror: null,
        postMessage(msg, xfer = []) {
          lastXferCount = xfer.length;
          // Execute real WASM build inside simulated worker and send Transferable outputs back
          const dag = buildMeshletDagWasm(
            { positions: msg.positions, normals: msg.normals, uvs: msg.uvs, indices: msg.indices },
            { maxVerts: msg.maxVerts, maxTris: msg.maxTris, coneWeight: msg.coneWeight, attrWeight: msg.attrWeight },
          );
          const header = new Float32Array(16);
          header[0] = dag.boundsMin[0]; header[1] = dag.boundsMin[1]; header[2] = dag.boundsMin[2]; header[3] = dag.boundsExtent;
          header[4] = dag.clusterCount; header[5] = dag.groupCount; header[6] = dag.bvhNodeCount;
          header[7] = dag.vertexCount; header[8] = dag.meshletVerts.length; header[9] = dag.meshletTris.length;
          header[10] = dag.lodLevels; header[11] = dag.leafCount; header[12] = dag.coneCullRatio;
          setTimeout(() => {
            worker.onmessage?.({
              data: {
                id: msg.id, ok: true, header,
                quantVerts: dag.quantVerts, meshletVerts: dag.meshletVerts, meshletTris: dag.meshletTris,
                descriptors: dag.descriptors, bvhNodes: dag.bvhNodes,
              },
            });
          }, 1);
        },
        terminate() {},
      };
      return { worker, terminate: () => {} };
    },
  });

  const posBefore = sphere.positions.byteLength;
  const dag1 = await buildMeshletDagWorker(sphere, { pool: mockMeshletPool, maxTris: 64, priority: 2 });
  const dag2 = await buildMeshletDagWorker(sphere, { pool: mockMeshletPool, maxTris: 64, priority: 1 });
  const dag3 = await buildMeshletDagWorker(sphere, { pool: mockMeshletPool, maxTris: 64 });
  if (hasWasm) {
    assert.equal(poolSpawns, 1, '3 sequential meshlet builds must reuse 1 persistent worker');
    assert.equal(mockMeshletPool.stats().completed, 3);
    assert.ok(lastXferCount >= 2, 'positions and indices ArrayBuffers must be transferred');
    assert.equal(dag1.backend, 'wasm-worker');
  } else {
    assert.equal(dag1.backend, 'js');
    assert.ok(dag1.clusterCount > 0);
  }
  assert.equal(dag1.clusterCount, dag2.clusterCount);
  assert.equal(dag2.clusterCount, dag3.clusterCount);
  assert.equal(sphere.positions.byteLength, posBefore, 'caller positions buffer must NOT be neutered');
  mockMeshletPool.dispose();

  // Verify Node inline fallback without pool
  const inlineDag = await buildMeshletDagWorker(sphere, { maxTris: 64 });
  assert.ok(inlineDag.clusterCount > 0);
  disposeSharedWorkerPools();
});

test('transcodeKtx2Async uses persistent Transferable pool, supports inline fallback, custom transcoder, and AbortSignal', async () => {
  const w = 4, h = 4;
  const rgba = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    rgba[i * 4 + 0] = (i * 17) & 255;
    rgba[i * 4 + 1] = (i * 31) & 255;
    rgba[i * 4 + 2] = (i * 53) & 255;
    rgba[i * 4 + 3] = 255;
  }
  const ktxBytes = encodeKTX2RGBA8(w, h, rgba, { srgb: true });

  // Node SSR inline fallback
  const inlineRes = await transcodeKtx2Async(ktxBytes);
  assert.equal(inlineRes.width, w);
  assert.equal(inlineRes.height, h);
  assert.deepEqual([...inlineRes.rgba], [...rgba]);

  // Persistent Transferable worker pool path
  let workerCalls = 0;
  let xferSent = 0;
  const mockKtxPool = createWorkerPool('/* ktx2 */', {
    maxWorkers: 1,
    unwrapResult: true,
    workerFactory() {
      const worker = {
        onmessage: null,
        onerror: null,
        postMessage(msg, xfer = []) {
          workerCalls++;
          xferSent = xfer.length;
          parseKTX2(msg.bytes).then((parsed) => {
            worker.onmessage?.({ data: { id: msg.id, ok: true, result: parsed } });
          });
        },
        terminate() {},
      };
      return { worker, terminate: () => {} };
    },
  });

  const pooled1 = await transcodeKtx2Async(ktxBytes, { pool: mockKtxPool, priority: 5 });
  const pooled2 = await transcodeKtx2Async(ktxBytes, { pool: mockKtxPool, priority: 1 });
  assert.equal(workerCalls, 2);
  assert.equal(xferSent, 1, 'KTX2 payload ArrayBuffer must be passed as Transferable');
  assert.equal(ktxBytes.byteLength > 0, true, 'caller KTX2 buffer must remain intact');
  assert.deepEqual([...pooled1.rgba], [...rgba]);
  assert.deepEqual([...pooled2.rgba], [...rgba]);
  mockKtxPool.dispose();

  // Dynamic-import-blocked worker cleanly falls back inline via __needsInlineFallback
  const fallbackPool = createWorkerPool('/* ktx2-fallback */', {
    maxWorkers: 1,
    unwrapResult: true,
    workerFactory() {
      const worker = {
        onmessage: null,
        onerror: null,
        postMessage(msg) {
          setTimeout(() => worker.onmessage?.({ data: { id: msg.id, ok: true, result: { __needsInlineFallback: true } } }), 1);
        },
        terminate() {},
      };
      return { worker, terminate: () => {} };
    },
  });
  const fbRes = await transcodeKtx2Async(ktxBytes, { pool: fallbackPool });
  assert.deepEqual([...fbRes.rgba], [...rgba]);
  fallbackPool.dispose();

  // AbortSignal pre-abort
  const ac = new AbortController();
  ac.abort('stop');
  await assert.rejects(() => transcodeKtx2Async(ktxBytes, { signal: ac.signal }), { name: 'AbortError' });
});

// ============================================================================
// 2. Bank-Conflict-Free ComputeGraph Scans + Live Rust Naga 31.0.1 Validation (27.02)
// ============================================================================

test('ComputeGraph Blelloch wgScan padding eliminates shared-memory bank conflicts, preserves exact numerical results, and validates in Rust Naga 31.0.1', () => {
  // Mathematical verification of scanPad(idx) = idx + (idx >> 5) across all 128 threads & all Blelloch strides
  const N = 128;
  const PAD_SIZE = N + (N >> 5); // 132
  const scanPad = (idx) => idx + (idx >> 5);
  let maxIdx = 0;
  for (let i = 0; i < N; i++) maxIdx = Math.max(maxIdx, scanPad(i));
  assert.equal(maxIdx, 130);
  assert.ok(maxIdx < PAD_SIZE, 'all padded indices must stay strictly < 132');

  // Check zero 32-bank conflicts within every 32-lane warp on every Blelloch up-sweep/down-sweep step
  for (let offset = 1; offset < N; offset <<= 1) {
    const d = N / (2 * offset);
    for (let warpStart = 0; warpStart < d; warpStart += 32) {
      const warpEnd = Math.min(d, warpStart + 32);
      const banksAi = new Set();
      const banksBi = new Set();
      for (let l = warpStart; l < warpEnd; l++) {
        const ai = scanPad(offset * (2 * l + 1) - 1);
        const bi = scanPad(offset * (2 * l + 2) - 1);
        assert.ok(ai < PAD_SIZE && bi < PAD_SIZE);
        banksAi.add(ai & 31);
        banksBi.add(bi & 31);
      }
      assert.equal(banksAi.size, warpEnd - warpStart, `offset=${offset} ai must have 0 bank conflicts`);
      assert.equal(banksBi.size, warpEnd - warpStart, `offset=${offset} bi must have 0 bank conflicts`);
    }
  }

  // Build real ComputeGraphs exercising prefixSum (u32 exclusive, f32 inclusive), compact, and radixSort (4-bit & 8-bit)
  const gPrefix = defineComputeGraph((g) => {
    const src = g.input('src', 'u32');
    const excl = src.prefixSum({ exclusive: true });
    const incl = src.prefixSum({ exclusive: false });
    g.output('excl', excl);
    g.output('incl', incl);
  });
  const gCompact = defineComputeGraph((g) => {
    const src = g.input('src', 'f32');
    const kept = src.compact((x) => x.gt(0));
    g.output('kept', kept);
  });
  const gSort4 = defineComputeGraph((g) => {
    const keys = g.input('keys', 'u32');
    const vals = g.input('vals', 'u32');
    const sorted = keys.radixSort(vals, { radixBits: 4 });
    g.output('sortedKeys', sorted);
    g.output('sortedVals', sorted.values);
  });
  const gSort8 = defineComputeGraph((g) => {
    const keys = g.input('keys', 'u32');
    const sorted = keys.radixSort({ radixBits: 8 });
    g.output('sortedKeys', sorted);
  });

  // Verify workgroupMemoryBytes reflects 132-element padded shared memory (still << 16 KB!)
  const prefPass = gPrefix.compiled.passes.find((p) => p.kind === 'prefixSum');
  assert.equal(prefPass.workgroupMemoryBytes, 132 * 4);
  const sort8Pass = gSort8.compiled.passes.find((p) => p.kind === 'radixSort');
  assert.equal(sort8Pass.workgroupMemoryBytes, (256 + 132) * 4);
  assert.ok(sort8Pass.workgroupMemoryBytes < 16384);

  // Verify exact numerical equivalence on multi-block (> 256 elements) CPU execution
  const count = 300;
  const uSrc = new Uint32Array(count);
  for (let i = 0; i < count; i++) uSrc[i] = (i * 7 + 3) % 19;
  const prefOut = gPrefix.createRunner().runCpu({ src: uSrc });
  let running = 0;
  for (let i = 0; i < count; i++) {
    assert.equal(prefOut.excl[i], running);
    running += uSrc[i];
    assert.equal(prefOut.incl[i], running);
  }

  const fSrc = new Float32Array(count);
  for (let i = 0; i < count; i++) fSrc[i] = (i % 3 === 0) ? i + 1 : -i;
  const cmpOut = gCompact.createRunner().runCpu({ src: fSrc });
  assert.equal(cmpOut.kept.length, 100);
  assert.equal(cmpOut.kept[0], 1);
  assert.equal(cmpOut.kept[99], 298);

  const rKeys = new Uint32Array(count);
  const rVals = new Uint32Array(count);
  for (let i = 0; i < count; i++) { rKeys[i] = ((count - i) * 2654435761) >>> 0; rVals[i] = i; }
  const sOut = gSort4.createRunner().runCpu({ keys: rKeys, vals: rVals });
  for (let i = 1; i < count; i++) {
    assert.ok(sOut.sortedKeys[i - 1] <= sOut.sortedKeys[i], 'radixSort output must be sorted');
  }

  // Validate ALL generated WGSL shaders live through Rust Naga 31.0.1
  const nagaBin = findNagaFuzzer();
  if (nagaBin) {
    const shaders = [];
    for (const [label, cg] of [['prefix', gPrefix], ['compact', gCompact], ['sort4', gSort4], ['sort8', gSort8]]) {
      for (const pass of cg.compiled.passes) {
        if (pass.wgsl) shaders.push({ id: `${label}_${pass.id}`, shader_name: `${label}_${pass.id}`, lang: 'wgsl', code: pass.wgsl });
        if (pass.scanWgsl) shaders.push({ id: `${label}_${pass.id}_scan`, shader_name: `${label}_${pass.id}_scan`, lang: 'wgsl', code: pass.scanWgsl });
        if (pass.predWgsl) shaders.push({ id: `${label}_${pass.id}_pred`, shader_name: `${label}_${pass.id}_pred`, lang: 'wgsl', code: pass.predWgsl });
      }
    }
    const res = spawnSync(nagaBin, ['-'], { input: JSON.stringify({ shaders }), encoding: 'utf8' });
    assert.equal(res.status, 0, `Naga 31.0.1 exited ${res.status}: ${res.stderr || res.stdout}`);
    const parsed = JSON.parse(res.stdout);
    const failed = parsed.failed ?? parsed.summary?.failed ?? 0;
    const passed = parsed.passed ?? parsed.summary?.passed ?? 0;
    assert.equal(failed, 0, `ComputeGraph padded scan WGSL failed Naga 31.0.1: ${JSON.stringify((parsed.results ?? []).filter((r) => !r.ok))}`);
    assert.ok(passed >= 6, `expected >= 6 Naga-validated compute shaders, got ${passed}`);
  }
});

// ============================================================================
// 3. Meshlet Shadow Cascade Light-Ortho projScale & Center (10.05, 14.02)
// ============================================================================

test('attachMeshletRuntime uploads light-ortho projScale, cascade center, and ortho flag (256) to shadowCull for CSM 0 & 1', () => {
  install();
  const device = makeDevice();
  const writes = [];
  const origWriteBuffer = device.queue.writeBuffer.bind(device.queue);
  device.queue.writeBuffer = (buf, off, data, ...rest) => {
    const ab = data instanceof ArrayBuffer ? data.slice(0) : data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
    writes.push({ buf, off, f32: new Float32Array(ab) });
    return origWriteBuffer(buf, off, data, ...rest);
  };

  let registeredCull = null;
  const mockRenderer = {
    backend: 'webgpu',
    capabilities: () => ({ shadowSize: 2048, isMobileTbdr: true }),
    sceneMaterial: () => null,
    addComputePass(pass) {
      if (pass.id.endsWith('-cull')) {
        registeredCull = pass;
        pass.createResources({ device, queue: device.queue, bindGroupLayout: {} });
      }
    },
    addRenderPass() {},
    addShadowPass() {},
    addPickPass() {},
    registerShadowBounds() {},
    unregisterShadowBounds() {},
    removeCustomPass() {},
    requestDepthResolve() {},
    getResolvedDepthView: () => null,
    getPrevViewProj: () => null,
    hasValidPrevDepth: () => false,
    isSunShadowDirty: () => true,
  };

  const asset = buildMeshletHierarchy(geom.sphere(1, 20, 16), { maxLodLevels: 3 });
  const rt = attachMeshletRuntime(mockRenderer, asset, {
    id: 'shadow_ortho_test',
    instances: [{ pos: [0, 0, 0] }],
    castShadow: true,
    visBuffer: false,
  });

  try {
    const sunDir = [0.3, 0.9, 0.316227766]; // unit-length sun direction
    const len = Math.hypot(...sunDir);
    const sun = sunDir.map((v) => v / len);

    const area0 = { center: [10, 0, -5], radius: 20, back: 120, near: 2, far: 300 };
    const area1 = { center: [50, 0, -30], radius: 120, back: 360, near: 10, far: 900 };
    const svp0 = sunMatrix(area0, sun, 2048, mat4.ortho01, new Float32Array(16));
    const svp1 = sunMatrix(area1, sun, 2048, mat4.ortho01, new Float32Array(16));
    const planes0 = extractReversedZFrustumPlanes(svp0, new Float32Array(24));
    const planes1 = extractReversedZFrustumPlanes(svp1, new Float32Array(24));

    writes.length = 0;
    registeredCull.updateUniforms({
      width: 1280,
      height: 720,
      shadowSize: 2048,
      camera: { eye: [500, 100, 500], target: [500, 100, 490], fovY: Math.PI / 4, near: 0.1, far: 1500 },
      shadowViewProj0: svp0,
      shadowViewProj1: svp1,
      shadowFrustumPlanes0: planes0,
      shadowFrustumPlanes1: planes1,
    });

    // Capture shadowCull writes (256-byte slots: offset 0 for Cascade 0, offset 256 for Cascade 1)
    const shadowWrites = writes.filter((w) => w.f32.length === 60);
    const c0 = shadowWrites.find((w, idx) => idx > 0 && w.off === 0);
    const c1 = shadowWrites.find((w) => w.off === 256);
    assert.ok(c0 && c1, 'expected shadowCull uniform writes at offsets 0 and 256');

    const u0 = new Uint32Array(c0.f32.buffer);
    const u1 = new Uint32Array(c1.f32.buffer);

    // Cascade 0: ortho texel projScale = 2048 / (2 * 20) = 51.2 texels/m (NOT main-camera perspective ~869!)
    assert.ok(Math.abs(c0.f32[27] - 51.2) < 0.05, `cascade 0 projScale=${c0.f32[27]} expected ~51.2`);
    assert.ok((u0[35] & 256) !== 0, 'cascade 0 must set isOrtho bit (256)');
    assert.ok((u0[35] & 512) !== 0, 'cascade 0 must set isShadow bit (512)');
    assert.equal(u0[35] & 2, 0, 'cascade 0 must NOT enable back-face cone cull (bit 2)');
    // Light-frustum center should project to NDC (0, 0, 0.5) under svp0 (NOT main camera [500, 100, 500])
    assert.ok(Math.hypot(c0.f32[24] - 500, c0.f32[25] - 100, c0.f32[26] - 500) > 400, 'cascade 0 eye must be light-frustum center, not main camera');
    const ndc0X = svp0[0] * c0.f32[24] + svp0[4] * c0.f32[25] + svp0[8] * c0.f32[26] + svp0[12];
    const ndc0Y = svp0[1] * c0.f32[24] + svp0[5] * c0.f32[25] + svp0[9] * c0.f32[26] + svp0[13];
    const ndc0Z = svp0[2] * c0.f32[24] + svp0[6] * c0.f32[25] + svp0[10] * c0.f32[26] + svp0[14];
    assert.ok(Math.abs(ndc0X) < 1e-4 && Math.abs(ndc0Y) < 1e-4 && Math.abs(ndc0Z - 0.5) < 1e-4, `cascade 0 center must map to NDC (0,0,0.5), got (${ndc0X},${ndc0Y},${ndc0Z})`);

    // Cascade 1: ortho texel projScale = 2048 / (2 * 120) = 8.5333 texels/m (6x coarser than Cascade 0)
    assert.ok(Math.abs(c1.f32[27] - (2048 / 240)) < 0.05, `cascade 1 projScale=${c1.f32[27]} expected ~8.533`);
    assert.ok((u1[35] & 256) !== 0 && (u1[35] & 512) !== 0, 'cascade 1 must set isOrtho | isShadow bits');
    const ndc1X = svp1[0] * c1.f32[24] + svp1[4] * c1.f32[25] + svp1[8] * c1.f32[26] + svp1[12];
    const ndc1Y = svp1[1] * c1.f32[24] + svp1[5] * c1.f32[25] + svp1[9] * c1.f32[26] + svp1[13];
    const ndc1Z = svp1[2] * c1.f32[24] + svp1[6] * c1.f32[25] + svp1[10] * c1.f32[26] + svp1[14];
    assert.ok(Math.abs(ndc1X) < 1e-4 && Math.abs(ndc1Y) < 1e-4 && Math.abs(ndc1Z - 0.5) < 1e-4, 'cascade 1 center must map to NDC (0,0,0.5)');
  } finally {
    rt.dispose();
  }
});

// ============================================================================
// 4. Bench Visual Parity (MS-SSIM + 16x16 Tile-Min), --prod Bundles & Provenance (P1-6)
// ============================================================================

test('bench-gpu-vs-three PNG decoder, MS-SSIM + 16x16 tile-min parity, git/CLI provenance, and --prod bundle mode', async () => {
  const w = 64, h = 64;
  const imgA = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      imgA[o + 0] = (x * 4) & 255;
      imgA[o + 1] = (y * 4) & 255;
      imgA[o + 2] = ((x ^ y) * 3) & 255;
      imgA[o + 3] = 255;
    }
  }

  // Round-trip PNG with ALL 5 scanline filters (None, Sub, Up, Average, Paeth)
  const pngA = encodeTestPngRgba(w, h, imgA, [0, 1, 2, 3, 4]);
  const decodedA = decodePngRgba(pngA);
  assert.equal(decodedA.width, w);
  assert.equal(decodedA.height, h);
  assert.deepEqual([...decodedA.data], [...imgA]);

  // Identical PNGs pass visual parity with MS-SSIM = 1 and tileMinSsim = 1
  const identical = evaluateBenchPairVisualParity(pngA, pngA);
  assert.equal(identical.passed, true);
  assert.equal(identical.msSsim, 1);
  assert.equal(identical.tileMinSsim, 1);
  assert.equal(identical.flipLike.mean, 0);
  assert.equal(identical.psnr, 99);

  // Localized single-tile shader corruption (4x4 tile in top-left of 64x64 image -> 1/256 = 0.4% area!)
  const imgBroken = new Uint8Array(imgA);
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const o = (y * w + x) * 4;
      imgBroken[o + 0] = 255;
      imgBroken[o + 1] = 0;
      imgBroken[o + 2] = 0;
    }
  }
  const pngBroken = encodeTestPngRgba(w, h, imgBroken);
  const brokenParity = evaluateBenchPairVisualParity(pngBroken, pngA);
  assert.ok(brokenParity.msSsim > 0.9, `localized 1.5% bug leaves global MS-SSIM high (${brokenParity.msSsim})`);
  assert.ok(brokenParity.tileMinSsim < 0.35, `16x16 tile-min SSIM must catch localized corruption (got ${brokenParity.tileMinSsim})`);
  assert.equal(brokenParity.passed, false, 'visual parity must fail when worst tile collapses');
  assert.ok(brokenParity.worstTile.col <= 1 && brokenParity.worstTile.row <= 1, 'worstTile must pinpoint corrupted quadrant');

  const directStruct = computeMsSsimAndTileMin(decodedA, decodedA);
  assert.equal(directStruct.tileCount, 256);

  // Provenance captures exact git rev-parse HEAD + CLI invocation + bundleMode
  const headSha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: REPO_ROOT, encoding: 'utf8' }).trim();
  const prov = collectBenchProvenance({
    rootDir: REPO_ROOT,
    argv: ['node', 'scripts/bench-gpu-vs-three.mjs', '--prod', '--quick', '--only', 'scene2'],
    prod: true,
  });
  assert.equal(prov.gitCommit, headSha);
  assert.match(prov.gitCommit, /^[0-9a-f]{40}$/);
  assert.equal(prov.bundleMode, 'prod');
  assert.equal(prov.minified, true);
  assert.ok(prov.cliInvocation.includes('--prod --quick --only scene2'));
  assert.deepEqual(prov.cliArgs, ['--prod', '--quick', '--only', 'scene2']);

  // Dev vs --prod HTML entry resolution
  assert.equal(resolveBenchImports(false).indexUrl, '/src/index.mjs');
  assert.equal(resolveBenchImports(true).indexUrl, '/dist/bundles/gelatin.min.mjs');
  const devHtml = buildBenchHtml({ prod: false });
  const prodHtml = buildBenchHtml({ prod: true });
  assert.ok(devHtml.includes("'/src/index.mjs'") && devHtml.includes("'/src/meshlet/index.mjs'"));
  assert.ok(prodHtml.includes("'/dist/bundles/gelatin.min.mjs'") && prodHtml.includes("'/dist/bundles/gelatin-gpu.min.mjs'") && prodHtml.includes("'/dist/bundles/gelatin-meshlet.min.mjs'"));
  assert.ok(buildFirstFrameHtml({ prod: true }).includes("'/dist/bundles/gelatin.min.mjs'"));

  // Build real minified production bundles into an isolated temp directory (never pollutes repo!)
  const tmpOut = await fsp.mkdtemp(path.join(os.tmpdir(), 'gelatin-prod-bundles-'));
  try {
    const built = await buildGelatinProdBundles({ rootDir: REPO_ROOT, outDir: tmpOut });
    assert.ok(built.files['gelatin.min.mjs']?.brotliKB > 0);
    assert.ok(built.files['gelatin-gpu.min.mjs']?.brotliKB > 0);
    assert.ok(built.files['gelatin-meshlet.min.mjs']?.brotliKB > 0);
    assert.ok(fs.existsSync(path.join(tmpOut, 'gelatin.min.mjs')));
    assert.ok(fs.existsSync(path.join(tmpOut, 'gelatin-gpu.min.mjs')));
    assert.ok(fs.existsSync(path.join(tmpOut, 'gelatin-meshlet.min.mjs')));
  } finally {
    await fsp.rm(tmpOut, { recursive: true, force: true });
  }
});
