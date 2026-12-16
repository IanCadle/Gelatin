// @gelatin/engine/wasm/worker — SSR-safe inline Blob Web Workers & persistent cancellable
// Transferable ArrayBuffer worker pool.
// Avoids cross-origin CDN SecurityError and Vite `.vite/deps` worker URL breakage,
// requires zero COOP/COEP headers (uses Transferable ArrayBuffers, never SharedArrayBuffer),
// and falls back cleanly under Next.js App Router / Node / CSP-restricted environments.

import { warnOnce } from '../core/index.mjs';

/**
 * Returns true only when browser Web Workers + Blob object URLs are available.
 * Safe in SSR (Next.js App Router, Node, Deno, edge workers).
 */
export function isWorkerSupported() {
  return (
    typeof Worker === 'function' &&
    typeof Blob === 'function' &&
    typeof URL === 'function' &&
    typeof URL.createObjectURL === 'function'
  );
}

/**
 * Default bounded concurrency for Gelatin worker pools: `Math.min(hardwareConcurrency || 4, maxCap)`.
 */
export function defaultWorkerPoolSize(maxCap = 4) {
  const hc = typeof navigator !== 'undefined' ? Number(navigator.hardwareConcurrency) : 4;
  const threads = Number.isFinite(hc) && hc >= 1 ? Math.floor(hc) : 4;
  return Math.max(1, Math.min(threads, Math.max(1, maxCap | 0)));
}

function makeAbortError(message = 'The worker task was aborted.') {
  if (typeof DOMException === 'function') {
    return new DOMException(message, 'AbortError');
  }
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

function makeTimeoutError(timeoutMs) {
  const err = new Error(`Worker task timed out after ${timeoutMs} ms.`);
  err.name = 'TimeoutError';
  return err;
}

/**
 * Spawn an inline Blob Web Worker from JS source text (avoids cross-origin Worker SecurityError
 * and bundler worker-chunk path failures). Automatically revokes its object URL.
 *
 * @param {string} sourceCode
 * @param {{ type?: 'classic' | 'module', name?: string }} [opts]
 * @returns {{ worker: Worker, terminate: () => void } | null}
 */
export function createBlobWorker(sourceCode, opts = {}) {
  if (!isWorkerSupported()) return null;
  let objectUrl = null;
  try {
    const blob = new Blob([sourceCode], { type: 'text/javascript' });
    objectUrl = URL.createObjectURL(blob);
    const worker = new Worker(objectUrl, {
      type: opts.type ?? 'classic',
      ...(opts.name ? { name: opts.name } : {}),
    });
    // Revoke promptly after Worker construction initiates load (or on terminate)
    const revoke = () => {
      if (objectUrl) {
        try {
          URL.revokeObjectURL(objectUrl);
        } catch {
          // Ignore revoke failure in sandboxed runtimes where URLs auto-expire.
        }
        objectUrl = null;
      }
    };
    const origTerminate = worker.terminate.bind(worker);
    const terminate = () => {
      revoke();
      origTerminate();
    };
    return { worker, terminate };
  } catch (err) {
    if (objectUrl) {
      try {
        URL.revokeObjectURL(objectUrl);
      } catch {
        // Ignore cleanup failure when Worker construction itself failed (e.g. strict CSP).
      }
    }
    warnOnce(`Gelatin inline Blob Worker unavailable (${err?.message ?? err}); running on main thread.`);
    return null;
  }
}

/**
 * Create a bounded, priority-queued, cancellable (`AbortSignal` + per-task timeout) persistent
 * Transferable `ArrayBuffer` worker pool. Zero `SharedArrayBuffer` / COOP-COEP headers required;
 * falls back cleanly to `opts.fallback` when Workers are unavailable (SSR / Node / strict CSP).
 *
 * @param {string} workerCode
 * @param {{
 *   maxWorkers?: number,
 *   type?: 'classic' | 'module',
 *   name?: string,
 *   defaultTimeoutMs?: number | null,
 *   fallback?: ((payload: any, taskOpts?: any) => any) | null,
 *   fallbackOnError?: boolean,
 *   unwrapResult?: boolean,
 *   workerFactory?: ((slotId: number) => { worker: Worker, terminate: () => void } | null) | null,
 * }} [opts]
 */
export function createWorkerPool(workerCode, opts = {}) {
  const maxWorkers = Math.max(1, Math.min(Math.floor(opts.maxWorkers ?? defaultWorkerPoolSize(4)), 16));
  const workerType = opts.type ?? 'classic';
  const baseName = opts.name ?? 'gelatin-pool-worker';
  const defaultTimeoutMs = opts.defaultTimeoutMs ?? null;
  const poolFallback = typeof opts.fallback === 'function' ? opts.fallback : null;
  const fallbackOnError = opts.fallbackOnError !== false;
  const unwrapResult = opts.unwrapResult === true;
  const workerFactory = typeof opts.workerFactory === 'function' ? opts.workerFactory : null;

  const slots = [];
  const queue = [];
  let nextSlotId = 1;
  let nextTaskId = 1;
  let disposed = false;
  let completed = 0;
  let cancelled = 0;
  let timedOut = 0;

  const clearTaskHooks = (task) => {
    if (task.timer != null) {
      clearTimeout(task.timer);
      task.timer = null;
    }
    if (task.signal && task.abortHandler) {
      try {
        task.signal.removeEventListener('abort', task.abortHandler);
      } catch {
        // Ignore removal errors on synthetic or already-disposed AbortSignal objects.
      }
      task.abortHandler = null;
    }
  };

  const removeSlot = (slot) => {
    const idx = slots.indexOf(slot);
    if (idx >= 0) slots.splice(idx, 1);
    slot.busy = false;
    slot.task = null;
    try {
      slot.terminate();
    } catch {
      // Worker may already be terminated.
    }
  };

  const runFallback = (task) => {
    const fb = task.fallback ?? poolFallback;
    if (!fb) {
      clearTaskHooks(task);
      if (!task.settled) {
        task.settled = true;
        task.reject(new Error('Web Workers unavailable and no fallback handler was supplied.'));
      }
      return;
    }
    Promise.resolve()
      .then(() => fb(task.payload, task.taskOpts))
      .then(
        (res) => {
          clearTaskHooks(task);
          if (!task.settled) {
            task.settled = true;
            completed++;
            task.resolve(res);
          }
        },
        (err) => {
          clearTaskHooks(task);
          if (!task.settled) {
            task.settled = true;
            task.reject(err);
          }
        },
      );
  };

  const popNextTask = () => {
    if (!queue.length) return null;
    let bestIdx = 0;
    for (let i = 1; i < queue.length; i++) {
      const a = queue[i];
      const b = queue[bestIdx];
      if (a.priority > b.priority || (a.priority === b.priority && a.seq < b.seq)) {
        bestIdx = i;
      }
    }
    return queue.splice(bestIdx, 1)[0];
  };

  const spawnSlot = () => {
    const slotId = nextSlotId++;
    const handle = workerFactory
      ? workerFactory(slotId)
      : createBlobWorker(workerCode, { type: workerType, name: `${baseName}-${slotId}` });
    if (!handle) return null;
    const slot = {
      id: slotId,
      worker: handle.worker,
      terminate: handle.terminate,
      busy: false,
      task: null,
    };
    slot.worker.onmessage = (ev) => {
      const task = slot.task;
      if (!task || task.settled) return;
      if (ev.data?.id !== undefined && ev.data.id !== task.id) return;
      slot.busy = false;
      slot.task = null;
      clearTaskHooks(task);
      task.settled = true;
      if (ev.data?.ok) {
        completed++;
        task.resolve(unwrapResult ? ev.data.result : ev.data);
      } else {
        task.reject(new Error(ev.data?.error ?? 'Worker task failed'));
      }
      pump();
    };
    slot.worker.onerror = (err) => {
      const task = slot.task;
      removeSlot(slot);
      if (task && !task.settled) {
        const fb = task.fallback ?? poolFallback;
        if (fallbackOnError && fb) {
          warnOnce(`Gelatin worker pool error (${err?.message ?? 'unknown'}); falling back to main thread.`);
          runFallback(task);
        } else {
          clearTaskHooks(task);
          task.settled = true;
          task.reject(new Error(err?.message ?? 'Worker runtime error'));
        }
      }
      pump();
    };
    slots.push(slot);
    return slot;
  };

  const pump = () => {
    if (disposed) return;
    while (queue.length > 0) {
      let slot = slots.find((s) => !s.busy) ?? null;
      if (!slot && slots.length < maxWorkers) {
        slot = spawnSlot();
        if (!slot) {
          // Worker creation blocked (e.g. strict CSP): drain queued task onto fallback cleanly.
          const fallbackTask = popNextTask();
          if (fallbackTask && !fallbackTask.settled) runFallback(fallbackTask);
          continue;
        }
      }
      if (!slot) return;

      const task = popNextTask();
      if (!task || task.settled) continue;
      slot.busy = true;
      slot.task = task;
      task.slot = slot;
      try {
        const msg = task.payload && typeof task.payload === 'object'
          ? { ...task.payload, id: task.id }
          : { id: task.id, payload: task.payload };
        slot.worker.postMessage(msg, task.transferables);
      } catch (err) {
        slot.busy = false;
        slot.task = null;
        task.slot = null;
        const fb = task.fallback ?? poolFallback;
        if (fallbackOnError && fb) {
          runFallback(task);
        } else {
          clearTaskHooks(task);
          task.settled = true;
          task.reject(err);
        }
      }
    }
  };

  const cancelTask = (task, reasonError, isTimeout) => {
    if (task.settled) return;
    task.settled = true;
    clearTaskHooks(task);
    if (isTimeout) timedOut++;
    else cancelled++;
    const qIdx = queue.indexOf(task);
    if (qIdx >= 0) queue.splice(qIdx, 1);
    if (task.slot && task.slot.task === task) {
      // Terminate cancelled/hung in-flight worker so it frees CPU/memory immediately and never corrupts the next task.
      removeSlot(task.slot);
      task.slot = null;
      pump();
    }
    task.reject(reasonError);
  };

  const submit = (payload, taskOpts = {}) => {
    if (disposed) {
      return Promise.reject(makeAbortError('Worker pool has been disposed.'));
    }
    const signal = taskOpts.signal ?? null;
    if (signal?.aborted) {
      cancelled++;
      return Promise.reject(makeAbortError(signal.reason ? String(signal.reason) : 'The worker task was aborted.'));
    }

    const timeoutMs = taskOpts.timeoutMs !== undefined ? taskOpts.timeoutMs : defaultTimeoutMs;
    const priority = Number.isFinite(taskOpts.priority) ? Number(taskOpts.priority) : 0;
    const transferables = Array.isArray(taskOpts.transferables) ? taskOpts.transferables : [];
    const fallback = typeof taskOpts.fallback === 'function' ? taskOpts.fallback : null;

    return new Promise((resolve, reject) => {
      const seq = nextTaskId++;
      const task = {
        id: seq,
        seq,
        priority,
        payload,
        transferables,
        signal,
        timeoutMs,
        fallback,
        taskOpts,
        slot: null,
        timer: null,
        abortHandler: null,
        settled: false,
        resolve,
        reject,
      };

      if (signal) {
        task.abortHandler = () => cancelTask(task, makeAbortError(signal.reason ? String(signal.reason) : 'The worker task was aborted.'), false);
        signal.addEventListener('abort', task.abortHandler, { once: true });
      }
      if (Number.isFinite(timeoutMs) && timeoutMs > 0) {
        task.timer = setTimeout(() => cancelTask(task, makeTimeoutError(timeoutMs), true), timeoutMs);
      }

      if (!workerFactory && !isWorkerSupported()) {
        runFallback(task);
        return;
      }

      queue.push(task);
      pump();
    });
  };

  const dispose = () => {
    if (disposed) return;
    disposed = true;
    const err = makeAbortError('Worker pool has been disposed.');
    while (queue.length > 0) {
      const task = queue.pop();
      if (!task.settled) {
        task.settled = true;
        clearTaskHooks(task);
        cancelled++;
        task.reject(err);
      }
    }
    for (const slot of [...slots]) {
      const task = slot.task;
      removeSlot(slot);
      if (task && !task.settled) {
        task.settled = true;
        clearTaskHooks(task);
        cancelled++;
        task.reject(err);
      }
    }
  };

  const stats = () => {
    let busyWorkers = 0;
    for (let i = 0; i < slots.length; i++) if (slots[i].busy) busyWorkers++;
    return {
      maxWorkers,
      activeWorkers: slots.length,
      busyWorkers,
      idleWorkers: slots.length - busyWorkers,
      queued: queue.length,
      completed,
      cancelled,
      timedOut,
      disposed,
    };
  };

  return {
    submit,
    stats,
    dispose,
    terminate: dispose,
  };
}

/**
 * Execute a self-contained pure function `fn(payload)` inside a one-shot inline Blob Worker
 * using Transferable ArrayBuffers, falling back synchronously on the main thread when
 * Workers are unavailable (SSR / Node / strict CSP).
 *
 * @template T, R
 * @param {(payload: T) => R} fn
 * @param {T} payload
 * @param {Transferable[]} [transferables=[]]
 * @returns {Promise<R>}
 */
export async function runInBlobWorker(fn, payload, transferables = []) {
  if (!isWorkerSupported()) {
    return fn(payload);
  }
  const code = `const __fn = (${fn.toString()});
self.onmessage = async (ev) => {
  try {
    const res = await __fn(ev.data);
    const xfer = [];
    if (res && typeof res === 'object') {
      const seen = new Set();
      for (const v of Object.values(res)) {
        if (ArrayBuffer.isView(v) && v.buffer instanceof ArrayBuffer && !seen.has(v.buffer)) {
          seen.add(v.buffer);
          xfer.push(v.buffer);
        } else if (v instanceof ArrayBuffer && !seen.has(v)) {
          seen.add(v);
          xfer.push(v);
        }
      }
    }
    self.postMessage({ ok: true, result: res }, xfer);
  } catch (err) {
    self.postMessage({ ok: false, error: err && err.message ? err.message : String(err) });
  }
};`;

  const handle = createBlobWorker(code, { type: 'classic', name: 'gelatin-blob-task' });
  if (!handle) {
    return fn(payload);
  }

  return new Promise((resolve, reject) => {
    const { worker, terminate } = handle;
    worker.onmessage = (ev) => {
      terminate();
      if (ev.data?.ok) resolve(ev.data.result);
      else reject(new Error(ev.data?.error ?? 'Blob Worker execution failed'));
    };
    worker.onerror = (err) => {
      terminate();
      warnOnce(`Gelatin Blob Worker runtime error (${err?.message ?? 'unknown'}); falling back to main thread.`);
      Promise.resolve().then(() => fn(payload)).then(resolve, reject);
    };
    try {
      worker.postMessage(payload, transferables);
    } catch {
      // Structured-clone or transferable failure (e.g. non-cloneable payload): run locally.
      terminate();
      Promise.resolve().then(() => fn(payload)).then(resolve, reject);
    }
  });
}

/**
 * Persistent worker script template that runs a compiled `gelatin-meshlet` WebAssembly.Module
 * off-thread with zero re-fetching, cached WASM instance reuse, and Transferable ArrayBuffer I/O.
 */
export const MESHLET_WASM_WORKER_CODE = `
let cachedInstance = null;
let cachedModule = null;
self.onmessage = async (ev) => {
  const { id, module, positions, normals, uvs, indices, maxVerts, maxTris, coneWeight, attrWeight } = ev.data;
  try {
    if (!cachedInstance || (module && module !== cachedModule)) {
      cachedModule = module;
      cachedInstance = await WebAssembly.instantiate(module, {});
    }
    const api = cachedInstance.exports;
    const vCount = (positions.length / 3) | 0;
    const iCount = indices.length;
    const pPtr = api.reserve_positions(positions.length);
    new Float32Array(api.memory.buffer, pPtr, positions.length).set(positions);
    if (normals && normals.length >= positions.length) {
      const nPtr = api.reserve_normals(normals.length);
      new Float32Array(api.memory.buffer, nPtr, normals.length).set(normals);
    } else {
      api.reserve_normals(0);
    }
    if (uvs && uvs.length >= vCount * 2) {
      const uPtr = api.reserve_uvs(uvs.length);
      new Float32Array(api.memory.buffer, uPtr, uvs.length).set(uvs);
    } else {
      api.reserve_uvs(0);
    }
    const iPtr = api.reserve_indices(iCount);
    new Uint32Array(api.memory.buffer, iPtr, iCount).set(indices);

    const clusterCount = api.build_meshlet_dag(vCount, iCount, maxVerts, maxTris, coneWeight, attrWeight);
    if (!clusterCount) throw new Error('WASM build_meshlet_dag returned 0 clusters');

    const mem = api.memory.buffer;
    const header = new Float32Array(mem, api.get_header_ptr(), 16).slice();
    const qVertCount = header[7] | 0;
    const mVertCount = header[8] | 0;
    const mTriCount = header[9] | 0;
    const bvhNodeCount = header[6] | 0;

    const quantVerts = new Uint32Array(mem, api.get_quant_verts_ptr(), qVertCount * 4).slice();
    const meshletVerts = new Uint32Array(mem, api.get_meshlet_verts_ptr(), mVertCount).slice();
    const meshletTris = new Uint32Array(mem, api.get_meshlet_tris_ptr(), mTriCount).slice();
    const descriptors = new Uint32Array(mem, api.get_descriptors_ptr(), clusterCount * 20).slice();
    const bvhNodes = new Uint32Array(mem, api.get_bvh_nodes_ptr(), bvhNodeCount * 8).slice();

    self.postMessage(
      { id, ok: true, header, quantVerts, meshletVerts, meshletTris, descriptors, bvhNodes },
      [header.buffer, quantVerts.buffer, meshletVerts.buffer, meshletTris.buffer, descriptors.buffer, bvhNodes.buffer],
    );
  } catch (err) {
    self.postMessage({ id, ok: false, error: err && err.message ? err.message : String(err) });
  }
};`;

const SHARED_POOLS = /* @__PURE__ */ new Set();
let sharedMeshletPool = null;

/** Register a lazy shared pool so `disposeSharedWorkerPools()` terminates all persistent workers cleanly. */
export function registerSharedWorkerPool(pool) {
  if (pool) SHARED_POOLS.add(pool);
  return pool;
}

/** Lazy shared persistent worker pool for off-thread `gelatin-meshlet` WASM DAG compilation. */
export function getSharedMeshletWorkerPool(opts = {}) {
  if (!sharedMeshletPool || sharedMeshletPool.stats().disposed) {
    sharedMeshletPool = registerSharedWorkerPool(
      createWorkerPool(MESHLET_WASM_WORKER_CODE, {
        type: 'classic',
        name: 'gelatin-meshlet-pool',
        defaultTimeoutMs: 60_000,
        ...opts,
      }),
    );
  }
  return sharedMeshletPool;
}

/** Terminate all shared Gelatin persistent worker pools (e.g. during app shutdown or test teardown). */
export function disposeSharedWorkerPools() {
  for (const pool of [...SHARED_POOLS]) {
    try {
      pool.dispose();
    } catch {
      // Pool may already be disposed.
    }
    SHARED_POOLS.delete(pool);
  }
  sharedMeshletPool = null;
}
