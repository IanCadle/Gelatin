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
 * The payload as a main-thread fallback may read it: the original, unless data of it went to a worker. Such data would
 * read as empty here, so the fallback then gets a copy that holds something in its place that throws when it is read.
 * A buffer tells by itself whether it is gone, any other transferable is once a worker took the message (`crashed`).
 */
function fallbackPayload(payload, transferables, reason, crashed = false) {
  const isLost = (v) => {
    const data = ArrayBuffer.isView(v) ? v.buffer : v;
    if (!(data instanceof ArrayBuffer)) return crashed && transferables.includes(data);
    try {
      return !new Uint8Array(data);
    } catch {
      // Only a detached buffer refuses a view: its data was transferred
      return true;
    }
  };
  // Only the transferables and the fields of the payload are looked at, so this costs nothing when all is there.
  const fields = typeof payload !== 'object' || ArrayBuffer.isView(payload) ? [] : Object.values(payload ?? {});
  if (!isLost(payload) && !transferables.some(isLost) && !fields.some(isLost)) return payload;

  const copies = new Map();
  const safe = (v, key) => {
    if (v === null || typeof v !== 'object') return v;
    if (isLost(v)) {
      const get = () => {
        throw new TypeError(`${reason}; the fallback cannot read "${String(key)}", because its data was transferred to the worker. Keep a copy for the fallback, or do not transfer it.`);
      };
      return new Proxy({}, new Proxy({}, { get })); // whatever is done with it asks its handler first
    }
    if (!copies.has(v)) {
      copies.set(v, Array.isArray(v) ? [] : v instanceof Map ? new Map() : v instanceof Set ? new Set()
        : Object.prototype.toString.call(v) === '[object Object]' ? Object.setPrototypeOf({ ...v }, Object.getPrototypeOf(v)) : v);
    }
    return copies.get(v);
  };
  const result = safe(payload, 'payload');
  for (const [v, copy] of copies) { // it grows on the way, so this reaches every level
    if (copy === v) continue;
    if (v instanceof Map) for (const [key, x] of v) copy.set(key, safe(x, key));
    else if (v instanceof Set) for (const x of v) copy.add(safe(x, 'a Set'));
    else for (const [key, x] of Array.isArray(v) ? v.entries() : Object.entries(v)) copy[key] = safe(x, key);
  }
  return result;
}

/**
 * Create a bounded, priority-queued, cancellable (`AbortSignal` + per-task timeout) persistent
 * Transferable `ArrayBuffer` worker pool. Zero `SharedArrayBuffer` / COOP-COEP headers required;
 * falls back cleanly to `opts.fallback` when Workers are unavailable (SSR / Node / strict CSP).
 * When a worker crashes after `transferables` were handed over, their data is lost: the fallback still runs, but
 * reading that data in its payload throws, so the task rejects instead of returning a wrong result.
 *
 * @param {string} workerCode
 * @param {{
 *   maxWorkers?: number,
 *   size?: number,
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
  const maxWorkers = Math.max(1, Math.min(Math.floor(opts.maxWorkers ?? opts.size ?? defaultWorkerPoolSize(4)), 16));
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

  // `reason`: why no worker did the task. Set when the payload may have been transferred, now or in an earlier try
  const runFallback = (task, reason = '', crashed = false) => {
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
      .then(() => fb(reason ? fallbackPayload(task.payload, task.transferables, reason, crashed) : task.payload, task.taskOpts))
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
        const reason = err?.message || 'Worker runtime error';
        if (fallbackOnError && (task.fallback ?? poolFallback)) {
          warnOnce(`Gelatin worker pool error (${err?.message ?? 'unknown'}); falling back to main thread.`);
          runFallback(task, reason, true);
        } else {
          clearTaskHooks(task);
          task.settled = true;
          task.reject(new Error(reason));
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
          if (fallbackTask && !fallbackTask.settled) runFallback(fallbackTask, 'Web Workers unavailable');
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
          runFallback(task, err?.message || 'Worker postMessage failed');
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
    size: maxWorkers,
  };
}

/**
 * Execute a self-contained pure function `fn(payload)` inside a one-shot inline Blob Worker
 * using Transferable ArrayBuffers, falling back synchronously on the main thread when
 * Workers are unavailable (SSR / Node / strict CSP). When the worker crashes after `transferables`
 * were handed over, their data no longer exists on the main thread: `fn` then rejects as soon as it reads some.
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
  const sent = Array.isArray(transferables) ? transferables : [];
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
    return fn(fallbackPayload(payload, sent, 'Web Workers unavailable'));
  }

  return new Promise((resolve, reject) => {
    const { worker, terminate } = handle;
    const runInline = (reason, crashed) => {
      terminate();
      Promise.resolve().then(() => fn(fallbackPayload(payload, sent, reason, crashed))).then(resolve, reject);
    };
    worker.onmessage = (ev) => {
      terminate();
      if (ev.data?.ok) resolve(ev.data.result);
      else reject(new Error(ev.data?.error ?? 'Blob Worker execution failed'));
    };
    worker.onerror = (err) => {
      const reason = `Gelatin Blob Worker runtime error (${err?.message || 'unknown'})`;
      warnOnce(`${reason}; falling back to main thread.`);
      runInline(reason, true);
    };
    try {
      worker.postMessage(payload, transferables);
    } catch (err) {
      // Structured-clone or transferable failure (e.g. non-cloneable payload): run locally.
      runInline(err?.message || 'Worker postMessage failed', false);
    }
  });
}

/**
 * Persistent worker script template that runs a compiled `gelatin-meshlet` WebAssembly.Module
 * off-thread with zero re-fetching, cached WASM instance reuse, and Transferable ArrayBuffer I/O.
 */
export const MESHLET_WASM_WORKER_CODE = `let ci=null,cm=null;self.onmessage=async(ev)=>{const{id,module,positions,normals,uvs,indices,lockedVerts,maxVerts,maxTris,coneWeight,attrWeight,targetReduction}=ev.data;try{if(!ci||(module&&module!==cm)){cm=module;ci=await WebAssembly.instantiate(module,{});}const a=ci.exports,vc=(positions.length/3)|0,ic=indices.length,st=(p,d,T)=>{if(!p)throw new RangeError('WASM reserve failed');new T(a.memory.buffer,p,d.length).set(d);};st(a.reserve_positions(positions.length),positions,Float32Array);if(normals&&normals.length>=positions.length)st(a.reserve_normals(normals.length),normals,Float32Array);else a.reserve_normals(0);if(uvs&&uvs.length>=vc*2)st(a.reserve_uvs(uvs.length),uvs,Float32Array);else a.reserve_uvs(0);st(a.reserve_indices(ic),indices,Uint32Array);if(typeof a.reserve_locked_verts==='function'){if(lockedVerts&&lockedVerts.length>=vc)st(a.reserve_locked_verts(vc),lockedVerts.subarray(0,vc),Uint8Array);else a.reserve_locked_verts(0);}a.set_target_reduction?.(targetReduction??0.5);const cc=a.build_meshlet_dag(vc,ic,maxVerts,maxTris,coneWeight,attrWeight);if(!cc)throw new Error('WASM build_meshlet_dag returned 0 clusters');const m=a.memory.buffer,header=new Float32Array(m,a.get_header_ptr(),16).slice(),quantVerts=new Uint32Array(m,a.get_quant_verts_ptr(),(header[7]|0)*4).slice(),meshletVerts=new Uint32Array(m,a.get_meshlet_verts_ptr(),header[8]|0).slice(),meshletTris=new Uint32Array(m,a.get_meshlet_tris_ptr(),header[9]|0).slice(),descriptors=new Uint32Array(m,a.get_descriptors_ptr(),cc*20).slice(),bvhNodes=new Uint32Array(m,a.get_bvh_nodes_ptr(),(header[6]|0)*8).slice(),lsLen=(typeof a.get_lod_spheres_ptr==='function'&&typeof a.get_lod_spheres_len==='function')?(a.get_lod_spheres_len()>>>0):0,lodSpheres=lsLen===cc*4?new Float32Array(m,a.get_lod_spheres_ptr(),lsLen).slice():null,xf=[header.buffer,quantVerts.buffer,meshletVerts.buffer,meshletTris.buffer,descriptors.buffer,bvhNodes.buffer];if(lodSpheres)xf.push(lodSpheres.buffer);self.postMessage({id,ok:true,header,quantVerts,meshletVerts,meshletTris,descriptors,bvhNodes,lodSpheres},xf);}catch(e){self.postMessage({id,ok:false,error:e&&e.message?e.message:String(e)});}};`;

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
