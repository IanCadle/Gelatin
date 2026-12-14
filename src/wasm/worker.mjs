// @gelatin/engine/wasm/worker — SSR-safe inline Blob Web Worker helper.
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
 * Worker script template that runs a compiled `gelatin-meshlet` WebAssembly.Module off-thread
 * with zero re-fetching and Transferable ArrayBuffer I/O.
 */
export const MESHLET_WASM_WORKER_CODE = `
let cachedInstance = null;
self.onmessage = async (ev) => {
  const { module, positions, normals, uvs, indices, maxVerts, maxTris, coneWeight, attrWeight } = ev.data;
  try {
    if (!cachedInstance) {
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
      { ok: true, header, quantVerts, meshletVerts, meshletTris, descriptors, bvhNodes },
      [header.buffer, quantVerts.buffer, meshletVerts.buffer, meshletTris.buffer, descriptors.buffer, bvhNodes.buffer],
    );
  } catch (err) {
    self.postMessage({ ok: false, error: err && err.message ? err.message : String(err) });
  }
};`;
