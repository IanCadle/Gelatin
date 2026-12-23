// Lazy OPFS / IndexedDB / memory CLOD cache & CRC-32 binary serializer (`0 KB` in eager `@gelatin/engine/meshlet`).

import { MESHLET_DESC_WORDS, MESHLET_BVH_WORDS } from '../wasm/meshlet-js.mjs';

export const CLOD_CACHE_SCHEMA_VERSION = 2;
export const CLOD_CACHE_STORAGE_NAME = 'gelatin-clod-v2';

const MEMORY_CACHE = new Map();
const MAX_MEM_CACHE = 16;
const CLOD_BLOB_MAGIC = 0x4734434c; // 'G4CL'
const CLOD_BLOB_HEADER_BYTES = 16;  // magic(4) + version(4) + metaLen(4) + crc32(4)
const CLOD_MAX_META_BYTES = 65536;
const CLOD_MAX_ARRAY_WORDS = 64_000_000;

let _clodCrcTable = null;
function clodCrc32WithZeroedSlot(bytes, zeroStart, zeroEnd) {
  if (!_clodCrcTable) {
    _clodCrcTable = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
      let c = i;
      for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      _clodCrcTable[i] = c >>> 0;
    }
  }
  const t = _clodCrcTable;
  let c = 0xffffffff;
  for (let i = 0; i < bytes.byteLength; i++) {
    const b = (i >= zeroStart && i < zeroEnd) ? 0 : bytes[i];
    c = t[(c ^ b) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function serializeClodCacheBlob(dag) {
  const lsArr = dag.lodSpheres?.length === (dag.clusterCount | 0) * 4
    ? (dag.lodSpheres instanceof Float32Array ? dag.lodSpheres : new Float32Array(dag.lodSpheres))
    : null;
  const arrays = [dag.quantVerts, dag.meshletVerts, dag.meshletTris, dag.descriptors, dag.bvhNodes, ...(lsArr ? [lsArr] : [])];
  const meta = JSON.stringify({
    v: CLOD_CACHE_SCHEMA_VERSION,
    buildBackend: dag.buildBackend ?? (dag.backend === 'wasm' ? 'wasm' : 'js'),
    boundsMin: dag.boundsMin,
    boundsExtent: dag.boundsExtent,
    clusterCount: dag.clusterCount,
    groupCount: dag.groupCount,
    bvhNodeCount: dag.bvhNodeCount,
    vertexCount: dag.vertexCount,
    lodLevels: dag.lodLevels,
    leafCount: dag.leafCount,
    coneCullRatio: dag.coneCullRatio,
    qLen: dag.quantVerts.length,
    mvLen: dag.meshletVerts.length,
    mtLen: dag.meshletTris.length,
    dLen: dag.descriptors.length,
    bLen: dag.bvhNodes.length,
    ...(lsArr ? { lsLen: lsArr.length } : null),
  });
  const metaBytes = new TextEncoder().encode(meta);
  const metaPad = (metaBytes.byteLength + 3) & ~3;
  const out = new Uint8Array(CLOD_BLOB_HEADER_BYTES + metaPad + arrays.reduce((s, a) => s + a.byteLength, 0));
  const dv = new DataView(out.buffer);
  dv.setUint32(0, CLOD_BLOB_MAGIC, true);
  dv.setUint32(4, CLOD_CACHE_SCHEMA_VERSION, true);
  dv.setUint32(8, metaBytes.byteLength, true);
  dv.setUint32(12, 0, true);
  out.set(metaBytes, CLOD_BLOB_HEADER_BYTES);
  let off = CLOD_BLOB_HEADER_BYTES + metaPad;
  for (const arr of arrays) {
    out.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), off);
    off += arr.byteLength;
  }
  dv.setUint32(12, clodCrc32WithZeroedSlot(out, 12, 16), true);
  return out;
}

export function deserializeClodCacheBlob(bytes) {
  try {
    if (!bytes || bytes.byteLength < CLOD_BLOB_HEADER_BYTES) return null;
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    if (dv.getUint32(0, true) !== CLOD_BLOB_MAGIC) return null;
    if (dv.getUint32(4, true) !== CLOD_CACHE_SCHEMA_VERSION) return null;
    const metaLen = dv.getUint32(8, true);
    const storedCrc = dv.getUint32(12, true);
    if (metaLen === 0 || metaLen > CLOD_MAX_META_BYTES) return null;
    const metaPad = (metaLen + 3) & ~3;
    if (CLOD_BLOB_HEADER_BYTES + metaPad > u8.byteLength) return null;

    if (clodCrc32WithZeroedSlot(u8, 12, 16) !== storedCrc) return null;

    const meta = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(u8.subarray(CLOD_BLOB_HEADER_BYTES, CLOD_BLOB_HEADER_BYTES + metaLen)));
    if (!meta || typeof meta !== 'object' || meta.v !== CLOD_CACHE_SCHEMA_VERSION) return null;

    const isSafeLen = (n) => Number.isInteger(n) && n >= 0 && n <= CLOD_MAX_ARRAY_WORDS;
    const { qLen, mvLen, mtLen, dLen, bLen, clusterCount, vertexCount, bvhNodeCount, groupCount, lodLevels } = meta;
    const lsLen = meta.lsLen ?? 0;
    if (![qLen, mvLen, mtLen, dLen, bLen, lsLen, clusterCount, vertexCount, bvhNodeCount, groupCount, lodLevels].every(isSafeLen)) {
      return null;
    }
    if (!Array.isArray(meta.boundsMin) || meta.boundsMin.length !== 3 || !meta.boundsMin.every(Number.isFinite)) return null;
    if (!Number.isFinite(meta.boundsExtent) || meta.boundsExtent <= 0) return null;
    if (dLen !== clusterCount * MESHLET_DESC_WORDS || bLen !== bvhNodeCount * MESHLET_BVH_WORDS || qLen !== vertexCount * 4) {
      return null;
    }
    if (lsLen !== 0 && lsLen !== clusterCount * 4) return null;

    const payloadBytes = (qLen + mvLen + mtLen + dLen + bLen + lsLen) * 4;
    if (CLOD_BLOB_HEADER_BYTES + metaPad + payloadBytes !== u8.byteLength) return null;

    let off = CLOD_BLOB_HEADER_BYTES + metaPad;
    const take = (len) => {
      const byteLen = len * 4;
      const slice = u8.slice(off, off + byteLen);
      off += byteLen;
      return new Uint32Array(slice.buffer);
    };
    const quantVerts = take(qLen);
    const meshletVerts = take(mvLen);
    const meshletTris = take(mtLen);
    const descriptors = take(dLen);
    const bvhNodes = take(bLen);
    const lodSpheres = lsLen > 0 ? new Float32Array(take(lsLen).buffer) : null;
    return {
      backend: 'cache',
      buildBackend: meta.buildBackend ?? 'js',
      boundsMin: meta.boundsMin,
      boundsExtent: meta.boundsExtent,
      clusterCount,
      groupCount,
      bvhNodeCount,
      vertexCount,
      lodLevels,
      leafCount: meta.leafCount,
      coneCullRatio: meta.coneCullRatio,
      quantVerts,
      meshletVerts,
      meshletTris,
      descriptors,
      descriptorsF32: new Float32Array(descriptors.buffer, descriptors.byteOffset, descriptors.length),
      lodSpheres,
      bvhNodes,
    };
  } catch {
    return null;
  }
}

/**
 * SSR-safe feature-detected OPFS / IndexedDB / memory cache adapter for compiled CLOD DAGs.
 */
export async function openMeshletCacheImpl(opts = {}) {
  if (opts.storage) return opts.storage;
  if (typeof navigator !== 'undefined' && typeof navigator.storage?.getDirectory === 'function') {
    try {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle(opts.dirName ?? CLOD_CACHE_STORAGE_NAME, { create: true });
      return {
        kind: 'opfs',
        async get(key) {
          try {
            const fh = await dir.getFileHandle(`${key}.g4cl`);
            const file = await fh.getFile();
            return new Uint8Array(await file.arrayBuffer());
          } catch {
            return null;
          }
        },
        async set(key, bytes) {
          const fh = await dir.getFileHandle(`${key}.g4cl`, { create: true });
          const ws = await fh.createWritable();
          await ws.write(bytes);
          await ws.close();
        },
        async delete(key) {
          try { await dir.removeEntry(`${key}.g4cl`); } catch { /* absent */ }
        },
      };
    } catch { /* fall through */ }
  }
  if (typeof globalThis.indexedDB !== 'undefined') {
    try {
      const dbName = opts.dbName ?? CLOD_CACHE_STORAGE_NAME;
      const db = await new Promise((resolve, reject) => {
        const req = globalThis.indexedDB.open(dbName, 1);
        req.onupgradeneeded = () => {
          if (!req.result.objectStoreNames.contains('dags')) req.result.createObjectStore('dags');
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
      return {
        kind: 'indexeddb',
        get(key) {
          return new Promise((resolve) => {
            const tx = db.transaction('dags', 'readonly');
            const req = tx.objectStore('dags').get(key);
            req.onsuccess = () => resolve(req.result ? new Uint8Array(req.result) : null);
            req.onerror = () => resolve(null);
          });
        },
        set(key, bytes) {
          return new Promise((resolve) => {
            const tx = db.transaction('dags', 'readwrite');
            tx.objectStore('dags').put(bytes, key);
            tx.oncomplete = () => resolve();
            tx.onerror = () => resolve();
          });
        },
        delete(key) {
          return new Promise((resolve) => {
            const tx = db.transaction('dags', 'readwrite');
            tx.objectStore('dags').delete(key);
            tx.oncomplete = () => resolve();
            tx.onerror = () => resolve();
          });
        },
      };
    } catch { /* fall through */ }
  }
  return {
    kind: 'memory',
    async get(key) {
      const hit = MEMORY_CACHE.get(key);
      if (!hit) return null;
      MEMORY_CACHE.delete(key);
      MEMORY_CACHE.set(key, hit);
      return hit;
    },
    async set(key, bytes) {
      if (MEMORY_CACHE.has(key)) MEMORY_CACHE.delete(key);
      MEMORY_CACHE.set(key, bytes);
      while (MEMORY_CACHE.size > MAX_MEM_CACHE) {
        const oldest = MEMORY_CACHE.keys().next().value;
        MEMORY_CACHE.delete(oldest);
      }
    },
    async delete(key) { MEMORY_CACHE.delete(key); },
  };
}
