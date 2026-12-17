// Seeded randomness, hashes and stable pick ids.

/** Any seed as a non-zero unsigned 32-bit integer: whole numbers wrap, fractions and text are hashed, 0 gets a fixed constant. */
export const seedToU32 = (seed) => ((Number.isInteger(seed) ? seed : hashString(String(seed))) >>> 0) || 0x9e3779b9;

/** Deterministic random numbers (Mulberry32). The same seed always gives the same stream, on every module and in the WASM kernels. */
export function createPRNG(seed = 42) {
  let state = seedToU32(seed);
  const next = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    /** Position in the stream. Save it and assign it back to replay from that point. */
    get state() { return state; },
    set state(v) { state = v >>> 0; },
    next,
    range: (min, max) => min + (max - min) * next(),
    int: (min, max) => Math.floor(min + (max - min + 1) * next()),
    signed: () => next() * 2 - 1,
    pick: (list, where = 'PRNG.pick') => {
      if (!list || typeof list.length !== 'number') {
        throw new Error(`[Gelatin] ${where}: expected a non-empty array-like list, got ${list === null ? 'null' : typeof list}.`);
      }
      if (list.length === 0) {
        throw new Error(`[Gelatin] ${where}: cannot pick from an empty list.`);
      }
      return list[Math.floor(next() * list.length)];
    },
    fork: (salt) => createPRNG(hashString(String(salt), state)),
  };
}

export function hashString(str, seed = 2166136261) {
  const s = String(str ?? '');
  let h = seed >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

// Chris Wellons' lowbias32 integer finalizer (hash-prospector).
const lowbias32 = (x) => {
  x = Math.imul((x ^ (x >>> 16)) >>> 0, 0x7feb352d) >>> 0;
  x = Math.imul((x ^ (x >>> 15)) >>> 0, 0x846ca68b) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
};

const mixU32 = (h, v) => {
  h = Math.imul((h ^ (v & 0xff)) >>> 0, 16777619) >>> 0;
  h = Math.imul((h ^ ((v >>> 8) & 0xff)) >>> 0, 16777619) >>> 0;
  h = Math.imul((h ^ ((v >>> 16) & 0xff)) >>> 0, 16777619) >>> 0;
  return Math.imul((h ^ ((v >>> 24) & 0xff)) >>> 0, 16777619) >>> 0;
};

/** Counter-based stream version for `sampleKeyed` / `sampleKeyedPrehashed` key-space reproducibility. */
export const SAMPLE_KEYED_STREAM = 2;
const TAG_NEG_INT = 0x1f - SAMPLE_KEYED_STREAM; // 0x1d: distinct domain tag so negative i32 keys never collide with u32 (0x1e) or strings (0x1f)

/** Pre-hash a string or numeric key to an unsigned 32-bit integer once outside hot `sampleKeyedPrehashed()` / `sampleKeyed()` loops. */
export function hashKeyId(id) {
  if (typeof id === 'number') {
    if (!Number.isFinite(id)) throw new TypeError('[Gelatin] hashKeyId: numeric key must be finite.');
    return lowbias32(id < 0 ? ((id >>> 0) ^ 0x9e3779b9) >>> 0 : (id >>> 0));
  }
  return hashString(String(id ?? ''));
}

/**
 * Fast zero-allocation `sampleKeyed` variant for pre-hashed unsigned 32-bit `featureHash` and `idHash`
 * (e.g. from `hashKeyId()`). Produces the exact same stream as `sampleKeyed(seed, featureHash >>> 0, idHash >>> 0, component)`.
 */
export function sampleKeyedPrehashed(seed, featureHash, idHash, component = 0) {
  if (typeof component !== 'number' || !Number.isFinite(component)) throw new TypeError('[Gelatin] sampleKeyedPrehashed: component must be a finite number.');
  let h = Math.imul((2166136261 ^ seedToU32(seed)) >>> 0, 16777619) >>> 0;
  h = Math.imul((mixU32(h, featureHash >>> 0) ^ 0x1e) >>> 0, 16777619) >>> 0;
  h = Math.imul((mixU32(h, idHash >>> 0) ^ 0x1e) >>> 0, 16777619) >>> 0;
  return lowbias32(mixU32(h, component | 0)) / 4294967296;
}

const mixKey = (h, v) => {
  if (typeof v === 'number') {
    if ((v >>> 0) === v) return Math.imul((mixU32(h, v >>> 0) ^ 0x1e) >>> 0, 16777619) >>> 0;
    if ((v | 0) === v) return Math.imul((mixU32(h, v >>> 0) ^ TAG_NEG_INT) >>> 0, 16777619) >>> 0;
  }
  return Math.imul((hashString(String(v ?? ''), h) ^ 0x1f) >>> 0, 16777619) >>> 0;
};

/**
 * Order-independent, counter-based deterministic sample in `[0, 1)` using FNV-1a mixing + Wellons `lowbias32`.
 * Non-negative u32 (`0..0xffffffff`, including `hashKeyId()` outputs) and negative i32 keys take a zero-allocation
 * integer fast path with distinct domain tags (`0x1e` u32, `0x1d` negative i32, `0x1f` string/other).
 */
export function sampleKeyed(seed, feature, id, component = 0) {
  if (typeof feature === 'number' && typeof id === 'number' && (feature >>> 0) === feature && (id >>> 0) === id) {
    return sampleKeyedPrehashed(seed, feature, id, component);
  }
  if (typeof component !== 'number' || !Number.isFinite(component)) throw new TypeError('[Gelatin] sampleKeyed: component must be a finite number.');
  let h = Math.imul((2166136261 ^ seedToU32(seed)) >>> 0, 16777619) >>> 0;
  h = mixKey(h, feature);
  h = mixKey(h, id);
  return lowbias32(mixU32(h, component | 0)) / 4294967296;
}

export function stablePickId(semanticId) {
  return (hashString(String(semanticId ?? '')) & 0x00ffffff) || 1;
}

const MAX_PICK_IDS = 0x00ffffff;

export function resolveUniquePickId(semanticId, usedSet = null, explicitPickId = null) {
  let pid = explicitPickId != null ? ((explicitPickId >>> 0) || 1) : stablePickId(semanticId);
  if (usedSet) {
    if (explicitPickId == null && usedSet.has(pid)) {
      if (usedSet.size >= MAX_PICK_IDS) {
        throw new Error(`[Gelatin] resolveUniquePickId: exhausted all ${MAX_PICK_IDS} unique 24-bit pick IDs.`);
      }
      let probe = pid;
      do {
        probe = (probe & MAX_PICK_IDS) + 1;
        if (probe > MAX_PICK_IDS) probe = 1;
        if (probe === pid) {
          throw new Error(`[Gelatin] resolveUniquePickId: exhausted all ${MAX_PICK_IDS} unique 24-bit pick IDs.`);
        }
      } while (usedSet.has(probe));
      pid = probe;
    }
    usedSet.add(pid);
  }
  return pid;
}

function cyrb53Hex(prefix, len, at) {
  let h1 = 0xdeadbeef ^ len, h2 = 0x41c6ce57 ^ len;
  for (let i = 0; i < len; i++) {
    const v = at(i);
    h1 = Math.imul(h1 ^ v, 2654435761);
    h2 = Math.imul(h2 ^ v, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return prefix + (h2 >>> 0).toString(16).padStart(8, '0') + (h1 >>> 0).toString(16).padStart(8, '0');
}

export function canonicalJsonHash(obj) {
  const s = stableStringify(obj, true);
  return cyrb53Hex('g4h:', s.length, (i) => s.charCodeAt(i));
}

/** Deterministic 64-bit content hash (`g4b:<16-hex>`) of raw binary bytes using cyrb53 with MurmurHash3 fmix32 constants. */
export function canonicalBinaryHash(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : bytes instanceof ArrayBuffer ? new Uint8Array(bytes) : ArrayBuffer.isView(bytes) ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength) : null;
  if (!u8) throw new TypeError('[Gelatin] canonicalBinaryHash: expected Uint8Array, ArrayBuffer, or ArrayBufferView.');
  return cyrb53Hex('g4b:', u8.length, (i) => u8[i]);
}

let hexLut = null;
function bytesToHex(bytes) {
  if (typeof bytes.toHex === 'function') return bytes.toHex();
  if (typeof Buffer === 'function') return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('hex');
  if (!hexLut) {
    hexLut = new Array(256);
    for (let i = 0; i < 256; i++) hexLut[i] = i.toString(16).padStart(2, '0');
  }
  const n = bytes.length;
  let out = '';
  for (let i = 0; i < n; i++) out += hexLut[bytes[i]];
  return out;
}

export function stableStringify(val, tagSpecial = false) {
  if (val === undefined) return 'undefined';
  if (typeof val === 'number') {
    if (tagSpecial && !Number.isFinite(val)) return Number.isNaN(val) ? '"$NaN"' : (val > 0 ? '"$Inf"' : '"$-Inf"');
    return JSON.stringify(val);
  }
  if (val === null || typeof val !== 'object') return JSON.stringify(val);
  if (val instanceof Date) return JSON.stringify(tagSpecial ? `$Date:${val.toISOString()}` : val.toISOString());
  if (val instanceof Map) {
    const entries = Array.from(val.entries()).map(([k, v]) => `[${stableStringify(k, tagSpecial)},${v === undefined ? 'null' : stableStringify(v, tagSpecial)}]`);
    return `{"$map":[${entries.join(',')}]}`;
  }
  if (val instanceof Set) {
    const items = Array.from(val.values()).map((v) => (v === undefined ? 'null' : stableStringify(v, tagSpecial)));
    return `{"$set":[${items.join(',')}]}`;
  }
  if (ArrayBuffer.isView(val)) {
    const bytes = new Uint8Array(val.buffer, val.byteOffset, val.byteLength);
    return `{"$ta":${JSON.stringify(val.constructor?.name ?? 'TypedArray')},"b":"${bytesToHex(bytes)}"}`;
  }
  if (val instanceof ArrayBuffer) {
    return `{"$ab":"${bytesToHex(new Uint8Array(val))}"}`;
  }
  if (Array.isArray(val)) return '[' + val.map((v) => (v === undefined ? 'null' : stableStringify(v, tagSpecial))).join(',') + ']';
  const keys = Object.keys(val).sort();
  const parts = [];
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (val[k] === undefined) continue;
    parts.push(JSON.stringify(k) + ':' + stableStringify(val[k], tagSpecial));
  }
  return '{' + parts.join(',') + '}';
}
