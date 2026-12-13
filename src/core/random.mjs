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
    pick: (list) => list[Math.floor(next() * list.length)],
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

export function stablePickId(semanticId) {
  return (hashString(String(semanticId ?? '')) & 0x00ffffff) || 1;
}

export function resolveUniquePickId(semanticId, usedSet = null, explicitPickId = null) {
  let pid = explicitPickId != null ? ((explicitPickId >>> 0) || 1) : stablePickId(semanticId);
  if (usedSet) {
    if (explicitPickId == null && usedSet.has(pid)) {
      let probe = pid;
      do {
        probe = (probe & 0x00ffffff) + 1;
        if (probe > 0x00ffffff) probe = 1;
      } while (usedSet.has(probe));
      pid = probe;
    }
    usedSet.add(pid);
  }
  return pid;
}

export function canonicalJsonHash(obj) {
  const canonical = stableStringify(obj, true);
  let h1 = 0xdeadbeef ^ canonical.length;
  let h2 = 0x41c6ce57 ^ canonical.length;
  for (let i = 0; i < canonical.length; i++) {
    const ch = canonical.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return 'g4h:' + (h2 >>> 0).toString(16).padStart(8, '0') + (h1 >>> 0).toString(16).padStart(8, '0');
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
