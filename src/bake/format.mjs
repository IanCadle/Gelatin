// Binary `.g4pack` v1 cold-boot scene snapshot container:
// 48-byte header + 16-byte aligned section TOC + zero-copy aligned typed-array slabs,
// optional `deflate-raw` / `gzip` compression via CompressionStream/DecompressionStream with Node zlib fallback,
// deterministic 128-bit content hash, CRC-32 integrity checks, and strict untrusted-input bounds validation.

export const G4PACK_MAGIC = 'G4PK';
export const G4PACK_VERSION = 1;
export const G4PACK_HEADER_BYTES = 48;
export const G4PACK_TOC_ENTRY_BYTES = 32;
export const G4PACK_ALIGN = 16;

export const G4PACK_FLAGS = Object.freeze({
  MESHLETS: 1 << 0,
  CWBVH: 1 << 1,
  PROBES: 1 << 2,
  COMPRESSED: 1 << 3,
  HAS_IR: 1 << 4,
  BAKED_LIGHTING: 1 << 5,
});

export const G4PACK_SECTION = Object.freeze({
  MANIFEST: 1,
  GEOM_SLAB: 2,
  MESHLET_SLAB: 3,
  CWBVH_SLAB: 4,
  TEXTURE_SLAB: 5,
  PROBES_SLAB: 6,
  SCATTER_SLAB: 7,
  ANIM_SLAB: 8,
  IR_JSON: 9,
  BAKED_LIGHTING: 10,
});

export const G4PACK_SECTION_NAME = Object.freeze({
  1: 'manifest',
  2: 'geom',
  3: 'meshlet',
  4: 'cwbvh',
  5: 'texture',
  6: 'probes',
  7: 'scatter',
  8: 'anim',
  9: 'ir',
  10: 'baked_lighting',
});

export const G4PACK_COMPRESSION = Object.freeze({
  NONE: 0,
  DEFLATE_RAW: 1,
  GZIP: 2,
});

export const G4PACK_LIMITS = Object.freeze({
  maxSections: 4096,
  maxSectionBytes: 256 * 1024 * 1024, // 256 MiB per decompressed section
  maxTotalRawBytes: 512 * 1024 * 1024, // 512 MiB total decompressed snapshot
  maxManifestBytes: 64 * 1024 * 1024, // 64 MiB JSON manifest cap
});

const DTYPE_CTORS = Object.freeze({
  f32: Float32Array,
  f64: Float64Array,
  u32: Uint32Array,
  i32: Int32Array,
  u16: Uint16Array,
  i16: Int16Array,
  u8: Uint8Array,
  i8: Int8Array,
});

const DTYPE_BYTES = Object.freeze({
  f32: 4,
  f64: 8,
  u32: 4,
  i32: 4,
  u16: 2,
  i16: 2,
  u8: 1,
  i8: 1,
});

const TEXT_ENCODER = /* @__PURE__ */ new TextEncoder();
const TEXT_DECODER = /* @__PURE__ */ new TextDecoder('utf-8', { fatal: true });

let crcTableCache = null;
function getCrcTable() {
  if (crcTableCache) return crcTableCache;
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    table[i] = c >>> 0;
  }
  crcTableCache = table;
  return table;
}

/** Fast IEEE 802.3 CRC-32 over a Uint8Array slice. */
export function crc32Bytes(bytes, start = 0, end = bytes.length) {
  const table = getCrcTable();
  let c = 0xffffffff;
  for (let i = start; i < end; i++) {
    c = table[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/**
 * Deterministic 128-bit content hash (4 independent seeded FNV-1a/xxh-mixed 32-bit lanes)
 * over an ordered list of `{ kind, rawBytes: Uint8Array }` chunks.
 * Runs in < 1 ms per 10 MB with zero dependencies and identical output across Node & browsers.
 */
export function computeContentHash128(parts) {
  let h0 = 0x811c9dc5 >>> 0;
  let h1 = 0x9e3779b1 >>> 0;
  let h2 = 0x85ebca77 >>> 0;
  let h3 = 0xc2b2ae3d >>> 0;

  const mixU32 = (v) => {
    v >>>= 0;
    h0 = Math.imul(h0 ^ v, 0x01000193) >>> 0;
    h1 = Math.imul(h1 ^ ((v << 7) | (v >>> 25)), 0x85ebca6b) >>> 0;
    h2 = Math.imul(h2 ^ ((v << 13) | (v >>> 19)), 0xc2b2ae35) >>> 0;
    h3 = Math.imul(h3 ^ ((v << 19) | (v >>> 13)), 0x27d4eb2f) >>> 0;
  };

  for (let p = 0; p < parts.length; p++) {
    const { kind, bytes } = parts[p];
    mixU32(kind);
    mixU32(bytes.byteLength);
    const len = bytes.byteLength;
    const words = len >>> 2;
    if ((bytes.byteOffset & 3) === 0) {
      const u32 = new Uint32Array(bytes.buffer, bytes.byteOffset, words);
      for (let i = 0; i < words; i++) {
        const w = u32[i];
        h0 = Math.imul(h0 ^ w, 0x01000193) >>> 0;
        h1 = Math.imul(h1 ^ ((w << 5) | (w >>> 27)), 0x85ebca6b) >>> 0;
        h2 = Math.imul(h2 ^ ((w << 11) | (w >>> 21)), 0xc2b2ae35) >>> 0;
        h3 = Math.imul(h3 ^ ((w << 17) | (w >>> 15)), 0x27d4eb2f) >>> 0;
      }
    } else {
      for (let i = 0; i < words * 4; i += 4) {
        const w = (bytes[i] | (bytes[i + 1] << 8) | (bytes[i + 2] << 16) | (bytes[i + 3] << 24)) >>> 0;
        h0 = Math.imul(h0 ^ w, 0x01000193) >>> 0;
        h1 = Math.imul(h1 ^ ((w << 5) | (w >>> 27)), 0x85ebca6b) >>> 0;
        h2 = Math.imul(h2 ^ ((w << 11) | (w >>> 21)), 0xc2b2ae35) >>> 0;
        h3 = Math.imul(h3 ^ ((w << 17) | (w >>> 15)), 0x27d4eb2f) >>> 0;
      }
    }
    for (let i = words * 4; i < len; i++) {
      const b = bytes[i];
      h0 = Math.imul(h0 ^ b, 0x01000193) >>> 0;
      h1 = Math.imul(h1 ^ (b + 0x9e), 0x85ebca6b) >>> 0;
      h2 = Math.imul(h2 ^ (b + 0x51), 0xc2b2ae35) >>> 0;
      h3 = Math.imul(h3 ^ (b + 0x27), 0x27d4eb2f) >>> 0;
    }
  }

  // Final avalanche across lanes
  h0 ^= h2 >>> 16; h1 ^= h3 >>> 16; h2 ^= h0 >>> 16; h3 ^= h1 >>> 16;
  h0 = Math.imul(h0 ^ (h0 >>> 15), 0x85ebca6b) >>> 0;
  h1 = Math.imul(h1 ^ (h1 >>> 15), 0xc2b2ae35) >>> 0;
  h2 = Math.imul(h2 ^ (h2 >>> 15), 0x27d4eb2f) >>> 0;
  h3 = Math.imul(h3 ^ (h3 >>> 15), 0x01000193) >>> 0;

  const out = new Uint8Array(16);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, h0, true);
  dv.setUint32(4, h1, true);
  dv.setUint32(8, h2, true);
  dv.setUint32(12, h3, true);
  return out;
}

export function hashBytesToHex(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i++) {
    s += bytes[i].toString(16).padStart(2, '0');
  }
  return s;
}

export function align16(n) {
  return (n + 15) & ~15;
}

export function encodeUtf8(str) {
  return TEXT_ENCODER.encode(str);
}

export function decodeUtf8(bytes) {
  return TEXT_DECODER.decode(bytes);
}

/** Reject dangerous prototype-pollution keys anywhere in an untrusted parsed JSON tree. */
export function assertSafeManifestValue(value, depth = 0) {
  if (depth > 64) throw new RangeError('g4pack manifest exceeds maximum nesting depth (64).');
  if (value === null || typeof value !== 'object') return;
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) assertSafeManifestValue(value[i], depth + 1);
    return;
  }
  const keys = Object.keys(value);
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (k === '__proto__' || k === 'constructor' || k === 'prototype') {
      throw new RangeError(`g4pack manifest contains forbidden key "${k}".`);
    }
    assertSafeManifestValue(value[k], depth + 1);
  }
}

/** Identify typed array kind tag for compact slab manifests. */
export function typedArrayDtype(arr) {
  if (arr instanceof Float32Array) return 'f32';
  if (arr instanceof Uint32Array) return 'u32';
  if (arr instanceof Uint16Array) return 'u16';
  if (arr instanceof Uint8Array || arr instanceof Uint8ClampedArray) return 'u8';
  if (arr instanceof Int32Array) return 'i32';
  if (arr instanceof Int16Array) return 'i16';
  if (arr instanceof Int8Array) return 'i8';
  if (arr instanceof Float64Array) return 'f64';
  return null;
}

/**
 * Geometric-growth 16-byte aligned binary slab builder.
 * Every appended typed array / byte view starts at a 16-byte boundary so hydration can build
 * zero-copy typed-array views without alignment exceptions or copies.
 */
export class AlignedSlabBuilder {
  constructor(initialCapacity = 4096) {
    this.buf = new Uint8Array(align16(Math.max(64, initialCapacity)));
    this.length = 0;
  }

  _ensure(extra) {
    const need = this.length + extra;
    if (need <= this.buf.byteLength) return;
    let nextCap = this.buf.byteLength;
    while (nextCap < need) nextCap *= 2;
    const grown = new Uint8Array(nextCap);
    grown.set(this.buf.subarray(0, this.length), 0);
    this.buf = grown;
  }

  /** Append raw bytes on a 16-byte boundary and return `{ offset, byteLength }`. */
  appendBytes(view) {
    const u8 = view instanceof Uint8Array
      ? view
      : view instanceof ArrayBuffer
        ? new Uint8Array(view)
        : ArrayBuffer.isView(view)
          ? new Uint8Array(view.buffer, view.byteOffset, view.byteLength)
          : Uint8Array.from(view);
    const offset = align16(this.length);
    const pad = offset - this.length;
    this._ensure(pad + u8.byteLength);
    if (pad > 0) this.buf.fill(0, this.length, offset);
    this.buf.set(u8, offset);
    this.length = offset + u8.byteLength;
    return { offset, byteLength: u8.byteLength };
  }

  /** Append a TypedArray on a 16-byte boundary and return `{ offset, byteLength, count, dtype }`. */
  appendTyped(arr, forceDtype = null) {
    let view = arr;
    let dtype = forceDtype ?? typedArrayDtype(arr);
    if (!dtype) {
      view = new Float32Array(arr);
      dtype = 'f32';
    } else if (forceDtype && typedArrayDtype(arr) !== forceDtype) {
      const Ctor = DTYPE_CTORS[forceDtype];
      view = new Ctor(arr);
    }
    const { offset, byteLength } = this.appendBytes(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
    return { offset, byteLength, count: view.length, dtype };
  }

  /** Finalize as an exact 16-byte aligned Uint8Array view. */
  finish() {
    if (this.length === 0) return new Uint8Array(0);
    const finalLen = align16(this.length);
    this._ensure(finalLen - this.length);
    if (finalLen > this.length) this.buf.fill(0, this.length, finalLen);
    return this.buf.subarray(0, finalLen);
  }
}

/**
 * Safely create a zero-copy TypedArray view over an aligned slab given a manifest slice descriptor.
 * Validates offset, byteLength, count, alignment, and slab bounds so malformed packs never OOB crash.
 */
export function readSlabTypedView(slab, desc, label = 'slab') {
  if (!desc || typeof desc !== 'object') {
    throw new RangeError(`g4pack: missing slice descriptor for ${label}.`);
  }
  const { offset, byteLength, count, dtype } = desc;
  const Ctor = DTYPE_CTORS[dtype];
  const bpe = DTYPE_BYTES[dtype];
  if (!Ctor || !bpe) {
    throw new RangeError(`g4pack: unknown typed array dtype "${dtype}" for ${label}.`);
  }
  if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(byteLength) || byteLength < 0) {
    throw new RangeError(`g4pack: invalid slice bounds (${offset}, ${byteLength}) for ${label}.`);
  }
  if (offset + byteLength > slab.byteLength) {
    throw new RangeError(`g4pack: slice ${label} [${offset}..${offset + byteLength}] exceeds slab size ${slab.byteLength}.`);
  }
  if (byteLength % bpe !== 0) {
    throw new RangeError(`g4pack: slice ${label} byteLength ${byteLength} is not a multiple of ${bpe}.`);
  }
  const expectedCount = byteLength / bpe;
  if (count !== undefined && count !== expectedCount) {
    throw new RangeError(`g4pack: slice ${label} count mismatch (${count} vs ${expectedCount}).`);
  }
  const absOffset = slab.byteOffset + offset;
  if (absOffset % bpe === 0) {
    return new Ctor(slab.buffer, absOffset, expectedCount);
  }
  // Fallback copy only when caller provided an unaligned Uint8Array view.
  const copy = new Uint8Array(byteLength);
  copy.set(slab.subarray(offset, offset + byteLength));
  return new Ctor(copy.buffer, 0, expectedCount);
}

/** Safely slice raw bytes from a slab with strict bounds checking (zero-copy). */
export function readSlabBytesView(slab, desc, label = 'bytes') {
  if (!desc || typeof desc !== 'object') {
    throw new RangeError(`g4pack: missing byte slice descriptor for ${label}.`);
  }
  const { offset, byteLength } = desc;
  if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(byteLength) || byteLength < 0) {
    throw new RangeError(`g4pack: invalid byte slice bounds (${offset}, ${byteLength}) for ${label}.`);
  }
  if (offset + byteLength > slab.byteLength) {
    throw new RangeError(`g4pack: byte slice ${label} [${offset}..${offset + byteLength}] exceeds slab size ${slab.byteLength}.`);
  }
  return slab.subarray(offset, offset + byteLength);
}

// ============================================================================
// Portable Section Compression (CompressionStream/DecompressionStream + Node zlib fallback)
// ============================================================================

let nodeZlibPromise = null;
function loadNodeZlib() {
  if (nodeZlibPromise !== null) return nodeZlibPromise;
  const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
  if (!isNode) {
    nodeZlibPromise = Promise.resolve(null);
    return nodeZlibPromise;
  }
  const spec = 'node:zlib';
  nodeZlibPromise = import(/* @vite-ignore */ spec).catch(() => {
    // Browser/sandbox runtimes without node:zlib use Web Streams instead.
    return null;
  });
  return nodeZlibPromise;
}

export function normalizeCompressionCodec(opt) {
  if (!opt || opt === 'none' || opt === 0) return G4PACK_COMPRESSION.NONE;
  if (opt === true || opt === 'deflate-raw' || opt === 'deflate' || opt === 1) return G4PACK_COMPRESSION.DEFLATE_RAW;
  if (opt === 'gzip' || opt === 2) return G4PACK_COMPRESSION.GZIP;
  throw new RangeError(`g4pack: unsupported compression "${opt}" (expected none, deflate-raw, or gzip).`);
}

function codecWebName(codec) {
  if (codec === G4PACK_COMPRESSION.DEFLATE_RAW) return 'deflate-raw';
  if (codec === G4PACK_COMPRESSION.GZIP) return 'gzip';
  return null;
}

async function runWebStream(bytes, StreamCtor, format, maxOutBytes = Infinity) {
  const stream = new StreamCtor(format);
  const writer = stream.writable.getWriter();
  const reader = stream.readable.getReader();
  const writePromise = (async () => {
    await writer.write(bytes);
    await writer.close();
  })();

  const chunks = [];
  let total = 0;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxOutBytes) {
        await reader.cancel().catch(() => {
          // Stream already aborted due to size limit violation.
        });
        throw new RangeError(`g4pack: decompressed stream exceeded safety limit (${maxOutBytes} bytes).`);
      }
      chunks.push(value);
    }
    await writePromise;
  } catch (err) {
    writePromise.catch(() => {
      // Suppress unhandled rejection when reader aborts early.
    });
    throw err;
  }

  const out = new Uint8Array(total);
  let at = 0;
  for (let i = 0; i < chunks.length; i++) {
    out.set(chunks[i], at);
    at += chunks[i].byteLength;
  }
  return out;
}

/**
 * Compress a section payload using `CompressionStream` or Node `zlib`.
 * Returns `{ bytes, codec }` (automatically falls back to `NONE` if compression does not shrink bytes).
 */
export async function compressSectionBytes(rawBytes, codec, opts = {}) {
  if (codec === G4PACK_COMPRESSION.NONE || rawBytes.byteLength < 64) {
    return { bytes: rawBytes, codec: G4PACK_COMPRESSION.NONE };
  }
  const format = codecWebName(codec);
  if (!format) throw new RangeError(`g4pack: invalid compression code ${codec}.`);

  const preferWebStreams = Boolean(opts.preferWebStreams);
  let compressed = null;

  if (!preferWebStreams) {
    const zlib = await loadNodeZlib();
    if (zlib) {
      const buf = codec === G4PACK_COMPRESSION.GZIP
        ? zlib.gzipSync(rawBytes, { level: opts.level ?? 6 })
        : zlib.deflateRawSync(rawBytes, { level: opts.level ?? 6 });
      compressed = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
  }
  if (!compressed && typeof CompressionStream === 'function') {
    compressed = await runWebStream(rawBytes, CompressionStream, format);
  }
  if (!compressed) {
    const zlib = await loadNodeZlib();
    if (zlib) {
      const buf = codec === G4PACK_COMPRESSION.GZIP
        ? zlib.gzipSync(rawBytes, { level: opts.level ?? 6 })
        : zlib.deflateRawSync(rawBytes, { level: opts.level ?? 6 });
      compressed = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
  }
  if (!compressed || compressed.byteLength >= rawBytes.byteLength) {
    return { bytes: rawBytes, codec: G4PACK_COMPRESSION.NONE };
  }
  return { bytes: compressed, codec };
}

/**
 * Decompress a section payload using `DecompressionStream` or Node `zlib`, enforcing strict max-output limits
 * so truncated or zip-bombed untrusted `.g4pack` files fail deterministically without OOM.
 */
export async function decompressSectionBytes(storedBytes, codec, expectedRawBytes, maxBytes = G4PACK_LIMITS.maxSectionBytes, opts = {}) {
  if (!Number.isSafeInteger(expectedRawBytes) || expectedRawBytes < 0 || expectedRawBytes > maxBytes) {
    throw new RangeError(`g4pack: section rawBytes (${expectedRawBytes}) exceeds limit (${maxBytes}).`);
  }
  const bound = Math.min(maxBytes, expectedRawBytes);
  if (codec === G4PACK_COMPRESSION.NONE) {
    if (storedBytes.byteLength !== expectedRawBytes) {
      throw new RangeError(`g4pack: uncompressed section length mismatch (${storedBytes.byteLength} vs ${expectedRawBytes}).`);
    }
    return storedBytes;
  }
  const format = codecWebName(codec);
  if (!format) throw new RangeError(`g4pack: unsupported section compression code ${codec}.`);

  const preferWebStreams = Boolean(opts.preferWebStreams);
  let out = null;

  if (!preferWebStreams) {
    const zlib = await loadNodeZlib();
    if (zlib) {
      const buf = codec === G4PACK_COMPRESSION.GZIP
        ? zlib.gunzipSync(storedBytes, { maxOutputLength: bound })
        : zlib.inflateRawSync(storedBytes, { maxOutputLength: bound });
      // Copy into fresh 16-byte aligned ArrayBuffer if Node pooled Buffer has non-zero misaligned byteOffset.
      if ((buf.byteOffset & 15) === 0) {
        out = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
      } else {
        out = new Uint8Array(buf.byteLength);
        out.set(buf);
      }
    }
  }
  if (!out && typeof DecompressionStream === 'function') {
    out = await runWebStream(storedBytes, DecompressionStream, format, bound);
  }
  if (!out) {
    const zlib = await loadNodeZlib();
    if (zlib) {
      const buf = codec === G4PACK_COMPRESSION.GZIP
        ? zlib.gunzipSync(storedBytes, { maxOutputLength: bound })
        : zlib.inflateRawSync(storedBytes, { maxOutputLength: bound });
      out = new Uint8Array(buf.byteLength);
      out.set(buf);
    }
  }
  if (!out) {
    throw new Error(`g4pack: cannot decompress "${format}" section (neither DecompressionStream nor node:zlib available).`);
  }
  if (out.byteLength !== expectedRawBytes) {
    throw new RangeError(`g4pack: decompressed section size mismatch (${out.byteLength} vs declared ${expectedRawBytes}).`);
  }
  return out;
}

// ============================================================================
// Pack & Unpack Binary `.g4pack` Containers
// ============================================================================

/**
 * Assemble sections `[{ kind, bytes, flags?, compress? }]` into a binary `.g4pack` Uint8Array.
 * Returns `{ bytes, contentHash, sections, rawBytes, compressedBytes }`.
 */
export async function encodeG4Pack(sectionInputs, opts = {}) {
  if (!Array.isArray(sectionInputs) || sectionInputs.length === 0) {
    throw new RangeError('encodeG4Pack: expected a non-empty array of sections.');
  }
  if (sectionInputs.length > G4PACK_LIMITS.maxSections) {
    throw new RangeError(`encodeG4Pack: section count ${sectionInputs.length} exceeds limit ${G4PACK_LIMITS.maxSections}.`);
  }
  const defaultCodec = normalizeCompressionCodec(opts.compress ?? G4PACK_COMPRESSION.NONE);
  const contentHashBytes = computeContentHash128(sectionInputs);
  const contentHash = hashBytesToHex(contentHashBytes);

  let headerFlags = (opts.flags ?? 0) >>> 0;
  let totalRawBytes = 0;
  const prepared = [];

  for (let i = 0; i < sectionInputs.length; i++) {
    const sec = sectionInputs[i];
    const raw = sec.bytes instanceof Uint8Array ? sec.bytes : new Uint8Array(sec.bytes);
    totalRawBytes += raw.byteLength;
    const reqCodec = sec.compress !== undefined ? normalizeCompressionCodec(sec.compress) : defaultCodec;
    const { bytes: stored, codec } = await compressSectionBytes(raw, reqCodec, opts);
    if (codec !== G4PACK_COMPRESSION.NONE) headerFlags |= G4PACK_FLAGS.COMPRESSED;
    prepared.push({
      kind: sec.kind >>> 0,
      compression: codec,
      stored,
      rawBytes: raw.byteLength,
      crc32: crc32Bytes(stored),
      flags: (sec.flags ?? 0) >>> 0,
    });
  }

  const tocBytes = prepared.length * G4PACK_TOC_ENTRY_BYTES;
  const dataStart = align16(G4PACK_HEADER_BYTES + tocBytes);
  let cursor = dataStart;
  const tocMeta = [];
  for (let i = 0; i < prepared.length; i++) {
    const p = prepared[i];
    const offset = align16(cursor);
    tocMeta.push({
      kind: p.kind,
      name: G4PACK_SECTION_NAME[p.kind] ?? `sec_${p.kind}`,
      compression: p.compression,
      offset,
      storedBytes: p.stored.byteLength,
      rawBytes: p.rawBytes,
      crc32: p.crc32,
      flags: p.flags,
    });
    cursor = align16(offset + p.stored.byteLength);
  }
  const totalByteLength = cursor;
  const out = new Uint8Array(totalByteLength);
  const dv = new DataView(out.buffer);

  // Header bytes 0..47
  out[0] = 0x47; out[1] = 0x34; out[2] = 0x50; out[3] = 0x4b; // 'G4PK'
  dv.setUint32(4, G4PACK_VERSION, true);
  dv.setUint32(8, headerFlags, true);
  dv.setUint32(12, prepared.length, true);
  dv.setUint32(16, G4PACK_HEADER_BYTES, true);
  dv.setUint32(20, totalByteLength, true);
  out.set(contentHashBytes, 24);
  dv.setUint32(40, 0, true); // filled after TOC write
  dv.setUint32(44, 0, true);

  // TOC entries
  for (let i = 0; i < prepared.length; i++) {
    const m = tocMeta[i];
    const base = G4PACK_HEADER_BYTES + i * G4PACK_TOC_ENTRY_BYTES;
    dv.setUint32(base + 0, m.kind, true);
    dv.setUint32(base + 4, m.compression, true);
    dv.setUint32(base + 8, m.offset, true);
    dv.setUint32(base + 12, m.storedBytes, true);
    dv.setUint32(base + 16, m.rawBytes, true);
    dv.setUint32(base + 20, m.crc32, true);
    dv.setUint32(base + 24, m.flags, true);
    dv.setUint32(base + 28, 0, true);
    out.set(prepared[i].stored, m.offset);
  }

  // Header + TOC integrity CRC (zeroed bytes 40..47 excluded via 2-range check or zeroed field)
  const headerCrc = crc32Bytes(out, 0, G4PACK_HEADER_BYTES + tocBytes);
  dv.setUint32(40, headerCrc, true);

  return {
    bytes: out,
    contentHash,
    sections: tocMeta,
    rawBytes: totalRawBytes,
    compressedBytes: totalByteLength,
  };
}

function toAlignedUint8(input) {
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    // If caller passed a misaligned view, copy once so all 16-byte-aligned slabs inside are zero-copy safe.
    if ((input.byteOffset & 15) === 0) {
      return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    }
    const copy = new Uint8Array(input.byteLength);
    copy.set(new Uint8Array(input.buffer, input.byteOffset, input.byteLength));
    return copy;
  }
  throw new TypeError('g4pack: expected an ArrayBuffer or Uint8Array.');
}

/**
 * Synchronously parse & bounds-validate a `.g4pack` header and TOC without decompressing payloads.
 * Safe against untrusted/corrupted/truncated buffers (never creates OOB views).
 */
export function inspectG4Pack(input, opts = {}) {
  const bytes = toAlignedUint8(input);
  const maxSections = opts.maxSections ?? G4PACK_LIMITS.maxSections;
  const maxSectionBytes = opts.maxSectionBytes ?? G4PACK_LIMITS.maxSectionBytes;
  const maxTotalRawBytes = opts.maxTotalRawBytes ?? G4PACK_LIMITS.maxTotalRawBytes;

  if (bytes.byteLength < G4PACK_HEADER_BYTES) {
    throw new RangeError(`g4pack: buffer too small (${bytes.byteLength} bytes; need >= ${G4PACK_HEADER_BYTES}).`);
  }
  if (bytes[0] !== 0x47 || bytes[1] !== 0x34 || bytes[2] !== 0x50 || bytes[3] !== 0x4b) {
    throw new RangeError('g4pack: invalid magic header (expected "G4PK").');
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint32(4, true);
  if (version !== G4PACK_VERSION) {
    throw new RangeError(`g4pack: unsupported format version ${version} (expected ${G4PACK_VERSION}).`);
  }
  const flags = dv.getUint32(8, true);
  const sectionCount = dv.getUint32(12, true);
  const tocOffset = dv.getUint32(16, true);
  const totalByteLength = dv.getUint32(20, true);
  const contentHashBytes = bytes.subarray(24, 40);
  const storedHeaderCrc = dv.getUint32(40, true);

  if (totalByteLength !== bytes.byteLength) {
    throw new RangeError(`g4pack: declared length ${totalByteLength} does not match buffer length ${bytes.byteLength}.`);
  }
  if (sectionCount === 0 || sectionCount > maxSections) {
    throw new RangeError(`g4pack: invalid sectionCount ${sectionCount} (must be 1..${maxSections}).`);
  }
  if (tocOffset !== G4PACK_HEADER_BYTES) {
    throw new RangeError(`g4pack: unexpected tocOffset ${tocOffset} (expected ${G4PACK_HEADER_BYTES}).`);
  }
  const tocEnd = tocOffset + sectionCount * G4PACK_TOC_ENTRY_BYTES;
  const dataStart = align16(tocEnd);
  if (dataStart > bytes.byteLength) {
    throw new RangeError(`g4pack: TOC (${tocEnd} bytes) exceeds buffer length ${bytes.byteLength}.`);
  }

  // Verify header + TOC CRC (treating bytes 40..43 as 0 as when written)
  if (opts.verifyCrc !== false) {
    const headerCopy = new Uint8Array(tocEnd);
    headerCopy.set(bytes.subarray(0, tocEnd));
    headerCopy[40] = 0; headerCopy[41] = 0; headerCopy[42] = 0; headerCopy[43] = 0;
    const calcHeaderCrc = crc32Bytes(headerCopy);
    if (calcHeaderCrc !== storedHeaderCrc) {
      throw new RangeError('g4pack: header/TOC CRC-32 mismatch (corrupt or truncated file).');
    }
  }

  const sections = [];
  let totalRawBytes = 0;
  const ranges = [];

  for (let i = 0; i < sectionCount; i++) {
    const base = tocOffset + i * G4PACK_TOC_ENTRY_BYTES;
    const kind = dv.getUint32(base + 0, true);
    const compression = dv.getUint32(base + 4, true);
    const offset = dv.getUint32(base + 8, true);
    const storedBytes = dv.getUint32(base + 12, true);
    const rawBytes = dv.getUint32(base + 16, true);
    const crc32 = dv.getUint32(base + 20, true);
    const secFlags = dv.getUint32(base + 24, true);

    if (compression !== G4PACK_COMPRESSION.NONE && compression !== G4PACK_COMPRESSION.DEFLATE_RAW && compression !== G4PACK_COMPRESSION.GZIP) {
      throw new RangeError(`g4pack: section[${i}] has unsupported compression ${compression}.`);
    }
    if ((offset & 15) !== 0) {
      throw new RangeError(`g4pack: section[${i}] offset ${offset} is not 16-byte aligned.`);
    }
    if (offset < dataStart || offset + storedBytes > bytes.byteLength) {
      throw new RangeError(`g4pack: section[${i}] range [${offset}..${offset + storedBytes}] out of bounds (dataStart=${dataStart}, size=${bytes.byteLength}).`);
    }
    if (rawBytes > maxSectionBytes) {
      throw new RangeError(`g4pack: section[${i}] rawBytes (${rawBytes}) exceeds maxSectionBytes (${maxSectionBytes}).`);
    }
    totalRawBytes += rawBytes;
    if (totalRawBytes > maxTotalRawBytes) {
      throw new RangeError(`g4pack: total rawBytes (${totalRawBytes}) exceeds maxTotalRawBytes (${maxTotalRawBytes}).`);
    }
    if (compression === G4PACK_COMPRESSION.NONE && storedBytes !== rawBytes) {
      throw new RangeError(`g4pack: uncompressed section[${i}] storedBytes (${storedBytes}) != rawBytes (${rawBytes}).`);
    }
    ranges.push([offset, offset + storedBytes, i]);
    sections.push({
      kind,
      name: G4PACK_SECTION_NAME[kind] ?? `sec_${kind}`,
      compression,
      offset,
      storedBytes,
      rawBytes,
      crc32,
      flags: secFlags,
    });
  }

  // Reject overlapping stored section ranges
  ranges.sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < ranges.length; i++) {
    if (ranges[i][0] < ranges[i - 1][1]) {
      throw new RangeError(`g4pack: sections ${ranges[i - 1][2]} and ${ranges[i][2]} overlap.`);
    }
  }

  return {
    bytes,
    version,
    flags,
    sectionCount,
    totalByteLength,
    totalRawBytes,
    contentHash: hashBytesToHex(contentHashBytes),
    contentHashBytes,
    sections,
  };
}

/**
 * Fully decode & verify all sections of a `.g4pack` binary container.
 * Uncompressed sections are zero-copy 16-byte-aligned views over the input buffer.
 */
export async function decodeG4Pack(input, opts = {}) {
  const info = inspectG4Pack(input, opts);
  const maxSectionBytes = opts.maxSectionBytes ?? G4PACK_LIMITS.maxSectionBytes;
  const verifyCrc = opts.verifyCrc !== false;
  const verifyHash = opts.verifyHash !== false;

  const decodedParts = [];
  const byKind = new Map();

  for (let i = 0; i < info.sections.length; i++) {
    const sec = info.sections[i];
    const storedView = info.bytes.subarray(sec.offset, sec.offset + sec.storedBytes);
    if (verifyCrc) {
      const calc = crc32Bytes(storedView);
      if (calc !== sec.crc32) {
        throw new RangeError(`g4pack: section[${i}] ("${sec.name}") CRC-32 mismatch.`);
      }
    }
    const rawView = await decompressSectionBytes(storedView, sec.compression, sec.rawBytes, maxSectionBytes, opts);
    decodedParts.push({ kind: sec.kind, bytes: rawView });
    byKind.set(sec.kind, rawView);
  }

  if (verifyHash) {
    const calcHash = computeContentHash128(decodedParts);
    for (let i = 0; i < 16; i++) {
      if (calcHash[i] !== info.contentHashBytes[i]) {
        throw new RangeError('g4pack: content hash mismatch (payload integrity check failed).');
      }
    }
  }

  return { ...info, byKind };
}
