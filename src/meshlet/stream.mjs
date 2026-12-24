// @gelatin/engine/meshlet/stream — Phase 5 Unique-Geometry DAG-Page Streaming
// Lazy code-split module (0 KB in base bundle, zero external dependencies, SSR-safe).
// Features: group-atomic DAG page partitioning (root page 0 always resident),
// meshopt-style delta/zigzag + planar filtering with Web CompressionStream / DecompressionStream
// (deflate-raw | gzip, Node zlib fallback), MultiSlabPool with strict VRAM cap + hierarchy-aware
// LRU eviction + free-list coalescing & slab defragmentation, single CORS-safelisted HTTP Range
// coalescing, OPFS cache, and 1-2 frame late double-buffered async GPU request readback.

export const DAG_PAGE_MAGIC = 'G4MP';
export const DAG_PAGE_CHUNK_MAGIC = 'G4DP';
export const DAG_PAGE_VERSION = 1;
export const PAGE_TABLE_STRIDE = 4; // [slabIndex, vertOffset, triOffset, descOffset]
export const DEFAULT_MAX_STREAM_BYTES_MOBILE = 128 * 1024 * 1024;
export const DEFAULT_MAX_STREAM_BYTES_DESKTOP = 512 * 1024 * 1024;
export const MAX_SLAB_BYTES = 128 * 1024 * 1024; // WebGPU baseline maxStorageBufferBindingSize
export const REQUIRED_STREAM_SERVER_HEADERS = Object.freeze({
  'Access-Control-Expose-Headers': 'Content-Range',
  'Cache-Control': 'no-transform',
});

const DESC_WORDS = 20;
const QVERT_WORDS = 4;
const CHUNK_HEADER_BYTES = 36;
const CHUNK_MAGIC_U32 = 0x50443447; // 'G4DP' LE
const NON_RESIDENT_SLAB = 0xffffffff;
const CODEC_RAW = 0;
const CODEC_DEFLATE_RAW = 1;
const CODEC_GZIP = 2;
const DEFAULT_MAX_DECOMPRESSED_BYTES = 16 * 1024 * 1024;
const GPU_BUF_MAP_READ = 0x0001;
const GPU_BUF_COPY_SRC = 0x0004;
const GPU_BUF_COPY_DST = 0x0008;
const GPU_BUF_STORAGE = 0x0080;
const GPU_MAP_READ = 0x0001;

const align16 = (n) => (n + 15) & ~15;
const align4 = (n) => (n + 3) & ~3;

// ============================================================================
// Hashing, Bounds & Codec Helpers
// ============================================================================

function fnv1a32Bytes(bytes, start = 0, end = bytes.byteLength) {
  let h = 0x811c9dc5;
  for (let i = start; i < end; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

function hashAssetContent(quantVerts, meshletVerts, meshletTris, descriptors) {
  let h1 = 0x811c9dc5;
  let h2 = 0x84222325;
  const feed = (arr) => {
    h1 = Math.imul(h1 ^ (arr.length >>> 0), 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ ((arr.length * 2654435761) >>> 0), 0x01000193) >>> 0;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      h1 = Math.imul(h1 ^ v, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ (v ^ (v >>> 16)), 0x85ebca6b) >>> 0;
    }
  };
  feed(quantVerts);
  feed(meshletVerts);
  feed(meshletTris);
  feed(descriptors);
  return h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0');
}

function expandBits10(v) {
  v &= 0x3ff;
  v = (v | (v << 16)) & 0x030000ff;
  v = (v | (v << 8)) & 0x0300f00f;
  v = (v | (v << 4)) & 0x030c30c3;
  return (v | (v << 2)) & 0x09249249;
}

function morton3D10(x, y, z, mn, invExt) {
  const ix = Math.max(0, Math.min(1023, ((x - mn[0]) * invExt * 1023) | 0));
  const iy = Math.max(0, Math.min(1023, ((y - mn[1]) * invExt * 1023) | 0));
  const iz = Math.max(0, Math.min(1023, ((z - mn[2]) * invExt * 1023) | 0));
  return ((expandBits10(ix) << 2) | (expandBits10(iy) << 1) | expandBits10(iz)) >>> 0;
}

function mergeSpheres(spheres) {
  if (!spheres.length) return [0, 0, 0, 1e-5];
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < spheres.length; i++) {
    cx += spheres[i][0]; cy += spheres[i][1]; cz += spheres[i][2];
  }
  const inv = 1 / spheres.length;
  cx *= inv; cy *= inv; cz *= inv;
  let rMean = 0;
  for (let i = 0; i < spheres.length; i++) {
    const s = spheres[i];
    const d = Math.hypot(s[0] - cx, s[1] - cy, s[2] - cz) + s[3];
    if (d > rMean) rMean = d;
  }
  let cur = [spheres[0][0], spheres[0][1], spheres[0][2], spheres[0][3]];
  for (let i = 1; i < spheres.length; i++) {
    const s = spheres[i];
    const dx = s[0] - cur[0], dy = s[1] - cur[1], dz = s[2] - cur[2];
    const d = Math.hypot(dx, dy, dz);
    if (d + s[3] <= cur[3]) continue;
    if (d + cur[3] <= s[3]) { cur = [s[0], s[1], s[2], s[3]]; continue; }
    const nr = (d + cur[3] + s[3]) * 0.5;
    const t = d > 1e-9 ? (nr - cur[3]) / d : 0;
    cur = [cur[0] + dx * t, cur[1] + dy * t, cur[2] + dz * t, nr];
  }
  const best = cur[3] < rMean ? cur : [cx, cy, cz, rMean];
  return [best[0], best[1], best[2], Math.max(best[3] * 1.0002 + 1e-5, 1e-5)];
}

function toUint8Array(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  throw new TypeError('Expected Uint8Array, ArrayBuffer, or ArrayBufferView');
}

function concatUint8Arrays(chunks, totalLength) {
  let len = totalLength;
  if (len == null) {
    len = 0;
    for (let i = 0; i < chunks.length; i++) len += chunks[i].byteLength;
  }
  const out = new Uint8Array(len);
  let off = 0;
  for (let i = 0; i < chunks.length; i++) {
    out.set(chunks[i], off);
    off += chunks[i].byteLength;
  }
  return out;
}

// ============================================================================
// CompressionStream / DecompressionStream + Dynamic node:zlib Fallback
// ============================================================================

let nodeZlibPromise = null;
function loadNodeZlib() {
  if (!nodeZlibPromise) {
    const spec = 'node:zlib';
    nodeZlibPromise = import(/* @vite-ignore */ spec).catch(() => {
      // Browser or edge runtime without node:zlib; caller reports unavailable codec
      return null;
    });
  }
  return nodeZlibPromise;
}

function resolveCompressionFormat(codecOpt) {
  if (!codecOpt || codecOpt === 'deflate-raw' || codecOpt === 'meshopt-deflate-raw') {
    return { codecId: CODEC_DEFLATE_RAW, streamFormat: 'deflate-raw', label: 'meshopt-deflate-raw' };
  }
  if (codecOpt === 'gzip' || codecOpt === 'meshopt-gzip') {
    return { codecId: CODEC_GZIP, streamFormat: 'gzip', label: 'meshopt-gzip' };
  }
  if (codecOpt === 'raw' || codecOpt === 'none' || codecOpt === 'meshopt-raw') {
    return { codecId: CODEC_RAW, streamFormat: null, label: 'meshopt-raw' };
  }
  throw new RangeError(`Unsupported DAG page compression codec "${codecOpt}" (expected "deflate-raw" or "gzip")`);
}

async function runWebTransformStream(stream, input, maxOutputBytes) {
  const writer = stream.writable.getWriter();
  const reader = stream.readable.getReader();
  const chunks = [];
  let total = 0;

  const writePromise = (async () => {
    await writer.write(input);
    await writer.close();
  })().catch((err) => {
    // Capture write error to surface deterministically without unhandledRejection
    return err;
  });

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        total += value.byteLength;
        if (maxOutputBytes && total > maxOutputBytes) {
          await reader.cancel();
          throw new RangeError(`Decompressed DAG page exceeds limit (${total} > ${maxOutputBytes} bytes)`);
        }
        chunks.push(value);
      }
    }
  } catch (err) {
    await writer.abort().catch(() => {
      // Writer may already be closed or errored when reader fails on corrupt stream
    });
    await writePromise;
    throw err;
  }

  const writeErr = await writePromise;
  if (writeErr instanceof Error) throw writeErr;
  return concatUint8Arrays(chunks, total);
}

async function compressContainer(bytes, codecId, opts = {}) {
  if (codecId === CODEC_RAW) return bytes;
  const fmt = codecId === CODEC_GZIP ? 'gzip' : 'deflate-raw';
  if (!opts.useNodeZlib && typeof globalThis.CompressionStream === 'function') {
    try {
      return await runWebTransformStream(new globalThis.CompressionStream(fmt), bytes, 0);
    } catch {
      // Fall back to node:zlib if runtime CompressionStream rejects deflate-raw/gzip
    }
  }
  const zlib = await loadNodeZlib();
  if (!zlib) throw new Error(`Neither Web CompressionStream("${fmt}") nor node:zlib is available`);
  const buf = codecId === CODEC_GZIP ? zlib.gzipSync(bytes, { level: 6 }) : zlib.deflateRawSync(bytes, { level: 6 });
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

async function decompressContainer(bytes, codecId, maxOutputBytes, opts = {}) {
  if (codecId === CODEC_RAW) {
    if (maxOutputBytes && bytes.byteLength > maxOutputBytes) {
      throw new RangeError(`DAG page raw payload exceeds limit (${bytes.byteLength} > ${maxOutputBytes} bytes)`);
    }
    return bytes;
  }
  const fmt = codecId === CODEC_GZIP ? 'gzip' : 'deflate-raw';
  if (!opts.useNodeZlib && typeof globalThis.DecompressionStream === 'function') {
    try {
      return await runWebTransformStream(new globalThis.DecompressionStream(fmt), bytes, maxOutputBytes);
    } catch (err) {
      if (err instanceof RangeError) throw err;
      // Only fall back to node:zlib if DecompressionStream itself does not support this format
      let supported = true;
      try {
        new globalThis.DecompressionStream(fmt);
      } catch {
        // Format unsupported by DecompressionStream in this runtime; use node:zlib below
        supported = false;
      }
      if (supported) throw new Error(`decodeDagPage: corrupt ${fmt} stream (${err.message})`);
    }
  }
  const zlib = await loadNodeZlib();
  if (!zlib) throw new Error(`Neither Web DecompressionStream("${fmt}") nor node:zlib is available`);
  const zOpts = maxOutputBytes ? { maxOutputLength: maxOutputBytes } : undefined;
  const buf = codecId === CODEC_GZIP ? zlib.gunzipSync(bytes, zOpts) : zlib.inflateRawSync(bytes, zOpts);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

// ============================================================================
// Lossless Meshopt-Style Planar Delta/ZigZag Page Codec
// ============================================================================

function encodeFilteredPayload(quantVerts, meshletVerts, meshletTris, descriptors, lodSpheres = null) {
  const vertCount = quantVerts.length >>> 2;
  const meshletVertCount = meshletVerts.length;
  const triCount = meshletTris.length;
  const clusterCount = (descriptors.length / DESC_WORDS) | 0;
  const hasLodSpheres = Boolean(lodSpheres && lodSpheres.length === clusterCount * 4);
  const lodU32 = hasLodSpheres ? new Uint32Array(lodSpheres.buffer, lodSpheres.byteOffset, lodSpheres.length) : null;

  let hasTriByte3 = false;
  for (let i = 0; i < triCount; i++) {
    if ((meshletTris[i] >>> 24) !== 0) { hasTriByte3 = true; break; }
  }

  const vertBytes = vertCount * 16;
  const triBytes = triCount * (hasTriByte3 ? 4 : 3);
  const descBytes = clusterCount * DESC_WORDS * 4;
  const lodBytes = hasLodSpheres ? clusterCount * 16 : 0;
  // Worst-case LEB128 is 5 bytes per uint32
  const out = new Uint8Array(vertBytes + triBytes + descBytes + lodBytes + meshletVertCount * 5);

  // 1. Quantized vertices: 8 u16 lanes -> signed 16-bit delta -> ZigZag16 -> lo/hi byte planes
  for (let lane = 0; lane < 8; lane++) {
    const wordIdx = lane >>> 1;
    const isHi = (lane & 1) !== 0;
    const loOff = lane * 2 * vertCount;
    const hiOff = loOff + vertCount;
    let prev = 0;
    for (let i = 0; i < vertCount; i++) {
      const w = quantVerts[(i << 2) + wordIdx];
      const cur = isHi ? (w >>> 16) : (w & 0xffff);
      const d = ((cur - prev) << 16) >> 16;
      const zz = ((d << 1) ^ (d >> 31)) & 0xffff;
      prev = cur;
      out[loOff + i] = zz & 0xff;
      out[hiOff + i] = zz >>> 8;
    }
  }

  // 2. Packed u8x3 local triangle indices: delta(i0 - prev0), delta(i1 - i0), delta(i2 - i0)
  const triBase = vertBytes;
  const p0Off = triBase;
  const p1Off = triBase + triCount;
  const p2Off = triBase + triCount * 2;
  const p3Off = triBase + triCount * 3;
  let prev0 = 0;
  for (let i = 0; i < triCount; i++) {
    const t = meshletTris[i];
    const i0 = t & 0xff;
    const i1 = (t >>> 8) & 0xff;
    const i2 = (t >>> 16) & 0xff;
    const d0 = ((i0 - prev0) << 24) >> 24;
    const d1 = ((i1 - i0) << 24) >> 24;
    const d2 = ((i2 - i0) << 24) >> 24;
    out[p0Off + i] = ((d0 << 1) ^ (d0 >> 31)) & 0xff;
    out[p1Off + i] = ((d1 << 1) ^ (d1 >> 31)) & 0xff;
    out[p2Off + i] = ((d2 << 1) ^ (d2 >> 31)) & 0xff;
    if (hasTriByte3) out[p3Off + i] = (t >>> 24) & 0xff;
    prev0 = i0;
  }

  // 3. Descriptors: word-transposed XOR (f32 words 0..13) / sub (u32 words 14..19) into 4 byte planes
  const descBase = triBase + triBytes;
  for (let w = 0; w < DESC_WORDS; w++) {
    const isFloat = w < 14;
    const wBase = descBase + w * 4 * clusterCount;
    const b0 = wBase;
    const b1 = wBase + clusterCount;
    const b2 = wBase + clusterCount * 2;
    const b3 = wBase + clusterCount * 3;
    let prev = 0;
    for (let c = 0; c < clusterCount; c++) {
      const cur = descriptors[c * DESC_WORDS + w];
      const enc = isFloat ? ((cur ^ prev) >>> 0) : ((cur - prev) >>> 0);
      prev = cur;
      out[b0 + c] = enc & 0xff;
      out[b1 + c] = (enc >>> 8) & 0xff;
      out[b2 + c] = (enc >>> 16) & 0xff;
      out[b3 + c] = (enc >>> 24) & 0xff;
    }
  }

  // 3b. Optional per-cluster group LOD spheres: 4 f32 words planar-XOR'd into 4 byte planes
  if (hasLodSpheres) {
    const lodBase = descBase + descBytes;
    for (let w = 0; w < 4; w++) {
      const wBase = lodBase + w * 4 * clusterCount;
      const b0 = wBase;
      const b1 = wBase + clusterCount;
      const b2 = wBase + clusterCount * 2;
      const b3 = wBase + clusterCount * 3;
      let prev = 0;
      for (let c = 0; c < clusterCount; c++) {
        const cur = lodU32[c * 4 + w];
        const enc = (cur ^ prev) >>> 0;
        prev = cur;
        out[b0 + c] = enc & 0xff;
        out[b1 + c] = (enc >>> 8) & 0xff;
        out[b2 + c] = (enc >>> 16) & 0xff;
        out[b3 + c] = (enc >>> 24) & 0xff;
      }
    }
  }

  // 4. Meshlet vertex indirection: predict prev+1 -> signed delta -> ZigZag32 -> LEB128 varints
  let pos = descBase + descBytes + lodBytes;
  let prevV = 0xffffffff;
  for (let i = 0; i < meshletVertCount; i++) {
    const cur = meshletVerts[i];
    const pred = (prevV + 1) >>> 0;
    const d = (cur - pred) | 0;
    let zz = ((d << 1) ^ (d >> 31)) >>> 0;
    prevV = cur;
    while (zz >= 0x80) {
      out[pos++] = (zz & 0x7f) | 0x80;
      zz >>>= 7;
    }
    out[pos++] = zz;
  }

  return { payload: out.subarray(0, pos), flags: (hasTriByte3 ? 1 : 0) | (hasLodSpheres ? 2 : 0) };
}

function decodeFilteredPayload(buf, vertCount, meshletVertCount, triCount, clusterCount, flags) {
  const hasTriByte3 = (flags & 1) !== 0;
  const hasLodSpheres = (flags & 2) !== 0;
  const vertBytes = vertCount * 16;
  const triBytes = triCount * (hasTriByte3 ? 4 : 3);
  const descBytes = clusterCount * DESC_WORDS * 4;
  const lodBytes = hasLodSpheres ? clusterCount * 16 : 0;
  const fixedBytes = vertBytes + triBytes + descBytes + lodBytes;

  if (buf.byteLength < fixedBytes) {
    throw new Error(`decodeDagPage: truncated filtered payload (${buf.byteLength} < ${fixedBytes} fixed bytes)`);
  }

  // 1. Reconstruct quantized vertices
  const quantVerts = new Uint32Array(vertCount * QVERT_WORDS);
  for (let lane = 0; lane < 8; lane++) {
    const wordIdx = lane >>> 1;
    const isHi = (lane & 1) !== 0;
    const loOff = lane * 2 * vertCount;
    const hiOff = loOff + vertCount;
    let prev = 0;
    for (let i = 0; i < vertCount; i++) {
      const zz = buf[loOff + i] | (buf[hiOff + i] << 8);
      const d = (zz >>> 1) ^ -(zz & 1);
      prev = (prev + d) & 0xffff;
      const dst = (i << 2) + wordIdx;
      if (isHi) quantVerts[dst] = (quantVerts[dst] | (prev << 16)) >>> 0;
      else quantVerts[dst] = prev;
    }
  }

  // 2. Reconstruct packed u8x3 triangles
  const meshletTris = new Uint32Array(triCount);
  const triBase = vertBytes;
  const p0Off = triBase;
  const p1Off = triBase + triCount;
  const p2Off = triBase + triCount * 2;
  const p3Off = triBase + triCount * 3;
  let prev0 = 0;
  for (let i = 0; i < triCount; i++) {
    const zz0 = buf[p0Off + i];
    const zz1 = buf[p1Off + i];
    const zz2 = buf[p2Off + i];
    const i0 = (prev0 + ((zz0 >>> 1) ^ -(zz0 & 1))) & 0xff;
    const i1 = (i0 + ((zz1 >>> 1) ^ -(zz1 & 1))) & 0xff;
    const i2 = (i0 + ((zz2 >>> 1) ^ -(zz2 & 1))) & 0xff;
    const b3 = hasTriByte3 ? buf[p3Off + i] : 0;
    meshletTris[i] = (i0 | (i1 << 8) | (i2 << 16) | (b3 << 24)) >>> 0;
    prev0 = i0;
  }

  // 3. Reconstruct descriptors
  const descriptors = new Uint32Array(clusterCount * DESC_WORDS);
  const descBase = triBase + triBytes;
  for (let w = 0; w < DESC_WORDS; w++) {
    const isFloat = w < 14;
    const wBase = descBase + w * 4 * clusterCount;
    const b0 = wBase;
    const b1 = wBase + clusterCount;
    const b2 = wBase + clusterCount * 2;
    const b3 = wBase + clusterCount * 3;
    let prev = 0;
    for (let c = 0; c < clusterCount; c++) {
      const enc = (buf[b0 + c] | (buf[b1 + c] << 8) | (buf[b2 + c] << 16) | (buf[b3 + c] << 24)) >>> 0;
      prev = isFloat ? ((prev ^ enc) >>> 0) : ((prev + enc) >>> 0);
      descriptors[c * DESC_WORDS + w] = prev;
    }
  }

  // 3b. Optional per-cluster group LOD spheres
  let lodSpheres = null;
  if (hasLodSpheres) {
    const lodU32 = new Uint32Array(clusterCount * 4);
    const lodBase = descBase + descBytes;
    for (let w = 0; w < 4; w++) {
      const wBase = lodBase + w * 4 * clusterCount;
      const b0 = wBase;
      const b1 = wBase + clusterCount;
      const b2 = wBase + clusterCount * 2;
      const b3 = wBase + clusterCount * 3;
      let prev = 0;
      for (let c = 0; c < clusterCount; c++) {
        const enc = (buf[b0 + c] | (buf[b1 + c] << 8) | (buf[b2 + c] << 16) | (buf[b3 + c] << 24)) >>> 0;
        prev = (prev ^ enc) >>> 0;
        lodU32[c * 4 + w] = prev;
      }
    }
    lodSpheres = new Float32Array(lodU32.buffer);
  }

  // 4. Reconstruct meshletVerts from LEB128 varints
  const meshletVerts = new Uint32Array(meshletVertCount);
  let pos = fixedBytes;
  const end = buf.byteLength;
  let prevV = 0xffffffff;
  for (let i = 0; i < meshletVertCount; i++) {
    if (pos >= end) throw new Error(`decodeDagPage: truncated meshletVerts varint at index ${i}`);
    let zz = 0;
    let shift = 0;
    for (let k = 0; k < 5; k++) {
      if (pos >= end) throw new Error(`decodeDagPage: truncated varint continuation at index ${i}`);
      const b = buf[pos++];
      if (k === 4 && b >= 0x10) throw new Error(`decodeDagPage: varint overflow at index ${i}`);
      zz = (zz | ((b & 0x7f) << shift)) >>> 0;
      if (b < 0x80) break;
      shift += 7;
      if (k === 4) throw new Error(`decodeDagPage: unterminated varint at index ${i}`);
    }
    const d = ((zz >>> 1) ^ -(zz & 1)) | 0;
    const cur = (((prevV + 1) >>> 0) + d) >>> 0;
    if (vertCount > 0 && cur >= vertCount) {
      throw new RangeError(`decodeDagPage: meshletVert[${i}]=${cur} out of range [0, ${vertCount})`);
    }
    meshletVerts[i] = cur;
    prevV = cur;
  }
  if (pos !== end) {
    throw new Error(`decodeDagPage: unexpected trailing bytes (${end - pos} bytes)`);
  }

  // Validate cluster descriptor offsets & local triangle vertex indices
  for (let c = 0; c < clusterCount; c++) {
    const b = c * DESC_WORDS;
    const vOff = descriptors[b + 14];
    const tOff = descriptors[b + 15];
    const packed = descriptors[b + 16];
    const vCnt = packed & 0xff;
    const tCnt = (packed >>> 8) & 0xff;
    if (vOff + vCnt > meshletVertCount) {
      throw new RangeError(`decodeDagPage: cluster ${c} vert range [${vOff}, ${vOff + vCnt}) exceeds ${meshletVertCount}`);
    }
    if (tOff + tCnt > triCount) {
      throw new RangeError(`decodeDagPage: cluster ${c} tri range [${tOff}, ${tOff + tCnt}) exceeds ${triCount}`);
    }
    for (let t = 0; t < tCnt; t++) {
      const tri = meshletTris[tOff + t];
      if ((tri & 0xff) >= vCnt || ((tri >>> 8) & 0xff) >= vCnt || ((tri >>> 16) & 0xff) >= vCnt) {
        throw new RangeError(`decodeDagPage: cluster ${c} tri ${t} index out of local range [0, ${vCnt})`);
      }
    }
  }

  return hasLodSpheres
    ? { quantVerts, meshletVerts, meshletTris, descriptors, lodSpheres }
    : { quantVerts, meshletVerts, meshletTris, descriptors };
}

async function encodeDagPageChunk(pageId, pageData, codecInfo, opts) {
  const { quantVerts, meshletVerts, meshletTris, descriptors, lodSpheres = null } = pageData;
  const vertCount = quantVerts.length >>> 2;
  const meshletVertCount = meshletVerts.length;
  const triCount = meshletTris.length;
  const clusterCount = (descriptors.length / DESC_WORDS) | 0;

  const { payload: filtered, flags } = encodeFilteredPayload(quantVerts, meshletVerts, meshletTris, descriptors, lodSpheres);
  const compressed = await compressContainer(filtered, codecInfo.codecId, opts);
  const checksum = fnv1a32Bytes(compressed, 0, compressed.byteLength);

  const chunk = new Uint8Array(CHUNK_HEADER_BYTES + compressed.byteLength);
  const dv = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
  dv.setUint32(0, CHUNK_MAGIC_U32, true);
  dv.setUint8(4, DAG_PAGE_VERSION);
  dv.setUint8(5, codecInfo.codecId);
  dv.setUint8(6, flags);
  dv.setUint8(7, 0);
  dv.setUint32(8, pageId >>> 0, true);
  dv.setUint32(12, vertCount >>> 0, true);
  dv.setUint32(16, meshletVertCount >>> 0, true);
  dv.setUint32(20, triCount >>> 0, true);
  dv.setUint32(24, clusterCount >>> 0, true);
  dv.setUint32(28, filtered.byteLength >>> 0, true);
  dv.setUint32(32, checksum >>> 0, true);
  chunk.set(compressed, CHUNK_HEADER_BYTES);
  return chunk;
}

/**
 * Decode a single compressed DAG page chunk back into exact quantized GPU buffers.
 * Performs strict magic, version, checksum, metadata, and index bounds validation.
 *
 * @param {Uint8Array | ArrayBuffer | ArrayBufferView} compressedBytes
 * @param {object} [pageMeta]
 * @param {object} [opts]
 * @returns {Promise<{ pageId: number, quantVerts: Uint32Array, meshletVerts: Uint32Array, meshletTris: Uint32Array, descriptors: Uint32Array }>}
 */
export async function decodeDagPage(compressedBytes, pageMeta = null, opts = {}) {
  const bytes = toUint8Array(compressedBytes);
  if (bytes.byteLength < CHUNK_HEADER_BYTES) {
    throw new Error(`decodeDagPage: buffer too short (${bytes.byteLength} < ${CHUNK_HEADER_BYTES} bytes)`);
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== CHUNK_MAGIC_U32) {
    throw new Error(`decodeDagPage: invalid page magic 0x${magic.toString(16)} (expected "G4DP")`);
  }
  const version = dv.getUint8(4);
  if (version !== DAG_PAGE_VERSION) {
    throw new Error(`decodeDagPage: unsupported page version ${version} (expected ${DAG_PAGE_VERSION})`);
  }
  const codecId = dv.getUint8(5);
  if (codecId !== CODEC_RAW && codecId !== CODEC_DEFLATE_RAW && codecId !== CODEC_GZIP) {
    throw new Error(`decodeDagPage: invalid codec id ${codecId}`);
  }
  const flags = dv.getUint8(6);
  const reserved = dv.getUint8(7);
  if (reserved !== 0 || (flags & ~3) !== 0) {
    throw new Error(`decodeDagPage: invalid header flags=0x${flags.toString(16)} reserved=0x${reserved.toString(16)}`);
  }

  const pageId = dv.getUint32(8, true);
  const vertCount = dv.getUint32(12, true);
  const meshletVertCount = dv.getUint32(16, true);
  const triCount = dv.getUint32(20, true);
  const clusterCount = dv.getUint32(24, true);
  const expectedFilteredBytes = dv.getUint32(28, true);
  const expectedChecksum = dv.getUint32(32, true);

  if (pageMeta) {
    if (pageMeta.id != null && pageMeta.id !== pageId) {
      throw new Error(`decodeDagPage: pageId mismatch (header ${pageId} vs manifest ${pageMeta.id})`);
    }
    if (pageMeta.vertCount != null && pageMeta.vertCount !== vertCount) {
      throw new Error(`decodeDagPage: vertCount mismatch (${vertCount} vs ${pageMeta.vertCount})`);
    }
    if (pageMeta.meshletVertCount != null && pageMeta.meshletVertCount !== meshletVertCount) {
      throw new Error(`decodeDagPage: meshletVertCount mismatch (${meshletVertCount} vs ${pageMeta.meshletVertCount})`);
    }
    if (pageMeta.triCount != null && pageMeta.triCount !== triCount) {
      throw new Error(`decodeDagPage: triCount mismatch (${triCount} vs ${pageMeta.triCount})`);
    }
    if (pageMeta.clusterCount != null && pageMeta.clusterCount !== clusterCount) {
      throw new Error(`decodeDagPage: clusterCount mismatch (${clusterCount} vs ${pageMeta.clusterCount})`);
    }
  }

  const maxDecompressed = opts.maxDecompressedBytes ?? DEFAULT_MAX_DECOMPRESSED_BYTES;
  const fixedMinBytes = vertCount * 16 + triCount * ((flags & 1) ? 4 : 3) + clusterCount * DESC_WORDS * 4 + ((flags & 2) ? clusterCount * 16 : 0);
  if (!Number.isSafeInteger(fixedMinBytes) || fixedMinBytes > maxDecompressed || expectedFilteredBytes > maxDecompressed) {
    throw new RangeError(`decodeDagPage: declared payload size exceeds maxDecompressedBytes (${maxDecompressed})`);
  }
  if (expectedFilteredBytes < fixedMinBytes) {
    throw new Error(`decodeDagPage: invalid filtered byte count (${expectedFilteredBytes} < ${fixedMinBytes})`);
  }

  const payloadView = bytes.subarray(CHUNK_HEADER_BYTES);
  const actualChecksum = fnv1a32Bytes(payloadView, 0, payloadView.byteLength);
  if (actualChecksum !== expectedChecksum) {
    throw new Error(`decodeDagPage: checksum mismatch (got 0x${actualChecksum.toString(16)}, expected 0x${expectedChecksum.toString(16)})`);
  }

  const filtered = await decompressContainer(payloadView, codecId, Math.max(expectedFilteredBytes, 1), opts);
  if (filtered.byteLength !== expectedFilteredBytes) {
    throw new Error(`decodeDagPage: decompressed length mismatch (${filtered.byteLength} vs expected ${expectedFilteredBytes})`);
  }

  const decoded = decodeFilteredPayload(filtered, vertCount, meshletVertCount, triCount, clusterCount, flags);
  return { pageId, ...decoded };
}

// ============================================================================
// DAG Group Normalization & Group-Atomic Page Partitioning
// ============================================================================

function normalizeAssetGroups(asset, descriptors, descF32, clusterCount) {
  const groups = [];
  const byId = new Map();

  if (Array.isArray(asset.groups) && asset.groups.length > 0) {
    for (let i = 0; i < asset.groups.length; i++) {
      const g = asset.groups[i];
      const gid = g.groupId ?? i;
      const clusterIndices = [];
      if (g.clusterStart != null && g.clusterCount != null && g.clusterStart + g.clusterCount <= clusterCount) {
        for (let c = g.clusterStart; c < g.clusterStart + g.clusterCount; c++) clusterIndices.push(c);
      }
      const norm = {
        groupId: gid,
        lodLevel: g.lodLevel ?? (clusterIndices.length ? ((descriptors[clusterIndices[0] * DESC_WORDS + 16] >>> 16) & 0xff) : 0),
        sphere: g.sphere ? [g.sphere[0], g.sphere[1], g.sphere[2], g.sphere[3]] : [0, 0, 0, 1e-5],
        parentSphere: null,
        minError: g.minError ?? 0,
        maxParentError: g.maxParentError ?? 1e9,
        parentGroupId: g.parentGroupId != null ? g.parentGroupId : null,
        clusterIndices,
      };
      groups.push(norm);
      byId.set(gid, norm);
    }

    // Backfill any clusters if group.clusterStart was omitted
    const covered = new Uint8Array(clusterCount);
    for (const g of groups) {
      for (const c of g.clusterIndices) covered[c] = 1;
    }
    for (let c = 0; c < clusterCount; c++) {
      if (covered[c]) continue;
      const gid = descriptors[c * DESC_WORDS + 17];
      let g = byId.get(gid);
      if (!g) {
        const b = c * DESC_WORDS;
        g = {
          groupId: gid,
          lodLevel: (descriptors[b + 16] >>> 16) & 0xff,
          sphere: [descF32[b], descF32[b + 1], descF32[b + 2], descF32[b + 3]],
          parentSphere: [descF32[b + 4], descF32[b + 5], descF32[b + 6], descF32[b + 7]],
          minError: descF32[b + 12],
          maxParentError: descF32[b + 13],
          parentGroupId: null,
          clusterIndices: [],
        };
        groups.push(g);
        byId.set(gid, g);
      }
      g.clusterIndices.push(c);
    }
  } else {
    for (let c = 0; c < clusterCount; c++) {
      const b = c * DESC_WORDS;
      const gid = descriptors[b + 17];
      let g = byId.get(gid);
      if (!g) {
        g = {
          groupId: gid,
          lodLevel: (descriptors[b + 16] >>> 16) & 0xff,
          sphere: null,
          parentSphere: [descF32[b + 4], descF32[b + 5], descF32[b + 6], descF32[b + 7]],
          minError: Infinity,
          maxParentError: 0,
          parentGroupId: null,
          clusterIndices: [],
          spheresTmp: [],
        };
        groups.push(g);
        byId.set(gid, g);
      }
      g.clusterIndices.push(c);
      g.spheresTmp.push([descF32[b], descF32[b + 1], descF32[b + 2], descF32[b + 3]]);
      const se = descF32[b + 12];
      const pe = descF32[b + 13];
      if (se < g.minError) g.minError = se;
      if (pe > g.maxParentError) g.maxParentError = pe;
    }
    for (const g of groups) {
      g.sphere = mergeSpheres(g.spheresTmp);
      if (!Number.isFinite(g.minError)) g.minError = 0;
      delete g.spheresTmp;
    }
  }

  // Fill parentSphere & infer missing parentGroupId from coarser LOD groups
  let maxLod = 0;
  const byLod = new Map();
  for (const g of groups) {
    if (!g.clusterIndices.length) continue;
    if (g.lodLevel > maxLod) maxLod = g.lodLevel;
    if (!g.parentSphere) {
      const b = g.clusterIndices[0] * DESC_WORDS;
      g.parentSphere = [descF32[b + 4], descF32[b + 5], descF32[b + 6], descF32[b + 7]];
    }
    let arr = byLod.get(g.lodLevel);
    if (!arr) { arr = []; byLod.set(g.lodLevel, arr); }
    arr.push(g);
  }

  const sortedLods = [...byLod.keys()].sort((a, b) => a - b);
  for (const g of groups) {
    if (g.lodLevel >= maxLod) {
      g.parentGroupId = -1;
      continue;
    }
    if (g.parentGroupId != null && byId.has(g.parentGroupId) && g.parentGroupId !== g.groupId) {
      continue;
    }
    // Find nearest coarser level > g.lodLevel
    let coarser = null;
    for (let li = 0; li < sortedLods.length; li++) {
      if (sortedLods[li] > g.lodLevel) {
        coarser = byLod.get(sortedLods[li]);
        break;
      }
    }
    if (!coarser || !coarser.length) {
      g.parentGroupId = -1;
      continue;
    }
    const targetSp = g.parentSphere ?? g.sphere;
    const targetErr = g.maxParentError;
    let bestG = coarser[0];
    let bestScore = Infinity;
    for (let i = 0; i < coarser.length; i++) {
      const cand = coarser[i];
      // Check individual clusters in cand for exact sphere/error match (matching buildMeshletDagJs/WASM)
      let minDist = Math.hypot(
        cand.sphere[0] - targetSp[0],
        cand.sphere[1] - targetSp[1],
        cand.sphere[2] - targetSp[2],
      );
      let errBonus = 1;
      for (let k = 0; k < cand.clusterIndices.length; k++) {
        const ci = cand.clusterIndices[k];
        const b = ci * DESC_WORDS;
        const lx = asset.lodSpheres?.length >= clusterCount * 4 ? asset.lodSpheres[ci * 4] : descF32[b];
        const ly = asset.lodSpheres?.length >= clusterCount * 4 ? asset.lodSpheres[ci * 4 + 1] : descF32[b + 1];
        const lz = asset.lodSpheres?.length >= clusterCount * 4 ? asset.lodSpheres[ci * 4 + 2] : descF32[b + 2];
        const cd = Math.hypot(lx - targetSp[0], ly - targetSp[1], lz - targetSp[2]);
        const ce = descF32[b + 12];
        const errMatch = Math.abs(ce - targetErr) <= Math.max(1e-5, Math.abs(targetErr) * 1e-4);
        if (cd < minDist) minDist = cd;
        if (errMatch && cd < 1e-3) { errBonus = 0; minDist = cd; break; }
      }
      const score = minDist + errBonus * 0.01;
      if (score < bestScore) { bestScore = score; bestG = cand; }
    }
    g.parentGroupId = bestG.groupId;
  }

  return { groups: groups.filter((g) => g.clusterIndices.length > 0), maxLod, byLod };
}

function estimateGroupRawBytes(group, meshletVerts, descriptors) {
  const seen = new Set();
  let mvCnt = 0;
  let triCnt = 0;
  for (let i = 0; i < group.clusterIndices.length; i++) {
    const b = group.clusterIndices[i] * DESC_WORDS;
    const vOff = descriptors[b + 14];
    const packed = descriptors[b + 16];
    const vCnt = packed & 0xff;
    const tCnt = (packed >>> 8) & 0xff;
    mvCnt += vCnt;
    triCnt += tCnt;
    for (let k = 0; k < vCnt; k++) seen.add(meshletVerts[vOff + k]);
  }
  return seen.size * 16 + mvCnt * 4 + triCnt * 4 + group.clusterIndices.length * DESC_WORDS * 4;
}

function findPageLca(pagesMeta, a, b) {
  if (a === b) return a;
  let x = a, y = b;
  const anc = new Set();
  while (x >= 0) {
    anc.add(x);
    const p = pagesMeta[x]?.parentPageId ?? -1;
    if (p < 0 || p === x) break;
    x = p;
  }
  while (y >= 0) {
    if (anc.has(y)) return y;
    const p = pagesMeta[y]?.parentPageId ?? -1;
    if (p < 0 || p === y) break;
    y = p;
  }
  return 0;
}

function packPageGeometry(pageId, pageGroups, quantVerts, meshletVerts, meshletTris, descriptors, lodSpheres = null) {
  const globalToLocal = new Map();
  let pageMeshletVertCount = 0;
  let pageTriCount = 0;
  let pageClusterCount = 0;

  for (let gi = 0; gi < pageGroups.length; gi++) {
    const cList = pageGroups[gi].clusterIndices;
    for (let ci = 0; ci < cList.length; ci++) {
      const b = cList[ci] * DESC_WORDS;
      const vOff = descriptors[b + 14];
      const packed = descriptors[b + 16];
      const vCnt = packed & 0xff;
      const tCnt = (packed >>> 8) & 0xff;
      for (let k = 0; k < vCnt; k++) {
        const gv = meshletVerts[vOff + k];
        if (!globalToLocal.has(gv)) globalToLocal.set(gv, globalToLocal.size);
      }
      pageMeshletVertCount += vCnt;
      pageTriCount += tCnt;
      pageClusterCount++;
    }
  }

  const pageVertCount = globalToLocal.size;
  const pageQuantVerts = new Uint32Array(pageVertCount * QVERT_WORDS);
  for (const [gv, lv] of globalToLocal) {
    const src = gv * QVERT_WORDS;
    const dst = lv * QVERT_WORDS;
    pageQuantVerts[dst] = quantVerts[src];
    pageQuantVerts[dst + 1] = quantVerts[src + 1];
    pageQuantVerts[dst + 2] = quantVerts[src + 2];
    pageQuantVerts[dst + 3] = quantVerts[src + 3];
  }

  const pageMeshletVerts = new Uint32Array(pageMeshletVertCount);
  const pageMeshletTris = new Uint32Array(pageTriCount);
  const pageDescriptors = new Uint32Array(pageClusterCount * DESC_WORDS);
  const pageLodSpheres = lodSpheres ? new Float32Array(pageClusterCount * 4) : null;

  let mvCursor = 0;
  let triCursor = 0;
  let localCluster = 0;
  for (let gi = 0; gi < pageGroups.length; gi++) {
    const cList = pageGroups[gi].clusterIndices;
    for (let ci = 0; ci < cList.length; ci++) {
      const srcBase = cList[ci] * DESC_WORDS;
      const dstBase = localCluster * DESC_WORDS;
      const vOff = descriptors[srcBase + 14];
      const tOff = descriptors[srcBase + 15];
      const packed = descriptors[srcBase + 16];
      const vCnt = packed & 0xff;
      const tCnt = (packed >>> 8) & 0xff;

      const localVOff = mvCursor;
      for (let k = 0; k < vCnt; k++) {
        pageMeshletVerts[mvCursor++] = globalToLocal.get(meshletVerts[vOff + k]);
      }
      const localTOff = triCursor;
      for (let t = 0; t < tCnt; t++) {
        pageMeshletTris[triCursor++] = meshletTris[tOff + t];
      }
      for (let w = 0; w < DESC_WORDS; w++) {
        pageDescriptors[dstBase + w] = descriptors[srcBase + w];
      }
      pageDescriptors[dstBase + 14] = localVOff >>> 0;
      pageDescriptors[dstBase + 15] = localTOff >>> 0;
      pageDescriptors[dstBase + 18] = pageId >>> 0;
      if (pageLodSpheres) {
        const lsSrc = cList[ci] * 4, lsDst = localCluster * 4;
        pageLodSpheres[lsDst] = lodSpheres[lsSrc];
        pageLodSpheres[lsDst + 1] = lodSpheres[lsSrc + 1];
        pageLodSpheres[lsDst + 2] = lodSpheres[lsSrc + 2];
        pageLodSpheres[lsDst + 3] = lodSpheres[lsSrc + 3];
      }
      localCluster++;
    }
  }

  return pageLodSpheres
    ? { pageId, quantVerts: pageQuantVerts, meshletVerts: pageMeshletVerts, meshletTris: pageMeshletTris, descriptors: pageDescriptors, lodSpheres: pageLodSpheres }
    : { pageId, quantVerts: pageQuantVerts, meshletVerts: pageMeshletVerts, meshletTris: pageMeshletTris, descriptors: pageDescriptors };
}

/**
 * Partition a CLOD DAG asset into group-atomic quantized streaming pages (~64-128 KB default),
 * placing all coarsest root-level groups into page 0 (`rootPageId = 0`) and compressing each page
 * with lossless delta/zigzag + planar filtering wrapped in `deflate-raw` or `gzip`.
 *
 * @param {object} asset - CLOD asset from `buildMeshletHierarchy` or `buildMeshletDagWasm`
 * @param {object} [opts]
 * @returns {Promise<{ manifest: object, pagesBlob: Uint8Array, rootPageData: object, stats: object }>}
 */
export async function buildDagPages(asset, opts = {}) {
  if (!asset || typeof asset !== 'object') {
    throw new TypeError('buildDagPages requires a CLOD meshlet asset');
  }
  const q = asset.quantized ?? asset;
  const quantVerts = q.quantVerts;
  const meshletVerts = q.meshletVerts;
  const meshletTris = q.meshletTris;
  const descriptors = asset.clodDescriptors ?? asset.descriptors ?? asset.meshletDescriptorsU32;
  if (!(quantVerts instanceof Uint32Array) || !(meshletVerts instanceof Uint32Array) ||
      !(meshletTris instanceof Uint32Array) || !(descriptors instanceof Uint32Array)) {
    throw new TypeError('buildDagPages requires Uint32Array quantized buffers (quantVerts, meshletVerts, meshletTris, clodDescriptors/descriptors)');
  }
  if (descriptors.length === 0 || descriptors.length % DESC_WORDS !== 0) {
    throw new RangeError(`buildDagPages: descriptors length ${descriptors.length} must be a non-zero multiple of ${DESC_WORDS}`);
  }

  const clusterCount = (descriptors.length / DESC_WORDS) | 0;
  const descF32 = new Float32Array(descriptors.buffer, descriptors.byteOffset, descriptors.length);
  const boundsMin = q.boundsMin ?? asset.boundsMin ?? asset.bounds?.min ?? [0, 0, 0];
  const boundsExtent = Math.max(q.boundsExtent ?? asset.boundsExtent ?? 1, 1e-6);
  const invExt = 1 / boundsExtent;

  const targetPageBytes = Math.max(256, (opts.targetPageBytes ?? 96 * 1024) | 0);
  const codecInfo = resolveCompressionFormat(opts.compression ?? opts.codec ?? 'deflate-raw');
  const contentHash = (typeof asset.contentHash === 'string' && asset.contentHash.length > 0)
    ? asset.contentHash
    : hashAssetContent(quantVerts, meshletVerts, meshletTris, descriptors);

  const { groups, byLod } = normalizeAssetGroups(asset, descriptors, descF32, clusterCount);
  if (!groups.length) throw new RangeError('buildDagPages: asset contains no valid cluster groups');

  const descLods = [...byLod.keys()].sort((a, b) => b - a); // coarsest -> finest
  const groupEstBytes = new Map();
  for (const g of groups) {
    groupEstBytes.set(g.groupId, estimateGroupRawBytes(g, meshletVerts, descriptors));
  }

  const pageAssignments = []; // { groups, lodLevel, parentPageId }
  const groupToPage = new Map();

  const pushPage = (grpList, lodLevel, parentPageId) => {
    const pid = pageAssignments.length;
    pageAssignments.push({ groups: grpList, lodLevel, parentPageId });
    for (let i = 0; i < grpList.length; i++) groupToPage.set(grpList[i].groupId, pid);
    return pid;
  };

  // Coarsest level -> Page 0 (rootPageId = 0)
  const coarsestLod = descLods[0];
  const coarsestGroups = byLod.get(coarsestLod).slice().sort((a, b) => (
    morton3D10(a.sphere[0], a.sphere[1], a.sphere[2], boundsMin, invExt) -
    morton3D10(b.sphere[0], b.sphere[1], b.sphere[2], boundsMin, invExt)
  ));

  if (descLods.length > 1) {
    // Multi-LOD DAG: place entire coarsest level into page 0 so frame 0 has a 100% complete coarse mesh
    pushPage(coarsestGroups, coarsestLod, -1);
  } else {
    // Single-LOD asset: chunk by targetPageBytes; page 0 is root and subsequent pages fall back to page 0
    let cur = [], curBytes = 0;
    for (let i = 0; i < coarsestGroups.length; i++) {
      const g = coarsestGroups[i];
      const gb = groupEstBytes.get(g.groupId);
      if (cur.length > 0 && curBytes + gb > targetPageBytes) {
        pushPage(cur, coarsestLod, pageAssignments.length === 0 ? -1 : 0);
        cur = []; curBytes = 0;
      }
      cur.push(g);
      curBytes += gb;
    }
    if (cur.length > 0) pushPage(cur, coarsestLod, pageAssignments.length === 0 ? -1 : 0);
  }

  // Finer levels (coarser-to-finer ensures parentPageId < id strictly!)
  for (let li = 1; li < descLods.length; li++) {
    const lod = descLods[li];
    const lvlGroups = byLod.get(lod).map((g) => ({
      group: g,
      parentPage: groupToPage.get(g.parentGroupId) ?? 0,
      morton: morton3D10(g.sphere[0], g.sphere[1], g.sphere[2], boundsMin, invExt),
      estBytes: groupEstBytes.get(g.groupId),
    }));
    lvlGroups.sort((a, b) => (
      (a.parentPage - b.parentPage) || (a.morton - b.morton) || (a.group.groupId - b.group.groupId)
    ));

    let cur = [];
    let curBytes = 0;
    let curParent = -1;
    const flush = () => {
      if (!cur.length) return;
      let parentPage = cur[0].parentPage;
      for (let k = 1; k < cur.length; k++) {
        if (cur[k].parentPage !== parentPage) {
          parentPage = findPageLca(pageAssignments, parentPage, cur[k].parentPage);
        }
      }
      pushPage(cur.map((x) => x.group), lod, parentPage);
      cur = [];
      curBytes = 0;
      curParent = -1;
    };

    for (let i = 0; i < lvlGroups.length; i++) {
      const item = lvlGroups[i];
      const parentChanged = cur.length > 0 && item.parentPage !== curParent;
      if (cur.length > 0 && (curBytes + item.estBytes > targetPageBytes || (parentChanged && curBytes >= targetPageBytes * 0.45))) {
        flush();
      }
      if (cur.length === 0) curParent = item.parentPage;
      cur.push(item);
      curBytes += item.estBytes;
    }
    flush();
  }

  // Pack, encode, and assemble contiguous pagesBlob + manifest
  const encodedChunks = new Array(pageAssignments.length);
  const manifestPages = new Array(pageAssignments.length);
  let rootPageData = null;
  let byteCursor = 0;
  let clusterCursor = 0;
  let totalRawBytes = 0;
  let totalCompressedBytes = 0;

  const assetLodSpheres = asset.lodSpheres?.length === clusterCount * 4
    ? (asset.lodSpheres instanceof Float32Array ? asset.lodSpheres : new Float32Array(asset.lodSpheres))
    : null;
  for (let pid = 0; pid < pageAssignments.length; pid++) {
    const { groups: pGroups, lodLevel, parentPageId } = pageAssignments[pid];
    const pageData = packPageGeometry(pid, pGroups, quantVerts, meshletVerts, meshletTris, descriptors, assetLodSpheres);
    if (pid === 0) rootPageData = pageData;

    const rawBytes = pageData.quantVerts.byteLength + pageData.meshletVerts.byteLength +
      pageData.meshletTris.byteLength + pageData.descriptors.byteLength + (pageData.lodSpheres?.byteLength ?? 0);
    const chunk = await encodeDagPageChunk(pid, pageData, codecInfo, opts);
    encodedChunks[pid] = chunk;

    const pSpheres = pGroups.map((g) => g.sphere);
    let minError = Infinity;
    let maxParentError = 0;
    for (let i = 0; i < pGroups.length; i++) {
      if (pGroups[i].minError < minError) minError = pGroups[i].minError;
      if (pGroups[i].maxParentError > maxParentError) maxParentError = pGroups[i].maxParentError;
    }
    const pClusterCount = (pageData.descriptors.length / DESC_WORDS) | 0;

    manifestPages[pid] = {
      id: pid,
      byteOffset: byteCursor,
      byteLength: chunk.byteLength,
      uncompressedBytes: rawBytes,
      lodLevel,
      parentPageId,
      groupIds: pGroups.map((g) => g.groupId),
      clusterStart: clusterCursor,
      clusterCount: pClusterCount,
      vertCount: pageData.quantVerts.length >>> 2,
      meshletVertCount: pageData.meshletVerts.length,
      triCount: pageData.meshletTris.length,
      sphere: mergeSpheres(pSpheres),
      minError: Number.isFinite(minError) ? minError : 0,
      maxParentError,
    };

    byteCursor += chunk.byteLength;
    clusterCursor += pClusterCount;
    totalRawBytes += rawBytes;
    totalCompressedBytes += chunk.byteLength;
  }

  const pagesBlob = concatUint8Arrays(encodedChunks, byteCursor);
  const compressionRatio = totalRawBytes > 0 ? totalCompressedBytes / totalRawBytes : 1;
  const avgPageBytes = pageAssignments.length > 0 ? Math.round(totalCompressedBytes / pageAssignments.length) : 0;

  const manifest = {
    magic: DAG_PAGE_MAGIC,
    version: DAG_PAGE_VERSION,
    contentHash,
    codec: codecInfo.label,
    rootPageId: 0,
    pageCount: manifestPages.length,
    boundsMin: [boundsMin[0], boundsMin[1], boundsMin[2]],
    boundsExtent,
    totalClusters: clusterCursor,
    totalGroups: groups.length,
    totalBlobBytes: pagesBlob.byteLength,
    pages: manifestPages,
    requiredServerHeaders: { ...REQUIRED_STREAM_SERVER_HEADERS },
  };

  return {
    manifest,
    pagesBlob,
    rootPageData,
    stats: {
      pageCount: manifestPages.length,
      rawBytes: totalRawBytes,
      compressedBytes: totalCompressedBytes,
      compressionRatio,
      avgPageBytes,
    },
  };
}

// ============================================================================
// Multi-Slab GPU Storage Pool with Strict VRAM Cap, Hierarchy LRU & Defrag
// ============================================================================

function packPagePayloadForSlab(payload) {
  if (payload instanceof Uint8Array) {
    const total = align16(Math.max(16, payload.byteLength));
    const buf = new Uint8Array(total);
    buf.set(payload, 0);
    return {
      bytes: buf,
      byteLength: total,
      vertRel: 0,
      meshletVertRel: 0,
      triRel: 0,
      descRel: 0,
    };
  }
  const qv = payload.quantVerts;
  const mv = payload.meshletVerts;
  const mt = payload.meshletTris;
  const ds = payload.descriptors;
  if (!(qv instanceof Uint32Array) || !(mv instanceof Uint32Array) ||
      !(mt instanceof Uint32Array) || !(ds instanceof Uint32Array)) {
    throw new TypeError('MultiSlabPool.allocate expects decoded page buffers or Uint8Array');
  }
  const qvLen = align16(qv.byteLength);
  const mvLen = align16(mv.byteLength);
  const mtLen = align16(mt.byteLength);
  const dsLen = align16(ds.byteLength);
  const total = Math.max(16, qvLen + mvLen + mtLen + dsLen);
  const buf = new Uint8Array(total);
  buf.set(new Uint8Array(qv.buffer, qv.byteOffset, qv.byteLength), 0);
  buf.set(new Uint8Array(mv.buffer, mv.byteOffset, mv.byteLength), qvLen);
  buf.set(new Uint8Array(mt.buffer, mt.byteOffset, mt.byteLength), qvLen + mvLen);
  buf.set(new Uint8Array(ds.buffer, ds.byteOffset, ds.byteLength), qvLen + mvLen + mtLen);
  return {
    bytes: buf,
    byteLength: total,
    vertRel: 0,
    meshletVertRel: qvLen,
    triRel: qvLen + mvLen,
    descRel: qvLen + mvLen + mtLen,
  };
}

/**
 * Multi-slab GPU/CPU storage buffer pool enforcing a strict VRAM budget (`maxStreamBytes`),
 * `<= 128 MiB` per-slab limit, free-list coalescing, slab defragmentation, and
 * hierarchy-aware LRU eviction (never evicts pinned pages or ancestors of resident pages).
 */
export class MultiSlabPool {
  #device;
  #queue;
  #keepCpuShadow;
  #maxStreamBytes;
  #maxSlabBytes;
  #defaultSlabBytes;
  #defragThreshold;
  #rootPageId;
  #getParentPageId;
  #onEvict;
  #onRelocate;
  #slabs = [];
  #allocations = new Map(); // pageId -> alloc record
  #residentDescendants = new Map(); // ancestorPageId -> Set<residentDescendantPageId>
  #totalCapacityBytes = 0;
  #usedBytes = 0;
  #peakUsedBytes = 0;
  #evictionCount = 0;
  #defragCount = 0;
  #defragMovedBytes = 0;
  #coalesceCount = 0;
  #disposed = false;

  constructor(opts = {}) {
    const isMobile = Boolean(opts.isMobile);
    const defaultBudget = isMobile ? DEFAULT_MAX_STREAM_BYTES_MOBILE : DEFAULT_MAX_STREAM_BYTES_DESKTOP;
    const rawBudget = opts.maxStreamBytes ?? defaultBudget;
    if (!Number.isFinite(rawBudget) || rawBudget < 256) {
      throw new RangeError(`MultiSlabPool: maxStreamBytes must be >= 256 (got ${rawBudget})`);
    }
    this.#device = opts.device ?? null;
    this.#queue = opts.queue ?? this.#device?.queue ?? null;
    this.#keepCpuShadow = opts.keepCpuShadow ?? !this.#device;
    this.#maxStreamBytes = Math.floor(rawBudget / 16) * 16;

    const deviceLimit = this.#device?.limits?.maxStorageBufferBindingSize ?? MAX_SLAB_BYTES;
    const hardSlabCap = Math.min(MAX_SLAB_BYTES, deviceLimit, this.#maxStreamBytes);
    const reqMaxSlab = opts.maxSlabBytes != null ? Math.min(opts.maxSlabBytes, hardSlabCap) : hardSlabCap;
    this.#maxSlabBytes = Math.max(256, Math.floor(reqMaxSlab / 16) * 16);

    const autoSlab = this.#maxStreamBytes <= 256 * 1024
      ? Math.max(256, Math.floor(this.#maxStreamBytes / 2 / 16) * 16)
      : Math.min(16 * 1024 * 1024, Math.floor(this.#maxStreamBytes / 4 / 16) * 16);
    const reqSlab = opts.slabBytes ?? autoSlab;
    this.#defaultSlabBytes = Math.max(256, Math.min(this.#maxSlabBytes, Math.floor(reqSlab / 16) * 16));

    this.#defragThreshold = opts.defragThreshold ?? 0.35;
    this.#rootPageId = opts.rootPageId ?? 0;
    this.#getParentPageId = typeof opts.getParentPageId === 'function' ? opts.getParentPageId : null;
    this.#onEvict = opts.onEvict ?? null;
    this.#onRelocate = opts.onRelocate ?? null;
  }

  get maxStreamBytes() { return this.#maxStreamBytes; }
  get maxSlabBytes() { return this.#maxSlabBytes; }
  get usedBytes() { return this.#usedBytes; }
  get totalCapacityBytes() { return this.#totalCapacityBytes; }
  get slabCount() { return this.#slabs.length; }
  get disposed() { return this.#disposed; }

  getSlabs() {
    return this.#slabs.map((s) => ({
      index: s.index,
      capacityBytes: s.capacityBytes,
      usedBytes: s.usedBytes,
      freeBytes: s.freeBytes,
      freeBlockCount: s.freeList.length,
      gpuBuffer: s.gpuBuffer,
    }));
  }

  has(pageId) {
    return this.#allocations.has(pageId);
  }

  getAllocation(pageId) {
    return this.#allocations.get(pageId) ?? null;
  }

  readPageBytes(pageId) {
    const a = this.#allocations.get(pageId);
    if (!a) return null;
    const slab = this.#slabs[a.slabIndex];
    if (!slab?.cpuBuffer) return null;
    return slab.cpuBuffer.slice(a.byteOffset, a.byteOffset + a.byteLength);
  }

  pin(pageId) {
    const a = this.#allocations.get(pageId);
    if (a) a.pinned = true;
  }

  unpin(pageId) {
    if (pageId === this.#rootPageId) return; // root page 0 is permanently pinned
    const a = this.#allocations.get(pageId);
    if (a) a.pinned = false;
  }

  #resolveParent(pageId, fallbackParent = -1) {
    if (pageId === this.#rootPageId || pageId < 0) return -1;
    if (this.#getParentPageId) return this.#getParentPageId(pageId);
    const a = this.#allocations.get(pageId);
    return a ? a.parentPageId : fallbackParent;
  }

  touch(pageId, frameIndex) {
    let cur = pageId;
    const seen = new Set();
    while (cur >= 0 && !seen.has(cur)) {
      seen.add(cur);
      const a = this.#allocations.get(cur);
      if (a && frameIndex > a.lastUsedFrame) a.lastUsedFrame = frameIndex;
      const parent = this.#resolveParent(cur, a?.parentPageId ?? -1);
      if (parent < 0 || parent === cur) break;
      cur = parent;
    }
  }

  #createSlab(minBytes) {
    const remaining = this.#maxStreamBytes - this.#totalCapacityBytes;
    if (remaining < minBytes || minBytes > this.#maxSlabBytes) return null;
    const capacity = Math.min(remaining, this.#maxSlabBytes, Math.max(this.#defaultSlabBytes, align16(minBytes)));
    const idx = this.#slabs.length;
    let gpuBuffer = null;
    if (this.#device) {
      gpuBuffer = this.#device.createBuffer({
        label: `g4-dag-slab-${idx}`,
        size: capacity,
        usage: GPU_BUF_STORAGE | GPU_BUF_COPY_DST | GPU_BUF_COPY_SRC,
      });
    }
    const slab = {
      index: idx,
      capacityBytes: capacity,
      usedBytes: 0,
      freeBytes: capacity,
      gpuBuffer,
      cpuBuffer: this.#keepCpuShadow ? new Uint8Array(capacity) : null,
      freeList: [{ offset: 0, size: capacity }],
    };
    this.#slabs.push(slab);
    this.#totalCapacityBytes += capacity;
    return slab;
  }

  #findFitInSlab(slab, size) {
    // Best-fit search minimizes fragmentation across heterogeneous page sizes
    let bestIdx = -1;
    let bestSize = Infinity;
    const fl = slab.freeList;
    for (let i = 0; i < fl.length; i++) {
      const s = fl[i].size;
      if (s >= size && s < bestSize) {
        bestSize = s;
        bestIdx = i;
        if (s === size) break;
      }
    }
    return bestIdx;
  }

  #insertAndCoalesceFree(slab, offset, size) {
    const fl = slab.freeList;
    let ins = 0;
    while (ins < fl.length && fl[ins].offset < offset) ins++;
    fl.splice(ins, 0, { offset, size });

    // Coalesce with next block
    if (ins + 1 < fl.length && fl[ins].offset + fl[ins].size === fl[ins + 1].offset) {
      fl[ins].size += fl[ins + 1].size;
      fl.splice(ins + 1, 1);
      this.#coalesceCount++;
    }
    // Coalesce with previous block
    if (ins > 0 && fl[ins - 1].offset + fl[ins - 1].size === fl[ins].offset) {
      fl[ins - 1].size += fl[ins].size;
      fl.splice(ins, 1);
      this.#coalesceCount++;
    }
  }

  getSlabFragmentation(slabIndex) {
    const slab = this.#slabs[slabIndex];
    if (!slab || slab.freeBytes <= 0 || slab.freeList.length <= 1) return 0;
    let largest = 0;
    for (let i = 0; i < slab.freeList.length; i++) {
      if (slab.freeList[i].size > largest) largest = slab.freeList[i].size;
    }
    return 1 - largest / slab.freeBytes;
  }

  getFragmentation() {
    let totalFree = 0;
    let weighted = 0;
    for (let i = 0; i < this.#slabs.length; i++) {
      const s = this.#slabs[i];
      if (s.freeBytes > 0) {
        totalFree += s.freeBytes;
        weighted += this.getSlabFragmentation(i) * s.freeBytes;
      }
    }
    return totalFree > 0 ? weighted / totalFree : 0;
  }

  defragmentSlab(slabIndex) {
    const slab = this.#slabs[slabIndex];
    if (!slab || this.#disposed) return false;
    const live = [];
    for (const a of this.#allocations.values()) {
      if (a.slabIndex === slabIndex) live.push(a);
    }
    live.sort((a, b) => a.byteOffset - b.byteOffset);

    let needsMove = false;
    let cursorCheck = 0;
    for (let i = 0; i < live.length; i++) {
      if (live[i].byteOffset !== cursorCheck) { needsMove = true; break; }
      cursorCheck += live[i].byteLength;
    }
    if (!needsMove) {
      slab.freeList = cursorCheck < slab.capacityBytes
        ? [{ offset: cursorCheck, size: slab.capacityBytes - cursorCheck }]
        : [];
      return false;
    }

    let packedSize = 0;
    for (let i = 0; i < live.length; i++) packedSize += live[i].byteLength;

    // WebGPU forbids copyBufferToBuffer with source === destination, so compact via a temp staging buffer
    let movedBytes = 0;
    if (this.#device && this.#queue && slab.gpuBuffer && packedSize > 0) {
      const scratch = this.#device.createBuffer({
        label: `g4-defrag-scratch-${slabIndex}`,
        size: packedSize,
        usage: GPU_BUF_COPY_SRC | GPU_BUF_COPY_DST,
      });
      const enc = this.#device.createCommandEncoder();
      let dstOff = 0;
      for (let i = 0; i < live.length; i++) {
        enc.copyBufferToBuffer(slab.gpuBuffer, live[i].byteOffset, scratch, dstOff, live[i].byteLength);
        if (live[i].byteOffset !== dstOff) movedBytes += live[i].byteLength;
        dstOff += live[i].byteLength;
      }
      enc.copyBufferToBuffer(scratch, 0, slab.gpuBuffer, 0, packedSize);
      this.#queue.submit([enc.finish()]);
      scratch.destroy();
    }

    let cursor = 0;
    for (let i = 0; i < live.length; i++) {
      const a = live[i];
      const oldOff = a.byteOffset;
      if (oldOff !== cursor) {
        if (slab.cpuBuffer) {
          slab.cpuBuffer.copyWithin(cursor, oldOff, oldOff + a.byteLength);
        }
        if (!this.#device) movedBytes += a.byteLength;
        a.byteOffset = cursor;
        a.vertOffset = (cursor + a.vertRel) >>> 2;
        a.meshletVertOffset = (cursor + a.meshletVertRel) >>> 2;
        a.triOffset = (cursor + a.triRel) >>> 2;
        a.descOffset = (cursor + a.descRel) >>> 2;
        this.#onRelocate?.(a);
      }
      cursor += a.byteLength;
    }

    slab.freeList = cursor < slab.capacityBytes
      ? [{ offset: cursor, size: slab.capacityBytes - cursor }]
      : [];
    slab.usedBytes = cursor;
    slab.freeBytes = slab.capacityBytes - cursor;
    this.#defragCount++;
    this.#defragMovedBytes += movedBytes;
    return true;
  }

  defragment(force = false) {
    let ran = 0;
    for (let i = 0; i < this.#slabs.length; i++) {
      if (force || this.getSlabFragmentation(i) > this.#defragThreshold) {
        if (this.defragmentSlab(i)) ran++;
      }
    }
    return ran;
  }

  #addAncestorLinks(pageId, directParentId) {
    let cur = directParentId;
    const seen = new Set([pageId]);
    while (cur >= 0 && !seen.has(cur)) {
      seen.add(cur);
      let set = this.#residentDescendants.get(cur);
      if (!set) { set = new Set(); this.#residentDescendants.set(cur, set); }
      set.add(pageId);
      const next = this.#resolveParent(cur, -1);
      if (next < 0 || next === cur) break;
      cur = next;
    }
  }

  #removeAncestorLinks(pageId, directParentId) {
    let cur = directParentId;
    const seen = new Set([pageId]);
    while (cur >= 0 && !seen.has(cur)) {
      seen.add(cur);
      const set = this.#residentDescendants.get(cur);
      if (set) {
        set.delete(pageId);
        if (set.size === 0) this.#residentDescendants.delete(cur);
      }
      const next = this.#resolveParent(cur, -1);
      if (next < 0 || next === cur) break;
      cur = next;
    }
  }

  #isEvictable(alloc) {
    if (alloc.pinned || alloc.pageId === this.#rootPageId) return false;
    const desc = this.#residentDescendants.get(alloc.pageId);
    return !desc || desc.size === 0;
  }

  #findEvictionVictim(preferSlabIndex = -1, protectedIds = null) {
    let victim = null;
    for (const a of this.#allocations.values()) {
      if (!this.#isEvictable(a)) continue;
      if (protectedIds?.has(a.pageId)) continue;
      if (preferSlabIndex >= 0 && a.slabIndex !== preferSlabIndex) continue;
      if (
        !victim ||
        a.lastUsedFrame < victim.lastUsedFrame ||
        (a.lastUsedFrame === victim.lastUsedFrame && a.lodLevel < victim.lodLevel) ||
        (a.lastUsedFrame === victim.lastUsedFrame && a.lodLevel === victim.lodLevel && a.pageId > victim.pageId)
      ) {
        victim = a;
      }
    }
    return victim;
  }

  free(pageId, isEviction = false) {
    const a = this.#allocations.get(pageId);
    if (!a) return false;
    const slab = this.#slabs[a.slabIndex];
    this.#allocations.delete(pageId);
    this.#removeAncestorLinks(pageId, a.parentPageId);
    slab.usedBytes -= a.byteLength;
    slab.freeBytes += a.byteLength;
    this.#usedBytes -= a.byteLength;
    this.#insertAndCoalesceFree(slab, a.byteOffset, a.byteLength);
    if (isEviction) {
      this.#evictionCount++;
      this.#onEvict?.(pageId, a);
    }
    if (this.getSlabFragmentation(a.slabIndex) > this.#defragThreshold) {
      this.defragmentSlab(a.slabIndex);
    }
    return true;
  }

  evictOne(preferSlabIndex = -1, protectedIds = null) {
    const victim = this.#findEvictionVictim(preferSlabIndex, protectedIds) ??
      (preferSlabIndex >= 0 ? this.#findEvictionVictim(-1, protectedIds) : null);
    if (!victim) return -1;
    this.free(victim.pageId, true);
    return victim.pageId;
  }

  evictToBudget(targetBytes = this.#maxStreamBytes, protectedIds = null) {
    const evicted = [];
    const cap = Math.max(0, targetBytes);
    while (this.#usedBytes > cap) {
      const pid = this.evictOne(-1, protectedIds);
      if (pid < 0) break;
      evicted.push(pid);
    }
    return evicted;
  }

  #acquireBlock(needBytes, protectedIds = null) {
    if (needBytes > this.#maxStreamBytes || needBytes > this.#maxSlabBytes) {
      throw new RangeError(
        `MultiSlabPool: page size ${needBytes} B exceeds limit (maxSlabBytes=${this.#maxSlabBytes}, maxStreamBytes=${this.#maxStreamBytes})`,
      );
    }

    for (let attempt = 0; attempt < this.#allocations.size + 16; attempt++) {
      // 1. Try existing slabs with a contiguous free block
      for (let i = 0; i < this.#slabs.length; i++) {
        const fitIdx = this.#findFitInSlab(this.#slabs[i], needBytes);
        if (fitIdx >= 0) return { slab: this.#slabs[i], fitIdx };
      }

      // 2. Defragment any slab that has enough total free bytes to satisfy needBytes
      for (let i = 0; i < this.#slabs.length; i++) {
        if (this.#slabs[i].freeBytes >= needBytes) {
          this.defragmentSlab(i);
          const fitIdx = this.#findFitInSlab(this.#slabs[i], needBytes);
          if (fitIdx >= 0) return { slab: this.#slabs[i], fitIdx };
        }
      }

      // 3. Allocate a new slab if budget permits (reclaiming an empty undersized slab if needed)
      if (this.#totalCapacityBytes + needBytes > this.#maxStreamBytes) {
        for (let i = 0; i < this.#slabs.length; i++) {
          const s = this.#slabs[i];
          if (s.usedBytes === 0 && s.capacityBytes > 0 && s.capacityBytes < needBytes) {
            s.gpuBuffer?.destroy?.();
            s.gpuBuffer = null;
            s.cpuBuffer = null;
            s.freeList.length = 0;
            this.#totalCapacityBytes -= s.capacityBytes;
            s.capacityBytes = 0;
            s.freeBytes = 0;
            if (this.#totalCapacityBytes + needBytes <= this.#maxStreamBytes) break;
          }
        }
      }
      if (this.#totalCapacityBytes + needBytes <= this.#maxStreamBytes) {
        const slab = this.#createSlab(needBytes);
        if (slab) {
          const fitIdx = this.#findFitInSlab(slab, needBytes);
          if (fitIdx >= 0) return { slab, fitIdx };
        }
      }

      // 4. Evict coldest unpinned leaf page (preferring the slab with the most free space already)
      let bestSlab = -1;
      let bestPotential = -1;
      for (let i = 0; i < this.#slabs.length; i++) {
        if (this.#slabs[i].capacityBytes >= needBytes && this.#slabs[i].freeBytes > bestPotential) {
          bestPotential = this.#slabs[i].freeBytes;
          bestSlab = i;
        }
      }
      const evicted = this.evictOne(bestSlab, protectedIds);
      if (evicted < 0) break;
    }

    return null;
  }

  allocate(pageId, payload, meta = {}) {
    if (this.#disposed) throw new Error('MultiSlabPool: cannot allocate after dispose()');
    if (this.#allocations.has(pageId)) {
      this.free(pageId, false);
    }

    const packed = packPagePayloadForSlab(payload);
    const needBytes = packed.byteLength;
    const pinned = Boolean(meta.pinned) || pageId === this.#rootPageId;
    const parentPageId = pageId === this.#rootPageId ? -1 : (meta.parentPageId ?? this.#rootPageId);
    const frameIndex = meta.frameIndex ?? 0;
    const lodLevel = meta.lodLevel ?? 0;

    // Protect incoming page's resident ancestors from eviction while making room
    const protectedAncestors = new Set();
    let anc = parentPageId;
    while (anc >= 0 && !protectedAncestors.has(anc)) {
      protectedAncestors.add(anc);
      const next = this.#resolveParent(anc, -1);
      if (next < 0 || next === anc) break;
      anc = next;
    }
    if (parentPageId >= 0) this.touch(parentPageId, frameIndex);

    // Ensure total live bytes stay strictly <= maxStreamBytes
    if (this.#usedBytes + needBytes > this.#maxStreamBytes) {
      this.evictToBudget(Math.max(0, this.#maxStreamBytes - needBytes), protectedAncestors);
    }

    const block = this.#acquireBlock(needBytes, protectedAncestors);
    if (!block) {
      throw new RangeError(
        `MultiSlabPool: out of VRAM budget (${this.#usedBytes}/${this.#maxStreamBytes} B used, need ${needBytes} B; all remaining pages are pinned)`,
      );
    }

    const { slab, fitIdx } = block;
    const freeSlot = slab.freeList[fitIdx];
    const byteOffset = freeSlot.offset;
    if (freeSlot.size === needBytes) {
      slab.freeList.splice(fitIdx, 1);
    } else {
      freeSlot.offset += needBytes;
      freeSlot.size -= needBytes;
    }

    slab.usedBytes += needBytes;
    slab.freeBytes -= needBytes;
    this.#usedBytes += needBytes;
    if (this.#usedBytes > this.#peakUsedBytes) this.#peakUsedBytes = this.#usedBytes;

    if (slab.cpuBuffer) {
      slab.cpuBuffer.set(packed.bytes, byteOffset);
    }
    if (this.#queue && slab.gpuBuffer) {
      this.#queue.writeBuffer(slab.gpuBuffer, byteOffset, packed.bytes, 0, needBytes);
    }

    const alloc = {
      pageId,
      slabIndex: slab.index,
      byteOffset,
      byteLength: needBytes,
      vertRel: packed.vertRel,
      meshletVertRel: packed.meshletVertRel,
      triRel: packed.triRel,
      descRel: packed.descRel,
      vertOffset: (byteOffset + packed.vertRel) >>> 2,
      meshletVertOffset: (byteOffset + packed.meshletVertRel) >>> 2,
      triOffset: (byteOffset + packed.triRel) >>> 2,
      descOffset: (byteOffset + packed.descRel) >>> 2,
      parentPageId,
      lodLevel,
      pinned,
      lastUsedFrame: frameIndex,
    };

    this.#allocations.set(pageId, alloc);
    this.#addAncestorLinks(pageId, parentPageId);
    this.touch(pageId, frameIndex);
    return alloc;
  }

  getStats() {
    return {
      maxStreamBytes: this.#maxStreamBytes,
      maxSlabBytes: this.#maxSlabBytes,
      slabCount: this.#slabs.length,
      totalCapacityBytes: this.#totalCapacityBytes,
      usedBytes: this.#usedBytes,
      freeBytes: this.#totalCapacityBytes - this.#usedBytes,
      peakUsedBytes: this.#peakUsedBytes,
      residentPageCount: this.#allocations.size,
      evictionCount: this.#evictionCount,
      defragCount: this.#defragCount,
      defragMovedBytes: this.#defragMovedBytes,
      coalesceCount: this.#coalesceCount,
      fragmentation: this.getFragmentation(),
      disposed: this.#disposed,
    };
  }

  dispose() {
    if (this.#disposed) return;
    this.#disposed = true;
    for (let i = 0; i < this.#slabs.length; i++) {
      this.#slabs[i].gpuBuffer?.destroy?.();
      this.#slabs[i].gpuBuffer = null;
      this.#slabs[i].cpuBuffer = null;
      this.#slabs[i].freeList.length = 0;
    }
    this.#slabs.length = 0;
    this.#allocations.clear();
    this.#residentDescendants.clear();
    this.#totalCapacityBytes = 0;
    this.#usedBytes = 0;
  }
}

// ============================================================================
// SSR-Safe OPFS Page Cache + Single-Range HTTP Fetcher
// ============================================================================

async function createOpfsAdapter(contentHash) {
  if (typeof globalThis.navigator === 'undefined' || typeof globalThis.navigator?.storage?.getDirectory !== 'function') {
    return null;
  }
  try {
    const root = await globalThis.navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle(`g4mp-${contentHash}`, { create: true });
    return {
      async get(_key, pageId) {
        try {
          const fh = await dir.getFileHandle(`p${pageId}.bin`);
          const file = await fh.getFile();
          return new Uint8Array(await file.arrayBuffer());
        } catch {
          // Cache miss in OPFS directory; caller will fetch from network
          return null;
        }
      },
      async set(_key, bytes, pageId) {
        try {
          const fh = await dir.getFileHandle(`p${pageId}.bin`, { create: true });
          const writable = await fh.createWritable();
          await writable.write(bytes);
          await writable.close();
        } catch {
          // OPFS write blocked or quota full; streaming continues without persistent cache
        }
      },
    };
  } catch {
    // OPFS unavailable in insecure context or restricted origin; run network-only
    return null;
  }
}

function parseContentRangeHeader(headerValue) {
  if (typeof headerValue !== 'string') return null;
  const m = /^\s*bytes\s+(\d+)-(\d+)\/(\d+|\*)\s*$/i.exec(headerValue);
  if (!m) return null;
  return {
    start: Number(m[1]),
    end: Number(m[2]),
    total: m[3] === '*' ? null : Number(m[3]),
  };
}

function coalescePageRanges(pageMetas, maxGapBytes, maxSpanBytes) {
  if (!pageMetas.length) return [];
  const sorted = pageMetas.slice().sort((a, b) => a.byteOffset - b.byteOffset);
  const batches = [];
  let cur = [sorted[0]];
  let spanStart = sorted[0].byteOffset;
  let spanEnd = sorted[0].byteOffset + sorted[0].byteLength - 1;

  for (let i = 1; i < sorted.length; i++) {
    const p = sorted[i];
    const pStart = p.byteOffset;
    const pEnd = pStart + p.byteLength - 1;
    const gap = pStart - (spanEnd + 1);
    const nextSpanLen = pEnd - spanStart + 1;
    if (gap >= 0 && gap <= maxGapBytes && nextSpanLen <= maxSpanBytes) {
      cur.push(p);
      if (pEnd > spanEnd) spanEnd = pEnd;
    } else {
      batches.push({ start: spanStart, end: spanEnd, pages: cur });
      cur = [p];
      spanStart = pStart;
      spanEnd = pEnd;
    }
  }
  batches.push({ start: spanStart, end: spanEnd, pages: cur });
  return batches;
}

// ============================================================================
// DAG Page Streamer (Request Bitmask, Range Coalescing, Async GPU Readback)
// ============================================================================

/**
 * Create a streaming controller for a partitioned CLOD DAG manifest.
 * Supports single CORS-safelisted HTTP Range coalescing, OPFS caching, seamless parent-chain
 * fallback via always-resident root page 0, strict VRAM budgeting (`MultiSlabPool`), and
 * 1-2 frame late double-buffered async GPU request bitmask readback.
 *
 * @param {object} manifest - Manifest produced by `buildDagPages`
 * @param {object} [opts]
 */
export function createDagPageStreamer(manifest, opts = {}) {
  if (!manifest || manifest.magic !== DAG_PAGE_MAGIC || manifest.version !== DAG_PAGE_VERSION || !Array.isArray(manifest.pages)) {
    throw new TypeError('createDagPageStreamer requires a valid G4MP v1 manifest');
  }
  const pages = manifest.pages;
  const pageCount = pages.length;
  if (pageCount === 0) throw new RangeError('createDagPageStreamer: manifest contains 0 pages');

  const rootPageId = manifest.rootPageId ?? 0;
  const device = opts.device ?? null;
  const queue = opts.queue ?? device?.queue ?? null;
  const url = opts.url ?? null;
  const fetchFn = opts.fetch ?? (typeof globalThis.fetch === 'function' ? globalThis.fetch.bind(globalThis) : null);
  const fetchRangeFn = opts.fetchRange ?? null;
  const maxConcurrentFetches = Math.max(1, (opts.maxConcurrentFetches ?? 4) | 0);
  const maxCoalesceGapBytes = Math.max(0, (opts.maxCoalesceGapBytes ?? 16 * 1024) | 0);
  const maxCoalesceBytes = Math.max(4096, (opts.maxCoalesceBytes ?? 512 * 1024) | 0);
  const onWarn = opts.onWarn ?? null;
  const decodeOpts = {
    useNodeZlib: Boolean(opts.useNodeZlib),
    maxDecompressedBytes: opts.maxDecompressedBytes ?? DEFAULT_MAX_DECOMPRESSED_BYTES,
  };

  const maskWords = Math.max(1, (pageCount + 31) >>> 5);
  const pageResidentBits = new Uint32Array(maskWords);
  const pageTable = new Uint32Array(pageCount * PAGE_TABLE_STRIDE);
  for (let p = 0; p < pageCount; p++) pageTable[p * PAGE_TABLE_STRIDE] = NON_RESIDENT_SLAB;

  const warnings = [];
  const emittedWarnKinds = new Set();
  const warn = (kind, message) => {
    warnings.push(message);
    if (!emittedWarnKinds.has(kind)) {
      emittedWarnKinds.add(kind);
      if (onWarn) onWarn(message);
      else if (opts.silentWarnings !== true) console.warn(`[Gelatin/stream] ${message}`);
    }
  };

  const setResidentBit = (pid, isRes) => {
    const w = pid >>> 5;
    const bit = 1 << (pid & 31);
    if (isRes) pageResidentBits[w] = (pageResidentBits[w] | bit) >>> 0;
    else pageResidentBits[w] = (pageResidentBits[w] & ~bit) >>> 0;
  };
  const isBitSet = (pid) => ((pageResidentBits[pid >>> 5] >>> (pid & 31)) & 1) !== 0;

  let gpuTablesDirty = false;
  let gpuResidentBuffer = null;
  let gpuPageTableBuffer = null;

  const writePageTableEntry = (alloc) => {
    const o = alloc.pageId * PAGE_TABLE_STRIDE;
    pageTable[o] = alloc.slabIndex >>> 0;
    pageTable[o + 1] = alloc.vertOffset >>> 0;
    pageTable[o + 2] = alloc.triOffset >>> 0;
    pageTable[o + 3] = alloc.descOffset >>> 0;
    gpuTablesDirty = true;
  };

  const clearPageTableEntry = (pid) => {
    const o = pid * PAGE_TABLE_STRIDE;
    pageTable[o] = NON_RESIDENT_SLAB;
    pageTable[o + 1] = 0;
    pageTable[o + 2] = 0;
    pageTable[o + 3] = 0;
    gpuTablesDirty = true;
  };

  const syncGpuTables = () => {
    if (!device || !queue || !gpuTablesDirty || disposed) return;
    if (!gpuResidentBuffer) {
      gpuResidentBuffer = device.createBuffer({
        label: 'g4-dag-resident-bits',
        size: align4(pageResidentBits.byteLength),
        usage: GPU_BUF_STORAGE | GPU_BUF_COPY_DST,
      });
    }
    if (!gpuPageTableBuffer) {
      gpuPageTableBuffer = device.createBuffer({
        label: 'g4-dag-page-table',
        size: align4(pageTable.byteLength),
        usage: GPU_BUF_STORAGE | GPU_BUF_COPY_DST,
      });
    }
    queue.writeBuffer(gpuResidentBuffer, 0, pageResidentBits);
    queue.writeBuffer(gpuPageTableBuffer, 0, pageTable);
    gpuTablesDirty = false;
  };

  const pool = new MultiSlabPool({
    maxStreamBytes: opts.maxStreamBytes,
    maxSlabBytes: opts.maxSlabBytes,
    slabBytes: opts.slabBytes,
    isMobile: opts.isMobile,
    defragThreshold: opts.defragThreshold,
    device,
    queue,
    keepCpuShadow: opts.keepCpuShadow,
    rootPageId,
    getParentPageId: (pid) => pages[pid]?.parentPageId ?? -1,
    onEvict(evictedPageId) {
      setResidentBit(evictedPageId, false);
      clearPageTableEntry(evictedPageId);
      syncGpuTables();
    },
    onRelocate(alloc) {
      writePageTableEntry(alloc);
      syncGpuTables();
    },
  });

  // Immediately install & pin root page 0 when rootPageData is supplied; otherwise leave
  // root non-resident until fetched & allocated (queued pinned below).
  let disposed = false;
  if (opts.rootPageData) {
    const rootAlloc = pool.allocate(rootPageId, opts.rootPageData, {
      parentPageId: -1,
      lodLevel: pages[rootPageId]?.lodLevel ?? 0,
      pinned: true,
      frameIndex: 0,
    });
    writePageTableEntry(rootAlloc);
    setResidentBit(rootPageId, true);
  }
  gpuTablesDirty = true;
  syncGpuTables();

  // Cache setup: custom adapter, auto-detected OPFS, or disabled (false)
  let cacheAdapterPromise = null;
  if (opts.opfsCache && typeof opts.opfsCache === 'object') {
    cacheAdapterPromise = Promise.resolve(opts.opfsCache);
  } else if (opts.opfsCache !== false) {
    cacheAdapterPromise = createOpfsAdapter(manifest.contentHash ?? 'default');
  }

  // Streaming queue & telemetry
  const pendingQueue = new Set(); // pageIds awaiting fetch dispatch
  const inFlightPages = new Set(); // pageIds currently being fetched/decoded
  const activeBatches = new Set(); // `{ done }` of each batch with work left; `done` is what flushPending() waits for
  const pageFrameHint = new Map(); // pageId -> latest requesting frameIndex
  let currentFrame = 0;
  let cacheHits = 0;
  let cacheMisses = 0;
  let networkFetches = 0;
  let networkBytesFetched = 0;
  let coalescedPagesFetched = 0;
  let decodeCount = 0;
  let fetchErrorCount = 0;
  let lastError = null;

  async function fetchByteSpan(spanStart, spanEnd) {
    const expectedLen = spanEnd - spanStart + 1;
    let rawResp;
    if (fetchRangeFn) {
      rawResp = await fetchRangeFn(spanStart, spanEnd);
      if (rawResp instanceof Uint8Array || rawResp instanceof ArrayBuffer || ArrayBuffer.isView(rawResp)) {
        const bytes = toUint8Array(rawResp);
        if (bytes.byteLength !== expectedLen) {
          throw new Error(`fetchRange(${spanStart}, ${spanEnd}) returned ${bytes.byteLength} bytes (expected ${expectedLen})`);
        }
        return bytes;
      }
    } else if (url && fetchFn) {
      // Strictly ONE CORS-safelisted Range header (never multi-range multipart/byteranges!)
      rawResp = await fetchFn(url, {
        headers: { Range: `bytes=${spanStart}-${spanEnd}` },
      });
    } else {
      throw new Error('createDagPageStreamer: no fetchRange or (url + fetch) transport configured');
    }

    // Response-like validation (HTTP 206 + Content-Range + no Content-Encoding)
    const status = rawResp?.status;
    const headers = rawResp?.headers;
    const getHeader = (name) => (typeof headers?.get === 'function' ? headers.get(name) : headers?.[name] ?? headers?.[name.toLowerCase()] ?? null);
    const body = toUint8Array(await rawResp.arrayBuffer());

    if (status === 206) {
      const contentEncoding = getHeader('content-encoding');
      if (contentEncoding && contentEncoding.toLowerCase() !== 'identity') {
        warn(
          'content-encoding',
          `HTTP 206 range response included Content-Encoding: "${contentEncoding}". Servers MUST send "Cache-Control: no-transform" and disable HTTP compression on range blobs.`,
        );
      }
      const contentRange = getHeader('content-range');
      if (!contentRange) {
        warn(
          'missing-content-range',
          'HTTP 206 response is missing Content-Range header (CORS servers must set "Access-Control-Expose-Headers: Content-Range" and "Cache-Control: no-transform").',
        );
        if (body.byteLength !== expectedLen) {
          throw new Error(`HTTP 206 without Content-Range returned ${body.byteLength} bytes (expected ${expectedLen})`);
        }
        return body;
      }
      const parsed = parseContentRangeHeader(contentRange);
      if (!parsed || parsed.start !== spanStart || parsed.end !== spanEnd) {
        throw new Error(`HTTP 206 Content-Range mismatch: got "${contentRange}", expected bytes ${spanStart}-${spanEnd}/*`);
      }
      if (body.byteLength !== expectedLen) {
        throw new Error(
          `HTTP 206 body length ${body.byteLength} != Content-Range span ${expectedLen} (ensure server sets "Cache-Control: no-transform")`,
        );
      }
      return body;
    }

    if (status === 200) {
      warn(
        'http-200',
        `Server responded with HTTP 200 (full body) instead of 206 Partial Content for Range: bytes=${spanStart}-${spanEnd}. Configure "Accept-Ranges: bytes", "Access-Control-Expose-Headers: Content-Range", and "Cache-Control: no-transform".`,
      );
      if (body.byteLength < spanEnd + 1) {
        throw new Error(`HTTP 200 fallback body too short (${body.byteLength} < ${spanEnd + 1})`);
      }
      return body.subarray(spanStart, spanEnd + 1);
    }

    throw new Error(`DAG page Range fetch failed with HTTP status ${status} for bytes=${spanStart}-${spanEnd}`);
  }

  function installDecodedPage(pageId, decoded, frameIndex) {
    if (disposed) return null;
    const meta = pages[pageId];
    const alloc = pool.allocate(pageId, decoded, {
      parentPageId: meta.parentPageId,
      lodLevel: meta.lodLevel,
      pinned: pageId === rootPageId,
      frameIndex,
    });
    setResidentBit(pageId, true);
    writePageTableEntry(alloc);
    syncGpuTables();
    return alloc;
  }

  async function processSinglePageBytes(pageId, rawChunkBytes, frameIndex) {
    const decoded = await decodeDagPage(rawChunkBytes, pages[pageId], decodeOpts);
    decodeCount++;
    if (!disposed) {
      installDecodedPage(pageId, decoded, frameIndex);
    }
  }

  function pumpQueue() {
    if (disposed || pendingQueue.size === 0 || activeBatches.size >= maxConcurrentFetches) return;

    // Drain currently pending pages (sorted coarsest-first, then byteOffset) into cache check + coalesced batches
    const candidateIds = [...pendingQueue];
    pendingQueue.clear();
    const batchMeta = [];
    for (let i = 0; i < candidateIds.length; i++) {
      const pid = candidateIds[i];
      if (inFlightPages.has(pid) || (isBitSet(pid) && (pid !== rootPageId || pool.has(pid)))) continue;
      inFlightPages.add(pid);
      batchMeta.push(pages[pid]);
    }
    if (!batchMeta.length) return;

    // Pages this batch still holds in flight; a page released early may already belong to a newer batch
    const held = new Set(batchMeta.map((m) => m.id));
    const release = (pid) => { if (held.delete(pid)) inFlightPages.delete(pid); };

    const batch = { done: null };
    activeBatches.add(batch); // before the first fetch starts, so that the batch counts itself
    let reject = null;
    const firstError = new Promise((_, rej) => { reject = rej; });
    // The error reaches flushPending() at once, while the batch goes on with its other pages
    const noteError = (err) => {
      fetchErrorCount++;
      lastError = err;
      reject(err);
    };

    const run = (async () => {
      const cache = cacheAdapterPromise ? await cacheAdapterPromise : null;
      const networkMisses = [];

      // 1. Check OPFS / custom cache first (skips network completely on hit!)
      for (let i = 0; i < batchMeta.length; i++) {
        const meta = batchMeta[i];
        const pid = meta.id;
        const key = `${manifest.contentHash}:p${pid}`;
        let hitBytes = null;
        if (cache) {
          try {
            const raw = await cache.get(key, pid);
            if (raw) hitBytes = toUint8Array(raw);
          } catch {
            // Cache read failure is non-fatal; fall back to network fetch
            hitBytes = null;
          }
        }
        if (hitBytes) {
          cacheHits++;
          let decoded = null;
          try {
            decoded = await decodeDagPage(hitBytes, pages[pid], decodeOpts);
            decodeCount++;
          } catch (err) {
            fetchErrorCount++;
            lastError = err;
            networkMisses.push(meta);
            continue;
          }
          try {
            if (!disposed) installDecodedPage(pid, decoded, pageFrameHint.get(pid) ?? currentFrame);
          } catch (err) {
            noteError(err);
          }
          release(pid);
        } else {
          cacheMisses++;
          networkMisses.push(meta);
        }
      }

      if (!networkMisses.length || disposed) return;

      // 2. Coalesce adjacent cache misses into single CORS-safelisted HTTP Range spans
      const spans = coalescePageRanges(networkMisses, maxCoalesceGapBytes, maxCoalesceBytes);
      const launchSpan = async (span) => {
        try {
          networkFetches++;
          networkBytesFetched += span.end - span.start + 1;
          coalescedPagesFetched += span.pages.length;
          const spanBytes = await fetchByteSpan(span.start, span.end);
          for (let i = 0; i < span.pages.length; i++) {
            const meta = span.pages[i];
            const rel = meta.byteOffset - span.start;
            const pageSlice = spanBytes.subarray(rel, rel + meta.byteLength);
            if (cache) {
              const key = `${manifest.contentHash}:p${meta.id}`;
              try {
                await cache.set(key, pageSlice.slice(), meta.id);
              } catch {
                // Ignore cache write errors; in-memory decode still succeeds
              }
            }
            try {
              await processSinglePageBytes(meta.id, pageSlice, pageFrameHint.get(meta.id) ?? currentFrame);
            } catch (err) {
              noteError(err);
            }
          }
        } catch (err) {
          noteError(err);
        } finally {
          for (let i = 0; i < span.pages.length; i++) release(span.pages[i].id);
        }
      };

      // Respect maxConcurrentFetches across multiple spans
      let idx = 0;
      const runNext = async () => {
        while (idx < spans.length && !disposed) {
          const span = spans[idx++];
          await launchSpan(span);
        }
      };
      const workers = Math.min(spans.length, Math.max(1, maxConcurrentFetches - activeBatches.size + 1));
      const running = [];
      for (let w = 0; w < workers; w++) running.push(runNext());
      await Promise.all(running);
    })().finally(() => {
      // Pages the batch never got to must be requestable again
      for (const pid of held) release(pid);
      activeBatches.delete(batch);
      if (!disposed && pendingQueue.size > 0) pumpQueue();
    });
    batch.done = Promise.race([run, firstError]);
    batch.done.catch(() => {
      // The error is in lastError and was given to a waiting flushPending(); the next one waits for the rest of the batch
      batch.done = run;
    });
  }

  // If rootPageData was omitted, queue root page fetch immediately (will be installed pinned).
  if (!opts.rootPageData && pages[rootPageId] && (fetchRangeFn || (url && fetchFn))) {
    pageFrameHint.set(rootPageId, 0);
    pendingQueue.add(rootPageId);
    pumpQueue();
  }

  /**
   * Resolve a requested page to itself if resident, or walk `parentPageId` up to the finest
   * resident coarser ancestor (guaranteed to terminate at resident root page 0 -> zero holes).
   */
  function resolveVisiblePage(pageId) {
    if (!Number.isInteger(pageId) || pageId < 0 || pageId >= pageCount) return rootPageId;
    let cur = pageId;
    let steps = pageCount + 1;
    while (cur >= 0 && cur < pageCount && steps-- > 0) {
      if (isBitSet(cur)) return cur;
      const parent = pages[cur].parentPageId;
      if (parent < 0 || parent === cur) break;
      cur = parent;
    }
    return rootPageId;
  }

  /**
   * Process a GPU-generated page request bitmask (1 bit per page).
   * Touches resident pages + their ancestors, queues fetches for non-resident pages, and
   * returns `{ queuedPages, fallbackPages, residentPages, fallbackMap }`.
   */
  function processRequestMask(requestBitmaskUint32, frameIndex = ++currentFrame) {
    if (disposed) return { queuedPages: [], fallbackPages: [], residentPages: [], fallbackMap: {} };
    if (frameIndex > currentFrame) currentFrame = frameIndex;

    const queuedPages = [];
    const residentPages = [];
    const fallbackSet = new Set();
    const fallbackMap = {};

    const words = Math.min(requestBitmaskUint32.length, maskWords);
    for (let w = 0; w < words; w++) {
      let word = requestBitmaskUint32[w] >>> 0;
      const base = w << 5;
      while (word !== 0) {
        const lsb = word & -word;
        const bit = 31 - Math.clz32(lsb);
        word = (word ^ lsb) >>> 0;
        const pid = base + bit;
        if (pid >= pageCount) break;

        pageFrameHint.set(pid, frameIndex);
        if (isBitSet(pid)) {
          pool.touch(pid, frameIndex);
          residentPages.push(pid);
        } else {
          const fb = resolveVisiblePage(pid);
          pool.touch(fb, frameIndex);
          fallbackSet.add(fb);
          fallbackMap[pid] = fb;
          if (!inFlightPages.has(pid) && !pendingQueue.has(pid)) {
            pendingQueue.add(pid);
            queuedPages.push(pid);
          }
        }
      }
    }

    if (pendingQueue.size > 0) pumpQueue();
    return {
      queuedPages,
      fallbackPages: [...fallbackSet],
      residentPages,
      fallbackMap,
    };
  }

  // Double-buffered (ring of 2) 1-2 frame late async GPU readback (zero frame stall, re-entry guarded)
  const readbackByteSize = align4(maskWords * 4);
  const readbackSlots = [
    { index: 0, buffer: null, device: null, state: 'idle', frameIndex: 0, readyMask: null, promise: null },
    { index: 1, buffer: null, device: null, state: 'idle', frameIndex: 0, readyMask: null, promise: null },
  ];
  let readbackCursor = 0;
  let readbackSubmits = 0;
  let readbackHarvests = 0;
  let readbackSkips = 0;

  function ensureReadbackBuffer(slot, dev) {
    if (slot.buffer && slot.device === dev) return slot.buffer;
    slot.buffer?.destroy?.();
    slot.device = dev;
    slot.buffer = dev.createBuffer({
      label: `g4-dag-req-readback-${slot.index}`,
      size: readbackByteSize,
      usage: GPU_BUF_MAP_READ | GPU_BUF_COPY_DST,
    });
    return slot.buffer;
  }

  function harvestReadyReadbackSlots() {
    let latestResult = null;
    let harvestedSlot = -1;
    let harvestedFrame = -1;
    // Harvest oldest ready slot first
    const readySlots = readbackSlots
      .filter((s) => s.state === 'ready' && s.readyMask)
      .sort((a, b) => a.frameIndex - b.frameIndex);

    for (let i = 0; i < readySlots.length; i++) {
      const s = readySlots[i];
      const mask = s.readyMask;
      const fIdx = s.frameIndex;
      s.readyMask = null;
      s.state = 'idle';
      latestResult = processRequestMask(mask, fIdx);
      harvestedSlot = s.index;
      harvestedFrame = fIdx;
      readbackHarvests++;
    }
    return { latestResult, harvestedSlot, harvestedFrame };
  }

  /**
   * Non-blocking double-buffered async GPU request bitmask poll (1-2 frames late, zero frame stall).
   * Harvests any completed staging buffer from a prior frame and schedules a copy + `mapAsync`
   * into an idle slot, skipping cleanly if both slots are still pending (re-entry guarded).
   */
  async function pollGpuRequestsAsync(dev, q, gpuRequestBuffer, frameIndex = ++currentFrame) {
    if (disposed || !dev || !q || !gpuRequestBuffer) {
      return { submitted: false, skipped: true, slotIndex: -1, harvestedSlot: -1, harvestedFrame: -1, inFlightReadbacks: 0, result: null };
    }
    if (frameIndex > currentFrame) currentFrame = frameIndex;

    const { latestResult, harvestedSlot, harvestedFrame } = harvestReadyReadbackSlots();

    // Pick next idle slot in round-robin order (strictly 1-2 frame ring)
    let chosen = null;
    for (let k = 0; k < readbackSlots.length; k++) {
      const cand = readbackSlots[(readbackCursor + k) & 1];
      if (cand.state === 'idle') {
        chosen = cand;
        readbackCursor = (cand.index + 1) & 1;
        break;
      }
    }

    if (!chosen) {
      readbackSkips++;
      const active = readbackSlots.filter((s) => s.state === 'mapping').length;
      return {
        submitted: false,
        skipped: true,
        slotIndex: -1,
        harvestedSlot,
        harvestedFrame,
        inFlightReadbacks: active,
        result: latestResult,
      };
    }

    const staging = ensureReadbackBuffer(chosen, dev);
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(gpuRequestBuffer, 0, staging, 0, readbackByteSize);
    q.submit([enc.finish()]);

    chosen.state = 'mapping';
    chosen.frameIndex = frameIndex;
    readbackSubmits++;

    chosen.promise = Promise.resolve(staging.mapAsync(GPU_MAP_READ)).then(() => {
      if (disposed || chosen.buffer !== staging) {
        try {
          staging.unmap?.();
        } catch {
          // Buffer already destroyed or unmapped during dispose()
        }
        chosen.state = 'idle';
        return;
      }
      const mapped = staging.getMappedRange(0, readbackByteSize);
      chosen.readyMask = new Uint32Array(mapped.slice(0));
      staging.unmap();
      chosen.state = 'ready';
    }).catch(() => {
      // Device lost or staging buffer destroyed while mapping; reset slot cleanly
      chosen.readyMask = null;
      chosen.state = 'idle';
    });

    const active = readbackSlots.filter((s) => s.state === 'mapping').length;
    return {
      submitted: true,
      skipped: false,
      slotIndex: chosen.index,
      harvestedSlot,
      harvestedFrame,
      inFlightReadbacks: active,
      result: latestResult,
    };
  }

  async function flushReadbacks() {
    const pending = readbackSlots.map((s) => s.promise).filter(Boolean);
    if (pending.length) await Promise.all(pending);
    return harvestReadyReadbackSlots().latestResult;
  }

  async function flushPending() {
    while (!disposed && (pendingQueue.size > 0 || activeBatches.size > 0)) {
      if (pendingQueue.size > 0 && activeBatches.size < maxConcurrentFetches) pumpQueue();
      if (activeBatches.size > 0) {
        await Promise.all([...activeBatches].map((batch) => batch.done));
      }
    }
  }

  function evictToBudget(targetBytes = pool.maxStreamBytes) {
    return pool.evictToBudget(targetBytes);
  }

  function getStats() {
    const poolStats = pool.getStats();
    let residentCount = 0;
    for (let p = 0; p < pageCount; p++) if (isBitSet(p)) residentCount++;
    return {
      pageCount,
      rootPageId,
      residentPageCount: residentCount,
      pendingCount: pendingQueue.size,
      inFlightCount: inFlightPages.size,
      cacheHits,
      cacheMisses,
      networkFetches,
      networkBytesFetched,
      coalescedPagesFetched,
      decodeCount,
      fetchErrorCount,
      lastError,
      warnings: warnings.slice(),
      readbackSubmits,
      readbackHarvests,
      readbackSkips,
      pool: poolStats,
    };
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    pendingQueue.clear();
    inFlightPages.clear();
    for (let i = 0; i < readbackSlots.length; i++) {
      readbackSlots[i].buffer?.destroy?.();
      readbackSlots[i].buffer = null;
      readbackSlots[i].readyMask = null;
      readbackSlots[i].state = 'idle';
    }
    gpuResidentBuffer?.destroy?.();
    gpuPageTableBuffer?.destroy?.();
    gpuResidentBuffer = null;
    gpuPageTableBuffer = null;
    pool.dispose();
  }

  return {
    manifest,
    pool,
    pageResidentBits,
    pageTable,
    get gpuResidentBuffer() { return gpuResidentBuffer; },
    get gpuPageTableBuffer() { return gpuPageTableBuffer; },
    processRequestMask,
    pollGpuRequestsAsync,
    resolveVisiblePage,
    flushReadbacks,
    flushPending,
    evictToBudget,
    syncGpuTables,
    getStats,
    dispose,
  };
}
