// Reading glTF data: files, the GLB container, buffers and accessors. Nothing in a file is trusted:
// sizes are checked against the bytes that are really there before any memory is reserved.

import { applyMeshoptFilter, decodeMeshoptIndexBuffer, decodeMeshoptIndexSequence, decodeMeshoptVertexBuffer } from './meshopt.mjs';
import { isKTX2, toUint8View } from './ktx2.mjs';

export const GLB_MAGIC = 0x46546C67; // "glTF" little-endian
export const GLB_VERSION = 2;
export const GLB_CHUNK_JSON = 0x4E4F534A; // "JSON"
export const GLB_CHUNK_BIN = 0x004E4942;  // "BIN\0"

export const COMPONENT_TYPES = Object.freeze({
  BYTE: 5120,
  UNSIGNED_BYTE: 5121,
  SHORT: 5122,
  UNSIGNED_SHORT: 5123,
  UNSIGNED_INT: 5125,
  FLOAT: 5126,
});

const COMPONENT_BYTE_SIZES = Object.freeze({
  5120: 1,
  5121: 1,
  5122: 2,
  5123: 2,
  5125: 4,
  5126: 4,
});

export const TYPE_COMPONENTS = Object.freeze({
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
  MAT2: 4,
  MAT3: 9,
  MAT4: 16,
});

export const PRIMITIVE_MODES = Object.freeze({
  POINTS: 0,
  LINES: 1,
  LINE_LOOP: 2,
  LINE_STRIP: 3,
  TRIANGLES: 4,
  TRIANGLE_STRIP: 5,
  TRIANGLE_FAN: 6,
});

export const IS_LITTLE_ENDIAN = (() => {
  const b = new ArrayBuffer(2);
  new DataView(b).setInt16(0, 0x0102, true);
  return new Uint8Array(b)[0] === 0x02;
})();

export const textDecoder = new TextDecoder('utf-8');
export const textEncoder = new TextEncoder();

export function isNodeRuntime() {
  return typeof process !== 'undefined' && Boolean(process.versions?.node);
}

function decodeBase64(b64) {
  if (typeof Uint8Array.fromBase64 === 'function') {
    return Uint8Array.fromBase64(b64);
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function decodeDataUri(uri) {
  const comma = uri.indexOf(',');
  if (comma === -1) throw new Error('Invalid data URI in glTF');
  const header = uri.slice(5, comma);
  const payload = uri.slice(comma + 1);
  const isBase64 = /;base64$/i.test(header);
  const mimeType = header.replace(/;base64$/i, '').trim() || 'application/octet-stream';
  if (isBase64) {
    return { mimeType, bytes: decodeBase64(payload) };
  }
  return { mimeType, bytes: textEncoder.encode(decodeURIComponent(payload)) };
}

export function detectImageMimeType(bytes, uri, fallback = 'application/octet-stream') {
  if (bytes && bytes.byteLength >= 12) {
    if (isKTX2(bytes)) return 'image/ktx2';
    if (bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) return 'image/png';
    if (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) return 'image/jpeg';
    if (bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46 &&
        bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50) return 'image/webp';
    if (bytes[4] === 0x66 && bytes[5] === 0x74 && bytes[6] === 0x79 && bytes[7] === 0x70 &&
        bytes[8] === 0x61 && bytes[9] === 0x76 && bytes[10] === 0x69 && (bytes[11] === 0x66 || bytes[11] === 0x73)) return 'image/avif';
  }
  if (typeof uri === 'string') {
    const clean = uri.split(/[?#]/)[0].toLowerCase();
    if (clean.endsWith('.png')) return 'image/png';
    if (clean.endsWith('.jpg') || clean.endsWith('.jpeg')) return 'image/jpeg';
    if (clean.endsWith('.webp')) return 'image/webp';
    if (clean.endsWith('.avif')) return 'image/avif';
    if (clean.endsWith('.ktx2')) return 'image/ktx2';
  }
  return fallback;
}

export function toUint32Attr(v) {
  if (!v) return null;
  return v instanceof Uint32Array ? v : Uint32Array.from(v);
}

export function toUint16Attr(v) {
  if (!v) return null;
  return v instanceof Uint16Array ? v : Uint16Array.from(v);
}

function readScalarComponent(dv, offset, componentType) {
  switch (componentType) {
    case 5120: return dv.getInt8(offset);
    case 5121: return dv.getUint8(offset);
    case 5122: return dv.getInt16(offset, true);
    case 5123: return dv.getUint16(offset, true);
    case 5125: return dv.getUint32(offset, true);
    case 5126: return dv.getFloat32(offset, true);
    default: throw new Error(`Unsupported glTF componentType: ${componentType}`);
  }
}

function dequantizeComponent(val, componentType) {
  switch (componentType) {
    case 5120: return Math.max(val / 127.0, -1.0);
    case 5121: return val / 255.0;
    case 5122: return Math.max(val / 32767.0, -1.0);
    case 5123: return val / 65535.0;
    case 5125: return val / 4294967295.0;
    default: return val;
  }
}

function createTypedArrayForComponentType(componentType, length) {
  switch (componentType) {
    case 5120: return new Int8Array(length);
    case 5121: return new Uint8Array(length);
    case 5122: return new Int16Array(length);
    case 5123: return new Uint16Array(length);
    case 5125: return new Uint32Array(length);
    case 5126: return new Float32Array(length);
    default: throw new Error(`Unsupported glTF componentType: ${componentType}`);
  }
}

// Compute per-element natural layout honoring glTF 2.0 matrix column 4-byte alignment
function getElementLayout(type, componentType) {
  const compSize = COMPONENT_BYTE_SIZES[componentType];
  if (!compSize) throw new Error(`Unsupported glTF componentType: ${componentType}`);
  const numComps = TYPE_COMPONENTS[type];
  if (!numComps) throw new Error(`Unsupported glTF accessor type: ${type}`);

  if (type === 'MAT2' && compSize === 1) {
    return { numComps: 4, compSize, colCount: 2, colRows: 2, colStride: 4, elemByteSize: 8 };
  }
  if (type === 'MAT3' && compSize === 1) {
    return { numComps: 9, compSize, colCount: 3, colRows: 3, colStride: 4, elemByteSize: 12 };
  }
  if (type === 'MAT3' && compSize === 2) {
    return { numComps: 9, compSize, colCount: 3, colRows: 3, colStride: 8, elemByteSize: 24 };
  }
  return {
    numComps,
    compSize,
    colCount: 1,
    colRows: numComps,
    colStride: numComps * compSize,
    elemByteSize: numComps * compSize,
  };
}

function readElementInto(dv, elemOffset, layout, componentType, normalized, out, outOffset) {
  if (layout.colCount === 1) {
    for (let c = 0; c < layout.numComps; c++) {
      let v = readScalarComponent(dv, elemOffset + c * layout.compSize, componentType);
      if (normalized) v = dequantizeComponent(v, componentType);
      out[outOffset + c] = v;
    }
  } else {
    let k = 0;
    for (let col = 0; col < layout.colCount; col++) {
      const colOff = elemOffset + col * layout.colStride;
      for (let row = 0; row < layout.colRows; row++) {
        let v = readScalarComponent(dv, colOff + row * layout.compSize, componentType);
        if (normalized) v = dequantizeComponent(v, componentType);
        out[outOffset + k++] = v;
      }
    }
  }
}

// A few bytes of JSON can claim gigabytes of data, so everything decoded is paid for out of a budget
// that grows with the real size of the file. Compressed and shared data stays far below this ratio.
const BUDGET_BASE_BYTES = 64 * 1024 * 1024;
const BUDGET_BYTES_PER_FILE_BYTE = 256;

export function createAccessorReader(json, resolvedBuffers, maxDecodedBytes = undefined) {
  const fileBytes = resolvedBuffers.reduce((sum, b) => sum + (b?.byteLength ?? 0), 0);
  const budget = maxDecodedBytes ?? BUDGET_BASE_BYTES + BUDGET_BYTES_PER_FILE_BYTE * fileBytes;
  let spent = 0;

  // Call before reserving memory.
  function spend(bytes, what) {
    if (!(bytes >= 0)) throw new Error(`${what} has an invalid size`);
    spent += bytes;
    if (spent > budget) {
      throw new Error(
        `${what} needs ${bytes} bytes, which takes this model over its limit of ${budget} decoded bytes for ${fileBytes} bytes of data. If the file is trusted, raise opts.maxDecodedBytes.`,
      );
    }
  }

  const accessors = json.accessors ?? [];
  const bufferViews = json.bufferViews ?? [];
  const decodedBufferViews = new Map();

  function decodeMeshoptBufferView(bvIndex, bv, ext) {
    const srcBuf = resolvedBuffers[ext.buffer];
    if (!srcBuf) {
      if (ext.fallback && resolvedBuffers[bv.buffer]) return null;
      throw new Error(`Missing EXT_meshopt_compression source buffer[${ext.buffer}] for bufferView[${bvIndex}]`);
    }
    const off = ext.byteOffset ?? 0;
    const len = ext.byteLength;
    if (![off, len].every((n) => Number.isInteger(n) && n >= 0) || off + len > srcBuf.byteLength) {
      throw new Error(`EXT_meshopt_compression bufferView[${bvIndex}] out of bounds (${off + len} > ${srcBuf.byteLength})`);
    }
    const src = srcBuf.subarray(off, off + len);
    const count = ext.count;
    const byteStride = ext.byteStride;
    const mode = ext.mode;
    spend(count * byteStride, `EXT_meshopt_compression bufferView[${bvIndex}] with ${count} elements`);

    let decoded;
    if (mode === 'ATTRIBUTES') {
      decoded = decodeMeshoptVertexBuffer(src, count, byteStride);
    } else if (mode === 'TRIANGLES') {
      decoded = decodeMeshoptIndexBuffer(src, count, byteStride);
    } else if (mode === 'INDICES') {
      decoded = decodeMeshoptIndexSequence(src, count, byteStride);
    } else {
      throw new Error(`Unsupported EXT_meshopt_compression mode "${mode}" on bufferView[${bvIndex}]`);
    }

    if (ext.filter && ext.filter !== 'NONE') {
      applyMeshoptFilter(decoded, count, byteStride, ext.filter);
    }

    return {
      bv,
      bytes: decoded,
      dv: new DataView(decoded.buffer, decoded.byteOffset, decoded.byteLength),
    };
  }

  function getBufferViewSlice(bvIndex) {
    const bv = bufferViews[bvIndex];
    if (!bv) throw new Error(`Missing glTF bufferView at index ${bvIndex}`);

    const meshoptExt = bv.extensions?.KHR_meshopt_compression ?? bv.extensions?.EXT_meshopt_compression;
    if (meshoptExt) {
      if (decodedBufferViews.has(bvIndex)) return decodedBufferViews.get(bvIndex);
      const decodedSlice = decodeMeshoptBufferView(bvIndex, bv, meshoptExt);
      if (decodedSlice) {
        decodedBufferViews.set(bvIndex, decodedSlice);
        return decodedSlice;
      }
    }

    const buf = resolvedBuffers[bv.buffer];
    if (!buf) throw new Error(`Missing glTF buffer at index ${bv.buffer}`);
    const offset = bv.byteOffset ?? 0;
    const length = bv.byteLength;
    if (![offset, length].every((n) => Number.isInteger(n) && n >= 0) || offset + length > buf.byteLength) {
      throw new Error(`glTF bufferView[${bvIndex}] out of bounds (${offset + length} > ${buf.byteLength})`);
    }
    return {
      bv,
      bytes: buf.subarray(offset, offset + length),
      dv: new DataView(buf.buffer, buf.byteOffset + offset, length),
    };
  }

  function checkAccessorView(accessorIndex, acc, layout, count) {
    const { bv, bytes, dv } = getBufferViewSlice(acc.bufferView);
    const baseOff = acc.byteOffset ?? 0;
    const stride = bv.byteStride ?? layout.elemByteSize;
    if (!Number.isInteger(baseOff) || baseOff < 0 || !Number.isInteger(stride) || stride < layout.elemByteSize) {
      throw new Error(
        `glTF accessor[${accessorIndex}] has invalid byteOffset (${baseOff}) or byteStride (${stride}) for bufferView[${acc.bufferView}]`,
      );
    }
    const requiredEnd = baseOff + (count - 1) * stride + layout.elemByteSize;
    if (requiredEnd > bytes.byteLength) {
      throw new Error(
        `glTF accessor[${accessorIndex}] out of bounds for bufferView[${acc.bufferView}] (requires ${requiredEnd} bytes, bufferView has ${bytes.byteLength} bytes)`,
      );
    }
    return { bytes, dv, baseOff, stride };
  }

  function readAccessor(accessorIndex, forceFloat = false) {
    const acc = accessors[accessorIndex];
    if (!acc) throw new Error(`Missing glTF accessor at index ${accessorIndex}`);

    const count = acc.count ?? 0;
    if (!Number.isInteger(count) || count < 0) {
      throw new Error(`glTF accessor[${accessorIndex}] has an invalid count (${count})`);
    }
    const componentType = acc.componentType;
    const normalized = Boolean(acc.normalized);
    const layout = getElementLayout(acc.type, componentType);
    const totalComps = count * layout.numComps;
    const asFloat = forceFloat || normalized || componentType === 5126;
    const view = acc.bufferView !== undefined && count > 0
      ? checkAccessorView(accessorIndex, acc, layout, count)
      : null;
    spend(totalComps * (asFloat ? 4 : layout.compSize), `glTF accessor[${accessorIndex}] with ${count} ${acc.type} elements`);
    const out = asFloat
      ? new Float32Array(totalComps)
      : createTypedArrayForComponentType(componentType, totalComps);

    // Base bufferView (optional per glTF 2.0 spec; omitted => zero-initialized)
    if (view) {
      const { bytes, dv, baseOff, stride } = view;
      // Fast path: tightly packed, aligned, little-endian, matching type
      if (
        IS_LITTLE_ENDIAN &&
        !normalized &&
        layout.colCount === 1 &&
        stride === layout.elemByteSize &&
        ((bytes.byteOffset + baseOff) % layout.compSize === 0) &&
        (!asFloat || componentType === 5126)
      ) {
        const TypedCtor = out.constructor;
        const src = new TypedCtor(bytes.buffer, bytes.byteOffset + baseOff, totalComps);
        out.set(src);
      } else {
        for (let i = 0; i < count; i++) {
          readElementInto(
            dv,
            baseOff + i * stride,
            layout,
            componentType,
            normalized,
            out,
            i * layout.numComps,
          );
        }
      }
    }

    // Sparse overrides (glTF 2.0 section 3.6.2.3)
    if (acc.sparse && acc.sparse.count > 0) {
      const sp = acc.sparse;
      if (!sp.indices || !sp.values) throw new Error(`glTF accessor[${accessorIndex}] is sparse, but has no sparse indices or values`);
      const idxSlice = getBufferViewSlice(sp.indices.bufferView);
      const valSlice = getBufferViewSlice(sp.values.bufferView);
      const idxBase = sp.indices.byteOffset ?? 0;
      const idxCompType = sp.indices.componentType;
      const idxCompSize = COMPONENT_BYTE_SIZES[idxCompType];
      const valBase = sp.values.byteOffset ?? 0;

      if (idxBase + sp.count * idxCompSize > idxSlice.bytes.byteLength) {
        throw new Error(
          `glTF accessor[${accessorIndex}] sparse indices out of bounds for bufferView[${sp.indices.bufferView}]`,
        );
      }
      if (valBase + sp.count * layout.elemByteSize > valSlice.bytes.byteLength) {
        throw new Error(
          `glTF accessor[${accessorIndex}] sparse values out of bounds for bufferView[${sp.values.bufferView}]`,
        );
      }

      for (let s = 0; s < sp.count; s++) {
        const targetIndex = readScalarComponent(idxSlice.dv, idxBase + s * idxCompSize, idxCompType);
        if (targetIndex < 0 || targetIndex >= count) {
          throw new Error(`glTF accessor[${accessorIndex}] sparse index ${targetIndex} out of range [0, ${count})`);
        }
        readElementInto(
          valSlice.dv,
          valBase + s * layout.elemByteSize,
          layout,
          componentType,
          normalized,
          out,
          targetIndex * layout.numComps,
        );
      }
    }

    return out;
  }

  // `what` names the part of the model that needs the data, for the error message.
  function read(accessorIndex, types, what, forceFloat) {
    const acc = accessors[accessorIndex];
    if (!acc) throw new Error(`${what} uses accessor[${accessorIndex}], but the file has ${accessors.length} accessors`);
    if (!types.includes(acc.type)) {
      throw new Error(`${what} needs ${types.join(' or ')} data, but accessor[${accessorIndex}] holds ${acc.type}`);
    }
    return readAccessor(accessorIndex, forceFloat);
  }

  return {
    spend,
    getBufferViewSlice,
    readFloat32: (accessorIndex, types, what) => read(accessorIndex, types, what, true),
    readUint16: (accessorIndex, types, what) => toUint16Attr(read(accessorIndex, types, what, false)),
    readUint32: (accessorIndex, types, what) => toUint32Attr(read(accessorIndex, types, what, false)),
  };
}

export function resolveGltfBuffers(json, binBuffers, opts) {
  const inputBins = Array.isArray(binBuffers)
    ? binBuffers
    : (binBuffers ? [binBuffers] : []);
  const glBuffers = json.buffers ?? [];
  const resolvedBuffers = new Array(Math.max(glBuffers.length, inputBins.length));

  for (let i = 0; i < glBuffers.length; i++) {
    const bDesc = glBuffers[i];
    if (inputBins[i] !== undefined && inputBins[i] !== null) {
      resolvedBuffers[i] = toUint8View(inputBins[i]);
    } else if (typeof bDesc.uri === 'string' && bDesc.uri.startsWith('data:')) {
      resolvedBuffers[i] = decodeDataUri(bDesc.uri).bytes;
    } else if (opts.buffers && opts.buffers[i]) {
      resolvedBuffers[i] = toUint8View(opts.buffers[i]);
    } else if (bDesc.extensions?.KHR_meshopt_compression?.fallback || bDesc.extensions?.EXT_meshopt_compression?.fallback) {
      resolvedBuffers[i] = null;
    } else {
      throw new Error(`Unresolved external glTF buffer[${i}]${bDesc.uri ? ` (${bDesc.uri})` : ''}`);
    }
  }
  for (let i = glBuffers.length; i < inputBins.length; i++) {
    if (inputBins[i]) resolvedBuffers[i] = toUint8View(inputBins[i]);
  }
  return resolvedBuffers;
}

export function isGLBBytes(bytes) {
  if (bytes.byteLength < 12) return false;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, 4);
  return dv.getUint32(0, true) === GLB_MAGIC;
}

export function isJsonGltfBytes(bytes) {
  let i = 0;
  // Skip optional UTF-8 BOM
  if (bytes.byteLength >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) i = 3;
  while (i < bytes.byteLength) {
    const b = bytes[i];
    if (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d) { i++; continue; }
    return b === 0x7b; // '{'
  }
  return false;
}

// Folder that a model's relative buffer and image paths start from, or null when there is none.
export function deriveBaseUrl(input) {
  const href = input instanceof URL ? input.href
    : typeof Response !== 'undefined' && input instanceof Response ? input.url
    : input;
  if (typeof href !== 'string' || href === '' || /^(data:|blob:)/i.test(href)) return null;
  if (/^(https?|file):/i.test(href)) return new URL('./', href).href;
  if (!isNodeRuntime() && globalThis.location?.href) return new URL('./', new URL(href, location.href)).href;
  return href.slice(0, Math.max(href.lastIndexOf('/'), href.lastIndexOf('\\')) + 1) || './';
}

const DEFAULT_MAX_EXTERNAL_BYTES = 256 * 1024 * 1024; // 256 MiB external glTF resource cap

async function readResponseBytesBounded(res, label, maxBytes) {
  const clHeader = res.headers?.get?.('content-length');
  if (clHeader !== null && clHeader !== undefined && clHeader !== '') {
    const declared = Number(clHeader);
    if (Number.isFinite(declared) && declared > maxBytes) {
      try { await res.body?.cancel?.(); } catch { /* already closed */ }
      throw new RangeError(`External glTF resource "${label}" Content-Length (${declared}) exceeds limit (${maxBytes} bytes)`);
    }
  }
  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader();
    const chunks = [];
    let total = 0;
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        const u8 = value instanceof Uint8Array ? value : new Uint8Array(value);
        total += u8.byteLength;
        if (total > maxBytes) {
          try { await reader.cancel(); } catch { /* ignore cancel error */ }
          throw new RangeError(`External glTF resource "${label}" exceeded limit (${maxBytes} bytes)`);
        }
        chunks.push(u8);
      }
    } finally {
      try { reader.releaseLock?.(); } catch { /* ignore */ }
    }
    const out = new Uint8Array(total);
    let off = 0;
    for (let i = 0; i < chunks.length; i++) {
      out.set(chunks[i], off);
      off += chunks[i].byteLength;
    }
    return out;
  }
  const u8 = new Uint8Array(await res.arrayBuffer());
  if (u8.byteLength > maxBytes) {
    throw new RangeError(`External glTF resource "${label}" (${u8.byteLength} bytes) exceeds limit (${maxBytes} bytes)`);
  }
  return u8;
}

export async function fetchExternalResourceBytes(uri, baseUrl, opts = {}) {
  if (typeof uri !== 'string' || uri.length === 0) return null;
  const maxExternalBytes = opts?.maxExternalBytes ?? DEFAULT_MAX_EXTERNAL_BYTES;
  const allowFileUris = opts?.allowFileUris === true;

  if (uri.startsWith('data:')) {
    const comma = uri.indexOf(',');
    if (comma !== -1) {
      const header = uri.slice(5, comma);
      const payloadLen = uri.length - comma - 1;
      const minDecoded = /;base64$/i.test(header)
        ? Math.floor(Math.max(0, payloadLen - 2) * 0.75)
        : Math.floor(payloadLen / 3);
      if (minDecoded > maxExternalBytes) {
        throw new RangeError(`glTF data URI exceeds maxExternalBytes (${maxExternalBytes})`);
      }
    }
    const d = decodeDataUri(uri);
    if (d.bytes.byteLength > maxExternalBytes) {
      throw new RangeError(`glTF data URI (${d.bytes.byteLength} bytes) exceeds maxExternalBytes (${maxExternalBytes})`);
    }
    return { bytes: d.bytes, mimeType: d.mimeType };
  }

  const isAbsoluteHttp = /^(https?:|blob:)/i.test(uri);
  const isFileUrl = /^file:/i.test(uri);

  if (isFileUrl) {
    if (!allowFileUris) {
      throw new Error(`Blocked file: URI in glTF external resource ("${uri}"). Pass opts.allowFileUris = true only for trusted local assets.`);
    }
    if (!isNodeRuntime()) return null;
    const fsSpec = 'node:fs/promises';
    const urlSpec = 'node:url';
    const [{ readFile, stat }, { fileURLToPath }] = await Promise.all([
      import(/* @vite-ignore */ fsSpec),
      import(/* @vite-ignore */ urlSpec),
    ]);
    const filePath = fileURLToPath(new URL(uri));
    const st = await stat(filePath);
    if (st.size > maxExternalBytes) {
      throw new RangeError(`External glTF file "${uri}" (${st.size} bytes) exceeds maxExternalBytes (${maxExternalBytes})`);
    }
    const buf = await readFile(filePath);
    const u8 = toUint8View(buf);
    return { bytes: u8, mimeType: detectImageMimeType(u8, uri, null) };
  }

  if (isAbsoluteHttp) {
    if (typeof fetch !== 'function') return null;
    const res = await fetch(uri);
    if (!res.ok) throw new Error(`Failed to fetch external glTF resource "${uri}" (${res.status})`);
    const u8 = await readResponseBytesBounded(res, uri, maxExternalBytes);
    const ct = res.headers?.get?.('content-type')?.split(';')[0]?.trim() || null;
    return { bytes: u8, mimeType: ct || detectImageMimeType(u8, uri, null) };
  }

  // Block unexpected explicit URI schemes (e.g. javascript:, ftp:, data-like variants)
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(uri)) {
    throw new Error(`Blocked unsupported URI scheme in glTF external resource: "${uri}"`);
  }

  if (typeof baseUrl !== 'string') return null;

  const baseIsFileUrl = /^file:/i.test(baseUrl);
  const baseIsHttp = /^(https?:|blob:|data:)/i.test(baseUrl);

  if (!baseIsHttp && isNodeRuntime()) {
    const fsSpec = 'node:fs/promises';
    const pathSpec = 'node:path';
    const urlSpec = 'node:url';
    const [{ readFile, realpath, stat }, pathMod] = await Promise.all([
      import(/* @vite-ignore */ fsSpec),
      import(/* @vite-ignore */ pathSpec),
    ]);
    let baseDir = baseUrl;
    if (baseIsFileUrl) {
      const { fileURLToPath } = await import(/* @vite-ignore */ urlSpec);
      baseDir = fileURLToPath(new URL(baseUrl));
    }
    let decodedUri;
    try {
      decodedUri = decodeURIComponent(uri);
    } catch {
      throw new Error(`Invalid percent-encoding in glTF external resource URI: "${uri}"`);
    }
    if (decodedUri.includes('\0') || pathMod.isAbsolute(decodedUri) || /^[a-zA-Z]:/.test(decodedUri) || /^[\\/]/.test(decodedUri)) {
      throw new Error(`Blocked absolute or invalid glTF external resource path: "${uri}"`);
    }
    const rootDir = pathMod.resolve(baseDir);
    const targetPath = pathMod.resolve(rootDir, decodedUri);
    const lexRel = pathMod.relative(rootDir, targetPath);
    if (lexRel === '' || lexRel.startsWith('..') || pathMod.isAbsolute(lexRel)) {
      throw new Error(`Blocked glTF external resource path escape outside baseDir: "${uri}"`);
    }
    // Canonical realpath root confinement defeats symlinks pointing outside baseDir
    const [realRoot, realTarget] = await Promise.all([realpath(rootDir), realpath(targetPath)]);
    const realRel = pathMod.relative(realRoot, realTarget);
    if (realRel === '' || realRel.startsWith('..') || pathMod.isAbsolute(realRel)) {
      throw new Error(`Blocked glTF external resource symlink escape outside baseDir: "${uri}"`);
    }
    const st = await stat(realTarget);
    if (st.size > maxExternalBytes) {
      throw new RangeError(`External glTF resource "${uri}" (${st.size} bytes) exceeds maxExternalBytes (${maxExternalBytes})`);
    }
    const buf = await readFile(realTarget);
    const u8 = toUint8View(buf);
    return { bytes: u8, mimeType: detectImageMimeType(u8, uri, null) };
  }

  if (typeof fetch === 'function') {
    let resolvedUrl;
    try {
      resolvedUrl = new URL(uri, baseUrl).href;
    } catch {
      // Relative or non-standard baseUrl; concatenate directly.
      resolvedUrl = baseUrl.endsWith('/') ? `${baseUrl}${uri}` : `${baseUrl}/${uri}`;
    }
    if (/^file:/i.test(resolvedUrl) && !allowFileUris) {
      throw new Error(`Blocked file: URI in glTF external resource ("${resolvedUrl}")`);
    }
    const res = await fetch(resolvedUrl);
    if (!res.ok) throw new Error(`Failed to fetch external glTF resource "${resolvedUrl}" (${res.status})`);
    const u8 = await readResponseBytesBounded(res, resolvedUrl, maxExternalBytes);
    const ct = res.headers?.get?.('content-type')?.split(';')[0]?.trim() || null;
    return { bytes: u8, mimeType: ct || detectImageMimeType(u8, uri, null) };
  }

  return null;
}

export function extractGLB(input) {
  const bytes = toUint8View(input);
  if (bytes.byteLength < 12) {
    throw new Error(`Invalid GLB: buffer too short (${bytes.byteLength} bytes, minimum 12)`);
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== GLB_MAGIC) {
    throw new Error(`Invalid GLB magic: 0x${magic.toString(16).padStart(8, '0')} (expected 0x46546c67)`);
  }
  const version = dv.getUint32(4, true);
  if (version !== GLB_VERSION) {
    throw new Error(`Unsupported GLB version: ${version} (expected 2)`);
  }
  const declaredLength = dv.getUint32(8, true);
  if (declaredLength < 12 || declaredLength > bytes.byteLength) {
    throw new Error(`Invalid GLB declared length: ${declaredLength} (buffer has ${bytes.byteLength} bytes)`);
  }

  let json = null;
  const binChunks = [];
  let offset = 12;
  let chunkIndex = 0;

  while (offset + 8 <= declaredLength) {
    const chunkLength = dv.getUint32(offset, true);
    const chunkType = dv.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    const dataEnd = dataStart + chunkLength;

    if (dataEnd > declaredLength) {
      throw new Error(`Truncated GLB chunk[${chunkIndex}] (ends at ${dataEnd}, file length ${declaredLength})`);
    }

    if (chunkIndex === 0) {
      if (chunkType !== GLB_CHUNK_JSON) {
        throw new Error(`First GLB chunk must be JSON (0x4e4f534a), got 0x${chunkType.toString(16)}`);
      }
      const jsonText = textDecoder.decode(bytes.subarray(dataStart, dataEnd));
      json = JSON.parse(jsonText);
    } else if (chunkType === GLB_CHUNK_BIN) {
      binChunks.push(bytes.subarray(dataStart, dataEnd));
    }
    // Unknown chunks are safely ignored per glTF 2.0 spec

    offset = dataEnd;
    chunkIndex++;
  }

  if (!json) {
    throw new Error('Invalid GLB: missing JSON chunk');
  }

  return { json, binChunks };
}
